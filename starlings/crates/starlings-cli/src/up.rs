//! GLY-362: one command per machine.
//!
//! `starlings up` runs a coordinator, a client and the model's first stage here, and the other
//! stages here too (`--machines 1`, the default: two stages on this machine's GPUs) or one on
//! each of 2 to 8 machines (`--machines N`), each of which runs `starlings join`. Every step is
//! this binary's own command, as an operator would run it. Two codes cross between the machines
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
    routes::{PipelineRoute, PipelineStage, StageRoute},
};
use base64::Engine as _;
use starlings_adapters::partial::glyd;
use starlings_protocol::{Digest, Version};
use starlings_security::{Invitation, PrivateDir};
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs,
    io::{BufRead, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, String>;

const USAGE: &str = "usage: starlings up --model DIR|HUB_NAME[:LEVEL] [--engine FILE] [--gpu-lib FILE] \
                     [--machines 1-8] [--host IP] [--ctx N] [--sessions 1|2] [--drafts N] [--verify-files] [--yes]\n\
                     \x20      starlings join --model DIR|HUB_NAME[:LEVEL] [--engine FILE] [--gpu-lib FILE] \
                     [--host IP] [--verify-files] [--yes]\n\
                     LEVEL: penguin, kestrel, linnet or wren (none: the best the machines hold together)";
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
fn chat_address() -> String {
    format!("127.0.0.1:{}", base() + 9)
}
fn ui_address() -> String {
    format!("127.0.0.1:{}", base() + 10)
}
fn stage_port(stage: usize) -> u16 {
    base() + 19 + 10 * stage as u16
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

struct Options {
    model: PathBuf,
    engine: PathBuf,
    gpu_lib: Option<PathBuf>,
    machines: u32,
    host: Option<IpAddr>,
    context: u32,
    sessions: u32,
    drafts: u32,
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
}
impl Options {
    /// The options of `args`; a model file whose stamp is the one in the seal of `state` (the
    /// state directory of an earlier `up` or `join`) is not read again (#1316).
    fn parse_in(args: &[OsString], state: Option<&Path>) -> Result<Self> {
        let mut options = Self {
            model: PathBuf::new(),
            engine: PathBuf::new(),
            gpu_lib: None,
            machines: 1,
            host: None,
            context: 4096,
            sessions: 1,
            drafts: 7,
            yes: false,
            model_files: starlings_protocol::byte_digest(b"not resolved"),
            assets: Default::default(),
            seal: Default::default(),
            verify_files: false,
            level: None,
            files: String::new(),
            form: cluster_plan::Form::default(),
        };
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
                "--ctx" => options.context = number()?,
                "--sessions" => options.sessions = number()?,
                "--drafts" => options.drafts = number()?,
                _ => return Err(USAGE.into()),
            }
        }
        if options.model.as_os_str().is_empty()
            || !(1..=cluster_plan::MAX_MEMBERS as u32).contains(&options.machines)
        {
            return Err(USAGE.into());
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
        Ok(options)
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
        if !(1..=2).contains(&self.sessions)
            || self.context < self.form.chunk() + self.max_output()
            || self.drafts >= starlings_protocol::MAX_DECODE_ROWS.min(self.form.chunk())
        {
            return Err("invalid context, sessions or drafts for this pipeline".into());
        }
        Ok(())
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

/// A model directory (absolute, or starting with `./` or `../`), or a Hub name
/// (`glyd/Qwen3.8-27B-linnet`) that the engine fetches into the Hugging Face cache once the operator
/// agrees. A directory in the current directory never stands in for a Hub name (GLY-366).
fn model_dir(model: &Path, engine: &Path, yes: bool) -> Result<PathBuf> {
    let text = model.to_string_lossy();
    let name = Some(text.as_ref()).filter(|n| {
        let parts: Vec<_> = n.split('/').collect();
        !model.is_absolute()
            && parts.len() == 2
            && parts.iter().all(|p| !p.is_empty() && !p.starts_with('.'))
    });
    let Some(name) = name else {
        return model
            .canonicalize()
            .map_err(|e| format!("{}: {e}", model.display()));
    };
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .or_else(|| dirs::home_dir().map(|h| h.join(".cache/huggingface/hub")))
        .ok_or("no Hugging Face cache directory")?;
    let repo = hub.join(format!("models--{}", name.replace('/', "--")));
    if !repo.join("refs/main").exists() {
        let digest =
            starlings_adapters::service::executable_digest(engine).map_err(|e| format!("{e:?}"))?;
        confirm(
            &format!(
                "Download {name} with {} (sha256 {}...)?",
                engine.display(),
                &digest.as_str()[..12]
            ),
            yes,
        )?;
        let fetched = Command::new(engine)
            .args(["fetch", name])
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
    planned: (&Digest, [u32; 2], &cluster_plan::Form),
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
    let (check, range, form) = planned;
    // (what it says it loaded is compared too, not only printed)
    let [_, loaded] = crate::stage::plan_profiles(check, range, &form.layout, form.fp8_coded);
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
/// What runs here: the engine and the GPU library (path and digest), and the model.
fn summary(o: &Options, layers: u32) -> Result<()> {
    let digest = |p: &Path| {
        starlings_adapters::service::executable_digest(p)
            .map(|d| d.as_str()[..12].to_owned())
            .map_err(|e| format!("{e:?}"))
    };
    println!(
        "  engine   {} (sha256 {}...)",
        o.engine.display(),
        digest(&o.engine)?
    );
    if let Some(lib) = &o.gpu_lib {
        println!("  GPU lib  {} (sha256 {}...)", lib.display(), digest(lib)?);
    }
    println!("  model    {} ({layers} layers)", o.model.display());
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
fn read_line(prompt: &str) -> Result<String> {
    print!("{prompt}");
    std::io::stdout().flush().map_err(|e| e.to_string())?;
    let mut line = String::new();
    std::io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| e.to_string())?;
    Ok(line.trim().to_owned())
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

/// This binary's own command, as the operator would type it; its output, or why it failed.
fn cli(state: &Path, args: &[&str]) -> Result<String> {
    // Below the daemon's eight admin requests a second.
    thread::sleep(Duration::from_millis(220));
    let out = crate::app::this_program()?
        .args(args)
        .arg("--state-dir")
        .arg(state)
        .output()
        .map_err(|e| e.to_string())?;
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
    private(dir)?
        .write_atomic_durable(name, &bytes)
        .map_err(|e| format!("{name}: {e:?}"))?;
    Ok(dir.join(name))
}
fn read_json(path: &Path) -> serde_json::Value {
    fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}
fn confirm(question: &str, yes: bool) -> Result<()> {
    if yes {
        return Ok(());
    }
    print!("{question} [y/N] ");
    std::io::stdout().flush().map_err(|e| e.to_string())?;
    let mut answer = String::new();
    std::io::stdin()
        .lock()
        .read_line(&mut answer)
        .map_err(|e| e.to_string())?;
    if matches!(answer.trim(), "y" | "Y" | "yes") {
        Ok(())
    } else {
        Err("not started".into())
    }
}
fn gib(bytes: u64) -> String {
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

/// Daemons started here, each with its launch arguments; any still running are stopped when
/// this ends.
struct Daemons(Vec<(PathBuf, Vec<String>, Child)>);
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
        self.0.push((state.into(), args, child));
        Ok(())
    }
    fn stop_one(state: &Path, mut child: Child) {
        if child.try_wait().ok().flatten().is_none() {
            let _ = cli(state, &["cluster", "stop"]);
            let deadline = Instant::now() + Duration::from_secs(20);
            while child.try_wait().ok().flatten().is_none() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(100));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    fn stop(&mut self) {
        for (state, _, child) in self.0.drain(..).rev() {
            Self::stop_one(&state, child);
        }
    }
    /// Until a stop, or until a daemon exits on its own (an error). A stage whose engine died
    /// reports failed and takes nothing more; it is restarted from the same approved launch,
    /// at most three times in ten minutes.
    fn supervise(&mut self, stop: &AtomicBool) -> Result<()> {
        let (mut restarts, mut checked) = (Vec::<Instant>::new(), Instant::now());
        while !stop.load(Ordering::Relaxed) {
            for (dir, _, child) in &mut self.0 {
                if child.try_wait().map_err(|e| e.to_string())?.is_some() {
                    return Err(format!(
                        "the daemon in {} stopped; see its daemon.log",
                        dir.display()
                    ));
                }
            }
            if checked.elapsed() >= Duration::from_secs(2) {
                checked = Instant::now();
                let failed = self
                    .0
                    .iter()
                    .position(|(dir, args, _)| args[0] == "--stage" && stage_ready(dir).is_err());
                if let Some(i) = failed {
                    restarts.retain(|t| t.elapsed() < Duration::from_secs(600));
                    if restarts.len() >= 3 {
                        return Err("a stage keeps failing; see its daemon.log".into());
                    }
                    restarts.push(Instant::now());
                    let (dir, args, child) = self.0.remove(i);
                    println!("The stage in {} failed; restarting it.", dir.display());
                    Self::stop_one(&dir, child);
                    let args: Vec<&str> = args.iter().map(String::as_str).collect();
                    self.start(&dir, &args)?;
                }
            }
            thread::sleep(Duration::from_millis(200));
        }
        println!("Stopping.");
        Ok(())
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
    };
    gpu.validate()?;
    Ok(gpu)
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
    bytes: u64,
    (control, host, port, gpu): (IpAddr, IpAddr, u16, usize),
) -> Result<StageRoute> {
    let mut environment = BTreeMap::from([("CUDA_VISIBLE_DEVICES".to_owned(), gpu.to_string())]);
    if let Some(lib) = &o.gpu_lib {
        environment.insert("GLYD_GPU_LIB".into(), lib.to_string_lossy().into_owned());
    }
    // (#1316: `--verify-files` reads every file at every check, and the stage's engine may open
    // every weight file, not only its layers')
    if o.verify_files {
        environment.insert("GLYD_RANGE_EVERY_FILE".into(), "1".into());
    }
    let digest = |path: &Path| {
        starlings_adapters::service::executable_digest(path).map_err(|e| format!("{e:?}"))
    };
    let at = |p: u16| SocketAddr::from((host, p));
    let last = total == Some(range[1]);
    Ok(StageRoute {
        version: Version,
        listen: (control, port).into(),
        data_listen: at(port + 1),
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
        sessions: o.sessions,
        more_data_listen: (1..o.sessions as u16).map(|s| at(port + 1 + s)).collect(),
        layout: o.form.layout.clone(),
        fp8_coded: o.form.fp8_coded,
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
    described.map_err(|e| format!("engine describe: {e:?}"))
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
        1,
        (
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            stage_port(0),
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
        described["device"].clone(),
    ))
}

/// This machine's engine loads the model's files in the plan's form (`o.form`), or nothing is
/// started: asked of a stage's description, before anything loads (`same_weights`).
fn check_form(o: &Options, describe_dir: &Path) -> Result<()> {
    let probe = stage_route(
        o,
        None,
        [0, 1],
        1,
        (
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            stage_port(0),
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

/// Every machine's engine describes the same boundary between stages, or none is started: a
/// mismatch names both machines (an engine of another build, or another config, on one).
fn same_boundary(
    here: &serde_json::Value,
    there: &serde_json::Value,
    names: (&str, &str),
) -> Result<()> {
    if here == there {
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
    (limit, planned): (u64, u64),
    addresses: (IpAddr, IpAddr, u16, usize),
    describe_dir: &Path,
    plan: Option<&Digest>,
) -> Result<(StageRoute, serde_json::Value)> {
    o.validate_workload()?;
    if range[0] >= range[1] || range[1] > total {
        return Err("stage layers are outside this model".into());
    }
    let mut stage = stage_route(o, Some(total), range, limit, addresses)?;
    // (#1308: the stage's memory once, for every session, and each session's own beside it)
    stage.stage_bytes = starlings_protocol::Decimal(held(planned));
    let most = u64::from(o.sessions)
        .saturating_mul(SCRATCH_BUDGET)
        .saturating_add(stage.stage_bytes.0);
    if most > limit {
        return Err(format!(
            "layers {}..{} need about {} here with {} session(s) (the plan's {}, its margins and              each session's inputs), where this GPU had {} free: less context, fewer sessions,              or another machine",
            range[0],
            range[1],
            gib(most),
            o.sessions,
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

fn launch<T: serde::Serialize>(
    daemons: &mut Daemons,
    dir: &Path,
    flag: &str,
    record: &T,
    validate: impl FnOnce(&Digest) -> std::result::Result<(), starlings_security::Error>,
    extra: &[&str],
) -> Result<()> {
    let digest = starlings_protocol::content_hash(record).map_err(|e| format!("{e:?}"))?;
    validate(&digest).map_err(|e| format!("{flag} record refused: {e:?}"))?;
    let file = write(dir, "launch.json", record)?;
    let file = file.to_string_lossy();
    let args: Vec<&str> = [flag, &file, "--approve", digest.as_str()]
        .into_iter()
        .chain(extra.iter().copied())
        .collect();
    daemons.start(dir, &args)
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
/// which machine, for `sessions` sessions: the first machine the cluster's port from every other
/// and its stage's data ports from the last machine; every other machine its stage's port from
/// the first (each request) and its data ports from the machine before it. A line a machine.
fn ports(hosts: &[IpAddr], sessions: u32) -> Vec<String> {
    let n = hosts.len();
    let name = |k: usize| format!("machine {} ({})", k + 1, hosts[k]);
    let data = |k: usize| port_words(stage_port(k) + 1, sessions);
    (0..n)
        .map(|k| match k {
            0 => format!(
                "{}: TCP {} from every other machine (the cluster), {} from {} (stage 0's data)",
                name(0),
                registry_port(),
                data(0),
                name(n - 1)
            ),
            k => format!(
                "{}: TCP {} from {} (requests), {} from {} (stage {k}'s data)",
                name(k),
                stage_port(k),
                name(0),
                data(k),
                name(k - 1)
            ),
        })
        .collect()
}

/// Prints `ports`, for a cluster of more than one machine.
fn print_ports(hosts: &[IpAddr], sessions: u32) {
    if hosts.len() < 2 {
        return;
    }
    println!("  ports each machine accepts (a firewall between them must let these through):");
    for line in ports(hosts, sessions) {
        println!("    {line}");
    }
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
        let why = std::fs::read_to_string(dir.join("daemon.log"))
            .unwrap_or_default()
            .lines()
            .rev()
            .find_map(|l| {
                l.strip_prefix("STAGE_ENGINE_REFUSED ")
                    .or_else(|| l.strip_prefix("STAGE_MODEL_FILES: "))
            })
            .map(str::to_owned)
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

/// Enrolls one of this machine's own nodes (approved by running `up` here).
fn enroll_local(coordinator: &Path, role: &str, dir: &Path) -> Result<String> {
    let invite = invite(coordinator, role, dir)?;
    let prepared = cli(dir, &["cluster", "prepare", &invite.to_string_lossy()])?;
    let node = field(&prepared, "node=")?;
    cli(
        coordinator,
        &[
            "cluster",
            "approve",
            &node,
            &field(&prepared, "fingerprint=")?,
        ],
    )?;
    // (#1316: a coordinator that saved the approval past the join's wait takes it back unsent
    // and keeps the approval: the join is tried again)
    let mut tries = 0;
    loop {
        match cli(dir, &["cluster", "join", &invite.to_string_lossy()]) {
            Ok(_) => break,
            Err(e) if e.contains("SECURITY_Transport") && tries < 2 => {
                tries += 1;
                println!(
                    "No answer from this machine's coordinator within a join's wait: its disk may \
                     be slow to save the approval. Trying again."
                );
            }
            Err(e) => return Err(e),
        }
    }
    Ok(node)
}
/// A one-time invitation (five minutes) for `dir`'s node, in the coordinator's directory.
fn invite(coordinator: &Path, role: &str, dir: &Path) -> Result<PathBuf> {
    let name = format!(
        "{}.json",
        dir.file_name().unwrap_or_default().to_string_lossy()
    );
    let invite = coordinator.join(&name);
    let _ = fs::remove_file(&invite);
    let invited = cli(
        coordinator,
        &["cluster", "invite", role, &invite.to_string_lossy()],
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while !invite.exists() {
        if Instant::now() > deadline {
            invited?;
            return Err("no invitation written".into());
        }
        thread::sleep(Duration::from_millis(50));
    }
    Ok(invite)
}
fn permit(coordinator: &Path, node: &str, manifest: &Digest, action: &str) -> Result<String> {
    let scopes = write(
        coordinator,
        "scopes.json",
        &serde_json::json!([{"model": manifest, "action": action}]),
    )?;
    cli(
        coordinator,
        &["cluster", "permissions", node, &scopes.to_string_lossy()],
    )
}

/// Gives `plan` to every machine of the cluster, from the coordinator's daemon.
fn publish(coordinator: &Path, revision: u64, plan: String) -> Result<()> {
    let file = write(
        coordinator,
        "plan.json",
        &starlings_security::Notice {
            revision: starlings_protocol::Decimal(revision),
            text: plan,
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
fn await_plan(worker: &Path, held: u64, stop: &AtomicBool) -> Result<PlanCode> {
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
    let notice = starlings_security::Notice::load(&private(worker)?)
        .map_err(|e| format!("the cluster's plan: {e:?}"))?
        .ok_or("the cluster's plan was not kept")?;
    plan_in(&notice.text)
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

#[derive(serde::Serialize, serde::Deserialize)]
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
}
impl SavedUp {
    fn validate(&self, o: &Options, layers: u32, gpus: usize, host: IpAddr) -> Result<()> {
        let stages = stages_of(o.machines);
        let nodes: std::collections::BTreeSet<_> = self.nodes.iter().collect();
        if self.machines != o.machines
            || self.manifest != o.model_files
            || o.level.as_ref().is_some_and(|l| *l != self.form.level)
            || (self.context, self.sessions, self.drafts) != (o.context, o.sessions, o.drafts)
            || self.gpus != gpus
            || self.host != host
            || self.peers.len() != if o.machines == 1 { 0 } else { stages - 1 }
            || self.bytes.len() != stages
            || self.limits.len() != stages
            || self.nodes.len() != stages + 1
            || self.nodes.iter().any(String::is_empty)
            || nodes.len() != stages + 1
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
    drafts: u32,
    manifest: Digest,
    /// The plan's level and form (absent in a record before levels: penguin as the engine chose).
    #[serde(default)]
    form: cluster_plan::Form,
    /// The cluster plan's digest (`plan_check`), reported back to the first machine (#1297).
    #[serde(default)]
    plan: Option<Digest>,
    /// Where this stage's requests connect (`StageRoute::reach`, #1310); absent in a record
    /// before it (then not tried).
    #[serde(default)]
    reach: Vec<SocketAddr>,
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
    for (k, range) in plan.ranges.iter().enumerate() {
        println!(
            "  stage {k} on {}: layers {}..{}, about {} of {} free ({})",
            places[k],
            range[0],
            range[1],
            gib(plan.bytes[k]),
            gib(members[k].free),
            members[k].gpu
        );
    }
}

pub fn run(state: &Path, args: &[OsString]) -> Result<()> {
    let mut o = Options::parse_in(args, Some(state))?;
    state_root(state)?;
    let stages = stages_of(o.machines);
    let coordinator = &state.join("coordinator");
    let client = &state.join("client");
    let stage_dir = |k: usize| state.join(format!("stage{k}"));
    let many = o.machines > 1;
    let host = match (many, o.host) {
        (false, _) => IpAddr::V4(Ipv4Addr::LOCALHOST),
        (true, Some(host)) => host,
        (true, None) => address_toward((Ipv4Addr::new(192, 0, 2, 1), 9).into())?,
    };
    let saved = read_json(&state.join("up.json"));
    if coordinator.exists() && saved["machines"] != o.machines {
        return Err(format!(
            "{} holds another or an unfinished setup: remove it to start over, or use a new \
             --state-dir",
            state.display()
        ));
    }
    let describe_dir = state.join("describe");
    let (layers, boundary, device) = model_of(&o, &describe_dir)?;
    let gpus = gpus(&device)?;
    for g in &gpus {
        same_kind(g, &boundary, "this machine")?;
    }
    let manifest = o.model_files.clone();
    let environment: BTreeMap<String, String> = o
        .gpu_lib
        .iter()
        .map(|l| ("GLYD_GPU_LIB".to_owned(), l.to_string_lossy().into_owned()))
        .collect();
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

    let mut daemons = Daemons(Vec::new());
    let stop;
    // The plan, the nodes and the other machines.
    let (ranges, bytes, limits, nodes, remotes, form) = if !saved.is_null() {
        let saved: SavedUp = serde_json::from_value(saved)
            .map_err(|e| format!("invalid or older up.json; use a new --state-dir: {e}"))?;
        saved.validate(&o, layers, gpus.len().min(2), host)?;
        println!("Starlings, the saved setup:");
        summary(&o, layers)?;
        for (k, range) in saved.ranges.iter().enumerate() {
            let place = match k.checked_sub(1).and_then(|i| saved.peers.get(i)) {
                Some(r) => r.host.to_string(),
                None => "this machine".into(),
            };
            println!("  stage {k} layers {}..{} on {place}", range[0], range[1]);
        }
        println!("  level {} on every machine", saved.form.words());
        confirm("Start the saved setup again?", o.yes)?;
        stop = stop_flag()?;
        (
            saved.ranges,
            saved.bytes,
            saved.limits,
            saved.nodes,
            saved.peers,
            saved.form,
        )
    } else if !many {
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
            o.sessions,
            layers,
            &plan_dir("plan")?,
        )?;
        o.form = plan.form.clone();
        check_form(&o, &describe_dir)?;
        println!("Starlings on this machine:");
        summary(&o, layers)?;
        let places: Vec<String> = local_gpus.iter().map(|g| format!("GPU {g}")).collect();
        print_plan(&plan, &members, &places);
        confirm("Start?", o.yes)?;
        stop = stop_flag()?;
        cli(
            coordinator,
            &[
                "cluster",
                "init",
                "--listen",
                &format!("{host}:{}", registry_port()),
            ],
        )?;
        daemons.start(coordinator, &[])?;
        let mut nodes = Vec::new();
        for (role, dir) in [
            ("worker", stage_dir(0)),
            ("worker", stage_dir(1)),
            ("client", client.clone()),
        ] {
            let node = enroll_local(coordinator, role, &dir)?;
            permit(coordinator, &node, &manifest, "infer")?;
            nodes.push(node);
        }
        let limits = members.iter().map(|m| m.free).collect();
        (
            plan.ranges,
            plan.bytes,
            limits,
            nodes,
            Vec::new(),
            plan.form,
        )
    } else {
        // Several machines: this one first; then each other one's join code, its approval, and
        // the plan of all of them.
        println!("Starlings on this machine, the first of {}:", o.machines);
        summary(&o, layers)?;
        println!(
            "  cluster  on {host}:{} (this LAN); each other machine answers a join code",
            registry_port()
        );
        confirm("Start the cluster?", o.yes)?;
        stop = stop_flag()?;
        cli(
            coordinator,
            &[
                "cluster",
                "init",
                "--listen",
                &format!("{host}:{}", registry_port()),
            ],
        )?;
        daemons.start(coordinator, &[])?;
        let mut nodes = Vec::new();
        for (role, dir) in [("worker", stage_dir(0)), ("client", client.clone())] {
            let node = enroll_local(coordinator, role, &dir)?;
            permit(coordinator, &node, &manifest, "infer")?;
            nodes.push(node);
        }
        let release = engine_release(&o.engine)?;
        let mut invitations = Vec::new();
        let mut cluster = String::new();
        println!(
            "\nOn each other machine, run\n  glyd cluster join --model {}",
            o.model.display()
        );
        // (#1316: a join code is good for five minutes from when it is made, and a machine reads
        // all of its model files, minutes for a large release, before it asks for one: the codes
        // are made once the operator says every machine is asking, so their five minutes are
        // the machines' own; with --yes, at once, as before)
        if !o.yes {
            read_line(
                "Each reads its model files first, then asks for its join code. When every one \
                 asks, press Enter here for the codes (each is good for five minutes): ",
            )?;
        }
        println!(
            "Paste each machine's own join code when it asks (each is also in {}):",
            state.display()
        );
        for k in 1..stages {
            let invitation = invite(coordinator, "worker", &stage_dir(k))?;
            cluster = cluster_check(&read_json(&invitation));
            let code = encode(&JoinCode {
                invitation: pack(read_json(&invitation)),
                index: k as u32,
                machines: o.machines,
                context: o.context,
                sessions: o.sessions,
                drafts: o.drafts,
                manifest: manifest.clone(),
                release: release.clone(),
                files: o.files.clone(),
                listing: crate::model_files::listing(&o.assets),
            })?;
            write(state, &format!("join-code-{k}.json"), &code)?;
            invitations.push(invitation);
            println!("\nmachine {} of {}:\n{code}", k + 1, o.machines);
        }
        println!("\nEach shows this cluster check; it must read the same there: {cluster}\n");
        // Each other machine's approval code, in any order: its place is in it.
        let me = gpus[0].clone();
        let mut peers: Vec<Option<ApprovalCode>> = vec![None; stages - 1];
        while peers.iter().any(Option::is_none) {
            let left = peers.iter().filter(|p| p.is_none()).count();
            let peer: ApprovalCode = decode(&read_line(&format!(
                "Paste the code another machine shows ({left} to come): "
            ))?)?;
            let k = peer.index as usize;
            let name = format!("machine {} ({})", k + 1, peer.host);
            if !(1..stages).contains(&k) || peers[k - 1].is_some() {
                return Err(format!("{name}: no machine of that place is still to come"));
            }
            same_release(&release, &peer.release)?;
            if peer.manifest != manifest {
                let here = format!("this machine ({host})");
                return Err(different_files(
                    (&here, &o.files, &manifest),
                    (&name, &peer.files, &peer.manifest),
                    crate::model_files::which_differ(&o.assets, &peer.listing, &here, &name),
                ));
            }
            peer.member.validate().map_err(|e| format!("{name}: {e}"))?;
            same_boundary(
                &boundary,
                &peer.boundary,
                (&format!("this machine ({host})"), &name),
            )?;
            same_kind(&peer.member, &peer.boundary, &name)?;
            if !node_name(&peer.node) || !node_name(&peer.fingerprint) {
                return Err(format!("{name}: not a code from the other machine"));
            }
            println!(
                "{name}: node {}, {} with {} of {} free",
                peer.node,
                peer.member.gpu,
                gib(peer.member.free),
                gib(peer.member.total)
            );
            // Another machine is approved by hand, even with --yes: its operator's screen shows
            // the check of its node and key, and a code swapped on the way gives another
            // (GLY-366).
            let typed = read_line(&format!("To approve {name}, type the check it shows: "))?;
            let norm = |c: &str| c.to_ascii_lowercase().replace(['-', ' '], "");
            if norm(&typed) != norm(&check(&format!("{} {}", peer.node, peer.fingerprint))) {
                return Err(format!("the check does not match: {name} is not approved"));
            }
            cli(
                coordinator,
                &["cluster", "approve", &peer.node, &peer.fingerprint],
            )?;
            // #1316: the path to the port its stage will take this machine's requests on, tried
            // as soon as it is approved, before any stage reads its files: nothing listens
            // there yet, so a machine that answers refuses at once; one that does not answer at
            // all is behind a firewall that drops it (or one that drops every port nothing
            // listens on: it is tried again once that stage has started, and named then).
            let port = std::net::SocketAddr::new(peer.host, stage_port(k));
            if probe(port) == Probe::Silent && probe(port) == Probe::Silent {
                println!(
                    "{name} does not answer on TCP {} (where stage {k} will take this machine's \
                     requests) from this machine: a firewall may drop it. Let it through, or the \
                     start stops once that stage has started.",
                    port.port()
                );
            }
            peers[k - 1] = Some(peer);
        }
        let peers: Vec<ApprovalCode> = peers.into_iter().flatten().collect();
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
            o.sessions,
            layers,
            &plan_dir("plan")?,
        )?;
        o.form = plan.form.clone();
        check_form(&o, &describe_dir)?;
        let places: Vec<String> = std::iter::once(format!("this machine ({host})"))
            .chain(peers.iter().map(|p| p.host.to_string()))
            .collect();
        let hosts: Vec<IpAddr> = std::iter::once(host)
            .chain(peers.iter().map(|p| p.host))
            .collect();
        println!("The plan:");
        print_plan(&plan, &members, &places);
        println!(
            "  plan check {} (each machine shows it)",
            short(&plan_check(&plan.form, &plan.ranges, &hosts, &manifest)?)
        );
        print_ports(&hosts, o.sessions);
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
        })?;
        publish(coordinator, 1, plan_text)?;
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
        // The invitations are spent.
        for k in 1..stages {
            let _ = fs::remove_file(state.join(format!("join-code-{k}.json")));
        }
        for invitation in &invitations {
            let _ = fs::remove_file(invitation);
        }
        let client_node = nodes.pop().ok_or("no client")?;
        nodes.extend(peers.iter().map(|p| p.node.clone()));
        nodes.push(client_node);
        let remotes = peers
            .iter()
            .map(|p| Remote {
                host: p.host,
                engine: p.engine.clone(),
            })
            .collect();
        let limits = members.iter().map(|m| m.free).collect();
        (plan.ranges, plan.bytes, limits, nodes, remotes, plan.form)
    };
    o.form = form;
    // (#1297: what every stage reports back before the first request)
    let hosts: Vec<IpAddr> = std::iter::once(host)
        .chain(remotes.iter().map(|r| r.host))
        .collect();
    let check = plan_check(&o.form, &ranges, &hosts, &manifest)?;
    if !daemons.0.is_empty() {
        let config: serde_json::Value =
            crate::cluster::read(&private(coordinator)?, "config.json")?;
        let me = config["node"]
            .as_str()
            .ok_or("coordinator config has no node")?;
        permit(coordinator, me, &manifest, "control")?;
        daemons.stop();
        write(
            state,
            "up.json",
            &SavedUp {
                machines: o.machines,
                ranges: ranges.clone(),
                bytes: bytes.clone(),
                limits: limits.clone(),
                nodes: nodes.clone(),
                manifest: manifest.clone(),
                peers: remotes.clone(),
                context: o.context,
                sessions: o.sessions,
                drafts: o.drafts,
                gpus: gpus.len().min(2),
                host,
                form: o.form.clone(),
            },
        )?;
    }

    // This machine's stages, and the pipeline's plan template (filled for each request).
    let mut locals = Vec::new();
    for (k, &gpu) in local_gpus.iter().enumerate() {
        let control = if k == 0 {
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        } else {
            host
        };
        let (stage, described) = local_stage(
            &o,
            layers,
            ranges[k],
            (limits[k], bytes[k]),
            (control, host, stage_port(k), gpu),
            &describe_dir,
            Some(&check),
        )?;
        same_boundary(&boundary, &described, ("the model", &format!("stage {k}")))?;
        locals.push((stage_dir(k), stage));
    }
    let endpoints: Vec<PipelineStage> = (0..stages)
        .map(|k| match k.checked_sub(1).and_then(|i| remotes.get(i)) {
            Some(r) => PipelineStage {
                endpoint: (r.host, stage_port(k)).into(),
                data: (r.host, stage_port(k) + 1).into(),
                more_data: (1..o.sessions as u16)
                    .map(|s| (r.host, stage_port(k) + 1 + s).into())
                    .collect(),
            },
            None => PipelineStage {
                endpoint: locals[k].1.listen,
                data: locals[k].1.data_listen,
                more_data: locals[k].1.more_data_listen.clone(),
            },
        })
        .collect();
    // (#1310: each stage here tries where its requests connect, the next stage's data listeners)
    for (k, (_, stage)) in locals.iter_mut().enumerate() {
        let next = &endpoints[(k + 1) % stages];
        stage.reach = std::iter::once(next.data)
            .chain(next.more_data.iter().copied())
            .collect();
    }
    let engines: Vec<Digest> = (0..stages)
        .map(|k| match k.checked_sub(1).and_then(|i| remotes.get(i)) {
            Some(r) => r.engine.clone(),
            None => locals[k].1.executable_sha256.clone(),
        })
        .collect();
    let config: serde_json::Value = crate::cluster::read(&private(coordinator)?, "config.json")?;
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
    let pipeline = PipelineRoute {
        version: Version,
        listen: chat_address().parse().map_err(|_| "chat address")?,
        plan,
        stages: endpoints.clone(),
        chunk_tokens: o.form.chunk(),
        max_output_tokens: o.max_output(),
        lifetime_ms: 60_000,
        stop_tokens: stop_tokens(&o.model),
        draft_tokens: o.drafts(),
        // (#1297: the coordinator issues a stage only while its sample says this plan)
        stage_profiles: ranges
            .iter()
            .map(|&r| {
                crate::stage::plan_profiles(&check, r, &o.form.layout, o.form.fp8_coded).to_vec()
            })
            .collect(),
    };

    // The approved launches: each daemon gets exactly the record built above.
    launch(
        &mut daemons,
        coordinator,
        "--pipeline",
        &pipeline,
        |d| pipeline.validate(d),
        &[
            "--ui",
            &ui_address(),
            "--ui-client",
            nodes.last().ok_or("no client")?,
        ],
    )?;
    // (#1316: the stamps of the files just read, so that each stage's daemon, and the next `up`,
    // reads again only a file that changed)
    let seal = |dir: &Path| {
        crate::model_files::write_seal(dir, &o.model, &o.model_files, &o.seal, o.verify_files)
    };
    let _ = seal(state);
    for (dir, stage) in &locals {
        seal(dir)?;
        launch(
            &mut daemons,
            dir,
            "--stage",
            stage,
            |d| stage.validate(d),
            &[],
        )?;
    }
    let place_of = |k: usize| match k.checked_sub(1).and_then(|i| remotes.get(i)) {
        Some(r) => format!("machine {} ({})", k + 1, r.host),
        None if many => format!("this machine ({host})"),
        None => "this machine".into(),
    };
    let hosts: Vec<IpAddr> = std::iter::once(host)
        .chain(remotes.iter().map(|r| r.host))
        .collect();
    let opened = |what: String| {
        if many {
            let table: Vec<String> = ports(&hosts, o.sessions)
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
    };
    // #1316: this machine's path to each other machine's stage is tried as soon as that stage's
    // daemon has taken its ports, before any engine loads (a closed port was named only after
    // the loads, 128 s on the second run, and minutes for a larger release).
    for (k, stage) in endpoints.iter().enumerate().skip(1) {
        if k.checked_sub(1).and_then(|i| remotes.get(i)).is_none() {
            continue;
        }
        let endpoint = stage.endpoint;
        // (its daemon first: it runs, and takes its ports, once its join has the plan and its
        // operator's yes; then REACH_WAIT for the path)
        wait(
            &stop,
            Duration::from_secs(900),
            &format!("{}'s stage to start", place_of(k)),
            || !sample_of(coordinator, &nodes[k]).is_null(),
        )?;
        // (its ports are taken as its daemon starts: a place that refuses is tried again, one
        // that does not answer at all is named at once)
        reach(&stop, REACH_WAIT, || probe(endpoint)).map_err(|_| {
            opened(format!(
                "this machine ({host}) cannot reach {} at {endpoint} (TCP {}, where stage {k} \
                 takes this machine's requests)",
                place_of(k),
                endpoint.port()
            ))
        })?;
    }
    println!("Loading the model...");
    for (dir, _) in &locals {
        let mut failed = None;
        wait(&stop, Duration::from_secs(900), "loading", || {
            stage_ready(dir).unwrap_or_else(|e| {
                failed = Some(e);
                true
            })
        })?;
        if let Some(error) = failed {
            return Err(error);
        }
    }
    if !remotes.is_empty() {
        println!("Waiting for the other machines' stages...");
    }
    // The coordinator issues a request's stages only once their samples say ready; a stage that
    // failed to load is named (its own machine says why).
    for (k, node) in nodes[..stages].iter().enumerate() {
        let mut failed = false;
        let place = match k.checked_sub(1).and_then(|i| remotes.get(i)) {
            Some(r) => format!("machine {} ({})", k + 1, r.host),
            None => "this machine".into(),
        };
        let mut sample = serde_json::Value::Null;
        wait(
            &stop,
            Duration::from_secs(900),
            &format!("stage {k}'s ready sample from {place}"),
            || {
                sample = sample_of(coordinator, node);
                failed = sample["state"] == "failed";
                failed || sample["state"] == "ready"
            },
        )?;
        if failed {
            return Err(format!(
                "stage {k} (layers {}..{}) did not load on {place}: its `glyd cluster join` says \
                 why",
                ranges[k][0], ranges[k][1]
            ));
        }
        // (#1297: each stage says it serves this plan, over the cluster's own channel, or `up`
        // refuses with both named; the coordinator holds the same words on every request. They
        // are the stage's own word: an honest stage given another plan, or an older one without
        // them, is caught; one that says what it does not run is not.)
        same_plan(&sample, (&check, ranges[k], &o.form), &place)?;
    }
    // (#1310) Every path a request takes is tried before READY, and one that is closed is named:
    // this machine's requests to each other machine's stage, and each stage's connection to the
    // next (the last stage's to the first, which a firewall closed on the first run over two
    // machines: both said READY, and every request failed).
    for (k, node) in nodes[..stages].iter().enumerate() {
        let next = (k + 1) % stages;
        // (a stage given no places to try says nothing)
        wait(&stop, REACH_WAIT, "", || {
            reached(&sample_of(coordinator, node)).unwrap_or(true)
        })
        .map_err(|_| {
            let at = &endpoints[next];
            let places: Vec<String> = std::iter::once(at.data)
                .chain(at.more_data.iter().copied())
                .map(|a| a.to_string())
                .collect();
            opened(format!(
                "{} cannot reach {} at {} (TCP {}, where stage {next} takes the data of stage \
                 {k})",
                place_of(k),
                place_of(next),
                places.join(", "),
                port_words(stage_port(next) + 1, o.sessions)
            ))
        })?;
    }
    // (#1297) Every stage at once, as the coordinator issues a request: each restarted worker's
    // first heartbeat starts a new registry epoch (one each six seconds), which withdraws every
    // other stage's standing until its next heartbeat. Seen one at a time, the stages seen first
    // could be withdrawn by a later one's restart, and the first request then failed (a saved
    // restart of three machines, now and then). So READY waits for one view in which the
    // registry would schedule every stage.
    let mut waiting = Vec::new();
    wait(
        &stop,
        Duration::from_secs(900),
        "every stage's standing in one view of the registry",
        || {
            let view: Option<serde_json::Value> = cli(coordinator, &["cluster", "nodes"])
                .ok()
                .and_then(|v| serde_json::from_str(v.strip_prefix("NODES: ")?.trim()).ok());
            waiting = (0..stages)
                .filter(|&k| {
                    !view.as_ref().and_then(|v| v.as_array()).is_some_and(|all| {
                        all.iter()
                            .any(|n| n["node"] == nodes[k].as_str() && n["schedulable"] == true)
                    })
                })
                .collect();
            waiting.is_empty()
        },
    )
    .map_err(|e| format!("{e} (stages {waiting:?} not schedulable)"))?;
    // A one-hour token for API clients on this machine (the UI holds its own).
    let token = coordinator.join("token.json");
    let _ = fs::remove_file(&token);
    let scopes = write(
        coordinator,
        "scopes.json",
        &serde_json::json!([{"model": manifest, "action": "infer"}]),
    )?;
    cli(
        coordinator,
        &[
            "cluster",
            "token",
            nodes.last().ok_or("no client")?,
            &scopes.to_string_lossy(),
            "3600",
            &token.to_string_lossy(),
        ],
    )?;
    let log = fs::read_to_string(coordinator.join("daemon.log")).unwrap_or_default();
    let ui = log
        .lines()
        .rev()
        .find_map(|l| l.strip_prefix("UI_READY: "))
        .unwrap_or("(see the coordinator's daemon.log)");
    println!("READY: open {ui}");
    println!(
        "  API: http://{}/v1/chat/completions, model {manifest}",
        chat_address()
    );
    println!("  bearer token for the API (one hour): {}", token.display());
    println!("Ctrl-C stops everything.");
    // (#200) Each stage's standing, watched while the cluster serves: a machine that stops
    // answering, and one that is back, is said here as it happens.
    let places: Vec<String> = (0..stages)
        .map(|k| format!("{}, layers {}..{}", place_of(k), ranges[k][0], ranges[k][1]))
        .collect();
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            let mut health = Health::new(stages);
            while !done.load(Ordering::Relaxed) && !stop.load(Ordering::Relaxed) {
                let view: Option<serde_json::Value> = cli(coordinator, &["cluster", "nodes"])
                    .ok()
                    .and_then(|v| serde_json::from_str(v.strip_prefix("NODES: ")?.trim()).ok());
                // (a view that could not be read says nothing of the stages: the next one does)
                if let Some(all) = view.as_ref().and_then(|v| v.as_array()) {
                    let serving: Vec<bool> = (0..stages)
                        .map(|k| {
                            all.iter()
                                .any(|n| n["node"] == nodes[k].as_str() && n["schedulable"] == true)
                        })
                        .collect();
                    for line in health.heard(&serving, &places, Instant::now()) {
                        println!("{line}");
                    }
                }
                for _ in 0..(HEALTH_EVERY.as_millis() / 250) {
                    if done.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(250));
                }
            }
        });
        let ended = daemons.supervise(&stop);
        done.store(true, Ordering::Relaxed);
        ended
    })
}

/// How often the first machine reads every stage's standing while the cluster serves.
const HEALTH_EVERY: Duration = Duration::from_secs(5);
/// The views in a row a stage must be out of before it is said to be not answering: one view
/// alone can miss a stage between two heartbeats (a new registry epoch withdraws every stage's
/// standing until its next heartbeat, #1297).
const HEALTH_MISSES: u32 = 3;

/// Each stage's standing as the views of the registry gave it, and what to say when it changes.
struct Health {
    /// The views in a row each stage was out of, and since when it has been said to be out.
    missed: Vec<u32>,
    out_since: Vec<Option<Instant>>,
}

impl Health {
    fn new(stages: usize) -> Self {
        Self {
            missed: vec![0; stages],
            out_since: vec![None; stages],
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
                lines.push(format!(
                    "NOT ANSWERING: {place}. Requests are answered 503 with Retry-After until it \
                     is back; a stage whose engine stopped is started again by its machine, and \
                     a machine that was restarted serves again once `glyd cluster join` runs \
                     there with the same --state-dir"
                ));
            }
        }
        lines
    }
}

/// `starlings join ...`: another machine's stage of a cluster `up` started. The join code is
/// pasted at a prompt, never given on the command line (it carries a one-time invitation); the
/// plan comes over the cluster's own channel once every machine is approved (#582).
pub fn join(state: &Path, args: &[OsString]) -> Result<()> {
    let mut o = Options::parse_in(args, Some(state))?;
    state_root(state)?;
    let worker = state.join("stage");
    let describe_dir = state.join("describe");
    let saved = read_json(&state.join("join.json"));
    if worker.join("config.json").exists() && !saved.is_null() {
        let saved: SavedJoin = serde_json::from_value(saved)
            .map_err(|e| format!("invalid or older join.json; use a new --state-dir: {e}"))?;
        if saved.manifest != o.model_files || o.host.is_some_and(|h| h != saved.host) {
            return Err(
                "saved stage does not match this model or host; use a new --state-dir".into(),
            );
        }
        if let Some(level) = o.level.as_ref().filter(|l| **l != saved.form.level) {
            return Err(format!(
                "the saved stage is {}, not {level}; use a new --state-dir",
                saved.form.words()
            ));
        }
        (o.context, o.sessions, o.drafts, o.machines) =
            (saved.context, saved.sessions, saved.drafts, saved.machines);
        o.validate_workload()?;
        let (layers, _, _) = model_of(&o, &describe_dir)?;
        o.form = saved.form.clone();
        if saved.range[0] >= saved.range[1]
            || saved.range[1] > layers
            || !(1..stages_of(saved.machines)).contains(&(saved.index as usize))
        {
            return Err("saved split is outside this model; use a new --state-dir".into());
        }
        println!("Starlings, the saved stage:");
        summary(&o, layers)?;
        println!(
            "  layers   {}..{} on GPU 0, at {}, level {}",
            saved.range[0],
            saved.range[1],
            saved.host,
            saved.form.words()
        );
        confirm("Serve the saved stage again?", o.yes)?;
        return serve(&o, state, &worker, &saved, layers, stop_flag()?);
    }
    // (#1316: the model files were read above, before the code is asked for: its five minutes go
    // to joining, not to reading)
    let code: JoinCode = decode(&read_line(
        "This machine's model files are read. Paste the join code from the first machine (it \
         is good for five minutes from when the first machine made it): ",
    )?)?;
    let release = engine_release(&o.engine)?;
    same_release(&release, &code.release)?;
    (o.context, o.sessions, o.drafts, o.machines) =
        (code.context, code.sessions, code.drafts, code.machines);
    o.validate_workload()?;
    let stages = stages_of(o.machines);
    let index = code.index as usize;
    if o.machines < 2 || !(1..stages).contains(&index) {
        return Err("not a code from the other machine".into());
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
    let invitation_value = unpack(code.invitation)?;
    let cluster = cluster_check(&invitation_value);
    let invitation = write(state, "invitation.json", &invitation_value)?;
    let endpoint = Invitation::load(&private(state)?, "invitation.json")
        .map_err(|e| format!("invitation: {e:?}"))?
        .endpoint();
    let host = o.host.map_or_else(|| address_toward(endpoint), Ok)?;
    let (layers, boundary, device) = model_of(&o, &describe_dir)?;
    let me = gpus(&device)?.swap_remove(0);
    println!(
        "Starlings: this machine joins the cluster at {endpoint} as machine {} of {}",
        index + 1,
        o.machines
    );
    println!("  cluster check {cluster} (the first machine shows it; it must be the same)");
    summary(&o, layers)?;
    println!(
        "  GPU 0    {}, {} of {} free; context {}, {} session(s), {} drafts",
        me.gpu,
        gib(me.free),
        gib(me.total),
        o.context,
        o.sessions,
        o.drafts
    );
    confirm("Join this cluster?", o.yes)?;
    // An earlier attempt that never joined left only its unapproved key.
    if worker.exists() {
        fs::remove_dir_all(&worker).map_err(|e| e.to_string())?;
    }
    let prepared = cli(
        &worker,
        &["cluster", "prepare", &invitation.to_string_lossy()],
    )?;
    let (node, fingerprint) = (
        field(&prepared, "node=")?,
        field(&prepared, "fingerprint=")?,
    );
    let engine =
        starlings_adapters::service::executable_digest(&o.engine).map_err(|e| format!("{e:?}"))?;
    let approval = encode(&ApprovalCode {
        node: node.clone(),
        fingerprint: fingerprint.clone(),
        host,
        engine,
        manifest: o.model_files.clone(),
        index: index as u32,
        member: me.clone(),
        boundary: boundary.clone(),
        release,
        files: o.files.clone(),
        listing: crate::model_files::listing(&o.assets),
    })?;
    println!("\nPaste this on the first machine:\n\n{approval}\n");
    println!(
        "It then asks for this check; type it there: {}\n",
        check(&format!("{node} {fingerprint}"))
    );
    // (#1192: said with its time: this machine asks again by itself, a busy first machine included)
    println!("Waiting for its approval: this machine asks again by itself for up to 5 minutes...");
    let stop = stop_flag()?;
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
    // Every machine's numbers, from the first machine once all are approved; this machine asks
    // its own engine for the plan of them.
    println!(
        "Approved. Waiting for the plan, which the first machine sends once all are approved..."
    );
    let plan = await_plan(&worker, 0, &stop)?;
    if plan.members.len() != stages
        || plan.ranges.len() != stages
        || !plan.nodes.iter().all(|n| node_name(n))
        || plan.nodes.len() != stages
        || plan.hosts.len() != stages
        || plan.nodes[index] != node
        || plan.members[index] != me
        || plan.hosts[index] != host
    {
        return Err("the plan is not of this cluster or this machine".into());
    }
    for (k, m) in plan.members.iter().enumerate() {
        m.validate()
            .map_err(|e| format!("machine {} ({}): {e}", k + 1, plan.hosts[k]))?;
        same_kind(
            m,
            &plan.boundary,
            &format!("machine {} ({})", k + 1, plan.hosts[k]),
        )?;
    }
    same_boundary(
        &plan.boundary,
        &boundary,
        (
            &format!("machine 1 ({})", plan.hosts[0]),
            &format!("this machine ({host})"),
        ),
    )?;
    let environment: BTreeMap<String, String> = o
        .gpu_lib
        .iter()
        .map(|l| ("GLYD_GPU_LIB".to_owned(), l.to_string_lossy().into_owned()))
        .collect();
    // (the first machine's level: this one plans at it, and loads no other)
    if let Some(level) = o.level.as_ref().filter(|l| **l != plan.form.level) {
        return Err(format!(
            "machine 1 ({}) plans {}; this machine was started with --model ...:{level}",
            plan.hosts[0],
            plan.form.words()
        ));
    }
    let plan_dir = state.join("plan");
    PrivateDir::ensure(&plan_dir).map_err(|e| format!("{}: {e:?}", plan_dir.display()))?;
    let planned = cluster_plan::plan(
        &o.engine,
        &environment,
        &o.model,
        Some(&plan.form.level),
        &plan.members,
        o.context,
        o.sessions,
        layers,
        &plan_dir,
    )?;
    let places: Vec<String> = plan
        .hosts
        .iter()
        .enumerate()
        .map(|(k, h)| {
            if k == index {
                format!("this machine ({h})")
            } else {
                h.to_string()
            }
        })
        .collect();
    if planned.form != plan.form {
        return Err(format!(
            "machine 1 ({}) plans {}, and this machine's engine plans {} for the same machines",
            plan.hosts[0],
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
            "machine 1 ({}) planned layers {} for the stages, and this machine's engine plans {} \
             for the same machines: the plan was changed on its way, or the engines plan \
             otherwise",
            plan.hosts[0],
            words(&plan.ranges),
            words(&planned.ranges)
        ));
    }
    o.form = planned.form.clone();
    check_form(&o, &describe_dir)?;
    let check = plan_check(&planned.form, &planned.ranges, &plan.hosts, &o.model_files)?;
    println!("The plan:");
    print_plan(&planned, &plan.members, &places);
    println!(
        "  plan check {} (the first machine shows it)",
        short(&check)
    );
    print_ports(&plan.hosts, o.sessions);
    // (#1310: where this stage's requests connect: the next stage's data listeners, at the ports
    // the stage's place gives. The last stage's next is the first machine's, whose address is
    // the one this machine enrolled with; any other is refused before anything is tried.)
    let next = (index + 1) % stages;
    if next == 0 && plan.hosts[0] != endpoint.ip() {
        return Err(format!(
            "the plan names {} as the first machine, which this machine joined at {}: it is not \
             this cluster's plan",
            plan.hosts[0],
            endpoint.ip()
        ));
    }
    let reach = (0..o.sessions as u16)
        .map(|s| SocketAddr::from((plan.hosts[next], stage_port(next) + 1 + s)))
        .collect();
    let range = planned.ranges[index];
    confirm(
        &format!("Serve layers {}..{} here?", range[0], range[1]),
        o.yes,
    )?;
    let saved = SavedJoin {
        range,
        index: index as u32,
        machines: o.machines,
        bytes: planned.bytes[index],
        limit: me.free,
        host,
        context: o.context,
        sessions: o.sessions,
        drafts: o.drafts,
        manifest: o.model_files.clone(),
        form: o.form.clone(),
        plan: Some(check),
        reach,
    };
    write(state, "join.json", &saved)?;
    serve(&o, state, &worker, &saved, layers, stop)
}
fn serve(
    o: &Options,
    state: &Path,
    worker: &Path,
    saved: &SavedJoin,
    layers: u32,
    stop: Arc<AtomicBool>,
) -> Result<()> {
    let [start, end] = saved.range;
    let (mut stage, _) = local_stage(
        o,
        layers,
        saved.range,
        (saved.limit, saved.bytes),
        (saved.host, saved.host, stage_port(saved.index as usize), 0),
        &state.join("describe"),
        saved.plan.as_ref(),
    )?;
    stage.reach = saved.reach.clone();
    let mut daemons = Daemons(Vec::new());
    // (#1316: as `up`'s stages: the stamps of the files read, for the stage's daemon and the next
    // `join`)
    let seal = |dir: &Path| {
        crate::model_files::write_seal(dir, &o.model, &o.model_files, &o.seal, o.verify_files)
    };
    let _ = seal(state);
    seal(worker)?;
    launch(
        &mut daemons,
        worker,
        "--stage",
        &stage,
        |d| stage.validate(d),
        &[],
    )?;
    println!("Loading layers {start}..{end}...");
    let mut failed = None;
    wait(&stop, Duration::from_secs(900), "loading", || {
        stage_ready(worker).unwrap_or_else(|e| {
            failed = Some(e);
            true
        })
    })?;
    if let Some(error) = failed {
        return Err(format!(
            "layers {start}..{end} did not load on this GPU (the plan gives them about {} of it): \
             {error}",
            gib(saved.bytes)
        ));
    }
    println!("READY: serving layers {start}..{end}. Ctrl-C stops.");
    daemons.supervise(&stop)
}

#[cfg(test)]
mod tests {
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
            super::ports(&hosts[..2], 2),
            [
                "machine 1 (10.0.0.4): TCP 9741 from every other machine (the cluster), \
                 9761-9762 from machine 2 (10.0.0.5) (stage 0's data)",
                "machine 2 (10.0.0.5): TCP 9770 from machine 1 (10.0.0.4) (requests), 9771-9772 \
                 from machine 1 (10.0.0.4) (stage 1's data)",
            ]
        );
        let three = super::ports(&hosts, 1);
        assert!(three[0].ends_with("9761 from machine 3 (10.0.0.6) (stage 0's data)"));
        assert_eq!(
            three[2],
            "machine 3 (10.0.0.6): TCP 9780 from machine 1 (10.0.0.4) (requests), 9781 from \
             machine 2 (10.0.0.5) (stage 2's data)"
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

    fn options() -> Options {
        Options {
            model: PathBuf::from("/model"),
            engine: PathBuf::from("/engine"),
            gpu_lib: None,
            machines: 1,
            host: None,
            context: 4096,
            sessions: 1,
            drafts: 7,
            yes: true,
            model_files: starlings_protocol::byte_digest(b"checkpoint"),
            assets: Default::default(),
            seal: Default::default(),
            verify_files: false,
            level: None,
            files: "a release of 1 weight file (0.0 GB)".into(),
            form: cluster_plan::Form::default(),
        }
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
        };
        saved.validate(&o, 2, 2, host).unwrap();
        // (the saved level is the one named, or none is named)
        o.level = Some("linnet".into());
        saved.validate(&o, 2, 2, host).unwrap();
        o.level = Some("kestrel".into());
        assert!(saved.validate(&o, 2, 2, host).is_err());
        o.level = None;
        // (a record of before levels: penguin as the engine chose, as it ran then)
        let mut before = serde_json::to_value(&saved).unwrap();
        before.as_object_mut().unwrap().remove("form");
        let before: SavedUp = serde_json::from_value(before).unwrap();
        assert_eq!(before.form, cluster_plan::Form::default());
        assert!(saved.validate(&o, 1, 2, host).is_err());
        assert!(saved.validate(&o, 3, 2, host).is_err());
        assert!(saved.validate(&o, 2, 1, host).is_err());
        for (key, value) in [
            (
                "manifest",
                serde_json::json!(starlings_protocol::byte_digest(b"changed")),
            ),
            ("machines", serde_json::json!(2)),
            ("context", serde_json::json!(2048)),
            ("sessions", serde_json::json!(2)),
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
        ] {
            let mut record = serde_json::to_value(&saved).unwrap();
            record[key] = value;
            assert!(
                !serde_json::from_value::<SavedUp>(record)
                    .is_ok_and(|s| s.validate(&o, 2, 2, host).is_ok()),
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
            ..saved
        };
        three.validate(&o, 4, 2, host).unwrap();
        assert!(three.validate(&o, 5, 2, host).is_err());
        let mut short = serde_json::to_value(&three).unwrap();
        short["peers"] = serde_json::json!([]);
        assert!(
            serde_json::from_value::<SavedUp>(short)
                .unwrap()
                .validate(&o, 4, 2, host)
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
        assert!(super::same_boundary(&b, &b, ("a", "b")).is_ok());
        let e = super::boundary_of(&described(16), dir.path()).unwrap_err();
        assert!(e.contains("16") && e.contains("hidden size of 8"), "{e}");
        let other = super::boundary_of(&described(16), Path::new("/nonexistent")).unwrap();
        let e = super::same_boundary(&b, &other, ("machine 1 (10.0.0.1)", "machine 2 (10.0.0.2)"))
            .unwrap_err();
        assert!(
            e.contains("machine 1 (10.0.0.1)") && e.contains("machine 2 (10.0.0.2)"),
            "{e}"
        );
    }

    #[test]
    fn invalid_workloads_are_refused_before_fetch_or_engine_launch() {
        for args in [
            ["--sessions", "0"],
            ["--sessions", "3"],
            ["--ctx", "0"],
            ["--ctx", "31"],
            ["--drafts", "8"],
            ["--drafts", "4294967295"],
        ] {
            let args = ["--model", "org/model", args[0], args[1]].map(OsString::from);
            assert!(
                Options::parse_in(&args, None)
                    .err()
                    .unwrap()
                    .contains("invalid context")
            );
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
            ));
            p
        };
        let place = "machine 3 (10.0.0.3)";
        let ours = (&check, [6, 8], &wren);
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
