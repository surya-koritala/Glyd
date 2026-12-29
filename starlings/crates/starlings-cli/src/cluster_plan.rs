//! The cluster's plan, from the engine's own planner (#200). Each member reports its GPU (name,
//! compute capability, memory in all and free) and the computer's free memory; the members are
//! written as one made-up machine of one GPU each, which do not reach each other directly, and
//! the approved engine is asked `fit MODEL --machine FILE --json`. Its stages (`spread.cuts`, one
//! GPU each) are the members' layers, at the level it plans (the one named, else the best that
//! fits the members together; hummingbird only where named, and then refused: a stage does not
//! load it). Where the GPUs do not hold a mixture's experts, each member keeps those of its own
//! layers in its computer's memory (`Form::kept`, #194). A plan the cluster cannot run is refused
//! in words: whole layers kept in the computer's memory, one layer split across GPUs, or a plan
//! that leaves a member out.
//!
//! A Mac is a member as its engine describes its Apple GPU (the Metal backend's view): its name,
//! its memory the computer's, and Metal's working-set limit as the GPU's memory in all, what a
//! stage may take now within it as its free memory. A cluster of Macs is planned with them; a mix
//! of Macs and NVIDIA machines is refused in words (`machine`) until stages of the two are proven
//! together.
//!
//! A member's numbers are untrusted input: each is bounded before it reaches the planner (the
//! fuzzer once overflowed the planner with an absurd free memory). A member that overstates its
//! memory gets a larger share; its own stage then fails to load, which `up` says by name.
use std::{
    path::Path,
    process::{Command, Stdio},
};

type Result<T> = std::result::Result<T, String>;

const GIB: u64 = 1 << 30;
/// The most a member's GPU may report, in all or free: 1 TiB (no GPU has half of it).
pub const MAX_GPU_BYTES: u64 = 1 << 40;
/// The least a member's GPU may report in all: 1 GiB.
pub const MIN_GPU_BYTES: u64 = GIB;
/// The most a member's computer may report free: 64 TiB.
pub const MAX_RAM_BYTES: u64 = 1 << 46;
/// The most a GPU is taken to read its memory at, in MB a second (100 TB a second).
pub const MAX_READS: u32 = 100_000_000;
/// Members of one cluster plan: one stage each (the pipeline's `MAX_STAGES`).
pub const MAX_MEMBERS: usize = crate::pipeline::MAX_STAGES;
/// The most of the engine's answer read.
const MAX_ANSWER: usize = 4 << 20;

/// The maker of a member's GPU, which says the backend its stage runs on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Vendor {
    /// CUDA (the dynamic engine).
    #[default]
    Nvidia,
    /// A Mac's Apple GPU (the Metal backend).
    Apple,
}

impl Vendor {
    /// The machine description's word (`glyd-engine fit --machine FILE`).
    pub fn word(self) -> &'static str {
        match self {
            Vendor::Nvidia => "nvidia",
            Vendor::Apple => "apple",
        }
    }
}

/// One member as it reports itself: its GPU and its computer's free memory, in bytes. An Apple
/// GPU's `total` is Metal's working-set limit (the most a program should keep on it), its `free`
/// what a stage may take now within it, `unified` its memory the computer's; its `cc` is [0, 0].
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub gpu: String,
    pub cc: [u32; 2],
    pub total: u64,
    pub free: u64,
    pub ram: u64,
    // (absent from a member of a release before them: an NVIDIA GPU with its own memory)
    #[serde(default)]
    pub vendor: Vendor,
    #[serde(default)]
    pub unified: bool,
    /// What its engine measured the GPU to read its memory at, in MB a second; 0 where it was not
    /// measured. The plan gives a faster machine more layers (#200).
    #[serde(default)]
    pub reads: u32,
}

impl Member {
    /// The numbers within the bounds the planner is given: a GPU name of 1 to 64 printable
    /// characters, a compute capability below 100.0, 1 GiB to 1 TiB in all, at most that free,
    /// and at most 64 TiB of the computer's memory free.
    pub fn validate(&self) -> Result<()> {
        let name = !self.gpu.is_empty()
            && self.gpu.len() <= 64
            && self.gpu.bytes().all(|b| b == b' ' || b.is_ascii_graphic());
        // (an Apple GPU's memory is the computer's, and it has no compute capability; an NVIDIA
        // GPU's memory is its own)
        let kind = match self.vendor {
            Vendor::Apple => self.unified && self.cc == [0, 0],
            Vendor::Nvidia => !self.unified,
        };
        if !name
            || !kind
            || self.cc.iter().any(|&c| c > 99)
            || !(MIN_GPU_BYTES..=MAX_GPU_BYTES).contains(&self.total)
            || self.free > self.total
            || self.ram > MAX_RAM_BYTES
            || self.reads > MAX_READS
        {
            return Err(format!(
                "a machine reports numbers outside what a GPU has ({}, {} of {} free): not planned",
                self.gpu.escape_default(),
                gib(self.free),
                gib(self.total)
            ));
        }
        Ok(())
    }
}

/// Bytes as GiB, to a tenth.
pub fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

/// The made-up machine of the members, in order: one GPU each, no peer access between them, and
/// the least free computer memory of any (`glyd-engine fit --machine FILE`'s description).
pub fn machine(members: &[Member]) -> Result<serde_json::Value> {
    if !(2..=MAX_MEMBERS).contains(&members.len()) {
        return Err(format!(
            "a cluster plan is of 2 to {MAX_MEMBERS} machines, not {}",
            members.len()
        ));
    }
    for m in members {
        m.validate()?;
    }
    let g = |b: u64| b as f64 / GIB as f64;
    // (the least computer free memory of any member, for what the planner counts of the
    // machine as one; and each member's own beside its GPU, #1316: a Mac's GPU memory is its own
    // computer's, and the least for all gave unequal Macs equal shares)
    let ram = members.iter().map(|m| m.ram).min().unwrap_or(0);
    Ok(serde_json::json!({
        "name": "glyd cluster",
        "peer": false,
        "ram_free_gib": g(ram),
        "gpus": members.iter().map(|m| serde_json::json!({
            "name": m.gpu, "vendor": m.vendor.word(), "cc": m.cc, "total_gib": g(m.total),
            "free_gib": g(m.free), "cublas": m.vendor == Vendor::Nvidia, "unified": m.unified,
            "ram_free_gib": g(m.ram),
            "stream_gbs": (m.reads > 0).then(|| f64::from(m.reads) / 1000.0),
        })).collect::<Vec<_>>(),
    }))
}

/// The plan the cluster runs: each member's layers, in member order, and what the engine plans
/// each to hold on its GPU (its layers' weights and their share of the context: the engine's own
/// work and reserve come on top, within the GPU's free memory).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub ranges: Vec<[u32; 2]>,
    pub bytes: Vec<u64>,
    /// The form every stage loads the weights in.
    pub form: Form,
    /// The sessions every stage holds at once.
    pub sessions: u32,
}

/// How many sessions a plan is to hold at once, each with its own keys and values on every stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sessions {
    /// This many, or the plan is refused with the number that does fit.
    Exactly(u32),
    /// As many as fit, this many at most: at the level and the context one session is planned at,
    /// which are not lowered for more of them (#200).
    UpTo(u32),
}

/// The sessions a cluster holds where none are named, if they fit.
pub const DEFAULT_SESSIONS: u32 = 8;

/// Why `:hummingbird` is not planned: its experts come from a calibration a stage does not load.
const NO_HUMMINGBIRD: &str =
    "hummingbird is not served across machines: a stage loads penguin, kestrel, linnet or wren";

/// The levels a stage loads, as `--model NAME:LEVEL` names them.
pub const LEVELS: [&str; 4] = ["penguin", "kestrel", "linnet", "wren"];

/// The form a plan holds the weights in, which every stage loads (the engine's `rangeworker
/// --layout L [--fp8-coded]`) and every machine compares: the level, its layout (`i6`, `i5`,
/// `i4`; penguin's `mma`, or `mma12` where the plan holds bf16 matrices 12-bit), and whether an
/// FP8 release's matrices are held coded (penguin's, where only that fits).
///
/// A form read from a pasted code or a saved record is one `Form::of` makes, or none: the level
/// one of `LEVELS`, the layout the one of that level, as the record is parsed.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "FormRecord")]
pub struct Form {
    pub level: String,
    pub layout: String,
    #[serde(default)]
    pub fp8_coded: bool,
    /// The prompt chunk every stage reads a prompt in (#1440): the one the engine's plan gives
    /// the model, which is what one card's `glyd serve` reads it in, so that a prompt longer
    /// than a chunk is the same passes here as there. 0 (a record before it, or a plan whose
    /// chunk does not fit the context): `DEFAULT_CHUNK`. Read through `chunk()`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub chunk: u32,
    /// Each stage's experts, in stage order, where the plan keeps a mixture's experts in every
    /// machine's own memory (#194): empty, as in a record before it, where each GPU holds its
    /// layers' experts whole. Read through `kept(stage)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept: Vec<Kept>,
    /// Every stage hands on the residual alone (the engine's `rangeworker --boundary residual`),
    /// as a Mac's always does: a cluster of Macs and NVIDIA machines, whose own stages hand on
    /// the residual and what the next layer adds to it (#200).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub residual: bool,
}

/// Whether the machines are Macs and NVIDIA ones, whose stages must hand each other one form of
/// the model's activations (`Form::residual`).
pub fn mixed(members: &[Member]) -> bool {
    members.iter().any(|m| m.vendor != members[0].vendor)
}

/// What a stage keeps of a mixture's experts in its computer's memory (the engine's
/// `rangeworker --places N --host-bytes B`): how many of a layer's have a place on its GPU, and
/// the bytes of all of its layers' in the computer's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kept {
    pub places: u32,
    pub host_bytes: u64,
}

impl Kept {
    /// Within what a stage is started with: a place or more, of at most as many experts as a
    /// layer of any model has, and no more bytes than a computer has (none: a stage whose layers
    /// have no experts).
    pub fn valid(&self) -> bool {
        (1..=MAX_PLACES).contains(&self.places) && self.host_bytes <= MAX_RAM_BYTES
    }
}

/// The most experts of a layer that a plan may give places on a GPU.
const MAX_PLACES: u32 = 1 << 16;

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// The prompt chunk of a cluster whose plan names none, and the largest one a plan may name (a
/// chunk's rows cross between machines in one frame: 2,048 rows of any width the engine runs
/// are well inside a frame's 64 MiB).
pub const DEFAULT_CHUNK: u32 = 32;
pub const MAX_CHUNK: u32 = 2048;

/// A form as a code or record carries it, before it is checked (`Form`'s `TryFrom`).
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FormRecord {
    level: String,
    layout: String,
    #[serde(default)]
    fp8_coded: bool,
    #[serde(default)]
    chunk: u32,
    #[serde(default)]
    kept: Vec<Kept>,
    #[serde(default)]
    residual: bool,
}

impl TryFrom<FormRecord> for Form {
    type Error = String;
    /// Only a form `Form::of` makes (or the default of a record before levels); the words name
    /// nothing of what came.
    fn try_from(r: FormRecord) -> Result<Self> {
        if r.level == "penguin"
            && r.layout.is_empty()
            && !r.fp8_coded
            && r.chunk == 0
            && r.kept.is_empty()
            && !r.residual
        {
            return Ok(Self::default());
        }
        let refused = || "a level and form no stage loads".to_string();
        if !LEVELS.contains(&r.level.as_str()) {
            return Err(refused());
        }
        let mut form =
            Self::of(&r.level, r.layout == "mma12", r.fp8_coded).map_err(|_| refused())?;
        if form.layout != r.layout || form.fp8_coded != r.fp8_coded || r.chunk > MAX_CHUNK {
            return Err(refused());
        }
        if r.kept.len() > MAX_MEMBERS || !r.kept.iter().all(Kept::valid) {
            return Err(refused());
        }
        form.chunk = r.chunk;
        form.kept = r.kept;
        form.residual = r.residual;
        Ok(form)
    }
}

/// A character that a terminal obeys, or that turns the order of what stands beside it.
pub fn is_obeyed(c: char) -> bool {
    let turns = ['\u{61c}', '\u{200e}', '\u{200f}'].contains(&c);
    c.is_control() || turns || matches!(c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}
/// A reason in words, for another machine or the screen: one line of at most `most` bytes, with
/// nothing in it that writes to a terminal.
pub fn line(why: &str, most: usize) -> String {
    let mut out = String::new();
    for c in why.chars() {
        let c = if is_obeyed(c) { ' ' } else { c };
        if out.len() + c.len_utf8() > most {
            break;
        }
        out.push(c);
    }
    out
}
/// Whether `why`, from another machine, is such a line.
pub fn is_line(why: &str, most: usize) -> bool {
    why.len() <= most && !why.contains(is_obeyed)
}
/// Text that came from another machine, a pasted code or an engine, as it is printed: at most
/// `most` characters, each control or non-ASCII character escaped.
pub fn shown(text: &str, most: usize) -> String {
    text.chars()
        .take(most)
        .flat_map(char::escape_default)
        .collect()
}

impl Default for Form {
    /// Penguin as the loader chooses it (the records of a cluster before levels).
    fn default() -> Self {
        Self {
            level: "penguin".into(),
            layout: String::new(),
            fp8_coded: false,
            chunk: 0,
            kept: Vec::new(),
            residual: false,
        }
    }
}

impl Form {
    /// The form of a plan at `level` (`twelve`: penguin's bf16 matrices 12-bit; `coded`: an FP8
    /// release's matrices coded), or why a stage does not load it.
    pub fn of(level: &str, twelve: bool, coded: bool) -> Result<Self> {
        let layout = match level {
            "penguin" if twelve => "mma12",
            "penguin" => "mma",
            "kestrel" => "i6",
            "linnet" => "i5",
            "wren" => "i4",
            "hummingbird" => {
                return Err(NO_HUMMINGBIRD.into());
            }
            other => {
                return Err(format!(
                    "the engine plans a level glyd cluster does not know ({})",
                    shown(other, 40)
                ));
            }
        };
        Ok(Self {
            level: level.into(),
            layout: layout.into(),
            fp8_coded: coded && level == "penguin",
            chunk: 0,
            kept: Vec::new(),
            residual: false,
        })
    }

    /// The prompt chunk every stage reads a prompt in.
    pub fn chunk(&self) -> u32 {
        if self.chunk == 0 {
            DEFAULT_CHUNK
        } else {
            self.chunk
        }
    }

    /// The form with the engine's own prompt chunk for this plan (`engine`: its plan's `chunk`),
    /// where a cluster of `context` tokens takes it: at most `MAX_CHUNK` rows a pass, and a
    /// chunk and the longest answer (a quarter of the context, 1,024 at most: `up`'s rule)
    /// within the context. Otherwise the default chunk, as before.
    pub fn with_chunk(mut self, engine: u64, context: u32) -> Self {
        let chunk = engine.min(u64::from(MAX_CHUNK)) as u32;
        let answer = 1024.min(context / 4);
        self.chunk = if chunk > DEFAULT_CHUNK && chunk.saturating_add(answer) <= context {
            chunk
        } else {
            0
        };
        self
    }

    /// What stage `k` keeps of its experts in its computer's memory; None where its GPU holds
    /// them all.
    pub fn kept(&self, k: usize) -> Option<Kept> {
        self.kept.get(k).copied()
    }

    /// The form as a person reads it: the level and what it holds.
    pub fn words(&self) -> String {
        let held = match self.layout.as_str() {
            "i6" => "six-bit codes",
            "i5" => "five-bit codes",
            "i4" => "four-bit codes",
            "mma12" => "lossless, bf16 matrices in the 12-bit layout",
            "mma" => "lossless, coded",
            _ => "lossless",
        };
        let fp8 = if self.fp8_coded {
            "; FP8 matrices coded"
        } else {
            ""
        };
        let kept = if self.kept.is_empty() {
            ""
        } else {
            "; experts in each machine's memory"
        };
        let residual = if self.residual {
            "; one residual between Macs and NVIDIA machines"
        } else {
            ""
        };
        format!("{} ({held}{fp8}{kept}{residual})", self.level)
    }
}

/// `--model NAME[:LEVEL]`: the model and the level named, where one of `LEVELS` (or hummingbird,
/// refused) ends it; a name with another colon is all model.
pub fn level_tag(model: &str) -> Result<(&str, Option<&str>)> {
    match model.rsplit_once(':') {
        Some((name, "hummingbird")) if !name.is_empty() => Err(NO_HUMMINGBIRD.into()),
        Some((name, level)) if !name.is_empty() && LEVELS.contains(&level) => {
            Ok((name, Some(level)))
        }
        _ => Ok((model, None)),
    }
}

/// The engine's `fit` of `model` at `level` for the machine described in `file`.
fn fit(
    engine: &Path,
    model: &Path,
    level: Option<&str>,
    file: &Path,
    context: u32,
    users: u32,
) -> Command {
    let mut tagged = model.as_os_str().to_owned();
    if let Some(level) = level {
        tagged.push(format!(":{level}"));
    }
    let mut command = Command::new(engine);
    command
        .arg("fit")
        .arg(tagged)
        .arg("--machine")
        .arg(file)
        .args(["--json", "--context", &context.to_string()])
        .args(["--users", &users.to_string()]);
    command
}
/// A `fit`'s answer, and the words on its standard error.
fn answer(mut command: Command) -> Result<(serde_json::Value, String)> {
    let out = command
        .env("GLYD_NO_PROBE", "1")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("{} fit: {e}", command.get_program().display()))?;
    if out.stdout.len() > MAX_ANSWER {
        return Err("the engine's plan is too long to read".into());
    }
    let answer: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
    // (a refusal's words are on its standard error: its first lines)
    let said = String::from_utf8_lossy(&out.stderr[..out.stderr.len().min(4096)]).into_owned();
    Ok((answer, said))
}
/// Why no cluster is made for a model that one of the GPUs `gpus` holds.
pub fn fits_one(gpus: &str) -> String {
    format!(
        "the model fits one of these GPUs whole ({gpus}): serve it there with `glyd serve`; a \
         cluster is for a model no one machine holds"
    )
}
/// Whether the engine's answer puts the whole model on one GPU.
fn whole(answer: &serde_json::Value) -> bool {
    let spread = &answer["spread"];
    match spread.is_null() {
        true => !answer["placement_gpus"].is_null(),
        false => {
            spread["cuts"].as_array().is_some_and(Vec::is_empty)
                && spread["devices"].as_array().is_some_and(|d| d.len() == 1)
        }
    }
}
/// Whether the engine puts `model` whole on a GPU like `member`'s, asked as `plan` asks it, of
/// `machines` such machines. `model` may be a Hub name whose files are not here yet: the engine
/// then reads its description, with the user's own environment. Where it gives no answer, no.
#[allow(clippy::too_many_arguments)]
pub fn holds_whole(
    engine: &Path,
    environment: &std::collections::BTreeMap<String, String>,
    model: &Path,
    level: Option<&str>,
    member: &Member,
    machines: u32,
    context: u32,
    sessions: Sessions,
    dir: &Path,
) -> bool {
    let users = match sessions {
        Sessions::Exactly(sessions) => sessions,
        Sessions::UpTo(_) => 1,
    };
    let Ok(description) = machine(&vec![member.clone(); machines as usize]) else {
        return false;
    };
    let wrote = serde_json::to_vec_pretty(&description).is_ok_and(|bytes| {
        starlings_security::PrivateDir::open(dir)
            .and_then(|d| d.write_atomic_durable("one.json", &bytes))
            .is_ok()
    });
    let mut command = fit(engine, model, level, &dir.join("one.json"), context, users);
    // (offline is for the engine's stages: a name's description is asked of the Hub)
    let given = environment
        .iter()
        .filter(|(name, _)| *name != "GLYD_OFFLINE");
    command.envs(given);
    wrote && answer(command).is_ok_and(|(answer, _)| whole(&answer))
}

/// Asks the engine for the plan of `model` (of `layers` layers) at `level` (None: the best that
/// fits) over `members` (`context` tokens, as many `sessions` at once), writing the machine
/// description in `dir` (private).
#[allow(clippy::too_many_arguments)]
pub fn plan(
    engine: &Path,
    environment: &std::collections::BTreeMap<String, String>,
    model: &Path,
    level: Option<&str>,
    members: &[Member],
    context: u32,
    sessions: Sessions,
    layers: u32,
    dir: &Path,
) -> Result<Plan> {
    let description = machine(members)?;
    let bytes = serde_json::to_vec_pretty(&description).map_err(|e| e.to_string())?;
    starlings_security::PrivateDir::open(dir)
        .and_then(|d| d.write_atomic_durable("machine.json", &bytes))
        .map_err(|e| format!("{}: {e:?}", dir.display()))?;
    let file = dir.join("machine.json");
    let ask = |level: Option<&str>, context: u32, users: u32| {
        let mut command = fit(engine, model, level, &file, context, users);
        command.env_clear().envs(environment);
        for kept in ["PATH", "HOME"] {
            if let Some(value) = std::env::var_os(kept) {
                command.env(kept, value);
            }
        }
        answer(command)
    };
    plan_with(ask, level, members, context, sessions, layers)
}

/// `plan`'s reading of the engine's answers (`ask`: its `fit` at a level, a context and a number
/// of sessions).
fn plan_with(
    ask: impl Fn(Option<&str>, u32, u32) -> Result<(serde_json::Value, String)>,
    level: Option<&str>,
    members: &[Member],
    context: u32,
    sessions: Sessions,
    layers: u32,
) -> Result<Plan> {
    let planned = |level: Option<&str>, users: u32| {
        let (answer, said) = ask(level, context, users)?;
        let mut plan = read(&answer, &said, members, layers)?;
        // (#1440: the prompt chunk of the engine's own plan, which one card's `glyd serve` uses)
        plan.form = plan
            .form
            .with_chunk(answer["chunk"].as_u64().unwrap_or(0), context);
        plan.sessions = users;
        Ok::<_, String>((plan, answer))
    };
    let first = match sessions {
        Sessions::Exactly(sessions) => sessions,
        Sessions::UpTo(_) => 1,
    };
    // The plan of `users` sessions at a level, where every stage holds them and their inputs
    // (`up::stage_total`).
    let holding = |level: &str, users: u32| {
        let (plan, answer) = planned(Some(level), users).ok()?;
        let room =
            |(bytes, member): (&u64, &Member)| crate::up::stage_total(*bytes, users) <= member.free;
        (sessions_held(&answer, users).is_ok()
            && plan.form.level == level
            && plan.bytes.iter().zip(members).all(room))
        .then_some(plan)
    };
    let fit = |level: &str| {
        the_most(first.saturating_sub(1), |users| holding(level, users))
            .map_or(1, |plan| plan.sessions)
    };
    let (mut plan, answer) = match planned(level, first) {
        Ok(planned) => planned,
        // (the engine refuses so many sessions: the number that does fit is named)
        Err(words) if first > 1 => {
            let Ok((one, _)) = planned(level, 1) else {
                return Err(words);
            };
            let fit = fit(&one.form.level);
            return Err(format!(
                "{words}; {fit} of the {first} sessions asked fit these machines at {} \
                 (--sessions {fit})",
                one.form.words()
            ));
        }
        Err(words) => return Err(words),
    };
    let held = sessions_held(&answer, first);
    let named = plan.form.level.clone();
    match (held, sessions) {
        (Ok(()), Sessions::Exactly(_)) => {}
        (Ok(()), Sessions::UpTo(most)) => {
            if let Some(more) = the_most(most, |users| holding(&named, users)) {
                plan = more;
            }
        }
        (Err(None), _) => {
            return Err("the engine's plan does not say how many sessions it holds at once".into());
        }
        (Err(Some(_)), _) => {
            // (the engine's plan of too many sessions is one session's: the most that fit are
            // asked for)
            let fit = fit(&named);
            let words = format!(
                "the engine's plan holds {fit} session(s) at once at {} tokens of context, not \
                 the {first} asked: every session's keys and values do not fit beside the layers \
                 on these GPUs; start with --sessions {fit}, a shorter --ctx, or another machine",
                answer["context"].as_u64().unwrap_or(0)
            );
            // #1316: and the longest context at which the same level holds every session, where
            // there is one (the engine's own plan, asked again at shorter contexts). Only whether
            // the sessions are held is searched: at a short context the engine may plan the model
            // whole on one GPU, which is no cluster's plan but holds them (the third run: 8B at
            // kestrel, 128k, two sessions, was refused with no context named for that). The
            // context found is then planned as `up` will plan it, and named only where that plan
            // is taken.
            let holds = |context: u32| {
                ask(Some(&named), context, first).is_ok_and(|(answer, _)| {
                    (answer["spread"].is_object() || answer["placement_gpus"].is_object())
                        && sessions_held(&answer, first).is_ok()
                })
            };
            return Err(match longest(context, holds) {
                Some(fits) => match ask(Some(&named), fits, first)
                    .and_then(|(answer, said)| read(&answer, &said, members, layers))
                {
                    Ok(_) => format!(
                        "{words}; at {} the longest context that holds all {first} is {fits} \
                         tokens (--ctx {fits})",
                        plan.form.words()
                    ),
                    Err(why) => format!(
                        "{words}; at {} all {first} are held at {fits} tokens of context or \
                         fewer, where the engine's plan is not one this cluster runs: {why}",
                        plan.form.words()
                    ),
                },
                None => words,
            });
        }
    }
    match level {
        Some(named) if named != plan.form.level => Err(format!(
            "the engine plans {} where {} was named",
            plan.form.words(),
            shown(named, 16)
        )),
        _ => Ok(plan),
    }
}

/// The longest context below `context`, in steps of CONTEXT_STEP tokens, at which `holds`, where
/// any does (`holds` is taken to hold at every context below one where it holds): at most a
/// dozen asks.
pub fn longest(context: u32, holds: impl Fn(u32) -> bool) -> Option<u32> {
    // (low: the most steps known to hold; high: the least known not to, the first at or past
    // `context`, which does not)
    let mut high = context.saturating_sub(1) / CONTEXT_STEP + 1;
    if high <= 1 || !holds(CONTEXT_STEP) {
        return None;
    }
    let mut low = 1;
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if holds(mid * CONTEXT_STEP) {
            low = mid;
        } else {
            high = mid;
        }
    }
    Some(low * CONTEXT_STEP)
}
/// The step of `longest`'s contexts.
const CONTEXT_STEP: u32 = 1024;

/// The plan of the most sessions, 2 to `most`, that `holding` gives one for (it is taken to give
/// one for every number below one it does): `most` is asked for first, then at most four more.
fn the_most(most: u32, holding: impl Fn(u32) -> Option<Plan>) -> Option<Plan> {
    if most < 2 {
        return None;
    }
    if let Some(all) = holding(most) {
        return Some(all);
    }
    let (mut best, mut low, mut high) = (None, 1, most);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        match holding(mid) {
            Some(plan) => (best, low) = (Some(plan), mid),
            None => high = mid,
        }
    }
    best
}

/// That the engine's plan holds every session asked at once (its `users`): else how many it does,
/// where it says so. Each stage is started with all of them (`--sessions`), each its own keys and
/// values beside the stage's layers; where they do not all fit there, the planner plans fewer (a
/// lossy level's stages one sequence) and says so, and a stage started with more would run out of
/// GPU memory while it loads (#1316: the 8B at kestrel, 128k tokens, 2 sessions on two 24 GB
/// cards was planned at one session's 14.0 GiB and its first stage failed allocating the
/// second's). `plan_with` refuses it in words instead.
fn sessions_held(
    answer: &serde_json::Value,
    sessions: u32,
) -> std::result::Result<(), Option<u64>> {
    match answer["users"].as_u64() {
        Some(held) if held >= u64::from(sessions) => Ok(()),
        Some(held) if held > 0 => Err(Some(held)),
        _ => Err(None),
    }
}

/// How the words of the engine's planner begin where it has no plan.
pub const REFUSES: &str = "the engine's planner refuses it: ";
/// The engine's words for a plan it does not give (`said`: its standard error, else its JSON's
/// notes), escaped and cut short.
fn refusal(answer: &serde_json::Value, said: &str) -> String {
    let words = said
        .lines()
        .map(|l| l.trim().trim_start_matches("glyd:").trim())
        .filter(|l| !l.is_empty())
        .take(2)
        .collect::<Vec<_>>()
        .join(" ");
    let words = if words.is_empty() {
        answer["notes"][0].as_str().unwrap_or("").to_owned()
    } else {
        words
    };
    match words.chars().take(400).collect::<String>() {
        w if w.is_empty() => "the engine's planner gave no plan".into(),
        w => format!("{REFUSES}{}", w.escape_debug()),
    }
}

/// The plan of the engine's answer (`fit --json`; `said`, its standard error), or why the
/// cluster cannot run it.
pub fn read(
    answer: &serde_json::Value,
    said: &str,
    members: &[Member],
    layers: u32,
) -> Result<Plan> {
    let n = members.len();
    let p = answer;
    if !p.is_object() || (p["spread"].is_null() && p["placement_gpus"].is_null()) {
        return Err(refusal(answer, said));
    }
    let not_yet = |what: &str| {
        Err(format!(
            "the engine plans this model with {what}, which glyd cluster does not run across \
             machines yet; add a machine, or a GPU with more memory"
        ))
    };
    let spread = &p["spread"];
    if whole(answer) {
        let gpus: Vec<&str> = members.iter().map(|m| m.gpu.as_str()).collect();
        return Err(fits_one(&gpus.join(", ")));
    }
    if spread["across"] == true {
        return not_yet("every layer split across the GPUs");
    }
    if spread.get("dense_layers").is_some_and(|v| !v.is_null()) {
        return not_yet("whole layers kept in the computer's memory");
    }
    let mut form = Form::of(
        p["level"].as_str().unwrap_or_default(),
        spread["twelve"] == true,
        spread["coded"] == true,
    )?;
    let numbers = |v: &serde_json::Value| -> Option<Vec<u64>> {
        v.as_array()?
            .iter()
            .map(serde_json::Value::as_u64)
            .collect()
    };
    let cuts = numbers(&spread["cuts"]).ok_or("the engine's plan has no cuts")?;
    let devices = numbers(&spread["devices"]).ok_or("the engine's plan names no GPUs")?;
    if devices.len() < n || cuts.len() + 1 < n {
        return Err(format!(
            "the engine plans this model on {} of the {n} machines: start the cluster with \
             --machines {}",
            devices.len().max(1),
            devices.len().max(2)
        ));
    }
    if devices != (0..n as u64).collect::<Vec<_>>() || cuts.len() + 1 != n {
        return Err("the engine's plan does not give each machine one stage in order".into());
    }
    let bounds: Vec<u64> = std::iter::once(0)
        .chain(cuts)
        .chain([u64::from(layers)])
        .collect();
    if bounds.windows(2).any(|w| w[0] > w[1]) || bounds.last() != Some(&u64::from(layers)) {
        return Err(format!(
            "the engine's cuts are not within the model's {layers} layers"
        ));
    }
    // (a GPU the planner gives the embedding or the head alone: a stage serves layers)
    if let Some(k) = bounds.windows(2).position(|w| w[0] == w[1]) {
        return Err(format!(
            "the engine's plan leaves machine {} without layers of its own (its GPU holds only \
             the embedding or the head): give it more free memory, or start fewer machines",
            k + 1
        ));
    }
    let ranges: Vec<[u32; 2]> = bounds
        .windows(2)
        .map(|w| [w[0] as u32, w[1] as u32])
        .collect();
    form.kept = kept(p, members)?;
    // (Macs beside NVIDIA machines: what every stage hands the next is the engine's to say)
    form.residual = p["boundary"] == "residual";
    if form.residual != mixed(members) {
        return Err(
            "the engine's plan does not say what the stages of Macs and NVIDIA machines hand \
             each other: every machine needs the same Glyd build"
                .into(),
        );
    }
    // (what each GPU holds of the model: `placement_gpus.devices[].bytes`, its layers the cut's)
    let parts = p["placement_gpus"]["devices"].as_array();
    let bytes = (0..n)
        .map(|k| {
            let part = parts.and_then(|d| d.iter().find(|x| x["gpu"].as_u64() == Some(k as u64)));
            let held = part
                .and_then(|x| x["bytes"].as_u64())
                .filter(|&b| b > 0 && b <= members[k].free);
            let layers = part.map(|x| x["layers"].clone());
            match (held, layers) {
                (Some(b), Some(l)) if l == serde_json::json!([ranges[k]]) => Ok(b),
                _ => Err(format!(
                    "the engine's plan does not say what stage {k} holds"
                )),
            }
        })
        .collect::<Result<Vec<u64>>>()?;
    Ok(Plan {
        ranges,
        bytes,
        form,
        sessions: 1,
    })
}

/// What each stage keeps of a mixture's experts in its computer's memory, as the engine's plan
/// says (`spread.places`, `spread.host_per_stage`); none where it keeps none there. Refused where
/// the plan does not say it for every stage, or gives a machine more than its memory free: the
/// planner counts each machine's own (`machine()`'s `ram_free_gib` beside each GPU).
fn kept(p: &serde_json::Value, members: &[Member]) -> Result<Vec<Kept>> {
    let spread = &p["spread"];
    if p["experts"].is_null() && spread["host_bytes"].as_u64().unwrap_or(0) == 0 {
        return Ok(Vec::new());
    }
    let at = |field: &str, k: usize| spread[field][k].as_u64();
    let all = |field: &str| spread[field].as_array().map(Vec::len) == Some(members.len());
    if !all("places") || !all("host_per_stage") {
        return Err("the engine's plan keeps experts in the computer's memory and does not say how many of each machine's".into());
    }
    members
        .iter()
        .enumerate()
        .map(|(k, m)| {
            at("places", k)
                .and_then(|places| u32::try_from(places).ok())
                .zip(at("host_per_stage", k))
                .map(|(places, host_bytes)| Kept { places, host_bytes })
                .filter(|kept| kept.valid() && kept.host_bytes <= m.ram)
                .ok_or(format!(
                    "the engine's plan does not say what experts stage {k} keeps in its machine's memory, within what that machine has free"
                ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    /// #1440: a plan carries the engine's own prompt chunk where the cluster's context takes it,
    /// a record before it reads as the default chunk, and a chunk past the bound is no form.
    #[test]
    fn a_plans_form_carries_the_engines_prompt_chunk() {
        let form = Form::of("penguin", false, false).unwrap();
        assert_eq!((form.chunk, form.chunk()), (0, DEFAULT_CHUNK));
        // the engine's chunk, within the bound and the context
        assert_eq!(form.clone().with_chunk(2048, 65536).chunk(), 2048);
        assert_eq!(form.clone().with_chunk(8192, 65536).chunk(), MAX_CHUNK);
        assert_eq!(form.clone().with_chunk(512, 4096).chunk(), 512);
        // a context too short for a chunk and the longest answer: the default chunk
        assert_eq!(form.clone().with_chunk(2048, 2048).chunk(), DEFAULT_CHUNK);
        assert_eq!(form.clone().with_chunk(2048, 2729).chunk(), DEFAULT_CHUNK);
        assert_eq!(form.clone().with_chunk(2048, 2730).chunk(), 2048);
        // no chunk named by the engine, or one no larger than the default
        assert_eq!(form.clone().with_chunk(0, 65536).chunk, 0);
        assert_eq!(form.clone().with_chunk(32, 65536).chunk, 0);
        // a record: without a chunk as before it; with one, read back; past the bound, refused
        let json = |f: &Form| serde_json::to_string(f).unwrap();
        assert_eq!(
            json(&form),
            r#"{"level":"penguin","layout":"mma","fp8_coded":false}"#
        );
        let chunked = form.clone().with_chunk(2048, 65536);
        let back: Form = serde_json::from_str(&json(&chunked)).unwrap();
        assert_eq!(back, chunked);
        assert!(json(&chunked).contains(r#""chunk":2048"#));
        assert!(
            serde_json::from_str::<Form>(
                r#"{"level":"penguin","layout":"mma","fp8_coded":false,"chunk":4096}"#
            )
            .is_err()
        );
        let old: Form = serde_json::from_str(r#"{"level":"penguin","layout":"mma"}"#).unwrap();
        assert_eq!(old.chunk(), DEFAULT_CHUNK);
    }

    fn member(free_gib: u64) -> Member {
        Member {
            gpu: "NVIDIA L4".into(),
            cc: [8, 9],
            total: 24 * GIB,
            free: free_gib * GIB,
            ram: 64 * GIB,
            ..Member::default()
        }
    }

    /// A Mac as its engine describes it: an Apple M4 of 24 GiB, its working set 17.8 GiB.
    fn mac(free_gib: u64) -> Member {
        Member {
            gpu: "Apple M4".into(),
            cc: [0, 0],
            total: 19_069_665_280,
            free: free_gib * GIB,
            ram: 18 * GIB,
            vendor: Vendor::Apple,
            unified: true,
            reads: 0,
        }
    }

    /// What each machine measured its GPU to read its memory at reaches the planner (#200), and a
    /// machine that measured nothing says nothing; a rate past any GPU's is not planned with.
    #[test]
    fn a_machines_measured_rate_reaches_the_planner() {
        let fast = Member {
            reads: 955_250,
            ..member(20)
        };
        let m = machine(&[fast.clone(), member(20)]).unwrap();
        assert_eq!(m["gpus"][0]["stream_gbs"], 955.25);
        assert!(m["gpus"][1]["stream_gbs"].is_null());
        let liar = Member {
            reads: MAX_READS + 1,
            ..fast
        };
        assert!(liar.validate().is_err());
        // (a member of a release before it said)
        let mut old = serde_json::to_value(member(20)).unwrap();
        old.as_object_mut().unwrap().remove("reads");
        assert_eq!(serde_json::from_value::<Member>(old).unwrap(), member(20));
    }

    /// A cluster of Macs is described to the planner as Apple GPUs with their real numbers (the
    /// working set as the memory in all, what a stage may take as free, their memory the
    /// computer's, no cuBLAS), beside an NVIDIA machine too, each with its own computer's memory;
    /// an Apple GPU that says its memory is its own, or a compute capability, is not one; a
    /// member of a release before the vendor was said is an NVIDIA one.
    #[test]
    fn macs_are_apple_gpus_with_their_numbers_beside_nvidias_too() {
        let m = machine(&[mac(12), mac(10)]).unwrap();
        assert_eq!(m["gpus"][0]["vendor"], "apple");
        assert_eq!(m["gpus"][0]["unified"], true);
        assert_eq!(m["gpus"][0]["cublas"], false);
        assert_eq!(m["gpus"][0]["cc"], serde_json::json!([0, 0]));
        assert_eq!(m["gpus"][1]["free_gib"], 10.0);
        assert!((m["gpus"][0]["total_gib"].as_f64().unwrap() - 17.76).abs() < 0.01);
        let n = machine(&[member(20), member(20)]).unwrap();
        assert_eq!(
            (
                n["gpus"][0]["vendor"].as_str(),
                n["gpus"][0]["cublas"].as_bool()
            ),
            (Some("nvidia"), Some(true))
        );
        let both = machine(&[mac(10), member(20)]).unwrap();
        let kinds = |k: usize| {
            (
                both["gpus"][k]["vendor"].clone(),
                both["gpus"][k]["unified"].clone(),
            )
        };
        assert_eq!(kinds(0), ("apple".into(), true.into()));
        assert_eq!(kinds(1), ("nvidia".into(), false.into()));
        assert!(both["gpus"][0]["ram_free_gib"].is_number());
        assert!(mixed(&[mac(10), member(20)]) && !mixed(&[mac(12), mac(10)]));
        assert!(
            Member {
                unified: false,
                ..mac(10)
            }
            .validate()
            .is_err()
        );
        assert!(
            Member {
                cc: [8, 9],
                ..mac(10)
            }
            .validate()
            .is_err()
        );
        // (an NVIDIA GPU's memory is its own)
        assert!(
            Member {
                unified: true,
                ..member(20)
            }
            .validate()
            .is_err()
        );
        let old: Member = serde_json::from_str(
            r#"{"gpu":"NVIDIA L4","cc":[8,9],"total":25769803776,"free":1,"ram":1}"#,
        )
        .unwrap();
        assert_eq!((old.vendor, old.unified), (Vendor::Nvidia, false));
        assert!(
            serde_json::from_str::<Member>(
                r#"{"gpu":"x","cc":[0,0],"total":1,"free":1,"ram":1,"vendor":"amd"}"#
            )
            .is_err()
        );
    }

    /// A member's numbers are bounded before the planner sees them: an absurd free memory, a
    /// free past the total, a GPU of no memory, a name with control characters.
    #[test]
    fn a_members_numbers_are_bounded_before_the_planner() {
        assert!(member(20).validate().is_ok());
        let bad = [
            Member {
                free: u64::MAX,
                ..member(1)
            },
            Member {
                total: u64::MAX,
                free: u64::MAX,
                ..member(1)
            },
            Member {
                free: 25 * GIB,
                ..member(1)
            },
            Member {
                total: 0,
                free: 0,
                ..member(1)
            },
            Member {
                ram: u64::MAX,
                ..member(1)
            },
            Member {
                gpu: "x\u{1b}[2J".into(),
                ..member(1)
            },
            Member {
                gpu: String::new(),
                ..member(1)
            },
            Member {
                gpu: "g".repeat(65),
                ..member(1)
            },
            Member {
                cc: [100, 0],
                ..member(1)
            },
        ];
        for m in bad {
            let e = m.validate().unwrap_err();
            assert!(!e.contains('\u{1b}'), "{e}");
            assert!(machine(&[member(20), m]).is_err());
        }
        assert!(machine(&[member(20)]).is_err());
        assert!(machine(&vec![member(20); MAX_MEMBERS + 1]).is_err());
        let m = machine(&[
            member(20),
            Member {
                ram: 8 * GIB,
                ..member(10)
            },
        ])
        .unwrap();
        assert_eq!(m["peer"], false);
        assert_eq!(m["ram_free_gib"], 8.0);
        assert_eq!(m["gpus"][1]["free_gib"], 10.0);
        // (#1316: each member's own computer's free memory beside its GPU)
        assert_eq!(
            (
                m["gpus"][0]["ram_free_gib"].as_f64(),
                m["gpus"][1]["ram_free_gib"].as_f64()
            ),
            (Some(64.0), Some(8.0))
        );
        assert_eq!(m["gpus"].as_array().unwrap().len(), 2);
    }

    /// An answer of `fit --json` (its fields this reads), the GPUs holding `layers` and `bytes`.
    fn answer(spread: serde_json::Value) -> serde_json::Value {
        let cuts: Vec<u64> = spread["cuts"]
            .as_array()
            .map(|c| c.iter().filter_map(|c| c.as_u64()).collect())
            .unwrap_or_default();
        let bounds: Vec<u64> = std::iter::once(0).chain(cuts).chain([12]).collect();
        let devices: Vec<serde_json::Value> = bounds
            .windows(2)
            .enumerate()
            .map(|(k, w)| {
                serde_json::json!({"gpu": k, "holds": "stages", "layers": [[w[0], w[1]]],
                    "bytes": (5 - k as u64) * GIB})
            })
            .collect();
        serde_json::json!({"level": "penguin", "experts": null, "spread": spread,
            "placement_gpus": {"peer": false, "devices": devices}})
    }
    fn stages(cuts: &[u64]) -> serde_json::Value {
        serde_json::json!({"cuts": cuts, "devices": (0..=cuts.len()).collect::<Vec<_>>(),
            "across": false, "coded": false, "twelve": false, "host_bytes": 0})
    }

    /// #1316: a plan that holds fewer sessions than the stages are started with is refused before
    /// any stage loads (a stage whose sessions' keys and values the plan did not count runs out
    /// of GPU memory at load); one that holds them all, or more, is taken.
    /// #1316: a context that does not hold every session is refused with the longest that
    /// would (in steps of 1024 tokens, the engine asked about a dozen times at most), or none
    /// where not even the shortest step holds them.
    #[test]
    fn the_longest_context_that_holds_every_session_is_found() {
        let asked = std::cell::Cell::new(0);
        let asked = &asked;
        let up_to = |most: u32| {
            move |context: u32| {
                asked.set(asked.get() + 1);
                context <= most
            }
        };
        assert_eq!(longest(131_072, up_to(100_000)), Some(99_328));
        assert!(asked.get() <= 9, "{}", asked.get());
        assert_eq!(longest(131_072, up_to(1024)), Some(1024));
        assert_eq!(longest(131_072, up_to(130_048)), Some(130_048));
        assert_eq!(longest(131_072, up_to(1000)), None);
        assert_eq!(longest(2048, up_to(1500)), Some(1024));
        assert_eq!(
            longest(1024, up_to(4096)),
            None,
            "only contexts below the one asked"
        );
    }

    /// #1316, the third run: 8B at kestrel, 128k tokens, two sessions on two machines was refused
    /// with no context named. The engine plans that model whole on one GPU at a short context, so
    /// the search, which took only a cluster's plan as holding, found none. Now the sessions alone
    /// are searched, the context found is planned again, and the one named loads in the plan.
    #[test]
    fn the_longest_context_named_is_one_the_cluster_plans() {
        let two = [member(20), member(20)];
        // (whole on one GPU up to 16k; two stages holding both sessions up to 96k; above, one)
        let engine = |whole: u32, both: u32| {
            move |_: Option<&str>, context: u32, _: u32| {
                let mut a = if context <= whole {
                    answer(stages(&[]))
                } else {
                    answer(stages(&[6]))
                };
                a["users"] = (if context <= both { 2 } else { 1 }).into();
                a["context"] = context.into();
                Ok((a, String::new()))
            }
        };
        let e = plan_with(
            engine(16_384, 98_304),
            Some("penguin"),
            &two,
            131_072,
            Sessions::Exactly(2),
            12,
        )
        .unwrap_err();
        assert!(
            e.contains("holds 1 session(s) at once at 131072 tokens of context, not the 2 asked")
                && e.contains("the longest context that holds all 2 is 98304 tokens (--ctx 98304)"),
            "{e}"
        );
        // (the one named loads: the plan at it is the cluster's two stages, both sessions held)
        for level in [Some("penguin"), None] {
            let plan = plan_with(
                engine(16_384, 98_304),
                level,
                &two,
                98_304,
                Sessions::Exactly(2),
                12,
            )
            .unwrap();
            assert_eq!(plan.ranges, [[0, 6], [6, 12]]);
        }
        // (where every context that holds both is one the engine plans on one GPU, that is said)
        let e = plan_with(
            engine(16_384, 8_192),
            None,
            &two,
            131_072,
            Sessions::Exactly(2),
            12,
        )
        .unwrap_err();
        assert!(
            e.contains("all 2 are held at 8192 tokens of context or fewer")
                && e.contains("fits one of these GPUs"),
            "{e}"
        );
    }

    #[test]
    fn a_plan_that_holds_fewer_sessions_than_asked_is_refused() {
        let held = |users: u64| {
            let mut a = answer(stages(&[6]));
            a["users"] = users.into();
            a["context"] = 131_072.into();
            a
        };
        assert_eq!(sessions_held(&held(2), 2), Ok(()));
        assert_eq!(sessions_held(&held(2), 1), Ok(()));
        assert_eq!(sessions_held(&held(1), 2), Err(Some(1)));
        assert_eq!(sessions_held(&answer(stages(&[6])), 1), Err(None));
        let none = |_: Option<&str>, _: u32, _: u32| Ok((answer(stages(&[6])), String::new()));
        let two = [member(20), member(20)];
        let e = plan_with(none, None, &two, 4096, Sessions::Exactly(1), 12).unwrap_err();
        assert!(e.contains("does not say how many sessions"), "{e}");
    }

    /// #200: as many sessions as fit where none are named, at the level and the context of one
    /// session's plan, which more sessions never lower; a number named that does not fit is
    /// refused with the one that does.
    #[test]
    fn as_many_sessions_as_fit_at_the_level_of_one() {
        let asked = std::cell::RefCell::new(Vec::new());
        // (penguin for up to `lossless` sessions: more get a lower level where none is named, are
        // answered with one session's plan, or refused)
        let engine = |lossless: u32, refuses: bool| {
            let asked = &asked;
            move |level: Option<&str>, context: u32, users: u32| {
                asked.borrow_mut().push(users);
                let mut a = answer(stages(&[6]));
                (a["context"], a["users"]) = (context.into(), users.into());
                if users > lossless {
                    match level {
                        None => a["level"] = "kestrel".into(),
                        Some(_) if refuses => {
                            return Ok((serde_json::Value::Null, "glyd: no room".into()));
                        }
                        Some(_) => a["users"] = 1.into(),
                    }
                }
                Ok((a, String::new()))
            }
        };
        let two = [member(20), member(20)];
        let up_to = |lossless: u32, refuses: bool, most: u32| {
            let sessions = Sessions::UpTo(most);
            plan_with(engine(lossless, refuses), None, &two, 4096, sessions, 12).unwrap()
        };
        for refuses in [false, true] {
            for (lossless, most, holds) in [(16, 8, 8), (5, 8, 5), (7, 8, 7), (1, 8, 1), (3, 2, 2)]
            {
                asked.borrow_mut().clear();
                let plan = up_to(lossless, refuses, most);
                assert_eq!(
                    (plan.sessions, plan.form.level.as_str()),
                    (holds, "penguin")
                );
                assert!(asked.borrow().len() <= 5, "{:?}", asked.borrow());
            }
            let exactly = |level, sessions| {
                let sessions = Sessions::Exactly(sessions);
                plan_with(engine(5, refuses), level, &two, 4096, sessions, 12)
            };
            assert_eq!(exactly(Some("penguin"), 5).unwrap().sessions, 5);
            let e = exactly(Some("penguin"), 8).unwrap_err();
            assert!(e.contains("--sessions 5"), "{e}");
        }
        // (each session's own inputs count, beside the bytes the engine plans)
        let full = [member(6), member(6)];
        let plan = plan_with(engine(16, false), None, &full, 4096, Sessions::UpTo(8), 12).unwrap();
        assert_eq!(plan.sessions, 4);
    }

    /// #194: a mixture's experts in each machine's own memory: every stage's places and bytes are
    /// in the plan's form (so in its code, its records and its check), and a plan that does not say
    /// them for every machine, or gives one more than it has free, is refused.
    #[test]
    fn a_plan_keeps_each_stages_experts_in_its_own_machines_memory() {
        let three = [member(10), member(10), member(10)];
        let with = |places: serde_json::Value, host: serde_json::Value| {
            let mut a = answer(stages(&[3, 7]));
            a["experts"] = serde_json::json!({"places_per_layer": 8, "experts_per_layer": 256});
            a["spread"]["places"] = places;
            a["spread"]["host_bytes"] = (90 * GIB).into();
            a["spread"]["host_per_stage"] = host;
            read(&a, "", &three, 12)
        };
        let host = serde_json::json!([0, 40 * GIB, 50 * GIB]);
        let form = with(serde_json::json!([8, 9, 10]), host.clone())
            .unwrap()
            .form;
        assert_eq!(
            form.kept(1),
            Some(Kept {
                places: 9,
                host_bytes: 40 * GIB
            })
        );
        assert_eq!((form.kept(0).unwrap().host_bytes, form.kept(3)), (0, None));
        assert!(form.words().contains("experts in each machine's memory"));
        let text = serde_json::to_string(&form).unwrap();
        assert_eq!(serde_json::from_str::<Form>(&text).unwrap(), form);
        for (from, to) in [
            (r#""places":9"#, r#""places":0"#),
            ("42949672960", "18446744073709551615"),
        ] {
            assert!(text.contains(from), "{text}");
            assert!(serde_json::from_str::<Form>(&text.replace(from, to)).is_err());
        }
        // (a plan of no experts says nothing of them, as records before it)
        let none = read(&answer(stages(&[3, 7])), "", &three, 12).unwrap().form;
        assert!(none.kept.is_empty() && !serde_json::to_string(&none).unwrap().contains("kept"));
        // (64 GiB free on each machine)
        let e = with(
            serde_json::json!([8, 9, 10]),
            serde_json::json!([0, 0, 65 * GIB]),
        )
        .unwrap_err();
        assert!(e.contains("what experts stage 2 keeps"), "{e}");
        for (places, host) in [
            (serde_json::json!([8, 9]), host.clone()),
            (serde_json::json!([8, 9, 10]), serde_json::Value::Null),
        ] {
            let e = with(places, host).unwrap_err();
            assert!(e.contains("does not say how many of each machine's"), "{e}");
        }
        assert!(with(serde_json::json!([8, 0, 10]), host).is_err());
    }

    /// The engine's cuts are the members' layers; a plan the cluster does not run is refused in
    /// words.
    #[test]
    fn the_engines_cuts_are_the_stages_and_other_plans_are_refused() {
        let three = [member(10), member(10), member(10)];
        let plan = read(&answer(stages(&[3, 7])), "", &three, 12).unwrap();
        assert_eq!(plan.ranges, [[0, 3], [3, 7], [7, 12]]);
        assert_eq!(plan.bytes, [5 * GIB, 4 * GIB, 3 * GIB]);
        assert_eq!(
            (plan.form.level.as_str(), plan.form.layout.as_str()),
            ("penguin", "mma")
        );
        let refused = |a: serde_json::Value, said: &str, words: &str| {
            let e = read(&a, said, &three, 12).unwrap_err();
            assert!(e.contains(words), "{e}");
            assert!(!e.contains('\u{1b}'), "{e}");
        };
        // (no size for a stage, or one past its GPU's free memory, or of other layers)
        let mut bare = answer(stages(&[3, 7]));
        bare["placement_gpus"] = serde_json::Value::Null;
        refused(bare, "", "does not say what stage 0 holds");
        let mut big = answer(stages(&[3, 7]));
        big["placement_gpus"]["devices"][1]["bytes"] = (11 * GIB).into();
        refused(big, "", "does not say what stage 1 holds");
        let mut other = answer(stages(&[3, 7]));
        other["placement_gpus"]["devices"][2]["layers"] = serde_json::json!([[6, 12]]);
        refused(other, "", "does not say what stage 2 holds");
        // (the model whole on one GPU, as the engine says it)
        refused(answer(stages(&[])), "", "fits one of these GPUs");
        let mut whole = answer(stages(&[]));
        whole["spread"] = serde_json::Value::Null;
        refused(whole, "", "fits one of these GPUs");
        let mut s = stages(&[3, 7]);
        s["dense_layers"] = 2.into();
        refused(answer(s), "", "whole layers kept in the computer's memory");
        let mut s = stages(&[]);
        s["across"] = true.into();
        s["devices"] = serde_json::json!([0, 1, 2]);
        refused(answer(s), "", "split across the GPUs");
        let mut a = answer(stages(&[3, 7]));
        a["level"] = "hummingbird".into();
        refused(a, "", "hummingbird is not served across machines");
        let mut a = answer(stages(&[3, 7]));
        a["level"] = "\u{1b}[2Jowl".into();
        refused(a, "", "does not know");
        refused(answer(stages(&[6])), "", "on 2 of the 3 machines");
        refused(answer(stages(&[7, 3])), "", "within the model's 12 layers");
        refused(
            answer(stages(&[3, 12])),
            "",
            "leaves machine 3 without layers",
        );
        refused(
            answer(stages(&[0, 3])),
            "",
            "leaves machine 1 without layers",
        );
        refused(answer(stages(&[3, 13])), "", "within the model's 12 layers");
        let mut s = stages(&[3, 7]);
        s["devices"] = serde_json::json!([2, 1, 0]);
        refused(answer(s), "", "one stage in order");
        // A refusal: the engine's words from its standard error, escaped; else its notes.
        let no_plan = serde_json::json!({"plan": null, "notes": ["nothing fits this machine"]});
        refused(
            no_plan.clone(),
            "glyd: m needs about 0.1 GiB\u{1b}[2J\n  A machine with more runs it\n",
            "refuses it: m needs about 0.1 GiB\\u{1b}[2J A machine with more runs it",
        );
        refused(no_plan, "", "refuses it: nothing fits this machine");
        refused(serde_json::json!("nonsense"), "", "gave no plan");
    }

    /// Every level a stage loads is planned in its own form, penguin's coded and 12-bit forms
    /// too; the level of `--model NAME:LEVEL` is read off the name.
    #[test]
    fn each_level_is_planned_in_the_form_its_stages_load() {
        let three = [member(10), member(10), member(10)];
        for (level, twelve, coded, layout, fp8) in [
            ("penguin", false, false, "mma", false),
            ("penguin", true, false, "mma12", false),
            ("penguin", false, true, "mma", true),
            ("kestrel", false, false, "i6", false),
            ("linnet", false, false, "i5", false),
            ("wren", false, false, "i4", false),
            // (an FP8 release's coding is penguin's: a block level codes every matrix itself)
            ("wren", false, true, "i4", false),
        ] {
            let mut s = stages(&[3, 7]);
            (s["twelve"], s["coded"]) = (twelve.into(), coded.into());
            let mut a = answer(s);
            a["level"] = level.into();
            let plan = read(&a, "", &three, 12).unwrap();
            assert_eq!(plan.ranges, [[0, 3], [3, 7], [7, 12]]);
            assert_eq!(
                plan.form,
                Form {
                    level: level.into(),
                    layout: layout.into(),
                    fp8_coded: fp8,
                    chunk: 0,
                    kept: Vec::new(),
                    residual: false,
                }
            );
            assert!(plan.form.words().starts_with(level));
        }
        assert_eq!(level_tag("glyd/M").unwrap(), ("glyd/M", None));
        assert_eq!(
            level_tag("/m/Q:kestrel").unwrap(),
            ("/m/Q", Some("kestrel"))
        );
        assert_eq!(level_tag("/m/Q:wren").unwrap(), ("/m/Q", Some("wren")));
        assert_eq!(level_tag("/m/a:b").unwrap(), ("/m/a:b", None));
        assert_eq!(level_tag(":linnet").unwrap(), (":linnet", None));
        assert!(
            level_tag("/m/Q:hummingbird")
                .unwrap_err()
                .contains("not served")
        );
    }

    /// A form read from a code is one `Form::of` makes, or the record is refused in words that
    /// hold nothing of it.
    #[test]
    fn a_form_from_a_code_is_one_a_stage_loads() {
        let read = |v: serde_json::Value| serde_json::from_value::<Form>(v);
        for level in LEVELS {
            for (twelve, coded) in [(false, false), (true, false), (false, true)] {
                let f = Form::of(level, twelve, coded).unwrap();
                assert_eq!(read(serde_json::to_value(&f).unwrap()).unwrap(), f);
            }
        }
        assert_eq!(
            read(serde_json::json!({"level": "penguin", "layout": ""})).unwrap(),
            Form::default()
        );
        for bad in [
            serde_json::json!({"level": "owl", "layout": "i6"}),
            serde_json::json!({"level": "hummingbird", "layout": "hb"}),
            serde_json::json!({"level": "kestrel\u{1b}[2J", "layout": "i6"}),
            serde_json::json!({"level": "kestrel", "layout": "i6\u{1b}[2J"}),
            serde_json::json!({"level": "kestrel", "layout": "i5"}),
            serde_json::json!({"level": "kestrel", "layout": "--model /x"}),
            serde_json::json!({"level": "kestrel", "layout": "i6", "fp8_coded": true}),
            serde_json::json!({"level": "penguin", "layout": "i4"}),
            serde_json::json!({"level": "kestrel", "layout": "i6", "more": 1}),
        ] {
            let e = read(bad.clone()).unwrap_err().to_string();
            assert!(!e.chars().any(char::is_control), "{bad}: {e}");
            assert!(!e.contains("2J") && !e.contains("owl"), "{bad}: {e}");
        }
        assert_eq!(shown("a\u{1b}[2Jb\n", 40), "a\\u{1b}[2Jb\\n");
        assert_eq!(shown(&"x".repeat(50), 8), "xxxxxxxx");
    }
}
