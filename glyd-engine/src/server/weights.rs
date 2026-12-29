//! A served model's weights replaced while the server runs (#262), for one who trains the model: `glyd serve MODEL --weights-dir DIR`, then
//! `POST /v1/glyd/update_weights {"path": "step-100"}` loads `DIR/step-100`, the same model's description with other weights, in place of the ones served.
//!
//! The order is what keeps a reply whole: the directory is checked against what is served (`Shape`: the config, the tokenizer, every tensor's name, type and
//! shape, a pack's level and entries) while the old weights answer; new requests are refused (503) and those that run end, or are cancelled
//! (`mode`); then the engine is let go and loaded again from the directory by the loader every start uses, as a wake from the second level of sleep is
//! (`sleep`), so that nothing made from the old weights is there: no KV block, no host tier, no table. What fails before the engine is let go leaves the old
//! weights serving; what fails after leaves the server refusing requests with the reason until a good load.
//!
//! Every reply is of one set of weights: a request is counted as it is let in (`Weights::admit`), under the lock an update closes the door with, and the
//! engine is let go only when none of them is left. The version of the weights is in the replies (`field`, `HEADER`) and in /v1/glyd/info.
//!
//! The pause and the resume are routes of their own. All of it is off until the operator names the folder (`--weights-dir`), and is the account's own: this
//! computer's address and the account's secret in X-Glyd-Auth (`dispatch` checks it). The pause's words and the update's fields are vLLM's (vllm/entrypoints/rl)
//! and SGLang's (srt/managers/scheduler_components/weight_updater.py), whose names for the routes are taken too where it is on.

use super::{error_body, json_body, respond_with, retry_headers, Conn, Job, Req, Shared};
use glyd_gpu::json::{self, Value};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// Glyd's own routes.
pub(super) const PAUSE: &str = "/v1/glyd/pause";
pub(super) const RESUME: &str = "/v1/glyd/resume";
pub(super) const UPDATE: &str = "/v1/glyd/update_weights";
pub(super) const OWN: [&str; 3] = [PAUSE, RESUME, UPDATE];
/// The same by vLLM's names and SGLang's, answered where it is on (elsewhere they are 501, as the other routes Glyd has not).
pub(super) const OTHERS: [&str; 5] = ["/pause", "/resume", "/pause_generation", "/continue_generation", "/update_weights_from_disk"];
/// Whether it is paused, as vLLM's clients ask.
pub(super) const PAUSED_PATH: &str = "/is_paused";
/// The header of an answer the model made: the version of the weights it was made with.
pub(super) const HEADER: &str = "X-Glyd-Weight-Version";

/// Why the routes are 404 on a server that does not take new weights.
pub(super) const OFF: &str = "this server does not take new weights: glyd serve MODEL --weights-dir DIR names the folder they are loaded from";

/// The longest version a caller may give, and the most files and folders of a directory that are looked at.
const MOST_VERSION: usize = 128;
const MOST_FILES: usize = 10_000;

/// How a served model's weights stand (`Context::weights`).
#[derive(Default)]
pub struct Weights {
    /// The folder the operator lets new weights be loaded from (`--weights-dir`, its links resolved). Unset: the routes are off.
    root: OnceLock<PathBuf>,
    /// What the served model is, which new weights must be too: read once, as the server starts.
    served: OnceLock<Shape>,
    now: Mutex<Now>,
    /// The requests let in that need the model and are not answered yet.
    answering: Arc<AtomicUsize>,
}

#[derive(Clone, Debug, Default)]
struct Now {
    paused: bool,
    updating: bool,
    /// The engine's thread has nothing left of the requests let in before the door closed: what it is still asked is of none of them.
    drained: bool,
    /// Why there are no whole weights to answer with.
    broken: Option<String>,
    version: Option<String>,
    updates: u64,
    /// A name of its own for the weights loaded last (none: those the server started with): in the KV files' identity and the fingerprint.
    mark: Option<String>,
    /// Whether the fingerprint says it: not where the operator gave its value.
    marked: bool,
    at: Option<f64>,
    /// The directory the served weights were read from and its files as they were then: what a wake from the second level of sleep loads again.
    from: Option<(PathBuf, Files)>,
}

impl Now {
    /// Why no request is let in; None: the door is open.
    fn closed(&self) -> Option<String> {
        if let Some(why) = &self.broken {
            return Some(format!("the server has no whole weights: {why}. It answers again once an update succeeds"));
        }
        if self.updating {
            return Some("the server's weights are being replaced: try again".into());
        }
        self.paused.then(|| "the server is paused: try again once it is resumed".into())
    }
}

/// A request that was let in, for as long as it is held.
pub(crate) struct Admitted(Arc<AtomicUsize>);

impl Drop for Admitted {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

/// Whether the engine may be paused, or let go, now.
#[derive(Debug, PartialEq)]
pub enum Drained {
    /// Requests let in before are not answered yet.
    NotYet,
    Now,
    /// The door was opened again meanwhile.
    Open,
}

/// An update under way: the door opens as it goes, unless the weights are broken or the server is paused.
struct Updating<'a>(&'a Weights);

impl Drop for Updating<'_> {
    fn drop(&mut self) {
        self.0.lock().updating = false;
    }
}

impl Weights {
    fn lock(&self) -> std::sync::MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// New weights are taken from under `root` (`super::kv_file_dir`: absolute, its links resolved).
    pub fn allow(&self, root: PathBuf) {
        let _ = self.root.set(root);
    }

    pub fn on(&self) -> bool {
        self.root.get().is_some()
    }

    /// The model served is the one in `dir`: what new weights are held against from here on.
    pub fn serves(&self, dir: &Path) -> Result<(), String> {
        let files = files_of(dir)?;
        let _ = self.served.set(Shape::of(dir)?);
        self.lock().from = Some((dir.to_path_buf(), files));
        Ok(())
    }

    /// Whether the directory the served weights were read from still holds them, for a wake that loads it again: weights loaded while the server ran are held
    /// to every check their update made, and the files are the ones that were read. Err: why not; what is there is not served under the version of what was.
    pub fn again(&self) -> Result<(), String> {
        if !self.on() {
            return Ok(());
        }
        let (from, updated) = {
            let n = self.lock();
            (n.from.clone(), n.updates > 0)
        };
        let (dir, files) = from.ok_or("their directory is not known")?;
        if updated {
            self.check(&dir.to_string_lossy()).map_err(|e| e.1)?;
        }
        unchanged(&dir, &files)
    }

    /// A request that needs the model let in, with the version of the weights that will answer it; Err: why not (503). None: the server takes no new
    /// weights, and nothing is counted.
    pub(crate) fn admit(&self) -> Option<Result<(Admitted, String), String>> {
        self.root.get()?;
        let n = self.lock();
        Some(match n.closed() {
            Some(why) => Err(why),
            None => {
                self.answering.fetch_add(1, SeqCst);
                Ok((Admitted(self.answering.clone()), n.version.clone().unwrap_or_else(|| "0".into())))
            }
        })
    }

    /// Asked by the engine's thread when it has nothing to run.
    pub fn drain(&self) -> Drained {
        let mut n = self.lock();
        if n.closed().is_none() {
            return Drained::Open;
        }
        if self.answering.load(SeqCst) > 0 {
            return Drained::NotYet;
        }
        n.drained = true;
        Drained::Now
    }

    /// Why the engine's thread does not run what it is asked now: it came by a way that lets no request in (a probe, the terminal's chat), after the last of
    /// those let in was answered.
    pub fn quiet(&self) -> Option<String> {
        self.root.get()?;
        let n = self.lock();
        n.closed().filter(|_| n.drained)
    }

    /// Why the server is not ready, in a word for `/ready`.
    pub(super) fn unready(&self) -> Option<&'static str> {
        self.root.get()?;
        let n = self.lock();
        if n.broken.is_some() {
            Some("no weights")
        } else if n.updating {
            Some("updating weights")
        } else {
            n.paused.then_some("paused")
        }
    }

    pub(super) fn paused(&self) -> bool {
        self.lock().paused
    }

    fn pause(&self) -> Result<(), (u16, String)> {
        let mut n = self.lock();
        if n.updating || n.broken.is_some() {
            return Err((409, n.closed().unwrap_or_default()));
        }
        if !n.paused {
            (n.paused, n.drained) = (true, false);
        }
        Ok(())
    }

    fn resume(&self) -> Result<(), (u16, String)> {
        let mut n = self.lock();
        if n.updating || n.broken.is_some() {
            return Err((409, n.closed().unwrap_or_default()));
        }
        n.paused = false;
        Ok(())
    }

    /// The door closed for an update; one at a time.
    fn begin(&self) -> Result<Updating<'_>, (u16, String)> {
        let mut n = self.lock();
        if n.updating {
            return Err((409, "another update of the weights is under way".into()));
        }
        if n.closed().is_none() {
            n.drained = false;
        }
        n.updating = true;
        Ok(Updating(self))
    }

    /// `load`'s weights are the ones served. `marks`: the server's fingerprint says which weights they are.
    pub fn loaded(&self, load: &Load, marks: bool) {
        let mut n = self.lock();
        n.updates += 1;
        n.version = Some(load.version.clone().unwrap_or_else(|| n.updates.to_string()));
        (n.mark, n.marked, n.at) = (Some(crate::service::random_hex(16)), marks, Some(crate::monitor::clock()));
        n.broken = None;
        n.from = Some((load.dir.clone(), load.files.clone()));
        n.paused |= load.keep_paused;
    }

    /// The old weights are gone and the new ones did not load: `why`.
    pub fn broke(&self, why: &str) {
        self.lock().broken = Some(why.to_string());
    }

    /// The mark of the weights loaded last; None: those the server started with.
    pub(super) fn mark(&self) -> Option<String> {
        self.lock().mark.clone()
    }

    /// The server's fingerprint `fp` with the mark of the weights loaded last, where there is one: replies of other weights have another fingerprint.
    pub(super) fn marked(&self, fp: &str) -> String {
        let n = self.lock();
        match n.mark.as_ref().filter(|_| n.marked) {
            Some(m) => format!("{fp}-{}", &m[..8]),
            None => fp.to_string(),
        }
    }

    /// `path`, as a caller names it, in the operator's folder: a directory under it once every link is followed, and whose files are under it too.
    fn resolve(&self, path: &str) -> Result<PathBuf, (u16, String)> {
        let root = self.root.get().ok_or_else(|| (404, OFF.to_string()))?;
        let p = Path::new(path);
        if path.is_empty() || path.contains('\0') || p.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err((400, "path: a directory in the server's weights folder (--weights-dir), by its name there".into()));
        }
        let outside = || (400, "path: not a directory under the server's weights folder (--weights-dir)".to_string());
        // (an absolute path that is not written as one under the folder is not looked at: whether it is there is not said)
        if p.is_absolute() && !p.starts_with(root) {
            return Err(outside());
        }
        let dir = std::fs::canonicalize(root.join(p)).map_err(|_| (404, format!("no directory {path} in the server's weights folder")))?;
        if !dir.starts_with(root) || dir == *root || !dir.is_dir() {
            return Err(outside());
        }
        inside(root, &dir).map_err(|why| (400, why))?;
        Ok(dir)
    }

    /// Whether the directory `path` names has the served model's other weights: it, or why not. Nothing of the server is changed by it.
    fn check(&self, path: &str) -> Result<PathBuf, (u16, String)> {
        let dir = self.resolve(path)?;
        let served = self.served.get().ok_or_else(|| (503, "the server is still starting".to_string()))?;
        let new = Shape::of(&dir).map_err(|why| (400, why))?;
        served.same(&new).map_err(|why| (409, format!("{path} does not hold the served model's weights: {why}")))?;
        // (what the load reads besides the weights, read here as it will be, so that a file that does not read is said while the old weights serve)
        if !served.texts.is_empty() {
            let c = crate::runtime::config::ModelConfig::load(&dir).map_err(|e| (400, e.to_string()))?;
            crate::tok::Tok::load_with(&dir, &c).map_err(|e| (400, e.to_string()))?;
            crate::chat::Chat::load_or(&dir, None).map_err(|e| (400, e.to_string()))?;
        }
        Ok(dir)
    }

    /// As `/v1/glyd/info`, and the answers of these routes, say it.
    pub fn json(&self) -> Value {
        let n = self.lock();
        let text = |s: Option<&str>| s.map_or(Value::Null, Value::from);
        let version = n.version.as_deref().or(self.on().then_some("0"));
        super::tools::obj(vec![
            ("can_update", Value::Bool(self.on())),
            ("version", text(version)),
            ("updates", Value::from(n.updates)),
            ("updated_at", n.at.map_or(Value::Null, |t| Value::Number(format!("{t:.3}")))),
            ("paused", Value::Bool(n.paused)),
            ("updating", Value::Bool(n.updating)),
            ("failed", text(n.broken.as_deref())),
        ])
    }
}

/// `,"weight_version":"..."` for a reply's body, after its `system_fingerprint`; nothing on a server that takes no new weights.
pub(super) fn field(rt: &crate::runtime::context::Context) -> String {
    if !rt.weights.on() {
        return String::new();
    }
    format!(",\"weight_version\":{}", super::jstr(rt.weights.lock().version.as_deref().unwrap_or("0")))
}

/// Whether a request runs the model or reads what it made, and so is let in and counted (`Weights::admit`). `generates`: it asks for a reply.
pub(super) fn needs_the_model(method: &str, path: &str, generates: bool) -> bool {
    generates
        || method == "POST"
            && (super::RANK_PATHS.contains(&path)
                || super::POOLED_PATHS.contains(&path)
                || path == super::COHERE_EMBED
                || matches!(
                    path,
                    "/v1/embeddings" | "/api/embed" | "/api/embeddings" | "/v1/glyd/kv/save" | "/v1/glyd/kv/restore" | "/v1/glyd/capacity/benchmark"
                ))
}

// ---- what new weights must have in common with the served ones ------------------------------------------------------------------------------------------

/// A model's directory but for its weights' values: what two sets of weights of one model have in common. Read from the files' headers and texts.
#[derive(Clone, Debug)]
struct Shape {
    config: Value,
    /// The tokenizer's files that are there, each with the digest of what it says.
    texts: BTreeMap<&'static str, [u8; 32]>,
    pack: Option<Pack>,
    /// Each tensor's type and shape; no shape of a lossless pack's buffers, whose lengths the values decide.
    tensors: BTreeMap<String, (String, Option<Vec<u64>>)>,
}

/// A packed directory's glyd.json but for the values' own: its format, its level, and each pack's layout, shape and tensors.
#[derive(Clone, Debug, PartialEq)]
struct Pack {
    format: String,
    layout: String,
    level: String,
    entries: BTreeMap<String, String>,
}

/// The files a tokenizer is read from.
const TEXTS: [&str; 7] = ["tokenizer.json", "tokenizer.model", "tiktoken.model", "tekken.json", "vocab.json", "merges.txt", "added_tokens.json"];

/// config.json's keys that say who wrote the file, or how the training code runs, and nothing of the model.
const NOT_THE_MODEL: [&str; 4] = ["_name_or_path", "name_or_path", "transformers_version", "use_cache"];

impl Shape {
    fn of(dir: &Path) -> Result<Shape, String> {
        let text = |f: &str| std::fs::read_to_string(dir.join(f)).map_err(|e| format!("{f}: {e}"));
        let config = json::parse(&text("config.json")?).map_err(|e| format!("config.json: {e}"))?;
        let mut texts = BTreeMap::new();
        for name in TEXTS {
            let path = dir.join(name);
            if path.is_file() {
                let b = std::fs::read(&path).map_err(|e| format!("{name}: {e}"))?;
                texts.insert(name, said(name, &b)?);
            }
        }
        let pack = match dir.join("glyd.json").is_file() {
            true => Some(Pack::of(&json::parse(&text("glyd.json")?).map_err(|e| format!("glyd.json: {e}"))?)?),
            false => None,
        };
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| e.to_string())?;
        if let Some(gone) = ck.absent.first() {
            return Err(format!("the file {gone}, which its index names, is not there"));
        }
        let mut tensors = BTreeMap::new();
        for (name, t) in ck.files.iter().flat_map(|f| f.tensors.iter()) {
            // (`KEY.glyd_data` and its kin are the buffers of the pack KEY)
            let packed = name.rsplit_once(".glyd_").and_then(|(key, _)| pack.as_ref()?.entries.get(key));
            let free = packed.is_some_and(|e| e.contains("\"layout\":\"mma\"") || e.contains("\"layout\":\"mma12\""));
            tensors.insert(name.clone(), (t.dtype.clone(), (!free).then(|| t.shape.clone())));
        }
        if tensors.is_empty() {
            return Err("no tensor in its files".into());
        }
        // (every tensor the index names is in the file it says)
        for (name, file) in ck.index.iter().flatten() {
            if !tensors.contains_key(name) {
                return Err(format!("{name}, which its index says is in {file}, is not there"));
            }
        }
        Ok(Shape { config, texts, pack, tensors })
    }

    /// Whether `new` is the same model with other weights; Err: the first thing that is not.
    fn same(&self, new: &Shape) -> Result<(), String> {
        if let Some(at) = differs(&self.config, &new.config, "") {
            return Err(format!("its config.json's {at} is not the served model's"));
        }
        for (name, said) in &self.texts {
            match new.texts.get(name) {
                Some(s) if s == said => {}
                Some(_) => return Err(format!("its {name} is not the served model's")),
                None => return Err(format!("it has no {name}, which the served model has")),
            }
        }
        match (&self.pack, &new.pack) {
            (None, None) => {}
            (Some(a), None) if !["kestrel", "linnet", "wren"].contains(&a.level.as_str()) => {
                return Err(format!(
                    "it is a checkpoint as stored, and the server was started from a directory packed at the {} level: start it from the release itself",
                    a.level
                ))
            }
            (Some(a), None) => {
                return Err(format!(
                    "it is not packed, and the server holds the packs of the {} level: glyd pack MODEL OUT --level {} makes them",
                    a.level, a.level
                ))
            }
            (None, Some(b)) => return Err(format!("it is packed at the {} level, and the server holds the release as stored", b.level)),
            (Some(a), Some(b)) => a.same(b)?,
        }
        for (name, (dtype, shape)) in &self.tensors {
            let Some((d, s)) = new.tensors.get(name) else { return Err(format!("it has no tensor {name}")) };
            if d != dtype {
                return Err(format!("{name} is {d}, and the served one {dtype}"));
            }
            if s != shape {
                return Err(format!("{name} has the shape {:?}, and the served one {:?}", s.as_deref().unwrap_or(&[]), shape.as_deref().unwrap_or(&[])));
            }
        }
        match new.tensors.keys().find(|k| !self.tensors.contains_key(*k)) {
            Some(more) => Err(format!("it has a tensor {more}, which the served model has not")),
            None => Ok(()),
        }
    }
}

impl Pack {
    fn of(m: &Value) -> Result<Pack, String> {
        let word = |k: &str| m.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
        let layout = word("layout");
        let level = glyd_gpu::save::Layout::by_name(&layout).map_or_else(|| layout.clone(), |l| crate::levels::name_of(l).to_string());
        let mut entries = BTreeMap::new();
        for (key, e) in m.get("packs").and_then(Value::as_object).ok_or("glyd.json: no packs")? {
            // (what is left out is the values': the words of a pack, the digests of its tensors, the fit that chose its codes)
            let mut kept: Vec<(String, Value)> = Vec::new();
            for k in ["layout", "shape", "experts", "transposed"] {
                kept.extend(e.get(k).map(|v| (k.to_string(), v.clone())));
            }
            let of = |t: &Value| Value::Array(["name", "shape"].iter().map(|k| t.get(k).cloned().unwrap_or(Value::Null)).collect());
            kept.push(("tensors".into(), Value::Array(e.get("tensors").and_then(Value::as_array).unwrap_or(&[]).iter().map(of).collect())));
            entries.insert(key.clone(), json::to_compact(&Value::Object(kept)));
        }
        Ok(Pack { format: word("format"), layout, level, entries })
    }

    fn same(&self, new: &Pack) -> Result<(), String> {
        if (&self.format, &self.layout) != (&new.format, &new.layout) {
            return Err(format!("it is packed at the {} level ({}), and the server holds the {} level ({})", new.level, new.format, self.level, self.format));
        }
        for (key, e) in &self.entries {
            match new.entries.get(key) {
                Some(n) if n == e => {}
                Some(_) => return Err(format!("glyd.json: the pack {key} is not of the served one's layout, shape and tensors")),
                None => return Err(format!("glyd.json: it has no pack {key}")),
            }
        }
        match new.entries.keys().find(|k| !self.entries.contains_key(*k)) {
            Some(more) => Err(format!("glyd.json: it has a pack {more}, which the served model has not")),
            None => Ok(()),
        }
    }
}

/// The digest of what a tokenizer's file says: a JSON file's values whatever their order and spacing, without the settings a training run leaves in it.
fn said(name: &str, b: &[u8]) -> Result<[u8; 32], String> {
    use sha2::{Digest, Sha256};
    if !name.ends_with(".json") {
        return Ok(Sha256::digest(b).into());
    }
    let mut v = json::parse(std::str::from_utf8(b).map_err(|e| format!("{name}: {e}"))?).map_err(|e| format!("{name}: {e}"))?;
    if let (Value::Object(o), "tokenizer.json") = (&mut v, name) {
        o.retain(|(k, _)| k != "truncation" && k != "padding");
    }
    let mut out = String::new();
    in_order(&v, &mut out);
    Ok(Sha256::digest(out.as_bytes()).into())
}

/// `v` as JSON with every object's keys in order.
fn in_order(v: &Value, out: &mut String) {
    match v {
        Value::Object(o) => {
            let mut o: Vec<&(String, Value)> = o.iter().collect();
            o.sort_by(|a, b| a.0.cmp(&b.0));
            out.push('{');
            for (k, v) in o {
                out.push_str(&super::jstr(k));
                out.push(':');
                in_order(v, out);
                out.push(',');
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for v in a {
                in_order(v, out);
                out.push(',');
            }
            out.push(']');
        }
        v => out.push_str(&json::to_compact(v)),
    }
}

/// The first key of two config.jsons that does not say the same in both, by its path; None: they say the same of the model. A key that is null in one may be
/// left out of the other.
fn differs(a: &Value, b: &Value, at: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            // (transformers wrote `torch_dtype` before it wrote `dtype`)
            let keys = |o: &[(String, Value)]| -> BTreeMap<String, Value> {
                let named = |k: &String| if k == "torch_dtype" { "dtype".to_string() } else { k.clone() };
                o.iter().filter(|(k, v)| !matches!(v, Value::Null) && !NOT_THE_MODEL.contains(&k.as_str())).map(|(k, v)| (named(k), v.clone())).collect()
            };
            let (x, y) = (keys(x), keys(y));
            let under = |k: &str| if at.is_empty() { k.to_string() } else { format!("{at}.{k}") };
            for (k, v) in &x {
                match y.get(k) {
                    None => return Some(under(k)),
                    Some(w) => {
                        if let Some(d) = differs(v, w, &under(k)) {
                            return Some(d);
                        }
                    }
                }
            }
            y.keys().find(|k| !x.contains_key(*k)).map(|k| under(k))
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x.iter().zip(y).enumerate().find_map(|(i, (v, w))| differs(v, w, &format!("{at}[{i}]"))),
        // (1e-6 and 0.000001 are one number)
        (Value::Number(x), Value::Number(y)) if x != y => match (x.parse::<f64>(), y.parse::<f64>()) {
            (Ok(p), Ok(q)) if p == q && p.abs() < 9e15 => None,
            _ => Some(at.to_string()),
        },
        (a, b) => (a != b).then(|| at.to_string()),
    }
}

/// Whether every file of `dir`, and of the folders in it, is a plain file under `root` once links are followed (`dir` is).
fn inside(root: &Path, dir: &Path) -> Result<(), String> {
    let (mut left, mut seen) = (vec![(dir.to_path_buf(), 0)], 0usize);
    while let Some((d, deep)) = left.pop() {
        for e in std::fs::read_dir(&d).map_err(|e| e.to_string())? {
            let path = e.map_err(|e| e.to_string())?.path();
            let name = path.strip_prefix(dir).unwrap_or(&path).display().to_string();
            seen += 1;
            if seen > MOST_FILES || deep > 8 {
                return Err(format!("more than {MOST_FILES} files, or folders more than 8 deep: not a model's directory"));
            }
            let real = std::fs::canonicalize(&path).map_err(|_| format!("{name} is a link to nothing"))?;
            if !real.starts_with(root) {
                return Err(format!("{name} is a link out of the server's weights folder"));
            }
            if real.is_dir() {
                left.push((real, deep + 1));
            } else if !real.is_file() {
                return Err(format!("{name} is not a file"));
            }
        }
    }
    Ok(())
}

/// The files of a model's directory by their paths in it, each with its size, when it was written and which file it is.
type Files = BTreeMap<PathBuf, (u64, Option<std::time::SystemTime>, (u64, u64))>;

/// `dir`'s files and those of the folders in it, links followed.
fn files_of(dir: &Path) -> Result<Files, String> {
    let (mut out, mut left) = (Files::new(), vec![(dir.to_path_buf(), 0)]);
    while let Some((d, deep)) = left.pop() {
        for e in std::fs::read_dir(&d).map_err(|e| format!("the directory does not read: {e}"))? {
            let path = e.map_err(|e| e.to_string())?.path();
            let m = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.strip_prefix(dir).unwrap_or(&path).display()))?;
            if out.len() > MOST_FILES || deep > 8 {
                return Err(format!("more than {MOST_FILES} files, or folders more than 8 deep: not a model's directory"));
            }
            if m.is_dir() {
                left.push((path, deep + 1));
                continue;
            }
            #[cfg(unix)]
            let id = (std::os::unix::fs::MetadataExt::dev(&m), std::os::unix::fs::MetadataExt::ino(&m));
            #[cfg(not(unix))]
            let id = (0, 0);
            out.insert(path.strip_prefix(dir).unwrap_or(&path).to_path_buf(), (m.len(), m.modified().ok(), id));
        }
    }
    Ok(out)
}

/// Whether `dir`'s files are `files`; Err: the first that is not.
fn unchanged(dir: &Path, files: &Files) -> Result<(), String> {
    let now = files_of(dir)?;
    match files.iter().find(|(p, f)| now.get(*p) != Some(f)).map(|x| x.0).or_else(|| now.keys().find(|p| !files.contains_key(*p))) {
        Some(p) => Err(format!("{} is not the file that was read", p.display())),
        None => Ok(()),
    }
}

// ---- the engine's thread ----------------------------------------------------------------------------------------------------------------------------------

/// The answer to one who asked.
type Answer = Sender<Result<(), (u16, String)>>;

/// What the engine's thread is asked, once nothing runs.
pub enum WeightsJob {
    /// Said once nothing is left of the requests let in before the pause.
    Pause {
        out: Answer,
    },
    Load(Load),
}

/// New weights to load in place of the served ones.
pub struct Load {
    /// The directory as the caller named it, and as it was checked.
    path: String,
    pub dir: PathBuf,
    /// Its files as they were checked (`Load::whole`).
    files: Files,
    version: Option<String>,
    keep_paused: bool,
    out: Answer,
}

impl Load {
    /// Whether the files that were loaded are the ones that were checked; asked once the load has read them.
    pub fn whole(&self) -> Result<(), String> {
        unchanged(&self.dir, &self.files)
    }

    /// Who asked for it, told how it ended.
    pub fn tell(&self, r: Result<(), (u16, String)>) {
        let _ = self.out.send(r);
    }
}

impl WeightsJob {
    /// It is not done: `why`.
    pub fn refuse(self, code: u16, why: &str) {
        let (WeightsJob::Pause { out } | WeightsJob::Load(Load { out, .. })) = self;
        let _ = out.send(Err((code, why.to_string())));
    }
}

/// The engine's thread with nothing to run: the pauses of `asked` answered, and a load given back that it is to let the engine go for, its directory checked
/// once more (it may have been written to since it was asked). Those that wait for a request to be answered stay in `asked`.
pub fn settle(w: &Weights, asked: &mut Vec<WeightsJob>) -> Option<Load> {
    match w.drain() {
        Drained::NotYet => return None,
        Drained::Open => {
            asked.drain(..).for_each(|j| j.refuse(409, "the server was resumed before it was paused"));
            return None;
        }
        Drained::Now => {}
    }
    let mut load = None;
    for j in std::mem::take(asked) {
        match j {
            WeightsJob::Pause { out } => drop(out.send(Ok(()))),
            // (its files noted first: one written while they are checked is seen after the load)
            WeightsJob::Load(l) if load.is_none() => {
                let noted = w.resolve(&l.path).and_then(|d| files_of(&d).map_err(|why| (400, why)));
                match noted.and_then(|files| Ok((files, w.check(&l.path)?))) {
                    Ok((files, dir)) => load = Some(Load { dir, files, ..l }),
                    Err(e) => l.tell(Err(e)),
                }
            }
            j => asked.push(j),
        }
    }
    load
}

/// While there are no whole weights: `first` and the queue read, every job that needs an engine refused with `why`, until a load of a directory that holds the
/// served model's. None: the server stops.
pub fn until_good(shared: &Arc<Shared>, rx: &Receiver<Job>, tx: &Sender<Job>, first: &mut Vec<Job>, why: &str) -> Option<Load> {
    let mut asked = Vec::new();
    for job in first.drain(..) {
        match job {
            Job::Weights(j) => asked.push(j),
            job => super::sleep::refuse(job, why),
        }
    }
    loop {
        // (a load that was asked for waits for the requests just refused to be answered)
        if !asked.is_empty() {
            if let Some(l) = settle(&shared.rt.weights, &mut asked) {
                return Some(l);
            }
        }
        match rx.recv_timeout(Duration::from_millis(if asked.is_empty() { 1000 } else { 5 })) {
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) | Ok(Job::Stop) => return None,
            Ok(Job::Leave) => {}
            Ok(job @ (Job::Http { .. } | Job::Messages { .. } | Job::Api { .. } | Job::Term { .. })) => super::detach(job, shared, tx),
            Ok(Job::Weights(j)) => asked.push(j),
            Ok(job) => super::sleep::refuse(job, why),
        }
    }
}

// ---- the routes -------------------------------------------------------------------------------------------------------------------------------------------

/// What an update asks for.
#[derive(Debug, PartialEq)]
struct Asked {
    path: String,
    abort: bool,
    version: Option<String>,
    keep_paused: bool,
}

/// What a pause asks for: whether what runs is cancelled. The route's own default where it does not say: Glyd's waits, vLLM's and SGLang's cancel.
fn pause_asked(path: &str, query: &str, body: &Value) -> Result<bool, String> {
    let said = body.get("mode").filter(|v| !matches!(v, Value::Null)).map(|v| v.as_str().unwrap_or("").to_string());
    match said.as_deref().or_else(|| query.split('&').find_map(|p| p.strip_prefix("mode="))) {
        None => Ok(path != PAUSE),
        Some("wait") => Ok(false),
        Some("abort") => Ok(true),
        Some(m) => Err(format!("mode {m}: wait (what runs ends first) or abort (it is cancelled); no request is held over a pause")),
    }
}

/// An update's fields, Glyd's names and SGLang's. One it does not know is refused: left out, it would say it did what it was asked.
fn update_asked(body: &Value) -> Result<Asked, String> {
    let Value::Object(fields) = body else { return Err("the body is not a JSON object".into()) };
    let mut a = Asked { path: String::new(), abort: false, version: None, keep_paused: false };
    let yes = |k: &str, v: &Value| match v {
        Value::Bool(b) => Ok(*b),
        _ => Err(format!("{k}: true or false")),
    };
    for (k, v) in fields.iter().filter(|(_, v)| !matches!(v, Value::Null)) {
        match k.as_str() {
            "path" | "model_path" => a.path = v.as_str().ok_or(format!("{k}: a string"))?.to_string(),
            "mode" => match v.as_str() {
                Some("wait") => a.abort = false,
                Some("abort") => a.abort = true,
                _ => return Err("mode: wait (what runs ends first) or abort (it is cancelled)".into()),
            },
            "abort_all_requests" => a.abort = yes(k, v)?,
            "keep_paused" | "keep_pause" => a.keep_paused = yes(k, v)?,
            "weight_version" => a.version = Some(version_of(v)?),
            // (where the weights come from: the place of a transfer from the trainer's own processes)
            "source" if v.as_str() == Some("disk") => {}
            "source" => return Err("source: disk, a directory in the server's weights folder; it takes no weights another way yet".into()),
            // (the cached state of the old weights always goes)
            "flush_cache" if yes(k, v)? => {}
            "flush_cache" => return Err("flush_cache: what was cached with the old weights is never kept".into()),
            "model" => {}
            k => return Err(format!("{k}: not a field of an update (path, mode, weight_version, keep_paused, source)")),
        }
    }
    if a.path.is_empty() {
        return Err("path: the directory of the new weights, in the server's weights folder (--weights-dir)".into());
    }
    Ok(a)
}

/// A version as a caller gives it: it goes into a header of every reply.
fn version_of(v: &Value) -> Result<String, String> {
    let s = v.as_str().map(str::to_string).or_else(|| v.as_u64().map(|n| n.to_string())).unwrap_or_default();
    let plain = |c: char| c.is_ascii_alphanumeric() || "._-:+/@".contains(c);
    if s.is_empty() || s.len() > MOST_VERSION || !s.chars().all(plain) {
        return Err(format!("weight_version: 1 to {MOST_VERSION} letters, digits and . _ - : + / @"));
    }
    Ok(s)
}

/// The engine's thread's answer waited for; `abort`: what runs is asked to end, and what was let in and begins to run meanwhile.
fn answer(sh: &Shared, back: &Receiver<Result<(), (u16, String)>>, abort: bool) -> Result<(), (u16, String)> {
    loop {
        if abort {
            super::track_cancel_all(&sh.rt, "pause");
        }
        match back.recv_timeout(Duration::from_millis(50)) {
            Ok(r) => return r,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err((503, "the engine stopped".into())),
        }
    }
}

/// A request of `OWN` or `OTHERS`, on its own thread; `dispatch` made the management check and saw that it is on.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    match done(sh, tx, req) {
        Ok(b) => respond_with(s, 200, "application/json", cors, json::to_compact(&b).as_bytes()),
        Err((code, why)) => respond_with(s, code, "application/json", &retry_headers(cors, code, &why), error_body(&why, code).as_bytes()),
    }
}

fn done(sh: &Shared, tx: &Sender<Job>, req: &Req) -> Result<Value, (u16, String)> {
    let (path, query) = req.path.split_once('?').unwrap_or((&req.path, ""));
    let w = &sh.rt.weights;
    // (no body is no fields: vLLM's clients send none)
    let body = match json_body(req)? {
        b if b.iter().all(u8::is_ascii_whitespace) => Value::Object(Vec::new()),
        b => super::read_json(req, b).filter(|v| matches!(v, Value::Object(_))).ok_or((400, "the body is not a JSON object".to_string()))?,
    };
    if let Some(m) = body.get("model").and_then(Value::as_str).filter(|m| *m != sh.name) {
        return Err((404, format!("this server's model is {}, not {m}", sh.name)));
    }
    let gone = |_| (503, "the engine is not running".to_string());
    match path {
        RESUME | "/resume" | "/continue_generation" => w.resume()?,
        UPDATE | "/update_weights_from_disk" => {
            let a = update_asked(&body).map_err(|why| (400, why))?;
            // (the old weights answer while the files are read)
            let dir = w.check(&a.path)?;
            let _door = w.begin()?;
            let (out, back) = channel();
            tx.send(Job::Weights(WeightsJob::Load(Load { path: a.path, dir, files: Files::new(), version: a.version, keep_paused: a.keep_paused, out })))
                .map_err(gone)?;
            answer(sh, &back, a.abort)?;
        }
        _ => {
            let abort = pause_asked(path, query, &body).map_err(|why| (400, why))?;
            w.pause()?;
            let (out, back) = channel();
            tx.send(Job::Weights(WeightsJob::Pause { out })).map_err(gone)?;
            answer(sh, &back, abort)?;
        }
    }
    let mut said = w.json();
    if let (Value::Object(o), "/update_weights_from_disk") = (&mut said, path) {
        // (as SGLang's clients read it)
        o.push(("success".into(), Value::Bool(true)));
        o.push(("message".into(), Value::from("the new weights are served")));
    }
    Ok(said)
}

#[cfg(all(test, feature = "dev"))]
mod tests {
    use super::*;
    use crate::runtime::{config::ModelConfig, cpu::CpuModel};
    use crate::sched::Sched;
    use crate::server::sleep::{tell, until_wanted, Left};
    use std::net::SocketAddr;
    use std::sync::atomic::AtomicBool;

    const WINDOW: usize = 512;

    /// A folder of this test's own, gone with it.
    struct Folder(PathBuf);

    impl Folder {
        fn new() -> Folder {
            let d = std::env::temp_dir().join(format!("glyd-new-weights-{}", crate::service::random_hex(8)));
            std::fs::create_dir_all(&d).unwrap();
            Folder(std::fs::canonicalize(d).unwrap())
        }

        fn at(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }

        /// A small random model in `a`, and in `b` the same one with other weights: each tensor's values in the other order.
        fn two_sets(&self) {
            std::fs::create_dir_all(self.at("a")).unwrap();
            crate::logits::random_model("dense", &self.at("a")).unwrap();
            copy(&self.at("a"), &self.at("b"));
            let ck = glyd_gpu::safetensors::Checkpoint::open(&self.at("b")).unwrap();
            for f in &ck.files {
                let mut bytes = std::fs::read(&f.path).unwrap();
                for (_, t) in &f.tensors {
                    let part = &mut bytes[t.offset as usize..(t.offset + t.bytes) as usize];
                    let one = part.len() / t.shape.iter().product::<u64>().max(1) as usize;
                    let turned: Vec<u8> = part.chunks(one.max(1)).rev().flatten().copied().collect();
                    part.copy_from_slice(&turned);
                }
                std::fs::write(&f.path, &bytes).unwrap();
            }
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn copy(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap().flatten().filter(|e| e.path().is_file()) {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }

    fn model(dir: &Path) -> CpuModel {
        CpuModel::load(dir, &ModelConfig::load(dir).unwrap(), WINDOW).unwrap()
    }

    /// The model in `dir` served on the CPU as `glyd serve` does it, taking new weights from under `root` where there is one; a load fails where `broken`.
    fn serve(dir: &Path, root: Option<&Path>, broken: Arc<AtomicBool>) -> (SocketAddr, Arc<crate::runtime::context::Context>) {
        let rt = crate::runtime::context::Context::new();
        if let Some(r) = root {
            rt.weights.allow(r.to_path_buf());
            rt.weights.serves(dir).unwrap();
        }
        let first = model(dir);
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let shared = Arc::new(Shared {
            tok: crate::tok::tests::toy(&refs),
            chat: None,
            name: "small".to_string(),
            defaults: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            window: WINDOW,
            vocab: first.vocab(),
            operator: Default::default(),
            refused: &[],
            rt: rt.clone(),
        });
        let (tx, rx) = channel();
        let loading = Arc::new(AtomicBool::new(false));
        let addr = super::super::listen_in("127.0.0.1:0", "small", WINDOW, None, false, tx.clone(), loading, crate::ops::Life::global(), rt.clone()).unwrap();
        let (rt2, dir) = (rt.clone(), dir.to_path_buf());
        drop(first);
        std::thread::spawn(move || {
            let (mut e, mut jobs) = (model(&dir), Vec::new());
            loop {
                let mut s = Sched::new(e, 2).in_context(rt2.clone()).host_tier(1 << 20);
                let left = super::super::work_until(&mut s, shared.clone(), &rx, &tx, std::mem::take(&mut jobs));
                drop(s);
                let load = match left {
                    Left::Stopped => return,
                    Left::Replaced { load, jobs: j } => {
                        jobs = j;
                        load
                    }
                    Left::Asleep { jobs: j, out, .. } => {
                        jobs = j;
                        rt2.rest.asleep(crate::server::sleep::WEIGHTS, 0, 0);
                        tell(out, Ok(()));
                        let Some(who) = until_wanted(&shared, &rx, &tx, &mut jobs) else { return };
                        let Err(why) = rt2.weights.again() else {
                            let from = rt2.weights.lock().from.clone().unwrap().0;
                            e = model(&from);
                            rt2.rest.awake(Duration::from_millis(1));
                            tell(who, Ok(()));
                            continue;
                        };
                        rt2.weights.broke(&why);
                        tell(who, Err((503, why.clone())));
                        let Some(l) = until_good(&shared, &rx, &tx, &mut jobs, &why) else { return };
                        rt2.rest.awake(Duration::from_millis(1));
                        l
                    }
                };
                e = {
                    let mut load = load;
                    loop {
                        if !broken.load(SeqCst) {
                            let e = model(&load.dir);
                            rt2.weights.loaded(&load, true);
                            load.tell(Ok(()));
                            break e;
                        }
                        rt2.weights.broke("no memory");
                        load.tell(Err((500, "no memory".into())));
                        let Some(l) = until_good(&shared, &rx, &tx, &mut jobs, "no memory") else { return };
                        load = l;
                    }
                };
            }
        });
        (addr, rt)
    }

    /// A request: its status, its headers and its body; with the account's secret where `auth`.
    fn ask(addr: SocketAddr, method: &str, path: &str, body: &str, auth: bool) -> (u16, String, String) {
        use std::io::{Read, Write};
        let mac = crate::service::control_auth(crate::service::tests::SECRET, addr.port(), method, path, body, crate::service::now_secs());
        let auth = if auth { format!("X-Glyd-Auth: {mac}\r\n") } else { String::new() };
        let len = if method == "POST" { format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len()) } else { String::new() };
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        c.write_all(format!("{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}{len}Connection: close\r\n\r\n{body}").as_bytes()).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), head.to_string(), rest.to_string())
    }

    fn at<'a>(v: &'a Value, path: &[&str]) -> &'a Value {
        path.iter().fold(v, |v, k| v.get(k).unwrap_or(&Value::Null))
    }

    /// A reply to one prompt of 40 tokens: the whole answer, its choices (the ids and their log-probabilities) as text, and its headers.
    fn reply(addr: SocketAddr, max: usize) -> (Value, String, String) {
        let prompt: Vec<String> = (0..40).map(|i| (3 + i % 20).to_string()).collect();
        let b = format!(
            "{{\"prompt\":[{}],\"max_tokens\":{max},\"temperature\":0,\"ignore_eos\":true,\"logprobs\":1,\"return_token_ids\":true,\"cache_salt\":\"t\"}}",
            prompt.join(",")
        );
        let (st, head, b) = ask(addr, "POST", "/v1/completions", &b, false);
        assert_eq!(st, 200, "{b}");
        let v = json::parse(&b).unwrap();
        let choices = json::to_compact(at(&v, &["choices"]));
        (v, choices, head)
    }

    fn update(addr: SocketAddr, body: &str) -> (u16, String) {
        let (st, _, b) = ask(addr, "POST", UPDATE, body, true);
        (st, b)
    }

    /// The point of it all: after an update the replies are those of a server started with the new weights, nothing found in the cache of the old ones, and the
    /// version is in the reply, its headers and the server's description; and back again.
    #[test]
    fn after_an_update_the_replies_are_a_fresh_servers() {
        let d = Folder::new();
        d.two_sets();
        let (addr, rt) = serve(&d.at("a"), Some(&d.0), Default::default());
        let (first, old, head) = reply(addr, 12);
        assert_eq!(at(&first, &["weight_version"]).as_str(), Some("0"));
        assert!(head.contains("X-Glyd-Weight-Version: 0"), "{head}");
        let cached = |v: &Value| at(v, &["usage", "prompt_tokens_details", "cached_tokens"]).as_u64().unwrap_or(0);
        let (again, same, _) = reply(addr, 12);
        assert!(same == old, "the same weights, the same reply: {again:?}");
        let (st, b) = update(addr, r#"{"path":"b","weight_version":"step-2"}"#);
        let v = json::parse(&b).unwrap();
        assert_eq!((st, at(&v, &["version"]).as_str(), at(&v, &["updates"]).as_u64()), (200, Some("step-2"), Some(1)), "{b}");
        let (now, new, head) = reply(addr, 12);
        assert_eq!((at(&now, &["weight_version"]).as_str(), cached(&now)), (Some("step-2"), 0));
        assert!(head.contains("X-Glyd-Weight-Version: step-2"), "{head}");
        assert_ne!(at(&now, &["system_fingerprint"]), at(&first, &["system_fingerprint"]));
        let fresh = reply(serve(&d.at("b"), None, Default::default()).0, 12);
        assert!(new == fresh.1 && new != old, "{new}\n{}", fresh.1);
        assert_eq!(at(&fresh.0, &["weight_version"]), &Value::Null, "a server that takes no new weights says no version");
        // (a version of the server's own count where the caller gives none, and the first weights again)
        assert_eq!(update(addr, &format!("{{\"path\":{}}}", crate::server::jstr(d.at("a").to_str().unwrap()))).0, 200);
        let (back, choices, _) = reply(addr, 12);
        assert_eq!((at(&back, &["weight_version"]).as_str(), choices), (Some("2"), old));
        assert!(rt.weights.unready().is_none());
    }

    /// Off unless the operator named the folder; and the account's own where it is on.
    #[test]
    fn the_routes_are_off_by_default_and_the_accounts_own() {
        let d = Folder::new();
        d.two_sets();
        let (addr, _) = serve(&d.at("a"), None, Default::default());
        for p in OWN {
            let (st, _, b) = ask(addr, "POST", p, "{}", true);
            assert!(st == 404 && b.contains("--weights-dir"), "{p}: {st} {b}");
        }
        for p in OTHERS {
            assert_eq!(ask(addr, "POST", p, "{}", true).0, 501, "{p}");
        }
        let (addr, rt) = serve(&d.at("a"), Some(&d.0), Default::default());
        for p in OWN.into_iter().chain(OTHERS) {
            assert_eq!(ask(addr, "POST", p, r#"{"path":"b"}"#, false).0, 403, "{p}");
            assert_eq!(ask(addr, "GET", p, "", true).0, 405, "{p}");
        }
        let n = rt.weights.json();
        assert_eq!((at(&n, &["updates"]).as_u64(), at(&n, &["paused"])), (Some(0), &Value::Bool(false)));
    }

    /// What is not the served model's, and what is not in the folder, is refused before anything changes: the old weights answer on.
    #[test]
    fn what_does_not_match_is_refused_and_the_old_weights_answer() {
        let d = Folder::new();
        d.two_sets();
        let away = Folder::new();
        copy(&d.at("b"), &away.at("b"));
        let (addr, rt) = serve(&d.at("a"), Some(&d.0), Default::default());
        let old = reply(addr, 8).1;
        copy(&d.at("b"), &d.at("other-config"));
        let text = std::fs::read_to_string(d.at("b").join("config.json")).unwrap();
        let mut c = json::parse(&text).unwrap();
        let Value::Object(o) = &mut c else { panic!() };
        o.push(("a_key_of_another_model".into(), Value::from(7)));
        std::fs::write(d.at("other-config").join("config.json"), json::to_compact(&c)).unwrap();
        copy(&d.at("b"), &d.at("cut"));
        let ck = glyd_gpu::safetensors::Checkpoint::open(&d.at("cut")).unwrap();
        let whole = std::fs::read(&ck.files[0].path).unwrap();
        std::fs::write(&ck.files[0].path, &whole[..whole.len() - 64]).unwrap();
        std::fs::create_dir_all(d.at("empty")).unwrap();
        for (path, code, says) in [
            ("other-config", 409, "a_key_of_another_model"),
            ("cut", 400, ""),
            ("empty", 400, "config.json"),
            ("none", 404, "no directory none"),
            ("../b", 400, "by its name there"),
            (".", 400, "not a directory under"),
            (away.at("b").to_str().unwrap(), 400, "not a directory under"),
        ] {
            let (st, b) = update(addr, &format!("{{\"path\":{}}}", crate::server::jstr(path)));
            assert!(st == code && b.contains(says), "{path}: {st} {b}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(away.at("b"), d.at("link")).unwrap();
            assert_eq!(update(addr, r#"{"path":"link"}"#).0, 400);
            // (a directory of the folder's with one file that is a link out of it; and a link that stays in it)
            copy(&d.at("b"), &d.at("mixed"));
            std::fs::remove_file(d.at("mixed").join("config.json")).unwrap();
            symlink(away.at("b").join("config.json"), d.at("mixed").join("config.json")).unwrap();
            let (st, b) = update(addr, r#"{"path":"mixed"}"#);
            assert!(st == 400 && b.contains("config.json is a link out of"), "{st} {b}");
            symlink(d.at("b"), d.at("latest")).unwrap();
            assert!(rt.weights.check("latest").is_ok());
        }
        assert_eq!((reply(addr, 8).1, at(&rt.weights.json(), &["updates"]).as_u64()), (old, Some(0)));
    }

    /// A load that fails once the old weights are gone: every request is refused with the reason, whatever is asked, until a load succeeds.
    #[test]
    fn a_failed_load_refuses_requests_until_a_good_one() {
        let d = Folder::new();
        d.two_sets();
        let broken = Arc::new(AtomicBool::new(true));
        let (addr, _) = serve(&d.at("a"), Some(&d.0), broken.clone());
        assert_eq!(update(addr, r#"{"path":"b"}"#).0, 500);
        let (st, head, b) = ask(addr, "POST", "/v1/completions", r#"{"prompt":[5,6],"max_tokens":2}"#, false);
        assert!(st == 503 && head.to_ascii_lowercase().contains("retry-after:") && b.contains("no whole weights: no memory"), "{st} {b}");
        assert_eq!(ask(addr, "GET", "/ready", "", false).0, 503);
        assert_eq!((ask(addr, "GET", "/health", "", false).0, ask(addr, "GET", "/health_generate", "", false).0), (200, 503));
        assert_eq!((ask(addr, "POST", RESUME, "", true).0, ask(addr, "POST", PAUSE, "", true).0), (409, 409), "a resume does not open it");
        assert_eq!(update(addr, r#"{"path":"none"}"#).0, 404);
        assert_eq!(update(addr, r#"{"path":"b"}"#).0, 500);
        broken.store(false, SeqCst);
        assert_eq!(update(addr, r#"{"path":"b"}"#).0, 200);
        assert_eq!(reply(addr, 8).1, reply(serve(&d.at("b"), None, Default::default()).0, 8).1);
        assert_eq!(ask(addr, "GET", "/ready", "", false).0, 200);
    }

    /// A wake from the second level of sleep loads the weights that were served, or none: files that are others by then are refused with the reason, and not
    /// served under the old version, until an update succeeds; one asked for while it sleeps is taken.
    #[test]
    fn a_wake_loads_the_weights_that_were_served_or_none() {
        let d = Folder::new();
        d.two_sets();
        let (addr, rt) = serve(&d.at("a"), Some(&d.0), Default::default());
        let sleep = || assert_eq!(ask(addr, "POST", "/v1/glyd/sleep?level=2", "", true).0, 200);
        assert_eq!(update(addr, r#"{"path":"b","weight_version":"two"}"#).0, 200);
        let (_, served, _) = reply(addr, 8);
        sleep();
        let (v, woken, _) = reply(addr, 8);
        assert_eq!((woken, at(&v, &["weight_version"]).as_str()), (served, Some("two")));
        // (other values under the same names, of the same shapes and sizes)
        let refused = |says: &str| {
            let (st, _, b) = ask(addr, "POST", "/v1/completions", r#"{"prompt":[5,6],"max_tokens":2}"#, false);
            assert!(st == 503 && b.contains(says), "{st} {b}");
            assert_eq!(ask(addr, "GET", "/ready", "", false).0, 503);
        };
        sleep();
        std::fs::remove_dir_all(d.at("b")).unwrap();
        copy(&d.at("a"), &d.at("b"));
        refused("is not the file that was read");
        assert_eq!(update(addr, r#"{"path":"a","weight_version":"three"}"#).0, 200);
        assert_eq!(at(&reply(addr, 8).0, &["weight_version"]).as_str(), Some("three"));
        // (a directory that is gone, and the update that comes while the server sleeps)
        sleep();
        std::fs::rename(d.at("a"), d.at("moved")).unwrap();
        assert_eq!(update(addr, r#"{"path":"moved","weight_version":"four"}"#).0, 200);
        assert_eq!(at(&reply(addr, 8).0, &["weight_version"]).as_str(), Some("four"));
        #[cfg(unix)]
        {
            let away = Folder::new();
            std::fs::rename(d.at("moved"), away.at("moved")).unwrap();
            std::os::unix::fs::symlink(away.at("moved"), d.at("moved")).unwrap();
            assert!(rt.weights.again().unwrap_err().contains("not a directory under"));
        }
    }

    /// The pause: answered once what runs has ended, whole (`wait`) or cancelled (`abort`); new requests are refused until the resume; an update leaves a paused
    /// server paused.
    #[test]
    fn a_paused_server_ends_what_runs_and_takes_nothing_new() {
        let d = Folder::new();
        d.two_sets();
        let (addr, rt) = serve(&d.at("a"), Some(&d.0), Default::default());
        let tokens = |v: &Value| at(v, &["usage", "completion_tokens"]).as_u64().unwrap();
        for (path, body, resume, whole) in
            [(PAUSE, "", RESUME, true), (PAUSE, r#"{"mode":"abort"}"#, "/resume", false), ("/pause?mode=wait", "", "/continue_generation", true)]
        {
            let long = std::thread::spawn(move || reply(addr, 400).0);
            while rt.weights.answering.load(SeqCst) == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(ask(addr, "POST", path, body, true).0, 200, "{path}");
            assert_eq!(rt.weights.answering.load(SeqCst), 0, "answered once nothing is left");
            let n = tokens(&long.join().unwrap());
            assert!(if whole { n == 400 } else { n < 400 }, "{path} {body}: {n} tokens");
            let (st, head, b) = ask(addr, "POST", "/v1/completions", r#"{"prompt":[5,6],"max_tokens":2}"#, false);
            assert!(st == 503 && head.to_ascii_lowercase().contains("retry-after:") && b.contains("paused"), "{st} {b}");
            assert!(ask(addr, "GET", PAUSED_PATH, "", false).2.contains("true") && ask(addr, "GET", "/ready", "", false).0 == 503);
            assert_eq!(ask(addr, "GET", "/v1/models", "", false).0, 200);
            assert_eq!(ask(addr, "POST", resume, "", true).0, 200);
            assert_eq!(tokens(&reply(addr, 4).0), 4);
        }
        assert_eq!(ask(addr, "POST", "/pause?mode=keep", "", true).0, 400);
        assert_eq!(ask(addr, "POST", PAUSE, "", true).0, 200);
        assert_eq!(update(addr, r#"{"path":"b"}"#).0, 200);
        assert!(rt.weights.paused() && ask(addr, "POST", "/v1/completions", r#"{"prompt":[5,6],"max_tokens":2}"#, false).0 == 503);
        assert_eq!(ask(addr, "POST", RESUME, "", true).0, 200);
        // (SGLang's name and fields)
        let (st, _, b) =
            ask(addr, "POST", "/update_weights_from_disk", r#"{"model_path":"a","abort_all_requests":true,"keep_pause":true,"weight_version":7}"#, true);
        assert!(st == 200 && b.contains("\"success\":true") && b.contains("\"version\":\"7\"") && rt.weights.paused(), "{st} {b}");
    }

    #[test]
    fn an_update_is_asked_for_in_words_it_knows() {
        let ask = |t: &str| update_asked(&json::parse(t).unwrap());
        assert_eq!(ask(r#"{"path":"b"}"#), Ok(Asked { path: "b".into(), abort: false, version: None, keep_paused: false }));
        assert_eq!(
            ask(r#"{"path":"b","source":"disk","mode":"abort","keep_paused":true,"weight_version":"s-1"}"#),
            Ok(Asked { path: "b".into(), abort: true, version: Some("s-1".into()), keep_paused: true })
        );
        for (t, says) in [
            ("{}", "path: the directory"),
            (r#"{"path":"b","source":"nccl"}"#, "source: disk"),
            (r#"{"path":"b","mode":"keep"}"#, "mode: wait"),
            (r#"{"path":"b","flush_cache":false}"#, "never kept"),
            (r#"{"path":"b","load_format":"dummy"}"#, "load_format: not a field"),
            (r#"{"path":"b","weight_version":"a\r\nb"}"#, "weight_version: 1 to 128"),
            (r#"{"path":"b","weight_version":""}"#, "weight_version: 1 to 128"),
        ] {
            assert!(ask(t).unwrap_err().contains(says), "{t}");
        }
    }

    /// Two configs say the same model whatever their order, who wrote them and how a number is written; and the first key that differs is named.
    #[test]
    fn a_config_is_held_against_the_served_one() {
        let d = |a: &str, b: &str| differs(&json::parse(a).unwrap(), &json::parse(b).unwrap(), "");
        let a = r#"{"hidden_size":64,"eps":1e-06,"torch_dtype":"bfloat16","transformers_version":"5.1","sub":{"n":[1,2]},"x":null}"#;
        assert_eq!(d(a, r#"{"sub":{"n":[1,2]},"eps":0.000001,"hidden_size":64,"dtype":"bfloat16","_name_or_path":"/ckpt","use_cache":false}"#), None);
        for (b, at) in [
            (r#"{"hidden_size":65,"eps":1e-06,"dtype":"bfloat16","sub":{"n":[1,2]}}"#, "hidden_size"),
            (r#"{"hidden_size":64,"eps":1e-06,"dtype":"bfloat16","sub":{"n":[1,3]}}"#, "sub.n[1]"),
            (r#"{"hidden_size":64,"eps":1e-06,"dtype":"bfloat16"}"#, "sub"),
            (r#"{"hidden_size":64,"eps":1e-06,"dtype":"bfloat16","sub":{"n":[1,2]},"more":1}"#, "more"),
        ] {
            assert_eq!(d(a, b).as_deref(), Some(at), "{b}");
        }
        let said = |t: &str| said("tokenizer.json", t.as_bytes()).unwrap();
        assert_eq!(said(r#"{"a":1,"b":[2],"truncation":{"max":9}}"#), said(r#"{ "b": [2], "a": 1, "truncation": null }"#));
        assert_ne!(said(r#"{"a":1}"#), said(r#"{"a":2}"#));
    }

    /// A pack is held against the served one's level, layouts and tensors, not against its values' words and digests.
    #[test]
    fn a_pack_is_of_the_served_level() {
        let m = |layout: &str, rows: u32, sha: &str| {
            let t = format!(
                r#"{{"format":"glyd-v7","layout":"{layout}","packs":{{"m.q":{{"layout":"{layout}","shape":[{rows},64],"tiers":[1],"tensors":[{{"name":"m.q.weight","shape":[{rows},64],"sha256":"{sha}"}}]}}}}}}"#
            );
            Pack::of(&json::parse(&t).unwrap()).unwrap()
        };
        assert_eq!(m("i6", 64, "aa").same(&m("i6", 64, "bb")), Ok(()));
        assert!(m("i6", 64, "aa").same(&m("i4", 64, "aa")).unwrap_err().contains("wren"));
        assert!(m("i6", 64, "aa").same(&m("i6", 128, "aa")).unwrap_err().contains("the pack m.q"));
        let plain = Shape { config: Value::Null, texts: BTreeMap::new(), pack: None, tensors: BTreeMap::new() };
        let packed = Shape { pack: Some(m("i6", 64, "aa")), ..plain.clone() };
        assert!(packed.same(&plain).unwrap_err().contains("glyd pack MODEL OUT --level kestrel"));
        assert!(plain.same(&packed).unwrap_err().contains("the release as stored"));
    }
}
