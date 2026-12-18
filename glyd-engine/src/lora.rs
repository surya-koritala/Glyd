//! LoRA adapters (F4, issue 179): a PEFT adapter directory (`adapter_config.json` and `adapter_model.safetensors`) read, held to plain LoRA, and placed on
//! the products of the description the engine serves, so that a request that names the adapter (its `model`, as vLLM's `--lora-modules` adapters are
//! named; a variant's name, as Ollama's `ADAPTER`) runs with it.
//!
//! The arithmetic is the unmerged form: where the description multiplies a row x by a matrix W that the adapter adapts, the engine computes the base product
//! as it always does (at any level: penguin's lossless packs or a lossy level's), then adds the adapter's low-rank update to that product's output,
//! `y + s B (A x)`, with s = alpha / r (alpha / sqrt(r) for rsLoRA). The base's weights are never changed, so the base stays exact and several adapters
//! are served at once: each row of a pass carries its sequence's adapter (`Lora::ids`), and rows of different adapters run in the same pass. The update is
//! fp32 inside and rounded once into the product's bf16 output (kernels/lora.cu; `reference_add` is its CPU reference).
//!
//! A module is placed by its tensor's name: the adapter's `base_model.model.NAME.lora_A.weight` adapts the matrix `NAME.weight` of the checkpoint, which
//! the description stacks into one of its products (q, k and v one product; gate and up another), so the update lands on that product's output columns of
//! the matrix. What does not hold is refused in words: a feature that is not plain LoRA (DoRA, LoRA biases, modules saved whole, aLoRA, ...), a module the
//! description has no product of, a module it computes in an operation that takes no adapter (the experts of a mixture, a latent attention's own
//! products), a rank or a shape that is not the module's.

use crate::dev::Buf;
use crate::ffi::{err, Error, Result};
use std::path::{Path, PathBuf};

/// The adapter's configuration file, as PEFT saves it.
pub const CONFIG: &str = "adapter_config.json";
/// The adapter's weights, as PEFT saves them.
pub const WEIGHTS: &str = "adapter_model.safetensors";

/// What `--lora NAME=SOURCE` asks for: the name requests select it by, and its directory or Hub id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asked {
    pub name: String,
    pub source: String,
}

/// `--lora`'s value: NAME=SOURCE, a name of no spaces and no '=', a source that is a directory or a Hub id (ORG/NAME). Err: why not, in words.
pub fn parse_asked(v: &str) -> std::result::Result<Asked, String> {
    let Some((name, source)) = v.split_once('=') else {
        return Err(format!("--lora {v}: NAME=PATH_OR_REPO (the name requests select the adapter by, then its directory or Hub id)"));
    };
    let (name, source) = (name.trim(), source.trim());
    if name.is_empty() || name.len() > 128 || name.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(format!("--lora {v}: the adapter's name is 1 to 128 characters, no spaces"));
    }
    if source.is_empty() {
        return Err(format!("--lora {v}: no directory or Hub id after the '='"));
    }
    Ok(Asked { name: name.to_string(), source: source.to_string() })
}

/// An adapter's configuration as Glyd serves it: plain LoRA's rank and alpha, rsLoRA's scale, and the per-module ranks and alphas of PEFT's patterns.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub rank: usize,
    pub alpha: f64,
    pub rslora: bool,
    pub targets: Vec<String>,
    /// PEFT's `rank_pattern` and `alpha_pattern`: a key matches a module whose name it ends, at a '.' (plain names only).
    pub rank_pattern: Vec<(String, usize)>,
    pub alpha_pattern: Vec<(String, f64)>,
    pub base: Option<String>,
}

impl Config {
    /// The rank and the scale PEFT gives `module` (a module's name, without `.weight`): its pattern's where one ends it, else the adapter's.
    pub fn of(&self, module: &str) -> (usize, f32) {
        let ends = |key: &str| module == key || module.ends_with(&format!(".{key}"));
        let r = self.rank_pattern.iter().find(|(k, _)| ends(k)).map_or(self.rank, |x| x.1);
        let alpha = self.alpha_pattern.iter().find(|(k, _)| ends(k)).map_or(self.alpha, |x| x.1);
        (r, scale_of(r, alpha, self.rslora))
    }
}

/// The scale of an update of rank `r`: alpha / r, or alpha / sqrt(r) for rsLoRA (PEFT's `scaling`, vLLM's `vllm_lora_scaling_factor`).
pub fn scale_of(r: usize, alpha: f64, rslora: bool) -> f32 {
    let r = r.max(1) as f64;
    (if rslora { alpha / r.sqrt() } else { alpha / r }) as f32
}

/// PEFT's inits that change the base model's weights when PEFT loads the adapter (PiSSA, OLoRA, CorDA, LoftQ): the adapter is not an update of the
/// base as it is released. The inits that only set the adapter's first values are taken.
const INITS_TAKEN: &[&str] = &["gaussian", "eva", "orthogonal", "mica", "lora_ga"];

/// A pattern's keys, plain module names: a key with a regular expression's marks is refused (Glyd matches a name's end, not an expression).
fn pattern<T>(v: &serde_json::Value, key: &str, num: impl Fn(&serde_json::Value) -> Option<T>) -> std::result::Result<Vec<(String, T)>, String> {
    let mut out = Vec::new();
    for (k, x) in v.get(key).and_then(|p| p.as_object()).into_iter().flatten() {
        if k.chars().any(|c| "^$*+?()[]{}|\\".contains(c)) {
            return Err(format!("{key} key {k:?} is a regular expression: Glyd reads a pattern's keys as module names"));
        }
        out.push((k.clone(), num(x).ok_or_else(|| format!("{key}.{k} = {x}: not a positive number"))?));
    }
    Ok(out)
}

/// An adapter's configuration read from its `adapter_config.json`, held to plain LoRA: every PEFT feature that changes what the update is, or adds weights
/// beside it, is refused by its name.
pub fn read_config(text: &str) -> std::result::Result<Config, String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("{CONFIG}: {e}"))?;
    let peft = v.get("peft_type").and_then(|t| t.as_str()).unwrap_or("LORA");
    if !peft.eq_ignore_ascii_case("LORA") {
        return Err(format!("peft_type {peft}: Glyd serves LoRA adapters (peft_type LORA)"));
    }
    let on = |k: &str| v.get(k).is_some_and(|x| x.as_bool() == Some(true));
    let some = |k: &str| {
        v.get(k).is_some_and(|x| {
            !x.is_null() && x.as_bool() != Some(false) && x.as_array().is_none_or(|a| !a.is_empty()) && x.as_object().is_none_or(|o| !o.is_empty())
        })
    };
    // (each a feature that is not plain LoRA, by PEFT's name for it)
    let refused: [(bool, &str); 10] = [
        (on("use_dora"), "use_dora: DoRA (each column of the update renormed by a magnitude), not plain LoRA"),
        (on("lora_bias"), "lora_bias: a bias beside B, not plain LoRA"),
        (v.get("bias").and_then(|b| b.as_str()).is_some_and(|b| b != "none"), "bias: the adapter trains the base's biases too, not plain LoRA"),
        (some("modules_to_save"), "modules_to_save: whole modules saved beside the update (a head or an embedding), not plain LoRA"),
        (some("alora_invocation_tokens"), "alora_invocation_tokens: activated LoRA (aLoRA), which applies from a token sequence on"),
        (some("layer_replication"), "layer_replication: layers copied, not plain LoRA"),
        (some("use_bdlora") || on("use_qalora"), "a block-diagonal or quantization-aware LoRA (use_bdlora, use_qalora), not plain LoRA"),
        (on("fan_in_fan_out"), "fan_in_fan_out: weights stored [in, out] (Conv1D layers), which no description here has"),
        (some("target_parameters"), "target_parameters: LoRA on parameters (a mixture's experts), which Glyd does not place"),
        (some("trainable_token_indices"), "trainable_token_indices: rows of the embedding trained, not plain LoRA"),
    ];
    if let Some((_, why)) = refused.iter().find(|x| x.0) {
        return Err(format!("{why}: Glyd serves plain LoRA adapters"));
    }
    if let Some(init) = v.get("init_lora_weights").and_then(|i| i.as_str()) {
        if !INITS_TAKEN.contains(&init.to_ascii_lowercase().as_str()) {
            return Err(format!(
                "init_lora_weights {init:?}: this init changes the base model's weights when PEFT loads the adapter, so the update is not of the base as \
                 released (convert it with PEFT's path_initial_model_for_weight_conversion)"
            ));
        }
    }
    let rank = v.get("r").and_then(|r| r.as_u64()).filter(|&r| r > 0).ok_or("r: the rank, a whole number above 0")? as usize;
    // (PEFT's LoraConfig: lora_alpha 8 where it is not said)
    let alpha = match v.get("lora_alpha") {
        None | Some(serde_json::Value::Null) => 8.0,
        Some(a) => a.as_f64().filter(|a| a.is_finite()).ok_or("lora_alpha: a number")?,
    };
    let targets = match v.get("target_modules") {
        Some(serde_json::Value::Array(a)) => a.iter().filter_map(|t| t.as_str().map(str::to_string)).collect(),
        Some(serde_json::Value::String(s)) => vec![s.clone()],
        _ => Vec::new(),
    };
    Ok(Config {
        rank,
        alpha,
        rslora: on("use_rslora"),
        targets,
        rank_pattern: pattern(&v, "rank_pattern", |x| x.as_u64().filter(|&r| r > 0).map(|r| r as usize))?,
        alpha_pattern: pattern(&v, "alpha_pattern", |x| x.as_f64().filter(|a| a.is_finite()))?,
        base: v.get("base_model_name_or_path").and_then(|b| b.as_str()).map(str::to_string),
    })
}

/// An adapter's tensor by its name: the module it adapts (the base checkpoint's matrix `MODULE.weight`, as `MODULE`) and whether it is A. Err: a tensor
/// that is not a LoRA pair's, named (an embedding's LoRA, DoRA's magnitudes, a module saved whole).
pub fn tensor_of(name: &str) -> std::result::Result<(String, bool), String> {
    let n = name.strip_prefix("base_model.model.").unwrap_or(name);
    if let Some(m) = n.strip_suffix(".lora_A.weight") {
        return Ok((m.to_string(), true));
    }
    if let Some(m) = n.strip_suffix(".lora_B.weight") {
        return Ok((m.to_string(), false));
    }
    let why = if n.contains("lora_embedding_") {
        "an embedding's LoRA (lora_embedding_A/B), which Glyd does not place"
    } else if n.contains("lora_magnitude_vector") {
        "DoRA's magnitudes (lora_magnitude_vector), not plain LoRA"
    } else {
        "not a LoRA pair's A or B (a module saved whole, or a bias)"
    };
    Err(format!("{name}: {why}"))
}

/// One module's update: A [rank, cols] and B [rows, rank], bf16 words, and its scale. `words`: A's and B's lengths as read, which stay when the words
/// themselves are let go (`Adapter::shed`).
#[derive(Clone, Debug)]
pub struct Pair {
    /// The base checkpoint's matrix it adapts (`MODULE.weight`).
    pub matrix: String,
    pub rank: usize,
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub a: Vec<u16>,
    pub b: Vec<u16>,
    pub words: (usize, usize),
}

/// A PEFT LoRA adapter read from its directory, under the name requests select it by.
#[derive(Clone, Debug)]
pub struct Adapter {
    pub name: String,
    /// As it was given (a directory or a Hub id), and the directory it was read from.
    pub source: String,
    pub dir: PathBuf,
    pub config: Config,
    /// Its updates, one a module, by the matrix's name.
    pub pairs: Vec<Pair>,
    /// What its two files were as they were read: each one's path with every link resolved, and a SHA-256 of their bytes (`Seal`). An adapter read
    /// again (`Lora`'s host copies) is held to it.
    pub seal: Seal,
}

/// An adapter's two files as one reading found them: the configuration's and the weights' paths, links resolved (a Hub cache's snapshot links to its
/// blobs), and a SHA-256 of the configuration's bytes then the weights'.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Seal {
    pub files: Vec<PathBuf>,
    pub digest: String,
}

/// The adapter's two files read whole, once: their bytes, and the seal of those bytes. What is parsed is what was hashed.
struct Files {
    seal: Seal,
    config: Vec<u8>,
    weights: Vec<u8>,
}

/// The most bytes of an adapter's `adapter_config.json` read.
pub const MOST_CONFIG: u64 = 1 << 20;
/// The most bytes of an adapter's `adapter_model.safetensors` read (an adapter of rank 512 on every product of a 70B model is about 3 GiB).
pub const MOST_WEIGHTS: u64 = 8 << 30;
/// How long the reading of an adapter's two files may take (`read_in`): a file system that stops answering does not hold the reader past it.
pub const READ_TIME: std::time::Duration = std::time::Duration::from_secs(120);

/// The bytes a file is read in, the deadline looked at between them.
const READ_PIECE: u64 = 16 << 20;

/// The file `f` (opened without waiting: a pipe or a device in a file's place is never waited on) read whole through that one handle: a regular file of at
/// most `most` bytes, as the handle says, read to at most `most` bytes by `until`. `shown`: the file in words. Err: why not, in words.
fn read_handle(f: std::fs::File, shown: &str, most: u64, until: std::time::Instant) -> std::result::Result<Vec<u8>, String> {
    use std::io::Read;
    let m = f.metadata().map_err(|e| format!("{shown}: {e}"))?;
    if !m.is_file() {
        return Err(format!("{shown}: not a regular file (a pipe, a device or a folder is not read)"));
    }
    if m.len() > most {
        return Err(format!("{shown}: {} bytes, past the {most} an adapter's {} is read to", m.len(), shown.rsplit('/').next().unwrap_or(shown)));
    }
    let mut out = Vec::with_capacity(m.len() as usize);
    let mut r = f.take(most + 1);
    loop {
        if std::time::Instant::now() > until {
            return Err(format!("{shown}: not read within {} s (the file system is slow or does not answer)", READ_TIME.as_secs()));
        }
        match (&mut r).take(READ_PIECE).read_to_end(&mut out) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(format!("{shown}: {e}")),
        }
    }
    if out.len() as u64 > most {
        return Err(format!("{shown}: it grew past the {most} bytes an adapter's file is read to as it was read"));
    }
    Ok(out)
}

/// The flags every adapter file is opened with: never waiting for a writer (a pipe) or a device; closed in a child.
#[cfg(unix)]
const NO_WAIT: i32 = libc::O_NONBLOCK | libc::O_CLOEXEC;

/// `name` in the folder `dir` opened, a link at `name` never followed (`O_NOFOLLOW`), without waiting; a folder where `folder`. Err: the system's word.
#[cfg(unix)]
fn open_in(dir: &std::fs::File, name: &str, folder: bool) -> std::io::Result<std::fs::File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let c = std::ffi::CString::new(name).map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
    let flags = libc::O_RDONLY | libc::O_NOFOLLOW | NO_WAIT | if folder { libc::O_DIRECTORY } else { 0 };
    // SAFETY: `c` is a C string that lives through the call, `dir`'s descriptor is open; the descriptor returned is owned by the File made of it alone.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), c.as_ptr(), flags) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` was just opened and nothing else holds it.
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

/// The file at `path` opened without waiting (a pipe or a device is then refused as no regular file, not waited on).
fn open_no_wait(path: &Path) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut o, NO_WAIT);
    // (Windows: a link or a junction at the name, a reparse point, is opened as itself, not followed (FILE_FLAG_OPEN_REPARSE_POINT): the handle then says
    // it is no regular file, and it is refused; a pipe is no file of a folder there, and a folder is not opened as a file)
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::custom_flags(&mut o, OPEN_REPARSE_POINT);
    o.open(path)
}

/// Windows' FILE_FLAG_OPEN_REPARSE_POINT.
#[cfg(windows)]
const OPEN_REPARSE_POINT: u32 = 0x0020_0000;

/// What a file's open failed with, in words: a link that is not followed, a file that is not there, or the system's word.
fn open_words(shown: &str, e: &std::io::Error) -> String {
    #[cfg(unix)]
    if e.raw_os_error() == Some(libc::ELOOP) || e.raw_os_error() == Some(libc::ENOTDIR) {
        return format!(
            "{shown}: a link (or not a folder), which is not followed: an adapter loaded while the server runs is read only from within its directory"
        );
    }
    if e.kind() == std::io::ErrorKind::NotFound {
        return format!("{shown}: no such file (a PEFT adapter's directory holds {CONFIG} and {WEIGHTS})");
    }
    format!("{shown}: {e}")
}

/// The adapter files in `dir` read whole, each once, and hashed as read: each opened without waiting and read through that handle, a regular file of a bounded
/// size (`read_handle`). Err: a file that cannot be read, in words.
fn read_files(dir: &Path) -> std::result::Result<Files, String> {
    // (no deadline of its own: a start's or a reading again of an adapter of the server's own folders; the load route's is `read_in`)
    let until = std::time::Instant::now() + std::time::Duration::from_secs(365 * 24 * 3600);
    let mut read = Vec::new();
    for (name, most) in [(CONFIG, MOST_CONFIG), (WEIGHTS, MOST_WEIGHTS)] {
        let path = dir.join(name);
        let real = std::fs::canonicalize(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let shown = real.display().to_string();
        let f = open_no_wait(&real).map_err(|e| format!("{shown}: {e}"))?;
        read.push((real, read_handle(f, &shown, most, until)?));
    }
    Ok(sealed(read))
}

/// The two files' paths and bytes (the configuration's, then the weights'), sealed.
fn sealed(mut read: Vec<(PathBuf, Vec<u8>)>) -> Files {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for (_, b) in &read {
        h.update((b.len() as u64).to_le_bytes());
        h.update(b);
    }
    let (wpath, weights) = read.pop().unwrap_or_default();
    let (cpath, config) = read.pop().unwrap_or_default();
    Files { seal: Seal { files: vec![cpath, wpath], digest: h.finalize().iter().map(|b| format!("{b:02x}")).collect() }, config, weights }
}

/// Adapter `name` of the server's adapter directory `dir` (`--lora-dir`, its links resolved at start) read as the load route reads it (#1329): the folder
/// `dir/name` and each of its two files opened by name from the handle of the folder above, never through a link (`O_NOFOLLOW`), and without waiting; each
/// file checked on its handle (a regular file, of at most its size) and read through that one handle, both by `until`. So a name swapped for a link, a pipe
/// or a device between a check and the read is refused, never read from outside `dir` and never waited on. The words name the adapter, not the server's
/// paths.
#[cfg(unix)]
pub fn read_in(dir: &Path, name: &str, until: std::time::Instant) -> std::result::Result<Adapter, String> {
    let top = {
        let mut o = std::fs::OpenOptions::new();
        o.read(true);
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut o, libc::O_DIRECTORY | NO_WAIT);
        o.open(dir).map_err(|e| format!("the adapter directory: {e}"))?
    };
    let folder = open_in(&top, name, true).map_err(|e| open_words(name, &e))?;
    if !folder.metadata().map_err(|e| format!("{name}: {e}"))?.is_dir() {
        return Err(format!("{name}: not a directory of the server's adapter directory"));
    }
    let at = dir.join(name);
    let mut read = Vec::new();
    for (file, most) in [(CONFIG, MOST_CONFIG), (WEIGHTS, MOST_WEIGHTS)] {
        let shown = format!("{name}/{file}");
        let f = match open_in(&folder, file, false) {
            Ok(f) => f,
            Err(e) if file == WEIGHTS && e.kind() == std::io::ErrorKind::NotFound && open_in(&folder, "adapter_model.bin", false).is_ok() => {
                return Err(format!(
                    "{name}/adapter_model.bin: a pickle, which Glyd does not read: save the adapter as {WEIGHTS} (PEFT's save_pretrained does by default)"
                ))
            }
            Err(e) => return Err(open_words(&shown, &e)),
        };
        read.push((at.join(file), read_handle(f, &shown, most, until)?));
    }
    adapter_of(name, name, &at, sealed(read))
}

/// `read_in` where the system has no `openat` (Windows): each file opened by its path and checked and read through that handle.
#[cfg(not(unix))]
pub fn read_in(dir: &Path, name: &str, until: std::time::Instant) -> std::result::Result<Adapter, String> {
    let at = dir.join(name);
    // (the folder looked at without following a link or a junction; each file is then opened as itself, a reparse point refused on its handle,
    // `open_no_wait`. Windows has no open relative to a folder's handle here, so the folder is checked by its path, once)
    match std::fs::symlink_metadata(&at) {
        Ok(m) if m.is_dir() && !m.file_type().is_symlink() => {}
        Ok(_) => {
            return Err(format!(
                "{name}: a link (or not a folder), which is not followed: an adapter loaded while the server runs is read only from within its directory"
            ))
        }
        Err(e) => return Err(open_words(name, &e)),
    }
    let mut read = Vec::new();
    for (file, most) in [(CONFIG, MOST_CONFIG), (WEIGHTS, MOST_WEIGHTS)] {
        let shown = format!("{name}/{file}");
        let f = open_no_wait(&at.join(file)).map_err(|e| open_words(&shown, &e))?;
        read.push((at.join(file), read_handle(f, &shown, most, until)?));
    }
    adapter_of(name, name, &at, sealed(read))
}

impl Adapter {
    /// The adapter's bytes once on the GPU (bf16 A and B).
    pub fn bytes(&self) -> usize {
        self.pairs.iter().map(|p| 2 * (p.words.0 + p.words.1)).sum()
    }

    /// Its A and B words let go (its shapes and seal kept): an adapter past the host's copies is read again when asked for.
    pub fn shed(&mut self) {
        for p in &mut self.pairs {
            (p.a, p.b) = (Vec::new(), Vec::new());
        }
    }
}

/// A safetensors file's tensors from its bytes `buf`: each one's name, dtype, shape and bytes, checked as `glyd_gpu::safetensors::File::open` checks a
/// file (the header within the bytes, each tensor's bytes its dtype by its shape, the tensors back to back to the end).
fn tensors_in(buf: &[u8]) -> std::result::Result<Vec<(String, String, Vec<usize>, std::ops::Range<usize>)>, String> {
    use glyd_gpu::json::Value;
    let n = buf.get(..8).map(|b| u64::from_le_bytes(b.try_into().unwrap_or([0; 8]))).ok_or("not a safetensors file")?;
    let start = usize::try_from(n).ok().and_then(|n| n.checked_add(8)).filter(|&s| s <= buf.len() && n <= 100 << 20).ok_or("a header past the file")?;
    let text = std::str::from_utf8(&buf[8..start]).map_err(|_| "a header not UTF-8")?;
    let header = glyd_gpu::json::parse(text)?;
    let mut out = Vec::new();
    for (name, t) in header.as_object().ok_or("a header not an object")? {
        if name == "__metadata__" {
            continue;
        }
        let dtype = t.get("dtype").and_then(Value::as_str).ok_or_else(|| format!("{name}: no dtype"))?;
        let shape = t.get("shape").and_then(Value::as_u64s).ok_or_else(|| format!("{name}: no shape"))?;
        let offs = t.get("data_offsets").and_then(Value::as_u64s).filter(|o| o.len() == 2).ok_or_else(|| format!("{name}: no data_offsets"))?;
        let width: u64 = match dtype {
            "BF16" | "F16" => 2,
            "F32" => 4,
            d => return Err(format!("{name}: dtype {d}, where an adapter's A and B are BF16, F16 or F32")),
        };
        let bytes = shape.iter().try_fold(width, |a, &d| a.checked_mul(d)).ok_or_else(|| format!("{name}: a shape too large"))?;
        let (a, b) = (offs[0], offs[1]);
        if a > b || b - a != bytes {
            return Err(format!("{name}: data_offsets {offs:?} are not its dtype by its shape"));
        }
        let range = usize::try_from(a).ok().zip(usize::try_from(b).ok()).and_then(|(a, b)| Some(start.checked_add(a)?..start.checked_add(b)?));
        let range = range.filter(|r| r.end <= buf.len()).ok_or_else(|| format!("{name}: its bytes past the file"))?;
        out.push((name.clone(), dtype.to_string(), shape.iter().map(|&d| d as usize).collect(), range));
    }
    let mut spans: Vec<_> = out.iter().map(|t| t.3.clone()).collect();
    spans.sort_by_key(|r| r.start);
    let mut pos = start;
    for r in spans {
        if r.start != pos {
            return Err("tensors' bytes not back to back".to_string());
        }
        pos = r.end;
    }
    if pos != buf.len() {
        return Err(format!("{} bytes past the last tensor", buf.len() - pos));
    }
    Ok(out)
}

/// A tensor's bytes as bf16 words: BF16 as stored, F16 and F32 each rounded to the nearest bf16 once (an adapter saved in fp32 is held as vLLM holds it,
/// in the model's bf16).
fn words(dtype: &str, bytes: &[u8]) -> Vec<u16> {
    match dtype {
        "BF16" => bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(),
        "F16" => bytes.chunks_exact(2).map(|b| crate::weights::bf16_bits(f16_to_f32(u16::from_le_bytes([b[0], b[1]])))).collect(),
        _ => bytes.chunks_exact(4).map(|b| crate::weights::bf16_bits(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect(),
    }
}

/// An IEEE half's value.
fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, _) => {
            // (a subnormal: normalized)
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (s << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (31, 0) => (s << 31) | 0x7f80_0000,
        (31, _) => (s << 31) | 0x7fc0_0000,
        _ => (s << 31) | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// The adapter in `dir` under `name` (`source` as it was given): its configuration held to plain LoRA, and each module's A and B, their shapes held to
/// the module's rank (its pattern's where one names it). The two files are read whole once, hashed, and parsed from those bytes (`Files`). Err: what is
/// not so, in words.
pub fn read_dir(name: &str, source: &str, dir: &Path) -> std::result::Result<Adapter, String> {
    let (cfg_path, wpath) = (dir.join(CONFIG), dir.join(WEIGHTS));
    if !cfg_path.exists() {
        return Err(format!("{}: no such file (a PEFT adapter's directory holds {CONFIG} and {WEIGHTS})", cfg_path.display()));
    }
    if !wpath.exists() {
        let bin = dir.join("adapter_model.bin");
        return Err(if bin.exists() {
            format!("{}: a pickle, which Glyd does not read: save the adapter as {WEIGHTS} (PEFT's save_pretrained does by default)", bin.display())
        } else {
            format!("{}: no such file (a PEFT adapter's directory holds {CONFIG} and {WEIGHTS})", wpath.display())
        });
    }
    adapter_of(name, source, dir, read_files(dir)?)
}

/// The adapter `name` (`source` as it was given) of the files `files` read from `dir`, held as `read_dir` says.
fn adapter_of(name: &str, source: &str, dir: &Path, files: Files) -> std::result::Result<Adapter, String> {
    let (cfg_path, wpath) = (dir.join(CONFIG), dir.join(WEIGHTS));
    let text = std::str::from_utf8(&files.config).map_err(|_| format!("{}: not UTF-8", cfg_path.display()))?;
    let config = read_config(text)?;
    let tensors = tensors_in(&files.weights).map_err(|e| format!("{}: {e}", wpath.display()))?;
    let mut halves: std::collections::BTreeMap<String, [Option<usize>; 2]> = Default::default();
    for (i, (t, _, _, _)) in tensors.iter().enumerate() {
        let (module, is_a) = tensor_of(t)?;
        halves.entry(module).or_default()[usize::from(!is_a)] = Some(i);
    }
    if halves.is_empty() {
        return Err(format!("{}: no LoRA tensors", wpath.display()));
    }
    let mut pairs = Vec::with_capacity(halves.len());
    for (module, [a, b]) in halves {
        let (Some(a), Some(b)) = (a, b) else { return Err(format!("{module}: an A without its B, or a B without its A")) };
        let (ta, tb) = (&tensors[a], &tensors[b]);
        let (aw, ash) = (words(&ta.1, &files.weights[ta.3.clone()]), &ta.2);
        let (bw, bsh) = (words(&tb.1, &files.weights[tb.3.clone()]), &tb.2);
        let (rank, scale) = config.of(&module);
        let (r, cols) = match ash[..] {
            [r, c] => (r, c),
            _ => return Err(format!("{}: shape {ash:?}, where A is [rank, in]", ta.0)),
        };
        let (rows, rb) = match bsh[..] {
            [o, r] => (o, r),
            _ => return Err(format!("{}: shape {bsh:?}, where B is [out, rank]", tb.0)),
        };
        if r != rank || rb != rank {
            return Err(format!("{module}: A is {ash:?} and B {bsh:?}, where the adapter's rank for it is {rank} (r, or its rank_pattern)"));
        }
        if aw.iter().chain(&bw).any(|&w| (w & 0x7f80) == 0x7f80) {
            return Err(format!("{module}: A or B holds a value that is not a finite number"));
        }
        let words = (aw.len(), bw.len());
        pairs.push(Pair { matrix: format!("{module}.weight"), rank, rows, cols, scale, a: aw, b: bw, words });
    }
    Ok(Adapter { name: name.to_string(), source: source.to_string(), dir: dir.to_path_buf(), config, pairs, seal: files.seal })
}

/// Where `source` is: a directory that holds an adapter, else a Hub id whose adapter files are downloaded (or found in the cache) now. Err: neither, in words.
pub fn find(source: &str) -> std::result::Result<PathBuf, String> {
    find_in(source, &crate::hub::hub_cache(), crate::hub::offline())
}

/// `find`, with the Hub's cache `cache`: offline (`--offline`, HF_HUB_OFFLINE: as `glyd service` starts a variant's server without `--allow-pull`), a
/// Hub id is its snapshot in that cache that holds both files (`cached`), and nothing is asked of the network. Before, the Hub was asked offline too and
/// the adapter refused though it was in the cache (a variant made with `ADAPTER ORG/NAME`, served by the service: the audit of 2026-12-09).
fn find_in(source: &str, cache: &Path, offline: bool) -> std::result::Result<PathBuf, String> {
    let p = Path::new(source);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    let hub_id = source.split('/').count() == 2 && !source.starts_with(['.', '/', '~']) && !source.contains('\\');
    if !hub_id {
        return Err(format!("{source}: no such directory, and not a Hub id (ORG/NAME)"));
    }
    let (repo, rev) = source.split_once('@').map_or((source, "main"), |(r, v)| (r, v));
    if offline {
        return cached(cache, repo, rev).ok_or_else(|| format!("{source}: {}", crate::hub::offline_refusal(repo).0));
    }
    let hub = crate::hub::Hub::from_env();
    let remote = hub.list(repo, rev).map_err(|e| format!("{source}: {e}"))?;
    let wanted: Vec<crate::hub::Entry> = remote.files.iter().filter(|e| e.path == CONFIG || e.path == WEIGHTS).cloned().collect();
    if !wanted.iter().any(|e| e.path == CONFIG) {
        return Err(format!("{source}: the repo has no {CONFIG}: not a PEFT adapter"));
    }
    if !wanted.iter().any(|e| e.path == WEIGHTS) {
        return Err(format!("{source}: the repo has no {WEIGHTS} (a pickle's adapter_model.bin is not read)"));
    }
    let dir = hub.fetch(&remote, &wanted, &|_, _| {}).map_err(|e| format!("{source}: {e}"))?;
    // (the commit recorded under the name asked, `refs/main`, as a model's download records it: an offline lookup by the name finds the snapshot)
    hub.pin(&remote).map_err(|e| format!("{source}: {e}"))?;
    Ok(dir)
}

/// The snapshot of the Hub id `repo` at `rev` (a name the cache's refs hold, as `main`, or a commit) in the Hub's cache `cache` that holds an adapter's
/// two files, as a download left them; else None. `main` where the refs do not hold it (a download by an earlier Glyd, which recorded no name) is the
/// repo's one snapshot that holds both files, where there is exactly one.
fn cached(cache: &Path, repo: &str, rev: &str) -> Option<PathBuf> {
    let folder = crate::hub::repo_folder(cache, repo);
    let holds = |snap: &Path| [CONFIG, WEIGHTS].iter().all(|f| snap.join(f).is_file());
    if let Ok(commit) = std::fs::read_to_string(folder.join("refs").join(rev)) {
        return Some(folder.join("snapshots").join(commit.trim())).filter(|s| holds(s));
    }
    let named = folder.join("snapshots").join(rev);
    if holds(&named) {
        return Some(named);
    }
    if rev != "main" {
        return None;
    }
    let mut all = std::fs::read_dir(folder.join("snapshots")).ok()?.flatten().map(|e| e.path()).filter(|s| holds(s));
    match (all.next(), all.next()) {
        (Some(one), None) => Some(one),
        _ => None,
    }
}

/// The adapters `--lora` asks for, read one at a time: each one's directory found (downloaded where it is a Hub id) and held to plain LoRA, the words of
/// the first `keep` kept (the host's copies, `Pool`) and the rest's let go as each is read (`Adapter::shed`), so that the memory held is `keep`
/// adapters', not every adapter's. Two of one name are refused.
pub fn read_all(asked: &[Asked], keep: usize) -> std::result::Result<Vec<Adapter>, String> {
    let mut out: Vec<Adapter> = Vec::new();
    for (i, a) in asked.iter().enumerate() {
        if out.iter().any(|o| o.name == a.name) {
            return Err(format!("--lora {}: two adapters of that name", a.name));
        }
        let dir = find(&a.source).map_err(|e| format!("--lora {}: {e}", a.name))?;
        let mut ad = read_dir(&a.name, &a.source, &dir).map_err(|e| format!("--lora {} ({}): {e}", a.name, a.source))?;
        if i >= keep {
            ad.shed();
        }
        out.push(ad);
    }
    Ok(out)
}

// ---- where an adapter's modules land on a description --------------------------------------------------------------------------------------------------

/// One product of the description an adapter's module lands on: op `op` of layer `layer`, its matrix `w`, the module's rows `col` .. `col + rows` of the
/// product's output (each row of the output `stride` wide), and the adapter's pair, whose B rows `first` .. `first + rows` they are (all of B, from 0,
/// unless the product reads some rows of the matrix).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Landing {
    pub layer: usize,
    pub op: usize,
    pub w: usize,
    pub col: usize,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub pair: usize,
    pub first: usize,
}

/// The rows each member of `item` takes in its product's output, in order: (the matrix it reads, its first row, its rows). None where a member's shape is not
/// known, or the item stacks a member in a form an adapter's B cannot follow (two halves interleaved, a matrix stored turned).
fn member_rows(item: &crate::weights::Item, dims: &dyn Fn(&str) -> Option<Vec<usize>>) -> Option<Vec<(String, usize, usize)>> {
    let mut at = 0usize;
    let mut out = Vec::new();
    for (i, m) in item.members.iter().enumerate() {
        if m == crate::weights::ZERO_ROWS && i + 1 == item.members.len() {
            break;
        }
        if crate::weights::member_halves(m).is_some() || crate::weights::member_turned(m).is_some() {
            return None;
        }
        let rows = if item.members.len() == 1 { item.rows } else { crate::weights::member_shape(m, dims)?.0 };
        out.push((m.clone(), at, rows));
        at += rows;
    }
    (at <= item.rows).then_some(out)
}

/// Where each of an adapter's pairs lands on the description `d` (its layers' products: `Op::Linear`, `Op::LinearAt` and the gate and up product of
/// `Op::GateUpSilu`), the products' members' shapes by `dims`. A module lands where its matrix is a member of a product's matrix, or some rows of one (a
/// member cut from a stored matrix: B's rows cut alike). Err: a module that lands nowhere (the description has no product of it, or computes it in another
/// operation), or whose shape is not its member's, in words.
pub(crate) fn land(
    layers: &[Vec<crate::dynamic::Op>],
    mats: &[crate::weights::Item],
    dims: &dyn Fn(&str) -> Option<Vec<usize>>,
    pairs: &[Pair],
) -> std::result::Result<Vec<Landing>, String> {
    use crate::dynamic::Op;
    let mut out = Vec::new();
    let mut landed = vec![false; pairs.len()];
    // (the matrices the layers' other operations read: a module of one of these is computed where no adapter is taken)
    let mut elsewhere: std::collections::BTreeMap<usize, String> = Default::default();
    for (l, ops) in layers.iter().enumerate() {
        for (i, op) in ops.iter().enumerate() {
            let w = match *op {
                Op::Linear { w, .. } | Op::LinearAt { w, .. } | Op::GateUpSilu { w, .. } => w,
                _ => {
                    let label = format!("{op:?}").split([' ', '(', '{']).next().unwrap_or("").to_string();
                    for w in op.mats() {
                        elsewhere.entry(w).or_insert_with(|| label.clone());
                    }
                    continue;
                }
            };
            let Some(item) = mats.get(w) else { continue };
            let wanted: Vec<usize> = (0..pairs.len()).filter(|&k| item.members.iter().any(|m| member_of(m, &pairs[k].matrix))).collect();
            if wanted.is_empty() {
                continue;
            }
            let Some(rows) = member_rows(item, dims) else {
                return Err(format!(
                    "{}: its product ({}) stacks a matrix whose shape is not known, or one stored in a form an adapter cannot follow (interleaved halves, \
                     turned)",
                    pairs[wanted[0]].matrix,
                    item.members.join(" + ")
                ));
            };
            for k in wanted {
                let p = &pairs[k];
                for (m, at, n) in rows.iter().filter(|(m, _, _)| member_of(m, &p.matrix)) {
                    // (some rows of the matrix: B's own rows of them)
                    let (first, count) = match crate::weights::member_rows(m) {
                        Some((_, a, b)) => (a, b - a),
                        None => (0, *n),
                    };
                    if p.cols != item.cols || first + count > p.rows || (crate::weights::member_rows(m).is_none() && p.rows != *n) {
                        return Err(format!(
                            "{}: A is [{}, {}] and B [{}, {}], where the matrix is [{n}, {}] in the model",
                            p.matrix, p.rank, p.cols, p.rows, p.rank, item.cols
                        ));
                    }
                    out.push(Landing { layer: l, op: i, w, col: *at, rows: count, cols: item.cols, stride: item.rows, pair: k, first });
                    landed[k] = true;
                }
            }
        }
    }
    if let Some(k) = landed.iter().position(|&l| !l) {
        let m = &pairs[k].matrix;
        let label = mats.iter().position(|it| it.members.iter().any(|x| member_of(x, m))).and_then(|w| elsewhere.get(&w));
        return Err(match label {
            Some(op) => format!("{m}: the model computes it in an operation that takes no adapter ({op})"),
            None => format!(
                "{m}: the model's description has no product of this matrix (a module of another family, or one Glyd's description of it does not have)"
            ),
        });
    }
    Ok(out)
}

/// Whether the item member `m` reads the matrix `matrix` (the whole of it, or rows of it).
fn member_of(m: &str, matrix: &str) -> bool {
    m == matrix || crate::weights::member_rows(m).is_some_and(|(n, _, _)| n == matrix)
}

/// B's rows `first..first + count` ([rows, rank] words), the whole where they are all of it. Err: rows past B's, in words.
fn b_rows(p: &Pair, first: usize, count: usize) -> std::result::Result<Vec<u16>, String> {
    first
        .checked_add(count)
        .and_then(|end| p.b.get(first.checked_mul(p.rank)?..end.checked_mul(p.rank)?))
        .map(<[u16]>::to_vec)
        .ok_or_else(|| format!("{}: rows {first} to {} of a B of {} words at rank {}", p.matrix, first + count, p.b.len(), p.rank))
}

// ---- the CPU reference ------------------------------------------------------------------------------------------------------------------------------------

/// The CPU reference of the update kernels/lora.cu adds (f32 throughout, as fp32 inside the kernels): `y` [n, stride] holds the base product's output
/// (bf16 values); each row r whose adapter is given (`ids[r]`: an index into `adapters`, or None) gets, on its columns `col..col + out`, y += s B (A x_r),
/// rounded to bf16 once. `adapters[k]` is (A [rank, cols], B [out, rank], s) as f32.
#[allow(clippy::type_complexity)]
pub fn reference_add(x: &[f32], cols: usize, y: &mut [f32], stride: usize, col: usize, ids: &[Option<usize>], adapters: &[(&[f32], &[f32], f32)]) {
    let bf = crate::kern35::bf16_round;
    for (r, id) in ids.iter().enumerate() {
        let Some(&(a, b, s)) = id.and_then(|k| adapters.get(k)) else { continue };
        let rank = a.len() / cols.max(1);
        let out = b.len() / rank.max(1);
        let xr = &x[r * cols..(r + 1) * cols];
        let t: Vec<f32> = (0..rank).map(|j| s * a[j * cols..(j + 1) * cols].iter().zip(xr).map(|(p, q)| p * q).sum::<f32>()).collect();
        for o in 0..out {
            let u: f32 = (0..rank).map(|j| t[j] * b[o * rank + j]).sum();
            let at = &mut y[r * stride + col + o];
            *at = bf(*at + u);
        }
    }
}

// ---- the adapters on the GPU ------------------------------------------------------------------------------------------------------------------------------

/// One product's update on the GPU: its output's columns `col..col + rows`, each adapter's A and B there in one stack (A bf16 [adapters, rank, cols], B
/// bf16 [adapters, rows, rank], the stack's rank the largest of the adapters'; zeros past an adapter's own rank), and each adapter's scale (0 where the
/// adapter does not adapt it).
pub(crate) struct Target {
    pub col: usize,
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub a: Buf,
    pub b: Buf,
    pub scale: Buf,
}

/// What a served adapter is, for `/v1/models` and `/v1/glyd/info`.
#[derive(Clone, Debug, PartialEq)]
pub struct Served {
    pub name: String,
    /// The engine's number of this version of the adapter (1-based), which a request that names it runs with; 0 for its place in the set's list (the
    /// adapters given at start). A version loaded while the server runs has a number of its own, never one another version had.
    pub k: u32,
    /// Its version: 1 for an adapter given at start, one more for each load of that name while the server runs (`Registry::load`).
    pub version: u32,
    pub source: String,
    pub dir: String,
    pub rank: usize,
    pub alpha: f64,
    pub rslora: bool,
    pub scale: f32,
    pub modules: usize,
    pub targets: Vec<String>,
    pub bytes: usize,
}

/// The adapters a server serves (`runtime::context::Context::adapters`): each one's description, and the one a request that names none runs with (0: the
/// base model; k: the k-th adapter, a variant's served by its name).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Set {
    pub list: Vec<Served>,
    pub default: u32,
}

impl Set {
    /// The engine's number of the adapter at place `i` of the list: its own (`Served::k`), else its place (1-based).
    pub fn k_at(&self, i: usize) -> u32 {
        self.list.get(i).map_or(0, |a| if a.k > 0 { a.k } else { i as u32 + 1 })
    }

    /// The adapter a request's `model` selects: the adapter of that name, else the default.
    pub fn select(&self, model: Option<&str>) -> u32 {
        model.and_then(|m| self.list.iter().position(|a| a.name == m)).map_or(self.default, |i| self.k_at(i))
    }

    /// The name of adapter `k` (the engine's number), where the list has it.
    pub fn name(&self, k: u32) -> Option<&str> {
        (k > 0).then(|| (0..self.list.len()).find(|&i| self.k_at(i) == k)).flatten().map(|i| self.list[i].name.as_str())
    }
}

/// The engine's number a request runs with whose `model` names an adapter that was unloaded while the server runs: the engine refuses it in words
/// (`Lora::set_slot`), never the base model's answer in its place.
pub const UNLOADED: u32 = u32::MAX;

/// The most adapters a server serves by name at once, those given at start among them, and the most versions it loads while it runs (each a number of
/// its own, never given again): past either a load is refused in words.
pub const MOST_SERVED: usize = 256;
pub const MOST_LOADS: u32 = 4096;

/// The adapters a server serves (`runtime::context::Context::adapters`), as they change while it runs (`POST /v1/load_lora_adapter` and
/// `/v1/unload_lora_adapter`, src/server/adapters.rs): the set served now, the names unloaded (a request that names one is refused, not answered by the
/// base model), the versions replaced or unloaded that the engine still holds (let go once no sequence runs with them), each version's name (a reply
/// names the version its request began with), and the engine's next number.
#[derive(Default)]
pub struct Registry {
    inner: std::sync::RwLock<Option<Reg>>,
}

#[derive(Clone, Default)]
struct Reg {
    set: Set,
    unloaded: std::collections::BTreeSet<String>,
    retired: Vec<u32>,
    names: std::collections::BTreeMap<u32, String>,
    next: u32,
}

impl Reg {
    /// Every adapter's number made its own (`Served::k`), so that a change to the list moves none to another's number.
    fn fix(&mut self) {
        for i in 0..self.set.list.len() {
            let k = self.set.k_at(i);
            self.set.list[i].k = k;
        }
    }
}

impl Registry {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, Option<Reg>> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Option<Reg>> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    /// The adapters given at start (once; later calls change nothing). Err: it was set already.
    pub fn set(&self, set: Set) -> std::result::Result<(), Set> {
        let mut g = self.write();
        if g.is_some() {
            return Err(set);
        }
        let names = (0..set.list.len()).map(|i| (set.k_at(i), set.list[i].name.clone())).collect::<std::collections::BTreeMap<_, _>>();
        let next = names.keys().max().copied().unwrap_or(0) + 1;
        *g = Some(Reg { set, names, next, ..Reg::default() });
        Ok(())
    }

    /// The set served now, where the server serves adapters.
    pub fn get(&self) -> Option<Set> {
        self.read().as_ref().map(|r| r.set.clone())
    }

    /// The engine's number a request's `model` runs with: the adapter of that name served now; `UNLOADED` for a name unloaded while the server runs; else
    /// the default (the base model, or a variant's own adapter).
    pub fn select(&self, model: Option<&str>) -> u32 {
        let g = self.read();
        let Some(r) = g.as_ref() else { return 0 };
        match model {
            Some(m) if !r.set.list.iter().any(|a| a.name == m) && r.unloaded.contains(m) => UNLOADED,
            _ => r.set.select(model),
        }
    }

    /// The name of the adapter version `k` (the engine's number), served now or not: a reply names the version its request began with.
    pub fn name(&self, k: u32) -> Option<String> {
        self.read().as_ref().and_then(|r| r.names.get(&k).cloned())
    }

    /// The number the next version loaded takes, and whether one may be loaded under `name` (Err: why not, in words, with the status). `inplace`: a version
    /// of a name served replaces it (vLLM's `load_inplace`); without it a name served is refused.
    pub fn next(&self, name: &str, inplace: bool) -> std::result::Result<u32, (u16, String)> {
        let g = self.read();
        let Some(r) = g.as_ref() else {
            return Err((
                404,
                "this server serves no LoRA adapters: adapters are loaded beside those it started with (glyd serve MODEL --lora-dir DIR)".into(),
            ));
        };
        let served = r.set.list.iter().any(|a| a.name == name);
        if served && !inplace {
            return Err((400, format!("adapter {name} is loaded: load_inplace true loads a new version of it in its place")));
        }
        if !served && r.set.list.len() >= MOST_SERVED {
            return Err((409, format!("{MOST_SERVED} adapters are served, the most a server serves: unload one first")));
        }
        if r.next > MOST_LOADS {
            return Err((409, format!("{MOST_LOADS} versions were loaded while this server ran, the most it loads: start it again")));
        }
        Ok(r.next)
    }

    /// Version `s` (the engine's number `s.k`, which `next` gave) served under its name from now on: a request that names it runs with it; the version it
    /// replaces is retired (the requests that began with it run on with it). Its version number is one more than the one it replaces. Returns it and the
    /// retired version's number.
    pub fn load(&self, mut s: Served) -> (u32, Option<u32>) {
        let mut g = self.write();
        let r = g.get_or_insert_with(Reg::default);
        r.fix();
        let at = r.set.list.iter().position(|a| a.name == s.name);
        s.version = at.map_or(1, |i| r.set.list[i].version + 1);
        let version = s.version;
        r.next = r.next.max(s.k + 1);
        r.names.insert(s.k, s.name.clone());
        r.unloaded.remove(&s.name);
        let old = match at {
            Some(i) => {
                let old = r.set.k_at(i);
                r.set.list[i] = s;
                r.retired.push(old);
                Some(old)
            }
            None => {
                r.set.list.push(s);
                None
            }
        };
        (version, old)
    }

    /// Adapter `name` unloaded: no request runs with it from now on (one that names it is refused in words); the engine's number of the version that was
    /// served, retired. None: no adapter of that name is served. A variant's own adapter, a request's default, is not unloaded.
    pub fn unload(&self, name: &str) -> std::result::Result<u32, (u16, String)> {
        let mut g = self.write();
        let Some(r) = g.as_mut() else { return Err((404, format!("no adapter {name} is served"))) };
        let Some(i) = r.set.list.iter().position(|a| a.name == name) else { return Err((404, format!("no adapter {name} is served"))) };
        let k = r.set.k_at(i);
        if r.set.default == k {
            return Err((400, format!("adapter {name} is what every request to this server runs with (a variant's adapter): it is not unloaded")));
        }
        r.fix();
        r.set.list.remove(i);
        r.unloaded.insert(name.to_string());
        r.retired.push(k);
        Ok(k)
    }

    /// Adapter `name` served again as it was (an unload that could not finish: its requests ran on past the wait), at its number `k`.
    pub fn restore(&self, s: Served) {
        let mut g = self.write();
        let Some(r) = g.as_mut() else { return };
        r.retired.retain(|&x| x != s.k);
        r.unloaded.remove(&s.name);
        r.set.list.push(s);
    }

    /// The adapter served under `name` now, as it is listed.
    pub fn served(&self, name: &str) -> Option<Served> {
        let g = self.read();
        let r = g.as_ref()?;
        let i = r.set.list.iter().position(|a| a.name == name)?;
        let mut s = r.set.list[i].clone();
        s.k = r.set.k_at(i);
        Some(s)
    }

    /// The versions retired that the engine still holds; `done` takes out those it let go.
    pub fn retired(&self) -> Vec<u32> {
        self.read().as_ref().map_or_else(Vec::new, |r| r.retired.clone())
    }

    pub fn let_go(&self, done: &[u32]) {
        if let Some(r) = self.write().as_mut() {
            r.retired.retain(|k| !done.contains(k));
        }
    }
}

impl Served {
    pub fn of(a: &Adapter) -> Served {
        Served {
            name: a.name.clone(),
            k: 0,
            version: 1,
            source: a.source.clone(),
            dir: a.dir.display().to_string(),
            rank: a.config.rank,
            alpha: a.config.alpha,
            rslora: a.config.rslora,
            scale: scale_of(a.config.rank, a.config.alpha, a.config.rslora),
            modules: a.pairs.len(),
            targets: a.config.targets.clone(),
            bytes: a.bytes(),
        }
    }
}

/// How many adapters an engine holds where (vLLM's `--max-loras` and `--max-cpu-loras`): `gpu` of them in the GPU's slots, which every pass's rows read,
/// and `host` of them in the computer's memory, ready to be copied into a slot; the rest are read again from their directories (off the engine's
/// thread) when a request asks for one. 0: every adapter served. `hold`: the least time an adapter stays in its GPU slot once copied there
/// (`--lora-min-slot-ms`), so that the slots change at most `gpu / hold` times a second whatever the requests ask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pool {
    pub gpu: usize,
    pub host: usize,
    pub hold: std::time::Duration,
    /// Adapters are loaded while the server runs (`--lora-dir`): the slots and copies asked for are not cut to the adapters given at start.
    pub more: bool,
}

/// `--lora-min-slot-ms` where it is not given.
pub const HOLD_MS: u64 = 500;

impl Pool {
    /// `--max-loras`, `--max-cpu-loras` (0 or absent: every adapter) and `--lora-min-slot-ms` (HOLD_MS where absent). Err: a value that is not a
    /// number, in words.
    pub fn of(a: &crate::args::Args) -> std::result::Result<Pool, String> {
        let n = |k: &str| a.num::<usize>(k, 0).map_err(|e| e.to_string());
        let hold = a.num::<u64>("lora-min-slot-ms", HOLD_MS).map_err(|e| e.to_string())?;
        Ok(Pool { gpu: n("max-loras")?, host: n("max-cpu-loras")?, hold: std::time::Duration::from_millis(hold), more: a.flag("lora-dir").is_some() })
    }

    /// The slots on the GPU and the copies in host memory for `n` adapters: each at most `n` and at least 1, and the host holding at least the GPU's slots
    /// (vLLM's rule: --max-cpu-loras is never fewer than --max-loras).
    /// Where adapters are loaded while the server runs (`more`), a number given is taken as it is (at most `MOST_SERVED`), not cut to `n`.
    pub fn sized(self, n: usize) -> (usize, usize) {
        let all = |x: usize| {
            match (x, self.more) {
                (0, _) => n,
                (x, true) => x.min(MOST_SERVED),
                (x, false) => x.min(n),
            }
            .max(1)
        };
        let gpu = all(self.gpu);
        (gpu, all(self.host).max(gpu))
    }
}

/// One adapter packed for the GPU's stacks, as the host holds it: for each target (`Layout`), its A [rank, cols] and B [rows, rank] at the stack's
/// rank (zeros past its own) and its scale; None where it does not adapt that target.
type Packed = Vec<Option<(Vec<u16>, Vec<u16>, f32)>>;

/// The targets in their one order, each (layer, operation, column, rows, cols, rank): how a packed adapter's parts are laid.
type Layout = Vec<(usize, usize, usize, usize, usize, usize)>;

/// What the engine keeps of each adapter it serves to find it again: its name, its source and directory (read again where its host copy was let go),
/// its files' seal and each pair's matrix and shape (rank, rows, cols, A's and B's words) as it was first read, which a reading again must match, and
/// where each pair lands.
struct Known {
    name: String,
    source: String,
    dir: PathBuf,
    seal: Seal,
    shapes: Vec<(String, usize, usize, usize, usize, usize)>,
    lands: Vec<Landing>,
}

/// Each pair's matrix and shape (rank, rows, cols, A's words, B's words).
fn shapes(a: &Adapter) -> Vec<(String, usize, usize, usize, usize, usize)> {
    a.pairs.iter().map(|p| (p.matrix.clone(), p.rank, p.rows, p.cols, p.words.0, p.words.1)).collect()
}

/// Adapter `kn` read again from its directory, held to what was served: its files where they were (links resolved alike), their bytes the same (the
/// seal of the bytes parsed), every pair's matrix and shape the same. Err: any difference, in words for the server's log (they name its directory).
fn read_again(kn: &Known) -> std::result::Result<Adapter, String> {
    let changed = |what: &str| format!("adapter {}: {what} since the server started ({})", kn.name, kn.dir.display());
    let a = read_dir(&kn.name, &kn.source, &kn.dir).map_err(|e| format!("adapter {}: read again: {e}", kn.name))?;
    if a.seal.files != kn.seal.files {
        return Err(changed("its files are other files (a link changed)"));
    }
    if a.seal.digest != kn.seal.digest {
        return Err(changed("its files changed"));
    }
    if shapes(&a) != kn.shapes {
        return Err(changed("its modules' shapes changed"));
    }
    Ok(a)
}

/// What a client is told of an adapter that cannot be read again: its name and that it is not served, never the server's paths (those go to its log).
fn refusal(name: &str) -> crate::ffi::Error {
    crate::ffi::Error::of(
        crate::ffi::Kind::Refused(503),
        format!("adapter {name}: its files could not be read again as they were when the server started: it is not served until they are (the server's log says why)"),
    )
}

/// Adapter `a` packed for the stacks of `layout`, its pairs placed by `lands`: each target's A and B at the target's rank. Err: a pair whose shape is not
/// what its landing and its target take (a rank past the target's, an A or a B of other lengths), in words: every part is cut with a check.
fn pack(layout: &Layout, lands: &[Landing], a: &Adapter) -> std::result::Result<Packed, String> {
    let mut out: Packed = vec![None; layout.len()];
    for l in lands {
        let Some(t) = layout.iter().position(|&(layer, op, col, ..)| (layer, op, col) == (l.layer, l.op, l.col)) else { continue };
        let (_, _, _, rows, cols, rank) = layout[t];
        let p = a.pairs.get(l.pair).ok_or_else(|| format!("no module {} of {}", l.pair, a.pairs.len()))?;
        if p.rank > rank || p.cols != cols || p.a.len() != p.rank * cols {
            return Err(format!(
                "{}: A of {} words and B of {} at rank {}, where the product takes [{rank}, {cols}] and [{rows}, {rank}]",
                p.matrix,
                p.a.len(),
                p.b.len(),
                p.rank
            ));
        }
        let mut aa = vec![0u16; rank * cols];
        aa[..p.rank * cols].copy_from_slice(&p.a);
        let bb = b_rows(p, l.first, rows)?;
        let mut b = vec![0u16; rows * rank];
        for (o, src) in bb.chunks_exact(p.rank.max(1)).enumerate().take(rows) {
            b[o * rank..o * rank + p.rank].copy_from_slice(&src[..p.rank]);
        }
        out[t] = Some((aa, b, p.scale));
    }
    Ok(out)
}

/// Adapter `kn` read again and packed for `layout` (`read_again`, `pack`): the loader thread's work.
fn load(layout: &Layout, kn: &Known) -> std::result::Result<Packed, String> {
    let a = read_again(kn)?;
    pack(layout, &kn.lands, &a).map_err(|e| format!("adapter {}: {e}", kn.name))
}

/// A loader's work on one adapter: its packed copy, or why not in words.
type Work = std::sync::Arc<dyn Fn(&Known) -> std::result::Result<Packed, String> + Send + Sync>;
/// The two ends of a loader: where an adapter is asked of it, and where its answers come.
type Ends = (std::sync::mpsc::Sender<(u32, std::sync::Arc<Known>)>, std::sync::mpsc::Receiver<(u32, std::result::Result<Packed, String>)>);

/// How long one reading again may take before the loader is given up on and started again (a disk that does not answer holds no request for ever).
const LOAD_DEADLINE: std::time::Duration = std::time::Duration::from_secs(120);
/// How many times a loader is started again (it stopped, or a reading passed LOAD_DEADLINE) before the adapters not in host memory are refused.
const LOAD_RESTARTS: u32 = 8;

/// A loader thread doing `work`: each adapter asked of it answered, a panic in the work (a damaged or hostile file) answered as an error naming the
/// adapter, so that every question has its answer.
fn worker(work: Work) -> Box<dyn Fn() -> std::result::Result<Ends, String>> {
    Box::new(move || {
        let work = work.clone();
        let (ask, todo) = std::sync::mpsc::channel::<(u32, std::sync::Arc<Known>)>();
        let (tell, done) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("glyd-lora-loader".into())
            .spawn(move || {
                for (k, kn) in todo {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&kn)))
                        .unwrap_or_else(|_| Err(format!("adapter {}: reading it again stopped the loader (a panic)", kn.name)));
                    if tell.send((k, r)).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("the adapters' loader thread: {e}"))?;
        Ok((ask, done))
    })
}

/// The loader: a thread of its own that reads an adapter again and packs it (`load`), so that the engine's thread goes on stepping the sequences
/// running meanwhile. One adapter at a time is asked of it (`ask`, from `Lora::ready`); its answers are taken as each admission begins (`take`, from
/// `Lora::poll`). A loader that is gone (its channel closed, a question it could not be sent) or that has not answered in LOAD_DEADLINE answers the
/// question in flight with an error and is started again, LOAD_RESTARTS times at most; then it is `dead` and the adapters not in host memory are refused.
struct Loader {
    spawn: Box<dyn Fn() -> std::result::Result<Ends, String>>,
    ends: Ends,
    asked: std::cell::Cell<Option<(u32, std::time::Instant)>>,
    broken: std::cell::Cell<bool>,
    restarts: u32,
    dead: bool,
    deadline: std::time::Duration,
}

impl Loader {
    fn new(spawn: Box<dyn Fn() -> std::result::Result<Ends, String>>) -> std::result::Result<Loader, String> {
        let ends = spawn()?;
        Ok(Loader { spawn, ends, asked: Default::default(), broken: Default::default(), restarts: 0, dead: false, deadline: LOAD_DEADLINE })
    }

    /// Adapter `k` (`kn`) asked of the loader, where nothing is asked already. A question that cannot be sent marks the loader broken (`take` answers it).
    fn ask(&self, k: u32, kn: &std::sync::Arc<Known>) {
        if self.dead || self.asked.get().is_some() {
            return;
        }
        self.asked.set(Some((k, std::time::Instant::now())));
        if self.ends.0.send((k, kn.clone())).is_err() {
            self.broken.set(true);
        }
    }

    /// The loader's answers: each one it gave; and where it is gone, broken or past the deadline, the question in flight answered with an error and the
    /// loader started again (logged).
    fn take(&mut self) -> Vec<(u32, std::result::Result<Packed, String>)> {
        use std::sync::mpsc::TryRecvError;
        let mut out = Vec::new();
        let mut lost = self.broken.replace(false).then(|| "a question could not be sent to it".to_string());
        loop {
            match self.ends.1.try_recv() {
                Ok(x) => {
                    if self.asked.get().is_some_and(|a| a.0 == x.0) {
                        self.asked.set(None);
                    }
                    out.push(x);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    lost.get_or_insert_with(|| "it stopped".to_string());
                    break;
                }
            }
        }
        if self.asked.get().is_some_and(|a| a.1.elapsed() > self.deadline) {
            lost.get_or_insert_with(|| format!("a reading passed its deadline of {} s", self.deadline.as_secs()));
        }
        if let Some(why) = lost {
            if let Some((k, _)) = self.asked.take() {
                out.push((k, Err(format!("adapter {k}: the loader gave no answer: {why}"))));
            }
            self.restart(&why);
        }
        out
    }

    /// The loader started again (`why` it is), LOAD_RESTARTS times at most; past that, or where it cannot be started, it is `dead`.
    fn restart(&mut self, why: &str) {
        if self.restarts >= LOAD_RESTARTS {
            eprintln!("glyd: the adapters' loader: {why}; it was started again {LOAD_RESTARTS} times: adapters not in host memory are refused from now on");
            self.dead = true;
            return;
        }
        self.restarts += 1;
        eprintln!("glyd: the adapters' loader: {why}: started again ({} of {LOAD_RESTARTS})", self.restarts);
        match (self.spawn)() {
            Ok(ends) => self.ends = ends,
            Err(e) => {
                eprintln!("glyd: {e}: adapters not in host memory are refused from now on");
                self.dead = true;
            }
        }
    }
}

/// The adapters on the GPU of an engine (`Dyn::lora`): each adapted product's targets by (layer, operation), the adapter of each sequence's slot, and the
/// pass's rows' adapters (`ids`, int32 a row: the GPU slot of the row's adapter, -1 for the base), which every adapted product of a pass reads.
///
/// The stacks hold `gpu` adapters, not every adapter served (`Pool`). The host holds `host` adapters packed; one it does not hold is read again and
/// packed on the loader's thread when a waiting request asks for it (`ready`, `poll`), the least recently used copy let go for it. An adapter is copied
/// into a GPU slot when a sequence that runs with it takes its place (`set_slot`): into an empty slot, or the slot of the adapter used longest ago that no
/// sequence runs with and that has been there `hold` at least. The scheduler lets in no sequence whose adapter is not `ready` (its host copy made, a slot
/// it may take now) or would take a pass past the slots (`sched::ModelStep::adapter_slots`).
pub(crate) struct Lora {
    pub targets: std::collections::HashMap<(usize, usize), Vec<Target>>,
    pub ids: Buf,
    pub mid: Buf,
    pub cap: usize,
    pub kern: crate::kern::KernLora,
    /// What `ids` holds now, from its first row.
    pub written: std::cell::RefCell<Vec<i32>>,
    /// Each slot's adapter (1-based; 0 the base).
    pub slots: Vec<u32>,
    pub adapters: usize,
    pub bytes: usize,
    /// The targets in one order (layer, operation, index in `targets`), and their layout for packing.
    order: Vec<(usize, usize, usize)>,
    known: Vec<std::sync::Arc<Known>>,
    /// Each GPU slot's adapter (1-based; 0 empty), when it was last asked for, and when it was copied there; each adapter's host copy (index k - 1) and
    /// when it was last asked for; adapters the loader could not read again, with what a client is told.
    gpu: Vec<(u32, u64, std::time::Instant)>,
    host: Vec<Option<(Packed, u64)>>,
    host_cap: usize,
    hold: std::time::Duration,
    failed: std::collections::HashMap<u32, crate::ffi::Error>,
    loader: Loader,
    tick: u64,
    /// The shapes of every product's members as the model's files hold them, read at start: where an adapter loaded while the server runs lands
    /// (`add`).
    dims: std::collections::HashMap<String, Vec<usize>>,
    /// Adapter versions let go (`drop_version`): a sequence let in with one is refused in words.
    gone: std::collections::HashSet<u32>,
    /// Adapters copied into a GPU slot since the engine began, and read again from their directories.
    pub loads: usize,
    pub reads: usize,
}

impl Lora {
    /// The adapters `set` on the products of `d` where `land` puts them, `pool` of them on the GPU and in host memory (`Pool::sized`), for passes of up
    /// to `cap` rows. The first of them (as many as the host holds) have their words (`read_all`); the rest are read again when asked for. Err: a module
    /// that lands nowhere, in words.
    pub(crate) fn new(
        dev: &crate::dev::Dev,
        d: &crate::dynamic::ModelDesc,
        dims: &dyn Fn(&str) -> Option<Vec<usize>>,
        set: &[Adapter],
        pool: Pool,
        cap: usize,
    ) -> Result<Lora> {
        let n = set.len();
        let (gpu, host_cap) = pool.sized(n);
        // (every product's members' shapes, as `land` asks for them: an adapter loaded later lands where these say)
        let mut seen: std::collections::HashMap<String, Vec<usize>> = Default::default();
        {
            let cell = std::cell::RefCell::new(&mut seen);
            let rec = |name: &str| {
                let v = dims(name);
                if let Some(v) = &v {
                    cell.borrow_mut().insert(name.to_string(), v.clone());
                }
                v
            };
            for item in &d.mats {
                let _ = member_rows(item, &rec);
            }
        }
        // (each adapter's landings, by (layer, op, column))
        let mut by: std::collections::BTreeMap<(usize, usize, usize), (usize, usize, usize)> = Default::default();
        let mut known = Vec::with_capacity(n);
        for a in set {
            let lands = land(&d.layers, &d.mats, dims, &a.pairs).map_err(|e| Error(format!("--lora {}: {e}", a.name)))?;
            for l in &lands {
                let e = by.entry((l.layer, l.op, l.col)).or_insert((l.rows, l.cols, 1));
                if e.0 != l.rows || e.1 != l.cols {
                    return err(format!("--lora {}: {} lands on rows of another shape than another adapter's there", a.name, a.pairs[l.pair].matrix));
                }
                e.2 = e.2.max(a.pairs[l.pair].rank);
            }
            known.push(std::sync::Arc::new(Known {
                name: a.name.clone(),
                source: a.source.clone(),
                dir: a.dir.clone(),
                seal: a.seal.clone(),
                shapes: shapes(a),
                lands,
            }));
        }
        let mut targets: std::collections::HashMap<(usize, usize), Vec<Target>> = Default::default();
        let (mut bytes, mut rank_max, mut order, mut layout) = (0usize, 1usize, Vec::new(), Layout::new());
        for (&(layer, op, col), &(rows, cols, rank)) in &by {
            rank_max = rank_max.max(rank);
            let t = Target {
                col,
                rows,
                cols,
                rank,
                a: Buf::zeroed((2 * gpu * rank * cols).max(4))?,
                b: Buf::zeroed((2 * gpu * rows * rank).max(4))?,
                scale: Buf::zeroed((4 * gpu).max(4))?,
            };
            bytes += t.a.bytes + t.b.bytes + t.scale.bytes;
            let list = targets.entry((layer, op)).or_default();
            order.push((layer, op, list.len()));
            layout.push((layer, op, col, rows, cols, rank));
            list.push(t);
        }
        let layout = std::sync::Arc::new(layout);
        let ids = Buf::new(4 * cap.max(1))?;
        ids.write(0, &vec![-1i32; cap.max(1)])?;
        let mid = Buf::zeroed(4 * cap.max(1) * rank_max)?;
        let mut lo = Lora {
            targets,
            ids,
            mid,
            cap: cap.max(1),
            kern: crate::kern::KernLora::load(dev)?,
            written: std::cell::RefCell::new(vec![-1; cap.max(1)]),
            slots: Vec::new(),
            adapters: n,
            bytes,
            order,
            known,
            gpu: vec![(0, 0, std::time::Instant::now()); gpu],
            host: (0..n).map(|_| None).collect(),
            host_cap,
            hold: pool.hold,
            failed: Default::default(),
            loader: Loader::new(worker({
                let layout = layout.clone();
                std::sync::Arc::new(move |kn: &Known| load(&layout, kn))
            }))
            .map_err(Error)?,
            tick: 0,
            dims: seen,
            gone: Default::default(),
            loads: 0,
            reads: 0,
        };
        // (the first adapters in the host's memory and the GPU's slots, the rest as they are asked for)
        for (k, a) in set.iter().enumerate().take(host_cap) {
            lo.tick += 1;
            lo.host[k] = Some((pack(&layout, &lo.known[k].lands, a).map_err(|e| Error(format!("--lora {}: {e}", a.name)))?, lo.tick));
        }
        for g in 0..gpu.min(n) {
            lo.put(g, g as u32 + 1)?;
            // (those first ones may go at once: the hold is for what requests bring in)
            lo.gpu[g].2 = std::time::Instant::now().checked_sub(lo.hold).unwrap_or_else(std::time::Instant::now);
        }
        lo.loads = 0;
        Ok(lo)
    }

    /// A packed copy `p` of adapter `k` (1-based) kept in host memory, the least recently used other copy let go to keep at most `host_cap`.
    fn keep(&mut self, k: u32, p: Packed) {
        let i = k as usize - 1;
        self.host[i] = None;
        while self.host.iter().filter(|h| h.is_some()).count() >= self.host_cap {
            let Some(old) = (0..self.host.len()).filter(|&j| self.host[j].is_some()).min_by_key(|&j| self.host[j].as_ref().map_or(0, |h| h.1)) else {
                break;
            };
            self.host[old] = None;
        }
        self.tick += 1;
        self.host[i] = Some((p, self.tick));
    }

    /// The loader's answers taken (called as each admission begins, so that no copy is let go between a request's `ready` and its `set_slot`): each
    /// copy made kept, each failure logged with its reasons and kept for the next request of that adapter, which is refused in words (`refusal`).
    pub fn poll(&mut self) {
        for (k, r) in self.loader.take() {
            match r {
                Ok(p) => {
                    self.reads += 1;
                    self.keep(k, p);
                    // (the copy let go and the loader's reading buffers given back: the host holds `host_cap` copies, not every one read)
                    crate::os::trim_heap();
                }
                Err(e) => {
                    eprintln!("glyd: {e}");
                    self.failed.insert(k, refusal(&self.known[k as usize - 1].name));
                }
            }
        }
    }

    /// The GPU slot adapter `k` (1-based) may be copied into now: an empty one, else the one used longest ago whose adapter no sequence runs with and
    /// that has held it `hold` at least (`force`: whatever its hold). None: there is none.
    fn free_slot(&self, force: bool) -> Option<usize> {
        let used: std::collections::HashSet<u32> = self.slots.iter().copied().filter(|&a| a > 0).collect();
        (0..self.gpu.len())
            .filter(|&g| self.gpu[g].0 == 0 || (!used.contains(&self.gpu[g].0) && (force || self.gpu[g].2.elapsed() >= self.hold)))
            .min_by_key(|&g| (self.gpu[g].0 != 0, self.gpu[g].1))
    }

    /// Whether a sequence of adapter `k` (1-based; 0 the base) may be let in now: its adapter in a GPU slot; or its host copy made and a slot it may take
    /// (`free_slot`); or its reading failed (it is refused as it is let in). Where its copy is not made, the loader is asked for it, one adapter at a time.
    pub fn ready(&self, k: u32) -> bool {
        if k == 0 || k == UNLOADED || self.gone.contains(&k) || self.gpu_slot_of(k).is_some() || self.failed.contains_key(&k) {
            return true;
        }
        let Some(kn) = self.known.get(k as usize - 1) else { return true };
        if self.host[k as usize - 1].is_some() {
            return self.free_slot(false).is_some();
        }
        if self.loader.dead {
            // (refused as it is let in: `set_slot`)
            return true;
        }
        self.loader.ask(k, kn);
        false
    }

    /// Whether adapter `k` (1-based; 0 the base) is in a GPU slot now: a sequence that is let in with one that is not makes a copy into a slot.
    pub fn resident(&self, k: u32) -> bool {
        k == 0 || self.gpu_slot_of(k).is_some()
    }

    /// Adapter `k` (1-based) copied into GPU slot `g` from its host copy: each target's A, B and scale there (zeros where it does not adapt the target).
    /// The caller has the GPU idle (a pass before may read the slot).
    fn put(&mut self, g: usize, k: u32) -> Result<()> {
        let i = k as usize - 1;
        let Some((packed, _)) = &self.host[i] else { return err(format!("adapter {}: no copy in host memory to put on the GPU", self.known[i].name)) };
        for (t, &(layer, op, j)) in self.order.iter().enumerate() {
            let tg = &self.targets[&(layer, op)][j];
            match &packed[t] {
                Some((a, b, s)) => {
                    tg.a.write(2 * g * tg.rank * tg.cols, a)?;
                    tg.b.write(2 * g * tg.rows * tg.rank, b)?;
                    tg.scale.write(4 * g, &[*s])?;
                }
                // (a target it does not adapt: a scale of 0 and zeros, whatever the slot held)
                None => {
                    tg.a.write(2 * g * tg.rank * tg.cols, &vec![0u16; tg.rank * tg.cols])?;
                    tg.b.write(2 * g * tg.rows * tg.rank, &vec![0u16; tg.rows * tg.rank])?;
                    tg.scale.write(4 * g, &[0f32])?;
                }
            }
        }
        self.tick += 1;
        if let Some(h) = self.host[i].as_mut() {
            h.1 = self.tick;
        }
        self.gpu[g] = (k, self.tick, std::time::Instant::now());
        self.loads += 1;
        Ok(())
    }

    /// The GPU's slots for adapters (`Pool::gpu`).
    pub fn gpu_slots(&self) -> usize {
        self.gpu.len()
    }

    /// The GPU slot that holds adapter `k` (1-based), where one does.
    fn gpu_slot_of(&self, k: u32) -> Option<usize> {
        (k > 0).then(|| self.gpu.iter().position(|g| g.0 == k)).flatten()
    }

    /// The adapter of slot `slot` (1-based; 0: the base).
    pub fn slot(&self, slot: usize) -> u32 {
        self.slots.get(slot).copied().unwrap_or(0)
    }

    /// The GPU slot of the adapter of slot `slot`, as the kernels read it (`ids`: -1 for the base).
    pub fn gpu_id(&self, slot: usize) -> i32 {
        self.gpu_slot_of(self.slot(slot)).map_or(-1, |g| g as i32)
    }

    /// Slot `slot` runs adapter `k` (1-based; 0: the base) from now on, the adapter copied into a GPU slot where it is in none (`idle` called first, to
    /// have the GPU idle for the copy): `free_slot`'s. Its host copy is the loader's (`ready` says when it is made); a sequence let in without one (one
    /// that runs alone, which no admission's order holds back) has it read on this thread. Err: no such adapter; one whose reading failed (`refusal`);
    /// every GPU slot's adapter run by a sequence (the scheduler lets in none that would be: `sched::ModelStep::adapter_slots`).
    pub fn set_slot(&mut self, slot: usize, k: u32, idle: &dyn Fn() -> Result<()>) -> Result<()> {
        if k == UNLOADED || self.gone.contains(&k) {
            let what =
                self.known.get((k as usize).wrapping_sub(1)).map_or("the adapter the request's model names".to_string(), |kn| format!("adapter {}", kn.name));
            return Err(crate::ffi::Error::of(
                crate::ffi::Kind::Refused(404),
                format!("{what}: it was unloaded from this server (POST /v1/load_lora_adapter loads it again)"),
            ));
        }
        if k as usize > self.adapters {
            return err(format!("adapter {k} of a model served with {}", self.adapters));
        }
        if self.slots.len() <= slot {
            self.slots.resize(slot + 1, 0);
        }
        self.slots[slot] = 0;
        if k > 0 {
            if let Some(g) = self.gpu_slot_of(k) {
                self.tick += 1;
                self.gpu[g].1 = self.tick;
            } else {
                if let Some(e) = self.failed.remove(&k) {
                    return Err(e);
                }
                let i = k as usize - 1;
                if self.host[i].is_none() && self.loader.dead {
                    return Err(refusal(&self.known[i].name));
                }
                if self.host[i].is_none() {
                    let layout = self.order_layout();
                    let kn = self.known[i].clone();
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| load(&layout, &kn)))
                        .unwrap_or_else(|_| Err(format!("adapter {}: reading it again stopped (a panic)", kn.name)));
                    match r {
                        Ok(p) => {
                            self.reads += 1;
                            self.keep(k, p);
                        }
                        Err(e) => {
                            eprintln!("glyd: {e}");
                            return Err(refusal(&self.known[i].name));
                        }
                    }
                }
                let Some(g) = self.free_slot(false).or_else(|| self.free_slot(true)) else {
                    return Err(crate::ffi::Error::of(
                        crate::ffi::Kind::Refused(503),
                        format!(
                            "adapter {}: the GPU's {} slots for adapters all hold adapters that running sequences use (--max-loras)",
                            self.known[i].name,
                            self.gpu.len()
                        ),
                    ));
                };
                idle()?;
                self.put(g, k)?;
            }
        }
        self.slots[slot] = k;
        Ok(())
    }

    /// Adapter `a`, read while the server runs (`POST /v1/load_lora_adapter`), served from now on as the engine's adapter `k`, which is the next number
    /// (the registry's, `Registry::next`): its modules landed where the model's products are (`land`, with the shapes read at start), each on a product
    /// the stacks were made for at start, of the same rows and columns, at a rank the stack holds; packed and kept in host memory (the copy used longest
    /// ago let go for it), copied into a GPU slot when a sequence runs with it. Err: what does not fit, in words; nothing is changed then.
    pub fn add(&mut self, d: &crate::dynamic::ModelDesc, a: &Adapter, k: u32) -> std::result::Result<(), String> {
        if k as usize != self.known.len() + 1 {
            return Err(format!("adapter {}: number {k}, where the engine's next is {}", a.name, self.known.len() + 1));
        }
        let dims = |n: &str| self.dims.get(n).cloned();
        let lands = land(&d.layers, &d.mats, &dims, &a.pairs)?;
        let layout = self.order_layout();
        for l in &lands {
            let p = &a.pairs[l.pair];
            let Some(&(_, _, _, rows, cols, rank)) = layout.iter().find(|t| (t.0, t.1, t.2) == (l.layer, l.op, l.col)) else {
                return Err(format!(
                    "{}: this server's adapter stacks hold no update of layer {}'s product there (they are made at start, for the modules of the adapters it started with): start the server with an adapter of these modules",
                    p.matrix, l.layer
                ));
            };
            if rows != l.rows || cols != l.cols || p.rank > rank {
                return Err(format!(
                    "{}: rank {} on [{}, {}], where this server's stack there holds rank {rank} on [{rows}, {cols}] (made at start from the adapters it started with)",
                    p.matrix, p.rank, l.rows, l.cols
                ));
            }
        }
        let packed = pack(&layout, &lands, a)?;
        self.known.push(std::sync::Arc::new(Known {
            name: a.name.clone(),
            source: a.source.clone(),
            dir: a.dir.clone(),
            seal: a.seal.clone(),
            shapes: shapes(a),
            lands,
        }));
        self.host.push(None);
        self.adapters = self.known.len();
        self.keep(k, packed);
        Ok(())
    }

    /// Adapter version `k` let go (unloaded, or replaced by a newer one, once no sequence runs with it): its host copy, and its GPU slot where no slot's
    /// sequence runs with it; a sequence let in with it later is refused in words (`set_slot`). Its number is never given again.
    pub fn drop_version(&mut self, k: u32) {
        if k == 0 || k as usize > self.known.len() {
            return;
        }
        self.gone.insert(k);
        self.host[k as usize - 1] = None;
        self.failed.remove(&k);
        if !self.slots.contains(&k) {
            for g in self.gpu.iter_mut().filter(|g| g.0 == k) {
                *g = (0, 0, std::time::Instant::now());
            }
        }
        crate::os::trim_heap();
    }

    /// The targets' layout for packing (`Layout`), from the stacks.
    fn order_layout(&self) -> Layout {
        self.order
            .iter()
            .map(|&(layer, op, j)| {
                let t = &self.targets[&(layer, op)][j];
                (layer, op, t.col, t.rows, t.cols, t.rank)
            })
            .collect()
    }

    /// Whether the rows' adapters `ids` (a row each: -1 for the base) are not what `ids` holds from its first row.
    pub fn differs(&self, ids: &[i32]) -> bool {
        let w = self.written.borrow();
        ids.len() > w.len() || w[..ids.len()] != *ids
    }

    /// The pass's rows' adapters written to `ids` (`differs`): the caller has the GPU idle for the copy.
    pub fn write_ids(&self, ids: &[i32]) -> Result<()> {
        if ids.len() > self.cap {
            return err(format!("a pass of {} rows, where the adapters' rows hold {}", ids.len(), self.cap));
        }
        self.ids.write(0, ids)?;
        self.written.borrow_mut()[..ids.len()].copy_from_slice(ids);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn served(name: &str) -> Served {
        Served {
            name: name.into(),
            k: 0,
            version: 1,
            source: name.into(),
            dir: name.into(),
            rank: 2,
            alpha: 4.0,
            rslora: false,
            scale: 2.0,
            modules: 1,
            targets: Vec::new(),
            bytes: 64,
        }
    }

    /// The adapters served as they change while the server runs (#179): those given at start keep their numbers; a load takes the next number, never
    /// one given before; a new version of a name only in place, a number of its own, the one it replaced retired (named still, for the requests that
    /// began with it); an unload makes the name refused (`UNLOADED`), not the base model; one restored is served again; the bounds are said in words.
    #[test]
    fn the_registry_versions_adapters_and_refuses_unloaded_names() {
        let r = Registry::default();
        assert_eq!(r.select(Some("a")), 0);
        assert!(r.next("a", false).unwrap_err().0 == 404, "no adapters at start: none loaded later");
        r.set(Set { list: vec![served("a"), served("b")], default: 0 }).unwrap();
        assert!(r.set(Set::default()).is_err(), "set once");
        assert_eq!((r.select(Some("a")), r.select(Some("b")), r.select(Some("x")), r.select(None)), (1, 2, 0, 0));
        assert_eq!(r.next("c", false), Ok(3));
        assert_eq!(r.load(Served { k: 3, ..served("c") }), (1, None));
        assert_eq!(r.select(Some("c")), 3);
        assert!(r.next("c", false).unwrap_err().1.contains("load_inplace"));
        assert_eq!(r.next("c", true), Ok(4));
        assert_eq!(r.load(Served { k: 4, ..served("c") }), (2, Some(3)));
        assert_eq!((r.select(Some("c")), r.name(3).as_deref(), r.name(4).as_deref()), (4, Some("c"), Some("c")));
        assert_eq!(r.retired(), vec![3]);
        r.let_go(&[3]);
        assert!(r.retired().is_empty());
        // (an unload: refused by name from now on, the numbers of the others as they were)
        assert_eq!(r.unload("a"), Ok(1));
        assert_eq!((r.select(Some("a")), r.select(Some("b")), r.select(Some("c"))), (UNLOADED, 2, 4));
        assert_eq!(r.unload("a").unwrap_err().0, 404);
        assert_eq!(r.next("a", false), Ok(5));
        // (restored: served again at its number)
        r.restore(Served { k: 1, ..served("a") });
        assert_eq!(r.select(Some("a")), 1);
        // (a variant's own adapter, every request's default, is not unloaded)
        let v = Registry::default();
        v.set(Set { list: vec![served("v")], default: 1 }).unwrap();
        assert_eq!(v.unload("v").unwrap_err().0, 400);
        // (the bounds)
        let many = Registry::default();
        many.set(Set { list: (0..MOST_SERVED).map(|i| served(&format!("x{i}"))).collect(), default: 0 }).unwrap();
        assert_eq!(many.next("one-more", false).unwrap_err().0, 409);
        assert!(many.next("x0", true).is_ok(), "a new version of one served is no more served");
    }

    /// A random number in [-1, 1) from a 64-bit state (xorshift).
    fn rnd(s: &mut u64) -> f32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// Offline, an adapter given by its Hub id is its snapshot in the Hub's cache where a download left it (`refs/main` naming the snapshot), or named by a
    /// commit; one that is not there, or a snapshot without its weights, is refused in words, and nothing is asked of the network. Before, `find` asked
    /// the Hub offline and refused an adapter that was in the cache: `glyd service`'s server of a variant made with `ADAPTER ORG/NAME` did not start.
    #[test]
    fn an_adapter_by_its_hub_id_is_found_in_the_cache_offline() {
        let cache = std::env::temp_dir().join(format!("glyd-lora-cache-{}", std::process::id()));
        let (repo, commit) = (crate::hub::repo_folder(&cache, "org/adapter"), "c".repeat(40));
        let snap = repo.join("snapshots").join(&commit);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), &commit).unwrap();
        std::fs::write(snap.join(CONFIG), "{}").unwrap();
        std::fs::write(snap.join(WEIGHTS), "").unwrap();
        assert_eq!(find_in("org/adapter", &cache, true), Ok(snap.clone()));
        assert_eq!(find_in(&format!("org/adapter@{commit}"), &cache, true), Ok(snap.clone()));
        let e = find_in("org/other", &cache, true).unwrap_err();
        assert!(e.starts_with("org/other: ") && e.contains("offline"), "{e}");
        // (a download by an earlier Glyd recorded no `refs/main`: the repo's one snapshot that holds both files is `main`'s; another name is not it)
        std::fs::remove_file(repo.join("refs").join("main")).unwrap();
        assert_eq!(find_in("org/adapter", &cache, true), Ok(snap.clone()));
        assert!(find_in("org/adapter@v2", &cache, true).is_err());
        let second = repo.join("snapshots").join("d".repeat(40));
        std::fs::create_dir_all(&second).unwrap();
        std::fs::write(second.join(CONFIG), "{}").unwrap();
        std::fs::write(second.join(WEIGHTS), "").unwrap();
        assert!(find_in("org/adapter", &cache, true).is_err(), "two snapshots and no name: not told which");
        std::fs::remove_dir_all(&second).unwrap();
        std::fs::remove_file(snap.join(WEIGHTS)).unwrap();
        assert!(find_in("org/adapter", &cache, true).is_err(), "a snapshot without the weights");
        std::fs::remove_dir_all(&cache).unwrap();
    }

    /// The adapted product's CPU reference against the merged product: y = bf16(x W^T) with s B (A x) added on the module's columns (the update unmerged, as
    /// the engine adds it) is x (W + s B A)^T (the update folded into the weights, as a merged checkpoint holds it) within bf16's rounding of the output, for
    /// rows of different adapters in one pass and a row of none, whose output is the base product's to the bit.
    #[test]
    fn the_unmerged_update_is_the_merged_product() {
        let bf = crate::kern35::bf16_round;
        let (rows, cols, stride, col, n) = (24usize, 48usize, 40usize, 8usize, 6usize);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let w: Vec<f32> = (0..stride * cols).map(|_| bf(rnd(&mut s) * 0.2)).collect();
        let x: Vec<f32> = (0..n * cols).map(|_| bf(rnd(&mut s))).collect();
        let ranks = [4usize, 16];
        let mats: Vec<(Vec<f32>, Vec<f32>, f32)> = ranks
            .iter()
            .enumerate()
            .map(|(k, &r)| {
                let a = (0..r * cols).map(|_| bf(rnd(&mut s) * 0.3)).collect();
                let b = (0..rows * r).map(|_| bf(rnd(&mut s) * 0.3)).collect();
                (a, b, scale_of(r, 16.0, k == 1))
            })
            .collect();
        let ids = [Some(0), None, Some(1), Some(0), Some(1), None];
        // (the base product, rounded once to bf16 as a product's output is)
        let mut y: Vec<f32> = (0..n * stride).map(|i| bf((0..cols).map(|c| x[(i / stride) * cols + c] * w[(i % stride) * cols + c]).sum())).collect();
        let base = y.clone();
        let refs: Vec<(&[f32], &[f32], f32)> = mats.iter().map(|(a, b, s)| (&a[..], &b[..], *s)).collect();
        reference_add(&x, cols, &mut y, stride, col, &ids, &refs);
        for r in 0..n {
            let merged: Vec<f32> = (0..stride)
                .map(|o| {
                    let mut wr: Vec<f32> = w[o * cols..(o + 1) * cols].to_vec();
                    if let (Some(k), true) = (ids[r], (col..col + rows).contains(&o)) {
                        let (a, b, sc) = &mats[k];
                        let rank = ranks[k];
                        for (c, v) in wr.iter_mut().enumerate() {
                            *v += sc * (0..rank).map(|j| b[(o - col) * rank + j] * a[j * cols + c]).sum::<f32>();
                        }
                    }
                    (0..cols).map(|c| x[r * cols + c] * wr[c]).sum()
                })
                .collect();
            let big = merged.iter().fold(0f32, |m, v| m.max(v.abs()));
            for o in 0..stride {
                let got = y[r * stride + o];
                assert!((got - merged[o]).abs() <= big * 2f32.powi(-7), "row {r} column {o}: {got} against the merged {}", merged[o]);
                if ids[r].is_none() || !(col..col + rows).contains(&o) {
                    assert_eq!(got.to_bits(), base[r * stride + o].to_bits(), "row {r} column {o} is not the base product's");
                }
            }
        }
    }

    /// A PEFT configuration: plain LoRA and rsLoRA taken (the scale alpha / r and alpha / sqrt(r), a pattern's own rank and alpha for its modules); every
    /// feature that is not plain LoRA refused by its name.
    #[test]
    fn a_config_is_plain_lora_or_refused_by_name() {
        let c = read_config(
            r#"{"peft_type":"LORA","r":16,"lora_alpha":32,"target_modules":["q_proj","v_proj"],"bias":"none","use_dora":false,"modules_to_save":null}"#,
        )
        .unwrap();
        assert_eq!((c.rank, c.alpha, c.rslora, c.targets.len()), (16, 32.0, false, 2));
        assert_eq!(c.of("model.layers.0.self_attn.q_proj"), (16, 2.0));
        let rs =
            read_config(r#"{"r":16,"lora_alpha":32,"use_rslora":true,"rank_pattern":{"v_proj":4},"alpha_pattern":{"layers.1.self_attn.v_proj":8}}"#).unwrap();
        assert_eq!(rs.of("model.layers.0.self_attn.q_proj"), (16, 8.0));
        assert_eq!(rs.of("model.layers.0.self_attn.v_proj"), (4, 16.0));
        assert_eq!(rs.of("model.layers.1.self_attn.v_proj"), (4, 4.0));
        // (a name that only ends with the key's letters is not the key's module)
        assert_eq!(rs.of("model.layers.0.self_attn.xv_proj"), (16, 8.0));
        for (cfg, says) in [
            (r#"{"r":8,"use_dora":true}"#, "DoRA"),
            (r#"{"r":8,"lora_bias":true}"#, "lora_bias"),
            (r#"{"r":8,"bias":"all"}"#, "bias"),
            (r#"{"r":8,"modules_to_save":["lm_head"]}"#, "modules_to_save"),
            (r#"{"r":8,"alora_invocation_tokens":[1,2]}"#, "aLoRA"),
            (r#"{"r":8,"fan_in_fan_out":true}"#, "fan_in_fan_out"),
            (r#"{"r":8,"target_parameters":["experts.gate_up_proj"]}"#, "target_parameters"),
            (r#"{"r":8,"init_lora_weights":"pissa"}"#, "init_lora_weights"),
            (r#"{"r":8,"rank_pattern":{"q_.*":4}}"#, "regular expression"),
            (r#"{"peft_type":"IA3","r":8}"#, "peft_type IA3"),
            (r#"{"r":0}"#, "r:"),
        ] {
            let e = read_config(cfg).unwrap_err();
            assert!(e.contains(says), "{cfg}: {e}");
        }
        // (inits that only set the adapter's first values are plain LoRA once trained)
        assert!(read_config(r#"{"r":8,"init_lora_weights":"gaussian","modules_to_save":[]}"#).is_ok());
        assert_eq!(tensor_of("base_model.model.model.layers.3.mlp.down_proj.lora_B.weight").unwrap(), ("model.layers.3.mlp.down_proj".to_string(), false));
        assert!(tensor_of("base_model.model.model.embed_tokens.lora_embedding_A").unwrap_err().contains("embedding"));
        assert!(tensor_of("base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector").unwrap_err().contains("DoRA"));
        assert!(tensor_of("base_model.model.lm_head.weight").unwrap_err().contains("saved whole"));
        assert_eq!(parse_asked("sql=org/sql-lora").unwrap(), Asked { name: "sql".into(), source: "org/sql-lora".into() });
        for bad in ["sql", "=x", "a b=x", "sql="] {
            assert!(parse_asked(bad).is_err(), "{bad}");
        }
        let set = Set {
            list: vec![Served::of(&Adapter {
                name: "a".into(),
                source: "s".into(),
                dir: "d".into(),
                config: c.clone(),
                pairs: Vec::new(),
                seal: Seal::default(),
            })],
            default: 0,
        };
        assert_eq!((set.select(Some("a")), set.select(Some("base")), set.select(None), set.name(1), set.name(0)), (1, 0, 0, Some("a"), None));
    }

    /// One handle, checked and read (#1329): a regular file of at most its bound read whole; one past the bound, a folder, and a reading past its deadline
    /// refused; on Unix, `read_in` opens the adapter's folder and files without following a link (a folder that is a link, a file that is one), and refuses
    /// a pipe in a file's place at once rather than wait for a writer.
    #[test]
    fn an_adapters_files_are_checked_and_read_through_one_handle() {
        let d = std::env::temp_dir().join(format!("glyd-lora-handle-{}", crate::service::random_hex(6)));
        std::fs::create_dir_all(d.join("a")).unwrap();
        std::fs::write(d.join("f"), b"0123456789").unwrap();
        let later = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let open = |p: &Path| open_no_wait(p).unwrap();
        assert_eq!(read_handle(open(&d.join("f")), "f", 10, later).unwrap(), b"0123456789");
        assert!(read_handle(open(&d.join("f")), "f", 9, later).unwrap_err().contains("10 bytes, past the 9"));
        // (a folder: refused on its handle, or, where the system does not open a folder as a file (Windows), by the open itself)
        match open_no_wait(&d.join("a")) {
            Ok(f) => assert!(read_handle(f, "a", 9, later).unwrap_err().contains("not a regular file")),
            Err(e) if cfg!(windows) => assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied, "{e}"),
            Err(e) => panic!("a folder's open: {e}"),
        }
        let past = std::time::Instant::now() - std::time::Duration::from_millis(1);
        assert!(read_handle(open(&d.join("f")), "f", 10, past).unwrap_err().contains("not read within"));
        #[cfg(unix)]
        {
            let lora = d.join("lora");
            std::fs::create_dir_all(lora.join("x")).unwrap();
            std::fs::write(lora.join("x").join(CONFIG), r#"{"r":2}"#).unwrap();
            std::os::unix::fs::symlink(d.join("f"), lora.join("x").join(WEIGHTS)).unwrap();
            assert!(read_in(&lora, "x", later).unwrap_err().contains("x/adapter_model.safetensors: a link"));
            std::os::unix::fs::symlink(lora.join("x"), lora.join("y")).unwrap();
            assert!(read_in(&lora, "y", later).unwrap_err().starts_with("y: a link"));
            std::fs::remove_file(lora.join("x").join(WEIGHTS)).unwrap();
            let fifo = std::ffi::CString::new(lora.join("x").join(WEIGHTS).to_str().unwrap()).unwrap();
            // SAFETY: a C string that lives through the call.
            assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
            let t = std::time::Instant::now();
            assert!(read_in(&lora, "x", later).unwrap_err().contains("not a regular file"));
            assert!(t.elapsed() < std::time::Duration::from_secs(5), "waited on the pipe: {:?}", t.elapsed());
            assert!(read_in(&lora, "none", later).unwrap_err().contains("none: no such file"));
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An adapter's directory as PEFT writes it, read: its pairs by module (an fp32 file's values held as bf16), its scale from its config; an A without its
    /// B, a rank that is not the config's, an embedding's LoRA and a pickle refused in words.
    #[test]
    fn an_adapter_directory_is_read_and_held_to_its_rank() {
        let d = std::env::temp_dir().join(format!("glyd-lora-read-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let f32s = |n: usize, v: f32| (0..n).flat_map(|i| (v + i as f32 * 0.25).to_le_bytes()).collect::<Vec<u8>>();
        let write = |cfg: &str, tensors: &[(&str, Vec<u64>, Vec<u8>)]| {
            std::fs::write(d.join(CONFIG), cfg).unwrap();
            let t: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, sh, b)| (*n, "F32", sh.clone(), &b[..])).collect();
            crate::pack::write_safetensors(&d.join(WEIGHTS), &[], &t).unwrap();
        };
        let a = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
        let b = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight";
        write(r#"{"peft_type":"LORA","r":2,"lora_alpha":8,"target_modules":["q_proj"]}"#, &[(a, vec![2, 4], f32s(8, 1.0)), (b, vec![3, 2], f32s(6, -1.0))]);
        let ad = read_dir("x", "src", &d).unwrap();
        assert_eq!(ad.pairs.len(), 1);
        let p = &ad.pairs[0];
        assert_eq!((p.matrix.as_str(), p.rank, p.rows, p.cols, p.scale), ("model.layers.0.self_attn.q_proj.weight", 2, 3, 4, 4.0));
        assert_eq!((p.a[1], p.b[0]), (crate::weights::bf16_bits(1.25), crate::weights::bf16_bits(-1.0)));
        assert_eq!(ad.bytes(), 2 * (8 + 6));
        write(r#"{"r":4,"lora_alpha":8}"#, &[(a, vec![2, 4], f32s(8, 1.0)), (b, vec![3, 2], f32s(6, -1.0))]);
        assert!(read_dir("x", "src", &d).unwrap_err().contains("rank for it is 4"));
        write(r#"{"r":2}"#, &[(a, vec![2, 4], f32s(8, 1.0))]);
        assert!(read_dir("x", "src", &d).unwrap_err().contains("without its B"));
        write(r#"{"r":2}"#, &[("base_model.model.model.embed_tokens.lora_embedding_A", vec![2, 4], f32s(8, 1.0))]);
        assert!(read_dir("x", "src", &d).unwrap_err().contains("embedding"));
        std::fs::remove_file(d.join(WEIGHTS)).unwrap();
        std::fs::write(d.join("adapter_model.bin"), b"pickle").unwrap();
        assert!(read_dir("x", "src", &d).unwrap_err().contains("pickle"));
        assert!(find(&d.join("nothing").display().to_string()).unwrap_err().contains("no such directory"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An adapter read again from its directory (a host copy let go: `Lora::host_copy`) is held to what was served: its files truncated, rewritten at
    /// another rank, changed in place to bytes of the same length, or swapped for a link to other files, each is refused in words naming the adapter,
    /// never a panic; the files as they were are read again. A pair whose shape is not what its landing takes is refused by the checked cuts too.
    #[test]
    fn an_adapter_whose_files_changed_is_not_read_again() {
        let root = std::env::temp_dir().join(format!("glyd-lora-again-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let d = root.join("a");
        std::fs::create_dir_all(&d).unwrap();
        let f32s = |n: usize, v: f32| (0..n).flat_map(|i| (v + i as f32 * 0.25).to_le_bytes()).collect::<Vec<u8>>();
        let (a, b) = ("base_model.model.l.0.q_proj.lora_A.weight", "base_model.model.l.0.q_proj.lora_B.weight");
        let write = |dir: &Path, r: u64, v: f32| {
            std::fs::write(dir.join(CONFIG), format!(r#"{{"peft_type":"LORA","r":{r},"lora_alpha":8}}"#)).unwrap();
            let t = [(a, "F32", vec![r, 4], f32s(r as usize * 4, v)), (b, "F32", vec![3, r], f32s(3 * r as usize, -v))];
            let t: Vec<(&str, &str, Vec<u64>, &[u8])> = t.iter().map(|(n, k, sh, x)| (*n, *k, sh.clone(), &x[..])).collect();
            crate::pack::write_safetensors(&dir.join(WEIGHTS), &[], &t).unwrap();
        };
        write(&d, 2, 1.0);
        let served = read_dir("x", "src", &d).unwrap();
        let kn = Known { name: "x".into(), source: "src".into(), dir: d.clone(), seal: served.seal.clone(), shapes: shapes(&served), lands: Vec::new() };
        assert_eq!(read_again(&kn).unwrap().pairs[0].a, served.pairs[0].a);
        let bytes = std::fs::read(d.join(WEIGHTS)).unwrap();
        // (truncated)
        std::fs::write(d.join(WEIGHTS), &bytes[..bytes.len() - 7]).unwrap();
        let e = read_again(&kn).unwrap_err();
        assert!(e.starts_with("adapter x: "), "{e}");
        // (another rank)
        write(&d, 4, 1.0);
        assert!(read_again(&kn).unwrap_err().contains("changed"));
        // (the same length, other values)
        write(&d, 2, 3.0);
        assert_eq!(std::fs::read(d.join(WEIGHTS)).unwrap().len(), bytes.len());
        assert!(read_again(&kn).unwrap_err().contains("changed"));
        // (as it was: read again)
        std::fs::write(d.join(WEIGHTS), &bytes).unwrap();
        write(&d, 2, 1.0);
        assert!(read_again(&kn).is_ok());
        // (a link to other files with the same bytes)
        #[cfg(unix)]
        {
            let other = root.join("b");
            std::fs::create_dir_all(&other).unwrap();
            write(&other, 2, 1.0);
            std::fs::remove_file(d.join(WEIGHTS)).unwrap();
            std::os::unix::fs::symlink(other.join(WEIGHTS), d.join(WEIGHTS)).unwrap();
            assert!(read_again(&kn).unwrap_err().contains("other files"));
        }
        // (what a client is told names the adapter, not the server's directory)
        let told = refusal("x").msg;
        assert!(told.starts_with("adapter x: ") && !told.contains(&*root.display().to_string()), "{told}");
        // (the words let go past the host's copies: the shapes and the bytes on the GPU are still said)
        let mut shed = served.clone();
        shed.shed();
        assert!(shed.pairs[0].a.is_empty() && shapes(&shed) == shapes(&served) && shed.bytes() == served.bytes());
        // (the checked cuts: rows past B's are refused, not a panic)
        let p = &served.pairs[0];
        assert!(b_rows(p, 2, 2).is_err());
        assert_eq!(b_rows(p, 1, 2).unwrap().len(), 2 * p.rank);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A known adapter of name `name` for the loader's tests (nothing on disk: the work given is the test's).
    fn known(name: &str) -> std::sync::Arc<Known> {
        std::sync::Arc::new(Known {
            name: name.into(),
            source: String::new(),
            dir: PathBuf::new(),
            seal: Seal::default(),
            shapes: Vec::new(),
            lands: Vec::new(),
        })
    }

    /// The loader's answers, waited for (10 s at most).
    fn answers(l: &mut Loader) -> Vec<(u32, std::result::Result<Packed, String>)> {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let got = l.take();
            if !got.is_empty() || std::time::Instant::now() > until {
                return got;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// A loader whose work panics on one adapter (a damaged or hostile file) answers it with an error naming it, and is asked the next adapter: before,
    /// the panic ended its thread with the question in flight never answered, and every later request for an adapter not in a slot waited for ever.
    #[test]
    fn a_loader_that_panics_on_an_adapter_refuses_it_and_serves_the_next() {
        let work: Work = std::sync::Arc::new(|kn: &Known| if kn.name == "bad" { panic!("a damaged file") } else { Ok(Vec::new()) });
        let mut l = Loader::new(worker(work)).unwrap();
        l.ask(1, &known("bad"));
        let got = answers(&mut l);
        assert!(matches!(&got[..], [(1, Err(e))] if e.contains("adapter bad")), "{:?}", got.iter().map(|g| g.0).collect::<Vec<_>>());
        assert!(l.asked.get().is_none() && l.restarts == 0);
        l.ask(2, &known("good"));
        assert!(matches!(&answers(&mut l)[..], [(2, Ok(_))]));
    }

    /// A loader whose thread is gone (its channels closed) answers the question in flight with an error, is started again (bounded, logged), and the
    /// next adapter is read; one that has not answered past its deadline is given up on and started again alike.
    #[test]
    fn a_loader_that_is_gone_is_started_again() {
        let made = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let m = made.clone();
        let real = worker(std::sync::Arc::new(|_: &Known| Ok(Vec::new())));
        let spawn: Box<dyn Fn() -> std::result::Result<Ends, String>> = Box::new(move || {
            // (the first loader is gone at once: no thread at its ends)
            if m.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                let (ask, _) = std::sync::mpsc::channel();
                let (_, done) = std::sync::mpsc::channel();
                return Ok((ask, done));
            }
            real()
        });
        let mut l = Loader::new(spawn).unwrap();
        l.ask(1, &known("a"));
        assert!(matches!(&l.take()[..], [(1, Err(_))]));
        assert_eq!((l.restarts, l.dead, made.load(std::sync::atomic::Ordering::SeqCst)), (1, false, 2));
        l.ask(2, &known("b"));
        assert!(matches!(&answers(&mut l)[..], [(2, Ok(_))]));
        // (past the deadline: a work that does not answer in time)
        let slow: Work = std::sync::Arc::new(|_: &Known| {
            std::thread::sleep(std::time::Duration::from_millis(300));
            Ok(Vec::new())
        });
        let mut l = Loader::new(worker(slow)).unwrap();
        l.deadline = std::time::Duration::from_millis(50);
        l.ask(3, &known("c"));
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(matches!(&l.take()[..], [(3, Err(e))] if e.contains("deadline")));
        assert_eq!(l.restarts, 1);
        // (started again past the bound: dead, and asked nothing more)
        l.restarts = LOAD_RESTARTS;
        l.restart("a test");
        assert!(l.dead);
        l.ask(4, &known("d"));
        assert!(l.asked.get().is_none());
    }

    /// An adapter's modules land on the description's products by their matrices' names: a module stacked with others (q, k and v in one product) on its own
    /// rows of the product's output; a module the description has no product of, and one whose shape is not its matrix's, refused in words.
    #[test]
    fn modules_land_on_their_rows_of_a_stacked_product() {
        use crate::dynamic::{Op, Slot};
        let item = |m: &[&str], rows, cols| crate::weights::Item { members: m.iter().map(|s| s.to_string()).collect(), rows, cols };
        let mats = vec![
            item(&["l.0.q.weight", "l.0.k.weight", "l.0.v.weight"], 32, 16),
            item(&["l.0.o.weight"], 16, 16),
            item(&["l.0.gate.weight", "l.0.up.weight"], 64, 16),
        ];
        let layers = vec![vec![
            Op::Linear { w: 0, x: Slot::H, y: Slot::Proj, name: "qkv" },
            Op::Linear { w: 1, x: Slot::Att, y: Slot::O, name: "o" },
            Op::GateUpSilu { w: 2, inter: 32 },
        ]];
        let dims = |n: &str| match n {
            "l.0.q.weight" => Some(vec![16, 16]),
            "l.0.k.weight" | "l.0.v.weight" => Some(vec![8, 16]),
            "l.0.gate.weight" | "l.0.up.weight" => Some(vec![32, 16]),
            _ => None,
        };
        let pair =
            |m: &str, rows| Pair { matrix: m.to_string(), rank: 2, rows, cols: 16, scale: 1.0, a: vec![0; 32], b: vec![0; rows * 2], words: (32, rows * 2) };
        let pairs = [pair("l.0.v.weight", 8), pair("l.0.up.weight", 32), pair("l.0.o.weight", 16)];
        let l = land(&layers, &mats, &dims, &pairs).unwrap();
        let at: Vec<(usize, usize, usize, usize)> = l.iter().map(|x| (x.op, x.col, x.rows, x.stride)).collect();
        assert_eq!(at, vec![(0, 24, 8, 32), (1, 0, 16, 16), (2, 32, 32, 64)]);
        assert!(land(&layers, &mats, &dims, &[pair("l.0.lm_head.weight", 16)]).unwrap_err().contains("no product"));
        assert!(land(&layers, &mats, &dims, &[pair("l.0.k.weight", 16)]).unwrap_err().contains("where the matrix is [8, 16]"));
    }
}
