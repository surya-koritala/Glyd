//! The models that other programs keep on this computer, read where they are: Ollama's store (a manifest for each name, the files by their digests), LM Studio's
//! folder and llama.cpp's cache; and the folders that the person names (`model_folders` in the config file). `glyd ls` lists them, each with what to type for it or the reason glyd does not run it; `ollama:NAME` is a model of Ollama's
//! by its name there, for every command that takes a GGUF file (src/gguf.rs). The Hugging Face cache, which vLLM and llama.cpp use too, is glyd's own
//! (src/hub.rs), and its models are listed as downloaded.
//!
//! Nothing here writes, moves or deletes a file. A manifest is another program's text: a name of it is held to Ollama's rule for names and a digest to 64
//! hexadecimal digits before either is part of a path, and a link that leads out of a program's folder is not followed.

use crate::levels;
use crate::models::{KeptBy, Local};
use crate::ui::Refusal;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// What stands before the name of a model of Ollama's.
const OLLAMA: &str = "ollama:";
/// The largest manifest read.
const MANIFEST_BYTES: u64 = 4 << 20;
/// The most entries of one folder that are looked at.
const ENTRIES: usize = 4096;

const OUT: &str = "a link that leads out of the program's folder, which glyd does not follow";

/// A model that another program keeps here.
#[derive(Clone, Debug, PartialEq)]
pub struct Other {
    /// What a command takes for it: `ollama:NAME`, or the path of its file or folder.
    pub model: String,
    pub program: &'static str,
    pub bytes: u64,
    /// Why glyd does not run it; None where it reads it.
    pub why: Option<String>,
}

/// The folders looked in.
#[derive(Debug, Default, PartialEq)]
struct Places {
    ollama: Vec<PathBuf>,
    lm_studio: Vec<PathBuf>,
    llama_cpp: Vec<PathBuf>,
    /// The person's own (the config file's `model_folders`).
    named: Vec<PathBuf>,
    /// Why the config file is not read, where it is not.
    config: Option<String>,
}

/// What the folders that the person names are kept by, in the lists.
const NAMED: &str = "your folder";

/// The folders of this computer: Ollama's ($OLLAMA_MODELS, the account's, and the one of the service its Linux installer makes), LM Studio's as its
/// documentation gives it, llama.cpp's ($LLAMA_CACHE, else the cache folder it had before it used the Hugging Face cache).
fn places(var: &dyn Fn(&str) -> Option<String>, home: &Path, system: &str) -> Places {
    let set = |k: &str| var(k).map(|v| v.trim().trim_matches(['"', '\'']).to_string()).filter(|v| !v.is_empty()).map(PathBuf::from);
    let mut at = Places::default();
    at.ollama.extend(set("OLLAMA_MODELS"));
    if !home.as_os_str().is_empty() {
        at.ollama.push(home.join(".ollama").join("models"));
        at.lm_studio.push(home.join(".lmstudio").join("models"));
    }
    if system == "linux" {
        at.ollama.push("/usr/share/ollama/.ollama/models".into());
    }
    let cache = match system {
        "windows" => set("LOCALAPPDATA"),
        "macos" => Some(home.join("Library").join("Caches")),
        _ => set("XDG_CACHE_HOME").or_else(|| Some(home.join(".cache"))),
    };
    at.llama_cpp.extend(set("LLAMA_CACHE").or_else(|| cache.map(|c| c.join("llama.cpp"))));
    at
}

fn places_here() -> Places {
    let var = |k: &str| std::env::var(k).ok();
    let (named, config) = match crate::config::File::load(&crate::args::Args::from(std::iter::empty::<String>()), &var) {
        Ok(f) => (f.model_folders, None),
        Err(e) => (Vec::new(), Some(e)),
    };
    Places { named, config, ..places(&var, Path::new(&crate::os::home()), std::env::consts::OS) }
}

impl Places {
    /// The folders of files, each with the program that keeps it and how many folders down its models are: LM Studio's PUBLISHER/MODEL/FILE; llama.cpp's
    /// files, and models--ORG--NAME/snapshots/REVISION/FILE where $LLAMA_CACHE is a cache of the Hub's form; the person's own.
    fn folders(&self) -> [(&'static str, &[PathBuf], usize); 3] {
        [("LM Studio", &self.lm_studio, 3), ("llama.cpp", &self.llama_cpp, 4), (NAMED, &self.named, 4)]
    }
}

/// `path` where it, its links followed, is under `root` (a folder with its own links followed).
fn within(root: &Path, path: &Path) -> bool {
    std::fs::canonicalize(path).is_ok_and(|p| p.starts_with(root))
}

/// The names in a folder, in order; a name that is no text, or holds a control character, is left out.
fn names_in(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut v: Vec<String> = std::fs::read_dir(dir)?
        .take(ENTRIES)
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| !n.starts_with('.') && !n.chars().any(char::is_control))
        .collect();
    v.sort();
    Ok(v)
}

// ---- Ollama's store --------------------------------------------------------------------------------------------------------------------------------

/// A model's name in Ollama's form: HOST/NAMESPACE/MODEL:TAG.
#[derive(Clone, Debug)]
struct Name {
    host: String,
    namespace: String,
    model: String,
    tag: String,
}

/// Whether `s` may be a part of a name (Ollama's rule, types/model/name.go): a letter, a digit or `_`, then those, `-`, and, where the part allows them,
/// `.` and `:`. No part is a path of its own.
fn is_part(s: &str, most: usize, more: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    s.len() <= most && s.starts_with(word) && s.chars().all(|c| word(c) || c == '-' || more.contains(c))
}

impl Name {
    fn of(host: &str, namespace: &str, model: &str, tag: &str) -> Option<Name> {
        let ok = is_part(host, 350, ".:") && is_part(namespace, 80, "") && is_part(model, 80, ".") && is_part(tag, 80, ".");
        // (the registry's two addresses are one)
        let host = if host.eq_ignore_ascii_case("ollama.com") { "registry.ollama.ai" } else { host };
        ok.then(|| Name { host: host.into(), namespace: namespace.into(), model: model.into(), tag: tag.into() })
    }

    /// A name as a person writes it, with Ollama's defaults for what is left out.
    fn read(word: &str) -> Option<Name> {
        let (path, tag) = match word.rsplit_once(':') {
            Some((p, t)) if !t.contains('/') => (p, t),
            _ => (word, "latest"),
        };
        let mut parts = path.rsplitn(3, '/');
        let model = parts.next()?;
        let namespace = parts.next().unwrap_or("library");
        Name::of(parts.next().unwrap_or("registry.ollama.ai"), namespace, model, tag)
    }

    /// The shortest form Ollama lists it by.
    fn short(&self) -> String {
        let Name { host, namespace, model, tag } = self;
        match (host.eq_ignore_ascii_case("registry.ollama.ai"), namespace.eq_ignore_ascii_case("library")) {
            (true, true) => format!("{model}:{tag}"),
            (true, false) => format!("{namespace}/{model}:{tag}"),
            _ => format!("{host}/{namespace}/{model}:{tag}"),
        }
    }

    fn is(&self, o: &Name) -> bool {
        self.short().eq_ignore_ascii_case(&o.short())
    }
}

/// The names in a store with their manifests' paths: `manifests-v2`, then the `manifests` of before, each HOST/NAMESPACE/MODEL/TAG. Err: the folder cannot be
/// read.
fn manifests(store: &Path) -> std::io::Result<Vec<(Name, PathBuf)>> {
    let mut out: Vec<(Name, PathBuf)> = Vec::new();
    let mut failed = None;
    for top in ["manifests-v2", "manifests"] {
        let top = store.join(top);
        let hosts = match names_in(&top) {
            Ok(h) => h,
            Err(e) => {
                if e.kind() != std::io::ErrorKind::NotFound {
                    failed = Some(e);
                }
                continue;
            }
        };
        for host in hosts {
            for namespace in names_in(&top.join(&host)).unwrap_or_default() {
                for model in names_in(&top.join(&host).join(&namespace)).unwrap_or_default() {
                    let dir = top.join(&host).join(&namespace).join(&model);
                    for tag in names_in(&dir).unwrap_or_default() {
                        // (a host's port is written %3A in the newer tree)
                        let Some(n) = Name::of(&host.replace("%3A", ":").replace("%3a", ":"), &namespace, &model, &tag) else { continue };
                        if !out.iter().any(|(o, _)| o.is(&n)) {
                            out.push((n, dir.join(&tag)));
                        }
                    }
                }
            }
        }
    }
    match failed {
        Some(e) if out.is_empty() => Err(e),
        _ => Ok(out),
    }
}

fn unreadable(e: &std::io::Error) -> String {
    match e.kind() {
        std::io::ErrorKind::PermissionDenied => "this account may not read it".into(),
        _ => format!("it cannot be read ({e})"),
    }
}

/// The file of the store that `digest` (`sha256:` and 64 hexadecimal digits) names, with its size.
fn blob(store: &Path, digest: &str) -> Result<(PathBuf, u64), String> {
    let hex = digest.strip_prefix("sha256:").or_else(|| digest.strip_prefix("sha256-")).unwrap_or("");
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("its manifest names a file by something that is no sha256 digest".into());
    }
    let path = store.join("blobs").join(format!("sha256-{hex}"));
    match std::fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err("its file is not in the store: a download that did not end".into()),
        Err(e) => return Err(format!("its file: {}", unreadable(&e))),
        Ok(_) => {}
    }
    if !within(store, &path) {
        return Err(format!("its file is {OUT}"));
    }
    let m = std::fs::File::open(&path).and_then(|f| f.metadata()).map_err(|e| format!("its file: {}", unreadable(&e)))?;
    if !m.is_file() {
        return Err("its file in the store is no file".into());
    }
    Ok((path, m.len()))
}

fn manifest(store: &Path, path: &Path) -> Result<Value, String> {
    if !within(store, path) {
        return Err(format!("its manifest is {OUT}"));
    }
    // (a file, and a small one, before it is opened: a manifest is a few kilobytes)
    match std::fs::metadata(path) {
        Err(e) => return Err(format!("its manifest: {}", unreadable(&e))),
        Ok(m) if !m.is_file() || m.len() > MANIFEST_BYTES => return Err("its manifest is not one".into()),
        Ok(_) => {}
    }
    let text = std::fs::read(path).map_err(|e| format!("its manifest: {}", unreadable(&e)))?;
    serde_json::from_slice(&text).map_err(|_| "its manifest is not JSON".into())
}

/// The GGUF file that a manifest gives a model's weights in, with its size, or why there is none for glyd.
fn weights(store: &Path, m: &Value) -> Result<(PathBuf, u64), String> {
    // (a list of manifests, one for each of Ollama's runners, whole or by digest: the first with a GGUF file)
    if let Some(each) = m["manifests"].as_array() {
        let mut why = "its manifest lists no form of it".to_string();
        for c in each.iter().take(16) {
            let read = match c["digest"].as_str().filter(|_| c["layers"].is_null()) {
                Some(d) => blob(store, d).and_then(|(p, _)| manifest(store, &p)),
                None => Ok(c.clone()),
            };
            match read.and_then(|c| layer(store, &c)) {
                Ok(found) => return Ok(found),
                Err(e) => why = e,
            }
        }
        return Err(why);
    }
    layer(store, m)
}

fn layer(store: &Path, m: &Value) -> Result<(PathBuf, u64), String> {
    let layers = m["layers"].as_array().map(Vec::as_slice).unwrap_or_default();
    let of = |kind: &str| -> Vec<&Value> {
        layers.iter().filter(|l| l["mediaType"].as_str().and_then(|t| t.strip_prefix("application/vnd.ollama.image.")) == Some(kind)).collect()
    };
    let models = of("model");
    let [model] = models[..] else {
        return Err(match models.len() {
            0 if !of("tensor").is_empty() => "Ollama keeps it as one file a tensor, a form glyd does not read".into(),
            0 => "Ollama has no weights of it on this computer".into(),
            n => format!("Ollama keeps it in {n} files, which glyd does not read as one model"),
        });
    };
    if !of("adapter").is_empty() {
        return Err("it is a model with a LoRA adapter in Ollama's form, which glyd does not read".into());
    }
    let (path, bytes) = blob(store, model["digest"].as_str().unwrap_or(""))?;
    match model["size"].as_u64() {
        Some(n) if n != bytes => Err(format!("its file has {bytes} bytes and its manifest says {n}")),
        _ => Ok((path, bytes)),
    }
}

/// Whether `word` names a model of Ollama's (`ollama:NAME`).
pub fn is_ollama(word: &str) -> bool {
    word.starts_with(OLLAMA)
}

/// `word` as it was typed for a model, without the level that stands after its name. (`ollama:NAME` and `ollama:NAME:latest` name a model and a tag of Ollama's, which are no level.)
pub(crate) fn without_level(word: &str) -> &str {
    match levels::split_tag(word) {
        (_, Some(tag)) if is_ollama(word) && (levels::by_name(&tag).is_none() || word.matches(':').count() == 1) => word,
        (name, _) => name,
    }
}

/// The GGUF file of the model that `word` (`ollama:NAME[:TAG][:LEVEL]`) names in Ollama's store here, and its `:LEVEL` (empty where it has none).
pub fn ollama_model(word: &str) -> Result<(String, &str), Refusal> {
    ollama_in(word, &places_here().ollama)
}

fn ollama_in<'a>(word: &'a str, stores: &[PathBuf]) -> Result<(String, &'a str), Refusal> {
    let name = word.strip_prefix(OLLAMA).unwrap_or(word);
    let mut looked = Vec::new();
    // (the whole word first: a tag may be spelled as a level is)
    let level = name.rfind(':').filter(|i| levels::by_name(&name[i + 1..]).is_some());
    for (name, level) in [Some((name, "")), level.map(|i| name.split_at(i))].into_iter().flatten() {
        let Some(asked) = Name::read(name) else { continue };
        for store in stores {
            let Ok(store) = std::fs::canonicalize(store) else { continue };
            // (the paths are the ones found in the folder, never made of what was typed)
            let found = match manifests(&store) {
                Ok(f) => f,
                Err(e) => {
                    looked.push(format!("{}: {}", crate::os::tilde(&store), unreadable(&e)));
                    continue;
                }
            };
            if let Some((_, path)) = found.iter().find(|(n, _)| n.is(&asked)) {
                return match manifest(&store, path).and_then(|m| weights(&store, &m)) {
                    Ok((file, _)) => Ok((file.display().to_string(), level)),
                    Err(why) => Err(Refusal::unsupported(format!("{word}: {why}"), "glyd ls lists the models of Ollama's that glyd reads")),
                };
            }
        }
    }
    looked.dedup();
    let more = if looked.is_empty() { String::new() } else { format!(" ({})", looked.join("; ")) };
    Err(Refusal::new(format!("{word}: Ollama has no such model on this computer{more}"), "glyd ls lists the models of other programs that are here"))
}

// ---- a model by its file's or folder's name --------------------------------------------------------------------------------------------------------

/// The models in the folders of files that `name` names: by the file, with or without its `.gguf` (a split's name without its part), by the folder it is in, or by both of
/// LM Studio's folders (PUBLISHER/MODEL). Letters' case is not looked at.
fn named(name: &str, at: &Places) -> Vec<Other> {
    let is = |s: &str| s.eq_ignore_ascii_case(name);
    let last = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out: Vec<Other> = Vec::new();
    for (program, dirs, depth) in at.folders() {
        for given in dirs {
            let Ok(root) = std::fs::canonicalize(given) else { continue };
            let mut all = Vec::new();
            files(&root, given, depth, program, &mut all);
            for o in all {
                let path = Path::new(&o.model);
                let file = last(path);
                let stem = match crate::gguf::split_of(&file) {
                    Some((prefix, ..)) => prefix.to_string(),
                    None => file.strip_suffix(".gguf").unwrap_or(&file).to_string(),
                };
                // (the folder itself of safetensors, the one a GGUF file is in; none above the folder looked in)
                let folder = if path.is_dir() { Some(path) } else { path.parent().filter(|p| *p != given.as_path()) };
                let both = folder.and_then(|f| Some(format!("{}/{}", last(f.parent().filter(|p| *p != given.as_path())?), last(f))));
                let hit = is(&file) || is(&stem) || folder.is_some_and(|f| is(&last(f))) || both.is_some_and(|b| is(&b));
                let same = |x: &Other| std::fs::canonicalize(&x.model).ok() == std::fs::canonicalize(path).ok();
                if hit && !out.iter().any(same) {
                    out.push(o);
                }
            }
        }
    }
    out
}

/// What the model word `word` of a command stands for where it names a model in the folders of files: the path to read it at, with the level `word` has; Err where
/// it names several, or one that is not read. None: it names none there.
fn path_of(word: &str, at: &Places) -> Result<Option<(String, &'static str)>, Refusal> {
    let name = levels::split_tag(word).0;
    let found = named(name, at);
    match &found[..] {
        [] => Ok(None),
        [Other { why: Some(why), model, .. }] => {
            Err(Refusal::unsupported(format!("{model}: {why}"), "glyd ls lists the models of other programs that glyd reads"))
        }
        [one] => Ok(Some((format!("{}{}", one.model, &word[name.len()..]), one.program))),
        several => {
            let home = crate::os::home();
            let each: Vec<String> = several.iter().map(|o| typed(&o.model, cfg!(windows), Path::new(&home))).collect();
            Err(Refusal::new(format!("{name} names {} models on this computer", several.len()), format!("Give the path of one: {}", each.join(", "))))
        }
    }
}

/// A command's model given by the name of its file or folder in one of the folders looked in: its path in its place, and a line that says so. A name of the
/// catalog, a path that is there and a Hub id are taken as they are; where a Hub id is one of LM Studio's models here and not downloaded, a line says how to
/// read it with no download. Some(exit status) where it is refused, the reason said.
pub fn resolve_args(a: &mut crate::args::Args) -> Option<i32> {
    if !matches!(a.pos.first().map(String::as_str), Some("run" | "serve" | "prepare" | "fit" | "supports" | "preflight" | "costs")) {
        return None;
    }
    let word = a.pos.get(1)?.clone();
    let name = levels::split_tag(&word).0;
    if is_ollama(&word)
        || word.contains("://")
        || word.contains('\\')
        || word.starts_with(['.', '~', '/'])
        || [name, &word].iter().any(|w| Path::new(w).exists())
    {
        return None;
    }
    if name.contains('/') {
        let fetched = crate::hub::repo_folder(&crate::hub::hub_cache(), name).exists();
        if let (false, Ok(Some((path, program)))) = (fetched, path_of(&word, &places_here())) {
            let path = typed(&path, cfg!(windows), Path::new(&crate::os::home()));
            eprintln!("glyd: a model of this name is on this computer already ({program}): glyd {} {path} reads it there, with nothing to download", a.pos[0]);
        }
        return None;
    }
    if matches!(crate::models::resolve_with(&word, &crate::models::Manifest::load(), &|_| false), Ok(Some(_))) {
        return None;
    }
    match path_of(&word, &places_here()) {
        Ok(None) => None,
        Ok(Some((path, program))) => {
            eprintln!("glyd: {word} is read where it is ({program}: {}), which stays as it is", crate::os::tilde(Path::new(&path)));
            a.pos[1] = path;
            None
        }
        Err(r) => {
            crate::ui::Ui::new().refuse(&r);
            Some(r.code)
        }
    }
}

// ---- folders of files ------------------------------------------------------------------------------------------------------------------------------

/// The models under `dir`, down to `depth` folders: a GGUF file (of a split its first part, with the size of all; no vision part, `mmproj`), a folder with a
/// config.json and safetensors files.
fn files(root: &Path, dir: &Path, depth: usize, program: &'static str, out: &mut Vec<Other>) {
    let names = names_in(dir).unwrap_or_default();
    let ends = |ext: &str| names.iter().any(|n| n.ends_with(ext));
    if ends(".safetensors") && names.iter().any(|n| n == "config.json") {
        let bytes = names.iter().filter(|n| n.ends_with(".safetensors")).filter_map(|n| std::fs::metadata(dir.join(n)).ok()).map(|m| m.len()).sum();
        // (each file that a load opens is the folder's own)
        let own = names.iter().all(|n| within(root, &dir.join(n)));
        out.push(Other { model: dir.display().to_string(), program, bytes, why: (!own).then(|| format!("a file of it is {OUT}")) });
        return;
    }
    for n in &names {
        let path = dir.join(n);
        let gguf = n.to_ascii_lowercase().ends_with(".gguf");
        let part = crate::gguf::split_of(n);
        if gguf && (n.starts_with("mmproj") || part.is_some_and(|(_, k, _)| k > 1)) {
            continue;
        }
        let link = std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink());
        let parts: Vec<PathBuf> = match part {
            Some((prefix, _, m)) => (1..=m.min(ENTRIES as u32)).map(|k| dir.join(crate::gguf::split_name(prefix, k, m))).collect(),
            None => vec![path.clone()],
        };
        let own = parts.iter().all(|p| !p.exists() || within(root, p)) && (!link || within(root, &path));
        if gguf && (!own || path.is_file()) {
            let bytes = parts.iter().filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum();
            out.push(Other { model: path.display().to_string(), program, bytes, why: (!own).then(|| OUT.to_string()) });
        } else if !gguf && own && depth > 0 && path.is_dir() {
            files(root, &path, depth - 1, program, out);
        }
    }
}

/// Why glyd does not run the model at `path`, a GGUF file or a folder of safetensors, without the path or name the reason begins with (the line says it); None
/// where it reads it.
///
/// A header is read once as long as its file stays as it is: the vocabulary in it takes a part of a second, and a service looks often.
fn refused(path: &Path) -> Option<String> {
    type Read = std::collections::HashMap<(PathBuf, u64, Option<std::time::SystemTime>), Option<String>>;
    static READ: Mutex<Option<Read>> = Mutex::new(None);
    let of = if path.is_dir() { path.join("config.json") } else { path.to_path_buf() };
    let Ok(m) = std::fs::metadata(&of) else { return refused_now(path) };
    let key = (path.to_path_buf(), m.len(), m.modified().ok());
    let read = || READ.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(said) = read().as_ref().and_then(|r| r.get(&key).cloned()) {
        return said;
    }
    let said = refused_now(path);
    read().get_or_insert_default().insert(key, said.clone());
    said
}

fn refused_now(path: &Path) -> Option<String> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let why = if !path.is_dir() {
        crate::gguf::refused(path)?
    } else {
        match std::fs::read_to_string(path.join("config.json")) {
            Ok(text) => crate::quantized::refused_dir(path, &name).or_else(|| crate::support::family(&text, &name).err())?.what,
            Err(e) => unreadable(&e),
        }
    };
    let (path, name) = (format!("{}: ", path.display()), format!("{name}: "));
    Some(why.strip_prefix(&path).or_else(|| why.strip_prefix(&name)).unwrap_or(&why).to_string())
}

/// A reason in one line, of a length a table's last column has.
fn one_line(why: &str) -> String {
    let words = crate::ui::clean(why).split_whitespace().collect::<Vec<_>>().join(" ");
    match words.char_indices().nth(240) {
        Some((i, _)) => format!("{}...", &words[..i]),
        None => words,
    }
}

/// The models that other programs keep on this computer. Each file's header is read, as `glyd fit` reads it, and nothing is loaded.
pub fn find() -> Vec<Other> {
    find_in(&places_here(), &crate::hub::hub_cache())
}

fn find_in(at: &Places, hub: &Path) -> Vec<Other> {
    // (each with the path that is read for it)
    let mut found: Vec<(Other, Option<PathBuf>)> = Vec::new();
    let mut seen: Vec<PathBuf> = std::fs::canonicalize(hub).into_iter().collect();
    let mut fresh = |p: &PathBuf| {
        std::fs::canonicalize(p).ok().filter(|p| {
            !seen.contains(p) && {
                seen.push(p.clone());
                true
            }
        })
    };
    let mut names: Vec<Name> = Vec::new();
    for given in &at.ollama {
        let Some(store) = fresh(given) else { continue };
        let program = "Ollama";
        match manifests(&store) {
            // (a folder that this account may not read is said, by its path)
            Err(e) => found.push((Other { model: given.display().to_string(), program, bytes: 0, why: Some(unreadable(&e)) }, None)),
            Ok(all) => {
                for (n, path) in all {
                    // (`ollama:NAME` is the first store's that has the name)
                    if names.iter().any(|o| o.is(&n)) {
                        continue;
                    }
                    let model = format!("{OLLAMA}{}", n.short());
                    names.push(n);
                    found.push(match manifest(&store, &path).and_then(|m| weights(&store, &m)) {
                        Ok((file, bytes)) => (Other { model, program, bytes, why: None }, Some(file)),
                        Err(why) => (Other { model, program, bytes: 0, why: Some(why) }, None),
                    });
                }
            }
        }
    }
    let mut listed: Vec<PathBuf> = Vec::new();
    for (program, dirs, depth) in at.folders() {
        for given in dirs {
            // (a folder that the person names is said where it is not one)
            if program == NAMED && !given.is_dir() {
                let why = "model_folders in the config file names it, and there is no such folder";
                found.push((Other { model: given.display().to_string(), program, bytes: 0, why: Some(why.into()) }, None));
                continue;
            }
            let Some(root) = fresh(given) else { continue };
            let mut out = Vec::new();
            files(&root, given, depth, program, &mut out);
            // (one that a folder inside another has been listed from already is one model)
            out.retain(|o| std::fs::canonicalize(&o.model).map_or(true, |p| !listed.contains(&p) && (listed.push(p), true).1));
            found.extend(out.into_iter().map(|o| {
                let path = o.why.is_none().then(|| PathBuf::from(&o.model));
                (o, path)
            }));
        }
    }
    if let Some(e) = &at.config {
        found.push((Other { model: "model_folders".into(), program: NAMED, bytes: 0, why: Some(e.clone()) }, None));
    }
    // (a header's vocabulary takes a part of a second to read: several at once)
    let next = AtomicUsize::new(0);
    let whys: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());
    let read = || {
        while let Some((i, (_, path))) = Some(next.fetch_add(1, Ordering::Relaxed)).and_then(|i| Some((i, found.get(i)?))) {
            if let Some(why) = path.as_deref().and_then(refused) {
                whys.lock().unwrap_or_else(|e| e.into_inner()).push((i, why));
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 1..found.len().min(8) {
            s.spawn(read);
        }
        read();
    });
    for (i, why) in whys.into_inner().unwrap_or_else(|e| e.into_inner()) {
        found[i].0.why = Some(why);
    }
    let why = |o: &Other| o.why.as_deref().map(one_line).or_else(|| not_typed(&o.model, cfg!(windows)));
    found.into_iter().map(|(o, _)| Other { why: why(&o), ..o }).collect()
}

/// Why a model's name is not given to type, though glyd reads the model: Windows' two shells have no form of quotes in common for a name with one of their own
/// marks in it, so only letters, digits and marks that both read as they are within `"` are given.
fn not_typed(model: &str, windows: bool) -> Option<String> {
    let as_is = |c: char| c.is_alphanumeric() || " /\\?._-~:+@()[]{},;&'=#".contains(c);
    (windows && !model.chars().all(as_is)).then(|| "its name has a mark that Windows' shells do not read as it is: rename the file to run it".to_string())
}

/// A model as it is typed: a path under the home folder with `~` where a shell reads that, one with a space or another mark in quotes.
fn typed(model: &str, windows: bool, home: &Path) -> String {
    let plain = |s: &str| s.chars().all(|c| c.is_alphanumeric() || "/._-~:+@".contains(c) || windows && c == '\\');
    let short = if windows || is_ollama(model) { model.to_string() } else { crate::os::tilde_in(Path::new(model), home) };
    match (plain(&short), windows) {
        (true, _) => short,
        (false, true) => format!("\"{model}\""),
        (false, false) => format!("'{}'", model.replace('\'', "'\\''")),
    }
}

/// Those of them that glyd reads, as the lists of this computer's models have them (`models::Local`): `ollama:NAME`; a GGUF file by its name, with the folders it is in
/// where two have the same; a folder of safetensors as PUBLISHER/MODEL. One whose name a request cannot carry as it is (`plain`) is run by its path alone.
fn listed(found: &[Other], at: &Places) -> Vec<Local> {
    let parts = |o: &Other| -> Vec<String> {
        let path = Path::new(&o.model);
        let under = at.folders().into_iter().flat_map(|(_, dirs, _)| dirs).filter_map(|d| path.strip_prefix(d).ok()).min_by_key(|p| p.components().count());
        under.unwrap_or(path).components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect()
    };
    let gguf = |p: &[String]| p.last().is_some_and(|f| f.to_ascii_lowercase().ends_with(".gguf"));
    let all: Vec<(&Other, Vec<String>)> =
        found.iter().filter(|o| o.why.is_none()).map(|o| (o, if is_ollama(&o.model) { Vec::new() } else { parts(o) })).collect();
    let twice = |file: &str| all.iter().filter(|(_, p)| gguf(p) && p.last().is_some_and(|f| f == file)).count() > 1;
    let mut out: Vec<Local> = Vec::new();
    for (o, p) in &all {
        let name = match p.last() {
            None => o.model.clone(),
            Some(file) if gguf(p) && !twice(file) => file.clone(),
            Some(_) => p[p.len().saturating_sub(if gguf(p) { 3 } else { 2 })..].join("/"),
        };
        // (a folder by itself has a name that could be the catalog's)
        let plain = name.chars().all(|c| c.is_ascii_alphanumeric() || "._-:/+".contains(c)) && (p.is_empty() || gguf(p) || name.contains('/'));
        if plain && !out.iter().any(|l| l.repo == name) {
            let kept_by = Some(KeptBy { program: o.program, word: o.model.clone() });
            out.push(Local { repo: name, bytes: o.bytes, level: "gguf".into(), name: None, license: None, part: None, kept_by });
        }
    }
    out
}

/// What the last look found.
struct Look {
    at: Option<Instant>,
    /// One is under way.
    busy: bool,
    found: Vec<Local>,
}

/// `downloaded`, and after them the models that other programs keep here and glyd reads. A service asks at every request: what was found is good for a few seconds, and a folder that
/// does not answer (another computer's that is off) holds nobody up for longer than a moment.
pub fn with_them(downloaded: Vec<Local>) -> Vec<Local> {
    static LAST: Mutex<Look> = Mutex::new(Look { at: None, busy: false, found: Vec::new() });
    static LOOKED: Condvar = Condvar::new();
    let last = || LAST.lock().unwrap_or_else(|e| e.into_inner());
    let mut look = last();
    if !look.busy && look.at.is_none_or(|at| at.elapsed() >= Duration::from_secs(5)) {
        look.busy = true;
        std::thread::spawn(move || {
            let found = std::panic::catch_unwind(|| {
                let at = places_here();
                listed(&find_in(&at, &crate::hub::hub_cache()), &at)
            });
            *last() = Look { at: Some(Instant::now()), busy: false, found: found.unwrap_or_default() };
            LOOKED.notify_all();
        });
    }
    let most = Duration::from_secs(if look.at.is_none() { 10 } else { 1 });
    look = LOOKED.wait_timeout_while(look, most, |l| l.busy).unwrap_or_else(|e| e.into_inner()).0;
    beside(downloaded, &look.found)
}

/// `downloaded`, and those of `theirs` whose name none of them has.
pub(crate) fn beside(mut downloaded: Vec<Local>, theirs: &[Local]) -> Vec<Local> {
    let fresh: Vec<Local> = theirs.iter().filter(|t| !downloaded.iter().any(|l| l.repo == t.repo)).cloned().collect();
    downloaded.extend(fresh);
    downloaded
}

/// The chat template of the model that `glyd serve` takes `word` for, read where it is. None: it has none, or writes no text (an embedding model).
pub(crate) fn chat_of(word: &str) -> Option<crate::chat::Chat> {
    let path = if is_ollama(word) { ollama_model(word).ok()?.0 } else { word.to_string() };
    let path = Path::new(&path);
    if path.is_dir() {
        return crate::chat::Chat::load(path).ok().flatten().filter(|_| !path.join("modules.json").exists());
    }
    let g = crate::gguf::File::open(path).ok()?.gguf;
    let embeds = g.str("general.architecture").is_some_and(|a| g.u64(&format!("{a}.pooling_type")).is_some_and(|n| n > 0));
    crate::chat::Chat::from_template(g.str("tokenizer.chat_template").filter(|_| !embeds)?).ok()
}

/// The lines of `glyd ls` for them, none where there are none: the ones glyd reads, then the others, each with its reason.
pub fn lines(others: &[Other]) -> Vec<String> {
    let home = crate::os::home();
    let typed = |o: &Other| typed(&o.model, cfg!(windows), Path::new(&home));
    let size = |n: u64| if n == 0 { "-".to_string() } else { format!("{:.1} GB", n as f64 / 1e9) };
    let (no, yes): (Vec<&Other>, Vec<&Other>) = others.iter().partition(|o| o.why.is_some());
    let w = others.iter().map(|o| typed(o).chars().count()).max().unwrap_or(0).max("MODEL".len());
    let mut out = Vec::new();
    if !yes.is_empty() {
        out.extend([
            String::new(),
            "Models of other programs, read where they are (glyd run MODEL):".into(),
            format!("{:<w$}  {:>10}  KEPT BY", "MODEL", "SIZE"),
        ]);
        out.extend(yes.iter().map(|o| format!("{:<w$}  {:>10}  {}", typed(o), size(o.bytes), o.program)));
    }
    if !no.is_empty() {
        out.extend([
            String::new(),
            "Models of other programs that glyd does not run:".into(),
            format!("{:<w$}  {:>10}  {:<9}  WHY", "MODEL", "SIZE", "KEPT BY"),
        ]);
        out.extend(no.iter().map(|o| format!("{:<w$}  {:>10}  {:<9}  {}", typed(o), size(o.bytes), o.program, o.why.as_deref().unwrap_or(""))));
    }
    out
}

/// They in `glyd ls --json`'s answer: `reason` null where glyd reads the model.
pub fn json(others: &[Other]) -> Value {
    others.iter().map(|o| serde_json::json!({"model": o.model, "program": o.program, "bytes": o.bytes, "reason": o.why})).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of the test's own, taken out as it ends.
    struct Dir(PathBuf);

    impl Dir {
        fn new() -> Dir {
            static N: AtomicUsize = AtomicUsize::new(0);
            let d = std::env::temp_dir().join(format!("glyd-others-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
            std::fs::create_dir_all(&d).unwrap();
            Dir(std::fs::canonicalize(d).unwrap())
        }
        fn put(&self, path: &str, bytes: &[u8]) -> PathBuf {
            let p = self.0.join(path);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, bytes).unwrap();
            p
        }
        /// A blob of the store and its digest.
        fn blob(&self, bytes: &[u8]) -> String {
            use sha2::{Digest, Sha256};
            let hex: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
            self.put(&format!("blobs/sha256-{hex}"), bytes);
            format!("sha256:{hex}")
        }
        fn why(&self, name: &str) -> String {
            ollama_in(name, std::slice::from_ref(&self.0)).unwrap_err().what
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn layers(of: &[(&str, &str, usize)]) -> Vec<u8> {
        let l: Vec<Value> =
            of.iter().map(|(k, d, n)| serde_json::json!({"mediaType": format!("application/vnd.ollama.image.{k}"), "digest": d, "size": n})).collect();
        serde_json::to_vec(&serde_json::json!({"schemaVersion": 2, "layers": l})).unwrap()
    }

    fn gguf() -> Vec<u8> {
        crate::gguf::tests::tiny_qwen3(30, 0)
    }

    #[test]
    fn a_name_of_ollamas_is_found_as_ollama_writes_it() {
        let d = Dir::new();
        let g = gguf();
        let one = d.blob(&g);
        let m = layers(&[("model", &one, g.len()), ("template", "sha256:0", 1)]);
        d.put("manifests/registry.ollama.ai/library/qwen3/8b", &m);
        d.put("manifests/registry.ollama.ai/library/qwen3/latest", &m);
        d.put("manifests/registry.ollama.ai/library/qwen3/wren", &m);
        d.put("manifests/registry.ollama.ai/me/mine/v1", &m);
        // (the newer tree: the registry's other address, a port, a list whose first entry has no GGUF and whose second is by its digest)
        let by_digest = d.blob(&m);
        let list = format!(r#"{{"manifests":[{{"layers":[]}},{{"digest":"{by_digest}"}}]}}"#);
        d.put("manifests-v2/ollama.com/library/listed/latest", list.as_bytes());
        d.put("manifests-v2/localhost%3A5000/team/own/latest", &m);
        let file = d.0.join("blobs").join(one.replace(':', "-")).display().to_string();
        let at = std::slice::from_ref(&d.0);
        for (word, level) in [
            ("ollama:qwen3:8b", ""),
            ("ollama:qwen3", ""),
            ("ollama:Qwen3:8B", ""),
            ("ollama:library/qwen3:8b", ""),
            ("ollama:registry.ollama.ai/library/qwen3:8b", ""),
            ("ollama:qwen3:8b:kestrel", ":kestrel"),
            // (a tag of the store before a level of the same name)
            ("ollama:qwen3:wren", ""),
            ("ollama:qwen3:kestrel", ":kestrel"),
            ("ollama:me/mine:v1", ""),
            ("ollama:listed", ""),
            ("ollama:localhost:5000/team/own", ""),
        ] {
            assert_eq!(ollama_in(word, at).unwrap(), (file.clone(), level), "{word}");
        }
        for word in ["ollama:", "ollama:qwen3:9b", "ollama:../qwen3", "ollama:/etc/passwd", "ollama:a/b/c/d:e"] {
            assert!(d.why(word).contains("no such model"), "{word}");
        }
        let found = find_in(&Places { ollama: vec![d.0.clone()], ..Places::default() }, Path::new("/none"));
        let names: Vec<&str> = found.iter().map(|o| o.model.as_str()).collect();
        assert_eq!(
            names,
            [
                "ollama:localhost:5000/team/own:latest",
                "ollama:listed:latest",
                "ollama:qwen3:8b",
                "ollama:qwen3:latest",
                "ollama:qwen3:wren",
                "ollama:me/mine:v1"
            ]
        );
        assert!(found.iter().all(|o| o.why.is_none() && o.bytes == g.len() as u64), "{found:?}");
    }

    #[test]
    fn what_is_not_run_says_why() {
        let d = Dir::new();
        let g = gguf();
        let one = d.blob(&g);
        let gone = format!("sha256:{}", "a".repeat(64));
        for (tag, m, why) in [
            ("cloud", layers(&[]), "no weights of it"),
            ("tensors", layers(&[("tensor", &one, 1)]), "one file a tensor"),
            ("parts", layers(&[("model", &one, g.len()), ("model", &one, g.len())]), "in 2 files"),
            ("lora", layers(&[("model", &one, g.len()), ("adapter", &one, 1)]), "LoRA adapter"),
            ("short", layers(&[("model", &one, g.len() + 1)]), "its manifest says"),
            ("gone", layers(&[("model", &gone, 1)]), "did not end"),
            ("path", layers(&[("model", "sha256:../../../../etc/passwd", 1)]), "no sha256 digest"),
            ("text", b"not json".to_vec(), "not JSON"),
        ] {
            d.put(&format!("manifests/registry.ollama.ai/library/m/{tag}"), &m);
            assert!(d.why(&format!("ollama:m:{tag}")).contains(why), "{tag}: {}", d.why(&format!("ollama:m:{tag}")));
        }
        // (a name that is no name of Ollama's is not listed)
        d.put("manifests/registry.ollama.ai/library/m/bad name", &layers(&[]));
        d.put("manifests/registry.ollama.ai/library/m/other", &layers(&[("model", &d.blob(b"GGUF no more"), 12)]));
        let found = find_in(&Places { ollama: vec![d.0.clone()], ..Places::default() }, Path::new("/none"));
        assert_eq!(found.len(), 9);
        assert!(found.iter().all(|o| o.why.as_ref().is_some_and(|w| !w.is_empty() && !w.contains('\n'))), "{found:?}");
        let said = lines(&found);
        assert!(!said.iter().any(|l| l.contains(&d.0.display().to_string())), "{said:?}");
        assert!(said.iter().any(|l| l.contains("does not run")) && !said.iter().any(|l| l.contains("glyd run MODEL")), "{said:?}");
        assert!(lines(&[]).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_out_of_a_folder_is_not_followed() {
        let (d, out) = (Dir::new(), Dir::new());
        let g = gguf();
        let far = out.put("far.gguf", &g);
        let hex = "b".repeat(64);
        d.put("blobs/keep", b"");
        std::os::unix::fs::symlink(&far, d.0.join(format!("blobs/sha256-{hex}"))).unwrap();
        d.put("manifests/registry.ollama.ai/library/m/blob", &layers(&[("model", &format!("sha256:{hex}"), g.len())]));
        std::os::unix::fs::symlink(out.put("manifest", &layers(&[])), d.0.join("manifests/registry.ollama.ai/library/m/manifest")).unwrap();
        for tag in ["blob", "manifest"] {
            assert!(d.why(&format!("ollama:m:{tag}")).contains("does not follow"), "{tag}");
        }
        let lm = Dir::new();
        std::fs::create_dir_all(lm.0.join("pub/m")).unwrap();
        std::os::unix::fs::symlink(&far, lm.0.join("pub/m/m.gguf")).unwrap();
        std::os::unix::fs::symlink(&out.0, lm.0.join("pub/away")).unwrap();
        // (the store itself may be a link: the person's own)
        let store = out.0.join("store");
        std::os::unix::fs::symlink(&lm.0, &store).unwrap();
        let found = find_in(&Places { lm_studio: vec![store], ..Places::default() }, Path::new("/none"));
        assert_eq!(found.iter().map(|o| o.why.as_deref()).collect::<Vec<_>>(), [Some(OUT)], "{found:?}");
    }

    #[test]
    fn folders_of_files_are_listed_by_path() {
        let d = Dir::new();
        let g = gguf();
        for f in ["pub/m/a.gguf", "pub/m/mmproj-a.gguf", "pub/m/b-00001-of-00002.gguf", "pub/m/b-00002-of-00002.gguf", "pub/m/notes.txt", ".hidden/m/c.gguf"] {
            d.put(f, &g);
        }
        d.put("pub/mlx/config.json", br#"{"architectures":["NoSuchModel"],"model_type":"none"}"#);
        d.put("pub/mlx/model.safetensors", b"1234");
        let at = Places { lm_studio: vec![d.0.clone()], ..Places::default() };
        let found = find_in(&at, Path::new("/none"));
        let names: Vec<String> = found.iter().map(|o| Path::new(&o.model).strip_prefix(&d.0).unwrap().display().to_string().replace('\\', "/")).collect();
        assert_eq!(names, ["pub/m/a.gguf", "pub/m/b-00001-of-00002.gguf", "pub/mlx"]);
        assert_eq!((found[0].why.clone(), found[1].bytes, found[2].bytes), (None, 2 * g.len() as u64, 4));
        assert!(found[2].why.is_some());
        // (the Hub's cache is glyd's own: a folder set to it is not listed twice)
        assert!(find_in(&at, &d.0).is_empty());
        let j = json(&found);
        assert_eq!((j[0]["program"].as_str(), j[0]["reason"].is_null(), j[2]["reason"].is_string()), (Some("LM Studio"), true, true));
    }

    /// A model in the folders by its file's name, its folder's or both of LM Studio's; several of a name are listed, and a folder that the person names is looked in as
    /// the programs' are, each model listed once.
    #[test]
    fn a_model_is_found_by_its_name_in_the_folders() {
        let (lm, own) = (Dir::new(), Dir::new());
        let g = gguf();
        for f in ["pub/one-GGUF/one-Q4_K_M.gguf", "pub/two/b-00001-of-00002.gguf", "pub/two/b-00002-of-00002.gguf"] {
            lm.put(f, &g);
        }
        own.put("mine.gguf", &g);
        own.put("deep/er/same.gguf", &g);
        own.put("other/same.gguf", &g);
        own.put("release/config.json", b"{}");
        own.put("release/model.safetensors", b"1234");
        let at = Places { lm_studio: vec![lm.0.clone()], named: vec![own.0.clone(), own.0.join("deep"), own.0.join("gone")], ..Places::default() };
        let of = |w: &str| path_of(w, &at).map(|f| f.map(|(p, by)| (p, by)));
        let (one, two) = (lm.0.join("pub/one-GGUF/one-Q4_K_M.gguf").display().to_string(), lm.0.join("pub/two/b-00001-of-00002.gguf").display().to_string());
        for w in ["one-Q4_K_M.gguf", "one-q4_k_m", "one-GGUF", "pub/one-GGUF"] {
            assert_eq!(of(w).unwrap(), Some((one.clone(), "LM Studio")), "{w}");
        }
        assert_eq!(of("two").unwrap().unwrap().0, two);
        assert_eq!(of("b:wren").unwrap().unwrap().0, format!("{two}:wren"));
        assert_eq!(of("mine").unwrap(), Some((own.0.join("mine.gguf").display().to_string(), NAMED)));
        assert_eq!(of("release").unwrap().unwrap().0, own.0.join("release").display().to_string());
        assert_eq!((of("nothing").unwrap(), of("pub").unwrap()), (None, None));
        let several = of("same").unwrap_err();
        assert!(several.what.contains("2 models") && several.fix.contains("other"), "{} {}", several.what, several.fix);
        let listed = find_in(&at, Path::new("/none"));
        assert_eq!(listed.iter().filter(|o| o.program == NAMED && o.bytes > 0).count(), 4, "{listed:?}");
        assert!(listed.iter().any(|o| o.model.ends_with("gone") && o.why.as_deref().is_some_and(|w| w.contains("no such folder"))), "{listed:?}");
    }

    #[test]
    fn a_tag_of_ollamas_is_no_level_of_its_name() {
        for (word, name) in [
            ("ollama:small", "ollama:small"),
            ("ollama:small:latest", "ollama:small:latest"),
            ("ollama:small:8b:wren", "ollama:small:8b"),
            ("ollama:wren", "ollama:wren"),
            ("org/m-GGUF:Q4_K_M:kestrel", "org/m-GGUF:Q4_K_M"),
            ("./m.gguf:wren", "./m.gguf"),
        ] {
            assert_eq!(without_level(word), name);
        }
    }

    #[test]
    fn a_model_has_one_name_in_the_lists_that_a_request_can_carry() {
        let at = Places { lm_studio: vec!["/lm".into()], named: vec!["/mine".into()], ..Places::default() };
        let of = |model: &str, why: Option<&str>| Other { model: model.into(), program: "LM Studio", bytes: 7, why: why.map(Into::into) };
        let found = [
            of("ollama:small:latest", None),
            of("/lm/maker/A-GGUF/A-Q4_K_M.gguf", None),
            // (two of one name, each with its folders)
            of("/lm/maker/B-GGUF/model.gguf", None),
            of("/mine/C/model.gguf", None),
            of("/lm/maker/mlx-4bit", None),
            // (not read; a name by itself that could be the catalog's; and two that a request would not carry as they are)
            of("/lm/maker/D/D.gguf", Some("no")),
            of("/mine/granite4.2", None),
            of("/mine/E/my model.gguf", None),
            of("/mine/E/a@b.gguf", None),
        ];
        let all = listed(&found, &at);
        let names: Vec<(&str, &str)> = all.iter().map(|l| (l.repo.as_str(), l.kept_by.as_ref().unwrap().word.as_str())).collect();
        assert_eq!(
            names,
            [
                ("ollama:small:latest", "ollama:small:latest"),
                ("A-Q4_K_M.gguf", "/lm/maker/A-GGUF/A-Q4_K_M.gguf"),
                ("maker/B-GGUF/model.gguf", "/lm/maker/B-GGUF/model.gguf"),
                ("C/model.gguf", "/mine/C/model.gguf"),
                ("maker/mlx-4bit", "/lm/maker/mlx-4bit"),
            ]
        );
    }

    #[test]
    fn the_folders_are_the_programs_own() {
        let home = Path::new("/h");
        let none = places(&|_| None, home, "linux");
        assert_eq!(none.ollama, [PathBuf::from("/h/.ollama/models"), "/usr/share/ollama/.ollama/models".into()]);
        assert_eq!((none.lm_studio, none.llama_cpp), (vec!["/h/.lmstudio/models".into()], vec!["/h/.cache/llama.cpp".into()]));
        let set = |k: &str| match k {
            "OLLAMA_MODELS" => Some(" \"/data/ollama\" ".to_string()),
            "LLAMA_CACHE" => Some("/data/llama".to_string()),
            _ => None,
        };
        let some = places(&set, home, "macos");
        assert_eq!((&some.ollama[0], &some.llama_cpp), (&PathBuf::from("/data/ollama"), &vec!["/data/llama".into()]));
        assert_eq!(places(&|_| None, home, "macos").llama_cpp, [PathBuf::from("/h/Library/Caches/llama.cpp")]);
    }

    #[cfg(unix)]
    #[test]
    fn a_path_is_said_as_it_is_typed() {
        let home = Path::new("/home/me");
        assert_eq!(typed("/home/me/a/b-Q4_K_M.gguf", false, home), "~/a/b-Q4_K_M.gguf");
        assert_eq!(typed("/home/me/a b/it's.gguf", false, home), "'/home/me/a b/it'\\''s.gguf'");
        assert_eq!(typed("/x/$(a).gguf", false, home), "'/x/$(a).gguf'");
        assert_eq!(typed("C:\\a b\\c.gguf", true, home), "\"C:\\a b\\c.gguf\"");
        assert_eq!(typed("ollama:me/m:8b", false, home), "ollama:me/m:8b");
        assert_eq!(not_typed("\\\\?\\C:\\a b\\it's (1) & c.gguf", true), None);
        for name in ["$(a)", "a$b", "a`b", "%PATH%", "a\u{201d}b", "a!b", "a^b"] {
            let path = format!("C:\\m\\{name}.gguf");
            assert!(not_typed(&path, true).is_some(), "{path}");
            assert_eq!(not_typed(&path, false), None);
        }
    }
}
