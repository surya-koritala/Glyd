//! The models that other programs keep on this computer, read where they are: Ollama's store (a manifest for each name, the files by their digests), LM Studio's
//! folder and llama.cpp's cache. `glyd ls` lists them, each with what to type for it or the reason glyd does not run it; `ollama:NAME` is a model of Ollama's
//! by its name there, for every command that takes a GGUF file (src/gguf.rs). The Hugging Face cache, which vLLM and llama.cpp use too, is glyd's own
//! (src/hub.rs), and its models are listed as downloaded.
//!
//! Nothing here writes, moves or deletes a file. A manifest is another program's text: a name of it is held to Ollama's rule for names and a digest to 64
//! hexadecimal digits before either is part of a path, and a link that leads out of a program's folder is not followed.

use crate::levels;
use crate::ui::Refusal;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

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
}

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
    places(&|k| std::env::var(k).ok(), Path::new(&crate::os::home()), std::env::consts::OS)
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
fn refused(path: &Path) -> Option<String> {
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
    // (LM Studio's PUBLISHER/MODEL/FILE; llama.cpp's files, and models--ORG--NAME/snapshots/REVISION/FILE where $LLAMA_CACHE is a cache of the Hub's form)
    for (program, dirs, depth) in [("LM Studio", &at.lm_studio, 3), ("llama.cpp", &at.llama_cpp, 4)] {
        for given in dirs {
            let Some(root) = fresh(given) else { continue };
            let mut out = Vec::new();
            files(&root, given, depth, program, &mut out);
            found.extend(out.into_iter().map(|o| {
                let path = o.why.is_none().then(|| PathBuf::from(&o.model));
                (o, path)
            }));
        }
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
    use crate::args::Args;
    use crate::cmdtable;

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

    /// The commands of a page, as words: each line of a code block and each piece of inline code that begins with `glyd `, after any NAME=VALUE.
    fn commands(page: &str) -> Vec<Vec<String>> {
        let mut said: Vec<&str> = Vec::new();
        let mut block = false;
        for l in page.lines() {
            if l.starts_with("```") {
                block = !block;
            } else if block {
                said.push(l.split(" #").next().unwrap_or(l));
            } else {
                said.extend(l.split('`').skip(1).step_by(2));
            }
        }
        let words = |s: &str| {
            let (mut out, mut quoted) = (vec![String::new()], false);
            for c in s.chars() {
                match c {
                    '"' => quoted = !quoted,
                    ' ' if !quoted => out.push(String::new()),
                    _ => out.last_mut().unwrap().push(c),
                }
            }
            out.retain(|w| !w.is_empty());
            out
        };
        let mut all: Vec<Vec<String>> = said.into_iter().map(words).collect();
        for w in &mut all {
            let vars = w.iter().take_while(|x| x.split_once('=').is_some_and(|(k, _)| !k.is_empty() && !k.starts_with('-') && !k.contains(' '))).count();
            w.drain(..vars);
        }
        all.retain(|w| w.first().is_some_and(|x| x == "glyd") && w.len() > 1);
        all.into_iter().map(|w| w[1..].to_vec()).collect()
    }

    fn refusal(words: &[String]) -> Option<String> {
        let a = Args::from(words.iter().cloned());
        let name = a.pos.first()?;
        if cmdtable::cmd(name).is_none() {
            return Some(format!("{name} is no command"));
        }
        if let Some(u) = a.unknown() {
            return Some(u.refusal("glyd", name));
        }
        let flags: Vec<&str> = a.flags.iter().map(|(k, _)| k.as_str()).collect();
        let first = a.pos.get(1);
        let word = cmdtable::WORDS.iter().find(|(c, _)| c == name).filter(|_| first.is_some_and(|f| f.chars().all(|c| c.is_ascii_lowercase())));
        cmdtable::refuse_flag("glyd", name, &flags).or_else(|| word.filter(|(_, w)| !w.contains(&first.unwrap().as_str())).map(|_| format!("{name} {first:?}")))
    }

    /// Every `glyd` command on the pages for people who come from another program is one this glyd takes: a command, a flag of it, a word of it.
    #[test]
    fn the_commands_of_the_moving_pages_are_taken() {
        let guide = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/guide/src");
        let summary = std::fs::read_to_string(guide.join("SUMMARY.md")).unwrap();
        for (page, least) in [("from-ollama.md", 25), ("from-llama-cpp.md", 25), ("from-lm-studio.md", 18), ("from-vllm.md", 20)] {
            assert!(summary.contains(page), "{page} is not in the guide's list");
            let found = commands(&std::fs::read_to_string(guide.join(page)).unwrap());
            assert!(found.len() >= least, "{page}: {} commands read", found.len());
            for c in &found {
                assert_eq!(refusal(c), None, "{page}: glyd {}", c.join(" "));
            }
        }
        let bad = |s: &str| refusal(&commands(&format!("`{s}`"))[0]).is_some();
        assert!(bad("glyd serve MODEL --no-such-flag") && bad("A=b glyd run MODEL --users 4") && bad("glyd nothing") && bad("glyd service begin"));
    }
}
