//! The engine's GPU kernels as packages (#160), one for each toolkit and GPU generation (`cuda13-ada`, `cuda12-turing`, `rocm-rdna3`): which of them a GPU takes, where
//! they are, and the one that is not here fetched. docs/backends.md is the user's page of it.
//!
//! A package is data, the machine code of kernels/engine.cu, never a program: nothing in it runs on the computer itself. The full program carries every package
//! made with it (build.rs, `write_packages`); the core program (GLYD_ENGINE_CORE=1) carries each one's sha256 and none of the kernels, and gets the one its GPU
//! takes from the release, from a file, or from a folder beside it. A package is taken only where its bytes have the sha256 the program was built with, so the
//! program's own signature stands for its packages', with or without a network.
//!
//! `score` says what a package is worth on a GPU, and why nothing where it cannot run there. `discover` asks each package in a process of its own (`Ask`), so that
//! one that crashes or hangs a driver takes that process and no other: a quick look at all of them, then the best of each GPU loaded and run. What it found is
//! kept (`Record`) until the GPUs, the driver or the packages change.

use crate::ffi::{err, Error, Result};
use crate::plan::Vendor;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// A package made with this program: its name, whose GPUs it is for, the toolkit's major version (CUDA's), its machine code by the names the compiler gives each
/// (`sm_89`, `gfx11-generic`), the GPUs that code runs on as their compute capability's digits (89; AMD's gfx11.0: 110) or those of its PTX, the oldest driver that loads
/// it (as the driver reports its version), the sha256 and size of its kernels, and the kernels themselves where the program carries them.
#[derive(Debug)]
pub struct Made {
    pub name: &'static str,
    pub vendor: Vendor,
    pub toolkit: &'static str,
    pub codes: &'static [&'static str],
    pub archs: &'static [u32],
    pub ptx: u32,
    pub driver: i32,
    pub sha256: &'static str,
    pub size: u64,
    pub image: &'static [u8],
}

/// AMD's HIP runtime as a release has it beside the packages (`HIP`, None in a build that was given none: build.rs, GLYD_HIP_RUNTIME): its version, the sha256 and size of
/// its archive, the bytes it unpacks to, and each file in it with its sha256. src/amd.rs brings it where an AMD GPU waits for it, and opens it as it is known here.
#[derive(Debug)]
pub struct Hip {
    pub version: &'static str,
    pub sha256: &'static str,
    pub size: u64,
    pub unpacked: u64,
    pub files: &'static [(&'static str, &'static str)],
}

include!(concat!(env!("OUT_DIR"), "/packages.rs"));

/// The digest of the kernels' sources this program was built from, which a package's manifest names.
pub const SOURCES: &str = env!("GLYD_KERNEL_SOURCES");

const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The file of a package that holds its kernels, and the one that describes it.
const KERNELS: &str = "kernels.fatbin";
const MANIFEST: &str = "manifest.json";

/// Whether this program has kernels for a vendor's GPUs.
pub fn makes(v: Vendor) -> bool {
    MADE.iter().any(|m| m.vendor == v)
}

/// Whose GPUs the package called `name` is for.
pub fn vendor_of(name: &str) -> Option<Vendor> {
    MADE.iter().find(|m| m.name == name).map(|m| m.vendor)
}

/// Whether this program has kernels for AMD's GPUs of the compute capability `cc`.
pub fn runs_on_amd(cc: (i32, i32)) -> bool {
    MADE.iter().any(|m| m.vendor == Vendor::Amd && m.archs.contains(&((cc.0 * 10 + cc.1) as u32)))
}

// ---- what a package is worth on a GPU ----------------------------------------------------------------------------------------------------------------------

/// What a package is worth on a GPU: 0 where it cannot run there, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Score {
    pub points: u32,
    pub why: String,
}

/// The kind of GPU in its vendor's words: NVIDIA's compute capability, AMD's gfx number (which the runtime gives as that).
pub(crate) fn kind(v: Vendor, cc: (i32, i32)) -> String {
    match v {
        Vendor::Amd => format!("gfx{}.{}", cc.0, cc.1),
        _ => format!("compute capability {}.{}", cc.0, cc.1),
    }
}

/// `m` on a GPU of vendor `v` and compute capability `cc` under a driver that reports version `driver`: its own machine code 100, that of an earlier GPU of its generation
/// 50, PTX the driver compiles when it loads 10, and 5 more where the toolkit is as new as the driver. The highest is the one taken.
pub fn score(m: &Made, v: Vendor, cc: (i32, i32), driver: i32) -> Score {
    let none = |why: String| Score { points: 0, why };
    if m.vendor != v {
        let of = |v: Vendor| if v == Vendor::Amd { "AMD" } else { "NVIDIA" };
        return none(format!("it is for {}'s GPUs, and this one is {}'s", of(m.vendor), of(v)));
    }
    if driver < m.driver && v == Vendor::Amd {
        let runs = crate::vendor::of(v).runs;
        return none(format!("it needs {} or newer, and this computer has {}", runs(m.driver), runs(driver)));
    }
    if driver < m.driver {
        return none(format!(
            "it needs a driver of CUDA {}.{} (the {} series) or newer, and this one reports CUDA {}.{}",
            m.driver / 1000,
            m.driver % 1000 / 10,
            crate::machine::driver_series(m.driver),
            driver / 1000,
            driver % 1000 / 10
        ));
    }
    let gpu = (cc.0 * 10 + cc.1) as u32;
    // (Hopper's code is for the one compute capability: it uses what no later one has)
    let near = m.archs.iter().copied().filter(|&a| a / 10 == gpu / 10 && a < gpu && a != 90).max();
    let (points, why) = if m.archs.contains(&gpu) {
        let code = if v == Vendor::Amd { m.codes.join(", ") } else { format!("sm_{gpu}") };
        (100, format!("machine code for this GPU ({code})"))
    } else if let Some(a) = near.filter(|_| v == Vendor::Nvidia) {
        (50 + a % 10, format!("machine code of its generation (sm_{a})"))
    } else if m.ptx > 0 && gpu >= m.ptx {
        (10, format!("PTX of compute capability {}.{}, which the driver compiles when it is first loaded", m.ptx / 10, m.ptx % 10))
    } else {
        let has = if m.ptx > 0 { format!("PTX of compute capability {}.{}", m.ptx / 10, m.ptx % 10) } else { m.codes.join(" ") };
        return none(format!("it has {has}, and this GPU is of {}", kind(v, cc)));
    };
    let newest = m.toolkit.parse::<i32>().is_ok_and(|t| t == driver / 1000 || (t == 13 && driver >= 13000));
    Score { points: points + if newest { 5 } else { 0 }, why }
}

/// The packages of `made` a GPU can run, the best first (of the same worth, as they were made), after what the environment names: GLYD_BACKEND=NAME that one
/// alone, GLYD_ENGINE_CUDA=12 those of CUDA 12 where there is one.
pub fn ranked<'a>(made: &'a [Made], of: Vendor, cc: (i32, i32), driver: i32, env: &dyn Fn(&str) -> Option<String>) -> Result<Vec<(&'a Made, Score)>> {
    let mut v: Vec<(&Made, Score)> = made.iter().map(|m| (m, score(m, of, cc, driver))).filter(|(_, s)| s.points > 0).collect();
    v.sort_by_key(|(_, s)| std::cmp::Reverse(s.points));
    if let Some(name) = env("GLYD_BACKEND").map(|n| n.trim().to_string()).filter(|n| !n.is_empty()) {
        let Some(m) = made.iter().find(|m| m.name == name) else {
            let all: Vec<&str> = made.iter().map(|m| m.name).collect();
            return err(format!(
                "GLYD_BACKEND={name}: this Glyd has no such package of kernels; it has {}",
                if all.is_empty() { "none".into() } else { all.join(", ") }
            ));
        };
        v.retain(|(x, _)| x.name == name);
        if v.is_empty() {
            return err(format!("GLYD_BACKEND={name} does not run on this GPU: {}", score(m, of, cc, driver).why));
        }
    } else if env("GLYD_ENGINE_CUDA").is_some_and(|c| c.trim() == "12") && v.iter().any(|(m, _)| m.toolkit == "12") {
        v.retain(|(m, _)| m.toolkit == "12");
    }
    Ok(v)
}

// ---- where they are ----------------------------------------------------------------------------------------------------------------------------------------

/// Where a package's kernels are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    Program,
    File(PathBuf),
    Absent,
}

/// The folder a package is fetched to: `$GLYD_BACKENDS`, else `backends` in Glyd's cache.
pub fn folder() -> PathBuf {
    std::env::var_os("GLYD_BACKENDS").filter(|v| !v.is_empty()).map_or_else(|| crate::store::cache_root().join("backends"), PathBuf::from)
}

/// The folders a package is looked for in: `backends` beside the program (an install made for computers with no network, a container), then `folder`. A stage of
/// a cluster runs as a sealed copy of the program, which lies beside nothing: GLYD_BESIDE names the folder the copy was made from.
pub(crate) fn folders() -> Vec<PathBuf> {
    let beside = program_folder(std::env::var_os("GLYD_BESIDE"), std::env::current_exe().ok()).map(|d| d.join("backends"));
    beside.into_iter().filter(|d| d.is_dir()).chain([folder()]).collect()
}

/// The folder of this program: the one `from` names (absolute), else `exe`'s own.
fn program_folder(from: Option<std::ffi::OsString>, exe: Option<PathBuf>) -> Option<PathBuf> {
    let own = || exe.and_then(|e| std::fs::canonicalize(e).ok()).and_then(|e| e.parent().map(Path::to_path_buf));
    from.map(PathBuf::from).filter(|d| d.is_absolute()).or_else(own)
}

/// This program, to be started again. A sealed copy (a cluster's stage) is a file of the memory with no name in any folder, which `current_exe` gives a path that
/// is not there: Linux starts it again by the running process's own link.
fn this_program() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let link = PathBuf::from(format!("/proc/{}/exe", std::process::id()));
    Some(if cfg!(target_os = "linux") && !exe.exists() && link.exists() { link } else { exe })
}

/// A package's file: its name and the first of its sha256, so that two releases' packages lie beside each other, and one that did not change is not fetched again.
pub fn file_name(m: &Made) -> String {
    format!("{}-{}.fatbin", m.name, &m.sha256[..16.min(m.sha256.len())])
}

fn place_in(m: &Made, dirs: &[PathBuf]) -> Place {
    if !m.image.is_empty() {
        return Place::Program;
    }
    let name = file_name(m);
    dirs.iter().map(|d| d.join(&name)).find(|f| f.metadata().is_ok_and(|x| x.len() == m.size)).map_or(Place::Absent, Place::File)
}

pub fn place(m: &Made) -> Place {
    place_in(m, &folders())
}

pub fn sha256_of(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// A package's kernels, which live for the process: the program's own, or its file's once their sha256 is the one this program was built with.
fn image(m: &'static Made, at: &Place) -> Result<&'static [u8]> {
    static READ: OnceLock<Mutex<HashMap<&'static str, &'static [u8]>>> = OnceLock::new();
    let file = match at {
        Place::Program => return Ok(m.image),
        Place::Absent => return err(format!("the kernels {} are not on this computer", m.name)),
        Place::File(f) => f,
    };
    let mut read = READ.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(b) = read.get(m.name) {
        return Ok(b);
    }
    let bytes = std::fs::read(file).map_err(|e| Error(format!("{}: {e}", file.display())))?;
    if sha256_of(&bytes) != m.sha256 {
        return err(format!(
            "{} is not the package this Glyd was built with (its sha256 differs): glyd backend remove {}, then glyd backend fetch",
            crate::os::tilde(file),
            m.name
        ));
    }
    let b: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    read.insert(m.name, b);
    Ok(b)
}

// ---- a package as a file of the release ----------------------------------------------------------------------------------------------------------------------

/// The platform a package was built on, as the release names it. (The machine code is the GPU's; a package is taken by its sha256, which is of one build.)
pub fn platform() -> String {
    let os = if cfg!(target_os = "macos") { "macos" } else { std::env::consts::OS };
    format!("{os}-{}", if cfg!(target_os = "macos") { "arm64" } else { std::env::consts::ARCH })
}

/// This version as the release's files and its tag spell it: 0.42.0rc1 for Cargo's 0.42.0-rc.1.
fn label() -> String {
    VERSION.replace("-rc.", "rc").replace("-alpha.", "a").replace("-beta.", "b")
}

/// A package's file in the release.
pub fn asset(m: &Made) -> String {
    format!("glyd-backend-v{}-{}-{}.tar.gz", label(), platform(), m.name)
}

/// The file of AMD's runtime in the release (src/amd.rs).
pub(crate) fn hip_asset() -> String {
    format!("glyd-hip-runtime-v{}-{}.tar.gz", label(), platform())
}

/// What a package says of itself.
pub fn manifest(m: &Made) -> Value {
    json!({
        "format": 1,
        "name": m.name,
        "version": VERSION,
        "platform": platform(),
        "vendor": if m.vendor == Vendor::Amd { "amd" } else { "nvidia" },
        "toolkit": m.toolkit,
        "machine_code": m.codes,
        "ptx": (m.ptx > 0).then(|| format!("compute_{}", m.ptx)),
        "driver_min": m.driver,
        "sources": SOURCES,
        "file": KERNELS,
        "size": m.size,
        "sha256": m.sha256,
    })
}

/// A tar of `files`, the same bytes for the same files (no time, no owner).
pub(crate) fn tar(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, bytes) in files {
        let mut h = [0u8; 512];
        let mut put = |at: usize, s: &str| h[at..at + s.len()].copy_from_slice(s.as_bytes());
        put(0, name);
        put(100, "0000644\0");
        put(108, "0000000\0");
        put(116, "0000000\0");
        put(124, &format!("{:011o}\0", bytes.len()));
        put(136, "00000000000\0");
        put(148, "        ");
        put(156, "0");
        put(257, "ustar\0");
        put(263, "00");
        let sum: u32 = h.iter().map(|b| *b as u32).sum();
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        out.extend_from_slice(&h);
        out.extend_from_slice(bytes);
        out.resize(out.len().next_multiple_of(512), 0);
    }
    out.resize(out.len() + 1024, 0);
    out
}

/// The plain files of a tar, by the last part of their names. A file that says it goes on past the end is refused.
pub(crate) fn untar(tar: &[u8]) -> std::result::Result<Vec<(String, &[u8])>, String> {
    let text = |b: &[u8]| String::from_utf8_lossy(b.split(|c| *c == 0).next().unwrap_or_default()).trim().to_string();
    let (mut at, mut v) = (0usize, Vec::new());
    while let Some(h) = tar.get(at..at + 512) {
        if h.iter().all(|b| *b == 0) {
            break;
        }
        let size = usize::from_str_radix(&text(&h[124..136]), 8).map_err(|_| "it is no tar file".to_string())?;
        let from = at + 512;
        let end = from.checked_add(size).filter(|e| *e <= tar.len()).ok_or("it is cut off")?;
        if matches!(h[156], b'0' | 0) {
            v.push((text(&h[..100]).rsplit('/').next().unwrap_or_default().to_string(), &tar[from..end]));
        }
        at = end.next_multiple_of(512);
    }
    Ok(v)
}

/// A package as the release's file: the manifest, the kernels, the licence, and NOTICE with the credits of the kernels that are written after others', which
/// their licences ask to go along.
fn packed(m: &Made, kernels: &[u8]) -> Vec<u8> {
    let about = format!("{}\n", serde_json::to_string_pretty(&manifest(m)).unwrap_or_default());
    let t = tar(&[(MANIFEST, about.as_bytes()), (KERNELS, kernels), ("LICENSE", include_bytes!("../LICENSE")), ("NOTICE", include_bytes!("../../NOTICE"))]);
    let mut z = flate2::GzBuilder::new().mtime(0).write(Vec::new(), flate2::Compression::best());
    z.write_all(&t).and_then(|_| z.finish()).unwrap_or_default()
}

/// The kernels of a release's package file and what they are, held to `made`: a package of this program's by its sha256, whatever the file is called.
fn opened<'a>(file: &[u8], made: &'a [Made]) -> std::result::Result<(&'a Made, Vec<u8>, Value), String> {
    let most = made.iter().map(|m| m.size).max().unwrap_or(0) + (1 << 20);
    let mut t = Vec::new();
    flate2::read::GzDecoder::new(file).take(most).read_to_end(&mut t).map_err(|e| format!("it is no package of kernels ({e})"))?;
    let files = untar(&t)?;
    let find = |n: &str| files.iter().find(|(name, _)| name == n).map(|(_, b)| *b);
    let about: Value = find(MANIFEST).and_then(|b| serde_json::from_slice(b).ok()).ok_or(format!("it holds no {MANIFEST}"))?;
    let kernels = find(KERNELS).ok_or(format!("it holds no {KERNELS}"))?;
    let sha = sha256_of(kernels);
    match made.iter().find(|m| m.sha256 == sha) {
        Some(m) => Ok((m, kernels.to_vec(), about)),
        None => Err(format!(
            "it is not one of the packages made with this Glyd ({VERSION} for {}): it says it is {} of Glyd {} for {}, and its kernels' sha256 is {sha}",
            platform(),
            about["name"].as_str().unwrap_or("nothing"),
            about["version"].as_str().unwrap_or("no version"),
            about["platform"].as_str().unwrap_or("no platform"),
        )),
    }
}

/// A package put in `dir`, complete or not at all: the kernels under their own name and the manifest beside them.
fn put(dir: &Path, m: &Made, kernels: &[u8], about: &Value) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let to = dir.join(file_name(m));
    let tmp = dir.join(format!(".{}.{}", file_name(m), std::process::id()));
    std::fs::write(&tmp, kernels)?;
    std::fs::write(to.with_extension("json"), format!("{}\n", serde_json::to_string_pretty(about).unwrap_or_default()))?;
    std::fs::rename(&tmp, &to)?;
    Ok(to)
}

/// The files of a folder that are packages of kernels by their names.
fn packages_of(folder: &Path) -> std::io::Result<Vec<PathBuf>> {
    let named = |p: &PathBuf| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("glyd-backend-") && n.to_string_lossy().ends_with(".tar.gz"));
    let mut v: Vec<PathBuf> = std::fs::read_dir(folder)?.filter_map(|e| Some(e.ok()?.path())).filter(named).collect();
    v.sort();
    Ok(v)
}

/// A package's file, or every package's file of a folder, installed in `dir`: for a computer with no network.
pub fn install(from: &Path, made: &'static [Made], dir: &Path) -> std::result::Result<Vec<&'static Made>, String> {
    let said = |e: std::io::Error| format!("{}: {e}", from.display());
    let files: Vec<PathBuf> = if from.is_dir() {
        let v = packages_of(from).map_err(said)?;
        if v.is_empty() {
            return Err(format!("{} holds no package of kernels (glyd-backend-*.tar.gz)", from.display()));
        }
        v
    } else {
        vec![from.to_path_buf()]
    };
    let mut done = Vec::new();
    for f in &files {
        let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let (m, kernels, about) = opened(&bytes, made).map_err(|e| format!("{}: {e}", f.display()))?;
        put(dir, m, &kernels, &about).map_err(|e| format!("{}: {e}", dir.display()))?;
        done.push(m);
    }
    Ok(done)
}

/// Where the release's files are: GLYD_RELEASE_URL (a mirror, or a folder: `net::folder`), else the release of this version.
fn release_url() -> String {
    std::env::var("GLYD_RELEASE_URL")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| format!("https://github.com/surya-koritala/Glyd/releases/download/v{}", label()))
}

/// Where a file of the release is read from: GLYD_RELEASE_URL's folder, or over the network. `shown` is what is said of it: a mirror's address may hold a user and a
/// password.
pub(crate) struct Source {
    url: String,
    pub shown: String,
    local: Option<PathBuf>,
}

impl Source {
    /// The release's file `asset`; refused where nothing is downloaded (offline) and it is in no folder.
    pub fn of(asset: &str) -> std::result::Result<Source, String> {
        let base = release_url();
        let url = format!("{}/{asset}", base.trim_end_matches('/'));
        // (GLYD_RELEASE_URL may name a folder, as file:///DIR or, for install.ps1, as the folder itself)
        let local = crate::net::folder(&base).or_else(|| Path::new(&base).is_dir().then(|| PathBuf::from(&base))).map(|d| d.join(asset));
        if let (None, Some(by)) = (&local, crate::net::offline()) {
            return Err(format!("nothing is downloaded offline ({by})"));
        }
        Ok(Source { shown: crate::net::shown(&url), url, local })
    }

    /// Its bytes, `most` of them at most.
    pub fn read(&self, most: u64) -> std::result::Result<Vec<u8>, String> {
        if let Some(f) = &self.local {
            return std::fs::read(f).map_err(|e| e.to_string());
        }
        let ask = || -> std::result::Result<Vec<u8>, String> {
            let mut r = crate::net::get(&self.url).map_err(|e| e.to_string())?.call().map_err(|e| e.to_string())?;
            let mut v = Vec::new();
            r.body_mut().as_reader().take(most).read_to_end(&mut v).map_err(|e| e.to_string())?;
            Ok(v)
        };
        ask().map_err(|e| e.replace(&self.url, &self.shown))
    }
}

/// `dir` made, and held against a second process that fetches into it, until what this gives is dropped.
pub(crate) fn one_at_a_time(dir: &Path) -> std::result::Result<std::fs::File, String> {
    let said = |e: std::io::Error| format!("{}: {e}", dir.display());
    std::fs::create_dir_all(dir).map_err(said)?;
    let lock = std::fs::File::create(dir.join(".lock")).map_err(said)?;
    let _ = lock.lock();
    Ok(lock)
}

/// `m` fetched from the release and put in `folder`; a second process that wants it waits for the first's.
pub fn fetch(m: &'static Made, say: &dyn Fn(&str)) -> Result<PathBuf> {
    let dir = folder();
    let there = |dir: &PathBuf| match place_in(m, std::slice::from_ref(dir)) {
        Place::File(f) => Some(f),
        _ => None,
    };
    let bad = |e: String| Error(format!("the kernels of this GPU ({}) could not be fetched: {e}", m.name));
    if let Some(f) = there(&dir) {
        return Ok(f);
    }
    let by_file = "On a computer with a connection download it from the release, copy it here, and run glyd backend install FILE";
    let from = Source::of(&asset(m)).map_err(|e| bad(format!("{e}. {by_file} ({})", asset(m))))?;
    let _held = one_at_a_time(&dir).map_err(bad)?;
    if let Some(f) = there(&dir) {
        return Ok(f);
    }
    let shown = &from.shown;
    say(&format!("Fetching this GPU's kernels: {} ({shown})", m.name));
    let bytes =
        from.read(m.size + (1 << 20)).map_err(|e| bad(if from.local.is_some() { format!("{shown}: {e}") } else { format!("{shown}: {e}. {by_file}") }))?;
    let (got, kernels, about) = opened(&bytes, MADE).map_err(|e| bad(format!("{shown}: {e}")))?;
    if got.name != m.name {
        return Err(bad(format!("{shown} holds {}", got.name)));
    }
    let to = put(&dir, m, &kernels, &about).map_err(|e| bad(format!("{}: {e}", dir.display())))?;
    say(&format!("{} is in {} ({:.1} MB)", m.name, crate::os::tilde(&to), kernels.len() as f64 / 1e6));
    Ok(to)
}

// ---- each package asked in a process of its own --------------------------------------------------------------------------------------------------------------

/// How a package is asked: `Quick`, which GPUs it would run on by what the driver says of them, and `Full`, loaded on each of those and a kernel of it run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Quick,
    Full,
}

impl Pass {
    pub fn word(self) -> &'static str {
        match self {
            Pass::Quick => "quick",
            Pass::Full => "full",
        }
    }
}

/// A GPU as a package's process saw it: what tells it from another (its PCI address, or its place), its name, and what the package is worth on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Said {
    pub gpu: String,
    pub name: String,
    pub points: u32,
    pub why: String,
}

/// What became of asking a package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Said(Vec<Said>),
    /// Its process ended by itself without an answer.
    Crashed(String),
    /// Its process gave none in the seconds it had, and was ended.
    Hung(u64),
    /// It answered that it cannot be used.
    Refused(String),
}

impl Answer {
    /// What is wrong with it, in words.
    pub fn trouble(&self) -> Option<String> {
        match self {
            Answer::Said(_) => None,
            Answer::Crashed(how) => Some(format!("its process crashed ({how})")),
            Answer::Hung(s) => Some(format!("its process gave no answer in {s} s")),
            Answer::Refused(why) => Some(why.clone()),
        }
    }
}

/// How a package is asked (`Children`: in a process of its own).
pub trait Ask {
    fn ask(&self, name: &str, pass: Pass) -> Answer;
}

/// Each package asked by `program words... NAME PASS`, which prints one JSON line and has `limit` to do it (twice that, and 30 s more, to load and run).
pub struct Children {
    pub program: PathBuf,
    pub words: Vec<String>,
    pub limit: Duration,
}

impl Children {
    /// This program's own `backendprobe`; None in a program that is not Glyd (one that uses the engine as a library), which has no such command.
    pub fn own() -> Option<Children> {
        if !HOSTED.load(std::sync::atomic::Ordering::Relaxed) || std::env::var_os("GLYD_BACKEND_PROBE").is_some() {
            return None;
        }
        let secs = std::env::var("GLYD_PROBE_TIMEOUT").ok().and_then(|v| v.trim().parse().ok()).filter(|s| *s > 0).unwrap_or(30);
        Some(Children { program: this_program()?, words: vec!["backendprobe".into()], limit: Duration::from_secs(secs) })
    }
}

/// Whether this program answers `backendprobe` (src/entry.rs sets it).
pub static HOSTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Ask for Children {
    fn ask(&self, name: &str, pass: Pass) -> Answer {
        let limit = if pass == Pass::Full { self.limit * 2 + Duration::from_secs(30) } else { self.limit };
        let mut c = crate::ops::beside(&self.program);
        c.args(&self.words).args([name, pass.word()]).env("GLYD_BACKEND_PROBE", "1");
        c.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null());
        let mut child = match c.spawn() {
            Ok(c) => c,
            Err(e) => return Answer::Refused(format!("{}: {e}", self.program.display())),
        };
        // (its answer is a line, which the pipe holds whole: it is read once the process has ended)
        let t0 = Instant::now();
        let status = loop {
            match child.try_wait() {
                Ok(Some(s)) => break s,
                Ok(None) if t0.elapsed() < limit => std::thread::sleep(Duration::from_millis(10)),
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Answer::Hung(limit.as_secs());
                }
            }
        };
        let mut text = String::new();
        if let Some(mut out) = child.stdout.take() {
            let _ = out.read_to_string(&mut text);
        }
        match text.lines().rev().find_map(|l| serde_json::from_str::<Value>(l).ok()) {
            Some(v) if v["error"].is_string() => Answer::Refused(v["error"].as_str().unwrap_or_default().to_string()),
            Some(v) if status.success() => Answer::Said(
                v["gpus"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|g| Said {
                        gpu: g["gpu"].as_str().unwrap_or_default().into(),
                        name: g["name"].as_str().unwrap_or_default().into(),
                        points: g["points"].as_u64().unwrap_or(0) as u32,
                        why: g["why"].as_str().unwrap_or_default().into(),
                    })
                    .collect(),
            ),
            _ => Answer::Crashed(status.to_string()),
        }
    }
}

/// A package's answer as its process prints it.
pub fn answer_line(name: &str, pass: Pass, said: &std::result::Result<Vec<Said>, String>) -> String {
    match said {
        Err(e) => json!({"backend": name, "pass": pass.word(), "error": e}).to_string(),
        Ok(gpus) => {
            let gpus: Vec<Value> = gpus.iter().map(|g| json!({"gpu": g.gpu, "name": g.name, "points": g.points, "why": g.why})).collect();
            json!({"backend": name, "pass": pass.word(), "gpus": gpus}).to_string()
        }
    }
}

/// What `discover` found of one package.
#[derive(Clone, Debug)]
pub struct Row {
    pub name: String,
    pub here: bool,
    pub quick: Option<Answer>,
    pub full: Option<Answer>,
}

/// What `discover` found: each package's answers, and the package of each GPU (its address, its name, the package and what it is worth there).
#[derive(Clone, Debug, Default)]
pub struct Discovery {
    pub rows: Vec<Row>,
    pub chosen: Vec<(String, String, String, u32)>,
}

/// Every package of `packages` (its name, and whether its kernels are here) asked, in two passes: the quick one of all that are here, one after another, so that
/// a GPU is never woken by two at once; then the full one of the best of each GPU, and of the next best where that one fails. A GPU that several packages report
/// is one GPU, the best of them that ran its package's.
pub fn discover(packages: &[(&str, bool)], ask: &dyn Ask) -> Discovery {
    let mut rows: Vec<Row> =
        packages.iter().map(|(name, here)| Row { name: name.to_string(), here: *here, quick: here.then(|| ask.ask(name, Pass::Quick)), full: None }).collect();
    let mut gpus: Vec<(String, String)> = Vec::new();
    for r in &rows {
        if let Some(Answer::Said(v)) = &r.quick {
            for g in v {
                if !gpus.iter().any(|(id, _)| *id == g.gpu) {
                    gpus.push((g.gpu.clone(), g.name.clone()));
                }
            }
        }
    }
    let of = |a: &Option<Answer>, gpu: &str| match a {
        Some(Answer::Said(v)) => v.iter().find(|g| g.gpu == gpu).map_or(0, |g| g.points),
        _ => 0,
    };
    let mut chosen = Vec::new();
    for (gpu, name) in gpus {
        let mut best: Vec<(usize, u32)> = rows.iter().enumerate().map(|(i, r)| (i, of(&r.quick, &gpu))).filter(|(_, p)| *p > 0).collect();
        best.sort_by_key(|(_, p)| std::cmp::Reverse(*p));
        for (i, _) in best {
            if rows[i].full.is_none() {
                rows[i].full = Some(ask.ask(&rows[i].name, Pass::Full));
            }
            let points = of(&rows[i].full, &gpu);
            if points > 0 {
                chosen.push((gpu.clone(), name.clone(), rows[i].name.clone(), points));
                break;
            }
        }
    }
    Discovery { rows, chosen }
}

// ---- what is kept of it ------------------------------------------------------------------------------------------------------------------------------------

/// What was found of the packages here, kept until the GPUs, the driver or the packages change (`of`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Record {
    /// The machine it was found on: the driver, each GPU's address and compute capability, and each package that was here.
    pub of: String,
    /// Each GPU's package, by its address.
    pub chosen: Vec<(String, String)>,
    /// The packages that failed, and how.
    pub failed: Vec<(String, String)>,
}

impl Record {
    fn from(of: String, d: &Discovery) -> Record {
        let failed = d
            .rows
            .iter()
            .filter_map(|r| Some((r.name.clone(), r.full.as_ref().and_then(Answer::trouble).or_else(|| r.quick.as_ref().and_then(Answer::trouble))?)))
            .collect();
        Record { of, chosen: d.chosen.iter().map(|(gpu, _, package, _)| (gpu.clone(), package.clone())).collect(), failed }
    }

    fn json(&self) -> Value {
        let map = |v: &[(String, String)]| v.iter().map(|(a, b)| (a.clone(), Value::from(b.clone()))).collect::<serde_json::Map<_, _>>();
        json!({"of": self.of, "chosen": map(&self.chosen), "failed": map(&self.failed)})
    }

    fn read(v: &Value) -> Option<Record> {
        let map = |v: &Value| v.as_object().into_iter().flatten().filter_map(|(k, x)| Some((k.clone(), x.as_str()?.to_string()))).collect();
        Some(Record { of: v["of"].as_str()?.to_string(), chosen: map(&v["chosen"]), failed: map(&v["failed"]) })
    }
}

/// The state kept of the packages and the models: `backends.json` in Glyd's cache.
fn state_file() -> PathBuf {
    crate::store::cache_root().join("backends.json")
}

fn state_of(file: &Path) -> Value {
    std::fs::read(file).ok().and_then(|b| serde_json::from_slice(&b).ok()).filter(Value::is_object).unwrap_or_else(|| json!({}))
}

/// `change` made to the state in `file`, whole or not at all, one process at a time. A state that cannot be kept is found again the next time.
fn keep(file: &Path, change: impl FnOnce(&mut Value)) {
    let Some(dir) = file.parent() else { return };
    let _ = std::fs::create_dir_all(dir);
    let lock = std::fs::File::create(file.with_extension("lock"));
    if let Ok(l) = &lock {
        let _ = l.lock();
    }
    let mut v = state_of(file);
    change(&mut v);
    let tmp = file.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&tmp, format!("{}\n", serde_json::to_string_pretty(&v).unwrap_or_default())).is_ok() {
        let _ = std::fs::rename(&tmp, file);
    }
}

// ---- the kernels of a GPU -----------------------------------------------------------------------------------------------------------------------------------

/// A GPU a package is chosen for.
#[derive(Clone, Debug)]
pub struct On {
    pub gpu: String,
    pub vendor: Vendor,
    pub name: String,
    pub cc: (i32, i32),
    pub driver: i32,
}

/// The kernels for a GPU, in the order they are tried: the package it takes and, where the driver does not load that one, the next. A core program fetches the
/// one it has not (never offline); a package from a file is first run in a process of its own, once.
pub fn kernels(on: &On) -> Result<Vec<(&'static Made, &'static [u8])>> {
    if MADE.is_empty() {
        return Ok(Vec::new());
    }
    let ranked = ranked(MADE, on.vendor, on.cc, on.driver, &|k| std::env::var(k).ok())?;
    let Some((best, _)) = ranked.first() else {
        let why = MADE.iter().map(|m| format!("{}: {}", m.name, score(m, on.vendor, on.cc, on.driver).why)).collect::<Vec<_>>().join("; ");
        return err(format!("none of this Glyd's kernels run on {} ({}): {why}", on.name, kind(on.vendor, on.cc)));
    };
    if place(best) == Place::Absent {
        // (one of less worth that is here does where the best cannot be fetched)
        if let Err(e) = fetch(best, &|line| eprintln!("glyd: {line}")) {
            let Some((next, _)) = ranked.iter().find(|(m, _)| place(m) != Place::Absent) else { return Err(e) };
            eprintln!("glyd: {}: the ones that are here, {}, are used", e.msg, next.name);
        }
    }
    let here: Vec<(&'static Made, Place)> = ranked.iter().map(|(m, _)| (*m, place(m))).filter(|(_, p)| *p != Place::Absent).collect();
    let mut order: Vec<&(&'static Made, Place)> = here.iter().collect();
    if here.iter().any(|(_, p)| matches!(p, Place::File(_))) {
        if let Some(ask) = Children::own() {
            let r = proven(on, &here, &ask);
            if let Some((_, name)) = r.chosen.iter().find(|(g, _)| *g == on.gpu) {
                order.sort_by_key(|(m, _)| m.name != name.as_str());
            }
            order.retain(|(m, _)| !r.failed.iter().any(|(n, _)| n == m.name));
            if order.is_empty() {
                let why = r.failed.iter().map(|(n, w)| format!("{n}: {w}")).collect::<Vec<_>>().join("; ");
                return err(format!("no kernels run on {}: {why}. glyd backend list looks at them again", on.name));
            }
        }
    }
    order.into_iter().map(|(m, p)| Ok((*m, image(m, p)?))).collect()
}

/// What the packages here are on this machine: as it was found before, or found now and kept.
fn proven(on: &On, here: &[(&'static Made, Place)], ask: &dyn Ask) -> Record {
    let packages: Vec<String> = here.iter().map(|(m, _)| file_name(m)).collect();
    let of = format!("driver {}; {} {} {}.{}; {}", on.driver, on.gpu, on.name, on.cc.0, on.cc.1, packages.join(" "));
    let file = state_file();
    if let Some(r) = Record::read(&state_of(&file)["found"][&on.gpu]).filter(|r| r.of == of) {
        return r;
    }
    let names: Vec<(&str, bool)> = here.iter().map(|(m, _)| (m.name, true)).collect();
    let d = discover(&names, ask);
    for r in &d.rows {
        if let Some(why) = r.full.as_ref().and_then(Answer::trouble).or_else(|| r.quick.as_ref().and_then(Answer::trouble)) {
            eprintln!("glyd: the kernels {} are not used: {why}", r.name);
        }
    }
    let r = Record::from(of, &d);
    keep(&file, |v| v["found"][&on.gpu] = r.json());
    r
}

// ---- what each model last ran with -------------------------------------------------------------------------------------------------------------------------

/// What a model last loaded with: the program's version and where it is, and the package of kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Worked {
    pub version: String,
    pub backend: String,
}

/// `model` loaded with this program and the kernels `backend`: kept, so that a later one it does not load with can give way to it.
pub fn worked(model: &str, backend: &str) {
    worked_in(&state_file(), model, &Worked { version: VERSION.into(), backend: backend.into() });
}

fn worked_in(file: &Path, model: &str, w: &Worked) {
    let v = json!({"version": w.version, "backend": w.backend});
    let s = state_of(file);
    if s["models"][model] == v && s["gave_way"][model].is_null() {
        return;
    }
    keep(file, |s| {
        // (the last of each version: what the one before an update ran with is what that program is started with again)
        if s["models"][model]["version"] != v["version"] && !s["models"][model].is_null() {
            s["before"][model] = s["models"][model].clone();
        }
        s["models"][model] = v;
        if let Some(g) = s["gave_way"].as_object_mut() {
            g.remove(model);
        }
    });
}

/// How a model that does not load is started again: this program with another package, or the program the last update replaced, with the one it ran there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Again {
    Backend(String),
    Program { exe: PathBuf, version: String, backend: String },
}

/// What `model` last ran with that is not what failed now (this version with `failed`'s package): the same version with its other package, or the version
/// before, whose program (`previous`: where it is and its version) is kept beside the install.
fn before(file: &Path, model: &str, failed: Option<&str>, previous: Option<(PathBuf, String)>) -> Option<Again> {
    let s = state_of(file);
    let read = |v: &Value| Some(Worked { version: v["version"].as_str()?.into(), backend: v["backend"].as_str()?.into() });
    let last = read(&s["models"][model]);
    if let Some(w) = last.iter().find(|w| w.version == VERSION && failed.is_some_and(|f| f != w.backend)) {
        return Some(Again::Backend(w.backend.clone()));
    }
    let (exe, version) = previous?;
    let of = [last, read(&s["before"][model])].into_iter().flatten().find(|w| w.version == version)?;
    Some(Again::Program { exe, version, backend: of.backend })
}

/// How a model that did not load is started again (`before`), from the state kept in Glyd's cache.
pub fn again(model: &str, failed: Option<&str>) -> Option<Again> {
    before(&state_file(), model, failed, previous_program())
}

/// `model` gave way to `to` for this version, and why: until the next version (or `glyd backend retry`) it is started so at once.
pub fn gave_way(model: &str, to: &Again, why: &str) {
    let (backend, version) = match to {
        Again::Backend(b) => (b, VERSION),
        Again::Program { version, backend, .. } => (backend, version.as_str()),
    };
    keep(&state_file(), |s| s["gave_way"][model] = json!({"with": VERSION, "to": version, "backend": backend, "why": why}));
}

/// Where `model` gave way with this version before: how it is started.
pub fn stands_back(model: &str) -> Option<Again> {
    let g = state_of(&state_file())["gave_way"][model].clone();
    if g["with"].as_str()? != VERSION {
        return None;
    }
    let (to, backend) = (g["to"].as_str()?, g["backend"].as_str()?.to_string());
    if to == VERSION {
        return Some(Again::Backend(backend));
    }
    previous_program().filter(|(_, v)| v == to).map(|(exe, version)| Again::Program { exe, version, backend })
}

/// The package this program takes on the first GPU here (what a model's server that has just failed ran), by what the driver says alone; None with no GPU.
pub fn now_chosen() -> Option<String> {
    let on = crate::dev::Dev::seen(0).ok()?;
    let ranked = ranked(MADE, on.vendor, on.cc, on.driver, &|k| std::env::var(k).ok()).ok()?;
    let r = Record::read(&state_of(&state_file())["found"][&on.gpu]);
    let by_record = r.and_then(|r| r.chosen.into_iter().find(|(g, _)| *g == on.gpu)).map(|(_, n)| n).filter(|n| ranked.iter().any(|(m, _)| m.name == n));
    by_record.or_else(|| ranked.first().map(|(m, _)| m.name.to_string()))
}

/// The package `GLYD_BACKEND` names, held to a GPU before a model is planned or downloaded for it: refused in words where this program has no such package or
/// the GPU does not run it.
pub fn named_runs(ordinal: i32) -> Result<()> {
    let named = std::env::var("GLYD_BACKEND").is_ok_and(|n| !n.trim().is_empty());
    if !named {
        return Ok(());
    }
    let on = crate::dev::Dev::seen(ordinal)?;
    ranked(MADE, on.vendor, on.cc, on.driver, &|k| std::env::var(k).ok()).map(|_| ())
}

/// Before the service starts a model's server, which downloads nothing: the kernels of the GPUs here fetched where a core program has not got them, and AMD's runtime
/// where a GPU waits for it.
pub fn ready() -> Result<()> {
    crate::amd::bring(&|line| eprintln!("glyd service: {line}"))?;
    if !CORE {
        return Ok(());
    }
    for i in 0..crate::dev::Dev::count().unwrap_or(0) {
        let on = crate::dev::Dev::seen(i)?;
        let ranked = ranked(MADE, on.vendor, on.cc, on.driver, &|k| std::env::var(k).ok())?;
        if ranked.iter().all(|(m, _)| place(m) == Place::Absent) {
            if let Some((m, _)) = ranked.first() {
                fetch(m, &|line| eprintln!("glyd service: {line}"))?;
            }
        }
    }
    Ok(())
}

/// Every model that gave way: its name, to what version and package, and why.
pub fn all_that_gave_way() -> Vec<(String, String, String, String)> {
    let s = state_of(&state_file());
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    s["gave_way"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, g)| g["with"] == VERSION)
        .map(|(m, g)| (m.clone(), text(&g["to"]), text(&g["backend"]), text(&g["why"])))
        .collect()
}

/// What was found of the packages, and the models that gave way, forgotten: each is looked at and tried again.
pub fn forget() {
    keep(&state_file(), |s| {
        if let Some(o) = s.as_object_mut() {
            o.remove("found");
            o.remove("gave_way");
        }
    });
}

/// The program the last `glyd update` replaced, which it keeps beside the install (src/bin/glyd/update.rs, `previous_of`), and its version.
pub fn previous_program() -> Option<(PathBuf, String)> {
    let exe = std::fs::canonicalize(std::env::current_exe().ok()?).ok()?;
    let dir = exe.parent()?;
    let kept = dir.with_file_name(format!("{}.previous", dir.file_name()?.to_string_lossy())).join(exe.file_name()?);
    if !kept.is_file() {
        return None;
    }
    let out = crate::ops::beside(&kept).arg("--version").stdin(std::process::Stdio::null()).output().ok()?;
    let version = String::from_utf8_lossy(&out.stdout).split_whitespace().nth(1)?.to_string();
    (version != VERSION).then_some((kept, version))
}

// ---- the commands -------------------------------------------------------------------------------------------------------------------------------------------

/// The kernels of package `m` alone, where they are here.
pub fn kernels_of(m: &'static Made) -> Result<Vec<(&'static Made, &'static [u8])>> {
    Ok(vec![(m, image(m, &place(m))?)])
}

/// `backendprobe NAME quick|full`: package NAME asked on this computer, in this process, its answer a JSON line (`answer_line`). What `Children` starts.
pub fn probe_cmd(a: &crate::args::Args) -> i32 {
    let (name, pass) = (a.pos.get(1).map_or("", String::as_str), if a.pos.get(2).is_some_and(|w| w == "full") { Pass::Full } else { Pass::Quick });
    // (a development build's: the package that crashes, and the one that hangs, for the checks of what the others do then)
    if crate::tune!("GLYD_BACKEND_PROBE_CRASH").as_deref() == Some(name) {
        std::process::abort();
    }
    if crate::tune!("GLYD_BACKEND_PROBE_HANG").as_deref() == Some(name) {
        std::thread::sleep(Duration::from_secs(3600));
    }
    let said = match MADE.iter().find(|m| m.name == name) {
        Some(m) => probe(m, pass).map_err(|e| e.msg),
        None => Err(format!("this Glyd has no package of kernels called {name}")),
    };
    println!("{}", answer_line(name, pass, &said));
    0
}

fn probe(m: &'static Made, pass: Pass) -> Result<Vec<Said>> {
    let mut v = Vec::new();
    for i in 0..crate::dev::Dev::count()? {
        let on = crate::dev::Dev::seen(i)?;
        let s = score(m, on.vendor, on.cc, on.driver);
        let (mut points, mut why) = (s.points, s.why);
        if pass == Pass::Full && points > 0 {
            match runs(i, m) {
                Ok(how) => why = format!("{why}; {how}"),
                Err(e) => (points, why) = (0, e.msg),
            }
        }
        v.push(Said { gpu: on.gpu, name: on.name, points, why });
    }
    if pass == Pass::Full && !v.is_empty() && v.iter().all(|g| g.points == 0) {
        return err(v.iter().map(|g| format!("{}: {}", g.name, g.why)).collect::<Vec<_>>().join("; "));
    }
    Ok(v)
}

/// Package `m` loaded on GPU `ordinal` and one of its kernels run, its answer held to the known one: how it went.
fn runs(ordinal: i32, m: &'static Made) -> Result<String> {
    let t0 = Instant::now();
    let dev = crate::dev::Dev::with_package(ordinal, m)?;
    let secs = t0.elapsed().as_secs_f64();
    let there = crate::kt::NAMES.iter().filter(|(n, _)| dev.kernel(n).is_ok()).count();
    // the largest of 4,096 numbers, at a place the numbers do not tell
    const N: usize = 4096;
    const AT: usize = 2741;
    let logits: Vec<f32> = (0..N).map(|i| if i == AT { 7.5 } else { -1.0 - (i % 97) as f32 }).collect();
    let (x, tok, val) = (crate::dev::Buf::new(4 * N)?, crate::dev::Buf::zeroed(4)?, crate::dev::Buf::zeroed(4)?);
    x.write(0, &logits)?;
    let k = dev.typed::<crate::kt::argmax_f32>()?;
    // SAFETY: live buffers of the sizes the kernel reads and writes (N floats, an int, a float), its block as src/kern/mod.rs launches it, one a row, which touches no other.
    unsafe { crate::launch!(k, [1, 1, 1], [1024, 1, 1], dev.stream; x.ptr, N as i32, tok.ptr, val.ptr, 0, 0)? };
    dev.sync()?;
    let (mut t, mut f) = ([0i32], [0f32]);
    tok.read(0, &mut t)?;
    val.read(0, &mut f)?;
    drop((x, tok, val));
    dev.let_go()?;
    if (t[0], f[0]) != (AT as i32, 7.5) {
        return err(format!("its kernels do not count right on this GPU (the largest of {N} numbers: {} at {} for 7.5 at {AT})", f[0], t[0]));
    }
    Ok(format!("loaded in {secs:.1} s, {there} kernels, one of them run"))
}

/// The packages as `glyd backend list` and `glyd doctor` say them: each with where it is and, for each GPU, what it is worth and why.
pub struct Listed {
    pub found: Discovery,
    pub gpus: Vec<On>,
}

/// Every package of this program asked in processes of its own (`discover`); None where this program has none, or cannot start itself.
pub fn listed() -> Option<Listed> {
    if MADE.is_empty() {
        return None;
    }
    let ask = Children::own()?;
    let packages: Vec<(&str, bool)> = MADE.iter().map(|m| (m.name, place(m) != Place::Absent)).collect();
    let found = discover(&packages, &ask);
    let gpus = (0..crate::dev::Dev::count().unwrap_or(0)).filter_map(|i| crate::dev::Dev::seen(i).ok()).collect();
    Some(Listed { found, gpus })
}

/// Whether there is a GPU here and none of this program's packages runs on it: each asked in a process of its own. (Where they cannot be asked: no.)
pub fn none_run() -> bool {
    listed().is_some_and(|l| !l.gpus.is_empty() && l.found.chosen.is_empty())
}

impl Listed {
    /// The package that `glyd backend fetch` gets for the first GPU here that none of them runs on: the one worth most there, where it is not here yet.
    pub fn to_fetch(&self) -> Option<&'static Made> {
        let on = self.gpus.iter().find(|on| !self.found.chosen.iter().any(|(g, ..)| *g == on.gpu))?;
        let best = ranked(MADE, on.vendor, on.cc, on.driver, &|k| std::env::var(k).ok()).ok()?.first().map(|(m, _)| *m)?;
        (place(best) == Place::Absent).then_some(best)
    }

    /// What `glyd doctor` says of each GPU's kernels: whether one runs there, and the packages with what each is worth, the ones that failed with how.
    pub fn doctor(&self) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        for on in &self.gpus {
            let taken = self.found.chosen.iter().find(|(g, ..)| *g == on.gpu);
            let others: Vec<String> = MADE
                .iter()
                .zip(&self.found.rows)
                .filter(|(m, _)| taken.is_none_or(|c| c.2 != m.name))
                .filter_map(|(m, r)| {
                    let s = score(m, on.vendor, on.cc, on.driver);
                    let bad = r.full.as_ref().and_then(Answer::trouble).or_else(|| r.quick.as_ref().and_then(Answer::trouble));
                    match bad {
                        Some(why) => Some(format!("{} not used: {why}", m.name)),
                        None => (s.points > 0).then(|| format!("{} {}{}", m.name, s.points, if r.here { "" } else { " (not fetched)" })),
                    }
                })
                .collect();
            let gpu = if self.gpus.len() > 1 { format!("{} ({}): ", on.name, on.gpu) } else { String::new() };
            let rest = if others.is_empty() { String::new() } else { format!("; after it {}", others.join(", ")) };
            out.push(match taken {
                Some((_, _, name, points)) => (true, format!("{gpu}{name}, worth {points} here, loaded and run{rest}")),
                None => (false, format!("{gpu}none that runs here{}", if others.is_empty() { String::new() } else { format!(": {}", others.join(", ")) })),
            });
        }
        out
    }

    /// Each package's line for each GPU: its name, where it is, what it is worth, and why; the one the GPU takes is marked.
    pub fn lines(&self, all: bool) -> Vec<String> {
        let mut out = Vec::new();
        let one = self.gpus.len() == 1;
        for on in &self.gpus {
            let taken = self.found.chosen.iter().find(|(g, ..)| *g == on.gpu).map(|c| c.2.as_str());
            if !one || all {
                out.push(format!("{} ({}, {}):", on.name, on.gpu, kind(on.vendor, on.cc)));
            }
            let mut rows: Vec<(u32, String)> = Vec::new();
            for (m, r) in MADE.iter().zip(&self.found.rows) {
                let said = r.full.as_ref().or(r.quick.as_ref());
                let (points, why) = match said {
                    Some(Answer::Said(v)) => {
                        v.iter().find(|g| g.gpu == on.gpu).map_or((0, "it did not name this GPU".to_string()), |g| (g.points, g.why.clone()))
                    }
                    Some(other) => (0, other.trouble().unwrap_or_default()),
                    None => {
                        let s = score(m, on.vendor, on.cc, on.driver);
                        (s.points, s.why)
                    }
                };
                let at = if r.here { "here" } else { "not fetched" };
                let mark = if taken == Some(m.name) { "*" } else { " " };
                rows.push((points, format!("  {mark} {:<16} {points:>3}  {at:<11}  {why}", m.name)));
            }
            rows.sort_by_key(|(p, _)| std::cmp::Reverse(*p));
            out.extend(rows.into_iter().filter(|(p, _)| all || *p > 0).map(|(_, l)| l));
        }
        out
    }

    pub fn json(&self) -> Value {
        let answer = |a: &Option<Answer>| match a {
            None => Value::Null,
            Some(Answer::Said(v)) => json!({"gpus": v.iter().map(|g| json!({"gpu": g.gpu, "points": g.points, "why": g.why})).collect::<Vec<_>>()}),
            Some(other) => json!({"error": other.trouble()}),
        };
        let packages: Vec<Value> = MADE
            .iter()
            .zip(&self.found.rows)
            .map(|(m, r)| {
                let at = match place(m) {
                    Place::Program => json!("program"),
                    Place::File(f) => json!(f.display().to_string()),
                    Place::Absent => Value::Null,
                };
                let mut v = manifest(m);
                v["at"] = at;
                v["quick"] = answer(&r.quick);
                v["full"] = answer(&r.full);
                v
            })
            .collect();
        let gpus: Vec<Value> = self
            .gpus
            .iter()
            .map(|on| {
                let c = self.found.chosen.iter().find(|(g, ..)| *g == on.gpu);
                json!({"gpu": on.gpu, "name": on.name, "compute_capability": format!("{}.{}", on.cc.0, on.cc.1), "driver": on.driver,
                    "package": c.map(|c| c.2.clone()), "points": c.map(|c| c.3)})
            })
            .collect();
        json!({"version": VERSION, "platform": platform(), "core": CORE, "folder": folder().display().to_string(), "gpus": gpus, "packages": packages})
    }
}

/// `glyd backend [list] | fetch [NAME ...] | install FILE | remove NAME | export DIR | retry`: this program's packages of GPU kernels (docs/backends.md).
pub fn cmd(a: &crate::args::Args) -> i32 {
    match asked(a) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("glyd backend: {e}");
            1
        }
    }
}

fn asked(a: &crate::args::Args) -> std::result::Result<(), String> {
    let word = a.pos.get(1).map_or("list", String::as_str);
    let names = a.pos.get(2..).unwrap_or_default();
    let of = |n: &String| {
        MADE.iter().find(|m| m.name == n.as_str()).ok_or_else(|| format!("this Glyd has no package of kernels called {n}: glyd backend list names them"))
    };
    if MADE.is_empty() && !matches!(word, "retry") {
        println!(
            "{}",
            if cfg!(target_os = "macos") {
                "This Glyd's GPU code is Metal's, which is in the program: there are no packages of kernels to fetch."
            } else {
                "This build of Glyd has no GPU kernels."
            }
        );
        return Ok(());
    }
    let dir = folder();
    match word {
        "list" => {
            let l = listed().ok_or("the packages cannot be asked from this program")?;
            if a.has("json") {
                println!("{}", l.json());
                return Ok(());
            }
            println!(
                "Glyd {VERSION}'s GPU kernels{}, what each is worth here (0: it does not run), * the one used:",
                if CORE { ", one package for each kind of GPU" } else { ", all in the program" }
            );
            if l.gpus.is_empty() {
                println!("  no {}GPU here (glyd doctor says why)", if makes(Vendor::Amd) { "" } else { "NVIDIA " });
            }
            for line in l.lines(true) {
                println!("{line}");
            }
            for (m, to, backend, why) in all_that_gave_way() {
                println!(
                    "{m} did not load with this Glyd ({why}): it runs with {}. glyd backend retry tries this one again.",
                    if to == VERSION { backend } else { format!("Glyd {to}") }
                );
            }
            Ok(())
        }
        "fetch" => {
            if names.is_empty() {
                crate::amd::bring(&|line| println!("{line}")).map_err(|e| e.msg)?;
            }
            let wanted: Vec<&'static Made> = if a.has("all") {
                MADE.iter().collect()
            } else if names.is_empty() {
                let gpus: Vec<On> = (0..crate::dev::Dev::count().unwrap_or(0)).filter_map(|i| crate::dev::Dev::seen(i).ok()).collect();
                if gpus.is_empty() {
                    if let Some((what, fix)) = crate::amd::state().step() {
                        return Err(format!("{what}. {fix}"));
                    }
                    println!("No GPU here that this Glyd has kernels for: there are none to fetch (glyd doctor says what is found).");
                    return Ok(());
                }
                let mut v: Vec<&'static Made> = Vec::new();
                for on in &gpus {
                    match ranked(MADE, on.vendor, on.cc, on.driver, &|k| std::env::var(k).ok()).map_err(|e| e.msg)?.first() {
                        Some((m, _)) if !v.iter().any(|x| x.name == m.name) => v.push(m),
                        Some(_) => {}
                        None => println!("None of this Glyd's kernels run on {} ({}).", on.name, kind(on.vendor, on.cc)),
                    }
                }
                v
            } else {
                names.iter().map(of).collect::<std::result::Result<_, _>>()?
            };
            for m in wanted {
                match place(m) {
                    Place::Program => println!("{} is in the program: nothing to fetch.", m.name),
                    Place::File(f) => println!("{} is here already: {}", m.name, crate::os::tilde(&f)),
                    Place::Absent => {
                        fetch(m, &|line| println!("{line}")).map_err(|e| e.msg)?;
                    }
                }
            }
            Ok(())
        }
        "install" => {
            if names.is_empty() {
                return Err("install FILE: a package from the release (glyd-backend-*.tar.gz), or a folder of them".into());
            }
            for n in names {
                let from = Path::new(n);
                if let Some(to) = crate::amd::install(from, &dir)? {
                    println!("AMD's runtime (HIP) is in {}", crate::os::tilde(&to));
                    if !from.is_dir() || packages_of(from).is_ok_and(|v| v.is_empty()) {
                        continue;
                    }
                }
                for m in install(from, MADE, &dir)? {
                    println!("{} is in {}", m.name, crate::os::tilde(&dir.join(file_name(m))));
                }
            }
            Ok(())
        }
        "remove" => {
            if names.is_empty() && !a.has("old") {
                return Err("remove NAME, or --old for the packages of other versions of Glyd".into());
            }
            for n in names {
                of(n)?;
            }
            let mine: Vec<String> = MADE.iter().map(file_name).collect();
            let mut gone = 0;
            for f in std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path()) {
                let file = f.file_name().unwrap_or_default().to_string_lossy().into_owned();
                let Some((name, _)) = file.strip_suffix(".fatbin").and_then(|s| s.rsplit_once('-')) else { continue };
                if names.iter().any(|n| n == name) || (a.has("old") && !mine.contains(&file)) {
                    std::fs::remove_file(&f).map_err(|e| format!("{}: {e}", f.display()))?;
                    let _ = std::fs::remove_file(f.with_extension("json"));
                    println!("removed {}", crate::os::tilde(&f));
                    gone += 1;
                }
            }
            for d in crate::amd::old(&dir).into_iter().filter(|_| a.has("old")) {
                std::fs::remove_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
                println!("removed {}", crate::os::tilde(&d));
                gone += 1;
            }
            if gone == 0 {
                println!("Nothing to remove in {}.", crate::os::tilde(&dir));
            }
            Ok(())
        }
        "export" => {
            let to = PathBuf::from(names.first().ok_or("export DIR: the packages of this program written there as the release's files")?);
            std::fs::create_dir_all(&to).map_err(|e| format!("{}: {e}", to.display()))?;
            for m in MADE.iter().filter(|m| place(m) != Place::Absent) {
                let f = to.join(asset(m));
                let bytes = packed(m, image(m, &place(m)).map_err(|e| e.msg)?);
                std::fs::write(&f, &bytes).map_err(|e| format!("{}: {e}", f.display()))?;
                println!("{} ({:.1} MB, {:.1} MB of kernels)", f.display(), bytes.len() as f64 / 1e6, m.size as f64 / 1e6);
            }
            Ok(())
        }
        "retry" => {
            forget();
            println!("What was found of the kernels, and which models gave way to another, is forgotten: each is tried again when it is next loaded.");
            Ok(())
        }
        other => Err(format!("{other}: one of list, fetch, install, remove, export, retry")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn made(name: &'static str, toolkit: &'static str, archs: &'static [u32], ptx: u32, driver: i32) -> Made {
        // (what each is named by its compiler matters to the words alone: `score`'s test has two)
        let codes: &[&str] = match archs {
            [75] => &["sm_75"],
            [90] => &["sm_90"],
            _ => &[],
        };
        Made { name, vendor: Vendor::Nvidia, toolkit, codes, archs, ptx, driver, sha256: "0000000000000000aa", size: 4, image: &[] }
    }

    const fn amd(name: &'static str, codes: &'static [&'static str], archs: &'static [u32]) -> Made {
        Made { name, vendor: Vendor::Amd, toolkit: "", codes, archs, ptx: 0, driver: 60_400_000, sha256: "0000000000000000bb", size: 4, image: &[] }
    }
    const NV: Vendor = Vendor::Nvidia;

    /// The packages a release makes.
    static RELEASE: &[Made] = &[
        made("cuda13-turing", "13", &[75], 0, 13000),
        made("cuda13-ampere", "13", &[80, 86], 0, 13000),
        made("cuda13-ada", "13", &[89], 0, 13000),
        made("cuda13-hopper", "13", &[90], 0, 13000),
        made("cuda13-blackwell", "13", &[100, 120], 0, 13000),
        made("cuda13-newer", "13", &[], 89, 13000),
        made("cuda12-turing", "12", &[75], 0, 12020),
        made("cuda12-ampere", "12", &[80, 86], 0, 12020),
        made("cuda12-ada", "12", &[89], 0, 12020),
        made("cuda12-hopper", "12", &[90], 0, 12020),
        made("cuda12-blackwell", "12", &[100, 120], 0, 12080),
        made("cuda12-newer", "12", &[], 89, 12020),
        amd("rocm-rdna3", &["gfx11-generic"], &[110, 115]),
        amd("rocm-rdna4", &["gfx12-generic"], &[120]),
        amd("rocm-cdna3", &["gfx942"], &[94]),
        amd("rocm-cdna4", &["gfx950"], &[95]),
        amd("rocm-rdna2", &["gfx10-3-generic"], &[103]),
    ];

    fn none(_: &str) -> Option<String> {
        None
    }

    fn first(cc: (i32, i32), driver: i32) -> Option<&'static str> {
        ranked(RELEASE, NV, cc, driver, &none).unwrap().first().map(|(m, _)| m.name)
    }

    /// Each GPU takes its own generation's machine code, of the toolkit its driver is as new as; a GPU newer than all of them the PTX; an older one nothing.
    #[test]
    fn each_gpu_takes_its_own_generation() {
        for (cc, name) in [
            ((7, 5), "turing"),
            ((8, 0), "ampere"),
            ((8, 6), "ampere"),
            ((8, 7), "ampere"),
            ((8, 9), "ada"),
            ((9, 0), "hopper"),
            ((10, 0), "blackwell"),
            ((10, 3), "blackwell"),
            ((12, 0), "blackwell"),
            ((12, 1), "blackwell"),
            ((13, 0), "newer"),
        ] {
            assert_eq!(first(cc, 13000), Some(format!("cuda13-{name}").as_str()), "{cc:?} on CUDA 13.0");
            assert_eq!(first(cc, 13050), Some(format!("cuda13-{name}").as_str()), "{cc:?} on CUDA 13.5");
            assert_eq!(first(cc, 12080), Some(format!("cuda12-{name}").as_str()), "{cc:?} on CUDA 12.8");
        }
        // (Blackwell's machine code needs a driver of 12.8; before it the driver compiles the PTX)
        assert_eq!(first((12, 0), 12040), Some("cuda12-newer"));
        assert_eq!((first((7, 0), 13000), first((6, 1), 13000), first((8, 9), 12000)), (None, None, None));
        // (a later toolkit's driver runs the newest there is)
        assert_eq!(first((8, 9), 14000), Some("cuda13-ada"));
        let s = score(&RELEASE[2], NV, (8, 9), 12040);
        assert_eq!((s.points, s.why.contains("CUDA 13.0 (the 580 series) or newer, and this one reports CUDA 12.4")), (0, true), "{}", s.why);
        let s = score(&RELEASE[0], NV, (8, 9), 13000);
        assert_eq!((s.points, s.why.as_str()), (0, "it has sm_75, and this GPU is of compute capability 8.9"));
    }

    /// AMD's GPUs take their own generation's package and none of NVIDIA's, whose compute capabilities they share numbers with (gfx9.0: Hopper's 9.0; gfx10.3 and
    /// gfx12.0: Blackwell's), and NVIDIA's none of AMD's; a GPU with no package and a runtime too old for one are refused in AMD's words.
    #[test]
    fn a_vendors_gpus_take_its_own_packages_alone() {
        let on = |cc, driver| ranked(RELEASE, Vendor::Amd, cc, driver, &none).unwrap().iter().map(|(m, _)| m.name).collect::<Vec<_>>();
        for (cc, name) in
            [((10, 3), "rocm-rdna2"), ((11, 0), "rocm-rdna3"), ((11, 5), "rocm-rdna3"), ((12, 0), "rocm-rdna4"), ((9, 4), "rocm-cdna3"), ((9, 5), "rocm-cdna4")]
        {
            assert_eq!(on(cc, 70_253_211), [name], "{cc:?}");
        }
        assert!(on((9, 0), 70_253_211).is_empty() && on((10, 1), 70_253_211).is_empty() && on((11, 0), 60_342_131).is_empty());
        let why = |i: usize, v, cc, driver| score(&RELEASE[i], v, cc, driver).why;
        assert_eq!(RELEASE[12].name, "rocm-rdna3");
        assert_eq!(why(12, Vendor::Amd, (11, 0), 70_253_211), "machine code for this GPU (gfx11-generic)");
        assert_eq!(why(12, Vendor::Amd, (12, 0), 70_253_211), "it has gfx11-generic, and this GPU is of gfx12.0");
        assert_eq!(why(12, Vendor::Amd, (11, 0), 60_342_131), "it needs ROCm 6.4 or newer, and this computer has ROCm 6.3");
        assert_eq!(why(12, NV, (12, 0), 13000), "it is for AMD's GPUs, and this one is NVIDIA's");
        assert_eq!(why(4, Vendor::Amd, (12, 0), 70_253_211), "it is for NVIDIA's GPUs, and this one is AMD's");
    }

    /// GLYD_BACKEND names one package, refused in words where it does not run or is none of this program's; GLYD_ENGINE_CUDA=12 keeps to CUDA 12's.
    #[test]
    fn the_environment_names_a_package() {
        let with = |k: &'static str, v: &'static str| move |x: &str| (x == k).then(|| v.to_string());
        let names = |r: Result<Vec<(&'static Made, Score)>>| r.map(|v| v.iter().map(|(m, _)| m.name).collect::<Vec<_>>()).map_err(|e| e.msg);
        assert_eq!(names(ranked(RELEASE, NV, (8, 9), 13000, &with("GLYD_BACKEND", " cuda12-ada "))), Ok(vec!["cuda12-ada"]));
        assert_eq!(names(ranked(RELEASE, NV, (8, 9), 13000, &with("GLYD_ENGINE_CUDA", "12"))), Ok(vec!["cuda12-ada", "cuda12-ampere", "cuda12-newer"]));
        assert_eq!(
            names(ranked(RELEASE, NV, (8, 9), 13000, &none)),
            Ok(vec!["cuda13-ada", "cuda12-ada", "cuda13-ampere", "cuda12-ampere", "cuda13-newer", "cuda12-newer"])
        );
        let e = names(ranked(RELEASE, NV, (8, 9), 13000, &with("GLYD_BACKEND", "cuda13-hopper"))).unwrap_err();
        assert!(e.contains("GLYD_BACKEND=cuda13-hopper does not run on this GPU: it has sm_90"), "{e}");
        let e = names(ranked(RELEASE, NV, (8, 9), 13000, &with("GLYD_BACKEND", "rocm"))).unwrap_err();
        assert!(e.contains("no such package of kernels; it has cuda13-turing, cuda13-ampere"), "{e}");
    }

    /// What this build made is what it says: names once each, and the kernels in the program those of the sha256 and size in its table.
    #[test]
    fn the_programs_own_packages_are_what_the_table_says() {
        for (i, m) in MADE.iter().enumerate() {
            assert!(!MADE[..i].iter().any(|x| x.name == m.name), "{} twice", m.name);
            assert_eq!(m.sha256.len(), 64);
            assert_eq!(CORE, m.image.is_empty(), "{}", m.name);
            if !CORE {
                assert_eq!((m.image.len() as u64, sha256_of(m.image)), (m.size, m.sha256.to_string()), "{}", m.name);
            }
        }
        assert_eq!(SOURCES.len(), 64);
    }

    fn at(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("glyd-backend-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn leaked(name: &'static str, kernels: &'static [u8]) -> Made {
        Made {
            name,
            vendor: NV,
            toolkit: "13",
            codes: &["sm_89"],
            archs: &[89],
            ptx: 0,
            driver: 13000,
            sha256: Box::leak(sha256_of(kernels).into_boxed_str()),
            size: kernels.len() as u64,
            image: &[],
        }
    }

    /// A stage of a cluster is a sealed copy of the program: the folder beside it is the one it was copied from, which its environment names by a whole path.
    #[test]
    fn a_copy_of_the_program_looks_beside_the_one_it_was_made_from() {
        let dir = at("beside");
        let exe = dir.join("glyd");
        std::fs::write(&exe, b"").unwrap();
        let own = std::fs::canonicalize(&dir).unwrap();
        assert_eq!(program_folder(None, Some(exe.clone())), Some(own.clone()));
        assert_eq!(program_folder(None, Some(dir.join("memfd:starlings-engine (deleted)"))), None);
        let named = std::env::temp_dir().join("where glyd is");
        assert_eq!(program_folder(Some(named.clone().into()), Some(dir.join("memfd:starlings-engine (deleted)"))), Some(named));
        assert_eq!(program_folder(Some("bin".into()), Some(exe.clone())), Some(own.clone()));
        assert_eq!(program_folder(Some("".into()), Some(exe)), Some(own));
    }

    /// A program whose file has no name any more (a sealed copy, or one deleted while it runs) starts itself again: a package of kernels is asked in a process of
    /// its own, and where that could not start, every package was said not to run.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_program_without_a_name_starts_itself_again() {
        if std::env::var_os("GLYD_NAMELESS_CHILD").is_some() {
            let me = std::env::current_exe().unwrap();
            std::fs::remove_file(&me).unwrap();
            assert!(!std::env::current_exe().unwrap().exists());
            let out = std::process::Command::new(this_program().unwrap()).arg("--help").env_remove("GLYD_NAMELESS_CHILD").output().unwrap();
            assert!(out.status.success(), "{out:?}");
            println!("STARTED AGAIN");
            return;
        }
        let exe = std::env::current_exe().unwrap();
        assert_eq!(this_program().unwrap(), exe);
        let link = exe.with_file_name(format!("glyd-nameless-{}", std::process::id()));
        let _ = std::fs::remove_file(&link);
        std::fs::hard_link(&exe, &link).unwrap();
        let out = std::process::Command::new(&link)
            .args(["--exact", "backend::tests::a_program_without_a_name_starts_itself_again", "--nocapture"])
            .env("GLYD_NAMELESS_CHILD", "1")
            .output();
        let _ = std::fs::remove_file(&link);
        let out = out.unwrap();
        assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("STARTED AGAIN"), "{out:?}");
    }

    /// A package written as the release's file, the same bytes each time, is installed from the file or from a folder of them and read back; one that is changed,
    /// cut off, another program's or no package at all is refused in words, and nothing of it is put in place.
    #[test]
    fn a_package_goes_through_its_file_and_a_changed_one_is_refused() {
        let table: &'static [Made] = Box::leak(Box::new([leaked("cuda13-ada", b"the kernels of ada, some of them"), leaked("cuda13-turing", b"others")]));
        let (from, to) = (at("from"), at("to"));
        let file = packed(&table[0], b"the kernels of ada, some of them");
        assert_eq!(file, packed(&table[0], b"the kernels of ada, some of them"), "the same file for the same kernels");
        let mut plain = Vec::new();
        flate2::read::GzDecoder::new(&file[..]).read_to_end(&mut plain).unwrap();
        let held = untar(&plain).unwrap();
        assert_eq!(held.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), [MANIFEST, KERNELS, "LICENSE", "NOTICE"]);
        let credits = String::from_utf8_lossy(held[3].1);
        assert!(credits.starts_with("Glyd\n") && credits.contains("glyd-engine/kernels/"), "{credits}");
        let named = from.join(asset(&table[0]));
        std::fs::write(&named, &file).unwrap();
        assert_eq!(place_in(&table[0], std::slice::from_ref(&to)), Place::Absent);
        assert_eq!(install(&named, table, &to).unwrap().iter().map(|m| m.name).collect::<Vec<_>>(), ["cuda13-ada"]);
        let Place::File(f) = place_in(&table[0], std::slice::from_ref(&to)) else { panic!("it is not found where it was put") };
        assert_eq!(image(&table[0], &Place::File(f.clone())).unwrap(), b"the kernels of ada, some of them");
        let about: Value = serde_json::from_slice(&std::fs::read(f.with_extension("json")).unwrap()).unwrap();
        assert_eq!(
            (about["name"].as_str(), about["sha256"].as_str(), about["machine_code"][0].as_str()),
            (Some("cuda13-ada"), Some(table[0].sha256), Some("sm_89"))
        );
        // a folder of them
        std::fs::write(from.join(asset(&table[1])), packed(&table[1], b"others")).unwrap();
        assert_eq!(install(&from, table, &to).unwrap().len(), 2);
        // the kernels changed after they were built, in the release's file and in the folder
        let e = opened(&packed(&table[0], b"the kernels of ada, some of thos"), table).unwrap_err();
        assert!(e.contains("not one of the packages made with this Glyd") && e.contains("it says it is cuda13-ada of Glyd"), "{e}");
        let other = leaked("cuda13-changed", b"as they were");
        let g = to.join(file_name(&other));
        std::fs::write(&g, b"as they war!").unwrap();
        let e = image(Box::leak(Box::new(other)), &Place::File(g)).unwrap_err();
        assert!(e.msg.contains("is not the package this Glyd was built with (its sha256 differs)"), "{}", e.msg);
        // cut off, no gzip, no tar, an empty folder
        assert!(opened(&file[..file.len() / 2], table).is_err());
        assert!(opened(b"<html>not found</html>", table).unwrap_err().contains("it is no package of kernels"));
        assert!(untar(&[b'x'; 600]).is_err());
        assert!(install(&at("empty"), table, &to).unwrap_err().contains("holds no package of kernels"));
        // the tar is one that tar reads: the header's sum is what the format says it is
        let t = tar(&[("a", b"12345")]);
        let sum: u32 = t[..512].iter().enumerate().map(|(i, b)| if (148..156).contains(&i) { 32 } else { *b as u32 }).sum();
        assert_eq!(u32::from_str_radix(std::str::from_utf8(&t[148..154]).unwrap(), 8).unwrap(), sum);
        assert_eq!((t.len(), &t[512..517]), (512 * 4, &b"12345"[..]));
    }

    /// Packages asked with answers made up for the test: each package's in its quick pass and in its full one, and who was asked in what order.
    struct Made4 {
        quick: Vec<(&'static str, Answer)>,
        full: Vec<(&'static str, Answer)>,
        asked: Mutex<Vec<String>>,
    }

    impl Ask for Made4 {
        fn ask(&self, name: &str, pass: Pass) -> Answer {
            self.asked.lock().unwrap().push(format!("{name} {}", pass.word()));
            let of = if pass == Pass::Quick { &self.quick } else { &self.full };
            of.iter().find(|(n, _)| *n == name).map(|(_, a)| a.clone()).unwrap_or(Answer::Refused("not asked for in this test".into()))
        }
    }

    fn said(v: &[(&str, u32)]) -> Answer {
        Answer::Said(v.iter().map(|(g, p)| Said { gpu: g.to_string(), name: "an L4".into(), points: *p, why: String::new() }).collect())
    }

    /// One package that crashes, one that cannot run here and two that can: every one is asked once in the quick pass, the best is loaded and taken, the two that
    /// report the one GPU are one GPU, and the one that crashed took nothing with it. Where the best then fails in the full pass, the next is taken.
    #[test]
    fn of_a_crashing_one_one_that_cannot_run_and_two_that_can_the_best_is_taken() {
        let quick = vec![
            ("crashes", Answer::Crashed("signal: 11 (SIGSEGV)".into())),
            ("cannot", said(&[("0000:01:00.0", 0)])),
            ("good", said(&[("0000:01:00.0", 100)])),
            ("better", said(&[("0000:01:00.0", 105)])),
        ];
        let packages = [("crashes", true), ("cannot", true), ("good", true), ("better", true), ("elsewhere", false)];
        let full = vec![("good", said(&[("0000:01:00.0", 100)])), ("better", said(&[("0000:01:00.0", 105)]))];
        let ask = Made4 { quick: quick.clone(), full, asked: Default::default() };
        let d = discover(&packages, &ask);
        assert_eq!(d.chosen, [("0000:01:00.0".to_string(), "an L4".to_string(), "better".to_string(), 105)]);
        assert_eq!(*ask.asked.lock().unwrap(), ["crashes quick", "cannot quick", "good quick", "better quick", "better full"]);
        assert!(d.rows[4].quick.is_none() && !d.rows[4].here, "one that is not here is not asked");
        let r = Record::from("this machine".into(), &d);
        assert_eq!(r.failed, [("crashes".to_string(), "its process crashed (signal: 11 (SIGSEGV))".to_string())]);
        assert_eq!(Record::read(&r.json()), Some(r));
        // the better one crashes when it is loaded: the next is
        let full = vec![("good", said(&[("0000:01:00.0", 100)])), ("better", Answer::Crashed("signal: 6 (SIGABRT)".into()))];
        let ask = Made4 { quick, full, asked: Default::default() };
        let d = discover(&packages, &ask);
        assert_eq!(d.chosen[0].2, "good");
        assert_eq!(ask.asked.lock().unwrap()[4..], ["better full", "good full"]);
    }

    /// Two GPUs of two kinds take a package each, and a package that serves both is loaded once.
    #[test]
    fn each_gpu_of_a_machine_takes_its_own() {
        let two = said(&[("a", 100), ("b", 50)]);
        let quick = vec![("one", two.clone()), ("other", said(&[("a", 0), ("b", 100)]))];
        let ask = Made4 { quick: quick.clone(), full: quick, asked: Default::default() };
        let d = discover(&[("one", true), ("other", true)], &ask);
        assert_eq!(d.chosen.iter().map(|c| (c.0.as_str(), c.2.as_str())).collect::<Vec<_>>(), [("a", "one"), ("b", "other")]);
        let quick = vec![("one", two)];
        let ask = Made4 { quick: quick.clone(), full: quick, asked: Default::default() };
        assert_eq!(discover(&[("one", true)], &ask).chosen.len(), 2);
        assert_eq!(*ask.asked.lock().unwrap(), ["one quick", "one full"]);
    }

    /// Packages asked in real processes: one that ends by a signal, one that never answers, one that says why it cannot, one that says nothing, one that answers.
    #[cfg(unix)]
    #[test]
    fn a_package_that_crashes_or_hangs_takes_its_own_process_alone() {
        let script = r#"case "$1" in
            crashes) kill -SEGV $$ ;;
            hangs) sleep 60 ;;
            refuses) echo '{"error":"no driver"}' ;;
            silent) exit 0 ;;
            answers) echo 'a line of the driver'; echo '{"gpus":[{"gpu":"0000:01:00.0","name":"T4","points":105,"why":"'$2'"}]}' ;;
        esac"#;
        // (the short limit is the hanging one's alone: on a busy computer a process takes seconds to start)
        let within = |limit| Children { program: "/bin/sh".into(), words: vec!["-c".into(), script.into(), "sh".into()], limit };
        let ask = within(Duration::from_secs(120));
        let Answer::Crashed(how) = ask.ask("crashes", Pass::Quick) else { panic!("it crashed") };
        assert!(how.contains("11"), "{how}");
        assert_eq!(within(Duration::from_millis(1500)).ask("hangs", Pass::Quick), Answer::Hung(1));
        assert_eq!(ask.ask("refuses", Pass::Quick), Answer::Refused("no driver".into()));
        assert!(matches!(ask.ask("silent", Pass::Quick), Answer::Crashed(_)));
        assert_eq!(ask.ask("answers", Pass::Full), Answer::Said(vec![Said { gpu: "0000:01:00.0".into(), name: "T4".into(), points: 105, why: "full".into() }]));
        let gone = Children { program: "/nowhere/glyd".into(), words: vec![], limit: Duration::from_secs(1) };
        assert!(matches!(gone.ask("x", Pass::Quick), Answer::Refused(_)));
        // the line a real one prints is the one that is read
        let v = vec![Said { gpu: "g".into(), name: "n".into(), points: 5, why: "w".into() }];
        let line = answer_line("n", Pass::Quick, &Ok(v));
        assert_eq!(serde_json::from_str::<Value>(&line).unwrap()["gpus"][0]["points"], 5);
        assert_eq!(serde_json::from_str::<Value>(&answer_line("n", Pass::Full, &Err("why".into()))).unwrap()["error"], "why");
    }

    /// A model that loaded is remembered with what it loaded with, and one that does not load after an update goes back to the program that ran it, or, in the same
    /// version, to the package that did; where nothing else ran it there is nothing to go back to.
    #[test]
    fn a_model_goes_back_to_what_ran_it_last() {
        let f = at("state").join("backends.json");
        let w = |v: &str, b: &str| Worked { version: v.into(), backend: b.into() };
        let old = || Some((PathBuf::from("/opt/glyd/cli.previous/glyd"), "0.1.0".to_string()));
        assert_eq!(before(&f, "org/m", Some("cuda13-ada"), old()), None, "a model that never ran");
        worked_in(&f, "org/m", &w("0.1.0", "cuda12-ada"));
        assert_eq!(
            before(&f, "org/m", Some("cuda13-ada"), old()),
            Some(Again::Program { exe: "/opt/glyd/cli.previous/glyd".into(), version: "0.1.0".into(), backend: "cuda12-ada".into() })
        );
        assert_eq!(before(&f, "org/m", Some("cuda13-ada"), None), None, "the program before is not kept");
        assert_eq!(before(&f, "org/m", Some("cuda13-ada"), Some(("/x".into(), "0.0.9".into()))), None, "the one that is kept is not the one it ran with");
        // it ran with this version on one package, and the other is chosen now (a new driver)
        worked_in(&f, "org/m", &w(VERSION, "cuda12-ada"));
        assert_eq!(before(&f, "org/m", Some("cuda13-ada"), old()), Some(Again::Backend("cuda12-ada".into())));
        // the very pair that ran it fails: the version before is what is left
        assert!(matches!(before(&f, "org/m", Some("cuda12-ada"), old()), Some(Again::Program { .. })));
        assert_eq!(before(&f, "org/other", Some("cuda13-ada"), old()), None);
        assert_eq!(state_of(&f)["models"]["org/m"]["version"], VERSION);
    }
}
