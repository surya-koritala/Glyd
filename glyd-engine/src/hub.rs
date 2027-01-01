//! The Hugging Face Hub, for a model that is not on this machine yet: the repo's files listed, then downloaded into the cache `huggingface_hub` keeps (`$HF_HUB_CACHE`, `models--ORG--NAME/` with
//! `blobs/`, `snapshots/<commit>/` and `refs/`), so that every tool on the machine shares one copy. A large file comes as ranges on several connections, is kept where it stopped (a run again
//! goes on from there) and is checked by size and, where the Hub gives it, by SHA-256. The token (HF_TOKEN, or the file `hf login` wrote) goes to the Hub's own host only, never to the
//! storage a file redirects to, and never in plain http through a proxy (`token_goes`). The Hub is HF_ENDPOINT's where a mirror is named; the proxy, the certificate
//! authorities and the offline switch are src/net.rs's, and offline nothing here asks anything.

use crate::chunks;
use crate::os::FileExt;
use crate::weights_key::{Asked, Asker, Fault, Seen, Unproved};
use glyd_gpu::json::Value;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub mod look;

pub(crate) const RANGE: u64 = 32 << 20;

/// Which ranges of the download `part` (`NAME.incomplete`, `size` bytes when it is whole) are here, by Glyd's own note beside it (`NAME.ranges`), and their bytes.
pub(crate) fn ranges_here(part: &Path, size: u64, range: u64) -> (Vec<bool>, u64) {
    let mut have = vec![false; size.div_ceil(range).max(1) as usize];
    for c in std::fs::read(part.with_extension("ranges")).unwrap_or_default().chunks_exact(4) {
        if let Some(h) = have.get_mut(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize) {
            *h = true;
        }
    }
    // (the last one is shorter)
    let bytes = have.iter().enumerate().filter(|(_, h)| **h).map(|(i, _)| (size - i as u64 * range).min(range)).sum();
    (have, bytes)
}

const TRIES: u32 = 5;

/// Why the Hub did not give what was asked.
#[derive(Debug)]
pub enum HubError {
    /// 401, 403 or 404: no such repo, or a gated or private one (the Hub answers all three alike to a visitor).
    Denied(u16),
    /// 429: the Hub gives an address so many answers in five minutes, and no more for these seconds.
    Busy(u64),
    /// No answer: the network, the Hub's 5xx, a connection that broke.
    Network(String),
    /// Anything else: a disk that is full, a file that does not match its checksum, an answer that makes no sense.
    Other(String),
}

impl std::fmt::Display for HubError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HubError::Denied(c) => write!(f, "the Hub answered {c}"),
            HubError::Busy(s) => write!(f, "it {}", no_more(*s)),
            HubError::Network(m) | HubError::Other(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for HubError {}

impl HubError {
    /// What a person does about it, where nothing of a download is there yet.
    pub fn fix(&self) -> &'static str {
        match self {
            HubError::Busy(_) => "Run this again then",
            _ => "Check the network connection and run this again",
        }
    }
}

/// What the Hub does for the next `s` seconds, after its name.
pub fn no_more(s: u64) -> String {
    let time = match s.div_ceil(60) {
        0 | 1 => "a minute".to_string(),
        n => format!("{n} minutes"),
    };
    format!("takes no more requests from this connection for about {time}")
}

/// The Hub's answer `s` where it is a refusal of a kind of its own.
fn refusal(s: u16, resp: &ureq::http::Response<ureq::Body>) -> Option<HubError> {
    match s {
        401 | 403 | 404 => Some(HubError::Denied(s)),
        429 => {
            // (`RateLimit: "api";r=0;t=171`: the seconds until it counts anew, which are never more than its five minutes)
            let said = |name| resp.headers().get(name).and_then(|v| v.to_str().ok());
            let t = said("ratelimit").and_then(|v| v.split(';').find_map(|p| p.trim().strip_prefix("t="))).or_else(|| said("retry-after"));
            let s = t.and_then(|t| t.trim().parse().ok()).unwrap_or(LONGEST).clamp(1, LONGEST);
            REFUSES.store(now() + s, Ordering::Relaxed);
            Some(HubError::Busy(s))
        }
        _ => None,
    }
}

impl From<HubError> for crate::ffi::Error {
    fn from(e: HubError) -> crate::ffi::Error {
        crate::ffi::Error(e.to_string())
    }
}

type Res<T> = std::result::Result<T, HubError>;

fn net(e: impl std::fmt::Display) -> HubError {
    HubError::Network(e.to_string())
}

/// Of the bytes `a .. b`, those in none of `spans` (in their order, none over another).
fn gaps(a: u64, b: u64, spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let (mut out, mut at) = (Vec::new(), a);
    for &(s, e) in spans.iter().filter(|&&(s, e)| s < b && e > a) {
        if s > at {
            out.push((at, s));
        }
        at = at.max(e);
    }
    if at < b {
        out.push((at, b));
    }
    out
}

/// An address as a message names it: without a password before its host, and without what follows its `?`, which may be a signature.
pub fn plain(url: &str) -> String {
    crate::net::shown(url.split('?').next().unwrap_or(url))
}

fn other(e: impl std::fmt::Display) -> HubError {
    HubError::Other(e.to_string())
}

/// What a revision may be, in words.
pub const REVISION: &str = "a commit of 40 hex digits, or the name of a branch or a tag (letters, digits, '.', '_', '-', with '/' between its parts)";

/// Whether `revision` is one: it becomes a part of the Hub's address, and a path below `refs/` in the cache. No part of a name is empty, `.` or `..`, or
/// begins with `-`; a commit is such a name too.
pub fn is_revision(revision: &str) -> bool {
    let part = |p: &str| !["", ".", ".."].contains(&p) && !p.starts_with('-') && p.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    revision.split('/').all(part)
}

fn revision_checked(revision: &str) -> Res<&str> {
    is_revision(revision).then_some(revision).ok_or_else(|| other(format!("{revision:?} is no revision: {REVISION}")))
}

/// `revision` as the one part of the Hub's address that it is there: a name's `/` as %2F.
fn revision_in_address(revision: &str) -> Res<String> {
    Ok(revision_checked(revision)?.replace('/', "%2F"))
}

/// Where what a `Hub` says comes from: asked of it now (`Now`), or said within the day and kept (`look::Day`). It is a part of the type of all that the Hub gave, so that what was kept is
/// looked at and no more: a download, a load and a check take what was asked now, and the compiler refuses them the other.
///
/// ```no_run
/// use glyd_engine::hub::Hub;
/// let now = Hub::from_env();
/// let listed = now.list("org/model", "main").unwrap();
/// now.fetch(&listed, &listed.files, &|_, _| {}).unwrap();
/// ```
/// Of a look neither the listing, nor a file of it, nor the `Hub` itself:
/// ```compile_fail,E0308
/// use glyd_engine::hub::Hub;
/// let (now, look) = (Hub::from_env(), Hub::for_a_look());
/// let listed = look.list("org/model", "main").unwrap();
/// now.fetch(&listed, &[], &|_, _| {}).unwrap();
/// ```
/// ```compile_fail,E0308
/// use glyd_engine::hub::Hub;
/// let (now, look) = (Hub::from_env(), Hub::for_a_look());
/// let (new, old) = (now.list("org/model", "main").unwrap(), look.list("org/model", "main").unwrap());
/// now.fetch(&new, &old.files, &|_, _| {}).unwrap();
/// ```
/// ```compile_fail,E0599
/// use glyd_engine::hub::Hub;
/// let look = Hub::for_a_look();
/// let listed = look.list("org/model", "main").unwrap();
/// look.fetch(&listed, &listed.files, &|_, _| {}).unwrap();
/// ```
pub trait Answers: Clone + std::fmt::Debug + PartialEq + Send + Sync + 'static {
    /// The text that answers `key` (an address, and who asks), by `ask` where it is not had: that text, and whether it is the Hub's own.
    fn answer(&self, key: &str, ask: &mut dyn FnMut() -> Res<(String, bool)>) -> Res<String>;
}

/// Asked of the Hub now.
#[derive(Clone, Debug, PartialEq)]
pub struct Now;

impl Answers for Now {
    fn answer(&self, key: &str, ask: &mut dyn FnMut() -> Res<(String, bool)>) -> Res<String> {
        match KEEPS.load(Ordering::Relaxed) && key.contains(LISTING) {
            true => LISTINGS.get(key, ask),
            false => ask().map(|(text, _)| text),
        }
    }
}

/// A file of a repo as the Hub lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry<S = Now> {
    pub path: String,
    pub size: u64,
    /// The file's name in `blobs/`: its SHA-256 where it is a large file (LFS), else its git blob id.
    pub blob: String,
    pub sha256: Option<String>,
    from: PhantomData<S>,
}

impl Entry {
    /// A file that something else than the Hub lists: a bucket, or another computer of this account's.
    pub fn new(path: &str, size: u64) -> Entry {
        Entry { path: path.to_string(), size, blob: String::new(), sha256: None, from: PhantomData }
    }
}

/// What the address of a repo's listing has, and no other of the Hub's.
const LISTING: &str = "?blobs=true";

/// Whether this process keeps the listings it was given (`keep_listings`).
static KEEPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LISTINGS: Said = Said::new();

/// From here on this process asks for a repo's listing once in `Said::GOOD_FOR`: `glyd fit`, which plans one model and downloads none, asks for the same one many times, each a round trip that
/// the person waits for. Not of a server, which would miss what changes on the Hub while it runs.
pub fn keep_listings() {
    KEEPS.store(true, Ordering::Relaxed);
}

/// A text and when it was given; none while it is asked for the first time.
type Told = Arc<Mutex<Option<(std::time::Instant, String)>>>;

/// The texts that were given to this process, by what was asked.
struct Said(Mutex<std::collections::BTreeMap<String, Told>>);

impl Said {
    /// How long one is good for: a person's answer to a question may lie between two uses, and a repo that changed since is seen the next time.
    const GOOD_FOR: std::time::Duration = std::time::Duration::from_secs(600);

    const fn new() -> Said {
        Said(Mutex::new(std::collections::BTreeMap::new()))
    }

    /// The text of `key`, by `ask` where none is held: those who want the same one meanwhile wait for its answer. A refusal or an error is not held, nor what is not the Hub's own.
    fn get(&self, key: &str, ask: impl FnOnce() -> Res<(String, bool)>) -> Res<String> {
        let one = self.0.lock().unwrap_or_else(|p| p.into_inner()).entry(key.to_string()).or_default().clone();
        let mut held = one.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, text)) = held.as_ref().filter(|(at, _)| at.elapsed() < Said::GOOD_FOR) {
            return Ok(text.clone());
        }
        let (text, own) = ask()?;
        *held = own.then(|| (std::time::Instant::now(), text.clone()));
        Ok(text)
    }
}

/// How long an answer of the Hub's is waited for.
const ANSWERS: Duration = Duration::from_secs(60);

/// How long one that a person waits for.
const SOON: Duration = Duration::from_secs(10);

/// The longest that the Hub refuses, in seconds.
const LONGEST: u64 = 300;

/// Until when the Hub refuses, by its last refusal to this process, in seconds since 1970.
static REFUSES: AtomicU64 = AtomicU64::new(0);

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// The seconds that the Hub still takes no more requests from here, where it has said so to this process.
pub fn busy() -> Option<u64> {
    REFUSES.load(Ordering::Relaxed).checked_sub(now()).filter(|s| (1..=LONGEST).contains(s))
}

/// A repo at one commit.
#[derive(Clone, Debug)]
pub struct Remote<S = Now> {
    pub repo: String,
    /// The name it was asked by (a branch, a tag or a commit) and the commit that stands for.
    pub revision: String,
    pub commit: String,
    pub files: Vec<Entry<S>>,
    /// The checkpoint's parameters by dtype ("BF16": 8190735360), where the Hub counts them.
    pub dtypes: Vec<(String, u64)>,
    /// The license the Hub states for it (#243: its card's; empty where it states none).
    pub license: crate::license::License,
    /// How the Hub gates it, where it does (`auto`: its terms accepted on its page give access at once; `manual`: its authors grant it by hand): its
    /// files are given only to an account with access, which a token of that account carries.
    pub gated: Option<String>,
}

impl Remote {
    /// Files that are no repo's, as one, so that one rule says which are read (`wanted`).
    pub fn of_files(files: Vec<Entry>) -> Remote {
        Remote { repo: String::new(), revision: String::new(), commit: String::new(), files, dtypes: Vec::new(), license: Default::default(), gated: None }
    }
}

/// How the Hub's answer about a repo says it is gated (its `gated`: false, or `auto` or `manual`); None where it is not.
fn gate_of(v: &Value) -> Option<String> {
    match v.get("gated")? {
        Value::Bool(true) => Some("yes".to_string()),
        Value::String(s) if !s.is_empty() && s != "false" => Some(s.clone()),
        _ => None,
    }
}

pub struct Hub<S = Now> {
    /// Where its answers come from.
    answers: S,
    endpoint: String,
    token: Option<String>,
    /// The key of shared weights, where this is a server of them (`with_weights_key`), and whether the model has a list of its pieces, which holds the large ones (`held_to_a_list`).
    weights: Option<Asker>,
    listed: AtomicBool,
    /// Connections as the system routes them (IPv6 first, where the name has an address of it).
    agent: crate::net::Client,
    /// The same, to IPv4 addresses only.
    agent4: crate::net::Client,
    /// Whether every request goes by IPv4: GLYD_IPV4=1 says so, and so does an IPv6 request that failed where IPv4 then worked (see `send`).
    v4: AtomicBool,
    cache: PathBuf,
    range: u64,
    threads: usize,
    /// Set by whoever asked for the download to have it stop (`stop_on`): the service's pull whose client left (#563).
    stop: Option<Arc<AtomicBool>>,
    /// The bytes of its downloads taken from packs on this computer in place of the network (`fetch`).
    copied: AtomicU64,
    /// The bytes that the present download, or the last one, did not have to fetch: what was here already (`here`).
    here: AtomicU64,
}

/// The most bytes of one answer of a server that shares weights: a model's small file, or the header of a weight file.
const WHOLE: u64 = (256 << 20) + 1;

/// What a download that was told to stop (`Hub::stop_on`) ends with: the ranges it fetched are kept, and the next download of the file goes on from them.
pub const STOPPED: &str = "the download was stopped";

/// The cache directory as huggingface_hub names it: $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub.
pub fn hub_cache() -> PathBuf {
    glyd_gpu::save::hub_cache()
}

/// Whether the note of a token that was not sent (`Hub::token_goes`) has been said.
static TOKEN_HELD_SAID: AtomicBool = AtomicBool::new(false);

/// A token given as a flag (`--hf-token TOKEN`): it comes before the environment's and the saved login's.
static TOKEN_FLAG: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Sets the token a flag gave (an empty one is none).
pub fn set_token(t: &str) {
    if let Ok(mut g) = TOKEN_FLAG.lock() {
        *g = Some(t.trim().to_string()).filter(|t| !t.is_empty());
    }
}

/// The token, from where it is first found: the flag, HF_TOKEN, HUGGING_FACE_HUB_TOKEN, the saved login (`file`). A blank one is none.
fn pick_token(flag: Option<String>, env: &dyn Fn(&str) -> Option<String>, file: Option<String>) -> Option<String> {
    let clean = |t: Option<String>| t.map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
    clean(flag).or_else(|| ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].iter().find_map(|k| clean(env(k)))).or_else(|| clean(file))
}

/// The user's token: the flag `--hf-token`, HF_TOKEN (or HUGGING_FACE_HUB_TOKEN), else the file `hf login` and `glyd login` write (HF_TOKEN_PATH, else $HF_HOME/token).
pub fn token() -> Option<String> {
    let flag = TOKEN_FLAG.lock().ok().and_then(|g| g.clone());
    let path = match std::env::var_os("HF_TOKEN_PATH").filter(|v| !v.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => {
            let home = std::env::var_os("HF_HOME").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| {
                std::env::var_os("XDG_CACHE_HOME")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| Path::new(&crate::os::home()).join(".cache"))
                    .join("huggingface")
            });
            home.join("token")
        }
    };
    pick_token(flag, &|k| std::env::var(k).ok(), std::fs::read_to_string(path).ok())
}

/// The variable of the environment that has the token. It goes before a saved login (`pick_token`), so where there is one a new login changes nothing.
pub fn token_variable() -> Option<&'static str> {
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].into_iter().find(|k| std::env::var(k).is_ok_and(|v| !v.trim().is_empty()))
}

/// What a person does about a token that the Hub does not accept, which turns on where it comes from.
pub fn another_token() -> String {
    match token_variable() {
        Some(k) => format!("Take {k} out of the environment, or set a new one from https://huggingface.co/settings/tokens"),
        None => "Run glyd login for a new one".to_string(),
    }
}

/// What is said of a token that the Hub does not accept.
pub fn token_refused() -> String {
    format!("Hugging Face doesn't accept your token. {}", another_token())
}

/// Whether a variable is switched on the way the Hub's own tools read one.
fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "True" | "yes"))
}

/// Whether nothing is to be asked of the network: `--offline`, GLYD_OFFLINE or HF_HUB_OFFLINE (src/net.rs).
pub fn offline() -> bool {
    // (and while a release is given by its files, `plan::Given`: the guide's calculator, which asks nothing of the network)
    crate::net::offline().is_some() || crate::plan::given_release(None).is_some()
}

const THE_HUB: &str = "https://huggingface.co";

/// A Hub's address as it goes into words, a log or an answer: without the name and the password that it may have before its host. What is said of a Hub takes this and not the address that
/// is asked (`Hub::endpoint`), which has them.
#[derive(Clone, Debug, PartialEq)]
pub struct Address(String);

impl From<&str> for Address {
    fn from(endpoint: &str) -> Address {
        Address(plain(endpoint).trim_end_matches('/').to_string())
    }
}

impl std::fmt::Display for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Address {
    /// That of the Hub that the environment names.
    pub fn of_the_environment() -> Address {
        endpoint().as_str().into()
    }

    /// Whether it is a mirror, or a company's own, that HF_ENDPOINT names.
    pub fn is_another(&self) -> bool {
        self.0 != THE_HUB
    }

    /// The Hub in words.
    pub fn named(&self) -> String {
        match self.is_another() {
            true => format!("the Hub at {self} (HF_ENDPOINT)"),
            false => "the Hugging Face Hub".to_string(),
        }
    }
}

/// The Hub's address: HF_ENDPOINT (a mirror) where it is set, else huggingface.co.
pub fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").ok().map(|v| v.trim().trim_end_matches('/').to_string()).filter(|v| !v.is_empty()).unwrap_or_else(|| THE_HUB.to_string())
}

/// The folder of a repo in the Hub's cache `cache`: what is copied to a computer with no network (`models--ORG--NAME`).
pub fn repo_folder(cache: &Path, repo: &str) -> PathBuf {
    cache.join(format!("models--{}", repo.replace('/', "--")))
}

/// The first file the folder of `repo` in the Hub's cache `cache` lacks of those a run reads, by its path in the folder: the name of its main revision, that
/// revision's snapshot or its config.json, a file the snapshot links to whose bytes are gone, a shard its index names, or any weights at all. None where
/// there is no such folder, or it lacks none of them; a folder of GGUF files has no config.json to lack.
pub fn lacking(cache: &Path, repo: &str) -> Option<String> {
    let folder = repo_folder(cache, repo);
    if !folder.is_dir() {
        return None;
    }
    let Ok(revision) = std::fs::read_to_string(folder.join("refs").join("main")) else { return Some("refs/main".into()) };
    let at = format!("snapshots/{}", revision.trim());
    let snap = folder.join("snapshots").join(revision.trim());
    let Ok(files) = std::fs::read_dir(&snap) else { return Some(at) };
    let mut names: Vec<String> = files.flatten().map(|f| f.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    let whole = |n: &str| snap.join(n).metadata().is_ok();
    // (a published hummingbird repo keeps its config and weights in folders of their own, `cli::fetch_published`)
    if snap.join("model").join("config.json").exists() {
        return None;
    }
    if !names.iter().any(|n| n.ends_with(".gguf")) && !whole("config.json") {
        return Some(format!("{at}/config.json"));
    }
    // (Mistral's consolidated copy beside the shards is not read: `wanted`)
    let both = names.iter().any(|n| n.ends_with(".safetensors") && !n.starts_with("consolidated"));
    let read = |n: &str| [".safetensors", ".gguf", ".json", ".jinja", ".model"].iter().any(|x| n.ends_with(x)) && !(both && n.starts_with("consolidated"));
    if let Some(gone) = names.iter().find(|n| read(n) && !whole(n)) {
        return Some(format!("{at}/{gone}"));
    }
    // (a shard in a folder may be left out of a download on purpose: `wanted_reading`; and a checkpoint in one file needs none of an index's)
    let Ok(index) = std::fs::read_to_string(snap.join(glyd_gpu::safetensors::INDEX_NAMES[0])) else {
        let weights = names.iter().any(|n| n.ends_with(".safetensors") || n.ends_with(".gguf"));
        return (!weights).then(|| format!(".safetensors file in {at}"));
    };
    if whole("model.safetensors") {
        return None;
    }
    let gone = index_shards(&index).ok()?.into_iter().map(|(s, _)| s).find(|s| !s.contains('/') && !whole(s))?;
    Some(format!("{at}/{gone}"))
}

/// The file that a model in the Hub's cache `cache` surely lacks: its download was stopped, and a load would refuse it for that file. None: it is here, or this cannot tell. A cache is
/// every program's: it holds models of kinds that Glyd does not load, adapters, a tokenizer alone, a model by a revision's name, and what a stopped download of something else has left
/// (`*.incomplete`), and none of that says that a model is not whole.
///
/// Told by: a shard that the index names, or the numbers of those that are there; the config.json beside weights of the name that goes with one; and, in a download of Glyd's own, no
/// weights at all. (That one is known by two things of Glyd's: it writes the revision's name last, so there is none yet, and beside a file that is coming it notes the file's ranges.)
pub fn cut_off(cache: &Path, repo: &str) -> Option<String> {
    let folder = repo_folder(cache, repo);
    let snapshots = folder.join("snapshots");
    let names =
        |d: &Path| -> Vec<String> { std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.file_name().to_string_lossy().into_owned()).collect() };
    if let Ok(main) = std::fs::read_to_string(folder.join("refs").join("main")) {
        return cut_off_in(&snapshots.join(main.trim()));
    }
    let all: Vec<PathBuf> = names(&snapshots).iter().map(|s| snapshots.join(s)).collect();
    // (a model that was downloaded by a revision: whole where one of its snapshots is)
    if !names(&folder.join("refs")).is_empty() || all.iter().any(|s| has_weights(s)) {
        let gone: Vec<Option<String>> = all.iter().map(|s| cut_off_in(s)).collect();
        return gone.into_iter().collect::<Option<Vec<_>>>()?.into_iter().next();
    }
    let adapter = all.iter().any(|s| s.join("adapter_config.json").exists());
    let glyds = names(&folder.join("blobs")).iter().any(|n| n.ends_with(".ranges"));
    (glyds && !adapter).then(|| "the weights".to_string())
}

/// Whether the files of `repo` are in the Hub's cache `cache` under no revision's name that a load finds them by: Glyd's own download that was stopped at one of its last small files,
/// or a model that another program downloaded by a revision. `glyd pull` gives it the name, and fetches what is still missing. (Of GGUF files it would choose one: not of those.)
pub fn unnamed(cache: &Path, repo: &str) -> bool {
    let folder = repo_folder(cache, repo);
    let gguf = |s: &Path| std::fs::read_dir(s).into_iter().flatten().flatten().any(|f| f.path().extension().is_some_and(|x| x == "gguf"));
    let snapshots = || std::fs::read_dir(folder.join("snapshots")).into_iter().flatten().flatten().map(|s| s.path());
    !folder.join("refs").join("main").exists() && snapshots().any(|s| s.join("config.json").exists()) && !snapshots().any(|s| gguf(&s))
}

/// `cut_off` of one snapshot.
fn cut_off_in(snap: &Path) -> Option<String> {
    let under =
        |d: &Path| -> Vec<String> { std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.file_name().to_string_lossy().into_owned()).collect() };
    let mut names = under(snap);
    // (a GGUF in parts often has a folder of its own, by its quantization)
    let parts = |d: &String| under(&snap.join(d)).into_iter().filter(|n| n.ends_with(".gguf")).map(move |n| format!("{d}/{n}")).collect::<Vec<_>>();
    let in_folders: Vec<String> = names.iter().flat_map(parts).collect();
    names.extend(in_folders);
    let there = |n: &str| snap.join(n).metadata().is_ok();
    let index = snap.join(glyd_gpu::safetensors::INDEX_NAMES[0]);
    if !there("model.safetensors") {
        // (a shard in a folder may be left out of a download on purpose: `wanted_reading`)
        if let Some(gone) = shards_named(&index).and_then(|s| s.iter().find(|s| !there(s)).cloned()) {
            return Some(gone);
        }
        if !index.exists() {
            if let Some(gone) = part_gone(&names) {
                return Some(gone);
            }
        }
    }
    let of_a_model = names.iter().any(|n| n == "model.safetensors" || n.starts_with("model-") && n.ends_with(".safetensors"));
    (of_a_model && !there("config.json") && !there("adapter_config.json")).then(|| "config.json".to_string())
}

/// The end of the name of the file beside a download that says which file of the repo it is.
pub(crate) const NOTE: &str = "of";

/// The end of the name of the file beside a download that says which pieces of its ranges have come: a download that is stopped would else fetch each range again that it was in the middle
/// of, which of a small model is nearly all. Whole ranges are noted in `.ranges`, which an older Glyd reads too.
const PIECES: &str = "pieces";

/// The ends of the names of all that Glyd notes beside a download.
pub(crate) const NOTES: [&str; 3] = ["ranges", NOTE, PIECES];

/// The bytes of a range that have come before they are noted.
const PIECE: u64 = 1 << 20;

/// The pieces that a note `at` says have come, of a file of `size` bytes: where each begins and ends, in their order and none over another.
fn pieces_in(at: &Path, size: u64) -> Vec<(u64, u64)> {
    let bytes = std::fs::read(at).unwrap_or_default();
    let number = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    // (a line that was cut short, or that says what cannot be, says nothing)
    let mut all: Vec<(u64, u64)> =
        bytes.chunks(16).filter(|c| c.len() == 16).map(|c| (number(&c[..8]), number(&c[8..]))).filter(|(a, b)| a < b && *b <= size).collect();
    all.sort_unstable();
    joined(all)
}

/// `spans`, which are in the order of their beginnings, with those that touch or overlap made one.
fn joined(spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, b) in spans {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// What `glyd pull` takes for the rest of `repo`, whose download was stopped (`name`: the model's own): the name, with the quantization where one GGUF file of several was chosen.
/// None where the folder does not say which file it was: the name alone would download another one.
pub fn rest_of(cache: &Path, repo: &str, name: &str) -> Option<String> {
    let folder = repo_folder(cache, repo);
    let under = |d: &Path| -> Vec<PathBuf> { std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()).collect() };
    let parts: Vec<PathBuf> = under(&folder.join("blobs")).into_iter().filter(|p| p.extension().is_some_and(|x| x == "incomplete")).collect();
    let coming: Vec<String> = parts.iter().filter_map(|p| std::fs::read_to_string(p.with_extension(NOTE)).ok()).collect();
    let here = under(&folder.join("snapshots")).into_iter().flat_map(|s| under(&s)).flat_map(|p| if p.is_dir() { under(&p) } else { vec![p] });
    let here: Vec<String> = here.filter_map(|p| Some(p.file_name()?.to_str()?.to_string())).collect();
    let models = |of: &[String]| -> Vec<String> { of.iter().filter(|n| n.ends_with(".gguf") && !crate::gguf::beside_a_model(n)).cloned().collect() };
    let ggufs = Some(models(&coming)).filter(|m| !m.is_empty()).unwrap_or_else(|| models(&here));
    if let Some(first) = ggufs.first() {
        let tag = crate::gguf::tag_of(first, repo)?;
        return ggufs.iter().all(|n| crate::gguf::tag_of(n, repo).as_ref() == Some(&tag)).then(|| format!("{repo}:{tag}"));
    }
    let of_a_model = |n: &String| n == "config.json" || n.ends_with(".safetensors") || n.ends_with(".safetensors.index.json");
    (parts.is_empty() || coming.iter().chain(&here).any(of_a_model)).then(|| name.to_string())
}

/// The bytes of `repo` that a download goes on from: its whole files, and of one that is coming the ranges that are noted beside it. None: a part that another program left, of
/// which this does not know what is kept.
pub fn kept(cache: &Path, repo: &str) -> Option<u64> {
    let blobs = std::fs::read_dir(repo_folder(cache, repo).join("blobs")).into_iter().flatten().flatten().map(|f| f.path());
    blobs
        .filter(|p| p.extension().is_none_or(|x| !NOTES.iter().any(|n| x == *n)))
        .map(|p| {
            let all = p.metadata().ok()?.len();
            if p.extension().is_none_or(|x| x != "incomplete") {
                return Some(all);
            }
            come_of(&p, all)
        })
        .sum()
}

/// The bytes that have come of the download `part` of a file of `size` bytes. None: there is no note of Glyd's beside it.
pub fn come_of(part: &Path, size: u64) -> Option<u64> {
    let noted = NOTES.iter().any(|x| part.with_extension(x).exists());
    noted.then(|| come(part, size, RANGE).iter().map(|(a, b)| b - a).sum())
}

/// What has come of the download `part` of a file of `size` bytes, by the notes beside it: whole ranges of `range` bytes, and pieces of others.
fn come(part: &Path, size: u64, range: u64) -> Vec<(u64, u64)> {
    let ranges = std::fs::read(part.with_extension("ranges")).unwrap_or_default();
    let whole = ranges.chunks(4).filter(|c| c.len() == 4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64 * range).filter(|a| *a < size);
    let mut all: Vec<(u64, u64)> = whole.map(|a| (a, (a + range).min(size))).chain(pieces_in(&part.with_extension(PIECES), size)).collect();
    all.sort_unstable();
    joined(all)
}

/// Whether there is a file of weights, of whatever kind, in the snapshot or in a folder of it.
fn has_weights(snap: &Path) -> bool {
    const KINDS: [&str; 10] = ["safetensors", "gguf", "bin", "pt", "pth", "ckpt", "onnx", "npz", "h5", "msgpack"];
    let files = |d: &Path| -> Vec<PathBuf> { std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()).collect() };
    let is = |p: &PathBuf| p.extension().is_some_and(|x| KINDS.iter().any(|k| x == *k));
    files(snap).iter().any(|p| is(p) || files(p).iter().any(is))
}

/// Of the numbered files among `names` (`model-00001-of-00004.safetensors`), the first that is not there; they count from 0 or from 1. Of GGUF files one whole set is enough: each is
/// a model of its own.
fn part_gone(names: &[String]) -> Option<String> {
    let digits = |s: &str| !s.is_empty() && s.len() < 7 && s.bytes().all(|b| b.is_ascii_digit());
    let mut gone = None;
    for name in names {
        let Some((stem, end)) = name.rsplit_once('.').filter(|(_, e)| matches!(*e, "safetensors" | "gguf")) else { continue };
        let numbered =
            stem.rsplit_once("-of-").and_then(|(left, all)| left.rsplit_once('-').map(|(of, n)| (of, n, all))).filter(|(_, n, all)| digits(n) && digits(all));
        let missing = numbered.and_then(|(of, n, all)| {
            let part = |k: usize| format!("{of}-{k:0w$}-of-{all}.{end}", w = n.len());
            let first = usize::from(!names.contains(&part(0)));
            (first..first + all.parse::<usize>().unwrap_or(0)).map(part).find(|p| !names.contains(p))
        });
        match missing {
            Some(m) => gone = gone.or(Some(m)),
            None if end == "gguf" && !crate::gguf::beside_a_model(name) => return None,
            None => {}
        }
    }
    gone
}

/// The shards that the checkpoint's index at `index` names beside it, by their names. None: it is no index. An index has a line for each tensor and a service asks at each
/// request, so it is read once for each state of the file.
fn shards_named(index: &Path) -> Option<Arc<Vec<String>>> {
    type Read = std::collections::HashMap<PathBuf, (u64, Option<std::time::SystemTime>, Arc<Vec<String>>)>;
    static READ: Mutex<Option<Read>> = Mutex::new(None);
    let m = index.metadata().ok()?;
    let state = (m.len(), m.modified().ok());
    if let Some(r) = READ.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|r| r.get(index)).filter(|r| (r.0, r.1) == state) {
        return Some(r.2.clone());
    }
    let shards: Vec<String> = index_shards(&std::fs::read_to_string(index).ok()?).ok()?.into_iter().map(|(s, _)| s).filter(|s| !s.contains('/')).collect();
    let shards = Arc::new(shards);
    READ.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(index.to_path_buf(), (state.0, state.1, shards.clone()));
    Some(shards)
}

/// A model that is not on this computer, or whose folder in the Hub's cache lacks a file (`lacking`), offline: what asked for no network, the file, and the
/// command that fetches it, with what to copy where.
pub fn offline_refusal(model: &str) -> (String, String) {
    offline_refusal_in(&hub_cache(), model, crate::net::offline().unwrap_or("HF_HUB_OFFLINE"))
}

/// The way to the rest of a download where `rest_of` does not know the command.
pub const AGAIN: &str = "run the command that began it again";

/// `offline_refusal` with the Hub's cache `cache`, offline by `by`. (`ORG/NAME:Q4_K_M`: the repo, and which of its GGUF files.)
fn offline_refusal_in(cache: &Path, model: &str, by: &str) -> (String, String) {
    let (repo, file) = crate::gguf::split_quant(model);
    let folder = repo_folder(cache, repo);
    let name = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if let Some(gone) = lacking(cache, repo) {
        // (a service starts its models' servers with HF_HUB_OFFLINE: a person who did not set it is not told of it)
        let kept_off = if by == "HF_HUB_OFFLINE" { String::new() } else { format!(" ({by} keeps this command off the network)") };
        return (
            format!("{model} isn't fully downloaded: {gone} is missing in {}", folder.display()),
            format!(
                "To download the rest: {}{kept_off}. Or run it on another computer and copy the folder {name} from its Hub cache into {} here",
                file.map(|_| model.to_string()).or_else(|| rest_of(cache, repo, repo)).map_or(AGAIN.to_string(), |n| format!("glyd pull {n}")),
                cache.display()
            ),
        );
    }
    (
        format!("{model} is not on this computer, and nothing is downloaded offline ({by})"),
        format!(
            "On a computer with a connection run glyd pull {model}, then copy its folder {name} from that computer's Hub cache into {} here",
            folder.parent().unwrap_or(Path::new(".")).display()
        ),
    )
}

fn host_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    rest.split('/').next().unwrap_or("")
}

/// Where a redirect's `Location` points, from the URL that gave it.
fn join(base: &str, loc: &str) -> String {
    if loc.contains("://") {
        return loc.to_string();
    }
    let (scheme, rest) = base.split_once("://").unwrap_or(("https", base));
    let host = rest.split('/').next().unwrap_or("");
    if loc.starts_with('/') {
        return format!("{scheme}://{host}{loc}");
    }
    let dir = rest.split(['?', '#']).next().unwrap_or("").rsplit_once('/').map_or("", |(d, _)| d);
    format!("{scheme}://{dir}/{loc}")
}

/// The free bytes of the filesystem holding `path` (an existing directory), where it can be told (Linux: statvfs; Windows: GetDiskFreeSpaceExW). Without it a download
/// larger than the disk is not refused before it starts: on Windows (the M1 gate, an A10G with 250 GB) GLM-5.3-Flash's 328 GB was downloaded until the disk was full.
#[cfg(not(any(target_os = "linux", windows)))]
pub fn disk_free(_path: &Path) -> Option<u64> {
    None
}

#[cfg(windows)]
pub fn disk_free(path: &Path) -> Option<u64> {
    drive(path).map(|(free, _)| free)
}

/// The free bytes and the size of the drive that holds `path`.
#[cfg(windows)]
pub fn drive(path: &Path) -> Option<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, free_to_caller: *mut u64, total: *mut u64, total_free: *mut u64) -> i32;
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let (mut free, mut total, mut total_free) = (0u64, 0u64, 0u64);
    // SAFETY: a NUL-ended UTF-16 path and three u64s the call writes (ULARGE_INTEGER is a u64).
    (unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, &mut total, &mut total_free) } != 0).then_some((free, total))
}

#[cfg(target_os = "linux")]
pub fn disk_free(path: &Path) -> Option<u64> {
    #[repr(C)]
    struct StatVfs {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        rest: [u64; 11],
    }
    extern "C" {
        fn statvfs(path: *const std::os::raw::c_char, buf: *mut StatVfs) -> i32;
    }
    let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    let mut s = StatVfs { f_bsize: 0, f_frsize: 0, f_blocks: 0, f_bfree: 0, f_bavail: 0, rest: [0; 11] };
    // SAFETY: a NUL-ended path and a buffer larger than glibc's and musl's struct statvfs on 64-bit Linux (112 bytes: 5 words above and 11 here).
    if unsafe { statvfs(c.as_ptr(), &mut s) } != 0 {
        return None;
    }
    Some(s.f_bavail.saturating_mul(if s.f_frsize > 0 { s.f_frsize } else { s.f_bsize }))
}

/// The most bytes of a file that are read to see how fast the connection is (`Hub::rate`).
pub const RATE_MOST: u64 = 64_000_000;

/// Whether a connection could not be made because this computer had no port left for it. Each one out takes one, and one that has ended keeps it for a minute or more, so
/// a program that makes very many takes them from all. Windows says that the address is in use (10048), Linux and a Mac that it is not available.
fn no_port_left(e: &ureq::Error) -> bool {
    matches!(e, ureq::Error::Io(e) if matches!(e.kind(), std::io::ErrorKind::AddrInUse | std::io::ErrorKind::AddrNotAvailable))
}

/// What `ask` gives, asked again a few times, later each time, while no port is left: they come free by themselves. Any other failure is given at once.
fn patient<T>(stopped: &dyn Fn() -> bool, nap: &dyn Fn(Duration), ask: impl Fn() -> Result<T, ureq::Error>) -> Result<T, ureq::Error> {
    for secs in [1, 2, 4, 8] {
        match ask() {
            Err(e) if no_port_left(&e) && !stopped() => nap(Duration::from_secs(secs)),
            r => return r,
        }
    }
    ask()
}

impl Hub {
    /// The Hub as the environment names it (HF_ENDPOINT, the token, the cache); `GLYD_DOWNLOAD_THREADS` connections for a large file (8); GLYD_IPV4=1 for IPv4 alone.
    pub fn from_env() -> Hub {
        Hub::of_env(ANSWERS)
    }

    /// The same for a small question that a person waits for: where it has no answer after 10 seconds it is given up.
    pub fn soon() -> Hub {
        Hub::of_env(SOON)
    }

    fn of_env(wait: Duration) -> Hub {
        Hub::of_the_environment(Now, wait)
    }

    pub fn new(endpoint: &str, token: Option<String>, cache: PathBuf, range: u64, threads: usize) -> Hub {
        Hub::that_answers(Now, ANSWERS, endpoint, token, cache, range, threads)
    }

    /// The same Hub, whose downloads stop once `flag` is set: between ranges and within one, with `STOPPED`; what has come stays in the file's part, which the next download goes on from.
    pub fn stop_on(mut self, flag: Arc<AtomicBool>) -> Hub {
        self.stop = Some(flag);
        self
    }

    /// The same, as a server that shares a model's weights, where they have a key: each request proves `key` and does not send it, and so does each answer (src/weights_key.rs).
    pub(crate) fn with_weights_key(mut self, key: Option<&str>) -> Hub {
        self.weights = key.map(Asker::new);
        self
    }

    /// Whoever reads weights from here holds each piece of them to the model's list from here on.
    pub(crate) fn held_to_a_list(&self) {
        self.listed.store(true, Ordering::Relaxed);
    }
}

impl<S: Answers> Hub<S> {
    /// The Hub as the environment names it, its answers by `answers`.
    fn of_the_environment(answers: S, wait: Duration) -> Hub<S> {
        let threads = crate::tune!("GLYD_DOWNLOAD_THREADS").and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(8usize);
        let hub = Hub::that_answers(answers, wait, &endpoint(), token(), hub_cache(), RANGE, threads);
        hub.v4.store(env_on("GLYD_IPV4"), Ordering::Relaxed);
        hub
    }

    /// The Hub at `endpoint`, each request given up where its answer has not begun after `wait`.
    fn that_answers(answers: S, wait: Duration, endpoint: &str, token: Option<String>, cache: PathBuf, range: u64, threads: usize) -> Hub<S> {
        let agent = |family| {
            crate::net::Client::new(move |b| {
                b.ip_family(family)
                    .http_status_as_error(false)
                    .max_redirects(0)
                    .timeout_connect(Some(wait.min(Duration::from_secs(15))))
                    .timeout_recv_response(Some(wait))
                    .timeout_recv_body(Some(Duration::from_secs(60)))
            })
        };
        Hub {
            answers,
            endpoint: endpoint.trim_end_matches('/').to_string(),
            token,
            weights: None,
            listed: AtomicBool::new(false),
            agent: agent(ureq::config::IpFamily::Any),
            agent4: agent(ureq::config::IpFamily::Ipv4Only),
            v4: AtomicBool::new(false),
            cache,
            range: range.max(1),
            threads: threads.max(1),
            stop: None,
            copied: AtomicU64::new(0),
            here: AtomicU64::new(0),
        }
    }

    fn stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(|f| f.load(Ordering::SeqCst))
    }

    pub fn cache(&self) -> &Path {
        &self.cache
    }

    pub fn has_token(&self) -> bool {
        self.token.is_some()
    }

    /// Whether the token goes with a request to `url`: to the Hub's own address alone (its scheme, host and port: not the storage a file redirects to, and not the
    /// same host in plain http where the Hub is https), and never in plain http through a proxy, which would read it.
    fn token_goes(&self, url: &str, proxied: bool) -> bool {
        match (crate::net::parts(&self.endpoint), crate::net::parts(url)) {
            (Some(hub), Some(to)) if hub == to => {
                let plain_through_proxy = !to.0 && proxied;
                if plain_through_proxy && self.token.is_some() && !TOKEN_HELD_SAID.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "glyd: the token is not sent to {}: it is plain http and is asked through a proxy, which would read the token (an https address, or its host in NO_PROXY, sends it)",
                        crate::net::shown(&self.endpoint)
                    );
                }
                !plain_through_proxy
            }
            _ => false,
        }
    }

    /// One GET with its headers, and the token where it goes (`token_goes`), direct or through the environment's proxy for the address (src/net.rs). Over IPv4
    /// alone once `v4` says so. Otherwise as the system routes it, and where that fails (no connection, no answer before the timeout, a connection reset: a
    /// network that reaches the Hub over IPv6 but not the storage it redirects to does all three) once more over IPv4; if that works, IPv4 is the way for the rest of the run. A failure on both
    /// is the first one's (a machine with no IPv4 address to try says nothing of what went wrong). Where the computer has no port left for it, it waits (`patient`). Offline, nothing is asked.
    /// A server of shared weights is asked with a proof of their key (`with_weights_key`), and nothing is taken from one that does not prove it too.
    fn send(&self, url: &str, headers: &[(&str, String)]) -> Res<ureq::http::Response<ureq::Body>> {
        if let Some(by) = crate::net::offline().or_else(|| crate::plan::given_release(None).map(|_| "a release given by its files")) {
            return Err(other(format!("offline ({by}): {} is not asked", plain(url))));
        }
        let via = crate::net::route(url).map_err(other)?;
        let bearer = self.token.as_ref().filter(|_| self.token_goes(url, via.is_some())).map(|t| format!("Bearer {t}"));
        let once = |client: &crate::net::Client, auth: Option<&str>| {
            let mut req = client.agent(via.as_ref()).get(url);
            for (k, v) in headers {
                req = req.header(*k, v);
            }
            if let Some(a) = auth {
                req = req.header("Authorization", a);
            }
            req.call()
        };
        let said = |e: ureq::Error| net(crate::net::why(&e, url, via.as_ref()));
        let ask = |auth: Option<&str>| {
            if self.v4.load(Ordering::Relaxed) {
                return once(&self.agent4, auth);
            }
            once(&self.agent, auth).or_else(|first| match once(&self.agent4, auth) {
                Ok(resp) => {
                    if !self.v4.swap(true, Ordering::Relaxed) {
                        eprintln!("\nthe connection over IPv6 failed ({first}); going on over IPv4 (GLYD_IPV4=1 skips the wait)");
                    }
                    Ok(resp)
                }
                Err(_) => Err(first),
            })
        };
        let ask = |auth: Option<&str>| patient(&|| self.stopped(), &std::thread::sleep, || ask(auth));
        let Some(key) = &self.weights else { return ask(bearer.as_deref()).map_err(said) };
        let after = url.split_once("://").map_or(url, |(_, r)| r);
        let target = after.find('/').map_or("/", |i| &after[i..]);
        let range = headers.iter().find(|(k, _)| *k == "Range").map_or("", |(_, v)| v.as_str());
        let unproved = |e: Unproved| match (e.words(url.strip_suffix(target).unwrap_or(url)), e) {
            (words, Unproved::Down(_)) => net(words),
            (words, _) => other(words),
        };
        let (r, held) = match key.ask(url, &Asked { method: "GET", target, range, body: b"" }, ask, Seen::of) {
            Ok((r, sent)) => sent.proved(&Seen::of(&r)).map(|held| (r, held)).map_err(&unproved)?,
            Err(Fault::Sent(e)) => return Err(said(e)),
            Err(Fault::Key(e)) => return Err(unproved(e)),
        };
        // (its bytes are held to the proof before anything is made of them; those that are not are the large pieces that the model's list holds)
        let Some(held) = held else { return if self.listed.load(Ordering::Relaxed) { Ok(r) } else { Err(unproved(Unproved::Unheld)) } };
        let (head, mut body) = r.into_parts();
        let all = body.with_config().limit(WHOLE).read_to_vec().map_err(net)?;
        match chunks::hash(&all) == held {
            true => Ok(ureq::http::Response::from_parts(head, ureq::Body::builder().data(all))),
            false => Err(unproved(Unproved::Changed)),
        }
    }

    /// A GET, the redirects followed by hand: the token only to the host it was meant for.
    fn get(&self, url: &str, range: Option<(u64, u64)>) -> Res<ureq::http::Response<ureq::Body>> {
        self.followed(url, range).map(|(resp, _)| resp)
    }

    /// `get`, and whether the Hub said on the way that it is a file of a repo: of one that lies in its storage only the redirect there says so.
    fn followed(&self, url: &str, range: Option<(u64, u64)>) -> Res<(ureq::http::Response<ureq::Body>, bool)> {
        let (mut url, mut of_a_repo) = (url.to_string(), false);
        for _ in 0..6 {
            let mut headers = Vec::new();
            if let Some((a, b)) = range {
                headers.push(("Range", format!("bytes={a}-{b}")));
            }
            let resp = self.send(&url, &headers)?;
            of_a_repo |= resp.headers().contains_key("x-repo-commit");
            if matches!(resp.status().as_u16(), 301 | 302 | 303 | 307 | 308) {
                if self.weights.is_some() {
                    return Err(other(format!("{}: a server of shared weights sends nobody elsewhere", plain(&url))));
                }
                let loc = resp.headers().get("location").and_then(|v| v.to_str().ok()).ok_or_else(|| other("a redirect without a place to go"))?;
                url = join(&url, loc);
                continue;
            }
            return Ok((resp, of_a_repo));
        }
        Err(other("too many redirects"))
    }

    fn json(&self, url: &str) -> Res<Value> {
        let text = self.said(url, &plain(url), 64 << 20)?;
        glyd_gpu::json::parse(&text).map_err(|e| other(format!("{}: {e}", plain(url))))
    }

    /// The text at `url`, which an error calls `name`.
    fn said(&self, url: &str, name: &str, most: u64) -> Res<String> {
        self.answers.answer(&format!("{url} {}", self.token.as_deref().unwrap_or("")), &mut || self.asked(url, name, most))
    }

    /// That text as the Hub gives it now, and whether it is its own: a listing, or a file of a repo. A network's page to sign in on is neither.
    fn asked(&self, url: &str, name: &str, most: u64) -> Res<(String, bool)> {
        let (mut r, of_a_repo) = self.followed(url, None)?;
        let s = r.status().as_u16();
        if let Some(e) = refusal(s, &r) {
            return Err(e);
        }
        if s != 200 {
            return Err(net(format!("{name}: {s}")));
        }
        let text = r.body_mut().with_config().limit(most).read_to_string().map_err(net)?;
        let listing = || glyd_gpu::json::parse(&text).is_ok_and(|v| v.get("sha").and_then(Value::as_str).is_some());
        let own = of_a_repo || url.contains("/api/") && listing();
        Ok((text, own))
    }

    /// The repo's files at `revision` (a branch, a tag or a commit): the Hub's listing with sizes, checksums and the commit the name stands for. Asked once for a while where this process
    /// keeps what it was told (`keep_listings`).
    pub fn list(&self, repo: &str, revision: &str) -> Res<Remote<S>> {
        let v = self.json(&format!("{}/api/models/{repo}/revision/{}{LISTING}", self.endpoint, revision_in_address(revision)?))?;
        let commit = v.get("sha").and_then(Value::as_str).ok_or_else(|| other(format!("{repo}: the Hub named no commit")))?.to_string();
        let mut files = Vec::new();
        for f in v.get("siblings").and_then(Value::as_array).unwrap_or(&[]) {
            let Some(path) = f.get("rfilename").and_then(Value::as_str) else { continue };
            let lfs = f.get("lfs");
            let sha256 = lfs.and_then(|l| l.get("sha256")).and_then(Value::as_str).map(str::to_string);
            let size = lfs.and_then(|l| l.get("size")).and_then(Value::as_u64).or_else(|| f.get("size").and_then(Value::as_u64)).unwrap_or(0);
            let blob = sha256
                .clone()
                .or_else(|| f.get("blobId").and_then(Value::as_str).map(str::to_string))
                .ok_or_else(|| other(format!("{repo}: {path} has no id")))?;
            files.push(Entry { path: path.to_string(), size, blob, sha256, from: PhantomData });
        }
        let dtypes = v
            .get("safetensors")
            .and_then(|s| s.get("parameters"))
            .and_then(Value::as_object)
            .map(|o| o.iter().filter_map(|(k, n)| n.as_u64().map(|n| (k.clone(), n))).collect())
            .unwrap_or_default();
        let (license, gated) = (crate::license::License::from_hub(&v), gate_of(&v));
        Ok(Remote { repo: repo.to_string(), revision: revision.to_string(), commit, files, dtypes, license, gated })
    }

    /// What the Hub says of a repo it lists, without its files: how it is gated (`Remote::gated`) and its license. Asked where a file of it was refused,
    /// to say why.
    pub fn about(&self, repo: &str) -> Res<(Option<String>, crate::license::License)> {
        let v = self.json(&format!("{}/api/models/{repo}", self.endpoint))?;
        Ok((gate_of(&v), crate::license::License::from_hub(&v)))
    }

    /// Whether the token here may download `remote`'s files: the smallest of them asked for (a byte of it, as a download's first request asks), Denied
    /// where the Hub refuses it. A gated repo lists its files to anyone and gives them only to an account with access; this is asked before a download
    /// of one begins, so that it is refused in words before anything is fetched.
    pub fn reach(&self, remote: &Remote<S>) -> Res<()> {
        match remote.files.iter().min_by_key(|e| e.size) {
            Some(e) => self.resolve(remote, e).map(|_| ()),
            None => Ok(()),
        }
    }

    /// A small file of a repo as text (config.json of the model's main branch, to see what it is before anything is downloaded).
    pub fn text(&self, repo: &str, revision: &str, path: &str) -> Res<String> {
        self.said(&format!("{}/{repo}/resolve/{}/{path}", self.endpoint, revision_in_address(revision)?), &format!("{repo}/{path}"), 16 << 20)
    }

    /// The text of `remote`'s root index (`model.safetensors.index.json`) where its checkpoint may be sharded into folders of the repo: the index is at the
    /// top and a safetensors file is in a folder (Cosmos3-Edge's `transformer/` and `vision_encoder/`). None, and nothing read, otherwise: a repo whose
    /// checkpoint is at its top is read as it always was.
    pub fn folder_index(&self, remote: &Remote<S>) -> Res<Option<String>> {
        let index = glyd_gpu::safetensors::INDEX_NAMES[0];
        let top = remote.files.iter().any(|e| e.path == index);
        if !top || !remote.files.iter().any(|e| e.path.ends_with(".safetensors") && e.path.contains('/')) {
            return Ok(None);
        }
        self.text(&remote.repo, &remote.commit, index).map(Some)
    }

    /// Whose token this is (the Hub's `whoami`), or Denied where it is not accepted.
    pub fn whoami(&self) -> Res<String> {
        let v = self.json(&format!("{}/api/whoami-v2", self.endpoint))?;
        Ok(v.get("name").and_then(Value::as_str).unwrap_or("").to_string())
    }

    /// The address that is asked, for requests alone: it may have a password in it (`address`).
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// The address for words.
    pub fn address(&self) -> Address {
        self.endpoint.as_str().into()
    }

    /// Where the files of `remote` are in the cache.
    fn at(&self, remote: &Remote<S>) -> PathBuf {
        self.repo_dir(&remote.repo).join("snapshots").join(&remote.commit)
    }

    fn repo_dir(&self, repo: &str) -> PathBuf {
        repo_folder(&self.cache, repo)
    }

    /// Of `wanted` (a subset of the remote's files), the bytes still to come: of a file whose download was cut off, those that it goes on with. 0: every file is there.
    pub fn missing(&self, remote: &Remote<S>, wanted: &[Entry<S>]) -> u64 {
        let (snap, blobs) = (self.at(remote), self.repo_dir(&remote.repo).join("blobs"));
        let still = |e: &Entry<S>| {
            let part = blobs.join(format!("{}.incomplete", e.blob));
            let begun = std::fs::metadata(&part).is_ok_and(|m| m.len() == e.size);
            let kept = match e.sha256.is_some() {
                _ if !begun => 0,
                true => come(&part, e.size, self.range).iter().map(|(a, b)| b - a).sum(),
                false => ranges_here(&part, e.size, self.range).1,
            };
            // (one that has come whole has yet to be checked: it is not there)
            (e.size - kept).max(e.size.min(1))
        };
        wanted.iter().filter(|e| std::fs::metadata(snap.join(&e.path)).map_or(true, |m| m.len() != e.size)).map(still).sum()
    }

    /// The Hub's reply to a request for a range of a file: where the bytes are (the Hub's `resolve`, which redirects to the storage).
    fn resolve_url(&self, remote: &Remote<S>, e: &Entry<S>) -> String {
        let path: String = e.path.split('/').map(|p| p.replace(' ', "%20")).collect::<Vec<_>>().join("/");
        format!("{}/{}/resolve/{}/{path}", self.endpoint, remote.repo, remote.commit)
    }

    /// Where a file's bytes are served from now: the storage's address after the Hub's redirects (it expires, so it is asked for again after a while).
    fn resolve(&self, remote: &Remote<S>, e: &Entry<S>) -> Res<String> {
        let home = host_of(&self.endpoint).to_string();
        let mut url = self.resolve_url(remote, e);
        for _ in 0..6 {
            let resp = self.send(&url, &[("Range", "bytes=0-0".to_string())])?;
            let s = resp.status().as_u16();
            if matches!(s, 301 | 302 | 303 | 307 | 308) {
                let loc = resp.headers().get("location").and_then(|v| v.to_str().ok()).ok_or_else(|| other("a redirect without a place to go"))?;
                let next = join(&url, loc);
                // the storage is where the token stops: its address is the one the ranges are asked of
                if host_of(&next) != home {
                    return Ok(next);
                }
                url = next;
                continue;
            }
            return match s {
                200 | 206 => Ok(url),
                _ => Err(refusal(s, &resp).unwrap_or_else(|| net(format!("{}: {s}", e.path)))),
            };
        }
        Err(other("too many redirects"))
    }

    /// The first `n` bytes of a file of the repo (all of it where it is shorter): a GGUF file's header, which is the model's shape and its tensors' sizes.
    pub fn prefix(&self, remote: &Remote<S>, e: &Entry<S>, n: u64) -> Res<Vec<u8>> {
        let url = self.resolve(remote, e)?;
        let n = n.min(e.size);
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut resp = self.get(&url, Some((0, n - 1)))?;
        if !matches!(resp.status().as_u16(), 200 | 206) {
            return Err(net(format!("{}: {} for a range", e.path, resp.status().as_u16())));
        }
        resp.body_mut().with_config().limit(n + 1).read_to_vec().map_err(net)
    }

    /// A safetensors file's header by two ranges (its length, then its JSON): the tensors' (dtype, shape, bytes `a .. b` from the data's start) by name, and where the data starts.
    pub(crate) fn header(&self, remote: &Remote<S>, e: &Entry<S>) -> Res<(Vec<(String, String, Vec<u64>, u64, u64)>, u64)> {
        let url = self.resolve(remote, e)?;
        let bytes = |a: u64, b: u64| -> Res<Vec<u8>> {
            let mut resp = self.get(&url, Some((a, b)))?;
            if resp.status().as_u16() != 206 {
                return Err(net(format!("{}: {} for a range", e.path, resp.status().as_u16())));
            }
            resp.body_mut().with_config().limit(256 << 20).read_to_vec().map_err(net)
        };
        let n = u64::from_le_bytes(bytes(0, 7)?.try_into().map_err(|_| other(format!("{}: no header length", e.path)))?);
        let text = String::from_utf8(bytes(8, 8 + n - 1)?).map_err(other)?;
        let v = glyd_gpu::json::parse(&text).map_err(|err| other(format!("{}: {err}", e.path)))?;
        let mut out = Vec::new();
        for (name, t) in v.as_object().unwrap_or(&[]) {
            if name == "__metadata__" {
                continue;
            }
            let (dtype, shape, off) =
                (t.get("dtype").and_then(Value::as_str), t.get("shape").and_then(Value::as_u64s), t.get("data_offsets").and_then(Value::as_u64s));
            match (dtype, shape, off) {
                (Some(d), Some(sh), Some(o)) if o.len() == 2 => out.push((name.clone(), d.to_string(), sh, o[0], o[1])),
                _ => return Err(other(format!("{}: {name}: not a tensor's entry", e.path))),
            }
        }
        Ok((out, 8 + n))
    }

    /// The bytes a second that this connection brings of the file `e`: as many connections as a download begins with read its beginning, each a part of its own,
    /// until the first of them has its part or `most` is over from the first byte that came. Never more than RATE_MOST bytes are asked for, and what is read is kept
    /// nowhere. None: nothing came.
    pub fn rate(&self, remote: &Remote<S>, e: &Entry<S>, most: Duration) -> Option<f64> {
        let url = self.resolve(remote, e).ok()?;
        let (began, got, over) = (std::sync::OnceLock::new(), AtomicU64::new(0), std::sync::atomic::AtomicBool::new(false));
        let (all, connections) = (e.size.min(RATE_MOST), self.threads as u64);
        let part = all.div_ceil(connections).max(1);
        std::thread::scope(|s| {
            for at in (0..all).step_by(part as usize) {
                let (url, began, got, over) = (&url, &began, &got, &over);
                s.spawn(move || {
                    let Ok(mut resp) = self.get(url, Some((at, (at + part).min(all) - 1))) else { return };
                    if resp.status().as_u16() != 206 {
                        return;
                    }
                    let (mut r, mut buf) = (resp.body_mut().as_reader(), vec![0u8; 256 << 10]);
                    while let Some(n) = r.read(&mut buf).ok().filter(|n| *n > 0) {
                        let began: &std::time::Instant = began.get_or_init(std::time::Instant::now);
                        got.fetch_add(n as u64, Ordering::Relaxed);
                        if began.elapsed() >= most || over.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                    // (with a connection fewer the others say less than the line brings)
                    over.store(true, Ordering::Relaxed);
                });
            }
        });
        let took = began.get()?.elapsed().as_secs_f64().max(1e-3);
        Some(got.load(Ordering::Relaxed) as f64 / took)
    }

    /// Bytes `a .. b` of a file of the repo, by one range (a small tensor's data: a bitsandbytes matrix's quant_state).
    pub(crate) fn range(&self, remote: &Remote<S>, e: &Entry<S>, a: u64, b: u64) -> Res<Vec<u8>> {
        if b <= a {
            return Ok(Vec::new());
        }
        let url = self.resolve(remote, e)?;
        let mut resp = self.get(&url, Some((a, b - 1)))?;
        if resp.status().as_u16() != 206 {
            return Err(net(format!("{}: {} for a range", e.path, resp.status().as_u16())));
        }
        resp.body_mut().with_config().limit(b - a + 1).read_to_vec().map_err(net)
    }
}

/// What is done with what the Hub has now, and never with what it said before: downloads, loads and checks.
impl Hub {
    /// The snapshot directory of `remote` (its files linked in as they complete).
    pub fn snapshot(&self, remote: &Remote) -> PathBuf {
        self.at(remote)
    }

    /// The `wanted` files of `remote` in the cache, each downloaded unless it is there (a file of the size the Hub gave), `progress(done, total)` called as bytes arrive (done counts the
    /// files already there). Returns the snapshot directory.
    pub fn fetch(&self, remote: &Remote, wanted: &[Entry], progress: &dyn Fn(u64, u64)) -> Res<PathBuf> {
        let root = self.repo_dir(&remote.repo);
        let (blobs, snap) = (root.join("blobs"), root.join("snapshots").join(&remote.commit));
        own_dirs(&blobs).map_err(other)?;
        own_dirs(&snap).map_err(other)?;
        let total: u64 = wanted.iter().map(|e| e.size).sum();
        let done = AtomicU64::new(0);
        self.here.store(0, Ordering::Relaxed);
        // (a pack's list of its pieces first, where it has one: those that a pack here holds already are copied from it, src/chunks.rs)
        let (first, rest): (Vec<&Entry>, Vec<&Entry>) = wanted.iter().partition(|e| e.path == chunks::FILE);
        let mut here: Option<(chunks::List, chunks::Here)> = None;
        for e in first.into_iter().chain(rest) {
            let link = snap.join(&e.path);
            if here.is_none() && e.path.ends_with(".safetensors") && self.missing(remote, wanted) > 0 {
                let list = chunks::List::of(&snap).unwrap_or_default();
                let packs = if list.0.is_empty() { Vec::new() } else { self.packs_here(&remote.repo, &snap) };
                let held = chunks::Here::of(packs, &list);
                here = Some((list, held));
            }
            if std::fs::metadata(&link).is_ok_and(|m| m.len() == e.size) {
                self.is_here(&done, e.size);
                continue;
            }
            if self.stopped() {
                return Err(other(STOPPED));
            }
            progress(done.load(Ordering::Relaxed), total);
            let known = here.as_ref().and_then(|(list, held)| list.0.get(&e.path).filter(|p| p.size() == e.size).map(|p| (p, held)));
            let blob = self.fetch_blob(remote, e, &blobs, &done, total, progress, known)?;
            if let Some(dir) = link.parent() {
                own_dirs(dir).map_err(other)?;
            }
            let _ = std::fs::remove_file(&link);
            let depth = e.path.matches('/').count() + 2;
            let target = format!("{}blobs/{}", "../".repeat(depth), e.blob);
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &link).or_else(|_| std::fs::copy(&blob, &link).map(|_| ())).map_err(other)?;
            // (Windows: a hard link, which needs no rights a symbolic one does; a copy where the cache is on a filesystem without them)
            #[cfg(windows)]
            std::fs::hard_link(&blob, &link).or_else(|_| std::fs::copy(&blob, &link).map(|_| ())).map_err(other)?;
            #[cfg(windows)]
            let _ = target;
            progress(done.load(Ordering::Relaxed), total);
        }
        Ok(snap)
    }

    /// Records the commit under the name it was asked by (`refs/main`), which is what makes the snapshot the one a lookup by name finds: after the whole set of files is in, not before.
    pub fn pin(&self, remote: &Remote) -> Res<()> {
        let name = revision_checked(&remote.revision)?;
        if name != remote.commit {
            let at = self.repo_dir(&remote.repo).join("refs").join(name);
            own_dirs(at.parent().unwrap()).map_err(other)?;
            std::fs::write(at, &remote.commit).map_err(other)?;
        }
        Ok(())
    }

    /// The cache's packs with a list of their pieces that a download of `repo` may take pieces from, but `but`: those of the same owner (a model's other
    /// levels, a repo's other revisions). What a download does not ask for tells the server what is here already, so a list with the hashes of somebody
    /// else's pieces (which any publisher can write) learns nothing of the other models on this computer.
    fn packs_here(&self, repo: &str, but: &Path) -> Vec<PathBuf> {
        let under = |d: &Path| std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).collect::<Vec<_>>();
        let Some((owner, _)) = repo.split_once('/') else { return Vec::new() };
        let owners = format!("models--{owner}--");
        let repos = under(&self.cache).into_iter().filter(|d| d.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&owners)));
        repos.flat_map(|repo| under(&repo.join("snapshots"))).filter(|d| d != but && d.join(chunks::FILE).is_file()).collect()
    }

    /// The bytes of this client's downloads that packs on this computer gave.
    pub fn copied(&self) -> u64 {
        self.copied.load(Ordering::Relaxed)
    }

    /// The bytes that the download counts as done and did not fetch: they are no measure of the connection.
    pub fn here(&self) -> u64 {
        self.here.load(Ordering::Relaxed)
    }

    fn is_here(&self, done: &AtomicU64, n: u64) {
        self.here.fetch_add(n, Ordering::Relaxed);
        done.fetch_add(n, Ordering::Relaxed);
    }

    /// The pieces of a weight file that packs here hold (`known`: its pieces, and what is here), written into the file being downloaded, `lacks` saying
    /// whether any of a piece is still to come: the spans written, in their order. A piece is held to its hash as it is read; one that is not its hash's is left.
    fn copy_known(&self, file: &std::fs::File, known: (&chunks::Pieces, &chunks::Here), lacks: &dyn Fn(u64, u64) -> bool) -> Res<Vec<(u64, u64)>> {
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (a, n, h) in known.1.of_file(known.0) {
            if self.stopped() {
                return Err(other(STOPPED));
            }
            if !lacks(a, a + n) {
                continue;
            }
            let Some(bytes) = known.1.get(&h, n) else { continue };
            file.write_all_at(&bytes, a).map_err(|e| if e.raw_os_error() == Some(28) { other("the disk is full") } else { other(e) })?;
            match spans.last_mut() {
                Some(last) if last.1 == a => last.1 = a + n,
                _ => spans.push((a, a + n)),
            }
        }
        Ok(spans)
    }

    #[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)] // (as_chunks needs a newer compiler than some machines have)
    #[allow(clippy::too_many_arguments)]
    fn fetch_blob(
        &self,
        remote: &Remote,
        e: &Entry,
        blobs: &Path,
        done: &AtomicU64,
        total: u64,
        progress: &dyn Fn(u64, u64),
        known: Option<(&chunks::Pieces, &chunks::Here)>,
    ) -> Res<PathBuf> {
        let blob = blobs.join(&e.blob);
        if std::fs::metadata(&blob).is_ok_and(|m| m.len() == e.size) {
            self.is_here(done, e.size);
            return Ok(blob);
        }
        let part = blobs.join(format!("{}.incomplete", e.blob));
        let map_path = blobs.join(format!("{}.ranges", e.blob));
        let note = blobs.join(format!("{}.{NOTE}", e.blob));
        let pieces_path = blobs.join(format!("{}.{PIECES}", e.blob));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&part)
            .map_err(|e| other(format!("{}: {e}", part.display())))?;
        // (held while it grows, so that nobody takes it for one that was cut off: src/unfinished.rs. A second Glyd that downloads the same file goes on as ever. On Windows
        // the open file says it, and a lock would keep that second one out)
        #[cfg(unix)]
        let _ = file.try_lock();
        let n = e.size.div_ceil(self.range).max(1) as usize;
        let mut pieces = Vec::new();
        let (have, kept) = if file.metadata().map_err(other)?.len() == e.size {
            // (believed where the file is held to its checksum in the end: another program may have written to the part since)
            if e.sha256.is_some() {
                pieces = pieces_in(&pieces_path, e.size);
            }
            ranges_here(&part, e.size, self.range)
        } else {
            crate::os::sparse(&file);
            file.set_len(e.size).map_err(other)?;
            let _ = std::fs::remove_file(&map_path);
            let _ = std::fs::remove_file(&pieces_path);
            (vec![false; n], 0)
        };
        // (which file it is: the blob's name is a hash, and of a repo's GGUF files somebody chose one: `rest_of`)
        let _ = std::fs::write(&note, &e.path);
        let range_len = |i: usize| (e.size - i as u64 * self.range).min(self.range);
        self.is_here(done, kept);
        // (what packs here hold of it and what had come before, then of each range the parts that are in neither: `parts`)
        let lacks = |a: u64, b: u64| (a / self.range..b.div_ceil(self.range)).any(|i| !have[i as usize]) && !gaps(a, b, &pieces).is_empty();
        let from_packs = match known.filter(|k| !k.1.is_empty() && have.contains(&false)) {
            Some(k) => self.copy_known(&file, k, &lacks)?,
            None => Vec::new(),
        };
        let mut spans = [pieces.as_slice(), from_packs.as_slice()].concat();
        spans.sort_unstable();
        let spans = joined(spans);
        let without = |i: usize, spans: &[(u64, u64)]| gaps(i as u64 * self.range, i as u64 * self.range + range_len(i), spans);
        let parts = |i: usize| without(i, &spans);
        let todo: Vec<usize> = (0..n).filter(|&i| !have[i]).collect();
        let of = |spans: &[(u64, u64)]| todo.iter().map(|&i| range_len(i) - without(i, spans).iter().map(|(a, b)| b - a).sum::<u64>()).sum::<u64>();
        self.is_here(done, of(&spans));
        self.copied.fetch_add(of(&spans) - of(&pieces), Ordering::Relaxed);
        if !todo.is_empty() {
            let map = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&map_path).map_err(other)?);
            // (a piece that cannot be noted is fetched again after a stop, and nothing else)
            let noted = std::fs::OpenOptions::new().create(true).append(true).open(&pieces_path).ok().filter(|_| e.sha256.is_some()).map(Mutex::new);
            let has_come = |a: u64, b: u64| {
                use std::io::Write;
                if let Some(mut f) = noted.as_ref().and_then(|f| f.lock().ok()) {
                    let _ = f.write_all(&[a.to_le_bytes(), b.to_le_bytes()].concat());
                }
            };
            // (a file that is here whole asks the network for nothing)
            let url = if todo.iter().all(|&i| parts(i).is_empty()) { String::new() } else { self.resolve(remote, e)? };
            let url = Mutex::new((url, std::time::Instant::now()));
            let next = AtomicUsize::new(0);
            let failed: Mutex<Option<HubError>> = Mutex::new(None);
            let work = || loop {
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= todo.len() || failed.lock().unwrap().is_some() {
                    break;
                }
                if self.stopped() {
                    failed.lock().unwrap().get_or_insert(other(STOPPED));
                    break;
                }
                let i = todo[k];
                match parts(i).into_iter().try_for_each(|(a, b)| self.range_to(remote, e, &url, &file, a, b - a, a, done, &has_come)) {
                    Ok(()) => {
                        use std::io::Write;
                        let _ = map.lock().unwrap().write_all(&(i as u32).to_le_bytes());
                    }
                    Err(err) => {
                        failed.lock().unwrap().get_or_insert(err);
                        break;
                    }
                }
            };
            ramped(self.threads, &|| todo.len().saturating_sub(next.load(Ordering::Relaxed)), done, &work, &|| progress(done.load(Ordering::Relaxed), total));
            if let Some(err) = failed.into_inner().unwrap() {
                return Err(err);
            }
        }
        // (#1316: only rights taken away, on the open file before it has its name: no write for
        // the group or others, as an umask of 002 gave; a umask of 077 or 027 stays as it made it.
        // A cluster's machines keep a file's digest by its stamp only where nobody else may
        // write it: with the group's write every file was read in full three times at start-up.)
        without_others_write(&file).map_err(other)?;
        file.sync_all().map_err(other)?;
        drop(file);
        if let Some(want) = &e.sha256 {
            let got = sha256_of(&part).map_err(other)?;
            if &got != want {
                for gone in [&part, &map_path, &pieces_path, &note] {
                    let _ = std::fs::remove_file(gone);
                }
                return Err(other(format!(
                    "{}: the download does not match the Hub's checksum (SHA-256 {got}, wanted {want}); it will be fetched again on the next run",
                    e.path
                )));
            }
        }
        std::fs::rename(&part, &blob).map_err(other)?;
        for gone in [&map_path, &pieces_path, &note] {
            let _ = std::fs::remove_file(gone);
        }
        Ok(blob)
    }

    /// Bytes `a .. a + len` of a file into `file` from offset `at` on; a failed try is made again (a new address for the storage where its was refused). `has_come` is told of each `PIECE`
    /// of the file (from, to) once it is written.
    #[allow(clippy::too_many_arguments)]
    fn range_to(
        &self,
        remote: &Remote,
        e: &Entry,
        url: &Mutex<(String, std::time::Instant)>,
        file: &std::fs::File,
        a: u64,
        len: u64,
        at: u64,
        done: &AtomicU64,
        has_come: &dyn Fn(u64, u64),
    ) -> Res<()> {
        let (mut from, mut to) = (0, 0);
        let r = self.ranged(&e.path, e.size, &|| self.resolve(remote, e), url, a, len, done, &mut |got, bytes| {
            file.write_all_at(bytes, at + got).map_err(|err| if err.raw_os_error() == Some(28) { other("the disk is full") } else { other(err) })?;
            // (a try that is made again begins at the range's start)
            from = from.min(got);
            to = got + bytes.len() as u64;
            if to - from >= PIECE {
                has_come(a + from, a + to);
                from = to;
            }
            Ok(())
        });
        // (stopped, or cut off for good: what came after the last whole piece is written, and told too)
        if r.is_err() && to > from {
            has_come(a + from, a + to);
        }
        r
    }

    /// Bytes `a .. a + out.len()` of a file of the repo into `out` (a weight read straight into memory: src/stream.rs), tried again as a download's are.
    pub fn range_into(&self, remote: &Remote, e: &Entry, url: &Mutex<(String, std::time::Instant)>, a: u64, out: &mut [u8]) -> Res<()> {
        self.ranged(&e.path, e.size, &|| self.resolve(remote, e), url, a, out.len() as u64, &AtomicU64::new(0), &mut |got, bytes| {
            out[got as usize..got as usize + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })
    }

    /// The same of a file of `size` bytes at an address that is no repo's (`--load-mode stream` of a directory on a web server): the address is asked itself,
    /// and no token goes to it.
    pub fn url_into(&self, url: &str, size: u64, a: u64, out: &mut [u8]) -> Res<()> {
        let at = Mutex::new((url.to_string(), std::time::Instant::now()));
        self.ranged(&plain(url), size, &|| Ok(url.to_string()), &at, a, out.len() as u64, &AtomicU64::new(0), &mut |got, bytes| {
            out[got as usize..got as usize + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })
    }

    /// The whole of a small file at `url` (up to `most` bytes), None where the server says there is none.
    pub fn whole(&self, url: &str, most: u64) -> Res<Option<Vec<u8>>> {
        let mut r = self.get(url, None)?;
        match r.status().as_u16() {
            200 => r.body_mut().with_config().limit(most).read_to_vec().map(Some).map_err(net),
            403 | 404 | 410 => Ok(None),
            s => Err(net(format!("{}: {s}", plain(url)))),
        }
    }

    /// The bytes of the file at `url`, by a range of its first one; None where the server says there is no such file.
    pub fn size_at(&self, url: &str) -> Res<Option<u64>> {
        let r = self.get(url, Some((0, 0)))?;
        let said = r.headers().get("content-range").and_then(|v| v.to_str().ok()).and_then(|v| v.rsplit('/').next()).and_then(|n| n.trim().parse().ok());
        match (r.status().as_u16(), said) {
            (206, Some(n)) => Ok(Some(n)),
            // (a file of no bytes has no first one)
            (416, _) => Ok(Some(0)),
            (200 | 206, _) => Err(other(format!("{}: the server does not do ranges", plain(url)))),
            (403 | 404 | 410, _) => Ok(None),
            (s, _) => Err(net(format!("{}: {s}", plain(url)))),
        }
    }

    /// Bytes `a .. a + len` of the file `path` of `size` bytes at `url` (since when it is known; `again` gives it anew after a while, or where it was
    /// refused), handed to `sink` as they come with how many came before them; a failed try is made again from the range's start.
    #[allow(clippy::too_many_arguments)]
    fn ranged(
        &self,
        path: &str,
        size: u64,
        again: &dyn Fn() -> Res<String>,
        url: &Mutex<(String, std::time::Instant)>,
        a: u64,
        len: u64,
        done: &AtomicU64,
        sink: &mut dyn FnMut(u64, &[u8]) -> Res<()>,
    ) -> Res<()> {
        let mut last = net("no try");
        for attempt in 0..TRIES {
            if attempt > 0 {
                std::thread::sleep(Duration::from_secs(1 << (attempt - 1).min(4)));
            }
            let target = {
                let mut u = url.lock().unwrap_or_else(|e| e.into_inner());
                if u.1.elapsed() > Duration::from_secs(600) || matches!(last, HubError::Denied(_)) {
                    *u = (again()?, std::time::Instant::now());
                }
                u.0.clone()
            };
            let mut got = 0u64;
            let r = (|| -> Res<()> {
                let mut resp = self.get(&target, Some((a, a + len - 1)))?;
                let s = resp.status().as_u16();
                if !(s == 206 || (s == 200 && a == 0 && len == size)) {
                    return Err(if matches!(s, 401 | 403) {
                        HubError::Denied(s)
                    } else if s == 200 {
                        other("the server does not do ranges")
                    } else {
                        net(format!("{path}: {s}"))
                    });
                }
                let mut r = resp.body_mut().as_reader();
                let mut buf = vec![0u8; 1 << 20];
                while got < len {
                    if self.stopped() {
                        return Err(other(STOPPED));
                    }
                    let want = buf.len().min((len - got) as usize);
                    let n = r.read(&mut buf[..want]).map_err(net)?;
                    if n == 0 {
                        return Err(net(format!("{path}: the connection ended {} bytes short", len - got)));
                    }
                    sink(got, &buf[..n])?;
                    got += n as u64;
                    done.fetch_add(n as u64, Ordering::Relaxed);
                }
                Ok(())
            })();
            match r {
                Ok(()) => return Ok(()),
                Err(HubError::Other(m)) => {
                    done.fetch_sub(got, Ordering::Relaxed);
                    return Err(HubError::Other(m));
                }
                Err(err) => {
                    done.fetch_sub(got, Ordering::Relaxed);
                    last = err;
                }
            }
        }
        Err(last)
    }

    /// Where a file of the repo's bytes are read from (the storage's address the Hub sends a request to): for many ranges of one file, each asked of it
    /// with `range_at` and not of the Hub again.
    pub fn location(&self, remote: &Remote, e: &Entry) -> Res<String> {
        self.resolve(remote, e)
    }

    /// Bytes `a .. b` of the file at `url` (an address `location` gave), by one range.
    pub fn range_at(&self, url: &str, a: u64, b: u64) -> Res<Vec<u8>> {
        if b <= a {
            return Ok(Vec::new());
        }
        let mut resp = self.get(url, Some((a, b - 1)))?;
        if resp.status().as_u16() != 206 {
            return Err(net(format!("{} for a range", resp.status().as_u16())));
        }
        resp.body_mut().with_config().limit(b - a + 1).read_to_vec().map_err(net)
    }

    /// A checkpoint cut to its first `layers` layers, fetched by ranges: of each safetensors file its header, then the bytes of the tensors `keep` takes (by name and
    /// shape: the shape it keeps, the same or fewer rows, which are the first ones), into `out` as one model.safetensors (each tensor in pieces of the ranges' size, by
    /// the threads). The tensors and bytes it holds.
    pub fn slice(&self, remote: &Remote, keep: &dyn Fn(&str, &[u64]) -> Option<Vec<u64>>, out: &Path, progress: &dyn Fn(u64, u64)) -> Res<(usize, u64)> {
        let files = shards(remote, self.folder_index(remote)?.as_deref(), &|_| true)?;
        // (file, name, dtype, shape, its bytes' place in the file, their length)
        let mut ts: Vec<(usize, String, String, Vec<u64>, u64, u64)> = Vec::new();
        for (fi, e) in files.iter().enumerate() {
            let (h, data) = self.header(remote, e)?;
            for (name, d, sh, a, b) in h {
                if let Some(kept) = keep(&name, &sh) {
                    // (the first rows: a row's bytes are the tensor's over its rows)
                    let rows = sh.first().copied().unwrap_or(1).max(1);
                    let len = if kept == sh { b - a } else { (b - a) / rows * kept.first().copied().unwrap_or(rows).min(rows) };
                    ts.push((fi, name, d, kept, data + a, len));
                }
            }
        }
        ts.sort_by(|x, y| x.1.cmp(&y.1));
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let (mut at, mut parts) = (0u64, Vec::new());
        for (_, name, d, sh, _, len) in &ts {
            parts.push(format!(
                "\"{}\":{{\"dtype\":\"{d}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}",
                esc(name),
                sh.iter().map(u64::to_string).collect::<Vec<_>>().join(","),
                at + len
            ));
            at += len;
        }
        let mut h = format!("{{\"__metadata__\":{{\"format\":\"pt\"}},{}}}", parts.join(","));
        while (8 + h.len()) % 8 != 0 {
            h.push(' ');
        }
        let base = 8 + h.len() as u64;
        std::fs::create_dir_all(out).map_err(other)?;
        let path = out.join("model.safetensors");
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).map_err(other)?;
        file.set_len(base + at).map_err(other)?;
        file.write_all_at(&(h.len() as u64).to_le_bytes(), 0).map_err(other)?;
        file.write_all_at(h.as_bytes(), 8).map_err(other)?;
        // the pieces: (tensor, its bytes' place in the source, their length, where in the file)
        let mut pieces = Vec::new();
        let mut dst = base;
        for (ti, t) in ts.iter().enumerate() {
            let mut o = 0u64;
            while o < t.5 {
                let n = (t.5 - o).min(self.range);
                pieces.push((ti, t.4 + o, n, dst + o));
                o += n;
            }
            dst += t.5;
        }
        let urls: Vec<Mutex<(String, std::time::Instant)>> =
            files.iter().map(|e| Ok(Mutex::new((self.resolve(remote, e)?, std::time::Instant::now())))).collect::<Res<_>>()?;
        let (next, done, failed) = (AtomicUsize::new(0), AtomicU64::new(0), Mutex::new(None::<HubError>));
        let work = || loop {
            let k = next.fetch_add(1, Ordering::SeqCst);
            if k >= pieces.len() || failed.lock().unwrap().is_some() {
                break;
            }
            let (ti, a, n, d) = pieces[k];
            let fi = ts[ti].0;
            if let Err(err) = self.range_to(remote, files[fi], &urls[fi], &file, a, n, d, &done, &|_, _| {}) {
                failed.lock().unwrap().get_or_insert(err);
                break;
            }
        };
        ramped(self.threads, &|| pieces.len().saturating_sub(next.load(Ordering::Relaxed)), &done, &work, &|| progress(done.load(Ordering::Relaxed), at));
        if let Some(err) = failed.into_inner().unwrap() {
            return Err(err);
        }
        file.sync_all().map_err(other)?;
        Ok((ts.len(), at))
    }
}

/// `dlrate URL [--mb N] [--conns K] [--buf B]` (development, GLY-356): N MB (256) of a URL read by K connections (1, 8 apart) through the downloader's client,
/// as `range_to` reads (B KiB a read, 1,024), into nothing: each connection's MB/s and the total, against curl's on the same link.
#[cfg(feature = "dev")]
pub fn rate_cmd(a: &crate::args::Args) -> crate::ffi::Result<()> {
    let url = a.need(1, "URL")?.to_string();
    let (mb, buf) = (a.num("mb", 256u64)?, a.num("buf", 1024usize)? << 10);
    let conns: Vec<usize> = a
        .flag("conns")
        .unwrap_or("1,8")
        .split(',')
        .map(|x| x.trim().parse().map_err(|_| crate::ffi::Error(format!("--conns {x}: not a number"))))
        .collect::<crate::ffi::Result<_>>()?;
    let hub = Hub::from_env();
    for k in conns {
        let t0 = std::time::Instant::now();
        let each: Vec<(u64, f64)> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..k as u64)
                .map(|i| {
                    let (hub, url) = (&hub, &url);
                    s.spawn(move || -> (u64, f64) {
                        let (a0, len) = (i * (mb << 20), mb << 20);
                        let t = std::time::Instant::now();
                        let Ok(mut resp) = hub.get(url, Some((a0, a0 + len - 1))) else { return (0, 0.0) };
                        let mut r = resp.body_mut().as_reader();
                        let (mut b, mut got) = (vec![0u8; buf], 0u64);
                        while got < len {
                            match r.read(&mut b) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => got += n as u64,
                            }
                        }
                        (got, t.elapsed().as_secs_f64())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or((0, 0.0))).collect()
        });
        let total: u64 = each.iter().map(|x| x.0).sum();
        let per: Vec<String> = each.iter().map(|(g, s)| format!("{:.1}", *g as f64 / s.max(1e-9) / 1e6)).collect();
        println!(
            "{k} connections: {:.0} MB in {:.1} s, {:.1} MB/s in all; each {} MB/s",
            total as f64 / 1e6,
            t0.elapsed().as_secs_f64(),
            total as f64 / t0.elapsed().as_secs_f64() / 1e6,
            per.join(", ")
        );
    }
    Ok(())
}

/// `hubslice REPO OUT --layers N [--experts E] [--revision R] [--prefix P]`: a checkpoint's first N layers and the rest of its language model (embeddings, final norm; P: the language
/// model's names' prefix, "model.language_model." where the checkpoint has it, else "model."), and lm_head, fetched by ranges into OUT/model.safetensors, with config.json's layer
/// count (and its lists of one entry a layer) cut to N: a model too big for a machine's disk checked layer by layer on real weights. E: each MoE layer's first E experts alone, its
/// router's first E rows and config.json's expert count E (a layer's real widths and kernels on a disk that does not hold its experts; the choices are not the model's).
pub fn slice_cmd(a: &crate::args::Args) -> crate::ffi::Result<()> {
    let (repo, out) = (a.need(1, "REPO")?, Path::new(a.need(2, "OUT")?));
    let (n, rev) = (a.num("layers", 1usize)?, a.flag("revision").unwrap_or("main"));
    let hub = Hub::from_env();
    let remote = hub.list(repo, rev)?;
    let cfg = glyd_gpu::json::parse(&hub.text(repo, &remote.commit, "config.json")?).map_err(|e| crate::ffi::Error(format!("config.json: {e}")))?;
    let names = hub.text(repo, &remote.commit, "model.safetensors.index.json").unwrap_or_default();
    let prefix = a.flag("prefix").map(str::to_string).unwrap_or_else(|| {
        if names.contains("\"model.language_model.") {
            "model.language_model.".into()
        } else {
            "model.".into()
        }
    });
    let experts = a.flag("experts").map(|v| v.parse::<u64>().map_err(|_| crate::ffi::Error(format!("--experts {v}: a number")))).transpose()?;
    let take = |name: &str| -> bool {
        // (Kimi-K3's head is language_model.lm_head)
        if name == "lm_head.weight" || name == "language_model.lm_head.weight" {
            return true;
        }
        let Some(rest) = name.strip_prefix(prefix.as_str()) else { return false };
        match rest.strip_prefix("layers.").and_then(|r| r.split('.').next()).and_then(|l| l.parse::<usize>().ok()) {
            Some(l) => l < n,
            None => !rest.starts_with("layers."),
        }
    };
    let keep = |name: &str, shape: &[u64]| -> Option<Vec<u64>> {
        if !take(name) {
            return None;
        }
        let Some(e) = experts else { return Some(shape.to_vec()) };
        // (an expert past E left out; the router's rows and its bias past E too)
        if let Some(x) = name.split(".experts.").nth(1).and_then(|r| r.split('.').next()).and_then(|x| x.parse::<u64>().ok()) {
            return (x < e).then(|| shape.to_vec());
        }
        let router = name.ends_with(".gate.weight") || name.ends_with(".gate.e_score_correction_bias");
        Some(if router && shape.first().is_some_and(|&r| r > e) { std::iter::once(e).chain(shape[1..].iter().copied()).collect() } else { shape.to_vec() })
    };
    // config.json: num_hidden_layers N where it is said (its own and text_config's), each list as long as the layers were cut to N, and Kimi-K3's lists of 1-based layer numbers to those up to N
    fn cut(v: &mut Value, n: usize, layers: &mut Option<usize>) {
        if let Value::Object(kv) = v {
            if let Some(l) = kv.iter().find(|(k, _)| k == "num_hidden_layers").and_then(|(_, v)| v.as_u64()) {
                *layers = Some(l as usize);
            }
            for (k, x) in kv.iter_mut() {
                match x {
                    Value::Number(_) if k == "num_hidden_layers" => *x = Value::Number(n.to_string()),
                    Value::Array(xs) if layers.is_some_and(|l| xs.len() == l) => xs.truncate(n),
                    Value::Array(xs) if k == "kda_layers" || k == "full_attn_layers" => xs.retain(|v| v.as_u64().is_some_and(|l| l as usize <= n)),
                    Value::Object(_) => cut(x, n, &mut None),
                    _ => {}
                }
            }
        }
    }
    let mut cfg = cfg;
    cut(&mut cfg, n, &mut None);
    if let Some(e) = experts {
        // (the expert count, wherever the config says it: its own or text_config's)
        fn set(v: &mut Value, e: u64) {
            if let Value::Object(kv) = v {
                for (k, x) in kv.iter_mut() {
                    match x {
                        Value::Number(_) if ["num_experts", "n_routed_experts", "num_local_experts"].contains(&k.as_str()) => *x = Value::Number(e.to_string()),
                        Value::Object(_) => set(x, e),
                        _ => {}
                    }
                }
            }
        }
        set(&mut cfg, e);
    }
    std::fs::create_dir_all(out).map_err(|e| crate::ffi::Error(e.to_string()))?;
    std::fs::write(out.join("config.json"), glyd_gpu::json::to_python(&cfg, 2)).map_err(|e| crate::ffi::Error(e.to_string()))?;
    let t0 = std::time::Instant::now();
    let (count, bytes) = hub.slice(&remote, &keep, out, &|d, t| eprint!("\r{:.1} of {:.1} GB", d as f64 / 1e9, t as f64 / 1e9))?;
    eprintln!();
    println!(
        "{repo}@{}: {count} tensors of its first {n} layers and the rest ({prefix}*, lm_head), {:.2} GB in {:.0} s, into {}",
        remote.commit,
        bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

/// A checkpoint's index (its text, `model.safetensors.index.json`): each shard its weight map names, in the order first named, with the tensors it names in
/// it. A shard that is not a path under the repo (`glyd_gpu::safetensors::shard_path`: `..`, a root, an empty part) is refused.
pub fn index_shards(index: &str) -> Res<Vec<(String, Vec<String>)>> {
    let v = glyd_gpu::json::parse(index).map_err(|e| other(format!("the checkpoint's index: {e}")))?;
    let map = v.get("weight_map").and_then(Value::as_object).ok_or_else(|| other("the checkpoint's index has no weight_map"))?;
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    for (name, f) in map {
        let Some(f) = f.as_str().and_then(glyd_gpu::safetensors::shard_path) else {
            return Err(other(format!("the checkpoint's index names {name}'s shard {}, which is not a file under the repo", glyd_gpu::json::to_compact(f))));
        };
        match out.iter_mut().find(|(s, _)| s == f) {
            Some((_, t)) => t.push(name.clone()),
            None => out.push((f.to_string(), vec![name.clone()])),
        }
    }
    Ok(out)
}

/// The safetensors files of `remote` its checkpoint is in: those at its top, as the engine has always read them, and the shards in folders that its root
/// index (`index`, the text `Hub::folder_index` gave) names, those of them `keep` takes (by the tensors the index names in each). A shard the index names
/// that the Hub does not list is refused.
pub fn shards<'a, S>(remote: &'a Remote<S>, index: Option<&str>, keep: &dyn Fn(&[String]) -> bool) -> Res<Vec<&'a Entry<S>>> {
    let copy = second_copy(remote);
    let mut out: Vec<&Entry<S>> =
        remote.files.iter().filter(|e| e.path.ends_with(".safetensors") && !e.path.contains('/') && Some(e.path.as_str()) != copy).collect();
    for (s, tensors) in index.map(index_shards).transpose()?.unwrap_or_default() {
        if !s.contains('/') || !keep(&tensors) {
            continue;
        }
        let e = remote.files.iter().find(|e| e.path == s);
        out.push(e.ok_or_else(|| other(format!("{}: its index names the shard {s}, which the Hub does not list", remote.repo)))?);
    }
    Ok(out)
}

/// A second copy of a checkpoint at a repo's top, which is not read: `model.safetensors` beside the numbered shards their index names
/// (`model-00001-of-00001.safetensors` and its like, with `model.safetensors.index.json`). baidu/Unlimited-OCR holds its one file under both names;
/// read twice, every tensor is there twice. None where the repo has not all three.
pub fn second_copy<S>(remote: &Remote<S>) -> Option<&'static str> {
    const WHOLE: &str = "model.safetensors";
    let top = |name: &str| remote.files.iter().any(|e| e.path == name);
    let numbered = |p: &str| {
        p.strip_prefix("model-")
            .and_then(|r| r.strip_suffix(".safetensors"))
            .and_then(|r| r.split_once("-of-"))
            .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty() && a.bytes().all(|c| c.is_ascii_digit()) && b.bytes().all(|c| c.is_ascii_digit()))
    };
    (top(WHOLE) && top(glyd_gpu::safetensors::INDEX_NAMES[0]) && remote.files.iter().any(|e| numbered(&e.path))).then_some(WHOLE)
}

/// The files of a repo this engine reads: the checkpoint's safetensors at the top (the other copies in folders, and Mistral's consolidated one where both are there), and the small files
/// at the top (config, index, tokenizer, chat template, generation config), and the chat template a release whose chat format is code keeps in a folder (`chat::COMPAT_TEMPLATE`).
pub fn wanted<S: Clone>(remote: &Remote<S>) -> Vec<Entry<S>> {
    wanted_reading(remote, &[])
}

/// `wanted`, and of the shards in folders a root index names (`folders`: `shards` of the repo's `Hub::folder_index`), those given: Cosmos3-Edge's shards
/// that hold a tensor its description reads (`folder_shards`).
pub fn wanted_reading<S: Clone>(remote: &Remote<S>, folders: &[&Entry<S>]) -> Vec<Entry<S>> {
    let st: Vec<&Entry<S>> = remote.files.iter().filter(|e| e.path.ends_with(".safetensors") && !e.path.contains('/')).collect();
    let all_consolidated = st.iter().all(|e| e.path.starts_with("consolidated"));
    let copy = second_copy(remote);
    remote
        .files
        .iter()
        .filter(|e| {
            // (what Glyd writes beside a model it made in another form is no file of a model)
            if crate::records::is_one(&e.path) {
                return false;
            }
            let top = !e.path.contains('/');
            let weight = e.path.ends_with(".safetensors")
                && Some(e.path.as_str()) != copy
                && ((top && (all_consolidated || !e.path.starts_with("consolidated"))) || folders.iter().any(|f| f.path == e.path));
            let small = top
                && !e.path.ends_with(".safetensors")
                && (e.path.ends_with(".json")
                    || e.path.ends_with(".txt")
                    || e.path.ends_with(".model")
                    || e.path.ends_with(".jinja")
                    || e.path.starts_with("tokenizer"));
            // (a draft model a pre-packed repo carries in draft/: Gemma 4's "-assistant", which the engine drafts with)
            let draft = e.path.starts_with("draft/") && !e.path[6..].contains('/');
            // (the Jinja template a release whose chat format is code keeps for other engines: Qwen4's, which the engine reads it by)
            let compat = e.path == crate::chat::COMPAT_TEMPLATE;
            // (an embedding release's sentence-transformers module configs, `1_Pooling/config.json` and the like: how its rows are pooled, src/embed.rs; and
            // a Dense module's weights, `2_Dense/model.safetensors`: the products after the pooling, a reranker's score head)
            let module =
                e.path.split_once('/').is_some_and(|(d, f)| st_module(d) && (f == "config.json" || (f == "model.safetensors" && d.ends_with("_Dense"))));
            // (the model card, which states its license, and its LICENSE, use policy and NOTICE files, which go beside what Glyd makes of it: #243)
            let card = crate::license::card_file(&e.path, e.size);
            weight || small || draft || compat || module || card
        })
        .cloned()
        .collect()
}

/// The files of `remote` that a download of some of its files takes too: its model card and license files at its top (`license::card_file`), which a
/// GGUF repo's download of one quantization takes beside its parts.
pub fn card_files(remote: &Remote) -> Vec<Entry> {
    remote.files.iter().filter(|e| crate::license::card_file(&e.path, e.size)).cloned().collect()
}

/// Whether `folder` is a sentence-transformers module's folder: its index, `_`, its name (`1_Pooling`, `2_Normalize`).
fn st_module(folder: &str) -> bool {
    folder
        .split_once('_')
        .is_some_and(|(n, name)| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()) && !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric()))
}

/// `work` (a worker: it takes pieces until none are left) on `start` threads, and more while they make the download faster: every 3 s, 8 more where the last
/// ones raised the rate by a fifth or more, up to 64 (GLY-356: a home link is full at 8 connections, a datacenter's gives each a few MB/s); `left` the pieces
/// not yet taken, `done` the bytes, `tick` the progress (every 200 ms) until every worker is done.
fn ramped(start: usize, left: &(dyn Fn() -> usize + Sync), done: &AtomicU64, work: &(dyn Fn() + Sync), tick: &dyn Fn()) {
    const MOST: usize = 64;
    let running = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let spawn = |n: usize| {
            for _ in 0..n {
                running.fetch_add(1, Ordering::SeqCst);
                s.spawn(|| {
                    work();
                    running.fetch_sub(1, Ordering::SeqCst);
                });
            }
        };
        let mut workers = start.min(left()).max(1);
        spawn(workers);
        let (mut t0, mut d0, mut rate0, mut growing) = (std::time::Instant::now(), done.load(Ordering::Relaxed), 0f64, true);
        while running.load(Ordering::SeqCst) > 0 {
            tick();
            std::thread::sleep(Duration::from_millis(200));
            if growing && t0.elapsed() >= Duration::from_secs(3) {
                let d = done.load(Ordering::Relaxed);
                let rate = d.saturating_sub(d0) as f64 / t0.elapsed().as_secs_f64();
                if rate0 > 0.0 && rate < rate0 * 1.2 {
                    growing = false;
                } else if workers < MOST && left() > workers {
                    spawn(8);
                    workers += 8;
                }
                (t0, d0, rate0) = (std::time::Instant::now(), d, rate);
            }
        }
    });
}

pub fn sha256_of(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Writes the token where `hf login` does (mode 0600), for the next run to find.
pub fn save_token(token: &str) -> std::io::Result<PathBuf> {
    use std::io::Write;
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;
    let path = match std::env::var_os("HF_TOKEN_PATH").filter(|v| !v.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => hub_cache().parent().map_or_else(|| PathBuf::from("token"), |p| p.join("token")),
    };
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    // (Windows: a file under the user's profile is the user's alone by its folder's rights)
    #[cfg(unix)]
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&path)?;
    #[cfg(not(unix))]
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).open(&path)?;
    f.write_all(token.trim().as_bytes())?;
    Ok(path)
}

/// Take the group's and others' write away from a file or folder this program has just made, on
/// its open handle (fchmod): only rights taken away, never one added, so a umask of 077 or 027
/// stays as it made it, and 002's 0664 and 0775 become 0644 and 0755.
fn without_others_write(handle: &std::fs::File) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = handle.metadata()?.permissions().mode();
        if mode & 0o022 != 0 {
            handle.set_permissions(std::fs::Permissions::from_mode(mode & 0o7777 & !0o022))?;
        }
    }
    #[cfg(not(unix))]
    let _ = handle;
    Ok(())
}

/// Make `dir` and its missing parents; each folder made here loses the group's and others' write
/// (`without_others_write`). A folder that is there already, or that another program makes
/// meanwhile, is not touched.
fn own_dirs(dir: &Path) -> std::io::Result<()> {
    let mut missing: Vec<&Path> = dir.ancestors().take_while(|a| !a.as_os_str().is_empty() && !a.exists()).collect();
    missing.reverse();
    let at = |d: &Path, e: std::io::Error| std::io::Error::new(e.kind(), format!("{}: {e}", d.display()));
    for d in missing {
        match std::fs::create_dir(d) {
            // (Unix only: Windows refuses to open a folder as a file, "Access is denied", and its
            // folders have no such bits; there nothing is done to a folder made here)
            #[cfg(unix)]
            Ok(()) => std::fs::File::open(d).and_then(|f| without_others_write(&f)).map_err(|e| at(d, e))?,
            #[cfg(not(unix))]
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(at(d, e)),
        }
    }
    std::fs::create_dir_all(dir).map_err(|e| at(dir, e))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A text is asked for once by however many want it at a time, each apart; a refusal is asked for again, and so is one that is old, and what was not the Hub's own.
    #[test]
    fn a_text_that_is_held_is_asked_for_once() {
        let (kept, asked) = (Said::new(), AtomicUsize::new(0));
        let ask_as = |key: &str, own: bool| {
            kept.get(key, || {
                asked.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(30));
                Ok((key.to_string(), own))
            })
        };
        let ask = |key: &str| ask_as(key, true);
        std::thread::scope(|s| (0..8).for_each(|_| drop(s.spawn(|| assert_eq!(ask("a/b").unwrap(), "a/b")))));
        assert_eq!(asked.load(Ordering::Relaxed), 1);
        assert_eq!((ask("a/c").unwrap().as_str(), asked.load(Ordering::Relaxed)), ("a/c", 2));
        // (refused, then there: what it said first is not what it says for good)
        assert!(matches!(kept.get("a/d", || Err(HubError::Denied(404))), Err(HubError::Denied(404))));
        assert_eq!((ask("a/d").unwrap().as_str(), asked.load(Ordering::Relaxed)), ("a/d", 3));
        // (one that was given longer ago than it is good for)
        let one = kept.0.lock().unwrap()["a/b"].clone();
        if let Some(old) = std::time::Instant::now().checked_sub(Said::GOOD_FOR + Duration::from_secs(1)) {
            one.lock().unwrap().as_mut().unwrap().0 = old;
            assert_eq!((ask("a/b").unwrap().as_str(), asked.load(Ordering::Relaxed)), ("a/b", 4));
        }
        let before = asked.load(Ordering::Relaxed);
        assert!(ask_as("a page of the network's", false).is_ok() && ask_as("a page of the network's", false).is_ok());
        assert_eq!(asked.load(Ordering::Relaxed), before + 2);
    }

    /// The token as the Hub's own tools take it, and the flag `--hf-token` first of all: the flag, HF_TOKEN, HUGGING_FACE_HUB_TOKEN, the saved login; a blank one is none.
    #[test]
    fn the_token_comes_from_the_flag_the_environment_or_the_saved_login() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        let all = env(&[("HF_TOKEN", "e1"), ("HUGGING_FACE_HUB_TOKEN", "e2")]);
        assert_eq!(pick_token(Some("flag".into()), &all, Some("file".into())), Some("flag".into()));
        assert_eq!(pick_token(None, &all, Some("file".into())), Some("e1".into()));
        assert_eq!(pick_token(None, &env(&[("HUGGING_FACE_HUB_TOKEN", " e2 ")]), Some("file".into())), Some("e2".into()));
        assert_eq!(pick_token(None, &env(&[]), Some("file\n".into())), Some("file".into()));
        assert_eq!(pick_token(None, &env(&[]), None), None);
        assert_eq!(pick_token(Some("  ".into()), &env(&[("HF_TOKEN", "")]), Some("".into())), None, "blank ones are none");
        assert_eq!(pick_token(Some("".into()), &all, None), Some("e1".into()), "an empty flag is not a token: the environment's is");
    }
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;

    /// The Hub in miniature, on 127.0.0.1: the listing, `resolve` that redirects to a second host name of the same server ("storage", localhost) which serves ranges. Every request is noted.
    pub(crate) type Log = Arc<Mutex<Vec<(String, Option<String>, bool)>>>;
    pub(crate) struct Mock {
        pub(crate) port: u16,
        pub(crate) log: Log,
        files: Arc<Vec<(String, Vec<u8>)>>,
        corrupt: Arc<Mutex<bool>>,
        /// Milliseconds the storage waits before it answers for a range: a download slow enough to be stopped in the middle.
        pub(crate) slow: Arc<Mutex<u64>>,
        /// The byte from which on the storage holds ranges until `open` (`hold_from`): a download stopped in the middle with no clock in it.
        hold: Arc<(Mutex<Option<usize>>, std::sync::Condvar)>,
        /// What the Hub's answer about the repo says besides its files (`"gated": "manual", "cardData": {...}`: JSON members, each after a comma).
        pub(crate) about: Arc<Mutex<String>>,
        /// Whether the repo's files are refused (a gated repo the token has no access to): 403 to a request with a token, 401 to one without.
        pub(crate) closed: Arc<Mutex<bool>>,
        /// What is answered to every request in the Hub's place: a status, and headers.
        pub(crate) instead: Arc<Mutex<Option<(&'static str, &'static str)>>>,
    }

    impl Mock {
        /// The storage answers ranges that start before byte `at` (of any file) and holds the others until `open`.
        pub(crate) fn hold_from(&self, at: usize) {
            *self.hold.0.lock().unwrap() = Some(at);
        }

        /// The held ranges are answered, and the storage holds no more.
        pub(crate) fn open(&self) {
            *self.hold.0.lock().unwrap() = None;
            self.hold.1.notify_all();
        }
    }

    fn bytes_of(seed: u8, n: usize) -> Vec<u8> {
        (0..n).map(|i| (i as u32).wrapping_mul(2654435761).wrapping_add(seed as u32 * 97).to_le_bytes()[2]).collect()
    }

    fn sha(b: &[u8]) -> String {
        Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
    }

    fn serve(mock: &Mock, mut s: TcpStream) {
        let mut r = BufReader::new(crate::os::another(&s).unwrap());
        let mut line = String::new();
        if r.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let path = line.split(' ').nth(1).unwrap_or("").to_string();
        let (mut range, mut auth) = (None, false);
        loop {
            let mut h = String::new();
            r.read_line(&mut h).unwrap();
            if h.trim().is_empty() {
                break;
            }
            let low = h.to_ascii_lowercase();
            if let Some(v) = low.strip_prefix("range:") {
                range = Some(v.trim().to_string());
            }
            if low.starts_with("authorization:") {
                auth = true;
            }
        }
        mock.log.lock().unwrap().push((path.clone(), range.clone(), auth));
        let reply = |s: &mut TcpStream, code: &str, extra: &str, body: &[u8]| {
            let _ = write!(s, "HTTP/1.1 {code}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(body);
        };
        let find = |name: &str| mock.files.iter().find(|(n, _)| n == name).map(|(_, b)| b.clone());
        let about = mock.about.lock().unwrap().clone();
        let instead = *mock.instead.lock().unwrap();
        if let Some((code, headers)) = instead {
            reply(&mut s, code, headers, b"{}");
        } else if path == "/api/models/org/model" {
            let body = format!("{{\"id\":\"org/model\"{about}}}");
            reply(&mut s, "200 OK", "Content-Type: application/json\r\n", body.as_bytes());
        } else if *mock.closed.lock().unwrap() && path.starts_with("/org/model/resolve/") {
            // (the Hub's answer to a gated repo's file the token cannot reach: X-Error-Code GatedRepo, 401 without a token and 403 with one)
            let code = if auth { "403 Forbidden" } else { "401 Unauthorized" };
            reply(&mut s, code, "X-Error-Code: GatedRepo\r\n", b"Access to model org/model is restricted.");
        } else if path.strip_prefix("/api/models/org/model/revision/").is_some_and(|r| {
            // (a revision is one part of the address, so a name's `/` comes as %2F)
            let r = r.split('?').next().unwrap();
            ["main", "v1.0", "refs%2Fpr%2F1"].contains(&r) || r == "c".repeat(40)
        }) {
            // (a file named `.parameters` is not the repo's: its text is what the listing says of the safetensors' dtypes, BF16 where there is none)
            let params = find(".parameters").map_or_else(|| "{\"BF16\":1000}".to_string(), |b| String::from_utf8_lossy(&b).into_owned());
            let sibs: Vec<String> = mock
                .files
                .iter()
                .filter(|(n, _)| n != ".parameters")
                .map(|(n, b)| {
                    if b.len() > 4000 {
                        format!("{{\"rfilename\":\"{n}\",\"size\":{},\"blobId\":\"ptr{n}\",\"lfs\":{{\"sha256\":\"{}\",\"size\":{}}}}}", 133, sha(b), b.len())
                    } else {
                        format!("{{\"rfilename\":\"{n}\",\"size\":{},\"blobId\":\"git{}\"}}", b.len(), n.replace('/', "_"))
                    }
                })
                .collect();
            let body = format!("{{\"sha\":\"{}\",\"siblings\":[{}],\"safetensors\":{{\"parameters\":{params}}}{about}}}", "c".repeat(40), sibs.join(","));
            reply(&mut s, "200 OK", "Content-Type: application/json\r\n", body.as_bytes());
        } else if let Some(name) = path.strip_prefix(&format!("/org/model/resolve/{}/", "c".repeat(40))) {
            // the storage is another host name: localhost, not 127.0.0.1
            reply(&mut s, "302 Found", &format!("Location: http://localhost:{}/store/{name}\r\nX-Repo-Commit: {}\r\n", mock.port, "c".repeat(40)), b"");
        } else if let Some(query) = path.strip_prefix("/bucket/?") {
            // (a service that speaks S3: the listing of what is under `models/one/`, in two pages)
            if !auth || !query.contains("prefix=models%2Fone%2F") {
                return reply(&mut s, "403 Forbidden", "", b"<Error><Code>AccessDenied</Code></Error>");
            }
            let second = query.contains("continuation-token=two");
            let half = mock.files.len() / 2;
            let page = if second { &mock.files[half..] } else { &mock.files[..half] };
            let keys: String = page.iter().map(|(n, b)| format!("<Contents><Key>models/one/{n}</Key><Size>{}</Size></Contents>", b.len())).collect();
            let more = if second { "" } else { "<IsTruncated>true</IsTruncated><NextContinuationToken>two</NextContinuationToken>" };
            reply(&mut s, "200 OK", "", format!("<ListBucketResult>{keys}{more}</ListBucketResult>").as_bytes());
        } else if let Some(name) = path.strip_prefix("/whole/") {
            // (a web server that answers a range with the whole file)
            let b = find(name.split('?').next().unwrap());
            reply(&mut s, if b.is_some() { "200 OK" } else { "404 Not Found" }, "", &b.unwrap_or_default());
        } else if let Some(name) =
            // (and a server of Glyd's that shares its model's files, under a key)
            ["/store/", "/bucket/models/one/"].iter().find_map(|p| path.strip_prefix(p))
        {
            let Some(mut b) = find(name.split('?').next().unwrap()) else { return reply(&mut s, "404 Not Found", "", b"") };
            if auth == path.starts_with("/store/") {
                return reply(&mut s, "400 Bad Request", "", b"the storage got the token, or the bucket no signature");
            }
            let from = range.as_deref().and_then(|r| r.strip_prefix("bytes=")?.split_once('-')?.0.parse::<usize>().ok());
            if from.is_some_and(|a| a >= b.len()) {
                return reply(&mut s, "416 Range Not Satisfiable", "", b"");
            }
            if *mock.corrupt.lock().unwrap() && name == "model.safetensors" {
                b[10] ^= 1;
            }
            // (a held range waits for `open`; 30 s at most, after which it is answered and a test that waits on it fails rather than hangs)
            if let Some(a) = range.as_deref().and_then(|r| r.strip_prefix("bytes=")).and_then(|r| r.split_once('-')).and_then(|(a, _)| a.parse::<usize>().ok())
            {
                let (held, opened) = &*mock.hold;
                drop(opened.wait_timeout_while(held.lock().unwrap(), Duration::from_secs(30), |h| h.is_some_and(|at| a >= at)).unwrap());
            }
            let slow = *mock.slow.lock().unwrap();
            if slow > 0 && range.as_deref() != Some("bytes=0-0") {
                std::thread::sleep(Duration::from_millis(slow));
            }
            match range.as_deref().and_then(|r| r.strip_prefix("bytes=")).and_then(|r| r.split_once('-')) {
                Some((a, e)) => {
                    let (a, e): (usize, usize) = (a.parse().unwrap(), e.parse::<usize>().unwrap().min(b.len() - 1));
                    let (held, opened) = &*mock.hold;
                    let Some(at) = held.lock().unwrap().filter(|at| a < *at && *at <= e) else {
                        return reply(&mut s, "206 Partial Content", &format!("Content-Range: bytes {a}-{e}/{}\r\n", b.len()), &b[a..=e]);
                    };
                    // (the held byte is within it: what is before that comes, and the rest once it is opened)
                    let _ = write!(
                        s,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {a}-{e}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        b.len(),
                        e + 1 - a
                    );
                    let _ = s.write_all(&b[a..at]);
                    drop(opened.wait_timeout_while(held.lock().unwrap(), Duration::from_secs(30), |h| h.is_some()).unwrap());
                    let _ = s.write_all(&b[at..=e]);
                }
                None => reply(&mut s, "200 OK", "", &b),
            }
        } else {
            reply(&mut s, "404 Not Found", "", b"");
        }
    }

    /// A revision is a commit, a branch or a tag: nothing else is asked for or becomes a path, and a name with a `/` is asked for and kept whole.
    #[test]
    fn a_revision_is_a_commit_a_branch_or_a_tag() {
        let (m, hub, dir) = mock();
        let at = dir.join("models--org--model");
        let commit = "c".repeat(40);
        let main = hub.list("org/model", "main").unwrap();
        m.log.lock().unwrap().clear();
        let mut wrong = Vec::new();
        for bad in ["../x", "/x", "a//b", "-x", "a/./b", "a/-b", "a/", "", "..", "a b", "a?b", "a%2Fb", "a\\b", "é", "main\n"] {
            if hub.list("org/model", bad).is_ok() || hub.text("org/model", bad, "config.json").is_ok() || !m.log.lock().unwrap().is_empty() {
                wrong.push(format!("{bad:?} is asked for: {:?}", m.log.lock().unwrap().iter().map(|l| &l.0).collect::<Vec<_>>()));
                m.log.lock().unwrap().clear();
            }
            if hub.pin(&Remote { revision: bad.into(), ..main.clone() }).is_ok() {
                wrong.push(format!("{bad:?} is pinned"));
            }
            for made in [at.join("x"), at.join("refs/a"), at.join("refs/-x")] {
                if made.exists() {
                    wrong.push(format!("{bad:?} made {}", made.display()));
                    let _ = if made.is_dir() { std::fs::remove_dir_all(&made) } else { std::fs::remove_file(&made) };
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        for good in ["main", "v1.0", "refs/pr/1"] {
            let remote = hub.list("org/model", good).unwrap_or_else(|e| panic!("{good}: {e}"));
            assert_eq!((&*remote.revision, &*remote.commit), (good, &*commit));
            hub.pin(&remote).unwrap_or_else(|e| panic!("{good}: {e}"));
            assert_eq!(std::fs::read_to_string(at.join("refs").join(good)).unwrap(), commit);
        }
        // (a commit is no name: it has no file under refs/)
        hub.pin(&hub.list("org/model", &commit).unwrap()).unwrap();
        assert!(!at.join("refs").join(&commit).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Held by each test that has the Hub refuse for a while, or asks nothing while it does: that is one word for the whole process (`busy`).
    pub(crate) static REFUSING: Mutex<()> = Mutex::new(());

    pub(crate) fn mock() -> (Mock, Hub, PathBuf) {
        let files = vec![
            ("config.json".to_string(), b"{\"a\": 1}".to_vec()),
            ("model.safetensors".to_string(), bytes_of(1, 10_000)),
            ("sub/tokenizer.json".to_string(), bytes_of(2, 900)),
        ];
        mock_with(files)
    }

    /// A port that is this test's at both addresses that `localhost` may stand for: 127.0.0.1 and, where the computer has it, [::1]. The two have ports of their own, so
    /// another server at [::1] (a test beside this one has one that answers 404 to everything) may have this one's number, and then gets what is sent to `localhost`.
    fn both_of_localhost() -> (TcpListener, u16, Option<TcpListener>) {
        loop {
            let four = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = four.local_addr().unwrap().port();
            match TcpListener::bind(("::1", port)) {
                Ok(six) => return (four, port, Some(six)),
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {}
                Err(_) => return (four, port, None),
            }
        }
    }

    /// The Hub in miniature with these files as the repo org/model's, a file of it asked for in ranges of 1,024 bytes.
    pub(crate) fn mock_with(files: Vec<(String, Vec<u8>)>) -> (Mock, Hub, PathBuf) {
        mock_in(files, 1024)
    }

    /// The same, in ranges of `range` bytes. Each is a connection of its own here, whose port the system keeps for minutes after it: a file of many MiB is asked for in large ones, or
    /// Windows, which has 16,384 ports for them, runs out.
    pub(crate) fn mock_in(files: Vec<(String, Vec<u8>)>, range: u64) -> (Mock, Hub, PathBuf) {
        let (listener, port, six) = both_of_localhost();
        let m = Mock {
            port,
            log: Arc::new(Mutex::new(Vec::new())),
            files: Arc::new(files),
            corrupt: Arc::new(Mutex::new(false)),
            slow: Arc::new(Mutex::new(0)),
            hold: Arc::new((Mutex::new(None), std::sync::Condvar::new())),
            about: Arc::new(Mutex::new(String::new())),
            closed: Arc::new(Mutex::new(false)),
            instead: Arc::new(Mutex::new(None)),
        };
        let (log, files, corrupt, slow, hold) = (m.log.clone(), m.files.clone(), m.corrupt.clone(), m.slow.clone(), m.hold.clone());
        let (about, closed, instead) = (m.about.clone(), m.closed.clone(), m.instead.clone());
        let (tx, came) = std::sync::mpsc::channel();
        for l in std::iter::once(listener).chain(six) {
            let tx = tx.clone();
            std::thread::spawn(move || l.incoming().flatten().try_for_each(|s| tx.send(s)));
        }
        std::thread::spawn(move || {
            for s in came {
                let mm = Mock {
                    port,
                    log: log.clone(),
                    files: files.clone(),
                    corrupt: corrupt.clone(),
                    slow: slow.clone(),
                    hold: hold.clone(),
                    about: about.clone(),
                    closed: closed.clone(),
                    instead: instead.clone(),
                };
                std::thread::spawn(move || serve(&mm, s));
            }
        });
        let dir = std::env::temp_dir().join(format!("glyd-engine-hub-{}-{port}", std::process::id()));
        let hub = Hub::new(&format!("http://127.0.0.1:{port}"), Some("secret".to_string()), dir.clone(), range, 4);
        (m, hub, dir)
    }

    /// Where the Hub refuses for a while (429) it is said with its time, and so that a person knows what to do; the process knows it until that time is over.
    #[test]
    fn a_hub_that_takes_no_more_requests_says_for_how_long() {
        let _one = REFUSING.lock().unwrap_or_else(|e| e.into_inner());
        let (m, hub, dir) = mock();
        *m.instead.lock().unwrap() = Some(("429 Too Many Requests", "RateLimit: \"api\";r=0;t=171\r\n"));
        let remote = Remote {
            repo: "org/model".into(),
            revision: "main".into(),
            commit: "c".repeat(40),
            files: Vec::new(),
            dtypes: Vec::new(),
            license: Default::default(),
            gated: None,
        };
        let e = Entry { blob: "b".into(), ..Entry::new("model.safetensors", 10_000) };
        for e in
            [hub.list("org/model", "main").unwrap_err(), hub.text("org/model", "main", "config.json").unwrap_err(), hub.prefix(&remote, &e, 8).unwrap_err()]
        {
            assert!(matches!(e, HubError::Busy(171)), "{e}");
            assert_eq!((e.to_string().as_str(), e.fix()), ("it takes no more requests from this connection for about 3 minutes", "Run this again then"));
        }
        assert!(busy().is_some_and(|s| (100..=171).contains(&s)));
        // (no time, one that makes no sense, and the older header)
        for (headers, s) in [("", 300), ("RateLimit: \"api\";r=0;t=99999\r\n", 300), ("Retry-After: 20\r\n", 20)] {
            *m.instead.lock().unwrap() = Some(("429 Too Many Requests", headers));
            assert!(matches!(hub.list("org/model", "main"), Err(HubError::Busy(n)) if n == s), "{headers}");
        }
        assert_eq!(
            (no_more(20), no_more(61)),
            ("takes no more requests from this connection for about a minute".into(), "takes no more requests from this connection for about 2 minutes".into())
        );
        REFUSES.store(now() - 1, Ordering::Relaxed);
        assert_eq!(busy(), None);
        *m.instead.lock().unwrap() = None;
        assert!(hub.list("org/model", "main").is_ok());
        // (nothing was put there)
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What the connection brings is told from the beginning of the file, read and thrown away: nothing of it is kept, of a large file no more than RATE_MOST is asked
    /// for, and a file that the Hub does not give has no rate.
    #[test]
    fn the_rate_of_the_connection_is_seen_and_nothing_is_kept() {
        let (m, hub, dir) = mock_with(vec![("model.safetensors".to_string(), bytes_of(1, 4 << 20))]);
        let remote = hub.list("org/model", "main").unwrap();
        let e = remote.files.iter().find(|e| e.path == "model.safetensors").unwrap();
        for (size, most) in [(e.size, e.size), (20_000_000_000, RATE_MOST)] {
            m.log.lock().unwrap().clear();
            let rate = hub.rate(&remote, &Entry { size, ..e.clone() }, Duration::from_millis(200)).unwrap();
            assert!(rate > 1e5, "{rate}");
            let asked: Vec<(u64, u64)> = (m.log.lock().unwrap().iter().filter(|(path, ..)| path.starts_with("/store/")))
                .filter_map(|(_, range, _)| range.as_deref()?.strip_prefix("bytes=")?.split_once('-').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())))
                .filter(|r| *r != (0, 0))
                .collect();
            assert_eq!((asked.len(), asked.iter().map(|(a, b)| b + 1 - a).sum::<u64>()), (4, most), "{asked:?}");
        }
        let gone = Entry { path: "not-there.safetensors".to_string(), ..e.clone() };
        assert_eq!(hub.rate(&remote, &gone, Duration::from_millis(200)), None);
        assert!(!dir.exists() || std::fs::read_dir(&dir).unwrap().next().is_none(), "{}", dir.display());
    }

    /// With no port left on this computer a request is made again, four times at most and later each time; it ends at once where the download was stopped, and any other failure is not
    /// waited on.
    #[test]
    fn a_request_waits_while_no_port_is_left() {
        use std::io::{Error, ErrorKind};
        let run = |fails: usize, stop: bool, e: &dyn Fn() -> Error| {
            let (asked, naps) = (std::cell::Cell::new(0), std::cell::RefCell::new(Vec::new()));
            let r = patient(&|| stop, &|d| naps.borrow_mut().push(d.as_secs()), || {
                asked.set(asked.get() + 1);
                if asked.get() > fails {
                    Ok(())
                } else {
                    Err(ureq::Error::Io(e()))
                }
            });
            (r.is_ok(), asked.get(), naps.into_inner())
        };
        // (as each system says it: Windows' 10048, Linux' 99, a Mac's 49)
        let said = if cfg!(windows) {
            10048
        } else if cfg!(target_os = "macos") {
            49
        } else {
            99
        };
        let no_port = || Error::from_raw_os_error(said);
        assert_eq!(run(0, false, &no_port), (true, 1, vec![]));
        assert_eq!(run(2, false, &no_port), (true, 3, vec![1, 2]));
        assert_eq!(run(9, false, &no_port), (false, 5, vec![1, 2, 4, 8]));
        assert_eq!(run(9, true, &no_port), (false, 1, vec![]));
        assert_eq!(run(9, false, &|| ErrorKind::ConnectionRefused.into()), (false, 1, vec![]));
    }

    /// Nobody else can listen where `localhost` leads with this server's port.
    #[test]
    fn the_miniature_hub_has_its_port_at_both_addresses_of_localhost() {
        let (m, hub, dir) = mock();
        for at in ["127.0.0.1", "::1"] {
            assert!(TcpListener::bind((at, m.port)).is_err(), "{at}");
        }
        let remote = hub.list("org/model", "main").unwrap();
        hub.fetch(&remote, &wanted(&remote), &|_, _| {}).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #1316: what a download makes loses only the group's and others' write, never gains a
    /// right: as made under umask 002 a file 0664 -> 0644 and a folder 0775 -> 0755; under 077
    /// they stay 0600 and 0700, under 027 0640 and 0750. (Each case starts from the mode that umask
    /// gives, set here: the process's umask is not changed, as other tests run beside this one.)
    /// The folders `own_dirs` makes lose the same, and a folder that was there keeps its mode.
    #[cfg(unix)]
    #[test]
    fn a_download_takes_only_the_write_of_others_from_what_it_makes() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("glyd-engine-own-dirs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir(&root).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let set = |p: &Path, m: u32| std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        for (made_file, made_folder, file, folder) in [(0o664, 0o775, 0o644, 0o755), (0o600, 0o700, 0o600, 0o700), (0o640, 0o750, 0o640, 0o750)] {
            let dir = root.join(format!("f{made_file:o}"));
            std::fs::create_dir(&dir).unwrap();
            let path = dir.join("f");
            let made = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
            set(&path, made_file);
            without_others_write(&made).unwrap();
            set(&dir, made_folder);
            without_others_write(&std::fs::File::open(&dir).unwrap()).unwrap();
            assert_eq!((mode(&path), mode(&dir)), (file, folder), "made {made_file:o} {made_folder:o}");
        }
        set(&root, 0o775);
        own_dirs(&root.join("a/b")).unwrap();
        assert_eq!(mode(&root), 0o775, "a folder that was there keeps its mode");
        assert_eq!(mode(&root.join("a")) & 0o022, 0);
        assert_eq!(mode(&root.join("a/b")) & 0o022, 0);
        set(&root.join("a"), 0o775);
        own_dirs(&root.join("a/b/c")).unwrap();
        assert_eq!(mode(&root.join("a")), 0o775);
        assert_eq!(mode(&root.join("a/b/c")) & 0o022, 0);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_repo_listed_downloaded_resumed_and_checked() {
        let (m, hub, dir) = mock();
        let remote = hub.list("org/model", "main").unwrap();
        assert_eq!(remote.commit, "c".repeat(40));
        assert_eq!(remote.dtypes, vec![("BF16".to_string(), 1000)]);
        let big = remote.files.iter().find(|e| e.path == "model.safetensors").unwrap();
        assert_eq!((big.size, big.blob.len(), big.sha256.is_some()), (10_000, 64, true));
        let want = wanted(&remote);
        assert_eq!(want.iter().map(|e| e.path.as_str()).collect::<Vec<_>>(), ["config.json", "model.safetensors"], "a file in a folder is not read");
        assert_eq!(hub.missing(&remote, &want), 8 + 10_000);
        let seen = Mutex::new(Vec::new());
        let snap = hub.fetch(&remote, &want, &|d, t| seen.lock().unwrap().push((d, t))).unwrap();
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), m.files[1].1);
        assert_eq!(std::fs::read(snap.join("config.json")).unwrap(), b"{\"a\": 1}");
        // (a symbolic link; on Windows a hard link)
        #[cfg(unix)]
        assert!(std::fs::symlink_metadata(snap.join("config.json")).unwrap().file_type().is_symlink());
        assert_eq!(seen.lock().unwrap().last().copied(), Some((10_008, 10_008)));
        // (#1316: what the download makes is writable by nobody else, whatever the umask)
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            let repo = dir.join("models--org--model");
            for p in [snap.join("model.safetensors"), snap.join("config.json"), repo.clone(), repo.join("blobs"), repo.join("snapshots"), snap.clone()] {
                assert_eq!(mode(&p) & 0o022, 0, "{}", p.display());
            }
        }
        assert_eq!(hub.missing(&remote, &want), 0);
        assert!(!dir.join("models--org--model").join("refs").join("main").exists(), "the name points at the commit only once pinned");
        hub.pin(&remote).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("models--org--model").join("refs").join("main")).unwrap(), "c".repeat(40));
        {
            let log = m.log.lock().unwrap();
            // the token went to the Hub's host and not to the storage; the file came as ranges
            assert!(log.iter().filter(|(p, _, _)| p.starts_with("/store/")).all(|(_, _, auth)| !auth));
            assert!(log.iter().filter(|(p, _, _)| p.starts_with("/api/") || p.contains("/resolve/")).all(|(_, _, auth)| *auth));
            assert_eq!(
                log.iter()
                    .filter(|(p, r, _)| p == "/store/model.safetensors"
                        && r.as_ref().is_some_and(|r| r.starts_with("bytes="))
                        && r.as_deref() != Some("bytes=0-0"))
                    .count(),
                10
            );
        }
        // a second fetch asks for nothing
        let n = m.log.lock().unwrap().len();
        hub.fetch(&remote, &want, &|_, _| {}).unwrap();
        assert_eq!(m.log.lock().unwrap().len(), n);
        std::fs::remove_dir_all(&dir).unwrap();
        // a download that stopped: 4 of the 10 ranges there, the others asked for
        let blobs = dir.join("models--org--model").join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let part = blobs.join(format!("{}.incomplete", big.blob));
        let mut data = vec![0u8; 10_000];
        let mut map = Vec::new();
        for i in [0usize, 1, 2, 3] {
            data[i * 1024..(i + 1) * 1024].copy_from_slice(&m.files[1].1[i * 1024..(i + 1) * 1024]);
            map.extend((i as u32).to_le_bytes());
        }
        std::fs::write(&part, &data).unwrap();
        std::fs::write(blobs.join(format!("{}.ranges", big.blob)), &map).unwrap();
        let one = std::slice::from_ref(big);
        assert_eq!(hub.missing(&remote, one), 10_000 - 4 * 1024);
        // (the last range is a short one, one that is written down twice is one, and a file whose ranges are all here is not there before it was checked)
        let noted = |which: &[u32]| {
            std::fs::write(blobs.join(format!("{}.ranges", big.blob)), which.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            hub.missing(&remote, one)
        };
        assert_eq!([noted(&[9]), noted(&[9, 9, 77]), noted(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])], [9 * 1024, 9 * 1024, 1]);
        std::fs::write(blobs.join(format!("{}.ranges", big.blob)), &map).unwrap();
        m.log.lock().unwrap().clear();
        let snap = hub.fetch(&remote, std::slice::from_ref(big), &|_, _| {}).unwrap();
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), m.files[1].1);
        let asked: Vec<String> = m
            .log
            .lock()
            .unwrap()
            .iter()
            .filter(|(p, _, _)| p == "/store/model.safetensors")
            .filter_map(|(_, r, _)| r.clone())
            .filter(|r| r != "bytes=0-0")
            .collect();
        assert_eq!(asked.len(), 6, "{asked:?}");
        assert!(
            asked.iter().all(|r| !r.starts_with("bytes=0-") && !r.starts_with("bytes=1024-") && !r.starts_with("bytes=2048-") && !r.starts_with("bytes=3072-")),
            "{asked:?}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
        // a file that does not match its checksum is not kept
        *m.corrupt.lock().unwrap() = true;
        let e = hub.fetch(&remote, std::slice::from_ref(big), &|_, _| {}).unwrap_err();
        assert!(e.to_string().contains("checksum"), "{e}");
        assert!(!dir.join("models--org--model").join("blobs").join(&big.blob).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #563: a download told to stop (the service's pull whose client left) ends at once with `STOPPED`, keeps the ranges it fetched in the file's part, and the
    /// next download asks only for the others.
    #[test]
    fn a_download_told_to_stop_ends_and_the_next_goes_on_from_where_it_stopped() {
        // 100 ranges of 1,024 bytes: more than the 3 answered and the most workers a download runs (64) together, so that some are never asked for
        // however its workers are timed
        let (m, hub, dir) = mock_with(vec![("model.safetensors".to_string(), bytes_of(1, 100 * 1024))]);
        let stop = Arc::new(AtomicBool::new(false));
        let hub = hub.stop_on(stop.clone());
        let remote = hub.list("org/model", "main").unwrap();
        let big = remote.files.iter().find(|e| e.path == "model.safetensors").unwrap().clone();
        let ranges =
            || m.log.lock().unwrap().iter().filter(|(p, r, _)| p == "/store/model.safetensors" && r.as_deref().is_some_and(|r| r != "bytes=0-0")).count();
        // the storage answers the first 3 ranges and holds the others until the download is told to stop, which is once the 3 are in: the ranges held
        // when it stops are cut short, and the ones not yet asked for are not asked for (no clock: the stop waits on the bytes, the held ranges on the stop)
        m.hold_from(3 * 1024);
        let e = hub
            .fetch(&remote, std::slice::from_ref(&big), &|done, _| {
                if done >= 3 * 1024 {
                    stop.store(true, Ordering::SeqCst);
                    m.open();
                }
            })
            .unwrap_err();
        assert!(e.to_string() == STOPPED, "{e}");
        let asked = ranges();
        assert!(asked < 100, "{asked} of the 100 ranges asked for: the download did not stop");
        std::thread::sleep(Duration::from_millis(400));
        assert_eq!(ranges(), asked, "nothing is asked for once it stopped");
        let blobs = dir.join("models--org--model").join("blobs");
        let kept = std::fs::metadata(blobs.join(format!("{}.ranges", big.blob))).unwrap().len() as usize / 4;
        assert!(blobs.join(format!("{}.incomplete", big.blob)).exists() && kept == 3, "{kept} ranges kept");
        let note = blobs.join(format!("{}.{NOTE}", big.blob));
        assert_eq!(std::fs::read_to_string(&note).unwrap(), "model.safetensors", "which file it is");
        assert_eq!(hub.missing(&remote, std::slice::from_ref(&big)), 97 * 1024, "what is still to come is what the next download asks for");
        // the next download (not told to stop) asks for the ranges that are not kept, and the file is whole
        stop.store(false, Ordering::SeqCst);
        m.log.lock().unwrap().clear();
        let snap = hub.fetch(&remote, std::slice::from_ref(&big), &|_, _| {}).unwrap();
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), m.files[0].1);
        assert_eq!((ranges(), hub.here()), (100 - kept, kept as u64 * 1024));
        assert!(!note.exists());
        // and one told to stop before it begins asks for nothing
        std::fs::remove_dir_all(&dir).unwrap();
        stop.store(true, Ordering::SeqCst);
        m.log.lock().unwrap().clear();
        assert!(hub.fetch(&remote, std::slice::from_ref(&big), &|_, _| {}).is_err_and(|e| e.to_string() == STOPPED));
        assert_eq!(ranges(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A download that is stopped in the middle of its ranges goes on within them, by the note of the pieces that came: of a small model every range is in the middle at once. The note is
    /// not believed blindly: the file is held to its checksum, and where it is not that, all begins anew.
    #[test]
    fn a_download_goes_on_within_a_range() {
        const MIB: usize = 1 << 20;
        let whole = bytes_of(1, 10 * MIB);
        let (m, hub, dir) = mock_in(vec![("model.safetensors".to_string(), whole.clone())], 4 * MIB as u64);
        let stop = Arc::new(AtomicBool::new(false));
        let hub = hub.stop_on(stop.clone());
        let remote = hub.list("org/model", "main").unwrap();
        let big = remote.files[0].clone();
        let blobs = dir.join("models--org--model").join("blobs");
        let beside = |x: &str| blobs.join(format!("{}.{x}", big.blob));
        let asked = || -> Vec<usize> {
            let log = std::mem::take(&mut *m.log.lock().unwrap());
            let mut of: Vec<usize> = log
                .iter()
                .filter(|(p, ..)| p == "/store/model.safetensors")
                .filter_map(|(_, r, _)| r.as_deref()?.strip_prefix("bytes=")?.split_once('-')?.0.parse().ok())
                .collect();
            of.sort_unstable();
            of
        };
        // (of the three ranges the first comes whole, of the second one half, and nothing of the third)
        m.hold_from(6 * MIB);
        let e = hub.fetch(&remote, std::slice::from_ref(&big), &|done, _| {
            if done >= 6 * MIB as u64 && !stop.swap(true, Ordering::SeqCst) {
                m.open();
            }
        });
        assert!(e.is_err_and(|e| e.to_string() == STOPPED));
        let come = come(&beside("incomplete"), 10 * MIB as u64, 4 * MIB as u64);
        assert_eq!(come[0].0, 0);
        assert!(come[0].1 >= 6 * MIB as u64 && come[0].1 < 10 * MIB as u64, "{come:?}");
        asked();
        stop.store(false, Ordering::SeqCst);
        let snap = hub.fetch(&remote, std::slice::from_ref(&big), &|_, _| {}).unwrap();
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), whole);
        let again = asked();
        assert!(!again.contains(&(4 * MIB)) && again.iter().any(|a| *a == come[0].1 as usize), "{again:?} after {come:?}");
        assert_eq!((hub.here(), hub.copied()), (come.iter().map(|(a, b)| b - a).sum(), 0));
        assert!(["incomplete", "ranges", PIECES, NOTE].iter().all(|x| !beside(x).exists()));

        // a note that is wrong, one that says what cannot be, and one that was cut short in its writing
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::File::create(beside("incomplete")).unwrap().set_len(big.size).unwrap();
        let note = |spans: &[(u64, u64)]| spans.iter().flat_map(|(a, b)| [a.to_le_bytes(), b.to_le_bytes()].concat()).collect::<Vec<u8>>();
        std::fs::write(beside(PIECES), note(&[(0, MIB as u64)])).unwrap();
        assert!(hub.fetch(&remote, std::slice::from_ref(&big), &|_, _| {}).unwrap_err().to_string().contains("checksum"));
        assert!(["incomplete", "ranges", PIECES, NOTE].iter().all(|x| !beside(x).exists()), "it begins anew");
        assert!(hub.fetch(&remote, std::slice::from_ref(&big), &|_, _| {}).is_ok());
        let mut cut = note(&[(5, 9), (9, 12), (7, 10), (20, 20), (30, 25), (3, u64::MAX), (40, 100)]);
        cut.extend([1, 2, 3]);
        std::fs::write(beside(PIECES), cut).unwrap();
        assert_eq!(pieces_in(&beside(PIECES), 100), [(5, 12), (40, 100)]);
        assert_eq!(pieces_in(&blobs.join("none"), 100), []);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A connection over the system's route that fails (here an agent that takes IPv6 addresses alone, which the mock's IPv4 ones are not: it reaches nothing, as an IPv6 path that resets or hangs
    /// does): the request is made again over IPv4, the download comes through whole, and IPv4 is the way from then on.
    #[test]
    fn a_failed_ipv6_request_is_made_again_over_ipv4_and_ipv4_stays() {
        let (m, mut hub, dir) = mock();
        hub.agent = crate::net::Client::new(|b| b.ip_family(ureq::config::IpFamily::Ipv6Only).http_status_as_error(false).max_redirects(0));
        assert!(!hub.v4.load(Ordering::Relaxed));
        let remote = hub.list("org/model", "main").unwrap();
        assert!(hub.v4.load(Ordering::Relaxed), "a request that failed over the system's route and worked over IPv4 makes IPv4 the way");
        let want = wanted(&remote);
        let snap = hub.fetch(&remote, &want, &|_, _| {}).unwrap();
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), m.files[1].1);
        assert_eq!(std::fs::read(snap.join("config.json")).unwrap(), b"{\"a\": 1}");
        // a Hub that is not told IPv4 and finds both ways closed has the first way's error, and no way chosen
        let dead = Hub::new("http://127.0.0.1:1", None, dir.clone(), 1024, 2);
        assert!(matches!(dead.list("org/model", "main"), Err(HubError::Network(_))));
        assert!(!dead.v4.load(Ordering::Relaxed));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A Hub told to use IPv4 (GLYD_IPV4=1) never goes by IPv6: a server that is reachable at an IPv6 address alone (one that answers 404 to everything) is answered by the Hub that is not told, and is not reached by the
    /// Hub that is. (A computer without an IPv6 loopback has nothing to test.)
    #[test]
    fn a_hub_told_to_use_ipv4_does_not_try_ipv6() {
        let Ok(listener) = TcpListener::bind("[::1]:0") else { return };
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for mut s in listener.incoming().flatten() {
                let mut r = BufReader::new(crate::os::another(&s).unwrap());
                let mut h = String::new();
                while r.read_line(&mut h).is_ok_and(|n| n > 2) {
                    h.clear();
                }
                let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        });
        let dir = std::env::temp_dir().join(format!("glyd-engine-hub-v6-{}-{port}", std::process::id()));
        let endpoint = format!("http://[::1]:{port}");
        let open = Hub::new(&endpoint, None, dir.clone(), 1024, 2);
        assert!(matches!(open.list("org/model", "main"), Err(HubError::Denied(404))));
        assert!(!open.v4.load(Ordering::Relaxed), "an answer, even a 404, is no failure");
        let forced = Hub::new(&endpoint, None, dir, 1024, 2);
        forced.v4.store(true, Ordering::Relaxed);
        assert!(matches!(forced.list("org/model", "main"), Err(HubError::Network(_))));
    }

    /// #243: the Hub's listing says the repo's license and how it is gated, and a download takes its model card and license files with the weights; a
    /// gated repo whose files the token cannot reach is told by `reach` before anything is fetched (401 without a token, 403 with one), and `about` says
    /// it is gated where a file was refused.
    #[test]
    fn the_listing_says_the_license_and_the_gate_and_a_download_takes_the_license_files() {
        let files = vec![
            ("config.json".to_string(), b"{\"a\": 1}".to_vec()),
            ("model.safetensors".to_string(), bytes_of(1, 5000)),
            ("LICENSE".to_string(), b"the terms".to_vec()),
            ("USE_POLICY.md".to_string(), b"the policy".to_vec()),
            ("README.md".to_string(), b"---\nlicense: llama3.2\n---\n".to_vec()),
            ("original/LICENSE".to_string(), b"a copy".to_vec()),
            ("notes.md".to_string(), b"not read".to_vec()),
        ];
        let (m, hub, dir) = mock_with(files);
        let remote = hub.list("org/model", "main").unwrap();
        assert_eq!((remote.license.named(), remote.gated.as_deref()), (None, None), "a repo whose card states nothing, not gated");
        *m.about.lock().unwrap() = r#","gated":"manual","cardData":{"license":"llama3.2"},"tags":["license:llama3.2"]"#.to_string();
        let remote = hub.list("org/model", "main").unwrap();
        assert_eq!((remote.license.named(), remote.gated.as_deref()), (Some("llama3.2"), Some("manual")));
        let want: Vec<String> = wanted(&remote).into_iter().map(|e| e.path).collect();
        assert_eq!(want, ["config.json", "model.safetensors", "LICENSE", "USE_POLICY.md", "README.md"]);
        assert_eq!(card_files(&remote).into_iter().map(|e| e.path).collect::<Vec<_>>(), ["LICENSE", "USE_POLICY.md", "README.md"]);
        // the token here has access: the files come
        assert!(hub.reach(&remote).is_ok());
        let snap = hub.fetch(&remote, &wanted(&remote), &|_, _| {}).unwrap();
        assert_eq!(std::fs::read_to_string(snap.join("USE_POLICY.md")).unwrap(), "the policy");
        assert_eq!(crate::license::License::from_card(&std::fs::read_to_string(snap.join("README.md")).unwrap()).named(), Some("llama3.2"));
        // the gate closed to this token: refused before a download, 403 with the token and 401 without; `about` says it is gated
        *m.closed.lock().unwrap() = true;
        assert!(matches!(hub.reach(&remote), Err(HubError::Denied(403))));
        let anon = Hub::new(hub.endpoint(), None, dir.clone(), 1024, 2);
        assert!(matches!(anon.reach(&remote), Err(HubError::Denied(401))));
        assert!(matches!(anon.text("org/model", &remote.commit, "config.json"), Err(HubError::Denied(401))));
        let (gate, license) = anon.about("org/model").unwrap();
        assert_eq!((gate.as_deref(), license.said()), (Some("manual"), "llama3.2"));
        assert!(matches!(anon.about("org/other"), Err(HubError::Denied(404))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_repo_that_is_not_there() {
        let (_m, hub, dir) = mock();
        assert!(matches!(hub.list("org/other", "main"), Err(HubError::Denied(404))));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(Hub::new("http://127.0.0.1:1", None, dir.clone(), 1024, 2).list("org/model", "main"), Err(HubError::Network(_))));
    }

    #[test]
    fn urls_and_the_cache() {
        assert_eq!(host_of("https://cas.example.com/a/b?c=d"), "cas.example.com");
        assert_eq!(join("https://huggingface.co/org/m/resolve/x/f", "/api/resolve-cache/x"), "https://huggingface.co/api/resolve-cache/x");
        assert_eq!(join("https://huggingface.co/org/m/resolve/x/f", "https://cdn.example.com/y?z=1"), "https://cdn.example.com/y?z=1");
        assert_eq!(join("https://h.co/a/b/c", "d"), "https://h.co/a/b/d");
        if cfg!(any(target_os = "linux", windows)) {
            assert!(disk_free(&std::env::temp_dir()).unwrap() > 1 << 20);
        }
    }

    /// A folder of the Hub's cache that is there and lacks a file: offline the refusal names the file and the command that fetches it, and says nothing of
    /// what the Hub has. A whole one lacks none, whatever it keeps that a run does not read.
    #[test]
    fn a_cached_folder_that_lacks_a_file_is_refused_offline_by_the_files_name() {
        const REPO: &str = "org/small";
        let d = std::env::temp_dir().join(format!("glyd-hub-lacking-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let said = |gone: &str| {
            assert_eq!(lacking(&d, REPO).as_deref(), Some(gone));
            let (what, fix) = offline_refusal_in(&d, REPO, "--offline");
            assert!(what.starts_with(&format!("org/small isn't fully downloaded: {gone} is missing in ")), "{what}");
            assert!(fix.starts_with("To download the rest: glyd pull org/small (--offline keeps this command off the network). Or"), "{fix}");
            // (the server of a model that a service starts: nobody set that)
            let (what, fix) = offline_refusal_in(&d, REPO, "HF_HUB_OFFLINE");
            assert!(!format!("{what} {fix}").contains("OFFLINE") && fix.starts_with("To download the rest: glyd pull org/small. Or"), "{what} {fix}");
        };
        assert_eq!(lacking(&d, REPO), None);
        assert!(offline_refusal_in(&d, REPO, "--offline").0.contains("org/small is not on this computer"));
        // (one of a repo's GGUF files, by its quantization: the words are the repo's, and the command names the file that was asked for)
        let (what, fix) = offline_refusal_in(&d, "org/g:Q4_K_M", "--offline");
        assert!(
            what.starts_with("org/g:Q4_K_M is not on this computer") && fix.contains("run glyd pull org/g:Q4_K_M, then copy its folder models--org--g from"),
            "{what} {fix}"
        );
        std::fs::create_dir_all(repo_folder(&d, "org/g").join("blobs")).unwrap();
        let (what, fix) = offline_refusal_in(&d, "org/g:Q4_K_M", "--offline");
        assert!(
            what.starts_with("org/g:Q4_K_M isn't fully downloaded: ") && fix.starts_with("To download the rest: glyd pull org/g:Q4_K_M (--offline"),
            "{what} {fix}"
        );
        let folder = repo_folder(&d, REPO);
        std::fs::create_dir_all(folder.join("refs")).unwrap();
        said("refs/main");
        std::fs::write(folder.join("refs/main"), "abc\n").unwrap();
        said("snapshots/abc");
        let snap = folder.join("snapshots/abc");
        std::fs::create_dir_all(&snap).unwrap();
        said("snapshots/abc/config.json");
        std::fs::write(snap.join("config.json"), "{}").unwrap();
        said(".safetensors file in snapshots/abc");
        // (a shard in a folder is left out of a download where no tensor of it is read)
        let index = r#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors", "c": "tower/model.safetensors"}}"#;
        std::fs::write(snap.join("model.safetensors.index.json"), index).unwrap();
        std::fs::write(snap.join("model-00001-of-00002.safetensors"), "1").unwrap();
        said("snapshots/abc/model-00002-of-00002.safetensors");
        std::fs::write(snap.join("model-00002-of-00002.safetensors"), "2").unwrap();
        assert_eq!(lacking(&d, REPO), None);
        // (a link whose bytes are gone; one that no run reads is no loss)
        #[cfg(unix)]
        {
            for n in ["consolidated.safetensors", "README.md"] {
                std::os::unix::fs::symlink("../../blobs/gone", snap.join(n)).unwrap();
            }
            assert_eq!(lacking(&d, REPO), None);
            std::os::unix::fs::symlink("../../blobs/gone", snap.join("tokenizer.json")).unwrap();
            said("snapshots/abc/tokenizer.json");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The Hub's cache is every program's: a model of a kind that Glyd does not load, one by a revision, one with what a stopped download of something else has left beside it, are as they
    /// were. A model is called cut off only for a file that a load would refuse it for.
    #[test]
    fn a_model_is_cut_off_only_where_a_file_surely_lacks() {
        let d = std::env::temp_dir().join(format!("glyd-hub-cut-off-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let put = |repo: &str, files: &[&str]| {
            for file in files {
                let (at, text) = file.split_once('=').unwrap_or((file, "x"));
                let at = repo_folder(&d, repo).join(at);
                std::fs::create_dir_all(at.parent().unwrap()).unwrap();
                std::fs::write(at, text).unwrap();
            }
        };
        let gone = |repo: &str| cut_off(&d, repo);
        const MAIN: &str = "refs/main=c1";
        // (what a download that was stopped, of another file or another revision, leaves for good)
        const LEFT: &str = "blobs/7f3a.incomplete";
        let index = |shards: &str| format!("snapshots/c1/model.safetensors.index.json={{\"weight_map\": {{{shards}}}}}");
        let two = index(r#""a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors", "c": "tower/model.safetensors""#);

        // ---- here, as they were
        assert_eq!(gone("org/none"), None);
        for (what, files) in [
            ("a whole one", &[MAIN, "snapshots/c1/config.json", "snapshots/c1/model.safetensors"][..]),
            (
                "GGUF files in folders, one set of them whole, and a stopped download of another",
                &[
                    MAIN,
                    LEFT,
                    "snapshots/c1/IQ2_S/m-IQ2_S-00001-of-00002.gguf",
                    "snapshots/c1/IQ2_S/m-IQ2_S-00002-of-00002.gguf",
                    "snapshots/c1/Q8_0/m-Q8_0-00001-of-00002.gguf",
                ],
            ),
            ("a GGUF file in parts in a folder, and one at the top", &[MAIN, "snapshots/c1/Q8_0/m-Q8_0-00001-of-00002.gguf", "snapshots/c1/m-Q4_K_M.gguf"]),
            ("GGUF files, one set of them whole", &[MAIN, LEFT, "snapshots/c1/m-Q8_0-00001-of-00002.gguf", "snapshots/c1/m-Q4_K_M.gguf"]),
            ("an adapter", &[MAIN, LEFT, "snapshots/c1/adapter_config.json", "snapshots/c1/adapter_model.safetensors"]),
            ("an adapter by the other name", &[MAIN, "snapshots/c1/adapter_config.json", "snapshots/c1/model.safetensors"]),
            ("weights of PyTorch's", &[MAIN, LEFT, "snapshots/c1/config.json", "snapshots/c1/pytorch_model.bin"]),
            ("a tokenizer alone", &[MAIN, LEFT, "snapshots/c1/tokenizer.json", "snapshots/c1/tokenizer_config.json"]),
            ("a tokenizer alone, by a commit", &[LEFT, "snapshots/c1/tokenizer.json"]),
            ("a config alone", &[MAIN, "snapshots/c1/config.json"]),
            ("one with its words by another name", &[MAIN, LEFT, "snapshots/c1/config.json", "snapshots/c1/model.safetensors", "snapshots/c1/tiktoken.model"]),
            ("one by a tag", &["refs/v1.0=c1", "snapshots/c1/config.json", "snapshots/c1/model.safetensors"]),
            ("one by a commit", &[LEFT, "snapshots/c1/config.json", "snapshots/c1/model.safetensors"]),
            (
                "two revisions, one of them whole",
                &["snapshots/c0/config.json", "snapshots/c0/model-00001-of-00002.safetensors", "snapshots/c1/config.json", "snapshots/c1/model.safetensors"],
            ),
            (
                "shards that count from 0",
                &[MAIN, "snapshots/c1/config.json", "snapshots/c1/model-00000-of-00002.safetensors", "snapshots/c1/model-00001-of-00002.safetensors"],
            ),
            ("weights of another program's name", &[MAIN, "snapshots/c1/pytorch_lora_weights.safetensors"]),
            ("a published pack, with its files in folders", &[MAIN, LEFT, "snapshots/c1/model/config.json", "snapshots/c1/fast/experts.safetensors"]),
        ] {
            let _ = std::fs::remove_dir_all(repo_folder(&d, "org/m"));
            put("org/m", files);
            assert_eq!(gone("org/m"), None, "{what}");
        }

        // ---- cut off
        let shard = Some("model-00002-of-00002.safetensors".to_string());
        for (what, lacks, files) in [
            // (Glyd's own first download: the name of the revision comes last, and a note of its ranges is beside the file that is coming)
            ("Glyd's, at its first file", Some("the weights".into()), vec!["blobs/a.incomplete", "blobs/a.ranges"]),
            (
                "Glyd's, at the weights",
                Some("the weights".into()),
                vec!["snapshots/c1/config.json", "snapshots/c1/LICENSE", "blobs/a.incomplete", "blobs/a.ranges"],
            ),
            (
                "Glyd's, at the second shard",
                shard.clone(),
                vec![&two, "snapshots/c1/config.json", "snapshots/c1/model-00001-of-00002.safetensors", "blobs/a.incomplete"],
            ),
            // (the hub client's: the name first)
            (
                "another program's, at the second shard",
                shard.clone(),
                vec![MAIN, &two, "snapshots/c1/config.json", "snapshots/c1/model-00001-of-00002.safetensors"],
            ),
            (
                "... with nothing left behind, and no index yet",
                shard.clone(),
                vec![MAIN, "snapshots/c1/config.json", "snapshots/c1/model-00001-of-00002.safetensors"],
            ),
            (
                "by a tag, at the second shard",
                shard.clone(),
                vec!["refs/v1.0=c1", &two, "snapshots/c1/config.json", "snapshots/c1/model-00001-of-00002.safetensors"],
            ),
            ("a model with its config.json lost", Some("config.json".into()), vec![MAIN, "snapshots/c1/model.safetensors"]),
            (
                "GGUF files, no set of them whole",
                Some("m-Q8_0-00002-of-00002.gguf".into()),
                vec![MAIN, "snapshots/c1/m-Q8_0-00001-of-00002.gguf", "snapshots/c1/mmproj-f16.gguf"],
            ),
            (
                "a GGUF file in parts, in a folder of its own",
                Some("IQ2_S/m-IQ2_S-00002-of-00002.gguf".into()),
                vec!["snapshots/c1/IQ2_S/m-IQ2_S-00001-of-00002.gguf", "blobs/a.incomplete", "blobs/a.ranges"],
            ),
        ] {
            let _ = std::fs::remove_dir_all(repo_folder(&d, "org/m"));
            put("org/m", &files);
            assert_eq!(gone("org/m"), lacks, "{what}");
        }

        // the index as it is now is read, not the one of before; a shard in a folder may be left out
        let _ = std::fs::remove_dir_all(repo_folder(&d, "org/m"));
        put("org/m", &[MAIN, &two, "snapshots/c1/config.json", "snapshots/c1/model-00001-of-00002.safetensors"]);
        assert_eq!(gone("org/m"), shard);
        put("org/m", &[&index(r#""a": "model-00001-of-00002.safetensors""#)]);
        assert_eq!(gone("org/m"), None);

        // what `glyd pull` finishes before Glyd Code opens it: no revision's name, and no GGUF file, of which it would choose one
        let _ = std::fs::remove_dir_all(repo_folder(&d, "org/m"));
        put("org/m", &["snapshots/c1/config.json", "snapshots/c1/LICENSE", "snapshots/c1/model.safetensors"]);
        assert!(gone("org/m").is_none() && unnamed(&d, "org/m"));
        put("org/m", &["snapshots/c1/m.gguf"]);
        assert!(!unnamed(&d, "org/m") && !unnamed(&d, "org/none"));
        std::fs::remove_file(repo_folder(&d, "org/m").join("snapshots/c1/m.gguf")).unwrap();
        put("org/m", &[MAIN]);
        assert!(!unnamed(&d, "org/m"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The command for the rest of a download names the file that somebody chose, and is left out where the folder does not say which it was: a repo's name alone takes the file that
    /// Glyd would choose, from nothing. And what is said to be here is what the download goes on from.
    #[test]
    fn the_rest_of_a_download_is_the_file_that_was_chosen() {
        let d = std::env::temp_dir().join(format!("glyd-hub-rest-{}", std::process::id()));
        let rest = |repo: &str, files: &[(&str, &str)]| {
            let _ = std::fs::remove_dir_all(&d);
            for (at, text) in files {
                let at = repo_folder(&d, repo).join(at);
                std::fs::create_dir_all(at.parent().unwrap()).unwrap();
                std::fs::write(at, text).unwrap();
            }
            rest_of(&d, repo, "the-name:1b")
        };
        let of = |file: &'static str| [("blobs/a.incomplete", "xx"), ("blobs/a.of", file)];
        for (file, takes) in [
            ("m-Q4_K_M.gguf", Some("org/m-GGUF:Q4_K_M")),
            ("m-UD-Q4_K_XL.gguf", Some("org/m-GGUF:UD-Q4_K_XL")),
            ("Q8_0/M-Q8_0-00002-of-00003.gguf", Some("org/m-GGUF:Q8_0")),
            ("another-name.q5_k_m.gguf", Some("org/m-GGUF:q5_k_m")),
            ("m.gguf", None),
            ("mmproj-f16.gguf", None),
            ("config.json", Some("the-name:1b")),
            ("model-00001-of-00002.safetensors", Some("the-name:1b")),
        ] {
            assert_eq!(rest("org/m-GGUF", &of(file)).as_deref(), takes, "{file}");
        }
        // (the picture reader is coming, and the model is here)
        assert_eq!(rest("org/m", &[of("mmproj-f16.gguf").as_slice(), &[("snapshots/c1/m-Q4_K_M.gguf", "x")]].concat()).as_deref(), Some("org/m:Q4_K_M"));
        // (two files at once, of which either may have been chosen; and a part from before there was a note)
        assert_eq!(rest("org/m", &[of("m-Q4_K_M.gguf").as_slice(), &[("blobs/b.incomplete", "x"), ("blobs/b.of", "m-Q8_0.gguf")]].concat()), None);
        assert_eq!(rest("org/m", &[("blobs/a.incomplete", "xx"), ("blobs/a.ranges", "")]), None);
        assert_eq!(rest("org/m", &[("blobs/a.incomplete", "xx"), ("snapshots/c1/config.json", "{}")]).as_deref(), Some("the-name:1b"));
        // (nothing is here by halves: a note whose download is no more says nothing)
        assert_eq!(rest("org/m", &[("blobs/a.of", "m-Q4_K_M.gguf"), ("refs/main", "c1")]).as_deref(), Some("the-name:1b"));

        // each of the files is the one that its name takes among all of the repo's
        let names = ["m-Q4_K_M.gguf", "m-UD-Q4_K_M.gguf", "m-Q8_0.gguf"];
        for n in names {
            let tag = crate::gguf::tag_of(n, "org/m-GGUF").unwrap();
            assert_eq!(names.iter().find(|o| crate::gguf::is_of(o, &tag)), Some(&n), "{tag}");
        }

        // what is kept: whole files, and whole ranges of one that is coming; of another program's part nobody knows
        rest("org/m", &[("blobs/a", "12345"), ("blobs/b.incomplete", "123456789"), ("blobs/b.of", "m.gguf")]);
        assert_eq!(kept(&d, "org/m"), Some(5));
        std::fs::write(repo_folder(&d, "org/m").join("blobs/b.ranges"), [0; 4]).unwrap();
        assert_eq!(kept(&d, "org/m"), Some(5 + 9));
        rest("org/m", &[("blobs/a", "12345"), ("blobs/b.incomplete", "123456789")]);
        assert_eq!(kept(&d, "org/m"), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A checkpoint a repo holds twice at its top, one file under two names (baidu/Unlimited-OCR's `model.safetensors` beside
    /// `model-00001-of-000001.safetensors` and their index): the numbered shards the index names are read and the other copy is left, by the files' list
    /// (`shards`) and by a download's (`wanted`). A repo with the one file alone, with shards and no whole file, with no index, or with a file that is not
    /// a numbered shard beside it, is read as it was.
    #[test]
    fn a_second_copy_of_a_checkpoint_is_not_read() {
        let remote = |files: &[&str]| Remote {
            repo: "org/model".into(),
            revision: "main".into(),
            commit: "c".into(),
            files: files.iter().map(|p| Entry::new(p, 10)).collect(),
            dtypes: Vec::new(),
            license: Default::default(),
            gated: None,
        };
        // (the records Glyd writes beside a model it made in another form are no files of a model, wherever a repo has them)
        let marked =
            remote(&["config.json", "gguf-source.json", "quantized-source.json", "Quantized-Native.json", "draft/gguf-source.json", "model.safetensors"]);
        assert_eq!(wanted(&marked).into_iter().map(|e| e.path).collect::<Vec<_>>(), ["config.json", "model.safetensors"]);
        let twice = remote(&["config.json", "model-00001-of-000001.safetensors", "model.safetensors", "model.safetensors.index.json"]);
        assert_eq!(second_copy(&twice), Some("model.safetensors"));
        let read: Vec<String> = shards(&twice, None, &|_| true).unwrap().iter().map(|e| e.path.clone()).collect();
        assert_eq!(read, ["model-00001-of-000001.safetensors"]);
        let want: Vec<String> = wanted(&twice).into_iter().map(|e| e.path).collect();
        assert_eq!(want, ["config.json", "model-00001-of-000001.safetensors", "model.safetensors.index.json"]);
        // (an embedding release: its sentence-transformers module configs are read, and a Dense module's weights; not another module's weights or another
        // folder's files)
        let st = remote(&[
            "config.json",
            "modules.json",
            "1_Pooling/config.json",
            "2_Dense/config.json",
            "2_Dense/model.safetensors",
            "3_Other/model.safetensors",
            "onnx/config.json",
            "onnx/model.safetensors",
        ]);
        let want: Vec<String> = wanted(&st).into_iter().map(|e| e.path).collect();
        assert_eq!(want, ["config.json", "modules.json", "1_Pooling/config.json", "2_Dense/config.json", "2_Dense/model.safetensors"]);
        for files in [
            &["config.json", "model.safetensors"][..],
            &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"],
            &["model.safetensors", "model-00001-of-00001.safetensors"],
            &["model.safetensors", "model.safetensors.index.json", "model-a-of-b.safetensors"],
            &["model.safetensors", "model.safetensors.index.json", "draft/model-00001-of-00001.safetensors"],
        ] {
            let r = remote(files);
            assert_eq!(second_copy(&r), None, "{files:?}");
            let top: Vec<&str> = files.iter().copied().filter(|f| f.ends_with(".safetensors") && !f.contains('/')).collect();
            assert_eq!(shards(&r, None, &|_| true).unwrap().iter().map(|e| e.path.as_str()).collect::<Vec<_>>(), top, "{files:?}");
        }
    }
}
