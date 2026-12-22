//! `glyd cluster join --from-first` (#450): a machine that has none of the model's files takes them
//! from the first machine, so one machine of a cluster downloads a model and the others do not. The
//! files are held in this machine's state directory as the Hugging Face cache holds a release:
//! `blobs/SHA256`, and `snapshots/ID` with a link of each file's name to its blob.
use crate::{
    cluster::{Result, security},
    model_files,
};
use starlings_protocol::{Decimal, Digest, NodeId};
use starlings_security::{
    EnrollmentReader, Error, FileHash, FilesFrom, IncomingPeer, MachineLinks, ModelFiles,
    NetworkCard, PrivateDir, Took,
};
use std::{
    fs,
    io::{Read, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// How long the other side may give nothing before the taking ends.
pub const STALL: Duration = Duration::from_secs(300);
/// How often a machine says how far it is.
const SAY: Duration = Duration::from_secs(10);

/// What the first machine's coordinator gives while the cluster forms (`daemon --files`).
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gives {
    pub listen: SocketAddr,
    pub model: PathBuf,
    pub manifest: Digest,
    pub assets: model_files::Assets,
}
impl Gives {
    pub fn files(&self) -> Result<ModelFiles> {
        if model_files::identity(&self.assets)? != self.manifest {
            return Err("the files to give are not the model's".into());
        }
        let files = model_files::of_model(&self.assets);
        let at =
            files.map(|(name, (bytes, digest))| (digest.clone(), (self.model.join(name), *bytes)));
        ModelFiles::new(self.manifest.clone(), &self.assets, at).map_err(security)
    }
}
/// The bytes of a model's files, each counted once.
pub fn bytes_of(assets: &model_files::Assets) -> u64 {
    let files = model_files::of_model(assets).map(|(_, (bytes, digest))| (digest, *bytes));
    let files: std::collections::BTreeMap<_, _> = files.collect();
    files.values().sum()
}
/// How much of the model one machine took, as the coordinator's daemon notes it for `up`.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Taken {
    pub bytes: Decimal,
    pub held: bool,
}
impl Default for Taken {
    fn default() -> Self {
        Self {
            bytes: Decimal(0),
            held: false,
        }
    }
}
pub fn note_of(node: &str) -> String {
    format!("files-{node}.json")
}
pub fn links_of(node: &str) -> String {
    format!("links-{node}.json")
}
/// Gives `incoming` the files, with a note in `state` of how far it is, and one of its links.
pub fn give(
    incoming: IncomingPeer,
    reader: &EnrollmentReader,
    files: &ModelFiles,
    state: &PrivateDir,
) -> std::result::Result<(), Error> {
    let (mut taken, mut noted) = (Taken::default(), Instant::now());
    let mut began = false;
    incoming.files(reader, files, |node: NodeId, took| {
        let name = note_of(&node.to_string());
        let (bytes, held) = match took {
            Took::Bytes(bytes) => (bytes, false),
            Took::Held => (0, true),
            Took::Links(links) => {
                let name = links_of(&node.to_string());
                let _ = serde_json::to_vec(&links)
                    .map_err(Error::from)
                    .and_then(|note| Ok(state.write_atomic(&name, &note)?));
                return;
            }
        };
        if !began {
            // (a machine that comes back goes on: what it took before counts)
            began = true;
            taken.bytes = read_note(state, &name).unwrap_or_default().bytes;
        }
        taken.bytes.0 += bytes;
        taken.held = held;
        if held || noted.elapsed() >= Duration::from_millis(500) {
            noted = Instant::now();
            // (a note that is not written: `up` sees no progress for this long)
            let _ = serde_json::to_vec(&taken)
                .map_err(Error::from)
                .and_then(|note| Ok(state.write_atomic(&name, &note)?));
        }
    })
}
fn read_note(state: &PrivateDir, name: &str) -> Option<Taken> {
    let mut text = Vec::new();
    let file = state.open_file(name).ok()?;
    file.take(4096).read_to_end(&mut text).ok()?;
    serde_json::from_slice(&text).ok()
}

/// This computer's links as its engine lists them (`topology` of its description, #194); none where
/// it lists none.
pub fn own_links(topology: &serde_json::Value) -> MachineLinks {
    let list = |k: &str| topology[k].as_array().cloned().unwrap_or_default();
    let small = |v: &serde_json::Value| v.as_u64().and_then(|n| u8::try_from(n).ok());
    let links = MachineLinks {
        pcie: list("gpus")
            .iter()
            .filter_map(|g| {
                Some((
                    small(&g["link"]["generation"])?,
                    small(&g["link"]["width"])?,
                ))
            })
            .collect(),
        memory_nodes: topology["numa_nodes"].as_u64().map_or(1, |n| n as u32),
        cards: list("nics")
            .iter()
            .filter_map(|c| {
                Some(NetworkCard {
                    name: c["name"].as_str()?.to_owned(),
                    mbps: c["mbps"].as_u64().map(Decimal),
                    rdma: c["rdma"].as_bool()?,
                })
            })
            .collect(),
        measured: None,
    };
    match links.validate() {
        Ok(()) => links,
        Err(_) => MachineLinks {
            memory_nodes: 1,
            ..MachineLinks::default()
        },
    }
}
/// The links in words: the GPUs' and the cards that are up; then the rate measured.
pub fn links_words(links: &MachineLinks) -> String {
    let rate = |mbps: f64| match mbps {
        m if m >= 999.5 => format!("{:.1} Gb/s", m / 1000.0),
        m => format!("{m:.0} Mb/s"),
    };
    let mut parts: Vec<String> = Vec::new();
    for (generation, width) in &links.pcie {
        parts.push(format!("GPU on PCIe {generation} x{width}"));
    }
    if links.memory_nodes > 1 {
        parts.push(format!("{} memory nodes", links.memory_nodes));
    }
    for c in &links.cards {
        if let Some(mbps) = c.mbps {
            let rdma = if c.rdma { ", RDMA" } else { "" };
            parts.push(format!("{} {}{rdma}", c.name, rate(mbps.0 as f64)));
        }
    }
    if let Some((bits, turn)) = &links.measured {
        parts.push(format!(
            "{} from machine 1, {:.1} ms there and back (measured)",
            rate(bits.0 as f64 / 1e6),
            turn.0 as f64 / 1e3
        ));
    }
    match parts.is_empty() {
        true => "its system lists none".into(),
        false => parts.join("; "),
    }
}
/// Tells the first machine at `address` this one's links, with the rate between the two measured
/// now. A cluster runs without it: what fails is said, and no more.
pub fn tell_links(worker: &Path, address: SocketAddr, manifest: &Digest, own: MachineLinks) {
    let end = Instant::now() + Duration::from_secs(20);
    let tell = || {
        let state = PrivateDir::open(worker)?;
        let mut from = FilesFrom::connect(&state, address, manifest.clone())?;
        let measured = Some(from.rate()?);
        let links = MachineLinks {
            measured,
            ..own.clone()
        };
        from.links(links.clone())?;
        Ok::<_, Error>(links)
    };
    loop {
        match tell() {
            Ok(links) => return println!("  this machine's links: {}", links_words(&links)),
            // (it listens to this machine once it has seen it join)
            Err(_) if Instant::now() < end => std::thread::sleep(Duration::from_millis(300)),
            Err(why) => {
                return println!("  the rate to the first machine was not measured ({why:?})");
            }
        }
    }
}

/// The folder of the model `manifest` under `root`, this machine's state directory, where every
/// file of it was taken.
pub fn taken(root: &Path, manifest: &Digest) -> Option<PathBuf> {
    let at = snapshots(root).join(&manifest.as_str()[..40]);
    at.is_dir().then_some(at)
}
fn snapshots(root: &Path) -> PathBuf {
    root.join("model").join("snapshots")
}

/// A folder of this account alone: what is held by its digest is not read again at each start, and
/// so must be no one else's to write (`model_files::sealed_reading`).
fn own_folder(path: &Path) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}
/// A file's name in a listing as a path under a folder: one that stays in it.
fn inside(name: &str) -> Result<PathBuf> {
    let part = |p: &str| {
        !p.is_empty()
            && !p.starts_with('.')
            && !p.ends_with(['.', ' '])
            && p.len() <= 200
            && !p.contains(|c: char| c.is_control() || r#"\:*?"<>|"#.contains(c))
    };
    let parts: Vec<&str> = name.split('/').collect();
    if parts.len() > 4 || !parts.iter().all(|p| part(p)) {
        return Err(format!(
            "the first machine lists a file whose name is not one of a model's: {}",
            crate::cluster_plan::shown(name, 80)
        ));
    }
    Ok(parts.iter().collect())
}

/// A file being taken: what is held of it, and the hash of that.
struct Part {
    path: PathBuf,
    file: fs::File,
    held: u64,
    hash: FileHash,
}
impl Part {
    /// `path`, with what an earlier try left there, `most` bytes at most.
    fn open(path: PathBuf, most: u64) -> Result<Self> {
        let failed = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut options = fs::File::options();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.open(&path).map_err(failed)?;
        if file.metadata().map_err(failed)?.len() > most {
            file.set_len(0).map_err(failed)?;
        }
        let (mut hash, mut held) = (FileHash::default(), 0);
        let mut piece = vec![0; 1 << 20];
        loop {
            let read = file.read(&mut piece).map_err(failed)?;
            if read == 0 {
                break;
            }
            hash.update(&piece[..read]);
            held += read as u64;
        }
        Ok(Self {
            path,
            file,
            held,
            hash,
        })
    }
    /// Its bytes are all here: under its digest's name where they have it, else thrown away.
    fn done(self, digest: &Digest, blob: &Path) -> Result<bool> {
        let failed = |e: std::io::Error| format!("{}: {e}", blob.display());
        if self.hash.digest().map_err(security)? != *digest {
            fs::remove_file(&self.path).map_err(failed)?;
            return Ok(false);
        }
        self.file.sync_all().map_err(failed)?;
        drop(self.file);
        fs::rename(&self.path, blob).map_err(failed)?;
        Ok(true)
    }
}

/// Why a try ended.
enum Ended {
    /// The connection: another try goes on from what is held.
    Lost(Error),
    /// Nothing another try would change.
    Failed(String),
}
impl From<String> for Ended {
    fn from(why: String) -> Self {
        Self::Failed(why)
    }
}

/// Takes the model `manifest` from the machine at `address` into `root`, this machine's state
/// directory, and gives its folder. `worker`: the state directory with this machine's identity;
/// `free`: the bytes free where `root` is.
pub fn take(
    root: &Path,
    worker: &Path,
    address: SocketAddr,
    manifest: &Digest,
    free: Option<u64>,
    stop: &AtomicBool,
) -> Result<PathBuf> {
    let state = PrivateDir::open(worker).map_err(|e| format!("{}: {e:?}", worker.display()))?;
    let blobs = root.join("model").join("blobs");
    for folder in [&root.join("model"), &blobs, &snapshots(root)] {
        own_folder(folder)?;
    }
    let mut last = Instant::now();
    let (mut said, mut asked, mut told) = (Instant::now(), false, false);
    loop {
        if stop.load(Ordering::Relaxed) {
            return Err("stopped".into());
        }
        let mut go = || -> std::result::Result<PathBuf, Ended> {
            let connect =
                || FilesFrom::connect(&state, address, manifest.clone()).map_err(Ended::Lost);
            let mut from = connect()?;
            let listing = from.listing().map_err(Ended::Lost)?;
            if model_files::identity(&listing)? != *manifest {
                return Err(Ended::Failed(
                    "the first machine's list of files is not of the model its join code names"
                        .into(),
                ));
            }
            // (names first: nothing is taken of a model that could not be laid out)
            let mut names = Vec::new();
            for (name, (bytes, digest)) in model_files::of_model(&listing) {
                names.push((inside(name)?, *bytes, digest));
            }
            let at = |digest: &Digest| blobs.join(digest.as_str());
            let part = |digest: &Digest| blobs.join(format!("{}.part", digest.as_str()));
            let length = |path: PathBuf| fs::metadata(path).map_or(0, |m| m.len());
            // (a blob has its name once its bytes were held to it, and is this account's alone)
            let held =
                |bytes: u64, digest: &Digest| at(digest).is_file() && length(at(digest)) == bytes;
            let whole: std::collections::BTreeMap<&Digest, u64> = names
                .iter()
                .map(|(_, bytes, digest)| (*digest, *bytes))
                .collect();
            let all: u64 = whole.values().sum();
            let mut have: u64 = whole
                .iter()
                .map(|(digest, bytes)| match held(*bytes, digest) {
                    true => *bytes,
                    false => length(part(digest)).min(*bytes),
                })
                .sum();
            if !asked {
                asked = true;
                println!(
                    "  {} of files, {} of them here",
                    crate::up::gib(all),
                    crate::up::gib(have)
                );
                if let Some(free) = free.filter(|free| *free < all - have) {
                    return Err(Ended::Failed(format!(
                        "{} are to come and {} are free where {} is: free some space, or give \
                         another --state-dir",
                        crate::up::gib(all - have),
                        crate::up::gib(free),
                        root.display()
                    )));
                }
            }
            for (digest, bytes) in &whole {
                if held(*bytes, digest) {
                    continue;
                }
                let began = Instant::now();
                let mut taking = Part::open(part(digest), *bytes)?;
                // (hashed for so long that the first machine may have given this one up)
                if began.elapsed() >= Duration::from_secs(3) {
                    from = connect()?;
                }
                let (start, mut failed) = (taking.held, None);
                let took = from.file(digest, start, *bytes, |piece| {
                    if stop.load(Ordering::Relaxed) {
                        return Err(Error::Expired);
                    }
                    if let Err(e) = taking.file.write_all(piece) {
                        failed = Some(format!("{}: {e}", taking.path.display()));
                        return Err(Error::Storage);
                    }
                    taking.hash.update(piece);
                    taking.held += piece.len() as u64;
                    have += piece.len() as u64;
                    (last, told) = (Instant::now(), false);
                    if said.elapsed() >= SAY {
                        said = Instant::now();
                        println!("  {} of {}", crate::up::gib(have), crate::up::gib(all));
                    }
                    Ok(())
                });
                if let Some(why) = failed {
                    return Err(Ended::Failed(why));
                }
                took.map_err(Ended::Lost)?;
                if !taking.done(digest, &at(digest))? {
                    return Err(Ended::Failed(format!(
                        "a file came with other bytes than its SHA-256 ({}...) says: the first \
                         machine's copy of it may be damaged (glyd cluster up --verify-files \
                         there reads every file)",
                        &digest.as_str()[..12]
                    )));
                }
            }
            let folder = lay_out(root, manifest, &names, at)?;
            from.held()
                .or_else(|_| {
                    FilesFrom::connect(&state, address, manifest.clone()).and_then(FilesFrom::held)
                })
                .map_err(Ended::Lost)?;
            Ok(folder)
        };
        match go() {
            Ok(folder) => return Ok(folder),
            Err(Ended::Failed(why)) => return Err(why),
            // (before anything came, the machines between this one and the first join too)
            Err(Ended::Lost(why)) if last.elapsed() >= if asked { STALL } else { 3 * STALL } => {
                return Err(format!(
                    "the first machine gave nothing of the model for {} minutes ({why:?}): is it \
                     up, and does its firewall let TCP {} through? What came is kept: the same \
                     command goes on from it with a new join code",
                    last.elapsed().as_secs() / 60,
                    address.port()
                ));
            }
            // (it lets this machine have them once it has seen it join)
            Err(Ended::Lost(why)) => {
                if last.elapsed() >= SAY && !std::mem::replace(&mut told, true) {
                    println!(
                        "  the first machine does not answer ({why:?}): does glyd cluster up still \
                         run there? This machine goes on asking (Ctrl-C ends it)"
                    );
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
}
/// The model's folder: each name a link to its blob, there as a whole or not at all.
fn lay_out(
    root: &Path,
    manifest: &Digest,
    names: &[(PathBuf, u64, &Digest)],
    blob: impl Fn(&Digest) -> PathBuf,
) -> Result<PathBuf> {
    if let Some(folder) = taken(root, manifest) {
        return Ok(folder);
    }
    let folder = snapshots(root).join(&manifest.as_str()[..40]);
    let making = folder.with_extension("part");
    let failed = |e: std::io::Error| format!("{}: {e}", making.display());
    if making.exists() {
        fs::remove_dir_all(&making).map_err(failed)?;
    }
    own_folder(&making)?;
    for (name, _, digest) in names {
        let link = making.join(name);
        own_folder(link.parent().unwrap_or(&making))?;
        #[cfg(unix)]
        {
            let up = "../".repeat(name.components().count() + 1);
            std::os::unix::fs::symlink(format!("{up}blobs/{}", digest.as_str()), &link)
                .map_err(failed)?;
            debug_assert!(blob(digest).is_file());
        }
        // (a link by name is an administrator's to make there)
        #[cfg(not(unix))]
        fs::hard_link(blob(digest), &link).map_err(failed)?;
    }
    fs::rename(&making, &folder).map_err(failed)?;
    Ok(folder)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_links_of_a_machine_are_said_in_words() {
        let engine = serde_json::json!({"gpus": [{"address": "0000:01:00.0", "vendor": "NVIDIA",
                "link": {"generation": 4, "width": 16}, "link_most": null, "numa_node": 0},
                {"address": "0000:02:00.0", "vendor": "NVIDIA", "link": null}],
            "pairs": [], "numa_nodes": 2,
            "nics": [{"name": "eth0", "mbps": 25000, "rdma": true}, {"name": "eth1", "mbps": null, "rdma": false}]});
        let mut links = own_links(&engine);
        assert_eq!((links.pcie.len(), links.cards.len()), (1, 2));
        links.measured = Some((Decimal(9_412_000_000), Decimal(240)));
        assert_eq!(
            links_words(&links),
            "GPU on PCIe 4 x16; 2 memory nodes; eth0 25.0 Gb/s, RDMA; 9.4 Gb/s from machine 1, 0.2 ms there and back (measured)"
        );
        // (an engine that says none, and one whose words are no computer's)
        for none in [
            serde_json::Value::Null,
            serde_json::json!({"nics": [{"name": "\u{7}", "mbps": 1, "rdma": false}]}),
        ] {
            assert_eq!(links_words(&own_links(&none)), "its system lists none");
        }
    }
    #[test]
    fn a_name_that_leaves_the_folder_is_refused() {
        for name in ["config.json", "additional_chat_templates/tool.jinja"] {
            assert_eq!(inside(name).unwrap(), PathBuf::from(name));
        }
        for name in [
            "",
            "/etc/passwd",
            "../x",
            "a/../../x",
            "a//b",
            "a/",
            ".ssh/x",
            "c:x",
            r"a\b",
            "x\n",
            "a/b/c/d/e",
            "nul.",
        ] {
            assert!(inside(name).is_err(), "{name:?}");
        }
    }
    /// What an earlier try left is gone on from, and bytes that are not the digest's are not kept.
    #[test]
    fn a_part_goes_on_and_wrong_bytes_are_thrown_away() {
        let temp = tempfile::tempdir().unwrap();
        let (part, blob) = (temp.path().join("x.part"), temp.path().join("x"));
        let digest = starlings_protocol::byte_digest(b"the weights");
        fs::write(&part, b"the ").unwrap();
        for (rest, good) in [("wrong!!", false), ("the weights", true)] {
            let mut taking = Part::open(part.clone(), 11).unwrap();
            assert_eq!(taking.held, if good { 0 } else { 4 });
            taking.file.write_all(rest.as_bytes()).unwrap();
            taking.hash.update(rest.as_bytes());
            assert_eq!(taking.done(&digest, &blob).unwrap(), good);
            assert!(!part.exists());
        }
        assert_eq!(fs::read(&blob).unwrap(), b"the weights");
        // (longer than the file is: from its start again)
        fs::write(&part, b"the weights and more").unwrap();
        assert_eq!(Part::open(part, 11).unwrap().held, 0);
    }
}
