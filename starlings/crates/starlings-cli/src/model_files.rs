//! Content identity for the beta's local checkpoint, independent of its absolute path.
use starlings_protocol::Digest;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

/// Every file of a model directory that is hashed, by its name there: its bytes and digest.
pub type Assets = BTreeMap<String, (u64, Digest)>;

/// Whether the file at `name` in a model's folder is the model's own: what `glyd fetch` takes of a
/// release's top (glyd-engine/src/hub.rs, `wanted`: all that its engine and its server read there,
/// and the model card with its license), and its chat templates. A copy that another tool made may
/// hold more, the Hub's `.gitattributes`, pictures, code: it is the same model with and without.
/// (Every weight file at the top is counted, a second copy too that a download leaves out: which of
/// two is read is the engine's to say.)
pub fn is_own(name: &str) -> bool {
    const ENDINGS: [&str; 5] = [".safetensors", ".json", ".txt", ".model", ".jinja"];
    match name.split_once('/') {
        Some((TEMPLATES, file)) => !file.contains('/'),
        Some(_) => name == COMPAT_TEMPLATE,
        None if name.starts_with('.') => false,
        None => {
            let up = name.to_ascii_uppercase().replace('-', "_");
            ENDINGS.iter().any(|e| name.ends_with(e))
                || name.starts_with("tokenizer")
                || name == "README.md"
                || ["LICENSE", "LICENCE", "NOTICE"]
                    .iter()
                    .any(|l| up.starts_with(l))
                || ["USE_POLICY", "ACCEPTABLE_USE"]
                    .iter()
                    .any(|l| up.contains(l))
        }
    }
}
/// The folder of a model's named chat templates.
const TEMPLATES: &str = "chat_templates";
/// The template that a release whose chat format is code gives other engines, and ours reads.
const COMPAT_TEMPLATE: &str = "tokenizer-compat/chat_template.jinja";

/// The model's own files (`is_own`) in the folder `model`, by name.
pub(crate) fn own(model: &Path) -> Result<BTreeMap<String, std::path::PathBuf>, String> {
    let mut found = BTreeMap::new();
    let mut take = |directory: &Path, prefix: &str| -> Result<(), String> {
        for entry in fs::read_dir(directory).map_err(|e| format!("{}: {e}", directory.display()))? {
            let entry = entry.map_err(|e| e.to_string())?;
            let folder = entry.file_type().map_err(|e| e.to_string())?.is_dir();
            // (a name that is no UTF-8 is none of a model's)
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            let name = format!("{prefix}{name}");
            if is_own(&name) && !(prefix.is_empty() && folder) {
                found.insert(name, entry.path());
            }
        }
        Ok(())
    };
    take(model, "")?;
    // (a folder that is a link may lead anywhere: it is refused, or none of the model's)
    let folder = |path: &Path| fs::symlink_metadata(path).map(|m| m.is_dir()).ok();
    let templates = model.join(TEMPLATES);
    match folder(&templates) {
        Some(true) => take(&templates, "chat_templates/")?,
        Some(false) => return Err("chat_templates must be a real directory".into()),
        None => {}
    }
    let compat = model.join(COMPAT_TEMPLATE);
    if compat.parent().and_then(folder) == Some(true) && compat.is_file() {
        found.insert(COMPAT_TEMPLATE.into(), compat);
    }
    Ok(found)
}

/// Hash every file of the model's own (`is_own`), including all weight shards. Hub
/// snapshots may use file symlinks into their blob store; directory symlinks are refused.
/// This verifies files at load time, not hostile same-user mutation while a model is running.
pub fn digest(model: &Path) -> Result<Digest, String> {
    identity(&assets(model)?)
}

/// What a file's metadata says of it (#1316), from its OPEN handle: device, inode, length, and
/// modification and change times in nanoseconds. A file written, truncated, replaced or renamed
/// over since has another: a write sets the change time to the clock's, which no user tool sets
/// back (the modification time anyone who can write the file can).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stamp {
    len: u64,
    modified: (i64, i64),
    changed: (i64, i64),
    device: u64,
    inode: u64,
}
/// Each file's stamp and digest when it was last read in full (`sealed`).
pub type Seal = BTreeMap<String, (Stamp, Digest)>;
/// A seal as kept in a private state directory (`SEAL_FILE`): bound to the model directory's
/// canonical path and the digest of its files, or a word that every file is hashed in full
/// (`--verify-files`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kept {
    pub model: std::path::PathBuf,
    pub digest: Digest,
    pub verify_files: bool,
    pub files: Seal,
}
/// The name of a seal in a state directory, and the most of it read.
pub const SEAL_FILE: &str = "model-files.seal";
const MAX_SEAL: u64 = 16 << 20;
/// A file changed this recently before its hash began is not sealed: a change in the same tick of
/// a coarse clock could leave the same stamp.
const SETTLED: std::time::Duration = std::time::Duration::from_secs(2);
/// The most files a stage keeps open from its first check to the one after loading.
const MOST_HELD: usize = 512;

/// The stamp of the open file `file` (at `path`), where it can be trusted to show a change: its
/// filesystem is a local Linux one known to keep fine change times (ext4, XFS, Btrfs, ZFS, F2FS;
/// not tmpfs, where a write through a mapping need not change the change time), and nobody else
/// can write it as this account sees it: a regular file owned by this account or root, not
/// writable by group or others, in a directory of which the same holds. None elsewhere (a network
/// or unknown filesystem, a file others may write, macOS, Windows): such a file is always hashed
/// in full.
#[cfg(target_os = "linux")]
fn stamp(file: &fs::File, path: &Path) -> Option<Stamp> {
    trusted(file, path).ok()
}
/// Why a file has no stamp (`trusted`).
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
enum Untrusted {
    /// Not a filesystem known to keep fine change times, or its metadata could not be read.
    Unknown,
    /// Its group or others may write it, or its directory: writable by someone else as far as
    /// this account can tell, so always read in full. The paths that fail the rule (the file,
    /// its folder or both, as they are on disk: a link's target and the folder holding it).
    Writable(Vec<std::path::PathBuf>),
}
/// Whether a file or directory of owner `uid` and `mode` is one only this account (`me`) or root
/// can write: the owner is either, and neither its group nor others have the write bit. Who is in
/// its group is not asked: a group may take members from sources this cannot list (a directory
/// service, systemd's user records, `initgroups`), and where a file has an access control list
/// the group bits are its mask, which a named other account's write sets.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn only_ours(me: u32, uid: u32, mode: u32) -> bool {
    (uid == me || uid == 0) && mode & 0o022 == 0
}
#[cfg(target_os = "linux")]
fn trusted(file: &fs::File, path: &Path) -> Result<Stamp, Untrusted> {
    use std::os::unix::fs::MetadataExt;
    const KNOWN: [u64; 5] = [0xEF53, 0x5846_5342, 0x9123_683E, 0x2FC1_2FC1, 0xF2F5_2010];
    let unknown = |_| Untrusted::Unknown;
    let kind = rustix::fs::fstatfs(file)
        .map_err(|_| Untrusted::Unknown)?
        .f_type as u64;
    if !KNOWN.contains(&kind) {
        return Err(Untrusted::Unknown);
    }
    // (this account: the owner of this process's own /proc entry)
    let me = fs::metadata("/proc/self").map_err(unknown)?.uid();
    let m = file.metadata().map_err(unknown)?;
    let real = fs::canonicalize(path).map_err(unknown)?;
    let parent = real.parent().ok_or(Untrusted::Unknown)?.to_path_buf();
    let directory = fs::metadata(&parent).map_err(unknown)?;
    if !m.is_file() || !directory.is_dir() {
        return Err(Untrusted::Unknown);
    }
    let failing: Vec<std::path::PathBuf> = [
        (!only_ours(me, m.uid(), m.mode())).then_some(real),
        (!only_ours(me, directory.uid(), directory.mode())).then_some(parent),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !failing.is_empty() {
        return Err(Untrusted::Writable(failing));
    }
    Ok(Stamp {
        len: m.len(),
        modified: (m.mtime(), m.mtime_nsec()),
        changed: (m.ctime(), m.ctime_nsec()),
        device: m.dev(),
        inode: m.ino(),
    })
}
#[cfg(not(target_os = "linux"))]
fn stamp(_: &fs::File, _: &Path) -> Option<Stamp> {
    None
}
#[cfg(not(target_os = "linux"))]
fn trusted(_: &fs::File, _: &Path) -> Result<Stamp, Untrusted> {
    Err(Untrusted::Unknown)
}
/// Whether a stamp's change time is at least SETTLED before `now` (not in the future either).
fn settled(stamp: &Stamp, now: std::time::SystemTime) -> bool {
    let Ok(now) = now.duration_since(std::time::UNIX_EPOCH) else {
        return false;
    };
    let changed = i128::from(stamp.changed.0) * 1_000_000_000 + i128::from(stamp.changed.1);
    changed + SETTLED.as_nanos() as i128 <= now.as_nanos() as i128
}

/// The files `digest` hashes, each with its bytes and digest.
pub fn assets(model: &Path) -> Result<Assets, String> {
    sealed(model, None).map(|r| r.assets)
}

/// Which of a model's files are read in full (#1316: a machine of a cluster reads the weight files of its own layers alone).
#[derive(Clone, Copy, Debug)]
pub enum Read<'a> {
    /// Every file (`--verify-files`, and every file that is not a Hub blob in any case).
    All,
    /// Every file but the weight files whose digest the Hub's cache names (`blob_digest`): before the plan, when no machine knows its layers.
    Small,
    /// As `Small`, but the weight files named here (the stage's engine's `files`) are read too: a stage's check before its engine loads.
    Own(&'a std::collections::BTreeSet<String>),
}

/// What a weight file's header is listed as beside it (`sealed_reading`): `NAME.safetensors#header`.
const HEADER: &str = "#header";

/// The model's files that `assets` lists, by name: its bytes and digest.
pub fn of_model(assets: &Assets) -> impl Iterator<Item = (&String, &(u64, Digest))> {
    assets.iter().filter(|(name, _)| !name.ends_with(HEADER))
}

/// The files of a model `assets` lists, its weight files' headers not counted.
fn files(assets: &Assets) -> usize {
    of_model(assets).count()
}

/// A safetensors file's header (its 8-byte length and the JSON after it) as `assets` lists it: its
/// bytes and their SHA-256. A file whose first 8 bytes do not give a header within it (and 100 MB)
/// lists none (0 bytes): its engine refuses it. The file is read from its start and left there.
fn header_digest(file: &mut fs::File, len: u64) -> Result<(u64, Digest), String> {
    use std::io::{Read, Seek};
    let mut n8 = [0u8; 8];
    let n = match file.read_exact(&mut n8) {
        Ok(()) => u64::from_le_bytes(n8),
        Err(_) => u64::MAX,
    };
    let bytes = match n.checked_add(8) {
        Some(b) if n <= 100_000_000 && b <= len => b,
        _ => 0,
    };
    file.rewind().map_err(|e| e.to_string())?;
    let digest = starlings_security::catalog::fingerprint(file.by_ref().take(bytes), bytes)
        .map_err(|e| format!("{e:?}"))?;
    file.rewind().map_err(|e| e.to_string())?;
    Ok((bytes, digest))
}

/// The SHA-256 of a weight file `name` (at `path`) of the model in the snapshot folder `model`, as the Hugging Face cache names it, without reading
/// it: a `.safetensors` file that is a link to a file of this repository's own `blobs` folder (`model` is `REPO/snapshots/REV`, the blob
/// `REPO/blobs/NAME` once links are resolved), whose name is 64 lowercase hex digits (the cache names a large file's blob by the SHA-256 of its
/// bytes, and Glyd's downloads check it before they name it: glyd-engine/src/hub.rs), where that folder and the blob are ones only this account
/// or root can write (`only_ours`, as for a stamp; Linux alone). None for any other file: it is read.
fn blob_digest(model: &Path, path: &Path, name: &str) -> Option<Digest> {
    if !name.ends_with(".safetensors") || !fs::symlink_metadata(path).ok()?.file_type().is_symlink()
    {
        return None;
    }
    let snapshots = model.parent()?;
    if snapshots.file_name()? != "snapshots" {
        return None;
    }
    let blobs = fs::canonicalize(snapshots.parent()?.join("blobs")).ok()?;
    let real = fs::canonicalize(path).ok()?;
    if real.parent()? != blobs || !written_by_us(&blobs) || !written_by_us(&real) {
        return None;
    }
    Digest::try_from(real.file_name()?.to_str()?.to_owned()).ok()
}

/// Whether only this account or root can write `path` (`only_ours`): never off Linux.
#[cfg(target_os = "linux")]
fn written_by_us(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata("/proc/self"), fs::metadata(path)) {
        (Ok(me), Ok(m)) => only_ours(me.uid(), m.uid(), m.mode()),
        _ => false,
    }
}
#[cfg(not(target_os = "linux"))]
fn written_by_us(_: &Path) -> bool {
    false
}

/// What `sealed` found: the files' bytes and digests, the seal of those that may be kept, and the
/// files kept open with their stamps (`recheck`).
pub struct Sealed {
    pub assets: Assets,
    /// The weight files read in full whose bytes are not the SHA-256 their blob is named by.
    wrong: Vec<String>,
    /// The weight files not read, each with the blob its name is a link to (`blob_digest`): its digest is the blob's name.
    claimed: Vec<(String, std::path::PathBuf)>,
    /// The files read in full that had no stamp only because their group or others may write
    /// them (or their folder): the paths that fail the rule, and each file's bytes
    /// (`writable_note`).
    writable: Vec<(Vec<std::path::PathBuf>, u64)>,
    pub seal: Seal,
    held: Vec<(String, fs::File, Stamp)>,
}

/// `assets`, and the seal of them (#1316: a release of 59 GB was read three times before a stage
/// served, about five minutes each). A file whose stamp, read from its open handle, is the one in
/// `known` keeps the digest there and is not read; every other file is read and hashed. Only a
/// file with a stamp (`stamp`: a filesystem known to keep fine change times) whose change was at
/// least SETTLED before its hash began is sealed.
pub fn sealed(model: &Path, known: Option<&Seal>) -> Result<Sealed, String> {
    sealed_reading(model, known, Read::All)
}

/// `sealed`, reading the files `read` says (#1316); a weight file not read is listed with the digest the Hub's cache names it by.
pub fn sealed_reading(
    model: &Path,
    known: Option<&Seal>,
    read: Read<'_>,
) -> Result<Sealed, String> {
    let mut seal = Seal::new();
    let mut claimed = Vec::new();
    let mut wrong = Vec::new();
    let mut held = Vec::new();
    let mut writable = Vec::new();
    let mut assets = BTreeMap::new();
    for (key, path) in own(model)? {
        let metadata = fs::metadata(&path).map_err(|e| e.to_string())?;
        if !metadata.is_file() || assets.len() >= 65_536 {
            return Err("invalid model asset or too many files".into());
        }
        if key.ends_with(HEADER) {
            return Err("invalid model asset name".into());
        }
        let claim = match read {
            Read::All => None,
            Read::Small => blob_digest(model, &path, &key),
            Read::Own(own) if own.contains(&key) => None,
            Read::Own(_) => blob_digest(model, &path, &key),
        };
        let mut file = fs::File::open(&path).map_err(|e| e.to_string())?;
        let before = file.metadata().map_err(|e| e.to_string())?;
        if !before.is_file() {
            return Err("model asset is not a regular file".into());
        }
        // (#1316: every weight file's header, read in full on every machine: a stage's engine
        // reads every file's names, dtypes and shapes, and the tensors of its layers' alone)
        if key.ends_with(".safetensors") && !key.contains('/') {
            let header = header_digest(&mut file, before.len())
                .map_err(|e| format!("model asset {key}: {e}"))?;
            assets.insert(format!("{key}{HEADER}"), header);
        }
        if let Some(digest) = claim {
            let blob = fs::canonicalize(&path).map_err(|e| e.to_string())?;
            if let Ok(stamp) = trusted(&file, &path)
                && held.len() < MOST_HELD
            {
                held.push((key.clone(), file, stamp));
            }
            claimed.push((key.clone(), blob));
            assets.insert(key, (before.len(), digest));
            continue;
        }
        let began = std::time::SystemTime::now();
        let stamped = match trusted(&file, &path) {
            Ok(stamp) => Some(stamp),
            Err(Untrusted::Writable(failing)) => {
                writable.push((failing, before.len()));
                None
            }
            Err(Untrusted::Unknown) => None,
        };
        let kept = known
            .and_then(|k| k.get(&key))
            .filter(|(s, _)| stamped.as_ref() == Some(s))
            .map(|(_, d)| d.clone());
        let read = kept.is_none();
        let hash = match kept {
            Some(hash) => hash,
            None => {
                let hash = starlings_security::catalog::fingerprint(&mut file, before.len())
                    .map_err(|e| format!("model asset {key}: {e:?}"))?;
                let after = file.metadata().map_err(|e| e.to_string())?;
                if before.len() != after.len()
                    || before.modified().ok() != after.modified().ok()
                    || stamp(&file, &path) != stamped
                {
                    return Err("model changed while hashing".into());
                }
                hash
            }
        };
        if let Some(s) = stamped.filter(|s| !read || settled(s, began)) {
            seal.insert(key.clone(), (s.clone(), hash.clone()));
            if held.len() < MOST_HELD {
                held.push((key.clone(), file, s));
            }
        }
        // (a blob read in full whose bytes are not the SHA-256 it is named by: named)
        if blob_digest(model, &path, &key).is_some_and(|named| named != hash) {
            wrong.push(key.clone());
        }
        assets.insert(key, (before.len(), hash));
    }
    if !assets.contains_key("config.json")
        || !assets.contains_key("tokenizer.json")
        || !assets.keys().any(|name| name.ends_with(".safetensors"))
    {
        return Err("model needs config.json, tokenizer.json and safetensors weights".into());
    }
    if let Read::Own(own) = read
        && let Some(name) = own.iter().find(|n| !assets.contains_key(*n))
    {
        return Err(format!(
            "the engine reads {}, which is not a file of this model",
            crate::cluster_plan::shown(name, 80)
        ));
    }
    if held.len() != files(&assets) {
        // (not every file can be checked by its stamp after loading: none is, all are read again)
        held.clear();
    }
    Ok(Sealed {
        assets,
        wrong,
        claimed,
        seal,
        held,
        writable,
    })
}

impl Sealed {
    /// Where files were read in full only because their group or others may write them (or
    /// their folder): what each start reads again for them, the files and folders that fail the
    /// rule, and a command that takes the write away from exactly those (#1316: an Ubuntu login's
    /// umask 002 makes every file it writes group-writable; a 59 GB release was read three
    /// times). None where there are none. The modes of files this program did not make are never
    /// changed by it.
    pub fn writable_note(&self, model: &Path) -> Option<String> {
        if self.writable.is_empty() {
            return None;
        }
        let bytes: u64 = self.writable.iter().map(|(_, b)| b).sum();
        let model = fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf());
        let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
        let home = home.and_then(|h| fs::canonicalize(&h).ok().or(Some(h)));
        Some(note(
            &model,
            home.as_deref(),
            &self.writable,
            self.writable.len(),
            bytes,
        ))
    }
    /// Whether every file is as it was: the same open files' stamps now as when they were
    /// hashed or kept, each name still that file (its device and inode), and no file more or
    /// fewer (#1316: the check after the engine has read them). False where any differs, or
    /// where the files were not all held: then they are hashed in full again.
    pub fn unchanged(&self, model: &Path) -> bool {
        !self.held.is_empty()
            && self
                .claimed
                .iter()
                .all(|(name, blob)| fs::canonicalize(model.join(name)).ok().as_ref() == Some(blob))
            && self.held.iter().all(|(name, file, was)| {
                let path = model.join(name);
                stamp(file, &path).as_ref() == Some(was)
                    && fs::File::open(&path)
                        .ok()
                        .and_then(|f| stamp(&f, &path))
                        .is_some_and(|s| s == *was)
            })
            && count(model).ok() == Some(files(&self.assets))
    }
}

/// A path in single quotes for a POSIX shell (a quote in it as `'\''`), where that can be pasted
/// safely: none where it has a control character (a newline would end the command) or is not
/// UTF-8.
fn quoted(path: &Path) -> Option<String> {
    let text = path.to_str()?;
    if text.chars().any(char::is_control) {
        return None;
    }
    Some(format!("'{}'", text.replace('\'', r"'\''")))
}

/// Why `path` (a file or folder failing the rule) is not one to name in a command, where it is
/// not (`refusal`, with whether this account owns it, from the path's own metadata, a link not
/// followed).
fn not_ours(path: &Path, model: &Path, home: Option<&Path>, folder: bool) -> Option<&'static str> {
    #[cfg(unix)]
    let owned = {
        use std::os::unix::fs::MetadataExt;
        let me = fs::metadata("/proc/self").map(|m| m.uid());
        fs::symlink_metadata(path)
            .ok()
            .zip(me.ok())
            .is_some_and(|(m, me)| m.uid() == me && !m.file_type().is_symlink())
    };
    #[cfg(not(unix))]
    let owned = false;
    refusal(path, model, home, folder, owned)
}

/// The decision of `not_ours`, in this order, the first that holds being the one said: the root
/// folder; the home folder or one holding it (`home`); a path this account does not own (`owned`
/// false: chmod would fail there, and a shared folder such as /tmp, or root's, is never one to
/// change); a folder holding the model folder (`model`), which is not the model's own. Where a
/// path is more than one of these, the earlier is said: /tmp holding a model folder in it is "not
/// this account's own". A link's target's folder that is none of these (a Hub snapshot's blobs)
/// is the model's own.
fn refusal(
    path: &Path,
    model: &Path,
    home: Option<&Path>,
    folder: bool,
    owned: bool,
) -> Option<&'static str> {
    if !path.is_absolute() || path.parent().is_none() {
        return Some("the root folder");
    }
    if home.is_some_and(|h| h.starts_with(path)) {
        return Some("a home folder or one holding it");
    }
    if !owned {
        return Some("not this account's own");
    }
    if folder && path != model && model.starts_with(path) {
        return Some("a folder holding the model folder, not the model's own");
    }
    None
}

/// `Sealed::writable_note`'s words: `files` files of `bytes` read again, and one command that
/// takes the write away from every path of `failing` (#1316: naming at most six, the third run's
/// note took four starts to clear 22 paths). The folders are named first (so nothing can be
/// added to them), then `find` takes the write from each failing file's folder's regular files of
/// this account, as they are when the command runs, following no link; a file whose folder is not
/// one to name is named itself. Each path quoted, never recursive; where one cannot be named
/// safely, the reason and no command.
fn note(
    model: &Path,
    home: Option<&Path>,
    failing: &[(Vec<std::path::PathBuf>, u64)],
    files: usize,
    bytes: u64,
) -> String {
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    let mut paths: Vec<(&Path, bool)> = Vec::new();
    for (each, _) in failing {
        for path in each {
            if !paths.iter().any(|(p, _)| *p == path.as_path()) {
                // (a folder first fails as a file's folder: the file's own path is the file)
                let folder = path.is_dir();
                paths.push((path, folder));
            }
        }
    }
    // (folders first: one folder may be the reason for many files)
    paths.sort_by_key(|(p, folder)| (!*folder, p.to_path_buf()));
    let said = format!(
        "{files} model file(s) ({}) can be written by their group or by others (their mode or \
         their folder's), so this machine reads them in full again before its stage starts and \
         after it loads ({} more each start).",
        gb(bytes),
        gb(2 * bytes)
    );
    let refused = |why: &str| {
        format!(
            "{said} One of the paths that may be written is {why}, so no command is given here: \
             check the modes of the model's files and their folders yourself."
        )
    };
    let unsayable = format!(
        "{said} A path that may be written has a character a shell line cannot carry (a newline \
         or another control character, or it is not UTF-8), so no command is given here: check \
         the modes of the model's files and their folders yourself."
    );
    // (each path to name: the folders, and the files whose folder is not one to name)
    let mut named: Vec<(String, bool)> = Vec::new();
    // (the folders whose own regular files are then taken: each a folder of a failing file)
    let mut searched: Vec<String> = Vec::new();
    for (path, folder) in &paths {
        if let Some(why) = not_ours(path, model, home, *folder) {
            return refused(why);
        }
        let Some(q) = quoted(path) else {
            return unsayable;
        };
        let parent = if *folder { None } else { path.parent() };
        match parent.filter(|f| not_ours(f, model, home, true).is_none()) {
            Some(parent) => {
                let Some(f) = quoted(parent) else {
                    return unsayable;
                };
                if !named.iter().any(|(n, _)| *n == f) {
                    named.push((f.clone(), true));
                }
                if !searched.contains(&f) {
                    searched.push(f);
                }
            }
            None if !named.iter().any(|(n, _)| *n == q) => named.push((q, *folder)),
            None => {}
        }
    }
    // The folders first, so nothing can be added to them, then their regular files of this
    // account as they are when the command runs (a link, or another account's file, added since
    // is not touched: `find` follows no link here).
    let find = if searched.is_empty() {
        String::new()
    } else {
        format!(
            " && find {} -maxdepth 1 -type f -user \"$(id -u)\" -exec chmod g-w,o-w -- {{}} +",
            searched.join(" ")
        )
    };
    // Each path checked in the command itself to be what it was (a real folder, or a regular
    // file) and not a link: `chmod` follows a link, so a path swapped for one before the command
    // is run would take the write from what the link leads to.
    let guard: String = named
        .iter()
        .map(|(q, folder)| {
            format!(
                "[ {} {q} ] && [ ! -L {q} ] && ",
                if *folder { "-d" } else { "-f" }
            )
        })
        .collect();
    let all: Vec<&str> = named.iter().map(|(q, _)| q.as_str()).collect();
    format!(
        "{said} If nobody else should write them, this takes the write away from every path that \
         may be written: {guard}chmod g-w,o-w -- {}{find}",
        all.join(" ")
    )
}

/// The files `sealed` would take, counted without opening them.
fn count(model: &Path) -> Result<usize, String> {
    own(model).map(|files| files.len())
}

/// Where a machine's daemon in `state` keeps the seal of the model whose files are `digest`: a
/// directory of the model's own where one was made for it (a machine that serves several), else
/// `state`.
pub fn sealed_at(state: &Path, digest: &Digest) -> PathBuf {
    let own = state.join("models").join(&digest.as_str()[..16]);
    match own.is_dir() {
        true => own,
        false => state.to_path_buf(),
    }
}
/// The seal kept in `directory` for the model at `model` (canonical) whose files are `digest`
/// (where it is known): its files, or None where there is none, it is of another model path or
/// digest, it cannot be read, or anything in it is odd (then every file is hashed in full). The
/// second value: whether `--verify-files` was given (every file always hashed in full).
pub fn read_seal(directory: &Path, model: &Path, digest: Option<&Digest>) -> (Option<Seal>, bool) {
    use std::io::Read;
    let kept = (|| {
        let file = starlings_security::PrivateDir::open(directory)
            .ok()?
            .open_file(SEAL_FILE)
            .ok()?;
        let mut bytes = Vec::new();
        file.take(MAX_SEAL + 1).read_to_end(&mut bytes).ok()?;
        if bytes.len() as u64 > MAX_SEAL {
            return None;
        }
        serde_json::from_slice::<Kept>(&bytes).ok()
    })();
    let Some(kept) = kept else {
        return (None, false);
    };
    if kept.verify_files {
        return (None, true);
    }
    let canonical = fs::canonicalize(model).ok();
    let ours = canonical.as_deref() == Some(kept.model.as_path())
        && digest.is_none_or(|d| *d == kept.digest);
    (ours.then_some(kept.files), false)
}

/// Write the seal of the model at `model` whose files are `digest` to `directory` (`SEAL_FILE`),
/// owner-only and atomically; with `verify_files`, only that word (no file is kept).
pub fn write_seal(
    directory: &Path,
    model: &Path,
    digest: &Digest,
    seal: &Seal,
    verify_files: bool,
) -> Result<(), String> {
    let kept = Kept {
        model: fs::canonicalize(model).map_err(|e| e.to_string())?,
        digest: digest.clone(),
        verify_files,
        files: if verify_files {
            Seal::new()
        } else {
            seal.clone()
        },
    };
    let bytes = serde_json::to_vec(&kept).map_err(|e| e.to_string())?;
    starlings_security::PrivateDir::open(directory)
        .and_then(|d| d.write_atomic_durable(SEAL_FILE, &bytes))
        .map_err(|e| format!("{SEAL_FILE}: {e:?}"))
}

/// The identity of a model's files (`digest`).
pub fn identity(assets: &Assets) -> Result<Digest, String> {
    starlings_protocol::content_hash(&(1u32, assets)).map_err(|e| format!("model identity: {e:?}"))
}

/// The most files a listing names (`listing`): a code with it still fits one pasted line.
pub const MAX_LISTED: usize = 64;
/// Hex digits of a name's tag and of a file's in a listing.
const TAG: usize = 6;

fn tag(text: &str) -> String {
    starlings_protocol::byte_digest(text.as_bytes()).as_str()[..TAG].to_owned()
}

/// Each file as another machine can compare it with its own, in name order: a tag of its name and
/// a tag of its digest (6 hex digits each). Empty past `MAX_LISTED` files: then only the whole
/// digest is compared.
pub fn listing(assets: &Assets) -> String {
    if assets.len() > MAX_LISTED {
        return String::new();
    }
    assets
        .iter()
        .map(|(name, (_, digest))| format!("{}{}", tag(name), &digest.as_str()[..TAG]))
        .collect()
}

/// Which files differ between this machine's (`mine`) and another's (`theirs`, its `listing`), in
/// words: the files of this machine whose bytes differ there or that are only here, and how many
/// are only there. None where the other machine sent no listing (or not one `listing` makes).
pub fn which_differ(mine: &Assets, theirs: &str, here: &str, there: &str) -> Option<String> {
    let entry = 2 * TAG;
    if theirs.is_empty()
        || !theirs.len().is_multiple_of(entry)
        || theirs.len() / entry > MAX_LISTED
        || !theirs
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }
    let theirs: BTreeMap<&str, &str> = (0..theirs.len() / entry)
        .map(|i| theirs[i * entry..(i + 1) * entry].split_at(TAG))
        .collect();
    let named = |names: Vec<&String>| {
        let shown: Vec<String> = names
            .iter()
            .take(8)
            .map(|n| crate::cluster_plan::shown(n, 80))
            .collect();
        match names.len() {
            n if n > 8 => format!("{} and {} more", shown.join(", "), n - 8),
            _ => shown.join(", "),
        }
    };
    let (mut changed, mut only_here) = (Vec::new(), Vec::new());
    for (name, (_, digest)) in mine {
        match theirs.get(tag(name).as_str()) {
            Some(t) if *t != &digest.as_str()[..TAG] => changed.push(name),
            Some(_) => {}
            None => only_here.push(name),
        }
    }
    let ours: std::collections::BTreeSet<String> = mine.keys().map(|n| tag(n)).collect();
    let only_there = theirs.keys().filter(|t| !ours.contains(**t)).count();
    let mut words = Vec::new();
    if !changed.is_empty() {
        words.push(format!("different bytes in {}", named(changed)));
    }
    if !only_here.is_empty() {
        words.push(format!("only on {here}: {}", named(only_here)));
    }
    if only_there > 0 {
        words.push(format!(
            "{only_there} file{} only on {there}",
            if only_there == 1 { "" } else { "s" }
        ));
    }
    (!words.is_empty()).then(|| words.join("; "))
}

/// What a model directory holds, in words another machine's are named beside: a pack (its
/// glyd.json's format and level), or a release (its weight files and their bytes). The words name
/// files; `digest` is what proves two machines hold the same ones.
pub fn kind(model: &Path) -> String {
    let manifest: Option<serde_json::Value> = fs::read(model.join("glyd.json"))
        .ok()
        .filter(|b| b.len() <= 1 << 20)
        .and_then(|b| serde_json::from_slice(&b).ok());
    let word = |v: &serde_json::Value| -> String {
        v.as_str()
            .unwrap_or("")
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '.')
            .take(24)
            .collect()
    };
    if let Some(m) = manifest {
        let level = match word(&m["level"]) {
            l if l.is_empty() => format!("layout {}", word(&m["layout"])),
            l => l,
        };
        return format!("a {} pack at {level}", word(&m["format"]));
    }
    let (mut files, mut bytes) = (0u64, 0u64);
    for entry in fs::read_dir(model).into_iter().flatten().flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().ends_with(".safetensors") {
            files += 1;
            bytes += fs::metadata(entry.path()).map_or(0, |m| m.len());
        }
    }
    format!(
        "a release of {files} weight file{} ({:.1} GB)",
        if files == 1 { "" } else { "s" },
        bytes as f64 / 1e9
    )
}

pub fn verify(model: &Path, expected: &Digest) -> Result<(), String> {
    verify_sealed(model, expected, None, Read::All).map(|_| ())
}

/// `verify`, reading only the files `read` says, and of those only the ones whose stamp is not the
/// one in `known` (#1316); what was found, with the files held for `recheck`. A weight file not
/// read counts by the digest the Hub's cache names it by: the approved digest holds it all the
/// same, and the machine that loads it reads it.
pub fn verify_sealed(
    model: &Path,
    expected: &Digest,
    known: Option<&Seal>,
    read: Read<'_>,
) -> Result<Sealed, String> {
    let found = sealed_reading(model, known, read)?;
    if &identity(&found.assets)? != expected {
        let named: Vec<String> = found
            .wrong
            .iter()
            .take(8)
            .map(|n| crate::cluster_plan::shown(n, 120))
            .collect();
        return Err(match named.is_empty() {
            true => {
                "model files changed; approve the checkpoint again in a new state directory".into()
            }
            false => format!(
                "model files changed: the bytes of {} are not the release's (not the SHA-256 \
                 its name in the Hugging Face cache says); fetch the file again, or approve the \
                 checkpoint again in a new state directory",
                named.join(", ")
            ),
        });
    }
    Ok(found)
}

/// The check after the engine has read the files (#1316): where every file is as `before` found
/// it (`Sealed::unchanged`), nothing is read; else every file is hashed in full and compared with
/// the approved digest, refused as `verify` refuses.
pub fn recheck(
    model: &Path,
    expected: &Digest,
    before: Sealed,
    read: Read<'_>,
) -> Result<Sealed, String> {
    if before.unchanged(model) {
        return Ok(before);
    }
    drop(before);
    verify_sealed(model, expected, None, read)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The command `note` gives for `named` paths and the folders whose files it takes.
    #[cfg(target_os = "linux")]
    fn command(named: &str, folders: &str) -> String {
        format!(
            "chmod g-w,o-w -- {named} && find {folders} -maxdepth 1 -type f -user \"$(id -u)\" \
             -exec chmod g-w,o-w -- {{}} +"
        )
    }

    /// A model of three files, written more than SETTLED ago (so that they may be kept by their
    /// stamps), its directory, the digest of its files, and whether its filesystem keeps fine
    /// change times (else nothing is ever kept, which the tests then hold instead).
    fn settled_model() -> (tempfile::TempDir, std::path::PathBuf, Digest, bool) {
        let dir = crate::private_tempdir().unwrap();
        let model = dir.path().join("model");
        fs::create_dir(&model).unwrap();
        for (name, bytes) in [
            ("config.json", &b"{}"[..]),
            ("tokenizer.json", b"{}"),
            ("model.safetensors", b"weights"),
        ] {
            fs::write(model.join(name), bytes).unwrap();
        }
        // (writable by nobody else, whatever the umask: else nothing is kept by its stamp)
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for (path, mode) in [(model.clone(), 0o755), (model.join("config.json"), 0o644)]
                .into_iter()
                .chain(["tokenizer.json", "model.safetensors"].map(|n| (model.join(n), 0o644)))
            {
                fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
            }
        }
        let config = model.join("config.json");
        let trusted = stamp(&fs::File::open(&config).unwrap(), &config).is_some();
        if trusted {
            std::thread::sleep(SETTLED + std::time::Duration::from_millis(200));
        }
        let truth = digest(&model).unwrap();
        (dir, model, truth, trusted)
    }
    /// Other bytes of the same length in the weights, the modification time put back.
    fn changed_with_mtime_put_back(model: &Path) {
        let path = model.join("model.safetensors");
        let was = fs::metadata(&path).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&path, b"WEIGHTS").unwrap();
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(was)
            .unwrap();
        assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), was);
    }

    /// #1316 (the review of the start-up change): a kept digest is used only for a file whose
    /// stamp, from its open handle, is the one kept; content changed with its modification time
    /// put back has another change time, so it is read and refused, as `join` and a stage's
    /// saved restart check it; a file changed within SETTLED of its hash is never kept; on a
    /// filesystem not known to keep fine change times nothing is kept.
    #[test]
    fn content_changed_with_its_mtime_put_back_is_refused_at_join_and_restart() {
        let (_dir, model, truth, trusted) = settled_model();
        let first = sealed(&model, None).unwrap();
        if !trusted {
            assert!(first.seal.is_empty() && first.held.is_empty());
            changed_with_mtime_put_back(&model);
            assert!(verify_sealed(&model, &truth, Some(&first.seal), Read::All).is_err());
            return;
        }
        assert_eq!(first.seal.len(), 3);
        assert_eq!(identity(&first.assets).unwrap(), truth);
        // (kept, not read: a made-up digest kept for an unchanged file comes back)
        let made_up = starlings_protocol::byte_digest(b"never read");
        let mut forged = first.seal.clone();
        forged.get_mut("model.safetensors").unwrap().1 = made_up.clone();
        assert_eq!(
            sealed(&model, Some(&forged)).unwrap().assets["model.safetensors"].1,
            made_up
        );
        changed_with_mtime_put_back(&model);
        // (`join` and the stage's start compare with the approved digest)
        let e = verify_sealed(&model, &truth, Some(&first.seal), Read::All)
            .err()
            .unwrap();
        assert!(e.contains("model files changed"), "{e}");
        // (changed just now: read, and not kept)
        let fresh = sealed(&model, Some(&forged)).unwrap();
        assert_ne!(fresh.assets["model.safetensors"].1, made_up);
        assert!(!fresh.seal.contains_key("model.safetensors"));
        assert!(fresh.held.is_empty());
    }

    /// #1316: a file another account or the group may write, or one in such a directory, is
    /// never kept by its stamp: it is read in full every time.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_file_others_may_write_is_always_read() {
        use std::os::unix::fs::PermissionsExt;
        let (_dir, model, _, trusted) = settled_model();
        if !trusted {
            return;
        }
        let weights = model.join("model.safetensors");
        fs::set_permissions(&weights, fs::Permissions::from_mode(0o664)).unwrap();
        assert!(stamp(&fs::File::open(&weights).unwrap(), &weights).is_none());
        fs::set_permissions(&weights, fs::Permissions::from_mode(0o644)).unwrap();
        fs::set_permissions(&model, fs::Permissions::from_mode(0o775)).unwrap();
        assert!(stamp(&fs::File::open(&weights).unwrap(), &weights).is_none());
        assert!(sealed(&model, None).unwrap().seal.is_empty());
    }

    /// #1316 (the second run on three machines): an Ubuntu login's files, 0664 in 0775 folders
    /// (its umask 002), are not kept by their stamps even where their group is the account's own:
    /// who is in a group is not asked (a directory service, systemd's user records or an
    /// `initgroups` source may add members /etc/group does not name). They are read in full, and
    /// `up` and `join` say so once: what each start reads again, and a command naming exactly the
    /// files and folders that fail the rule. Made 0644 in 0755, the same files are kept.
    #[cfg(target_os = "linux")]
    #[test]
    fn group_writable_files_of_our_own_group_are_read_and_named_once() {
        use std::os::unix::fs::PermissionsExt;
        let (_dir, model, truth, trusted) = settled_model();
        if !trusted {
            return;
        }
        let none = verify_sealed(&model, &truth, None, Read::All).unwrap();
        assert!(none.writable_note(&model).is_none());
        assert_eq!(none.seal.len(), 3);
        fs::set_permissions(&model, fs::Permissions::from_mode(0o775)).unwrap();
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            fs::set_permissions(model.join(name), fs::Permissions::from_mode(0o664)).unwrap();
        }
        let found = verify_sealed(&model, &truth, Some(&none.seal), Read::All).unwrap();
        assert!(found.seal.is_empty());
        let note = found.writable_note(&model).unwrap();
        let folder = fs::canonicalize(&model).unwrap();
        assert!(
            note.starts_with("3 model file(s) (0.0 GB) can be written by their group"),
            "{note}"
        );
        // (exactly the folder and the three files, quoted, after `--`; never recursive)
        let q = |p: &Path| format!("'{}'", p.display());
        assert!(note.ends_with(&command(&q(&folder), &q(&folder))), "{note}");
        assert!(!note.contains("-R"), "{note}");
        fs::set_permissions(&model, fs::Permissions::from_mode(0o755)).unwrap();
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            fs::set_permissions(model.join(name), fs::Permissions::from_mode(0o644)).unwrap();
        }
        std::thread::sleep(SETTLED + std::time::Duration::from_millis(200));
        let again = verify_sealed(&model, &truth, None, Read::All).unwrap();
        assert_eq!(again.seal.len(), 3);
        assert!(again.writable_note(&model).is_none());
    }

    /// #1316, the third run: a Hub cache of 21 weight files and its folders, group-writable,
    /// was named six paths at a time, so its command had to be run four times. Now one command
    /// covers every path (the blobs folder first, then its regular files of this account as they
    /// are when it runs); run once through a shell, the next start reads none again, a link put
    /// in the folder since is not followed, and a file added since is covered.
    #[cfg(target_os = "linux")]
    #[test]
    fn one_command_takes_the_write_from_every_path() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let set = |p: &Path, m: u32| fs::set_permissions(p, fs::Permissions::from_mode(m)).unwrap();
        let dir = crate::private_tempdir().unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();
        let repo = root.join("hub/models--org--name");
        let (blobs, snap) = (repo.join("blobs"), repo.join("snapshots/abc"));
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap).unwrap();
        let mut names: Vec<String> = ["config.json", "tokenizer.json"].map(String::from).to_vec();
        names.extend((1..=20).map(|k| format!("model-{k:05}-of-00020.safetensors")));
        for (k, name) in names.iter().enumerate() {
            // (a blob's name is its digest; one with a space and a quote here)
            let blob = blobs.join(if k == 3 {
                "a b'c".into()
            } else {
                format!("{k:040x}")
            });
            fs::write(&blob, b"{}").unwrap();
            set(&blob, 0o664);
            symlink(&blob, snap.join(name)).unwrap();
        }
        set(&blobs, 0o775);
        set(&snap, 0o755);
        let probe = blobs.join(format!("{:040x}", 0));
        set(&probe, 0o644);
        set(&blobs, 0o755);
        if stamp(&fs::File::open(&probe).unwrap(), &probe).is_none() {
            return;
        }
        set(&probe, 0o664);
        set(&blobs, 0o775);
        let repo_mode = fs::metadata(&repo).unwrap().permissions().mode();
        let found = sealed(&snap, None).unwrap();
        assert_eq!(found.writable.len(), 22);
        let bytes = found.writable.iter().map(|(_, b)| b).sum();
        let said = note(&snap, None, &found.writable, found.writable.len(), bytes);
        let q = format!("'{}'", blobs.display());
        assert!(said.starts_with("22 model file(s)"), "{said}");
        let ran = said.split_once("may be written: ").unwrap().1.to_string();
        // (the folder checked in the command itself to be a real folder, not a link: #1329)
        assert_eq!(
            ran,
            format!("[ -d {q} ] && [ ! -L {q} ] && {}", command(&q, &q))
        );
        // (the blobs folder swapped for a link to another folder before the command is run:
        // the command stops at its check, and the folder the link leads to is not touched)
        let elsewhere = root.join("elsewhere");
        fs::create_dir_all(&elsewhere).unwrap();
        fs::write(elsewhere.join("f"), b"x").unwrap();
        set(&elsewhere.join("f"), 0o664);
        set(&elsewhere, 0o775);
        let kept = repo.join("blobs-kept");
        fs::rename(&blobs, &kept).unwrap();
        symlink(&elsewhere, &blobs).unwrap();
        let swapped = std::process::Command::new("/bin/sh")
            .args(["-c", &ran])
            .status()
            .unwrap();
        assert!(!swapped.success(), "the command ran through a link");
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            (mode(&elsewhere), mode(&elsewhere.join("f"))),
            (0o775, 0o664)
        );
        fs::remove_file(&blobs).unwrap();
        fs::rename(&kept, &blobs).unwrap();
        // (between the note and its command: a link in the blobs to a file outside, which is not
        // touched, and a file of this account, which is)
        let outside = root.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("theirs"), b"x").unwrap();
        set(&outside.join("theirs"), 0o664);
        symlink(outside.join("theirs"), blobs.join("zz-link")).unwrap();
        fs::write(blobs.join("added later"), b"x").unwrap();
        set(&blobs.join("added later"), 0o664);
        let command = ran;
        assert_eq!(said.matches(" more each start").count(), 1, "{said}");
        assert!(!said.contains("-R") && !said.contains("again)"), "{said}");
        let ran = std::process::Command::new("/bin/sh")
            .args(["-c", &command])
            .status()
            .unwrap();
        assert!(ran.success());
        assert_eq!(
            mode(&outside.join("theirs")),
            0o664,
            "a link's target is not touched"
        );
        assert_eq!(mode(&blobs.join("added later")), 0o644);
        assert_eq!(mode(&blobs), 0o755);
        std::thread::sleep(SETTLED + std::time::Duration::from_millis(200));
        let again = sealed(&snap, None).unwrap();
        assert!(again.writable.is_empty(), "{:?}", again.writable);
        assert_eq!(again.seal.len(), 22);
        // (nothing outside the blobs changed: the repository's folder is as it was)
        assert_eq!(fs::metadata(&repo).unwrap().permissions().mode(), repo_mode);
    }

    /// #1316 (review): the command names only the paths that fail the rule, each quoted for a
    /// shell after `--`, never recursive, never `/`, a home folder, a folder holding the model's,
    /// or one not this account's; where a path cannot be said safely, the reason and no command.
    /// A Hub cache (a snapshot's links into its blobs), links into another tree, a space and a
    /// quote, a newline, a leading dash.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_command_names_only_the_paths_that_fail_quoted() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let set = |p: &Path, m: u32| fs::set_permissions(p, fs::Permissions::from_mode(m)).unwrap();
        let dir = crate::private_tempdir().unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();
        let files = |folder: &Path, mode: u32| {
            fs::create_dir_all(folder).unwrap();
            for (name, bytes) in [
                ("config.json", &b"{}"[..]),
                ("tokenizer.json", b"{}"),
                ("model.safetensors", b"weights"),
            ] {
                fs::write(folder.join(name), bytes).unwrap();
                set(&folder.join(name), mode);
            }
        };
        // (the note's words with no home folder: this machine's HOME does not decide them)
        let note = |model: &Path| {
            let found = sealed(model, None).unwrap();
            (!found.writable.is_empty()).then(|| {
                let bytes = found.writable.iter().map(|(_, b)| b).sum();
                super::note(model, None, &found.writable, found.writable.len(), bytes)
            })
        };
        let trusted = {
            files(&root.join("probe"), 0o644);
            set(&root.join("probe"), 0o755);
            let c = root.join("probe/config.json");
            stamp(&fs::File::open(&c).unwrap(), &c).is_some()
        };
        if !trusted {
            return;
        }
        let q = |p: &Path| format!("'{}'", p.display());
        // A Hub cache: the snapshot's links into the repository's blobs, 0664 in a 0775 blobs.
        let repo = root.join("hub/models--org--name");
        let (blobs, snap) = (repo.join("blobs"), repo.join("snapshots/abc"));
        files(&blobs, 0o664);
        set(&blobs, 0o775);
        fs::create_dir_all(&snap).unwrap();
        set(&snap, 0o755);
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            symlink(format!("../../blobs/{name}"), snap.join(name)).unwrap();
        }
        let said = note(&snap).unwrap();
        assert!(said.ends_with(&command(&q(&blobs), &q(&blobs))), "{said}");
        assert!(
            !said.contains(&format!("{} ", q(&repo))) && !said.contains("-R"),
            "{said}"
        );
        // Links into another tree: that tree's folder holding the real files is named, not the
        // common parent of the two.
        let (model, other) = (root.join("trees/model"), root.join("trees/other"));
        files(&other, 0o644);
        set(&other, 0o775);
        fs::create_dir_all(&model).unwrap();
        set(&model, 0o755);
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            symlink(other.join(name), model.join(name)).unwrap();
        }
        let said = note(&model).unwrap();
        assert!(
            said.ends_with(&format!("chmod g-w,o-w -- {}", q(&other))),
            "{said}"
        );
        // A link to a file in a folder that holds the model folder: no command, the reason.
        set(&other, 0o755);
        fs::write(root.join("trees/loose.bin"), b"x").unwrap();
        set(&root.join("trees/loose.bin"), 0o644);
        set(&root.join("trees"), 0o775);
        fs::remove_file(model.join("model.safetensors")).unwrap();
        symlink(
            root.join("trees/loose.bin"),
            model.join("model.safetensors"),
        )
        .unwrap();
        let said = note(&model).unwrap();
        assert!(!said.contains("chmod"), "{said}");
        assert!(said.contains("a folder holding the model folder"), "{said}");
        set(&root.join("trees"), 0o755);
        // A space and a quote, and a leading dash: quoted, after `--`.
        let odd = root.join("-rf my model's");
        files(&odd, 0o664);
        set(&odd, 0o755);
        let said = note(&odd).unwrap();
        let expected = format!("'{}'", odd.display()).replace("model's", r"model'\''s");
        assert!(said.ends_with(&command(&expected, &expected)), "{said}");
        // A newline: no command.
        let newline = root.join("two\nlines");
        files(&newline, 0o664);
        set(&newline, 0o755);
        let said = note(&newline).unwrap();
        assert!(!said.contains("chmod"), "{said}");
        assert!(said.contains("a newline"), "{said}");
        // The decision on made-up paths and owners, whatever this machine's folders are: the root
        // folder, a home folder or one holding it, a path another account owns, a folder holding
        // the model folder; where several hold, the first in that order.
        let (model, home) = (Path::new("/t/hub/snap"), Some(Path::new("/h/me")));
        let said =
            |p: &str, folder: bool, owned: bool| refusal(Path::new(p), model, home, folder, owned);
        assert_eq!(said("/", true, true), Some("the root folder"));
        assert_eq!(
            said("/h/me", true, true),
            Some("a home folder or one holding it")
        );
        assert_eq!(
            said("/h", true, false),
            Some("a home folder or one holding it")
        );
        assert_eq!(said("/t/x", true, false), Some("not this account's own"));
        assert_eq!(
            said("/t", true, false),
            Some("not this account's own"),
            "/tmp holding the model"
        );
        assert_eq!(
            said("/t/hub", true, true),
            Some("a folder holding the model folder, not the model's own")
        );
        assert_eq!(
            said("/t/hub/snap", true, true),
            None,
            "the model folder itself"
        );
        assert_eq!(
            said("/t/hub/blobs", true, true),
            None,
            "a link target's folder"
        );
        assert_eq!(said("/t/hub/blobs/f", false, true), None);
        assert_eq!(
            said("/t/hub/blobs/f", false, false),
            Some("not this account's own")
        );
        assert_eq!(
            refusal(Path::new("/t/hub"), model, None, false, true),
            None,
            "a file"
        );
        assert_eq!(quoted(Path::new("/a/b'c")).unwrap(), r"'/a/b'\''c'");
        assert_eq!(quoted(Path::new("/a/b\nc")), None);
    }

    /// #1316: the write bits decide, not who is in the group. Where a file has an access control
    /// list, its group bits are the list's mask: a named other account given write shows there,
    /// and the file is not kept (on a filesystem that takes ACLs, with `setfacl`; the decision on
    /// the same modes everywhere). A file of our own group with its group's write bit is never
    /// ours alone, whatever /etc/group says.
    #[test]
    fn a_group_or_acl_writer_is_never_trusted() {
        let me = 1000;
        assert!(only_ours(me, me, 0o100644));
        assert!(only_ours(me, 0, 0o100644));
        assert!(!only_ours(me, 1001, 0o100644));
        // (an ACL's mask with write, as `u:eve:rw` sets it, shows as the group's write bit)
        assert!(!only_ours(me, me, 0o100664));
        assert!(!only_ours(me, me, 0o100646));
        assert!(!only_ours(me, me, 0o40775));
        #[cfg(target_os = "linux")]
        {
            let (_dir, model, _, trusted) = settled_model();
            let weights = model.join("model.safetensors");
            let acl = std::process::Command::new("setfacl")
                .args(["-m", "u:nobody:rw"])
                .arg(&weights)
                .status()
                .is_ok_and(|s| s.success());
            if trusted && acl {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(fs::metadata(&weights).unwrap().mode() & 0o020, 0o020);
                assert!(stamp(&fs::File::open(&weights).unwrap(), &weights).is_none());
            }
        }
    }

    /// #1316: the check after the engine has read the files compares the same open files'
    /// stamps: unchanged, nothing is read; content changed with its modification time put back
    /// is hashed in full and refused.
    #[test]
    fn content_changed_with_its_mtime_put_back_while_loading_is_refused() {
        let (_dir, model, truth, trusted) = settled_model();
        let before = verify_sealed(&model, &truth, None, Read::All).unwrap();
        assert_eq!(before.held.is_empty(), !trusted);
        let before = recheck(&model, &truth, before, Read::All).unwrap();
        changed_with_mtime_put_back(&model);
        assert!(!before.unchanged(&model));
        let e = recheck(&model, &truth, before, Read::All).err().unwrap();
        assert!(e.contains("model files changed"), "{e}");
    }

    /// #1316: the kept list is read only where it is of this model's canonical path and digest;
    /// one of another, an unreadable one, and one with an unknown field are none (a full hash);
    /// `--verify-files` is kept as a word and gives no files. Owner-only.
    #[cfg(unix)]
    #[test]
    fn a_kept_list_is_bound_to_the_model_and_its_digest() {
        let (dir, model, truth, _) = settled_model();
        let found = sealed(&model, None).unwrap();
        let state = dir.path().join("state");
        starlings_security::PrivateDir::ensure(&state).unwrap();
        assert_eq!(read_seal(&state, &model, None), (None, false));
        write_seal(&state, &model, &truth, &found.seal, false).unwrap();
        assert_eq!(
            read_seal(&state, &model, Some(&truth)),
            (Some(found.seal.clone()), false)
        );
        assert_eq!(read_seal(&state, &model, None).0, Some(found.seal.clone()));
        let other = starlings_protocol::byte_digest(b"other");
        assert_eq!(read_seal(&state, &model, Some(&other)), (None, false));
        let elsewhere = dir.path().join("copy");
        fs::create_dir(&elsewhere).unwrap();
        assert_eq!(read_seal(&state, &elsewhere, Some(&truth)), (None, false));
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(state.join(SEAL_FILE))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o077, 0);
        let mut odd: serde_json::Value =
            serde_json::from_slice(&fs::read(state.join(SEAL_FILE)).unwrap()).unwrap();
        odd["more"] = 1.into();
        starlings_security::PrivateDir::open(&state)
            .unwrap()
            .write_atomic_durable(SEAL_FILE, odd.to_string().as_bytes())
            .unwrap();
        assert_eq!(read_seal(&state, &model, Some(&truth)), (None, false));
        write_seal(&state, &model, &truth, &found.seal, true).unwrap();
        assert_eq!(read_seal(&state, &model, Some(&truth)), (None, true));
    }

    #[test]
    fn identity_covers_bytes_names_and_templates_but_not_absolute_paths() {
        let a = crate::private_tempdir().unwrap();
        let b = crate::private_tempdir().unwrap();
        for root in [a.path(), b.path()] {
            for (name, bytes) in [
                ("config.json", b"config".as_slice()),
                ("tokenizer.json", b"tokens"),
                ("model.safetensors", b"weights"),
            ] {
                fs::write(root.join(name), bytes).unwrap();
            }
            fs::create_dir(root.join("chat_templates")).unwrap();
            fs::write(root.join("chat_templates/default.jinja"), b"template").unwrap();
        }
        let approved = digest(a.path()).unwrap();
        assert_eq!(approved, digest(b.path()).unwrap());
        assert_eq!(kind(a.path()), "a release of 1 weight file (0.0 GB)");
        fs::write(
            a.path().join("glyd.json"),
            br#"{"format": "glyd-v7", "layout": "i5", "level": "linnet\u001b[2J"}"#,
        )
        .unwrap();
        assert_eq!(kind(a.path()), "a glyd-v7 pack at linnet2J");
        assert_ne!(digest(a.path()).unwrap(), approved);
        fs::remove_file(a.path().join("glyd.json")).unwrap();
        for name in [
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "chat_templates/default.jinja",
        ] {
            let path = b.path().join(name);
            let original = fs::read(&path).unwrap();
            fs::write(&path, vec![b'x'; original.len()]).unwrap();
            assert!(verify(b.path(), &approved).is_err(), "{name}");
            fs::write(&path, original).unwrap();
        }
        // (another tool's copy of the same model)
        for name in [
            ".gitattributes",
            "figure.png",
            "modeling_x.py",
            "pytorch_model.bin",
        ] {
            fs::write(b.path().join(name), b"not the model's").unwrap();
        }
        fs::create_dir(b.path().join("original")).unwrap();
        fs::write(b.path().join("original/config.json"), b"{}").unwrap();
        assert_eq!(digest(b.path()).unwrap(), approved);
        assert_eq!(
            Some(count(b.path()).unwrap()),
            assets(b.path()).ok().as_ref().map(files)
        );
        // (the template of a release that gives its chat format as code is the model's)
        fs::create_dir(b.path().join("tokenizer-compat")).unwrap();
        assert_eq!(digest(b.path()).unwrap(), approved);
        fs::write(b.path().join(COMPAT_TEMPLATE), b"template").unwrap();
        assert!(assets(b.path()).unwrap().contains_key(COMPAT_TEMPLATE));
        assert!(verify(b.path(), &approved).is_err());
        fs::remove_file(b.path().join(COMPAT_TEMPLATE)).unwrap();
        fs::write(b.path().join("extra.safetensors"), b"extra").unwrap();
        assert!(verify(b.path(), &approved).is_err());
        fs::remove_file(b.path().join("extra.safetensors")).unwrap();
        fs::remove_file(b.path().join("tokenizer.json")).unwrap();
        assert!(digest(b.path()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn hub_blob_symlinks_are_hashed_and_directory_symlinks_are_refused() {
        let root = crate::private_tempdir().unwrap();
        let blob = tempfile::NamedTempFile::new().unwrap();
        fs::write(blob.path(), b"weights").unwrap();
        fs::write(root.path().join("config.json"), b"{}").unwrap();
        fs::write(root.path().join("tokenizer.json"), b"{}").unwrap();
        std::os::unix::fs::symlink(blob.path(), root.path().join("model.safetensors")).unwrap();
        let approved = digest(root.path()).unwrap();
        fs::write(blob.path(), b"changed").unwrap();
        assert!(verify(root.path(), &approved).is_err());
        std::os::unix::fs::symlink(root.path(), root.path().join("chat_templates")).unwrap();
        assert!(digest(root.path()).is_err());
    }

    /// A safetensors file of one tensor `w` of `data`'s bytes.
    #[cfg(target_os = "linux")]
    fn weights(data: &[u8]) -> Vec<u8> {
        let head = format!(
            r#"{{"w":{{"dtype":"U8","shape":[{n}],"data_offsets":[0,{n}]}}}}"#,
            n = data.len()
        );
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend(head.as_bytes());
        bytes.extend(data);
        bytes
    }

    /// A model in the Hugging Face cache's layout: `blobs/` named by each weight file's SHA-256,
    /// `snapshots/REV/` with the small files and a link to each blob. The snapshot folder. The
    /// blobs and their folder only this account may write, whatever the umask.
    #[cfg(target_os = "linux")]
    fn hub_model(root: &Path, weights: &[(&str, Vec<u8>)]) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let (blobs, snapshot) = (root.join("blobs"), root.join("snapshots/rev"));
        fs::create_dir_all(&blobs).unwrap();
        fs::set_permissions(&blobs, fs::Permissions::from_mode(0o755)).unwrap();
        fs::create_dir_all(&snapshot).unwrap();
        fs::write(snapshot.join("config.json"), b"{}").unwrap();
        fs::write(snapshot.join("tokenizer.json"), b"{}").unwrap();
        for (name, bytes) in weights {
            let sha = starlings_protocol::byte_digest(bytes);
            fs::write(blobs.join(sha.as_str()), bytes).unwrap();
            fs::set_permissions(blobs.join(sha.as_str()), fs::Permissions::from_mode(0o644))
                .unwrap();
            std::os::unix::fs::symlink(
                format!("../../blobs/{}", sha.as_str()),
                snapshot.join(name),
            )
            .unwrap();
        }
        snapshot
    }

    /// A byte changed in the blob of the link `name` of `snapshot` (its last: a tensor's; or its
    /// first, its header's), its name and length kept.
    #[cfg(target_os = "linux")]
    fn change_blob(snapshot: &Path, name: &str, header: bool) {
        let blob = fs::canonicalize(snapshot.join(name)).unwrap();
        let mut bytes = fs::read(&blob).unwrap();
        let at = if header { 9 } else { bytes.len() - 1 };
        bytes[at] ^= 1;
        fs::write(&blob, bytes).unwrap();
    }

    /// #1316: before the plan a machine reads the small files and every weight file's header, and
    /// lists each weight file the Hub's cache names by its SHA-256 by that name, its tensors
    /// unread; the digest is the one a full read gives. After the plan a stage reads the weight
    /// files of its layers: a byte of a tensor changed in a file of another stage's layers is not
    /// read here (and is caught by the stage that reads it), one in its own is caught here; a
    /// byte of any file's header is caught everywhere. A file that is not a blob of the cache is
    /// always read.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_stage_reads_the_files_of_its_layers_and_counts_the_others_by_their_blobs() {
        let root = crate::private_tempdir().unwrap();
        let model = hub_model(
            root.path(),
            &[
                (
                    "model-00001-of-00002.safetensors",
                    weights(b"layers zero to one"),
                ),
                (
                    "model-00002-of-00002.safetensors",
                    weights(b"layers one to two"),
                ),
            ],
        );
        let (first, second) = (
            "model-00001-of-00002.safetensors".to_string(),
            "model-00002-of-00002.safetensors".to_string(),
        );
        let truth = digest(&model).unwrap();
        let small = sealed_reading(&model, None, Read::Small).unwrap();
        assert_eq!(identity(&small.assets).unwrap(), truth);
        assert_eq!(small.claimed.len(), 2);
        assert!(small.seal.keys().all(|n| !n.ends_with(".safetensors")));
        assert!(small.assets[&format!("{second}{HEADER}")].0 > 8);
        let mine = std::collections::BTreeSet::from([first.clone()]);
        let theirs = std::collections::BTreeSet::from([second.clone()]);
        let stage = verify_sealed(&model, &truth, None, Read::Own(&mine)).unwrap();
        assert_eq!(stage.claimed.len(), 1);
        let stage = recheck(&model, &truth, stage, Read::Own(&mine)).unwrap();
        drop(stage);
        // (a byte of the second file changed: not read by the stage of the first, nor before
        // the plan; read and refused by the stage of the second, and by a full read)
        change_blob(&model, &second, false);
        assert_eq!(
            identity(&sealed_reading(&model, None, Read::Small).unwrap().assets).unwrap(),
            truth
        );
        verify_sealed(&model, &truth, None, Read::Own(&mine)).unwrap();
        let e = verify_sealed(&model, &truth, None, Read::Own(&theirs))
            .err()
            .unwrap();
        assert!(
            e.contains("model files changed") && e.contains(&second),
            "{e}"
        );
        assert!(verify(&model, &truth).is_err());
        // (a stage's own file changed: refused here)
        change_blob(&model, &second, false);
        change_blob(&model, &first, false);
        verify_sealed(&model, &truth, None, Read::Own(&theirs)).unwrap();
        assert!(verify_sealed(&model, &truth, None, Read::Own(&mine)).is_err());
        change_blob(&model, &first, false);
        // (a header changed: refused before the plan and by every stage)
        change_blob(&model, &second, true);
        assert_ne!(
            identity(&sealed_reading(&model, None, Read::Small).unwrap().assets).unwrap(),
            truth
        );
        assert!(verify_sealed(&model, &truth, None, Read::Own(&mine)).is_err());
        assert!(verify_sealed(&model, &truth, None, Read::Own(&theirs)).is_err());
        change_blob(&model, &second, true);
        verify_sealed(&model, &truth, None, Read::Own(&mine)).unwrap();
        // (a file the engine names that the model does not hold)
        let other = std::collections::BTreeSet::from(["model-9.safetensors".to_string()]);
        let e = verify_sealed(&model, &truth, None, Read::Own(&other))
            .err()
            .unwrap();
        assert!(e.contains("not a file of this model"), "{e}");
        // (a weight file that is not a blob of the cache, or a blob not named by a SHA-256:
        // read before the plan as well)
        let plain = root.path().join("plain");
        fs::create_dir_all(&plain).unwrap();
        for name in ["config.json", "tokenizer.json", &first, &second] {
            fs::copy(model.join(name), plain.join(name)).unwrap();
        }
        assert!(
            sealed_reading(&plain, None, Read::Small)
                .unwrap()
                .claimed
                .is_empty()
        );
        let blob = fs::canonicalize(model.join(&first)).unwrap();
        fs::rename(&blob, root.path().join("blobs/not-a-digest")).unwrap();
        fs::remove_file(model.join(&first)).unwrap();
        std::os::unix::fs::symlink("../../blobs/not-a-digest", model.join(&first)).unwrap();
        assert_eq!(
            sealed_reading(&model, None, Read::Small)
                .unwrap()
                .claimed
                .len(),
            1
        );
    }

    /// #1316 (the review's case): a weight file's blob name is taken only in the repository's own
    /// `blobs` folder, where only this account can write it and the blob. A link to a folder of
    /// that name elsewhere (others may write it, and it holds other bytes), or the repository's
    /// own folder made writable by its group, is read in full: the digest before the plan is a
    /// full read's, and the wrong bytes differ there.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_blob_name_is_taken_only_in_the_repositorys_own_private_blobs_folder() {
        use std::os::unix::fs::PermissionsExt;
        let root = crate::private_tempdir().unwrap();
        let name = "model-00001-of-00001.safetensors";
        let model = hub_model(
            &root.path().join("repo"),
            &[(name, weights(b"the release"))],
        );
        let truth = digest(&model).unwrap();
        assert_eq!(
            sealed_reading(&model, None, Read::Small)
                .unwrap()
                .claimed
                .len(),
            1
        );
        // (a link to another folder named `blobs`, which anyone may write, with wrong bytes under
        // the right blob's name)
        let outside = root.path().join("elsewhere/blobs");
        fs::create_dir_all(&outside).unwrap();
        fs::set_permissions(&outside, fs::Permissions::from_mode(0o777)).unwrap();
        let sha = fs::canonicalize(model.join(name)).unwrap();
        let sha = sha.file_name().unwrap();
        fs::write(outside.join(sha), weights(b"not the release")).unwrap();
        fs::remove_file(model.join(name)).unwrap();
        std::os::unix::fs::symlink(outside.join(sha), model.join(name)).unwrap();
        let found = sealed_reading(&model, None, Read::Small).unwrap();
        assert!(found.claimed.is_empty());
        assert_ne!(identity(&found.assets).unwrap(), truth);
        // (and in a private folder named `blobs` that is not the repository's own)
        fs::set_permissions(&outside, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(
            sealed_reading(&model, None, Read::Small)
                .unwrap()
                .claimed
                .is_empty()
        );
        // (the repository's own folder, writable by its group: read)
        fs::remove_file(model.join(name)).unwrap();
        std::os::unix::fs::symlink(
            format!("../../blobs/{}", sha.to_str().unwrap()),
            model.join(name),
        )
        .unwrap();
        let own = root.path().join("repo/blobs");
        assert_eq!(
            sealed_reading(&model, None, Read::Small)
                .unwrap()
                .claimed
                .len(),
            1
        );
        fs::set_permissions(&own, fs::Permissions::from_mode(0o775)).unwrap();
        let found = sealed_reading(&model, None, Read::Small).unwrap();
        assert!(found.claimed.is_empty());
        assert_eq!(identity(&found.assets).unwrap(), truth);
    }

    /// #1297: a mismatch names the files that differ, not a prefix of two digests.
    #[test]
    fn a_listing_names_the_files_that_differ() {
        let file = |bytes: &[u8]| (bytes.len() as u64, starlings_protocol::byte_digest(bytes));
        let mine: Assets = [
            ("config.json", file(b"{}")),
            ("model-00001.safetensors", file(b"one")),
            ("model-00002.safetensors", file(b"two")),
            ("tokenizer.json", file(b"tokens")),
        ]
        .into_iter()
        .map(|(n, f)| (n.to_owned(), f))
        .collect();
        assert_eq!(which_differ(&mine, &listing(&mine), "here", "there"), None);
        let mut theirs = mine.clone();
        theirs.insert("model-00002.safetensors".into(), file(b"TWO"));
        theirs.remove("tokenizer.json");
        theirs.insert("extra.json".into(), file(b"x"));
        assert_eq!(
            which_differ(
                &mine,
                &listing(&theirs),
                "this machine",
                "the first machine"
            )
            .unwrap(),
            "different bytes in model-00002.safetensors; only on this machine: tokenizer.json; \
             1 file only on the first machine"
        );
        // (no listing, or not one a machine makes: none named, the digests are)
        for bad in [
            "",
            "abc",
            &"g".repeat(12),
            &"a".repeat(12 * (MAX_LISTED + 1)),
        ] {
            assert_eq!(which_differ(&mine, bad, "a", "b"), None, "{bad}");
        }
        let many: Assets = (0..=MAX_LISTED)
            .map(|i| (format!("{i}.safetensors"), file(b"w")))
            .collect();
        assert_eq!(listing(&many), "");
        assert_eq!(listing(&mine).len(), 4 * 12);
    }
}
