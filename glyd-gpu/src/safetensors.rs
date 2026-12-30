//! safetensors files: an 8-byte little-endian length, a JSON header naming
//! each tensor's dtype, shape and byte range in the data after it; and a
//! checkpoint's directory of them (model.safetensors, or shards named by
//! model.safetensors.index.json, in the directory or in folders inside it; a
//! consolidated checkpoint's, Mistral's, by consolidated.safetensors.index.json).
//! Every number taken from a file is checked
//! before it is used, and a file's tensors run back to back from its data's
//! start to its end, as the safetensors library requires to read one. A matrix
//! is read as bf16 words ([`Checkpoint::read_bf16`]): a BF16 tensor as it is, an
//! FP8 (E4M3) one with its block scales dequantised ([`crate::fp8`]).

use crate::fp8;
use crate::json::{self, Value};
use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Headers past this are refused (safetensors' own limit).
const HEADER_LIMIT: u64 = 100_000_000;

fn bad(path: &Path, why: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("{}: {why}", path.display()))
}

/// An io error with the path it came from.
fn at(path: &Path) -> impl FnOnce(io::Error) -> io::Error + '_ {
    move |e| io::Error::new(e.kind(), format!("{}: {e}", path.display()))
}

/// A dtype's bytes an element (the whole-byte ones), else None.
pub fn dtype_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => 1,
        "I16" | "U16" | "F16" | "BF16" => 2,
        "I32" | "U32" | "F32" => 4,
        "I64" | "U64" | "F64" => 8,
        _ => return None,
    })
}

/// A tensor of a file: its dtype, shape, and bytes [offset, offset + bytes) of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub bytes: u64,
}

/// A safetensors file's header, its tensors in the header's order.
#[derive(Clone, Debug)]
pub struct File {
    pub path: PathBuf,
    pub tensors: Vec<(String, TensorInfo)>,
    pub metadata: Vec<(String, String)>,
    /// A weight file this process may not read the tensors of (`only`): its header is read, its tensors' bytes never.
    pub withheld: bool,
}

impl File {
    /// The header of the file at `path`, checked: within the file (and 100
    /// MB); each tensor's dtype whole bytes, its bytes its dtype by its
    /// shape; the tensors back to back from the data's start to the file's
    /// end (no gap, overlap or byte past the last).
    pub fn open(path: &Path) -> io::Result<File> {
        Self::open_within(path, ONLY.get())
    }

    /// `open`, where `only` (where given) says whether its tensors may be read (`File::withheld`).
    pub fn open_within(path: &Path, only: Option<&Only>) -> io::Result<File> {
        let mut f = std::fs::File::open(path).map_err(at(path))?;
        // (a file whose tensors are read from elsewhere has only its header here: the whole file's size is the one its reader says)
        let mut size = match away(path) {
            Some(x) => x.size,
            None => f.metadata().map_err(at(path))?.len(),
        };
        let mut n8 = [0u8; 8];
        f.read_exact(&mut n8).map_err(|_| bad(path, "not a safetensors file"))?;
        let n = u64::from_le_bytes(n8);
        // (a header with nothing after it, which nobody has told this process of: the program may know from what beside it its tensors are read, `set_finder`)
        if size == n.saturating_add(8) {
            if let Some(find) = *FINDER.read().unwrap_or_else(|e| e.into_inner()) {
                if let Some(x) = find(path)? {
                    size = x.size;
                    set_away(path, x)?;
                }
            }
        }
        if n > HEADER_LIMIT || n > size - 8 {
            return Err(bad(path, format!("a header of {n} bytes, past the file's {size} (or 100 MB)")));
        }
        let mut h = vec![0u8; n as usize];
        f.read_exact(&mut h).map_err(at(path))?;
        let h = std::str::from_utf8(&h).map_err(|_| bad(path, "a header not UTF-8"))?;
        let header = json::parse(h).map_err(|e| bad(path, e))?;
        let data = size - 8 - n;
        let mut out = File { path: path.to_path_buf(), tensors: Vec::new(), metadata: Vec::new(), withheld: only.is_some_and(|o| !o.allows(path)) };
        let mut spans = Vec::new();
        for (name, t) in header.as_object().ok_or_else(|| bad(path, "a header not an object"))? {
            if name == "__metadata__" {
                for (k, v) in t.as_object().unwrap_or(&[]) {
                    out.metadata.push((k.clone(), v.as_str().unwrap_or_default().to_string()));
                }
                continue;
            }
            let what = |why: &str| bad(path, format!("{name}: {why}"));
            let dtype = t.get("dtype").and_then(Value::as_str).ok_or_else(|| what("no dtype"))?;
            let shape = t.get("shape").and_then(Value::as_u64s).ok_or_else(|| what("no shape"))?;
            let offs = t.get("data_offsets").and_then(Value::as_u64s).filter(|o| o.len() == 2).ok_or_else(|| what("no data_offsets"))?;
            let width = dtype_bytes(dtype).ok_or_else(|| what(&format!("dtype {dtype}")))?;
            let bytes = shape.iter().try_fold(width, |a, &d| a.checked_mul(d)).ok_or_else(|| what("a shape past 2^64 bytes"))?;
            if offs[0] > offs[1] || offs[1] > data {
                return Err(what(&format!("data_offsets {offs:?} out of order or past the data's {data} bytes")));
            }
            if offs[1] - offs[0] != bytes {
                return Err(what(&format!("{} bytes, where its dtype and shape take {bytes}", offs[1] - offs[0])));
            }
            spans.push((offs[0], offs[1], name.clone()));
            out.tensors.push((name.clone(), TensorInfo { dtype: dtype.to_string(), shape, offset: 8 + n + offs[0], bytes }));
        }
        spans.sort();
        let mut pos = 0;
        for (a, b, name) in spans {
            if a != pos {
                return Err(bad(path, format!("{name}'s bytes at {a}, where the tensor before ends at {pos}")));
            }
            pos = b;
        }
        if pos != data {
            return Err(bad(path, format!("{} bytes past its last tensor", data - pos)));
        }
        Ok(out)
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    /// A tensor's bytes, read from the file.
    pub fn read(&self, t: &TensorInfo) -> io::Result<Vec<u8>> {
        let mut out = vec![0u8; t.bytes as usize];
        self.read_into(t, &mut out)?;
        Ok(out)
    }

    /// Refused where this file's tensors may not be read (`withheld`), which is noted (`withheld_asked`).
    fn readable(&self) -> io::Result<()> {
        if !self.withheld {
            return Ok(());
        }
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        let name = self.path.display().to_string();
        if asked.len() < 64 && !asked.contains(&name) {
            asked.push(name);
        }
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{}: a weight file this stage's machine did not verify (not of its layers)", self.path.display()),
        ))
    }

    /// A tensor's bytes into `out` (its length): through the program's reader past the page cache where it has set one (`set_uncached`).
    pub fn read_into(&self, t: &TensorInfo, out: &mut [u8]) -> io::Result<()> {
        self.readable()?;
        if let Some(x) = away(&self.path) {
            return (x.read)(t.offset, out).map_err(at(&self.path));
        }
        if let Some(read) = uncached() {
            return read(&self.path, t.offset, out);
        }
        let mut f = std::fs::File::open(&self.path).map_err(at(&self.path))?;
        f.seek(SeekFrom::Start(t.offset)).map_err(at(&self.path))?;
        f.read_exact(out).map_err(at(&self.path))
    }

    /// `read_into`, then its bytes dropped from the page cache: a load that pins most of the computer's memory (Kimi-K3's 1.35 TB of experts) keeps the
    /// cache from holding the rest, which every pinned allocation would otherwise have to reclaim and compact first.
    pub fn read_into_uncached(&self, t: &TensorInfo, out: &mut [u8]) -> io::Result<()> {
        self.readable()?;
        if let Some(x) = away(&self.path) {
            return (x.read)(t.offset, out).map_err(at(&self.path));
        }
        if let Some(read) = uncached() {
            return read(&self.path, t.offset, out);
        }
        let mut f = std::fs::File::open(&self.path).map_err(at(&self.path))?;
        f.seek(SeekFrom::Start(t.offset)).map_err(at(&self.path))?;
        f.read_exact(out).map_err(at(&self.path))?;
        drop_range(&f, t.offset, out.len() as u64);
        Ok(())
    }

    /// The file's pages dropped from the page cache (the clean ones; see `read_into_uncached`).
    pub fn drop_cached(&self) -> io::Result<()> {
        let f = std::fs::File::open(&self.path).map_err(at(&self.path))?;
        drop_range(&f, 0, 0);
        Ok(())
    }
}

/// A reader of `out.len()` bytes of a file from an offset that keeps them out of the page cache (the engine's direct reads: glyd-engine/src/disk.rs).
pub type Uncached = fn(&Path, u64, &mut [u8]) -> io::Result<()>;

static UNCACHED: std::sync::RwLock<Option<Uncached>> = std::sync::RwLock::new(None);

/// Every tensor read from here on made through `read` (None: through the page cache, as files are read): a load that reads the weights bound for the GPU
/// past the cache sets it for its reads (`--load-mode direct`).
pub fn set_uncached(read: Option<Uncached>) {
    *UNCACHED.write().unwrap_or_else(|e| e.into_inner()) = read;
}

/// The reader `set_uncached` set, where one is.
pub fn uncached() -> Option<Uncached> {
    *UNCACHED.read().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of a file from an offset into a buffer, wherever they are.
pub type ReadAt = dyn Fn(u64, &mut [u8]) -> io::Result<()> + Send + Sync;

/// A weight file of which this computer holds the header alone, its tensors' bytes read from where the whole file is (a repo, a bucket: the engine's
/// `--load-mode stream`): the whole file's size, and what reads a range of it.
#[derive(Clone)]
pub struct Away {
    pub size: u64,
    pub read: Arc<ReadAt>,
}

/// The files of this process whose tensors are elsewhere (`set_away`), by their canonical paths.
static AWAY: std::sync::RwLock<Option<HashMap<PathBuf, Away>>> = std::sync::RwLock::new(None);

/// From here on the tensors of the file at `path`, which holds a safetensors file's header and nothing after it, are read through `file`. What is told so
/// is told by this process alone, by hand or by its finder (`set_finder`): a file of a header alone is refused by every other reader.
pub fn set_away(path: &Path, file: Away) -> io::Result<()> {
    let path = path.canonicalize().map_err(at(path))?;
    AWAY.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(path, file);
    Ok(())
}

/// The file at `path` holds its tensors itself from here on.
pub fn no_longer_away(path: &Path) -> io::Result<()> {
    let path = path.canonicalize().map_err(at(path))?;
    if let Some(all) = AWAY.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        all.remove(&path);
    }
    Ok(())
}

/// Finds what the tensors of a file of a header alone are read from: None where the program knows of nothing, an error where it knows of it and cannot read it.
pub type Finder = fn(&Path) -> io::Result<Option<Away>>;

static FINDER: std::sync::RwLock<Option<Finder>> = std::sync::RwLock::new(None);

/// Every file of a header alone opened from here on that `set_away` was not told of is asked of `find`.
pub fn set_finder(find: Finder) {
    *FINDER.write().unwrap_or_else(|e| e.into_inner()) = Some(find);
}

/// Where the tensors of the file at `path` are read from, where they are not in it (`set_away`).
pub fn away(path: &Path) -> Option<Away> {
    let all = AWAY.read().unwrap_or_else(|e| e.into_inner());
    all.as_ref()?.get(&path.canonicalize().ok()?).cloned()
}

/// Linux's posix_fadvise(POSIX_FADV_DONTNEED) on `len` bytes of `f` from `at` (0: to the end); elsewhere nothing. Advice: a failure changes nothing.
fn drop_range(f: &std::fs::File, at: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        // SAFETY: an open file's descriptor; 4 is POSIX_FADV_DONTNEED.
        unsafe { posix_fadvise(f.as_raw_fd(), at as i64, len as i64, 4) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (f, at, len);
}

/// The weight files of a model whose tensors this process may read, where it is a stage of a cluster whose machine verified in full only the files of
/// its own layers, and every file's header (`only`): the files given, canonical, and every weight file of the model's directory (`.safetensors`, in it
/// or in a folder inside it), canonical. Of a weight file of the model not given only the header is read: its tensors' names, dtypes and shapes are
/// there as any file's, their bytes are never read (`File::withheld`), nor mapped (`allowed`).
#[derive(Debug, Default)]
pub struct Only {
    given: std::collections::HashSet<PathBuf>,
    weights: std::collections::HashSet<PathBuf>,
}

impl Only {
    /// The weight files `names` (paths under `dir`, as its index names them) of the model in `dir`; refused where one is not a weight file there.
    pub fn of(dir: &Path, names: &[String]) -> io::Result<Only> {
        let mut weights = std::collections::HashSet::new();
        let mut folders = vec![(dir.to_path_buf(), 0)];
        while let Some((folder, depth)) = folders.pop() {
            for e in std::fs::read_dir(&folder).map_err(at(&folder))? {
                let e = e.map_err(at(&folder))?;
                let path = e.path();
                let meta = std::fs::metadata(&path).map_err(at(&path))?;
                if meta.is_dir() && depth < 2 {
                    folders.push((path, depth + 1));
                } else if meta.is_file() && path.extension().is_some_and(|x| x == "safetensors") {
                    weights.insert(path.canonicalize().map_err(at(&path))?);
                }
                if weights.len() > 1 << 16 {
                    return Err(bad(dir, "more than 65536 weight files"));
                }
            }
        }
        let mut given = std::collections::HashSet::new();
        for n in names {
            let real = shard_path(n).map(|s| dir.join(s)).and_then(|p| p.canonicalize().ok()).filter(|p| weights.contains(p));
            given.insert(real.ok_or_else(|| bad(dir, format!("{n}: not a weight file of this model")))?);
        }
        Ok(Only { given, weights })
    }

    /// Whether `path` may be opened: it is not a weight file of the model, or it is one given.
    pub fn allows(&self, path: &Path) -> bool {
        path.canonicalize().map_or(true, |p| self.given.contains(&p) || !self.weights.contains(&p))
    }
}

static ONLY: std::sync::OnceLock<Only> = std::sync::OnceLock::new();
/// The withheld files whose tensors were asked to be read in this process (`File::withheld`), in the order asked (the first 64).
static ASKED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// From here on this process reads the tensors of no weight file of the model in `dir` but `names`, and of the others their headers alone (once a
/// process; a second call is refused): a cluster's stage whose machine verified in full only the files of its layers (`glyd-engine rangeworker`).
pub fn only(dir: &Path, names: &[String]) -> io::Result<()> {
    ONLY.set(Only::of(dir, names)?).map_err(|_| bad(dir, "the files this process may open are set once"))
}

/// Whether this process may read the bytes of `path` past a safetensors header (map it, or read it whole: `only`): always where nothing was set.
pub fn allowed(path: &Path) -> bool {
    ONLY.get().is_none_or(|o| o.allows(path))
}

/// The withheld files (`Only`) whose tensors this process was asked to read: none where every tensor read was in a file it may read.
pub fn withheld_asked() -> Vec<String> {
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The names a checkpoint's index of its shards takes in its directory, in the order they are looked for: transformers'
/// (`model.safetensors.index.json`), then a consolidated checkpoint's (Mistral's `consolidated.safetensors.index.json`, its shards
/// `consolidated-NNNNN-of-MMMMM.safetensors`), of the same form: a `weight_map` from each tensor's name to its shard's.
pub const INDEX_NAMES: [&str; 2] = ["model.safetensors.index.json", "consolidated.safetensors.index.json"];

/// The names a checkpoint of one file takes, in the order they are looked for (where there is no index): `model.safetensors`, `consolidated.safetensors`.
pub const ONE_FILE: [&str; 2] = ["model.safetensors", "consolidated.safetensors"];

/// The index of the checkpoint in `dir` (`INDEX_NAMES`' first that is there), None where it has none.
pub fn index_of(dir: &Path) -> Option<PathBuf> {
    INDEX_NAMES.iter().map(|n| dir.join(n)).find(|p| p.exists())
}

/// Whether `dir` holds a checkpoint in safetensors: an index (`index_of`) or one file (`ONE_FILE`).
pub fn holds_checkpoint(dir: &Path) -> bool {
    index_of(dir).is_some() || ONE_FILE.iter().any(|n| dir.join(n).exists())
}

/// A shard's path as an index names it, where it is one under the checkpoint's directory: relative, every part of it a plain name (no empty part, no `.`
/// or `..`, no root, backslash or drive). Transformers' shards are files of the directory itself; a release whose index points into folders of it names
/// them by such paths (Cosmos3-Edge's root index, whose shards are `transformer/diffusion_pytorch_model-*.safetensors` and
/// `vision_encoder/model.safetensors`). None for any other path.
pub fn shard_path(f: &str) -> Option<&str> {
    let plain = |p: &str| !p.is_empty() && p != "." && p != "..";
    (!f.contains(['\\', ':']) && f.split('/').all(plain)).then_some(f)
}

/// The file of the shard `s` (a `shard_path`) of the checkpoint in `dir`, None where it is a folder's and not there (a download that leaves out the shards
/// no tensor the model reads is in: `Checkpoint::absent`). A folder's shard must be in a folder inside `dir` once links are followed: a folder that is a
/// link out of the directory is refused. The file itself may be a link, as every file of the Hub's cache is (a link to its blob).
fn shard_file(dir: &Path, s: &str) -> io::Result<Option<PathBuf>> {
    let file = dir.join(s);
    let Some((folder, _)) = s.rsplit_once('/') else { return Ok(Some(file)) };
    if !file.exists() {
        return Ok(None);
    }
    let (inside, root) = (dir.join(folder).canonicalize().map_err(at(&dir.join(folder)))?, dir.canonicalize().map_err(at(dir))?);
    if !inside.starts_with(&root) {
        return Err(bad(&file, format!("a shard in the folder {folder}, which is {} and not inside the checkpoint's directory", inside.display())));
    }
    Ok(Some(file))
}

/// A checkpoint's safetensors: model.safetensors, or the shards
/// model.safetensors.index.json names (each a file of the directory, or of a folder inside it: `shard_path`); a consolidated one's (`INDEX_NAMES`,
/// `ONE_FILE`) where there is no other.
pub struct Checkpoint {
    pub dir: PathBuf,
    pub files: Vec<File>,
    /// The index's weight_map, where there are shards: each tensor's name and its shard's.
    pub index: Option<Vec<(String, String)>>,
    /// The shards the index names in a folder that are not in the directory (`shard_file`): their tensors are not the checkpoint's here.
    pub absent: Vec<String>,
    /// config.json's `quantization_config.weight_block_size`, where it gives one: the rows and columns of a block of an FP8 matrix's scales.
    pub fp8_block: Option<[usize; 2]>,
    names: HashMap<String, (usize, usize)>,
}

/// config.json's `quantization_config.weight_block_size` in `dir`: two positive integers, else None.
fn fp8_block(dir: &Path) -> Option<[usize; 2]> {
    let config = json::parse(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    match config.get("quantization_config")?.get("weight_block_size")?.as_u64s()?[..] {
        [m, n] if m > 0 && n > 0 => Some([m as usize, n as usize]),
        _ => None,
    }
}

impl Checkpoint {
    pub fn open(dir: &Path) -> io::Result<Checkpoint> {
        Self::open_within(dir, ONLY.get())
    }

    /// `open`, where `only` (where given) says which weight files' tensors may be read: of another file the header alone (`File::withheld`).
    pub fn open_within(dir: &Path, only: Option<&Only>) -> io::Result<Checkpoint> {
        let mut shards: Vec<String> = Vec::new();
        let mut map = None;
        if let Some(index) = index_of(dir) {
            let v = json::parse(&std::fs::read_to_string(&index).map_err(at(&index))?).map_err(|e| bad(&index, e))?;
            let mut m = Vec::new();
            for (name, f) in v.get("weight_map").and_then(Value::as_object).ok_or_else(|| bad(&index, "no weight_map"))? {
                let f = f
                    .as_str()
                    .and_then(shard_path)
                    .ok_or_else(|| bad(&index, format!("{name}'s shard {}, which is not a file under its directory", json::to_compact(f))))?;
                if !shards.iter().any(|s| s == f) {
                    shards.push(f.to_string());
                }
                m.push((name.clone(), f.to_string()));
            }
            map = Some(m);
        } else {
            shards.push(ONE_FILE.iter().find(|n| dir.join(n).exists()).unwrap_or(&ONE_FILE[0]).to_string());
        }
        let mut c = Checkpoint { dir: dir.to_path_buf(), files: Vec::new(), index: map, absent: Vec::new(), fp8_block: fp8_block(dir), names: HashMap::new() };
        for s in shards {
            let Some(path) = shard_file(dir, &s)? else {
                c.absent.push(s);
                continue;
            };
            let f = File::open_within(&path, only)?;
            for (j, (name, _)) in f.tensors.iter().enumerate() {
                if c.names.insert(name.clone(), (c.files.len(), j)).is_some() {
                    return Err(bad(&f.path, format!("{name}, in two of the shards")));
                }
            }
            c.files.push(f);
        }
        Ok(c)
    }

    /// Tensor `name`: its file and where it is there (a withheld file's too: its bytes are not read, `File::withheld`).
    pub fn get(&self, name: &str) -> Option<(&File, &TensorInfo)> {
        let &(f, t) = self.names.get(name)?;
        Some((&self.files[f], &self.files[f].tensors[t].1))
    }

    /// Tensor `name`'s bytes.
    pub fn read(&self, name: &str) -> io::Result<Vec<u8>> {
        let (f, t) = self.get(name).ok_or_else(|| self.missing(name))?;
        f.read(t)
    }

    /// The checkpoint seen under other names: each tensor becomes the tensors `to` gives of its name and its info, none (left out), itself, or parts of
    /// its bytes under names of their own (an MLX checkpoint's stacked experts an expert a tensor). A part must lie within its tensor; a name given
    /// twice is refused.
    pub fn remap(&mut self, to: &dyn Fn(&str, &TensorInfo) -> Vec<(String, TensorInfo)>) -> io::Result<()> {
        self.names.clear();
        for (i, f) in self.files.iter_mut().enumerate() {
            let mut made = Vec::with_capacity(f.tensors.len());
            for (name, t) in &f.tensors {
                for (n, p) in to(name, t) {
                    if p.offset < t.offset || p.offset + p.bytes > t.offset + t.bytes {
                        return Err(bad(&f.path, format!("{n}: a part of {name} outside its bytes")));
                    }
                    if self.names.insert(n.clone(), (i, made.len())).is_some() {
                        return Err(bad(&f.path, format!("{n}, made twice")));
                    }
                    made.push((n, p));
                }
            }
            f.tensors = made;
        }
        Ok(())
    }

    /// Every tensor's name, the shards' in turn.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.files.iter().flat_map(|f| f.tensors.iter().map(|(n, _)| n.as_str()))
    }

    /// No tensor `name`: where the index names it in a shard that is not in the directory (`absent`), that shard is said.
    fn missing(&self, name: &str) -> io::Error {
        let shard = self.index.as_ref().and_then(|m| m.iter().find(|(n, _)| n == name)).map(|(_, s)| s).filter(|s| self.absent.contains(s));
        let why = shard.map_or(String::new(), |s| format!(" (the index names its shard {s}, which is not in the directory)"));
        io::Error::new(io::ErrorKind::NotFound, format!("{}: no tensor {name}{why}", self.dir.display()))
    }

    /// An F8_E4M3 matrix `name` (`t` its info): its blocks, and its scales' tensor `NAME_scale_inv` (so `X.weight`'s are `X.weight_scale_inv`), checked to be F32 of the grid the blocks make.
    fn fp8_scales(&self, name: &str, t: &TensorInfo) -> io::Result<([usize; 2], &File, &TensorInfo)> {
        let what = |why: String| bad(&self.dir, format!("{name}: {why}"));
        if t.shape.len() != 2 {
            return Err(what(format!("F8_E4M3 of shape {:?}, where a matrix is wanted", t.shape)));
        }
        let block = self.fp8_block.ok_or_else(|| what("F8_E4M3, and config.json gives no quantization_config.weight_block_size for its scales".into()))?;
        let scale = format!("{name}_scale_inv");
        let (f, st) = self.get(&scale).ok_or_else(|| what(format!("F8_E4M3, and there is no {scale}, its block scales")))?;
        let grid = fp8::grid(t.shape[0] as usize, t.shape[1] as usize, block).map(|g| g as u64);
        if st.dtype != "F32" || st.shape != grid {
            return Err(what(format!(
                "its block scales {scale} are {} {:?}, where F32 {grid:?} is wanted for blocks of {} x {}",
                st.dtype, st.shape, block[0], block[1]
            )));
        }
        Ok((block, f, st))
    }

    /// Tensor `name` as the bf16 matrix [`Checkpoint::read_bf16`] reads: a BF16 tensor's own info; an F8_E4M3 matrix's with the dtype BF16 and the bytes its words take (its block scales checked); any other
    /// dtype is refused.
    pub fn matrix(&self, name: &str) -> io::Result<TensorInfo> {
        let (_, t) = self.get(name).ok_or_else(|| self.missing(name))?;
        match t.dtype.as_str() {
            "BF16" => Ok(t.clone()),
            "F8_E4M3" => {
                self.fp8_scales(name, t)?;
                Ok(TensorInfo { dtype: "BF16".into(), shape: t.shape.clone(), offset: t.offset, bytes: t.bytes * 2 })
            }
            other => Err(bad(&self.dir, format!("{name}: {other}, where a bf16 matrix, or an FP8 one with its block scales, is wanted"))),
        }
    }

    /// Rows `a..b` of tensor `name` seen as a matrix of its last dimension's columns (a tensor [experts, rows, cols] of experts stacked: [experts rows, cols],
    /// expert e's rows `e rows..(e + 1) rows`): its file and the info of those rows alone, a range of the file's bytes, as a tensor [b - a, cols] of its dtype.
    pub fn rows(&self, name: &str, a: usize, b: usize) -> io::Result<(&File, TensorInfo)> {
        let (f, t) = self.get(name).ok_or_else(|| self.missing(name))?;
        let width = dtype_bytes(&t.dtype).ok_or_else(|| bad(&self.dir, format!("{name}: {}, not whole bytes an element", t.dtype)))?;
        let (cols, all) = match t.shape.split_last() {
            Some((&c, rest)) if !rest.is_empty() => (c, rest.iter().product::<u64>()),
            _ => return Err(bad(&self.dir, format!("{name}: shape {:?}, where rows of a matrix are read", t.shape))),
        };
        if a > b || b as u64 > all {
            return Err(bad(&self.dir, format!("{name}: rows {a}..{b} of {all}")));
        }
        let row = cols * width;
        Ok((f, TensorInfo { dtype: t.dtype.clone(), shape: vec![(b - a) as u64, cols], offset: t.offset + a as u64 * row, bytes: (b - a) as u64 * row }))
    }

    /// `rows` of a BF16 tensor as bf16 words into `out` (its elements): the bytes of those rows alone are read.
    pub fn read_rows_bf16(&self, name: &str, a: usize, b: usize, out: &mut [u16]) -> io::Result<()> {
        let (f, t) = self.rows(name, a, b)?;
        if t.dtype != "BF16" || t.bytes as usize != out.len() * 2 {
            return Err(bad(
                &self.dir,
                format!("{name}: rows {a}..{b} of {} are {} bytes, where {} bytes of BF16 are wanted", t.dtype, t.bytes, out.len() * 2),
            ));
        }
        // SAFETY: u16's bytes, as many as its elements take; the file's are little-endian, as the host's.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 2) };
        f.read_into(&t, bytes)?;
        if cfg!(target_endian = "big") {
            out.iter_mut().for_each(|v| *v = u16::from_le(*v));
        }
        Ok(())
    }

    /// Tensor `name` as bf16 words into `out` (its elements): a BF16 tensor as it is; an F8_E4M3 matrix times its block scales ([`crate::fp8::dequant`]: each weight's f32 product rounded to bf16 once), its scales
    /// being `NAME_scale_inv` and its blocks config.json's `weight_block_size`. Any other dtype is refused.
    pub fn read_bf16(&self, name: &str, out: &mut [u16]) -> io::Result<()> {
        let (f, t) = self.get(name).ok_or_else(|| self.missing(name))?;
        match t.dtype.as_str() {
            "BF16" => {
                if t.bytes as usize != out.len() * 2 {
                    return Err(bad(&self.dir, format!("{name}: {} bytes, where {} are wanted", t.bytes, out.len() * 2)));
                }
                // SAFETY: u16's bytes, as many as its elements take; the file's are little-endian, as the host's.
                let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 2) };
                f.read_into(t, bytes)?;
                if cfg!(target_endian = "big") {
                    out.iter_mut().for_each(|v| *v = u16::from_le(*v));
                }
                Ok(())
            }
            "F8_E4M3" => {
                let (block, sf, st) = self.fp8_scales(name, t)?;
                let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
                if out.len() != rows * cols {
                    return Err(bad(&self.dir, format!("{name}: {} weights, where {} are wanted", rows * cols, out.len())));
                }
                let scales: Vec<f32> = sf.read(st)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                let mut q = vec![0u8; rows * cols];
                f.read_into(t, &mut q)?;
                fp8::dequant(&q, &scales, rows, cols, block, out).map_err(|e| bad(&self.dir, format!("{name}: {e}")))
            }
            other => Err(bad(&self.dir, format!("{name}: {other}, where a bf16 matrix, or an FP8 one with its block scales, is wanted"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file of two tensors, then the same with a gap between them, overlapping, and with bytes past the last: the
    /// first read, the others refused.
    #[test]
    fn tensors_back_to_back() {
        let dir = std::env::temp_dir().join(format!("glyd-gpu-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |offs: [(u64, u64); 2], data: usize| {
            let h = format!(
                r#"{{"a":{{"dtype":"U8","shape":[{}],"data_offsets":[{},{}]}},"b":{{"dtype":"U8","shape":[{}],"data_offsets":[{},{}]}}}}"#,
                offs[0].1 - offs[0].0,
                offs[0].0,
                offs[0].1,
                offs[1].1 - offs[1].0,
                offs[1].0,
                offs[1].1
            );
            let p = dir.join("model.safetensors");
            let mut b = (h.len() as u64).to_le_bytes().to_vec();
            b.extend(h.as_bytes());
            b.extend(vec![7u8; data]);
            std::fs::write(&p, b).unwrap();
            File::open(&p).map(|f| f.tensors.len())
        };
        assert_eq!(file([(0, 4), (4, 10)], 10).unwrap(), 2);
        assert!(file([(0, 4), (5, 10)], 10).unwrap_err().to_string().contains("b's bytes at 5"));
        assert!(file([(0, 5), (4, 10)], 10).unwrap_err().to_string().contains("where the tensor before ends at 5"));
        assert!(file([(0, 4), (4, 10)], 12).unwrap_err().to_string().contains("2 bytes past its last tensor"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A file of its header alone: refused as cut short, and read whole through what `set_away` names, a range at its own place in the file.
    #[test]
    fn a_file_of_a_header_is_read_from_elsewhere() {
        let dir = std::env::temp_dir().join(format!("glyd-gpu-st-away-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let h = r#"{"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"U8","shape":[2,4],"data_offsets":[3,11]}}"#;
        let mut whole = (h.len() as u64).to_le_bytes().to_vec();
        whole.extend(h.as_bytes());
        let head = whole.len();
        whole.extend((0..11).map(|i| i * 3));
        let p = dir.join("model.safetensors");
        std::fs::write(&p, &whole[..head]).unwrap();
        assert!(File::open(&p).is_err());
        let file = whole.clone();
        let read: Arc<ReadAt> = Arc::new(move |at: u64, out: &mut [u8]| {
            out.copy_from_slice(&file[at as usize..at as usize + out.len()]);
            Ok(())
        });
        set_away(&p, Away { size: whole.len() as u64, read }).unwrap();
        let f = File::open(&p).unwrap();
        for (name, t) in &f.tensors {
            assert_eq!(f.read(t).unwrap(), whole[t.offset as usize..(t.offset + t.bytes) as usize], "{name}");
        }
        // (a size that is not the header's is refused as a file's is)
        set_away(&p, Away { size: whole.len() as u64 - 1, read: away(&p).unwrap().read }).unwrap();
        assert!(File::open(&p).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A consolidated checkpoint (Mistral's: `consolidated.safetensors.index.json` naming its shards `consolidated-NNNNN-of-MMMMM.safetensors`) is opened
    /// by its index as transformers' is, every tensor of its shards read where it names it; one of a single `consolidated.safetensors` too; and where both
    /// indexes are there, transformers' is the one read.
    #[test]
    fn a_consolidated_checkpoint_is_read_by_its_index() {
        let dir = std::env::temp_dir().join(format!("glyd-gpu-st-consolidated-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let shard = |name: &str, tensor: &str, v: u8| {
            let h = format!(r#"{{"{tensor}":{{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}}}"#);
            let mut b = (h.len() as u64).to_le_bytes().to_vec();
            b.extend(h.as_bytes());
            b.extend([v, v]);
            std::fs::write(dir.join(name), b).unwrap();
        };
        shard("consolidated-00001-of-00002.safetensors", "layers.0.attention.wq.weight", 3);
        shard("consolidated-00002-of-00002.safetensors", "output.weight", 5);
        assert!(!holds_checkpoint(&dir) && Checkpoint::open(&dir).is_err(), "no index, no file of one checkpoint");
        let index = r#"{"metadata": {"total_size": 4}, "weight_map": {"layers.0.attention.wq.weight": "consolidated-00001-of-00002.safetensors",
            "output.weight": "consolidated-00002-of-00002.safetensors"}}"#;
        std::fs::write(dir.join("consolidated.safetensors.index.json"), index).unwrap();
        assert!(holds_checkpoint(&dir) && index_of(&dir) == Some(dir.join("consolidated.safetensors.index.json")));
        let ck = Checkpoint::open(&dir).unwrap();
        assert_eq!((ck.files.len(), ck.read("layers.0.attention.wq.weight").unwrap(), ck.read("output.weight").unwrap()), (2, vec![3, 3], vec![5, 5]));
        // (transformers' index first, where both are there)
        shard("model.safetensors", "lm_head.weight", 7);
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map": {"lm_head.weight": "model.safetensors"}}"#).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        assert!(ck.get("lm_head.weight").is_some() && ck.get("output.weight").is_none());
        // (a consolidated checkpoint of one file, no index)
        for n in INDEX_NAMES.iter().chain(&["model.safetensors"]) {
            std::fs::remove_file(dir.join(n)).unwrap();
        }
        shard("consolidated.safetensors", "tok_embeddings.weight", 9);
        let ck = Checkpoint::open(&dir).unwrap();
        assert_eq!(ck.read("tok_embeddings.weight").unwrap(), vec![9, 9]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An index whose shards are in folders of the directory (Cosmos3-Edge's: `transformer/...` and `vision_encoder/...`) is followed into them: every
    /// tensor of each shard it names is read, those of a shard the index does not list too (the release's generator's, beside the text model's). A shard
    /// of a folder that is not there is left out and named where a tensor of it is asked for; a path that leaves the directory is refused, by its words
    /// (`..`, a root, an empty part, a backslash or a drive) or by a folder linked out of it, while a folder linked inside it and a shard that is a link
    /// to a file elsewhere (the Hub's cache's blobs) are read.
    #[test]
    fn an_index_into_folders_is_read_inside_the_directory() {
        let base = std::env::temp_dir().join(format!("glyd-gpu-st-folders-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (dir, outside) = (base.join("model"), base.join("outside"));
        let shard = |path: &Path, tensors: &[(&str, u8)]| {
            let mut h = String::from("{");
            for (i, (t, _)) in tensors.iter().enumerate() {
                h.push_str(&format!(r#"{}"{t}":{{"dtype":"U8","shape":[2],"data_offsets":[{},{}]}}"#, if i > 0 { "," } else { "" }, 2 * i, 2 * i + 2));
            }
            h.push('}');
            let mut b = (h.len() as u64).to_le_bytes().to_vec();
            b.extend(h.as_bytes());
            tensors.iter().for_each(|(_, v)| b.extend([*v, *v]));
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b).unwrap();
        };
        let index = |map: &[(&str, &str)]| {
            let m: Vec<String> = map.iter().map(|(t, s)| format!("\"{t}\": \"{}\"", s.replace('\\', "\\\\"))).collect();
            std::fs::write(dir.join("model.safetensors.index.json"), format!(r#"{{"weight_map": {{{}}}}}"#, m.join(", "))).unwrap();
        };
        shard(&dir.join("transformer/a-00001.safetensors"), &[("layers.0.self_attn.to_q.weight", 3), ("layers.0.mlp_moe_gen.up_proj.weight", 4)]);
        shard(&dir.join("vision_encoder/model.safetensors"), &[("model.visual.post_layernorm.weight", 5)]);
        index(&[
            ("layers.0.self_attn.to_q.weight", "transformer/a-00001.safetensors"),
            ("model.visual.post_layernorm.weight", "vision_encoder/model.safetensors"),
        ]);
        let ck = Checkpoint::open(&dir).unwrap();
        assert_eq!(
            (ck.files.len(), ck.read("layers.0.self_attn.to_q.weight").unwrap(), ck.read("model.visual.post_layernorm.weight").unwrap()),
            (2, vec![3, 3], vec![5, 5])
        );
        assert_eq!((ck.read("layers.0.mlp_moe_gen.up_proj.weight").unwrap(), ck.absent.len()), (vec![4, 4], 0));
        // (a folder's shard not downloaded: left out, and named where its tensor is asked for)
        std::fs::remove_dir_all(dir.join("vision_encoder")).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        assert_eq!((ck.files.len(), &ck.absent[..]), (1, &["vision_encoder/model.safetensors".to_string()][..]));
        let e = ck.read("model.visual.post_layernorm.weight").unwrap_err().to_string();
        assert!(e.contains("no tensor model.visual.post_layernorm.weight (the index names its shard vision_encoder/model.safetensors, which is not in"), "{e}");
        // (a shard of the directory itself is not left out where it is missing: the checkpoint does not open)
        index(&[("layers.0.self_attn.to_q.weight", "transformer/a-00001.safetensors"), ("lm_head.weight", "model-00002.safetensors")]);
        assert!(Checkpoint::open(&dir).is_err());
        // (paths that leave the directory, by their words)
        for p in [
            "../a.safetensors",
            "/a.safetensors",
            "transformer/../../a.safetensors",
            "transformer//a.safetensors",
            "./a.safetensors",
            "a\\b.safetensors",
            "C:a.safetensors",
            "",
        ] {
            index(&[("x", p)]);
            let e = Checkpoint::open(&dir).err().unwrap_or_else(|| panic!("{p:?} opened")).to_string();
            assert!(e.contains("which is not a file under its directory"), "{p:?}: {e}");
            assert!(shard_path(p).is_none(), "{p:?}");
        }
        #[cfg(unix)]
        {
            // (a folder linked out of the directory is refused; one linked inside it, and a shard that is a link to a file elsewhere, are read)
            shard(&outside.join("s.safetensors"), &[("layers.1.self_attn.to_k.weight", 6)]);
            std::os::unix::fs::symlink(&outside, dir.join("linked")).unwrap();
            index(&[("layers.1.self_attn.to_k.weight", "linked/s.safetensors")]);
            let e = Checkpoint::open(&dir).err().expect("a folder linked out of the directory").to_string();
            assert!(e.contains("not inside the checkpoint's directory"), "{e}");
            std::os::unix::fs::symlink(dir.join("transformer"), dir.join("inner")).unwrap();
            std::os::unix::fs::symlink(outside.join("s.safetensors"), dir.join("transformer/blob.safetensors")).unwrap();
            index(&[("layers.0.self_attn.to_q.weight", "inner/a-00001.safetensors"), ("layers.1.self_attn.to_k.weight", "transformer/blob.safetensors")]);
            let ck = Checkpoint::open(&dir).unwrap();
            assert_eq!((ck.read("layers.0.self_attn.to_q.weight").unwrap(), ck.read("layers.1.self_attn.to_k.weight").unwrap()), (vec![3, 3], vec![6, 6]));
        }
        let _ = outside;
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// An expert's rows of a tensor of experts stacked [experts, rows, cols] are its range of the file, read alone: expert 1's rows of a [3, 2, 4] bf16
    /// tensor are words 8..16, and rows past the tensor's are refused.
    #[test]
    fn rows_of_a_stacked_tensor() {
        let dir = std::env::temp_dir().join(format!("glyd-gpu-st-rows-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let h = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"BF16","shape":[3,2,4],"data_offsets":[4,52]}}"#;
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend(h.as_bytes());
        b.extend([0u8; 4]);
        b.extend((0u16..24).flat_map(|v| (v * 3).to_le_bytes()));
        std::fs::write(dir.join("model.safetensors"), b).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let (_, t) = ck.rows("x", 2, 4).unwrap();
        let x = ck.get("x").unwrap().1;
        assert_eq!((t.shape.clone(), t.offset, t.bytes, t.dtype.as_str()), (vec![2, 4], x.offset + 16, 16, "BF16"));
        let mut w = [0u16; 8];
        ck.read_rows_bf16("x", 2, 4, &mut w).unwrap();
        assert_eq!(w, std::array::from_fn(|i| (8 + i as u16) * 3));
        assert!(ck.rows("x", 4, 7).is_err() && ck.rows("a", 0, 1).is_err() && ck.read_rows_bf16("x", 0, 1, &mut w).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
