//! A pack's chunk list (`glyd.chunks.json`, #450): each weight file cut at its tensors (`cut`), with the bytes and the SHA-256 of every piece. The
//! commands that make a pack to be published write it beside the weights (`write`: `pack`, `ship`), and two readers go by it:
//!
//! - a model streamed from where it is (src/stream.rs) reads those pieces, and holds each to its hash before a byte of it is used;
//! - a download (src/hub.rs) takes the pieces that the same owner's packs in the cache hold already from them (`Here`), and asks the Hub for the rest.
//!
//! A tensor of a piece or more starts a piece of its own wherever it lies in a file, so the same tensor of two packs (a level's and another's, a model's and
//! its next release's) gives the same pieces. A list is a claim about files that came with it: it guards against a file cut, changed or damaged on its way,
//! and not against a publisher, whose list it is.

use crate::ffi::{Error, Result};
use crate::os::FileExt;
use glyd_gpu::json::{self, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The list's name in a pack's directory.
pub const FILE: &str = "glyd.chunks.json";
const FORMAT: &str = "glyd-chunks/1";
/// The bytes of a piece at most, the file's first aside: its header.
pub const PIECE: u64 = 8 << 20;
/// A safetensors header's most bytes (the format's own limit).
pub const HEADER: u64 = 100_000_000;

pub type Hash = [u8; 32];

/// A weight file: its pieces' starts and its end, and each piece's hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pieces {
    pub starts: Vec<u64>,
    pub hashes: Vec<Hash>,
}

impl Pieces {
    pub fn size(&self) -> u64 {
        self.starts.last().copied().unwrap_or(0)
    }

    /// Each piece: where it starts, its bytes, its hash.
    fn each(&self) -> impl Iterator<Item = (u64, u64, &Hash)> {
        self.starts.windows(2).zip(&self.hashes).map(|(w, h)| (w[0], w[1] - w[0], h))
    }
}

/// The files of a pack, by their paths in its directory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct List(pub BTreeMap<String, Pieces>);

/// The starts of a weight file's pieces, and its end: the header; then each tensor of `PIECE` bytes or more in pieces from its own start, and the smaller ones
/// in the order of the file, as many together as come to no more than `PIECE`. `tensors`: where each starts in the file and its bytes, in the file's order;
/// `data`: where the first starts.
pub fn cut(tensors: &[(u64, u64)], data: u64, size: u64) -> Vec<u64> {
    let mut at = vec![0];
    let mut open = data;
    for &(a, n) in tensors {
        if n >= PIECE || a + n - open > PIECE {
            at.extend((a > open).then_some(open));
            open = a;
        }
        while n >= PIECE && open < a + n {
            at.push(open);
            open = (open + PIECE).min(a + n);
        }
    }
    at.extend((open < size).then_some(open));
    at.push(size);
    at.dedup();
    at
}

/// The tensors of a file of `size` bytes by its header `head` (its length and the header): where each starts in the file and its bytes, in the file's order.
pub fn tensors(head: &[u8], size: u64) -> Option<Vec<(u64, u64)>> {
    let v = json::parse(std::str::from_utf8(head.get(8..)?).ok()?).ok()?;
    let data = head.len() as u64;
    let mut out = Vec::new();
    for (name, t) in v.as_object()? {
        if name != "__metadata__" {
            let at = t.get("data_offsets")?.as_u64s()?;
            let (a, b) = (data.checked_add(*at.first()?)?, data.checked_add(*at.get(1)?)?);
            out.push((a, b.checked_sub(a).filter(|_| b <= size)?));
        }
    }
    out.sort_unstable();
    Some(out)
}

pub fn hash(bytes: &[u8]) -> Hash {
    Sha256::digest(bytes).into()
}

fn unhex(s: &str) -> Option<Hash> {
    let mut out = [0u8; 32];
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

impl List {
    pub fn text(&self) -> String {
        let files = self.0.iter().map(|(name, p)| {
            let bytes = p.each().map(|(_, n, _)| Value::from(n)).collect();
            let hashes = p.hashes.iter().map(|h| Value::from(h.iter().map(|b| format!("{b:02x}")).collect::<String>().as_str())).collect();
            (name.clone(), Value::Object(vec![("bytes".into(), Value::Array(bytes)), ("sha256".into(), Value::Array(hashes))]))
        });
        json::to_compact(&Value::Object(vec![("format".into(), Value::from(FORMAT)), ("files".into(), Value::Object(files.collect()))]))
    }

    /// A list's text read; the reason where it is not one. Every piece has bytes, no more than `PIECE` of them (the first of a file: a header's most), and
    /// every path is one under the pack's directory.
    pub fn parse(text: &str) -> std::result::Result<List, String> {
        let v = json::parse(text)?;
        if v.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(format!("its format is not {FORMAT}"));
        }
        let mut out = BTreeMap::new();
        for (name, f) in v.get("files").and_then(Value::as_object).ok_or("no files")? {
            let bytes = f.get("bytes").and_then(Value::as_u64s).ok_or_else(|| format!("{name}: no bytes"))?;
            let hashes = f.get("sha256").and_then(Value::as_array).ok_or_else(|| format!("{name}: no sha256"))?;
            let hashes: Option<Vec<Hash>> = hashes.iter().map(|h| h.as_str().and_then(unhex)).collect();
            let hashes = hashes.filter(|h| h.len() == bytes.len()).ok_or_else(|| format!("{name}: its hashes are not its pieces'"))?;
            let fits = |(i, &n): (usize, &u64)| n > 0 && n <= if i == 0 { HEADER + 8 } else { PIECE };
            if bytes.is_empty() || !bytes.iter().enumerate().all(fits) || glyd_gpu::safetensors::shard_path(name).is_none() {
                return Err(format!("{name}: not the pieces of a weight file"));
            }
            let mut starts = vec![0u64];
            for n in bytes {
                starts.push(starts[starts.len() - 1].checked_add(n).ok_or("a file past 2^64 bytes")?);
            }
            out.insert(name.clone(), Pieces { starts, hashes });
        }
        Ok(List(out))
    }

    /// The list in the directory `dir`, where it has one that can be read.
    pub fn of(dir: &Path) -> Option<List> {
        List::parse(&std::fs::read_to_string(dir.join(FILE)).ok()?).ok()
    }
}

/// The weight files of a pack's directory: those at its top, and its draft model's (`draft/`).
fn weights(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (at, under) in [(dir.to_path_buf(), ""), (dir.join("draft"), "draft/")] {
        let names = std::fs::read_dir(at).into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok());
        out.extend(names.filter(|n| n.ends_with(".safetensors")).map(|n| format!("{under}{n}")));
    }
    out.sort();
    out
}

/// Where the pieces of the weight file at `path` start, by its header, and its end.
fn starts(path: &Path) -> Result<Vec<u64>> {
    let what = |e: String| Error(format!("{}: {e}", path.display()));
    let file = std::fs::File::open(path).map_err(|e| what(e.to_string()))?;
    let size = file.metadata().map_err(|e| what(e.to_string()))?.len();
    let mut n = [0u8; 8];
    file.read_exact_at(&mut n, 0).map_err(|e| what(e.to_string()))?;
    let len = u64::from_le_bytes(n);
    if len > HEADER || len > size.saturating_sub(8) {
        return Err(what("not a safetensors file".into()));
    }
    let mut head = vec![0u8; 8 + len as usize];
    file.read_exact_at(&mut head, 0).map_err(|e| what(e.to_string()))?;
    Ok(cut(&tensors(&head, size).ok_or_else(|| what("not a safetensors file".into()))?, 8 + len, size))
}

/// The list of the weight files in `dir`, every piece read and hashed, on `threads` threads.
pub fn list(dir: &Path, threads: usize) -> Result<List> {
    let names = weights(dir);
    let cuts: Vec<Vec<u64>> = names.iter().map(|n| starts(&dir.join(n))).collect::<Result<_>>()?;
    let jobs: Vec<(usize, usize)> = cuts.iter().enumerate().flat_map(|(f, c)| (0..c.len() - 1).map(move |i| (f, i))).collect();
    let made: Vec<Mutex<Vec<Hash>>> = cuts.iter().map(|c| Mutex::new(vec![[0; 32]; c.len() - 1])).collect();
    let (next, failed) = (AtomicUsize::new(0), Mutex::new(None::<Error>));
    let work = || {
        let mut buf = Vec::new();
        while let Some(&(f, i)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            let (a, b) = (cuts[f][i], cuts[f][i + 1]);
            buf.resize((b - a) as usize, 0);
            let read = std::fs::File::open(dir.join(&names[f])).and_then(|x| x.read_exact_at(&mut buf, a));
            if let Err(e) = read {
                failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(Error(format!("{}: {e}", dir.join(&names[f]).display())));
                return;
            }
            made[f].lock().unwrap_or_else(|e| e.into_inner())[i] = hash(&buf);
        }
    };
    std::thread::scope(|s| (0..threads.clamp(1, 32)).for_each(|_| drop(s.spawn(work))));
    if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    let pieces = cuts.into_iter().zip(made).map(|(starts, h)| Pieces { starts, hashes: h.into_inner().unwrap_or_else(|e| e.into_inner()) });
    Ok(List(names.into_iter().zip(pieces).collect()))
}

/// The list of the pack in `dir` written beside its weights; kept as it is where it is there already and of the files that are there.
pub fn write(dir: &Path, threads: usize) -> Result<()> {
    let size = |n: &String| std::fs::metadata(dir.join(n)).map(|m| m.len()).ok();
    let names = weights(dir);
    if List::of(dir).is_some_and(|l| l.0.len() == names.len() && names.iter().all(|n| l.0.get(n).map(Pieces::size) == size(n))) {
        return Ok(());
    }
    let to = dir.join(FILE);
    let tmp = dir.join(format!(".{FILE}.{}", std::process::id()));
    let r = list(dir, threads)
        .and_then(|l| std::fs::write(&tmp, l.text()).and_then(|()| std::fs::rename(&tmp, &to)).map_err(|e| Error(format!("{}: {e}", to.display()))));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// The pack in `dir` held to its list: the first piece that is not the list's, by its file and place; None where there is no list to hold it to.
pub fn check(dir: &Path, threads: usize) -> Result<Option<usize>> {
    let Some(want) = List::of(dir) else { return Ok(None) };
    let have = list(dir, threads)?;
    for (name, w) in &want.0 {
        let h = have.0.get(name).ok_or_else(|| Error(format!("{name} is in {FILE} and not in the directory")))?;
        if h.size() != w.size() {
            return Err(Error(format!("{name} has {} bytes, and {} by {FILE}", h.size(), w.size())));
        }
        if let Some((a, n, _)) = w.each().zip(h.each()).find(|(w, h)| w != h).map(|(w, _)| w) {
            return Err(Error(format!("{name}: bytes {a} to {} do not match the SHA-256 in {FILE}", a + n)));
        }
    }
    Ok(Some(want.0.values().map(|p| p.hashes.len()).sum()))
}

/// The pieces of the packs on this computer, by their hashes: the file each is in, and where.
#[derive(Default)]
pub struct Here(HashMap<Hash, (PathBuf, u64)>);

impl Here {
    /// Of the packs in `dirs`, the pieces that `list` has too. Read from their lists alone: a piece is held to its hash as it is taken (`Here::get`).
    pub fn of(dirs: impl IntoIterator<Item = PathBuf>, list: &List) -> Here {
        let want: HashSet<&Hash> = list.0.values().flat_map(|p| &p.hashes).collect();
        let mut out = HashMap::new();
        for dir in dirs {
            for (name, p) in List::of(&dir).unwrap_or_default().0 {
                let path = dir.join(&name);
                if std::fs::metadata(&path).is_ok_and(|m| m.len() == p.size()) {
                    out.extend(p.each().filter(|(_, _, h)| want.contains(h)).map(|(a, _, h)| (*h, (path.clone(), a))));
                }
            }
        }
        Here(out)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The `n` bytes whose hash is `h`, where a pack here has them still.
    pub fn get(&self, h: &Hash, n: u64) -> Option<Vec<u8>> {
        let (path, at) = self.0.get(h)?;
        let mut out = vec![0u8; n as usize];
        std::fs::File::open(path).and_then(|f| f.read_exact_at(&mut out, *at)).ok()?;
        (hash(&out) == *h).then_some(out)
    }

    /// The pieces of the weight file `p` that a pack here has: where each starts, its bytes and its hash.
    pub fn of_file<'a>(&'a self, p: &'a Pieces) -> impl Iterator<Item = (u64, u64, Hash)> + 'a {
        p.each().filter(|(_, _, h)| self.0.contains_key(*h)).map(|(a, n, h)| (a, n, *h))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::hub::{self, tests::mock_in};

    /// A safetensors file of the tensors `t` (name, bytes), its bytes made by a generator.
    pub(crate) fn file(t: &[(&str, usize)]) -> Vec<u8> {
        let mut at = 0;
        let entries: Vec<String> = t
            .iter()
            .map(|(n, b)| {
                at += b;
                format!("\"{n}\":{{\"dtype\":\"U8\",\"shape\":[{b}],\"data_offsets\":[{},{at}]}}", at - b)
            })
            .collect();
        let h = format!("{{{}}}", entries.join(","));
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h.as_bytes());
        out.extend((0..at as u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8));
        out
    }

    /// A directory of these files, under the system's temporary one.
    fn dir_of(name: &str, files: &[(String, Vec<u8>)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("glyd-engine-chunks-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (n, b) in files {
            let path = dir.join(n);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b).unwrap();
        }
        dir
    }

    /// The list of these files' weights.
    pub(crate) fn listed(files: &[(String, Vec<u8>)]) -> List {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = dir_of(&format!("listed-{}", N.fetch_add(1, Ordering::Relaxed)), files);
        let l = list(&dir, 3).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        l
    }

    /// The pieces of a file: they cover it end to end, a large tensor's start at its own start, none is over `PIECE` bytes (the header's aside), and small
    /// tensors share one.
    #[test]
    fn a_file_is_cut_at_its_tensors() {
        let big = PIECE * 2 + 5;
        let sizes = [100, 200, big, 7, PIECE - 1, 3, PIECE, 1, PIECE / 2, PIECE / 2, 1];
        let mut at = 1000;
        let t: Vec<(u64, u64)> = sizes
            .iter()
            .map(|&n| {
                at += n;
                (at - n, n)
            })
            .collect();
        let starts = cut(&t, 1000, at);
        assert_eq!((starts[0], starts[1], *starts.last().unwrap()), (0, 1000, at));
        assert!(starts.windows(2).all(|w| w[0] < w[1]) && starts[1..].windows(2).all(|w| w[1] - w[0] <= PIECE), "{starts:?}");
        for &(a, n) in &t {
            assert!(n < PIECE || starts.contains(&a), "{a} {n}: {starts:?}");
        }
        // (the two first tensors in one piece)
        assert_eq!(starts[2], 1300);
        // (no tensors, and a tensor of no bytes)
        assert_eq!((cut(&[], 40, 40), cut(&[(40, 0), (40, 6)], 40, 46)), (vec![0, 40], vec![0, 40, 46]));
    }

    /// A pack's list: of its weight files at the top and its draft model's, each piece's hash its bytes'; read back as it was written; kept where it is of
    /// the files that are there and made again where it is not; and a byte changed in the weights found, by its file and its place.
    #[test]
    fn a_pack_is_held_to_its_list() {
        let n = PIECE as usize;
        let (one, draft) = (file(&[("a", 1000), ("b", n + 9)]), file(&[("d", 77)]));
        let files =
            vec![("model.safetensors".to_string(), one.clone()), ("draft/model.safetensors".into(), draft.clone()), ("config.json".into(), b"{}".to_vec())];
        let dir = dir_of("pack", &files);
        assert_eq!(check(&dir, 2).unwrap(), None);
        write(&dir, 2).unwrap();
        let l = List::of(&dir).unwrap();
        assert_eq!(l.0.keys().collect::<Vec<_>>(), ["draft/model.safetensors", "model.safetensors"]);
        for (name, bytes) in [("model.safetensors", &one), ("draft/model.safetensors", &draft)] {
            let p = &l.0[name];
            assert_eq!(p.size(), bytes.len() as u64);
            assert!(p.each().all(|(a, n, h)| hash(&bytes[a as usize..(a + n) as usize]) == *h));
        }
        // (the header; a; b's first piece and its rest)
        assert_eq!((l.0["model.safetensors"].hashes.len(), check(&dir, 2).unwrap()), (4, Some(6)));
        assert_eq!(List::parse(&l.text()).unwrap(), l);

        let mut bad = one.clone();
        let at = bad.len() - 5;
        bad[at] ^= 1;
        std::fs::write(dir.join("model.safetensors"), &bad).unwrap();
        let e = check(&dir, 2).unwrap_err().msg;
        assert!(e.contains("model.safetensors: bytes") && e.contains("do not match"), "{e}");
        // (files of other sizes: the list is made again)
        std::fs::write(dir.join("model.safetensors"), file(&[("a", 1001)])).unwrap();
        assert!(check(&dir, 2).unwrap_err().msg.contains("bytes"));
        write(&dir, 2).unwrap();
        assert!(check(&dir, 2).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Texts that are not a list are refused: another format, a piece of no bytes or too many, hashes that are not as many, and a path out of the directory.
    #[test]
    fn a_list_that_is_not_one_is_refused() {
        let h = format!("\"{}\"", "ab".repeat(32));
        let of = |name: &str, bytes: &str, hashes: &str| {
            List::parse(&format!("{{\"format\":\"glyd-chunks/1\",\"files\":{{\"{name}\":{{\"bytes\":[{bytes}],\"sha256\":[{hashes}]}}}}}}"))
        };
        assert!(of("m.safetensors", "20,5", &format!("{h},{h}")).is_ok());
        assert!(List::parse("{\"format\":\"glyd-chunks/2\",\"files\":{}}").is_err() && List::parse("[").is_err());
        assert!(of("m.safetensors", "20,0", &format!("{h},{h}")).is_err());
        assert!(of("m.safetensors", &format!("20,{}", PIECE + 1), &format!("{h},{h}")).is_err());
        assert!(of("m.safetensors", "20,5", &h).is_err() && of("m.safetensors", "", "").is_err());
        assert!(of("m.safetensors", "20", "\"zz\"").is_err());
        assert!(of("../m.safetensors", "20", &h).is_err() && of("/m.safetensors", "20", &h).is_err());
    }

    /// A download of a pack takes the pieces another pack here holds from it and asks for the rest alone; one of them changed since its list was made is asked
    /// for too; and the file is the repo's by its SHA-256 either way.
    #[test]
    fn a_download_takes_what_packs_here_hold() {
        const RANGE: u64 = 1 << 20;
        let n = PIECE as usize;
        // (two packs that have `b` and `c` alike, at other places: `file` makes a file's bytes by their place, so they are put in here)
        let with = |t: &[(&str, usize)], same: &[(&str, u8)]| {
            let mut f = file(t);
            let data = f.len() - t.iter().map(|x| x.1).sum::<usize>();
            let mut at = data;
            for (name, bytes) in t {
                if let Some((_, seed)) = same.iter().find(|s| s.0 == *name) {
                    (0..*bytes).for_each(|i| f[at + i] = ((i as u32).wrapping_mul(2654435761) >> 20) as u8 ^ seed);
                }
                at += bytes;
            }
            f
        };
        let same = [("b", 1u8), ("c", 2u8)];
        let held = with(&[("x", 500), ("b", n + 40), ("c", 2 * n)], &same);
        let wanted = with(&[("y", 3000), ("c", 2 * n), ("z", 2000), ("b", n + 40)], &same);
        // (whole; one piece changed since its list was made; and another owner's pack, whose pieces are left alone: the requests would tell what is here)
        for (case, owner, changed) in [("whole", "org", false), ("changed", "org", true), ("another's", "else", false)] {
            let mut files = vec![("config.json".to_string(), b"{}".to_vec()), ("model.safetensors".to_string(), wanted.clone())];
            files.push((FILE.into(), listed(&files).text().into_bytes()));
            let (mock, hub, root) = mock_in(files, RANGE);
            let other = root.join(format!("models--{owner}--other/snapshots/aaaa"));
            std::fs::create_dir_all(&other).unwrap();
            std::fs::write(other.join("model.safetensors"), &held).unwrap();
            write(&other, 2).unwrap();
            if changed {
                let mut f = held.clone();
                let last = f.len() - 1; // (the last piece of c)
                f[last] ^= 1;
                std::fs::write(other.join("model.safetensors"), f).unwrap();
            }
            let remote = hub.list("org/model", "main").unwrap();
            let seen = AtomicUsize::new(0);
            let snap = hub.fetch(&remote, &hub::wanted(&remote), &|done, total| {
                assert!(done <= total);
                seen.store((total - done) as usize, Ordering::Relaxed);
            });
            assert!(std::fs::read(snap.unwrap().join("model.safetensors")).unwrap() == wanted, "{case}");
            assert_eq!(seen.load(Ordering::Relaxed), 0, "{case}: the progress ends at the whole");
            let asked: Vec<(u64, u64)> = mock
                .log
                .lock()
                .unwrap()
                .iter()
                .filter(|(path, range, _)| path == "/store/model.safetensors" && range.as_deref() != Some("bytes=0-0"))
                .filter_map(|(_, range, _)| {
                    range.as_deref()?.strip_prefix("bytes=")?.split_once('-').map(|(a, b)| (a.parse::<u64>().unwrap(), b.parse::<u64>().unwrap()))
                })
                .collect();
            // (the ranges and the pieces do not line up: where a piece here holds one end of a range, the rest of it is asked for, before the piece and after it)
            assert!(asked.iter().all(|(a, b)| a <= b && a / RANGE == b / RANGE), "{case}: {asked:?}");
            let in_part = (asked.iter().any(|r| r.0 % RANGE != 0), asked.iter().any(|r| (r.1 + 1) % RANGE != 0 && r.1 + 1 != wanted.len() as u64));
            assert_eq!(in_part, (owner == "org", owner == "org"), "{case}: {asked:?}");
            let asked: u64 = asked.iter().map(|(a, b)| b + 1 - a).sum();
            let alike = match owner {
                "org" => 3 * PIECE + 40 - if changed { PIECE } else { 0 },
                _ => 0,
            };
            // (b's rest of 40 bytes is a piece of its own: b's start cuts the file, and nothing follows it)
            assert_eq!((hub.copied(), asked), (alike, wanted.len() as u64 - alike), "{case}");
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
