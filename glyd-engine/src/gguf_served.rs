//! A GGUF file's weights read where they lie. The directory a GGUF becomes (src/gguf.rs) has the model's small files and, as `model.safetensors`, a safetensors file's header alone: which tensors a
//! 16-bit checkpoint of the file would hold, and where. A tensor's bytes are made as a loader asks for them, from the blocks of the GGUF, which is mapped: nothing of the weights is written to the
//! disk, where a copy of a 35B model took 115 GB and minutes.
//!
//! The reader is glyd-gpu's (`safetensors::set_away`), so whatever reads a checkpoint through it reads such a one. Another process that opens the directory by its path finds the GGUF by the record beside
//! the header (`find`), which is read only in the cache that Glyd made, and refuses it where the file is gone or another. What reads the bytes of the weight file itself has them another way: a table read by rows has its rows in the GGUF (`rows_at`),
//! and what cannot do without the file has it written first (`whole`), its size said and the disk's room looked at before.

use crate::ffi::Error;
use crate::gguf::{self, bf16_nearest, File, SOURCE};
use crate::gguf_arch::{Out, Values};
use crate::gguf_quant;
use crate::records;
use crate::ui::{Done, Refusal};
use glyd_gpu::json::{self, Value as J};
use glyd_gpu::safetensors::{self, Away};
use std::collections::HashMap;
use std::io::{self, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The weight file of such a directory.
pub(crate) const WEIGHTS: &str = "model.safetensors";
/// ggml's number of bf16.
const BF16: u32 = 30;
/// The bytes one thread makes at least where several make a run of rows.
const PART: usize = 4 << 20;
/// The bytes of whole tensors kept for the reads that follow: of those that are not made a row at a time (`Placed::whole`).
const KEPT: usize = 1 << 30;

/// How a tensor is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    I64,
    Bf16,
    F32,
}

impl Kind {
    fn width(self) -> u64 {
        match self {
            Kind::I64 => 8,
            Kind::Bf16 => 2,
            Kind::F32 => 4,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Kind::I64 => "I64",
            Kind::Bf16 => "BF16",
            Kind::F32 => "F32",
        }
    }
}

/// A tensor of the checkpoint: where its bytes are in the file it would be, and the stored tensor's row its rows begin at where they are a run of them, values and columns as stored.
struct Placed {
    o: Out,
    kind: Kind,
    at: u64,
    bytes: u64,
    run: Option<u64>,
}

impl Placed {
    /// Whether its rows are made from whole stored tensors, and not each from its own bytes or its own matrix of a stack.
    fn whole(&self) -> bool {
        self.o.join.iter().any(|p| p.turned) || self.o.turn.is_some() && self.o.batch <= 1
    }
}

/// The safetensors file that the tensors of a GGUF would be: its first bytes, its tensors in the order of their names and its size.
struct Layout {
    head: Vec<u8>,
    all: Vec<Placed>,
    size: u64,
}

impl Layout {
    /// The file's of the release's tensors `outs`: each in bf16, or in f32 where it is a vector whose values are past bf16 (`gguf::in_bf16`, which reads the values of a tensor stored in 16 bits
    /// or 32), or as `known` says. `lossy`: the GGUF is a quantized one, whose matrices are rounded to bf16.
    fn of(f: &File, mut outs: Vec<Out>, lossy: bool, known: Option<&HashMap<String, Kind>>) -> Done<Layout> {
        // (in the order of their names: the file is the same whatever the parts the tensors were in)
        outs.sort_by(|a, b| a.name.cmp(&b.name));
        let kind = |o: &Out| -> Done<Kind> {
            if let Some(k) = known.and_then(|k| k.get(&o.name)) {
                return Ok(*k);
            }
            let bf16 = match &o.floats {
                // (a list of the metadata the release holds as int64: as it is; one it holds as floats: in bf16 where every value is one)
                Some(v) => v.iter().all(|x| f32::from_bits((bf16_nearest(*x) as u32) << 16) == *x),
                None if o.ints.is_some() => return Ok(Kind::I64),
                None => gguf::in_bf16(f, o, lossy)?,
            };
            Ok(if bf16 { Kind::Bf16 } else { Kind::F32 })
        };
        let kinds: Vec<Mutex<Option<Done<Kind>>>> = outs.iter().map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..cores() {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(o) = outs.get(i) else { break };
                    *lock(&kinds[i]) = Some(kind(o));
                });
            }
        });
        let (mut entries, mut all, mut pos) =
            (vec![("__metadata__".into(), J::Object(vec![("format".into(), J::String("pt".into()))]))], Vec::with_capacity(outs.len()), 0u64);
        for (o, k) in outs.into_iter().zip(kinds) {
            let kind = k.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap_or_else(|| Err(Refusal::new(format!("{}: not read", o.name), "")))?;
            let bytes = o.rows * o.cols * kind.width();
            entries.push((
                o.name.clone(),
                J::Object(vec![
                    ("dtype".into(), J::String(kind.name().into())),
                    ("shape".into(), J::Array(o.shape.iter().map(|d| J::Number(d.to_string())).collect())),
                    ("data_offsets".into(), J::Array(vec![J::Number(pos.to_string()), J::Number((pos + bytes).to_string())])),
                ]),
            ));
            let own = o.ints.is_none() && o.floats.is_none() && o.values == Values::Stored && o.wide == o.cols;
            let run = if own { o.contiguous() } else { None };
            all.push(Placed { o, kind, at: pos, bytes, run });
            pos += bytes;
        }
        let mut header = json::to_compact(&J::Object(entries)).into_bytes();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut head = (header.len() as u64).to_le_bytes().to_vec();
        head.extend(header);
        let first = head.len() as u64;
        all.iter_mut().for_each(|p| p.at += first);
        Ok(Layout { head, all, size: first + pos })
    }
}

/// The dtypes a header says its tensors have.
fn kinds_in(head: &[u8]) -> Option<HashMap<String, Kind>> {
    let v = json::parse(std::str::from_utf8(head.get(8..)?).ok()?).ok()?;
    let one = |(n, t): &(String, J)| {
        let kind = match t.get("dtype").and_then(J::as_str)? {
            "I64" => Kind::I64,
            "BF16" => Kind::Bf16,
            "F32" => Kind::F32,
            _ => return None,
        };
        Some((n.clone(), kind))
    };
    Some(v.as_object()?.iter().filter_map(one).collect())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| std::thread::available_parallelism().map_or(8, |c| c.get()))
}

/// The threads that make rows now, of every read together: a loader's own threads read many tensors at once.
static BUSY: AtomicUsize = AtomicUsize::new(0);

/// A tensor's bytes, once they are made.
type Kept = Arc<Mutex<Option<Arc<Vec<u8>>>>>;

/// A GGUF whose weights this process reads where they lie.
struct Served {
    f: File,
    l: Layout,
    /// Tensors made whole for a part of them (`Placed::whole`), the newest last: each made once, however many ask for a part of it at a time.
    kept: Mutex<Vec<(usize, Kept)>>,
}

impl Served {
    /// The bytes of the file it stands for from `at` on.
    fn read(&self, mut at: u64, mut out: &mut [u8]) -> io::Result<()> {
        if at.checked_add(out.len() as u64).is_none_or(|e| e > self.l.size) {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "past the end of the weights"));
        }
        let head = self.l.head.len() as u64;
        if at < head {
            let n = ((head - at) as usize).min(out.len());
            out[..n].copy_from_slice(&self.l.head[at as usize..at as usize + n]);
            (at, out) = (at + n as u64, &mut out[n..]);
        }
        let mut i = self.l.all.partition_point(|p| p.at + p.bytes <= at);
        while !out.is_empty() {
            let p = &self.l.all[i];
            let n = ((p.at + p.bytes - at) as usize).min(out.len());
            let (now, rest) = std::mem::take(&mut out).split_at_mut(n);
            self.part(i, (at - p.at) as usize, now).map_err(|e| io::Error::other(e.what))?;
            (at, out, i) = (at + n as u64, rest, i + 1);
        }
        Ok(())
    }

    /// The bytes of tensor `i` from byte `from` of it on.
    fn part(&self, i: usize, from: usize, out: &mut [u8]) -> Done<()> {
        let p = &self.l.all[i];
        let row = (p.o.cols * p.kind.width()) as usize;
        if out.is_empty() {
            return Ok(());
        }
        let list: Option<Vec<u8>> = match (&p.o.ints, &p.o.floats) {
            (Some(v), _) => Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            (_, Some(v)) if p.kind == Kind::Bf16 => Some(v.iter().flat_map(|x| bf16_nearest(*x).to_le_bytes()).collect()),
            (_, Some(v)) => Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            _ => None,
        };
        if let Some(b) = list {
            let b = b.get(from..from + out.len()).ok_or_else(|| Refusal::new(format!("{}: a list of another length than its shape's", p.o.name), ""))?;
            out.copy_from_slice(b);
            return Ok(());
        }
        if p.whole() {
            if out.len() as u64 == p.bytes {
                return self.rows(p, 0..p.o.rows, out);
            }
            let place = {
                let mut kept = lock(&self.kept);
                if !kept.iter().any(|k| k.0 == i) {
                    kept.push((i, Kept::default()));
                    // (the bytes each takes, made yet or not)
                    let size = |k: &(usize, Kept)| self.l.all[k.0].bytes as usize;
                    while kept.len() > 1 && kept.iter().map(size).sum::<usize>() > KEPT {
                        kept.remove(0);
                    }
                }
                kept.iter().find(|k| k.0 == i).map(|k| k.1.clone()).unwrap_or_default()
            };
            let mut made = lock(&place);
            let all = match &*made {
                Some(b) => b.clone(),
                None => {
                    let mut b = vec![0u8; p.bytes as usize];
                    self.rows(p, 0..p.o.rows, &mut b)?;
                    made.insert(Arc::new(b)).clone()
                }
            };
            drop(made);
            out.copy_from_slice(&all[from..from + out.len()]);
            return Ok(());
        }
        let (first, end) = (from / row, (from + out.len()).div_ceil(row));
        if from % row == 0 && out.len() % row == 0 {
            return self.together(p, first as u64, row, out);
        }
        let mut b = vec![0u8; (end - first) * row];
        self.together(p, first as u64, row, &mut b)?;
        out.copy_from_slice(&b[from - first * row..][..out.len()]);
        Ok(())
    }

    /// The rows of `p` from row `first` on, `row` bytes each, by as many threads as the machine has to spare.
    fn together(&self, p: &Placed, first: u64, row: usize, out: &mut [u8]) -> Done<()> {
        let spare = cores().saturating_sub(BUSY.load(Ordering::Relaxed)).max(1);
        let threads = (out.len() / PART).clamp(1, spare);
        if threads == 1 {
            BUSY.fetch_add(1, Ordering::Relaxed);
            let r = self.rows(p, first..first + (out.len() / row) as u64, out);
            BUSY.fetch_sub(1, Ordering::Relaxed);
            return r;
        }
        let each = (out.len() / row).div_ceil(threads);
        BUSY.fetch_add(threads, Ordering::Relaxed);
        let done: Vec<Done<()>> = std::thread::scope(|s| {
            let all: Vec<_> = out
                .chunks_mut(each * row)
                .enumerate()
                .map(|(k, o)| {
                    let from = first + (k * each) as u64;
                    s.spawn(move || self.rows(p, from..from + (o.len() / row) as u64, o))
                })
                .collect();
            all.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Refusal::new(format!("{}: a thread that made its rows ended", p.o.name), "")))).collect()
        });
        BUSY.fetch_sub(threads, Ordering::Relaxed);
        done.into_iter().collect()
    }

    /// Rows `rows` of `p` into `out`, which they fill.
    fn rows(&self, p: &Placed, rows: Range<u64>, out: &mut [u8]) -> Done<()> {
        let t = &self.f.gguf.tensors[p.o.src];
        let row = (p.o.cols * p.kind.width()) as usize;
        if let (Some(a), Kind::Bf16) = (p.run, p.kind) {
            if t.ty == BF16 {
                let from = (a + rows.start) as usize * row;
                let b = self.f.data(t)?.get(from..from + out.len()).ok_or_else(|| Refusal::new(format!("{}: shorter than its rows", t.name), ""))?;
                out.copy_from_slice(b);
                return Ok(());
            }
            if let Some((values, size)) = gguf_quant::block(t.ty).filter(|b| (p.o.cols as usize).is_multiple_of(b.0)) {
                let n = p.o.cols as usize / values * size;
                let data = self.f.data(t)?;
                let mut v: Vec<f32> = Vec::with_capacity(p.o.cols as usize);
                for (i, o) in rows.zip(out.chunks_exact_mut(row)) {
                    let r = (a + i) as usize;
                    let b = data.get(r * n..(r + 1) * n).ok_or_else(|| Refusal::new(format!("{}: shorter than its rows", t.name), ""))?;
                    v.clear();
                    gguf_quant::dequantize(t.ty, b, &mut v);
                    in_bf16(&v, o);
                }
                return Ok(());
            }
        }
        let mut to = out.chunks_exact_mut(row);
        gguf::rows_in(&self.f, &p.o, rows, &mut |vals, raw| {
            let o = to.next().ok_or_else(|| Refusal::new(format!("{}: more rows than asked for", p.o.name), ""))?;
            match raw {
                Some(b) => o.copy_from_slice(b),
                None if p.kind == Kind::Bf16 => in_bf16(vals, o),
                None => o.chunks_exact_mut(4).zip(vals).for_each(|(o, v)| o.copy_from_slice(&v.to_le_bytes())),
            }
            Ok(())
        })
    }

    /// Tells this process's readers of checkpoints that the weight file `at` is read here.
    fn begin(self, at: &Path) -> io::Result<()> {
        let at = at.canonicalize()?;
        let s = Arc::new(self);
        safetensors::set_away(&at, away(&s))?;
        lock(&SERVED).get_or_insert_default().insert(at, s);
        Ok(())
    }
}

fn in_bf16(v: &[f32], out: &mut [u8]) {
    out.chunks_exact_mut(2).zip(v).for_each(|(o, x)| o.copy_from_slice(&bf16_nearest(*x).to_le_bytes()));
}

fn away(s: &Arc<Served>) -> Away {
    let r = s.clone();
    Away { size: s.l.size, read: Arc::new(move |at, out| r.read(at, out)) }
}

/// The GGUFs this process reads in place, by their directories' weight files.
static SERVED: Mutex<Option<HashMap<PathBuf, Arc<Served>>>> = Mutex::new(None);

fn served(weights: &Path) -> Option<Arc<Served>> {
    lock(&SERVED).as_ref()?.get(&weights.canonicalize().ok()?).cloned()
}

/// The weight file `at` of a directory made of the GGUF `f`, whose release's tensors are `outs`: read in place from here on; a file of the header alone is written where there is none. An earlier Glyd's
/// file with all the weights in it is left as it is and read as any.
pub(crate) fn serve(f: File, outs: Vec<Out>, lossy: bool, at: &Path) -> Done<()> {
    find_from_now();
    let io = |e: io::Error| Refusal::new(format!("{}: {e}", at.display()), "");
    let there = head_alone(at);
    if there.is_none() && at.exists() {
        return Ok(());
    }
    let l = Layout::of(&f, outs, lossy, there.as_deref().and_then(kinds_in).as_ref())?;
    if there.as_ref() != Some(&l.head) {
        std::fs::write(at, &l.head).map_err(io)?;
    }
    Served { f, l, kept: Mutex::default() }.begin(at).map_err(io)
}

/// A directory whose weight file is read in place has another name from here on.
pub(crate) fn moved(from: &Path, to: &Path) -> Done<()> {
    let io = |e: io::Error| Refusal::new(format!("{}: {e}", to.display()), "");
    // (the old name's folder is there no more: its canonical path is asked of the parent both are in)
    let (Some(root), Some(name)) = (from.parent(), from.file_name()) else { return Ok(()) };
    let was = root.canonicalize().map_err(io)?.join(name).join(WEIGHTS);
    let s = lock(&SERVED).as_mut().and_then(|all| all.remove(&was));
    if let Some(s) = s.filter(|_| head_alone(&to.join(WEIGHTS)).is_some()) {
        let at = to.join(WEIGHTS).canonicalize().map_err(io)?;
        safetensors::set_away(&at, away(&s)).map_err(io)?;
        lock(&SERVED).get_or_insert_default().insert(at, s);
    }
    Ok(())
}

/// Whether the directory `dir` is a GGUF's whose weights are read in the GGUF.
pub(crate) fn in_place(dir: &Path) -> bool {
    head_alone(&dir.join(WEIGHTS)).is_some()
}

/// The bytes of the file at `at` where it is a safetensors file's header and nothing after it.
fn head_alone(at: &Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let size = std::fs::metadata(at).ok()?.len();
    let mut f = std::fs::File::open(at).ok()?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).ok()?;
    if u64::from_le_bytes(n).checked_add(8) != Some(size) {
        return None;
    }
    let mut b = n.to_vec();
    f.read_to_end(&mut b).ok()?;
    Some(b)
}

/// The directories of GGUFs that this process opens by their paths are read in place too.
pub fn find_from_now() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| safetensors::set_finder(find));
}

/// What the weight file `at`, a header alone, is read from: the GGUF that the record beside it names, where the folder is one that Glyd made in its cache (`records::made_here`) and the file is still the
/// one the folder was made of. None for a header alone anywhere else, which is refused as a file cut short.
fn find(at: &Path) -> io::Result<Option<Away>> {
    let Some(dir) = at.parent().filter(|_| at.file_name().is_some_and(|n| n == WEIGHTS)) else { return Ok(None) };
    let Some(record) = records::read(dir, &["gguf"], SOURCE).and_then(|t| json::parse(&t).ok()) else { return Ok(None) };
    let Some(said) = record.get("at").and_then(J::as_str) else { return Ok(None) };
    let bad = |why: String| io::Error::other(format!("{}: its weights are read from {said}, {why}", at.display()));
    let from = records::place(said).ok_or_else(|| bad("which is not a whole path on this computer: name the GGUF again".into()))?;
    let f = File::open(&from).map_err(|e: Error| bad(format!("which cannot be read ({e})")))?;
    let changed = || bad("which is not the file it was made of any more: name the GGUF again".into());
    if record.get("files").and_then(J::as_str) != Some(f.stamp().1.as_str()) {
        return Err(changed());
    }
    // (the folder's name ends with what the GGUF's own header makes of it, and the header beside the record is the one that its tensors make: their names, shapes, places and the size)
    let (outs, lossy) = gguf::outs_of(&f).map_err(|e| bad(e.what))?;
    let named = dir.canonicalize()?.file_name().is_some_and(|n| n.to_string_lossy().ends_with(&format!("-{}", gguf::key_of(&f, &outs))));
    let there = head_alone(at);
    let l = Layout::of(&f, outs, lossy, there.as_deref().and_then(kinds_in).as_ref()).map_err(|e| bad(e.what))?;
    if !named || there.as_ref() != Some(&l.head) {
        return Err(changed());
    }
    let s = Arc::new(Served { f, l, kept: Mutex::default() });
    let there = away(&s);
    lock(&SERVED).get_or_insert_default().insert(at.canonicalize()?, s);
    Ok(Some(there))
}

/// Where the rows of a tensor lie in the GGUF, one after another as they are stored: the file, the first row's place in it, a row's bytes and ggml's type of them.
pub(crate) struct RowsAt {
    pub path: PathBuf,
    pub off: usize,
    pub stride: usize,
    pub ty: u32,
    /// The bytes of all of them.
    pub bytes: u64,
}

/// A row's bytes of the tensor `o` as the GGUF `g` stores it, and the stored tensor's row it begins at: None where its rows are not stored one after another as the release has them.
fn stored_rows(g: &gguf::Gguf, o: &Out) -> Option<(usize, u64)> {
    let own = o.ints.is_none() && o.floats.is_none() && o.values == Values::Stored && o.wide == o.cols && o.shape.len() > 1;
    let (from, cols) = (own.then(|| o.contiguous()).flatten()?, o.cols as usize);
    match gguf_quant::block(g.tensors[o.src].ty) {
        Some((values, size)) if cols.is_multiple_of(values) => Some((cols / values * size, from)),
        None if g.tensors[o.src].ty == BF16 => Some((cols * 2, from)),
        _ => None,
    }
}

/// The bytes such a tensor's rows take in the file.
pub(crate) fn stored_bytes(g: &gguf::Gguf, o: &Out) -> Option<u64> {
    stored_rows(g, o).map(|(stride, _)| o.rows * stride as u64)
}

/// The rows of tensor `name` of the weight file `weights`, where that is read in place: None where they are not stored one after another as the release has them.
pub(crate) fn rows_at(weights: &Path, name: &str) -> Option<RowsAt> {
    let s = served(weights)?;
    let i = s.l.all.binary_search_by(|p| p.o.name.as_str().cmp(name)).ok()?;
    let p = Some(&s.l.all[i]).filter(|p| p.kind == Kind::Bf16)?;
    let t = &s.f.gguf.tensors[p.o.src];
    let (stride, from) = stored_rows(&s.f.gguf, &p.o)?;
    let (path, off) = s.f.place(t);
    Some(RowsAt { path: path.into(), off: off as usize + from as usize * stride, stride, ty: t.ty, bytes: p.o.rows * stride as u64 })
}

/// The GGUF's files that the weight file `weights` is read from, where it is read in place.
pub(crate) fn files(weights: &Path) -> Option<Vec<PathBuf>> {
    served(weights).map(|s| s.f.paths())
}

/// A stored row's bytes `q` of ggml's type `ty` as bf16 into `o`.
pub(crate) fn row_in_bf16(ty: u32, q: &[u8], o: &mut [u8]) {
    if ty == BF16 {
        return o.copy_from_slice(q);
    }
    let mut v = Vec::with_capacity(o.len() / 2);
    gguf_quant::dequantize(ty, q, &mut v);
    in_bf16(&v, o);
}

/// The weight file of the directory `dir` written whole, for `what` reads it from the disk itself: nothing where it is whole already. Its size is said first, and it is refused where the disk has not the
/// room.
pub(crate) fn whole(dir: &Path, what: &str, log: &dyn Fn(&str)) -> Done<()> {
    let at = dir.join(WEIGHTS);
    if head_alone(&at).is_some() && served(&at).is_none() {
        // (a directory another process made)
        safetensors::File::open(&at).map_err(|e| Refusal::new(e.to_string(), ""))?;
    }
    let Some(s) = served(&at) else { return Ok(()) };
    let gb = |n: u64| format!("{:.1} GB", n as f64 / 1e9);
    if let Some(free) = crate::hub::disk_free(dir).filter(|f| *f < s.l.size) {
        return Err(Refusal::new(
            format!(
                "{what} reads the model's weights from the disk as 16-bit values, {} in {}, and that disk has {} free",
                gb(s.l.size),
                crate::os::tilde(dir),
                gb(free)
            ),
            "Free that much, set GLYD_CACHE to a folder on a larger disk, or choose a level that fits the GPU",
        ));
    }
    log(&format!("glyd: {what} reads the model's weights from the disk as 16-bit values: writing {} to {}", gb(s.l.size), crate::os::tilde(dir)));
    let tmp = dir.join(format!(".{WEIGHTS}-{}", std::process::id()));
    let write = || -> io::Result<()> {
        let mut w = std::fs::File::create(&tmp)?;
        let mut b = vec![0u8; (64u64 << 20).min(s.l.size) as usize];
        let mut at = 0;
        while at < s.l.size {
            let n = ((s.l.size - at) as usize).min(b.len());
            s.read(at, &mut b[..n])?;
            w.write_all(&b[..n])?;
            at += n as u64;
        }
        w.sync_all()?;
        std::fs::rename(&tmp, dir.join(WEIGHTS))
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Refusal::new(format!("{}: {e}", at.display()), "")
    })?;
    let io = |e: io::Error| Refusal::new(format!("{}: {e}", at.display()), "");
    safetensors::no_longer_away(&at).map_err(io)?;
    if let (Ok(at), Some(all)) = (at.canonicalize(), lock(&SERVED).as_mut()) {
        all.remove(&at);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use glyd_gpu::safetensors::Checkpoint;

    /// The directory `dir` of a GGUF has no weights in it, and a part of any of its tensors, wherever it begins and ends, is that part of the whole tensor.
    pub(crate) fn held_to_the_whole(dir: &Path) {
        let at = dir.join(WEIGHTS);
        let ck = Checkpoint::open(dir).unwrap();
        let s = served(&at).expect("its weights are read in place");
        assert_eq!(std::fs::metadata(&at).unwrap().len(), s.l.head.len() as u64);
        for name in ck.names().map(str::to_string).collect::<Vec<_>>() {
            let (f, t) = ck.get(&name).unwrap();
            let all = f.read(t).unwrap();
            let n = all.len();
            // (the first bytes, a middle, an end, and one byte in)
            for (a, b) in [(0, n.min(1)), (n / 3, n - n / 5), (n / 2, n), (n.saturating_sub(3), n), (1.min(n), n / 2 + 1)] {
                let mut some = vec![0u8; b.saturating_sub(a)];
                s.read(t.offset + a as u64, &mut some).unwrap();
                assert!(some == all[a.min(b)..b], "{name}: bytes {a}..{b} of {n}");
            }
        }
        // (and a row costs its own values: one of a tensor's many, or its own matrix of a stack, where it is not one that is turned)
        for p in s.l.all.iter().filter(|p| p.o.ints.is_none() && p.o.floats.is_none() && p.o.rows > 1 && !p.whole()) {
            let row = (p.o.cols * p.kind.width()) as usize;
            let before = gguf::tests::DECODED.get();
            s.read(p.at + row as u64, &mut vec![0; row]).unwrap();
            let own = if p.o.turn.is_some() { p.o.rows / p.o.batch * p.o.cols } else { p.o.cols };
            assert!(
                gguf::tests::DECODED.get() - before <= own,
                "{}: {} values decoded for a row of {}",
                p.o.name,
                gguf::tests::DECODED.get() - before,
                p.o.cols
            );
        }
        // (a read across every tensor at once, the header's bytes before them)
        let mut whole = vec![0u8; s.l.size as usize];
        s.read(0, &mut whole).unwrap();
        for name in ck.names() {
            let (f, t) = ck.get(name).unwrap();
            assert!(whole[t.offset as usize..(t.offset + t.bytes) as usize] == f.read(t).unwrap(), "{name}");
        }
        assert!(s.read(s.l.size - 1, &mut [0; 2]).is_err());
    }

    fn made(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("glyd-served-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tiny-Q8_0.gguf");
        std::fs::write(&file, gguf::tests::tiny_q8()).unwrap();
        let out = gguf::materialize(&file, &dir.join("cache"), &|_| {}).unwrap();
        (dir, file, out)
    }

    fn forget(out: &Path) {
        let at = out.join(WEIGHTS).canonicalize().unwrap();
        safetensors::no_longer_away(&at).unwrap();
        lock(&SERVED).as_mut().unwrap().remove(&at);
    }

    fn embedding(out: &Path) -> Vec<u8> {
        Checkpoint::open(out).unwrap().read("model.embed_tokens.weight").unwrap()
    }

    /// A record is followed only in the cache that Glyd made, and only to a whole path; anywhere else a header alone is a file cut short.
    #[test]
    fn a_record_elsewhere_is_not_followed() {
        let (dir, file, out) = made("elsewhere");
        forget(&out);
        let name = out.file_name().unwrap();
        let copied = |to: &Path| {
            std::fs::create_dir_all(to).unwrap();
            for e in std::fs::read_dir(&out).unwrap().flatten() {
                std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
            }
        };
        // (the whole folder copied to another place, one deeper in the cache, and one that the cache holds a link to)
        let (away, deeper) = (dir.join("models").join(name), dir.join("cache/inner").join(name));
        copied(&away);
        copied(&deeper);
        let mut others = vec![away.clone(), deeper];
        #[cfg(unix)]
        {
            let linked = dir.join("cache").join(format!("linked-{}", name.to_string_lossy()));
            std::os::unix::fs::symlink(&away, &linked).unwrap();
            others.push(linked);
        }
        for d in &others {
            assert!(find(&d.join(WEIGHTS)).unwrap().is_none(), "{}", d.display());
            assert!(Checkpoint::open(d).is_err() && served(&d.join(WEIGHTS)).is_none(), "{}", d.display());
        }
        // (in its own folder it is, and there only with a whole path, whatever else the record says)
        assert!(find(&out.join(WEIGHTS)).unwrap().is_some());
        forget(&out);
        let text = std::fs::read_to_string(out.join(SOURCE)).unwrap();
        let whole = json::parse(&text).unwrap().get("at").and_then(J::as_str).unwrap().to_string();
        let up = format!("{}/../{}", file.parent().unwrap().display(), file.strip_prefix(dir.parent().unwrap()).unwrap().display());
        for at in [up.as_str(), "tiny-Q8_0.gguf", "../../tiny-Q8_0.gguf", r"\\server\share\tiny-Q8_0.gguf"] {
            let quoted = |t: &str| json::to_compact(&J::String(t.into()));
            std::fs::write(out.join(SOURCE), text.replace(&quoted(&whole), &quoted(at))).unwrap();
            let e = find(&out.join(WEIGHTS)).err().expect("refused").to_string();
            assert!(e.contains("which is not a whole path on this computer"), "{at}: {e}");
        }
        // (another GGUF at the place, of the same length and time: its header is not the folder's)
        std::fs::write(out.join(SOURCE), &text).unwrap();
        let time = std::fs::metadata(&file).unwrap().modified().unwrap();
        let mut bytes = std::fs::read(&file).unwrap();
        // (a number of its metadata: the key, its type, the value)
        let key = b"qwen3.context_length";
        let i = bytes.windows(key.len()).position(|w| w == key).expect("a key of the header") + key.len() + 4;
        bytes[i] ^= 1;
        // (written over as it lies: Windows cuts no file short that is mapped)
        let mut f = std::fs::File::options().write(true).open(&file).unwrap();
        io::Write::write_all(&mut f, &bytes).unwrap();
        f.set_modified(time).unwrap();
        drop(f);
        assert!(find(&out.join(WEIGHTS)).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Another process has the directory's path alone: the weights are found by the record in it, and refused in words where the GGUF is another one or gone. Named again, a file that changed is read.
    #[test]
    fn a_directory_opened_by_its_path_finds_its_gguf() {
        let (dir, file, out) = made("found");
        held_to_the_whole(&out);
        let was = embedding(&out);
        forget(&out);
        assert_eq!(embedding(&out), was);
        // (written again: another modification time)
        forget(&out);
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options().write(true).open(&file).unwrap().set_modified(later).unwrap();
        let why = |out: &Path| Checkpoint::open(out).err().expect("refused").to_string();
        assert!(why(&out).contains("tiny-Q8_0.gguf, which is not the file it was made of any more"), "{}", why(&out));
        assert_eq!(gguf::materialize(&file, &dir.join("cache"), &|_| {}).unwrap(), out);
        assert_eq!(embedding(&out), was);
        forget(&out);
        std::fs::remove_file(&file).unwrap();
        assert!(why(&out).contains("tiny-Q8_0.gguf, which cannot be read"), "{}", why(&out));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What cannot do without the file has it written: the same bytes, read from the disk from then on, by this process and with the GGUF gone; and a second asking writes nothing.
    #[test]
    fn a_whole_copy_is_the_same_weights() {
        let (dir, file, out) = made("whole");
        let was = embedding(&out);
        let said = std::cell::RefCell::new(Vec::new());
        whole(&out, "a cluster", &|l| said.borrow_mut().push(l.to_string())).unwrap();
        assert!(
            said.borrow().len() == 1 && said.borrow()[0].contains("a cluster reads the model's weights from the disk as 16-bit values: writing 0.0 GB"),
            "{said:?}"
        );
        assert!(served(&out.join(WEIGHTS)).is_none() && head_alone(&out.join(WEIGHTS)).is_none());
        assert_eq!(embedding(&out), was);
        whole(&out, "a cluster", &|l| said.borrow_mut().push(l.to_string())).unwrap();
        assert_eq!(said.borrow().len(), 1);
        // (as an earlier Glyd's: the file named again leaves it, and reads it)
        assert_eq!(gguf::materialize(&file, &dir.join("cache"), &|_| {}).unwrap(), out);
        assert!(served(&out.join(WEIGHTS)).is_none());
        std::fs::remove_file(&file).unwrap();
        assert_eq!(embedding(&out), was);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A table read by rows: each row from the GGUF's own bytes, the row the checkpoint has.
    #[test]
    fn a_tables_rows_are_the_checkpoints() {
        let (dir, _, out) = made("rows");
        let was = embedding(&out);
        let ck = Checkpoint::open(&out).unwrap();
        let (_, t) = ck.get("model.embed_tokens.weight").unwrap();
        let (rows, cols) = (t.shape[0], t.shape[1] as usize);
        let at = rows_at(&out.join(WEIGHTS), "model.embed_tokens.weight").unwrap();
        assert!(at.stride < cols * 2, "as the file stores them");
        let table = crate::dynamic::tables::HostTable::of(&ck, vec!["model.embed_tokens.weight".into()], cols).unwrap();
        let ids: Vec<u64> = (0..rows).rev().chain([0, 5, 5]).collect();
        let mut got = vec![0u8; ids.len() * cols * 2];
        table.gather(&ids, &mut got).unwrap();
        for (i, r) in ids.iter().enumerate() {
            let row = *r as usize * cols * 2;
            assert!(got[i * cols * 2..][..cols * 2] == was[row..row + cols * 2], "row {r}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
