//! A GGUF file's quantized matrices held on the GPU at the file's own size: Q4_0, Q8_0, Q4_K and Q6_K blocks (a Q4_K_M file is the last two), each row
//! block of 64 rows in its own type, in place of the bf16 they decode to (src/gguf_quant.rs). The products and the lookups of rows read a pack of them
//! as any other layout's (`fold::GGUF_TAG`; gpu/glyd_gpu_kernels.h's `Gguf`, which says where every byte lies), and the values are those the decoded
//! path holds: every weight the bf16 nearest the f32 the file decodes to (but for a zero's sign).
//!
//! Development builds alone: `GLYD_ENGINE_GGUF=held` turns it on, on an NVIDIA GPU at the lossless level; every other run decodes, as before.
//! `gguf::resolve` notes the file for the directory it makes of it (`note`), the loader packs a matrix from the file where every tensor of it is held
//! (`packed`), and the planner counts the same matrices at the same bytes (`Held::item_bytes`, `Held::table`): one rule, `Held::ranges`.

use crate::ffi::{err, Error, Result, Words};
use crate::gguf::{bf16_nearest, f16_to_f32, File, Gguf};
use crate::gguf_arch::{Out, Values};
use crate::gguf_quant::{self as quant, Q4_0, Q4_K, Q6_K, Q8_0};
use crate::weights::{member_rows, Packed, ZERO_ROWS};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The rows of a row block, whose weights are one type's.
const ROWS: usize = 64;
/// The columns of a step.
const STEP: usize = 16;
/// The bytes of the pack's third buffer, which no kernel reads.
const BASE_BYTES: usize = 16;

/// The kernels' number of a type (`Gguf::Kind`), where they read it.
fn kind(ty: u32) -> Option<u32> {
    Some(match ty {
        Q4_0 => 0,
        Q8_0 => 1,
        Q4_K => 2,
        Q6_K => 3,
        _ => return None,
    })
}

/// A step's codes in bytes.
fn step_bytes(kind: u32) -> usize {
    match kind {
        1 => 1024,
        3 => 768,
        _ => 512,
    }
}

/// A row block's bytes, `cols` columns: its steps' codes, then its scales.
fn block_bytes(kind: u32, cols: usize) -> usize {
    let ks = cols / STEP;
    ks * step_bytes(kind)
        + match kind {
            2 => ks / 16 * 1280,
            3 => ks / 16 * 1152,
            _ => ks / 2 * 128,
        }
}

/// The table's bytes of `blocks` row blocks: a word each, to a whole 16.
fn table_bytes(blocks: usize) -> usize {
    (blocks * 4).next_multiple_of(16)
}

/// Whether the kernels read a matrix of `rows` x `cols` of the type `ty`: whole row blocks of whole blocks of the file.
fn takes(ty: u32, rows: u64, cols: u64) -> bool {
    kind(ty).is_some() && rows > 0 && cols > 0 && rows.is_multiple_of(ROWS as u64) && quant::block(ty).is_some_and(|(n, _)| cols.is_multiple_of(n as u64))
}

/// Rows of an item from one tensor: its name, its first row and how many (`None`: rows of zeros).
type Range<'a> = (Option<&'a str>, usize, usize);

/// The GGUF file a directory was made of: the tensors held as the file has them.
pub(crate) struct Held {
    /// The file, open; None where a plan read its headers alone.
    file: Option<File>,
    /// Each tensor held, by the release's name: its type and its rows in the file.
    tensors: HashMap<String, (u32, Out)>,
}

/// What of a model's matrices is held, for a plan sized by its config: their bytes in bf16 and on the GPU, in all and each layer's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sizes {
    pub(crate) all: (u64, u64),
    pub(crate) layers: Vec<(u64, u64)>,
}

static ANY: AtomicBool = AtomicBool::new(false);
static DIRS: Mutex<Vec<(PathBuf, Arc<Held>)>> = Mutex::new(Vec::new());

/// Whether this run holds a GGUF's blocks at their own size.
pub(crate) fn asked() -> bool {
    crate::tune!("GLYD_ENGINE_GGUF").as_deref() == Some("held") && !cfg!(target_os = "macos") && crate::vendor::here().vendor == crate::plan::Vendor::Nvidia
}

/// Whether any directory of this process is held so.
pub(crate) fn any() -> bool {
    ANY.load(Ordering::Relaxed)
}

fn key(dir: &Path) -> PathBuf {
    dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())
}

/// Notes that the directory `dir` was made of the GGUF of header `g`, whose tensors are the release's `outs`: `file` is the file itself, None where only its
/// headers were read (a plan). What it holds, as text; None where none of its matrices can be.
pub(crate) fn note(dir: &Path, file: Option<File>, g: &Gguf, outs: &[Out]) -> Option<String> {
    let held = Held { file, tensors: held_of(g, outs) };
    let said = held.said(g);
    let (dir, mut dirs) = (key(dir), DIRS.lock().unwrap_or_else(|e| e.into_inner()));
    dirs.retain(|x| x.0 != dir);
    if !held.tensors.is_empty() {
        dirs.push((dir, Arc::new(held)));
        ANY.store(true, Ordering::Relaxed);
    }
    said
}

/// What `note` noted of `dir`.
pub(crate) fn of(dir: &Path) -> Option<Arc<Held>> {
    if !any() {
        return None;
    }
    let dir = key(dir);
    DIRS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|x| x.0 == dir).map(|x| x.1.clone())
}

/// Refused: a GPU's part of the matrices of a directory held so.
pub(crate) fn whole_only(dir: &Path) -> Result<()> {
    match of(dir) {
        Some(_) => err("GLYD_ENGINE_GGUF=held: a GGUF's blocks are held whole on one GPU, not a part of each matrix on each: leave it unset"),
        None => Ok(()),
    }
}

/// The matrices a product multiplies by together, whose tensors are held all or none: a layer's experts, else the tensors of one module.
fn group(name: &str) -> &str {
    match name.find(".experts.") {
        Some(i) => &name[..i + ".experts.".len()],
        None => name.rsplitn(3, '.').nth(2).unwrap_or(""),
    }
}

/// Whether the tensor is a router's, which its block reads as bf16 and no product here.
fn router(name: &str) -> bool {
    name.ends_with(".gate.weight") || name.contains("router")
}

/// The tensors of `outs` held: matrices of 256 rows and columns or more of a type the kernels read, as the file stores them but for the order of their
/// rows, in a group (`group`) whose every matrix is.
fn held_of(g: &Gguf, outs: &[Out]) -> HashMap<String, (u32, Out)> {
    let matrix = |o: &Out| o.shape.len() >= 2 && !router(&o.name);
    let ty = |o: &Out| -> Option<u32> {
        let plain = o.values == Values::Stored
            && o.join.is_empty()
            && o.turn.is_none()
            && o.gather.is_empty()
            && o.batch <= 1
            && o.ints.is_none()
            && o.floats.is_none();
        let t = g.tensors.get(o.src).filter(|_| plain && o.contiguous_cols())?;
        let own = [o.shape[o.shape.len() - 2], o.shape[o.shape.len() - 1]];
        let whole = t.dims.first() == Some(&o.cols) && own[1] == o.cols && own.iter().all(|&d| d >= 256) && own[0].is_multiple_of(ROWS as u64);
        (whole && takes(t.ty, o.rows, o.cols)).then_some(t.ty)
    };
    let not: HashSet<&str> = outs.iter().filter(|o| matrix(o) && ty(o).is_none()).map(|o| group(&o.name)).collect();
    outs.iter().filter(|o| matrix(o) && !not.contains(group(&o.name))).filter_map(|o| Some((o.name.clone(), (ty(o)?, o.clone())))).collect()
}

impl Held {
    /// What of the file `g` is held and what is decoded, as text; None where nothing is held.
    fn said(&self, g: &Gguf) -> Option<String> {
        if self.tensors.is_empty() {
            return None;
        }
        let (mut held, mut srcs) = (BTreeMap::<&str, usize>::new(), HashSet::new());
        for (ty, o) in self.tensors.values() {
            srcs.insert(o.src);
            *held.entry(name_of(*ty)).or_default() += 1;
        }
        let held = held.iter().map(|(n, c)| format!("{n} ({c} tensors)")).collect::<Vec<_>>().join(", ");
        let mut rest = BTreeMap::<String, usize>::new();
        for (i, t) in g.tensors.iter().enumerate() {
            if quant::block(t.ty).is_some() && !srcs.contains(&i) {
                *rest.entry(t.type_name()).or_default() += 1;
            }
        }
        let rest = match rest.is_empty() {
            true => String::new(),
            false => format!("; decoded to bf16: {}", rest.iter().map(|(n, c)| format!("{n} ({c} tensors)")).collect::<Vec<_>>().join(", ")),
        };
        Some(format!("glyd: GLYD_ENGINE_GGUF=held: at the lossless level on one GPU, held at the file's own size: {held}{rest}"))
    }

    /// The rows an item of `members` stacked is read from, where every one of them is held and they are `rows` x `cols` in all; else None (it is decoded).
    fn ranges<'a>(&self, members: &'a [String], rows: usize, cols: usize) -> Option<Vec<Range<'a>>> {
        let (mut out, mut at) = (Vec::with_capacity(members.len()), 0);
        for (i, m) in members.iter().enumerate() {
            if m == ZERO_ROWS {
                if i + 1 != members.len() || at == 0 || at > rows || !takes(Q4_0, (rows - at) as u64, cols as u64) {
                    return None;
                }
                out.push((None, 0, rows - at));
                at = rows;
                continue;
            }
            let part = member_rows(m);
            let name = part.map_or(m.as_str(), |p| p.0);
            let (_, o) = self.tensors.get(name)?;
            let (a, b) = part.map_or((0, o.rows as usize), |p| (p.1, p.2));
            if o.cols as usize != cols || a >= b || b > o.rows as usize || (b - a) % ROWS != 0 {
                return None;
            }
            out.push((Some(name), a, b - a));
            at += b - a;
        }
        (at == rows && at > 0).then_some(out)
    }

    fn kind_of(&self, r: &Range) -> u32 {
        r.0.and_then(|n| self.tensors.get(n)).and_then(|t| kind(t.0)).unwrap_or(0)
    }

    /// The bytes a pack of `ranges` takes on the GPU.
    fn bytes(&self, ranges: &[Range], cols: usize) -> u64 {
        let data: usize = ranges.iter().map(|r| r.2 / ROWS * block_bytes(self.kind_of(r), cols)).sum();
        (data + table_bytes(ranges.iter().map(|r| r.2 / ROWS).sum()) + BASE_BYTES) as u64
    }

    /// The bytes the item of `members` stacked takes on the GPU, where it is held.
    pub(crate) fn item_bytes(&self, members: &[String], rows: usize, cols: usize) -> Option<u64> {
        Some(self.bytes(&self.ranges(members, rows, cols)?, cols))
    }

    /// Each of `packs` that is held, by its first part's name, with its bytes on the GPU.
    pub(crate) fn packs(&self, packs: &[crate::qwen35::Pack35]) -> HashMap<String, u64> {
        let one = |p: &crate::qwen35::Pack35| {
            let members: Vec<String> = p.parts.iter().map(|x| x.0.clone()).collect();
            Some((members.first()?.clone(), self.item_bytes(&members, p.rows(), p.cols)?))
        };
        packs.iter().filter_map(one).collect()
    }

    /// `packs`' sizes, of a model of `layers` layers.
    pub(crate) fn sizes(&self, packs: &[crate::qwen35::Pack35], layers: usize) -> Sizes {
        let (held, mut s) = (self.packs(packs), Sizes { layers: vec![(0, 0); layers], ..Sizes::default() });
        for p in packs {
            let Some((name, &bytes)) = p.parts.first().and_then(|x| held.get_key_value(&x.0)) else { continue };
            let bf16 = 2 * (p.rows() * p.cols) as u64;
            s.all = (s.all.0 + bf16, s.all.1 + bytes);
            if let Some(l) = crate::sizes::layer_of(name).and_then(|l| s.layers.get_mut(l)) {
                *l = (l.0 + bf16, l.1 + bytes);
            }
        }
        s
    }

    /// `table` with each tensor held at its bytes on the GPU and under its type's name (a routed expert's only where `experts`: the expert cache's places
    /// hold them decoded).
    pub(crate) fn table(&self, table: &crate::sizes::Table, experts: bool) -> crate::sizes::Table {
        let rows = table.rows.iter().map(|r| match self.tensors.get(&r.name) {
            Some((ty, o)) if experts || !r.name.contains(".experts.") => {
                let bytes = self.bytes(&[(Some(r.name.as_str()), 0, o.rows as usize)], o.cols as usize);
                crate::sizes::Row { dtype: name_of(*ty).into(), bytes, ..r.clone() }
            }
            _ => r.clone(),
        });
        crate::sizes::Table { rows: rows.collect() }
    }

    /// The item of `members` stacked, packed from the file; None where it is not held.
    pub(crate) fn pack(&self, members: &[String], rows: usize, cols: usize) -> Result<Option<Packed>> {
        let Some(ranges) = self.ranges(members, rows, cols) else { return Ok(None) };
        let file = self.file.as_ref().ok_or_else(|| Error(format!("{}: the GGUF file's headers alone were read, not its weights", members.join(" + "))))?;
        // (each row block: its range and its first row there)
        let blocks: Vec<(usize, usize)> = ranges.iter().enumerate().flat_map(|(i, r)| (0..r.2 / ROWS).map(move |b| (i, r.1 + b * ROWS))).collect();
        let (mut table, mut at) = (Vec::with_capacity(table_bytes(blocks.len())), 0usize);
        for &(i, _) in &blocks {
            let k = self.kind_of(&ranges[i]);
            let place = u32::try_from(at / 128).ok().filter(|p| p >> 30 == 0).ok_or_else(|| Error(format!("{}: past 128 GiB", members.join(" + "))))?;
            table.extend((place << 2 | k).to_le_bytes());
            at += block_bytes(k, cols);
        }
        table.resize(table_bytes(blocks.len()), 0);
        let mut data = vec![0u8; at];
        // (each row block's own bytes, dealt to the threads in runs)
        let mut jobs: Vec<(usize, usize, &mut [u8])> = Vec::with_capacity(blocks.len());
        let mut left = data.as_mut_slice();
        for &(i, row) in &blocks {
            let (own, more) = left.split_at_mut(block_bytes(self.kind_of(&ranges[i]), cols));
            jobs.push((i, row, own));
            left = more;
        }
        let one = |i: usize, row: usize, out: &mut [u8]| -> Result<()> {
            let Some((ty, o)) = ranges[i].0.and_then(|n| self.tensors.get(n)) else { return Ok(()) };
            let (t, k) = (&file.gguf.tensors[o.src], self.kind_of(&ranges[i]));
            let bytes = file.data(t)?;
            let (values, size) = quant::block(*ty).unwrap_or((1, 0));
            let each = cols / values * size;
            for r in 0..ROWS {
                let at = o.row((row + r) as u64) as usize * each;
                let b = bytes.get(at..at + each).ok_or_else(|| Error(format!("{}: row {} is past its data", o.name, row + r)))?;
                if !put_row(k, r, b, cols, out) {
                    return err(format!("{}: row {}: a block's scale is not a finite number", o.name, row + r));
                }
            }
            Ok(())
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(jobs.len() / 16).max(1);
        let run = jobs.len().div_ceil(threads);
        std::thread::scope(|s| {
            let one = &one;
            let all: Vec<_> = jobs.chunks_mut(run).map(|c| s.spawn(move || c.iter_mut().try_for_each(|(i, row, out)| one(*i, *row, out)))).collect();
            all.into_iter().try_for_each(|h| h.join().unwrap_or_else(|_| err("a thread that packs a GGUF's blocks stopped")))
        })?;
        Ok(Some(pack_of(data, table, rows, cols)))
    }
}

/// The pack of the row blocks `data` that `table` places.
fn pack_of(data: Vec<u8>, table: Vec<u8>, rows: usize, cols: usize) -> Packed {
    let words = Words::Tiered { blocks: 0, block_base: 0, tiers: [crate::fold::GGUF_TAG << 24, 0, 0] };
    Packed { data, b1: table, b2: vec![0; BASE_BYTES], words, rows, cols, from: Default::default() }
}

/// `Held::pack` of the directory `dir` at `level`: None where the matrix is decoded, at a level that is not lossless too.
pub(crate) fn packed(dir: &Path, members: &[String], rows: usize, cols: usize, level: crate::weights::Layout) -> Result<Option<Packed>> {
    match of(dir).filter(|_| lossless(level)) {
        Some(h) => h.pack(members, rows, cols),
        None => Ok(None),
    }
}

/// The levels at which a file's blocks are held: the lossless ones.
pub(crate) fn lossless(level: crate::weights::Layout) -> bool {
    matches!(level, crate::weights::Layout::Tiered | crate::weights::Layout::Twelve)
}

fn name_of(ty: u32) -> &'static str {
    match ty {
        Q4_0 => "Q4_0",
        Q8_0 => "Q8_0",
        Q4_K => "Q4_K",
        _ => "Q6_K",
    }
}

/// Where the code of a row block's row `r`, column `c` of 16 lies in its step: the word's byte, and the bits' place in the word (Int4's place for four bits
/// or the low four of six; Q8_0's byte).
fn code_at(kind: u32, r: usize, c: usize) -> (usize, usize) {
    // (row 8 n + g; the pair 2 n + c / 8 of lane 4 g + c % 8 / 2, a weight each half)
    let (lane, pair, half) = (4 * (r % 8) + c % 8 / 2, 2 * (r / 8) + c / 8, c % 2);
    let (word, bits) = if kind == 1 { (pair / 2, 16 * (pair % 2) + 8 * half) } else { (pair / 4, 4 * (pair % 4) + 16 * half) };
    (8 * (lane + 32 * (word / 2)) + 4 * (word % 2) + if kind == 3 { 256 } else { 0 }, bits)
}

/// The place of a six-bit code's high two bits, as `code_at`'s.
fn high_at(r: usize, c: usize) -> (usize, usize) {
    let (lane, pair) = (4 * (r % 8) + c % 8 / 2, 2 * (r / 8) + c / 8);
    (4 * (lane + 32 * (pair / 8)), 2 * (pair % 8) + 16 * (c % 2))
}

fn or_bits(out: &mut [u8], (at, bits): (usize, usize), v: u32) {
    out[at + bits / 8] |= (v << (bits % 8)) as u8;
}

/// Row `r` of a row block, the file's blocks `b`, put in the row block's bytes `out` (zeros before); false where a scale is not finite.
fn put_row(kind: u32, r: usize, b: &[u8], cols: usize, out: &mut [u8]) -> bool {
    let step = step_bytes(kind);
    let (codes, scales) = out.split_at_mut(cols / STEP * step);
    let place = 8 * (r % 8) + r / 8;
    let finite = |h: &[u8]| u16::from_le_bytes([h[0], h[1]]) & 0x7C00 != 0x7C00;
    let mut code = |c: usize, v: u8| {
        let own = &mut codes[c / STEP * step..(c / STEP + 1) * step];
        match kind {
            3 => {
                or_bits(own, code_at(3, r, c % STEP), (v & 15) as u32);
                or_bits(own, high_at(r, c % STEP), (v >> 4) as u32);
            }
            _ => or_bits(own, code_at(kind, r, c % STEP), v as u32),
        }
    };
    let mut ok = true;
    match kind {
        0 | 1 => {
            for (i, q) in b.chunks_exact(if kind == 0 { 18 } else { 34 }).enumerate() {
                ok &= finite(q);
                scales[i * 128 + 2 * place..][..2].copy_from_slice(&q[..2]);
                (0..32).for_each(|j| code(32 * i + j, if kind == 0 { quant::nibble(&q[2..], j) } else { q[2 + j] ^ 0x80 }));
            }
        }
        2 => {
            for (i, q) in b.chunks_exact(144).enumerate() {
                ok &= finite(q) && finite(&q[2..]);
                let own = &mut scales[i * 1280..(i + 1) * 1280];
                own[4 * place..][..4].copy_from_slice(&q[..4]);
                for run in 0..8 {
                    let (scale, offset) = quant::scale_offset(&q[4..16], run);
                    own[256 + 128 * run + 2 * place..][..2].copy_from_slice(&[scale, offset]);
                }
                (0..256).for_each(|j| code(256 * i + j, quant::paired(&q[16..144], j)));
            }
        }
        _ => {
            for (i, q) in b.chunks_exact(210).enumerate() {
                ok &= finite(&q[208..]);
                let own = &mut scales[i * 1152..(i + 1) * 1152];
                own[2 * place..][..2].copy_from_slice(&q[208..210]);
                (0..16).for_each(|run| own[128 + 64 * run + place] = q[192 + run]);
                (0..256).for_each(|j| code(256 * i + j, quant::six(q, j)));
            }
        }
    }
    ok
}

/// The bf16 words of a pack of a file's blocks ([rows, cols]), decoded on the host as the kernels decode it: `PackBuf::words`' of the tag. False where the
/// buffers are not those of such a pack.
pub(crate) fn unpack(data: &[u8], table: &[u8], rows: usize, cols: usize, out: &mut [u16]) -> bool {
    if out.len() != rows * cols || !rows.is_multiple_of(ROWS) || cols == 0 || table.len() < rows / ROWS * 4 {
        return false;
    }
    for (rb, words) in out.chunks_exact_mut(ROWS * cols).enumerate() {
        let word = u32::from_le_bytes([table[4 * rb], table[4 * rb + 1], table[4 * rb + 2], table[4 * rb + 3]]);
        let (kind, at) = (word & 3, (word >> 2) as usize * 128);
        if !cols.is_multiple_of(if kind < 2 { 32 } else { 256 }) {
            return false;
        }
        let Some(b) = data.get(at..at + block_bytes(kind, cols)) else { return false };
        let step = step_bytes(kind);
        let (codes, scales) = b.split_at(cols / STEP * step);
        let half = |at: usize| f16_to_f32(u16::from_le_bytes([scales[at], scales[at + 1]]));
        for (r, row) in words.chunks_exact_mut(cols).enumerate() {
            let place = 8 * (r % 8) + r / 8;
            for (c, w) in row.iter_mut().enumerate() {
                let (k, own) = (c / STEP, &codes[c / STEP * step..]);
                let bits = |(at, bits): (usize, usize)| own[at + bits / 8] >> (bits % 8);
                let (u, s, m) = match kind {
                    0 | 1 => {
                        let d = half(k / 2 * 128 + 2 * place);
                        let u = bits(code_at(kind, r, c % STEP));
                        if kind == 0 {
                            (u & 15, d, 8.0 * d)
                        } else {
                            (u, d, 128.0 * d)
                        }
                    }
                    2 => {
                        let at = k / 16 * 1280;
                        let run = at + 256 + k % 16 / 2 * 128 + 2 * place;
                        let (d, dmin) = (half(at + 4 * place), half(at + 4 * place + 2));
                        (bits(code_at(2, r, c % STEP)) & 15, d * scales[run] as f32, dmin * scales[run + 1] as f32)
                    }
                    _ => {
                        let at = k / 16 * 1152;
                        let s = half(at + 2 * place) * scales[at + 128 + k % 16 * 64 + place] as i8 as f32;
                        ((bits(code_at(3, r, c % STEP)) & 15) | (bits(high_at(r, c % STEP)) & 3) << 4, s, 32.0 * s)
                    }
                };
                *w = bf16_nearest((u as f32).mul_add(s, -m));
            }
        }
    }
    true
}

/// A row's blocks of the type `ty`, its codes and its scales a fixed sequence from `seed`: every scale a finite fp16.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn blocks(ty: u32, values: usize, seed: &mut u64) -> Vec<u8> {
    let mut next = || {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    };
    let (n, size) = quant::block(ty).unwrap_or((1, 0));
    let mut out = Vec::new();
    for _ in 0..values / n {
        let mut b: Vec<u8> = (0..size).map(|_| next() as u8).collect();
        // (fp16 of 2^-9 or so: a model's scales, both signs)
        let at: &[usize] = match ty {
            Q4_K => &[0, 2],
            Q6_K => &[208],
            _ => &[0],
        };
        for &a in at {
            b[a..a + 2].copy_from_slice(&((next() as u16 & 0x83FF) | 0x1800 | (next() as u16 & 0x0400)).to_le_bytes());
        }
        out.extend(b);
    }
    out
}

/// The bf16 words the decoded path holds of `bytes`, a zero's sign left out (`plain`).
#[cfg(any(test, feature = "dev"))]
pub(crate) fn decoded(ty: u32, bytes: &[u8]) -> Vec<u16> {
    let mut v = Vec::new();
    quant::dequantize(ty, bytes, &mut v);
    v.into_iter().map(bf16_nearest).map(plain).collect()
}

#[cfg(any(test, feature = "dev"))]
pub(crate) fn plain(w: u16) -> u16 {
    if w == 0x8000 {
        0
    } else {
        w
    }
}

/// A pack of `rows` x `cols` whose row blocks are the four types in turn, random, with the bf16 words the decoded path holds of them.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn random(rows: usize, cols: usize, seed: &mut u64) -> (Packed, Vec<u16>) {
    let (mut data, mut table, mut want) = (Vec::new(), Vec::new(), Vec::with_capacity(rows * cols));
    for rb in 0..rows / ROWS {
        let ty = [Q4_K, Q8_0, Q6_K, Q4_0][rb % 4];
        let k = kind(ty).unwrap_or(0);
        table.extend(((data.len() / 128) as u32 * 4 + k).to_le_bytes());
        let mut out = vec![0u8; block_bytes(k, cols)];
        for r in 0..ROWS {
            let b = blocks(ty, cols, seed);
            put_row(k, r, &b, cols, &mut out);
            want.extend(decoded(ty, &b));
        }
        data.extend(out);
    }
    table.resize(table_bytes(rows / ROWS), 0);
    (pack_of(data, table, rows, cols), want)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row block packed is, decoded, the reference's values of the file's blocks, for each type and several widths; and two row blocks of different types
    /// in one pack are each its own.
    #[test]
    fn a_pack_decodes_to_the_references_values() {
        let mut seed = 7;
        for cols in [256, 512, 1280] {
            let (p, want) = random(5 * ROWS, cols, &mut seed);
            let mut got = vec![0u16; want.len()];
            assert!(unpack(&p.data, &p.b1, p.rows, cols, &mut got));
            assert!(got.into_iter().map(plain).eq(want), "{cols} columns");
        }
    }

    /// A row block takes about the file's bytes: the scales beside a Q4_0 or a Q8_0 matrix's codes as the file has them, a k-quant's within a sixteenth.
    #[test]
    fn a_pack_is_about_the_files_size() {
        for (ty, cols) in [(Q4_0, 32), (Q8_0, 32), (Q4_K, 256), (Q6_K, 256)] {
            let (values, size) = quant::block(ty).unwrap();
            let (own, file) = (block_bytes(kind(ty).unwrap(), cols), ROWS * cols / values * size);
            assert!(own >= file && own * 16 <= file * 17, "{}: {own} of {file}", name_of(ty));
        }
    }

    /// A scale that is no finite number is refused, not packed.
    #[test]
    fn a_scale_that_is_not_finite_is_refused() {
        let mut b = blocks(Q4_0, 32, &mut 3);
        b[..2].copy_from_slice(&0x7C00u16.to_le_bytes());
        assert!(!put_row(0, 0, &b, 32, &mut vec![0u8; block_bytes(0, 32)]));
    }

    /// The tensors one product multiplies by are one group.
    #[test]
    fn a_layers_experts_are_one_group() {
        assert_eq!(group("model.layers.3.mlp.experts.7.gate_proj.weight"), group("model.layers.3.mlp.experts.0.down_proj.weight"));
        assert_eq!(group("model.layers.3.self_attn.q_proj.weight"), "model.layers.3.self_attn");
        assert_ne!(group("model.layers.3.mlp.up_proj.weight"), group("model.layers.4.mlp.up_proj.weight"));
        assert_eq!(group("lm_head.weight"), "");
    }
}
