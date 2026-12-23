//! `glyd-engine ggufmap GGUF RELEASE` (#557): what a family's GGUF row must say, found from the file and the release it was converted from.
//!
//! The file's tensors are aligned to the release's description as the reading aligns them (`gguf_base`: the shared names, then the shape at the layer, or
//! the shape turned), and each pair is compared by range reads of both files (a few rows of each: no file is downloaded): the stored values as they
//! are, or as one of the changes a row can undo (`gguf_arch::Op`: a norm stored as 1 + w, a decay as exp or -exp, rows turned for the rotary, a matrix
//! stored turned, its rows reversed, an expert's gate and up rows in two halves). A stored tensor not of its release tensor's size, or a tensor of the
//! description no stored tensor gave, is looked for as a join of the stored tensors there that aligned to nothing (`Op::Join`, each part's rows a head
//! in every column; `Op::Block`, each in its own columns and zeros in the others). The config the shared keys make of the file's metadata is compared
//! with the release's, key by key, and each that differs is looked for among the file's own keys. Printed: the row's exceptions as the table's data,
//! and a verdict: the file reads with no row, reads with these exceptions, or has tensors and keys that match nothing the tool knows (said with why: a
//! block type the engine does not decode is said as such, not as a failure to map).
//!
//! GGUF is a file (any part of a split one; a file of its header alone reads as far as its header) or `ORG/REPO[@REVISION]/PATH.gguf` on the Hub;
//! RELEASE a Hub repo (`--revision R`). `--rows N`: the rows of each tensor read (4). `--record DIR`: the GGUF's header recorded there as well
//! (DIR/NAME.json, `Gguf::record`: its metadata and tensor table, a split file's parts as one, no weights), the fixture tests/fixtures/gguf holds.

use crate::args::Args;
use crate::ffi::{err, Error, Result};
use crate::gguf::{self, Gguf, Tensor};
use crate::gguf_arch::{self, Op};
use crate::gguf_base;
use crate::hub::{self, Hub};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Where the GGUF's bytes are: a file mapped, or a file of the Hub read by ranges.
enum Bytes {
    Local(gguf::File),
    /// The file's parts on the Hub, each with where its tensors' data begins.
    Hub {
        files: Files,
        parts: Vec<(hub::Entry, u64)>,
    },
}

/// A storage address of the Hub's and when it was given.
type Address = Arc<Mutex<(String, Instant)>>;

/// A repo's files read by ranges. An address of the storage is good for about an hour and a comparison of a large model takes longer: the Hub is asked for
/// a new one where the storage refuses it or it is ten minutes old (`Hub::range_into`).
struct Files {
    hub: Hub,
    remote: hub::Remote,
    at: Mutex<BTreeMap<String, Address>>,
}

impl Files {
    fn new(hub: Hub, remote: hub::Remote) -> Files {
        Files { hub, remote, at: Mutex::new(BTreeMap::new()) }
    }

    /// Bytes `a .. b` of `e`, or to its end where that comes first.
    fn read(&self, e: &hub::Entry, a: u64, b: u64) -> Result<Vec<u8>> {
        let known = self.at.lock().unwrap_or_else(|e| e.into_inner()).get(&e.path).cloned();
        let address = match known {
            Some(x) => x,
            None => {
                let x = Arc::new(Mutex::new((patiently(|| self.hub.location(&self.remote, e))?, Instant::now())));
                self.at.lock().unwrap_or_else(|e| e.into_inner()).insert(e.path.clone(), x.clone());
                x
            }
        };
        let mut out = vec![0u8; b.min(e.size).saturating_sub(a) as usize];
        if !out.is_empty() {
            patiently(|| self.hub.range_into(&self.remote, e, &address, a, &mut out))?;
        }
        Ok(out)
    }
}

/// `f` again after a wait where the Hub says too many requests were asked (429), up to six times, the waits doubling from two seconds.
fn patiently<T, E: std::fmt::Display>(mut f: impl FnMut() -> std::result::Result<T, E>) -> Result<T>
where
    Error: From<E>,
{
    let mut wait = 2;
    for _ in 0..6 {
        match f() {
            Err(e) if e.to_string().contains("429") => {
                std::thread::sleep(std::time::Duration::from_secs(wait));
                wait *= 2;
            }
            r => return Ok(r?),
        }
    }
    Ok(f()?)
}

/// The GGUF: its header and where its tensors' bytes are.
struct Source {
    name: String,
    g: Gguf,
    bytes: Bytes,
}

impl Source {
    fn open(hub: &Hub, spec: &str) -> Result<Source> {
        if Path::new(spec).is_file() {
            let f = gguf::File::open(Path::new(spec))?;
            return Ok(Source { name: spec.to_string(), g: f.gguf.clone(), bytes: Bytes::Local(f) });
        }
        // ORG/REPO[@REVISION]/PATH.gguf
        let mut it = spec.splitn(3, '/');
        let (org, repo, path) = match (it.next(), it.next(), it.next()) {
            (Some(o), Some(r), Some(p)) if p.ends_with(".gguf") => (o, r, p),
            _ => return err(format!("{spec}: not a file, nor ORG/REPO[@REVISION]/PATH.gguf")),
        };
        let (repo, rev) = repo.split_once('@').unwrap_or((repo, "main"));
        let remote = hub.list(&format!("{org}/{repo}"), rev)?;
        let name = path.rsplit('/').next().unwrap_or(path);
        let dir = &path[..path.len() - name.len()];
        let paths: Vec<String> = match gguf::split_of(name) {
            Some((prefix, _, m)) => (1..=m).map(|n| format!("{dir}{}", gguf::split_name(prefix, n, m))).collect(),
            None => vec![path.to_string()],
        };
        let mut headers = Vec::new();
        let mut parts = Vec::new();
        for p in &paths {
            let e = remote.files.iter().find(|e| &e.path == p).cloned().ok_or_else(|| Error(format!("{org}/{repo}: no file {p}")))?;
            let mut n = 4u64 << 20;
            let g = loop {
                let b = patiently(|| hub.prefix(&remote, &e, n))?;
                match Gguf::parse_header(&b, e.size) {
                    Ok(g) => break g,
                    Err(_) if (b.len() as u64) < e.size && n < 1 << 30 => n *= 4,
                    Err(x) => return err(format!("{p}: {x}")),
                }
            };
            parts.push((e, g.data_offset));
            headers.push((p.clone(), g));
        }
        let g = gguf::merge(headers)?;
        Ok(Source {
            name: format!("{org}/{repo}@{}/{path}", remote.commit.get(..8).unwrap_or(&remote.commit)),
            g,
            bytes: Bytes::Hub { files: Files::new(Hub::from_env(), remote), parts },
        })
    }

    /// `len` bytes of tensor `t` from byte `at` of its data.
    fn read(&self, t: &Tensor, at: u64, len: u64) -> Result<Vec<u8>> {
        match &self.bytes {
            Bytes::Local(f) => {
                let d = f.data(t)?;
                let (a, b) = (at as usize, (at + len) as usize);
                d.get(a..b).map(<[u8]>::to_vec).ok_or_else(|| Error(format!("{}: past its bytes", t.name)))
            }
            Bytes::Hub { files, parts } => {
                let (e, data) = &parts[t.part];
                let a = data + t.offset + at;
                files.read(e, a, a + len)
            }
        }
    }

    /// Rows `r0 .. r0 + n` of tensor `t` (seen as rows of its first dimension's elements) as f32: a 16-bit or f32 tensor's values, a quantized one's decoded.
    /// Err with the type's name where it is not decoded.
    fn rows(&self, t: &Tensor, r0: u64, n: u64) -> std::result::Result<Vec<f32>, String> {
        let cols = t.dims.first().copied().unwrap_or(1);
        let (name, per, size) = gguf::type_info(t.ty).ok_or_else(|| format!("type {}", t.ty))?;
        let decoded = matches!(t.ty, gguf::F32 | gguf::F16 | gguf::BF16) || crate::gguf_quant::block(t.ty).is_some();
        if !decoded {
            return Err(name.to_string());
        }
        let row = cols / per * size;
        let b = self.read(t, r0 * row, n * row).map_err(|e| e.to_string())?;
        if let Some(v) = gguf::floats(t.ty, &b) {
            return Ok(v);
        }
        let mut v = Vec::new();
        crate::gguf_quant::dequantize(t.ty, &b, &mut v);
        Ok(v)
    }
}

/// The release: its config and its tensors (by name: the file, dtype, shape and where their bytes are).
struct Release {
    files: Files,
    cfg: Value,
    tensors: BTreeMap<String, (usize, String, Vec<u64>, u64)>,
}

impl Release {
    fn open(hub: &Hub, repo: &str, rev: &str) -> Result<Release> {
        let remote = hub.list(repo, rev)?;
        let cfg: Value = serde_json::from_str(&hub.text(repo, &remote.commit, "config.json")?).map_err(|e| Error(format!("{repo}/config.json: {e}")))?;
        let mut tensors = BTreeMap::new();
        for (i, e) in remote.files.iter().enumerate().filter(|(_, e)| e.path.ends_with(".safetensors")) {
            let (h, data) = patiently(|| hub.header(&remote, e))?;
            for (name, dtype, shape, a, _) in h {
                tensors.insert(name, (i, dtype, shape, data + a));
            }
        }
        if tensors.is_empty() {
            return err(format!("{repo}: no safetensors"));
        }
        Ok(Release { files: Files::new(Hub::from_env(), remote), cfg, tensors })
    }

    /// Rows `r0 .. r0 + n` of the release's tensor `name` as f32 (seen as rows of its last dimension): BF16, F16, F32, and FP8 with its block scales
    /// (`NAME_scale_inv` or `X.qscale_weight`, blocks of 128). Err with the dtype where it is another stored form.
    fn rows(&self, name: &str, r0: u64, n: u64) -> std::result::Result<Vec<f32>, String> {
        let (i, dt, shape, at) = self.tensors.get(name).ok_or_else(|| format!("{name}: not in the release"))?;
        let cols = shape.last().copied().unwrap_or(1).max(1);
        let w = match dt.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            "F8_E4M3" => 1,
            d => return Err(d.to_string()),
        };
        let a = at + r0 * cols * w;
        let b = self.files.read(&self.files.remote.files[*i], a, a + n * cols * w).map_err(|e| e.to_string())?;
        Ok(match dt.as_str() {
            "BF16" => b.chunks_exact(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16)).collect(),
            "F16" => b.chunks_exact(2).map(|x| gguf::f16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect(),
            "F32" => b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(),
            _ => {
                // (Mistral's releases name them `X.qscale_weight`, the same blocks)
                let names = [format!("{name}_scale_inv"), format!("{}qscale_weight", name.strip_suffix("weight").unwrap_or(name))];
                let s = names.into_iter().find(|s| self.tensors.contains_key(s)).ok_or_else(|| "F8_E4M3 with no block scales".to_string())?;
                let sshape = &self.tensors[&s].2;
                let sc = sshape.last().copied().unwrap_or(1);
                let (b0, b1) = (r0 / 128, (r0 + n.max(1) - 1) / 128);
                let scales = self.rows(&s, b0, b1 - b0 + 1)?;
                b.iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        let (r, c) = (r0 + k as u64 / cols, k as u64 % cols);
                        glyd_gpu::fp8::e4m3(x) * scales[((r / 128 - b0) * sc + c / 128) as usize]
                    })
                    .collect()
            }
        })
    }

    fn shape(&self, name: &str) -> Option<&Vec<u64>> {
        self.tensors.get(name).map(|t| &t.2)
    }
}

/// How a stored tensor's values are the release's.
#[derive(Clone, Debug, PartialEq)]
enum Found {
    /// The same values, bit for bit (or the release's rounded to the stored 16 bits: `rounded`).
    Same { rounded: bool },
    /// Within the quantized type's rounding (relative RMS error, correlation).
    Near(f64, f64),
    /// Not compared: the stored type, or the release's stored form, is not decoded here.
    Unread(String),
    /// Not the release tensor's size: a part of it, or several of it in one (a split or a join, which a row writes by hand).
    Size(String),
    /// No change the tool knows makes them equal.
    Nothing,
}

/// A stored tensor and what it is in the release.
struct Pair {
    stored: String,
    release: String,
    ops: Vec<Op>,
    by: &'static str,
    found: Found,
    /// Whether its values were compared (else its pattern's compared pairs' finding is said of it).
    compared: bool,
}

fn same_bits(g: &[f32], r: &[f32]) -> Option<bool> {
    if g.len() != r.len() || g.is_empty() {
        return None;
    }
    if g.iter().zip(r).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())) {
        return Some(false);
    }
    // (the release's values rounded to bf16, which the converter stores them in)
    let round = |x: f32| f32::from_bits((gguf_bf16(x) as u32) << 16);
    g.iter().zip(r).all(|(a, b)| a.to_bits() == round(*b).to_bits()).then_some(true)
}

fn gguf_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
}

/// Relative RMS error and correlation of `g` against `r`.
fn near(g: &[f32], r: &[f32]) -> (f64, f64) {
    let n = g.len().min(r.len()).max(1) as f64;
    let (mut e, mut rr, mut gg, mut gr, mut sg, mut sr) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for (a, b) in g.iter().zip(r) {
        let (a, b) = (*a as f64, *b as f64);
        e += (a - b) * (a - b);
        rr += b * b;
        gg += a * a;
        gr += a * b;
        sg += a;
        sr += b;
    }
    let cov = gr / n - sg / n * sr / n;
    let var = ((gg / n - (sg / n).powi(2)) * (rr / n - (sr / n).powi(2))).sqrt();
    ((e / rr.max(1e-30)).sqrt(), if var > 0.0 { cov / var } else { 0.0 })
}

/// Whether the stored values `g` are the release's `r` as they are, or as near as a quantized type holds them.
fn compare(g: &[f32], r: &[f32], quantized: bool) -> Found {
    if quantized {
        let (e, c) = near(g, r);
        return if e < 0.35 && c > 0.9 { Found::Near(e, c) } else { Found::Nothing };
    }
    match same_bits(g, r) {
        Some(rounded) => Found::Same { rounded },
        // (not the same bits, but the same values to a part in a hundred: a file made from another copy of the weights, said as near)
        None => {
            let (e, c) = near(g, r);
            if e < 0.02 && c > 0.999 {
                Found::Near(e, c)
            } else {
                Found::Nothing
            }
        }
    }
}

/// The rows of the release's description by layer, and what the reading aligns a stored tensor to.
struct Target {
    d: crate::runtime::describe::Described,
    index: gguf_base::Index,
    names: BTreeSet<String>,
}

/// The tool's work: the pairs, the release's tensors the file stores in parts, the stored tensors that align to nothing, the description's tensors
/// nothing gave, and the config's keys.
struct Report {
    pairs: Vec<Pair>,
    joined: Vec<Joined>,
    /// Stored tables the converter makes, of no tensor of the release.
    made: Vec<String>,
    unaligned: Vec<String>,
    missing: Vec<String>,
    keys: Vec<(String, String, &'static str)>,
    unread_types: BTreeMap<String, usize>,
}

/// A part of a release's tensor of heads as the tool finds it (`Op::Join`, `Op::Block`): the stored tensor, its rows a head, whether each head of it is
/// stored turned, and the release's columns it fills (`cols` of them from `col`; `block`: only those, the others of its rows zeros in the release).
#[derive(Clone, Debug, PartialEq)]
struct Part {
    stored: String,
    rows: u64,
    turned: bool,
    col: u64,
    cols: u64,
    block: bool,
}

/// A release's tensor the file stores in parts, at every layer of a pattern: the release's pattern, each part's stored pattern with its change as a
/// row writes it and the config keys its numbers are, how the values compared, and the layers.
struct Joined {
    release: String,
    parts: Vec<(String, String, String)>,
    found: Found,
    layers: usize,
}

/// Every pick of `k` of `0..n`, in order.
fn picks(n: usize, k: usize) -> Vec<Vec<usize>> {
    if k == 0 {
        return vec![Vec::new()];
    }
    (0..n)
        .flat_map(|first| {
            picks(n, k - 1).into_iter().filter(move |rest| rest.iter().all(|&r| r > first)).map(move |mut rest| {
                rest.insert(0, first);
                rest
            })
        })
        .collect()
}

/// Every order of `v`.
fn orders<T: Clone>(v: &[T]) -> Vec<Vec<T>> {
    if v.len() <= 1 {
        return vec![v.to_vec()];
    }
    (0..v.len())
        .flat_map(|i| {
            let mut rest = v.to_vec();
            let x = rest.remove(i);
            orders(&rest).into_iter().map(move |mut o| {
                o.insert(0, x.clone());
                o
            })
        })
        .collect()
}

/// Rows `x0 .. x0 + n` of head `h` of the part `p` as the release's rows (n rows of its `cols` values): a head of a part stored turned is read whole and
/// read down its columns.
fn part_rows(src: &Source, p: &Part, h: u64, x0: u64, n: u64) -> std::result::Result<Vec<f32>, String> {
    let st = src.g.tensor(&p.stored).ok_or_else(|| format!("{}: not in the file", p.stored))?;
    if !p.turned {
        return src.rows(st, h * p.rows + x0, n);
    }
    // ([heads, cols, rows]: head h's stored rows are the release's columns)
    let all = src.rows(st, h * p.cols, p.cols)?;
    let mut out = Vec::with_capacity((n * p.cols) as usize);
    for x in x0..x0 + n {
        for c in 0..p.cols {
            out.push(*all.get((c * p.rows + x) as usize).ok_or("short")?);
        }
    }
    Ok(out)
}

/// Whether the parts `parts`, in order, of `h` heads are the release's tensor `rn` ([h · per, rc]): at the first and the last head, the first and the
/// last `k` rows of each part equal to the release's in the part's columns (as near as the stored type holds them), and, for a part of its own columns,
/// the release's other columns of those rows zeros exactly. How they compared, or None.
fn joined_as(src: &Source, rel: &Release, rn: &str, parts: &[Part], h: u64, rc: u64, k: u64) -> Option<Found> {
    let per: u64 = parts.iter().map(|p| p.rows).sum();
    let (mut worst_e, mut worst_c, mut all_same) = (0f64, 1f64, true);
    let mut heads = vec![0, h - 1];
    heads.dedup();
    for hh in heads {
        let mut off = 0;
        for p in parts {
            let n = k.min(p.rows);
            let mut at = vec![0, p.rows - n];
            at.dedup();
            let quantized = src.g.tensor(&p.stored).is_some_and(|t| crate::gguf_quant::block(t.ty).is_some());
            for x0 in at {
                let r = rel.rows(rn, hh * per + off + x0, n).ok()?;
                let g = part_rows(src, p, hh, x0, n).ok()?;
                if r.len() as u64 != n * rc || g.len() as u64 != n * p.cols {
                    return None;
                }
                let mut mine = Vec::with_capacity(g.len());
                for i in 0..n {
                    let row = &r[(i * rc) as usize..((i + 1) * rc) as usize];
                    mine.extend_from_slice(&row[p.col as usize..(p.col + p.cols) as usize]);
                    if p.block && row[..p.col as usize].iter().chain(&row[(p.col + p.cols) as usize..]).any(|x| *x != 0.0) {
                        return None;
                    }
                }
                match compare(&g, &mine, quantized) {
                    Found::Same { .. } => {}
                    Found::Near(e, c) => {
                        all_same = false;
                        worst_e = worst_e.max(e);
                        worst_c = worst_c.min(c);
                    }
                    _ => return None,
                }
            }
            off += p.rows;
        }
    }
    Some(if all_same { Found::Same { rounded: false } } else { Found::Near(worst_e, worst_c) })
}

/// The parts among `cands` (stored names at one layer) that are the release's matrix `rn` as a join: two or three of them in an order, of a count of
/// heads the config has (the most first), each of its rows a head, in every column of the release's or in its own (from the first, after another part's
/// columns, or to the last); the first arrangement whose values are the release's (`joined_as`). None where none is.
fn find_join(src: &Source, rel: &Release, cfg: &Value, rn: &str, cands: &[String], k: u64) -> Option<(Vec<Part>, u64, Found)> {
    let &[rr, rc] = &rel.shape(rn)?[..] else { return None };
    let mut heads: Vec<u64> = ["num_attention_heads", "num_key_value_heads"].iter().filter_map(|x| gguf_arch::cfg_u(cfg, x).ok()).chain([1]).collect();
    heads.sort_unstable_by(|a, b| b.cmp(a));
    heads.dedup();
    let cands = &cands[..cands.len().min(8)];
    for h in heads.into_iter().filter(|h| *h > 0 && rr % h == 0) {
        let per = rr / h;
        // (each candidate's forms at h heads: its rows a head and its columns, as stored or each head turned)
        let forms: Vec<Vec<Part>> = cands
            .iter()
            .map(|n| {
                let Some(st) = src.g.tensor(n) else { return Vec::new() };
                let form = |rows: u64, cols: u64, turned: bool| Part { stored: n.clone(), rows, turned, col: 0, cols, block: cols < rc };
                match st.shape()[..] {
                    [m, c] if m % h == 0 && m > 0 && c <= rc => vec![form(m / h, c, false)],
                    [hh, a, b] if hh == h => {
                        [(a, b, false), (b, a, true)].into_iter().filter(|(r, c, _)| *c <= rc && *r > 0).map(|(r, c, t)| form(r, c, t)).collect()
                    }
                    _ => Vec::new(),
                }
            })
            .collect();
        for size in 2..=3usize.min(cands.len()) {
            for pick in picks(cands.len(), size) {
                // (one form of each, their rows a head's)
                let mut choices: Vec<Vec<Part>> = vec![Vec::new()];
                for &i in &pick {
                    choices = choices.into_iter().flat_map(|c| forms[i].iter().map(move |f| [c.clone(), vec![f.clone()]].concat())).collect();
                }
                for choice in choices.into_iter().filter(|c| c.iter().map(|p| p.rows).sum::<u64>() == per) {
                    for order in orders(&choice) {
                        // (each part of its own columns at the first, after another part's, or at the end)
                        let mut placed: Vec<Vec<Part>> = vec![Vec::new()];
                        for p in &order {
                            let mut at: Vec<u64> = if p.block { [0, rc - p.cols].into_iter().chain(order.iter().map(|q| q.cols)).collect() } else { vec![0] };
                            at.sort_unstable();
                            at.dedup();
                            let at: Vec<u64> = at.into_iter().filter(|c| c + p.cols <= rc).collect();
                            placed = placed
                                .into_iter()
                                .flat_map(|done| at.iter().map(move |&c| [done.clone(), vec![Part { col: c, ..p.clone() }]].concat()))
                                .collect();
                        }
                        for parts in placed {
                            if let Some(f) = joined_as(src, rel, rn, &parts, h, rc, k) {
                                return Some((parts, h, f));
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

/// The config keys whose value is `n` (one, else two summed), for a row's text: the number where none is, and whether one key alone says it.
fn keys_for(cfg: &Value, n: u64) -> (Vec<String>, String) {
    let mut leaf = BTreeMap::new();
    leaves(cfg, "", &mut leaf);
    let counts: Vec<(&String, u64)> = leaf.iter().filter(|(k, _)| !k.contains('.')).filter_map(|(k, v)| v.as_u64().map(|x| (k, x))).collect();
    let mut one: Vec<String> = counts.iter().filter(|(_, x)| *x == n).map(|(k, _)| format!("{k:?}")).collect();
    // (of two keys summed, widths first: a head's rows are widths, not counts)
    let mut two: Vec<(usize, String)> = Vec::new();
    for (i, (a, x)) in counts.iter().enumerate() {
        for (b, y) in &counts[i + 1..] {
            if x + y == n && *x > 0 && *y > 0 {
                two.push((usize::from(!a.ends_with("_dim")) + usize::from(!b.ends_with("_dim")), format!("{a:?}, \"+\", {b:?}")));
            }
        }
    }
    two.sort_by_key(|t| t.0);
    let mut two: Vec<String> = two.into_iter().map(|t| t.1).collect();
    one.truncate(4);
    two.truncate(4);
    let said = if one.is_empty() { two.clone() } else { one.clone() };
    (said, format!("{n}"))
}

/// A part's change as a row writes it, its numbers as the config keys of their value where there are any (the first; the others said in the note).
fn part_text(cfg: &Value, p: &Part) -> (String, String) {
    let (rows, rn) = keys_for(cfg, p.rows);
    let first = |v: &[String], n: &str| v.first().cloned().unwrap_or(format!("{n:?}"));
    let mut note = format!("rows a head {rn}: {}", if rows.is_empty() { "no config key of that value".into() } else { rows.join(" or ") });
    let text = if p.block {
        let at = if p.col == 0 {
            String::new()
        } else {
            let (cols, cn) = keys_for(cfg, p.col);
            note += &format!("; first column {cn}: {}", if cols.is_empty() { "no config key of that value".into() } else { cols.join(" or ") });
            first(&cols, &cn)
        };
        format!("Op::Block {{ rows: &[{}], at: &[{at}] }}", first(&rows, &rn))
    } else {
        format!("Op::Join {{ rows: &[{}], turned: {} }}", first(&rows, &rn), p.turned)
    };
    (text, note + " (keys by value: check each by hand)")
}

/// The release's tensors the file stores in parts (a join), found where a stored tensor is not its release tensor's size or a tensor of the description is
/// given by none: at the pattern's first layer among the stored tensors there that aligned to nothing (and the one of the wrong size), then the same
/// arrangement at its middle and last layers, and said of every layer: the parts taken out of what is said to match nothing, their release tensor given.
#[allow(clippy::too_many_arguments)]
fn joins(
    src: &Source,
    rel: &Release,
    cfg: &Value,
    names: &BTreeSet<String>,
    pairs: &mut Vec<Pair>,
    left: &mut Vec<String>,
    given: &mut BTreeSet<String>,
    k: u64,
) -> Vec<Joined> {
    let layer_of = |n: &str| gguf_base::layered(n).map(|(_, l, _)| l);
    let stored_layer = |n: &str| n.strip_prefix("blk.").and_then(|r| r.split_once('.')).and_then(|(l, _)| l.parse::<u64>().ok());
    // (each release pattern's layers and its name there)
    let mut targets: BTreeMap<String, BTreeMap<u64, String>> = BTreeMap::new();
    let wrong_size: Vec<(String, String)> = pairs.iter().filter(|p| matches!(p.found, Found::Size(_))).map(|p| (p.stored.clone(), p.release.clone())).collect();
    for rn in wrong_size.iter().map(|(_, r)| r.clone()).chain(names.iter().filter(|n| !given.contains(*n) && !n.contains(".experts.")).cloned()) {
        if let Some(l) = layer_of(&rn).filter(|_| rel.shape(&rn).is_some_and(|s| s.len() == 2)) {
            targets.entry(rn.replacen(&format!("layers.{l}."), "layers.{L}.", 1)).or_default().insert(l, rn);
        }
    }
    let mut out = Vec::new();
    for (pat, at) in targets {
        let ls: Vec<u64> = at.keys().copied().collect();
        let cands = |l: u64| -> Vec<String> {
            let mut c: Vec<String> = wrong_size.iter().filter(|(s, r)| stored_layer(s) == Some(l) && *r == at[&l]).map(|(s, _)| s.clone()).collect();
            c.extend(left.iter().filter(|n| stored_layer(n) == Some(l)).cloned());
            c
        };
        let l0 = ls[0];
        let Some((parts, h, found)) = find_join(src, rel, cfg, &at[&l0], &cands(l0), k) else { continue };
        let at_layer = |l: u64| -> Vec<Part> {
            parts.iter().map(|p| Part { stored: p.stored.replacen(&format!("blk.{l0}."), &format!("blk.{l}."), 1), ..p.clone() }).collect()
        };
        let rc = rel.shape(&at[&l0]).map_or(0, |s| s[1]);
        let mut checks = vec![ls[ls.len() / 2], ls[ls.len() - 1]];
        checks.dedup();
        if !checks.iter().all(|&l| src.g.tensor(&at_layer(l)[0].stored).is_some() && joined_as(src, rel, &at[&l], &at_layer(l), h, rc, k).is_some()) {
            continue;
        }
        let mut layers = 0;
        for (&l, rn) in &at {
            let ps = at_layer(l);
            if !ps.iter().all(|p| src.g.tensor(&p.stored).is_some()) {
                continue;
            }
            layers += 1;
            given.insert(rn.clone());
            left.retain(|n| !ps.iter().any(|p| p.stored == *n));
            pairs.retain(|q| !(matches!(q.found, Found::Size(_)) && ps.iter().any(|p| p.stored == q.stored)));
        }
        let parts = parts.iter().map(|p| (pattern(&p.stored, "").0, part_text(cfg, p).0, part_text(cfg, p).1)).collect();
        out.push(Joined { release: pat, parts, found, layers });
    }
    out
}

/// The release's config with no quantization (a GGUF holds the decoded floats), its towers and draft model apart.
fn release_config(cfg: &Value) -> Value {
    let mut c = cfg.clone();
    if let Some(o) = c.as_object_mut() {
        for k in ["quantization_config", "vision_config", "audio_config", "mtp_config"] {
            o.remove(k);
        }
        if let Some(Value::Object(t)) = o.get_mut("text_config") {
            t.remove("quantization_config");
        }
    }
    c
}

/// The release's config's scalar values by path (`a.b.c`; a list as a whole), the inert keys and the class's own left.
fn leaves(v: &Value, at: &str, out: &mut BTreeMap<String, Value>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                if at.is_empty() && matches!(k.as_str(), "architectures" | "model_type" | "torch_dtype" | "dtype" | "transformers_version") {
                    continue;
                }
                if crate::runtime::describe::is_inert(k) || x.is_null() {
                    continue;
                }
                leaves(x, &if at.is_empty() { k.clone() } else { format!("{at}.{k}") }, out);
            }
        }
        x => {
            out.insert(at.to_string(), x.clone());
        }
    }
}

/// Whether two config values are the same number, text, truth or list (numbers as the f32 the file writes them in).
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap_or(f64::NAN), y.as_f64().unwrap_or(f64::NAN));
            x == y || (x as f32) == (y as f32)
        }
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_value(p, q)),
        _ => a == b,
    }
}

/// The reading of a release's config key `path` of value `want` from the file's own metadata (of `{arch}.`): a count, a number, a truth or a text the
/// file holds with that value; a list of layer kinds from a list of truths; else the value every release has (`Lit`).
fn key_from_metadata(g: &Gguf, arch: &str, path: &str, want: &Value) -> (String, &'static str) {
    let ours = |k: &str| k.strip_prefix(&format!("{arch}.")).map(str::to_string);
    let last = path.rsplit('.').next().unwrap_or(path);
    let mut hits: Vec<(String, String)> = Vec::new();
    for (k, v) in &g.meta {
        let Some(k) = ours(k) else { continue };
        let get = match (v, want) {
            (gguf::Value::U(n), Value::Number(w)) if w.as_u64() == Some(*n) => format!("Get::U({k:?})"),
            (gguf::Value::F(x), Value::Number(w)) if w.as_f64().is_some_and(|w| (w as f32) == (*x as f32)) => format!("Get::F({k:?})"),
            (gguf::Value::Bool(b), Value::Bool(w)) if b == w => format!("Get::Bo({k:?})"),
            (gguf::Value::Str(s), Value::String(w)) if s == w => format!("Get::S({k:?})"),
            (gguf::Value::Array(a), Value::Array(w)) if a.len() >= w.len() && !w.is_empty() => {
                // (a list of kinds a layer from the file's truths a layer: `Kinds`)
                let kinds: BTreeSet<&str> = w.iter().filter_map(Value::as_str).collect();
                let truths: Option<Vec<bool>> = a.iter().take(w.len()).map(|x| x.as_bool().or_else(|| x.as_u64().map(|n| n != 0))).collect();
                match (kinds.len(), truths) {
                    (2, Some(t)) => {
                        let yes = w.iter().zip(&t).find(|(_, b)| **b).and_then(|(x, _)| x.as_str());
                        let no = w.iter().zip(&t).find(|(_, b)| !**b).and_then(|(x, _)| x.as_str());
                        match (yes, no) {
                            (Some(y), Some(n)) if w.iter().zip(&t).all(|(x, b)| x.as_str() == Some(if *b { y } else { n })) => {
                                format!("Get::Kinds({k:?}, {y:?}, {n:?})")
                            }
                            _ => continue,
                        }
                    }
                    _ => {
                        let same = a.iter().zip(w).all(|(x, y)| match (x, y) {
                            (gguf::Value::U(n), Value::Number(m)) => m.as_u64() == Some(*n),
                            (gguf::Value::F(f), Value::Number(m)) => m.as_f64().is_some_and(|m| (m as f32) == (*f as f32)),
                            _ => false,
                        });
                        if !same || a.len() != w.len() {
                            continue;
                        }
                        format!("Get::Floats({k:?})")
                    }
                }
            }
            _ => continue,
        };
        hits.push((k, get));
    }
    // (of several keys of the value, the one whose name says the config key's best: the most words in common)
    // (words alike where one begins with the other's first four letters or more: `logit` and `logits`, `scale` and `scaling`)
    let words = |s: &str| s.split(['.', '_']).filter(|w| !w.is_empty()).map(str::to_string).collect::<Vec<_>>();
    let alike = |a: &str, b: &str| {
        let n = a.len().min(b.len()).min(4);
        a == b || (n >= 3 && a[..n] == b[..n])
    };
    // (the whole path's words: `rope_parameters.full_attention.original_max_position_embeddings` is the rope's; a sliding layer's key a `swa` one)
    let w: Vec<String> = words(path).into_iter().map(|x| if x == "sliding" { "swa".to_string() } else { x }).collect();
    let _ = last;
    hits.sort_by_key(|(k, _)| std::cmp::Reverse(words(k).iter().filter(|x| w.iter().any(|y| alike(x, y))).count()));
    match hits.first() {
        Some((_, get)) if hits.len() > 1 => (get.clone(), "the file's key, picked by its name among others of the same value: check it by hand"),
        Some((_, get)) => (get.clone(), "the file's key"),
        None => (format!("Get::Lit({:?})", want.to_string()), "not in the file: the value every release has"),
    }
}

/// Every pair of the file's tensors and the release's, compared; the config's keys; what aligned to nothing.
fn map(src: &Source, rel: &Release, rows: u64) -> Result<Report> {
    let g = &src.g;
    let arch = g.str("general.architecture").unwrap_or_default().to_string();
    let cfg = release_config(&rel.cfg);
    let d = crate::runtime::describe::describe(&cfg).map_err(|e| Error(format!("the release's description: {}", e.msg)))?;
    let names: BTreeSet<String> = d.names().into_iter().collect();
    let t = Target { index: gguf_base::Index::of(names.iter()), names, d };
    let layers = crate::gguf_arch::cfg_u(&cfg, "num_hidden_layers").unwrap_or(u64::MAX);
    let mut pairs = Vec::new();
    let mut given: BTreeSet<String> = BTreeSet::new();
    let mut unaligned = Vec::new();
    let mut unread_types: BTreeMap<String, usize> = BTreeMap::new();
    for st in &g.tensors {
        if let Some((name, ..)) =
            gguf::type_info(st.ty).filter(|_| !matches!(st.ty, gguf::F32 | gguf::F16 | gguf::BF16) && crate::gguf_quant::block(st.ty).is_none())
        {
            *unread_types.entry(name.to_string()).or_default() += 1;
        }
        let layer = gguf_base::layered(&format!("layers.{}", st.name.strip_prefix("blk.").unwrap_or(""))).map(|(_, l, _)| l);
        let rest = match layer {
            Some(l) => st.name.strip_prefix(&format!("blk.{l}.")).unwrap_or(&st.name).to_string(),
            None => st.name.clone(),
        };
        if layer.is_some_and(|l| l >= layers) {
            continue;
        }
        match t.index.align(layer, &rest) {
            Some((hf, ops)) => {
                given.insert(hf.replace("{E}", "0"));
                pairs.push(Pair { stored: st.name.clone(), release: hf, ops: ops.to_vec(), by: "name", found: Found::Nothing, compared: false });
            }
            None => unaligned.push(st.name.clone()),
        }
    }
    // by shape at the layer, as stored or turned: the one tensor of the description nothing gave
    let shape_of = |n: &str| t.d.shapes.get(n).map(|s| s.iter().map(|&x| x as u64).collect::<Vec<u64>>()).or_else(|| rel.shape(n).cloned());
    let mut left = Vec::new();
    // (the tables llama.cpp's converter makes, of no tensor of the release: a rotary's frequencies, its long and short factors)
    let (made, unaligned): (Vec<String>, Vec<String>) =
        unaligned.into_iter().partition(|n| matches!(n.as_str(), "rope_freqs.weight" | "rope_factors_long.weight" | "rope_factors_short.weight"));
    for name in unaligned {
        let st = g.tensor(&name).ok_or_else(|| Error(format!("{name}: not in the file")))?;
        let shape = st.shape();
        let layer = st.name.strip_prefix("blk.").and_then(|r| r.split_once('.')).and_then(|(n, _)| n.parse::<u64>().ok());
        let at_layer = |n: &&String| match (layer, gguf_base::layered(n)) {
            (Some(l), Some((p, m, _))) => m == l && p == t.index.main,
            (None, None) => true,
            _ => false,
        };
        // (of a layer's experts the first alone: the file stores them stacked, and each candidate is read; a layer of Mistral Large 4 has 384 of one shape)
        let later_expert = |n: &&String| n.split_once(".experts.").is_some_and(|(_, e)| !e.starts_with("0."));
        let open: Vec<&String> = t.names.iter().filter(at_layer).filter(|n| !given.contains(*n) && !later_expert(n)).collect();
        let turned: Vec<u64> = shape.iter().rev().copied().collect();
        // (shapes the same but for dimensions of 1: a convolution the converter stores [C, K] for the release's [C, 1, K], a [1, H] stored as [H])
        let squeezed = |s: &[u64]| s.iter().copied().filter(|&d| d != 1).collect::<Vec<u64>>();
        let fits = |s: &Vec<u64>| -> Vec<&String> { open.iter().copied().filter(|n| shape_of(n).is_some_and(|x| squeezed(&x) == squeezed(s))).collect() };
        // (a stack's experts each turned: [E, a, b] stored for the release's [E, b, a])
        let each_turned: Vec<u64> = match shape[..] {
            [e, x, y] => vec![e, y, x],
            _ => Vec::new(),
        };
        let mut cands: Vec<(String, Vec<Op>, &'static str, u8)> = Vec::new();
        for n in fits(&shape) {
            let conv = shape_of(n).is_some_and(|x| x.len() == 3 && x[1] == 1 && shape.len() == 2);
            cands.push((n.clone(), if conv { vec![Op::Conv] } else { vec![] }, "shape", 0));
        }
        if shape.len() == 2 {
            // (a square matrix stored turned has the shape it has as released: both are candidates, told apart by the values)
            for n in fits(&turned) {
                cands.push((n.clone(), vec![Op::Turn { flip: false }], "shape turned", 1));
            }
        }
        if !each_turned.is_empty() && each_turned != shape {
            for n in fits(&each_turned) {
                cands.push((n.clone(), vec![], "shape, each expert turned", 2));
            }
        }
        // (one candidate: it; several: the one whose values are the stored ones under its change, read as the corner of k by k of the first rows)
        let (f, ops, by) = match &cands[..] {
            [(n, ops, by, _)] => (Some(n.clone()), ops.clone(), *by),
            [] => (None, vec![], ""),
            many => {
                let quantized = crate::gguf_quant::block(st.ty).is_some();
                let scols = st.dims.first().copied().unwrap_or(1);
                let k = rows.max(2);
                let mine = src.rows(st, 0, k.min(st.elements() / scols)).ok();
                let hits: Vec<&(String, Vec<Op>, &'static str, u8)> = many
                    .iter()
                    .filter(|(n, _, _, how)| {
                        let Some(rs) = shape_of(n) else { return false };
                        let rcols = rs.last().copied().unwrap_or(1).max(1);
                        let (Some(a), Ok(b)) = (&mine, rel.rows(n, 0, k.min(rs.iter().product::<u64>() / rcols))) else { return false };
                        let (g, r): (Vec<f32>, Vec<f32>) = match how {
                            0 => (a.clone(), b.clone()),
                            // (turned: the stored rows' first columns are the release's first rows)
                            _ => {
                                let n = k.min(scols).min(rcols).min((a.len() as u64) / scols).min((b.len() as u64) / rcols);
                                let mut g = Vec::new();
                                let mut r = Vec::new();
                                for i in 0..n {
                                    for j in 0..n {
                                        g.push(a[(j * scols + i) as usize]);
                                        r.push(b[(i * rcols + j) as usize]);
                                    }
                                }
                                (g, r)
                            }
                        };
                        matches!(compare(&g, &r, quantized), Found::Same { .. } | Found::Near(..))
                    })
                    .collect();
                match hits[..] {
                    [(n, ops, by, _)] => (Some(n.clone()), ops.clone(), if *by == "shape" { "shape and values" } else { *by }),
                    _ => (None, vec![], ""),
                }
            }
        };
        match f {
            Some(n) => {
                given.insert(n.clone());
                pairs.push(Pair { stored: name, release: n, ops, by, found: Found::Nothing, compared: false });
            }
            None => left.push(name),
        }
    }
    // the values: of each pattern (a stored name at every layer), its first, middle and last layer's pair compared, as they are or as one of the changes
    // a row undoes (eight at a time), and what they found said of the others (each layer's pair is still aligned by name or shape)
    let mut by_pattern: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (i, p) in pairs.iter().enumerate() {
        by_pattern.entry(pattern(&p.stored, &p.release)).or_default().push(i);
    }
    let mut chosen: Vec<usize> = Vec::new();
    for v in by_pattern.values() {
        let mut pick = vec![v[0], v[v.len() / 2], v[v.len() - 1]];
        pick.dedup();
        chosen.extend(pick);
    }
    chosen.sort_unstable();
    chosen.dedup();
    let mut judged: Vec<Pair> = chosen
        .iter()
        .map(|&i| Pair {
            stored: pairs[i].stored.clone(),
            release: pairs[i].release.clone(),
            ops: pairs[i].ops.clone(),
            by: pairs[i].by,
            found: Found::Nothing,
            compared: true,
        })
        .collect();
    let chunk = judged.len().div_ceil(8).max(1);
    std::thread::scope(|sc| {
        for part in judged.chunks_mut(chunk) {
            let cfg = &cfg;
            sc.spawn(move || part.iter_mut().for_each(|p| judge(src, rel, cfg, rows, p)));
        }
    });
    for (j, &i) in chosen.iter().enumerate() {
        pairs[i] = Pair {
            compared: true,
            ..std::mem::replace(
                &mut judged[j],
                Pair { stored: String::new(), release: String::new(), ops: Vec::new(), by: "", found: Found::Nothing, compared: false },
            )
        };
    }
    for v in by_pattern.values() {
        // (the pattern's first compared pair's finding, for the layers not compared)
        let Some(&first) = v.iter().find(|&&i| pairs[i].compared) else { continue };
        let (ops, found) = (pairs[first].ops.clone(), pairs[first].found.clone());
        let rest: Vec<usize> = v.iter().copied().filter(|&i| !pairs[i].compared).collect();
        for i in rest {
            pairs[i].ops = ops.clone();
            pairs[i].found = found.clone();
        }
    }
    // the release's tensors the file stores in parts (a join), found among the stored tensors of the wrong size and those that aligned to nothing
    let joined = joins(src, rel, &cfg, &t.names, &mut pairs, &mut left, &mut given, rows);
    // (an expert's tensor is given where the stack's first expert's is)
    let first_expert = |n: &str| match n.split_once(".experts.") {
        Some((a, b)) => match b.split_once('.') {
            Some((e, rest)) if e.bytes().all(|c| c.is_ascii_digit()) => format!("{a}.experts.0.{rest}"),
            _ => n.to_string(),
        },
        None => n.to_string(),
    };
    let missing: Vec<String> = t.names.iter().filter(|n| !given.contains(&first_expert(n))).cloned().collect();
    // the config: the release's description against the one the shared keys make of the file; the release's keys that make up the difference, each looked for
    // in the file's metadata, the fewest that do (each tried away in turn)
    let keys = config_exceptions(g, &arch, &cfg)?;
    Ok(Report { pairs, joined, made, unaligned: left, missing, keys, unread_types })
}

/// A description as text: what two configs are compared by (the tests' `text` of `gguf_arch`).
fn described(cfg: &Value) -> Option<String> {
    let d = crate::runtime::describe::describe(cfg).ok()?;
    Some(format!("{:?} {} {:?}", d.desc, d.mtp_layers, (&d.embed, &d.final_norm, &d.head, &d.blocks, &d.extra, &d.scales, &d.shapes)))
}

/// Sets the value at `path` (keys joined by dots) of `cfg`, the objects on the way made.
fn set(cfg: &mut Value, path: &str, v: Value) {
    let mut at = cfg;
    let parts: Vec<&str> = path.split('.').collect();
    for (i, k) in parts.iter().enumerate() {
        if !at.is_object() {
            *at = Value::Object(Map::new());
        }
        let m = at.as_object_mut().expect("an object");
        if i + 1 == parts.len() {
            m.insert(k.to_string(), v);
            return;
        }
        at = m.entry(k.to_string()).or_insert_with(|| Value::Object(Map::new()));
    }
}

/// The shared reading with the rope scaling of DeepSeek's converter (`Get::ScalingMla`).
const GENERIC_MLA: gguf_arch::Row = gguf_arch::Row { keys: &[&[("rope_scaling", gguf_arch::Get::ScalingMla)]], ..gguf_arch::GENERIC };

/// The config keys a row must give for the file's config to describe as the release's: the release's class and model type where the shared keys' do
/// not do (`model_type` the architecture's name), then each release key whose value the shared keys do not give, the fewest of them that make the two
/// descriptions the same (each taken away in turn and kept where the descriptions then differ). Each with its reading from the file's metadata.
fn config_exceptions(g: &Gguf, arch: &str, release: &Value) -> Result<Vec<(String, String, &'static str)>> {
    let want = described(release).ok_or_else(|| Error("the release's config does not describe".into()))?;
    // (a file whose rope scaling the shared reading refuses (DeepSeek's converter's mscale_all_dim, which another converter writes otherwise): read
    // as DeepSeek's, so that the shared keys still give what they give)
    let base =
        gguf_arch::config(g, &gguf_arch::GENERIC, &|_| None).or_else(|_| gguf_arch::config(g, &GENERIC_MLA, &|_| None)).unwrap_or(Value::Object(Map::new()));
    let (mut wanted, mut have) = (BTreeMap::new(), BTreeMap::new());
    leaves(release, "", &mut wanted);
    leaves(&base, "", &mut have);
    // (the release's class and model type with its keys: each kept where the description needs it)
    for k in ["architectures", "model_type"] {
        if let Some(v) = release.get(k).filter(|v| base.get(k) != Some(*v)) {
            wanted.insert(k.to_string(), v.clone());
        }
    }
    let mut fixes: Vec<(String, Value, String, &'static str)> = Vec::new();
    for (path, v) in &wanted {
        let flat = path.strip_prefix("text_config.").unwrap_or(path);
        if have.get(path).or_else(|| have.get(flat)).is_some_and(|h| same_value(h, v)) {
            continue;
        }
        let (get, why) = if matches!(path.as_str(), "architectures" | "model_type") {
            (format!("{v}"), "the row's own: the release's")
        } else {
            key_from_metadata(g, arch, path, v)
        };
        fixes.push((path.clone(), v.clone(), get, why));
    }
    // (the base's keys whose metadata key a row key reads: the row's reading takes their place, as `gguf_base::keys_with` has it; a key of these the
    // release has and no row key sets is one the row must name itself, as the base reads it)
    let displaced = |fs: &[(String, Value, String, &'static str)]| -> Vec<(&'static str, gguf_arch::Get)> {
        gguf_base::KEYS
            .iter()
            .filter(|(_, get)| {
                let primary = gguf_base::reads(get).into_iter().next().unwrap_or_default();
                fs.iter().any(|f| f.2.contains(&format!("\"{primary}\"")) || (primary == "#scaling" && f.2.contains("\"rope.scaling.")))
            })
            .copied()
            .collect()
    };
    let named = |fs: &[(String, Value, String, &'static str)], path: &str| !fs.iter().any(|f| f.0 == path) && wanted.contains_key(path);
    // the config a row of these keys makes: the base's, less the keys they displace (put back at the release's value where the row must name them), with
    // the row's keys set
    let with = |fs: &[(String, Value, String, &'static str)]| {
        let mut c = base.clone();
        for (path, _) in displaced(fs) {
            for p in [path.to_string(), format!("text_config.{path}")] {
                take_path(&mut c, &p);
            }
            if named(fs, path) {
                set(&mut c, path, wanted[path].clone());
            }
        }
        for (p, v, _, _) in fs {
            set(&mut c, p, v.clone());
        }
        described(&c)
    };
    let mut out = Vec::new();
    if with(&[]).as_deref() == Some(want.as_str()) {
        return Ok(out);
    }
    if with(&fixes).as_deref() != Some(want.as_str()) {
        // (the release's keys do not make it: every one said, for a row to be written by hand)
        for (p, _, get, _) in &fixes {
            out.push((p.clone(), get.clone(), "the release's key; the description is still not the release's with all of them"));
        }
        return Ok(out);
    }
    let mut i = 0;
    while i < fixes.len() {
        let mut less = fixes.clone();
        less.remove(i);
        if with(&less).as_deref() == Some(want.as_str()) {
            fixes = less;
        } else {
            i += 1;
        }
    }
    for (path, get) in displaced(&fixes).into_iter().filter(|(p, _)| named(&fixes, p)) {
        out.push((path.to_string(), format!("Get::{get:?}"), "the base's reading, which the row must name: a key of the row reads its metadata key"));
    }
    out.extend(fixes.into_iter().map(|(p, _, get, why)| (p, get, why)));
    Ok(out)
}

/// Takes the key at `path` (keys joined by dots) out of `cfg`, the others kept in their order.
fn take_path(cfg: &mut Value, path: &str) {
    let (parent, last) = match path.rsplit_once('.') {
        Some((p, l)) => (p.split('.').try_fold(&mut *cfg, |v, k| v.get_mut(k)), l),
        None => (Some(cfg), path),
    };
    if let Some(Value::Object(m)) = parent {
        *m = std::mem::take(m).into_iter().filter(|(k, _)| k != last).collect();
    }
}

/// One pair judged: its stored rows against the release's, as they are or under each change a row undoes (`p.ops` and `p.found` set).
fn judge(src: &Source, rel: &Release, cfg: &Value, rows: u64, p: &mut Pair) {
    let g = &src.g;
    let heads = |k: &str| crate::gguf_arch::cfg_u(cfg, k).ok();
    {
        let st = g.tensor(&p.stored).expect("a stored tensor");
        let quantized = crate::gguf_quant::block(st.ty).is_some();
        let rname = if p.release.contains("{E}") { p.release.replace("{E}", "0") } else { p.release.clone() };
        let Some(rshape) = rel.shape(&rname).cloned() else {
            p.found = Found::Unread(format!("{rname}: not in the release's files"));
            return;
        };
        let rcols = rshape.last().copied().unwrap_or(1).max(1);
        let rrows = rshape.iter().product::<u64>() / rcols;
        // (a stack's expert against the release's one expert; else the whole)
        let stored_n = if p.release.contains("{E}") { st.elements() / st.dims.last().copied().unwrap_or(1).max(1) } else { st.elements() };
        if stored_n != rshape.iter().product::<u64>() {
            p.found = Found::Size(format!("{:?} stored, {rshape:?} in the release", st.shape()));
            return;
        }
        let k = rows.min(rrows).max(1);
        let scols = st.dims.first().copied().unwrap_or(1);
        let vector = rshape.len() == 1 || rshape.iter().product::<u64>() == rcols;
        // (one read of each: as many rows as the widest check asks, a head of the queries' or keys' for the rotary's)
        let dims: Vec<u64> = ["num_attention_heads", "num_key_value_heads"]
            .iter()
            .filter_map(|key| heads(key).filter(|h| *h > 0 && rrows % h == 0 && (rrows / h) % 2 == 0 && rrows / h <= 1024).map(|h| rrows / h))
            .collect();
        let need = if vector || scols != rcols { k } else { dims.iter().copied().chain([k]).max().unwrap_or(k).min(rrows) };
        let r_all = match rel.rows(&rname, 0, need) {
            Ok(r) => r,
            Err(why) => {
                p.found = Found::Unread(format!("the release's {rname} is stored as {why}"));
                return;
            }
        };
        let g_all = match src.rows(st, 0, need.min(st.elements() / scols)) {
            Ok(v) => v,
            Err(ty) => {
                p.found = Found::Unread(format!("{ty} blocks, which the engine does not decode"));
                return;
            }
        };
        let r = &r_all[..(k * rcols) as usize];
        let gv = &g_all[..(k.min(st.elements() / scols) * scols).min(g_all.len() as u64) as usize];
        let g0 = |n: u64| -> std::result::Result<Vec<f32>, String> { Ok(g_all[..((n * scols) as usize).min(g_all.len())].to_vec()) };
        let mut tried: Vec<(Vec<Op>, Found)> = Vec::new();
        // (as stored)
        if scols == rcols {
            tried.push((p.ops.clone(), compare(gv, r, quantized)));
        }
        // (a norm stored as 1 + w, a decay as exp or -exp: vectors)
        if vector && scols == rcols && !quantized {
            let less: Vec<f32> = gv.iter().map(|x| x - 1.0).collect();
            tried.push((vec![Op::LessOne], compare(&less, r, false)));
            let ln: Vec<f32> = gv.iter().map(|x| (*x as f64).ln() as f32).collect();
            let (e, _) = near(&ln, r);
            tried.push((vec![Op::Log], if e < 1e-6 { Found::Same { rounded: false } } else { Found::Nothing }));
            let inv: Vec<f32> = ln.iter().map(|x| -x).collect();
            let (e, _) = near(&inv, r);
            tried.push((vec![Op::LogInv], if e < 1e-6 { Found::Same { rounded: false } } else { Found::Nothing }));
            let lnn: Vec<f32> = gv.iter().map(|x| (-(*x as f64)).ln() as f32).collect();
            let (e, _) = near(&lnn, r);
            tried.push((vec![Op::LogNeg], if e < 1e-6 { Found::Same { rounded: false } } else { Found::Nothing }));
        }
        // (rows turned for the rotary, a head of them: the queries' or the keys' heads)
        if scols == rcols && !vector {
            for key in ["num_attention_heads", "num_key_value_heads"] {
                let Some(h) = heads(key).filter(|h| *h > 0 && rrows % h == 0 && (rrows / h) % 2 == 0 && rrows / h <= 1024) else { continue };
                let dim = rrows / h;
                if (dim * rcols) as usize > g_all.len().min(r_all.len()) {
                    continue;
                }
                let (gh, rh) = (&g_all[..(dim * rcols) as usize], &r_all[..(dim * rcols) as usize]);
                let mut back = vec![0f32; rh.len()];
                for i in 0..dim as usize {
                    let (tt, j) = (i / (dim as usize / 2), i % (dim as usize / 2));
                    let from = 2 * j + tt;
                    back[i * rcols as usize..(i + 1) * rcols as usize].copy_from_slice(&gh[from * rcols as usize..(from + 1) * rcols as usize]);
                }
                let key: &'static str = if key == "num_attention_heads" { "num_attention_heads" } else { "num_key_value_heads" };
                tried.push((vec![Op::Rope(key)], compare(&back, rh, quantized)));
            }
        }
        // (a matrix stored turned, its rows reversed or not: the corner of k by k)
        if st.dims.len() == 2 && scols == rrows && st.dims[1] == rcols && !vector {
            if let Ok(gt) = g0(k.min(st.dims[1])) {
                for flip in [false, true] {
                    let mut gc = Vec::new();
                    let mut rc = Vec::new();
                    for i in 0..k.min(rrows) {
                        for j in 0..k.min(st.dims[1]) {
                            let col = if flip { scols - 1 - i } else { i };
                            gc.push(gt[(j * scols + col) as usize]);
                            rc.push(r[(i * rcols + j) as usize]);
                        }
                    }
                    tried.push((vec![Op::Turn { flip }], compare(&gc, &rc, quantized)));
                }
            }
        }
        // (each expert of a stack turned: the corner of k by k of the first expert)
        if st.dims.len() == 3 && rshape.len() == 3 && st.dims[0] == rshape[1] && st.dims[1] == rshape[2] {
            let (sc, n) = (scols, k.min(scols).min(rcols));
            if let (Ok(a), Ok(b)) = (src.rows(st, 0, n), rel.rows(&rname, 0, n)) {
                let (mut gc, mut rc) = (Vec::new(), Vec::new());
                for i in 0..n {
                    for j in 0..n {
                        gc.push(a[(j * sc + i) as usize]);
                        rc.push(b[(i * rcols + j) as usize]);
                    }
                }
                tried.push((vec![Op::Turn { flip: false }], compare(&gc, &rc, quantized)));
            }
        }
        // (an expert's gate and up rows in two halves, where the release interleaves them)
        if p.release.contains("gate_up") || p.stored.contains("gate_up") {
            let half = rrows / 2;
            if let (Ok(a), Ok(b)) = (src.rows(st, 0, k.div_ceil(2)), src.rows(st, half, k.div_ceil(2))) {
                let mut inter = Vec::new();
                for i in 0..k as usize {
                    let src_rows = if i % 2 == 0 { &a } else { &b };
                    inter.extend_from_slice(&src_rows[(i / 2) * rcols as usize..(i / 2 + 1) * rcols as usize]);
                }
                tried.push((vec![Op::Interleave("moe_intermediate_size")], compare(&inter, r, quantized)));
            }
        }
        let best = tried.iter().find(|(_, f)| matches!(f, Found::Same { .. })).or_else(|| tried.iter().find(|(_, f)| matches!(f, Found::Near(..))));
        match best {
            Some((ops, f)) => {
                let mut ops = ops.clone();
                if p.ops.iter().any(|o| matches!(o, Op::Experts)) && !ops.iter().any(|o| matches!(o, Op::Experts)) {
                    ops.insert(0, Op::Experts);
                }
                p.ops = ops;
                p.found = f.clone();
            }
            None => p.found = Found::Nothing,
        }
    }
}

/// The release's model type and class, and the GGUF's architecture: what a row names besides its exceptions.
fn identity(cfg: &Value) -> (String, String) {
    let mt = cfg.get("model_type").and_then(Value::as_str).unwrap_or_default().to_string();
    let class = cfg.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str).unwrap_or_default().to_string();
    (mt, class)
}

fn op_text(op: &Op) -> String {
    match op {
        Op::Rope(k) => format!("Op::Rope({k:?})"),
        Op::Interleave(k) => format!("Op::Interleave({k:?})"),
        Op::Turn { flip } => format!("Op::Turn {{ flip: {flip} }}"),
        Op::Join { rows, turned } => format!("Op::Join {{ rows: &{rows:?}, turned: {turned} }}"),
        Op::Block { rows, at } => format!("Op::Block {{ rows: &{rows:?}, at: &{at:?} }}"),
        o => format!("Op::{o:?}"),
    }
}

/// The report: the row's exceptions as the table's data, then the verdict.
fn render(src: &Source, rel_name: &str, rel: &Release, r: &Report) -> String {
    let arch = src.g.str("general.architecture").unwrap_or_default();
    let (mt, class) = identity(&rel.cfg);
    let mut o = String::new();
    o += &format!(
        "{}: GGUF architecture {arch}, {} tensors; release {rel_name} at {}\n",
        src.name,
        src.g.tensors.len(),
        rel.files.remote.commit.get(..8).unwrap_or("")
    );
    // the tensors
    let same = r.pairs.iter().filter(|p| matches!(p.found, Found::Same { .. })).count();
    let near = r.pairs.iter().filter(|p| matches!(p.found, Found::Near(..))).count();
    let unread = r.pairs.iter().filter(|p| matches!(p.found, Found::Unread(_))).count();
    let nothing: Vec<&Pair> = r.pairs.iter().filter(|p| matches!(p.found, Found::Nothing | Found::Size(_))).collect();
    o += &format!(
        "tensors: {} aligned ({} by the shared names), {same} the release's bit for bit, {near} near (a quantized type's rounding, or another copy of the weights), {unread} not compared, {} matching nothing; {} aligned to nothing; {} of the release joined from parts\n",
        r.pairs.len(),
        r.pairs.iter().filter(|p| p.by == "name").count(),
        nothing.len(),
        r.unaligned.len(),
        r.joined.iter().map(|j| j.layers).sum::<usize>()
    );
    let exceptions: Vec<&Pair> = r.pairs.iter().filter(|p| p.by != "name" || p.ops.iter().any(|x| !matches!(x, Op::Experts))).collect();
    o += "\nThe row's exceptions (gguf_arch::ROWS):\n";
    o += &format!("    Row {{\n        archs: &[{arch:?}],\n        when: None,\n        family: \"...\",\n        architecture: {class:?},\n        model_type: {mt:?},\n");
    o += "        keys: &[&[\n";
    for (path, get, why) in r.keys.iter().filter(|(p, _, _)| !matches!(p.as_str(), "architectures" | "model_type")) {
        o += &format!("            ({path:?}, {get}), // {why}\n");
    }
    o += "        ]],\n        splits: &[],\n        tensors: &[&[\n";
    // (one line a pattern: the layers it holds at, and how the values compared there)
    let mut lines: Vec<((String, String, String), Vec<String>)> = Vec::new();
    for p in &exceptions {
        let pat = pattern(&p.stored, &p.release);
        let ops: Vec<String> = p.ops.iter().map(op_text).collect();
        let key = (pat.0, pat.1, ops.join(", "));
        let said = format!("{} ({})", describe_found(&p.found), p.by);
        match lines.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => v.push(said),
            None => lines.push((key, vec![said])),
        }
    }
    for ((a, b, ops), said) in &lines {
        let mut kinds: Vec<&String> = said.iter().collect();
        kinds.sort();
        kinds.dedup();
        let n = said.len();
        let at = if n > 1 { format!("{n} tensors, three layers' compared: ") } else { String::new() };
        o += &format!("            ({a:?}, {b:?}, &[{ops}]), // {at}{}\n", kinds.iter().map(|k| k.as_str()).collect::<Vec<_>>().join("; "));
    }
    for j in &r.joined {
        for (stored, op, note) in &j.parts {
            o += &format!(
                "            ({stored:?}, {:?}, &[{op}]), // {} tensors, a part of a join, three layers' compared: {}; {note}\n",
                j.release,
                j.layers,
                describe_found(&j.found)
            );
        }
    }
    for m in &r.made {
        o += &format!("            ({m:?}, \"\", &[]), // made by the converter (a rotary's table): no tensor of the release\n");
    }
    o += "        ]],\n        refuse: &[],\n        ints: &[],\n    },\n";
    // what the tool could not say
    if !nothing.is_empty() {
        o += &format!("\nStored tensors that match their release tensor under no change the tool can write ({}):\n", nothing.len());
        for p in nothing.iter().take(40) {
            o += &format!("    {} -> {}: {}\n", p.stored, p.release, describe_found(&p.found));
        }
    }
    if !r.unaligned.is_empty() {
        o += &format!(
            "\nStored tensors no name or shape aligns ({}): {}\n",
            r.unaligned.len(),
            r.unaligned.iter().take(40).cloned().collect::<Vec<_>>().join(", ")
        );
    }
    if !r.missing.is_empty() {
        o +=
            &format!("\nThe description's tensors nothing gave ({}): {}\n", r.missing.len(), r.missing.iter().take(40).cloned().collect::<Vec<_>>().join(", "));
    }
    if !r.unread_types.is_empty() {
        let t: Vec<String> = r.unread_types.iter().map(|(k, n)| format!("{k} ({n} tensors)")).collect();
        o += &format!(
            "\nBlock types the engine does not decode (not a failure to map; their tensors' mapping is by name and shape, their values not compared): {}\n",
            t.join(", ")
        );
    }
    let lit = r.keys.iter().filter(|k| k.1.starts_with("Get::Lit")).count();
    let config_off = r.keys.iter().any(|k| k.2.starts_with("the release's key; the description is still not"));
    let verdict = if !nothing.is_empty() || !r.unaligned.is_empty() || !r.missing.is_empty() {
        "these tensors match nothing the tool knows: a row needs what it cannot find (an Op not listed, a tensor joined, split or spread) by hand"
    } else if config_off {
        "the tensors align, but no choice of the release's keys makes the file's config describe as the release's: the file says other values than the release (its run follows the file), or a key the shared keys write is not the release's (the tool does not try keys away: the row's keys are written by hand)"
    } else if lines.is_empty() && r.joined.is_empty() && r.made.is_empty() && r.keys.is_empty() {
        "reads with no row"
    } else {
        "reads with these exceptions"
    };
    let parts: usize = r.joined.iter().map(|j| j.parts.len()).sum();
    o += &format!("\nVerdict: {verdict} ({} keys, {lit} of them values the file does not hold; {} tensor exceptions).\n", r.keys.len(), lines.len() + parts);
    o
}

fn describe_found(f: &Found) -> String {
    match f {
        Found::Same { rounded: false } => "equal".into(),
        Found::Same { rounded: true } => "equal, the release's rounded to bf16".into(),
        Found::Near(e, c) => {
            format!("near, not the same bits (a quantized type's rounding, or a file made from another copy): relative error {e:.3}, correlation {c:.4}")
        }
        Found::Unread(w) => format!("not compared: {w}"),
        Found::Size(w) => format!("not its size: {w} (a part or a join)"),
        Found::Nothing => "matches nothing".into(),
    }
}

/// A pair as the row's pattern: `blk.{L}.` and `layers.{L}.` for a layer's, `{E}` kept.
fn pattern(stored: &str, release: &str) -> (String, String) {
    match stored.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((n, rest)) if n.bytes().all(|c| c.is_ascii_digit()) => (format!("blk.{{L}}.{rest}"), release.replacen(&format!("layers.{n}."), "layers.{L}.", 1)),
        _ => (stored.to_string(), release.to_string()),
    }
}

/// `glyd-engine ggufmap GGUF RELEASE [--revision R] [--rows N]`.
pub fn run(a: &Args) -> Result<()> {
    let spec = a.need(1, "GGUF (a file, or ORG/REPO[@REVISION]/PATH.gguf on the Hub)")?;
    let release = a.need(2, "RELEASE (the Hub repo the GGUF was converted from)")?;
    let rev = a.flag("revision").filter(|r| !r.is_empty()).unwrap_or("main");
    let rows = a.num("rows", 4u64)?.max(1);
    let hub = Hub::from_env();
    let src = Source::open(&hub, spec)?;
    if let Some(dir) = a.flag("record").filter(|d| !d.is_empty()) {
        // (the file's name without its part's numbers: a split file is recorded as one)
        let base = src.name.rsplit('/').next().unwrap_or(&src.name).to_string();
        let name = gguf::split_of(&base).map_or(base.trim_end_matches(".gguf").to_string(), |(prefix, _, _)| prefix.to_string());
        let file = Path::new(dir).join(format!("{name}.json"));
        let data = |t: &Tensor| -> Option<Vec<f32>> { src.rows(t, 0, t.elements() / t.dims.first().copied().unwrap_or(1)).ok() };
        let mut v = src.g.record(&format!("{name}.gguf"), &data);
        // (a split file's tensors are at offsets in their own parts: the record's data is as long as the longest part's, so that each is in it)
        if let Bytes::Hub { parts, .. } = &src.bytes {
            if let Some(longest) = parts.iter().map(|(e, at)| e.size.saturating_sub(*at)).max() {
                v["bytes"] = serde_json::json!(src.g.data_offset + longest);
            }
        }
        std::fs::create_dir_all(dir).map_err(|e| Error(format!("{dir}: {e}")))?;
        std::fs::write(&file, serde_json::to_string(&v).map_err(|e| Error(e.to_string()))?).map_err(|e| Error(format!("{}: {e}", file.display())))?;
        println!("Recorded {}", file.display());
    }
    let rel = Release::open(&hub, release, rev)?;
    let r = map(&src, &rel, rows)?;
    print!("{}", render(&src, release, &rel, &r));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stored_change_is_found_by_its_values() {
        let r: Vec<f32> = (0..8).map(|i| i as f32 * 0.25 - 1.0).collect();
        let plus: Vec<f32> = r.iter().map(|x| x + 1.0).collect();
        assert_eq!(compare(&r, &r, false), Found::Same { rounded: false });
        assert_eq!(compare(&plus, &r, false), Found::Nothing);
        let less: Vec<f32> = plus.iter().map(|x| x - 1.0).collect();
        assert_eq!(compare(&less, &r, false), Found::Same { rounded: false });
        // (the release's f32 rounded to bf16 by the converter)
        let wide = vec![1.0f32 + 1e-4, -3.3];
        let stored: Vec<f32> = wide.iter().map(|x| f32::from_bits((gguf_bf16(*x) as u32) << 16)).collect();
        assert_eq!(compare(&stored, &wide, false), Found::Same { rounded: true });
        let noisy: Vec<f32> = r.iter().enumerate().map(|(i, x)| x + if i % 2 == 0 { 0.01 } else { -0.01 }).collect();
        assert!(matches!(compare(&noisy, &r, true), Found::Near(..)));
        assert_eq!(
            pattern("blk.12.attn_q.weight", "model.layers.12.self_attn.q_proj.weight"),
            ("blk.{L}.attn_q.weight".into(), "model.layers.{L}.self_attn.q_proj.weight".into())
        );
    }

    /// The search's picks and orders, and a part's change written as a row writes it, its numbers the config keys of their value.
    #[test]
    fn parts_are_tried_in_every_pick_and_order_and_written_as_a_row() {
        assert_eq!(picks(4, 2), vec![vec![0, 1], vec![0, 2], vec![0, 3], vec![1, 2], vec![1, 3], vec![2, 3]]);
        assert_eq!(picks(3, 3), vec![vec![0, 1, 2]]);
        assert_eq!(orders(&[1, 2, 3]).len(), 6);
        let cfg = serde_json::json!({"q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128, "num_attention_heads": 64});
        let part = |rows, col, block, turned| Part { stored: "blk.0.x.weight".into(), rows, turned, col, cols: 1536, block };
        let (text, note) = part_text(&cfg, &part(192, 0, true, false));
        assert_eq!(text, "Op::Block { rows: &[\"qk_nope_head_dim\", \"+\", \"qk_rope_head_dim\"], at: &[] }");
        assert!(note.contains("check each by hand"), "{note}");
        // (two keys of the value: the first written, both said)
        let (text, note) = part_text(&cfg, &part(128, 1536, true, false));
        assert_eq!(text, "Op::Block { rows: &[\"qk_nope_head_dim\"], at: &[\"q_lora_rank\"] }");
        assert!(note.contains("\"qk_nope_head_dim\" or \"v_head_dim\""), "{note}");
        assert_eq!(part_text(&cfg, &part(128, 0, false, true)).0, "Op::Join { rows: &[\"qk_nope_head_dim\"], turned: true }");
        // (no key of the value: the number)
        assert_eq!(part_text(&cfg, &part(7, 0, false, false)).0, "Op::Join { rows: &[\"7\"], turned: false }");
    }

    /// Release tensors read from a GGUF as the engine reads it (its family's row, `gguf::read`: the joins of parts with their zeros) against the release's
    /// own, every value, the release's by range reads (`GLYD_TEST_GGUF` a GGUF file, which may be its header with the named tensors' parts written in place
    /// in a file of its length; `GLYD_TEST_RELEASE` the Hub repo it was made from; `GLYD_TEST_NAMES` the release's names, comma-separated). Said of each:
    /// the values the release holds as zeros and the reading's of them (each must be zero exactly), the others' relative RMS error and correlation, and how
    /// many of them the reading gives as zeros.
    #[test]
    #[ignore = "needs GLYD_TEST_GGUF, GLYD_TEST_RELEASE and GLYD_TEST_NAMES"]
    fn tensors_read_from_a_gguf_against_the_release() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
        let (file, repo, names) = (var("GLYD_TEST_GGUF"), var("GLYD_TEST_RELEASE"), var("GLYD_TEST_NAMES"));
        let f = gguf::File::open(Path::new(&file)).unwrap();
        let (_, _, outs) = gguf::read(&f.gguf, &|t| f.data(t).ok().and_then(|b| gguf::floats(t.ty, b))).unwrap_or_else(|e| panic!("{}", e.what));
        let rel = Release::open(&Hub::from_env(), &repo, "main").unwrap();
        for name in names.split(',') {
            let o = outs.iter().find(|o| o.name == name).unwrap_or_else(|| panic!("{name}: not a tensor the file is read as"));
            assert_eq!(rel.shape(name), Some(&o.shape), "{name}");
            let mut all: Vec<f32> = Vec::with_capacity((o.rows * o.cols) as usize);
            gguf::rows_of(&f, o, &mut |vals, raw| {
                match raw {
                    Some(b) => all.extend(b.chunks_exact(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16))),
                    None => all.extend_from_slice(vals),
                }
                Ok(())
            })
            .unwrap();
            // (outside a part's own columns of its rows: the zeros the reading puts there, which the release must hold as zeros)
            let (mut outside, mut release_zero, mut read_zero, mut zero_inside) = (0u64, 0u64, 0u64, 0u64);
            let (mut g, mut r): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
            // (128 rows at a time: a block of the release's FP8 scales)
            for (k, mine) in all.chunks((128 * o.cols) as usize).enumerate() {
                let theirs = rel.rows(name, k as u64 * 128, mine.len() as u64 / o.cols).unwrap();
                assert_eq!(theirs.len(), mine.len(), "{name}");
                for (x, (a, b)) in mine.iter().zip(&theirs).enumerate() {
                    let (i, j) = (k as u64 * 128 + x as u64 / o.cols, x as u64 % o.cols);
                    let own = o.joined(i).map(|(p, _, _)| &o.join[p]).is_none_or(|p| j >= p.col && j < p.col + p.cols);
                    if own {
                        zero_inside += u64::from(*b == 0.0);
                        g.push(*a);
                        r.push(*b);
                    } else {
                        outside += 1;
                        release_zero += u64::from(*b == 0.0);
                        read_zero += u64::from(*a == 0.0);
                    }
                }
            }
            let (e, c) = near(&g, &r);
            eprintln!(
                "{name} {:?}: {} values; outside the parts' own columns {outside}, of them zeros in the release {release_zero} and in the reading \
                 {read_zero}; in them {}, relative RMS error {e:.4}, correlation {c:.5} ({zero_inside} of them zeros in the release)",
                o.shape,
                o.rows * o.cols,
                g.len()
            );
            assert!(release_zero == outside && read_zero == outside, "{name}: the release's zero blocks are not the reading's");
        }
    }

    #[test]
    fn a_key_is_looked_for_among_the_files_own() {
        let g = Gguf {
            version: 3,
            meta: vec![
                ("general.architecture".into(), gguf::Value::Str("x".into())),
                ("x.rope.freq_base_swa".into(), gguf::Value::F(10000.0)),
                ("x.attention.sliding_window_pattern".into(), gguf::Value::Array(vec![gguf::Value::Bool(true), gguf::Value::Bool(false)])),
            ],
            tensors: vec![],
            alignment: 32,
            data_offset: 0,
            file_len: 0,
        };
        assert_eq!(key_from_metadata(&g, "x", "rope_parameters.sliding_attention.rope_theta", &serde_json::json!(10000.0)).0, "Get::F(\"rope.freq_base_swa\")");
        assert_eq!(
            key_from_metadata(&g, "x", "layer_types", &serde_json::json!(["sliding_attention", "full_attention"])).0,
            "Get::Kinds(\"attention.sliding_window_pattern\", \"sliding_attention\", \"full_attention\")"
        );
        assert_eq!(key_from_metadata(&g, "x", "hidden_act", &serde_json::json!("silu")).0, "Get::Lit(\"\\\"silu\\\"\")");
    }
}
