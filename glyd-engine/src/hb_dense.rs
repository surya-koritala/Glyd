//! Hummingbird for dense models (#636, docs/design/hummingbird.md "Dense models"): a dense model's products at 2 and 3 bits a weight, so that a dense
//! model larger than the card runs from the GPU. The same codebook rows as the experts' (src/hb_codec.rs: a row's codes of 2 or 3 bits, a bf16
//! scale a run of 32, a codebook of the row's own, in the basis of a rotation R = (I x H_b) diag(signs)), the same directory (`glyd-hbg/1`, with a
//! `dense` record in place of the `experts` one) and the same two commands (`calibrate-experts`, `pack --layout hummingbird --usage`).
//!
//! What is coded: each matrix of the dense lowering (src/dynamic/lower.rs `dense`) that a layer multiplies by through the executor's product alone
//! (`Op::Linear`, `Op::LinearAt`, `Op::GateUpSilu`: the attention's projections and the MLP's three, joined as the lowering joins them), rows of its input
//! width, each matrix with its own signs (`key_of`) and the rotation's block of its width (`hb_codec::block_of`). A product is then y = W x = <R w_n, R x>
//! for each row n: the input is rotated once a product and the output is in the model's basis, nothing rotated back. What stays at a block level
//! (`REST`, kestrel's six-bit codes): the embedding, the LM head, and any matrix another operation reads; the norms and other small tensors as
//! released. The head at six bits follows the low-bit dense recipes of the reference engines (exllamav3's head at 6 bits; llama.cpp's Q2_K_L keeps
//! head and embedding at q8_0).
//!
//! How the bits are chosen (the recipe `hbd40`): the corpus pass (`calibrate-experts` on a dense model, src/dynamic `Dyn::lin` while `recording`)
//! sums each product's input squared by column over the built-in calibration corpus: llama.cpp's importance matrix, E[x_j^2]. The packer codes a
//! sample of each matrix's rows at both widths and weighs each one's error by it, e(b) = sum over rows and columns of E[x_j^2] (w - w_b)^2 in the
//! model's basis (`errors`), and puts at 3 bits the matrices whose error falls most for each byte the third bit costs, until 40% of the coded
//! weights are (`bits_by_gain`), as exllamav3 measures each tensor's error to share a bit budget; the rest at 2 bits. Rounding is to nearest; GPTQ
//! (src/hb_codec.rs) needs each input's full second moment, which the pass does not collect.

use crate::dynamic::{ModelDesc, Op};
use crate::ffi::{err, Error, Result};
use crate::hb_codec::{block_of, f32_of, rotate, round_nearest, signs_keyed, unrotate, HB40_PERCENT, RUN};
use crate::hb_pack::FORMAT;
use crate::weights::Layout;
use glyd_gpu::codebook::{cb_strides, CbRows};
use glyd_gpu::json::{self, Value};
use glyd_gpu::safetensors::{Checkpoint, File};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// The statistics file's format (`Stats`).
pub const STATS_FORMAT: &str = "glyd-hbd-stats/1";
/// glyd.json's `dense.recipe`: the share of the coded weights at three bits by their error's fall a byte (`bits_by_gain`).
pub const RECIPE: &str = "hbd40";
/// The level of the matrices the directory does not code (the embedding, the LM head, matrices another operation reads): kestrel.
pub const REST: Layout = Layout::Int6;
/// Rows of a matrix coded at both widths to weigh its error (`errors`), at most: evenly spaced, the error scaled to every row.
pub const SAMPLE_ROWS: usize = 256;
/// Why a dense model at the hummingbird level keeps no layer's matrices in the computer's memory (the planner's and the loader's words).
pub const RAM_NOT_RUN: &str = "the hummingbird level of a dense model holds every matrix on the GPU: no layer's matrices in the computer's memory";

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

// ---- the corpus pass's statistics --------------------------------------------------------------------------------------------------------------------

/// A product's input over the corpus pass: its matrix (the lowering's members), its width, the rows (tokens) it multiplied, and each column's mean square.
#[derive(Clone, Debug, PartialEq)]
pub struct MatStats {
    pub members: Vec<String>,
    pub cols: usize,
    pub rows: u64,
    pub mean_sq: Vec<f32>,
}

/// The statistics a corpus pass of a dense model writes (`calibrate-experts`): the model, the tokens run, and each product's input.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub model: String,
    pub tokens: u64,
    pub mats: Vec<MatStats>,
}

impl Stats {
    /// The input of the matrix of `members`.
    pub fn of(&self, members: &[String]) -> Option<&MatStats> {
        self.mats.iter().find(|m| m.members == members)
    }

    /// Written to `path`: a safetensors file of each product's mean squares (F32 [cols], `mNNNNN`), its header's metadata the model, the tokens and
    /// each product's members, width and rows.
    pub fn write(&self, path: &Path) -> Result<()> {
        let recs: Vec<Value> = self
            .mats
            .iter()
            .map(|m| {
                Value::Object(vec![
                    ("members".into(), Value::Array(m.members.iter().map(|s| Value::from(s.as_str())).collect())),
                    ("cols".into(), Value::from(m.cols as u64)),
                    ("rows".into(), Value::from(m.rows)),
                ])
            })
            .collect();
        let meta = Value::Object(vec![
            ("model".into(), Value::from(self.model.as_str())),
            ("tokens".into(), Value::from(self.tokens)),
            ("mats".into(), Value::Array(recs)),
        ]);
        let bytes: Vec<Vec<u8>> = self.mats.iter().map(|m| m.mean_sq.iter().flat_map(|v| v.to_le_bytes()).collect()).collect();
        let names: Vec<String> = (0..self.mats.len()).map(|i| format!("m{i:05}")).collect();
        let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> =
            names.iter().zip(&self.mats).zip(&bytes).map(|((n, m), b)| (n.as_str(), "F32", vec![m.cols as u64], &b[..])).collect();
        crate::pack::write_safetensors(path, &[("format", "pt".to_string()), ("glyd", STATS_FORMAT.to_string()), ("stats", json::to_compact(&meta))], &tensors)
    }

    /// The statistics in `path`; None where it is not such a file (a mixture of experts' usage file, JSON).
    pub fn read(path: &Path) -> Result<Option<Stats>> {
        let Ok(f) = File::open(path) else { return Ok(None) };
        let meta = |k: &str| f.metadata.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        if meta("glyd") != Some(STATS_FORMAT) {
            return Ok(None);
        }
        let what = |why: &str| Error(format!("{}: {why}", path.display()));
        let m = json::parse(meta("stats").ok_or_else(|| what("no stats in its header"))?).map_err(|e| what(&e.to_string()))?;
        let mut mats = Vec::new();
        for (i, r) in m.get("mats").and_then(Value::as_array).ok_or_else(|| what("no mats"))?.iter().enumerate() {
            let members: Vec<String> = r
                .get("members")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .filter(|v: &Vec<String>| !v.is_empty())
                .ok_or_else(|| what(&format!("product {i}: no members")))?;
            let n = |k: &str| r.get(k).and_then(Value::as_u64).ok_or_else(|| what(&format!("product {i}: no {k}")));
            let cols = n("cols")? as usize;
            let t = f.get(&format!("m{i:05}")).ok_or_else(|| what(&format!("no tensor m{i:05}")))?;
            if t.dtype != "F32" || t.shape != [cols as u64] {
                return Err(what(&format!("m{i:05}: {} {:?}, where F32 [{cols}] is wanted", t.dtype, t.shape)));
            }
            let mean_sq = io(f.read(t))?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            mats.push(MatStats { members, cols, rows: n("rows")?, mean_sq });
        }
        Ok(Some(Stats {
            model: m.get("model").and_then(Value::as_str).unwrap_or("").to_string(),
            tokens: m.get("tokens").and_then(Value::as_u64).unwrap_or(0),
            mats,
        }))
    }
}

/// A product's input as the pass sums it: its rows and each column's sum of squares.
#[derive(Clone, Debug, Default)]
struct Sums {
    members: Vec<String>,
    rows: u64,
    sq: Vec<f64>,
}

static ON: AtomicBool = AtomicBool::new(false);
static SUMS: Mutex<Option<BTreeMap<usize, Sums>>> = Mutex::new(None);

/// Whether a pass is summing (the executor's product reads its inputs back only then).
pub fn recording() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Starts summing, from nothing.
pub fn start() {
    *SUMS.lock().expect("the sums") = Some(BTreeMap::new());
    ON.store(true, Ordering::Relaxed);
}

/// The executor's call: matrix `k` (its `members`) multiplied `rows` rows whose columns' squares summed to `colsq`.
pub fn record(k: usize, members: &[String], rows: usize, colsq: &[f32]) -> Result<()> {
    let mut g = SUMS.lock().expect("the sums");
    let Some(all) = g.as_mut() else { return Ok(()) };
    let s = all.entry(k).or_insert_with(|| Sums { members: members.to_vec(), rows: 0, sq: vec![0.0; colsq.len()] });
    if s.sq.len() != colsq.len() || s.members != members {
        return err(format!(
            "matrix {k}: {} columns of {}, where its earlier products had {} of {}",
            colsq.len(),
            members.join(" + "),
            s.sq.len(),
            s.members.join(" + ")
        ));
    }
    s.rows += rows as u64;
    s.sq.iter_mut().zip(colsq).for_each(|(a, &b)| *a += b as f64);
    Ok(())
}

/// Stops summing and returns the statistics, by the model and the tokens run.
pub fn stop(model: &str, tokens: u64) -> Stats {
    ON.store(false, Ordering::Relaxed);
    let sums = SUMS.lock().expect("the sums").take().unwrap_or_default();
    let mats = sums
        .into_values()
        .map(|s| {
            let cols = s.sq.len();
            let mean_sq = s.sq.iter().map(|&v| (v / s.rows.max(1) as f64) as f32).collect();
            MatStats { members: s.members, cols, rows: s.rows, mean_sq }
        })
        .collect();
    Stats { model: model.to_string(), tokens, mats }
}

// ---- which matrices -----------------------------------------------------------------------------------------------------------------------------------

/// The matrices of `d` the level codes: those a layer multiplies by through the executor's product alone (`Op::Linear`, `Op::LinearAt`,
/// `Op::GateUpSilu`), whose width is in runs of 32; not the embedding, the head or a table on the host.
pub fn coded(d: &ModelDesc) -> Vec<usize> {
    let n = d.mats.len();
    let (mut product, mut other) = (vec![false; n], vec![false; n]);
    for op in d.layers.iter().flatten() {
        match *op {
            Op::Linear { w, .. } | Op::LinearAt { w, .. } | Op::GateUpSilu { w, .. } => product[w] = true,
            ref o => o.mats().into_iter().for_each(|k| other[k] = true),
        }
    }
    for op in std::iter::once(&d.first).chain(&d.context) {
        op.mats().into_iter().for_each(|k| other[k] = true);
    }
    (0..n)
        .filter(|&k| {
            let it = &d.mats[k];
            product[k]
                && !other[k]
                && k != d.embed
                && k != d.lm
                && d.post != Some(k)
                && !d.host.contains(&k)
                && it.rows > 0
                && it.cols.is_multiple_of(RUN)
                && block_of(it.cols).is_some()
        })
        .collect()
}

/// The decoder layer whose operations multiply by matrix `k` (the first, where several do).
pub fn layer_of(d: &ModelDesc, k: usize) -> Option<usize> {
    d.layers.iter().position(|ops| ops.iter().any(|o| o.mats().contains(&k)))
}

/// The key a matrix's signs are drawn from: its first member's name.
pub fn key_of(members: &[String]) -> String {
    format!("glyd-hbd/{}", members.first().map_or("", String::as_str))
}

// ---- the codec on a matrix ------------------------------------------------------------------------------------------------------------------------------

/// Rows `a..b` of `cols` bf16 words each, as f32.
fn rows_f32(words: &[u16], cols: usize, a: usize, b: usize) -> Vec<f32> {
    words[a * cols..b * cols].iter().map(|&w| f32_of(w)).collect()
}

/// The matrix of `rows` rows of `cols` bf16 words (`words`, as released) coded at `bits` on `threads` threads: each row rotated by `signs` in blocks
/// of `rot` and rounded to nearest with a codebook of its own.
pub fn code_matrix(words: &[u16], rows: usize, cols: usize, signs: &[i8], rot: usize, bits: u32, threads: usize) -> Result<CbRows> {
    if words.len() != rows * cols || signs.len() != cols || rows == 0 || !cols.is_multiple_of(rot) {
        return err(format!("{} words as {rows} rows of {cols} (signs {}, blocks of {rot})", words.len(), signs.len()));
    }
    let per = rows.div_ceil(threads.clamp(1, rows));
    let parts: Vec<Result<CbRows>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..rows)
            .step_by(per)
            .map(|a| {
                let b = (a + per).min(rows);
                sc.spawn(move || {
                    let mut x = rows_f32(words, cols, a, b);
                    rotate(&mut x, signs, rot);
                    round_nearest(&x, b - a, cols, bits)?.pack()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| err("a coder panicked"))).collect()
    });
    let (mut codes, mut scales, mut book) = (Vec::new(), Vec::new(), Vec::new());
    for p in parts {
        let p = p?;
        codes.extend(p.codes);
        scales.extend(p.scales);
        book.extend(p.codebook);
    }
    CbRows::new(bits, rows, cols, codes, scales, book).ok_or_else(|| Error(format!("{rows} x {cols} rows at {bits} bits that do not pack")))
}

/// The matrix's error at two and at three bits, weighed by its input's mean squares (`imp`): sum over its rows and columns of imp_j (w - w_b)^2 in the
/// model's basis, from `SAMPLE_ROWS` rows at most (evenly spaced, the sum scaled to every row), on `threads` threads.
pub fn errors(words: &[u16], rows: usize, cols: usize, signs: &[i8], rot: usize, imp: &[f32], threads: usize) -> Result<(f64, f64)> {
    if words.len() != rows * cols || signs.len() != cols || imp.len() != cols || rows == 0 {
        return err(format!("{} words as {rows} rows of {cols} (signs {}, an input of {})", words.len(), signs.len(), imp.len()));
    }
    let s = rows.min(SAMPLE_ROWS);
    let picks: Vec<usize> = (0..s).map(|i| i * rows / s).collect();
    let per = s.div_ceil(threads.clamp(1, s));
    let sums: Vec<Result<[f64; 2]>> = std::thread::scope(|sc| {
        let hs: Vec<_> = picks
            .chunks(per)
            .map(|ns| {
                sc.spawn(move || {
                    let mut e = [0f64; 2];
                    for &n in ns {
                        let w = rows_f32(words, cols, n, n + 1);
                        let mut r = w.clone();
                        rotate(&mut r, signs, rot);
                        for (bits, acc) in [2u32, 3].into_iter().zip(e.iter_mut()) {
                            let mut q = round_nearest(&r, 1, cols, bits)?.q;
                            unrotate(&mut q, signs, rot);
                            *acc += w.iter().zip(&q).zip(imp).map(|((a, b), &i)| i as f64 * ((a - b) as f64).powi(2)).sum::<f64>();
                        }
                    }
                    Ok(e)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| err("a coder panicked"))).collect()
    });
    let mut e = [0f64; 2];
    for x in sums {
        let x = x?;
        e[0] += x[0];
        e[1] += x[1];
    }
    let k = rows as f64 / s as f64;
    Ok((e[0] * k, e[1] * k))
}

/// Bytes of a matrix of `rows` rows of `cols` at `bits` bits: its codes, scales and codebooks.
pub fn coded_bytes(bits: u32, rows: usize, cols: usize) -> u64 {
    let (c, s, k) = cb_strides(bits, cols);
    (rows * (c + s + k)) as u64
}

/// Bytes of a matrix of `rows` rows of `cols` at the recipe's share of three bits (`bits_by_gain`'s, by weights), and its signs: what the planner sizes a
/// coded matrix by before the directory is made (which matrices take the third bit is the corpus pass's to say; the share is the recipe's).
pub fn recipe_bytes(rows: usize, cols: usize) -> u64 {
    let share = HB40_PERCENT as f64 / 100.0;
    (share * coded_bytes(3, rows, cols) as f64 + (1.0 - share) * coded_bytes(2, rows, cols) as f64) as u64 + cols as u64
}

/// The matrices the level codes of the dense model whose description is lowered as `low`: each one's first member, its bytes at the recipe's share
/// (`recipe_bytes`) and its weights.
pub fn planned(low: &ModelDesc) -> Vec<(String, u64, u64)> {
    coded(low)
        .into_iter()
        .map(|k| {
            let it = &low.mats[k];
            (it.members[0].clone(), recipe_bytes(it.rows, it.cols), (it.rows * it.cols) as u64)
        })
        .collect()
}

/// Each matrix's bits by the recipe: of the matrices of `shapes` (rows, cols) with their errors at two and three bits (`errs`), those whose error falls
/// most for each byte the third bit costs at three bits (ties to the lower index), as long as the weights at three bits stay within `percent` of all;
/// the rest, and a matrix whose error does not fall, at two.
pub fn bits_by_gain(errs: &[(f64, f64)], shapes: &[(usize, usize)], percent: usize) -> Vec<u32> {
    let weights: Vec<u64> = shapes.iter().map(|&(r, c)| (r * c) as u64).collect();
    let budget = weights.iter().sum::<u64>() * percent as u64 / 100;
    let gain = |i: usize| {
        let (r, c) = shapes[i];
        let extra = (coded_bytes(3, r, c) - coded_bytes(2, r, c)).max(1) as f64;
        (errs[i].0 - errs[i].1) / extra
    };
    let mut order: Vec<usize> = (0..errs.len()).collect();
    order.sort_by(|&a, &b| gain(b).total_cmp(&gain(a)).then(a.cmp(&b)));
    let (mut bits, mut used) = (vec![2u32; errs.len()], 0u64);
    for i in order {
        if gain(i) > 0.0 && used + weights[i] <= budget {
            bits[i] = 3;
            used += weights[i];
        }
    }
    bits
}

// ---- the directory -------------------------------------------------------------------------------------------------------------------------------------

/// A coded matrix's record in glyd.json: its members (the lowering's), its decoder layer, the file and the prefix of its tensors there, its shape, the
/// rotation's block and its bits.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseRec {
    pub members: Vec<String>,
    pub layer: usize,
    pub file: String,
    pub prefix: String,
    pub rows: usize,
    pub cols: usize,
    pub rot: usize,
    pub bits: u32,
}

/// A dense model's hummingbird directory opened: its coded matrices' records, and the level of the rest.
pub struct DenseDir {
    pub dir: PathBuf,
    pub mats: Vec<DenseRec>,
    pub rest: Layout,
}

impl DenseDir {
    /// `dir` where it is a dense model's hummingbird directory (glyd.json of `glyd-hbg/1` with a `dense` record), else None.
    pub fn open(dir: &Path) -> Result<Option<DenseDir>> {
        let Ok(text) = std::fs::read_to_string(dir.join("glyd.json")) else { return Ok(None) };
        let m = json::parse(&text).map_err(|e| Error(format!("{}: glyd.json: {e}", dir.display())))?;
        if m.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Ok(None);
        }
        let Some(x) = m.get("dense") else { return Ok(None) };
        let what = |why: String| Error(format!("{}: glyd.json: {why}", dir.display()));
        if x.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(what("a dense record of another format".into()));
        }
        let rest = match x.get("rest").and_then(Value::as_str) {
            Some("kestrel") => Layout::Int6,
            r => return Err(what(format!("the rest at {r:?}, where kestrel is read"))),
        };
        let mut mats: Vec<DenseRec> = Vec::new();
        for (i, r) in x.get("mats").and_then(Value::as_array).ok_or_else(|| what("no dense.mats".into()))?.iter().enumerate() {
            let n = |k: &str| r.get(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| what(format!("matrix {i}: no {k}")));
            let s = |k: &str| {
                r.get(k).and_then(Value::as_str).filter(|f| !f.is_empty() && !f.contains('/') && *f != "..").ok_or_else(|| what(format!("matrix {i}: no {k}")))
            };
            let members: Vec<String> = r
                .get("members")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .filter(|v: &Vec<String>| !v.is_empty())
                .ok_or_else(|| what(format!("matrix {i}: no members")))?;
            let (rows, cols, rot, bits) = (n("rows")?, n("cols")?, n("rot")?, n("bits")?);
            if block_of(cols) != Some(rot) || !(2..=3).contains(&bits) || rows == 0 {
                return Err(what(format!("matrix {i}: {rows} rows of {cols} at {bits} bits in blocks of {rot}")));
            }
            if mats.iter().any(|x| x.members == members) {
                return Err(what(format!("matrix {i}: {} twice", members.join(" + "))));
            }
            mats.push(DenseRec {
                members,
                layer: n("layer")?,
                file: s("file")?.to_string(),
                prefix: s("prefix")?.to_string(),
                rows,
                cols,
                rot,
                bits: bits as u32,
            });
        }
        Ok(Some(DenseDir { dir: dir.to_path_buf(), mats, rest }))
    }

    /// The record of the matrix of `members`.
    pub fn of(&self, members: &[String]) -> Option<&DenseRec> {
        self.mats.iter().find(|m| m.members == members)
    }

    /// A coded matrix read: its signs and its rows, held to its record.
    pub fn read(&self, r: &DenseRec) -> Result<(Vec<i8>, CbRows)> {
        let f = io(File::open(&self.dir.join(&r.file)))?;
        let read = |k: &str| -> Result<Vec<u8>> {
            let name = format!("{}.{k}", r.prefix);
            let t = f.get(&name).ok_or_else(|| Error(format!("{}: no {name}", r.file)))?;
            io(f.read(t))
        };
        let signs: Vec<i8> = read("signs")?.into_iter().map(|b| b as i8).collect();
        if signs.len() != r.cols || signs.iter().any(|&s| s != 1 && s != -1) {
            return err(format!("{}: {}.signs are not {} signs", r.file, r.prefix, r.cols));
        }
        let rows = CbRows::new(r.bits, r.rows, r.cols, read("codes")?, read("scales")?, read("codebook")?)
            .ok_or_else(|| Error(format!("{}: {} is not {} rows of {} at {} bits", r.file, r.prefix, r.rows, r.cols, r.bits)))?;
        Ok((signs, rows))
    }

    /// Bytes of a coded matrix on the GPU: its codes, scales and codebooks, and its signs.
    pub fn bytes_of(r: &DenseRec) -> u64 {
        coded_bytes(r.bits, r.rows, r.cols) + r.cols as u64
    }

    /// Bytes of every coded matrix.
    pub fn coded_bytes(&self) -> u64 {
        self.mats.iter().map(DenseDir::bytes_of).sum()
    }
}

/// The description of a dense model in `dir` (config `c`) as the dense loader lowers it, refused where its layers hold a mixture of experts (their
/// hummingbird is the experts' directory, src/hb_pack.rs).
fn lowered(dir: &Path, c: &crate::runtime::config::ModelConfig, label: &str) -> Result<(crate::runtime::describe::Described, ModelDesc)> {
    let (d, _) = crate::runtime::describe::describe_dir_of(dir, c)?;
    if !crate::hb_pack::moe_layers(&d)?.is_empty() {
        return err(format!("{label}: a mixture of experts: its hummingbird directory codes its experts (src/hb_pack.rs), not its dense products"));
    }
    let m = crate::dynamic::dense::lowered_of(dir, c)
        .map_err(|e| Error(format!("{label}: the hummingbird level of a dense model is the dense loader's: {}", e.msg)))?;
    Ok((d, m))
}

/// Whether `model` (a directory, or a Hub name in the cache) is a dense model for this level: a description with no mixture of experts.
pub fn is_dense(model: &str) -> Result<bool> {
    let dir = io(glyd_gpu::save::Source::find(model))?.dir;
    let c = crate::runtime::config::ModelConfig::load(&dir)?;
    let d = crate::runtime::describe::describe_config(&c)?;
    Ok(crate::hb_pack::moe_layers(&d)?.is_empty())
}

/// The corpus pass of a dense model on the GPU `device` (src/hb_usage.rs's, for the products): the model by the dense loader at `at.layout` (penguin where
/// None), its last `at.dense` layers' matrices in the computer's memory where that is given (src/dense_ram.rs), over `tokens` of the corpus (`synthetic`:
/// made-up documents, for a random test model) at most `ctx` a document, prompt passes only; each product's input summed by column as it runs
/// (`Dyn::lin` while `recording`). Every coded matrix must have seen every token. The statistics written to `out`; `watch` told where the pass is.
#[allow(clippy::too_many_arguments)]
pub fn pass_watched(
    model: &str,
    out: &Path,
    tokens: u64,
    device: i32,
    ctx: usize,
    synthetic: bool,
    at: crate::hb_usage::At,
    watch: &mut dyn FnMut(crate::hb_usage::Pass),
) -> Result<Stats> {
    use crate::hb_usage::Pass;
    let t0 = Instant::now();
    let dir = io(glyd_gpu::save::Source::find(model))?.dir;
    let c = crate::runtime::config::ModelConfig::load(&dir)?;
    let (_, d) = lowered(&dir, &c, model)?;
    if at.places.is_some() {
        return err("a dense model's corpus pass has no experts' places: --dense N keeps its last layers' matrices in the computer's memory");
    }
    let docs = crate::hb_usage::corpus(&dir, &c, None, synthetic, ctx)?;
    // (one sequence a document, prompt passes only; no graph, for each product's sums are read back as it runs)
    let o = crate::dynamic::Opts { ctx: ctx + 1, chunk: 256, part: 0, graph: false, device, layout: at.layout };
    let caching = (at.dense > 0).then(|| crate::hbg_store::HbCaching { places: 0, ram: None, offload: Default::default(), dense: at.dense });
    let mut e = crate::dynamic::split::Run::One(crate::dynamic::dense::load_cached(&dir, &c, &o, caching.as_ref())?);
    watch(Pass::Loaded { secs: t0.elapsed().as_secs_f64() });
    start();
    let mut ran = 0u64;
    let pass = (|| -> Result<()> {
        for (_, name, ids) in docs.iter().cycle().take(docs.len().max(1) * 64) {
            if ran >= tokens {
                break;
            }
            let take = ids.len().min(ctx).min((tokens - ran) as usize);
            if take < 2 {
                continue;
            }
            e.reset()?;
            e.prefill(&ids[..take]).map_err(|x| Error(format!("{name}: {}", x.msg)))?;
            ran += take as u64;
            watch(Pass::Counted { ran, tokens, secs: t0.elapsed().as_secs_f64() });
        }
        Ok(())
    })();
    let st = stop(model, ran);
    pass?;
    for k in coded(&d) {
        let it = &d.mats[k];
        match st.of(&it.members) {
            Some(s) if s.rows == ran && s.cols == it.cols => {}
            Some(s) => return err(format!("{}: {} rows of {} columns summed over {ran} tokens", it.members.join(" + "), s.rows, s.cols)),
            None => return err(format!("{}: its product's input was not summed", it.members.join(" + "))),
        }
    }
    st.write(out)?;
    Ok(st)
}

/// `model` (a dense model the dense loader lowers, as released) at the hummingbird level into `out` (src/hb_pack.rs `run_with` for a model with no
/// experts): each coded matrix's bits by the recipe from the corpus pass's statistics in `stats` (`Stats`), its rows coded on `threads` threads and
/// written a decoder layer a file (`dense-LLLL.safetensors`); every other tensor of the release copied byte for byte, and its other files. Lines said
/// through `say`.
pub fn pack(model: &str, out: &Path, threads: usize, stats: &Path, say: &(dyn Fn(&str) + Sync)) -> Result<()> {
    let t0 = Instant::now();
    let source = io(glyd_gpu::save::Source::find(model))?;
    let c = crate::runtime::config::ModelConfig::load(&source.dir)?;
    let (desc, d) = lowered(&source.dir, &c, model)?;
    let ks = coded(&d);
    if ks.is_empty() {
        return err(format!("{model}: no matrix the hummingbird level codes"));
    }
    let st = Stats::read(stats)?.ok_or_else(|| {
        Error(format!("{}: not the statistics of a dense model's corpus pass (glyd-engine calibrate-experts {model} FILE writes them)", stats.display()))
    })?;
    for &k in &ks {
        let it = &d.mats[k];
        match st.of(&it.members) {
            Some(s) if s.cols == it.cols && s.rows > 0 => {}
            Some(s) => {
                return err(format!(
                    "{}: {} has {} columns over {} rows, where the matrix has {}",
                    stats.display(),
                    it.members.join(" + "),
                    s.cols,
                    s.rows,
                    it.cols
                ))
            }
            None => {
                return err(format!(
                    "{}: no statistics of {} (the corpus pass of this model: glyd-engine calibrate-experts)",
                    stats.display(),
                    it.members.join(" + ")
                ))
            }
        }
    }
    let ck = io(Checkpoint::open(&source.dir))?;
    let words = |k: usize| crate::weights::item_words_as(&ck, &d.mats[k], &d.stored);
    let signs_of = |k: usize| signs_keyed(&key_of(&d.mats[k].members), d.mats[k].cols);
    let rot_of = |k: usize| block_of(d.mats[k].cols).expect("a coded width");
    // (each matrix's error at both widths, then the recipe's bits)
    let mut errs = Vec::with_capacity(ks.len());
    for &k in &ks {
        let it = &d.mats[k];
        let imp = &st.of(&it.members).expect("checked").mean_sq;
        errs.push(errors(&words(k)?, it.rows, it.cols, &signs_of(k), rot_of(k), imp, threads)?);
        crate::status::STATUS.beat();
    }
    let shapes: Vec<(usize, usize)> = ks.iter().map(|&k| (d.mats[k].rows, d.mats[k].cols)).collect();
    let bits = bits_by_gain(&errs, &shapes, HB40_PERCENT);
    say(&format!(
        "{} matrices weighed ({:.0} s): {} at 3 bits, {} at 2",
        ks.len(),
        t0.elapsed().as_secs_f64(),
        bits.iter().filter(|&&b| b == 3).count(),
        bits.iter().filter(|&&b| b == 2).count()
    ));
    let tmp = out.with_extension("partial");
    let _ = std::fs::remove_dir_all(&tmp);
    io(std::fs::create_dir_all(&tmp))?;
    // (a decoder layer's matrices coded, then written in one file)
    let mut by_layer: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
    for (&k, &b) in ks.iter().zip(&bits) {
        let l = layer_of(&d, k).ok_or_else(|| Error(format!("{}: in no layer", d.mats[k].members.join(" + "))))?;
        by_layer.entry(l).or_default().push((k, b));
    }
    let (mut recs, mut files) = (Vec::new(), Vec::new());
    let mut coded_weights = [0u64; 2];
    for (&l, mats) in &by_layer {
        let file = format!("dense-{l:04}.safetensors");
        let mut owned: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
        for &(k, b) in mats {
            let it = &d.mats[k];
            let s = signs_of(k);
            let rows = code_matrix(&words(k)?, it.rows, it.cols, &s, rot_of(k), b, threads)?;
            let prefix = format!("d{k:05}");
            let (cs, _, _) = cb_strides(b, it.cols);
            owned.push((format!("{prefix}.signs"), "I8", vec![it.cols as u64], s.iter().map(|&x| x as u8).collect()));
            owned.push((format!("{prefix}.codes"), "U8", vec![it.rows as u64, cs as u64], rows.codes));
            owned.push((format!("{prefix}.scales"), "BF16", vec![it.rows as u64, (it.cols / RUN) as u64], rows.scales));
            owned.push((format!("{prefix}.codebook"), "BF16", vec![it.rows as u64, 1 << b], rows.codebook));
            coded_weights[(b - 2) as usize] += (it.rows * it.cols) as u64;
            recs.push(Value::Object(vec![
                ("members".into(), Value::Array(it.members.iter().map(|m| Value::from(m.as_str())).collect())),
                ("layer".into(), Value::from(l as u64)),
                ("file".into(), Value::from(file.as_str())),
                ("prefix".into(), Value::from(prefix.as_str())),
                ("rows".into(), Value::from(it.rows as u64)),
                ("cols".into(), Value::from(it.cols as u64)),
                ("rot".into(), Value::from(rot_of(k) as u64)),
                ("bits".into(), Value::from(b as u64)),
            ]));
            crate::status::STATUS.beat();
        }
        let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = owned.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), &b[..])).collect();
        let path = tmp.join(&file);
        crate::pack::write_safetensors(&path, &[("format", "pt".to_string()), ("glyd", FORMAT.to_string()), ("layer", l.to_string())], &tensors)?;
        let bytes = io(std::fs::metadata(&path))?.len();
        files.push(Value::Object(vec![
            ("file".into(), Value::from(file.as_str())),
            ("bytes".into(), Value::from(bytes)),
            ("sha256".into(), Value::from(crate::hb_pack::sha256_file(&path)?.as_str())),
        ]));
        say(&format!("layer {l}: {} matrices coded ({:.0} s)", mats.len(), t0.elapsed().as_secs_f64()));
    }
    // (the release's tensors but those the coded matrices are whole, and their scales: a tensor another matrix reads, or read in part, is copied)
    let plain = |m: &String| !m.is_empty() && !m.contains('[');
    let kept: BTreeSet<&String> = (0..d.mats.len()).filter(|k| !ks.contains(k)).flat_map(|k| d.mats[k].members.iter()).collect();
    let mut skip: BTreeSet<String> = BTreeSet::new();
    for &k in &ks {
        for m in d.mats[k].members.iter().filter(|m| plain(m) && !kept.contains(m)) {
            skip.insert(m.clone());
            if let Some(s) = desc.scales.get(m) {
                skip.insert(s.clone());
            }
        }
    }
    let (copied, copied_bytes) = crate::hb_pack::copy_rest(&ck, &tmp, &skip)?;
    let nfiles = crate::hb_pack::copy_files(&source.dir, &tmp)?;
    let text = io(std::fs::read(stats))?;
    let manifest = Value::Object(vec![
        ("format".into(), Value::from(FORMAT)),
        ("level".into(), Value::from("hummingbird")),
        (
            "source".into(),
            Value::Object(vec![
                ("repo".into(), Value::from(source.repo.as_str())),
                ("revision".into(), source.revision.as_deref().map_or(Value::Null, Value::from)),
            ]),
        ),
        (
            "dense".into(),
            Value::Object(vec![
                ("format".into(), Value::from(FORMAT)),
                ("recipe".into(), Value::from(RECIPE)),
                ("rounding".into(), Value::from("nearest")),
                ("rest".into(), Value::from("kestrel")),
                (
                    "stats".into(),
                    Value::Object(vec![
                        ("tokens".into(), Value::from(st.tokens)),
                        ("sha256".into(), Value::from(crate::hb_pack::hex(&Sha256::digest(&text)).as_str())),
                    ]),
                ),
                ("mats".into(), Value::Array(recs)),
                ("files".into(), Value::Array(files)),
            ]),
        ),
    ]);
    io(std::fs::write(tmp.join("glyd.json"), json::to_compact(&manifest)))?;
    if out.exists() {
        io(std::fs::remove_dir(out)).map_err(|e| Error(format!("{}: {} (it should be empty or absent)", out.display(), e.msg)))?;
    }
    io(std::fs::rename(&tmp, out))?;
    let all = (coded_weights[0] + coded_weights[1]).max(1) as f64;
    say(&format!(
        "{FORMAT} at the hummingbird level: {} dense matrices ({:.0}% of their weights at 3 bits, the rest at 2), {copied} other tensors copied ({:.2} GB), {nfiles} files ({:.1} s)",
        ks.len(),
        100.0 * coded_weights[1] as f64 / all,
        copied_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_words(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| crate::hb_codec::bf16(x)).collect()
    }

    fn random(seed: u64, n: usize) -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1
            })
            .collect()
    }

    /// The recipe: the matrices whose error falls most for each byte go to three bits first, until their weights would pass the share; a matrix whose
    /// error does not fall stays at two, and so does every matrix where the share holds none.
    #[test]
    fn three_bits_go_to_the_largest_fall_a_byte_within_the_share() {
        let shapes = [(64, 64), (64, 64), (128, 64), (64, 64), (64, 64)];
        // (falls a weight: 1, 4, 3 over twice the bytes, 0, 2)
        let errs = [(2.0, 1.0), (5.0, 1.0), (7.0, 1.0), (1.0, 1.0), (3.0, 1.0)];
        assert_eq!(bits_by_gain(&errs, &shapes, 40), vec![2, 3, 2, 2, 3]);
        assert_eq!(bits_by_gain(&errs, &shapes, 100), vec![3, 3, 3, 2, 3]);
        assert_eq!(bits_by_gain(&errs, &shapes, 10), vec![2; 5]);
    }

    /// A matrix's error is weighed by its input: the same matrix with its input ten times as large in every column errs a hundred times as much, and three
    /// bits err less than two; the rows coded at a width decode to within the codec's error of the rotated rows.
    #[test]
    fn errors_are_weighed_by_the_input_and_the_rows_decode() {
        let (rows, cols) = (96, 128);
        let w = bf16_words(&random(7, rows * cols));
        let s = signs_keyed("glyd-hbd/x", cols);
        let rot = block_of(cols).unwrap();
        let (a2, a3) = errors(&w, rows, cols, &s, rot, &vec![1.0; cols], 3).unwrap();
        let (b2, b3) = errors(&w, rows, cols, &s, rot, &vec![100.0; cols], 2).unwrap();
        assert!(a3 < a2 && a3 > 0.0, "{a2} {a3}");
        assert!(((b2 / a2) - 100.0).abs() < 1e-3 && ((b3 / a3) - 100.0).abs() < 1e-3, "{a2} {b2} {a3} {b3}");
        let c = code_matrix(&w, rows, cols, &s, rot, 3, 4).unwrap();
        let one = code_matrix(&w, rows, cols, &s, rot, 3, 1).unwrap();
        assert_eq!(c, one, "the same bytes on any number of threads");
        let mut x: Vec<f32> = w.iter().map(|&b| f32_of(b)).collect();
        rotate(&mut x, &s, rot);
        let q = crate::hb_codec::decode(&c).unwrap();
        let (e, n): (f64, f64) = x.iter().zip(&q).fold((0.0, 0.0), |(e, n), (a, b)| (e + ((a - b) as f64).powi(2), n + (*a as f64).powi(2)));
        assert!(e / n < 0.05, "relative error {}", e / n);
    }

    /// A small dense release (the Granite case's random model: four layers 512 wide, its head its own) packed: every attention and MLP product coded with
    /// its signs, at the recipe's share; the embedding and the head left; the coded tensors not copied and every other one copied; the directory is no
    /// experts' (`HbDir`) and lowers to the release's matrices from its config. Statistics of a missing product, or a model's experts, are refused.
    #[cfg(feature = "dev")]
    #[test]
    fn a_dense_release_is_packed_and_read_back() {
        let dir = std::env::temp_dir().join(format!("glyd-hbdense-{}", std::process::id()));
        let src = dir.join("src");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&src).unwrap();
        crate::logits::granite_random(&src).unwrap();
        let c = crate::runtime::config::ModelConfig::load(&src).unwrap();
        let (_, d) = lowered(&src, &c, "tiny").unwrap();
        let ks = coded(&d);
        assert!(!ks.contains(&d.embed) && !ks.contains(&d.lm) && ks.len() >= 4, "{ks:?}");
        let members: BTreeSet<&String> = ks.iter().flat_map(|&k| d.mats[k].members.iter()).collect();
        for p in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] {
            assert!(members.iter().any(|m| m.contains("layers.1.") && m.contains(p)), "{p}: {members:?}");
        }
        // (statistics: the second layer's inputs larger)
        let stats = Stats {
            model: "tiny".into(),
            tokens: 64,
            mats: ks
                .iter()
                .map(|&k| {
                    let it = &d.mats[k];
                    let big = layer_of(&d, k) == Some(1);
                    MatStats { members: it.members.clone(), cols: it.cols, rows: 64, mean_sq: vec![if big { 9.0 } else { 1.0 }; it.cols] }
                })
                .collect(),
        };
        let sp = dir.join("stats.safetensors");
        stats.write(&sp).unwrap();
        assert_eq!(Stats::read(&sp).unwrap().unwrap(), stats);
        let out = dir.join("out");
        pack(src.to_str().unwrap(), &out, 2, &sp, &|_| {}).unwrap();
        assert!(crate::hb_pack::HbDir::open(&out).unwrap().is_none(), "not an experts' directory");
        let hd = DenseDir::open(&out).unwrap().unwrap();
        assert_eq!(hd.mats.len(), ks.len());
        let three: usize = hd.mats.iter().filter(|r| r.bits == 3).map(|r| r.rows * r.cols).sum();
        let all: usize = hd.mats.iter().map(|r| r.rows * r.cols).sum();
        assert!(three > 0 && three * 100 <= all * HB40_PERCENT, "{three} of {all}");
        let ck_src = Checkpoint::open(&src).unwrap();
        for r in &hd.mats {
            let (signs, rows) = hd.read(r).unwrap();
            assert_eq!(signs, signs_keyed(&key_of(&r.members), r.cols));
            let k = d.mats.iter().position(|it| it.members == r.members).unwrap();
            let w = crate::weights::item_words_as(&ck_src, &d.mats[k], &d.stored).unwrap();
            assert_eq!(rows, code_matrix(&w, r.rows, r.cols, &signs, r.rot, r.bits, 1).unwrap());
        }
        let ck = Checkpoint::open(&out).unwrap();
        for m in &members {
            assert!(ck.get(m).is_none(), "{m} copied");
        }
        for n in ck_src.names().filter(|n| !members.contains(&n.to_string())) {
            assert_eq!(ck.read(n).unwrap(), ck_src.read(n).unwrap(), "{n}");
        }
        let c2 = crate::runtime::config::ModelConfig::load(&out).unwrap();
        let d2 = crate::dynamic::dense::lowered_of(&out, &c2).unwrap();
        assert_eq!(format!("{:?}", d2.mats), format!("{:?}", d.mats));
        // (the planner's words and shape of the directory: its matrices at 2-3 bits, and every weight of the release counted, the coded ones from the records)
        let words = crate::plan::unnamed_words("m", out.to_str().unwrap(), "hummingbird", &[]).unwrap();
        assert!(words.contains("its matrices at 2-3 bits"), "{words}");
        let (a, b) = (crate::plan::shape_of(src.to_str().unwrap(), &c).unwrap(), crate::plan::shape_of(out.to_str().unwrap(), &c2).unwrap());
        let all = |s: &crate::plan::Shape| s.embed + s.head + s.dense + s.routed;
        assert!((all(&a) - all(&b)).abs() < 1e-6 * all(&a), "{} against {}", all(&b), all(&a));
        // refused: a product without statistics; a model with experts
        let mut less = stats.clone();
        less.mats.pop();
        less.write(&sp).unwrap();
        let e = pack(src.to_str().unwrap(), &dir.join("out2"), 2, &sp, &|_| {}).unwrap_err().msg;
        assert!(e.contains("no statistics of"), "{e}");
        let moe = dir.join("moe");
        crate::hb_pack::tests::release(&moe, "qwen38_moe_model");
        let mc = crate::runtime::config::ModelConfig::load(&moe).unwrap();
        assert!(lowered(&moe, &mc, "moe").err().unwrap().msg.contains("a mixture of experts"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
