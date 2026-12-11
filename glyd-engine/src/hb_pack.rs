//! `glyd-engine pack MODEL OUT --layout hummingbird --usage FILE`: a mixture-of-experts model at the hummingbird level for every family the
//! description builder maps (`runtime::describe`: Kimi-K3, DeepSeek-V4, GLM-5.3 and -Flash, Muse Spark, Qwen3.5/3.8 MoE), with no export
//! made apart (docs/design/hummingbird.md, #429). Each MoE layer's routed experts are read from the release exactly (bf16, FP8 with its
//! block scales, FP4 or MXFP4 with their E8M0 scales), given their bits by use (the corpus pass's counts, `FILE`; the recipe hb40), rotated
//! and rounded row by row (`hb_codec`), and written as codebook rows; every other tensor of the release is copied byte for byte, so the
//! family's loader reads the rest as it reads the release.
//!
//! The directory: `glyd.json` (format `glyd-hbg/1`, level hummingbird: not a glyd-v7 directory, whose readers take every matrix as packed at a
//! level; here the rest is the release's, read as the release is; an `experts` record: the format, the recipe, the usage file's
//! tokens and hash, each layer's block, decoder layer, file, width, rotation block, sizes, experts' bits, bytes and sha256); `experts-BBBB.safetensors`
//! for the MoE layer at the description's block BBBB, holding `glyd_rot_signs` (I8 [W]) and for each expert e and matrix m (`gate_up`,
//! `down_t`) `eEEEE.m.codes` (U8 [rows, W bits / 8]), `eEEEE.m.scales` (BF16 [rows, W / 32]) and `eEEEE.m.codebook` (BF16 [rows, 2^bits]);
//! `model-NNNNN-of-MMMMM.safetensors` and `model.safetensors.index.json`, the release's other tensors; and the release's other files
//! (config, tokenizer, templates).

use crate::ffi::{err, Error, Result};
use crate::hb_codec::{self, bits_by_use, block_of, code_expert, signs, ExpertRows, LayerRows, Usage, HB40_PERCENT};
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::{describe_dir_of, Described, Source as Src};
use crate::runtime::kinds::{Body, Ffn};
use glyd_gpu::codebook::{cb_strides, CbRows};
use glyd_gpu::json::{self, Value};
use glyd_gpu::safetensors::{Checkpoint, File, TensorInfo};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// glyd.json's `experts.format`.
pub const FORMAT: &str = "glyd-hbg/1";
/// The largest shard of the copied tensors.
const SHARD_BYTES: u64 = 5 << 30;
/// Why a hummingbird directory's model is refused with layers' matrices in the computer's memory (`HbCaching::dense`) by a loader that keeps a dense model's
/// there (the dense loader's): its experts are the expert cache's, every other matrix on the GPU.
pub const RAM_NOT_RUN: &str =
    "a hummingbird directory of its experts keeps every other matrix on the GPU: its layers' matrices in the computer's memory are not run beside its expert cache";

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

/// Where a MoE layer's experts are in the release: one entry an expert (its tensors stacked by rows), or one tensor [experts, rows, cols].
#[derive(Clone, Debug, PartialEq)]
pub enum Experts {
    Each(Vec<Vec<String>>),
    Stacked(String),
}

/// A MoE layer of a description: its block, its decoder layer (the feed-forward blocks before it: a layer's blocks are its mixer's and its feed-forward's,
/// and an n-gram embedding's where it has one, Qwen4's), whether its experts are gated, how many, and where their two matrices are.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeLayer {
    pub block: usize,
    pub layer: usize,
    pub gated: bool,
    pub experts: usize,
    pub gate_up: Experts,
    pub down: Experts,
}

fn experts_of(src: &Src, n: usize, what: &str) -> Result<Experts> {
    match src {
        Src::Experts(v) if v.len() == n && v.iter().all(|e| !e.is_empty()) => Ok(Experts::Each(v.clone())),
        Src::Tensor(t) => Ok(Experts::Stacked(t.clone())),
        _ => err(format!("{what}: not one source an expert for {n} experts")),
    }
}

/// The MoE layers of a description, in order.
pub fn moe_layers(d: &Described) -> Result<Vec<MoeLayer>> {
    let mut out = Vec::new();
    let mut ffns = 0;
    for (b, block) in d.desc.blocks.iter().enumerate() {
        let layer = ffns;
        ffns += matches!(block.body, Body::Ffn(_)) as usize;
        let Body::Ffn(Ffn::Moe(m)) = &block.body else { continue };
        let role = |name: &str| d.blocks[b].iter().find(|(r, _)| r == name).map(|(_, s)| s);
        let first = if m.expert.gated { "experts_gate_up" } else { "experts_up" };
        let gu = role(first).ok_or_else(|| Error(format!("block {b}: no {first} in the weight map")))?;
        let dn = role("experts_down").ok_or_else(|| Error(format!("block {b}: no experts_down in the weight map")))?;
        out.push(MoeLayer {
            block: b,
            layer,
            gated: m.expert.gated,
            experts: m.experts,
            gate_up: experts_of(gu, m.experts, &format!("block {b}'s {first}"))?,
            down: experts_of(dn, m.experts, &format!("block {b}'s experts_down"))?,
        });
    }
    Ok(out)
}

fn le_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// E2M1's values (the low three bits the magnitude, the fourth the sign).
const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// FP4 codes [rows, cols] two a byte (the first in the low four bits) times their run's E8M0 scale (a byte a run of 32 of a row), exactly.
pub fn fp4_f32(q: &[u8], scales: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>> {
    if !cols.is_multiple_of(32) || q.len() * 2 != rows * cols || scales.len() * 32 != rows * cols {
        return err(format!("{} bytes and {} scales for an FP4 matrix of {rows} x {cols}", q.len(), scales.len()));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for (i, &b) in q.iter().enumerate() {
        let s = crate::formats::e8m0(scales[i * 2 / 32]);
        if s.is_nan() {
            return err(format!("an FP4 run's scale is NaN (run {})", i * 2 / 32));
        }
        out.push(E2M1[(b & 15) as usize] * s);
        out.push(E2M1[(b >> 4) as usize] * s);
    }
    Ok(out)
}

/// FP8 (E4M3) [rows, cols] times an E8M0 scale a block of 128 x 128 (DeepSeek-V4's `.scale`), exactly.
fn fp8_e8m0_f32(q: &[u8], scales: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>> {
    let (gr, gc) = (rows.div_ceil(128), cols.div_ceil(128));
    if q.len() != rows * cols || scales.len() != gr * gc {
        return err(format!("{} bytes and {} scales for an FP8 matrix of {rows} x {cols} in blocks of 128", q.len(), scales.len()));
    }
    Ok((0..rows * cols).map(|i| glyd_gpu::fp8::e4m3(q[i]) * crate::formats::e8m0(scales[(i / cols / 128) * gc + (i % cols) / 128])).collect())
}

/// A release matrix as f32 [rows, cols]: BF16 or F32 as it is; F8_E4M3 with its `_scale_inv` blocks (as transformers dequantizes it, to
/// bf16) or with an E8M0 scale a block (`scales`' entry); FP4 two a byte with an E8M0 scale a run of 32 (`scales`' entry); or, where the
/// tensor is not there, compressed-tensors' MXFP4 (`.weight_packed`, `.weight_scale`).
pub fn read_f32(ck: &Checkpoint, name: &str, scales: &BTreeMap<String, String>) -> Result<(Vec<f32>, usize, usize)> {
    let Some((_, t)) = ck.get(name) else {
        let base = name.strip_suffix(".weight").ok_or_else(|| Error(format!("no tensor {name}")))?;
        let (pk, sk) = (format!("{base}.weight_packed"), format!("{base}.weight_scale"));
        let (_, t) = ck.get(&pk).ok_or_else(|| Error(format!("no tensor {name}, nor {pk}")))?;
        let (rows, cols) = dims(t, 2, &pk)?;
        let v = fp4_f32(&io(ck.read(&pk))?, &io(ck.read(&sk))?, rows, cols)?;
        return Ok((v, rows, cols));
    };
    match (t.dtype.as_str(), scales.get(name)) {
        ("BF16", _) | ("F8_E4M3", None) => {
            let (rows, cols) = dims(t, 1, name)?;
            let mut w = vec![0u16; rows * cols];
            io(ck.read_bf16(name, &mut w))?;
            Ok((w.into_iter().map(hb_codec::f32_of).collect(), rows, cols))
        }
        ("F8_E4M3", Some(s)) if ck.get(s).is_some_and(|(_, st)| st.dtype != "F32") => {
            let (rows, cols) = dims(t, 1, name)?;
            Ok((fp8_e8m0_f32(&io(ck.read(name))?, &io(ck.read(s))?, rows, cols)?, rows, cols))
        }
        ("F8_E4M3", Some(_)) => {
            let (rows, cols) = dims(t, 1, name)?;
            let mut w = vec![0u16; rows * cols];
            io(ck.read_bf16(name, &mut w))?;
            Ok((w.into_iter().map(hb_codec::f32_of).collect(), rows, cols))
        }
        ("F32", _) => {
            let (rows, cols) = dims(t, 1, name)?;
            Ok((io(ck.read(name))?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), rows, cols))
        }
        ("I8" | "U8", Some(s)) => {
            let (rows, cols) = dims(t, 2, name)?;
            Ok((fp4_f32(&io(ck.read(name))?, &io(ck.read(s))?, rows, cols)?, rows, cols))
        }
        (d, _) => err(format!("{name}: {d}, where BF16, F32, FP8 with its scales or FP4 with its scales is wanted")),
    }
}

/// A matrix's rows and columns from its shape (`per`: values a column of the stored tensor holds, 2 for FP4 two a byte).
fn dims(t: &TensorInfo, per: usize, name: &str) -> Result<(usize, usize)> {
    match t.shape[..] {
        [r, c] if r > 0 && c > 0 => Ok((r as usize, c as usize * per)),
        _ => err(format!("{name}: shape {:?}, where a matrix is wanted", t.shape)),
    }
}

/// Expert `e`'s rows of a stacked tensor [experts, rows, cols] (BF16 or F32) as f32.
fn stacked_f32(ck: &Checkpoint, name: &str, e: usize) -> Result<(Vec<f32>, usize, usize)> {
    let (f, t): (&File, &TensorInfo) = ck.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
    let [n, rows, cols] = t.shape[..] else { return err(format!("{name}: shape {:?}, where [experts, rows, cols] is wanted", t.shape)) };
    let size: u64 = match t.dtype.as_str() {
        "BF16" => 2,
        "F32" => 4,
        d => return err(format!("{name}: {d}, where stacked experts are BF16 or F32")),
    };
    if e as u64 >= n {
        return err(format!("{name}: expert {e} of {n}"));
    }
    let bytes = rows * cols * size;
    let sub = TensorInfo { dtype: t.dtype.clone(), shape: vec![rows, cols], offset: t.offset + e as u64 * bytes, bytes };
    let raw = io(f.read(&sub))?;
    let v = if size == 2 {
        le_u16(&raw).into_iter().map(hb_codec::f32_of).collect()
    } else {
        raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    };
    Ok((v, rows as usize, cols as usize))
}

/// Expert `e`'s matrix of `x`: its tensors stacked by rows.
fn expert_f32(ck: &Checkpoint, x: &Experts, e: usize, scales: &BTreeMap<String, String>) -> Result<(Vec<f32>, usize, usize)> {
    match x {
        Experts::Stacked(n) => stacked_f32(ck, n, e),
        Experts::Each(v) => {
            let (mut out, mut rows, mut cols) = (Vec::new(), 0, 0);
            for n in &v[e] {
                let (w, r, c) = read_f32(ck, n, scales)?;
                if cols != 0 && c != cols {
                    return err(format!("{n}: {c} columns, where the expert's other rows have {cols}"));
                }
                out.extend(w);
                (rows, cols) = (rows + r, c);
            }
            Ok((out, rows, cols))
        }
    }
}

/// Every release tensor the experts of `layers` are (with their scales, and MXFP4's packed names): what the copy leaves out.
fn expert_tensors(ck: &Checkpoint, layers: &[MoeLayer], scales: &BTreeMap<String, String>) -> BTreeSet<String> {
    expert_names(ck.names(), layers, scales)
}

/// `expert_tensors` of a release's tensors by name (`names`: its checkpoint's, or a table of its files' headers before they are here).
fn expert_names<'a>(names: impl Iterator<Item = &'a str>, layers: &[MoeLayer], scales: &BTreeMap<String, String>) -> BTreeSet<String> {
    let mut modules = BTreeSet::new();
    let mut whole = BTreeSet::new();
    for l in layers {
        for x in [&l.gate_up, &l.down] {
            match x {
                Experts::Stacked(n) => {
                    whole.insert(n.clone());
                }
                Experts::Each(v) => {
                    for n in v.iter().flatten() {
                        whole.insert(n.clone());
                        if let Some(s) = scales.get(n) {
                            whole.insert(s.clone());
                        }
                        modules.insert(n.strip_suffix(".weight").unwrap_or(n).to_string() + ".");
                    }
                }
            }
        }
    }
    names.filter(|n| whole.contains(*n) || modules.range(..=n.to_string()).next_back().is_some_and(|m| n.starts_with(m.as_str()))).map(str::to_string).collect()
}

/// A layer's experts coded on `threads` threads: each expert's two matrices read, rotated by the layer's signs and rounded at its bits.
fn code_layer(ck: &Checkpoint, l: &MoeLayer, scales: &BTreeMap<String, String>, bits: &[u32], threads: usize) -> Result<LayerRows> {
    let (gu0, u, w) = expert_f32(ck, &l.gate_up, 0, scales)?;
    let (_, w2, inter) = expert_f32(ck, &l.down, 0, scales)?;
    drop(gu0);
    if w2 != w || u != if l.gated { 2 * inter } else { inter } {
        return err(format!(
            "block {}: experts of {u} x {w} and {w2} x {inter}, where a{} expert of width {w} and {inter} neurons is {} x {w} and {w} x {inter}",
            l.block,
            if l.gated { " gated" } else { "n ungated" },
            if l.gated { 2 * inter } else { inter }
        ));
    }
    let rot = block_of(w)
        .ok_or_else(|| Error(format!("block {}: experts of width {w}: hummingbird's rotation takes widths in runs of {}", l.block, hb_codec::MIN_BLOCK)))?;
    let s = signs(l.block, w);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done: std::sync::Mutex<Vec<Option<ExpertRows>>> = std::sync::Mutex::new(vec![None; l.experts]);
    let failed: std::sync::Mutex<Option<Error>> = std::sync::Mutex::new(None);
    std::thread::scope(|sc| {
        for _ in 0..threads.clamp(1, l.experts) {
            sc.spawn(|| loop {
                let e = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if e >= l.experts || failed.lock().is_ok_and(|f| f.is_some()) {
                    return;
                }
                let r = (|| -> Result<ExpertRows> {
                    let (gu, _, _) = expert_f32(ck, &l.gate_up, e, scales)?;
                    let (dn, _, _) = expert_f32(ck, &l.down, e, scales)?;
                    Ok(code_expert(&gu, &dn, w, inter, &s, rot, bits[e], None)?.0)
                })();
                match r {
                    Ok(x) => done.lock().expect("a coder panicked")[e] = Some(x),
                    Err(x) => {
                        *failed.lock().expect("a coder panicked") = Some(Error(format!("block {} expert {e}: {}", l.block, x.msg)));
                        return;
                    }
                }
            });
        }
    });
    if let Some(e) = failed.into_inner().expect("a coder panicked") {
        return Err(e);
    }
    let experts = done.into_inner().expect("a coder panicked").into_iter().map(|x| x.expect("every expert coded")).collect();
    Ok(LayerRows { block: l.block, width: w, rot, inter, gated: l.gated, signs: s, experts })
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub(crate) fn sha256_file(p: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = io(std::fs::File::open(p))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 22];
    loop {
        let n = io(f.read(&mut buf))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

fn layer_file(block: usize) -> String {
    format!("experts-{block:04}.safetensors")
}

/// A layer's experts written to `dir`: its file's name, bytes and sha256.
fn write_layer(dir: &Path, l: &LayerRows) -> Result<(String, u64, String)> {
    let name = layer_file(l.block);
    let signs: Vec<u8> = l.signs.iter().map(|&s| s as u8).collect();
    let mut owned: Vec<(String, &str, Vec<u64>, &[u8])> = vec![("glyd_rot_signs".into(), "I8", vec![l.width as u64], &signs[..])];
    for (e, x) in l.experts.iter().enumerate() {
        for (m, p) in [("gate_up", &x.gate_up), ("down_t", &x.down_t)] {
            let (cs, _, _) = cb_strides(p.bits, p.cols);
            owned.push((format!("e{e:04}.{m}.codes"), "U8", vec![p.rows as u64, cs as u64], &p.codes[..]));
            owned.push((format!("e{e:04}.{m}.scales"), "BF16", vec![p.rows as u64, (p.cols / 32) as u64], &p.scales[..]));
            owned.push((format!("e{e:04}.{m}.codebook"), "BF16", vec![p.rows as u64, 1 << p.bits], &p.codebook[..]));
        }
    }
    let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = owned.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), *b)).collect();
    let path = dir.join(&name);
    crate::pack::write_safetensors(&path, &[("format", "pt".to_string()), ("glyd", FORMAT.to_string()), ("block", l.block.to_string())], &tensors)?;
    let bytes = io(std::fs::metadata(&path))?.len();
    Ok((name, bytes, sha256_file(&path)?))
}

/// The release's tensors but `skip` copied byte for byte into `dir`'s shards, with an index. Returns the tensors and bytes copied.
pub(crate) fn copy_rest(ck: &Checkpoint, dir: &Path, skip: &BTreeSet<String>) -> Result<(usize, u64)> {
    let names: Vec<String> = ck.names().filter(|n| !skip.contains(*n)).map(str::to_string).collect();
    let mut shards: Vec<Vec<String>> = vec![Vec::new()];
    let mut size = 0u64;
    for n in &names {
        let b = ck.get(n).expect("a name of the checkpoint").1.bytes;
        if size > 0 && size + b > SHARD_BYTES {
            shards.push(Vec::new());
            size = 0;
        }
        shards.last_mut().expect("a shard").push(n.clone());
        size += b;
    }
    let total = shards.len();
    let mut map = Vec::new();
    let mut bytes = 0u64;
    for (i, s) in shards.iter().enumerate() {
        let file = format!("model-{:05}-of-{total:05}.safetensors", i + 1);
        let data: Vec<(String, String, Vec<u64>, Vec<u8>)> = s
            .iter()
            .map(|n| {
                let (_, t) = ck.get(n).expect("a name of the checkpoint");
                Ok((n.clone(), t.dtype.clone(), t.shape.clone(), io(ck.read(n))?))
            })
            .collect::<Result<_>>()?;
        let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = data.iter().map(|(n, d, sh, b)| (n.as_str(), d.as_str(), sh.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join(&file), &[("format", "pt".to_string())], &tensors)?;
        bytes += data.iter().map(|d| d.3.len() as u64).sum::<u64>();
        map.extend(s.iter().map(|n| (n.clone(), Value::from(file.as_str()))));
    }
    let index =
        Value::Object(vec![("metadata".into(), Value::Object(vec![("total_size".into(), Value::from(bytes))])), ("weight_map".into(), Value::Object(map))]);
    io(std::fs::write(dir.join("model.safetensors.index.json"), json::to_compact(&index)))?;
    Ok((names.len(), bytes))
}

/// The release's other files (config, tokenizer, templates: every file of its directory that holds no weights and is no index, and those of its folders, such
/// as the chat template a release whose chat format is code keeps in one: `chat::COMPAT_TEMPLATE`, Qwen4's) copied, each to its place. Hidden entries
/// (a download's own records) are left.
pub(crate) fn copy_files(src: &Path, dir: &Path) -> Result<usize> {
    let mut n = 0;
    for e in io(std::fs::read_dir(src))? {
        let p = io(e)?.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let weights = [".safetensors", ".pth", ".pt", ".gguf"].iter().any(|x| name.ends_with(x)) || name.starts_with("pytorch_model");
        if name.starts_with('.') || weights || name == "model.safetensors.index.json" || name == "glyd.json" {
            continue;
        }
        if p.is_dir() {
            io(std::fs::create_dir_all(dir.join(&name)))?;
            n += copy_files(&p, &dir.join(&name))?;
        } else if p.is_file() {
            io(std::fs::copy(&p, dir.join(&name)))?;
            n += 1;
        }
    }
    Ok(n)
}

/// `model` (a mixture of experts the description builder maps, as released) at the hummingbird level into `out`, each expert's bits from
/// `usage` (the corpus pass's counts), on `threads` threads. A directory already holding a pack is left as it is.
pub fn run(model: &str, out: &Path, threads: usize, usage: &Path) -> Result<()> {
    run_with(model, out, threads, usage, &|l| eprintln!("{l}"))
}

/// `run`, its lines (a layer coded, the pack's sum) said through `say`: `glyd run MODEL:hummingbird` shows a bar of the bytes written instead.
pub fn run_with(model: &str, out: &Path, threads: usize, usage: &Path, say: &(dyn Fn(&str) + Sync)) -> Result<()> {
    let t0 = Instant::now();
    let source = io(glyd_gpu::save::Source::find(model))?;
    if out.join("glyd.json").exists() {
        say(&format!("{}: already packed, keeping its files", out.display()));
        return Ok(());
    }
    // (the release as its index holds it: a layer's experts a tensor an expert's matrix, or stacked in one tensor, each expert's rows of it read alone)
    let (d, _) = describe_dir_of(&source.dir, &ModelConfig::load(&source.dir)?)?;
    let layers = moe_layers(&d)?;
    // (a dense model: its products coded, by the statistics of its corpus pass: src/hb_dense.rs)
    if layers.is_empty() {
        return crate::hb_dense::pack(model, out, threads, usage, say);
    }
    let use_text = io(std::fs::read_to_string(usage))?;
    let used = Usage::parse(&use_text)?;
    for l in &layers {
        match used.layer(l.block) {
            Some(u) if u.counts.len() == l.experts => {}
            Some(u) => return err(format!("{}: block {} has {} counts, where the layer has {} experts", usage.display(), l.block, u.counts.len(), l.experts)),
            None => {
                return err(format!(
                    "{}: no counts for the MoE layer at block {} (the corpus pass of this model: glyd-engine calibrate-experts)",
                    usage.display(),
                    l.block
                ))
            }
        }
    }
    let ck = io(Checkpoint::open(&source.dir))?;
    let tmp = out.with_extension("partial");
    let _ = std::fs::remove_dir_all(&tmp);
    io(std::fs::create_dir_all(&tmp))?;
    let mut recs = Vec::new();
    let (mut twos, mut threes) = (0, 0);
    for l in &layers {
        let bits = bits_by_use(&used.layer(l.block).expect("checked").counts, HB40_PERCENT);
        let rows = code_layer(&ck, l, &d.scales, &bits, threads)?;
        let (file, bytes, sha) = write_layer(&tmp, &rows)?;
        twos += bits.iter().filter(|&&b| b == 2).count();
        threes += bits.iter().filter(|&&b| b == 3).count();
        recs.push(Value::Object(vec![
            ("block".into(), Value::from(l.block as u64)),
            ("layer".into(), Value::from(l.layer as u64)),
            ("file".into(), Value::from(file.as_str())),
            ("width".into(), Value::from(rows.width as u64)),
            ("rot".into(), Value::from(rows.rot as u64)),
            ("inter".into(), Value::from(rows.inter as u64)),
            ("gated".into(), Value::Bool(rows.gated)),
            ("expert_bits".into(), Value::Array(bits.iter().map(|&b| Value::from(b as u64)).collect())),
            ("bytes".into(), Value::from(bytes)),
            ("sha256".into(), Value::from(sha.as_str())),
        ]));
        say(&format!("block {}: {} experts of {} x {} coded ({:.0} s)", l.block, l.experts, rows.width, rows.inter, t0.elapsed().as_secs_f64()));
    }
    let skip = expert_tensors(&ck, &layers, &d.scales);
    let (copied, copied_bytes) = copy_rest(&ck, &tmp, &skip)?;
    let files = copy_files(&source.dir, &tmp)?;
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
            "experts".into(),
            Value::Object(vec![
                ("format".into(), Value::from(FORMAT)),
                ("recipe".into(), Value::from("hb40")),
                ("rounding".into(), Value::from("nearest")),
                (
                    "usage".into(),
                    Value::Object(vec![
                        ("tokens".into(), Value::from(used.tokens)),
                        ("sha256".into(), Value::from(hex(&Sha256::digest(use_text.as_bytes())).as_str())),
                    ]),
                ),
                ("layers".into(), Value::Array(recs)),
            ]),
        ),
    ]);
    io(std::fs::write(tmp.join("glyd.json"), json::to_compact(&manifest)))?;
    if out.exists() {
        io(std::fs::remove_dir(out)).map_err(|e| Error(format!("{}: {} (it should be empty or absent)", out.display(), e.msg)))?;
    }
    io(std::fs::rename(&tmp, out))?;
    say(&format!(
        "{FORMAT} at the hummingbird level: {} MoE layers ({twos} experts at 2 bits, {threes} at 3), {copied} other tensors copied ({:.2} GB), {files} files ({:.1} s)",
        layers.len(),
        copied_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    ));
    Ok(())
}

/// The planning directory of the hummingbird directory `pack --layout hummingbird --usage` makes of a release whose config.json is `config` and whose
/// tensors are `table` (src/sizes.rs: its files' headers, here or read from the Hub by ranges before anything is downloaded, or given: the guide's
/// calculator's): what `fit` plans the release's hummingbird level by before its directory is made (`plan::sizing::hb_planned`). It holds the release's
/// config.json, its tensors but the routed experts (no weights), and a `glyd.json` of each MoE layer's record as the packer writes it, its experts' bits the
/// recipe's share at 3 bits (hb40: a layer's 40% most used; which ones, the corpus pass says, and the bytes are the same), marked `planned`. Held in this
/// process's memory, never written (#449: the calculator's WebAssembly writes no file, and `fit` wrote one in the cache for each release it planned so),
/// once a release (keyed by the config and the table), at a path that names no directory on a disk (`PLANNED_ROOT`): `HbDir::open`, `is_planned`,
/// `planned_file` and `sizes::Table::from_dir` read it there.
pub fn plan_dir(config: &str, table: &crate::sizes::Table, label: &str) -> Result<PathBuf> {
    let c = ModelConfig::parse(config)?;
    let d = crate::runtime::describe::describe_config(&c)?;
    let layers = moe_layers(&d)?;
    if layers.is_empty() {
        return err(format!("{label}: no mixture of experts: the hummingbird level is for the experts of one"));
    }
    let routed = expert_names(table.rows.iter().map(|r| r.name.as_str()), &layers, &d.scales);
    let row = |n: &str| table.rows.iter().find(|r| r.name == n);
    let mut recs = Vec::new();
    for l in &layers {
        // (the experts' width and neurons from their second matrix's shape, [width, inter] an expert or [experts, width, inter] stacked: FP4 two a byte,
        // as `read_f32` reads it, and compressed-tensors' MXFP4 by its packed name)
        let first = match &l.down {
            Experts::Each(v) => v.first().and_then(|e| e.first()).cloned(),
            Experts::Stacked(n) => Some(n.clone()),
        };
        let packed = first.as_deref().and_then(|n| n.strip_suffix(".weight")).map(|b| format!("{b}.weight_packed"));
        let (shape, per) = match (first.as_deref().and_then(row), packed.as_deref().and_then(row)) {
            (Some(r), _) => (r.shape.clone(), if matches!(r.dtype.as_str(), "I8" | "U8") { 2 } else { 1 }),
            (None, Some(r)) => (r.shape.clone(), 2),
            _ => return err(format!("{label}: block {}: its experts' second matrix is not among the release's tensors", l.block)),
        };
        let [.., width, inter] = shape[..] else { return err(format!("{label}: block {}: its experts' second matrix is of shape {shape:?}", l.block)) };
        let (width, inter) = (width as usize, inter as usize * per);
        let rot = block_of(width).ok_or_else(|| {
            Error(format!("{label}: block {}: experts of width {width}: hummingbird's rotation takes widths in runs of {}", l.block, hb_codec::MIN_BLOCK))
        })?;
        let bits = bits_by_use(&vec![0; l.experts], HB40_PERCENT);
        recs.push(Value::Object(vec![
            ("block".into(), Value::from(l.block as u64)),
            ("layer".into(), Value::from(l.layer as u64)),
            ("file".into(), Value::from(format!("experts-{:04}.safetensors", l.block).as_str())),
            ("width".into(), Value::from(width as u64)),
            ("rot".into(), Value::from(rot as u64)),
            ("inter".into(), Value::from(inter as u64)),
            ("gated".into(), Value::Bool(l.gated)),
            ("expert_bits".into(), Value::Array(bits.iter().map(|&b| Value::from(b as u64)).collect())),
        ]));
    }
    let rest = crate::sizes::Table { rows: table.rows.iter().filter(|r| !routed.contains(&r.name)).cloned().collect() };
    let manifest = Value::Object(vec![
        ("format".into(), Value::from(FORMAT)),
        ("level".into(), Value::from("hummingbird")),
        ("planned".into(), Value::Bool(true)),
        (
            "experts".into(),
            Value::Object(vec![
                ("format".into(), Value::from(FORMAT)),
                ("recipe".into(), Value::from("hb40")),
                ("rounding".into(), Value::from("nearest")),
                ("layers".into(), Value::Array(recs)),
            ]),
        ),
    ]);
    let mut h = Sha256::new();
    h.update(config.as_bytes());
    for r in &table.rows {
        h.update(format!("{} {} {:?} {}\n", r.name, r.dtype, r.shape, r.bytes).as_bytes());
    }
    let key: String = h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect();
    let stem: String = label.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '.') { c } else { '_' }).collect();
    let dir = Path::new(PLANNED_ROOT).join(format!("{stem}-{key}"));
    let mut held = PLANNED.lock().unwrap_or_else(|e| e.into_inner());
    if !held.iter().any(|p| p.dir == dir) {
        held.push(Planned { dir: dir.clone(), config: config.to_string(), manifest: json::to_compact(&manifest), rest });
    }
    Ok(dir)
}

/// Where the planning directories `plan_dir` holds in memory are (`Path::new(PLANNED_ROOT).join(...)`): a relative path no command makes.
pub const PLANNED_ROOT: &str = "(planned in memory)";

/// A planning directory held in memory (`plan_dir`): its path, its config.json, its glyd.json and its tensors but the routed experts.
struct Planned {
    dir: PathBuf,
    config: String,
    manifest: String,
    rest: crate::sizes::Table,
}

/// The planning directories this process made (`plan_dir`), each once.
static PLANNED: std::sync::Mutex<Vec<Planned>> = std::sync::Mutex::new(Vec::new());

/// The text of the file `name` (config.json, glyd.json) of the planning directory `dir` held in memory (`plan_dir`); None where `dir` is not one.
pub fn planned_file(dir: &Path, name: &str) -> Option<String> {
    let held = PLANNED.lock().unwrap_or_else(|e| e.into_inner());
    let p = held.iter().find(|p| p.dir == dir)?;
    match name {
        "config.json" => Some(p.config.clone()),
        "glyd.json" => Some(p.manifest.clone()),
        _ => None,
    }
}

/// The tensors of the planning directory `dir` held in memory (`plan_dir`): the release's but its routed experts; None where `dir` is not one.
pub fn planned_table(dir: &Path) -> Option<crate::sizes::Table> {
    PLANNED.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|p| p.dir == dir).map(|p| p.rest.clone())
}

/// `dir`'s glyd.json: a planning directory's held in memory (`planned_file`), else the file's.
fn manifest_text(dir: &Path) -> Option<String> {
    planned_file(dir, "glyd.json").or_else(|| std::fs::read_to_string(dir.join("glyd.json")).ok())
}

/// Whether `dir`'s glyd.json is a planning directory's (`plan_dir`): a hummingbird directory's records with no experts' files, which `fit` plans by and
/// nothing loads (one held in memory, or one an earlier `fit` wrote in the cache).
pub fn is_planned(dir: &Path) -> bool {
    manifest_text(dir).and_then(|t| json::parse(&t).ok()).is_some_and(|m| m.get("planned").and_then(Value::as_bool) == Some(true))
}

/// A hummingbird directory of this format opened: its MoE layers' records.
pub struct HbDir {
    pub dir: PathBuf,
    pub layers: Vec<LayerRec>,
}

/// A MoE layer's record in glyd.json: its block and its decoder layer (a directory packed before the record held it: the block over 2, a layer's blocks
/// then being its mixer's and its feed-forward's), its file, sizes and experts' bits.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerRec {
    pub block: usize,
    pub layer: usize,
    pub file: String,
    pub width: usize,
    pub rot: usize,
    pub inter: usize,
    pub gated: bool,
    pub bits: Vec<u32>,
}

impl HbDir {
    /// `dir` where it is a hummingbird directory of this format, else None.
    pub fn open(dir: &Path) -> Result<Option<HbDir>> {
        let Some(text) = manifest_text(dir) else { return Ok(None) };
        let m = json::parse(&text).map_err(|e| Error(format!("{}: glyd.json: {e}", dir.display())))?;
        if m.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Ok(None);
        }
        // (a dense model's directory, its products coded and no experts: src/hb_dense.rs `DenseDir`)
        if m.get("experts").is_none() && m.get("dense").is_some() {
            return Ok(None);
        }
        let x = m
            .get("experts")
            .filter(|x| x.get("format").and_then(Value::as_str) == Some(FORMAT))
            .ok_or_else(|| Error(format!("{}: glyd.json: no experts record", dir.display())))?;
        let what = |why: String| Error(format!("{}: glyd.json: {why}", dir.display()));
        let mut layers = Vec::new();
        for (i, r) in x.get("layers").and_then(Value::as_array).ok_or_else(|| what("no experts.layers".into()))?.iter().enumerate() {
            let n = |k: &str| r.get(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| what(format!("layer {i}: no {k}")));
            let bits: Vec<u32> = r
                .get("expert_bits")
                .and_then(Value::as_u64s)
                .filter(|b| b.iter().all(|&x| x == 2 || x == 3))
                .ok_or_else(|| what(format!("layer {i}: no expert_bits of 2 and 3")))?
                .into_iter()
                .map(|b| b as u32)
                .collect();
            let file = r
                .get("file")
                .and_then(Value::as_str)
                .filter(|f| !f.is_empty() && !f.contains('/') && *f != "..")
                .ok_or_else(|| what(format!("layer {i}: no file")))?;
            let (width, rot, block) = (n("width")?, n("rot")?, n("block")?);
            if block_of(width) != Some(rot) {
                return Err(what(format!("layer {i}: a rotation of {rot} for a width of {width}")));
            }
            let layer = match r.get("layer") {
                None => block / 2,
                Some(_) => n("layer")?,
            };
            if layers.iter().any(|x: &LayerRec| x.layer == layer || x.block == block) {
                return Err(what(format!("layer {i}: decoder layer {layer} (block {block}) twice")));
            }
            layers.push(LayerRec {
                block,
                layer,
                file: file.to_string(),
                width,
                rot,
                inter: n("inter")?,
                gated: r.get("gated").and_then(Value::as_bool).unwrap_or(true),
                bits,
            });
        }
        Ok(Some(HbDir { dir: dir.to_path_buf(), layers }))
    }

    /// The record of the MoE layer at block `block`.
    pub fn layer(&self, block: usize) -> Option<&LayerRec> {
        self.layers.iter().find(|l| l.block == block)
    }

    /// The record of decoder layer `l`'s experts (its feed-forward block's), None where the directory has none of that layer.
    pub fn of_layer(&self, l: usize) -> Option<&LayerRec> {
        self.layers.iter().find(|r| r.layer == l)
    }

    /// The signs of the MoE layer at block `block`'s rotation (its file's `glyd_rot_signs`), held to the record.
    pub fn read_signs(&self, block: usize) -> Result<Vec<i8>> {
        let r = self.layer(block).ok_or_else(|| Error(format!("{}: no experts for block {block}", self.dir.display())))?;
        let f = io(File::open(&self.dir.join(&r.file)))?;
        let t = f.get("glyd_rot_signs").ok_or_else(|| Error(format!("{}: no glyd_rot_signs", r.file)))?;
        let signs: Vec<i8> = io(f.read(t))?.into_iter().map(|b| b as i8).collect();
        if signs.len() != r.width || signs.iter().any(|&s| s != 1 && s != -1) {
            return err(format!("{}: glyd_rot_signs are not {} signs", r.file, r.width));
        }
        Ok(signs)
    }

    /// The MoE layer at block `block` read whole: its signs and each expert's two matrices, held to the record.
    pub fn read_layer(&self, block: usize) -> Result<LayerRows> {
        let r = self.layer(block).ok_or_else(|| Error(format!("{}: no experts for block {block}", self.dir.display())))?;
        let f = io(File::open(&self.dir.join(&r.file)))?;
        let read = |name: &str| -> Result<Vec<u8>> {
            let t = f.get(name).ok_or_else(|| Error(format!("{}: no {name}", r.file)))?;
            io(f.read(t))
        };
        let signs: Vec<i8> = read("glyd_rot_signs")?.into_iter().map(|b| b as i8).collect();
        if signs.len() != r.width || signs.iter().any(|&s| s != 1 && s != -1) {
            return err(format!("{}: glyd_rot_signs are not {} signs", r.file, r.width));
        }
        let up_rows = if r.gated { 2 * r.inter } else { r.inter };
        let mut experts = Vec::with_capacity(r.bits.len());
        for (e, &bits) in r.bits.iter().enumerate() {
            let m = |name: &str, rows: usize| -> Result<CbRows> {
                let p = |k: &str| read(&format!("e{e:04}.{name}.{k}"));
                CbRows::new(bits, rows, r.width, p("codes")?, p("scales")?, p("codebook")?)
                    .ok_or_else(|| Error(format!("{}: expert {e}'s {name} is not {rows} rows of {} at {bits} bits", r.file, r.width)))
            };
            experts.push(ExpertRows { bits, gate_up: m("gate_up", up_rows)?, down_t: m("down_t", r.inter)? });
        }
        Ok(LayerRows { block, width: r.width, rot: r.rot, inter: r.inter, gated: r.gated, signs, experts })
    }

    /// The routed experts of decoder layer `l` (its record's block: `of_layer`) on the GPU, for `moe::MoeLayer::new_hb`; None where the
    /// directory has no experts of that layer. A family's loader asks this of a hummingbird directory in place of the release's experts.
    pub fn upload_layer(&self, l: usize) -> Result<Option<crate::moe_hbg::HbgExperts>> {
        let Some(r) = self.of_layer(l) else { return Ok(None) };
        crate::moe_hbg::HbgExperts::upload(&self.read_layer(r.block)?).map(Some)
    }

    /// The directory's experts for decoder layer `l` where `hb` is a hummingbird directory, refused where it is one and the layer is
    /// missing from it (a model's every MoE layer is there), and where the GPUs share each layer's rows (every layer across them).
    pub fn experts_for(hb: Option<&HbDir>, l: usize, across: bool) -> Result<Option<crate::moe_hbg::HbgExperts>> {
        let Some(d) = hb else { return Ok(None) };
        if across {
            return err("a hummingbird directory's experts are whole on a GPU: every layer across GPUs takes the penguin level so far (cut the layers over the GPUs: --split)");
        }
        match d.upload_layer(l)? {
            Some(x) => Ok(Some(x)),
            None => err(format!("{}: no experts for decoder layer {l}", d.dir.display())),
        }
    }

    /// Bytes of a layer's routed experts at their bits (codes, scales and codebooks).
    pub fn bytes_of(r: &LayerRec) -> u64 {
        let up = if r.gated { 2 * r.inter } else { r.inter };
        r.bits
            .iter()
            .map(|&b| {
                let (c, s, k) = cb_strides(b, r.width);
                ((up + r.inter) * (c + s + k)) as u64
            })
            .sum()
    }

    /// Bytes of the routed experts at their bits.
    pub fn experts_bytes(&self) -> u64 {
        self.layers.iter().map(HbDir::bytes_of).sum()
    }

    /// Each MoE layer's experts' bytes by its decoder layer (its record's).
    pub fn layer_bytes(&self) -> Vec<(usize, u64)> {
        self.layers.iter().map(|r| (r.layer, HbDir::bytes_of(r))).collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::runtime::describe::describe;
    use crate::runtime::reference::testing::Fixture;

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| hb_codec::bf16(x).to_le_bytes()).collect()
    }

    /// A tiny release from a transformers fixture (`tests/runtime/NAME.json`): its config, and every tensor of its weight map in bf16
    /// with the fixture's values. Returns the directory and the description.
    pub(crate) fn release(dir: &Path, fixture: &str) -> Described {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let f = Fixture::load(fixture);
        std::fs::write(dir.join("config.json"), serde_json::to_string(&f.j["config"]).unwrap()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        let d = describe(&f.j["config"]).unwrap();
        let owned: Vec<(String, Vec<u64>, Vec<u8>)> = d
            .names()
            .into_iter()
            .map(|n| {
                let (shape, v) = f.tensor(&n);
                (n, shape.iter().map(|&s| s as u64).collect(), bf16_bytes(&v))
            })
            .collect();
        let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = owned.iter().map(|(n, s, b)| (n.as_str(), "BF16", s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &tensors).unwrap();
        d
    }

    fn usage_for(d: &Described, seed: u64) -> Usage {
        let mut x = seed | 1;
        Usage {
            model: "tiny".into(),
            tokens: 4096,
            layers: moe_layers(d)
                .unwrap()
                .iter()
                .map(|l| hb_codec::LayerUse {
                    block: l.block,
                    counts: (0..l.experts)
                        .map(|_| {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            x % 1000
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    /// A hummingbird directory as the engine's loaders see it: no glyd-v7 directory (the rest is read as the release's), its index holds the
    /// copied tensors, the dynamic route sizes each decoder layer with its experts' bytes, and the experts a loader asks for are refused where
    /// a layer is missing or the GPUs would share each layer's rows.
    #[test]
    fn the_loaders_read_a_hummingbird_directory_as_the_release_with_its_experts() {
        let dir = std::env::temp_dir().join(format!("glyd-hbdir-{}", std::process::id()));
        let src = dir.join("src");
        let d = release(&src, "glm53flash_model");
        let up = dir.join("usage.json");
        std::fs::write(&up, usage_for(&d, 3).to_json()).unwrap();
        let out = dir.join("out");
        run(src.to_str().unwrap(), &out, 2, &up).unwrap();
        assert!(crate::weights::v7_manifest(&out).unwrap().is_none(), "not a glyd-v7 directory");
        let hb = HbDir::open(&out).unwrap().unwrap();
        let nl = d.desc.blocks.len() / 2;
        let (with, _) = crate::dynamic::split::layer_bytes_where(&out, nl, 100, 100, &|_| true).unwrap();
        let (without, _) = crate::dynamic::split::layer_bytes_where(&src, nl, 100, 100, &|n| !n.contains(".experts.")).unwrap();
        for r in &hb.layers {
            assert_eq!(r.layer, r.block / 2, "a layer of two blocks");
            assert_eq!(with[r.layer], without[r.layer] + HbDir::bytes_of(r), "decoder layer {}", r.layer);
        }
        let first = hb.layers[0].layer;
        assert!(HbDir::experts_for(None, first, false).unwrap().is_none());
        assert!(HbDir::experts_for(Some(&hb), first, true).err().expect("refused").msg.contains("every layer across GPUs"));
        assert!(HbDir::experts_for(Some(&hb), 0, false).err().expect("refused").msg.contains("no experts for decoder layer 0"));
        assert!(HbDir::open(&src).unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The planning directory of a release's hummingbird directory (`plan_dir`, what `fit` plans the level by before a run makes it) is that directory as the
    /// packer makes it, but for which of a layer's experts are at 3 bits: the same records (block, decoder layer, width, rotation, neurons, gate), the same
    /// share at 3 bits, the same experts' bytes, and the same tensors besides the experts, from the release's table alone (no weights read). A made directory
    /// is not a planning one.
    #[test]
    fn the_planning_directory_is_the_packed_one_but_for_which_experts_are_at_three_bits() {
        let dir = std::env::temp_dir().join(format!("glyd-hbplan-{}", std::process::id()));
        let src = dir.join("src");
        let d = release(&src, "glm53flash_model");
        let up = dir.join("usage.json");
        std::fs::write(&up, usage_for(&d, 7).to_json()).unwrap();
        let out = dir.join("out");
        run(src.to_str().unwrap(), &out, 2, &up).unwrap();
        let config = std::fs::read_to_string(src.join("config.json")).unwrap();
        let table = crate::sizes::Table::from_dir(&src).unwrap();
        let planned = plan_dir(&config, &table, "tiny").unwrap();
        assert_eq!(plan_dir(&config, &table, "tiny").unwrap(), planned, "made once");
        // (held in memory: nothing written, here or anywhere)
        assert!(!planned.exists() && !dir.join("plan").exists() && planned.starts_with(PLANNED_ROOT), "{}", planned.display());
        assert_eq!(planned_file(&planned, "config.json").as_deref(), Some(config.as_str()));
        let (made, plan) = (HbDir::open(&out).unwrap().unwrap(), HbDir::open(&planned).unwrap().unwrap());
        assert_eq!(made.layers.len(), plan.layers.len());
        for (m, p) in made.layers.iter().zip(&plan.layers) {
            assert_eq!((m.block, m.layer, m.width, m.rot, m.inter, m.gated), (p.block, p.layer, p.width, p.rot, p.inter, p.gated));
            let threes = |r: &LayerRec| r.bits.iter().filter(|&&b| b == 3).count();
            assert_eq!((threes(m), m.bits.len()), (threes(p), p.bits.len()), "block {}", m.block);
        }
        assert_eq!(made.experts_bytes(), plan.experts_bytes());
        let rows = |d: &Path| {
            let mut v: Vec<(String, u64)> = crate::sizes::Table::from_dir(d).unwrap().rows.into_iter().map(|r| (r.name, r.bytes)).collect();
            v.sort();
            v
        };
        assert_eq!(rows(&out), rows(&planned), "the release's tensors but its routed experts");
        assert!(is_planned(&planned) && !is_planned(&out) && !is_planned(&src));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The Qwen3.5 layout's random model with experts and the same model with each layer's experts stacked (Qwen3.8-2.4T-A95B's form) packed at the
    /// hummingbird level from one usage file: the same directory, every file byte for byte (each expert of a stacked tensor read by its rows alone, the
    /// stacked tensors left out of the copy as each expert's tensors are).
    #[cfg(feature = "dev")]
    #[test]
    fn a_release_of_stacked_experts_packs_as_its_experts_one_a_tensor() {
        let dir = std::env::temp_dir().join(format!("glyd-hbpack-stacked-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (each, stacked) = (dir.join("each"), dir.join("stacked"));
        crate::logits::qwen35moe_random(&each).unwrap();
        crate::logits::random_model("qwen35moe-st", &stacked).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&stacked).unwrap();
        assert!(moe_layers(&d).unwrap().iter().all(|l| matches!(l.gate_up, Experts::Stacked(_)) && matches!(l.down, Experts::Stacked(_))));
        let up = dir.join("usage.json");
        std::fs::write(&up, usage_for(&d, 5).to_json()).unwrap();
        for (m, o) in [(&each, dir.join("hb-each")), (&stacked, dir.join("hb-stacked"))] {
            run(m.to_str().unwrap(), &o, 3, &up).unwrap();
        }
        assert_eq!(
            crate::stacked::same_files(&dir.join("hb-each"), &dir.join("hb-stacked"), (each.to_str().unwrap(), stacked.to_str().unwrap())).unwrap(),
            None
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Flint's small model (`logits::flint_random`: the described layers' row, a dense first layer, then 8 experts a layer beside a shared expert) counted on
    /// the reference backend and packed at the hummingbird level: a record for each layer of experts and none for the dense one; its routed experts left out
    /// of the copy, its shared expert, routers and dense MLP copied as released; the directory described by the release's names, as the dense loader lowers
    /// it. The planner's experts at that level (`plan::sizing::hb_experts_of`) are the directory's bytes a layer, and the planning directory of the release,
    /// before any directory is made, gives the same bytes.
    #[cfg(feature = "dev")]
    #[test]
    fn a_flint_release_packs_its_routed_experts_beside_its_shared_one() {
        let dir = std::env::temp_dir().join(format!("glyd-hbpack-flint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let src = dir.join("src");
        crate::logits::flint_random(&src).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&src).unwrap();
        let layers = moe_layers(&d).unwrap();
        assert!(layers.iter().all(|l| l.gated && matches!(l.gate_up, Experts::Each(_)) && matches!(l.down, Experts::Each(_))));
        let ck = Checkpoint::open(&src).unwrap();
        let mut m = crate::runtime::reference::model::RefModel::load(&d, &crate::runtime::reference::model::described_source(&ck, &d)).unwrap();
        let docs: Vec<Vec<u32>> = (0..3u32).map(|k| (0..12u32).map(|i| (i * 13 + k * 7 + 1) % d.desc.vocab as u32).collect()).collect();
        let counts = crate::hb_usage::count_on_ref(&mut m, &docs).unwrap();
        let u = crate::hb_usage::usage_of(&d, &counts, "tiny", 36).unwrap();
        let up = dir.join("usage.json");
        std::fs::write(&up, u.to_json()).unwrap();
        let out = dir.join("out");
        run(src.to_str().unwrap(), &out, 3, &up).unwrap();
        let hb = HbDir::open(&out).unwrap().unwrap();
        assert_eq!(hb.layers.iter().map(|r| r.layer).collect::<Vec<_>>(), layers.iter().map(|l| l.layer).collect::<Vec<_>>());
        assert!(hb.of_layer(0).is_none() && layers.iter().all(|l| l.layer > 0), "its first layer's MLP is dense");
        let copied: BTreeSet<String> = Checkpoint::open(&out).unwrap().names().map(str::to_string).collect();
        assert!(!copied.iter().any(|n| n.contains(".experts.")), "{copied:?}");
        let kept = |n: &&String| !n.contains(".experts.");
        assert_eq!(copied, ck.names().map(str::to_string).filter(|n| kept(&n)).collect::<BTreeSet<_>>(), "every other tensor as released");
        assert!(copied.iter().any(|n| n.contains("shared_expert")), "{copied:?}");
        let (dd, _) = crate::runtime::describe::describe_dir(&out).unwrap();
        assert_eq!((&dd.desc.blocks, &dd.blocks), (&d.desc.blocks, &d.blocks));
        crate::dynamic::dense::lowered(&out).unwrap();
        // (the planner: the directory's bytes a layer, and the planning directory's of the release before it is made)
        let cfg = ModelConfig::load(&src).unwrap();
        let x = crate::plan::sizing::MoeShape::of(&d, &cfg).unwrap();
        let made = crate::plan::sizing::hb_experts_of(out.to_str().unwrap(), &d, &x, None).unwrap();
        assert_eq!(made.all, hb.layers.iter().map(|r| crate::hbg_store::layer_store_bytes(r).unwrap()).sum::<u64>());
        for r in &hb.layers {
            assert_eq!(made.layers[r.layer], crate::hbg_store::layer_store_bytes(r).unwrap(), "decoder layer {}", r.layer);
        }
        assert_eq!((made.layers[0], made.place), (0, made.all / (hb.layers.len() * 8) as u64));
        let planned = crate::plan::sizing::hb_experts_of(src.to_str().unwrap(), &d, &x, None).unwrap();
        assert_eq!((planned.all, &planned.layers), (made.all, &made.layers));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Qwen4's small model (`logits::qwen4_random`: an n-gram embedding before its third layer, so its blocks are not two a layer) counted on the
    /// reference backend and packed at the hummingbird level: each layer's experts are recorded by their decoder layer and found by it (the loaders',
    /// `of_layer`), the usage file maps each decoder layer's counts to its block, the dynamic route sizes each decoder layer with its own experts' bytes,
    /// the planner's GPU bytes leave out the tables read on the host (the n-gram table), and the chat template in the release's folder is copied. A
    /// directory packed before the record held the decoder layer reads it as the block over 2.
    #[cfg(feature = "dev")]
    #[test]
    fn a_qwen4_release_packs_by_its_decoder_layers() {
        let dir = std::env::temp_dir().join(format!("glyd-hbpack-qwen4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let src = dir.join("src");
        crate::logits::qwen4_random(&src).unwrap();
        std::fs::create_dir_all(src.join("tokenizer-compat")).unwrap();
        std::fs::write(src.join(crate::chat::COMPAT_TEMPLATE), "{{ messages }}").unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&src).unwrap();
        let layers = moe_layers(&d).unwrap();
        let nl = d.desc.blocks.iter().filter(|b| matches!(b.body, Body::Ffn(_))).count();
        assert_eq!(layers.iter().map(|l| l.layer).collect::<Vec<_>>(), (0..nl).collect::<Vec<_>>(), "a MoE layer a decoder layer");
        assert!(layers.iter().any(|l| l.block != 2 * l.layer + 1), "the n-gram embedding's block shifts the later layers' blocks");
        // (the corpus pass on the reference backend: counted by decoder layer, written by block)
        let ck = Checkpoint::open(&src).unwrap();
        let mut m = crate::runtime::reference::model::RefModel::load(&d, &crate::runtime::reference::model::described_source(&ck, &d)).unwrap();
        let docs: Vec<Vec<u32>> = (0..2u32).map(|k| (0..10u32).map(|i| (i * 11 + k * 5 + 1) % d.desc.vocab as u32).collect()).collect();
        let counts = crate::hb_usage::count_on_ref(&mut m, &docs).unwrap();
        let u = crate::hb_usage::usage_of(&d, &counts, "tiny", 20).unwrap();
        for l in &layers {
            assert_eq!(u.layer(l.block).unwrap().counts, counts.layers[&l.layer], "block {}", l.block);
        }
        let up = dir.join("usage.json");
        std::fs::write(&up, u.to_json()).unwrap();
        let out = dir.join("out");
        run(src.to_str().unwrap(), &out, 3, &up).unwrap();
        let hb = HbDir::open(&out).unwrap().unwrap();
        for l in &layers {
            let r = hb.of_layer(l.layer).unwrap();
            assert_eq!((r.block, r.layer), (l.block, l.layer));
        }
        assert!(hb.of_layer(nl).is_none());
        assert_eq!(std::fs::read_to_string(out.join(crate::chat::COMPAT_TEMPLATE)).unwrap(), "{{ messages }}");
        // (the directory is described by the release's names, its experts' among them, as its loader lowers it: not as a save of experts a pack each)
        let (dd, _) = crate::runtime::describe::describe_dir(&out).unwrap();
        assert_eq!((&dd.desc.blocks, &dd.blocks), (&d.desc.blocks, &d.blocks));
        crate::dynamic::qwen4x::lowered(&out, 256).unwrap();
        // (the dynamic route's sizing: each decoder layer with its own experts)
        let per = crate::dynamic::split::hb_layer_bytes(&out, nl).unwrap();
        for r in &hb.layers {
            assert_eq!(per[r.layer], HbDir::bytes_of(r), "decoder layer {}", r.layer);
        }
        // (the planner's GPU bytes of a hummingbird directory: the tables read on the host are not among them)
        let cfg = ModelConfig::load(&out).unwrap();
        let host = crate::dynamic::tables::host_names(&cfg);
        assert!(host.iter().any(|n| n.contains("ngram")), "{host:?}");
        let c = crate::plan::sizing::hb_dir_experts(&out, &cfg, nl, false).unwrap();
        let (all, all_base) =
            crate::dynamic::split::layer_bytes_with(&out, nl, crate::dynamic::split::CODED_PCT, crate::dynamic::split::TIERED_PCT, &|_| true, false).unwrap();
        assert!(c.dense.iter().sum::<u64>() + c.base < all.iter().sum::<u64>() + all_base);
        assert_eq!(c.moe, vec![true; nl]);
        // (a record with no decoder layer: the block over 2, as directories packed before it was recorded)
        let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join("glyd.json")).unwrap()).unwrap();
        for r in v["experts"]["layers"].as_array_mut().unwrap() {
            r.as_object_mut().unwrap().remove("layer");
        }
        std::fs::write(out.join("glyd.json"), v.to_string()).unwrap();
        let old = HbDir::open(&out).unwrap().unwrap();
        assert!(old.layers.iter().all(|r| r.layer == r.block / 2));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fp4_and_mxfp4_decode_to_the_release_values() {
        // (two weights a byte, the first low; a scale a run of 32: 2^(e - 127))
        let q: Vec<u8> = (0..32u8).map(|i| (i % 16) | ((15 - i % 16) << 4)).collect();
        let scales = [127u8, 130];
        let v = fp4_f32(&q, &scales, 2, 32).unwrap();
        assert_eq!(v[0], 0.0);
        assert_eq!(v[1], -6.0);
        assert_eq!(v[2], 0.5);
        assert_eq!(v[32 + 6], E2M1[3] * 8.0);
        assert!(fp4_f32(&q, &[127], 2, 32).is_err() && fp4_f32(&q, &[255, 127], 2, 32).is_err());
        // FP8 with an E8M0 scale a block of 128
        let q8 = vec![0x38u8; 128 * 130]; // (1.0 in E4M3)
        let v8 = fp8_e8m0_f32(&q8, &[128, 126], 128, 130).unwrap();
        assert_eq!((v8[0], v8[129]), (2.0, 0.5));
    }

    /// Muse Spark's small model, with its small vision tower, packed at the hummingbird level (the one level its family is saved at; penguin reads the
    /// release): every tensor of the tower, its adapter and its projection is copied byte for byte beside the experts' codes, so the tower reads its
    /// tensors from the directory as it reads them from the release.
    #[cfg(feature = "dev")]
    #[test]
    fn a_hummingbird_directory_keeps_muse_sparks_tower() {
        let dir = std::env::temp_dir().join(format!("glyd-hbpack-muse-tower-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let src = dir.join("src");
        crate::muse_ref::random(&src).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&src).unwrap();
        let roles = d.vision.as_ref().expect("the small model's tower");
        let up = dir.join("usage.json");
        std::fs::write(&up, usage_for(&d, 5).to_json()).unwrap();
        let out = dir.join("out");
        run(src.to_str().unwrap(), &out, 3, &up).unwrap();
        let (ck, packed) = (Checkpoint::open(&src).unwrap(), Checkpoint::open(&out).unwrap());
        let mut tower = 0;
        for (_, s) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            for n in s.names() {
                assert_eq!(packed.read(&n).unwrap(), ck.read(&n).unwrap(), "{n}");
                tower += 1;
            }
        }
        assert_eq!(tower, 6 + 3 * 16 + 3);
        let (dd, _) = crate::runtime::describe::describe_dir(&out).unwrap();
        assert_eq!(dd.tower, d.tower);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A tiny GLM-5.3-Flash and a tiny DeepSeek-V4 (transformers' fixtures, bf16) packed at the hummingbird level from a usage file and read
    /// back: each expert's bits are the recipe's, its rows decode, unrotated, to the release's matrix within the rounding, the signs are the
    /// layer's, the other tensors are the release's byte for byte, the config is there; refused: counts of another layer's size, a model
    /// with no experts' counts; a directory already packed is kept.
    #[test]
    fn a_tiny_release_is_packed_and_read_back() {
        for fixture in ["glm53flash_model", "dsv4_model", "qwen38_moe_model"] {
            let dir = std::env::temp_dir().join(format!("glyd-hbpack-{fixture}-{}", std::process::id()));
            let src = dir.join("src");
            let d = release(&src, fixture);
            let layers = moe_layers(&d).unwrap();
            assert!(!layers.is_empty(), "{fixture}");
            let u = usage_for(&d, 7);
            let up = dir.join("usage.json");
            std::fs::write(&up, u.to_json()).unwrap();
            let out = dir.join("out");
            run(src.to_str().unwrap(), &out, 3, &up).unwrap();
            let hb = HbDir::open(&out).unwrap().expect("a hummingbird directory");
            assert_eq!(hb.layers.len(), layers.len());
            let ck = Checkpoint::open(&src).unwrap();
            for l in &layers {
                let rows = hb.read_layer(l.block).unwrap();
                assert_eq!(rows.signs, signs(l.block, rows.width));
                let want_bits = bits_by_use(&u.layer(l.block).unwrap().counts, HB40_PERCENT);
                assert_eq!(rows.experts.iter().map(|e| e.bits).collect::<Vec<_>>(), want_bits, "{fixture} block {}", l.block);
                for e in [0, l.experts - 1] {
                    let (gu, _, _) = expert_f32(&ck, &l.gate_up, e, &d.scales).unwrap();
                    let mut back = hb_codec::decode(&rows.experts[e].gate_up).unwrap();
                    hb_codec::unrotate(&mut back, &rows.signs, rows.rot);
                    let err = back.iter().zip(&gu).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / gu.iter().map(|b| (*b as f64).powi(2)).sum::<f64>();
                    assert!(err < 0.2, "{fixture} block {} expert {e}: {err}", l.block);
                }
            }
            // the rest is the release's, byte for byte, and no expert tensor is copied
            let packed = Checkpoint::open(&out).unwrap();
            let skip = expert_tensors(&ck, &layers, &d.scales);
            assert!(!skip.is_empty());
            for n in ck.names() {
                match packed.get(n) {
                    Some(_) => assert_eq!(packed.read(n).unwrap(), ck.read(n).unwrap(), "{fixture}: {n}"),
                    None => assert!(skip.contains(n), "{fixture}: {n} missing"),
                }
            }
            assert!(packed.names().all(|n| !skip.contains(n)));
            assert!(out.join("config.json").exists() && out.join("tokenizer_config.json").exists());
            assert!(hb.experts_bytes() > 0);
            // a directory already packed is left as it is
            let before = std::fs::metadata(out.join("glyd.json")).unwrap().modified().unwrap();
            run(src.to_str().unwrap(), &out, 3, &up).unwrap();
            assert_eq!(std::fs::metadata(out.join("glyd.json")).unwrap().modified().unwrap(), before);
            // refused: counts of the wrong size, no counts for a layer
            let mut bad = u.clone();
            bad.layers[0].counts.pop();
            std::fs::write(&up, bad.to_json()).unwrap();
            let e = run(src.to_str().unwrap(), &dir.join("out2"), 2, &up).unwrap_err().msg;
            assert!(e.contains("counts, where the layer has"), "{e}");
            let mut none = u.clone();
            none.layers.remove(0);
            std::fs::write(&up, none.to_json()).unwrap();
            let e = run(src.to_str().unwrap(), &dir.join("out2"), 2, &up).unwrap_err().msg;
            assert!(e.contains("calibrate-experts"), "{e}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}
