//! A save's packs (a glyd-v7 directory: a lossy level's, kestrel's, linnet's or wren's, or penguin's of the plain dense kind) put on the Apple GPU as they
//! are saved, each held to its shape first (`QMat::of_tiered`, `QMat::of_twelve`), and named by the tensors they hold: a merged pack (the queries, keys
//! and values; the MLP's gate and up) is one pack on the GPU, each tensor a part of its rows. glyd.json and the safetensors are read as a file from
//! anywhere: every number in them is checked before it sizes a read or a buffer.
use super::gpu::{Buf, Gpu, Pairs, Pass};
use super::quant::{AfMat, Fmt, QMat};
use super::seam::Mat;
use crate::ffi::{err, Error, Result};
use glyd_gpu::pack::{self, Tiered, Twelve};
use glyd_gpu::safetensors::Checkpoint;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// A linear's weight on the GPU: a dense matrix (bf16 or f32, as the release stores it), rows of a pack (all of them, or a merged pack's part), or an MLX
/// checkpoint's matrix as its file stores it.
pub enum Lin {
    Dense(Mat),
    Packed { m: Arc<QMat>, row0: usize, rows: usize },
    Affine(AfMat),
}

impl Lin {
    /// Its outputs.
    pub fn rows(&self) -> usize {
        match self {
            Lin::Dense(m) => m.rows,
            Lin::Packed { rows, .. } => *rows,
            Lin::Affine(m) => m.rows,
        }
    }

    /// Its inputs.
    pub fn cols(&self) -> usize {
        match self {
            Lin::Dense(m) => m.cols,
            Lin::Packed { m, .. } => m.cols,
            Lin::Affine(m) => m.cols,
        }
    }

    /// y [tokens, rows] = x [tokens, cols] times this weight turned, in `p`.
    pub fn product(&self, p: &mut Pass, x: &Buf, y: &Buf, tokens: usize) -> Result<()> {
        match self {
            Lin::Dense(m) => m.product(p, x, y, tokens),
            Lin::Packed { m, row0, rows } => m.product_rows(p, x, y, tokens, *row0, *rows),
            Lin::Affine(m) => m.product(p, x, y, tokens),
        }
    }

    /// Its values.
    pub fn weights(&self) -> usize {
        self.rows() * self.cols()
    }

    /// Its weights as a pass's cost counts them (`PassCost::params`): more of a matrix that goes by a plain kernel.
    pub fn work(&self) -> f64 {
        let times = match self {
            Lin::Dense(m) if m.bf16 && m.cols % 16 == 0 => 1.0,
            Lin::Packed { m, .. } if matches!(m.fmt, Fmt::Int6 | Fmt::Int5 | Fmt::Int4) => 1.0,
            Lin::Dense(_) => super::PLAIN,
            _ => super::PLAIN_PACK,
        };
        times * self.weights() as f64
    }

    /// The same where it is a stack of experts that a pass gathers from (`gather`).
    pub fn gather_work(&self) -> f64 {
        self.weights() as f64 * if self.takes_plans() { super::EXPERTS } else { super::PLAIN_PACK }
    }

    /// Whether a stack of experts goes by the kernels that take the pairs of one expert together (`Pairs::plan`).
    pub fn takes_plans(&self) -> bool {
        match self {
            Lin::Dense(m) => m.bf16 && m.cols % 16 == 0,
            Lin::Packed { m, .. } => matches!(m.fmt, Fmt::Int6 | Fmt::Int5 | Fmt::Int4),
            Lin::Affine(_) => false,
        }
    }

    /// The matrix as an embedding, whose rows `embed` reads: as it is held, but for a pack whose rows are not at a place their number gives (penguin's
    /// layouts, whose steps point into their blocks), which is decoded once on the GPU to bf16 (`QMat::unpack`, the CPU's bits).
    pub fn as_embedding(self, gpu: &Gpu) -> Result<Lin> {
        match self {
            Lin::Packed { m, row0, rows } if row0 != 0 || rows != m.rows => err("a pack of the embedding that is not its own rows"),
            Lin::Packed { m, .. } if !m.in_blocks() => {
                let buf = gpu.buffer(2 * m.rows * m.cols)?;
                let mut p = gpu.pass()?;
                m.unpack(&mut p, &buf)?;
                p.wait()?;
                Ok(Lin::Dense(Mat { buf, rows: m.rows, cols: m.cols, bf16: true }))
            }
            l => Ok(l),
        }
    }

    /// The matrix whole as its kernels of a head's own part read it: dense, a pack decoded once on the GPU to bf16.
    pub fn decoded(self, gpu: &Gpu) -> Result<Mat> {
        match self {
            Lin::Dense(m) => Ok(m),
            Lin::Packed { m, row0, rows } if row0 != 0 || rows != m.rows => err("a pack that is not its own rows, where the whole matrix is asked"),
            Lin::Packed { m, .. } => {
                let buf = gpu.buffer(2 * m.rows * m.cols)?;
                let mut p = gpu.pass()?;
                m.unpack(&mut p, &buf)?;
                p.wait()?;
                Ok(Mat { buf, rows: m.rows, cols: m.cols, bf16: true })
            }
            Lin::Affine(_) => err("a matrix held as an MLX checkpoint stores it, where its values are asked"),
        }
    }

    /// The embedding's rows (`as_embedding`) of the `n` tokens in `tokens`, each times `scale`: x [n, cols].
    pub fn embed(&self, p: &mut Pass, tokens: &Buf, x: &Buf, n: usize, scale: f32) -> Result<()> {
        match self {
            Lin::Dense(m) => p.embed(tokens, &m.dense_ref(), x, n, scale),
            Lin::Packed { m, .. } => m.embed(p, tokens, x, n, scale),
            Lin::Affine(m) => m.embed(p, tokens, x, n, scale),
        }
    }

    /// The experts' gather over this stack of every expert's matrix end to end, whole (`Pass::gather`): y [pairs, rows / experts].
    pub fn gather(&self, p: &mut Pass, x: &Buf, y: &Buf, of: &Pairs) -> Result<()> {
        match self {
            Lin::Dense(m) => p.gather(x, &m.dense_ref(), y, of),
            Lin::Packed { m, row0: 0, rows } if *rows == m.rows => m.gather(p, x, y, of),
            Lin::Packed { .. } => err("experts in a part of a pack"),
            Lin::Affine(m) => m.gather(p, x, y, of, (m.rows / of.experts.max(1), 0)),
        }
    }

    /// The bytes it holds on the GPU (a merged pack's part: its share of the pack's bytes, by rows).
    pub fn bytes(&self) -> usize {
        match self {
            Lin::Dense(m) => m.bytes(),
            Lin::Packed { m, rows, .. } => m.bytes() * rows / m.rows,
            Lin::Affine(m) => m.bytes(),
        }
    }
}

/// A pack's buffer `key` from the save, held to its type.
fn buffer(ck: &Checkpoint, key: &str, dtype: &str) -> Result<Vec<u8>> {
    let (f, t) = ck.get(key).ok_or_else(|| Error(format!("no {key} in the save's safetensors")))?;
    if t.dtype != dtype {
        return err(format!("{key} is {}, not {dtype}", t.dtype));
    }
    f.read(t).map_err(|e| Error(format!("{key}: {e}")))
}

fn i32s(b: &[u8]) -> Result<Vec<i32>> {
    if b.len() % 4 != 0 {
        return err("a buffer of I32 whose bytes are not a multiple of 4");
    }
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Where an expert's pack goes, by the name of the first tensor it holds: the stack of every expert's packs of that matrix, and the expert's place in it.
pub type Places = HashMap<String, (String, usize)>;

/// The packs of the save in `dir` on the GPU, by the tensor names they hold, an expert's packs joined into the stack `places` puts them in; the layouts
/// read and how many packs of each. Only the tensors `keep` keeps (a stage's own layers': `model::keeps`); the others are not read. Refused, in words: a
/// pack of a layout the kernels do not take (the row and codebook layouts, the three-bit and compact ones, hummingbird's), a layer's experts in one pack
/// of several expert's rows (`experts`), and any pack whose entry or buffers are not its shape's.
pub fn packs_of(gpu: &Gpu, dir: &Path, ck: &Checkpoint, places: &Places, keep: &dyn Fn(&str) -> bool) -> Result<(HashMap<String, Lin>, Vec<(String, usize)>)> {
    let text = std::fs::read_to_string(dir.join("glyd.json")).map_err(|e| Error(format!("{}: {e}", dir.join("glyd.json").display())))?;
    let m: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error(format!("glyd.json: {e}")))?;
    let entries = m.get("packs").and_then(|p| p.as_object()).ok_or_else(|| Error("glyd.json: no packs".into()))?;
    let (mut out, mut layouts) = (HashMap::new(), Vec::<(String, usize)>::new());
    // (each stack's packs, an expert's each, with its place; joined below into one pack of the stack)
    let mut stacks: HashMap<&str, Vec<(usize, Tiered)>> = HashMap::new();
    for (name, e) in entries {
        // (kept by its own name, a stack's member by its stack's (`NAME[r0..r1]`), or by a tensor it holds: the embedding's pack is `model.embed_tokens`,
        // its tensor `model.embed_tokens.weight`)
        let held: Vec<&str> = e.get("tensors").and_then(|v| v.as_array()).map_or(Vec::new(), |t| t.iter().filter_map(|t| t.get("name")?.as_str()).collect());
        if !keep(crate::weights::member_rows(name).map_or(name.as_str(), |m| m.0)) && !held.iter().any(|n| keep(n)) {
            continue;
        }
        let what = |why: &str| Error(format!("glyd.json: {name}: {why}"));
        let layout = e.get("layout").and_then(|v| v.as_str()).ok_or_else(|| what("no layout"))?;
        if e.get("experts").is_some() {
            return Err(what("several experts in one pack: the Metal backend reads a pack an expert"));
        }
        let shape: Vec<u64> = e.get("shape").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
        let [rows, cols] = shape[..] else { return Err(what("no shape [rows, cols]")) };
        let (rows, cols) = (usize::try_from(rows).map_err(|_| what("rows"))?, usize::try_from(cols).map_err(|_| what("columns"))?);
        if rows == 0 || cols == 0 || rows.checked_mul(cols).is_none_or(|n| n > 1 << 36) {
            return Err(what("a shape the Metal backend does not take"));
        }
        let key = format!("{name}.glyd_");
        let q = match layout {
            "mma" | "i6" | "i5" | "i4" | "i4x" => {
                let t: Vec<u64> = e.get("tiers").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
                if t.len() != 3 || t.iter().any(|&x| x > u32::MAX as u64) {
                    return Err(what("no tiers of three words"));
                }
                let tiers = [t[0] as u32, t[1] as u32, t[2] as u32];
                let tag = match layout {
                    "mma" => pack::TIERED_TAG,
                    "i6" => pack::INT6_TAG,
                    "i5" => pack::INT5_TAG,
                    "i4" => pack::INT4_TAG,
                    _ => pack::INT4H_TAG,
                };
                if tiers[0] >> 24 != tag {
                    return Err(what(&format!("tiers of the layout numbered {}, where {layout} is {tag}", tiers[0] >> 24)));
                }
                let p = Tiered {
                    rows,
                    cols,
                    data: buffer(ck, &format!("{key}data"), "U8")?,
                    blocks: buffer(ck, &format!("{key}blocks"), "U8")?,
                    block_base: i32s(&buffer(ck, &format!("{key}block_base"), "I32")?)?,
                    tiers,
                };
                // (an expert's: by its first tensor, or by the entry's own name where it holds rows of a stack, `STACK[r0..r1]`)
                if let Some((stack, at)) = held.first().copied().into_iter().chain([name.as_str()]).find_map(|n| places.get(n)) {
                    stacks.entry(stack).or_default().push((*at, p));
                    match layouts.iter_mut().find(|(l, _)| l == layout) {
                        Some((_, n)) => *n += 1,
                        None => layouts.push((layout.to_string(), 1)),
                    }
                    continue;
                }
                QMat::of_tiered(gpu, &p)
            }
            "mma12" => {
                let hb = e.get("hb").and_then(|v| v.as_u64()).filter(|&h| h <= 120).ok_or_else(|| what("no base hb of 0-120"))? as u8;
                let p = Twelve {
                    rows,
                    cols,
                    data: buffer(ck, &format!("{key}data"), "U8")?,
                    exc: i32s(&buffer(ck, &format!("{key}exc"), "I32")?)?,
                    exc_base: i32s(&buffer(ck, &format!("{key}exc_base"), "I32")?)?,
                    sym: pack::twelve_words(hb),
                };
                QMat::of_twelve(gpu, &p)
            }
            l => return Err(what(&format!("a pack in the layout {l}: the Metal backend reads mma, mma12, i6, i5, i4 and i4x"))),
        }
        .map_err(|e| e.context(&format!("glyd.json: {name}")))?;
        let q = Arc::new(q);
        // (the tensors it holds, in its rows' order)
        let tensors = e.get("tensors").and_then(|v| v.as_array()).filter(|t| !t.is_empty()).ok_or_else(|| what("no tensors"))?;
        let mut row = 0usize;
        for t in tensors {
            let tn = t.get("name").and_then(|v| v.as_str()).unwrap_or(name);
            let ts: Vec<u64> = t.get("shape").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
            match ts[..] {
                [r, c] if c as usize == cols && (r as usize) <= rows - row => {
                    out.insert(tn.to_string(), Lin::Packed { m: q.clone(), row0: row, rows: r as usize });
                    row += r as usize;
                }
                _ => return Err(what(&format!("{tn}: its shape {ts:?} is not a part of the pack's rows"))),
            }
        }
        if row != rows {
            return Err(what("its tensors' rows are not its own"));
        }
        match layouts.iter_mut().find(|(l, _)| l == layout) {
            Some((_, n)) => *n += 1,
            None => layouts.push((layout.to_string(), 1)),
        }
    }
    for (stack, mut parts) in stacks {
        let experts = places.values().filter(|(s, _)| s == stack).count();
        if parts.len() != experts {
            return err(format!("{stack}: {} packs for {experts} experts", parts.len()));
        }
        let m = joined(gpu, stack, &mut parts)?;
        out.insert(stack.to_string(), Lin::Packed { row0: 0, rows: m.rows, m: Arc::new(m) });
    }
    Ok((out, layouts))
}

/// The packs of a stack (each with its place in it, a layer's experts a pack an expert) as one pack on the GPU: their places 0 on without a gap or a
/// second of one, each of the same shape and block layout (the same words: an exact four-bit pack's scales' base), joined by their steps and scales (a
/// block layout's steps and scales are a row block's own, so packs of whole row blocks end to end are the pack of their rows), then held to its shape as
/// any pack (`QMat::of_tiered`). Penguin's layouts, whose steps point into blocks of their own, are refused here.
fn joined(gpu: &Gpu, stack: &str, parts: &mut [(usize, Tiered)]) -> Result<QMat> {
    parts.sort_by_key(|p| p.0);
    let first = &parts[0].1;
    let (each, cols, tiers) = (first.rows, first.cols, first.tiers);
    let sb = match tiers[0] >> 24 {
        pack::INT6_TAG => pack::INT6_STEP_BYTES,
        pack::INT5_TAG => pack::INT5_STEP_BYTES,
        pack::INT4_TAG | pack::INT4H_TAG => pack::INT4_STEP_BYTES,
        _ => return err(format!("{stack}: an expert's packs in penguin's layout: the Metal backend joins the block layouts' alone")),
    };
    // (each part's buffers its own rows', so that every part's steps and scales stay where the joined pack reads them)
    let steps = each / 64 * (cols / 16);
    for (at, (place, p)) in parts.iter().enumerate() {
        if *place != at || (p.rows, p.cols, p.tiers) != (each, cols, tiers) || each % 64 != 0 || cols % 32 != 0 {
            return err(format!("{stack}: its packs do not follow on from one another in one shape and layout: expert {place} at place {at}"));
        }
        if p.data.len() != steps * sb || p.blocks.len() != steps / 2 * 128 {
            return err(format!("{stack}: expert {place}'s pack has buffers that are not its shape's"));
        }
    }
    let rows = each * parts.len();
    let mut data = Vec::with_capacity(parts.iter().map(|p| p.1.data.len()).sum());
    let mut blocks = Vec::with_capacity(parts.iter().map(|p| p.1.blocks.len()).sum());
    for (_, p) in parts.iter_mut() {
        data.append(&mut p.data);
        blocks.append(&mut p.blocks);
    }
    let steps = rows / 64 * (cols / 16);
    QMat::of_tiered(gpu, &Tiered { rows, cols, data, blocks, block_base: vec![0; steps + 1], tiers }).map_err(|e| e.context(stack))
}
