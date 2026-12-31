//! The tables an embedding kind reads by rows, held on the host where its description says so (`kinds::TableAt::Host`: the token embedding, an n-gram
//! block's tables): the checkpoint's files mapped (src/mapped.rs, one mapping a file), the table's bytes read at random, so that a row the system's page
//! cache does not hold is read alone (with the read-ahead a long prompt's n-gram rows filled the page cache with about 128 KB of neighbours a row, tens of GB
//! for a prompt of 32K tokens, and pushed the expert pack out of it). Each pass's rows are gathered by the host into pinned memory and copied up with the
//! pass: the embedding's into X where the pass begins (`Dyn::embed`), an n-gram block's into its slot where its operation runs (`Op::NgramRows`: gathered as that
//! operation is queued, the GPU at work on the ones before it, or with the pass's tokens for a step's graph, which the copy is a node of: `Gather`), their ids from the pass's tokens and each sequence's last two tokens as its state on the GPU holds
//! them (kernels/qwen4x.cu `qx_ngram_rows`'s hash, the same ids). Nothing of such a table is on the GPU, and the planner counts its bytes in the computer's
//! memory (`off_gpu`), at the bytes it is stored in; but the token embedding goes to the GPU, lossless, where the plan has room left for it (`LoadPlan::embed`, `Placing::embed`). A table may be stored at 4 bits (`formats::q4_name`: NF4 codes and a bf16 scale a row, Glyd's slim
//! checkpoints' n-gram table), or in FP8 with E8M0 block scales beside it (`X.scale`: DeepSeek-V4.1's Engram tables, E4M3 rows and a scale a run of 32), its
//! rows decoded as they are gathered: the rows staged are bf16 either way (v0.34.2's decode; the FP8 decode the GPU's load makes, `glyd_gpu::fp8::dequant`).
//! GLYD_TABLES=gpu or =host (a development build's, or `force` in a check) holds every such table on the GPU (a stored form as the bf16 it decodes to), or on
//! the host. The per-layer inputs' table by token (`kinds::PerLayerIn::own`, Gemma 4's) is such a table too: a token's row holds every layer's values, copied into In
//! where the pass begins, as the embedding's into X (`Dyn::layered_host`), or read there by the ids on the GPU where the plan has it there, lossless (`LoadPlan::layered`,
//! `Placing::layered`), so that a step need not wait for the token before it.

use super::held::HeldPart;
use super::ngram::NgramRows;
use super::{Dyn, ModelDesc, Op, Part};
use crate::dev::{copy_d2h_async, copy_h2d_async, Pinned};
use crate::ffi::{err, Error, Result};
use crate::mapped::Mapping;
use crate::runtime::kinds::{Body, TableAt};
use crate::weights::{Item, ZERO_ROWS};
use glyd_gpu::safetensors::{self, Checkpoint};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// The longest order of an averaged n-gram embedding (`NgramRows::mean`): a sequence's state holds its last `order` - 1 tokens, which the kernels that
/// move it on hold at most this many of less one (kernels/qwen4x.cu `QX_HIST`).
pub const MEAN_ORDERS: usize = 9;

/// A check's placement of every table read by rows (0: the description's, 1: the GPU, 2: the host).
static FORCED: AtomicU8 = AtomicU8::new(0);

/// Every table read by rows held where `at` says (None: where the description says), for the models loaded and planned after the call.
pub fn force(at: Option<TableAt>) {
    FORCED.store(at.map_or(0, |a| if a == TableAt::Gpu { 1 } else { 2 }), Ordering::Relaxed);
}

#[cfg(feature = "dev")]
thread_local! {
    /// The token embedding of the engines this thread loads is on the GPU in the host's place, as where the plan has room for it (`plan::sizing::with_embedding`): for checks.
    pub(crate) static EMBED_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "dev")]
thread_local! {
    /// `EMBED_HERE` of the per-layer inputs' table (`ModelDesc::layer_table`).
    pub(crate) static LAYERED_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The placement a check (`force`) or GLYD_TABLES (gpu, host) asks of every table read by rows; None: the description's.
pub fn forced() -> Option<TableAt> {
    match FORCED.load(Ordering::Relaxed) {
        1 => Some(TableAt::Gpu),
        2 => Some(TableAt::Host),
        _ => match crate::tune!("GLYD_TABLES").as_deref() {
            Some("gpu") => Some(TableAt::Gpu),
            Some("host") => Some(TableAt::Host),
            _ => None,
        },
    }
}

/// Whether `ck` holds item `it` in the release's own values, each member a tensor of its own (bf16, FP8 beside its scales, or at 4 bits beside its name), and not packed at a level as a save of the
/// whole model holds its embedding: what the host reads by rows, and what is packed lossless of it has the same bits.
pub(super) fn as_released(ck: &Checkpoint, it: &Item) -> bool {
    it.members.iter().filter(|m| *m != ZERO_ROWS).all(|m| {
        let packed = ck.get(&format!("{}.glyd_data", m.trim_end_matches(".weight"))).is_some();
        !packed && (ck.get(m).is_some() || crate::formats::q4_beside(ck, m).is_some())
    })
}

/// The matrices of a lowered description held on the host (an averaged n-gram embedding's tables are named by their lowering, `lower::latent_moe`): its embedding (`embed`, where it is not the head `lm`) as the kinds' `m.embed.table` says, and each
/// n-gram block's table as its kind says (`ngram`: the table's matrix and the kind's placement), unless `forced`.
pub(super) fn held(m: &crate::runtime::kinds::ModelDesc, embed: usize, lm: usize, ngram: &[(usize, TableAt)]) -> Vec<usize> {
    let at = |t: TableAt| forced().unwrap_or(t) == TableAt::Host;
    let e = (embed != lm && at(m.embed.table)).then_some(embed);
    e.into_iter().chain(ngram.iter().filter(|x| at(x.1)).map(|x| x.0)).collect()
}

/// The checkpoint's tensors the description of the config.json `c` (parsed once) holds on the host (`held`'s, by name): its embedding's, its n-gram tables' (with
/// the block scales of one stored in FP8). Empty for a config no description reads.
pub fn host_names(c: &crate::runtime::config::ModelConfig) -> Vec<String> {
    let Ok(d) = crate::runtime::describe::describe_config(c) else {
        return Vec::new();
    };
    let at = |t: TableAt| forced().unwrap_or(t) == TableAt::Host;
    let mut out: Vec<String> = Vec::new();
    // (where the plan has room for the embedding on the GPU it says so itself: `plan::sizing::with_embedding`)
    if d.head.is_some() && at(d.desc.embed.table) {
        out.push(d.embed.clone());
    }
    // (the per-layer inputs' table by token, Gemma 4's: the model's role `ple_embed`; on the GPU too where the plan has room for it)
    if d.desc.embed.per_layer.is_some_and(|p| p.own && at(p.table)) {
        out.extend(layer_names(&d));
    }
    // (an averaged n-gram embedding's tables, LongCat-Flash-Lite's: the model's role `ngram`)
    if d.desc.embed.ngram.is_some_and(|g| at(g.table)) {
        out.extend(mean_names(&d));
    }
    for (b, roles) in d.desc.blocks.iter().zip(&d.blocks) {
        if let Body::Ngram(n) = &b.body {
            if at(n.table) {
                let names: Vec<String> = roles.iter().filter(|(r, _)| r == "ngram").flat_map(|(_, s)| s.names()).collect();
                let scales: Vec<String> = names.iter().filter_map(|t| d.scales.get(t).cloned()).collect();
                out.extend(names.into_iter().chain(scales));
            }
        }
    }
    out
}

/// The n-gram blocks' tables of the description of the config.json `c` (parsed once), and its per-layer inputs' table by token, wherever they are held (with the block scales of one stored in FP8): a
/// token reads a few rows of each, not the table (the planner's count of the parameters a token reads, `plan::Shape::tables`). Empty for a config no
/// description reads.
pub fn ngram_names(c: &crate::runtime::config::ModelConfig) -> Vec<String> {
    let Ok(d) = crate::runtime::describe::describe_config(c) else {
        return Vec::new();
    };
    let names: Vec<String> = d
        .desc
        .blocks
        .iter()
        .zip(&d.blocks)
        .filter(|(b, _)| matches!(b.body, Body::Ngram(_)))
        .flat_map(|(_, roles)| roles.iter().filter(|(r, _)| r == "ngram").flat_map(|(_, s)| s.names()))
        .collect();
    let scales: Vec<String> = names.iter().filter_map(|t| d.scales.get(t).cloned()).collect();
    let mean = if d.desc.embed.ngram.is_some() { mean_names(&d) } else { Vec::new() };
    let layered = if d.desc.embed.per_layer.is_some_and(|p| p.own) { layer_names(&d) } else { Vec::new() };
    names.into_iter().chain(scales).chain(mean).chain(layered).collect()
}

/// The table by token of a description's per-layer inputs (`kinds::PerLayerIn::own`: the model's role `ple_embed`), by name.
pub(crate) fn layer_names(d: &crate::runtime::describe::Described) -> Vec<String> {
    d.extra.iter().filter(|(r, _)| r == "ple_embed").flat_map(|(_, s)| s.names()).collect()
}

/// The tables of a description's averaged n-gram embedding (`kinds::NgramMean`: the model's role `ngram`), by name.
fn mean_names(d: &crate::runtime::describe::Described) -> Vec<String> {
    d.extra.iter().filter(|(r, _)| r == "ngram").flat_map(|(_, s)| s.names()).collect()
}

/// The tables of the model whose config.json is `config` that the host reads by rows (`host_names`), in `table` at the bytes `stored` says of each: a GGUF's own, where its rows are read in the file. Every other
/// tensor, and one `stored` says nothing of, stays at the bytes it is held in.
pub fn as_stored(table: &mut crate::sizes::Table, config: &str, stored: &dyn Fn(&str) -> Option<u64>) {
    let Ok(c) = crate::runtime::config::ModelConfig::parse(config) else { return };
    let names: std::collections::HashSet<String> = host_names(&c).into_iter().collect();
    for r in table.rows.iter_mut().filter(|r| names.contains(&r.name)) {
        r.bytes = stored(&r.name).unwrap_or(r.bytes);
    }
}

/// The tensors of `table` the GPUs hold (the planner's table less the tables the description of `c` holds on the host, `host_names`, in either stored
/// form: a table at 4 bits stands for its bf16 name, `formats::stands_for`), and the bytes of those in the computer's memory as stored: the checkpoint's
/// files mapped, the page cache's.
pub fn off_gpu(table: &crate::sizes::Table, c: &crate::runtime::config::ModelConfig) -> (crate::sizes::Table, u64) {
    let names: std::collections::HashSet<String> = host_names(c).into_iter().collect();
    let (host, gpu): (Vec<_>, Vec<_>) = table.rows.iter().cloned().partition(|r| names.contains(crate::formats::stands_for(&r.name).as_ref()));
    (crate::sizes::Table { rows: gpu }, host.iter().map(|r| r.bytes).sum())
}

/// A table read by rows on the host: each member's rows in its file mapped (`Piece`), zeros past them (an item padded with zero rows). A member is stored as
/// the description names it (bf16 rows, or FP8 E4M3 rows with their E8M0 scales beside them, `X.scale` [rows / its blocks' rows, cols / their columns]), or at
/// 4 bits beside that name (`formats::q4_beside`: `X.q4` for `X.weight`, a row its bf16 scale and its NF4 codes), whose rows are decoded as they are gathered
/// (`formats::nf4_row`; an FP8 row as `glyd_gpu::fp8::dequant` decodes it, the GPU's load's arithmetic): the rows staged are bf16 either way, `row_bytes` each.
pub struct HostTable {
    pieces: Vec<Piece>,
    held: usize,
    pub rows: usize,
    pub row_bytes: usize,
}

/// A member of a table on the host: its mapping, the offset of its first row, the table's row it begins at, its bytes a row as stored and its form.
struct Piece {
    map: Arc<Mapping>,
    off: usize,
    at: usize,
    stride: usize,
    form: Form,
    held: Arc<HeldPart>,
}

/// How a member's rows are stored: bf16 as read, at 4 bits (`formats::nf4_row`), or FP8 with its block scales' tensor (its mapping and offset, the blocks' rows
/// and columns, a row of scales' bytes), or a GGUF's rows as the file stores them, ggml's type (src/gguf_served.rs).
enum Form {
    Bf16,
    Q4,
    Gguf(u32),
    Fp8 { map: Arc<Mapping>, off: usize, block: [usize; 2], stride: usize, held: Arc<HeldPart> },
}

impl Form {
    /// A row's bytes as stored `q` (and its row of scales `sc`, an FP8 row's) into `o` as bf16; false where a value of it is not finite.
    fn row(&self, q: &[u8], sc: &[u8], o: &mut [u8]) -> bool {
        match self {
            Form::Bf16 => o.copy_from_slice(q),
            Form::Q4 => crate::formats::nf4_row(q, o),
            Form::Gguf(ty) => crate::gguf_served::row_in_bf16(*ty, q, o),
            Form::Fp8 { block, .. } => {
                let s: Vec<f32> = sc.iter().map(|&b| crate::formats::e8m0(b)).collect();
                let mut w = vec![0u16; q.len()];
                let finite = glyd_gpu::fp8::dequant(q, &s, 1, q.len(), [1, block[1]], &mut w).is_ok();
                o.iter_mut().zip(w.iter().flat_map(|x| x.to_le_bytes())).for_each(|(o, b)| *o = b);
                return finite;
            }
        }
        true
    }
}

impl HostTable {
    /// The table whose rows are those of the checkpoint's tensors `members`, one after another, each of `cols` values (a backend's with no packs of its own
    /// beside it: Metal's).
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn of(ck: &Checkpoint, members: Vec<String>, cols: usize) -> Result<HostTable> {
        let rows_of = |m: &String| ck.get(crate::formats::q4_beside(ck, m).as_deref().unwrap_or(m)).and_then(|(_, t)| t.shape.first().copied());
        let rows = members.iter().map(|m| rows_of(m).unwrap_or(0) as usize).sum();
        Self::open(ck, &Item { members, rows, cols }, &mut HashMap::new())
    }

    /// Item `it` of `ck` (its members matrices of its columns, stacked: each bf16, or at 4 bits beside its name), the files mapped through `maps` (one mapping
    /// a file), their bytes read at random.
    pub(super) fn open(ck: &Checkpoint, it: &Item, maps: &mut HashMap<PathBuf, Arc<Mapping>>) -> Result<HostTable> {
        let row_bytes = it.cols * 2;
        let (mut pieces, mut at) = (Vec::new(), 0usize);
        for (i, m) in it.members.iter().enumerate() {
            if m == ZERO_ROWS {
                if i + 1 != it.members.len() {
                    return err(format!("{}: zero rows before its last member", it.members.join(" + ")));
                }
                continue;
            }
            let q4 = crate::formats::q4_beside(ck, m);
            let name = q4.as_deref().unwrap_or(m);
            let (f, t) = ck.get(name).ok_or_else(|| Error(format!("{}: no tensor {m}", ck.dir.display())))?;
            let mut mapped = |path: &PathBuf| -> Result<Arc<Mapping>> {
                Ok(match maps.get(path) {
                    Some(x) => x.clone(),
                    None => {
                        let x = Arc::new(Mapping::open_rows(path)?);
                        maps.insert(path.clone(), x.clone());
                        x
                    }
                })
            };
            let rows = t.shape[0] as usize;
            let two = t.shape.len() == 2 && t.shape[1] as usize == it.cols;
            // (a GGUF read in place has no such file: the table's rows where they are in the GGUF, or, stored in another order there, made whole in memory)
            if safetensors::away(&f.path).is_some() && t.dtype == "BF16" && two {
                let (map, path, off, stride, form, here) = match crate::gguf_served::rows_at(&f.path, name) {
                    Some(r) => (mapped(&r.path)?, r.path, r.off, r.stride, Form::Gguf(r.ty), false),
                    None => {
                        let (map, off, _) = Mapping::tensor(&mut Default::default(), f, t)?;
                        (map, f.path.clone(), off, row_bytes, Form::Bf16, true)
                    }
                };
                if off + rows * stride > map.len {
                    return err(format!("{name}: past the end of {}", path.display()));
                }
                if !here {
                    map.random(off, rows * stride);
                }
                let locked = here || map.lock_range(off, rows * stride, &format!("the table {name}"));
                let held = HeldPart::new(&map, &path, off, rows * stride, locked);
                pieces.push(Piece { map, off, at, stride, form, held });
                at += rows;
                continue;
            }
            let (stride, form) = match &q4 {
                Some(_) => (
                    crate::formats::q4_row_bytes(&t.dtype, &t.shape, it.cols).ok_or_else(|| {
                        Error(format!("{name}: {} {:?}, where a table of {} columns at 4 bits is U8 [rows, {}]", t.dtype, t.shape, it.cols, 2 + it.cols / 2))
                    })?,
                    Form::Q4,
                ),
                None if t.dtype == "BF16" && two => (row_bytes, Form::Bf16),
                // (FP8 rows with their E8M0 block scales beside them, `X.scale`: a row's scales are its block row's)
                None if t.dtype == "F8_E4M3" && two => {
                    let sn = m.strip_suffix(".weight").map(|b| format!("{b}.scale")).unwrap_or_default();
                    let (sf, st) = ck.get(&sn).ok_or_else(|| Error(format!("{m}: FP8 rows with no scales {sn} beside them")))?;
                    let block = crate::formats::scale_block(rows, it.cols, &st.shape).filter(|_| st.dtype == "F8_E8M0").ok_or_else(|| {
                        Error(format!(
                            "{sn}: {} {:?}, where E8M0 scales of blocks of 1, 32 or 128 of a {rows} x {} table are read",
                            st.dtype, st.shape, it.cols
                        ))
                    })?;
                    let (sm, soff, sstride) = (mapped(&sf.path)?, st.offset as usize, it.cols.div_ceil(block[1]));
                    if soff + rows.div_ceil(block[0]) * sstride > sm.len {
                        return err(format!("{sn}: past the end of {}", sf.path.display()));
                    }
                    let bytes = rows.div_ceil(block[0]) * sstride;
                    sm.random(soff, bytes);
                    let locked = sm.lock_range(soff, bytes, &format!("the scales of the table {name}"));
                    let held = HeldPart::new(&sm, &sf.path, soff, bytes, locked);
                    (it.cols, Form::Fp8 { map: sm, off: soff, block, stride: sstride, held })
                }
                None => return err(format!("{m}: {} {:?}, where a bf16 or FP8 table of {} columns is read by rows on the host", t.dtype, t.shape, it.cols)),
            };
            let map = mapped(&f.path)?;
            let off = t.offset as usize;
            if off + rows * stride > map.len {
                return err(format!("{name}: past the end of {}", f.path.display()));
            }
            map.random(off, rows * stride);
            // (the host tier's: locked in RAM where the load mode locks it, src/load_mode.rs)
            let locked = map.lock_range(off, rows * stride, &format!("the table {name}"));
            let held = HeldPart::new(&map, &f.path, off, rows * stride, locked);
            pieces.push(Piece { map, off, at, stride, form, held });
            at += rows;
        }
        if pieces.is_empty() || at > it.rows {
            return err(format!("{}: {at} rows, where the table has {}", it.members.join(" + "), it.rows));
        }
        Ok(HostTable { pieces, held: at, rows: it.rows, row_bytes })
    }

    /// Row `r` as mapped (as stored), its member's form and its row there; None past the members' rows (a zero row).
    fn row(&self, r: usize) -> Option<(&[u8], &Form, usize)> {
        if r >= self.held {
            return None;
        }
        let p = &self.pieces[self.pieces.partition_point(|p| p.at <= r) - 1];
        // SAFETY: inside the mapping (checked at `open`), read-only, alive with `self`.
        Some((unsafe { std::slice::from_raw_parts((p.map.ptr as *const u8).add(p.off + (r - p.at) * p.stride), p.stride) }, &p.form, r - p.at))
    }

    /// The system asked to read row `r` (and its row of scales, where it has one) into memory, not waited for: many asked for together are read together, where
    /// touching them one after another waits for the disk once a row.
    fn ahead(&self, r: usize) {
        if r >= self.held {
            return;
        }
        let p = &self.pieces[self.pieces.partition_point(|p| p.at <= r) - 1];
        p.map.will_need(p.off + (r - p.at) * p.stride, p.stride);
        if let Form::Fp8 { map, off, block, stride, .. } = &p.form {
            map.will_need(off + (r - p.at) / block[0] * stride, *stride);
        }
    }

    /// Row `r` into `o`, bf16, where the blocks of the files it lies in are held in memory (src/dynamic/held.rs): whether every value of it is finite.
    fn in_memory(&self, r: usize, o: &mut [u8]) -> Option<bool> {
        if r >= self.held {
            o.fill(0);
            return Some(true);
        }
        let p = &self.pieces[self.pieces.partition_point(|p| p.at <= r) - 1];
        let q = p.held.bytes((r - p.at) * p.stride, p.stride)?;
        let sc = match &p.form {
            Form::Fp8 { block, stride, held, .. } => held.bytes((r - p.at) / block[0] * stride, *stride)?,
            _ => &[],
        };
        Some(p.form.row(q, sc, o))
    }

    /// Row `r` into `o`, bf16, where it (and its row of scales, where it has one) is in memory now, held there or not (`Mapping::read_now`), or, to `wait` for,
    /// wherever it is (`Mapping::read_waiting`): whether every value of it is finite; None where it was not read.
    fn read(&self, r: usize, o: &mut [u8], wait: bool) -> Option<bool> {
        if let Some(finite) = self.in_memory(r, o) {
            return Some(finite);
        }
        let p = &self.pieces[self.pieces.partition_point(|p| p.at <= r) - 1];
        let at = p.off + (r - p.at) * p.stride;
        let read = |map: &Mapping, at: usize, o: &mut [u8]| if wait { map.read_waiting(at, o) } else { map.read_now(at, o) };
        if let Form::Bf16 = p.form {
            return read(&p.map, at, o).then_some(true);
        }
        let mut q = vec![0u8; p.stride];
        let mut sc = Vec::new();
        let mut there = read(&p.map, at, &mut q);
        if let Form::Fp8 { map, off, block, stride, .. } = &p.form {
            sc.resize(*stride, 0u8);
            there = there && read(map, off + (r - p.at) / block[0] * stride, &mut sc);
        }
        there.then(|| p.form.row(&q, &sc, o))
    }

    /// Rows `ids` one after another into `out`, bf16 (a stored form decoded). An FP8 row a value of which is not finite (a NaN byte or scale, a product past
    /// bf16's range) is refused, as the GPU's load refuses the table.
    pub(crate) fn gather(&self, ids: &[u64], out: &mut [u8]) -> Result<()> {
        if let Some(&r) = ids.iter().find(|&&r| r as usize >= self.rows) {
            return err(format!("row {r} of a table of {}", self.rows));
        }
        let rb = self.row_bytes;
        let bad = std::sync::atomic::AtomicU64::new(u64::MAX);
        let note = |i: usize, finite: bool| {
            if !finite {
                bad.fetch_min(ids[i], Ordering::Relaxed);
            }
        };
        // (a step's few rows held in memory cost less to copy than threads to start: this thread copies the first HELD_ALONE bytes of them, up to a row that is not held.
        // Where all of those are held the others are taken to be, a prompt's thousands, and a thread is started for every HELD_EACH bytes)
        let out = &mut out[..ids.len() * rb];
        let (alone, mut first) = (HELD_ALONE.div_ceil(rb), 0);
        for (i, o) in out.chunks_mut(rb).take(alone).enumerate() {
            let Some(finite) = self.in_memory(ids[i] as usize, o) else { break };
            note(i, finite);
            first = i + 1;
        }
        let ids = &ids[first..];
        let now = |i: usize, o: &mut [u8]| match self.read(ids[i] as usize, o, false) {
            Some(finite) => {
                note(first + i, finite);
                true
            }
            None => {
                self.ahead(ids[i] as usize);
                false
            }
        };
        let each = if first == alone { HELD_EACH.div_ceil(rb) } else { DISK_EACH };
        fill(&mut out[first * rb..], rb, each, now, |i, o| {
            // (a row the disk has just read, by a read again: `Mapping::read_waiting`; through the mapping where there are no such reads)
            if let Some(finite) = self.read(ids[i] as usize, o, true) {
                return note(first + i, finite);
            }
            match self.row(ids[i] as usize) {
                Some((q, form, at)) => {
                    let sc = match form {
                        // SAFETY: the row's block row of scales, inside the scales' mapping (checked at `open`), read-only.
                        Form::Fp8 { map, off, block, stride, .. } => unsafe {
                            std::slice::from_raw_parts((map.ptr as *const u8).add(off + at / block[0] * stride), *stride)
                        },
                        _ => &[],
                    };
                    note(first + i, form.row(q, sc, o));
                }
                None => o.fill(0),
            }
        });
        match bad.load(Ordering::Relaxed) {
            u64::MAX => Ok(()),
            r => err(format!("row {r} of a table in FP8: a value that is not finite")),
        }
    }
}

/// The bytes of a gathering that its own thread copies where they are held in memory (`HostTable::gather`), more than a decode step's of 16 sequences, and the bytes of the
/// others that a thread is started for.
const HELD_ALONE: usize = 128 << 10;
const HELD_EACH: usize = 512 << 10;

/// The rows that may have to come from the disk that a thread is started for.
const DISK_EACH: usize = 64;

/// `out` (items of `size` bytes) filled, by several threads where the items are many: each thread first has `now(i, item i)` fill those of its items whose bytes
/// are in memory, which asks for the others and says false, and then `f(i, item i)` the others, which waits for the disk. A row of a mapped table that is not in
/// the page cache is a read from the disk, and all of a pass's asked for before the first is waited for keep the disk busy; a decode step of 16 sequences reads
/// 256 rows of such a table, a prompt's pass tens of thousands.
///
/// A thread for every `each` items, and as many as the machine runs at once, no more: it is the asking that puts the reads side by side, not a thread waiting for each, and threads past the
/// processor's only take each other's time (measured with rows in the page cache: 128 threads take longer than 16 on a server of 16 cores).
fn fill(out: &mut [u8], size: usize, each: usize, now: impl Fn(usize, &mut [u8]) -> bool + Sync, f: impl Fn(usize, &mut [u8]) + Sync) {
    // (asked once: on Linux each asking reads the control group's files again, which takes longer than a step's few rows from memory)
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = out.len() / size.max(1);
    let threads = (n / each).clamp(1, *CORES.get_or_init(|| std::thread::available_parallelism().map_or(8, |c| c.get())));
    let part = |first: usize, part: &mut [u8]| {
        let late: Vec<usize> = part.chunks_mut(size).enumerate().filter_map(|(i, o)| (!now(first + i, o)).then_some(i)).collect();
        late.into_iter().for_each(|i| f(first + i, &mut part[i * size..(i + 1) * size]));
    };
    if threads == 1 {
        return part(0, out);
    }
    let per = n.div_ceil(threads);
    std::thread::scope(|sc| {
        for (k, o) in out.chunks_mut(per * size).enumerate() {
            let part = &part;
            sc.spawn(move || part(k * per, o));
        }
    });
}

/// Each sequence's rows of a pass (its first row, its rows' ids of the table, `per` a row) with those that follow on from the ones before them joined, so that a
/// step's sequences are gathered together.
fn joined(parts: impl Iterator<Item = (usize, Vec<u64>)>, per: usize) -> Vec<(usize, Vec<u64>)> {
    let mut out: Vec<(usize, Vec<u64>)> = Vec::new();
    for (row0, ids) in parts {
        match out.last_mut() {
            Some((first, run)) if *first * per + run.len() == row0 * per => run.extend(ids),
            _ => out.push((row0, ids)),
        }
    }
    out
}

/// The table rows of `tokens`, n rows of one sequence, as kernels/qwen4x.cu's `qx_ngram_rows` reads them (`x`'s order, segments and end token): each row's
/// order positions p the token p places back (each its compressed vocabulary's id where `map` is given), the pass's or, before its first row, the sequence's
/// last ids (`hist`: each + 1, oldest first, 0 none: the pad, the end token's id); past an end token inside a segment the end token; each order's hash the
/// multipliers' XOR of them, mod each of its `per` tables' sizes at their offsets.
pub(super) fn ngram_ids(x: &NgramRows, tokens: &[u32], hist: &[i32], mult: &[u64], sizes: &[u64], offsets: &[u64], map: Option<&[i32]>) -> Vec<u64> {
    let id = |t: u32| map.map_or(t, |m| m[t as usize] as u32);
    let (eos, pad) = (x.eos, id(x.eos));
    let mut out = Vec::with_capacity(tokens.len() * sizes.len());
    for t in 0..tokens.len() {
        let (mut cut, mut m, mut mixed) = (false, 0u64, [0u64; 4]);
        for p in 0..x.order {
            let v = if cut {
                eos
            } else if p <= t {
                id(tokens[t - p])
            } else {
                // (hist[order - 2] is one back from the pass's first row)
                let k = (x.order - 1).checked_sub(p - t);
                k.and_then(|k| hist.get(k).copied()).filter(|&h| h > 0).map_or(pad, |h| (h - 1) as u32)
            };
            cut |= p > 0 && x.segments && v == eos;
            m ^= (v as u64).wrapping_mul(mult[p]);
            mixed[p] = m;
        }
        // (the int64 remainder of the divisor's sign, as the reference's: the unsigned one where the products are below 2^63, `qx_ngram_mod`)
        out.extend((0..sizes.len()).map(|h| (mixed[h / x.per + 1] as i64).rem_euclid(sizes[h] as i64) as u64 + offsets[h]));
    }
    out
}

/// The table rows of `tokens`, n rows of one sequence, of the averaged n-gram embedding (`NgramRows::mean`, `kinds::NgramMean`): each row's ids as the CPU
/// reference makes them (`reference::ngram::mean_ids`) from the tokens before it, the pass's and before its first row the sequence's last (`hist`: each +
/// 1, oldest first, 0 none, which the walk back ends at as it does at the sequence's start).
pub(super) fn mean_row_ids(g: &crate::runtime::kinds::NgramMean, tokens: &[u32], hist: &[i32]) -> Vec<u64> {
    let mut seq: Vec<u32> = hist.iter().rev().take_while(|&&h| h > 0).map(|&h| (h - 1) as u32).collect();
    seq.reverse();
    let mut out = Vec::with_capacity(tokens.len() * g.tables());
    for &t in tokens {
        out.extend(crate::runtime::reference::ngram::mean_ids(g, &seq, t));
        seq.push(t);
    }
    out
}

/// What a stage reads of its tables on the host each pass: the embedding's rows (a chunk's, pinned) where it holds the embedding there, the per-layer inputs' where
/// it holds their table there, and each n-gram block's whose table is there (`Staged`).
pub(super) struct Hosted {
    embed: Option<Pinned>,
    layered: Option<Pinned>,
    ngram: Vec<Staged>,
    /// The tokens of the pass whose blocks' rows are gathered by their operations (`Staged::owed`).
    tokens: RefCell<Vec<u32>>,
    /// A check's: every pass's rows gathered before its first launch, and how often a block's were by its operation since the count was set to none.
    #[cfg(feature = "dev")]
    first: Cell<bool>,
    #[cfg(feature = "dev")]
    late: Cell<usize>,
}

/// When the rows the host stages for a pass from its tokens are gathered (`Dyn::embed_for`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Gather {
    /// Before the pass's first launch: its operations are a graph launched whole, or the caller runs them by itself.
    First,
    /// By the operation that copies them up (`Dyn::ngram_rows_host`): the operations before it are queued by then and the GPU runs them meanwhile, where it stood still while a prompt's thousands
    /// of rows were gathered. For a pass that `Dyn::forward` launches next.
    AtItsOperation,
    /// Not at all: a pass none of whose operations reads them.
    Never,
}

/// An n-gram block's rows from its table on the host: its operation, the hash's numbers (the checkpoint's int64 tensors), its compressed vocabulary where it has
/// one, the pass's rows (a chunk's, pinned) and the last tokens of each of its sequences (as many sequences as rows at most, pinned).
struct Staged {
    op: NgramRows,
    mult: Vec<u64>,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    map: Option<Vec<i32>>,
    rows: Pinned,
    last: Pinned,
    /// The pass's rows are still to be gathered, by the operation that copies them up.
    owed: Cell<bool>,
}

impl Hosted {
    /// The pinned rows of part `p`'s tables on the host for stage `layers` (and the embedding's where the part holds it: the first stage, and the last where it
    /// drafts with a head of the model, which reads the next token's row), passes of up to `chunk` rows; None where it holds none there.
    pub(super) fn new(p: &Part, layers: (usize, usize), chunk: usize) -> Result<Option<Hosted>> {
        let embed = p.host_table(p.d.embed).map(|t| Pinned::new(chunk * t.row_bytes)).transpose()?;
        let layered = p.d.layer_table().and_then(|k| p.host_table(k)).map(|t| Pinned::new(chunk * t.row_bytes)).transpose()?;
        let mut ngram = Vec::new();
        for op in p.d.layers[layers.0..layers.1].iter().flatten() {
            let Op::NgramRows(x) = op else { continue };
            let Some(t) = p.host_table(x.table) else { continue };
            // (the averaged embedding's: its tables' sizes and offsets the kind's, no multiplier and no tensor read)
            if let Some(g) = &x.mean {
                let (sizes, offsets) = crate::runtime::reference::ngram::mean_tables(g);
                let radix = g.radix >= 1 << 31 || sizes.iter().any(|&s| s >= 1 << 31);
                if (g.order, g.splits, g.tables() * x.row * 2) != (x.order, x.per, sizes.len() * t.row_bytes) || !(2..=MEAN_ORDERS).contains(&g.order) || radix
                {
                    return err(format!(
                        "an averaged n-gram embedding of {g:?} read as order {} with {} tables an order of rows of {} values, where its orders are 2 to \
                         {MEAN_ORDERS}, its radix and its tables below 2^31",
                        x.order, x.per, x.row
                    ));
                }
                let row = sizes.len() * t.row_bytes;
                let last = Pinned::new(chunk * (x.order - 1) * 4)?;
                let rows = Pinned::new(chunk * row)?;
                ngram.push(Staged { op: *x, mult: Vec::new(), sizes, offsets, map: None, rows, last, owed: Cell::new(false) });
                continue;
            }
            let read = |i: usize| -> Result<Vec<u64>> {
                let b = &p.small[x.hash[i]];
                let mut v = vec![0u64; b.bytes / 8];
                b.read(0, &mut v)?;
                Ok(v)
            };
            let (mult, sizes, offsets) = (read(0)?, read(1)?, read(2)?);
            let heads = (x.order - 1) * x.per;
            if !(2..=4).contains(&x.order) || mult.len() < x.order || sizes.len() < heads || offsets.len() < heads || sizes[..heads].contains(&0) {
                return err(format!(
                    "an n-gram block of order {}'s hash of {} multipliers, {} sizes and {} offsets, where {heads} tables are read",
                    x.order,
                    mult.len(),
                    sizes.len(),
                    offsets.len()
                ));
            }
            let map = match x.map {
                Some(m) => {
                    let b = &p.small[m];
                    let mut v = vec![0i32; b.bytes / 4];
                    b.read(0, &mut v)?;
                    Some(v)
                }
                None => None,
            };
            let (row, offsets) = (heads * t.row_bytes, offsets[..heads].to_vec());
            let last = Pinned::new(chunk * (x.order - 1) * 4)?;
            let rows = Pinned::new(chunk * row)?;
            ngram.push(Staged { op: *x, mult, sizes: sizes[..heads].to_vec(), offsets, map, rows, last, owed: Cell::new(false) });
        }
        Ok((embed.is_some() || layered.is_some() || !ngram.is_empty()).then_some(Hosted {
            embed,
            layered,
            ngram,
            tokens: RefCell::default(),
            #[cfg(feature = "dev")]
            first: Cell::new(false),
            #[cfg(feature = "dev")]
            late: Cell::new(0),
        }))
    }
}

impl Part {
    /// Matrix `k`'s table where it is held on the host.
    pub(super) fn host_table(&self, k: usize) -> Option<&HostTable> {
        self.host.iter().find(|x| x.0 == k).map(|x| &x.1)
    }
}

impl Dyn {
    /// Whether the per-layer inputs' table is on the host, for checks.
    #[cfg(feature = "dev")]
    pub(crate) fn table_on_host(&self) -> bool {
        self.hosted.as_ref().is_some_and(|h| h.layered.is_some())
    }

    /// Whether this stage reads a table on the host (its rows need each pass's tokens on the host: no step is launched before the tokens it reads are there).
    pub(super) fn reads_host_tables(&self) -> bool {
        self.hosted.is_some()
    }

    /// The tokens' embedding rows from its table on the host into X (`tokens` in a chunk's rows): gathered into the pinned rows, copied up on the stream, which
    /// the pinned rows are read by before the next pass writes them (waited for by `ngram_last`); false where the embedding is the GPU's.
    pub(super) unsafe fn embed_host(&self, tokens: &[u32]) -> Result<bool> {
        let (Some(t), Some(rows)) = (self.big.host_table(self.big.d.embed), self.hosted.as_ref().and_then(|h| h.embed.as_ref())) else { return Ok(false) };
        self.rows_host("the embedding", t, rows, tokens, super::Slot::X)
    }

    /// The tokens' rows of the per-layer inputs' table (`ModelDesc::layer_table`) from the host into In, where every layer's operation reads its part
    /// (`Op::LayerInput`): as `embed_host`; false where the table is the GPU's, or the model has none.
    pub(super) unsafe fn layered_host(&self, tokens: &[u32]) -> Result<bool> {
        let Some(k) = self.big.d.layer_table() else { return Ok(false) };
        let (Some(t), Some(rows)) = (self.big.host_table(k), self.hosted.as_ref().and_then(|h| h.layered.as_ref())) else { return Ok(false) };
        self.rows_host("the per-layer inputs' table", t, rows, tokens, super::Slot::In)
    }

    /// The rows `tokens` of the table `t` gathered into the pinned `rows` and copied up into the slot `to` on the stream; true.
    unsafe fn rows_host(&self, what: &str, t: &HostTable, rows: &Pinned, tokens: &[u32], to: super::Slot) -> Result<bool> {
        let bytes = tokens.len() * t.row_bytes;
        if bytes > rows.bytes {
            return err(format!("{} rows of {what}, where a pass stages {}", tokens.len(), rows.bytes / t.row_bytes));
        }
        let ids: Vec<u64> = tokens.iter().map(|&x| x as u64).collect();
        t.gather(&ids, std::slice::from_raw_parts_mut(rows.ptr as *mut u8, bytes))?;
        copy_h2d_async(self.big.slot(to), rows.ptr, bytes, self.dev.stream)?;
        Ok(true)
    }

    /// The rows of `n` tokens whose ids are at `ids` on the GPU (int64), from the tables the GPU holds, on the stream: the embedding's into X, and those of the per-layer
    /// inputs' table into In where the model has one. For a step launched before the host has its tokens; a model with either table on the host launches none (`reads_host_tables`).
    ///
    /// # Safety
    /// `ids` holds n tokens on the device, written before on the stream; a pass holds n rows.
    pub(super) unsafe fn rows_by_ids(&self, embed: &crate::ffi::Pack, ids: u64, n: usize) -> Result<()> {
        self.lib.rows(embed, ids, n as i64, self.big.slot(super::Slot::X), self.dev.stream)?;
        self.layered_by_ids(ids, n)
    }

    /// `rows_by_ids` of the per-layer inputs' table alone; nothing where the model has none or the host holds it.
    ///
    /// # Safety
    /// As `rows_by_ids`.
    pub(super) unsafe fn layered_by_ids(&self, ids: u64, n: usize) -> Result<()> {
        let Some(k) = self.big.d.layer_table().filter(|&k| self.big.host_table(k).is_none()) else { return Ok(()) };
        let Some(t) = self.big.mats[k].packed_opt().map(|p| p.pack) else { return err("the per-layer inputs' table is not packed") };
        self.lib.rows(&t, ids, n as i64, self.big.slot(super::Slot::In), self.dev.stream)
    }

    /// The pass's n-gram rows from their tables on the host (`tokens`: the pass's, each sequence's rows in a pass of several), staged in pinned memory for the
    /// blocks' operations (`ngram_rows_host`): each sequence's last tokens read back from its state (the passes before it waited for), its rows' ids, the rows of
    /// all the sequences gathered together, so that a step of many waits for the disk once and not a sequence after another.
    pub(super) fn stage_ngram(&self, tokens: &[u32]) -> Result<()> {
        self.ngram_last(tokens)?;
        self.ngram_gather(tokens)
    }

    /// A pass's sequences as its n-gram rows are staged: each one's first row, its rows and its part of the pass, for where its recurrent states and the rows beside them are (None: the
    /// selected sequence's own states).
    fn ngram_seqs(&self, n: usize) -> Vec<(usize, usize, Option<&super::rows::Part>)> {
        if self.parts.is_empty() {
            return vec![(0, n, None)];
        }
        let mut seqs: Vec<(usize, usize, Option<&super::rows::Part>)> = Vec::new();
        for p in &self.parts {
            match seqs.last_mut() {
                // (a token guessed to follow the sequence's own is a part after it: its last tokens are the step's, which no state holds yet)
                Some((row0, n, Some(q))) if q.slot == p.slot && *row0 + *n == p.row0 => *n += p.rows,
                _ => seqs.push((p.row0, p.rows, Some(p))),
            }
        }
        seqs
    }

    /// `stage_ngram`'s waits for the stream, all of them: the passes before this one, which wrote the sequences' states and read the pinned rows (the embedding's too:
    /// `embed_host`), then each sequence's last tokens read back. Nothing is waited for where the stage reads no table on the host.
    pub(super) fn ngram_last(&self, tokens: &[u32]) -> Result<()> {
        let Some(h) = &self.hosted else { return Ok(()) };
        self.dev.sync()?;
        let seqs = self.ngram_seqs(tokens.len());
        for g in &h.ngram {
            // (what a pass that failed before its operation left)
            g.owed.set(false);
            let t = self.big.host_table(g.op.table).ok_or_else(|| Error("an n-gram block's table is not on the host".into()))?;
            let (per, k) = (g.sizes.len(), g.op.order - 1);
            let rb = per * t.row_bytes;
            if seqs.len() * k * 4 > g.last.bytes {
                return err(format!("a pass of {} sequences, where a pass stages the last tokens of {}", seqs.len(), g.last.bytes / (k * 4)));
            }
            for &(row0, n, _) in &seqs {
                if row0 + n > tokens.len() || (row0 + n) * rb > g.rows.bytes {
                    return err(format!("rows {row0}..{} of a pass of {} tokens, where a pass stages {}", row0 + n, tokens.len(), g.rows.bytes / rb));
                }
                if let Some(&t) = g.map.as_ref().and_then(|m| tokens[row0..row0 + n].iter().find(|&&t| t as usize >= m.len())) {
                    return err(format!("token {t}: the n-gram block's vocabulary map holds {}", g.map.as_ref().map_or(0, Vec::len)));
                }
            }
            // (every sequence's last tokens copied, then waited for once)
            for (i, &(_, _, part)) in seqs.iter().enumerate() {
                // (where its sequence holds rows beside its state, the last of them are in its ring: src/dynamic/held_rows.rs)
                let (at, word) =
                    part.map_or(((self.states[g.op.hist].ptr, 0), 0), |p| ((p.states[g.op.hist], p.to.as_ref().map_or(0, |r| r[g.op.hist])), p.word));
                let mut to = i * k;
                for (from, n) in super::held_rows::before(at, word, k, 4) {
                    // SAFETY: ints of the state's `order` - 1 and of its ring, read after the passes before it (synchronized above), to the sequence's place in the pinned
                    // room (checked above), which lives with the engine and is read once the copies are waited for.
                    unsafe { copy_d2h_async((g.last.ptr as *mut i32).add(to) as *mut _, from, n * 4, self.dev.stream)? };
                    to += n;
                }
            }
        }
        match h.ngram.is_empty() {
            true => Ok(()),
            false => self.dev.sync(),
        }
    }

    /// The rows and tokens staged for the last step written over with noise, once it has read them: of what a pass of the draft head that is given none of them must not change by a bit
    /// (`Dyn::embed_head`). The bytes written.
    #[cfg(feature = "dev")]
    pub(super) fn spoil_staged(&self) -> usize {
        let Some(h) = &self.hosted else { return 0 };
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut n = 0;
        for b in h.ngram.iter().flat_map(|g| [&g.rows, &g.last]) {
            // SAFETY: the pinned rooms of the step that has run: no copy queued reads or writes them until the next one stages its own.
            for w in unsafe { std::slice::from_raw_parts_mut(b.ptr as *mut u8, b.bytes) } {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *w = x as u8;
            }
            n += b.bytes;
        }
        n
    }

    /// `stage_ngram`'s rows, after `ngram_last` on the same tokens: their ids and the rows gathered; nothing waits for the stream.
    pub(super) fn ngram_gather(&self, tokens: &[u32]) -> Result<()> {
        let Some(h) = &self.hosted else { return Ok(()) };
        h.ngram.iter().try_for_each(|g| self.ngram_gather_of(g, tokens))
    }

    /// Those rows left to the operations that copy them up (`Gather::AtItsOperation`), after `ngram_last` on the same tokens. A development build's GLYD_ENGINE_GATHER_LATE=0 gathers them here, for the
    /// times before and after.
    pub(super) fn ngram_leave(&self, tokens: &[u32]) -> Result<()> {
        let Some(h) = &self.hosted else { return Ok(()) };
        #[cfg(feature = "dev")]
        if h.first.get() {
            return self.ngram_gather(tokens);
        }
        if crate::tune!("GLYD_ENGINE_GATHER_LATE").as_deref() == Some("0") {
            return self.ngram_gather(tokens);
        }
        if !h.ngram.is_empty() {
            let mut of = h.tokens.borrow_mut();
            of.clear();
            of.extend_from_slice(tokens);
        }
        h.ngram.iter().for_each(|g| g.owed.set(true));
        Ok(())
    }

    /// The pass's rows of block `g`: their ids from its `tokens` and its sequences' last ones, and the rows of all of them gathered.
    fn ngram_gather_of(&self, g: &Staged, tokens: &[u32]) -> Result<()> {
        let seqs = self.ngram_seqs(tokens.len());
        let t = self.big.host_table(g.op.table).ok_or_else(|| Error("an n-gram block's table is not on the host".into()))?;
        let (per, k) = (g.sizes.len(), g.op.order - 1);
        let rb = per * t.row_bytes;
        // SAFETY: the ints `ngram_last` copied for these sequences and waited for, no copy writing them now.
        let last = unsafe { std::slice::from_raw_parts(g.last.ptr as *const i32, seqs.len() * k) };
        let ids = seqs.iter().zip(last.chunks(k)).map(|(&(row0, n, _), hist)| {
            let tokens = &tokens[row0..row0 + n];
            let ids = match &g.op.mean {
                Some(m) => mean_row_ids(m, tokens, hist),
                None => ngram_ids(&g.op, tokens, hist, &g.mult, &g.sizes, &g.offsets, g.map.as_deref()),
            };
            (row0, ids)
        });
        for (row0, ids) in joined(ids, per) {
            // SAFETY: the pinned rows hold a chunk's (`ngram_last` checked); no copy reads them now: it waited for the passes before this one, and this one's are queued after its rows are here.
            t.gather(&ids, unsafe { std::slice::from_raw_parts_mut((g.rows.ptr as *mut u8).add(row0 * rb), ids.len() * t.row_bytes) })?;
        }
        Ok(())
    }

    /// How a check has the passes' rows gathered from here on: all before the pass's first launch, or as they are. How often a block's were gathered by its operation since the last asking; None
    /// where no n-gram block's table is on the host.
    #[cfg(feature = "dev")]
    pub(crate) fn gather_first(&self, first: bool) -> Option<usize> {
        let h = self.hosted.as_ref().filter(|h| !h.ngram.is_empty())?;
        h.first.set(first);
        Some(h.late.take())
    }

    /// `Op::NgramRows` of a table on the host on n rows of one sequence, or on a step's first n rows that decode (`ngram_rows_lead`: outside a sequence's own
    /// operation the rows from the pass's first): their staged rows (`stage_ngram`) copied into `e`; false where its table is the GPU's. Rows still to be gathered are
    /// here, all of the pass's by the first of its launches of the block.
    pub(super) unsafe fn ngram_rows_host(&self, x: &NgramRows, e: u64, n: usize) -> Result<bool> {
        let Some(h) = &self.hosted else { return Ok(false) };
        let Some(g) = h.ngram.iter().find(|g| g.op.table == x.table) else { return Ok(false) };
        if g.owed.replace(false) {
            #[cfg(feature = "dev")]
            h.late.set(h.late.get() + 1);
            // (development: GLYD_ENGINE_GATHER_LATE=unread, a planted mistake: the rows are those of the pass before)
            if crate::tune!("GLYD_ENGINE_GATHER_LATE").as_deref() != Some("unread") {
                self.ngram_gather_of(g, &h.tokens.borrow())?;
            }
        }
        let rb = g.sizes.len() * x.row * 2;
        copy_h2d_async(e, (g.rows.ptr as *const u8).add(self.rows_before(rb / 2) as usize) as *const _, n * rb, self.dev.stream)?;
        Ok(true)
    }
}

/// Whether `d`'s matrix `k` is a table it holds on the host.
pub(super) fn on_host(d: &ModelDesc, k: usize) -> bool {
    d.host.contains(&k)
}

/// `tablerows DIR OUT [--tokens N] [--seed S]` (development): the rows the host stages for each n-gram block of the model in DIR (its description's roles; a
/// table at 4 bits decoded as it is gathered) for one sequence of N tokens (4,000 by default) from its start: random ids of its vocabulary from the seed, the
/// end token every 97th (the segments cut), the hash's ids as a pass from the sequence's start reads them (`ngram_ids`, no tokens before it) and the rows
/// gathered (`HostTable::gather`), each block's after the other, written to OUT (bf16); the tokens to OUT.tokens (u32, little-endian), for another engine to
/// stage the same rows from. A block of a compressed vocabulary (Engram's) is refused: its map is the tokenizer's.
#[cfg(feature = "dev")]
pub fn rows_cmd(a: &crate::args::Args) -> Result<()> {
    use crate::runtime::describe::Source;
    use crate::runtime::kinds::NgramForm;
    let (dir, out) = (std::path::Path::new(a.need(1, "DIR")?), std::path::Path::new(a.need(2, "OUT")?));
    let (n, mut r): (usize, u64) = (a.num("tokens", 4000usize)?, a.num("seed", 5u64)?.max(1));
    let (d, _) = crate::runtime::describe::describe_dir(dir)?;
    let ck = Checkpoint::open(dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    let i64s = |name: &str| -> Result<Vec<u64>> {
        let b = ck.read(name).map_err(|e| Error(format!("{name}: {e}")))?;
        Ok(b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default())).collect())
    };
    let (mut rows, mut blocks, mut maps) = (Vec::new(), 0usize, HashMap::new());
    let mut tokens = Vec::new();
    for (b, roles) in d.desc.blocks.iter().zip(&d.blocks) {
        let Body::Ngram(g) = &b.body else { continue };
        if g.form != NgramForm::Segmented {
            return err(format!("an n-gram block of {:?}: its compressed vocabulary is the tokenizer's map", g.form));
        }
        let one = |role: &str| match roles.iter().find(|x| x.0 == role).map(|x| &x.1) {
            Some(Source::Tensor(t)) => Ok(t.clone()),
            other => err(format!("the n-gram block's role {role} is {other:?}, where one tensor is")),
        };
        let Some(Source::Rows(members)) = roles.iter().find(|x| x.0 == "ngram").map(|x| &x.1) else { return err("the n-gram block has no table of shards") };
        let shape = |m: &String| d.shapes.get(m).cloned().ok_or_else(|| Error(format!("{m}: no shape in the description")));
        let cols = shape(&members[0])?[1];
        let it = Item { members: members.clone(), rows: members.iter().map(|m| shape(m).map(|s| s[0])).sum::<Result<usize>>()?, cols };
        let table = HostTable::open(&ck, &it, &mut maps)?;
        let heads = (g.order - 1) * g.heads;
        let (mult, sizes, offsets) = (i64s(&one("ngram_mult")?)?, i64s(&one("ngram_sizes")?)?, i64s(&one("ngram_offsets")?)?);
        if tokens.is_empty() {
            tokens = (0..n)
                .map(|i| {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    if i % 97 == 96 {
                        g.eos
                    } else {
                        (r % d.desc.vocab as u64) as u32
                    }
                })
                .collect();
        }
        let x = NgramRows {
            table: 0,
            hash: [0; 3],
            hist: 0,
            per: g.heads,
            row: cols,
            eos: g.eos,
            order: g.order,
            map: None,
            segments: true,
            norm: None,
            mean: None,
        };
        let ids = ngram_ids(&x, &tokens, &vec![0; g.order - 1], &mult, &sizes[..heads], &offsets[..heads], None);
        let at = rows.len();
        rows.resize(at + ids.len() * table.row_bytes, 0);
        table.gather(&ids, &mut rows[at..])?;
        blocks += 1;
    }
    if blocks == 0 {
        return err(format!("{}: its description has no n-gram block", dir.display()));
    }
    let io = |p: &std::path::Path, b: &[u8]| std::fs::write(p, b).map_err(|e| Error(format!("{}: {e}", p.display())));
    io(out, &rows)?;
    io(&out.with_extension("tokens"), &tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
    println!("{}: {blocks} n-gram block(s), {} tokens, {} bytes of rows staged into {}", dir.display(), tokens.len(), rows.len(), out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step's sequences, a row each, are gathered as one run; a gap between two sequences' rows begins another; the ids keep their order.
    #[test]
    fn a_pass_s_sequences_are_gathered_together() {
        let ids = |r: std::ops::Range<u64>| r.collect::<Vec<u64>>();
        let one_run = joined([(0, ids(0..2)), (1, ids(2..4)), (2, ids(4..10)), (5, ids(10..12))].into_iter(), 2);
        assert_eq!(one_run, vec![(0, ids(0..12))]);
        assert_eq!(joined([(1, ids(0..2)), (3, ids(2..4)), (4, ids(4..6))].into_iter(), 2), vec![(1, ids(0..2)), (3, ids(2..6))]);
        assert!(joined(std::iter::empty(), 2).is_empty());
    }

    /// Every item is tried once before the first of its thread is waited for; those that were there are not read again, the others once each, and each is filled
    /// with its own, by one thread and by many.
    #[test]
    fn every_row_is_asked_for_before_one_is_waited_for() {
        use std::sync::atomic::AtomicU32;
        for n in [1usize, 40, 1000] {
            for there in [1usize, 2, 3, usize::MAX] {
                let asked: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
                let mut out = vec![0u8; n * 4];
                let row = |i: usize| (i as u32 + 1).to_le_bytes();
                // (every `there`th item is in memory: all of them, some, none but the first)
                let now = |i: usize, o: &mut [u8]| {
                    assert_eq!(asked[i].fetch_add(1, Ordering::SeqCst), 0, "row {i} of {n} tried twice");
                    // (what a read that found only part of a row leaves behind)
                    o.fill(0xEE);
                    let is = i % there == 0;
                    if is {
                        o.copy_from_slice(&row(i));
                    }
                    is
                };
                let waited = AtomicU32::new(0);
                fill(&mut out, 4, DISK_EACH, now, |i, o| {
                    assert!(asked[i].load(Ordering::SeqCst) == 1 && i % there != 0, "row {i} of {n}");
                    waited.fetch_add(1, Ordering::SeqCst);
                    o.copy_from_slice(&row(i));
                });
                assert!(out.chunks(4).enumerate().all(|(i, o)| o == row(i)), "{n} rows");
                assert_eq!(waited.load(Ordering::SeqCst) as usize, (0..n).filter(|i| i % there != 0).count());
            }
        }
    }

    /// LongCat-Flash-Lite as released (its recorded header): the planner's tables off the GPU are its 12 n-gram tables, 62.8 GB in the computer's memory as
    /// stored, and no other tensor (the word embedding and the projections are the GPU's); they are also the tables a token reads rows of.
    #[test]
    fn the_averaged_embedding_s_tables_are_counted_off_the_gpu() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/LongCat-Flash-Lite.json");
        let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root).unwrap()).unwrap();
        let c = crate::runtime::config::ModelConfig::parse(h["config"].as_str().unwrap()).unwrap();
        let want: Vec<String> = (0..12).map(|i| format!("model.ngram_embeddings.embedders.{i}.weight")).collect();
        assert_eq!((host_names(&c), ngram_names(&c)), (want.clone(), want));
        let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let (gpu, host) = off_gpu(&table, &c);
        assert_eq!(host, (0..12u64).map(|i| (78 * 131072 + 2 * i + 1) * 256 * 2).sum::<u64>());
        assert_eq!(gpu.rows.len() + 12, table.rows.len());
        // (of a GGUF whose rows are read in the file: the tables at the file's bytes, but one that is stored in another way, and no other tensor)
        let mut stored = table.clone();
        let bytes = |n: &str| if n.contains("embedders.3.") { None } else { Some(1000) };
        as_stored(&mut stored, h["config"].as_str().unwrap(), &bytes);
        let (same, less) = off_gpu(&stored, &c);
        assert_eq!((same, less), (gpu.clone(), 11 * 1000 + (78 * 131072 + 7) * 256 * 2));
        assert!(
            gpu.rows.iter().any(|r| r.name == "model.ngram_embeddings.post_projs.0.weight") && gpu.rows.iter().any(|r| r.name == "model.embed_tokens.weight")
        );
    }

    /// A table's rows are its file's bytes however they are had: from the blocks held in memory, from memory by the reads that do not wait, by the mapping where there are no such reads (another
    /// system, a file system that takes none), and from the disk either way, more rows than one thread takes, rows asked for twice and zero rows among them.
    #[test]
    fn rows_are_the_file_s_bytes_from_memory_and_from_the_disk() {
        // (beside the test's own program: the system's folder for temporary files may be held in memory, where nothing is ever on the disk alone)
        let dir = std::env::current_exe().unwrap().with_file_name(format!("glyd-tables-now-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (rows, cols) = (30_000usize, 128usize);
        let bytes: Vec<u8> = (0..rows * cols).flat_map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16).to_le_bytes()).collect();
        let shape = vec![rows as u64 / 2, cols as u64];
        let (a, b) = bytes.split_at(bytes.len() / 2);
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[], &[("t.0", "BF16", shape.clone(), a), ("t.1", "BF16", shape, b)]).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let it = Item { members: vec!["t.0".into(), "t.1".into(), ZERO_ROWS.into()], rows: rows + 9, cols };
        let ids: Vec<u64> = (0..5000u64).map(|i| i.wrapping_mul(48271) % (rows as u64 + 9)).chain([7, 7, rows as u64 + 8]).collect();
        // (only pages the disk has are let go: `write_safetensors` has waited for the disk, and Windows refuses that of a file opened for reading)
        let file = std::fs::File::open(dir.join("model.safetensors")).unwrap();
        // (held in memory: none of the members, the first, both; the rows in order last, the first thread's all held and later ones not)
        for (on_disk, waits, held, in_order) in [
            (false, false, 0, false),
            (false, true, 0, false),
            (true, false, 0, false),
            (true, true, 0, false),
            (true, false, 1, false),
            (true, false, 2, false),
            (true, false, 1, true),
        ] {
            let mut ids = ids.clone();
            if in_order {
                ids.sort_unstable();
                assert!((ids[HELD_ALONE / (cols * 2)] as usize) < rows / 2 && ids[ids.len() / 2 + 99] as usize >= rows / 2);
            }
            let table = HostTable::open(&ck, &it, &mut HashMap::new()).unwrap();
            if waits {
                table.pieces.iter().for_each(|p| p.map.refuse_now());
            }
            if on_disk {
                crate::os::drop_cached(&file, 0, 0);
            } else {
                std::fs::read(dir.join("model.safetensors")).unwrap();
            }
            table.pieces.iter().take(held).for_each(|p| p.held.hold_all());
            for (r, there) in [(7, held > 0), (rows - 1, held > 1)] {
                assert_eq!(table.in_memory(r, &mut vec![0u8; cols * 2]).is_some(), there);
            }
            let mut got = vec![0xEEu8; ids.len() * cols * 2];
            table.gather(&ids, &mut got).unwrap();
            for (r, o) in ids.iter().zip(got.chunks(cols * 2)) {
                let r = *r as usize * cols * 2;
                assert!(
                    if r < bytes.len() { o == &bytes[r..r + cols * 2] } else { o.iter().all(|&x| x == 0) },
                    "from the disk {on_disk}, waits {waits}, held {held}: byte {r}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The averaged n-gram embedding's rows on the host (`mean_row_ids`) are the CPU reference's of the whole sequence (`reference::ngram::mean_ids`)
    /// wherever a pass begins: the tokens before it are its state's (each + 1, 0 where the sequence has none there), end tokens among them.
    #[test]
    fn the_averaged_embedding_s_rows_are_the_reference_s_at_any_cut() {
        use crate::runtime::reference::ngram::mean_ids;
        let g = crate::runtime::kinds::NgramMean { order: 5, splits: 2, base: 97, radix: 50, eos: 2, table: TableAt::Host };
        let seq: Vec<u32> = (0..40u32).map(|i| if i % 11 == 7 { 2 } else { (i * 37 + 5) % 50 }).collect();
        let want: Vec<u64> = (0..seq.len()).flat_map(|i| mean_ids(&g, &seq[..i], seq[i])).collect();
        let h = g.tables();
        for cut in 0..seq.len() {
            let hist: Vec<i32> = (0..g.order - 1).map(|k| cut.checked_sub(g.order - 1 - k).map_or(0, |i| seq[i] as i32 + 1)).collect();
            assert_eq!(mean_row_ids(&g, &seq[cut..], &hist), want[cut * h..], "from {cut}");
        }
    }

    /// A table stored at 4 bits beside its name (two shards, one bf16 and one `X.q4`, then zero rows) gathers on the host the bf16 rows the 4-bit rows decode
    /// to (`formats::nf4_row`) and the bf16 shard's as stored, zeros past them; the GPU's reader of the same item (`weights::item_words`) gives those words
    /// too. A 4-bit tensor of another width is refused in words.
    #[test]
    fn a_table_at_4_bits_gathers_the_rows_it_decodes_to() {
        let dir = std::env::temp_dir().join(format!("glyd-tables-q4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (rows, cols) = (37usize, 20usize);
        let bf16: Vec<u8> = (0..2 * rows * cols).flat_map(|i| (((((i * 7919 % 211) as f32 - 105.0) / 64.0).to_bits() >> 16) as u16).to_le_bytes()).collect();
        let (a, b) = bf16.split_at(rows * cols * 2);
        let q: Vec<u8> = b.chunks_exact(cols * 2).flat_map(crate::formats::nf4_encode).collect();
        let shape = |w: usize| vec![rows as u64, w as u64];
        let wide = vec![0u8; rows * (3 + cols / 2)];
        let t =
            [("t.shard_0.weight", "BF16", shape(cols), a), ("t.shard_1.q4", "U8", shape(2 + cols / 2), &q[..]), ("u.q4", "U8", shape(3 + cols / 2), &wide[..])];
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[], &t).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let it = Item { members: vec!["t.shard_0.weight".into(), "t.shard_1.weight".into(), ZERO_ROWS.into()], rows: 2 * rows + 5, cols };
        let table = HostTable::open(&ck, &it, &mut HashMap::new()).unwrap();
        let mut want = a.to_vec();
        for r in q.chunks_exact(2 + cols / 2) {
            let mut o = vec![0u8; cols * 2];
            crate::formats::nf4_row(r, &mut o);
            want.extend(o);
        }
        want.resize(it.rows * cols * 2, 0);
        let ids: Vec<u64> = (0..it.rows as u64).rev().collect();
        let mut got = vec![0u8; ids.len() * cols * 2];
        table.gather(&ids, &mut got).unwrap();
        for (k, &r) in ids.iter().enumerate() {
            let r = r as usize;
            assert_eq!(got[k * cols * 2..(k + 1) * cols * 2], want[r * cols * 2..(r + 1) * cols * 2], "row {r}");
        }
        // (the same by the mapping alone, as where no read is made that does not wait)
        table.pieces.iter().for_each(|p| p.map.refuse_now());
        let mut waited = vec![0xEEu8; got.len()];
        table.gather(&ids, &mut waited).unwrap();
        assert!(waited == got);
        // (and from the blocks held in memory)
        for p in &table.pieces {
            p.held.hold_all();
            if let Form::Fp8 { held, .. } = &p.form {
                held.hold_all();
            }
        }
        waited.fill(0xEE);
        table.gather(&ids, &mut waited).unwrap();
        assert!(waited == got && ids.iter().all(|&r| table.in_memory(r as usize, &mut vec![0u8; cols * 2]).is_some()));
        let words = crate::weights::item_words(&ck, &it).unwrap();
        assert!(words.iter().flat_map(|w| w.to_le_bytes()).eq(want.iter().copied()));
        let odd = Item { members: vec!["u.weight".into()], rows, cols };
        let e = HostTable::open(&ck, &odd, &mut HashMap::new()).err().unwrap().msg;
        assert!(e.contains("u.q4") && e.contains("at 4 bits is U8"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A table stored in FP8 with its E8M0 scales beside it (`X.scale`, a scale a row's run of 32: DeepSeek-V4.1's Engram tables), then a bf16 shard and zero
    /// rows, gathers on the host the bf16 rows the GPU's load decodes it to (`formats::fp8_blocks` of the whole matrix, `glyd_gpu::fp8::dequant`: the V4 loader's
    /// table on the GPU), bit for bit; a row with a NaN byte is refused in words, as the load refuses the table.
    #[test]
    fn a_table_in_fp8_gathers_the_rows_the_gpus_load_decodes() {
        let dir = std::env::temp_dir().join(format!("glyd-tables-f8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (rows, cols) = (37usize, 64usize);
        let mut r = 7u64;
        let mut next = || {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (r >> 33) as u32
        };
        // (E4M3 bytes but the NaNs, and scales 2^-7 to 2^3)
        let mut q: Vec<u8> = (0..rows * cols).map(|_| (next() % 256) as u8).map(|b| if b & 0x7F == 0x7F { b ^ 1 } else { b }).collect();
        let sc: Vec<u8> = (0..rows * cols / 32).map(|_| 120 + (next() % 11) as u8).collect();
        let bf: Vec<u8> = (0..rows * cols).flat_map(|i| (((((i * 7919 % 211) as f32 - 105.0) / 64.0).to_bits() >> 16) as u16).to_le_bytes()).collect();
        q[5 * cols + 3] = 0x7F;
        let t = [
            ("e.embed.weight", "F8_E4M3", vec![rows as u64, cols as u64], &q[..]),
            ("e.embed.scale", "F8_E8M0", vec![rows as u64, (cols / 32) as u64], &sc[..]),
            ("e.more.weight", "BF16", vec![rows as u64, cols as u64], &bf[..]),
        ];
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[], &t).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let it = Item { members: vec!["e.embed.weight".into(), "e.more.weight".into(), ZERO_ROWS.into()], rows: 2 * rows + 3, cols };
        let table = HostTable::open(&ck, &it, &mut HashMap::new()).unwrap();
        let mut ok = q.clone();
        ok[5 * cols + 3] = 0;
        let mut want: Vec<u8> = crate::formats::fp8_blocks(&ok, &sc, rows, cols, [1, 32]).unwrap().iter().flat_map(|w| w.to_le_bytes()).collect();
        want.extend_from_slice(&bf);
        want.resize(it.rows * cols * 2, 0);
        let ids: Vec<u64> = (0..it.rows as u64).rev().filter(|&x| x != 5).collect();
        let mut got = vec![0u8; ids.len() * cols * 2];
        table.gather(&ids, &mut got).unwrap();
        for (k, &x) in ids.iter().enumerate() {
            let x = x as usize;
            assert_eq!(got[k * cols * 2..(k + 1) * cols * 2], want[x * cols * 2..(x + 1) * cols * 2], "row {x}");
        }
        // (the same by the mapping alone, as where no read is made that does not wait)
        table.pieces.iter().for_each(|p| p.map.refuse_now());
        let mut waited = vec![0xEEu8; got.len()];
        table.gather(&ids, &mut waited).unwrap();
        assert!(waited == got);
        // (and from the blocks held in memory)
        for p in &table.pieces {
            p.held.hold_all();
            if let Form::Fp8 { held, .. } = &p.form {
                held.hold_all();
            }
        }
        waited.fill(0xEE);
        table.gather(&ids, &mut waited).unwrap();
        assert!(waited == got && ids.iter().all(|&r| table.in_memory(r as usize, &mut vec![0u8; cols * 2]).is_some()));
        let e = table.gather(&[2, 5], &mut got[..2 * cols * 2]).unwrap_err().msg;
        assert!(e.contains("row 5") && e.contains("not finite"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The host's ids are the CPU reference's (`reference::ngram::context`, `ids`) for every row of passes cut anywhere in a sequence, read as the GPU's hash
    /// reads them (the sequence's last ids its state, + 1): Ibis's trigrams, the end token inside the sequence cutting the n-grams after it, Engram's
    /// order 4 over its compressed vocabulary with no segments (the pad's own id before the sequence), and Hunyuan's trigrams over a compressed vocabulary of
    /// the first 1,900 tokens as the loader extends it (`SmallForm::TokenMap`: a token past it its own id), whose multipliers are bounded by its largest id:
    /// the products of the tokens past it wrap, and their rows are the int64 remainder's, which the unsigned one is not on some of them.
    #[test]
    fn the_hosts_ids_are_the_references() {
        use crate::runtime::kinds::{Ngram, NgramForm, Norm};
        use crate::runtime::reference::ngram as r;
        let seg = Ngram {
            order: 3,
            heads: 8,
            dim: 256,
            base: 1000,
            vocab: 2048,
            seed: 1234,
            index: 0,
            eos: 7,
            streams: 4,
            conv: 4,
            dilation: 3,
            norm: Norm::rms_plus_one(1e-6),
            form: NgramForm::Segmented,
            table: TableAt::Host,
        };
        let engram = Ngram { order: 4, heads: 2, dim: 48, base: 50, vocab: 600, seed: 10007 * 3, conv: 0, dilation: 1, form: NgramForm::Engram, ..seg };
        let normed =
            Ngram { order: 3, heads: 2, dim: 32, base: 70, seed: 7 + 10007 * 2, eos: 1950, conv: 0, dilation: 1, form: NgramForm::EngramNormed, ..seg };
        let map: Vec<i32> = (0..2048).map(|t| (t * 7 % 600) as i32).collect();
        let short: Vec<i32> = (0..1900).map(|t| (t * 13 % 500) as i32).chain(1900..2048).collect();
        let seq: Vec<u32> = [3, 1900, 7, 7, 12, 7, 5, 2047, 0, 7, 9, 44, 2001, 1950, 1999].to_vec();
        let mut wrapped = 0;
        for (n, m) in [(seg, None), (engram, Some(&map[..])), (normed, Some(&short[..]))] {
            let mult = if n.form == NgramForm::EngramNormed { r::multipliers_over(&n, 500).unwrap() } else { r::multipliers(&n).unwrap() };
            let (sizes, offsets) = r::tables(&n);
            let id = |t: u32| m.map_or(t, |m| m[t as usize] as u32);
            let ids: Vec<u32> = seq.iter().map(|&t| id(t)).collect();
            let want: Vec<u64> = (0..seq.len()).flat_map(|i| r::ids(&n, &mult, &sizes, &offsets, &r::context(&n, &ids[..i], ids[i], id(n.eos)))).collect();
            let x = NgramRows {
                table: 0,
                hash: [0; 3],
                hist: 0,
                per: n.heads,
                row: 1,
                eos: n.eos,
                order: n.order,
                map: m.map(|_| 0),
                segments: n.form == NgramForm::Segmented,
                norm: None,
                mean: None,
            };
            let h = sizes.len();
            for cut in 0..seq.len() {
                let hist: Vec<i32> = (0..n.order - 1).map(|k| cut.checked_sub(n.order - 1 - k).map_or(0, |i| ids[i] as i32 + 1)).collect();
                let got = ngram_ids(&x, &seq[cut..], &hist, &mult, &sizes, &offsets, m);
                assert_eq!(got, want[cut * h..], "{:?}: a pass from token {cut}", n.form);
            }
            // (the rows an unsigned remainder would give: the same but where a hash's top bit is set)
            for i in 0..seq.len() {
                let ctx = r::context(&n, &ids[..i], ids[i], id(n.eos));
                for o in 2..=n.order {
                    let mixed = (0..o).fold(0u64, |a, p| a ^ (ctx[p] as u64).wrapping_mul(mult[p]));
                    for t in (o - 2) * n.heads..(o - 1) * n.heads {
                        let differs = mixed % sizes[t] + offsets[t] != want[i * h + t];
                        assert!(!differs || (n.form == NgramForm::EngramNormed && mixed >> 63 == 1), "{:?}: token {i}", n.form);
                        wrapped += differs as usize;
                    }
                }
            }
        }
        assert!(wrapped > 0, "no row of Hunyuan's that the unsigned remainder takes elsewhere");
    }
}
