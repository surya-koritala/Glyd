//! The rows of an n-gram memory's tables (`kinds::Ngram`, `kinds::NgramMean`) for the tokens of a pass, gathered by the host: a token's rows are of the hashes of the
//! last ones up to it, so the sequence's tokens are kept beside its caches. Nothing of a table is on the GPU: of a release it is read by rows from the
//! checkpoint's files (`dynamic::tables::HostTable`), of a model made in memory it is held as it is given.
use crate::dynamic::tables::HostTable;
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::{Described, Source};
use crate::runtime::kinds::{Block, Body, Ngram, NgramForm, NgramMean};
use crate::runtime::reference::model::{load, Tensors};
use crate::runtime::reference::{ngram, Held};
use glyd_gpu::safetensors::Checkpoint;

/// The name a compressed vocabulary that the files of a model make, and no tensor of its checkpoint, is read by (`token_map`).
pub const TOKEN_MAP: &str = "engram_token_map";

/// The compressed vocabulary of the n-gram memories of `d` that have none in the checkpoint (`NgramForm::Engram`): the one the files in `dir` make
/// (`tok::engram_map`), which those blocks then read as their role `ngram_map`, a tensor `TOKEN_MAP` for the caller to give.
pub fn token_map(d: &mut Described, dir: &std::path::Path) -> Result<Option<Vec<f32>>> {
    let engram = |b: &Block| if let Body::Ngram(n) = &b.body { Some(*n).filter(|n| n.form == NgramForm::Engram) } else { None };
    let Some(n) = d.desc.blocks.iter().find_map(engram) else { return Ok(None) };
    let map = crate::tok::engram_map(dir, d.desc.vocab, n.vocab, n.eos)?;
    let map = map.ok_or_else(|| Error(format!("{}: neither a tokenizer nor a map of tokens for its n-gram memory", dir.display())))?;
    for (_, roles) in d.desc.blocks.iter().zip(&mut d.blocks).filter(|(b, _)| engram(b).is_some()) {
        roles.retain(|(r, _)| r != "ngram_map");
        roles.push(("ngram_map".into(), Source::Tensor(TOKEN_MAP.into())));
    }
    Ok(Some(map.into_iter().map(|t| t as f32).collect()))
}

enum Of {
    Block(Ngram),
    Mean(NgramMean),
}

enum Table {
    Files(HostTable),
    Held(Held),
}

/// The tables of the block `block` (None: of the embedding, an averaged one).
pub struct Memory {
    pub block: Option<usize>,
    of: Of,
    table: Table,
    /// A row's values, the tables' sizes and each one's first row, and the hash's multipliers.
    row: usize,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    mult: Vec<u64>,
    /// The hash's id of a token, where the memory has a vocabulary of its own.
    ids: Option<Vec<u32>>,
}

impl Memory {
    /// Of the block `block`'s roles.
    pub fn of_block(block: usize, n: &Ngram, roles: &[(String, Source)], src: Tensors, ck: Option<&Checkpoint>) -> Result<Memory> {
        let tables = (n.order.max(1) - 1) * n.heads;
        if tables == 0 || n.dim == 0 || n.dim % tables != 0 {
            return err(format!("an n-gram memory of {} values of {tables} tables", n.dim));
        }
        let role = |role: &str| roles.iter().find(|(r, _)| r == role).map(|(_, s)| s);
        let map = role("ngram_map").map(|s| load(src, "ngram_map", s)).transpose()?.map(|m| m.1);
        let ids = map
            .map(|m| m.iter().map(|&v| if v >= 0.0 && v.fract() == 0.0 && v <= i32::MAX as f32 { Some(v as u32) } else { None }).collect::<Option<Vec<u32>>>());
        let ids = match ids {
            Some(None) => return err("an n-gram memory's compressed vocabulary holds what is no id"),
            Some(Some(m)) if m.is_empty() => return err("an n-gram memory's compressed vocabulary is empty"),
            m => m.flatten(),
        };
        let mult = match (n.form, &ids) {
            (NgramForm::Segmented, None) => ngram::multipliers(n)?,
            (NgramForm::Engram, Some(m)) if m.iter().all(|&v| (v as usize) < n.vocab) => ngram::multipliers(n)?,
            (NgramForm::EngramNormed, Some(m)) if m.len() <= n.vocab => ngram::multipliers_over(n, m.iter().max().map_or(0, |&v| v as usize) + 1)?,
            (form, m) => return err(format!("an n-gram memory of the form {form:?} with {:?} ids for a vocabulary of {}", m.as_ref().map(Vec::len), n.vocab)),
        };
        let (sizes, offsets) = ngram::tables(n);
        let table = table(role("ngram"), n.dim / tables, sizes.iter().sum(), src, ck)?;
        Ok(Memory { block: Some(block), of: Of::Block(*n), table, row: n.dim / tables, sizes, offsets, mult, ids })
    }

    /// Of an averaged embedding of `d` values (the model's own roles `extra`).
    pub fn of_embedding(g: &NgramMean, d: usize, extra: &[(String, Source)], src: Tensors, ck: Option<&Checkpoint>) -> Result<Memory> {
        let (sizes, offsets) = ngram::mean_tables(g);
        if g.order < 2 || sizes.is_empty() || d % sizes.len() != 0 || g.radix >= 1 << 31 || sizes.iter().any(|&s| s >= 1 << 31) {
            return err(format!("an averaged n-gram embedding of {} tables for a width of {d}, of the radix {}", sizes.len(), g.radix));
        }
        let row = d / sizes.len();
        let table = table(extra.iter().find(|(r, _)| r == "ngram").map(|(_, s)| s), row, sizes.iter().sum(), src, ck)?;
        Ok(Memory { block: None, of: Of::Mean(*g), table, row, sizes, offsets, mult: Vec::new(), ids: None })
    }

    /// The values a token's rows take, one more where the memory says of a token that it adds nothing (`rows`).
    pub fn width(&self) -> usize {
        self.sizes.len() * self.row + self.masks() as usize
    }

    fn masks(&self) -> bool {
        matches!(&self.of, Of::Block(n) if n.form == NgramForm::EngramNormed)
    }

    /// The rows of the tokens `text[from..]` of a sequence that begins with `text[0]`, one token after another, `width` values each: the tables' in order,
    /// then, where a token of the memory may add nothing (its pad), 1 or, for that one, 0.
    pub fn rows(&self, text: &[u32], from: usize, out: &mut Vec<f32>) -> Result<()> {
        let id = |t: u32| self.ids.as_ref().map_or(Some(t), |m| m.get(t as usize).copied().or(self.masks().then_some(t)));
        let mut rows = Vec::with_capacity((text.len() - from.min(text.len())) * self.sizes.len());
        for i in from..text.len() {
            match &self.of {
                Of::Block(n) => {
                    let first = i.saturating_sub(n.order - 1);
                    let own = text[first..=i].iter().chain([&(n.eos)]).map(|&t| id(t));
                    let Some(own) = own.collect::<Option<Vec<u32>>>() else {
                        return err(format!("an n-gram memory whose vocabulary has no id for a token of {:?}", &text[first..=i]));
                    };
                    let (pad, own) = own.split_last().ok_or_else(|| Error("no token".into()))?;
                    let (t, before) = own.split_last().ok_or_else(|| Error("no token".into()))?;
                    rows.extend(ngram::ids(n, &self.mult, &self.sizes, &self.offsets, &ngram::context(n, before, *t, *pad)));
                }
                Of::Mean(g) => rows.extend(ngram::mean_ids(g, &text[i.saturating_sub(g.order - 1)..i], text[i])),
            }
        }
        let values = self.gather(&rows)?;
        for (token, row) in text[from.min(text.len())..].iter().zip(values.chunks(self.sizes.len() * self.row)) {
            out.extend_from_slice(row);
            if let (true, Of::Block(n)) = (self.masks(), &self.of) {
                out.push(if *token == n.eos { 0.0 } else { 1.0 });
            }
        }
        Ok(())
    }

    fn gather(&self, rows: &[u64]) -> Result<Vec<f32>> {
        match &self.table {
            Table::Files(t) => {
                let mut bytes = vec![0u8; rows.len() * t.row_bytes];
                t.gather(rows, &mut bytes)?;
                Ok(bytes.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect())
            }
            Table::Held(h) => {
                if let Some(r) = rows.iter().find(|&&r| r as usize >= h.shape[0]) {
                    return err(format!("row {r} of a table of {}", h.shape[0]));
                }
                Ok(rows.iter().flat_map(|&r| h.w().row(r as usize * self.row, self.row)).collect())
            }
        }
    }
}

/// The table of the source `s`, at least `rows` rows of `row` values: from the checkpoint's files where they hold it, else read.
fn table(s: Option<&Source>, row: usize, rows: u64, src: Tensors, ck: Option<&Checkpoint>) -> Result<Table> {
    let s = s.ok_or_else(|| Error("an n-gram memory with no table".into()))?;
    let members = match s {
        Source::Tensor(n) => Some(vec![n.clone()]),
        Source::Rows(v) => Some(v.clone()),
        _ => None,
    };
    if let (Some(ck), Some(members)) = (ck, members) {
        // (a table stored in a type that is not read by rows is read whole, below)
        if let Some(t) = HostTable::of(ck, members, row).ok().filter(|t| t.rows as u64 >= rows) {
            return Ok(Table::Files(t));
        }
    }
    let (shape, v) = load(src, "ngram", s)?;
    if shape.len() != 2 || shape[1] != row || (shape[0] as u64) < rows {
        return err(format!("an n-gram memory's table of {shape:?}, not {rows} rows of {row}"));
    }
    Ok(Table::Held(Held::new(shape, v)))
}
