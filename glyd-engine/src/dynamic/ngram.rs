//! The hashed n-gram embedding kind (`runtime::kinds::Ngram`: Qwen3.8-Flash-Next's per-layer embedding, DeepSeek-V4.1's Engram) as the executor's operations:
//! `NgramRows`, each row's rows of the table from its token and the `order` - 1 before it in its sequence (the hash on the GPU, the sequence's last ids a state;
//! each token its compressed vocabulary's id first where the form has one), into In, each table's row normed where the form norms it (Hunyuan's); then the
//! product of In by the key and value matrices stacked (an `Op::Linear` into Gu); then `NgramAdd`, the per-stream gate of the value and its sum into the
//! streams S: with the segmented form's norm of the gated value and its dilated convolution (its inputs a state) between, or the gated value alone (Engram's),
//! or Hunyuan's normed value with its biases and each stream's scale (`NgramNormed`). The kernels are kernels/qwen4x.cu's (`qx_ngram_rows`, `qx_ngram_norm`,
//! `qx_ple_gate`, `qx_ple_conv`): four streams, orders 2 to 4, a convolution reaching up to 32 rows back. The table is held on the GPU as saved, or on the host
//! where its kind says (`kinds::TableAt`: the pass's rows gathered by the host, the same ids, and copied in: src/dynamic/tables.rs).

use super::{Dyn, Part, Slot};
use crate::ffi::{Error, Result};

/// The rows of the table into In: the table (a matrix of the part, held as saved: bf16 [rows, row]), the hash's numbers (small int64 tensors: the `order`
/// multipliers, each table's size, each table's offset), the sequence's last `order` - 1 tokens (state `hist`, int32), `per` tables an order (`row` values a
/// table's row), the end token `eos` (a position before the sequence reads as it); `map`: each token first mapped to its compressed vocabulary's id (small int32
/// [vocabulary], Engram's); `segments`: a segment ends at `eos`, the tokens before it read as `eos` (Ibis's); `norm`: each table's row then normed with its
/// weights (small fp32 [tables row], a table's in turn) at f32's epsilon (Hunyuan's, `kinds::NgramForm::EngramNormed`). `mean`: the rows of the embedding's
/// own tables instead (`kinds::NgramMean`, LongCat-Flash-Lite's: `per` its splits, the tables' sizes and offsets the kind's and the hash its sum of the
/// tokens times powers of its radix, `reference::ngram::mean_ids`, which no kernel computes: the tables are the host's, and `hash` names nothing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramRows {
    pub table: usize,
    pub hash: [usize; 3],
    pub hist: usize,
    pub per: usize,
    pub row: usize,
    pub eos: u32,
    pub order: usize,
    pub map: Option<usize>,
    pub segments: bool,
    pub norm: Option<usize>,
    pub mean: Option<crate::runtime::kinds::NgramMean>,
}

/// The dilated convolution of an n-gram block's gated value: its input's norm (small [4 hidden]), its taps (small, [4 hidden, `taps_n`], `dilation` positions
/// apart) and its last inputs (state `state`, bf16 [(taps_n - 1) dilation, 4 hidden]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramConv {
    pub norm: usize,
    pub taps: usize,
    pub state: usize,
    pub taps_n: usize,
    pub dilation: usize,
}

/// The gated add into S of Gu's keys (4 hidden: a stream's each) and value (hidden) a row: the streams' norm as queries `q` and the keys' `k` (small, [4 hidden]
/// each; (1 + w) where `plus_one`, else w), each stream's gate sigmoid(signed sqrt(max(|<k_s, q_s>| / sqrt(hidden), 1e-6))); with `conv`, the gated value normed
/// and convolved added to it (Ibis's), else the gated value alone (Engram's), or with `normed` Hunyuan's form of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramAdd {
    pub q: usize,
    pub k: usize,
    pub conv: Option<NgramConv>,
    pub plus_one: bool,
    pub eps: f32,
    pub normed: Option<NgramNormed>,
}

/// Hunyuan's form of the gated add (`kinds::NgramForm::EngramNormed`), Engram's with these of its own: the keys' and the value's biases added to their products
/// (small fp32 [5 hidden], the keys' first), the gate's signed root of 0 being 0, the value normed at f32's epsilon times its weight `gamma` (small fp32 [hidden]),
/// each stream adding its gate plus its `scale` (small fp32 [4 hidden], a value a channel) times that; a row whose token is `pad` adds nothing. The queries' and
/// keys' norms (`NgramAdd::q`, `k`) fp32 and plain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramNormed {
    pub bias: usize,
    pub gamma: usize,
    pub scale: usize,
    pub pad: u32,
}

/// The refusal of the averaged n-gram embedding's tables on the GPU (`NgramRows::mean`): the kernels' hash is the n-gram blocks' XOR of products, not its
/// sum mod a table's rows, so its rows are gathered by the host alone.
pub const MEAN_ON_GPU: &str = "a hashed n-gram embedding averaged with the word embedding whose tables are held on the GPU, where the executor gathers \
                               its rows on the host alone (the GPU's hash is the n-gram blocks')";

impl Dyn {
    /// `Op::NgramRows` on n rows of one sequence.
    pub(super) unsafe fn ngram_rows(&self, p: &Part, x: &NgramRows, n: usize) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an n-gram embedding in a model loaded without its kernels".into()))?;
        let tok = self.tok.as_ref().ok_or_else(|| Error("an n-gram embedding without the tokens' buffer".into()))?;
        let e = p.slot(Slot::In) + self.rows_before(p.d.width(Slot::In));
        let map = x.map.map_or(0, |m| p.small[m].ptr);
        let h = (x.order - 1) * x.per;
        // (a table on the host: the rows staged with the pass's tokens copied in, src/dynamic/tables.rs; then the sequence's last ids moved on, as the GPU's hash does)
        if std::ptr::eq(p, &self.big) && self.ngram_rows_host(x, e, n)? {
            k.ngram_hist(self.dev.stream, tok.ptr + self.rows_before(2), self.state(x.hist), n, x.order, map)?;
        } else {
            if x.mean.is_some() {
                return Err(Error(MEAN_ON_GPU.into()));
            }
            let crate::kern35::Mat::Dense(table, ..) = &p.mats[x.table] else { return Err(Error("the n-gram table is not held as saved".into())) };
            let hash = x.hash.map(|i| p.small[i].ptr);
            k.ngram_rows(
                self.dev.stream,
                tok.ptr + self.rows_before(2),
                self.state(x.hist),
                hash,
                table.ptr,
                e,
                n,
                h,
                x.per,
                x.row,
                x.eos,
                (x.order, map, x.segments),
            )?;
        }
        // (Hunyuan's: each table's row normed in place, wherever the rows came from)
        if let Some(w) = x.norm {
            k.ngram_norm(self.dev.stream, e, p.small[w].ptr, n, h, x.row)?;
        }
        self.mark("n-gram embedding: rows")
    }

    /// `Op::NgramAdd` on n rows of one sequence: the segmented form's (the gate's (1 + w) weights, its rounding, the convolution) or Engram's (plain fp32 weights,
    /// no convolution), or Hunyuan's (Engram's with its own, `NgramNormed`).
    pub(super) unsafe fn ngram_add(&self, p: &Part, x: &NgramAdd, n: usize) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an n-gram embedding in a model loaded without its kernels".into()))?;
        let (s, d) = (self.dev.stream, p.d.hidden);
        let w = 4 * d;
        let (kv, st) = (p.slot(Slot::Gu) + self.rows_before(5 * d), p.slot(Slot::S) + self.rows_before(w));
        let (gv, gvn) = (p.slot(Slot::D) + self.rows_before(w), p.slot(Slot::M) + self.rows_before(w));
        let (q, kn) = (p.small[x.q].ptr, p.small[x.k].ptr);
        let normed = self.gate_normed(p, x, self.rows_before(2))?;
        match x.conv {
            Some(cv) if x.plus_one && normed.is_none() => {
                k.ple_gate(s, kv, st, kn, q, p.small[cv.norm].ptr, gv, gvn, n, d, p.d.eps, false, None)?;
                k.ple_conv(s, gvn, gv, p.small[cv.taps].ptr, self.state(cv.state), st, n, w, (cv.taps_n, cv.dilation))?;
            }
            None if !x.plus_one => k.ple_gate(s, kv, st, kn, q, 0, gv, gvn, n, d, x.eps, true, normed)?,
            _ => {
                return Err(Error(format!(
                    "an n-gram block of {x:?}: the kernels take the segmented form (the convolution, (1 + w) norms) or Engram's (plain norms, no convolution)"
                )))
            }
        }
        self.mark("n-gram embedding: gate and convolution")
    }

    /// `Op::NgramRows` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`): one launch for all of them, each row's last tokens its own
    /// sequence's state (`rows::RowTabs`), moved on past the row. A table on the host: the rows staged with the pass's tokens (the lead's first, a row each) copied in, a
    /// node of the step's graph where it is one, and the launch moves the states on alone (a graph's padding rows, whose staged rows are no sequence's, zeroed by it).
    pub(super) unsafe fn ngram_rows_lead(&self, p: &Part, x: &NgramRows, rows: usize) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an n-gram embedding in a model loaded without its kernels".into()))?;
        let tok = self.tok.as_ref().ok_or_else(|| Error("an n-gram embedding without the tokens' buffer".into()))?;
        let e = p.slot(Slot::In);
        let table = if std::ptr::eq(p, &self.big) && self.ngram_rows_host(x, e, rows)? {
            0
        } else {
            if x.mean.is_some() {
                return Err(Error(MEAN_ON_GPU.into()));
            }
            let crate::kern35::Mat::Dense(table, ..) = &p.mats[x.table] else { return Err(Error("the n-gram table is not held as saved".into())) };
            table.ptr
        };
        // (the averaged embedding's rows are the host's: the launch moves the states on alone and reads no hash)
        let hash = if x.mean.is_some() { [0; 3] } else { x.hash.map(|i| p.small[i].ptr) };
        let map = x.map.map_or(0, |m| p.small[m].ptr);
        let h = (x.order - 1) * x.per;
        let of = (x.order, map, x.segments);
        match self.held_table(x.hist) {
            Some(tab) => k.ngram_held(self.dev.stream, tok.ptr, tab, hash, table, e, rows, h, x.per, x.row, x.eos, of)?,
            None => k.ngram_lead(self.dev.stream, tok.ptr, self.lead_states(x.hist), hash, table, e, rows, h, x.per, x.row, x.eos, of)?,
        }
        // (Hunyuan's: each table's row normed in place; a padding row's zeros stay zeros)
        if let Some(w) = x.norm {
            k.ngram_norm(self.dev.stream, e, p.small[w].ptr, rows, h, x.row)?;
        }
        self.mark("n-gram embedding: rows")
    }

    /// `Op::NgramAdd` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`): the gate on their rows, then (the segmented form's) the
    /// convolution, one launch for all of them, each row's last inputs its own sequence's state (`rows::RowTabs`).
    pub(super) unsafe fn ngram_add_lead(&self, p: &Part, x: &NgramAdd, rows: usize) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an n-gram embedding in a model loaded without its kernels".into()))?;
        let (s, d) = (self.dev.stream, p.d.hidden);
        let w = 4 * d;
        let (kv, st, gv, gvn) = (p.slot(Slot::Gu), p.slot(Slot::S), p.slot(Slot::D), p.slot(Slot::M));
        let (q, kn) = (p.small[x.q].ptr, p.small[x.k].ptr);
        let normed = self.gate_normed(p, x, 0)?;
        match x.conv {
            Some(cv) if x.plus_one && normed.is_none() => {
                k.ple_gate(s, kv, st, kn, q, p.small[cv.norm].ptr, gv, gvn, rows, d, p.d.eps, false, None)?;
                let (taps, of) = (p.small[cv.taps].ptr, (cv.taps_n, cv.dilation));
                match self.held_table(cv.state) {
                    Some(tab) => k.ple_conv_held(s, gvn, gv, taps, tab, st, rows, w, of)?,
                    None => k.ple_conv_rows(s, gvn, gv, taps, self.lead_states(cv.state), st, rows, w, of)?,
                }
            }
            None if !x.plus_one => k.ple_gate(s, kv, st, kn, q, 0, gv, gvn, rows, d, x.eps, true, normed)?,
            _ => {
                return Err(Error(format!(
                    "an n-gram block of {x:?}: the kernels take the segmented form (the convolution, (1 + w) norms) or Engram's (plain norms, no convolution)"
                )))
            }
        }
        self.mark("n-gram embedding: gate and convolution")
    }

    /// What Hunyuan's form of the gate reads besides Engram's (`NgramAdd::normed`): its small tensors, and the rows' tokens from `at` bytes into the tokens' buffer
    /// (the call's first row's); None for the other forms.
    fn gate_normed(&self, p: &Part, x: &NgramAdd, at: u64) -> Result<Option<crate::kern::qwen4x::GateNormed>> {
        let Some(nm) = x.normed else { return Ok(None) };
        let tok = self.tok.as_ref().ok_or_else(|| Error("an n-gram memory without the tokens' buffer".into()))?;
        let (bias, gamma, scale) = (p.small[nm.bias].ptr, p.small[nm.gamma].ptr, p.small[nm.scale].ptr);
        Ok(Some(crate::kern::qwen4x::GateNormed { bias, gamma, scale, tok: tok.ptr + at, pad: nm.pad }))
    }
}
