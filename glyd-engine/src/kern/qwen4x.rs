//! Qwen3.8-Flash-Next's own kernels (kernels/qwen4x.cu) with typed launches, as the description executor runs them: the gated residuals' norm, mix and update
//! (src/dynamic/mod.rs), the delta rule's gated norm with the sigmoid gate, the n-gram embedding's rows, gate and convolution (src/dynamic/ngram.rs), the sparse
//! attention's indexer and its attention over the picked tokens (src/dynamic/picked.rs).

use crate::dev::Dev;
use crate::ffi::{err, Result, Stream};
use crate::kern::{lists, RowKern, Rows};
use crate::launch;

/// Keys a tile of `qx_attn_sel` and its padded row (kernels/qwen4x.cu).
const QX_KB: u32 = 32;
const QX_KS: u32 = 129;

/// What Hunyuan's form of the n-gram gate reads besides Engram's (`KernQx::ple_gate`): the keys' and the value's biases (fp32 [5 d]), the value's weight
/// (fp32 [d]), each stream's scale (fp32 [4 d]), the rows' tokens (int32 [n]) and the pad token, whose rows add nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct GateNormed {
    pub bias: u64,
    pub gamma: u64,
    pub scale: u64,
    pub tok: u64,
    pub pad: u32,
}

/// The kernels of kernels/qwen4x.cu the executor launches.
pub(crate) struct KernQx {
    hc_norm: crate::kt::qx_hc_norm,
    rows: RowKern,
    gnorm: crate::kt::qx_gnorm_sig,
    ple_gate: crate::kt::qx_ple_gate,
    ple_conv: crate::kt::qx_ple_conv,
    ple_conv_rows: crate::kt::qx_ple_conv_rows,
    conv_held: crate::kt::ngram_conv_held,
    /// (the n-gram embedding: its rows from the tokens, and the sequence's last tokens after a call; both for a step's rows that decode, each through its sequence's state)
    ngram_rows: crate::kt::qx_ngram_rows,
    ngram_hist: crate::kt::qx_ngram_hist,
    ngram_lead: crate::kt::qx_ngram_rows_lead,
    ngram_held: crate::kt::ngram_rows_held,
    /// (Hunyuan's: each table's row normed with its weights)
    ngram_norm: crate::kt::qx_ngram_norm,
    ix_prep: crate::kt::qx_ix_prep,
    ix_cmp: crate::kt::qx_ix_cmp,
    /// (the block-max indexer's pick: a mask of the blocks each row's key-value heads attend to)
    ix_max: crate::kt::qx_ix_max,
    /// (the indexer over closed regions: its queries, a token's key and gate; a closed region's summary; the pick's masks)
    rg_prep: crate::kt::qx_rg_prep,
    rg_sum: crate::kt::qx_rg_sum,
    rg_pick: crate::kt::qx_rg_pick,
    /// (DASH's router: its query and a token's key; a block's summary; the pick's masks and biases)
    ds_prep: crate::kt::qx_ds_prep,
    ds_sum: crate::kt::qx_ds_sum,
    ds_pick: crate::kt::qx_ds_pick,
    attn_sel: crate::kt::qx_attn_sel,
    /// (the gated merge of a split attention's parts: the attention kind's, src/dynamic/attn.rs)
    merge: crate::kt::attn_merge,
}

/// The attention kind's merge of `splits` parts of nq heads of 256 into `out` (rows `os` apart), times sigmoid of each query head's gate (`gate`: the rows of q, `gs` apart,
/// each head's 256 queries then its 256 gates).
fn merge_args(part: u64, splits: usize, gate: u64, gs: usize, out: u64, os: usize, nq: usize) -> crate::dynamic::attn::AttnArgs {
    crate::dynamic::attn::AttnArgs {
        part,
        S: splits as i32,
        d: 256,
        nq: nq as i32,
        out,
        os: os as i32,
        gate: gate + 512,
        gs: gs as i32,
        g_step: 512,
        ..Default::default()
    }
}

impl KernQx {
    pub(crate) fn load(dev: &Dev) -> Result<KernQx> {
        Ok(KernQx {
            hc_norm: dev.typed()?,
            rows: RowKern::load(dev)?,
            gnorm: dev.typed()?,
            ple_gate: dev.typed()?,
            ple_conv: dev.typed()?,
            ple_conv_rows: dev.typed()?,
            conv_held: dev.typed()?,
            ngram_rows: dev.typed()?,
            ngram_hist: dev.typed()?,
            ngram_lead: dev.typed()?,
            ngram_held: dev.typed()?,
            ngram_norm: dev.typed()?,
            ix_prep: dev.typed()?,
            ix_cmp: dev.typed()?,
            ix_max: dev.typed()?,
            rg_prep: dev.typed()?,
            rg_sum: dev.typed()?,
            rg_pick: dev.typed()?,
            ds_prep: dev.typed()?,
            ds_sum: dev.typed()?,
            ds_pick: dev.typed()?,
            attn_sel: dev.typed()?,
            merge: dev.typed()?,
        })
    }

    /// xn [n, hc d] = x [n, hc, d], its rms over each row's hc d values (a draft head's input: the model's last streams normed as one vector), times (1 + w).
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernels read and write (their comments in kernels/qwen4x.cu).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn hc_norm(&self, s: Stream, x: u64, w: u64, xn: u64, n: usize, d: usize, eps: f32, hc: usize) -> Result<()> {
        streams_fit(d, hc)?;
        launch!(self.hc_norm, [n as u32, 1, 1], [256 * hc as u32, 1, 1], s; x, w, xn, d as i32, eps, hc as i32)
    }

    /// y = silu(y / hc) in place, `count` values.
    ///
    /// # Safety
    /// As `hc_norm`.
    pub(crate) unsafe fn silu4(&self, s: Stream, y: u64, count: usize, hc: usize) -> Result<()> {
        self.rows.run(s, &Rows::new(lists::MEAN_SILU, 1, count as i32).num(0, hc as f32).slot(0, y, 0))
    }

    /// The GDN's gated norm with the sigmoid gate, in place: core [n, nv 128], z rows zs apart, w bf16 [128].
    ///
    /// # Safety
    /// As `hc_norm`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn gnorm(&self, s: Stream, core: u64, z: u64, zs: usize, w: u64, n: usize, nv: usize, eps: f32) -> Result<()> {
        launch!(self.gnorm, [n as u32, nv as u32, 1], [128, 1, 1], s; core, z, zs as i32, w, nv as i32, eps)
    }

    /// The n-gram embedding's gate from the key and value products kv [n, 5 d] and the streams x: Ibis's form (`engram` false: gv and gvn [n, 4 d] for
    /// `ple_conv`), or Engram's (`engram`: the gated value added into x, the weights wk and wq fp32; wc unread), or with `normed` Hunyuan's (Engram's with
    /// the products' biases, the value's norm and weight and each stream's scale beside its gate, all fp32, and a row whose token is the pad left as it is:
    /// `normed`'s bias [5 d], gamma [d], scale [4 d], the rows' tokens tok (int32 [n]) and the pad).
    ///
    /// # Safety
    /// As `hc_norm`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ple_gate(
        &self,
        s: Stream,
        kv: u64,
        x: u64,
        wk: u64,
        wq: u64,
        wc: u64,
        gv: u64,
        gvn: u64,
        n: usize,
        d: usize,
        eps: f32,
        engram: bool,
        normed: Option<GateNormed>,
    ) -> Result<()> {
        if d > 32 * 256 {
            return err(format!("streams of {d}: the n-gram embedding's gate takes up to 8,192"));
        }
        let form = if normed.is_some() { 2 } else { engram as i32 };
        let GateNormed { bias, gamma, scale, tok, pad } = normed.unwrap_or_default();
        launch!(self.ple_gate, [n as u32, 1, 1], [1024, 1, 1], s; kv, x, wk, wq, wc, gv, gvn, d as i32, eps, form, bias, gamma, scale, tok, pad as i32)
    }

    /// Hunyuan's n-gram memory's rows e [n, h row] normed in place, each table's row with its weights w (fp32 [h row]) at f32's epsilon (`qx_ngram_norm`).
    ///
    /// # Safety
    /// As `hc_norm`.
    pub(crate) unsafe fn ngram_norm(&self, s: Stream, e: u64, w: u64, n: usize, h: usize, row: usize) -> Result<()> {
        launch!(self.ngram_norm, [n as u32, 1, 1], [256, 1, 1], s; e, w, h as i32, row as i32)
    }

    /// PLE's dilated convolution of `taps` taps `dilation` rows apart over the n rows (state st [(taps - 1) dilation, c]) and its sum into the streams x.
    ///
    /// # Safety
    /// As `hc_norm`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ple_conv(
        &self,
        s: Stream,
        gvn: u64,
        gv: u64,
        w: u64,
        st: u64,
        x: u64,
        n: usize,
        c: usize,
        (taps, dilation): (usize, usize),
    ) -> Result<()> {
        if taps == 0 || (taps - 1) * dilation > 32 {
            return err(format!("a convolution of {taps} taps {dilation} apart: the kernel keeps up to 32 rows before a row"));
        }
        launch!(self.ple_conv, [(c as u32).div_ceil(256), 1, 1], [256, 1, 1], s; gvn, gv, w, st, x, n as i32, c as i32, taps as i32, dilation as i32)
    }

    /// `ple_conv` of a step's `rows` rows that decode, a token of a sequence each: row r's state at the address `sts` holds at entry r ss (0: a padding row, which touches
    /// no state and leaves its row of x).
    ///
    /// # Safety
    /// As `ple_conv`; `sts` holds `rows` entries `ss` apart, each 0 or a live state of the convolution's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ple_conv_rows(
        &self,
        s: Stream,
        gvn: u64,
        gv: u64,
        w: u64,
        (sts, ss): (u64, usize),
        x: u64,
        rows: usize,
        c: usize,
        (taps, dilation): (usize, usize),
    ) -> Result<()> {
        if taps == 0 || (taps - 1) * dilation > 32 {
            return err(format!("a convolution of {taps} taps {dilation} apart: the kernel keeps up to 32 rows before a row"));
        }
        launch!(self.ple_conv_rows, [(c as u32).div_ceil(256), rows as u32, 1], [256, 1, 1], s; gvn, gv, w, sts, ss as i32, x, c as i32, taps as i32, dilation as i32)
    }

    /// `ple_conv_rows` of sequences whose states are written now and then (kernels/held.cu): `tab` the rows' table of states, rings and words, which state this is and of how many.
    ///
    /// # Safety
    /// As `ple_conv`; the table as `Kern35::conv_held`'s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ple_conv_held(
        &self,
        s: Stream,
        gvn: u64,
        gv: u64,
        w: u64,
        tab: (u64, i32, i32),
        x: u64,
        rows: usize,
        c: usize,
        (taps, dilation): (usize, usize),
    ) -> Result<()> {
        if taps == 0 || (taps - 1) * dilation > 32 {
            return err(format!("a convolution of {taps} taps {dilation} apart: the kernel keeps up to 32 rows before a row"));
        }
        launch!(self.conv_held, [(c as u32).div_ceil(256), rows as u32, 1], [256, 1, 1], s; gvn, gv, w, tab.0, tab.1, tab.2, x, c as i32, taps as i32, dilation as i32)
    }

    /// The n-gram embedding's rows e [n, H row] of a call's n rows of one sequence: their tokens tok (int32), the sequence's `order` - 1 ids before them hist (int32, + 1;
    /// 0: none), the hash's numbers (`hash`: its `order` multipliers, H sizes and H offsets, int64), the table [rows, row] bf16; each token its compressed id first where
    /// `map` (int32 [vocabulary]; 0: none), a segment ended by `eos` where `segments`; then hist moved on past the call (`qx_ngram_rows`, `qx_ngram_hist`).
    ///
    /// # Safety
    /// As `hc_norm`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ngram_rows(
        &self,
        s: Stream,
        tok: u64,
        hist: u64,
        hash: [u64; 3],
        table: u64,
        e: u64,
        n: usize,
        h: usize,
        per: usize,
        row: usize,
        eos: u32,
        (order, map, segments): (usize, u64, bool),
    ) -> Result<()> {
        if !(2..=4).contains(&order) {
            return err(format!("n-grams of order {order}: the kernel takes 2 to 4"));
        }
        let [mult, sizes, offsets] = hash;
        launch!(self.ngram_rows, [n as u32, 1, 1], [256, 1, 1], s; tok, hist, mult, sizes, offsets, table, e, h as i32, per as i32, row as i32, eos as i32, order as i32, map, segments as i32)?;
        self.ngram_hist(s, tok, hist, n, order, map)
    }

    /// The sequence's last `order` - 1 ids hist moved on past a call's n rows tok (`qx_ngram_hist`, each mapped where `map`): `ngram_rows`' last launch, and the
    /// whole of a call whose rows came from a table on the host (src/dynamic/tables.rs).
    ///
    /// # Safety
    /// As `hc_norm`.
    pub(crate) unsafe fn ngram_hist(&self, s: Stream, tok: u64, hist: u64, n: usize, order: usize, map: u64) -> Result<()> {
        launch!(self.ngram_hist, [1, 1, 1], [1, 1, 1], s; tok, hist, n as i32, order as i32, map)
    }

    /// `ngram_rows` of a step's `rows` rows that decode, a token of a sequence each (`qx_ngram_rows_lead`): row r's token tok[r], its sequence's state at the address `sts`
    /// holds at entry r ss (0: a padding row, whose rows of e are zeroed and which touches no state), moved on past the row. `table` 0: the table is the host's, whose
    /// rows are in e already (src/dynamic/tables.rs); the states alone are moved on.
    ///
    /// # Safety
    /// As `ngram_rows`; `sts` holds `rows` entries `ss` apart, each 0 or a live state of the embedding's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ngram_lead(
        &self,
        s: Stream,
        tok: u64,
        (sts, ss): (u64, usize),
        hash: [u64; 3],
        table: u64,
        e: u64,
        rows: usize,
        h: usize,
        per: usize,
        row: usize,
        eos: u32,
        (order, map, segments): (usize, u64, bool),
    ) -> Result<()> {
        // (rows the host gathered, `table` 0: the launch moves the states on alone, any order they hold, kernels/qwen4x.cu `QX_HIST`)
        if !(2..=4).contains(&order) && (table != 0 || !(2..=9).contains(&order)) {
            return err(format!("n-grams of order {order}: the kernel takes 2 to 4"));
        }
        let [mult, sizes, offsets] = hash;
        launch!(self.ngram_lead, [rows as u32, 1, 1], [256, 1, 1], s; tok, sts, ss as i32, mult, sizes, offsets, table, e, h as i32, per as i32, row as i32, eos as i32, order as i32, map, segments as i32)
    }

    /// `ngram_lead` of sequences whose states are written now and then (kernels/held.cu): `tab` as `ple_conv_held`'s.
    ///
    /// # Safety
    /// As `ngram_lead`; the table as `Kern35::conv_held`'s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ngram_held(
        &self,
        s: Stream,
        tok: u64,
        tab: (u64, i32, i32),
        hash: [u64; 3],
        table: u64,
        e: u64,
        rows: usize,
        h: usize,
        per: usize,
        row: usize,
        eos: u32,
        (order, map, segments): (usize, u64, bool),
    ) -> Result<()> {
        if !(2..=4).contains(&order) && (table != 0 || !(2..=9).contains(&order)) {
            return err(format!("n-grams of order {order}: the kernel takes 2 to 4"));
        }
        let [mult, sizes, offsets] = hash;
        launch!(self.ngram_held, [rows as u32, 1, 1], [256, 1, 1], s; tok, tab.0, tab.1, tab.2, mult, sizes, offsets, table, e, h as i32, per as i32, row as i32, eos as i32, order as i32, map, segments as i32)
    }

    /// The indexer's queries (normed, turned) into iq [n, ih dim] and its raw keys into the cache of the executor's pages `ik` at the rows' positions (its
    /// rows through its block table, `ik.1`; 0: none; row r's at `ik.1` + r `ik.2` entries where a step's rows that decode each read their own sequence's).
    ///
    /// # Safety
    /// As `hc_norm`; the table names a block for every position in `pos`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ix_prep_at(
        &self,
        s: Stream,
        qk: u64,
        wq: u64,
        cs: u64,
        sn: u64,
        half: usize,
        pos: u64,
        rope3: (u64, u64),
        iq: u64,
        ik: (u64, u64, usize),
        n: usize,
        ih: usize,
        eps: f32,
        dim: usize,
    ) -> Result<()> {
        index_fits(dim, 1)?;
        launch!(self.ix_prep, [n as u32, ih as u32 + 1, 1], [dim as u32, 1, 1], s; qk, wq, cs, sn, half as i32, pos, rope3.0, rope3.1, iq, ik.0, ik.1, ik.2 as i64, ih as i32, eps, dim as i32)
    }

    /// The keys of the pools of `block` tokens the call's rows complete into pk, on caches of the executor's pages: the raw keys' and the pools' rows through their
    /// block tables (0: none). `rows` > 1: a step's rows that decode, a token of a sequence each (n 1), row r's tables at the tables' r `ik.2` and r `pk.2` entries.
    ///
    /// # Safety
    /// As `hc_norm`; the tables name a block for every position and pool the call reads and writes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ix_cmp_at(
        &self,
        s: Stream,
        ik: (u64, u64, usize),
        wk: u64,
        cs: u64,
        sn: u64,
        half: usize,
        pos: u64,
        rope3: (u64, u64),
        pk: (u64, u64, usize),
        (n, rows): (usize, usize),
        eps: f32,
        dim: usize,
        block: usize,
    ) -> Result<()> {
        index_fits(dim, block)?;
        launch!(self.ix_cmp, [(n as u32).div_ceil(block as u32) + 1, rows as u32, 1], [dim as u32, 1, 1], s;
            ik.0, ik.1, ik.2 as i64, wk, cs, sn, half as i32, pos, rope3.0, rope3.1, pk.0, pk.1, pk.2 as i64, n as i32, eps, dim as i32, block as i32)
    }

    /// The block-max indexer's pick of `n` rows at `pos` (kernels/qwen4x.cu qx_ix_max): for each row and each of the `ih` index heads of `dim`, the blocks of `block`
    /// positions kept (`keep` at most, the row's own and the `local` - 1 before it among them), a bit a block in `mask` [n, ih, `words`], from the queries `iq`
    /// [n, ih dim] and the tokens' keys `pk` (their ring, its block table and, for a step's rows that decode, the entries from a row's table to the next's: 0, one
    /// sequence's rows); `scores` [n, ih, `nb`] fp32 its room. The room is for a context of `nb` blocks: a row past it keeps nothing, and the caller refuses it.
    ///
    /// # Safety
    /// As `hc_norm`; `mask` and `scores` hold n rows of the sizes above; the table names a block for every position a row sees.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ix_max_at(
        &self,
        s: Stream,
        iq: u64,
        pk: (u64, u64, usize),
        pos: u64,
        scores: u64,
        mask: u64,
        n: usize,
        (ih, dim): (usize, usize),
        (block, keep, local): (usize, usize, usize),
        (nb, words): (usize, usize),
    ) -> Result<()> {
        index_fits(dim, block)?;
        if ih == 0 || keep == 0 || local == 0 || local > keep || nb == 0 || nb > 32 * words {
            return err(format!(
                "a block-max indexer of {ih} heads keeping {keep} blocks ({local} of them the query's own and those before it) of {nb} in a mask of {words} words"
            ));
        }
        launch!(self.ix_max, [n as u32, ih as u32, 1], [256, 1, 1], s;
            iq, pk.0, pk.1, pk.2 as i64, pos, scores, mask, ih as i32, dim as i32, block as i32, keep as i32, local as i32, nb as i32, words as i32)
    }

    /// The regions indexer's queries, key and gate of `n` rows at `pos` (kernels/qwen4x.cu qx_rg_prep): of the rows `x` (`xs` apart: `ih` query heads of `dim`,
    /// the key, its gate, a weight a head), each query head normed at `eps.0` times `wq` (1 + `wq` where `plus`) and the key by the LayerNorm of `wk` and `bk`
    /// at `eps.1`, their first `turned` channels turned at the row's position by the rotary of `theta` over those channels; the queries into `iq`
    /// [n, ih dim] fp32, the key (fp32) and the gate (bf16) into the row of the position of the ring `tk` (its block table and, for a step's rows that decode,
    /// the entries from a row's table to the next's).
    ///
    /// # Safety
    /// As `hc_norm`; `iq` holds n rows of ih dim fp32; the table names a block for every position in `pos`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn rg_prep_at(
        &self,
        s: Stream,
        (x, xs): (u64, usize),
        (wq, wk, bk): (u64, u64, u64),
        (theta, turned): (f64, usize),
        pos: u64,
        iq: u64,
        tk: (u64, u64, usize),
        n: usize,
        (ih, dim): (usize, usize),
        eps: (f32, f32),
        plus: bool,
    ) -> Result<()> {
        index_fits(dim, 1)?;
        if ih == 0 || turned == 0 || !turned.is_multiple_of(2) || turned > dim || xs < (ih + 2) * dim + ih {
            return err(format!("a regions indexer of {ih} heads of {dim}, {turned} channels turned, in rows of {xs}"));
        }
        launch!(self.rg_prep, [n as u32, ih as u32 + 1, 1], [dim as u32, 1, 1], s;
            x, xs as i32, wq, wk, bk, theta, turned as i32, pos, iq, tk.0, tk.1, tk.2 as i64, ih as i32, dim as i32, eps.0, eps.1, plus as i32)
    }

    /// The summaries of the regions of `block` positions the call's rows close (kernels/qwen4x.cu qx_rg_sum), from the tokens' keys and gates in `tk` into
    /// `sm` (a region's `dim` fp32 the rows of its positions, `dim` / `block` fp32 each), each ring through its block table. `rows` > 1: a step's rows that decode, a token of a sequence each (n 1), as
    /// `ix_cmp_at`.
    ///
    /// # Safety
    /// As `hc_norm`; the tables name a block for every position and region the call reads and writes.
    pub(crate) unsafe fn rg_sum_at(
        &self,
        s: Stream,
        tk: (u64, u64, usize),
        sm: (u64, u64, usize),
        pos: u64,
        (n, rows): (usize, usize),
        dim: usize,
        block: usize,
    ) -> Result<()> {
        index_fits(dim, block)?;
        launch!(self.rg_sum, [(n as u32).div_ceil(block as u32) + 1, rows as u32, 1], [dim as u32, 1, 1], s;
            tk.0, tk.1, tk.2 as i64, sm.0, sm.1, sm.2 as i64, pos, n as i32, dim as i32, block as i32)
    }

    /// The regions indexer's pick of `n` rows at `pos` (kernels/qwen4x.cu qx_rg_pick): for each row and each of the `groups` key-value heads, the regions of
    /// `block` positions kept (the `keep` best closed ones by the head's `per` index heads' weighted scores, and the row's own), a bit a region in `mask`
    /// [n, groups, `words`], from the queries `iq` [n, groups per dim] fp32, the heads' weights `w` (bf16, a row's `ws` after the one before's) and the
    /// summaries `sm` (their ring, its block table and the entries from a row's table to the next's); `scores` [n, groups, `nb`] fp32 its room.
    ///
    /// # Safety
    /// As `hc_norm`; `mask` and `scores` hold n rows of the sizes above; the table names a block for every region a row sees.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn rg_pick_at(
        &self,
        s: Stream,
        iq: u64,
        (w, ws): (u64, usize),
        sm: (u64, u64, usize),
        pos: u64,
        scores: u64,
        mask: u64,
        n: usize,
        (groups, per, dim): (usize, usize, usize),
        (block, keep): (usize, usize),
        (nb, words): (usize, usize),
    ) -> Result<()> {
        index_fits(dim, block)?;
        if groups == 0 || per == 0 || keep == 0 || nb == 0 || nb > 32 * words {
            return err(format!("a regions indexer of {groups} groups of {per} heads keeping {keep} regions of {nb} in a mask of {words} words"));
        }
        launch!(self.rg_pick, [n as u32, groups as u32, 1], [256, 1, 1], s;
            iq, w, ws as i32, sm.0, sm.1, sm.2 as i64, pos, scores, mask, groups as i32, per as i32, dim as i32, block as i32, keep as i32, nb as i32, words as i32)
    }

    /// DASH's router's query and key of `n` rows at `pos` (kernels/qwen4x.cu qx_ds_prep): of the rows `x` (`xs` apart: the query, then the key, `dim` each), each
    /// by the RMS norm at `eps` times one plus its weight (`wq`, `wk`), held to +-1e4 and rounded to bf16, and turned in bf16 arithmetic at the row's position by the rotary of `theta` whose first
    /// `turned` pairs turn at exponents over `freq_dim`; the query into `iq` [n, dim] fp32, the key into the row of the position of the ring `tk` (its block
    /// table and, for a step's rows that decode, the entries from a row's table to the next's). `pages`: the theta the pairs after those turn by the row's
    /// page at, and the rows' places in pages (`dynamic::Dyn::rope3`; 0: none, the pairs not turned).
    ///
    /// # Safety
    /// As `hc_norm`; `iq` holds n rows of dim fp32; the table names a block for every position in `pos`; `pages` holds six i32 a row, or is 0.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ds_prep_at(
        &self,
        s: Stream,
        (x, xs): (u64, usize),
        (wq, wk): (u64, u64),
        (theta, freq_dim, turned): (f64, usize, usize),
        pos: u64,
        iq: u64,
        tk: (u64, u64, usize),
        n: usize,
        dim: usize,
        eps: f32,
        pages: (f64, u64),
    ) -> Result<()> {
        index_fits(dim, 1)?;
        if freq_dim == 0 || turned > dim / 2 || xs < 2 * dim || (pages.1 != 0 && !(pages.0 > 0.0)) {
            return err(format!("a DASH router of a head of {dim}, {turned} pairs turned at exponents over {freq_dim}, in rows of {xs}"));
        }
        launch!(self.ds_prep, [n as u32, 2, 1], [dim as u32, 1, 1], s;
            x, xs as i32, wq, wk, theta, freq_dim as i32, turned as i32, pos, iq, tk.0, tk.1, tk.2 as i64, dim as i32, eps, pages.0, pages.1)
    }

    /// The summaries of the blocks of `block` positions the call's rows close (kernels/qwen4x.cu qx_ds_sum), from the tokens' keys in `tk` and the learned
    /// vector `cls` into `sm` (a block's `dim` fp32 the rows of its last `span` positions, `dim` / `span` fp32 each), each ring through its block table.
    /// `rows` > 1: a step's rows that decode, a token of a sequence each (n 1), as `rg_sum_at`.
    ///
    /// # Safety
    /// As `hc_norm`; the tables name a block for every position and block the call reads and writes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ds_sum_at(
        &self,
        s: Stream,
        tk: (u64, u64, usize),
        cls: u64,
        sm: (u64, u64, usize),
        pos: u64,
        (n, rows): (usize, usize),
        dim: usize,
        (block, span): (usize, usize),
    ) -> Result<()> {
        dash_fits(dim, block, span)?;
        launch!(self.ds_sum, [(n as u32).div_ceil(block as u32) + 1, rows as u32, 1], [dim as u32, 1, 1], s;
            tk.0, tk.1, tk.2 as i64, cls, sm.0, sm.1, sm.2 as i64, pos, n as i32, dim as i32, block as i32, span as i32)
    }

    /// DASH's pick of the `n` rows from row `row0` of `pos` (kernels/qwen4x.cu qx_ds_pick), rows of a sequence whose prompt is `prompt` tokens (`i32::MAX`:
    /// every key may be remote): each row's mask of the positions it reads, the same for each of the `nk` key-value heads (`mask` [rows, nk, `words`], a bit a
    /// position), and the bias of each block of `block` positions it reads (`scores` [rows, `nb`] fp32), from the queries `iq` [rows, dim] fp32, the tokens'
    /// keys `tk`, the blocks' summaries `sm` (each ring, its block table and the entries from a row's table to the next's) and the learned vector `cls`.
    /// `route`: the remote blocks read, the blocks the entmax is over, the local window in blocks; `by`: the layer's scale over sqrt(dim). `rpos`: the rows'
    /// places in pages (`dynamic::Dyn::rope3`), whose page's image tokens' blocks are the remote ones where any is; 0: none.
    ///
    /// # Safety
    /// As `hc_norm`; `mask` and `scores` hold the rows of the sizes above; the tables name a block for every position a row sees; `rpos` holds six i32 a
    /// row of `pos`, or is 0.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn ds_pick_at(
        &self,
        s: Stream,
        iq: u64,
        tk: (u64, u64, usize),
        sm: (u64, u64, usize),
        cls: u64,
        pos: u64,
        (scores, mask): (u64, u64),
        (row0, n, nk): (usize, usize, usize),
        (dim, block, span): (usize, usize, usize),
        (keep, top_m, local): (usize, usize, usize),
        prompt: i32,
        (by, floor, sigma): (f32, f32, f32),
        (nb, words): (usize, usize),
        rpos: u64,
    ) -> Result<()> {
        dash_fits(dim, block, span)?;
        if keep == 0 || top_m < keep || top_m > DASH_TOP_M || local == 0 || nk == 0 || nb == 0 || words == 0 || !(sigma > 0.0) || !(floor > 0.0) {
            return err(format!(
                "a DASH router reading {keep} blocks of the {top_m} best beside {local} local ones, a floor of {floor} and a sigma of {sigma}, for {nk} \
                 key-value heads in masks of {words} words over {nb} blocks: up to {DASH_TOP_M} blocks under the entmax"
            ));
        }
        launch!(self.ds_pick, [n as u32, 1, 1], [256, 1, 1], s;
            iq, tk.0, tk.1, tk.2 as i64, sm.0, sm.1, sm.2 as i64, cls, pos, scores, mask, row0 as i32, nk as i32, dim as i32, block as i32, span as i32,
            keep as i32, top_m as i32, local as i32, prompt, by, floor, sigma, nb as i32, words as i32, rpos)
    }

    /// The gated attention of the n rows over the tokens sel/cnt picked (in `splits` parts merged by attn_merge where more than one: `part` holds n nq splits 258
    /// floats), over a cache of the executor's pages: kc and vc's rows through their block table (`kv.2`, 0: none), position p's at row tab[p / 16] 16 + p % 16; row r's
    /// table at `kv.2` + r `kv.3` entries where a step's rows that decode each read their own sequence's.
    ///
    /// # Safety
    /// As `hc_norm`; the table names a block for every position picked.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn attn_sel_at(
        &self,
        s: Stream,
        q: u64,
        qs: usize,
        gate: u64,
        gs: usize,
        kv: (u64, u64, u64, usize),
        sel: u64,
        cnt: u64,
        tmax: usize,
        out: u64,
        os: usize,
        nq: usize,
        nk: usize,
        part: u64,
        splits: usize,
        n: usize,
    ) -> Result<()> {
        let g = (nq / nk) as u32;
        let smem = (QX_KB * (QX_KS + 128) + 128 * g) * 4;
        let sl2 = (1.0f64 / 16.0 * std::f64::consts::LOG2_E) as f32;
        launch!(self.attn_sel, [n as u32, nk as u32, splits as u32], [32 * g, 1, 1], smem smem, s; q, qs as i32, gate, gs as i32, kv.0, kv.1, kv.2, kv.3 as i64, sel, cnt, tmax as i32, out, os as i32, nq as i32, nk as i32, sl2, part, splits as i32)?;
        if splits > 1 {
            launch!(self.merge, [n as u32, nq as u32, 1], [256, 1, 1], s; merge_args(part, splits, gate, gs, out, os, nq))?;
        }
        Ok(())
    }
}

/// The blocks DASH's entmax is over at most, and the positions of a block at most (kernels/qwen4x.cu QX_DS_M, QX_DS_B).
pub(crate) const DASH_TOP_M: usize = 32;
pub(crate) const DASH_BLOCK: usize = 64;

/// The positions whose rows hold a DASH block's summary (`dynamic::picked::IdxDash`): the block's last ones, all of them where the block divides the 16
/// positions of a block of a sequence's table, its last 16 where it is a multiple of them.
pub(crate) fn dash_span(block: usize) -> Option<usize> {
    let table = crate::dynamic::pages::BLOCK;
    match block {
        0 => None,
        b if table.is_multiple_of(b) => Some(b),
        b if b.is_multiple_of(table) => Some(table),
        _ => None,
    }
}

/// Whether the kernels of DASH's router take heads of `dim` in blocks of `block` positions whose summaries are held in `span` rows.
pub(crate) fn dash_fits(dim: usize, block: usize, span: usize) -> Result<()> {
    index_fits(dim, 1)?;
    if block == 0 || block > DASH_BLOCK || dash_span(block) != Some(span) || !dim.is_multiple_of(span) {
        return err(format!(
            "a DASH router of a head of {dim} in blocks of {block} positions (summaries in {span} rows): blocks of up to {DASH_BLOCK} positions that divide \
             a table's 16 or are a multiple of them, a head their rows divide"
        ));
    }
    Ok(())
}

/// The indexer's kernels take heads of a multiple of 32 up to 1,024 values (a thread each) over pools of at least one token.
pub fn index_fits(dim: usize, block: usize) -> Result<()> {
    if dim == 0 || dim > 1024 || !dim.is_multiple_of(32) || block == 0 {
        return err(format!("index heads of {dim} over pools of {block}: the kernels take heads of a multiple of 32 up to 1,024"));
    }
    Ok(())
}

/// The gated residuals' kernels take 1 to 4 streams of up to 4,096 values (a block's 256 threads a stream, 16 values a thread).
pub fn streams_fit(d: usize, hc: usize) -> Result<()> {
    if !(1..=4).contains(&hc) || d > 16 * 256 {
        return err(format!("{hc} streams of {d}: the kernels take 1 to 4 streams of up to 4,096"));
    }
    Ok(())
}
