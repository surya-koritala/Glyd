//! The sparse attention whose indexer is mean-pooled (`runtime::kinds::IndexForm::Mean`, Qwen3.8-Flash-Next's QSA) on the executor: `Op::IdxMean`, the indexer's queries,
//! its raw keys and its pools' keys (each pool of 4 tokens the mean of their raw keys, normed and rotated at its first position); `Op::IdxPick` with `IdxKeys::Pools`, every
//! indexer's pick (kernels/mla.cu `idx_score`, `idx_pick`), unweighted: the best pools' tokens and the open pool's; then the attention kind's preparation (`Op::Attn` with
//! `picked`) of the queries, and of the keys and values into its ring, and the attention over the picked tokens with the in-query gate (src/kern/picks.rs).
//! The keys and values, the raw keys and the pools' keys are rings (the pools' `Ring::entries` of 4 tokens), paged as every attention's (R4b): each read and written
//! through the sequence's block table where it has one.
//!
//! And the sparse attention whose indexer keeps blocks by their best key, a choice a key-value head (`IndexForm::Max`, MiniMax's): `Op::IdxMean` over pools of ONE
//! token (the index queries normed and turned; each token's key normed and turned at its own position, its pool's key), `Op::IdxPick` with `IdxKeys::BlockMax`
//! (kernels/qwen4x.cu `qx_ix_max`: a mask of the blocks each index head keeps, `KeptRun`), then the attention kind's own operation reading the mask
//! (`AttnOp::kept`: the warp kernels, kernels/attn.cu `at_kept`), each key-value head's query heads over the tokens of its index head's blocks.
//!
//! And the sparse attention whose indexer keeps closed regions of positions by their summaries (`IndexForm::Regions`, Step5's): `Op::IdxRegions` (kernels/qwen4x.cu
//! `qx_rg_prep`: the index queries normed and turned, each token's key normed by its LayerNorm and turned, and its gate; `qx_rg_sum`: the summary of each region
//! the call's rows close), `Op::IdxPick` with `IdxKeys::Regions` (`qx_rg_pick`: each key-value head's group of index heads keeps the best closed regions by their
//! weighted scores and the query's own, in the block-max indexer's masks, `KeptRun`), then the same attention over the masks (`AttnOp::kept`). With the
//! release's roundings (bf16 values, summaries and scored queries E4M3), as the CPU reference of the kind; a token's key and gate and a region's summary are rings, paged as every attention's (the
//! summaries' a row a position, so that every ring's block is the same positions').
//!
//! And DASH sparse attention (`IndexForm::Dash`, Unlimited OCR's second release's): `Op::IdxDash` (kernels/qwen4x.cu `qx_ds_prep`: the router's query and each
//! token's key, normed, held to the clamp and turned by the attention's rotary; `qx_ds_sum`: the summary of each block of positions the call's rows close,
//! its keys weighed by the softmax of their products with the learned vector), `Op::IdxPick` with `IdxKeys::Dash` (`qx_ds_pick`: the remote blocks of the
//! best scores, their 1.5-entmax priors, the blocks read and their biases; a mask a row of the positions it reads, the local window's and the read blocks',
//! and a bias a block, `KeptRun`), then the attention over the masks whose scores take the biases (`AttnOp::dash`, kernels/attn.cu `AttnArgs::pbias`). A
//! router query or key is a bf16 value at the kind's three points (its product, its normed value, its rotary) and everything after them is fp32, as the
//! CPU reference of the kind. A block's summary is the rows of its last positions in a ring of the
//! pages, so it is made once, by the row that closes it, whatever a sequence's prompt; the block a prompt ends in is summarised by the pick itself.

use super::attn::{under_budget, AttnArgs, AttnOp, PromptSums};
use super::{copy_d2d_async, Dyn, IdxKeys, IdxPick, ModelDesc, Op, Part, Slot};
use crate::dev::Buf;
use crate::ffi::{err, Error, Result};
use crate::kern::picks::{Ask, Index};

/// The indexer over closed regions (`runtime::kinds::IndexForm::Regions`, Step5's) as `Op::IdxRegions` runs it on the index product's rows in Qr (`row` wide:
/// `heads` query heads of `dim`, the token's key, its gate, a weight a head, then the zero rows the product is padded with): each query head by the RMS norm at
/// `eps.0` times the small tensor `q_norm` (1 + it where `q_plus`), the key by the LayerNorm of `k_norm` and `k_bias` at `eps.1` (the three bf16 [dim]), the
/// first `turned` channels of each turned at the token's position by the rotary of `theta` over those channels alone; the queries into Iq (their E4M3 values in fp32, `heads` `dim` a
/// row), the key (its bf16 value in fp32) and the gate (bf16) into ring `keys` (a token a row of 3 `dim` bf16 values' room), and the summary of each region of
/// `block` positions the call's rows close into ring `sums` (`dim` E4M3 values in fp32 a region, held as a ring of `dim` / `block` fp32 a position: a region's summary is its positions' rows, in
/// the block of the sequence's pages its tokens are in, `block` dividing a block's positions).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IdxRegions {
    pub heads: usize,
    pub dim: usize,
    pub block: usize,
    pub row: usize,
    pub q_norm: usize,
    pub q_plus: bool,
    pub k_norm: usize,
    pub k_bias: usize,
    pub theta: f64,
    pub turned: usize,
    pub eps: (f32, f32),
    pub keys: usize,
    pub sums: usize,
}

/// DASH's router (`runtime::kinds::IndexForm::Dash`) as `Op::IdxDash` runs it on the router's product's rows in Qr (`row` wide: the query, then the token's
/// key, `dim` each, then the zero rows the product is padded with): each by the RMS norm at `eps` times one plus the small tensor `q_norm` or `k_norm`
/// (bf16 [dim]), held to +-1e4 and rounded to bf16, and turned in bf16 arithmetic at the token's position by the attention's rotary (`theta`, its first `turned` pairs at exponents over
/// `freq_dim`; the pairs after them, the page's, turned at `pages` by the token's page where the model reads images as pages (`Dyn::rope3`), and else not
/// turned: every token of a prompt of text is in page 0); the query into Iq (fp32, `dim` a row), the key
/// into ring `keys` (its bf16 values in fp32: 2 `dim` bf16 values' room a token), and the summary of each block of `block` positions the call's rows close (its keys' mean
/// weighed by the softmax of their products with the small tensor `cls`) into ring `sums`: `dim` fp32 a block, held in the rows of the block's last `span`
/// positions (`kern::qwen4x::dash_span`), `dim` / `span` fp32 each, which one block of the sequence's pages holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IdxDash {
    pub dim: usize,
    pub block: usize,
    pub span: usize,
    pub row: usize,
    pub q_norm: usize,
    pub k_norm: usize,
    pub cls: usize,
    pub theta: f64,
    pub freq_dim: usize,
    pub turned: usize,
    /// The theta of the page's pairs (`kinds::PageAxis::theta`).
    pub pages: f64,
    pub eps: f32,
    pub keys: usize,
    pub sums: usize,
}

/// What DASH's pick reads its blocks by (`IdxKeys::Dash`): the attention's key-value heads (a mask each, the same), the local window in blocks, the
/// blocks the 1.5-entmax is over, the layer's scale over sqrt(dim) (`by`), the least prior a block read is biased by and the divisor of the centred
/// log priors, the rows that hold a block's summary (`IdxDash::span`), and whether the attention's window keeps the prompt (`windowed`: the keys from
/// the sequence's prompt's end on are then remote to no row, and the pick is told each row's sequence's prompt length when it is launched).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DashRoute {
    pub nk: usize,
    pub local: usize,
    pub top_m: usize,
    pub by: f32,
    pub floor: f32,
    pub sigma: f32,
    pub span: usize,
    pub windowed: bool,
}

/// The rows whose scores the picks' room holds at a time: enough that a launch of them fills a GPU (a block of 1,024 threads a row chooses among a row's scores), and
/// an eighth of a chunk's, whose scores over a context of 262,144 tokens in blocks of four are 512 MiB.
const SCORED: usize = 256;

/// The picks' room for a chunk's rows: the pools' scores [`scored`, emax] fp32 of the rows picked for at a time, each row's picked tokens [rows, sk] and their count, and a
/// head weight of one for each of the indexer's heads (the unweighted scores read the same row for every query).
pub(super) struct PickRun {
    pub scores: Buf,
    pub scored: usize,
    pub emax: usize,
    pub sel: Buf,
    pub sk: usize,
    pub cnt: Buf,
    pub ones: Buf,
    /// The positions whose rows read every token up to their own, whatever the scores (`IdxPick::whole_below`, the same for every layer of the model).
    pub whole: std::cell::Cell<usize>,
    /// How many layers' prompt rows have taken plain attention for it so far (`Dyn::whole_took`).
    pub took: std::cell::Cell<usize>,
}

impl PickRun {
    /// The picked tokens a row has room for: those of the entries it keeps, and of the open one after them.
    fn picked(x: &IdxPick) -> usize {
        x.top_k * x.ratio + x.ratio - 1
    }

    /// The bytes one more row of a pass takes of the picks' room for the pick `x`: its picked tokens and their count, whatever the context is, for the scores are made `SCORED` rows at a time. None: a pick
    /// that this room does not hold (a weighted one's), or whose masks grow with the context (`KeptRun`).
    pub(super) fn row_bytes(x: &IdxPick) -> Option<usize> {
        (!x.weighted && !KeptRun::takes(x)).then(|| 4 * PickRun::picked(x) + 4)
    }

    /// The room of the description's unweighted picks for chunks of `ch` rows (None: it has none).
    pub(super) fn new(d: &ModelDesc, ch: usize) -> Result<Option<PickRun>> {
        let picks: Vec<&IdxPick> = d
            .layers
            .iter()
            .flatten()
            .filter_map(|op| if let Op::IdxPick(x) = op { Some(x) } else { None })
            .filter(|x| !x.weighted && !KeptRun::takes(x))
            .collect();
        let Some(first) = picks.first() else { return Ok(None) };
        if picks.iter().any(|x| x.ratio != first.ratio || x.top_k != first.top_k || x.heads != first.heads || !x.expand || !x.tail) {
            return err("unweighted indexers of other pools or picks in one model: not an operation of this executor");
        }
        let (emax, sk) = (d.max_pos / first.ratio + 1, PickRun::picked(first));
        let ones = Buf::new(first.heads * 2)?;
        ones.write(0, &vec![0x3f80u16; first.heads])?;
        let scored = ch.min(SCORED);
        Ok(Some(PickRun {
            scores: Buf::new(scored * emax * 4)?,
            scored,
            emax,
            sel: Buf::new(ch * sk * 4)?,
            sk,
            cnt: Buf::new(ch * 4)?,
            ones,
            whole: std::cell::Cell::new(first.whole_below().unwrap_or(0)),
            took: std::cell::Cell::new(0),
        }))
    }
}

/// The picks that the later passes of a draft head read again: those its first pass made for each sequence's last row, one row's list a sequence, in the order of the pass that reads them. A later pass goes on
/// from that row by the guess after it, and chooses nothing anew: its rows' keys and pools are written as ever (`Op::IdxMean`), for the steps after it, and the choice alone is left out (`Op::IdxPick`). After
/// vLLM, whose draft heads take over their first pass's picks so where its option index_share_for_mtp_iteration is on (vllm/v1/worker/gpu/spec_decode/mtp/speculator.py). A guess is made of a few tokens fewer
/// then, those guessed since; every guess is checked by the model, so that no reply changes. A row before the position from which an indexer leaves tokens out reads every token up to its own
/// (`PickRun::whole`), and no list.
///
/// A development build's GLYD_ENGINE_HEAD_PICKS=0: every pass picks for itself.
pub(super) struct KeptPicks {
    sel: Buf,
    cnt: Buf,
    room: usize,
    rows: usize,
    /// Whether the pass that runs now reads them.
    read: std::cell::Cell<bool>,
}

impl KeptPicks {
    /// The pick whose lists the later passes of the head `h` read again: its one indexer's, of pooled keys. None: a head with no such indexer, or with more than one, whose rows' lists share a room; and one
    /// that leaves the states its next pass goes on from at other rows than it made them at (`head::left`), by which the lists are named.
    fn of(h: &ModelDesc) -> Option<&IdxPick> {
        let mut picks = h.layers.iter().flatten().filter_map(|op| if let Op::IdxPick(x) = op { Some(x) } else { None });
        let x = picks.next().filter(|x| !x.weighted && matches!(x.keys, IdxKeys::Pools(_)))?;
        let stays = super::head::left(h, 3, &[1], false).1 == [1];
        (stays && picks.next().is_none() && crate::tune!("GLYD_ENGINE_HEAD_PICKS").as_deref() != Some("0")).then_some(x)
    }

    /// The bytes a row of a step takes of them, for the draft head `h`.
    pub(super) fn row_bytes(h: &ModelDesc) -> usize {
        KeptPicks::of(h).map_or(0, |x| 4 * PickRun::picked(x) + 4)
    }

    /// Room for the lists of `rows` rows of the head `h`, where its later passes read them.
    pub(super) fn new(h: &ModelDesc, rows: usize) -> Result<Option<KeptPicks>> {
        let Some(room) = KeptPicks::of(h).map(PickRun::picked) else { return Ok(None) };
        Ok(Some(KeptPicks { sel: Buf::zeroed(4 * rows * room)?, cnt: Buf::zeroed(4 * rows)?, room, rows, read: Default::default() }))
    }
}

/// The block-max indexers' room for a chunk's rows (`IdxKeys::BlockMax`): each row's masks, a bit a block of positions for each of the pick's index heads (a
/// key-value head each), which the pick writes and the attention after it reads, and the blocks' scores the pick chooses by. One room for every layer, made for
/// the largest of them (their heads and blocks may differ by layer): a layer's rows lie in it at the layer's own widths, and `at` refuses by name rows or widths
/// past it. A DASH pick's rows lie in it too (`at_dash`): a mask a key-value head of a bit a position, as a window's that keeps the prompt, and in the scores'
/// room a bias a block of positions.
pub(super) struct KeptRun {
    pub mask: Buf,
    pub scores: Buf,
    /// The rows it holds, the most mask words and scores a row of any layer, and the positions a sequence holds at most.
    rows: usize,
    words: usize,
    most: usize,
    positions: usize,
}

/// Where a block-max pick's rows lie in the room: the blocks of the context and a head's mask words, the rows' masks and scores.
pub(super) struct KeptAt {
    pub nb: usize,
    pub words: usize,
    pub mask: u64,
    pub scores: u64,
}

impl KeptRun {
    /// Whether `x` is a pick that writes masks: the block-max indexer's, or the regions indexer's (a mask a key-value head, a bit a region).
    pub(super) fn takes(x: &IdxPick) -> bool {
        matches!(x.keys, IdxKeys::BlockMax { .. } | IdxKeys::Regions { .. } | IdxKeys::Dash { .. })
    }

    /// The blocks of `block` positions a context of `positions` has, and the words of a mask of them.
    pub(super) fn shape(positions: usize, block: usize) -> (usize, usize) {
        let nb = positions.div_ceil(block.max(1)).max(1);
        (nb, nb.div_ceil(32))
    }

    /// The room of the description's block-max picks for chunks of `ch` rows of sequences of at most `positions` positions (None: it has none), made for the
    /// layer whose rows are the widest.
    pub(super) fn new(d: &ModelDesc, ch: usize, positions: usize) -> Result<Option<KeptRun>> {
        let picks: Vec<&IdxPick> =
            d.layers.iter().flatten().filter_map(|op| if let Op::IdxPick(x) = op { Some(x) } else { None }).filter(|x| KeptRun::takes(x)).collect();
        // (the attentions whose window keeps the prompt: their masks a bit a position for each key-value head, and no scores, `AttnOp::prompt_kept`)
        let prompts: Vec<&AttnOp> =
            d.layers.iter().flatten().filter_map(|op| if let Op::Attn(a) = op { Some(a) } else { None }).filter(|a| a.prompt_kept.is_some()).collect();
        if picks.is_empty() && prompts.is_empty() {
            return Ok(None);
        }
        let (mut words, mut most) = (0, 0);
        for x in &picks {
            // (DASH's: a mask a key-value head of a bit a position, and a bias a block)
            if let IdxKeys::Dash { route, .. } = x.keys {
                (words, most) = (words.max(route.nk * KeptRun::shape(positions, 1).1), most.max(KeptRun::shape(positions, x.ratio).0));
                continue;
            }
            let (nb, w) = KeptRun::shape(positions, x.ratio);
            (words, most) = (words.max(x.heads * w), most.max(x.heads * nb));
        }
        for a in &prompts {
            words = words.max(a.nk * KeptRun::shape(positions, 1).1);
        }
        Ok(Some(KeptRun { mask: Buf::zeroed(ch * words * 4)?, scores: Buf::zeroed((ch * most * 4).max(4))?, rows: ch, words, most, positions }))
    }

    /// The masks and scores of `n` rows from row `row0` of a pick of `heads` heads over blocks of `block` positions: refused where the room does not hold them.
    pub(super) fn at(&self, heads: usize, block: usize, row0: usize, n: usize) -> Result<KeptAt> {
        self.at_scored(heads, block, row0, n, true)
    }

    /// `at`; with `scored` false, the masks alone, of an operation that makes no scores (a window that keeps the prompt: `Dyn::prompt_masks`).
    pub(super) fn at_scored(&self, heads: usize, block: usize, row0: usize, n: usize, scored: bool) -> Result<KeptAt> {
        let (nb, words) = KeptRun::shape(self.positions, block);
        if row0 + n > self.rows || heads * words > self.words || (scored && heads * nb > self.most) {
            return err(format!(
                "the block-max indexer's masks of rows {row0} to {} of {heads} heads over {nb} blocks: the room holds {} rows of {} mask words and {} scores",
                row0 + n,
                self.rows,
                self.words,
                self.most
            ));
        }
        Ok(KeptAt { nb, words, mask: self.mask.ptr + (row0 * heads * words * 4) as u64, scores: self.scores.ptr + (row0 * heads * nb * 4) as u64 })
    }

    /// The masks and biases of `n` rows from row `row0` of a DASH pick for `nk` key-value heads over blocks of `block` positions: a row's masks a bit a
    /// position for each head (`KeptAt::words` a head), its biases one a block (`KeptAt::nb`). The addresses are the room's first row's: the pick's and
    /// the attention's kernels are told the row. Refused where the room does not hold them.
    pub(super) fn at_dash(&self, nk: usize, block: usize, row0: usize, n: usize) -> Result<KeptAt> {
        let ((nb, _), (_, words)) = (KeptRun::shape(self.positions, block), KeptRun::shape(self.positions, 1));
        if row0 + n > self.rows || nk * words > self.words || nb > self.most {
            return err(format!(
                "a DASH router's masks of rows {row0} to {} of {nk} heads over {nb} blocks: the room holds {} rows of {} mask words and {} biases",
                row0 + n,
                self.rows,
                self.words,
                self.most
            ));
        }
        Ok(KeptAt { nb, words, mask: self.mask.ptr + (row0 * nk * words * 4) as u64, scores: self.scores.ptr + (row0 * nb * 4) as u64 })
    }
}

impl Dyn {
    /// The room of the picks that the later passes of the draft head read again, where the pass of `p` is the head's.
    fn picks_of_head(&self, p: &Part) -> Option<&KeptPicks> {
        self.follows.as_ref().and_then(|f| f.picks.as_ref()).filter(|_| !std::ptr::eq(p, &self.big))
    }

    /// Where the lists of the rows of the pass of `p` are, and their counts: those kept, in a pass that reads them, or those it picked.
    fn picks_at(&self, p: &Part, r: &PickRun) -> (u64, u64) {
        self.picks_of_head(p).filter(|k| k.read.get()).map_or((r.sel.ptr, r.cnt.ptr), |k| (k.sel.ptr, k.cnt.ptr))
    }

    /// The room of the kept picks with that of a pass's own, for `n` rows. None: every pass of the head picks for itself.
    fn picks_to_keep(&self, n: usize) -> Result<Option<(&KeptPicks, &PickRun)>> {
        let (Some(k), Some(r)) = (self.follows.as_ref().and_then(|f| f.picks.as_ref()), self.picks.as_ref()) else { return Ok(None) };
        if n > k.rows || k.room != r.sk {
            return err(format!("{n} rows' picks of {} tokens kept, where the room holds {} of {}", r.sk, k.rows, k.room));
        }
        Ok(Some((k, r)))
    }

    /// The lists of the `n` rows of the head's first pass that `pairs` names on the GPU, each behind its place among the `n`, for the passes after it.
    ///
    /// # Safety
    /// That pass is queued on the engine's stream, and no other that picks since; `pairs` holds n pairs of its rows and places below n.
    pub(super) unsafe fn keep_picks(&self, n: usize, pairs: u64) -> Result<()> {
        let Some((k, r)) = self.picks_to_keep(n)? else { return Ok(()) };
        let x = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        // (a check's planted fault: the lists of the rows behind them)
        let by = if crate::tune!("GLYD_ENGINE_HEAD_PICKS").as_deref() == Some("beside") { 4 } else { 0 };
        x.picks.keep(self.dev.stream, (r.sel.ptr + by * r.sk as u64, r.cnt.ptr + by), r.sk, pairs, n, (k.sel.ptr, k.cnt.ptr))
    }

    /// The same of the pass's `rows`, in rising order, which the host knows: of the head's `first` pass, or of a later one, whose rows have their lists here already.
    ///
    /// # Safety
    /// As `keep_picks`; the rows are the pass's.
    pub(super) unsafe fn keep_picks_of(&self, rows: &[usize], first: bool) -> Result<()> {
        let Some((k, r)) = self.picks_to_keep(rows.len())? else { return Ok(()) };
        let (sel, cnt) = if first { (r.sel.ptr, r.cnt.ptr) } else { (k.sel.ptr, k.cnt.ptr) };
        for (to, &row) in rows.iter().enumerate().filter(|&(to, &row)| first || to != row) {
            // (each to a place that no later one is read from)
            copy_d2d_async(k.sel.ptr + (4 * to * k.room) as u64, sel + (4 * row * k.room) as u64, 4 * k.room, self.dev.stream)?;
            copy_d2d_async(k.cnt.ptr + 4 * to as u64, cnt + 4 * row as u64, 4, self.dev.stream)?;
        }
        Ok(())
    }

    /// The head's passes from here on read the picks kept for them (`keep_picks`, `keep_picks_of`), or make their own.
    pub(super) fn reads_kept(&self, on: bool) {
        if let Some(k) = self.follows.as_ref().and_then(|f| f.picks.as_ref()) {
            k.read.set(on);
        }
    }

    /// The keys of the selected sequence's first `n` tokens in ring `ring`, `width` bf16 values each, as the kernels find them: by the sequence's block table where the
    /// ring is paged, else one after another.
    fn keys_read(&self, ring: usize, n: usize, width: usize) -> Result<Vec<u16>> {
        let (base, mut k) = (self.ring_off[ring].0 as usize, vec![0u16; n * width]);
        let Some(pg) = &self.paged else {
            self.kc.read(base, &mut k)?;
            return Ok(k);
        };
        let (table, block) = (pg.gpu_table(self.seq, ring)?, super::pages::BLOCK);
        for (b, part) in k.chunks_mut(block * width).enumerate() {
            let at = *table.get(b).ok_or_else(|| Error(format!("token {}: past the sequence's blocks", b * block)))? as usize;
            self.kc.read(base + at * block * width * 2, part)?;
        }
        Ok(k)
    }

    /// `Dyn::trace_picks`' record of a block-max pick `x` of layer `l` on the `n` rows whose masks are `at`'s, at positions `pos`: a record an index head
    /// (`PickTrace::head`), each row's picks the positions its mask holds up to its own, in order (what the head's queries attend to), with the head's
    /// index query of each row (`iq`: n rows of the heads' queries, bf16) and the ring `ring`'s keys, one a position up to the last row's, as the pick read
    /// them: what a check judges the pick on. A pass of one sequence in order, its ring one room or in the pages of a scheduler's step.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trace_kept(&self, p: &Part, l: usize, x: &IdxPick, at: &KeptAt, n: usize, pos: u64, iq: u64, ring: usize) -> Result<()> {
        if !std::ptr::eq(p, &self.big) || self.pick_trace.borrow().is_none() {
            return Ok(());
        }
        if !self.parts.is_empty() {
            return err(format!("layer {l}: picks traced on a pass of one sequence (this one: {})", self.parts.len()));
        }
        let (mut places, mut mask) = (vec![0i32; n], vec![0u32; n * x.heads * at.words]);
        self.dev.sync()?;
        // SAFETY: the n positions the pick read and its n rows' masks (`KeptRun::at` checked the room holds them), into host memory of those sizes; the
        // stream is synchronized after.
        crate::dev::copy_d2h_async(places.as_mut_ptr() as *mut _, pos, n * 4, self.dev.stream)?;
        crate::dev::copy_d2h_async(mask.as_mut_ptr() as *mut _, at.mask, mask.len() * 4, self.dev.stream)?;
        self.dev.sync()?;
        if places.iter().any(|&q| q < 0) || places.windows(2).any(|w| w[1] != w[0] + 1) {
            return err(format!("layer {l}: picks traced on rows at positions {places:?}, where a pass's rows are one sequence's in order"));
        }
        // (the rows' index queries and the keys of every position the last row sees, as the pick read them)
        let (dim, last) = (x.dim(), places.last().map_or(0, |&q| q as usize));
        let mut q16 = vec![0u16; n * x.heads * dim];
        // SAFETY: the n rows of the heads' queries the pick read, from the pass's slot, into host memory of that size; the stream is synchronized after.
        crate::dev::copy_d2h_async(q16.as_mut_ptr() as *mut _, iq, q16.len() * 2, self.dev.stream)?;
        self.dev.sync()?;
        let k16 = self.keys_read(ring, last + 1, dim)?;
        let f = |v: &[u16]| v.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<f32>>();
        let keys: Vec<Vec<f32>> = k16.chunks(dim).map(f).collect();
        let block = x.ratio.max(1);
        for h in 0..x.heads {
            let picks = places
                .iter()
                .enumerate()
                .map(|(t, &q)| {
                    let m = &mask[(t * x.heads + h) * at.words..][..at.words];
                    (0..=q as usize).filter(|j| m.get((j / block) >> 5).is_some_and(|w| (w >> ((j / block) & 31)) & 1 == 1)).collect()
                })
                .collect();
            let rec = super::mla::PickTrace {
                layer: l,
                head: h,
                pos: places.iter().map(|&q| q as usize).collect(),
                picks,
                q: (0..n).map(|t| f(&q16[(t * x.heads + h) * dim..][..dim])).collect(),
                w: vec![Vec::new(); n],
                keys: keys.clone(),
                inside: vec![None; n],
                window: 0,
            };
            if let Some(t) = self.pick_trace.borrow_mut().as_mut() {
                t.push(rec);
            }
        }
        Ok(())
    }

    /// `Op::IdxPick` with `IdxKeys::BlockMax` of layer `l` on n rows of one sequence at positions `pos`: each row's masks into the room at the sequence's rows
    /// (and each row's picks kept where a check traces them, `trace_kept`).
    pub(super) unsafe fn idx_pick_max(&self, p: &Part, l: usize, x: &IdxPick, n: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let r = self.kept.as_ref().ok_or_else(|| Error("a block-max indexer's pick in a model loaded without its room".into()))?;
        let IdxKeys::BlockMax { ring, local } = x.keys else { return err("not a block-max indexer") };
        let at = r.at(x.heads, x.ratio, self.rows_before(1) as usize / 2, n)?;
        let iq = p.slot(Slot::Iq) + self.rows_before(x.heads * x.dim());
        let keys = (self.cache(ring).0, self.table(ring), 0);
        k.ix_max_at(self.dev.stream, iq, keys, pos, at.scores, at.mask, n, (x.heads, x.dim()), (x.ratio, x.top_k, local), (at.nb, at.words))?;
        self.trace_kept(p, l, x, &at, n, pos, iq, ring)?;
        self.mark("indexer: picks")
    }

    /// `Op::IdxPick` with `IdxKeys::BlockMax` of layer `l` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`), at positions
    /// `pos`: one launch, each row's keys through its own block table (`rows::RowTabs`), its masks at its place in the pass.
    pub(super) unsafe fn pick_max_lead(&self, p: &Part, l: usize, x: &IdxPick, rows: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let r = self.kept.as_ref().ok_or_else(|| Error("a block-max indexer's pick in a model loaded without its room".into()))?;
        let IdxKeys::BlockMax { ring, local } = x.keys else { return err("not a block-max indexer") };
        let at = r.at(x.heads, x.ratio, 0, rows)?;
        k.ix_max_at(
            self.dev.stream,
            p.slot(Slot::Iq),
            self.lead_ring(ring),
            pos,
            at.scores,
            at.mask,
            rows,
            (x.heads, x.dim()),
            (x.ratio, x.top_k, local),
            (at.nb, at.words),
        )?;
        self.trace_kept(p, l, x, &at, rows, pos, p.slot(Slot::Iq), ring)?;
        self.mark("indexer: picks")
    }

    /// `Dyn::trace_picks`' record of a regions pick `x` of layer `l` on the `n` rows whose masks are `at`'s, at positions `pos`: a record a key-value head
    /// (`PickTrace::head`), each row's picks the positions its mask holds up to its own, in order, with the head's group of index queries of each row (`iq`:
    /// n rows of every head's queries, fp32), its heads' weights (`w`: bf16, a row's `ws` values after the one before's) and the summaries of the regions closed
    /// before the pass's last row, as the pick read them: what a check judges the pick on (`reference::attention::regions_on`). A pass of one sequence in
    /// order, its ring unpaged, as every traced pick's.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trace_regions(&self, p: &Part, l: usize, x: &IdxPick, at: &KeptAt, n: usize, pos: u64, iq: u64, (w, ws): (u64, usize)) -> Result<()> {
        if !std::ptr::eq(p, &self.big) || self.pick_trace.borrow().is_none() {
            return Ok(());
        }
        let IdxKeys::Regions { ring, per, .. } = x.keys else { return err("not a regions indexer") };
        if !self.parts.is_empty() {
            return err(format!("layer {l}: picks traced on a pass of one sequence (this one: {})", self.parts.len()));
        }
        let (dim, ih) = (x.dim(), x.heads * per);
        let (mut places, mut mask) = (vec![0i32; n], vec![0u32; n * x.heads * at.words]);
        let (mut q32, mut w16) = (vec![0f32; n * ih * dim], vec![0u16; n * ws]);
        self.dev.sync()?;
        // SAFETY: the n positions the pick read, its n rows' masks (`KeptRun::at` checked the room holds them), the n rows of the heads' queries and of the
        // index product it read, into host memory of those sizes; the stream is synchronized after.
        crate::dev::copy_d2h_async(places.as_mut_ptr() as *mut _, pos, n * 4, self.dev.stream)?;
        crate::dev::copy_d2h_async(mask.as_mut_ptr() as *mut _, at.mask, mask.len() * 4, self.dev.stream)?;
        crate::dev::copy_d2h_async(q32.as_mut_ptr() as *mut _, iq, q32.len() * 4, self.dev.stream)?;
        crate::dev::copy_d2h_async(w16.as_mut_ptr() as *mut _, w, w16.len() * 2, self.dev.stream)?;
        self.dev.sync()?;
        if places.iter().any(|&q| q < 0) || places.windows(2).any(|w| w[1] != w[0] + 1) {
            return err(format!("layer {l}: picks traced on rows at positions {places:?}, where a pass's rows are one sequence's in order"));
        }
        if self.table_of(self.seq, ring) != 0 {
            return err(format!("layer {l}: picks traced on a paged ring of region summaries"));
        }
        let block = x.ratio.max(1);
        let closed = places.last().map_or(0, |&q| q as usize) / block;
        // (a summary is `dim` fp32 values, read as the bf16 pairs the ring is made of)
        let mut s16 = vec![0u16; closed * 2 * dim];
        self.kc.read(self.ring_off[ring].0 as usize, &mut s16)?;
        let keys: Vec<Vec<f32>> = s16.chunks(2 * dim).map(|r| r.chunks(2).map(|h| f32::from_bits(h[0] as u32 | (h[1] as u32) << 16)).collect()).collect();
        let b16 = |h: u16| f32::from_bits((h as u32) << 16);
        for h in 0..x.heads {
            let picks = places
                .iter()
                .enumerate()
                .map(|(t, &q)| {
                    let m = &mask[(t * x.heads + h) * at.words..][..at.words];
                    (0..=q as usize).filter(|j| m.get((j / block) >> 5).is_some_and(|w| (w >> ((j / block) & 31)) & 1 == 1)).collect()
                })
                .collect();
            let rec = super::mla::PickTrace {
                layer: l,
                head: h,
                pos: places.iter().map(|&q| q as usize).collect(),
                picks,
                q: (0..n).map(|t| q32[(t * ih + h * per) * dim..][..per * dim].to_vec()).collect(),
                w: (0..n).map(|t| w16[t * ws + (ih + 2) * dim + h * per..][..per].iter().map(|&v| b16(v)).collect()).collect(),
                keys: keys.clone(),
                inside: vec![None; n],
                window: 0,
            };
            if let Some(t) = self.pick_trace.borrow_mut().as_mut() {
                t.push(rec);
            }
        }
        Ok(())
    }

    /// `Op::IdxRegions` on n rows of one sequence at positions `pos`: the queries into Iq, each row's key and gate into the tokens' ring, then the summaries
    /// of the regions those rows close.
    pub(super) unsafe fn idx_regions(&self, p: &Part, x: &IdxRegions, n: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let s = self.dev.stream;
        let qr = p.slot(Slot::Qr) + self.rows_before(x.row);
        let iq = p.slot(Slot::Iq) + self.rows_before(2 * x.heads * x.dim);
        let (tk, sm) = ((self.cache(x.keys).0, self.table(x.keys), 0), (self.cache(x.sums).0, self.table(x.sums), 0));
        let small = (p.small[x.q_norm].ptr, p.small[x.k_norm].ptr, p.small[x.k_bias].ptr);
        k.rg_prep_at(s, (qr, x.row), small, (x.theta, x.turned), pos, iq, tk, n, (x.heads, x.dim), x.eps, x.q_plus)?;
        k.rg_sum_at(s, tk, sm, pos, (n, 1), x.dim, x.block)?;
        self.mark("indexer: queries, keys and regions")
    }

    /// `Op::IdxRegions` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`), at positions `pos`: one launch of each kernel for
    /// all of them, each row's key and gate and the region its token closes through its own block tables (`rows::RowTabs`).
    pub(super) unsafe fn idx_regions_lead(&self, p: &Part, x: &IdxRegions, rows: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let s = self.dev.stream;
        let (tk, sm) = (self.lead_ring(x.keys), self.lead_ring(x.sums));
        let small = (p.small[x.q_norm].ptr, p.small[x.k_norm].ptr, p.small[x.k_bias].ptr);
        k.rg_prep_at(s, (p.slot(Slot::Qr), x.row), small, (x.theta, x.turned), pos, p.slot(Slot::Iq), tk, rows, (x.heads, x.dim), x.eps, x.q_plus)?;
        k.rg_sum_at(s, tk, sm, pos, (1, rows), x.dim, x.block)?;
        self.mark("indexer: queries, keys and regions")
    }

    /// `Op::IdxPick` with `IdxKeys::Regions` of layer `l` on n rows of one sequence at positions `pos`: each row's masks into the room at the sequence's rows
    /// (and each row's picks kept where a check traces them, `trace_regions`).
    pub(super) unsafe fn idx_pick_regions(&self, p: &Part, l: usize, x: &IdxPick, n: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let r = self.kept.as_ref().ok_or_else(|| Error("a regions indexer's pick in a model loaded without its room".into()))?;
        let IdxKeys::Regions { ring, per, row } = x.keys else { return err("not a regions indexer") };
        let at = r.at(x.heads, x.ratio, self.rows_before(1) as usize / 2, n)?;
        let (ih, dim) = (x.heads * per, x.dim());
        let iq = p.slot(Slot::Iq) + self.rows_before(2 * ih * dim);
        let qr = p.slot(Slot::Qr) + self.rows_before(row);
        let w = (qr + (2 * (ih + 2) * dim) as u64, row);
        let sums = (self.cache(ring).0, self.table(ring), 0);
        k.rg_pick_at(self.dev.stream, iq, w, sums, pos, at.scores, at.mask, n, (x.heads, per, dim), (x.ratio, x.top_k), (at.nb, at.words))?;
        self.trace_regions(p, l, x, &at, n, pos, iq, (qr, row))?;
        self.mark("indexer: picks")
    }

    /// `Op::IdxPick` with `IdxKeys::Regions` of layer `l` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`), at positions
    /// `pos`: one launch, each row's summaries through its own block table (`rows::RowTabs`), its masks at its place in the pass.
    pub(super) unsafe fn pick_regions_lead(&self, p: &Part, l: usize, x: &IdxPick, rows: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let r = self.kept.as_ref().ok_or_else(|| Error("a regions indexer's pick in a model loaded without its room".into()))?;
        let IdxKeys::Regions { ring, per, row } = x.keys else { return err("not a regions indexer") };
        let at = r.at(x.heads, x.ratio, 0, rows)?;
        let (ih, dim) = (x.heads * per, x.dim());
        let (iq, qr) = (p.slot(Slot::Iq), p.slot(Slot::Qr));
        let w = (qr + (2 * (ih + 2) * dim) as u64, row);
        k.rg_pick_at(self.dev.stream, iq, w, self.lead_ring(ring), pos, at.scores, at.mask, rows, (x.heads, per, dim), (x.ratio, x.top_k), (at.nb, at.words))?;
        self.trace_regions(p, l, x, &at, rows, pos, iq, (qr, row))?;
        self.mark("indexer: picks")
    }

    /// `Dyn::trace_picks`' record of a DASH pick `x` of layer `l` on the `n` rows whose masks are `at`'s, at positions `pos`: one record
    /// (`PickTrace::head` 0), each row's picks the remote BLOCKS it reads, in order (the blocks of the positions its mask holds behind its local
    /// window; the mask is held here to be those blocks' keys of the prompt and the window's positions, and nothing else), with the row's router
    /// query (`iq`: n rows, fp32), the vector that weighs a block's keys (in `w`) and the tokens' router keys, one a position up to the last row's, as
    /// the pick read them; `inside` each row's sequence's prompt length where the attention's window keeps it (one value: the keys before it may be
    /// remote), `window` the local window in positions. What a check judges the pick on (`reference::attention::dash_on`). A pass of one sequence
    /// in order, its ring unpaged, as every traced pick's.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trace_dash(&self, p: &Part, l: usize, x: &IdxPick, at: &KeptAt, n: usize, pos: u64, iq: u64, prompt: Option<usize>) -> Result<()> {
        if !std::ptr::eq(p, &self.big) || self.pick_trace.borrow().is_none() {
            return Ok(());
        }
        let IdxKeys::Dash { keys, cls, route, .. } = x.keys else { return err("not a DASH router") };
        if !self.parts.is_empty() {
            return err(format!("layer {l}: picks traced on a pass of one sequence (this one: {})", self.parts.len()));
        }
        let dim = x.dim();
        let (mut places, mut mask, mut q32, mut c16) = (vec![0i32; n], vec![0u32; n * route.nk * at.words], vec![0f32; n * dim], vec![0u16; dim]);
        self.dev.sync()?;
        // SAFETY: the n positions the pick read, its n rows' masks (`KeptRun::at_dash` checked the room holds them), the n rows of the router's
        // queries and the small tensor of `dim` bf16 values, into host memory of those sizes; the stream is synchronized after.
        crate::dev::copy_d2h_async(places.as_mut_ptr() as *mut _, pos, n * 4, self.dev.stream)?;
        crate::dev::copy_d2h_async(mask.as_mut_ptr() as *mut _, at.mask, mask.len() * 4, self.dev.stream)?;
        crate::dev::copy_d2h_async(q32.as_mut_ptr() as *mut _, iq, q32.len() * 4, self.dev.stream)?;
        crate::dev::copy_d2h_async(c16.as_mut_ptr() as *mut _, p.small[cls].ptr, c16.len() * 2, self.dev.stream)?;
        self.dev.sync()?;
        let weigh: Vec<f32> = c16.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        if places.iter().any(|&q| q < 0) || places.windows(2).any(|w| w[1] != w[0] + 1) {
            return err(format!("layer {l}: picks traced on rows at positions {places:?}, where a pass's rows are one sequence's in order"));
        }
        if self.table_of(self.seq, keys) != 0 {
            return err(format!("layer {l}: picks traced on a paged ring of router keys"));
        }
        // (a key is `dim` fp32 values, read as the bf16 pairs the ring is made of)
        let last = places.last().map_or(0, |&q| q as usize);
        let mut k16 = vec![0u16; (last + 1) * 2 * dim];
        self.kc.read(self.ring_off[keys].0 as usize, &mut k16)?;
        let all: Vec<Vec<f32>> = k16.chunks(2 * dim).map(|r| r.chunks(2).map(|h| f32::from_bits(h[0] as u32 | (h[1] as u32) << 16)).collect()).collect();
        let (block, local, told) = (x.ratio.max(1), route.local * x.ratio, prompt.unwrap_or(usize::MAX));
        let mut picks = Vec::with_capacity(n);
        for (t, &q) in places.iter().enumerate() {
            let q = q as usize;
            let held = |h: usize, j: usize| mask[(t * route.nk + h) * at.words..][..at.words].get(j >> 5).is_some_and(|w| (w >> (j & 31)) & 1 == 1);
            // (the blocks read: those of the positions the mask holds behind the window)
            let mut blocks: Vec<usize> = (0..=q).filter(|&j| q - j >= local && held(0, j)).map(|j| j / block).collect();
            blocks.dedup();
            // (and the mask is those blocks' keys of the prompt and the window's positions, the same for every key-value head, nothing past the row)
            let want = |j: usize| j <= q && (q - j < local || (j < told && blocks.contains(&(j / block))));
            if let Some((h, j)) = (0..route.nk).flat_map(|h| (0..32 * at.words).map(move |j| (h, j))).find(|&(h, j)| held(h, j) != want(j)) {
                return err(format!(
                    "layer {l}: the row at position {q} reads blocks {blocks:?} beside a window of {local} under a prompt of {prompt:?}, and its mask for \
                     key-value head {h} holds position {j}: {}",
                    held(h, j)
                ));
            }
            picks.push(blocks);
        }
        let rec = super::mla::PickTrace {
            layer: l,
            head: 0,
            pos: places.iter().map(|&q| q as usize).collect(),
            picks,
            q: q32.chunks(dim).map(<[f32]>::to_vec).collect(),
            w: vec![weigh; n],
            keys: all,
            inside: vec![prompt.map(|n| vec![n]); n],
            window: route.local * x.ratio,
        };
        if let Some(t) = self.pick_trace.borrow_mut().as_mut() {
            t.push(rec);
        }
        Ok(())
    }

    /// `Op::IdxDash` on n rows of one sequence at positions `pos`: the router's queries into Iq, each row's key into the tokens' ring, then the
    /// summaries of the blocks those rows close.
    pub(super) unsafe fn idx_dash(&self, p: &Part, x: &IdxDash, n: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let s = self.dev.stream;
        let qr = p.slot(Slot::Qr) + self.rows_before(x.row);
        let iq = p.slot(Slot::Iq) + self.rows_before(2 * x.dim);
        let (tk, sm) = ((self.cache(x.keys).0, self.table(x.keys), 0), (self.cache(x.sums).0, self.table(x.sums), 0));
        k.ds_prep_at(
            s,
            (qr, x.row),
            (p.small[x.q_norm].ptr, p.small[x.k_norm].ptr),
            (x.theta, x.freq_dim, x.turned),
            pos,
            iq,
            tk,
            n,
            x.dim,
            x.eps,
            (x.pages, self.rope3(p).0),
        )?;
        k.ds_sum_at(s, tk, p.small[x.cls].ptr, sm, pos, (n, 1), x.dim, (x.block, x.span))?;
        self.mark("indexer: the router's queries, keys and blocks")
    }

    /// `Op::IdxDash` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`), at positions `pos`: one launch of each kernel
    /// for all of them, each row's key and the block its token closes through its own block tables (`rows::RowTabs`).
    pub(super) unsafe fn idx_dash_lead(&self, p: &Part, x: &IdxDash, rows: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let s = self.dev.stream;
        let (tk, sm) = (self.lead_ring(x.keys), self.lead_ring(x.sums));
        let small = (p.small[x.q_norm].ptr, p.small[x.k_norm].ptr);
        k.ds_prep_at(
            s,
            (p.slot(Slot::Qr), x.row),
            small,
            (x.theta, x.freq_dim, x.turned),
            pos,
            p.slot(Slot::Iq),
            tk,
            rows,
            x.dim,
            x.eps,
            (x.pages, self.rope3(p).0),
        )?;
        k.ds_sum_at(s, tk, p.small[x.cls].ptr, sm, pos, (1, rows), x.dim, (x.block, x.span))?;
        self.mark("indexer: the router's queries, keys and blocks")
    }

    /// The prompt length DASH's pick is told for the sequence in `slot` (`DashRoute::windowed`: what `prompt_is` last said, every position where it
    /// said none), or that every key may be remote (an attention with no window); and what a trace records of it. A pick that is told a prompt is
    /// launched with what the host knows then: not in a captured graph.
    fn dash_prompt(&self, route: &DashRoute, slot: usize) -> Result<(i32, Option<usize>)> {
        if !route.windowed {
            return Ok((i32::MAX, None));
        }
        if self.capturing.get() || self.graph.is_some() {
            return err(
                "DASH sparse attention under a window that keeps the prompt in a captured graph: its pick is told the prompt's length when a pass is launched",
            );
        }
        let n = self.prompt_of(slot);
        Ok((n.min(i32::MAX as usize) as i32, Some(n)))
    }

    /// `Op::IdxPick` with `IdxKeys::Dash` of layer `l` on n rows of one sequence at positions `pos`: each row's masks and biases into the room at the
    /// sequence's rows (and each row's picks kept where a check traces them, `trace_dash`).
    pub(super) unsafe fn idx_pick_dash(&self, p: &Part, l: usize, x: &IdxPick, n: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let r = self.kept.as_ref().ok_or_else(|| Error("a DASH router's pick in a model loaded without its room".into()))?;
        let IdxKeys::Dash { ring, keys, cls, route } = x.keys else { return err("not a DASH router") };
        let row0 = self.rows_before(1) as usize / 2;
        let at = r.at_dash(route.nk, x.ratio, row0, n)?;
        let dim = x.dim();
        let iq = p.slot(Slot::Iq) + self.rows_before(2 * dim);
        let (tk, sm) = ((self.cache(keys).0, self.table(keys), 0), (self.cache(ring).0, self.table(ring), 0));
        let (prompt, told) = self.dash_prompt(&route, self.at.get().map_or(self.seq, |i| self.parts[i].slot))?;
        k.ds_pick_at(
            self.dev.stream,
            iq,
            tk,
            sm,
            p.small[cls].ptr,
            pos,
            (at.scores, at.mask),
            (0, n, route.nk),
            (dim, x.ratio, route.span),
            (x.top_k, route.top_m, route.local),
            prompt,
            (route.by, route.floor, route.sigma),
            (at.nb, at.words),
            self.rope3(p).0,
        )?;
        self.trace_dash(p, l, x, &at, n, pos, iq, told)?;
        self.mark("indexer: picks")
    }

    /// `Op::IdxPick` with `IdxKeys::Dash` of layer `l` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`), at positions
    /// `pos`: a launch a row, each told its own sequence's prompt length, its keys and summaries through its own block tables (`rows::RowTabs`), its
    /// masks and biases at its place in the pass.
    pub(super) unsafe fn pick_dash_lead(&self, p: &Part, l: usize, x: &IdxPick, rows: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let r = self.kept.as_ref().ok_or_else(|| Error("a DASH router's pick in a model loaded without its room".into()))?;
        let IdxKeys::Dash { ring, keys, cls, route } = x.keys else { return err("not a DASH router") };
        let at = r.at_dash(route.nk, x.ratio, 0, rows)?;
        let (dim, iq) = (x.dim(), p.slot(Slot::Iq));
        let (tk, sm) = (self.lead_ring(keys), self.lead_ring(ring));
        let mut told = None;
        for (row, (slot, _)) in self.row_tags(rows).into_iter().enumerate() {
            let (prompt, said) = self.dash_prompt(&route, slot)?;
            told = said;
            k.ds_pick_at(
                self.dev.stream,
                iq,
                tk,
                sm,
                p.small[cls].ptr,
                pos,
                (at.scores, at.mask),
                (row, 1, route.nk),
                (dim, x.ratio, route.span),
                (x.top_k, route.top_m, route.local),
                prompt,
                (route.by, route.floor, route.sigma),
                (at.nb, at.words),
                self.rope3(p).0,
            )?;
        }
        self.trace_dash(p, l, x, &at, rows, pos, iq, told)?;
        self.mark("indexer: picks")
    }

    /// The masks and the biases an attention over DASH's pick reads (`AttnOp::dash`: blocks of `block` positions) for `n` rows from row `row0` of the
    /// pass: the masks' address and a head's words, the biases' address and a row's blocks, for the kernels' arguments.
    pub(super) fn dash_at(&self, a: &AttnOp, block: usize, row0: usize, n: usize) -> Result<((u64, usize), (u64, usize))> {
        let r = self.kept.as_ref().ok_or_else(|| Error("an attention over a DASH router's pick in a model loaded without its room".into()))?;
        let at = r.at_dash(a.nk, block, row0, n)?;
        Ok(((at.mask, at.words), (at.scores, at.nb)))
    }

    /// The masks an attention over a block-max indexer's picks reads (`AttnOp::kept`: blocks of `block` positions, a mask a key-value head) for `n` rows from row
    /// `row0` of the pass: their address and a head's words, for the kernels' arguments.
    pub(super) fn kept_at(&self, a: &AttnOp, block: usize, row0: usize, n: usize) -> Result<(u64, usize)> {
        let r = self.kept.as_ref().ok_or_else(|| Error("an attention over a block-max indexer's picks in a model loaded without their room".into()))?;
        // (a window that keeps the prompt reads masks and no scores)
        let at = r.at_scored(a.nk, block, row0, n, a.prompt_kept.is_none())?;
        Ok((at.mask, at.words))
    }

    /// `Op::IdxMean` on n rows of one sequence at positions `pos`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn idx_mean(
        &self,
        p: &Part,
        (heads, dim, block): (usize, usize, usize),
        q_norm: usize,
        k_norm: usize,
        rope: usize,
        keys: usize,
        pools: usize,
        n: usize,
        pos: u64,
    ) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let s = self.dev.stream;
        let (cs, sn) = (self.ropes[rope].0.ptr, self.ropes[rope].1.ptr);
        let half = p.d.ropes[rope].pairs;
        let qk = p.slot(Slot::Qr) + self.rows_before((heads + 1) * dim);
        let iq = p.slot(Slot::Iq) + self.rows_before(heads * dim);
        let (ik, pk) = ((self.cache(keys).0, self.table(keys), 0), (self.cache(pools).0, self.table(pools), 0));
        let r3 = self.rope3(p);
        k.ix_prep_at(s, qk, p.small[q_norm].ptr, cs, sn, half, pos, r3, iq, ik, n, heads, p.d.eps, dim)?;
        k.ix_cmp_at(s, ik, p.small[k_norm].ptr, cs, sn, half, pos, r3, pk, (n, 1), p.d.eps, dim, block)?;
        self.mark("indexer: queries and pools")
    }

    /// `Op::IdxMean` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`), at positions `pos`: one launch of each kernel for all of them, each
    /// row's raw key and pool through its own block tables (`rows::RowTabs`), each row's pool the one its token completes (a call of one row each). Where the attention over this indexer's picks follows in layer
    /// `l`, whose product is there by now too, its rows are prepared in the same launch (`Picks::prepare`) and `attn_picked_lead` finds them so.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn idx_mean_lead(
        &self,
        p: &Part,
        l: usize,
        (heads, dim, block): (usize, usize, usize),
        (q_norm, k_norm, rope): (usize, usize, usize),
        (keys, pools): (usize, usize),
        rows: usize,
        pos: u64,
    ) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("an indexer in a model loaded without its kernels".into()))?;
        let s = self.dev.stream;
        let (cs, sn) = (self.ropes[rope].0.ptr, self.ropes[rope].1.ptr);
        let half = p.d.ropes[rope].pairs;
        let (ik, pk) = (self.lead_ring(keys), self.lead_ring(pools));
        let r3 = self.rope3(p);
        self.picks_prepared.set(None);
        let next = p.d.layers.get(l).and_then(|ops| {
            ops.windows(3).find_map(|w| match w {
                [Op::IdxMean { keys: own, .. }, Op::IdxPick(_), Op::Attn(a)] if *own == keys && a.picked && k.picks.prepares(a.d, dim) => Some(a),
                _ => None,
            })
        });
        if let Some((a, of)) = next.and_then(|a| Some((a, self.row_slots(a.ring, rows)?))) {
            let norms = (p.small[q_norm].ptr, p.small[k_norm].ptr);
            let x = Index {
                qk: p.slot(Slot::Qr),
                norms,
                rope: (cs, sn, half),
                rope3: r3,
                iq: p.slot(Slot::Iq),
                keys: ik,
                pools: pk,
                slots: of.slots,
                heads,
                dim,
                block,
            };
            k.picks.prepare(s, &self.picked_args(p, a, rows, pos), &x)?;
            self.picks_prepared.set(Some((a.ring, rows)));
            return self.mark("indexer: queries and pools, the attention's preparation with them");
        }
        k.ix_prep_at(s, p.slot(Slot::Qr), p.small[q_norm].ptr, cs, sn, half, pos, r3, p.slot(Slot::Iq), ik, rows, heads, p.d.eps, dim)?;
        k.ix_cmp_at(s, ik, p.small[k_norm].ptr, cs, sn, half, pos, r3, pk, (1, rows), p.d.eps, dim, block)?;
        self.mark("indexer: queries and pools")
    }

    /// `Op::IdxPick` of pooled keys (`IdxKeys::Pools`) of layer `l` on n rows of one sequence at positions `pos`: into the picks' room at the sequence's rows
    /// (and each row's pick kept where a check traces them, `trace_row_picked`).
    pub(super) unsafe fn idx_pick_pools(&self, p: &Part, l: usize, x: &IdxPick, n: usize, pos: u64) -> Result<()> {
        let r = self.picks.as_ref().ok_or_else(|| Error("an indexer's pick in a model loaded without its room".into()))?;
        let IdxKeys::Pools(pools) = x.keys else { return err("not an indexer of pooled keys") };
        // (the prompt's rows that read every token need no pick; a check that traces the picks gets each row's all the same)
        let past = if self.row_routes.borrow().is_some() { 0 } else { self.whole_rows(p, n) };
        let past = match self.picks_of_head(p) {
            Some(k) if k.read.get() => return Ok(()),
            // (nor does the head's last row, but the passes that go on from it may stand where tokens are left out: they read this row's pick)
            Some(_) => past.min(n - 1),
            None => past,
        };
        if past == n {
            return Ok(());
        }
        let (n, pos, row0) = (n - past, pos + (past * 4) as u64, self.rows_before(1) as usize / 2 + past);
        let at = super::mla::PickAt {
            q: p.slot(Slot::Iq) + self.rows_before(x.heads * x.dim()) + (past * x.heads * x.dim() * 2) as u64,
            w: if x.weighted { p.slot(Slot::Iw) + self.rows_before(x.heads) + (past * x.heads * 2) as u64 } else { r.ones.ptr },
            w32: false,
            keys: self.cache(pools).0,
            stride: x.dim(),
            tab: self.table(pools),
            ts: 0,
            pos,
            rows: n,
            scores: r.scores.ptr,
            emax: r.emax,
            sel: r.sel.ptr + (row0 * r.sk * 4) as u64,
            sk: r.sk,
            cnt: r.cnt.ptr + (row0 * 4) as u64,
            cand: super::mla::CandAt::default(),
        };
        self.pick_in_runs(p, l, x, at, r.scored)
    }

    /// The picks of `at`'s rows, `scored` rows at a time: each run's scores in the same room, for a row's are read by its own pick alone.
    unsafe fn pick_in_runs(&self, p: &Part, l: usize, x: &IdxPick, at: super::mla::PickAt, scored: usize) -> Result<()> {
        let rows = at.rows;
        for first in (0..rows).step_by(scored.max(1)) {
            let by = |bytes: usize| (first * bytes) as u64;
            let run = super::mla::PickAt {
                q: at.q + by(x.heads * x.dim() * 2),
                w: at.w + if x.weighted { by(x.heads * 2) } else { 0 },
                tab: if at.ts > 0 { at.tab + by(at.ts * 4) } else { at.tab },
                pos: at.pos + by(4),
                rows: scored.min(rows - first),
                sel: at.sel + by(at.sk * 4),
                cnt: at.cnt + by(4),
                cand: super::mla::CandAt::default(),
                ..at
            };
            self.idx_pick(x, &run)?;
            self.trace_row_picked(p, l, x, &run, (rows, first), (true, 0))?;
        }
        self.mark("indexer: picks")
    }

    /// `Op::IdxPick` of pooled keys of layer `l` on the pass's first `rows` rows, each a decode row of its own sequence (`Dyn::lead`), at positions `pos`: one pick for all
    /// of them, each row's pools through its own block table (`rows::RowTabs`), into the picks' room at the rows' places (and each row's pick kept where a check traces
    /// them, `trace_row_picked`).
    pub(super) unsafe fn pick_pools_lead(&self, p: &Part, l: usize, x: &IdxPick, rows: usize, pos: u64) -> Result<()> {
        if self.picks_of_head(p).is_some_and(|k| k.read.get()) {
            return Ok(());
        }
        let r = self.picks.as_ref().ok_or_else(|| Error("an indexer's pick in a model loaded without its room".into()))?;
        let IdxKeys::Pools(pools) = x.keys else { return err("not an indexer of pooled keys") };
        let (keys, tab, ts) = self.lead_ring(pools);
        let at = super::mla::PickAt {
            q: p.slot(Slot::Iq),
            w: if x.weighted { p.slot(Slot::Iw) } else { r.ones.ptr },
            w32: false,
            keys,
            stride: x.dim(),
            tab,
            ts,
            pos,
            rows,
            scores: r.scores.ptr,
            emax: r.emax,
            sel: r.sel.ptr,
            sk: r.sk,
            cnt: r.cnt.ptr,
            cand: super::mla::CandAt::default(),
        };
        self.pick_in_runs(p, l, x, at, r.scored)
    }

    /// Whether n rows of one sequence are taken as rows that decode, their picks read in parts (`attn_picked`), and not as a prompt's.
    fn picked_decodes(&self, p: &Part, n: usize) -> bool {
        if self.exact_rows() && std::ptr::eq(p, &self.big) {
            self.decodes_here()
        } else {
            n <= self.split_rows
        }
    }

    /// How many prompt rows have read every token up to their own by plain attention so far, each layer's counted (`whole_rows`), for a check to say that the thing it holds ran.
    /// None: the model has no indexer that keeps every token of its first rows.
    #[cfg(feature = "dev")]
    pub(crate) fn whole_took(&self) -> Option<usize> {
        self.picks.as_ref().filter(|r| r.whole.get() > 1).map(|r| r.took.get())
    }

    /// How many of the first of n rows of one sequence are a prompt's that read every token up to their own (`PickRun::whole`). They take plain attention, the kind's own
    /// for prompts, which reads the keys and values once for many rows, where the picks' kernel reads them again for each. By a row's position alone, so that a prompt read
    /// in other pieces, or beside other sequences, has the same kernel and the same sums for the same row (`KernAttn::prompt`; kindcheck cuts one there). No row that decodes: each is its own sequence's, with
    /// nothing to share. Nor in a captured graph, which runs again at other positions.
    pub(super) fn whole_rows(&self, p: &Part, n: usize) -> usize {
        match &self.picks {
            Some(r) if !self.verifying.get() && !self.capturing.get() && !self.picked_decodes(p, n) => r.whole.get().saturating_sub(self.start.get()).min(n),
            _ => 0,
        }
    }

    /// `Op::Attn` with `picked` on n rows of one sequence at positions `pos`: the queries, keys and values prepared (the keys and values into its ring, through the
    /// sequence's block table where it has one), then the attention, gated, into Att: plain attention for a prompt's rows that read every token (`whole_rows`), and
    /// for each row after them the attention over its picks.
    pub(super) unsafe fn attn_picked(&self, p: &Part, a: &AttnOp, n: usize, pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("a sparse attention in a model loaded without its kernels".into()))?;
        let r = self.picks.as_ref().ok_or_else(|| Error("a sparse attention in a model loaded without its picks' room".into()))?;
        let s = self.dev.stream;
        let ((kc, vc), tab) = (self.cache(a.ring), self.table(a.ring));
        let mut x = a.args(n, p.d.eps);
        (x.kc, x.vc, x.cap, x.tab) = (kc, vc, self.ring_cap[a.ring] as i32, tab);
        x.src = p.slot(a.src) + self.rows_before(a.stride);
        x.qo = p.slot(Slot::Qo) + self.rows_before(a.nq * a.d);
        x.qpos = pos;
        if let Some((q, kk)) = a.weights() {
            (x.qw, x.kw) = (p.small[q].ptr, p.small[kk].ptr);
        }
        if let Some(rp) = a.rope {
            (x.cs, x.sn) = (self.ropes[rp.table].0.ptr, self.ropes[rp.table].1.ptr);
            (x.rpos, x.rax) = self.rope3(p);
        }
        self.ka.prep(s, &x, a.nq + a.nk)?;
        let past = self.whole_rows(p, n);
        if past > 0 {
            r.took.set(r.took.get() + past);
            let mut w = x;
            (w.n, w.kpos, w.out) = (past as i32, pos, p.slot(Slot::Att) + self.rows_before(a.nq * a.d));
            w.gate = a.gate.map_or(0, |g| x.src + (g.off * 2) as u64);
            let sums = if self.exact_rows() { PromptSums::Exact } else { under_budget() };
            let what = || format!("attention of {} heads of {} over {}, a prompt's rows under an indexer's budget", a.nq, a.d, a.nk);
            self.read_named(what, past, || self.ka.prompt(&self.lib, s, &w, self.start.get(), sums))?;
        }
        if past == n {
            return self.mark("attention (the indexer's picks)");
        }
        let (n, row0) = (n - past, self.rows_before(1) as usize / 2 + past);
        let q = x.qo + (past * a.nq * a.d * 2) as u64;
        let src = p.slot(a.src) + self.rows_before(a.stride) + (past * a.stride * 2) as u64;
        let out = p.slot(Slot::Att) + self.rows_before(a.nq * a.d) + (past * a.nq * a.d * 2) as u64;
        let lists = self.picks_at(p, r);
        let (sel, cnt) = (lists.0 + (row0 * r.sk * 4) as u64, lists.1 + (row0 * 4) as u64);
        // (rows that decode in parts, as a step of several sequences runs them (`attn_picked_lead`); a prompt's rows fill the GPU as they are, each row whole)
        let decode = past == 0 && self.picked_decodes(p, n);
        let part = match &self.vpart {
            // (a verify pass's rows as the decode steps they stand for)
            Some(v) if self.verifying.get() && n > 1 => v.ptr,
            _ if decode && n <= self.split_rows => self.part.ptr,
            _ => 0,
        };
        let w = a.nq * a.d;
        let ask = Ask { q, qs: w, gate: src, gs: a.stride, kc, vc, tab, ts: 0, sel, cnt, tmax: r.sk, out, os: w, nq: a.nq, nk: a.nk, part, rows: n };
        // (rows that decode: `past` is 0, and the arguments are theirs)
        if part == 0 || !self.picked_step(a, &AttnArgs { kpos: pos, out, part, ..x }, &ask, None)? {
            k.picks.run(s, &ask)?;
        }
        self.mark("attention (the indexer's picks)")
    }

    /// `Op::Attn` with `picked` on the pass's first `rows.0` rows (of `rows.1`), each a decode row of its own sequence (`Dyn::lead`), at positions `pos`: their preparation in
    /// one launch (the keys and values into the ring through each row's own block table, `rows::RowTabs`, as `attn_lead` prepares an attention layer's rows), then the
    /// attention of each row over its picks, each row's positions through its own table: every row's picks in parts that run beside each other (`picks::Form::parts`), then their
    /// merge. (One block a key-value head walks a row's picks 32 at a time: for a row or a few that leaves nearly all of the GPU idle, and a step of one row took as
    /// long as one of 16.) As many parts whatever the rows, so that a row's sums do not depend on the rows beside it. The rows that read every token are read a sequence's together where the GPU has that
    /// (`picked_step`).
    pub(super) unsafe fn attn_picked_lead(&self, p: &Part, a: &AttnOp, (rows, _): (usize, usize), pos: u64) -> Result<()> {
        let k = self.kqx.as_ref().ok_or_else(|| Error("a sparse attention in a model loaded without its kernels".into()))?;
        let r = self.picks.as_ref().ok_or_else(|| Error("a sparse attention in a model loaded without its picks' room".into()))?;
        let s = self.dev.stream;
        let x = self.picked_args(p, a, rows, pos);
        let (tab, ts) = (x.tab, x.tstride as usize);
        let (kc, vc) = (x.kc, x.vc);
        // (the indexer's launch of the same rows may have made it)
        if self.picks_prepared.take() != Some((a.ring, rows)) {
            self.ka.prep(s, &x, a.nq + a.nk)?;
        }
        let (out, w, gate) = (p.slot(Slot::Att), a.nq * a.d, p.slot(a.src));
        let ((sel, cnt), part) = (self.picks_at(p, r), self.part.ptr);
        let ask = Ask { q: x.qo, qs: w, gate, gs: a.stride, kc, vc, tab, ts, sel, cnt, tmax: r.sk, out, os: w, nq: a.nq, nk: a.nk, part, rows };
        let of = self.row_slots(a.ring, rows);
        if of.is_none() || !self.picked_step(a, &AttnArgs { kpos: pos, out, part, ..x }, &ask, of)? {
            k.picks.run(s, &ask)?;
        }
        self.mark("attention (the indexer's picks)")
    }

    /// What the preparation of `attn_picked_lead`'s rows takes, and its attention after it.
    fn picked_args(&self, p: &Part, a: &AttnOp, rows: usize, pos: u64) -> AttnArgs {
        let (tab, t, dup) = self.row_tab(a.ring);
        let mut x = a.args(rows, p.d.eps);
        (x.kc, x.vc) = self.cache(a.ring);
        (x.cap, x.tab, x.tstride) = (self.ring_cap[a.ring] as i32, tab, (dup * t) as i64);
        (x.src, x.qo, x.qpos) = (p.slot(a.src), p.slot(Slot::Qo), pos);
        if let Some((q, k)) = a.weights() {
            (x.qw, x.kw) = (p.small[q].ptr, p.small[k].ptr);
        }
        if let Some(rp) = a.rope {
            (x.cs, x.sn) = (self.ropes[rp.table].0.ptr, self.ropes[rp.table].1.ptr);
            (x.rpos, x.rax) = self.rope3(p);
        }
        x
    }

    /// The attention of a step's rows `x` over an indexer's picks (`ask`: the same rows), by each row's position: one that reads every token up to its own (`PickRun::whole`) is plain attention, which reads the
    /// keys once for a sequence's own token and the guesses after it (`StepTiles`, `of`: the rows' sequences), and the others read their picks, each its own. The kernels tell the rows apart, so a captured
    /// graph, which runs again at other positions, holds the launches of both; a model that holds no more tokens than that has no rows of the second kind. False, and nothing done, where the GPU or the shape does
    /// not take it, and where replies are exact.
    unsafe fn picked_step(&self, a: &AttnOp, x: &AttnArgs, ask: &Ask, of: Option<crate::kern::step_attn::Slots>) -> Result<bool> {
        let whole = self.picks.as_ref().map_or(0, |r| r.whole.get());
        let (Some(k), Some(steps)) = (self.kqx.as_ref(), self.ka.picked_steps(x)) else { return Ok(false) };
        if whole <= 1 || super::rows::exact() || self.exact_rows() {
            return Ok(false);
        }
        let s = self.dev.stream;
        let x = AttnArgs { gate: a.gate.map_or(0, |g| x.src + (g.off * 2) as u64), ..*x };
        let mut took = false;
        self.read_named(
            || format!("attention of {} heads of {} over {} and an indexer's picks", a.nq, a.d, a.nk),
            x.n as usize,
            || {
                let others = if self.ctx > whole { k.picks.leave(s, ask, x.kpos, whole, steps.room(ask.rows, x.d))? } else { None };
                took = (others.is_some() || self.ctx <= whole) && steps.launch(s, &x, of, others)?;
                Ok(())
            },
        )?;
        Ok(took)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of a longer pass takes its picked tokens and their count, at any context; a weighted pick has another room, and one that writes masks takes more the longer the context.
    #[test]
    fn a_rows_picks_take_the_same_room_at_any_context() {
        let pools = IdxPick {
            heads: 4,
            ratio: 4,
            top_k: 512,
            expand: true,
            tail: true,
            wscale: 1.0,
            score: super::super::IdxScore::F32 { dim: 128, scale: 1.0 },
            keys: IdxKeys::Pools(2),
            weighted: false,
            cand: None,
            own: false,
        };
        assert_eq!(PickRun::row_bytes(&pools), Some(4 * (2048 + 3) + 4));
        assert_eq!(PickRun::row_bytes(&IdxPick { weighted: true, ..pools.clone() }), None);
    }

    /// The masks' shape: a bit a block of positions for every position a sequence holds, in whole words; the last block may be part of one.
    #[test]
    fn a_mask_has_a_bit_for_every_block_of_the_context() {
        assert_eq!(KeptRun::shape(1104, 8), (138, 5));
        assert_eq!(KeptRun::shape(1 << 20, 128), (8192, 256));
        assert_eq!(KeptRun::shape(1025, 128), (9, 1));
        assert_eq!(KeptRun::shape(32 * 8, 8), (32, 1));
        assert_eq!(KeptRun::shape(32 * 8 + 1, 8), (33, 2));
        // (every position's block has a bit: the kernels read block position / block of positions below the context)
        for (positions, block) in [(1104usize, 8usize), (4096, 128), (77, 5), (1, 1)] {
            let (nb, words) = KeptRun::shape(positions, block);
            assert!((positions - 1) / block < nb && nb <= 32 * words, "{positions} positions in blocks of {block}");
        }
    }
}
