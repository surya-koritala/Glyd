//! The attention layer kind (`runtime::kinds::Attn`) as one operation of the executor (`Op::Attn`), for every dense-attention layer of every family (#135, #141).
//! What a family's layer is, is the operation's parameters (`AttnOp`): its heads and their width, where its q, k, v and gate are in the projection's rows, its norms,
//! rotary, window, scale, soft-cap and gate, and its ring of keys and values; its rounding points the kind's (`kinds::AttnRounding`). One set of kernels runs them all
//! (kernels/attn.cu): the preparation, then a decode row's attention (the keys in parts, combined) or a prompt chunk's, and the gate. A prompt chunk of heads of
//! any width takes the kernel of tiles copied ahead on the GPUs whose class has it (`KernAttn::tiles`, src/kern/prompt_attn.rs). On the others one of heads of
//! 64 and 128 takes the kind's own FlashAttention-2 kernel (attn_pf64, attn_pf128: a token's query heads in one block, tiles of 64 keys), over 12-bit pages
//! (src/dynamic/kvpages.rs) on the pages unpacked to a bf16 ring, so the same bits as over a bf16 cache; heads of 256 and 512 the GPU library's prompt kernel,
//! one for both caches: over bf16 rings or pages `glyd_gpu_kv_prefill_bf16`, over 12-bit pages `glyd_gpu_kv_prefill`, the same tiles and sums, so the same
//! bits. A decode row likewise (`LibDecode`): over 12-bit pages `kv_decode_from`, over a bf16 cache `glyd_gpu_kv_decode_bf16`, one kernel, plan and merge, where
//! the shape is the pages' (heads of 128 to 512, up to 8 query heads a kv head or one kv head, no soft-cap); others (heads of 64, or more than 8 query heads over several kv heads) the
//! engine's parts kernel. An attention with sinks, heads of 192, or values narrower than its queries and keys (`AttnOp::warp_only`) takes the kind's warp kernel
//! for a prompt chunk and the parts kernel for a decode row, and its ring stays bf16; but a prompt chunk of an attention whose only such part is its sinks,
//! with heads of 64 or 128, takes the prompt kernel, which adds the sink to a row's sum as the warp kernel does (`KernAttn::prompt`).
//!
//! One arithmetic for every family: the preparation, the decode and the gate are the kind's own kernels, a prompt chunk's sums the library's kernel, and
//! Muse Spark's decode the parts kernel.

use super::{Dyn, Part, Slot};
use crate::dev::{copy_d2d_async, Buf, Dev};
use crate::ffi::{err, Error, Result, Stream};
use crate::gpu_ops::GpuOps;
use crate::kern::prompts::{adjoining, Prompts, Run};
use crate::launch;
use crate::runtime::kinds;

/// Keys a tile of the warp kernels (kernels/attn.cu AT_KB).
const KB: usize = 32;
/// The parts a decode row's keys are split into.
pub const SPLITS: usize = 16;
/// The warps of a decode row's attention block: the G that score its row and more that only load the key and value tiles, so a short context is not one warp
/// pair's loads in a row.
const PART_WARPS: usize = 16;
/// Query heads to a key-value head the warp kernels take (a block of at most 512 threads).
pub const MAX_G: usize = 16;
/// Query heads to a key-value head a call of the library's decode takes.
pub const MAX_DG: usize = 8;

/// The GPU library's decode for the attention layers whose shapes it takes (`AttnOp::lib_decode`), over a bf16 cache (glyd_gpu_kv_decode_bf16) as over 12-bit pages
/// (kv_decode_from): one kernel, plan and merge, so the two caches give a decode row the same bits. Its splits (the 12-bit pages' too), its workspace, and each kind of
/// call's (window, calls a row, query heads a kv head in a call, kv heads) rows' lengths and first tokens, made once a pass (`prepare`), and which of its rows are read together (`fold::Joined`).
pub(super) struct LibDecode {
    pub splits: i64,
    ws: crate::dev::Buf,
    kinds: Vec<(usize, usize, usize, usize)>,
    /// Each kind's splits: what a row of its window can use at most (`splits_of`).
    grid: Vec<i64>,
    lens: Vec<crate::dev::Buf>,
    first: Vec<crate::dev::Buf>,
    led: Vec<crate::dev::Buf>,
    /// The shapes its calls have (the workspace's: `calls_room`).
    calls: Vec<Call>,
}

/// The shape of a kind of layer's calls of the library's decode: the calls a row's query heads take (`AttnOp::dparts`), its kv heads, the query heads each has in a call, and the head's width.
pub(crate) type Call = (usize, usize, usize, usize);

/// The shapes of the library's decode calls among `ops`, each once.
pub(crate) fn calls_of<'a>(ops: impl Iterator<Item = &'a AttnOp>) -> Vec<Call> {
    let mut out = Vec::new();
    for c in ops.filter(|a| a.lib_decode()).filter_map(|a| decode_call(a.nq, a.nk, a.kv_heads(), a.d)) {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// The shape of the library's decode calls for `nq` query heads and `nk` key-value heads of width `d` (`all`: the layer's key-value heads on every GPU): heads of 128, 256 or 512, up to 8 query heads
/// a key-value head, or one key-value head whose query heads go in calls of 8. None where it takes no such layer.
pub(crate) fn decode_call(nq: usize, nk: usize, all: usize, d: usize) -> Option<Call> {
    let g = nq / nk;
    let takes = d % 128 == 0 && d <= 512 && d != 384 && (g <= MAX_DG || (all == 1 && g % MAX_DG == 0));
    takes.then(|| (g.div_ceil(MAX_DG), nk, g / g.div_ceil(MAX_DG), d))
}

/// The bytes of a workspace that holds a call of any of the shapes `calls` for `rows` rows, a head's keys cut into at most `splits` parts: the largest call's. (A layer of many kv heads has few query
/// heads to each, and one of wide heads has few heads: the most of each, multiplied, was eight times what any call of Gemma 4's takes.) `bytes` is `GpuOps::kv_decode_workspace`.
pub(crate) fn calls_room(calls: &[Call], rows: usize, splits: i64, bytes: impl Fn(i64, i64, i64, i64, i64) -> Result<usize>) -> Result<usize> {
    calls.iter().try_fold(0, |most, &(p, h, g, d)| Ok(most.max(bytes((rows * p) as i64, h as i64, g as i64, d as i64, splits)?)))
}

impl LibDecode {
    /// For the description's attention layers held here (`ops`, of the model's `all`) on `rows` rows a pass at most, `drows` a decode call, a context of
    /// `ctx`; None where none takes it. The parts a head's keys are cut into are the whole model's (`AttnOp::kv_heads` of every layer): a GPU that holds some
    /// of the layers, or some of their heads, gives the bits of one that holds them all. The plan's
    /// floor is set (the 12-bit pages' DECODE_FLOOR) where GLYD_KV_FLOOR does not set it.
    pub fn new<'a>(
        lib: &crate::ffi::Lib,
        ops: impl Iterator<Item = &'a AttnOp>,
        all: impl Iterator<Item = &'a AttnOp>,
        rows: usize,
        drows: usize,
        ctx: usize,
    ) -> Result<Option<LibDecode>> {
        let ops: Vec<&AttnOp> = ops.filter(|a| a.lib_decode()).collect();
        let calls = calls_of(ops.iter().copied());
        let mut kinds = Vec::new();
        for a in &ops {
            let k = (a.window, a.dparts(), a.nq / a.nk / a.dparts(), a.nk);
            if !kinds.contains(&k) {
                kinds.push(k);
            }
        }
        if kinds.is_empty() {
            return Ok(None);
        }
        if std::env::var_os("GLYD_KV_FLOOR").is_none() {
            lib.kv_floor_set(super::kvpages::DECODE_FLOOR)?;
        }
        let of_all = all.filter(|a| a.lib_decode()).map(AttnOp::kv_heads).chain(calls.iter().map(|c| c.1)).max().unwrap_or(1);
        let splits = lib.kv_decode_splits(1, of_all as i64, ctx.div_ceil(16) as i64)?;
        let grid = kinds.iter().map(|k| Ok(splits.min(lib.kv_decode_splits(1, of_all as i64, pages_read(k.0, ctx) as i64)?))).collect::<Result<_>>()?;
        let ws = crate::dev::Buf::zeroed(calls_room(&calls, drows, splits, |b, h, g, d, s| lib.kv_decode_workspace(b, h, g, d, s))?)?;
        let lens = kinds.iter().map(|k| crate::dev::Buf::new(4 * rows * k.1)).collect::<Result<_>>()?;
        let first = kinds.iter().map(|k| crate::dev::Buf::new(4 * rows * k.1)).collect::<Result<_>>()?;
        let led = kinds.iter().map(|k| crate::dev::Buf::new(4 * rows * k.1)).collect::<Result<_>>()?;
        Ok(Some(LibDecode { splits, ws, kinds, grid, lens, first, led, calls }))
    }

    /// The splits of a call's grid for attention of window `window` (0: every token). A sequence's own length says how many of them it uses (`plan_splits`), and those
    /// past them are blocks that start and return: a window's row is given the few its pages can use, and not a whole context's. The parts a row's keys are cut into
    /// are the same either way, and so are its bits.
    pub fn splits_of(&self, window: usize) -> i64 {
        self.kinds.iter().position(|k| k.0 == window).map_or(self.splits, |i| self.grid[i])
    }

    /// The bytes of its workspace.
    #[cfg(feature = "dev")]
    pub fn bytes(&self) -> usize {
        self.ws.bytes
    }

    /// The workspace made for a call of `drows` rows at least (a step's rows that decode, all in one call: `Dyn::attn_lead`). The splits stay: a sequence's bits do not depend on the batch.
    pub fn grow(&mut self, lib: &crate::ffi::Lib, drows: usize) -> Result<()> {
        let need = calls_room(&self.calls, drows, self.splits, |b, h, g, d, s| lib.kv_decode_workspace(b, h, g, d, s))?;
        if need > self.ws.bytes {
            self.ws = crate::dev::Buf::zeroed(need)?;
        }
        Ok(())
    }
}

/// Whether a step's rows of one sequence are read together by the decode attention: by the engine's own kernels (`fold::on`), unless a development build's GLYD_ENGINE_ATTN_JOINED=0 asks for each by
/// itself, for the checks and timings that compare the two.
pub(super) fn joins_rows() -> bool {
    crate::fold::on() && crate::tune!("GLYD_ENGINE_ATTN_JOINED").is_none_or(|v| v != "0")
}

/// The most pages of 16 tokens a row reads in a context of `ctx` tokens: its window's (0: none, the whole context), which starts anywhere in a page.
fn pages_read(window: usize, ctx: usize) -> usize {
    let whole = ctx.div_ceil(16);
    if window == 0 {
        whole
    } else {
        whole.min((window + 15).div_ceil(16))
    }
}

/// Dynamic shared memory of a warp kernel's block of head `d` and `rg` warps that score (`block64`: on a GPU of `Dev::block64`, whose blocks hold half the keys
/// of heads of 512; kernels/attn.cu at_kb).
pub(crate) fn rows_smem(d: usize, rg: usize, block64: bool) -> u32 {
    let kb = if block64 && d > 256 { KB / 2 } else { KB };
    ((kb * (d / 2 + 1) + kb * d / 2 + rg * d / 2) * 4) as u32
}

/// A prompt block's rows of the kind's own prompt kernel (kernels/attn.cu PF_ROWS: a key-value head's query heads, token by token) and its keys a tile (PF_KT).
const PF_ROWS: usize = 64;
const PF_KT: usize = 64;

/// Dynamic shared memory of a block of the kind's own prompt kernel (attn_pf_t): K and V [PF_KT][d + 8] bf16.
fn pf_smem(d: usize) -> u32 {
    (2 * PF_KT * (d + 8) * 2) as u32
}

/// The q and k norms of a layer (their weights' small tensors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QkNorm {
    None,
    /// rmsnorm(x) w
    Weight {
        q: usize,
        k: usize,
    },
    /// rmsnorm(x) (1 + w)
    Plus1 {
        q: usize,
        k: usize,
    },
    /// rmsnorm(x), no weight
    Plain,
}

/// The rotary of a layer: rotary table `table` (bf16 cos and sin [positions, pairs]), the pairs (i, i + span / 2) of a head's first `span` dims, the first
/// `pairs` of them turned; with `inter`, the pairs (2i, 2i + 1) (`kinds::RopeStyle::Interleaved`: GPT-J's, Cohere's), at the same angles.
#[derive(Clone, Copy, PartialEq)]
pub struct RopeAt {
    pub table: usize,
    pub span: usize,
    pub pairs: usize,
    pub inter: bool,
}

/// The derived form, with `inter` said only where it is set: the other attentions' operations read as they did before the field (a lowering's digest is of
/// this text: `lower_comp`'s).
impl std::fmt::Debug for RopeAt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("RopeAt");
        s.field("table", &self.table).field("span", &self.span).field("pairs", &self.pairs);
        if self.inter {
            s.field("inter", &self.inter);
        }
        s.finish()
    }
}

/// An output gate o = norm(o) sigmoid(g): head h's gate values at column `off` + h `step` of the projection's rows; the head's weightless norm first where `norm`.
/// `head`: one value a head there (`kinds::GateFrom::Head`), every dim of the head's output times its sigmoid; else a value a dim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateAt {
    pub off: usize,
    pub step: usize,
    pub norm: bool,
    pub head: bool,
}

/// `Op::Attn`: the preparation of the projection's rows (slot `src`, rows `stride` wide: query head h at h `q_step`, the key heads from `k_off`, the value heads
/// from `v_off`, each `dv` wide, or none: K = V, the keys' projection normed without a weight), then the causal attention of the queries over ring `ring`
/// (`window` 0: every position) into Att (head h at h `dv`), gated where `gate`. `writes`: the layer writes its keys and values (a draft model's layers read
/// the big model's ring and write none).
#[derive(Clone, PartialEq)]
pub struct AttnOp {
    pub src: Slot,
    pub stride: usize,
    pub q_step: usize,
    pub k_off: usize,
    pub v_off: Option<usize>,
    pub d: usize,
    /// The values' head width (`kinds::Attn::v_head_dim`): `d`, or narrower (MiMo's 128 under 192). The ring holds a value head in a key head's room (`d`), zeros
    /// after its `dv` values, so the ring's layout and the kernels' reads of it are one width's; the output's heads are `dv` apart, which the output product reads.
    pub dv: usize,
    pub nq: usize,
    pub nk: usize,
    pub writes: bool,
    pub ring: usize,
    pub window: usize,
    pub norm: QkNorm,
    pub v_norm: bool,
    pub rope: Option<RopeAt>,
    pub q_scale: f32,
    pub scale: f32,
    pub softcap: f32,
    pub gate: Option<GateAt>,
    pub round: bool,
    pub sbf16: bool,
    /// The attention over the tokens the indexer's pick before it took (`Op::IdxPick`, its picks' run: src/dynamic/picked.rs), its keys and values in its ring as
    /// any attention's: a sparse attention (`Attn::indexer`). Heads of 256, the gate in the query.
    pub picked: bool,
    /// The kind's sinks (`kinds::Attn::sinks`): the small tensor of a logit a query head that joins every row's softmax and attends to nothing. Such an attention
    /// runs on the kernels that add the sink to a row's sum: the kind's warp kernels, the parts kernel with its merge, and for a prompt chunk of heads of 64 or
    /// 128 the prompt kernel; not on the GPU library's.
    pub sinks: Option<usize>,
    /// The values' factor (`kinds::Attn::v_scale`; 1: none): the preparation multiplies each value by it as it writes the cache, in fp32, rounded once to the
    /// bf16 the cache holds, where the CPU reference multiplies. Every path reads the cache, so every path takes it.
    pub v_scale: f32,
    /// The queries' scale by position (`kinds::Attn::q_pos_scale`: base and power; None: none): the preparation multiplies each query value by (1 + (pos +
    /// 1) / base)^power after its norm and rotary, in fp32, rounded as the prepared queries are (kernels/attn.cu `attn_prep`). Every path reads the
    /// prepared queries, so every path takes it.
    pub q_pos_scale: Option<(f32, f32)>,
    /// The output gate's bias a head (`kinds::GateFrom::OwnBias`): the small tensor, bf16 [nq], whose value a query head is added to each of the head's
    /// gate values, the sum rounded to bf16, before the sigmoid (kernels/attn.cu `at_gated`). Set by `with_gate_bias`; None: no bias.
    pub gate_bias: Option<usize>,
    /// The projection's rows are stored in this many shards, `stride` / `shards` apart, each its query heads, then its key heads, then its value heads (a fused
    /// q-k-v matrix as MiMo stores it, `sharded`): `k_off` and `v_off` are then into a shard. 1: every query head, then every key head, then every value head.
    pub shards: usize,
    /// The attention over the blocks a block-max indexer's pick before it kept (`Op::IdxPick` with `IdxKeys::BlockMax`: `IndexForm::Max`, MiniMax's; or the
    /// regions a regions indexer's pick kept, `IdxKeys::Regions`: `IndexForm::Regions`, Step5's), blocks of this many positions: each key-value head's query heads score the keys of the blocks its index head's mask holds, and no other (`picked::KeptRun`; kernels/attn.cu
    /// `at_kept`). The warp kernels read the mask (`warp_only`), and the tiles where the GPU has them for it (`PromptTiles::takes_wider`, `StepTiles`).
    pub kept: Option<usize>,
    /// The queries scaled a channel after the preparation (`kinds::Attn::q_chan`, Dory's): the small tensor, fp32 [2 nq d] as `Op::Blend` reads its
    /// factors (each channel's scale, then zeros: `SmallForm::Chan`), by which the prepared queries are multiplied in place, the product in fp32 rounded
    /// to the bf16 they are held in (kernels/residual.cu `res_gate`), once a pass's preparation has written them (`Dyn::attn_prep`; a decode row's,
    /// `Dyn::attn_lead`). Every path reads the prepared queries, so every path takes it. None: none.
    pub q_chan: Option<usize>,
    /// Relative-position logits (`kinds::Attn::rel`, Inkling's): each query row's `dim` values a head at column `off` + h dim of the projection's row (its product
    /// stacked after q, k and v), and the bank of biases by distance, the small tensor `table` (bf16 [dim, extent]): the bias of a key at distance r below
    /// `extent` is sum_j s[h][j] table[j][r], in fp32, added to the scaled score (times the temperature where `log_scale` is set; kernels/attn.cu `at_rel`).
    /// The warp kernels add it (`warp_only`), and the tiles as they read a mask. None: none.
    pub rel: Option<RelAt>,
    /// The log-scaled temperature (`kinds::Attn::log_scale`: alpha and the floor): the preparation multiplies each query value by tau = 1 + alpha ln(max(1, (pos +
    /// 1) / floor)) after its norm, in fp32, rounded as the prepared queries are, and the relative bias of the row's scores is times tau. None: none.
    pub log_scale: Option<(f32, f32)>,
    /// A sink a row's own (`kinds::Attn::token_sinks`, Inkling 2's): each query row's logit a head at column `sink_col` + h of the projection's row (its product
    /// stacked after the others'), beside the scaled scores in the head's softmax, attending to nothing (kernels/attn.cu `at_sink`, `sink_rs`). The warp kernels,
    /// the parts kernel's merge and the prompt kernel of heads of 64 and 128 add a sink (`warp_only`, `KernAttn::prompt`). None: none.
    pub sink_col: Option<usize>,
    /// The attention whose window keeps the prompt (`kinds::Attn::prompt_kept`, Unlimited OCR's reference sliding window), its window this many positions:
    /// over a ring that holds every key (`window` 0), each row scores the keys its mask holds, the positions of its sequence's prompt and its own last
    /// ones, the query's among them. The masks are a bit a position, the same for every key-value head, written before the attention's kernels by one of
    /// their own from each row's position and its sequence's prompt length (kernels/attn.cu `attn_prompt_mask`, `Dyn::prompt_masks`), in the room the
    /// block-max indexer's masks have (`picked::KeptRun`), and read as those are (`at_kept`), by the kernels that read a mask (`warp_only`), and the
    /// host says each row's prompt length when it launches them, so a model with one captures no graph (`keeps_prompt`). None: none.
    pub prompt_kept: Option<usize>,
    /// The attention over DASH's pick before it (`Op::IdxPick` with `IdxKeys::Dash`: `kinds::IndexForm::Dash`, Unlimited OCR's second release's), blocks
    /// of `.0` positions beside a local window of `.1` positions: over a ring that holds every key, each row scores the keys its mask holds (a bit a
    /// position, the same for every key-value head: the window's and the read blocks', `at_kept`), the score of a key behind the window plus its
    /// block's bias (`AttnArgs::pbias`, the pick's room, `picked::KeptRun`). The warp kernels alone read the masks and the biases (`warp_only`). None:
    /// none.
    pub dash: Option<(usize, usize)>,
    /// The window reaches as far after a row's position as before it (`kinds::Attn::two_sided`, EmbeddingGemma 2's sliding layers): in a pass that reads
    /// both ways (`Dyn::both`, each row's last key the input's last) a row reads the keys within `window` - 1 of its own position on either side, the
    /// warp kernels' window centred on the row's position (kernels/attn.cu `AttnArgs::two`); a pass that reads in order has no key after a row, and the
    /// window is the plain one. False elsewhere.
    pub two_sided: bool,
    /// In a pass that reads both ways (`Dyn::both`) a row reads no key after its own all the same (`kinds::DFlash::causal`, a block draft model's layers).
    /// False elsewhere.
    pub in_order: bool,
    /// The keys and values of the rows alone, written to the ring: no queries and no output (a block draft model's context, `ModelDesc::context`). False
    /// elsewhere.
    pub keys_alone: bool,
    /// The GPUs the attention's heads are shared out among, `nq` and `nk` those of one of them (`heads::by_heads`); 1: every head is here.
    pub spread: usize,
}

/// Relative-position logits as an attention operation reads them (`AttnOp::rel`): the query's mix at column `off` of the projection's row, `dim` values a head,
/// the bank `table` (a small tensor) over `extent` distances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelAt {
    pub off: usize,
    pub dim: usize,
    pub extent: usize,
    pub table: usize,
}

/// The most values a head the kernels' relative logits mix (kernels/attn.cu AT_REL).
pub const REL_DIM: usize = 64;

/// The derived form, with `q_chan`, `rel`, `log_scale` and `sink_col` said only where they are set: the other attentions' operations read as they did before the fields (a
/// lowering's digest is of this text).
impl std::fmt::Debug for AttnOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("AttnOp");
        s.field("src", &self.src)
            .field("stride", &self.stride)
            .field("q_step", &self.q_step)
            .field("k_off", &self.k_off)
            .field("v_off", &self.v_off)
            .field("d", &self.d)
            .field("dv", &self.dv)
            .field("nq", &self.nq)
            .field("nk", &self.nk)
            .field("writes", &self.writes)
            .field("ring", &self.ring)
            .field("window", &self.window)
            .field("norm", &self.norm)
            .field("v_norm", &self.v_norm)
            .field("rope", &self.rope)
            .field("q_scale", &self.q_scale)
            .field("scale", &self.scale)
            .field("softcap", &self.softcap)
            .field("gate", &self.gate)
            .field("round", &self.round)
            .field("sbf16", &self.sbf16)
            .field("picked", &self.picked)
            .field("sinks", &self.sinks)
            .field("v_scale", &self.v_scale)
            .field("q_pos_scale", &self.q_pos_scale)
            .field("gate_bias", &self.gate_bias)
            .field("shards", &self.shards)
            .field("kept", &self.kept);
        if let Some(q) = &self.q_chan {
            s.field("q_chan", q);
        }
        if let Some(r) = &self.rel {
            s.field("rel", r);
        }
        if let Some(l) = &self.log_scale {
            s.field("log_scale", l);
        }
        if let Some(c) = &self.sink_col {
            s.field("sink_col", c);
        }
        if let Some(w) = &self.prompt_kept {
            s.field("prompt_kept", w);
        }
        if let Some(d) = &self.dash {
            s.field("dash", d);
        }
        if self.two_sided {
            s.field("two_sided", &self.two_sided);
        }
        if self.in_order {
            s.field("in_order", &self.in_order);
        }
        if self.keys_alone {
            s.field("keys_alone", &self.keys_alone);
        }
        if self.spread != 1 {
            s.field("spread", &self.spread);
        }
        s.finish()
    }
}

impl AttnOp {
    /// The operation of layer kind `a` whose projection (queries, an in-query gate interleaved with them, keys, values, an own gate: in that order) is in `src`, its
    /// keys and values ring `ring`, its rotary table `table`, its q and k norms' weights the small tensors `qk`. Its arithmetic is the kind's rounding points
    /// (`kinds::AttnRounding`): Eager's and Sdpa's rope, norms, queries' scale and gate in bf16 arithmetic (`round`), Eager's scores the bf16 of their dot
    /// products and of their scale (`sbf16`), Sdpa's scale on the queries before the rope (the scores then unscaled); Flash's one rounding at the end of each.
    /// F32 (transformers in float32) runs as Flash: the executor's activations are bf16. The rotary's table is bf16 cos and sin whatever the rounding
    /// (`FlashTable` names that in the reference too, and every builder of a family with a rotary but Gemma 4's and Muse Spark's names it).
    pub fn of(a: &kinds::Attn, src: Slot, ring: usize, table: Option<usize>, qk: Option<(usize, usize)>) -> Result<AttnOp> {
        let (d, dv, nq, nk) = (a.head_dim, a.v_head_dim, a.heads, a.kv_heads);
        if !a.v_scale.is_finite() || a.v_scale == 0.0 {
            return err(format!("attention whose values are scaled by {}: not a factor", a.v_scale));
        }
        if a.q_pos_scale.is_some_and(|(base, power)| !base.is_finite() || base <= 0.0 || !power.is_finite() || power == 0.0) {
            return err(format!("attention whose queries are scaled by their position with {:?}: a base above 0 and a power that is not", a.q_pos_scale));
        }
        if ![64, 128, 192, 256, 512].contains(&d) || dv == 0 || dv > d {
            return err(format!("attention heads of {d} (values {dv}): the kernels take 64, 128, 192, 256 or 512, the values as wide or narrower"));
        }
        // (values narrower than the head: the gate's kernels and the keys' projection as the values are one width's)
        if dv != d && (a.gate.is_some() || a.k_eq_v) {
            return err(format!("attention heads of {d} with values of {dv} and an output gate, or the keys as the values: not an operation of this executor"));
        }
        if nk == 0 || nq % nk != 0 || nq / nk > MAX_G {
            return err(format!("{nq} query heads over {nk} key-value heads: the kernels take up to {MAX_G} a key-value head"));
        }
        // (DASH sparse attention is `dash`'s operation, which the dense lowering makes: any other lowering refuses it here)
        if a.indexer.as_ref().is_some_and(|ix| matches!(ix.form, kinds::IndexForm::Dash(_))) {
            return err(format!("attention: {}", kinds::Dash::NOT_RUN));
        }
        // (the indexer over closed regions, Step5's, is `kept`'s operation, which the dense lowering makes: any other lowering refuses it here)
        if a.indexer.as_ref().is_some_and(|ix| matches!(ix.form, kinds::IndexForm::Regions { .. })) {
            return err(format!("attention: {}", kinds::Indexer::REGIONS_NOT_RUN));
        }
        if a.sinks || a.bias || a.indexer.is_some() {
            return err("attention with sinks, a bias or an indexer: not an operation of this executor (a sparse attention's is `picked` or `kept`)");
        }
        // (a window that keeps the prompt is `prompt_kept`'s operation, which the dense lowering of plain layers makes: any other lowering refuses it here)
        if a.prompt_kept {
            return err(format!("attention: {}", kinds::Attn::PROMPT_KEPT_NOT_RUN));
        }
        // (a two-sided window centres a row's keys on its position: relative logits and a row's own sink read the row's position as its last key's)
        if a.two_sided && (a.window.is_none() || a.rel.is_some() || a.token_sinks) {
            return err(format!(
                "a two-sided window of {:?} with relative logits ({}) or a row's own sinks ({}): not an operation of this executor",
                a.window,
                a.rel.is_some(),
                a.token_sinks
            ));
        }
        if a.gate.is_some_and(|g| g.from == kinds::GateFrom::Latent) {
            return err(format!("attention: {}", kinds::GateFrom::LATENT_NOT_RUN));
        }
        let in_query = a.gate.is_some_and(|g| g.from == kinds::GateFrom::InQuery);
        let q_step = if in_query { 2 * d } else { d };
        let k_off = nq * q_step;
        let v_off = (!a.k_eq_v).then_some(k_off + nk * d);
        let after = k_off + nk * d + if a.k_eq_v { 0 } else { nk * dv };
        let gate = match a.gate {
            None => None,
            Some(g) if g.act != kinds::Act::Sigmoid => return err(format!("an output gate of {:?}: the kernels take sigmoid", g.act)),
            Some(g) if g.from == kinds::GateFrom::InQuery => Some(GateAt { off: d, step: 2 * d, norm: g.norm.is_some(), head: false }),
            // (a value a head, LFM's: its product's `nq` rows after the values', a head's one value each)
            Some(g) if g.from == kinds::GateFrom::Head => Some(GateAt { off: after, step: 1, norm: g.norm.is_some(), head: true }),
            Some(g) => Some(GateAt { off: after, step: d, norm: g.norm.is_some(), head: false }),
        };
        let mut stride = after
            + match a.gate.map(|g| g.from) {
                Some(kinds::GateFrom::Own | kinds::GateFrom::OwnBias) => nq * d,
                Some(kinds::GateFrom::Head) => nq,
                _ => 0,
            };
        // (relative-position logits, Inkling's: their product's rows after the others', a head's `dim` values; the bank unnamed until the lowering names its
        // small tensor, `with_rel_table`: an operation left so is refused where it runs)
        let rel = match a.rel {
            None => None,
            Some(r) if r.dim == 0 || r.dim > REL_DIM || r.extent == 0 => {
                return err(format!(
                    "relative logits of {} values a head over {} distances: the kernels take 1 to {REL_DIM} values and a distance",
                    r.dim, r.extent
                ));
            }
            Some(r) => {
                let at = RelAt { off: stride, dim: r.dim, extent: r.extent, table: usize::MAX };
                stride += nq * r.dim;
                Some(at)
            }
        };
        // (a sink a row's own, Inkling 2's: its product's rows after the others', a value a query head)
        let sink_col = a.token_sinks.then(|| {
            stride += nq;
            stride - nq
        });
        if a.log_scale.is_some_and(|(alpha, floor)| !alpha.is_finite() || !(floor > 0.0 && floor.is_finite())) {
            return err(format!("an attention whose temperature is log-scaled by {:?}: an alpha and a floor above 0", a.log_scale));
        }
        let rms = |n: &Option<kinds::Norm>| -> Result<()> {
            match n {
                Some(n) if n.kind != kinds::NormKind::Rms => err(format!("a q, k or v norm of {:?}: the kernels take RMS norms", n.kind)),
                _ => Ok(()),
            }
        };
        rms(&a.q_norm)?;
        rms(&a.k_norm)?;
        rms(&a.v_norm)?;
        let norm = match (a.q_norm.map(|n| n.weight), qk) {
            (None, _) => QkNorm::None,
            // (queries normed with no weight and keys with one, as Domyn Edge's: the weighted norm, the queries' weight the tensor of ones the lowering names)
            (Some(kinds::NormWeight::None), Some((q, k))) if a.k_norm.map(|n| n.weight) == Some(kinds::NormWeight::Plain) => QkNorm::Weight { q, k },
            (Some(kinds::NormWeight::None), _) => QkNorm::Plain,
            (Some(kinds::NormWeight::Plain), Some((q, k))) => QkNorm::Weight { q, k },
            (Some(kinds::NormWeight::PlusOne), Some((q, k))) => QkNorm::Plus1 { q, k },
            (w, _) => return err(format!("q and k norms of {w:?} (weights {qk:?}): not an operation of this executor")),
        };
        let q_bare_k_weighted = matches!(norm, QkNorm::Weight { .. }) && a.q_norm.map(|n| n.weight) == Some(kinds::NormWeight::None);
        if (a.k_norm.map(|n| n.weight) != a.q_norm.map(|n| n.weight) && !q_bare_k_weighted) || a.v_norm.is_some_and(|n| n.weight != kinds::NormWeight::None) {
            return err("q and k norms of different kinds, or a v norm with a weight: not an operation of this executor");
        }
        let rope = match (&a.rope, table) {
            (None, _) => None,
            (Some(r), Some(table)) if r.dim <= d && r.freqs <= r.dim / 2 => {
                Some(RopeAt { table, span: r.dim, pairs: r.freqs, inter: r.style == kinds::RopeStyle::Interleaved })
            }
            (Some(r), t) => return err(format!("a rotary of {r:?} (table {t:?}): the kernels turn the pairs of a table's within a head")),
        };
        use kinds::AttnRounding::*;
        let (round, sbf16, prescale) = match a.rounding {
            F32 | Kept | Flash | FlashTable => (false, false, false),
            Eager => (true, true, false),
            Sdpa => (true, false, true),
        };
        let (q_scale, scale) = if prescale { (a.scale, 1.0) } else { (1.0, a.scale) };
        Ok(AttnOp {
            src,
            stride,
            q_step,
            k_off,
            v_off,
            d,
            dv,
            nq,
            nk,
            writes: true,
            ring,
            window: a.window.unwrap_or(0),
            norm,
            v_norm: a.v_norm.is_some(),
            rope,
            q_scale,
            scale,
            softcap: a.softcap.unwrap_or(0.0),
            gate,
            round,
            sbf16,
            picked: false,
            sinks: None,
            v_scale: a.v_scale,
            q_pos_scale: a.q_pos_scale,
            // (a gate with a bias a head: unnamed until the lowering names its small tensor, `with_gate_bias`; an operation left so is refused where it runs)
            gate_bias: a.gate.is_some_and(|g| g.from == kinds::GateFrom::OwnBias).then_some(usize::MAX),
            shards: 1,
            kept: None,
            q_chan: None,
            rel,
            log_scale: a.log_scale,
            sink_col,
            prompt_kept: None,
            dash: None,
            two_sided: a.two_sided,
            in_order: false,
            keys_alone: false,
            spread: 1,
        })
    }

    /// The operation of an attention whose window keeps the prompt (`a` with `kinds::Attn::prompt_kept`): the attention over the whole context (`of`, its
    /// ring every key's) reading the masks made of each row's prompt and window (`prompt_kept`: the window). A window of a position or more, keys and
    /// values of its own, a bit a position for every position the kernels' masks hold; sinks, relative logits, an indexer and another block's keys and
    /// values are not this operation's.
    pub fn prompt_kept(a: &kinds::Attn, src: Slot, ring: usize, table: Option<usize>, qk: Option<(usize, usize)>) -> Result<AttnOp> {
        let Some(w) = a.window.filter(|&w| a.prompt_kept && w > 0 && w <= i32::MAX as usize) else {
            return err(format!("an attention with no window that keeps the prompt (a window of {:?}, the prompt kept {})", a.window, a.prompt_kept));
        };
        if a.sinks || a.token_sinks || a.indexer.is_some() || a.kv_from.is_some() || a.rel.is_some() {
            return err(format!(
                "a window that keeps the prompt on an attention with sinks ({}, a row's own {}), an indexer ({}), another block's keys and values ({:?}) or \
                 relative logits ({}): not an operation of this executor",
                a.sinks,
                a.token_sinks,
                a.indexer.is_some(),
                a.kv_from,
                a.rel.is_some()
            ));
        }
        let mut x = AttnOp::of(&kinds::Attn { window: None, prompt_kept: false, ..a.clone() }, src, ring, table, qk)?;
        x.prompt_kept = Some(w);
        Ok(x)
    }

    /// The operation of DASH sparse attention (`a` with an `IndexForm::Dash` indexer), over the masks and the biases the router's pick before it makes
    /// (`dash`); the rest as `of`, its ring every key's. The router's one head a head wide, whole blocks read of no more than its entmax is over, a
    /// local block or more; no window, or the local window as the window that keeps the prompt (the pick is then told each row's prompt). Sinks,
    /// relative logits, a soft-cap and another block's keys and values are not this operation's: its scores take the blocks' biases alone.
    pub fn dash(a: &kinds::Attn, src: Slot, ring: usize, table: Option<usize>, qk: Option<(usize, usize)>) -> Result<AttnOp> {
        let Some((ix, d)) = a.indexer.as_ref().and_then(|ix| if let kinds::IndexForm::Dash(d) = &ix.form { Some((ix, d)) } else { None }) else {
            return err("an attention with no DASH router");
        };
        let local = d.local * ix.block;
        let windows = match (a.window, a.prompt_kept) {
            (None, false) => true,
            (Some(w), true) => w == local,
            _ => false,
        };
        if ix.heads != 1
            || ix.head_dim != a.head_dim
            || ix.block == 0
            || ix.top_k < ix.block
            || ix.top_k % ix.block != 0
            || d.local == 0
            || d.top_m < ix.top_k / ix.block
            || local > i32::MAX as usize
            || !windows
            || ix.shared
            || ix.rope != 0
            || ix.rope_style.is_some()
            || ix.q_in.is_some()
            || ix.pos_scale
            || ix.rope_tail
        {
            return err(format!(
                "a DASH router of {ix:?} beside heads of {} under a window of {:?} (the prompt kept {}): one head a head wide, whole blocks read of no more \
                 than its entmax is over, a local block or more, no window or the local one as the window that keeps the prompt",
                a.head_dim, a.window, a.prompt_kept
            ));
        }
        if a.sinks || a.token_sinks || a.kv_from.is_some() || a.rel.is_some() || a.softcap.is_some() {
            return err(format!(
                "DASH sparse attention on an attention with sinks ({}, a row's own {}), another block's keys and values ({:?}), relative logits ({}) or a \
                 soft-cap ({:?}): not an operation of this executor",
                a.sinks,
                a.token_sinks,
                a.kv_from,
                a.rel.is_some(),
                a.softcap
            ));
        }
        let mut x = AttnOp::of(&kinds::Attn { indexer: None, window: None, prompt_kept: false, ..a.clone() }, src, ring, table, qk)?;
        x.dash = Some((ix.block, local));
        Ok(x)
    }

    /// `self`, its relative logits' bank the small tensor `table` (bf16 [dim, extent]); refused on an attention with no relative logits.
    pub fn with_rel_table(mut self, table: usize) -> Result<AttnOp> {
        let Some(r) = self.rel.as_mut() else { return err("a bank of relative logits named for an attention that has none") };
        r.table = table;
        Ok(self)
    }

    /// The operation whose projection's rows hold the values last, after an own gate's rows: queries, keys, the gate, values (`of` lays the values before
    /// the gate). A value residual's attention (`kinds::Attn::v_res`): its queries, keys and gate are one product's rows, of the block's input, and its
    /// values another's, of the blend, laid after them (`dynamic::lower::dense`). The values a product of their own, one shard, the gate a value a channel
    /// or none.
    pub fn values_last(mut self) -> Result<AttnOp> {
        if self.rel.is_some() {
            return err("values laid after the gate's rows beside relative logits, whose product's rows are last: not an operation of this executor");
        }
        let Some(v) = self.v_off.filter(|_| self.shards == 1 && self.gate.is_none_or(|g| !g.head && g.step == self.d && g.off >= self.k_off)) else {
            return err("values laid after the gate's rows: an attention of values of their own, one shard, an own gate of a value a channel or none");
        };
        let values = self.nk * self.dv;
        if let Some(g) = self.gate.as_mut() {
            g.off = v;
        }
        self.v_off = Some(self.stride - values);
        Ok(self)
    }

    /// The operation of a sparse attention whose indexer keeps blocks by their best key, a choice a key-value head (`a` with an `IndexForm::Max` indexer), over
    /// the masks the indexer's pick before it makes (`kept`); the rest as `of`. An index head a key-value head, over the whole context: a window, sinks and
    /// another indexer are not this operation's. And of one whose indexer keeps closed regions by their summaries (`IndexForm::Regions`, Step5's): the same
    /// masks, a bit a region, written by that indexer's pick, a whole group of index heads a key-value head.
    pub fn kept(a: &kinds::Attn, src: Slot, ring: usize, table: Option<usize>, qk: Option<(usize, usize)>) -> Result<AttnOp> {
        let ix = match a.indexer.as_ref() {
            Some(ix @ kinds::Indexer { form: kinds::IndexForm::Max { local, .. }, .. }) => {
                let keep = ix.top_k / ix.block.max(1);
                if ix.heads != a.kv_heads
                    || ix.block == 0
                    || keep == 0
                    || *local == 0
                    || *local > keep
                    || ix.shared
                    || ix.rope_style.is_some()
                    || ix.q_in.is_some()
                    || ix.pos_scale
                {
                    return err(format!(
                        "a block-max indexer of {ix:?} for {} key-value heads: an index head a key-value head, blocks of a position or more, the query's own among those kept",
                        a.kv_heads
                    ));
                }
                ix
            }
            Some(ix @ kinds::Indexer { form: kinds::IndexForm::Regions { .. }, .. }) => {
                if a.kv_heads == 0 || ix.heads % a.kv_heads != 0 || ix.block == 0 || ix.top_k < ix.block || ix.top_k % ix.block != 0 || ix.shared {
                    return err(format!(
                        "a regions indexer of {ix:?} for {} key-value heads: whole groups of index heads a key-value head, whole regions of a position or more kept",
                        a.kv_heads
                    ));
                }
                ix
            }
            _ => return err("an attention with no block-max indexer nor one over closed regions"),
        };
        if a.window.is_some() || a.sinks {
            return err(format!("an indexer that keeps blocks on an attention with a window ({:?}) or sinks: not an operation of this executor", a.window));
        }
        let mut x = AttnOp::of(&kinds::Attn { indexer: None, ..a.clone() }, src, ring, table, qk)?;
        x.kept = Some(ix.block);
        Ok(x)
    }

    /// This operation reading a product stored in `shards` shards, each shard its query heads' rows, then its key heads', then its value heads' (the fused
    /// matrix as its checkpoint holds it, multiplied as it is: the preparation finds each head in its shard, so no row of the stored matrix is moved). Each
    /// shard holds whole heads of each sort; a gate, whose values the kernels find by one step, and values that are the keys' projection are refused.
    pub fn sharded(mut self, shards: usize) -> Result<AttnOp> {
        if self.rel.is_some() {
            return err("a fused q, k and v product stored in shards beside relative logits: not an operation of this executor");
        }
        if shards == 0 || self.nq % shards != 0 || self.nk % shards != 0 {
            return err(format!(
                "a fused q, k and v product of {shards} shards for {} query heads over {} key-value heads: whole heads a shard are wanted",
                self.nq, self.nk
            ));
        }
        if self.gate.is_some() || self.v_off.is_none() || self.q_step != self.d {
            return err("a fused q, k and v product stored in shards with an output gate, or with the keys as the values: not an operation of this executor");
        }
        self.k_off = self.nq / shards * self.d;
        self.v_off = Some(self.k_off + self.nk / shards * self.d);
        self.shards = shards;
        Ok(self)
    }

    /// `of` for a kind with sinks, the small tensor `sinks` holding them [heads].
    /// `self`, its gate's bias a head the small tensor `bias` (`kinds::GateFrom::OwnBias`, Beam's: bf16 [nq]); refused on an attention with no gate
    /// of a value a channel of its own product.
    pub fn with_gate_bias(mut self, bias: usize) -> Result<AttnOp> {
        if !self.gate.is_some_and(|g| !g.head && g.step == self.d) {
            return err("a gate's bias a head named for an attention with no gate of its own product, a value a channel");
        }
        self.gate_bias = Some(bias);
        Ok(self)
    }

    pub fn of_sinks(a: &kinds::Attn, src: Slot, ring: usize, table: Option<usize>, qk: Option<(usize, usize)>, sinks: usize) -> Result<AttnOp> {
        if !a.sinks {
            return err("sinks named for an attention that has none");
        }
        let mut op = AttnOp::of(&kinds::Attn { sinks: false, ..a.clone() }, src, ring, table, qk)?;
        op.sinks = Some(sinks);
        Ok(op)
    }

    /// The operation of a sparse attention (`a` with an indexer: Ibis's, `IndexForm::Mean`) whose keys and values are ring `ring`, over the indexer's picks
    /// (`picked`); the rest as `of`. The kernel of the picks takes heads of 256 and an in-query gate.
    pub fn picked(a: &kinds::Attn, src: Slot, ring: usize, table: Option<usize>, qk: Option<(usize, usize)>) -> Result<AttnOp> {
        if a.indexer.as_ref().is_some_and(|x| matches!(x.form, kinds::IndexForm::Max { .. })) {
            return err("a sparse attention whose indexer keeps blocks by their best key: `kept`'s operation, not the kernel of the picks'");
        }
        if a.head_dim != 256 || !a.gate.is_some_and(|g| g.from == kinds::GateFrom::InQuery && g.norm.is_none()) || a.window.is_some() || a.softcap.is_some() {
            return err(format!(
                "a sparse attention of heads of {} (a window {:?}, a soft-cap {:?}): the kernel of the picks takes heads of 256 and an in-query gate",
                a.head_dim, a.window, a.softcap
            ));
        }
        let mut x = AttnOp::of(&kinds::Attn { indexer: None, ..a.clone() }, src, ring, table, qk)?;
        x.picked = true;
        Ok(x)
    }

    /// Where head `j` of `heads` starts in the product's row (`off` + j `step`, or the same within its shard): kernels/attn.cu's at_head, line for line, which
    /// the tests hold to the description's cuts of a fused matrix.
    #[cfg(test)]
    pub(crate) fn head_at(&self, j: usize, heads: usize, off: usize, step: usize) -> usize {
        if self.shards <= 1 {
            return off + j * step;
        }
        let per = heads / self.shards;
        (j / per) * (self.stride / self.shards) + off + (j % per) * step
    }

    /// The kernels' arguments of this operation on n rows, the pointers null (`Dyn::attn` sets them).
    pub(crate) fn args(&self, n: usize, eps: f32) -> AttnArgs {
        let norm = match self.norm {
            QkNorm::None => 0,
            QkNorm::Weight { .. } => 1,
            QkNorm::Plus1 { .. } => 2,
            QkNorm::Plain => 3,
        };
        let g = self.gate.unwrap_or(GateAt { off: 0, step: 0, norm: false, head: false });
        AttnArgs {
            d: self.d as i32,
            stride: self.stride as i32,
            q_step: self.q_step as i32,
            k_off: self.k_off as i32,
            v_off: self.v_off.map_or(-1, |v| v as i32),
            norm,
            v_norm: self.v_norm as i32,
            span: self.rope.map_or(0, |r| r.span as i32),
            pairs: self.rope.map_or(0, |r| r.pairs as i32),
            inter: self.rope.is_some_and(|r| r.inter) as i32,
            n: n as i32,
            nq: self.nq as i32,
            nk: self.nk as i32,
            window: self.window as i32,
            os: (self.nq * self.dv) as i32,
            gs: self.stride as i32,
            g_step: g.step as i32,
            gnorm: g.norm as i32,
            g_head: g.head as i32,
            dv: self.dv as i32,
            shards: self.shards as i32,
            // (a window that keeps the prompt: a bit a position)
            pblock: self.kept.unwrap_or(usize::from(self.prompt_kept.is_some() || self.dash.is_some())) as i32,
            // (DASH: the positions of a block a bias is of, and the local window whose keys take none)
            bblock: self.dash.map_or(0, |d| d.0 as i32),
            blocal: self.dash.map_or(0, |d| d.1 as i32),
            round: self.round as i32,
            sbf16: self.sbf16 as i32,
            S: SPLITS as i32,
            q_scale: self.q_scale,
            eps,
            scale: self.scale,
            sl2: sl2(self.scale),
            softcap: self.softcap,
            v_scale: self.v_scale,
            pos_pow: self.q_pos_scale.map_or(0.0, |x| x.1),
            pos_base: self.q_pos_scale.map_or(0.0, |x| x.0),
            drel: self.rel.map_or(0, |r| r.dim as i32),
            rext: self.rel.map_or(0, |r| r.extent as i32),
            ls_alpha: self.log_scale.map_or(0.0, |x| x.0),
            ls_floor: self.log_scale.map_or(0.0, |x| x.1),
            sink_rs: self.sink_col.map_or(0, |_| self.stride as i64),
            two: self.two_sided as i32,
            ..AttnArgs::default()
        }
    }

    /// Whether a decode row of this attention takes the GPU library's decode (`LibDecode`): heads of 128, 256 or 512, up to 8 query heads a kv head or one kv head
    /// (its query heads in calls of 8), no soft-cap; the shapes the 12-bit pages take.
    pub(crate) fn lib_decode(&self) -> bool {
        decode_call(self.nq, self.nk, self.kv_heads(), self.d).is_some() && self.softcap == 0.0 && !self.warp_only()
    }

    /// Whether this attention runs on the kind's warp kernel (a prompt chunk) and its parts kernel with their merge (a decode row), or on the tiles where the GPU has them for it: one with sinks, which
    /// those add to a row's sum; heads of 192, which only those have an instance for; values narrower than the head, whose output those write `dv` apart;
    /// relative logits, whose bias those add to a score (`rel`); masks of the keys a row attends to, which those read (`kept`, `prompt_kept`). Not the prompt
    /// kernel on the tensor cores (but for sinks on heads of 64 and 128, which that kernel adds: `KernAttn::prompt`), not the GPU library's decode, and its ring
    /// is not held in 12-bit pages (`kv12::shapes`).
    pub(crate) fn warp_only(&self) -> bool {
        self.sinks.is_some()
            || self.sink_col.is_some()
            || self.d == 192
            || self.dv != self.d
            || self.kept.is_some()
            || self.rel.is_some()
            || self.prompt_kept.is_some()
            || self.dash.is_some()
    }

    /// The decode's calls a row's query heads take (8 at most each).
    pub(crate) fn dparts(&self) -> usize {
        (self.nq / self.nk).div_ceil(MAX_DG)
    }

    /// The layer's key-value heads on every GPU they are shared out among: what a kernel, or the parts it cuts a head's keys into, is chosen by, so that a
    /// GPU which holds some of the heads adds their keys as one that holds them all does.
    pub(crate) fn kv_heads(&self) -> usize {
        self.nk * self.spread
    }

    /// The q and k norms' small tensors, where they have weights.
    pub(super) fn weights(&self) -> Option<(usize, usize)> {
        match self.norm {
            QkNorm::Weight { q, k } | QkNorm::Plus1 { q, k } => Some((q, k)),
            _ => None,
        }
    }
}

/// The scores' factor in log2 units, as the kernels take it.
pub fn sl2(scale: f32) -> f32 {
    (scale as f64 * std::f64::consts::LOG2_E) as f32
}

/// kernels/attn.cu's AttnArgs, field for field.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
#[allow(non_snake_case)]
pub(crate) struct AttnArgs {
    pub src: u64,
    pub qw: u64,
    pub kw: u64,
    pub cs: u64,
    pub sn: u64,
    pub qpos: u64,
    pub kpos: u64,
    pub qo: u64,
    pub kc: u64,
    pub vc: u64,
    pub tab: u64,
    pub out: u64,
    pub gate: u64,
    pub part: u64,
    /// Each row's M-RoPE position (t, h, w) at 6 r i32s (src/dynamic/images.rs `Dyn::rope3`); 0: the row's position alone.
    pub rpos: u64,
    /// The sinks, a bf16 logit a query head (`AttnOp::sinks`); 0: none.
    pub sink: u64,
    /// Row t's table at tab + t tstride entries (a step's rows that decode, each its sequence's: `rows::RowTabs`); 0: one table for every row.
    pub tstride: i64,
    /// The M-RoPE's sections (kernels/attn.cu `mrope_ax`): interleaved, 3 sections[1] in the low 16 bits, 3 sections[2] in the next 16; or `images`' other map.
    pub rax: u64,
    /// The masks of the blocks each row's key-value heads attend to (`AttnOp::kept`), row t's head j at (t nk + j) `pwords` words; 0: every position.
    pub pick: u64,
    pub d: i32,
    pub stride: i32,
    pub q_step: i32,
    pub k_off: i32,
    pub v_off: i32,
    pub norm: i32,
    pub v_norm: i32,
    pub span: i32,
    pub pairs: i32,
    pub cap: i32,
    pub n: i32,
    pub nq: i32,
    pub nk: i32,
    pub window: i32,
    pub os: i32,
    pub gs: i32,
    pub g_step: i32,
    pub gnorm: i32,
    /// The gate is one value a head (`GateAt::head`).
    pub g_head: i32,
    /// The values' head width (`AttnOp::dv`); 0: `d`.
    pub dv: i32,
    /// The shards the projection's rows are stored in (`AttnOp::shards`); 0 or 1: none.
    pub shards: i32,
    /// `pick`'s positions a block and its words a row's key-value head.
    pub pblock: i32,
    pub pwords: i32,
    pub round: i32,
    pub sbf16: i32,
    pub S: i32,
    pub q_scale: f32,
    pub eps: f32,
    pub scale: f32,
    pub sl2: f32,
    pub softcap: f32,
    /// The values' factor as the cache takes them (`AttnOp::v_scale`); 0 or 1: none.
    pub v_scale: f32,
    /// The rotary turns the pairs (2i, 2i + 1) (`RopeAt::inter`); 0: (i, i + span / 2).
    pub inter: i32,
    /// The queries' scale by position (`AttnOp::q_pos_scale`): its power and its base; a power of 0: none.
    pub pos_pow: f32,
    pub pos_base: f32,
    /// The gate's bias a query head, bf16 [nq] (`AttnOp::gate_bias`); 0: none.
    pub gbias: u64,
    /// Relative logits (`AttnOp::rel`): the first row's mix (its heads' `drel` values from its column, rows `stride` apart) and the bank, bf16 [drel, rext];
    /// 0: none.
    pub rel: u64,
    pub rtab: u64,
    pub drel: i32,
    pub rext: i32,
    /// The log-scaled temperature (`AttnOp::log_scale`): its alpha and its floor; an alpha of 0: none.
    pub ls_alpha: f32,
    pub ls_floor: f32,
    /// The sinks a row's own (`AttnOp::sink_col`): row t's logits at `sink` + t `sink_rs` values (its column of the projection's row); 0: a logit a query head.
    pub sink_rs: i64,
    /// A bias a block of positions for each row (`AttnOp::dash`): row t's block b's at `pbias` + (t `bnb` + b) fp32, added to the score of a key of the
    /// block that is behind the row's last `blocal` positions; 0: none. `bblock`: the positions a block.
    pub pbias: u64,
    pub bblock: i32,
    pub bnb: i32,
    pub blocal: i32,
    /// The window centred on each row's position `qpos` (`AttnOp::two_sided`); 0: behind its last key.
    pub two: i32,
}

impl AttnArgs {
    /// Whether the preparation of eight values a thread (kernels/attn_prep.cu) takes the call: every head, weight and angle it reads or writes lies on 16 bytes, eight values of a head turn alike, and
    /// the GPU is NVIDIA's (an AMD compiler joins the products and sums of the other kernel in a way of its own).
    pub(crate) fn by_eights(&self) -> bool {
        let at = [self.src, self.qw, self.kw, self.cs, self.sn, self.qo, self.kc, self.vc].iter().all(|p| p % 16 == 0);
        let shard = self.stride / self.shards.max(1);
        let values = [self.stride, shard, self.q_step, self.k_off, self.v_off.max(0), self.dv, self.span / 2, self.pairs].iter().all(|v| v % 8 == 0);
        at && values && !crate::vendor::amd()
    }
}

/// kernels/attn.cu's attn_prompt_mask, line for line, for one word of one row's mask: the bits of positions 32 `word` on that the row at position `row`
/// of a sequence whose prompt is `prompt` tokens attends to under a window of `window` that keeps the prompt. What the tests hold to the CPU
/// reference's rule (`reference::attention::in_window`).
#[cfg(test)]
fn prompt_mask_word(row: i32, word: i32, prompt: i32, window: i32) -> u32 {
    let mut bits = 0u32;
    for b in 0..32 {
        let kp = word * 32 + b;
        if kp <= row && (kp < prompt || row - kp < window) {
            bits |= 1u32 << b;
        }
    }
    bits
}

/// The threads for each multiprocessor (`KernAttn::prep_many`): half of what one holds.
const PREP_MANY: u64 = 1024;

/// Threads of a block of the kernel that writes the masks of a window that keeps the prompt (kernels/attn.cu `attn_prompt_mask`: a thread a row's word).
const PROMPT_MASK_THREADS: usize = 256;

/// The arguments of the preparation of many rows.
type PrepEights = crate::dev::ArgsOf<crate::kt::attn_prep_eights64>;

/// kernels/attn.cu's kernels, each by its type (`crate::kt`).
pub(crate) struct KernAttn {
    prep64: crate::kt::attn_prep64,
    prep128: crate::kt::attn_prep128,
    prep192: crate::kt::attn_prep192,
    prep256: crate::kt::attn_prep256,
    prep512: crate::kt::attn_prep512,
    /// The preparation of many rows, of one prompt or of several of a pass (`prep_eights`), of heads of 64, 128, 192, 256 and 512.
    many: [crate::dev::ByArgs<PrepEights>; 5],
    /// The multiprocessors, and the threads for each of them past which a preparation goes by eight values a thread (`by_eights`). A development build's
    /// GLYD_ENGINE_PREP_EIGHTS=N: N of them (a large number: never).
    sms: u32,
    prep_many: u64,
    rows64: crate::kt::attn_rows64,
    rows128: crate::kt::attn_rows128,
    rows192: crate::kt::attn_rows192,
    rows256: crate::kt::attn_rows256,
    rows512: crate::kt::attn_rows512,
    parts64: crate::kt::attn_parts64,
    parts128: crate::kt::attn_parts128,
    parts192: crate::kt::attn_parts192,
    parts256: crate::kt::attn_parts256,
    parts512: crate::kt::attn_parts512,
    merge: crate::kt::attn_merge,
    gate: crate::kt::attn_gate,
    pf64: crate::kt::attn_pf64,
    pf128: crate::kt::attn_pf128,
    prompt_mask: crate::kt::attn_prompt_mask,
    /// The kernel of a prompt's rows on the GPUs that take it (src/kern/prompt_attn.rs), in place of `pf64`, `pf128` and the library's.
    pub(crate) tiles: Option<crate::kern::prompt_attn::PromptTiles>,
    /// The kernel of a step's rows on the GPUs that take it (src/kern/step_attn.rs), in place of the parts kernel for the shapes it has.
    steps: Option<crate::kern::step_attn::StepTiles>,
    block64: bool,
    /// Whether prompt chunks take the tensor-core kernels (the kind's own for heads of 64 and 128, the library's for 256 and 512; a development build's GLYD_ATTN_FA=0:
    /// the warp kernels).
    pub fa: bool,
    /// PROMPT_KEYS rows of queries and as many of their attention, for a prompt's first rows (`prompt`), and the bytes of a row; None where no attention of the model has
    /// heads the library's prompt kernel takes.
    first: Option<(Buf, usize)>,
}

/// The keys a tile of the GPU library's prompt kernel, which begins its tiles at the first row it is given (glyd_gpu_kv_prefill_bf16: 32, or 16 for heads of 512 on a GPU
/// whose blocks have 64 KiB: a multiple of 32 begins a tile of either).
const PROMPT_KEYS: usize = 32;

/// What a prompt's rows ask of the kernel that attends for them (`KernAttn::prompt`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PromptSums {
    /// The kernel of the GPU's class, wherever it begins its tiles of keys.
    Any,
    /// Each row's sums are those of its position alone, wherever its prompt was cut and whatever rows stand beside it: the tiles copied ahead where the class takes them for such rows
    /// (`prompt_attn::by_position_on`), whose places go by position.
    ByPosition,
    /// The same, by the kernels that were there before the tiles copied ahead: an exact reply keeps the bits it had.
    Exact,
    /// The library's kernel from the first row it is given on: sums that change with the place of a cut, for a check to see (`under_budget`).
    Given,
}

/// What a prompt's rows under an indexer's budget ask, which read every token before them (src/dynamic/picked.rs `Dyn::whole_rows`): which rows those are goes by a row's position, and its sums go with it. A
/// development build's GLYD_ENGINE_PICKED_TILES=0 keeps the kernel before the tiles for them, and =given is the mistake that `attncheck` and `kindcheck` have to see.
pub(crate) fn under_budget() -> PromptSums {
    match crate::tune!("GLYD_ENGINE_PICKED_TILES").as_deref() {
        Some("0") => PromptSums::Exact,
        Some("given") => PromptSums::Given,
        _ => PromptSums::ByPosition,
    }
}

impl KernAttn {
    pub fn load(dev: &Dev) -> Result<KernAttn> {
        let k = KernAttn {
            prep64: dev.typed()?,
            prep128: dev.typed()?,
            prep192: dev.typed()?,
            prep256: dev.typed()?,
            prep512: dev.typed()?,
            many: [
                dev.by_args::<crate::kt::attn_prep_eights64>()?,
                dev.by_args::<crate::kt::attn_prep_eights128>()?,
                dev.by_args::<crate::kt::attn_prep_eights192>()?,
                dev.by_args::<crate::kt::attn_prep_eights256>()?,
                dev.by_args::<crate::kt::attn_prep_eights512>()?,
            ],
            sms: dev.sms as u32,
            prep_many: crate::tune!("GLYD_ENGINE_PREP_EIGHTS").and_then(|v| v.parse().ok()).unwrap_or(PREP_MANY),
            rows64: dev.typed()?,
            rows128: dev.typed()?,
            rows192: dev.typed()?,
            rows256: dev.typed()?,
            rows512: dev.typed()?,
            parts64: dev.typed()?,
            parts128: dev.typed()?,
            parts192: dev.typed()?,
            parts256: dev.typed()?,
            parts512: dev.typed()?,
            merge: dev.typed()?,
            gate: dev.typed()?,
            pf64: dev.typed()?,
            pf128: dev.typed()?,
            prompt_mask: dev.typed()?,
            tiles: crate::kern::prompt_attn::PromptTiles::load(dev)?,
            steps: crate::kern::step_attn::StepTiles::load(dev)?,
            block64: dev.block64(),
            // (on. The figures that chose it are the kernels' before these, research/gemma4-kld/results-fa-2026-10-15: against transformers bf16 on gemma-4-31B QAT,
            // wikitext 32 x 512, KLD 0.0192 for g4_fa256 + g4_fa512b where g4_attn_t's was 0.0225. The kernel that runs now is not measured this way)
            fa: {
                // (the switch back, a development build's alone: a release build reads no GLYD_ variable it does not list)
                #[cfg(feature = "dev")]
                let on = std::env::var("GLYD_ATTN_FA").map_or(true, |v| v != "0");
                #[cfg(not(feature = "dev"))]
                let on = true;
                on
            },
            first: None,
        };
        for (kern, d) in [
            (&*k.rows256, 256),
            (&*k.parts256, 256),
            (&*k.rows512, 512),
            (&*k.parts512, 512),
            (&*k.rows128, 128),
            (&*k.parts128, 128),
            (&*k.rows192, 192),
            (&*k.parts192, 192),
        ] {
            kern.allow_smem(rows_smem(d, MAX_G, k.block64))?;
        }
        Ok(k)
    }

    /// Room for a prompt's first rows (`first`), for the widest of the attentions `heads` (the width of a head and the query heads) whose prompts take the library's kernel.
    pub fn first_rows(&mut self, heads: impl Iterator<Item = (usize, usize)>) -> Result<()> {
        let row = heads.filter(|(d, _)| *d > 192).map(|(d, nq)| nq * d * 2).max();
        self.first = row.map(|row| Ok::<_, Error>((Buf::zeroed(2 * PROMPT_KEYS * row)?, row))).transpose()?;
        Ok(())
    }

    /// The preparation of `a.n` rows (`heads`: nq, and nk more where the keys and values are written).
    ///
    /// # Safety
    /// `a`'s buffers live and of the sizes its fields give.
    pub(crate) unsafe fn prep(&self, s: Stream, a: &AttnArgs, heads: usize) -> Result<()> {
        // SAFETY: the caller's word.
        unsafe { self.prep_as(s, a, heads, self.prep_goes_by_eights(a, heads)) }
    }

    /// Whether `prep` takes the kernel of eight values a thread: a call it takes, of so many heads that the other's blocks, of d / 2 threads a head, wait for each other.
    pub(crate) fn prep_goes_by_eights(&self, a: &AttnArgs, heads: usize) -> bool {
        a.by_eights() && a.n as u64 * heads as u64 * a.d as u64 / 2 > self.prep_many * self.sms as u64
    }

    /// `prep` by the kernel of eight values a thread, or of two. Both write the same bits (`rowcheck`).
    ///
    /// # Safety
    /// As `prep`; `eights` only where `AttnArgs::by_eights`.
    pub(crate) unsafe fn prep_as(&self, s: Stream, a: &AttnArgs, heads: usize, eights: bool) -> Result<()> {
        let (n, d) = (a.n as u32, a.d as usize);
        if eights {
            // SAFETY: the caller's word.
            return unsafe { self.prep_eights(s, a, heads, &[Run { row: 0, rows: a.n as usize, state: a.tab }]) };
        }
        let grid = [n, heads as u32, 1];
        let block = [(d / 2) as u32, 1, 1];
        match d {
            64 => launch!(self.prep64, grid, block, s; *a),
            128 => launch!(self.prep128, grid, block, s; *a),
            192 => launch!(self.prep192, grid, block, s; *a),
            256 => launch!(self.prep256, grid, block, s; *a),
            512 => launch!(self.prep512, grid, block, s; *a),
            _ => err(format!("attention heads of {d}")),
        }
    }

    /// The preparation of eight values a thread (kernels/attn_prep.cu) for the rows of `runs` in one launch: `a`'s addresses are those of the pass's first row, and a run's state is the block table of its first
    /// row's sequence (row r's own `a.tstride` r entries after it; `a.n` and `a.tab` are not read).
    ///
    /// # Safety
    /// As `prep`, of every run's rows; no two of `runs` have a row or a sequence in common; `AttnArgs::by_eights`.
    unsafe fn prep_eights(&self, s: Stream, a: &AttnArgs, heads: usize, runs: &[Run]) -> Result<()> {
        let of = [64, 128, 192, 256, 512].iter().position(|&d| d == a.d).ok_or_else(|| crate::ffi::Error(format!("attention heads of {}", a.d)))?;
        for ps in Prompts::launches(runs, 1, usize::MAX) {
            // (a head's threads are a power of two: heads of 192 leave four of 16 idle)
            let warps = (ps.places() as u64 * heads as u64 * (a.d as u64).div_ceil(16).next_power_of_two()).div_ceil(32) as u32;
            // (a warp a block while the processors have room for them all, else four)
            let by = if warps <= 16 * self.sms { 1 } else { 4 };
            launch!(self.many[of], [warps.div_ceil(by), 1, 1], [32 * by, 1, 1], s; *a, ps, heads as i32)?;
        }
        Ok(())
    }

    /// `prep` of the rows of the prompts `runs` of a pass, in one launch where their attention is one the kernel of many rows takes: `a`'s addresses are those of the pass's first row, and a run's state is
    /// its sequence's block table (`a.n` and `a.tab` are not read). A row's values are `prep`'s, which are those of the row alone.
    ///
    /// # Safety
    /// As `prep`, of every run's rows; no two of `runs` have a row or a sequence in common.
    pub(crate) unsafe fn prep_runs(&self, s: Stream, a: &AttnArgs, heads: usize, runs: &[Run]) -> Result<()> {
        if a.by_eights() {
            // SAFETY: the caller's word.
            return unsafe { self.prep_eights(s, &AttnArgs { tstride: 0, ..*a }, heads, runs) };
        }
        for r in runs {
            let at = |to: u64, bytes: usize| if to == 0 { 0 } else { to + (r.row * bytes) as u64 };
            let one = AttnArgs {
                n: r.rows as i32,
                tab: r.state,
                tstride: 0,
                src: at(a.src, 2 * a.stride as usize),
                qo: at(a.qo, 2 * (a.nq * a.d) as usize),
                qpos: at(a.qpos, 4),
                rpos: at(a.rpos, 24),
                ..*a
            };
            // SAFETY: the caller's word: the run's own rows.
            unsafe { self.prep(s, &one, heads)? };
        }
        Ok(())
    }

    /// `prompt` for the prompts `runs` of a pass in one launch of the tiles copied ahead, then the gate of their rows: `a`'s addresses are those of the pass's first row, and a run's state is its sequence's
    /// block table. For an attention whose prompts take those tiles (`prompt_tiles`): the kernels before them take one sequence's rows each. A row's bits are those `prompt` gives it.
    ///
    /// # Safety
    /// As `prompt`, of every run's rows.
    pub(crate) unsafe fn prompt_runs(&self, s: Stream, a: &AttnArgs, runs: &[Run]) -> Result<()> {
        let tiles = self
            .prompt_tiles(a, PromptSums::Any)
            .ok_or_else(|| crate::ffi::Error("a pass's prompts in one launch of an attention that has no tiles for them".into()))?;
        tiles.launch_runs(s, a, runs)?;
        for (row, rows) in adjoining(runs) {
            let at = |to: u64, stride: i32| if to == 0 { 0 } else { to + (2 * row * stride as usize) as u64 };
            self.gate(s, &AttnArgs { n: rows as i32, out: at(a.out, a.os), gate: at(a.gate, a.gs), ..*a })?;
        }
        Ok(())
    }

    /// A decode row's attention for each of `a.n` rows (each at its own position): the keys in SPLITS parts into `a.part`, then combined (and gated) into `a.out`.
    ///
    /// # Safety
    /// As `prep`; `a.part` holds n nq SPLITS (d + 2) floats.
    pub(crate) unsafe fn decode(&self, s: Stream, a: &AttnArgs) -> Result<()> {
        let (n, d, nq, nk) = (a.n as u32, a.d as usize, a.nq as u32, a.nk as u32);
        let g = (nq / nk) as usize;
        let (grid, block, smem) = ([n, nk, SPLITS as u32], [(32 * g.max(PART_WARPS)) as u32, 1, 1], rows_smem(d, g, self.block64));
        let parts = match d {
            64 => self.parts64.sig(),
            128 => self.parts128.sig(),
            192 => self.parts192.sig(),
            256 => self.parts256.sig(),
            512 => self.parts512.sig(),
            _ => return err(format!("attention heads of {d}")),
        };
        launch!(parts, grid, block, smem smem, s; *a)?;
        launch!(self.merge, [n, nq, 1], [d as u32, 1, 1], s; *a)
    }

    /// The attention of a step's rows that the library's decode does not take: the rows of a sequence together in tiles (`steps`) where the GPU and the shape have that, else `decode`, as for rows that are to be
    /// `exact`, which keep its bits. of: the rows' sequences; None: one sequence's rows.
    ///
    /// # Safety
    /// As `decode` and `StepTiles::launch`.
    unsafe fn step(&self, s: Stream, a: &AttnArgs, of: Option<crate::kern::step_attn::Slots>, exact: bool) -> Result<()> {
        if let Some(k) = self.steps.as_ref().filter(|_| !exact) {
            if k.launch(s, a, of, None)? {
                return Ok(());
            }
        }
        self.decode(s, a)
    }

    /// Whether a step's rows of an attention that the GPU library's decode has a kernel for take the tiles (`StepTiles::before_the_library`): never those that are to be `exact`, which keep that kernel's bits. That decode
    /// reads a sequence's rows together too (`fold::Joined`), so the tiles have the shapes it leaves (`AttnOp::lib_decode`), and of its own those they were asked for. of: the rows' sequences, as `step` has them.
    fn steps_first(&self, a: &AttnArgs, of: Option<crate::kern::step_attn::Slots>, exact: bool) -> bool {
        !exact && self.steps.as_ref().is_some_and(|k| k.before_the_library(a, of))
    }

    /// The tiles of a step's rows (`steps`) for those rows of the attention `a` over an indexer's picks that read every key. None where the GPU or the shape does not take them.
    pub(super) fn picked_steps(&self, a: &AttnArgs) -> Option<&crate::kern::step_attn::StepTiles> {
        self.steps.as_ref().filter(|k| k.picked && k.takes(a, None))
    }

    /// Whether a prompt chunk of heads of `d` takes the kind's own prompt kernel (attn_pf_t), else the GPU library's.
    pub(crate) fn own_prompt(d: usize) -> bool {
        d <= 128
    }

    /// Whether no kernel of a prompt's rows but the warp kernels and the tiles made for it (`PromptTiles::takes_wider`) takes the attention `a`: sinks on heads that the GPU library's prompt attention reads, heads
    /// of 192, values narrower than the head, a mask of the rows' keys, a bias by distance.
    fn warps_alone(a: &AttnArgs) -> bool {
        (a.sink != 0 && !KernAttn::own_prompt(a.d as usize)) || a.d == 192 || (a.dv != 0 && a.dv != a.d) || a.pick != 0 || a.rel != 0
    }

    /// The tiles copied ahead that a prompt's rows of the attention `a` take (`prompt`, which says what `sums` is); None: they keep the kernels before. Rows over 12-bit pages ask before the pages are unpacked.
    pub(super) fn prompt_tiles(&self, a: &AttnArgs, sums: PromptSums) -> Option<&crate::kern::prompt_attn::PromptTiles> {
        self.tiles.as_ref().filter(|t| {
            let asked = match sums {
                PromptSums::Any => true,
                PromptSums::ByPosition => t.by_position,
                PromptSums::Exact | PromptSums::Given => false,
            };
            self.fa && asked && t.takes(super::rows::exact()) && a.sbf16 == 0 && (t.takes_wider(a) || !KernAttn::warps_alone(a))
        })
    }

    /// A prompt chunk's attention of `a.n` rows into `a.out` over a bf16 cache, then the gate: the kind's own kernel for heads of 64 and 128 (a block of PF_ROWS
    /// rows of a key-value head's query heads), the GPU library's for heads of 256 and 512 (`lib`'s glyd_gpu_kv_prefill_bf16, the one its 12-bit pages' prompt
    /// attention is: `start` the rows' first position, as it takes them), the warp kernels where the tensor-core ones are off.
    ///
    /// `sums`: whether each row's sums are to be those of its position alone, wherever its prompt was cut (`PromptSums`). The tiles that are copied ahead and the kind's
    /// own kernel have their tiles of keys at multiples of their size whatever the piece, so they do that always. The library's begins them at the first row it is given, so it is given
    /// one at a multiple of PROMPT_KEYS: the piece's rows up to the next such position in room of their own (`first`), behind rows no one reads, then the others where
    /// they are. For an attention that reads every key: a window's first key lies where its row is.
    ///
    /// Where the GPU's class takes the tiles that are copied ahead (`tiles`: src/kern/prompt_attn.rs), they are the attention of every width, but for scores that are rounded to bf16,
    /// for rows under an indexer's budget on another class than a whole Hopper GPU (`PromptTiles::by_position`) and where replies are exact, however they are held so (`PromptSums::Exact`; on Hopper
    /// `PromptTiles::takes` too): those keep the kernels above, and an exact reply the bits it had.
    ///
    /// # Safety
    /// As `prep`; the rows are at positions `start` .. `start + a.n` (`a.kpos` holds them).
    pub(crate) unsafe fn prompt(&self, lib: &crate::ffi::Lib, s: Stream, a: &AttnArgs, start: usize, sums: PromptSums) -> Result<()> {
        let (n, d, g, nk) = (a.n as usize, a.d as usize, (a.nq / a.nk) as usize, a.nk as i64);
        // (heads of 192, values narrower than the head, a block-max indexer's masks and relative logits: the tiles where the GPU has them for it, else the warp kernels alone, `AttnOp::warp_only`; an
        // attention with sinks too where the heads are the GPU library's, which adds none: the kind's own prompt kernel adds the sink to each row's sum as
        // the warp kernels do, kernels/attn.cu `at_sink`)
        if let Some(tiles) = self.prompt_tiles(a, sums) {
            tiles.launch(s, a)?;
        } else if !self.fa || KernAttn::warps_alone(a) {
            return self.rows(s, a);
        } else if KernAttn::own_prompt(d) {
            let grid = [(n * g).div_ceil(PF_ROWS) as u32, nk as u32, 1];
            let pf = if d == 64 { self.pf64.sig() } else { self.pf128.sig() };
            launch!(pf, grid, [(32 * PF_ROWS / 16) as u32, 1, 1], smem pf_smem(d), s; *a)?;
        } else {
            let w = (a.nq * a.d) as i64;
            let rows = |(q, out, os): (u64, u64, i64), n: usize, start: usize| {
                lib.kv_prefill_bf16(
                    q,
                    w,
                    (a.kc, a.vc, a.tab, a.cap as i64),
                    (n as i64, start as i64, a.window as i64),
                    (nk, (a.nq / a.nk) as i64, d as i64),
                    (a.scale as f64, a.sbf16 != 0, a.softcap as f64),
                    out,
                    os,
                    s,
                )
            };
            let (lead, row, os) = (if matches!(sums, PromptSums::Any | PromptSums::Given) { 0 } else { start % PROMPT_KEYS }, 2 * w as usize, a.os as i64);
            let first = if lead == 0 { 0 } else { n.min(PROMPT_KEYS - lead) };
            if first > 0 {
                let Some((room, most)) = self.first.as_ref().filter(|f| row <= f.1 && os == w) else {
                    return err(format!("no room for a prompt's first rows of {row} bytes of queries"));
                };
                let (q, out) = (room.ptr, room.ptr + (PROMPT_KEYS * most) as u64);
                copy_d2d_async(q + (lead * row) as u64, a.qo, first * row, s)?;
                rows((q, out, w), lead + first, start - lead)?;
                copy_d2d_async(a.out, out + (lead * row) as u64, first * row, s)?;
            }
            if n > first {
                let at = (first * row) as u64;
                rows((a.qo + at, a.out + at, os), n - first, start + first)?;
            }
        }
        self.gate(s, a)
    }

    /// The masks of `n` rows of one sequence whose attention's window keeps the prompt (`AttnOp::prompt_kept`): row t, at position `kpos[t]`, a bit a
    /// position for each of its `nk` key-value heads, `words` words a head at `mask`, set for the positions up to its own that are before `prompt` (the
    /// sequence's prompt length) or among its last `window`.
    ///
    /// # Safety
    /// `kpos` holds n positions and `mask` n nk words words.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn prompt_mask(&self, s: Stream, kpos: u64, mask: u64, n: usize, nk: usize, words: usize, prompt: i32, window: i32) -> Result<()> {
        let grid = [(n * words).div_ceil(PROMPT_MASK_THREADS) as u32, 1, 1];
        launch!(self.prompt_mask, grid, [PROMPT_MASK_THREADS as u32, 1, 1], s; kpos, mask, n as i32, nk as i32, words as i32, prompt, window)
    }

    /// The warp kernels' attention of `a.n` rows (R rows a block), then the gate.
    ///
    /// # Safety
    /// As `prep`.
    pub(crate) unsafe fn rows(&self, s: Stream, a: &AttnArgs) -> Result<()> {
        let (n, d, nk) = (a.n as usize, a.d as usize, a.nk as u32);
        let g = (a.nq / a.nk) as usize;
        let r = (16 / g).max(1);
        let (grid, block, smem) = ([n.div_ceil(r) as u32, nk, 1], [(32 * r * g) as u32, 1, 1], rows_smem(d, r * g, self.block64));
        let rows = match d {
            64 => self.rows64.sig(),
            128 => self.rows128.sig(),
            192 => self.rows192.sig(),
            256 => self.rows256.sig(),
            512 => self.rows512.sig(),
            _ => return err(format!("attention heads of {d}")),
        };
        launch!(rows, grid, block, smem smem, s; *a, r as i32)?;
        self.gate(s, a)
    }

    /// The gate of `a.n` rows of `a.out` in place, where `a` has one.
    ///
    /// # Safety
    /// As `prep`.
    pub(crate) unsafe fn gate(&self, s: Stream, a: &AttnArgs) -> Result<()> {
        if a.gate == 0 {
            return Ok(());
        }
        launch!(self.gate, [a.n as u32, a.nq as u32, 1], [a.d as u32, 1, 1], s; *a)
    }
}

/// What a check reads of the passes whose leading rows a sequence's rows read together (`Dyn::read_beside`): whether the rows' slots are taken from the pass's own list whatever their tables were made from
/// (its planted fault), and of each such attention its rows, whether their list is another than the pass's own, and how far the furthest head of a row is from the parts kernel's, a share of its size.
#[cfg(feature = "dev")]
#[derive(Default)]
pub(crate) struct Beside {
    pub first_slots: bool,
    pub read: Vec<(usize, bool, f64)>,
}

impl Dyn {
    /// A pass's rows' lengths and first tokens for each kind of the library's decode calls, once for every layer (`n` rows at `pos`): one launch a kind for all the
    /// rows, whatever sequences they are (a row's entries depend on its position alone, and a part's rows are at its row0 in them as in `pos`).
    pub(super) unsafe fn lib_decode_prepare(&self, n: usize, pos: (u64, u64)) -> Result<()> {
        let Some(ld) = &self.ldec else { return Ok(()) };
        for (i, &(window, sp, g, h)) in ld.kinds.iter().enumerate() {
            self.kern.kv12_rows(self.dev.stream, pos.1, n, (0, 0), window, sp, 0, ld.lens[i].ptr, ld.first[i].ptr)?;
            self.joined_prepare((sp, g, h), (ld.lens[i].ptr, ld.first[i].ptr), ld.grid[i], ld.led[i].ptr)?;
        }
        Ok(())
    }

    /// Which of a pass's leading rows (`Dyn::lead`) the decode attention reads together (`fold::Joined`), for a kind of calls of `sp` sequences a row and `g` query heads to each of `h` kv heads, whose lengths and
    /// first tokens are made (their calls' grids of `splits` splits): a sequence's own token and the guesses after it, whose keys and values are then read once, and the sequences one row's query
    /// heads are in. To `led`.
    pub(super) unsafe fn joined_prepare(&self, (sp, g, h): (usize, usize, usize), seqs: (u64, u64), splits: i64, led: u64) -> Result<()> {
        let lead = if self.parts.is_empty() { 0 } else { self.lead.get() };
        match self.paged.as_ref().and_then(|pg| pg.rows.as_ref()) {
            Some(rt) if lead > 0 && joins_rows() => {
                crate::fold::kv_joined(rt.slot_at(), (lead, sp, h), seqs, splits, crate::fold::joined_most(g, self.joined_tiles(sp, g)), led, self.dev.stream)
            }
            _ => Ok(()),
        }
    }

    /// The tiles of the blocks that read a pass's leading rows together (`fold::joined_tiles`), for calls of `sp` sequences a row and `g` query heads a kv head: of the pass's rows, not a call's, so
    /// that every call takes the sequences `led` was made for.
    pub(super) fn joined_tiles(&self, sp: usize, g: usize) -> usize {
        crate::fold::joined_tiles(g, self.lead.get() * sp)
    }

    /// A decode call of the library over the bf16 cache `x` names (its table, or its ring of `x.cap` places): the n rows of the part an operation runs on now, each
    /// row's query heads in `a.dparts()` calls' sequences.
    unsafe fn lib_decode(&self, a: &AttnOp, n: usize, x: &AttnArgs) -> Result<()> {
        self.lib_decode_at(a, n, x, (x.tab, 0), self.row0(), false)
    }

    /// `lib_decode` of the n rows from row `row0` of the pass, the call's sequence b (row b / sp's query heads' part b % sp) through table `tab.0` + b `tab.1` (0: every
    /// sequence the one table). `lead`: the pass's leading rows, those of one sequence read together (`joined_prepare`), which gives each the bits it has alone.
    unsafe fn lib_decode_at(&self, a: &AttnOp, n: usize, x: &AttnArgs, tab: (u64, usize), row0: usize, lead: bool) -> Result<()> {
        let ld = self.ldec.as_ref().expect("a library decode");
        let (sp, g) = (a.dparts(), a.nq / a.nk / a.dparts());
        let k = ld.kinds.iter().position(|&k| k == (a.window, sp, g, a.nk)).expect("a kind of the description's");
        let at = 4 * (row0 * sp) as u64;
        self.dcalls.set(self.dcalls.get() + 1);
        let stride = (a.nq * a.d / sp) as i64;
        let cache = (x.kc, x.vc, tab.0, tab.1 as i64, x.cap as i64);
        let seqs = (ld.lens[k].ptr + at, ld.first[k].ptr + at, (n * sp) as i64, ld.splits_of(a.window));
        let (heads, scores, ws) = ((a.nk as i64, g as i64, a.d as i64), (a.scale as f64, a.sbf16), (ld.ws.ptr, ld.ws.bytes));
        if lead && joins_rows() {
            let joined = crate::fold::Joined { led: ld.led[k].ptr + at, tiles: self.joined_tiles(sp, g) };
            if crate::fold::kv_decode_bf16((x.qo, stride), cache, seqs, heads, scores, (x.out, stride), ws, joined, self.dev.stream)? {
                return Ok(());
            }
        }
        self.lib.kv_decode_bf16(x.qo, stride, cache, seqs, heads, scores, x.out, stride, ws, self.dev.stream)
    }

    /// `Op::Attn` of part `p` on n rows at positions `pos`: the preparation (unless the pass made it for every row already: `prepped`), then
    /// the attention.
    pub(super) unsafe fn attn(&self, p: &Part, a: &AttnOp, n: usize, pos: (u64, u64)) -> Result<()> {
        if a.keys_alone {
            return self.attn_prep_of(p, a, n, pos, (false, true));
        }
        // (a layer whose rows read none after them, in a pass that reads both ways: each row's last key is its own)
        let pos = if a.in_order { (pos.0, pos.0) } else { pos };
        if !self.prepped.get() {
            self.attn_prep(p, a, n, pos)?;
        }
        self.attn_read(p, a, n, pos)
    }

    /// Exact replies: whether the rows an operation is on now are rows that decode (`Dyn::dec`): the sequence's part of the pass among its leading ones, or a pass of
    /// one sequence that is a step.
    pub(super) fn decodes_here(&self) -> bool {
        match self.at.get() {
            Some(k) => k < self.dec.get(),
            None => self.dec.get() > 0,
        }
    }

    /// `Op::Attn` of part `p` on the pass's first `rows.0` rows (of `rows.1`), each a decode row of its own sequence (`Dyn::lead`): their preparation in one
    /// launch (unless the pass made it for every row already: `prepped`), their attention in one launch of the parts kernel or one call of the library's decode, each row through its
    /// own block table (`rows::RowTabs`, made at the pass's start). Each row's kernels and sums are its own pass's: the same bits (the decode's plan is a sequence's own, and
    /// the 12-bit pages' decode is the bf16 cache's).
    pub(super) unsafe fn attn_lead(&self, p: &Part, a: &AttnOp, rows: (usize, usize), pos: (u64, u64)) -> Result<()> {
        let (s, k) = (self.dev.stream, rows.0);
        // (as `attn`: a layer whose rows read none after them)
        let pos = if a.in_order { (pos.0, pos.0) } else { pos };
        let (tab, t, dup) = self.row_tab(a.ring);
        let (kc, vc) = self.cache(a.ring);
        if !self.prepped.get() {
            self.attn_prep_lead(p, a, k, pos.0, (true, a.writes))?;
        }
        let mut x = a.args(k, p.d.eps);
        (x.qo, x.out, x.kpos) = (p.slot(Slot::Qo), p.slot(Slot::Att), pos.1);
        // (a two-sided window: centred on each row's own position, as `attn_read`'s)
        if a.two_sided {
            x.qpos = pos.0;
        }
        if let Some(g) = a.gate {
            x.gate = p.slot(a.src) + (g.off * 2) as u64;
        }
        x.gbias = Self::gate_bias_of(p, a)?;
        x.sink = self.sink_of(p, a, p.slot(a.src))?;
        // (the pass's first rows' relative logits, each its row of the projection)
        (x.rel, x.rtab) = self.rel_of(p, a, p.slot(a.src))?;
        if let Some(block) = a.kept {
            // (the pass's first rows, whose masks the pick before it left at their places)
            let (pick, words) = self.kept_at(a, block, 0, k)?;
            (x.pick, x.pwords) = (pick, words as i32);
        }
        if let Some(w) = a.prompt_kept {
            // (the pass's first rows, a row a sequence: each row's mask of its own sequence's prompt)
            let slots: Vec<(usize, usize)> = self.row_tags(k).into_iter().map(|(slot, _)| (slot, 1)).collect();
            let (pick, words) = self.prompt_masks(a, w, 0, pos.1, &slots)?;
            (x.pick, x.pwords) = (pick, words as i32);
        }
        if let Some((block, _)) = a.dash {
            // (the pass's first rows, whose masks and biases the pick before it left at their places)
            let ((pick, words), (bias, nb)) = self.dash_at(a, block, 0, k)?;
            (x.pick, x.pwords, x.pbias, x.bnb) = (pick, words as i32, bias, nb as i32);
        }
        if let Some(rp) = self.pages12(p, a.ring) {
            self.kept_alone(a)?;
            self.kv12_decode_at(a.ring, k, a.nq, x.qo, x.out, (tab, dup / rp.parts * t), 0, true)?;
            self.ka.gate(s, &x)?;
            return self.mark(if a.window > 0 { "attention (sliding, 12-bit pages)" } else { "attention (global, 12-bit pages)" });
        }
        (x.kc, x.vc, x.cap) = (kc, vc, self.ring_cap[a.ring] as i32);
        // (rows whose tables are not this pass's first ones have no list of slots: the kernels before the tiles, through the tables)
        let of = self.row_slots(a.ring, k);
        let exact = super::rows::exact() || self.exact_rows() || of.is_none();
        if self.ldec.is_some() && std::ptr::eq(p, &self.big) && a.lib_decode() && !self.ka.steps_first(&x, of, exact) {
            self.lib_decode_at(a, k, &x, (tab, dup / a.dparts() * t), 0, true)?;
            self.ka.gate(s, &x)?;
        } else {
            // (a sequence's rows together in tiles, through its slot's table; or the parts kernel, a block a row, each row's keys through its own table. Either one's merge gates)
            (x.tab, x.tstride, x.part) = (tab, (dup * t) as i64, self.part.ptr);
            self.dcalls.set(self.dcalls.get() + 1);
            self.attn_named(a, k, || self.ka.step(s, &x, of, exact))?;
            #[cfg(feature = "dev")]
            if !exact {
                self.read_beside(&x, of)?;
            }
        }
        self.mark(if a.window > 0 { "attention (sliding)" } else { "attention (global)" })
    }

    /// The leading rows `x`, which a sequence's rows read together (`KernAttn::step`), read again by the parts kernel, each through its own table, where a check asks for it (`Beside`): how far the furthest
    /// head of a row is from it.
    ///
    /// # Safety
    /// As `KernAttn::decode`.
    #[cfg(feature = "dev")]
    unsafe fn read_beside(&self, x: &AttnArgs, of: Option<crate::kern::step_attn::Slots>) -> Result<()> {
        if self.beside.borrow().is_none() || !self.ka.steps.as_ref().is_some_and(|k| k.takes(x, of)) {
            return Ok(());
        }
        let (rows, heads, d, os) = (x.n as usize, x.nq as usize, if x.dv == 0 { x.d } else { x.dv } as usize, x.os as usize);
        let room = Buf::zeroed(2 * rows * os)?;
        self.ka.decode(self.dev.stream, &AttnArgs { out: room.ptr, ..*x })?;
        self.dev.sync()?;
        let (mut got, mut want) = (vec![0u16; (rows - 1) * os + heads * d], vec![0u16; (rows - 1) * os + heads * d]);
        crate::dev::read_dev(x.out, &mut got)?;
        crate::dev::read_dev(room.ptr, &mut want)?;
        let of = |v: u16| f32::from_bits((v as u32) << 16) as f64;
        let off = |at: usize| -> f64 {
            let (e, w) = got[at..at + d].iter().zip(&want[at..at + d]).fold((0f64, 0f64), |(e, w), (&g, &x)| (e + (of(g) - of(x)).powi(2), w + of(x).powi(2)));
            match e == 0.0 {
                true => 0.0,
                false if (e / w).is_finite() => (e / w).sqrt(),
                false => f64::INFINITY,
            }
        };
        let furthest = (0..rows * heads).map(|i| off(i / heads * os + i % heads * d)).fold(0f64, f64::max);
        let rt = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).expect("a pass's decode rows have their tables");
        let own = rt.made.get().0 != rt.slot_at();
        if let Some(b) = self.beside.borrow_mut().as_mut() {
            b.read.push((rows, own, furthest));
        }
        Ok(())
    }

    /// What a prompt's rows ask of their attention (`PromptSums`).
    pub(super) fn prompt_sums(&self) -> PromptSums {
        if self.exact_rows() {
            PromptSums::Exact
        } else {
            PromptSums::Any
        }
    }

    /// `run`, the launch of attention `a` for `n` rows; a development build says the kernels it launched where it says the products' (GLYD_ENGINE_NAME_PRODUCTS).
    pub(super) fn attn_named(&self, a: &AttnOp, n: usize, run: impl FnOnce() -> Result<()>) -> Result<()> {
        self.read_named(|| format!("attention of {} heads of {} over {}", a.nq, a.d, a.nk), n, run)
    }

    /// `attn_named` of any attention, by its name.
    #[cfg_attr(not(feature = "dev"), allow(unused_variables))]
    pub(super) fn read_named(&self, what: impl FnOnce() -> String, n: usize, run: impl FnOnce() -> Result<()>) -> Result<()> {
        #[cfg(feature = "dev")]
        if self.products.named() {
            return self.launches_named(&what(), super::products::Of::Attention, n, run);
        }
        run()
    }

    /// The preparation of the pass's first `k` rows in one launch, each through its own block table (`attn_lead`): their queries, their keys and values, or both.
    unsafe fn attn_prep_lead(&self, p: &Part, a: &AttnOp, k: usize, pos: u64, (queries, keys): (bool, bool)) -> Result<()> {
        let (tab, t, dup) = self.row_tab(a.ring);
        let mut x = a.args(k, p.d.eps);
        // (the kernel's heads are the query heads, then the key heads)
        x.nq = if queries { x.nq } else { 0 };
        (x.kc, x.vc) = self.cache(a.ring);
        (x.cap, x.tab, x.tstride) = (self.ring_cap[a.ring] as i32, tab, (dup * t) as i64);
        (x.src, x.qo, x.qpos) = (p.slot(a.src), p.slot(Slot::Qo), pos);
        if let Some((q, kw)) = a.weights() {
            (x.qw, x.kw) = (p.small[q].ptr, p.small[kw].ptr);
        }
        if let Some(r) = a.rope {
            (x.cs, x.sn) = (self.ropes[r.table].0.ptr, self.ropes[r.table].1.ptr);
            (x.rpos, x.rax) = self.rope3(p);
        }
        self.ka.prep(self.dev.stream, &x, x.nq as usize + if keys { a.nk } else { 0 })?;
        if queries {
            self.q_chan(p, a, x.qo, k)?;
        }
        self.mark("attention: preparation (norms, rotary, cache write)")
    }

    /// The last attention `a` of a draft head's brief pass (`follow::Brief`), of rows at the positions `pos`: every row's keys and values, those of the leading rows in one launch, then each other
    /// sequence's; then the rows asked for a guess are moved to the pass's first and attend, each a row of its own sequence. The rows stand where a whole pass has them until their keys are made: a
    /// product of many rows sums a row by its place among them.
    pub(super) unsafe fn attn_brief(&self, p: &Part, a: &AttnOp, brief: &super::follow::Brief, pos: u64) -> Result<()> {
        self.attn_keys(p, a, brief.tabled, pos)?;
        let n = self.guess_rows.len();
        if n == 0 {
            return Ok(());
        }
        // (every slot an operation before this one left may be read by one after it; the first operation's input is not)
        let left = |k: &usize| ![Slot::Hid as usize, Slot::In as usize].contains(k);
        for k in super::follow::every_rows_slots(&p.d, brief.at).iter().enumerate().filter(|x| *x.1).map(|x| x.0).filter(left) {
            let (at, w) = (p.slots[k].ptr, p.d.widths[k] * 2);
            if let Some(pairs) = brief.pairs {
                self.gather_rows(at, at, pairs, n, w)?;
                continue;
            }
            // (in order, each to a place no later one is read from)
            for (to, &from) in self.guess_rows.iter().enumerate().filter(|(to, from)| to != *from) {
                super::copy_d2d_async(at + (to * w) as u64, at + (from * w) as u64, w, self.dev.stream)?;
            }
        }
        self.row_tables_of(brief.asked.0, brief.asked.1, n, 0)?;
        self.attn_prep_lead(p, a, n, brief.asked.1, (true, false))?;
        self.prepped.set(true);
        let r = self.attn_lead(p, a, (n, n), (brief.asked.1, brief.asked.1));
        self.prepped.set(false);
        r
    }

    /// The keys and values of a pass's every row, at the positions `pos`: those of the leading `rows`, which are the first `parts` parts, in one launch, each row's through its own table; then each
    /// other part's.
    pub(super) unsafe fn attn_keys(&self, p: &Part, a: &AttnOp, (rows, parts): (usize, usize), pos: u64) -> Result<()> {
        if rows > 0 {
            self.attn_prep_lead(p, a, rows, pos, (false, true))?;
        }
        if self.keys_together(p, a, parts, pos)? {
            return Ok(());
        }
        for (k, part) in self.parts.iter().enumerate().skip(parts) {
            self.at.set(Some(k));
            let at = pos + 4 * part.row0 as u64;
            let r = self.attn_prep_of(p, a, part.rows, (at, at), (false, true));
            self.at.set(None);
            r?;
        }
        Ok(())
    }

    /// The preparation: the queries into Qo, the keys and values into the ring (or a 12-bit ring's staging rows, then its pages).
    pub(super) unsafe fn attn_prep(&self, p: &Part, a: &AttnOp, n: usize, pos: (u64, u64)) -> Result<()> {
        self.attn_prep_of(p, a, n, pos, (true, a.writes))
    }

    /// `attn_prep` of the queries, of the keys and values, or of both.
    pub(super) unsafe fn attn_prep_of(&self, p: &Part, a: &AttnOp, n: usize, pos: (u64, u64), (queries, keys): (bool, bool)) -> Result<()> {
        let mut x = a.args(n, p.d.eps);
        // (the kernel's heads are the query heads, then the key heads)
        x.nq = if queries { x.nq } else { 0 };
        // (a ring of 12-bit pages: the rows' keys and values to its staging rows, each row at its own place, and from there into the pages)
        let twelve = keys && self.pages12(p, a.ring).is_some();
        (x.kc, x.vc, x.cap) = match &self.lossless {
            Some(lx) if twelve => (lx.rows_k.ptr, lx.rows_v.ptr, -1),
            _ => {
                let (kc, vc) = self.cache(a.ring);
                (kc, vc, self.ring_cap[a.ring] as i32)
            }
        };
        x.tab = self.table(a.ring);
        x.src = p.slot(a.src) + self.rows_before(a.stride);
        x.qo = p.slot(Slot::Qo) + self.rows_before(a.nq * a.d);
        x.qpos = pos.0;
        if let Some((q, k)) = a.weights() {
            (x.qw, x.kw) = (p.small[q].ptr, p.small[k].ptr);
        }
        if let Some(r) = a.rope {
            (x.cs, x.sn) = (self.ropes[r.table].0.ptr, self.ropes[r.table].1.ptr);
            (x.rpos, x.rax) = self.rope3(p);
        }
        self.ka.prep(self.dev.stream, &x, x.nq as usize + if keys { a.nk } else { 0 })?;
        if queries {
            self.q_chan(p, a, x.qo, n)?;
        }
        if twelve {
            self.kv12_write(a.ring, n)?;
        }
        self.mark("attention: preparation (norms, rotary, cache write)")
    }

    /// The prepared queries of `n` rows at `qo` (rows nq d wide) scaled a channel in place where the attention has the scale (`AttnOp::q_chan`): x =
    /// bf16(f x), f the small tensor's channel scales (`Op::Blend`'s kernel, its second factors zeros).
    pub(super) unsafe fn q_chan(&self, p: &Part, a: &AttnOp, qo: u64, n: usize) -> Result<()> {
        let Some(i) = a.q_chan else { return Ok(()) };
        let f = p.small.get(i).map(|b| b.ptr).ok_or_else(|| crate::ffi::Error(format!("the queries' scale at small tensor {i}")))?;
        let w = a.nq * a.d;
        self.kres.gate(self.dev.stream, qo, qo, f, f + (w * 4) as u64, n as u32, w as i32)
    }

    /// The sinks of `a` for its kernels' arguments (0: none). The 12-bit pages' decode and prompt attention are the GPU library's, which has no sink: an
    /// attention with sinks over such a ring is refused, named.
    /// The gate's bias a head of `a` (`AttnOp::gate_bias`), where it has one: its small tensor, a value a query head; 0: none.
    pub(super) fn gate_bias_of(p: &Part, a: &AttnOp) -> Result<u64> {
        match a.gate_bias {
            None => Ok(0),
            Some(i) if a.gate.is_some_and(|g| !g.head) => {
                p.small.get(i).map(|b| b.ptr).ok_or_else(|| crate::ffi::Error(format!("a gate's bias at small tensor {i}")))
            }
            Some(_) => err("a gate's bias a head on an attention with no gate of a value a channel"),
        }
    }

    /// The relative logits of `a` for its kernels' arguments, where it has them (`AttnOp::rel`): the mix of the first row whose projection's row is at `row0`
    /// (its column `off`), and the bank's small tensor; (0, 0): none. A bank left unnamed is refused, as is a ring of 12-bit pages, whose attention adds no
    /// bias (`kv12::shapes` gives such a layer none, so this is not met).
    pub(super) fn rel_of(&self, p: &Part, a: &AttnOp, row0: u64) -> Result<(u64, u64)> {
        let Some(r) = a.rel else { return Ok((0, 0)) };
        if self.pages12(p, a.ring).is_some() {
            return err("an attention's relative logits over 12-bit pages: the pages' attention adds no bias (serve it with bf16 pages)");
        }
        let table = p.small.get(r.table).map(|b| b.ptr).ok_or_else(|| crate::ffi::Error(format!("relative logits' bank at small tensor {}", r.table)))?;
        Ok((row0 + (2 * r.off) as u64, table))
    }

    /// The sinks of `a` for its kernels' arguments (0: none): a learned logit a head's small tensor, or a row's own at its column of the projection's row whose
    /// first row is at `row0` (`AttnOp::sink_col`, the rows `stride` apart: `AttnArgs::sink_rs`).
    pub(super) fn sink_of(&self, p: &Part, a: &AttnOp, row0: u64) -> Result<u64> {
        if (a.sinks.is_some() || a.sink_col.is_some()) && self.pages12(p, a.ring).is_some() {
            return err("attention with sinks over 12-bit pages: the pages' attention has no sink (serve it with bf16 pages)");
        }
        match (a.sinks, a.sink_col) {
            (Some(_), Some(_)) => err("an attention with a learned sink a head beside a row's own"),
            (Some(i), None) => Ok(p.small[i].ptr),
            (None, Some(c)) => Ok(row0 + (2 * c) as u64),
            (None, None) => Ok(0),
        }
    }

    /// An attention over a block-max indexer's masks is the warp kernels' alone: over 12-bit pages, whose attention is the GPU library's and reads no mask,
    /// it is refused by name (`kv12::shapes` gives such a layer no pages, so this is not met). So is one whose window keeps the prompt.
    fn kept_alone(&self, a: &AttnOp) -> Result<()> {
        if a.dash.is_some() {
            return err("DASH sparse attention over 12-bit pages: the pages' attention reads no mask and adds no bias (serve it with bf16 pages)");
        }
        match (a.kept, a.prompt_kept) {
            (Some(_), _) => {
                err("an attention over a block-max indexer's picks over 12-bit pages: the pages' attention reads no mask (serve it with bf16 pages)")
            }
            (None, Some(_)) => {
                err("an attention whose window keeps the prompt over 12-bit pages: the pages' attention reads no mask (serve it with bf16 pages)")
            }
            (None, None) => Ok(()),
        }
    }

    /// The sequence (slot) an operation on one sequence's rows runs on now: the pass's part's in a pass over several, else the selected one.
    fn row_slot(&self) -> usize {
        self.at.get().map_or(self.seq, |k| self.parts[k].slot)
    }

    /// The masks of an attention whose window keeps the prompt (`a`, its window `window`) for the pass's rows from row `row0`, whose positions are at
    /// `kpos`: `runs` gives the rows in order as (sequence, rows of it), and each run's masks are written from its rows' positions and its sequence's
    /// prompt length as the host holds it now (`Dyn::prompt_of`: what `prompt_is` was last told; every position where it was told none). Their address
    /// and a head's words, for the kernels' arguments (`AttnArgs::pick`, `pwords`). Queued on the pass's stream before the attention that reads them;
    /// the room is the block-max indexers' (`picked::KeptRun`), which no other operation of such a model writes.
    pub(super) unsafe fn prompt_masks(&self, a: &AttnOp, window: usize, row0: usize, kpos: u64, runs: &[(usize, usize)]) -> Result<(u64, usize)> {
        if self.capturing.get() || self.graph.is_some() {
            return err("an attention whose window keeps the prompt in a captured graph: its masks are made of what the host knows when a pass is launched");
        }
        let n: usize = runs.iter().map(|r| r.1).sum();
        let (mask, words) = self.kept_at(a, 1, row0, n)?;
        let mut at = 0usize;
        for &(slot, rows) in runs {
            let prompt = self.prompt_of(slot).min(i32::MAX as usize) as i32;
            self.ka.prompt_mask(self.dev.stream, kpos + (4 * at) as u64, mask + (at * a.nk * words * 4) as u64, rows, a.nk, words, prompt, window as i32)?;
            at += rows;
        }
        self.mark("attention: the masks of the prompt and the window")?;
        Ok((mask, words))
    }

    /// The attention of the prepared queries over the ring into Att: a decode row's (n up to the step's rows, or a verify pass's) in parts, a prompt chunk's whole.
    pub(super) unsafe fn attn_read(&self, p: &Part, a: &AttnOp, n: usize, pos: (u64, u64)) -> Result<()> {
        let s = self.dev.stream;
        let mut x = a.args(n, p.d.eps);
        x.qo = p.slot(Slot::Qo) + self.rows_before(a.nq * a.d);
        x.out = p.slot(Slot::Att) + self.rows_before(a.nq * a.dv);
        x.kpos = pos.1;
        // (a two-sided window: centred on each row's own position)
        if a.two_sided {
            x.qpos = pos.0;
        }
        if let Some(g) = a.gate {
            x.gate = p.slot(a.src) + self.rows_before(a.stride) + (g.off * 2) as u64;
        }
        x.gbias = Self::gate_bias_of(p, a)?;
        x.sink = self.sink_of(p, a, p.slot(a.src) + self.rows_before(a.stride))?;
        // (the sequence's rows' relative logits, each its row of the projection)
        (x.rel, x.rtab) = self.rel_of(p, a, p.slot(a.src) + self.rows_before(a.stride))?;
        if let Some(block) = a.kept {
            // (the sequence's rows in the pass, where the pick before it left their masks)
            let (pick, words) = self.kept_at(a, block, self.rows_before(1) as usize / 2, n)?;
            (x.pick, x.pwords) = (pick, words as i32);
        }
        if let Some(w) = a.prompt_kept {
            // (the sequence's rows in the pass: its prompt's length for all of them)
            let (pick, words) = self.prompt_masks(a, w, self.rows_before(1) as usize / 2, pos.1, &[(self.row_slot(), n)])?;
            (x.pick, x.pwords) = (pick, words as i32);
        }
        if let Some((block, _)) = a.dash {
            // (the sequence's rows in the pass, where the pick before it left their masks and biases)
            let ((pick, words), (bias, nb)) = self.dash_at(a, block, self.rows_before(1) as usize / 2, n)?;
            (x.pick, x.pwords, x.pbias, x.bnb) = (pick, words as i32, bias, nb as i32);
        }
        // (exact replies: the kernel by what the rows are, a prompt's the prompt kernel's whatever the chunk's length and a row that decodes the decode kernel's, so
        // that a prompt's last token run again from the cache, or a chunk cut elsewhere, is the same sums. A cut anywhere, and every width of a head, for an attention that reads
        // every key: the only kind whose prompts are cut by what runs beside them (`batched_refusal`). Heads of 256 and 512 have it from `KernAttn::prompt`'s `alone`)
        let short = if self.exact_rows() && std::ptr::eq(p, &self.big) { self.decodes_here() } else { n <= self.split_rows };
        // (a pass whose rows read every key of their input, those after them too (`Dyn::both`: an embedding model whose attention is not causal, each row's
        // last key the input's last): the warp kernels below, which bound a row's keys by that alone; the library's prompt and decode attention bound them by
        // the rows' positions)
        let both = self.both.get();
        let (short, decode) = (short && !both, (short || self.verifying.get()) && !both);
        // (a ring of 12-bit pages: decode rows read the pages, then the gate; a prompt chunk's are unpacked to a bf16 ring the kernels below read, with no table)
        let twelve = self.pages12(p, a.ring).is_some();
        if twelve {
            self.kept_alone(a)?;
        }
        if twelve && short {
            self.kv12_decode(a.ring, n, a.nq, x.qo, x.out)?;
            self.ka.gate(s, &x)?;
            return self.mark(if a.window > 0 { "attention (sliding, 12-bit pages)" } else { "attention (global, 12-bit pages)" });
        }
        // (on whole Hopper GPUs alone: another class whose bf16 caches take the tiles keeps the library's prompt attention over the pages. A development build's GLYD_ENGINE_PAGES_IN_TILES=0: that for every class)
        let whole = crate::kern::step_attn::class_takes(self.dev.cc, self.dev.sms) && crate::tune!("GLYD_ENGINE_PAGES_IN_TILES").is_none_or(|v| v != "0");
        let tiles = twelve && whole && self.ka.prompt_tiles(&x, self.prompt_sums()).is_some();
        // (exact replies held batched: the library's kernel over the pages begins its tiles of keys at the chunk's first row, so its sums go by where a prompt is cut;
        // the pages unpacked below are read by the bf16 cache's kernels, whose rows' sums are those of their positions: `PromptSums::Exact`)
        let by_cut = self.prompt_sums() != PromptSums::Exact;
        if twelve && !decode && !both && self.ka.fa && !KernAttn::own_prompt(a.d) && !tiles && by_cut {
            // (a prompt chunk of heads of 256 or 512 over 12-bit pages: the library's prompt attention reads them where they are, and the chunk's own keys and values
            // from the staging rows the preparation wrote; the same kernel and sums as over a bf16 cache, so the same bits. Where a bf16 cache's rows take the tiles (`KernAttn::prompt_tiles`) on a whole Hopper GPU, these do
            // too, below, from the pages unpacked: the unpacking is a small part of the attention's own time)
            self.kv12_prefill(a, n, x.qo, x.out)?;
            self.ka.gate(s, &x)?;
            return self.mark(if a.window > 0 { "attention (sliding, 12-bit pages)" } else { "attention (global, 12-bit pages)" });
        }
        (x.kc, x.vc, x.cap, x.tab) = if twelve {
            // (a verify pass's rows, the warp kernels, or the kind's own prompt kernel: the pages unpacked to a bf16 ring, whose values are the bf16 cache's, so the
            // same bits)
            let (kc, vc, cap) = self.kv12_stage(a.ring, self.start.get(), n)?;
            self.mark("attention: 12-bit pages unpacked to bf16")?;
            (kc, vc, cap as i32, 0)
        } else {
            let (kc, vc) = self.cache(a.ring);
            (kc, vc, self.ring_cap[a.ring] as i32, self.table(a.ring))
        };
        if decode {
            // (a verify pass's rows by the decode step's kernel, each row at its own position: a step's sums)
            let exact = super::rows::exact() || self.exact_rows();
            if self.ldec.is_some() && std::ptr::eq(p, &self.big) && a.lib_decode() && !self.ka.steps_first(&x, None, exact) {
                // (the library's decode, the 12-bit pages' too: the same bits over either cache)
                self.lib_decode(a, n, &x)?;
                self.ka.gate(s, &x)?;
                return self.mark(if a.window > 0 { "attention (sliding)" } else { "attention (global)" });
            }
            x.part = match &self.vpart {
                Some(v) if self.verifying.get() && n > 1 => v.ptr,
                _ => self.part.ptr,
            };
            self.dcalls.set(self.dcalls.get() + 1);
            self.attn_named(a, n, || self.ka.step(s, &x, None, exact))?;
        } else if both {
            self.ka.rows(s, &x)?;
        } else {
            self.attn_named(a, n, || self.ka.prompt(&self.lib, s, &x, self.start.get(), self.prompt_sums()))?;
        }
        self.mark(if a.window > 0 { "attention (sliding)" } else { "attention (global)" })
    }
}

/// attncheck's prompt rows whose sums are to be those of their positions alone (`PromptSums`): in one call, and cut into several.
#[cfg(feature = "dev")]
const ALONE: &str = "a prompt's rows, each by its position alone";
#[cfg(feature = "dev")]
const SPLIT: &str = "the same rows in several calls (the one call's bits)";
/// Where attncheck cuts them, in rows after the first: at a multiple of the 16 positions a kept prompt ends at and at none, at a multiple of the 32 keys a tile holds and at none,
/// and past a chunk's length.
#[cfg(feature = "dev")]
const CUTS: [usize; 5] = [17, 32, 48, 1_040, 1_061];

/// `glyd-engine attncheck`: the attention kind's kernels against an fp64 attention on the CPU, on random queries, keys, values and gates, with each family's head width
/// and arithmetic (Gemma 4's sliding and global heads with their scores in bf16, heads of 128 with 16 query heads a kv head, Muse Spark's window and normed gate, a soft-capped head,
/// Granite Swash's heads of 64 with a sink a query head, whole and in a window):
/// a prompt's rows on the tensor cores and a warp a head, and each row as a decode step (its keys in SPLITS parts). The bound is on the largest difference, relative
/// to the largest value (the kernels round their probabilities to bf16 for the values, the CPU does not). Exit status 1 where one is past it.
#[cfg(feature = "dev")]
pub fn check() -> Result<bool> {
    let dev = Dev::new(0)?;
    let (mut k, lib) = (KernAttn::load(&dev)?, crate::ffi::Lib::find()?);
    println!("{} (sm_{}{}): the attention kind's kernels against the CPU", dev.name, dev.cc.0, dev.cc.1);
    let mut seed = 0x2026_1123_0e00_0001u64;
    let mut rnd = |m: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..m)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                crate::muse::bf(lo + (hi - lo) * ((seed >> 40) as f32 / (1u64 << 24) as f32))
            })
            .collect()
    };
    let up = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(v.len() * 2)?;
        b.write(0, &v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
        Ok(b)
    };
    let bf = |x: f64| crate::muse::bf(x as f32) as f64;
    // (what, head, query heads, kv heads, window, the scores in bf16, scale, soft-cap, gate (normed), round, first position, rows, a sink a query head)
    type Case = (&'static str, usize, usize, usize, usize, bool, f32, f32, Option<bool>, bool, usize, usize, bool);
    let cases: [Case; 12] = [
        ("Gemma 4's sliding layers (head 256, window 64, scores in bf16)", 256, 16, 8, 64, true, 1.0, 0.0, None, true, 100, 70, false),
        ("Gemma 4's global layers (head 512, scores in bf16)", 512, 16, 2, 0, true, 1.0, 0.0, None, true, 40, 37, false),
        ("a head of 128, 32 query heads over 2", 128, 32, 2, 0, false, 128f32.powf(-0.5), 0.0, None, false, 124, 62, false),
        ("the Qwen3.5 layout's (head 256, gated)", 256, 16, 4, 0, false, 1.0 / 16.0, 0.0, Some(false), false, 50, 20, false),
        ("a head of 256, 4 query heads over 1, a long prompt", 256, 4, 1, 0, false, 1.0 / 16.0, 0.0, None, false, 0, 1_100, false),
        ("a head of 512, 2 query heads over 1, a long prompt gone on with", 512, 2, 1, 0, false, 512f32.powf(-0.5), 0.0, None, false, 16, 1_084, false),
        ("Muse Spark's (head 64, window 32, the gate normed)", 64, 8, 2, 32, false, 0.125, 0.0, Some(true), true, 90, 40, false),
        ("a soft-capped head of 128 (cap 5)", 128, 8, 2, 0, false, 128f32.powf(-0.5), 5.0, None, false, 60, 33, false),
        ("a head of 128, 32 query heads over 2, a whole chunk", 128, 32, 2, 0, false, 128f32.powf(-0.5), 0.0, None, false, 128, 64, false),
        ("the plain dense shape (head 128, 32 query heads over 8)", 128, 32, 8, 0, false, 128f32.powf(-0.5), 0.0, None, false, 150, 100, false),
        (
            "Granite Swash's full layers (head 64, 20 query heads over 4, a sink a query head)",
            64,
            20,
            4,
            0,
            false,
            1.0 / 64.0,
            0.0,
            None,
            false,
            150,
            100,
            true,
        ),
        (
            "Granite Swash's sliding layers (head 64, 20 query heads over 4, window 32, a sink a query head)",
            64,
            20,
            4,
            32,
            false,
            1.0 / 64.0,
            0.0,
            None,
            false,
            90,
            50,
            true,
        ),
    ];
    k.first_rows(cases.iter().map(|c| (c.1, c.2)))?;
    let mut ok = true;
    for (what, d, nq, nk, window, sbf16, scale, softcap, gnorm, round, p0, n, sinks) in cases {
        let cap = p0 + n;
        let (q, kk, vv, g) = (rnd(n * nq * d, -2.0, 2.0), rnd(cap * nk * d, -2.0, 2.0), rnd(cap * nk * d, -2.0, 2.0), rnd(n * nq * d, -4.0, 4.0));
        // (a sink a query head: a logit beside the row's scores that attends to nothing, a share of the row's sum; drawn only where the case has them)
        let sink = if sinks { rnd(nq, 0.0, 4.0) } else { Vec::new() };
        let mut want = vec![0f64; n * nq * d];
        for t in 0..n {
            let p = p0 + t;
            let lo = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
            for h in 0..nq {
                let kv = h / (nq / nk);
                let qr = &q[(t * nq + h) * d..][..d];
                let sc: Vec<f64> = (lo..=p)
                    .map(|j| {
                        let dot: f64 = qr.iter().zip(&kk[(j * nk + kv) * d..][..d]).map(|(a, b)| *a as f64 * *b as f64).sum();
                        let s = if sbf16 { bf(bf(dot) * scale as f64) } else { dot * scale as f64 };
                        if softcap > 0.0 {
                            softcap as f64 * (s / softcap as f64).tanh()
                        } else {
                            s
                        }
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                let l: f64 = e.iter().sum::<f64>() + sink.get(h).map_or(0.0, |&x| (x as f64 - m).exp());
                let mut o: Vec<f64> = (0..d).map(|c| e.iter().enumerate().map(|(i, w)| w * vv[((lo + i) * nk + kv) * d + c] as f64).sum::<f64>() / l).collect();
                if let Some(nrm) = gnorm {
                    o.iter_mut().for_each(|x| *x = bf(*x));
                    if nrm {
                        let r = 1.0 / (o.iter().map(|x| x * x).sum::<f64>() / d as f64 + 1e-6).sqrt();
                        o.iter_mut().for_each(|x| *x = bf(*x * r));
                    }
                    for (c, x) in o.iter_mut().enumerate() {
                        *x *= 1.0 / (1.0 + (-g[(t * nq + h) * d + c] as f64).exp());
                    }
                }
                want[(t * nq + h) * d..][..d].copy_from_slice(&o);
            }
        }
        // (the keys and values as a ring, position p at p, and as pages: block b of the positions in the table's block nb - 1 - b)
        let nb = cap.div_ceil(16);
        let tab: Vec<i32> = (0..nb).map(|b| (nb - 1 - b) as i32).collect();
        let paged = |x: &[f32]| -> Vec<f32> {
            let w = nk * d;
            let mut o = vec![0f32; nb * 16 * w];
            for p in 0..cap {
                let r = tab[p / 16] as usize * 16 + p % 16;
                o[r * w..(r + 1) * w].copy_from_slice(&x[p * w..(p + 1) * w]);
            }
            o
        };
        let (qb, gb, pb, tb) = (up(&q)?, up(&g)?, Buf::new(4 * n)?, Buf::new(4 * nb)?);
        let sb = if sinks { Some(up(&sink)?) } else { None };
        pb.write(0, &(0..n).map(|t| (p0 + t) as i32).collect::<Vec<i32>>())?;
        tb.write(0, &tab)?;
        let part = Buf::zeroed(n * nq * SPLITS * (d + 2) * 4)?;
        let peak = want.iter().fold(0f64, |m, x| m.max(x.abs()));
        for pages in [false, true] {
            let (kb, vb) = if pages { (up(&paged(&kk))?, up(&paged(&vv))?) } else { (up(&kk)?, up(&vv)?) };
            let mut a = AttnArgs {
                d: d as i32,
                n: n as i32,
                nq: nq as i32,
                nk: nk as i32,
                window: window as i32,
                os: (nq * d) as i32,
                gs: (nq * d) as i32,
                g_step: d as i32,
                gnorm: (gnorm == Some(true)) as i32,
                round: round as i32,
                sbf16: sbf16 as i32,
                S: SPLITS as i32,
                q_scale: 1.0,
                eps: 1e-6,
                scale,
                sl2: sl2(scale),
                softcap,
                ..AttnArgs::default()
            };
            (a.qo, a.kc, a.vc, a.cap, a.kpos, a.part) = (qb.ptr, kb.ptr, vb.ptr, cap as i32, pb.ptr, part.ptr);
            if pages {
                a.tab = tb.ptr;
            }
            if gnorm.is_some() {
                a.gate = gb.ptr;
            }
            if let Some(b) = &sb {
                a.sink = b.ptr;
            }
            // (the library's decode where the shape takes it: each row a sequence of its own length and window, its query heads in calls of 8 at most; it has no sink)
            let g = nq / nk;
            let lib_dec = d % 128 == 0 && (g <= MAX_DG || nk == 1) && softcap == 0.0 && !sinks;
            let sp = g.div_ceil(MAX_DG);
            let lens: Vec<i32> = (0..n).flat_map(|t| std::iter::repeat_n((p0 + t + 1) as i32, sp)).collect();
            let firsts: Vec<i32> =
                (0..n).flat_map(|t| std::iter::repeat_n(if window > 0 { (p0 + t + 1).saturating_sub(window) as i32 } else { 0 }, sp)).collect();
            let (lb, fb) = (Buf::new(4 * lens.len())?, Buf::new(4 * firsts.len())?);
            lb.write(0, &lens)?;
            fb.write(0, &firsts)?;
            let splits = lib.kv_decode_splits(1, nk as i64, cap.div_ceil(16) as i64)?;
            let ws_bytes = if lib_dec { lib.kv_decode_workspace((n * sp) as i64, nk as i64, (g / sp) as i64, d as i64, splits)? } else { 16 };
            let ws = Buf::zeroed(ws_bytes)?;
            let mut hows = vec!["a prompt's rows on the tensor cores", "a prompt's rows, a warp a head", "each row a decode step"];
            if lib_dec {
                hows.push("each row a decode step of the library's");
            }
            // (the rows in several calls, whose first rows are not at a tile's, give the one call's bits: always with the kind's own prompt kernel, and with the library's where
            // it is asked for an attention that reads every key)
            let mut cuts: Vec<usize> = CUTS.into_iter().chain([n / 2 - 3]).filter(|&c| c < n).collect();
            cuts.sort_unstable();
            cuts.dedup();
            if KernAttn::own_prompt(d) || window == 0 {
                hows.extend([ALONE, SPLIT]);
            }
            let mut whole: Vec<u16> = Vec::new();
            let mut alone: Vec<(&str, Vec<u16>)> = Vec::new();
            for &how in &hows {
                let out = Buf::zeroed(n * nq * d * 2)?;
                let x = AttnArgs { out: out.ptr, ..a };
                // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
                unsafe {
                    match how {
                        "a prompt's rows on the tensor cores" => k.prompt(&lib, dev.stream, &x, p0, PromptSums::Any)?,
                        ALONE => k.prompt(&lib, dev.stream, &x, p0, PromptSums::Exact)?,
                        SPLIT => {
                            for (i, &from) in [0].iter().chain(&cuts).enumerate() {
                                let to = cuts.get(i).copied().unwrap_or(n);
                                let row = (from * nq * d * 2) as u64;
                                let piece = AttnArgs {
                                    n: (to - from) as i32,
                                    qo: x.qo + row,
                                    out: x.out + row,
                                    kpos: x.kpos + 4 * from as u64,
                                    gate: if x.gate == 0 { 0 } else { x.gate + row },
                                    ..x
                                };
                                k.prompt(&lib, dev.stream, &piece, p0 + from, PromptSums::Exact)?;
                            }
                        }
                        "a prompt's rows, a warp a head" => k.rows(dev.stream, &x)?,
                        "each row a decode step" => k.decode(dev.stream, &x)?,
                        _ => {
                            let stride = (nq * d / sp) as i64;
                            lib.kv_decode_bf16(
                                x.qo,
                                stride,
                                (x.kc, x.vc, x.tab, 0, x.cap as i64),
                                (lb.ptr, fb.ptr, (n * sp) as i64, splits),
                                (nk as i64, (g / sp) as i64, d as i64),
                                (scale as f64, sbf16),
                                x.out,
                                stride,
                                (ws.ptr, ws_bytes),
                                dev.stream,
                            )?;
                            k.gate(dev.stream, &x)?
                        }
                    }
                }
                dev.sync()?;
                let mut got = vec![0u16; n * nq * d];
                out.read(0, &mut got)?;
                let worst = got.iter().zip(&want).map(|(g, w)| (f32::from_bits((*g as u32) << 16) as f64 - w).abs()).fold(0f64, f64::max) / peak.max(1e-30);
                // (the several calls: the one call's bits, every value)
                let differ = if how == SPLIT { got.iter().zip(&whole).filter(|(g, w)| g != w).count() } else { 0 };
                if how == ALONE {
                    whole = got.clone();
                }
                let pass = worst <= 1e-2 && differ == 0;
                ok &= pass;
                println!(
                    "{} {what}: {how}{}, {} values, largest difference {worst:.2e} of the largest value (bound 1.0e-2){}",
                    if pass { "ok  " } else { "FAIL" },
                    if pages { ", the keys in pages" } else { "" },
                    got.len(),
                    if how == SPLIT { format!(", {differ} not the one call's bits") } else { String::new() }
                );
                alone.push((how, got));
            }
            if !pages {
                continue;
            }
            // (each row through a table of its own, as a step's rows of several sequences take theirs (`Dyn::attn_lead`, rows::RowTabs): the one table copied twice a row, found at
            // a stride; the last row a padding row (position -1). The other rows' bits are the decode's above, the padding row's zeros.)
            let rows_tab: Vec<i32> = (0..2 * n).flat_map(|_| tab.iter().copied()).collect();
            let mut kp: Vec<i32> = (0..n).map(|t| (p0 + t) as i32).collect();
            kp[n - 1] = -1;
            let (lens_p, firsts_p): (Vec<i32>, Vec<i32>) =
                lens.iter().zip(&firsts).enumerate().map(|(i, (&l, &f))| if i / sp == n - 1 { (0, 0) } else { (l, f) }).unzip();
            let (rtb, kpb, lpb, fpb) = (Buf::new(4 * rows_tab.len())?, Buf::new(4 * n)?, Buf::new(4 * lens_p.len())?, Buf::new(4 * firsts_p.len())?);
            rtb.write(0, &rows_tab)?;
            kpb.write(0, &kp)?;
            lpb.write(0, &lens_p)?;
            fpb.write(0, &firsts_p)?;
            for (how, base) in &alone {
                let library = *how == "each row a decode step of the library's";
                if !library && *how != "each row a decode step" {
                    continue;
                }
                let out = Buf::zeroed(n * nq * d * 2)?;
                let x = AttnArgs { out: out.ptr, tab: rtb.ptr, tstride: (2 * nb) as i64, kpos: kpb.ptr, ..a };
                // SAFETY: as above.
                unsafe {
                    if library {
                        let stride = (nq * d / sp) as i64;
                        lib.kv_decode_bf16(
                            x.qo,
                            stride,
                            (x.kc, x.vc, rtb.ptr, (2 / sp * nb) as i64, x.cap as i64),
                            (lpb.ptr, fpb.ptr, (n * sp) as i64, splits),
                            (nk as i64, (g / sp) as i64, d as i64),
                            (scale as f64, sbf16),
                            x.out,
                            stride,
                            (ws.ptr, ws_bytes),
                            dev.stream,
                        )?;
                        k.gate(dev.stream, &x)?
                    } else {
                        k.decode(dev.stream, &x)?
                    }
                }
                dev.sync()?;
                let mut got = vec![0u16; n * nq * d];
                out.read(0, &mut got)?;
                let w = (n - 1) * nq * d;
                let (differ, pad) = (got[..w].iter().zip(&base[..w]).filter(|(x, y)| x != y).count(), got[w..].iter().filter(|&&v| v & 0x7FFF != 0).count());
                let pass = differ == 0 && pad == 0;
                ok &= pass;
                println!(
                    "{} {what}: {how}, each row through its own table, the last a padding row: {differ} values not the bits above, {pad} of the padding row's not zero",
                    if pass { "ok  " } else { "FAIL" }
                );
            }
        }
    }
    ok &= crate::kern::prompt_attn::check(&dev, &mut k, &lib, &mut rnd)?;
    ok &= crate::kern::step_attn::check(&dev, &mut rnd)?;
    ok &= crate::kern::picks::check_prepare(&dev, &k, &mut rnd)?;
    ok &= crate::kern::mla_tiles::check(&dev, &mut rnd)?;
    println!("{}", if ok { "all of the attention kind's kernels within their bounds" } else { "an attention kernel past its bound" });
    Ok(ok)
}

/// The splits of a call's grid in a decode step's attention over a window of `window` keys (0: every key), as `LibDecode::new` plans them for a context of `ctx` tokens and a model whose layers have at most `heads`
/// key heads; with the plan's floor set as there.
#[cfg(feature = "dev")]
pub(crate) fn decode_plan(lib: &crate::ffi::Lib, heads: usize, window: usize, ctx: usize) -> Result<i64> {
    if std::env::var_os("GLYD_KV_FLOOR").is_none() {
        lib.kv_floor_set(super::kvpages::DECODE_FLOOR)?;
    }
    let of = |pages: usize| lib.kv_decode_splits(1, heads as i64, pages as i64);
    Ok(of(ctx.div_ceil(16))?.min(of(pages_read(window, ctx))?))
}

/// `glyd-engine stepattnbench` (src/kern/step_attn/bench.rs): a step's attention by the decode attention and by the tiles, each alone.
#[cfg(feature = "dev")]
pub fn time_steps(a: &crate::args::Args) -> Result<()> {
    crate::kern::step_attn::bench::run(a)
}

/// `glyd-engine attndecode [--lens 64,170,1024,4096,16384] [--rows 1,4,16] [--ctx 32768] [--reps 200] [--mb 256] [--whole]`: the attention of a decode step's rows over bf16 pages,
/// microseconds a call, at gemma-4-12B's sliding layers (8 kv heads of 256, 16 query heads, a window of 1,024, the scores in bf16) and global ones (1 of 512, 16 query heads in two calls' 8) and the Qwen3.5 layout's (2 of 256,
/// 8 query heads) and a dense model's (8 of 128, 32 query heads): the engine's parts kernel and its merge (the decode before the library's took these shapes) and the library's (glyd_gpu_kv_decode_bf16, with the plan the engine
/// makes for a context of --ctx; --whole: a window's grid as wide as the whole context's). Each a CUDA graph of --reps calls, as a step's graph runs them, over as many copies of the keys and values as make --mb megabytes, in turn,
/// so that they are read from memory and not from L2; and how many of the library's outputs are not the parts kernel's bits (their sums are in another order: some), with a
/// digest of the library's, which two builds' runs are compared by.
#[cfg(feature = "dev")]
pub fn time_decode(a: &crate::args::Args) -> Result<()> {
    use crate::dev::{Buf, Timer};
    let dev = Dev::new(0)?;
    let (k, lib) = (KernAttn::load(&dev)?, crate::ffi::Lib::find()?);
    let s = dev.stream;
    let (ctx, reps) = (a.num("ctx", 32768usize)?, a.num("reps", 200usize)?);
    let list = |name: &str, or: &'static str| -> Vec<usize> {
        a.flag(name).unwrap_or(or).split(',').filter_map(|x| x.trim().parse().ok()).filter(|&x| x >= 1).collect()
    };
    let (lens, rows, mb) = (list("lens", "64,170,1024,4096,16384"), list("rows", "1,4,16"), a.num("mb", 256usize)?);
    if std::env::var_os("GLYD_KV_FLOOR").is_none() {
        lib.kv_floor_set(super::kvpages::DECODE_FLOOR)?;
    }
    println!(
        "{} (sm_{}{}): the attention of a decode step's rows over bf16 pages, a context of {ctx} planned, {reps} calls a graph (us a call)",
        dev.name, dev.cc.0, dev.cc.1
    );
    // (what, kv heads, head, query heads, window, the scores in bf16, the model's most kv heads: the engine plans its splits for them)
    let shapes: [(&str, usize, usize, usize, usize, bool, usize); 4] = [
        ("gemma-4-12B sliding (8 x 256, 16 queries, window 1024)", 8, 256, 16, 1024, true, 8),
        ("gemma-4-12B global (1 x 512, 16 queries)", 1, 512, 16, 0, true, 8),
        ("the Qwen3.5 layout (2 x 256, 8 queries)", 2, 256, 8, 0, false, 2),
        ("a dense model's (8 x 128, 32 queries)", 8, 128, 32, 0, false, 8),
    ];
    let mut seed = 0x2026_1123_0d0c_0001u64;
    let mut bits = |m: usize| -> Vec<u16> {
        (0..m)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (0x3C00 | (seed >> 52) as u16 & 0x03FF) ^ ((seed >> 63) as u16) << 15
                // (a value of 2^-7 to 2, either sign)
            })
            .collect()
    };
    for (what, nk, d, nq, window, sbf16, heads) in shapes {
        let (g, sp) = (nq / nk, (nq / nk).div_ceil(MAX_DG));
        for (&len, &n) in lens.iter().flat_map(|l| rows.iter().map(move |n| (l, n))) {
            // (planned for one row, as the engine plans: a sequence's bits do not depend on the batch)
            let splits = lib.kv_decode_splits(1, heads as i64, pages_read(if a.has("whole") { 0 } else { window }, ctx) as i64)?;
            let blocks = len.div_ceil(16);
            // (each row's blocks in reverse order, the rows' dealt in turn, as sequences that grow together take them; a row of the table for each of the library's calls' parts)
            let tab: Vec<i32> = (0..n * sp).flat_map(|r| (0..blocks).map(move |b| ((blocks - 1 - b) * n + r / sp) as i32)).collect();
            let own: Vec<i32> = tab.chunks(blocks).step_by(sp).flatten().copied().collect();
            let up = |x: &[u16]| -> Result<Buf> {
                let b = Buf::new(2 * x.len())?;
                b.write(0, x)?;
                Ok(b)
            };
            let kv = n * blocks * 16 * nk * d;
            let copies = ((mb << 20) / (4 * kv)).clamp(1, 32);
            let (qb, kh, vh) = (up(&bits(n * nq * d))?, bits(kv), bits(kv));
            let caches: Vec<(Buf, Buf)> = (0..copies).map(|_| Ok((up(&kh)?, up(&vh)?))).collect::<Result<_>>()?;
            let (tb, ob, pb) = (Buf::new(4 * tab.len())?, Buf::new(4 * own.len())?, Buf::new(4 * n)?);
            tb.write(0, &tab)?;
            ob.write(0, &own)?;
            pb.write(0, &vec![(len - 1) as i32; n])?;
            let first = if window > 0 { len.saturating_sub(window) } else { 0 };
            let (lb, fb) = (Buf::new(4 * n * sp)?, Buf::new(4 * n * sp)?);
            lb.write(0, &vec![len as i32; n * sp])?;
            fb.write(0, &vec![first as i32; n * sp])?;
            let part = Buf::zeroed(n * nq * SPLITS * (d + 2) * 4)?;
            let ws_bytes = lib.kv_decode_workspace((n * sp) as i64, nk as i64, (g / sp) as i64, d as i64, splits)?;
            let ws = Buf::zeroed(ws_bytes)?;
            let (o_old, o_lib) = (Buf::zeroed(2 * n * nq * d)?, Buf::zeroed(2 * n * nq * d)?);
            let scale = 1f32;
            let x = AttnArgs {
                qo: qb.ptr,
                tab: ob.ptr,
                tstride: blocks as i64,
                cap: (n * blocks * 16) as i32,
                kpos: pb.ptr,
                part: part.ptr,
                d: d as i32,
                n: n as i32,
                nq: nq as i32,
                nk: nk as i32,
                window: window as i32,
                os: (nq * d) as i32,
                sbf16: sbf16 as i32,
                S: SPLITS as i32,
                q_scale: 1.0,
                scale,
                sl2: sl2(scale),
                ..AttnArgs::default()
            };
            let stride = (nq * d / sp) as i64;
            // SAFETY: buffers made here of the sizes the kernels read and write, alive while the graphs run; read after a synchronize.
            let old = |i: usize| unsafe { k.decode(s, &AttnArgs { out: o_old.ptr, kc: caches[i % copies].0.ptr, vc: caches[i % copies].1.ptr, ..x }) };
            let new = |i: usize| unsafe {
                lib.kv_decode_bf16(
                    qb.ptr,
                    stride,
                    (caches[i % copies].0.ptr, caches[i % copies].1.ptr, tb.ptr, blocks as i64, 0),
                    (lb.ptr, fb.ptr, (n * sp) as i64, splits),
                    (nk as i64, (g / sp) as i64, d as i64),
                    (scale as f64, sbf16),
                    o_lib.ptr,
                    stride,
                    (ws.ptr, ws_bytes),
                    s,
                )
            };
            let time = |f: &dyn Fn(usize) -> Result<()>| -> Result<f64> {
                let graph = dev.capture(|| (0..reps).try_for_each(f))?;
                // SAFETY: the graph's buffers are alive (above).
                unsafe { graph.launch(s)? };
                dev.sync()?;
                let t = Timer::new()?;
                let mut best = f64::MAX;
                for _ in 0..3 {
                    t.start(s)?;
                    unsafe { graph.launch(s)? };
                    best = best.min(t.stop(s)? as f64 * 1e3 / reps as f64);
                }
                Ok(best)
            };
            let (t_old, t_new) = (time(&old)?, time(&new)?);
            let (mut y, mut z) = (vec![0u16; n * nq * d], vec![0u16; n * nq * d]);
            o_old.read(0, &mut y)?;
            o_lib.read(0, &mut z)?;
            let differ = y.iter().zip(&z).filter(|(p, q)| p != q).count();
            let digest = z.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &v| (h ^ v as u64).wrapping_mul(0x100_0000_01B3));
            let read = 4 * n * nk * d * if window > 0 { len.min(window) } else { len };
            println!(
                "{what}, {len:>6} tokens, {n:>2} rows: parts kernel + merge {t_old:>7.2}; library ({splits} splits) {t_new:>7.2} ({:+.0}%), {:.0} GB/s; {differ} of {} outputs not the parts kernel's bits; digest {digest:016x}",
                100.0 * (t_new / t_old - 1.0),
                read as f64 / t_new / 1e3,
                y.len()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::kinds::{Act, Attn, AttnRounding, GateFrom, Norm, OutGate, Rope};

    fn kind(d: usize, gate: Option<GateFrom>) -> Attn {
        Attn {
            heads: 8,
            kv_heads: 2,
            head_dim: d,
            v_head_dim: d,
            window: None,
            sinks: false,
            rope: Some(Rope::plain(1e4, 64)),
            q_norm: Some(Norm::rms_plus_one(1e-6)),
            k_norm: Some(Norm::rms_plus_one(1e-6)),
            v_norm: None,
            gate: gate.map(|from| OutGate { act: Act::Sigmoid, from, norm: None }),
            softcap: None,
            bias: false,
            scale: (d as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::Flash,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        }
    }

    /// The scale the kernels take is the one each family's own attention took: Gemma 4's log2(e), the Qwen3.5 layout's 256^-0.5 and a head of 128's 128^-0.5 in
    /// log2 units as their engines made them in f64.
    #[test]
    fn the_scores_factor_is_the_old_kernels() {
        let old = |d: f64| (1.0 / d.sqrt() * std::f64::consts::LOG2_E) as f32;
        assert_eq!(sl2(1.0), std::f32::consts::LOG2_E);
        for d in [64usize, 128, 256, 512] {
            assert_eq!(sl2((d as f32).powf(-0.5)), old(d as f64), "head {d}");
        }
    }

    /// A window's grid has every block a row of that window uses, whatever its length: the row's keys are cut into the parts a whole context's grid cuts them into.
    #[test]
    fn a_window_s_grid_cuts_a_row_as_the_whole_context_s() {
        let floor = super::super::kvpages::DECODE_FLOOR as i64;
        for (window, ctx) in [(1usize, 4096usize), (2, 4096), (64, 32768), (1000, 8192), (1024, 262144), (4096, 32768), (4096, 2048)] {
            let most = pages_read(window, ctx);
            let read = |len: usize| len.div_ceil(16) - len.saturating_sub(window) / 16;
            let lens = 1..=ctx.min(3 * window + 64);
            assert_eq!(lens.clone().map(read).max(), Some(most), "a window of {window} in {ctx} tokens");
            // (a GPU so small that its waves and not the pages bound the grid, and larger ones)
            for want in [3i64, 20, 639] {
                let grid = |pages: usize| want.min(crate::fold::kv_shares(pages as i64, 16, floor));
                for len in lens.clone() {
                    let parts = crate::fold::kv_shares(read(len) as i64, 16, floor);
                    assert_eq!(parts.min(grid(most)), parts.min(grid(ctx.div_ceil(16))), "{len} tokens, a window of {window} in {ctx}");
                }
            }
        }
        assert_eq!(pages_read(0, 32768), 2048);
        // (Gemma 4's sliding layers: 65 pages at most, 17 blocks, where a context of 32,768 tokens gave the grid 128)
        assert_eq!((pages_read(1024, 32768), crate::fold::kv_shares(65, 16, floor), crate::fold::kv_shares(2048, 16, floor)), (65, 17, 128));
    }

    /// Where a kind's q, k, v and gate are in the fused projection's rows: an in-query gate interleaved with the queries (the Qwen3.5 layout), an own gate after the
    /// values (Muse Spark), K = V with no value heads (Gemma 4's global layers).
    #[test]
    fn the_projections_layout_follows_the_kind() {
        let q = AttnOp::of(&kind(256, Some(GateFrom::InQuery)), Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!((q.q_step, q.k_off, q.v_off, q.stride), (512, 8 * 512, Some(8 * 512 + 2 * 256), 8 * 512 + 4 * 256));
        assert_eq!(q.gate, Some(GateAt { off: 256, step: 512, norm: false, head: false }));
        assert_eq!(q.norm, QkNorm::Plus1 { q: 2, k: 3 });
        assert_eq!(q.rope, Some(RopeAt { table: 0, span: 64, pairs: 32, inter: false }));
        let m = AttnOp::of(&Attn { rounding: AttnRounding::Sdpa, ..kind(64, Some(GateFrom::Own)) }, Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!((m.q_step, m.k_off, m.v_off, m.stride), (64, 8 * 64, Some(10 * 64), 20 * 64));
        assert_eq!(m.gate, Some(GateAt { off: 12 * 64, step: 64, norm: false, head: false }));
        // (Sdpa: the scale on the queries, before the rope; the scores unscaled)
        assert_eq!((m.q_scale, m.scale, m.round, m.sbf16), (0.125, 1.0, true, false));
        assert_eq!((q.q_scale, q.scale, q.round, q.sbf16), (1.0, 1.0 / 16.0, false, false));
        let mut g = kind(512, None);
        g.k_eq_v = true;
        let g = AttnOp::of(&Attn { rounding: AttnRounding::Eager, ..g }, Slot::Proj, 0, Some(1), Some((2, 3))).unwrap();
        assert_eq!((g.round, g.sbf16), (true, true));
        assert_eq!((g.v_off, g.stride), (None, 10 * 512));
        // (a head the kernels have no instance for, and more query heads to a key-value head than a block takes, are refused)
        assert!(AttnOp::of(&kind(96, None), Slot::Mix, 0, Some(0), Some((2, 3))).is_err());
        // (heads of 192 with values of 128, MiMo's: a value head 128 of the product's rows, the output's heads 128 apart; the warp kernels' alone, as an attention
        // with sinks is, and so is a head of 192 whose values are as wide, and a head of 128 with narrower values; values wider than the head, and narrower ones
        // under a gate or as the keys' projection, are refused)
        let narrow = AttnOp::of(&Attn { v_head_dim: 128, ..kind(192, None) }, Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!((narrow.d, narrow.dv, narrow.k_off, narrow.v_off, narrow.stride), (192, 128, 8 * 192, Some(10 * 192), 10 * 192 + 2 * 128));
        let x = narrow.args(3, 1e-5);
        assert_eq!((x.d, x.dv, x.os, narrow.warp_only(), narrow.lib_decode()), (192, 128, 8 * 128, true, false));
        let even = AttnOp::of(&kind(192, None), Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!((even.dv, even.stride, even.args(3, 1e-5).os, even.warp_only()), (192, 12 * 192, 8 * 192, true));
        let under = AttnOp::of(&Attn { v_head_dim: 64, ..kind(128, None) }, Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!(
            (under.stride, under.warp_only(), under.lib_decode(), q.warp_only(), q.lib_decode(), q.dv),
            (10 * 128 + 2 * 64, true, false, false, true, 256)
        );
        assert!(AttnOp::of(&Attn { v_head_dim: 256, ..kind(192, None) }, Slot::Mix, 0, Some(0), Some((2, 3))).is_err());
        let Err(gated) = AttnOp::of(&Attn { v_head_dim: 128, ..kind(192, Some(GateFrom::Own)) }, Slot::Mix, 0, Some(0), Some((2, 3))) else {
            panic!("a gate on narrower values, and taken")
        };
        assert!(gated.msg.contains("values of 128 and an output gate"), "{}", gated.msg);
        assert!(AttnOp::of(&Attn { v_head_dim: 128, k_eq_v: true, ..kind(192, None) }, Slot::Mix, 0, Some(0), Some((2, 3))).is_err());
        // (the product stored in shards, MiMo's fused matrix: 8 query heads over 2 in 2 shards, each 4 query heads, a key head and a value head; the rows as
        // wide, the keys' and values' places into a shard. Heads that do not divide into the shards, and a gate, are refused)
        let fused = narrow.clone().sharded(2).unwrap();
        assert_eq!((fused.shards, fused.stride, fused.k_off, fused.v_off), (2, 10 * 192 + 2 * 128, 4 * 192, Some(5 * 192)));
        assert_eq!((fused.args(3, 1e-5).shards, narrow.args(3, 1e-5).shards, narrow.clone().sharded(1).unwrap()), (2, 1, narrow.clone()));
        assert!(narrow.clone().sharded(4).is_err() && narrow.clone().sharded(0).is_err());
        let Err(gated) = m.clone().sharded(2) else { panic!("a gate on a product in shards, and taken") };
        assert!(gated.msg.contains("stored in shards with an output gate"), "{}", gated.msg);
        let mut wide = kind(128, None);
        (wide.heads, wide.kv_heads) = (64, 2);
        assert!(AttnOp::of(&wide, Slot::Mix, 0, Some(0), Some((2, 3))).is_err());
        // (a gate of one value a head, LFM's: its product's rows, one a query head, after the values'; the kernels read a head's one value for every dim)
        let head = AttnOp::of(&kind(128, Some(GateFrom::Head)), Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!((head.stride, head.gate), ((8 + 2 * 2) * 128 + 8, Some(GateAt { off: 12 * 128, step: 1, norm: false, head: true })));
        let x = head.args(3, 1e-5);
        assert_eq!((x.gs, x.g_step, x.g_head, x.gnorm), (head.stride as i32, 1, 1, 0));
        assert_eq!(m.args(3, 1e-5).g_head, 0);
        // (a factor on the values, MiMo's: the preparation's, as it writes the cache; no factor is 1, and a factor of 0 or not finite is refused)
        let scaled = AttnOp::of(&Attn { v_scale: 0.707, ..kind(128, None) }, Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!((scaled.v_scale, scaled.args(3, 1e-5).v_scale, m.v_scale, m.args(3, 1e-5).v_scale), (0.707, 0.707, 1.0, 1.0));
        let Err(zero) = AttnOp::of(&Attn { v_scale: 0.0, ..kind(128, None) }, Slot::Mix, 0, Some(0), Some((2, 3))) else { panic!("values times 0, and taken") };
        assert!(zero.msg.contains("values are scaled by 0"), "{}", zero.msg);
        // (the block-max indexer, a choice a KV head: neither the plain attention's operation nor the kernel of the picks', but `kept`'s, which reads the
        // pick's masks on the warp kernels alone: no 12-bit pages, no library decode)
        let form = kinds::IndexForm::Max { norm: Norm::rms_plus_one(1e-6), local: 1 };
        let ix = kinds::Indexer {
            heads: 2,
            head_dim: 128,
            top_k: 2048,
            block: 128,
            shared: false,
            form,
            rope: 0,
            rope_style: None,
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
        };
        let sparse = Attn { indexer: Some(ix.clone()), ..kind(128, None) };
        for got in [AttnOp::of(&sparse, Slot::Mix, 0, Some(0), Some((2, 3))), AttnOp::picked(&sparse, Slot::Mix, 0, Some(0), Some((2, 3)))] {
            let Err(e) = got else { panic!("a block-max indexer, and taken") };
            assert!(e.msg.contains("kept") && e.msg.contains("indexer"), "{}", e.msg);
        }
        let k = AttnOp::kept(&sparse, Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!((k.kept, k.picked, k.warp_only(), k.lib_decode(), k.norm), (Some(128), false, true, false, QkNorm::Plus1 { q: 2, k: 3 }));
        let x = k.args(3, 1e-6);
        assert_eq!((x.pblock, x.pwords, x.pick), (128, 0, 0));
        assert_eq!(AttnOp { kept: None, ..k.clone() }, AttnOp::of(&kind(128, None), Slot::Mix, 0, Some(0), Some((2, 3))).unwrap());
        // (what it is not: an index head for other than each key-value head, more local blocks than are kept, a window, an attention with no such indexer)
        let refused = |a: Attn, word: &str| {
            let Err(e) = AttnOp::kept(&a, Slot::Mix, 0, Some(0), Some((2, 3))) else { panic!("{word}: taken") };
            assert!(e.msg.contains(word), "{}", e.msg);
        };
        refused(Attn { indexer: Some(kinds::Indexer { heads: 4, ..ix.clone() }), ..kind(128, None) }, "an index head a key-value head");
        let local3 = kinds::IndexForm::Max { norm: Norm::rms_plus_one(1e-6), local: 3 };
        refused(Attn { indexer: Some(kinds::Indexer { form: local3, top_k: 256, ..ix.clone() }), ..kind(128, None) }, "the query's own among those kept");
        refused(Attn { window: Some(64), ..sparse.clone() }, "window");
        refused(kind(128, None), "no block-max indexer");
    }

    /// A window that keeps the prompt (Unlimited OCR's) is an operation of its own making: the attention over the whole context (`of`, a window of 0 for
    /// the kernels, whose ring holds every key) that reads a mask of a bit a position on the warp kernels alone, so no library decode and no 12-bit pages;
    /// `of`, which every other lowering makes its attention by, refuses the kind by name. Its masks are the kernel's (its lines on the host,
    /// `prompt_mask_word`) and those are the CPU reference's rule, key by key: a prompt's row every position up to its own, a written row the prompt and
    /// its last `window` positions, a prompt not said (the host's `usize::MAX`, the kernel's largest int) every position, a row at a negative position none.
    #[test]
    fn a_window_that_keeps_the_prompt_is_its_own_operation_and_its_masks_the_references() {
        use crate::runtime::reference::attention::in_window;
        let a = Attn { window: Some(128), prompt_kept: true, q_norm: None, k_norm: None, ..kind(128, None) };
        let Err(e) = AttnOp::of(&a, Slot::Proj, 0, Some(0), None) else { panic!("a window that keeps the prompt, taken as a plain window") };
        assert_eq!(e.msg, format!("attention: {}", Attn::PROMPT_KEPT_NOT_RUN));
        let x = AttnOp::prompt_kept(&a, Slot::Proj, 3, Some(0), None).unwrap();
        assert_eq!((x.prompt_kept, x.window, x.kept, x.ring, x.warp_only(), x.lib_decode()), (Some(128), 0, None, 3, true, false));
        let args = x.args(5, 1e-6);
        assert_eq!((args.window, args.pblock, args.pwords, args.pick), (0, 1, 0, 0));
        // (but for the masks it is the attention over the whole context)
        let whole = AttnOp::of(&Attn { window: None, prompt_kept: false, ..a.clone() }, Slot::Proj, 3, Some(0), None).unwrap();
        assert_eq!(AttnOp { prompt_kept: None, ..x.clone() }, whole);
        assert!(whole.lib_decode() && !whole.warp_only());
        assert!(format!("{x:?}").ends_with("prompt_kept: 128 }") && !format!("{whole:?}").contains("prompt_kept"));
        // (what it is not)
        let refused = |a: Attn, word: &str| {
            let Err(e) = AttnOp::prompt_kept(&a, Slot::Proj, 0, Some(0), None) else { panic!("{word}: taken") };
            assert!(e.msg.contains(word), "{}", e.msg);
        };
        refused(Attn { window: None, ..a.clone() }, "no window that keeps the prompt");
        refused(Attn { window: Some(0), ..a.clone() }, "no window that keeps the prompt");
        refused(Attn { prompt_kept: false, ..a.clone() }, "the prompt kept false");
        refused(Attn { sinks: true, ..a.clone() }, "sinks (true");
        refused(Attn { kv_from: Some(0), ..a.clone() }, "another block's keys and values (Some(0))");
        // (the masks, key by key, against the reference's rule: prompts of 0 to 70 tokens and none said, windows of 1 to 40, rows over three words)
        let words = 3;
        for window in [1usize, 2, 31, 32, 33, 40] {
            let kind = Attn { window: Some(window), ..a.clone() };
            for prompt in [Some(0u32), Some(1), Some(31), Some(32), Some(33), Some(64), Some(70), None] {
                let told = prompt.map_or(usize::MAX, |p| p as usize).min(i32::MAX as usize) as i32;
                for row in 0..words * 32 {
                    for word in 0..words {
                        let bits = prompt_mask_word(row, word, told, window as i32);
                        for b in 0..32 {
                            let kp = word * 32 + b;
                            let want = kp <= row && in_window(&kind, prompt, row as u32, kp as u32);
                            assert_eq!(bits >> b & 1 == 1, want, "window {window}, prompt {prompt:?}, row {row}, key {kp}");
                        }
                    }
                }
            }
        }
        assert_eq!((0..words).map(|w| prompt_mask_word(-1, w, 5, 4)).collect::<Vec<_>>(), [0, 0, 0]);
        // (a written row by hand: the prompt's 3 keys, then its last 2 positions; and a prompt's row, every key up to its own)
        assert_eq!(prompt_mask_word(7, 0, 3, 2), 0b1100_0111);
        assert_eq!(prompt_mask_word(2, 0, 3, 2), 0b0111);
        // (the kernel's lines are the ones mirrored here)
        let src = include_str!("../../kernels/attn.cu");
        assert!(src.contains("attn_prompt_mask(const int* kpos, unsigned* mask, int n, int nk, int pwords, int prompt, int window)"));
        assert!(src.contains("if (kp <= row && (kp < prompt || row - kp < window)) bits |= 1u << b;"));
        assert!(src.contains("mask[((size_t)t * nk + j) * pwords + word] = bits;"));
    }

    /// kernels/attn.cu's AttnArgs: 16 pointers, a long long, an unsigned long long and a pointer more, 26 ints, 6 floats, no padding.
    /// Beam's two forms lower to the operation: the queries' scale by position is the kernels' power and base (none: a power of 0), and a gate with a bias
    /// a head is the own gate's layout with the bias a small tensor the lowering names (`with_gate_bias`); left unnamed it is no tensor an operation can
    /// read. A bias named for an attention with no gate of its own product, or with a gate a head, is refused; so is a scale of no base or no power.
    #[test]
    fn a_scale_by_position_and_a_gates_bias_a_head_lower_to_the_operation() {
        let plain = AttnOp::of(&kind(128, Some(GateFrom::Own)), Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        let k = Attn { q_pos_scale: Some((2048.0, 0.1)), ..kind(128, Some(GateFrom::OwnBias)) };
        let m = AttnOp::of(&k, Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert_eq!((m.stride, m.gate, m.q_pos_scale, m.gate_bias), (plain.stride, plain.gate, Some((2048.0, 0.1)), Some(usize::MAX)));
        let (x, p) = (m.args(3, 1e-5), plain.args(3, 1e-5));
        assert_eq!((x.pos_pow, x.pos_base, p.pos_pow, p.pos_base, x.gbias, x.g_step, x.g_head), (0.1, 2048.0, 0.0, 0.0, 0, 128, 0));
        let named = m.clone().with_gate_bias(7).unwrap();
        assert_eq!((named.gate_bias, plain.gate_bias, plain.q_pos_scale), (Some(7), None, None));
        assert_eq!(AttnOp { gate_bias: Some(usize::MAX), q_pos_scale: Some((2048.0, 0.1)), ..plain.clone() }, m);
        let none = AttnOp::of(&kind(128, None), Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert!(none.with_gate_bias(7).is_err());
        let head = AttnOp::of(&kind(128, Some(GateFrom::Head)), Slot::Mix, 0, Some(0), Some((2, 3))).unwrap();
        assert!(head.with_gate_bias(7).is_err());
        for bad in [(0.0, 0.1), (2048.0, 0.0), (f32::NAN, 0.1)] {
            let e = AttnOp::of(&Attn { q_pos_scale: Some(bad), ..kind(128, None) }, Slot::Mix, 0, Some(0), Some((2, 3)));
            assert!(e.is_err_and(|e| e.msg.contains("scaled by their position")), "{bad:?}");
        }
    }

    #[test]
    fn the_arguments_are_the_kernels_struct() {
        // (the rotary's pairing after the values' factor; the relative logits' two pointers after the gate's bias, their two widths and the temperature's
        // two numbers last, the struct a whole number of its pointers' 8 bytes)
        assert_eq!((std::mem::offset_of!(AttnArgs, inter), std::mem::size_of::<AttnArgs>()), (19 * 8 + 32 * 4, 21 * 8 + 50 * 4));
        // (a row's own sinks' rows apart last, at the next 8 bytes after the temperature's two numbers)
        assert_eq!(std::mem::offset_of!(AttnArgs, sink_rs), 19 * 8 + 46 * 4);
        // (DASH's biases after it: a pointer, then the positions a block, a row's blocks and the local window)
        assert_eq!(
            (
                std::mem::offset_of!(AttnArgs, pbias),
                std::mem::offset_of!(AttnArgs, bblock),
                std::mem::offset_of!(AttnArgs, bnb),
                std::mem::offset_of!(AttnArgs, blocal)
            ),
            (20 * 8 + 46 * 4, 21 * 8 + 46 * 4, 21 * 8 + 47 * 4, 21 * 8 + 48 * 4)
        );
        assert_eq!(
            (
                std::mem::offset_of!(AttnArgs, rel),
                std::mem::offset_of!(AttnArgs, rtab),
                std::mem::offset_of!(AttnArgs, drel),
                std::mem::offset_of!(AttnArgs, rext),
                std::mem::offset_of!(AttnArgs, ls_alpha),
                std::mem::offset_of!(AttnArgs, ls_floor)
            ),
            (19 * 8 + 38 * 4, 19 * 8 + 40 * 4, 19 * 8 + 42 * 4, 19 * 8 + 43 * 4, 19 * 8 + 44 * 4, 19 * 8 + 45 * 4)
        );
        // (the queries' scale by position after it, its power in the padding the struct had; then the gate's bias, a pointer, at the next 8 bytes)
        assert_eq!(
            (std::mem::offset_of!(AttnArgs, pos_pow), std::mem::offset_of!(AttnArgs, pos_base), std::mem::offset_of!(AttnArgs, gbias)),
            (19 * 8 + 33 * 4, 19 * 8 + 34 * 4, 19 * 8 + 36 * 4)
        );
        assert_eq!(
            (
                std::mem::offset_of!(AttnArgs, gnorm),
                std::mem::offset_of!(AttnArgs, g_head),
                std::mem::offset_of!(AttnArgs, dv),
                std::mem::offset_of!(AttnArgs, shards),
                std::mem::offset_of!(AttnArgs, pblock),
                std::mem::offset_of!(AttnArgs, pwords),
                std::mem::offset_of!(AttnArgs, round),
                std::mem::offset_of!(AttnArgs, softcap),
                std::mem::offset_of!(AttnArgs, v_scale)
            ),
            (
                19 * 8 + 17 * 4,
                19 * 8 + 18 * 4,
                19 * 8 + 19 * 4,
                19 * 8 + 20 * 4,
                19 * 8 + 21 * 4,
                19 * 8 + 22 * 4,
                19 * 8 + 23 * 4,
                19 * 8 + 30 * 4,
                19 * 8 + 31 * 4
            )
        );
        assert_eq!(
            (
                std::mem::offset_of!(AttnArgs, rpos),
                std::mem::offset_of!(AttnArgs, sink),
                std::mem::offset_of!(AttnArgs, tstride),
                std::mem::offset_of!(AttnArgs, rax),
                std::mem::offset_of!(AttnArgs, pick),
                std::mem::offset_of!(AttnArgs, d)
            ),
            (14 * 8, 15 * 8, 16 * 8, 17 * 8, 18 * 8, 19 * 8)
        );
        // (the kernels' struct, field for field: the same names in the same order)
        let src = include_str!("../../kernels/attn.cu");
        let body = &src[src.find("struct AttnArgs {").unwrap()..];
        let body = &body[..body.find("};").unwrap()];
        let at = |n: &str| body.find(n).unwrap_or_else(|| panic!("{n}"));
        assert!(at("unsigned long long rax;") < at("const unsigned* pick;") && at("const unsigned* pick;") < at("int d, stride, q_step, k_off, v_off;"));
        assert!(at("int shards;") < at("int pblock, pwords;") && at("int pblock, pwords;") < at("int round, sbf16, S;"));
        assert!(
            at("float v_scale;") < at("int inter;")
                && at("int inter;") < at("float pos_pow, pos_base;")
                && at("float pos_pow, pos_base;") < at("const bf16* gbias;")
        );
        assert!(
            at("const bf16* gbias;") < at("const bf16* rel;")
                && at("const bf16* rel;") < at("const bf16* rtab;")
                && at("const bf16* rtab;") < at("int drel, rext;")
                && at("int drel, rext;") < at("float ls_alpha, ls_floor;")
                && at("float ls_alpha, ls_floor;") < at("long long sink_rs;")
                && at("long long sink_rs;") < at("const float* pbias;")
                && at("const float* pbias;") < at("int bblock, bnb, blocal;")
        );
    }
}
