//! The engine's own kernels (kernels/engine.cu) with typed launches. Device addresses are `u64`.

pub mod block_draft;
pub(crate) mod causal_conv;
pub mod gemma4;
pub mod glm;
pub mod lora;
pub mod mamba2;
pub(crate) mod mla_tiles;
pub(crate) mod picks;
pub(crate) mod prompt_attn;
pub(crate) mod prompts;
pub mod qwen35;
pub mod qwen4x;
pub(crate) mod scores;
#[cfg(test)]
mod shared;
pub mod short_conv;
pub(crate) mod small_linear;
pub(crate) mod step_attn;
pub mod steps;

pub use block_draft::KernBlockDraft;
pub(crate) use gemma4::KernG4;
pub use glm::{mla_positions, mla_smem, Hc, KdaWs, KernGlm, GM_CHUNK_SMEM, GM_D, GM_HC, GM_L, GM_NP};
pub use lora::KernLora;
pub(crate) use mamba2::scan_noted_bytes;
pub use mamba2::{KernMamba2, ScanParts, SsdWs, MAMBA2_CHUNK, MAMBA2_HEAD, MAMBA2_STATE};
pub(crate) use qwen35::{held_word, noted_bytes, HELD};
pub use qwen35::{GdnWs, Kern35};
pub use short_conv::{KernShortConv, SHORT_CONV_TAPS};
pub use steps::{lists, RowKern, Rows};

use crate::dev::{copy_h2d_async, ArgsOf, Buf, ByArgs, Dev, Pinned, Typed};
use crate::ffi::{err, Result, Stream};
use crate::launch;
use crate::sampler::{Query, Resolved};

/// Candidates the sampling kernel returns for a row of logits (kernels/engine.cu).
pub const TOPK: usize = 64;
/// The most logits of a row that `Kern::check_guesses` reads: as many as a block's threads have threads.
pub const CHECKED_ROW: usize = 1024 * 1024;

/// The bytes of a query's bins (`Kern::draw_bins`): 256 counts (u32), then 256 weights, least keys and greatest keys (u64).
pub const DRAW_BINS_BYTES: usize = 256 * (4 + 8 * 3);

/// A query's bins as `Kern::draw_bins` leaves them (`DRAW_BINS_BYTES` of u32 words).
pub fn bins_of_words(w: &[u32]) -> crate::sampler::Bins {
    let u64s = |at: usize| (0..256).map(|i| w[at + 2 * i] as u64 | (w[at + 2 * i + 1] as u64) << 32).collect::<Vec<u64>>();
    crate::sampler::Bins { count: w[..256].to_vec(), weight: u64s(256), least: u64s(768), most: u64s(1280) }
}

/// Threads of a norm's block: 1024 for a row of 1024 or more (a thread holds at most 8 of its elements), else the row's length up to a warp.
pub(crate) fn norm_threads(k: i32) -> Result<u32> {
    if !(1..=8192).contains(&k) {
        return crate::ffi::err(format!("a norm over {k} elements: not supported"));
    }
    Ok(if k >= 1024 { 1024 } else { (k as u32).div_ceil(32) * 32 })
}

/// What a check says of a kernel whose block takes `needs` bytes of shared memory on a GPU whose blocks have `room`: None where it fits, so that it is checked. Else how its line begins and whether the check
/// still holds: it does where the engine never takes the kernel there, and fails on a GPU that takes it (`takes`: by its class).
#[cfg(feature = "dev")]
pub(crate) fn no_room(needs: u32, room: u32, takes: bool) -> Option<(bool, String)> {
    (needs > room).then(|| (!takes, format!("{} not on this GPU, {needs} bytes of shared memory a block of {room}:", if takes { "FAIL" } else { "    " })))
}

/// A dense product kernel (kernels/engine.cu, gemm3) and its tile: rows of X and rows of W a block takes, its threads and its dynamic shared memory.
#[derive(Clone)]
struct Tile {
    k: ByArgs<GemmArgs>,
    name: &'static str,
    bm: u32,
    bn: u32,
    bk: u32,
    threads: u32,
    smem: u32,
}

/// The arguments every GEMM tile's kernel takes (kernels/engine.cu's gemm3 family): a tile of another signature is not one of these lists.
type GemmArgs = ArgsOf<crate::kt::gemm3_256x128_s3>;

/// A tile's kernel loaded.
type TileLoad = fn(&Dev) -> Result<ByArgs<GemmArgs>>;

fn tile<T: Typed<Args = GemmArgs>>(dev: &Dev) -> Result<ByArgs<GemmArgs>> {
    dev.by_args::<T>()
}

/// A tile of a list: its kernel's name and loader, from the one name (they cannot part), and its shape.
macro_rules! tile {
    ($k:ident, $($shape:expr),+) => {
        (stringify!($k), tile::<crate::kt::$k> as TileLoad, $($shape),+)
    };
}

/// (kernel, BM, BN, BK, threads, stages): the tiles the products choose among.
const PLAIN: [(&str, TileLoad, u32, u32, u32, u32, u32); 6] = [
    tile!(gemm3_256x128_s3, 256, 128, 32, 256, 3),
    tile!(gemm3_128x256_b64_s2, 128, 256, 64, 256, 2),
    tile!(gemm3_128x128_b64_s3, 128, 128, 64, 128, 3),
    tile!(gemm3_128x256_s3, 128, 256, 32, 256, 3),
    tile!(gemm3_128x128_s4, 128, 128, 32, 128, 4),
    tile!(gemm3_256x128_b64_s2, 256, 128, 64, 256, 2),
];
/// The same with silu(gate) * up in the epilogue, for the gate-and-up product.
const FUSED: [(&str, TileLoad, u32, u32, u32, u32, u32); 3] =
    [tile!(gemm3f_256x128_s3, 256, 128, 32, 256, 3), tile!(gemm3f_128x256_b64_s2, 128, 256, 64, 256, 2), tile!(gemm3f_128x256_s3, 128, 256, 32, 256, 3)];

fn tiles(dev: &Dev, list: &[(&'static str, TileLoad, u32, u32, u32, u32, u32)]) -> Result<Vec<Tile>> {
    list.iter()
        // (where a block has 64 KiB at most, `smem64`: the tiles whose shared memory fits)
        .filter(|&&(_, _, bm, bn, bk, _, st)| !crate::dev::smem64() || (bm + bn) * bk * 2 * st <= 65536)
        .map(|&(name, load, bm, bn, bk, threads, st)| {
            let smem = (bm + bn) * bk * 2 * st;
            let k = load(dev)?;
            k.allow_smem(smem)?;
            Ok(Tile { k, name, bm, bn, bk, threads, smem })
        })
        .collect()
}

/// What a head does to its product's logits (`Kern::logits_steps`): each entry's factor (fp32, on the device; 0: none), the multiplier and the soft-cap (0: none),
/// the correction's eight numbers (on the device; 0: none), the entries it never writes (from, to).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadSteps {
    pub chan: u64,
    pub mult: f32,
    pub cap: f32,
    pub fix: u64,
    pub masked: (i32, i32),
}

impl HeadSteps {
    /// Whether it changes no logit.
    pub fn none(&self) -> bool {
        self.chan == 0 && self.mult <= 0.0 && self.cap <= 0.0 && self.fix == 0 && self.masked.0 >= self.masked.1
    }
}

pub struct Kern {
    plain: Vec<Tile>,
    /// the small tile (64 x 64) for products a big tile leaves the GPU half idle with, and the same with fp32 sums out; the GPU's multiprocessors
    small: Tile,
    small_f32: Tile,
    /// the big tile with fp32 sums out; none where a block has too little shared memory for it (`smem64`)
    wide_f32: Option<Tile>,
    sms: u32,
    fused: Vec<Tile>,
    copy_row: crate::kt::copy_row,
    copy_rows: crate::kt::copy_rows,
    parts_rows: crate::kt::parts_rows,
    pub(crate) rows: RowKern,
    qk_norm_rope: crate::kt::qk_norm_rope,
    argmax: crate::kt::argmax_f32,
    /// What the blocks that share a row's argmax leave each other (`Kern::argmax_rows`), a row's largest so far (u64) for each multiprocessor, then the blocks that have ended (i32): zero between launches.
    argmax_parts: Buf,
    gather: crate::kt::gather_f32,
    widen: crate::kt::widen_bf16,
    /// The row a draw sees (`ProcGpu`), and its candidates made of it; a draw's total, bins and tokens of a row (`sampler::View`).
    proc_fill: crate::kt::proc_fill,
    proc_entries: crate::kt::proc_entries,
    lay_rows: crate::kt::lay_rows,
    topk: crate::kt::topk64_f32,
    /// The head's steps after its product, and a block of a prompt's logits' part of each row's figures (src/dynamic/score.rs).
    logits_steps: crate::kt::logits_steps_f32,
    logits_fold: crate::kt::logits_fold_f32,
    logits_add: crate::kt::logits_add_f32,
    draw_total: crate::kt::draw_total,
    draw_bins: crate::kt::draw_bins,
    draw_tokens: crate::kt::draw_tokens,
    draw_weight_sums: crate::kt::draw_weight_sums,
    draw_rows: crate::kt::draw_rows,
    guess_rows: crate::kt::guess_rows,
    check_guesses: crate::kt::check_guesses,
    kv12_rows: crate::kt::kv12_rows,
    row_tables: crate::kt::row_tables,
    swap_copy: crate::kt::swap_copy,
    /// None in a table made without it (a step is then not launched before the one before it is read); `load` always has it.
    step_ids: Option<crate::kt::step_ids>,
    kept_rows: crate::kt::kept_rows,
    row_chances: crate::kt::row_chances,
    expsum: crate::kt::expsum_f32,
    logsumexp: crate::kt::logsumexp_f32,
    read_stream: crate::kt::read_stream,
}

impl Kern {
    pub fn load(dev: &Dev) -> Result<Kern> {
        let small = tiles(dev, &[tile!(gemm3_64x64_b64_s3, 64, 64, 64, 128, 3), tile!(gemm3o_64x64_b64_s3, 64, 64, 64, 128, 3)])?;
        Ok(Kern {
            plain: tiles(dev, &PLAIN)?,
            small: small[0].clone(),
            small_f32: small[1].clone(),
            wide_f32: tiles(dev, &[tile!(gemm3o_128x256_b64_s2, 128, 256, 64, 256, 2)])?.pop(),
            sms: dev.sms.max(1) as u32,
            fused: tiles(dev, &FUSED)?,
            copy_row: dev.typed()?,
            copy_rows: dev.typed()?,
            parts_rows: dev.typed()?,
            rows: RowKern::load(dev)?,
            qk_norm_rope: dev.typed()?,
            argmax: dev.typed()?,
            argmax_parts: Buf::zeroed(12 * dev.sms.max(1) as usize)?,
            gather: dev.typed()?,
            widen: dev.typed()?,
            proc_fill: dev.typed()?,
            proc_entries: dev.typed()?,
            lay_rows: dev.typed()?,
            topk: dev.typed()?,
            logits_steps: dev.typed()?,
            logits_fold: dev.typed()?,
            logits_add: dev.typed()?,
            draw_total: dev.typed()?,
            draw_bins: dev.typed()?,
            draw_tokens: dev.typed()?,
            draw_weight_sums: dev.typed()?,
            draw_rows: dev.typed()?,
            guess_rows: dev.typed()?,
            check_guesses: dev.typed()?,
            kv12_rows: dev.typed()?,
            row_tables: dev.typed()?,
            swap_copy: dev.typed()?,
            // (kernels of every build of kernels/engine.cu: one that does not load is this load's error, not a table without it)
            step_ids: Some(dev.typed()?),
            kept_rows: dev.typed()?,
            row_chances: dev.typed()?,
            expsum: dev.typed()?,
            logsumexp: dev.typed()?,
            read_stream: dev.typed()?,
        })
    }

    /// The tile a dense product of `m` rows by `n` columns and `k` deep takes (an index for `gemm`): the 256x128 tile from 1,536 rows on; below, the 128x256 one (BK 64) for the widest products and
    /// the 128x128 one (BK 64) for the rest; as measured on an L4 at a dense model's shapes of hidden 4,096 (within 1.00 to 1.09 of cuBLAS's time at 1,024 and 3,500 rows). GLYD_ENGINE_TILE=name forces one.
    pub fn pick_tile(&self, m: usize, n: usize, k: usize) -> usize {
        if let Some(t) = crate::tune!("GLYD_ENGINE_TILE") {
            if let Some(i) = self.plain.iter().position(|x| x.name == t) {
                return i;
            }
        }
        let fits = |t: &Tile| n.is_multiple_of(t.bn as usize) && k.is_multiple_of(t.bk as usize);
        let want = if m >= 1536 {
            // (a long prompt: the big tile, or the smaller one where the big tile's last wave of blocks leaves the multiprocessors more idle: a block a multiprocessor, the work of a wave its tile's rows by columns;
            // the same sums either way. 128 x 128 for the 4,096-column products of a 2,000-token prompt on 80 multiprocessors: 7 waves of the smaller against 4 of the bigger, 6% of the pass)
            let (big, small) = ("gemm3_256x128_s3", "gemm3_128x128_s4");
            let cost = |name: &str| {
                self.plain.iter().find(|t| t.name == name && fits(t)).map(|t| {
                    let blocks = m.div_ceil(t.bm as usize) * (n / t.bn.max(1) as usize);
                    blocks.div_ceil(self.sms as usize) as u64 * t.bm as u64 * t.bn as u64
                })
            };
            match (cost(big), cost(small)) {
                (Some(b), Some(sm)) if sm * 100 < b * 97 => small,
                _ => big,
            }
        } else if n >= 16384 {
            "gemm3_128x256_b64_s2"
        } else {
            "gemm3_128x128_b64_s3"
        };
        self.plain.iter().position(|t| t.name == want && fits(t)).or_else(|| self.plain.iter().position(fits)).unwrap_or(0)
    }

    /// `gemm` with the tile `pick_tile` gives, or the small one (64 x 64) where that tile would leave the multiprocessors with fewer than two blocks each and the small one fits: the same sums either way (a
    /// block adds its k steps in the same order whatever its shape).
    ///
    /// # Safety
    /// As `gemm`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_fill(&self, s: Stream, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) -> Result<()> {
        let t = &self.plain[self.pick_tile(m as usize, n as usize, k as usize)];
        let blocks = (m as u32).div_ceil(t.bm) * (n as u32 / t.bn.max(1));
        if blocks < 2 * self.sms && (n as u32).is_multiple_of(self.small.bn) && (k as u32).is_multiple_of(self.small.bk) {
            return self.launch_tile(&self.small, s, x, w, y, m, n, k);
        }
        self.gemm(s, self.pick_tile(m as usize, n as usize, k as usize), x, w, y, m, n, k)
    }

    /// Y [m, n] fp32 = X [m, k] W^T (bf16 in, the sums as they are: a router's logits) on the small tile; n and k multiples of 64.
    ///
    /// # Safety
    /// As `gemm`, with Y [m, n] fp32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f32(&self, s: Stream, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) -> Result<()> {
        self.launch_tile(&self.small_f32, s, x, w, y, m, n, k)
    }

    /// `gemm_f32` of many rows by many columns: on the big tile, or on the small one where the big one does not fit or would leave the multiprocessors with fewer than two blocks each
    /// (`gemm_fill`'s rule; the same sums either way).
    ///
    /// # Safety
    /// As `gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f32_wide(&self, s: Stream, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) -> Result<()> {
        let big = self
            .wide_f32
            .as_ref()
            .filter(|t| (n as u32).is_multiple_of(t.bn) && (k as u32).is_multiple_of(t.bk) && (m as u32).div_ceil(t.bm) * (n as u32 / t.bn) >= 2 * self.sms);
        self.launch_tile(big.unwrap_or(&self.small_f32), s, x, w, y, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_tile(&self, t: &Tile, s: Stream, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) -> Result<()> {
        if !(n as u32).is_multiple_of(t.bn) || !(k as u32).is_multiple_of(t.bk) {
            return crate::ffi::err(format!("a product with {n} columns and {k} deep is not one the engine runs"));
        }
        let tiles = (m as u32).div_ceil(t.bm) * (n as u32 / t.bn);
        launch!(t.k, [tiles, 1, 1], [t.threads, 1, 1], smem t.smem, s; x, w, y, m, n, k)
    }

    /// Y [m, n] = X [m, k] W^T (bf16 in and out, fp32 sums), W [n, k] row-major: the engine's own product, as cuBLAS's for a decoded matrix. n a multiple of the tile's columns, k of its step.
    ///
    /// # Safety
    /// As `copy_row`: X [m, k], W [n, k] and Y [m, n] live.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(&self, s: Stream, tile: usize, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) -> Result<()> {
        let t = &self.plain[tile];
        if !(n as u32).is_multiple_of(t.bn) || !(k as u32).is_multiple_of(t.bk) {
            return crate::ffi::err(format!("a product with {n} columns and {k} deep is not one the engine runs"));
        }
        let tiles = (m as u32).div_ceil(t.bm) * (n as u32 / t.bn);
        launch!(t.k, [tiles, 1, 1], [t.threads, 1, 1], smem t.smem, s; x, w, y, m, n, k)
    }

    /// Y [m, n / 2] = silu(gate) * up of X [m, k] W^T, W [n, k] holding the gate rows first (n / 2) and the up rows after them: the product and `lists::SILU_GATE` in one kernel, the same bits.
    ///
    /// # Safety
    /// As `gemm`, with Y [m, n / 2].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_silu(&self, s: Stream, x: u64, w: u64, y: u64, m: i32, n: i32, k: i32) -> Result<()> {
        let want = match crate::tune!("GLYD_ENGINE_TILE") {
            Some(t) if self.fused.iter().any(|x| x.name == t) => t,
            _ if m >= 1536 => {
                // (a long prompt: of the two tiles of the same size, the one that leaves the multiprocessors less idle in the last wave of blocks: a block a multiprocessor, the same sums either way)
                let (a, b) = ("gemm3f_256x128_s3", "gemm3f_128x256_b64_s2");
                let waves = |name: &str| {
                    self.fused
                        .iter()
                        .find(|t| t.name == name && (n as u32).is_multiple_of(t.bn) && (k as u32).is_multiple_of(t.bk))
                        .map(|t| (m as usize).div_ceil(t.bm as usize).saturating_mul(n as usize / t.bn as usize).div_ceil(self.sms as usize))
                };
                match (waves(a), waves(b)) {
                    (Some(wa), Some(wb)) if wb < wa => b,
                    _ => a,
                }
                .to_string()
            }
            _ => "gemm3f_128x256_b64_s2".to_string(),
        };
        let fits = |t: &Tile| (n as u32).is_multiple_of(t.bn) && (k as u32).is_multiple_of(t.bk);
        let Some(t) = self.fused.iter().find(|t| t.name == want && fits(t)).or_else(|| self.fused.iter().find(|t| fits(t))) else {
            return crate::ffi::err(format!("a fused product with {n} columns and {k} deep is not one the engine runs"));
        };
        let tiles = (m as u32).div_ceil(t.bm) * (n as u32 / t.bn);
        launch!(t.k, [tiles, 1, 1], [t.threads, 1, 1], smem t.smem, s; x, w, y, m, n, k)
    }

    /// dst [n, w] (rows ds apart) = n rows of w values of src (rows ss apart): a prompt's part of a fused product's rows copied out (`Op::Parts`).
    ///
    /// # Safety
    /// Live device buffers of those sizes, on stream `s`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn parts_rows(&self, s: Stream, src: u64, ss: usize, dst: u64, ds: usize, w: usize, n: usize) -> Result<()> {
        launch!(self.parts_rows, [((n * w) as u32).div_ceil(256), 1, 1], [256, 1, 1], s; src, ss as i64, dst, ds as i64, w as i32, n as i32)
    }

    /// For each of the `n` pairs (dst row, src row) at `pairs` (int32 x 2): row `dst` of dst [., k] = row `src` of src [., k]. k a multiple of 8. (The rows a draft head's passes go on from.)
    ///
    /// # Safety
    /// As `copy_row`.
    pub unsafe fn copy_rows(&self, s: Stream, src: u64, pairs: u64, n: i32, k: i32, dst: u64) -> Result<()> {
        if k % 8 != 0 {
            return crate::ffi::err(format!("rows of {k} elements: not supported"));
        }
        if n == 0 {
            return Ok(());
        }
        launch!(self.copy_rows, [n as u32, 1, 1], [256, 1, 1], s; src, pairs, k, dst)
    }

    /// dst [k] = row `row` of src [., k].
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernel reads and writes (the kernels' comments in engine.cu).
    pub unsafe fn copy_row(&self, s: Stream, src: u64, row: i32, k: i32, dst: u64) -> Result<()> {
        launch!(self.copy_row, [(k as u32).div_ceil(256), 1, 1], [256, 1, 1], s; src, row, k, dst)
    }

    /// out [rows, k] = rmsnorm(x) * w.
    ///
    /// # Safety
    /// As `copy_row`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm(&self, s: Stream, x: u64, w: u64, out: u64, rows: u32, k: i32, eps: f32) -> Result<()> {
        self.rows.run(s, &Rows::norm(lists::NORM, (x, k), w, (out, k), rows, k, eps))
    }

    /// x += y (bf16), then out = rmsnorm(x) * w.
    ///
    /// # Safety
    /// As `copy_row`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_add(&self, s: Stream, x: u64, y: u64, w: u64, out: u64, rows: u32, k: i32, eps: f32) -> Result<()> {
        self.rows.run(s, &Rows::add_norm(lists::ADD_NORM, x, y, w, out, rows, k, eps))
    }

    /// Query and key heads of m qkv rows: norm and rotary embedding. `kcheck` alone launches it (against torch's, tools/kcheck.py): no engine path has since the
    /// attention became the layer kind's operation (src/dynamic/attn.rs, whose kernels norm and turn the heads themselves).
    ///
    /// # Safety
    /// As `copy_row`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_norm_rope(
        &self,
        s: Stream,
        qkv: u64,
        stride: i32,
        qw: u64,
        kw: u64,
        cos: u64,
        sin: u64,
        pos: u64,
        qo: u64,
        ko: u64,
        m: u32,
        nq: i32,
        nk: i32,
        eps: f32,
    ) -> Result<()> {
        launch!(self.qk_norm_rope, [m, (nq + nk) as u32, 1], [64, 1, 1], s; qkv, stride, qw, kw, cos, sin, pos, qo, ko, nq, nk, eps)
    }

    /// out [rows, inter] = silu(gate) * up of gu [rows, 2 inter].
    ///
    /// # Safety
    /// As `copy_row`.
    pub unsafe fn silu_mul(&self, s: Stream, gu: u64, out: u64, rows: u32, inter: i32) -> Result<()> {
        if inter % 8 != 0 {
            return crate::ffi::err(format!("intermediate size {inter}: not supported"));
        }
        self.rows.run(s, &Rows::gate(lists::SILU_GATE, gu, out, rows, inter))
    }

    /// The first largest of v logits: its index into `token` (int32) and its value into `value` (f32).
    ///
    /// # Safety
    /// As `copy_row`.
    pub unsafe fn argmax(&self, s: Stream, logits: u64, v: i32, token: u64, value: u64) -> Result<()> {
        self.argmax_rows(s, logits, v, 1, token, value)
    }

    /// The first largest of each of `rows` rows of v logits: row r's index into `token`[r] (int32) and its value into `value`[r] (f32).
    ///
    /// # Safety
    /// As `copy_row`.
    pub unsafe fn argmax_rows(&self, s: Stream, logits: u64, v: i32, rows: u32, token: u64, value: u64) -> Result<()> {
        if v % 8 != 0 {
            return crate::ffi::err(format!("vocabulary {v}: not supported"));
        }
        // (as many blocks a row as the GPU has multiprocessors for. A block's 1,024 threads read 4 entries each in one go, so a row is handed out 4,096 entries in turn, and to no more
        // blocks than it has turns; that size follows from the launch, no other was timed. A row is shared at all because whole steps on an L4 and an RTX 4080 SUPER took longer where one
        // block read it as floats than where it read 16-bit values)
        let parts = (self.sms / rows.max(1)).clamp(1, (v as u32 / 4096).max(1));
        let (most, ended) = (self.argmax_parts.ptr, self.argmax_parts.ptr + 8 * self.sms as u64);
        launch!(self.argmax, [rows, parts, 1], [1024, 1, 1], s; logits, v, token, value, most, ended)
    }

    /// The `TOPK` largest of each of `rows` rows of v logits, largest first (equal values by the smaller index first), as the host's sampler orders its candidates: row r's token indices into `tok`[r * TOPK ..] (int32) and
    /// their values into `val`[r * TOPK ..] (f32).
    ///
    /// # Safety
    /// As `copy_row`.
    pub unsafe fn topk_rows(&self, s: Stream, logits: u64, v: i32, rows: u32, tok: u64, val: u64) -> Result<()> {
        self.topk_into(s, logits, v as usize, rows as usize, 0, tok, val)
    }

    /// Row `row`'s (`v` logits at `logits`) values at the `n` tokens `idx` (int, each below v) into `out` (f32).
    ///
    /// # Safety
    /// As `copy_row`; `idx` holds n ints below v and `out` room for n f32.
    /// The 12-bit pages' slots (int64 [n]), lengths and windows' first tokens (int32 [n s]) of n rows at positions `pos` (int32 [n]) through block table `tab.0` (0: none; row r's
    /// at tab.0 + r tab.1 entries), as the kv12_rows kernel says.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn kv12_rows(
        &self,
        s: Stream,
        pos: u64,
        n: usize,
        tab: (u64, usize),
        window: usize,
        parts: usize,
        slots: u64,
        lens: u64,
        first: u64,
    ) -> Result<()> {
        launch!(self.kv12_rows, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], s; pos, n as i32, tab.0, tab.1 as i64, window as i32, parts as i32, slots, lens, first)
    }

    /// The block tables of a pass's `n` decode rows (the row_tables kernel): row r's sequence's (row `slot[r]` of `tabs`, `t` entries a row) to rows r dup .. r dup + dup - 1 of
    /// `out`, the entries its position `pos[r]` reads in a window of `window` tokens (0: none). A row whose slot or position is negative (padding) is left as it is.
    ///
    /// # Safety
    /// `tabs` holds every slot's t entries, `slot` and `pos` n int32 each, `out` n dup t int32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn row_tables(&self, s: Stream, tabs: u64, t: usize, slot: u64, pos: u64, n: usize, window: usize, dup: usize, out: u64) -> Result<()> {
        let x = (t as u32).div_ceil(256).clamp(1, 8);
        launch!(self.row_tables, [x, n as u32, 1], [256, 1, 1], s; tabs, t as i64, slot, pos, n as i32, window as i32, dup as i32, out)
    }

    /// The `n` copies listed at `items` (three u64 a copy: source, destination, bytes, a multiple of 16 with both ends 16-byte aligned), by `blocks` blocks of 256 threads: a swap's
    /// (src/dynamic/swap.rs), whose host side is pinned memory mapped into the device's addresses.
    ///
    /// # Safety
    /// `items` and every range it lists are live for the kernel's run, device memory or mapped pinned host memory, and no two destinations overlap.
    pub unsafe fn swap_copy(&self, s: Stream, items: u64, n: usize, blocks: u32) -> Result<()> {
        launch!(self.swap_copy, [blocks.max(1), 1, 1], [256, 1, 1], s; items, n as i32)
    }

    /// ids [n] (int64) = src[i] where that is a token, else tok[-1 - src[i]]: a step's token ids, those the step before chose read where it left them (`step_ids`); the same
    /// as int32 into ids32 where it is not 0.
    ///
    /// # Safety
    /// src, ids and ids32 (where not 0) hold n entries on the device; tok every row a negative src names.
    pub unsafe fn step_ids(&self, s: Stream, src: u64, tok: u64, ids: u64, ids32: u64, n: usize) -> Result<()> {
        let Some(k) = &self.step_ids else { return crate::ffi::err("these kernels have no step_ids") };
        if n == 0 {
            return Ok(());
        }
        launch!(k, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], s; src, tok, ids, ids32, n as i32)
    }

    /// The row each of `n` sequences keeps last of a step whose rows carry guesses (the kept_rows kernel): `seqs` three int32 a sequence (its first row, its rows, the first one's position), `given` the token
    /// each row was run with, `tok` the one chosen after it. Into `out`, in lists of `cap` int32: two of the pairs (its place, the row), one of the rows as `step_ids` reads them, `places` of positions.
    ///
    /// # Safety
    /// `seqs` holds n sequences whose rows `given` and `tok` hold, `out` 3 + `places` lists of `cap`, n at most `cap`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn kept_rows(&self, s: Stream, seqs: u64, given: u64, tok: u64, n: usize, cap: usize, places: usize, out: u64) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        launch!(self.kept_rows, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], s; seqs, given, tok, n as i32, cap as i32, places as i32, out)
    }

    /// The chance of the token chosen at each of the `n` rows that `src` names as `step_ids` reads them, into `out` (f32): 1 over the row's sum (f64) in `sums` (`exp_sum_rows` at temperature 1, of the
    /// row's largest, which is the token).
    ///
    /// # Safety
    /// `src` and `out` hold n entries on the device, `sums` every row `src` names.
    pub unsafe fn row_chances(&self, s: Stream, src: u64, sums: u64, n: usize, out: u64) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        launch!(self.row_chances, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], s; src, sums, n as i32, out)
    }

    /// Whether the kernels have `step_ids`.
    pub fn has_step_ids(&self) -> bool {
        self.step_ids.is_some()
    }

    /// The entries `idx` (n tokens, int32) of the row of logits at `row`, into `out` (f32).
    ///
    /// # Safety
    /// As `copy_row`; every token is one of the row's, or of the rows that follow it where they were made together.
    pub unsafe fn gather_row(&self, s: Stream, row: u64, idx: u64, n: usize, out: u64) -> Result<()> {
        launch!(self.gather, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], s; row, idx, n as i32, out)
    }

    /// Rows of W (`rows` rows of `v` floats at `w`) from the step's `logits`: row r from logits row `src`[r] (int32 on the device), each token's logit where row r's mask (`words`
    /// u32 a row at `mask`: the first nonzero where the row has one, then token t's bit in word 1 + t / 32) allows it, else -inf (`proc_fill`).
    ///
    /// # Safety
    /// As `copy_row`; `src` and `mask` hold `rows` rows, `w` room for them, every row `src` names one of `logits`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn proc_fill(&self, s: Stream, logits: u64, v: usize, src: u64, mask: u64, words: usize, w: u64, rows: usize) -> Result<()> {
        if !v.is_multiple_of(8) || rows == 0 {
            return crate::ffi::err(format!("the rows a draw sees: a vocabulary of {v}, {rows} rows: not supported"));
        }
        launch!(self.proc_fill, [(v as u32 / 8).div_ceil(256), rows as u32, 1], [256, 1, 1], s; logits, v as i32, src, mask, words as i32, w)
    }

    /// The `n` changed tokens' logits into W after `proc_fill` (`proc_entries`): entry i (token, W's row, flags, said: int32 x4) at `ent`, its bias at `bias`, each W row's (repetition,
    /// presence, frequency, -) at `scal`.
    ///
    /// # Safety
    /// As `proc_fill`; `ent` and `bias` hold n entries, each token below v and each row one of W's, a token once a row.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn proc_entries(
        &self,
        s: Stream,
        logits: u64,
        v: usize,
        src: u64,
        mask: u64,
        words: usize,
        ent: u64,
        bias: u64,
        n: usize,
        scal: u64,
        w: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        launch!(self.proc_entries, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], s; logits, v as i32, src, mask, words as i32, ent, bias, n as i32, scal, w)
    }

    /// The changes of `n` rows put on the rows of `logits` they are for (`lay_rows`; `LaidRows` writes their lists), with each such row's largest value and its token at its place in `maxv` (f32) and
    /// `tok` (int32).
    ///
    /// # Safety
    /// As `proc_fill`; the lists hold `n` rows' changes as the kernel reads them, each entry's token below `v`; `logits`, `maxv` and `tok` hold every row `src` names, no two the same.
    unsafe fn lay_rows(&self, s: Stream, (logits, v): (u64, usize), n: usize, at: &LaidAt, words: usize, (maxv, tok): (u64, u64)) -> Result<()> {
        if !v.is_multiple_of(8) || n == 0 {
            return crate::ffi::err(format!("the changes of {n} rows of {v} logits: not supported"));
        }
        launch!(self.lay_rows, [n as u32, 1, 1], [1024, 1, 1], s; logits, v as i32, at.src, at.from, at.mask, words as i32, at.ent, at.bias, at.scal, maxv, tok)
    }

    /// `topk_rows` of `rows` rows of `v` at `w` (the logits, or W): row r's TOPK into `tok` and `val` at row `dst`[r] (int32 on the device; 0: r).
    ///
    /// # Safety
    /// As `copy_row`; `dst` holds `rows` rows and `tok` and `val` TOPK for every row it names.
    pub unsafe fn topk_into(&self, s: Stream, w: u64, v: usize, rows: usize, dst: u64, tok: u64, val: u64) -> Result<()> {
        if !v.is_multiple_of(8) || v < TOPK || rows == 0 {
            return crate::ffi::err(format!("the candidates of {rows} rows of a vocabulary of {v}: not supported"));
        }
        launch!(self.topk, [rows as u32, 1, 1], [1024, 1, 1], s; w, v as i32, dst, tok, val)
    }

    /// A rounded product's `n` values at `y` (bf16) widened into the logits' floats at `x` (kernels/engine.cu `widen_bf16`).
    ///
    /// # Safety
    /// As `copy_row`; both on 16 bytes, `n` a multiple of 8.
    pub unsafe fn widen(&self, s: Stream, y: u64, n: usize, x: u64) -> Result<()> {
        launch!(self.widen, [(n as u32).div_ceil(2048).min(4096), 1, 1], [256, 1, 1], s; y, n as i64, x)
    }

    /// The head's steps after its product on `n` rows of `b` logits at `x`, the vocabulary's entries from `v0` on (kernels/engine.cu `logits_steps_f32`).
    ///
    /// # Safety
    /// As `copy_row`; `st.chan` holds the vocabulary's factors and `st.fix` eight numbers, where they are not 0.
    pub unsafe fn logits_steps(&self, s: Stream, x: u64, n: usize, b: usize, v0: usize, st: &HeadSteps) -> Result<()> {
        let (m0, m1) = st.masked;
        launch!(self.logits_steps, [((n * b) as u32).div_ceil(256).min(4096), 1, 1], [256, 1, 1], s; x, n as i32, b as i32, v0 as i32, st.chan, st.mult, st.cap, st.fix, m0, m1)
    }

    /// `n` values at `x` plus those at `y`, floats, into `x`: a drafting head's second matrix's output on the logits of its first (kernels/engine.cu `logits_add_f32`).
    ///
    /// # Safety
    /// As `copy_row`.
    pub unsafe fn logits_add(&self, s: Stream, x: u64, y: u64, n: usize) -> Result<()> {
        launch!(self.logits_add, [(n as u32).div_ceil(256).min(4096), 1, 1], [256, 1, 1], s; x, y, n as i32)
    }

    /// The part of `n` rows' figures that `b` logits a row at `x` add, the vocabulary's entries from `v0` on, whose largest are at `top` (`topk_into`'s tokens and values): into the
    /// figures `into` of the blocks before (the largest's tokens and values, the sums of exponentials, the logit of each row's token at `next`; kernels/engine.cu `logits_fold_f32`).
    ///
    /// # Safety
    /// As `copy_row`; every room holds `n` rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn logits_fold(&self, s: Stream, x: u64, n: usize, b: usize, v0: usize, next: u64, top: [u64; 2], into: [u64; 4]) -> Result<()> {
        if !b.is_multiple_of(8) || b < TOPK || n == 0 {
            return crate::ffi::err(format!("the figures of {n} rows of {b} logits: not supported"));
        }
        let ([tok, val], [ctok, cval, sum, own]) = (top, into);
        launch!(self.logits_fold, [n as u32, 1, 1], [1024, 1, 1], s; x, b as i32, v0 as i32, next, tok, val, ctok, cval, sum, own)
    }

    /// A draw's total (`sampler::View::total`) of each of `rows` rows of `v` floats (logits, or W) at `rows_at`: row r's sum of its tokens' weights about `maxv`[r]
    /// (f32, its largest) at `temperature` into `out`[r] (u64).
    ///
    /// # Safety
    /// As `copy_row`; `maxv` and `out` hold `rows` values.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_total(&self, s: Stream, rows_at: u64, v: usize, rows: u32, maxv: u64, temperature: f32, out: u64) -> Result<()> {
        launch!(self.draw_total, [rows, 1, 1], [1024, 1, 1], s; rows_at, v as i32, maxv, temperature, out)
    }

    /// The draws of a step's head rows made on the GPU (`sampler::Draw`): draw i of the `n` at `draws` from row `draw.row` of the logits (`v` a row), whose largest is
    /// `maxv`[row] (f32), its token into `tok`[row] (int32), which holds the largest logit's (the head's own).
    ///
    /// # Safety
    /// As `copy_row`; `draws` holds `n` of them, each row one that `logits`, `maxv` and `tok` hold, and no two of one row.
    pub unsafe fn draw_rows(&self, s: Stream, logits: u64, v: usize, draws: u64, n: usize, (maxv, tok): (u64, u64), cuts: u64) -> Result<()> {
        if !v.is_multiple_of(8) || n == 0 {
            return crate::ffi::err(format!("the draws of {n} rows of {v} logits: not supported"));
        }
        launch!(self.draw_rows, [n as u32, 1, 1], [1024, 1, 1], s; logits, v as i32, draws, maxv, tok, cuts)
    }

    /// The guesses at `n` of the rows whose draws `draw_rows` made last (`draws`, and its `cuts`) checked by what they were drawn from, behind those draws (the check_guesses kernel): each row's token is then
    /// its guess, or is drawn from what the row has over what the guess was drawn from. `checks`: a `sampler::GuessCheck` each; `lists`: the `sampler::GuessList` they name.
    ///
    /// # Safety
    /// As `draw_rows`, whose lists these are; `checks` holds n, each of a draw and a list that are there.
    pub unsafe fn check_guesses(
        &self,
        s: Stream,
        (logits, v): (u64, usize),
        (draws, cuts): (u64, u64),
        (checks, lists): (u64, u64),
        n: usize,
        (maxv, tok): (u64, u64),
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if v > CHECKED_ROW {
            return err(format!("guesses checked by a row of {v} logits, where the kernel reads {CHECKED_ROW}"));
        }
        launch!(self.check_guesses, [n as u32, 1, 1], [1024, 1, 1], s; logits, v as i32, draws, cuts, checks, lists, maxv, tok)
    }

    /// The guesses of `n` sequences drawn behind a pass of a drafter (the guess_rows kernel): each at the row that `src` names as `step_ids` reads it (0: sequence i's is row i), among the row's candidates
    /// `cand` and `val` (`topk_rows`), by its ask (`asks`, a `sampler::GuessAsk` each) with the number in `points` that is for the token `guess` + 2 after its position in `pos` (0: for its first number's).
    /// Into `tok`, in the place of the row's largest, and `sums` (f64; 0: not kept) 1 over the guess's share of what it was drawn from; and what that was into `lists` (a `sampler::GuessList` each; 0: none),
    /// at the place that the ask names.
    ///
    /// # Safety
    /// The lists hold n sequences on the device and the numbers their asks name; `cand` and `val` `TOPK` for every row named, `tok` and `sums` a value.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn guess_rows(
        &self,
        s: Stream,
        (cand, val): (u64, u64),
        src: u64,
        (asks, points): (u64, u64),
        (pos, guess): (u64, usize),
        n: usize,
        (tok, sums): (u64, u64),
        lists: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        launch!(self.guess_rows, [n as u32, 1, 1], [TOPK as u32, 1, 1], s; cand, val, src, asks, points, pos, guess as i32, tok, sums, lists)
    }

    /// A query's bins of the row of `v` at `row` (floats: logits, or W's), into `out` (`DRAW_BINS_BYTES`: 256 counts, u32, then 256 weights, least and greatest keys, u64).
    ///
    /// # Safety
    /// As `copy_row`; `out` holds DRAW_BINS_BYTES.
    pub unsafe fn draw_bins(&self, s: Stream, row: u64, v: usize, q: &Query, out: u64) -> Result<()> {
        let (mx, t, lo, hi, qmin, shift) = (q.max, q.temperature, q.lo, q.hi, q.floor, q.shift as i32);
        launch!(self.draw_bins, [1, 1, 1], [1024, 1, 1], s; row, v as i32, mx, t, lo, hi, qmin, shift, out)
    }

    /// A query's tokens of the row of `v` at `row` (floats: logits, or W's): at most `cap`, token (int32) and logit (f32) into `tok` and `val`, how many there are into `n`
    /// (u32, zeroed here).
    ///
    /// # Safety
    /// As `copy_row`; `tok` and `val` hold `cap` values.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_tokens(&self, s: Stream, row: u64, v: usize, q: &Query, cap: usize, n: u64, tok: u64, val: u64) -> Result<()> {
        crate::dev::memset_async(n, 0, 4, s)?;
        let (mx, t, lo, hi, qmin, c) = (q.max, q.temperature, q.lo, q.hi, q.floor, cap as i32);
        let blocks = (v as u32).div_ceil(256).min(1024);
        launch!(self.draw_tokens, [blocks, 1, 1], [256, 1, 1], s; row, v as i32, mx, t, lo, hi, qmin, c, n, tok, val)
    }

    /// Every float from -0 to -32 weighed on the GPU (`draw_weight_sums`): the sum of the weights and of each times its float's bits, mod 2^64, into `out` (two u64, zeroed here).
    ///
    /// # Safety
    /// `out` holds two u64 on the stream's device.
    pub unsafe fn draw_weight_sums(&self, s: Stream, out: u64) -> Result<()> {
        crate::dev::memset_async(out, 0, 16, s)?;
        launch!(self.draw_weight_sums, [1024, 1, 1], [256, 1, 1], s; out)
    }

    /// The sum over each of `rows` rows of v logits of exp((x - max) / temperature), the normalizer of a top-p cut over the row's largest logits: row r's into `out`[r] (f64). `maxv`[r] (f32): the row's largest, as `argmax_rows` leaves it.
    /// The exponents are formed in fp32 as the host's sampler forms them; `topkcheck` holds the sum within 2e-6 of the one in fp64.
    ///
    /// # Safety
    /// As `copy_row`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exp_sum_rows(&self, s: Stream, logits: u64, v: i32, rows: u32, maxv: u64, temperature: f32, out: u64) -> Result<()> {
        if v % 8 != 0 {
            return crate::ffi::err(format!("vocabulary {v}: not supported"));
        }
        launch!(self.expsum, [rows, 1, 1], [1024, 1, 1], s; logits, v, maxv, temperature, out)
    }

    /// The log-sum-exp of v logits given their maximum, into `lse` (f32).
    ///
    /// # Safety
    /// As `copy_row`.
    pub unsafe fn logsumexp(&self, s: Stream, logits: u64, v: i32, maxv: f32, lse: u64) -> Result<()> {
        launch!(self.logsumexp, [1, 1, 1], [1024, 1, 1], s; logits, v, maxv, lse)
    }

    /// A streaming read of `n` 16-byte words at `p` (the memory bandwidth a read-only kernel gets); `out` is one u32.
    ///
    /// # Safety
    /// As `copy_row`; `p` holds 16 n bytes.
    pub unsafe fn read_stream(&self, s: Stream, p: u64, n: u64, out: u64, blocks: u32) -> Result<()> {
        launch!(self.read_stream, [blocks, 1, 1], [256, 1, 1], s; p, n, out)
    }
}

/// Row `row`'s TOPK candidates (token, logit) from the pinned bytes at `p`: the token indices (int32) from byte `tok` on and the logits (f32) from byte `val` on, each row's TOPK after the row before's.
///
/// # Safety
/// `p` holds TOPK (row + 1) tokens at `tok` and as many logits at `val`, aligned for 4-byte reads.
pub(crate) unsafe fn read_candidates(p: *const u8, tok: usize, val: usize, row: usize) -> Vec<(u32, f32)> {
    (0..TOPK).map(|j| (*(p.add(tok + 4 * (row * TOPK + j)) as *const i32) as u32, *(p.add(val + 4 * (row * TOPK + j)) as *const f32))).collect()
}

/// The rows a step's draws see, made on the GPU (`Sampler::proc`, `Resolved`): for each sampled row whose request changes it (penalties, a bias, tokens taken out), the model's row with
/// the changes put on it, in floats (W, a row of the vocabulary each: `proc_fill`, `proc_entries`), and its candidates made of it (`topk64_f32`) at the row's place among the step's,
/// over the model's own; its sums and buckets are made of W by the caller (`row_of`). The rows' masks, changed tokens and penalties go up in one copy from pinned memory; nothing of
/// the row comes back but its candidates.
pub struct ProcGpu {
    vocab: usize,
    /// A row's mask words: its flag and its V / 32 words of bits.
    words: usize,
    /// W, `rows` rows of the vocabulary's floats.
    w: Buf,
    rows: usize,
    /// The rows' inputs on the device and in pinned memory (u32 words): the head rows, the penalties, the masks, the entries and their biases.
    input: Buf,
    stage: Option<Pinned>,
    /// The head rows the last `queue` made W's rows for, in W's order.
    made: Vec<usize>,
}

/// Where `ProcGpu`'s inputs are, in u32 words, for `n` rows of `words` mask words and `ents` entries: the penalties, the masks, the entries (four words each, 16-byte aligned) and
/// the biases; and the words in all. The head rows are first.
fn proc_layout(n: usize, words: usize, ents: usize) -> (usize, usize, usize, usize, usize) {
    let scal = n.next_multiple_of(4);
    let mask = scal + 4 * n;
    let ent = (mask + words * n).next_multiple_of(4);
    let bias = ent + 4 * ents;
    (scal, mask, ent, bias, bias + ents.max(1))
}

impl ProcGpu {
    pub fn new(vocab: usize) -> ProcGpu {
        ProcGpu { vocab, words: 1 + vocab.div_ceil(32), w: Buf::none(), rows: 0, input: Buf::none(), stage: None, made: Vec::new() }
    }

    /// Room for W's rows of `rows` head rows (`plan::draw_rows_bytes`), made where it has less.
    pub fn reserve(&mut self, rows: usize) -> Result<()> {
        if self.rows < rows {
            self.w = Buf::none();
            self.w = Buf::new(crate::plan::draw_rows_bytes(self.vocab, rows) as usize)?;
            self.rows = rows;
        }
        Ok(())
    }

    /// The bytes of W.
    #[cfg(feature = "dev")]
    pub fn bytes(&self) -> usize {
        self.w.bytes
    }

    /// Whether the kernels take the vocabulary (a multiple of 8, at least TOPK).
    pub fn can(&self) -> bool {
        self.vocab.is_multiple_of(8) && self.vocab >= TOPK
    }

    /// For `rows` (a head row of the step and its `Resolved`): W made of the step's `logits` and the rows' candidates made of W into `tok` and `val` at each head row's place (TOPK a row),
    /// queued on the stream. The room is made first (none is queued where it cannot be had: the caller's candidates are then the model's rows' own).
    ///
    /// # Safety
    /// `logits` holds the head rows named (the vocabulary's floats each), `tok` and `val` TOPK for each, all live and on the engine's stream; the stream has run every copy the last call
    /// queued (its pinned bytes are free), and no work it queued that reads W is still to run.
    pub unsafe fn queue(&mut self, kern: &Kern, dev: &Dev, rows: &[(usize, &Resolved)], logits: u64, tok: u64, val: u64) -> Result<()> {
        let (v, n) = (self.vocab, rows.len());
        self.made.clear();
        if n == 0 {
            return Ok(());
        }
        if !self.can() {
            return crate::ffi::err(format!("the rows a draw sees: a vocabulary of {v}: not supported"));
        }
        let ents: usize = rows.iter().map(|r| r.1.entries.len()).sum();
        let (o_scal, o_mask, o_ent, o_bias, total) = proc_layout(n, self.words, ents);
        self.reserve(n)?;
        if self.input.bytes < 4 * total || self.stage.is_none() {
            (self.input, self.stage) = (Buf::none(), None);
            self.input = Buf::new(4 * total)?;
            self.stage = Some(Pinned::new(4 * total)?);
        }
        let stage = self.stage.as_mut().expect("made above");
        let host = stage.ptr;
        let st = &mut stage.as_slice_mut::<u32>()[..total];
        let mut k = 0;
        for (i, &(head, r)) in rows.iter().enumerate() {
            st[i] = head as u32;
            st[o_scal + 4 * i..o_scal + 4 * i + 4].copy_from_slice(&[r.repetition.to_bits(), r.presence.to_bits(), r.frequency.to_bits(), 0]);
            let m = &mut st[o_mask + i * self.words..o_mask + (i + 1) * self.words];
            match &r.words {
                Some(w) if w.len() == self.words - 1 => {
                    m[0] = 1;
                    m[1..].copy_from_slice(w);
                }
                Some(_) => return crate::ffi::err("a row's mask not of the vocabulary"),
                None => m[0] = 0,
            }
            for e in &r.entries {
                let flags = e.bias.is_some() as u32 | (e.seen as u32) << 1 | (e.rescue as u32) << 2;
                st[o_ent + 4 * k..o_ent + 4 * k + 4].copy_from_slice(&[e.token, i as u32, flags, e.said]);
                st[o_bias + k] = e.bias.unwrap_or(0.0).to_bits();
                k += 1;
            }
        }
        let (s, inp) = (dev.stream, self.input.ptr);
        copy_h2d_async(inp, host as *const _, 4 * total, s)?;
        let at = |o: usize| inp + 4 * o as u64;
        kern.proc_fill(s, logits, v, inp, at(o_mask), self.words, self.w.ptr, n)?;
        kern.proc_entries(s, logits, v, inp, at(o_mask), self.words, at(o_ent), at(o_bias), ents, at(o_scal), self.w.ptr)?;
        kern.topk_into(s, self.w.ptr, v, n, inp, tok, val)?;
        self.made = rows.iter().map(|r| r.0).collect();
        Ok(())
    }

    /// W's row (its device address) for head row `head`, where the last `queue` made one.
    pub fn row_of(&self, head: usize) -> Option<u64> {
        self.made.iter().position(|&h| h == head).map(|i| self.w.ptr + (4 * self.vocab * i) as u64)
    }

    /// The head rows the last `queue` made W's rows for.
    pub fn made(&self) -> &[usize] {
        &self.made
    }
}

/// Where the lists of the changed rows are on the GPU, as `lay_rows` takes them: the head rows, where each one's entries begin (and the last one's end), the masks, the entries with their biases, and
/// the penalties.
struct LaidAt {
    src: u64,
    from: u64,
    mask: u64,
    ent: u64,
    bias: u64,
    scal: u64,
}

/// Where `LaidRows` writes them, in u32 words from the start, for `n` rows of `words` mask words and `ents` entries in all, the penalties and the entries on 16 bytes; and the words in all.
fn laid_layout(n: usize, words: usize, ents: usize) -> ([usize; 6], usize) {
    let from = n;
    let scal = (from + n + 1).next_multiple_of(4);
    let mask = scal + 4 * n;
    let ent = (mask + words * n).next_multiple_of(4);
    let bias = ent + 4 * ents;
    ([0, from, mask, ent, bias, scal], bias + ents)
}

/// What requests change put on the head rows of a step on the GPU, for the tokens that the step chooses itself (`Kern::lay_rows`; `sched::ModelStep::lay`, `choose`). `ProcGpu` makes such rows beside the
/// step's own, for a draw that the host makes and that may ask for the model's row too; here nobody asks for that one any more, so the row itself is changed and no room for a second is taken.
pub struct LaidRows {
    vocab: usize,
    /// A row's mask words: its flag and its V / 32 words of bits.
    words: usize,
    /// The rows' lists (`laid_layout`), on the device and in pinned memory.
    input: Buf,
    stage: Option<Pinned>,
}

/// The entries a row that `LaidRows::reserve` makes room for: a reply's own tokens under a penalty, before the room has to grow.
const LAID_ENTRIES: usize = 256;

impl LaidRows {
    pub fn new(vocab: usize) -> LaidRows {
        LaidRows { vocab, words: 1 + vocab.div_ceil(32), input: Buf::none(), stage: None }
    }

    /// Room for the changes of `rows` rows, so that a request finds it made.
    pub fn reserve(&mut self, rows: usize) -> Result<()> {
        self.room(laid_layout(rows, self.words, LAID_ENTRIES * rows).1)
    }

    fn room(&mut self, words: usize) -> Result<()> {
        if self.input.bytes < 4 * words || self.stage.is_none() {
            (self.input, self.stage) = (Buf::none(), None);
            self.input = Buf::new(4 * words)?;
            self.stage = Some(Pinned::new(4 * words)?);
        }
        Ok(())
    }

    /// The changes `rows` (a head row of the step, and what is put on it) queued on the stream: each of those rows of `logits` is then the row its request's draw sees, and its largest and that one's
    /// token are at its place in `maxv` and `tok`.
    ///
    /// # Safety
    /// `logits` (the vocabulary's floats a row), `maxv` and `tok` hold the head rows named, each once, all live and on the engine's stream; the stream has run what the last call queued.
    pub unsafe fn queue(&mut self, kern: &Kern, dev: &Dev, rows: &[(usize, &Resolved)], logits: u64, (maxv, tok): (u64, u64)) -> Result<()> {
        let (n, words) = (rows.len(), self.words);
        if n == 0 {
            return Ok(());
        }
        let ents: usize = rows.iter().map(|r| r.1.entries.len()).sum();
        let ([src, from, mask, ent, bias, scal], total) = laid_layout(n, words, ents);
        self.room(total)?;
        let stage = self.stage.as_mut().expect("made above");
        let host = stage.ptr;
        laid_words(&mut stage.as_slice_mut::<u32>()[..total], rows, words)?;
        let (s, inp) = (dev.stream, self.input.ptr);
        copy_h2d_async(inp, host as *const _, 4 * total, s)?;
        let at = |o: usize| inp + 4 * o as u64;
        let lists = LaidAt { src: at(src), from: at(from), mask: at(mask), ent: at(ent), bias: at(bias), scal: at(scal) };
        kern.lay_rows(s, (logits, self.vocab), n, &lists, words, (maxv, tok))
    }
}

/// `LaidRows`' lists of `rows` written into `st` as `laid_layout` places them.
fn laid_words(st: &mut [u32], rows: &[(usize, &Resolved)], words: usize) -> Result<()> {
    let ents: usize = rows.iter().map(|r| r.1.entries.len()).sum();
    let ([src, from, mask, ent, bias, scal], _) = laid_layout(rows.len(), words, ents);
    let mut k = 0;
    for (i, &(head, r)) in rows.iter().enumerate() {
        st[src + i] = head as u32;
        st[from + i] = k as u32;
        st[scal + 4 * i..scal + 4 * i + 4].copy_from_slice(&[r.repetition.to_bits(), r.presence.to_bits(), r.frequency.to_bits(), 0]);
        let m = mask + i * words;
        st[m] = r.words.is_some() as u32;
        match &r.words {
            Some(w) if w.len() == words - 1 => st[m + 1..m + words].copy_from_slice(w),
            Some(_) => return err("a row's mask not of the vocabulary"),
            None => {}
        }
        for e in &r.entries {
            if e.rescue {
                st[m + 1 + e.token as usize / 32] |= 1 << (e.token % 32);
            }
            let flags = e.bias.is_some() as u32 | (e.seen as u32) << 1 | (e.rescue as u32) << 2;
            st[ent + 4 * k..ent + 4 * k + 4].copy_from_slice(&[e.token, i as u32, flags, e.said]);
            st[bias + k] = e.bias.unwrap_or(0.0).to_bits();
            k += 1;
        }
    }
    st[from + rows.len()] = k as u32;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lists `lay_rows` reads are apart from one another, those of four words a value on 16 bytes, and hold each row's changes: its entries from its own place on, and in its mask the bit of a token
    /// that is put back.
    #[test]
    fn the_changes_of_rows_are_where_the_kernel_reads_them() {
        use crate::sampler::Entry;
        let e = |token: u32, bias: Option<f32>, said: u32, rescue: bool| Entry { token, bias, seen: false, said, rescue };
        let row = |words: Option<Vec<u32>>, entries: Vec<Entry>| Resolved { words, entries, repetition: 1.5, presence: 0.25, frequency: 0.0 };
        let (a, b, c) =
            (row(Some(vec![0b100, 0, 7]), vec![e(40, None, 0, true)]), row(None, vec![e(3, Some(2.0), 0, false), e(9, None, 4, false)]), row(None, vec![]));
        let rows = [(5usize, &a), (0, &b), (2, &c)];
        let words = 4;
        let ([src, from, mask, ent, bias, scal], total) = laid_layout(3, words, 3);
        let mut at = [(src, 3), (from, 4), (mask, 3 * words), (ent, 12), (bias, 3), (scal, 12), (total, 0)];
        at.sort_unstable();
        assert!(at.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0) && ent % 4 == 0 && scal % 4 == 0, "{at:?}");
        let mut st = vec![u32::MAX; total];
        laid_words(&mut st, &rows, words).unwrap();
        assert_eq!((&st[src..src + 3], &st[from..from + 4]), (&[5, 0, 2][..], &[0, 1, 3, 3][..]));
        assert_eq!(st[mask..mask + words], [1, 0b100, 1 << 8, 7]);
        assert_eq!((st[mask + words], st[mask + 2 * words]), (0, 0));
        assert_eq!(st[ent..ent + 12], [40, 0, 4, 0, 3, 1, 1, 0, 9, 1, 0, 4]);
        assert_eq!(st[bias + 1], 2f32.to_bits());
        assert_eq!(st[scal + 4..scal + 8], [1.5f32.to_bits(), 0.25f32.to_bits(), 0, 0]);
        assert!(laid_words(&mut vec![0; laid_layout(1, 9, 1).1], &rows[..1], 9).is_err(), "a mask of another vocabulary");
    }

    #[cfg(feature = "dev")]
    #[test]
    fn a_check_leaves_a_kernel_out_only_on_a_gpu_that_never_takes_it() {
        // (it fits, to the last byte: it is checked, on every GPU)
        assert!([true, false].iter().all(|&takes| no_room(101_376, 101_376, takes).is_none()));
        let (held, line) = no_room(139_520, 101_376, false).unwrap();
        assert!(held && line == "     not on this GPU, 139520 bytes of shared memory a block of 101376:");
        let (held, line) = no_room(139_520, 101_376, true).unwrap();
        assert!(!held && line.starts_with("FAIL "), "a GPU that takes it has to have room for it");
    }

    /// No two tiles go by one name, and each tile's name is a kernel kernels/engine.cu defines (the launch's type is the build's, made from that source; the name
    /// is what a product's choice is logged and overridden by).
    #[test]
    fn the_tiles_names_are_kernels_of_the_source_and_no_two_are_one() {
        const SRC: &str = include_str!("../../kernels/engine.cu");
        let tiles: Vec<&str> = PLAIN.iter().chain(FUSED.iter()).map(|t| t.0).collect();
        for n in &tiles {
            assert!(SRC.contains(&format!(" {n}(const bf16* X, const bf16* W, bf16* Y,")), "{n} is not a product kernel of kernels/engine.cu");
        }
        assert_eq!(tiles.iter().collect::<std::collections::HashSet<_>>().len(), tiles.len());
    }

    /// A row's candidates are read from where the copies put them: several rows, a step's TOPK of each one after the other from two places, and one row, its tokens and
    /// then its logits from the start.
    #[test]
    fn candidates_are_read_where_the_copies_put_them() {
        const ROWS: usize = 8;
        const TOK_AT: usize = 2048;
        const VAL_AT: usize = 4096;
        let (tok, val) = (TOK_AT / 4, VAL_AT / 4);
        let mut words = vec![0u32; val + ROWS * TOPK];
        for row in 0..ROWS {
            for j in 0..TOPK {
                words[tok + row * TOPK + j] = (1000 * row + j) as u32;
                words[val + row * TOPK + j] = (row as f32 - j as f32 / 8.0).to_bits();
            }
        }
        for row in [0, 1, ROWS - 1] {
            // SAFETY: the buffer holds ROWS rows of TOPK tokens and logits at the offsets, 4-byte aligned.
            let got = unsafe { read_candidates(words.as_ptr() as *const u8, TOK_AT, VAL_AT, row) };
            assert_eq!(got, (0..TOPK).map(|j| ((1000 * row + j) as u32, row as f32 - j as f32 / 8.0)).collect::<Vec<_>>(), "row {row}");
        }
        let mut one = vec![0u32; 2 * TOPK];
        for j in 0..TOPK {
            one[j] = 7 * j as u32;
            one[TOPK + j] = (-(j as f32)).to_bits();
        }
        // SAFETY: as above, one row.
        let got = unsafe { read_candidates(one.as_ptr() as *const u8, 0, 4 * TOPK, 0) };
        assert_eq!(got, (0..TOPK).map(|j| (7 * j as u32, -(j as f32))).collect::<Vec<_>>());
    }
}
