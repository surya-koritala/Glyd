//! GLM-5.3-Flash's and Kimi-K3's kernels (kernels/glm.cu, kernels/mla.cu) with typed launches: Kimi delta attention, the embedding into the residual streams and
//! the small dense product (`KernGlm`), and the streams' mixing weights a launch takes (`Hc`), which the executor and Ibis run. The latent attention's own launches and an
//! indexer's are the layer kind's (src/dynamic/mla.rs), the streams' mixing the streams kind's (src/dynamic/residual.rs).

use crate::dev::{Buf, Dev};
use crate::ffi::{Result, Stream};
use crate::kern::causal_conv::conv_runs;
use crate::launch;

/// A Kimi delta head's channels (and the state's side), the residual streams (kernels/residual.cu's), the tokens of a chunk of the chunked delta rule and its dynamic shared memory in bytes (kernels/glm.cu).
pub const GM_D: usize = 128;
pub const GM_HC: usize = crate::dynamic::residual::HC_N;
pub const GM_L: usize = 32;
pub const GM_CHUNK_SMEM: u32 = 99_072;
/// The delta rule's two passes over a prompt (kernels/delta_channels.cu): their tokens a chunk, the bytes the first leaves of a chunk and head, and the dynamic shared memory of each.
const KD_C: usize = 64;
const KD_ROOM: usize = 131_584;
const KD_PREP_SMEM: u32 = 100_608;
const KD_SCAN_SMEM: u32 = 164_352;
/// The rows of a prompt that both passes take before the next ones, so that the room between them does not grow with a pass's rows.
const KD_ROWS: usize = 512;
/// The most a token's decay may be for the two passes: sixteen tokens' stay within fp32's range (kernels/delta_channels.cu `kda_prep`).
const KD_BOUND: f32 = 5.0;

/// Whether a prompt's delta rule with a decay for each key channel runs in two passes on a GPU of the capability `cc` and `sms` processors: a whole Hopper GPU, whose blocks have the shared memory the second
/// takes and where it was timed. `exact`: every reply is to be the reply alone, whose bits stay as they were.
pub(crate) fn two_passes(cc: (i32, i32), sms: i32, exact: bool) -> bool {
    cc == (9, 0) && sms >= 114 && !exact
}

/// What the first of the two passes leaves for the second, for `KD_ROWS` rows of `heads` heads.
pub struct KdaWs {
    buf: Buf,
    heads: usize,
}

impl KdaWs {
    pub fn sized(heads: usize) -> Result<KdaWs> {
        Ok(KdaWs { buf: Buf::new(KD_ROWS / KD_C * heads * KD_ROOM)?, heads })
    }
}
/// The floats of a row of the mixing projection's results: the collapse weights, the spreading weights, the mixing matrix (4 + 4 + 16).
pub const GM_NP: usize = crate::dynamic::residual::HC_NP;

/// GLM's kernels with typed launches.
pub struct KernGlm {
    /// The residual streams' kernels (transformers' bf16 rounding, `Rounding::Twice`).
    hc: crate::dynamic::residual::KernRes,
    conv: crate::kt::conv_silu,
    conv_w32: crate::kt::conv_silu_w32,
    rec: crate::kt::glm_kda_rec,
    /// (the convolution and the recurrence of a step's rows that decode, each through its own sequence's state)
    conv_rows: crate::kt::conv_silu_rows,
    conv_w32_rows: crate::kt::conv_silu_w32_rows,
    rec_rows: crate::kt::glm_kda_rec_rows,
    chunk: crate::kt::glm_kda_chunk,
    /// (the chunks in two passes; None where a block has not the shared memory)
    two: Option<(crate::kt::kda_prep, crate::kt::kda_scan)>,
    out: crate::kt::glm_kda_out,
    out_w32: crate::kt::glm_kda_out_w32,
    pub(crate) small: super::small_linear::SmallLinear,
}

/// The dynamic shared memory `mla_attn` (kernels/mla.cu) may take on `dev`: the GPU's most a block, less a KiB for the kernel's own (its block sums' 256 bytes).
pub fn mla_smem(dev: &Dev) -> Result<u32> {
    Ok(dev.smem_optin()?.saturating_sub(1 << 10))
}

/// The most positions a pass of the latent attention (scores over `ks` channels) holds where a block has `smem` bytes of shared memory: `mla_attn`'s
/// tile, a multiple of 16.
pub fn mla_positions(smem: u32, ks: i32) -> usize {
    ((smem as usize / 4).saturating_sub(ks as usize) / 2) / 16 * 16
}

impl KernGlm {
    pub fn load(dev: &Dev) -> Result<KernGlm> {
        let chunk = dev.typed::<crate::kt::glm_kda_chunk>()?;
        if !crate::dev::smem64() {
            chunk.allow_smem(GM_CHUNK_SMEM)?;
        }
        let two = if dev.smem_optin()? >= KD_SCAN_SMEM {
            let (prep, scan) = (dev.typed::<crate::kt::kda_prep>()?, dev.typed::<crate::kt::kda_scan>()?);
            prep.allow_smem(KD_PREP_SMEM)?;
            scan.allow_smem(KD_SCAN_SMEM)?;
            Some((prep, scan))
        } else {
            None
        };
        Ok(KernGlm {
            two,
            hc: crate::dynamic::residual::KernRes::load(dev)?,
            conv: dev.typed()?,
            conv_w32: dev.typed()?,
            rec: dev.typed()?,
            conv_rows: dev.typed()?,
            conv_w32_rows: dev.typed()?,
            rec_rows: dev.typed()?,
            chunk,
            out: dev.typed()?,
            out_w32: dev.typed()?,
            small: super::small_linear::SmallLinear::load(dev)?,
        })
    }

    /// x [n, 4, d] <- the embedding rows e [n, d] four times.
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernels read and write (their comments in kernels/glm.cu and kernels/residual.cu).
    pub unsafe fn streams(&self, s: Stream, e: u64, x: u64, n: u32, d: i32) -> Result<()> {
        self.hc.streams(s, e, x, n, d, 4)
    }

    /// The causal convolution and SiLU of n rows (the first c channels of rows xs apart), the bf16 state [3, c] read and written (qwen35.cu's `conv_silu`; `w32`: the weights fp32, `conv_silu_w32`).
    ///
    /// # Safety
    /// As `streams`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv(&self, s: Stream, x: u64, xs: i32, w: u64, w32: bool, st: u64, y: u64, n: i32, c: i32) -> Result<()> {
        let (runs, cut) = conv_runs(n, 4);
        launch!(if w32 { self.conv_w32.sig() } else { self.conv.sig() }, [(c as u32).div_ceil(256), runs, 1], [256, 1, 1], s; x, xs, w, st, y, n, c, cut)
    }

    /// `conv` of a step's `rows` rows that decode, a token of a sequence each: row r's state at the address `sts` holds at entry r ss (0: a padding row, its output zeroed).
    ///
    /// # Safety
    /// As `streams`; `sts` holds `rows` entries `ss` apart, each 0 or a live state of the convolution's.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_rows(&self, s: Stream, x: u64, xs: i32, w: u64, w32: bool, (sts, ss): (u64, usize), y: u64, rows: u32, c: i32) -> Result<()> {
        let k = if w32 { self.conv_w32_rows.sig() } else { self.conv_rows.sig() };
        launch!(k, [(c as u32).div_ceil(256), rows, 1], [256, 1, 1], s; x, xs, w, sts, ss as i32, y, c)
    }

    /// The delta rule's recurrence (`delta`'s, a token) of a step's `rows` rows that decode, a token of a sequence each: row r's state at the address `sts` holds at entry
    /// r ss (0: a padding row, its output zeroed), its rows of xc, fg, bb and core r rows on.
    ///
    /// # Safety
    /// As `conv_rows`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_rows(
        &self,
        s: Stream,
        xc: u64,
        fg: u64,
        dtb: u64,
        alog: u64,
        bb: u64,
        (sts, ss): (u64, usize),
        core: u64,
        rows: u32,
        heads: i32,
        bound: f32,
    ) -> Result<()> {
        launch!(self.rec_rows, [heads as u32, rows, 1], [128, 1, 1], s; xc, fg, dtb, alog, bb, sts, ss as i32, core, heads, bound)
    }

    /// The delta rule of n rows for `heads` heads: token by token (a decode step: n = 1) or, `chunked`, in chunks of GM_L tokens (token by token
    /// too where a block has less shared memory than a chunk takes, `dev::smem64`). xc [n, 3 heads 128] the convolution's output, fg [n, heads 128] and bb [n, heads] the gates'
    /// products, dtb and alog fp32, state fp32 [heads, 128, 128] read and written back, core [n, heads 128] the outputs.
    ///
    /// # Safety
    /// As `streams`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta(
        &self,
        s: Stream,
        chunked: bool,
        xc: u64,
        fg: u64,
        dtb: u64,
        alog: u64,
        bb: u64,
        state: u64,
        core: u64,
        n: i32,
        heads: i32,
        bound: f32,
    ) -> Result<()> {
        if chunked && !crate::dev::smem64() {
            launch!(self.chunk, [heads as u32, 2, 1], [256, 1, 1], smem GM_CHUNK_SMEM, s; xc, fg, dtb, alog, bb, state, core, n, heads, bound)
        } else {
            launch!(self.rec, [heads as u32, 1, 1], [128, 1, 1], s; xc, fg, dtb, alog, bb, state, core, n, heads, bound)
        }
    }

    /// Whether this GPU's blocks have the shared memory of the delta rule's two passes.
    #[cfg(feature = "dev")]
    pub fn has_two_passes(&self) -> bool {
        self.two.is_some()
    }

    /// `delta` of a prompt's n rows in chunks, in two passes where `ws` holds what lies between them and the decays have a lower bound (kernels/delta_channels.cu): what does not depend on the state for every chunk
    /// at once, then the chunks in order with the state, on the tensor cores. The same rule, its sums in another order.
    ///
    /// # Safety
    /// As `streams`; `ws` in use by no launch of another stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_prompt(
        &self,
        s: Stream,
        ws: Option<&KdaWs>,
        xc: u64,
        fg: u64,
        dtb: u64,
        alog: u64,
        bb: u64,
        state: u64,
        core: u64,
        n: i32,
        heads: i32,
        bound: f32,
    ) -> Result<()> {
        let (rows, h) = (n as usize, heads as usize);
        let two = self.two.as_ref().zip(ws).filter(|(_, w)| rows > KD_C && h <= w.heads && (-KD_BOUND..0.0).contains(&bound));
        let Some(((prep, scan), w)) = two else {
            return self.delta(s, true, xc, fg, dtb, alog, bb, state, core, n, heads, bound);
        };
        for at in (0..rows).step_by(KD_ROWS) {
            let m = KD_ROWS.min(rows - at);
            // (row `at` of an array of `wide` bf16 values a row)
            let of = |x: u64, wide: usize| x + (at * wide * 2) as u64;
            let (xc, chunks) = (of(xc, 3 * h * GM_D), m.div_ceil(KD_C) as u32);
            launch!(prep, [chunks, heads as u32, 1], [256, 1, 1], smem KD_PREP_SMEM, s; xc, of(fg, h * GM_D), dtb, alog, of(bb, h), w.buf.ptr, m as i32, heads, bound)?;
            launch!(scan, [heads as u32, 4, 1], [256, 1, 1], smem KD_SCAN_SMEM, s; w.buf.ptr, xc, state, of(core, h * GM_D), m as i32, heads)?;
        }
        Ok(())
    }

    /// att [n, heads 128] = the gated norm of core (weight w [128], bf16 or, `w32`, fp32; gate og [n, heads 128]).
    ///
    /// # Safety
    /// As `streams`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_out(&self, s: Stream, core: u64, og: u64, w: u64, w32: bool, att: u64, n: u32, heads: i32, eps: f32) -> Result<()> {
        launch!(if w32 { self.out_w32.sig() } else { self.out.sig() }, [n, heads as u32, 1], [128, 1, 1], s; core, og, w, att, heads, eps)
    }

    /// y [m, rows] = x [m, cols] W^T for a bf16 W the library does not pack.
    ///
    /// # Safety
    /// As `streams`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn small_linear(&self, s: Stream, x: u64, xs: i32, w: u64, y: u64, ys: i32, m: u32, rows: i32, cols: i32) -> Result<()> {
        self.small.run(s, x, xs, w, y, ys, m, rows, cols)
    }
}

/// A layer's mixing weights: the projection of the flattened streams [24, 4 hidden] (bf16), the base [24] and the three scales (fp32).
pub struct Hc {
    pub proj: Buf,
    pub base: Buf,
    pub scale: Buf,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The constants of the two passes are their kernels', and both fit a block of the GPUs that take them.
    #[test]
    fn the_two_passes_of_a_decay_a_channel_have_their_kernels_sizes() {
        let src = include_str!("../../kernels/delta_channels.cu");
        assert!(src.contains(&format!("#define KD_C {KD_C}\n")));
        assert!(src.contains(&format!("KD_ROOM == {KD_ROOM} && KD_PREP_SMEM == {KD_PREP_SMEM} && KD_SCAN_SMEM == {KD_SCAN_SMEM}")));
        const { assert!(KD_SCAN_SMEM <= 227 << 10 && 2 * KD_PREP_SMEM <= 227 << 10 && KD_ROWS.is_multiple_of(KD_C) && KD_ROOM.is_multiple_of(16)) };
        // (a block of 16 tokens' decays on either side of a product: exp of 15 bounds is a number of fp32, and its reciprocal is none so small that a bf16 value's low part is lost)
        assert!((15.0 * KD_BOUND).exp().is_finite() && (-15.0 * KD_BOUND).exp() / 512.0 > f32::MIN_POSITIVE);
    }

    #[test]
    fn a_decay_a_channel_runs_in_two_passes_on_a_whole_hopper_gpu_alone() {
        assert!(two_passes((9, 0), 114, false) && two_passes((9, 0), 132, false));
        assert!(!two_passes((9, 0), 113, false) && !two_passes((9, 0), 132, true) && !two_passes((8, 9), 142, false) && !two_passes((12, 0), 188, false));
    }
}
