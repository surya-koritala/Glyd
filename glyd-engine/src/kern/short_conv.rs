//! The gated short convolution kind's kernels (kernels/short_conv.cu) with typed launches, which the executor's `Op::ShortConv` runs for any family whose
//! description has the kind (`kinds::ShortConv`; LFM's conv layers). The kernels compile in the most taps a channel they take (`SHORT_CONV_TAPS`); a description
//! of more is refused where it is lowered (`lower::dense`).

use crate::dev::Dev;
use crate::ffi::{Result, Stream};
use crate::kern::causal_conv::conv_runs;
use crate::launch;

/// The kernels' limit (kernels/short_conv.cu compiles it in, SC_TAPS): the most taps a channel.
pub const SHORT_CONV_TAPS: usize = 16;

/// The short convolution kind's kernels with typed launches.
pub struct KernShortConv {
    conv: crate::kt::sc_conv,
    conv_rows: crate::kt::sc_conv_rows,
    res: crate::kt::sc_res,
    res_rows: crate::kt::sc_res_rows,
    dyn_: crate::kt::sc_dyn,
    dyn_rows: crate::kt::sc_dyn_rows,
    clip: crate::kt::head_clip,
}

impl KernShortConv {
    pub fn load(dev: &Dev) -> Result<KernShortConv> {
        Ok(KernShortConv {
            conv: dev.typed()?,
            conv_rows: dev.typed()?,
            res: dev.typed()?,
            res_rows: dev.typed()?,
            dyn_: dev.typed()?,
            dyn_rows: dev.typed()?,
            clip: dev.typed()?,
        })
    }

    /// The short convolution with its residual (`kinds::ConvRes`, `Op::ConvRes`) of `n` rows of one sequence in place: x's rows `xs` apart, its first `c` columns
    /// (x points at the first column convolved), w bf16 [c, taps], the fp32 state [c, taps - 1] read and left holding the last `taps` - 1 inputs; y = conv(u) + u,
    /// with `div` above 0 (Inkling 2's, `kinds::ConvRes::scaled`) divided by it (0: none).
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernels read and write (their comments in kernels/short_conv.cu).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn res(&self, s: Stream, x: u64, xs: i32, w: u64, st: u64, n: i32, c: i32, taps: i32, div: f32) -> Result<()> {
        launch!(self.res, [(c as u32).div_ceil(256), 1, 1], [256, 1, 1], s; x, xs, w, st, n, c, taps, div)
    }

    /// `res` of `rows` sequences' rows, a token each: row r's state at the address `sts` holds at entry r ss (0: a padding row, left as it is).
    ///
    /// # Safety
    /// As `res`; `sts` holds `rows` entries `ss` apart, each 0 or a live state of the convolution's.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn res_rows(&self, s: Stream, x: u64, xs: i32, w: u64, sts: u64, ss: i32, rows: u32, c: i32, taps: i32, div: f32) -> Result<()> {
        launch!(self.res_rows, [(c as u32).div_ceil(256), rows, 1], [256, 1, 1], s; x, xs, w, sts, ss, c, taps, div)
    }

    /// Inkling 2's dynamic convolution with its residual (`kinds::Attn::kv_dyn`, `Op::ConvDyn`) of `n` rows of one sequence in place: x's first `c` columns (rows `xs`
    /// apart) of `heads` heads, w bf16 [taps, c] the static taps (the token's own first), the row's own taps at `dy` (rows `ds` apart, a head's `taps` together), the
    /// fp32 state [c, taps - 1]; y = (sum_j (w[j] + own[j]) u_(t - j) + u) / div.
    ///
    /// # Safety
    /// As `res`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dyn_conv(
        &self,
        s: Stream,
        x: u64,
        xs: i32,
        w: u64,
        (dy, ds): (u64, i32),
        st: u64,
        n: i32,
        (c, heads): (i32, i32),
        taps: i32,
        div: f32,
    ) -> Result<()> {
        launch!(self.dyn_, [(c as u32).div_ceil(256), 1, 1], [256, 1, 1], s; x, xs, w, dy, ds, st, n, c, heads, taps, div)
    }

    /// `dyn_conv` of `rows` sequences' rows, a token each: row r's state at the address `sts` holds at entry r ss (0: a padding row, left as it is).
    ///
    /// # Safety
    /// As `res_rows`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dyn_conv_rows(
        &self,
        s: Stream,
        x: u64,
        xs: i32,
        w: u64,
        (dy, ds): (u64, i32),
        (sts, ss): (u64, i32),
        rows: u32,
        (c, heads): (i32, i32),
        taps: i32,
        div: f32,
    ) -> Result<()> {
        launch!(self.dyn_rows, [(c as u32).div_ceil(256), rows, 1], [256, 1, 1], s; x, xs, w, dy, ds, sts, ss, c, heads, taps, div)
    }

    /// Inkling 2's L2 clips (`kinds::L2Clip`, `Op::HeadClip`) of `n` rows in place: x's `heads` heads of `dim` values from its first column (rows `xs` apart), each
    /// times its scale (w bf16 [heads, dim]; 0: none), then clipped to the length `t`. A block a (row, head), its threads `dim` rounded up to a warp's (up to 512).
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernel reads and writes (its comment in kernels/short_conv.cu).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_clip(&self, s: Stream, x: u64, xs: i32, w: u64, n: u32, heads: u32, dim: u32, t: f32) -> Result<()> {
        if dim == 0 || dim > 512 {
            return crate::ffi::err(format!("an L2 clip of heads of {dim} values: the kernel takes 1 to 512"));
        }
        launch!(self.clip, [n, heads, 1], [dim.div_ceil(32) * 32, 1, 1], s; x, xs, w, heads as i32, dim as i32, t)
    }

    /// The gated convolution of `n` rows of one sequence, cut into runs (`conv_runs`): x [n, xs] the input product's rows (B, C and x, `c` columns each), w bf16 [c, taps],
    /// the fp32 state [c, taps - 1] read and left holding the last `taps` - 1 values of u = B x; y [n, c] = C conv(u).
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernels read and write (their comments in kernels/short_conv.cu).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv(&self, s: Stream, x: u64, xs: i32, w: u64, st: u64, y: u64, n: i32, c: i32, taps: i32) -> Result<()> {
        let (runs, cut) = conv_runs(n, taps);
        launch!(self.conv, [(c as u32).div_ceil(256), runs, 1], [256, 1, 1], s; x, xs, w, st, y, n, c, taps, cut)
    }

    /// `conv` of `rows` sequences' rows, a token each: row r's state at the address `sts` holds at entry r ss (0: a padding row, its output zeroed).
    ///
    /// # Safety
    /// As `conv`; `sts` holds `rows` entries `ss` apart, each 0 or a live state of the convolution's.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_rows(&self, s: Stream, x: u64, xs: i32, w: u64, sts: u64, ss: i32, y: u64, rows: u32, c: i32, taps: i32) -> Result<()> {
        launch!(self.conv_rows, [(c as u32).div_ceil(256), rows, 1], [256, 1, 1], s; x, xs, w, sts, ss, y, c, taps)
    }
}
