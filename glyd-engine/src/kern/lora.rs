//! LoRA adapters' kernels (kernels/lora.cu) with typed launches, which the executor runs after a product an adapter adapts (`Dyn::lora_add`,
//! src/lora.rs): the low-rank update of each row's adapter added to the product's output, never merged into its weights.

use crate::dev::Dev;
use crate::ffi::{Result, Stream};
use crate::launch;

/// The LoRA kernels with typed launches.
pub struct KernLora {
    shrink: crate::kt::lora_shrink,
    expand: crate::kt::lora_expand,
}

impl KernLora {
    pub fn load(dev: &Dev) -> Result<KernLora> {
        Ok(KernLora { shrink: dev.typed()?, expand: dev.typed()? })
    }

    /// `n` rows of x [n, xs] bf16 (the product's input), each row's adapter at `ids` (int32, -1: none): t [n, rank] fp32 = scale[k] x A_k^T of A's stack
    /// (bf16 [adapters, rank, cols]; `scale` fp32 [adapters], 0 where the adapter does not adapt this product). Rows of no adapter are not written.
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernel reads and writes (its comment in kernels/lora.cu); every id below the stack's adapters.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn shrink(&self, s: Stream, x: u64, xs: i32, a: u64, ids: u64, scale: u64, t: u64, n: u32, rank: u32, cols: i32) -> Result<()> {
        if n == 0 || rank == 0 {
            return Ok(());
        }
        launch!(self.shrink, [rank, n, 1], [256, 1, 1], s; x, xs, a, ids, scale, t, rank as i32, cols)
    }

    /// The update added: y [n, ys] bf16, its columns `col` .. `col` + out, each row of an adapter k += t B_k^T of B's stack (bf16 [adapters, out, rank]),
    /// rounded once. A row of no adapter, or of an adapter whose scale here is 0, is left as it is.
    ///
    /// # Safety
    /// As `shrink`; `t` as `shrink` left it for these rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn expand(&self, s: Stream, t: u64, b: u64, ids: u64, scale: u64, y: u64, ys: i32, col: i32, n: u32, rank: i32, out: u32) -> Result<()> {
        if n == 0 || out == 0 {
            return Ok(());
        }
        launch!(self.expand, [out.div_ceil(256), n, 1], [256, 1, 1], s; t, b, ids, scale, y, ys, col, rank, out as i32)
    }
}
