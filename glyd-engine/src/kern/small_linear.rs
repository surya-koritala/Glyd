//! y = x W^T for a small bf16 matrix the library does not pack (its rows no multiple of 64, or a kind that keeps it as it is): kernels/small_linear.cu `small_linear`, and for a pass of
//! many rows `small_linear_rows`, which gives the same bits.

use crate::dev::Dev;
use crate::ffi::{Result, Stream};
use crate::launch;

/// The rows of x and of W a block of `small_linear_rows` takes (kernels/small_linear.cu).
const X_ROWS: u32 = 8;
const W_ROWS: u32 = 32;

/// Whether a pass's rows run eight a block on a GPU of this code (`fold::gpu_code`) and so many processors: the classes both kernels were timed on, of Hopper the whole GPUs (`fold::whole_hopper`). The other classes keep a row a block until they are
/// timed: an L40, Ampere, Blackwell (`kcheck35` prints both times on any GPU). The bits are the same both ways, so a class may join this table without a reply changing.
pub(crate) fn many_rows(code: i64, sms: i64) -> bool {
    use crate::fold::{whole_hopper, ADA, GEFORCE, L4, L40S};
    whole_hopper(code, sms) || [L4 + ADA, L40S + ADA, GEFORCE + ADA].contains(&code)
}

/// Whether a product of `m` rows and a matrix of `rows` rows and `cols` columns is one for `small_linear_rows` on a GPU of `sms` multiprocessors: its 16-byte loads hold, and its
/// blocks, a 32nd of the other kernel's, still give every multiprocessor one. A decode step's few rows never do.
fn fills(sms: u32, m: u32, rows: i32, cols: i32, xs: i32, x: u64, w: u64) -> bool {
    cols % 8 == 0 && xs % 8 == 0 && (x | w).is_multiple_of(16) && m.div_ceil(X_ROWS) * (rows.max(1) as u32).div_ceil(W_ROWS) >= sms
}

/// The two kernels with typed launches.
pub(crate) struct SmallLinear {
    one: crate::kt::small_linear,
    many: crate::kt::small_linear_rows,
    /// The GPU's multiprocessors where its class is of `many_rows`, else none.
    sms: Option<u32>,
}

impl SmallLinear {
    pub fn load(dev: &Dev) -> Result<SmallLinear> {
        let sms = crate::fold::here_is(many_rows).then_some(dev.sms.max(1) as u32);
        Ok(SmallLinear { one: dev.typed()?, many: dev.typed()?, sms })
    }

    /// y [m, rows] = x [m, cols] W^T, the rows of x `xs` apart and those of y `ys`.
    ///
    /// # Safety
    /// Live device buffers of those sizes, on the engine's stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(&self, s: Stream, x: u64, xs: i32, w: u64, y: u64, ys: i32, m: u32, rows: i32, cols: i32) -> Result<()> {
        let many = self.sms.is_some_and(|sms| fills(sms, m, rows, cols, xs, x, w));
        self.by(many, s, x, xs, w, (y, false), ys, m, rows, cols)
    }

    /// `run` with its sums not rounded: y [m, rows] of floats, its rows `rows` apart (a head's logits).
    ///
    /// # Safety
    /// As `run`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_wide(&self, s: Stream, x: u64, xs: i32, w: u64, y: u64, m: u32, rows: i32, cols: i32) -> Result<()> {
        let many = self.sms.is_some_and(|sms| fills(sms, m, rows, cols, xs, x, w));
        self.by(many, s, x, xs, w, (y, true), rows, m, rows, cols)
    }

    /// `run` (`run_wide` where y's flag is set) by the kernel of many rows or the other, whatever the GPU and the shape (`kcheck35` holds one to the other and times both).
    ///
    /// # Safety
    /// As `run`; with `many`, `cols` and `xs` multiples of 8, `x` and `w` on 16 bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn by(&self, many: bool, s: Stream, x: u64, xs: i32, w: u64, (y, wide): (u64, bool), ys: i32, m: u32, rows: i32, cols: i32) -> Result<()> {
        let outputs = rows.max(1) as u32;
        if many {
            return launch!(self.many, [m.div_ceil(X_ROWS), outputs.div_ceil(W_ROWS), 1], [256, 1, 1], s; x, xs, w, y, ys, m as i32, rows, cols, wide as i32);
        }
        launch!(self.one, [m, outputs.div_ceil(8), 1], [256, 1, 1], s; x, xs, w, y, ys, rows, cols, wide as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_and_a_matrix_off_its_words_keep_a_row_a_block() {
        // (the 27B's two small products a layer in one, on an L40S's 142 multiprocessors)
        let of = |m, rows, cols, xs, x| fills(142, m, rows, cols, xs, x, 4096);
        assert!(of(995, 96, 5120, 5120, 4096) && of(2048, 96, 5120, 5120, 4096));
        for m in [1, 16, 128] {
            assert!(!of(m, 96, 5120, 5120, 4096), "{m} rows");
        }
        // (one output a row, a router's gate: a block would hold one warp's work)
        assert!(!of(1000, 1, 5120, 5120, 4096));
        assert!(!of(995, 96, 5124, 5128, 4096) && !of(995, 96, 5120, 5124, 4096) && !of(995, 96, 5120, 5120, 4098));
    }

    #[test]
    fn only_the_classes_timed_take_many_rows_a_block() {
        use crate::fold::gpu_code;
        for name in ["NVIDIA GeForce RTX 4080 SUPER", "NVIDIA L4", "NVIDIA L40S"] {
            assert!(many_rows(gpu_code((8, 9), name), 58), "{name}");
        }
        for name in ["NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3"] {
            assert!(many_rows(gpu_code((9, 0), name), 114), "{name}");
            assert!(!many_rows(gpu_code((9, 0), name), 60), "a slice of {name}");
        }
        let others = [
            ((8, 9), "NVIDIA L40"),
            ((8, 9), "NVIDIA RTX 6000 Ada Generation"),
            ((8, 6), "NVIDIA A10G"),
            ((10, 0), "NVIDIA B200"),
            ((12, 0), "NVIDIA GeForce RTX 5090"),
            ((7, 5), "Tesla T4"),
        ];
        for (cc, name) in others {
            assert!(!many_rows(gpu_code(cc, name), 148), "{name}");
        }
    }
}
