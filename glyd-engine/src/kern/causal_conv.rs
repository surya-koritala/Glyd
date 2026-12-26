//! How a pass over one sequence's rows is cut into runs for the causal convolutions that take a channel alone (kernels/causal_conv.h: the gated short convolution, the gated
//! delta rule's and Kimi delta attention's, the Mamba-2 layer's): a block takes 256 channels and one run of the rows, so a prompt's pass fills the GPU however few channels
//! the layer has.

/// The rows of a run: the least that holds the history of the most taps a kernel takes (16: `SHORT_CONV_TAPS`). Measured on an RTX 4080 SUPER (2026-12-23), a launch's
/// microseconds with the rows in one run and in runs of 16, 32, 64 and 128: 2,048 rows of the gated convolution of 2,048 channels and 7 taps 886, then 78, 80, 88 and 74, of
/// 3 taps 634, then 35, 38, 36 and 45; 64 rows of it (3 taps) 21.7, then 7.2, 12.2, 22.1 and 22.1; 2,048 rows of the delta rule's of 10,240 channels 651, then 133, 135, 132
/// and 145. Shorter runs than 32 cost nothing in long passes and are the fastest in short ones. On an H100 PCIe runs
/// of 16 were far the faster in passes of 1,025 to 2,048 rows of a Mamba-2 model.
const CONV_RUN: i32 = 16;

/// Whether a pass is cut into runs on a GPU of this code (`fold::gpu_code`) and so many processors: the classes both ways were timed on, of Hopper the whole GPUs (`fold::whole_hopper`). The other classes walk a pass's rows in one run, as every
/// GPU did, until they are timed: an L40, Ampere, Blackwell (`kcheck35` prints a pass's time on any GPU, and with GLYD_ENGINE_CONV_RUN either way's). The bits are the
/// same both ways, so a class may join this table without a reply changing.
pub(crate) fn across_rows(code: i64, sms: i64) -> bool {
    use crate::fold::{whole_hopper, ADA, GEFORCE, L4, L40S};
    whole_hopper(code, sms) || [L4 + ADA, L40S + ADA, GEFORCE + ADA].contains(&code)
}

/// The runs a pass of `n` rows is cut into on this GPU and the rows of each, for convolutions of `taps` taps. A run after the first finds its history, the `taps` - 1 inputs
/// before it, in the pass's own rows, and only the first reads and writes the sequence's state, so a run is at least that long.
pub(crate) fn conv_runs(n: i32, taps: i32) -> (u32, i32) {
    static RUN: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    // (development: GLYD_ENGINE_CONV_RUN=N, N rows a run on any GPU; 0: a pass's rows in one run)
    let asked = *RUN.get_or_init(|| crate::tune!("GLYD_ENGINE_CONV_RUN").and_then(|v| v.parse().ok()));
    // (a pass no longer than a run is one run on every GPU: a decode step does not ask which GPU it is on)
    let run = asked.unwrap_or_else(|| if n > CONV_RUN && crate::fold::here_is(across_rows) { CONV_RUN } else { 0 });
    cut(n, taps, if run > 0 { run } else { n })
}

fn cut(n: i32, taps: i32, run: i32) -> (u32, i32) {
    let rows = run.max(taps - 1).max(1);
    ((n.max(1) as u32).div_ceil(rows as u32), rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_run_after_the_first_has_its_history_in_the_pass() {
        for n in 1..200 {
            for taps in 1..=16 {
                for run in [1, 3, 16, CONV_RUN, 64, n] {
                    let (runs, rows) = cut(n, taps, run);
                    assert!(rows >= taps - 1 && rows >= run, "{n} rows, {taps} taps, runs of {run}: {rows}");
                    // (the runs hold the pass's rows, and none is empty)
                    assert!(runs as i32 * rows >= n && (runs as i32 - 1) * rows < n, "{n} rows, {taps} taps, runs of {run}: {runs} of {rows}");
                }
            }
        }
    }

    #[test]
    fn a_step_of_a_few_rows_is_one_run() {
        for n in 1..=CONV_RUN {
            assert_eq!(conv_runs(n, 4).0, 1);
        }
        assert_eq!(cut(2048, 3, CONV_RUN), (2048_u32.div_ceil(CONV_RUN as u32), CONV_RUN));
    }

    #[test]
    fn only_the_classes_timed_cut_a_pass_into_runs() {
        use crate::fold::gpu_code;
        for name in ["NVIDIA GeForce RTX 4080 SUPER", "NVIDIA L4", "NVIDIA L40S"] {
            assert!(across_rows(gpu_code((8, 9), name), 58), "{name}");
        }
        for name in ["NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3", "NVIDIA GH200 480GB"] {
            assert!(across_rows(gpu_code((9, 0), name), 114), "{name}");
            assert!(!across_rows(gpu_code((9, 0), name), 60), "a slice of {name}");
        }
        let others = [
            ((8, 9), "NVIDIA L40"),
            ((8, 9), "NVIDIA RTX 6000 Ada Generation"),
            ((8, 6), "NVIDIA GeForce RTX 3090"),
            ((8, 6), "NVIDIA A10G"),
            ((8, 0), "NVIDIA A100-SXM4-80GB"),
        ];
        let newer = [((10, 0), "NVIDIA B200"), ((12, 0), "NVIDIA GeForce RTX 5090"), ((7, 5), "Tesla T4")];
        for (cc, name) in others.into_iter().chain(newer) {
            assert!(!across_rows(gpu_code(cc, name), 148), "{name}");
        }
    }
}
