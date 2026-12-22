//! The Metal backend (M5a, #186): the Apple GPU through Metal.framework, from Rust (objc2-metal), with the engine's own kernels in the Metal shading
//! language compiled from source when the backend starts (nothing beyond the system is needed to build or run it: no Xcode, no Metal toolchain, no MLX).
//!
//! What is here: the GPU as the planner and the doctor see it (`probe`: its name, whether its memory is the computer's, and the working set Metal
//! recommends, the most a program should keep on it); the device, its buffers in the memory the CPU and the GPU share and a pass of kernels (`gpu`);
//! the backend behind the layer-kind seam (`seam`); a dense model run whole on the GPU, or a range of its layers as a stage of a pipeline (`model`); a range
//! worker's stage on it (`stage`: `glyd-engine rangeworker` on a Mac).

#[cfg(target_os = "macos")]
pub mod gpu;
#[cfg(target_os = "macos")]
pub mod model;
#[cfg(target_os = "macos")]
pub mod quant;
#[cfg(target_os = "macos")]
pub mod saved;
#[cfg(target_os = "macos")]
pub mod seam;
#[cfg(target_os = "macos")]
pub mod stage;

/// The computer's Apple GPU as Metal says it.
#[derive(Clone, Debug, PartialEq)]
pub struct AppleGpu {
    /// Metal's name of it ("Apple M1 Max").
    pub name: String,
    /// Its memory is the computer's (every Apple Silicon GPU's is).
    pub unified: bool,
    /// The bytes Metal recommends a program keep on the GPU at most (`recommendedMaxWorkingSetSize`): on Apple Silicon about two thirds to three
    /// quarters of the computer's memory; `sudo sysctl iogpu.wired_limit_mb=N` raises it until the next restart.
    pub working_set: u64,
    /// The bytes this process holds on it now (`currentAllocatedSize`).
    pub allocated: u64,
    /// The largest single buffer it makes (`maxBufferLength`).
    pub max_buffer: u64,
}

impl AppleGpu {
    /// The GPU in one line: its name, its memory, the working set.
    pub fn line(&self, total: Option<u64>) -> String {
        let mem = match (self.unified, total) {
            (true, Some(t)) => format!("unified memory ({} shared with the CPU)", crate::ui::gib(t)),
            (true, None) => "unified memory (shared with the CPU)".to_string(),
            (false, _) => "memory of its own".to_string(),
        };
        format!("{} (Metal): {mem}, working-set limit {}", self.name, crate::ui::gib(self.working_set))
    }
}

/// Whether the Metal backend runs the description of the model whose config is `c`, or why not, in words (none but a Mac's build runs it).
pub fn runs(c: &crate::runtime::config::ModelConfig) -> crate::ffi::Result<()> {
    let d = crate::runtime::describe::describe_config(c)?;
    #[cfg(target_os = "macos")]
    {
        model::runs_all(&d)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = d;
        crate::ffi::err("the Metal backend is a Mac's")
    }
}

/// The model in `dir` on the Apple GPU (`model::MetalModel`), for sequences of up to `ctx` tokens, `users` at once; a Mac's build alone. A directory that
/// stands for an MLX checkpoint (`quantized::Native::open`) is the checkpoint's own matrices as its files store them.
pub fn load(dir: &std::path::Path, c: &crate::runtime::config::ModelConfig, ctx: usize, users: usize) -> crate::ffi::Result<Box<dyn crate::conv::Gen>> {
    #[cfg(target_os = "macos")]
    {
        let gpu = std::sync::Arc::new(gpu::Gpu::open()?);
        let mut m = match crate::quantized::Native::open(dir).map_err(|r| crate::ffi::Error(r.what))? {
            Some(n) => model::MetalModel::load_native(gpu, dir, &n, c, ctx)?.0,
            None => model::MetalModel::load(gpu, dir, c, ctx)?,
        };
        m.set_users(users);
        Ok(Box::new(m))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (dir, c, ctx, users);
        crate::ffi::err("the Metal backend is a Mac's")
    }
}

/// The bytes a plan on this GPU may take of the computer's `free` memory: no more than the working-set limit (the memory is one, the GPU's share of it the
/// limit).
pub fn budget(g: &AppleGpu, free: u64) -> u64 {
    free.min(g.working_set.saturating_sub(g.allocated))
}

/// What one pass of the Metal backend costs, so that a pass is bounded by construction: its prompt chunk is sized from it when the model loads, a pass
/// is waited for a generous multiple of it, and a model and context whose smallest pass is too long are refused at load (`chunk`). The figures are an
/// Apple M4's (10-core GPU) with the backend's kernels as they are (untuned): a 512-token chunk's products took about 4.7 s per billion parameters, and
/// its attention 1.4 s a layer of 2,560 query widths at 8,192 positions and 8.3 s at 32,768 (the larger rate is taken). A slower Apple GPU is held by the
/// deadline's factor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassCost {
    /// The parameters a token's products read (every matrix but the embedding's; of a mixture of experts the chosen experts').
    pub params: f64,
    /// Each attention layer's query width (heads times a head's width) and its window (0: every position).
    pub attn: Vec<(f64, usize)>,
}

/// Seconds a token's product takes per parameter (4.7 s / (512 tokens x 1e9)).
pub const PRODUCT_S: f64 = 9.2e-12;
/// Seconds a token's attention takes per position per query width (8.3 s / (512 tokens x 32,768 positions x 2,560)).
pub const ATTN_S: f64 = 1.95e-10;
/// The time a prompt chunk's pass is sized to stay under.
pub const PASS_TARGET_S: f64 = 10.0;
/// A pass is waited for this many times its expected time, and never less than `DEADLINE_FLOOR_S`.
pub const DEADLINE_FACTOR: f64 = 10.0;
pub const DEADLINE_FLOOR_S: f64 = 60.0;
/// The longest expected pass of one token a model and context may have: past it they are refused at load.
pub const PASS_MOST_S: f64 = 60.0;

impl PassCost {
    /// The expected seconds of a pass of `tokens` tokens whose last position is `positions` (each token's attention read as the last's: an upper bound).
    pub fn seconds(&self, tokens: usize, positions: usize) -> f64 {
        let attn: f64 = self.attn.iter().map(|&(w, win)| w * (if win > 0 { positions.min(win) } else { positions }) as f64).sum();
        tokens as f64 * (PRODUCT_S * self.params + ATTN_S * attn)
    }

    /// How long a pass of `tokens` tokens up to position `positions` is waited for before the GPU is taken as lost.
    pub fn deadline(&self, tokens: usize, positions: usize) -> std::time::Duration {
        std::time::Duration::from_secs_f64((DEADLINE_FACTOR * self.seconds(tokens, positions)).max(DEADLINE_FLOOR_S))
    }

    /// The prompt chunk for a context of `ctx` tokens: the largest of `most`, its halves down to one token, whose pass at the context's end is expected
    /// under `PASS_TARGET_S`; one token where it is expected under `PASS_MOST_S`; else the refusal in words.
    pub fn chunk(&self, ctx: usize, most: usize) -> crate::ffi::Result<usize> {
        let mut t = most.max(1);
        while t > 1 && self.seconds(t, ctx) > PASS_TARGET_S {
            t /= 2;
        }
        let one = self.seconds(1, ctx);
        match t > 1 || one <= PASS_MOST_S {
            true => Ok(t),
            false => crate::ffi::err(format!(
                "one token at {ctx} positions would take about {one:.0} s a pass on the Apple GPU (the most is {PASS_MOST_S:.0} s): a shorter context (--context)"
            )),
        }
    }

    /// The cost of a model of description `d` from its config's shape `sh` (its parameters by role) as `fit` sizes it.
    pub fn of_shape(d: &crate::runtime::kinds::ModelDesc, sh: &crate::plan::Shape) -> PassCost {
        use crate::runtime::kinds::{Body, Mixer};
        let routed = if sh.experts > 0 { sh.routed * sh.topk as f64 / sh.experts as f64 } else { sh.routed };
        let attn = d
            .blocks
            .iter()
            .filter_map(|b| match &b.body {
                Body::Mixer(Mixer::Attention(a)) => Some(((a.heads * a.head_dim.max(a.v_head_dim)) as f64, a.window.unwrap_or(0))),
                _ => None,
            })
            .collect();
        PassCost { params: sh.dense + sh.head + routed, attn }
    }
}

/// Whether the release in `dir` stores any matrix (two dimensions, at least 2^16 values) as F16 or F32, which the Metal backend holds as f32; None where
/// `dir` holds no checkpoint it can read.
pub fn wide_matrices(dir: &std::path::Path) -> Option<bool> {
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).ok()?;
    let names: Vec<String> = ck.names().map(str::to_string).collect();
    Some(
        names
            .iter()
            .filter_map(|n| ck.get(n))
            .any(|(_, t)| t.shape.len() == 2 && t.shape.iter().product::<u64>() >= 1 << 16 && (t.dtype == "F16" || t.dtype == "F32")),
    )
}

/// How the working-set limit is raised, in words.
pub const RAISE: &str = "sudo sysctl iogpu.wired_limit_mb=N raises the working-set limit until the next restart";

/// The computer's Apple GPU, where it has one and Metal answers; None elsewhere (every other system).
pub fn probe() -> Option<AppleGpu> {
    #[cfg(target_os = "macos")]
    {
        sys::probe()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// What the Apple GPU reads a matrix at, bytes a second: the backend's own product of one token with 256 MiB of bf16 weights, measured now (5 passes after one
/// more); None on every other system, or where Metal does not run it.
pub fn read_rate() -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        let (rows, cols, passes) = (8192usize, 16384usize, 5usize);
        let g = gpu::Gpu::open().ok()?;
        let (x, w, y) = (g.buffer(4 * cols).ok()?, g.buffer(2 * rows * cols).ok()?, g.buffer(4 * rows).ok()?);
        let pass = || -> crate::ffi::Result<()> {
            let mut p = g.pass()?;
            p.matmul(&x, &w, true, &y, rows, cols, 1)?;
            p.wait()
        };
        pass().ok()?;
        let t0 = std::time::Instant::now();
        for _ in 0..passes {
            pass().ok()?;
        }
        Some((2 * rows * cols * passes) as f64 / t0.elapsed().as_secs_f64())
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
mod sys {
    use super::AppleGpu;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

    // (Metal's default device is nil in a program that has not linked CoreGraphics: objc2-metal's note)
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {}

    pub fn probe() -> Option<AppleGpu> {
        let d = MTLCreateSystemDefaultDevice()?;
        Some(AppleGpu {
            name: d.name().to_string(),
            unified: d.hasUnifiedMemory(),
            working_set: d.recommendedMaxWorkingSetSize(),
            allocated: d.currentAllocatedSize() as u64,
            max_buffer: d.maxBufferLength() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::PassCost;

    /// The cost of a pass against the M4's measurements (Granite 4.2 3B: 3.7e9 parameters, 40 attention layers of 2,560 query widths): a 512-token chunk's
    /// pass at 8,192 positions measured about 73 s (4.7 s x 3.7 + 40 x 1.4) and at 32,768 about 349 s (4.7 x 3.7 + 40 x 8.3); the estimate is at or above
    /// each, by at most half. The chunk is sized so its pass is under the target: 512 tokens would pass the old 120-second constant at 32,768 positions,
    /// and the chunk there is a few tokens, its deadline the floor. A 27B model of 64 layers of 5,120 passes 120 s on its first 512-token chunk; its chunk is
    /// smaller. A context whose one-token pass is past the most is refused in words.
    #[test]
    fn a_pass_is_sized_under_its_deadline_by_the_measured_rates() {
        let granite = PassCost { params: 3.7e9, attn: vec![(2560.0, 0); 40] };
        for (positions, measured) in [(8192, 4.7 * 3.7 + 40.0 * 1.4), (32768, 4.7 * 3.7 + 40.0 * 8.3)] {
            let e = granite.seconds(512, positions);
            assert!(e >= measured * 0.95 && e <= measured * 1.5, "{positions}: {e:.0} s against {measured:.0} s");
        }
        assert!(granite.seconds(512, 32768) > 120.0, "the old constant would trip");
        let t = granite.chunk(32768, 512).unwrap();
        assert!(t < 512 && granite.seconds(t, 32768) <= super::PASS_TARGET_S, "{t}");
        assert_eq!(granite.deadline(t, 32768), std::time::Duration::from_secs_f64(super::DEADLINE_FLOOR_S));
        assert_eq!(granite.chunk(512, 512).unwrap(), 128);
        assert_eq!(PassCost { params: 1e8, attn: vec![(1024.0, 0); 12] }.chunk(4096, 512).unwrap(), 512);
        let big = PassCost { params: 27e9, attn: vec![(5120.0, 0); 64] };
        assert!(big.seconds(512, 512) > 120.0);
        assert!(big.chunk(512, 512).unwrap() < 512);
        let e = granite.chunk(1 << 23, 512).unwrap_err();
        assert!(e.msg.contains("a shorter context"), "{}", e.msg);
        // (a sliding window's attention reads its window, not the context)
        let windowed = PassCost { params: 3.7e9, attn: vec![(2560.0, 4096); 40] };
        assert_eq!(windowed.seconds(1, 1 << 20), windowed.seconds(1, 4096));
    }

    /// A release whose matrices are stored F16 is held wide; one stored BF16 is not; a directory with no checkpoint says nothing.
    #[test]
    fn a_release_of_f16_matrices_is_held_wide() {
        let dir = std::env::temp_dir().join(format!("glyd-metal-wide-{}", std::process::id()));
        for (dtype, wide) in [("F16", true), ("BF16", false)] {
            std::fs::create_dir_all(&dir).unwrap();
            let bytes = vec![0u8; 2 * 256 * 256];
            crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &[("w", dtype, vec![256, 256], &bytes[..])])
                .unwrap();
            assert_eq!(super::wide_matrices(&dir), Some(wide), "{dtype}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
        assert_eq!(super::wide_matrices(&dir), None);
    }

    use super::*;

    /// The line names the GPU, its memory and the working set.
    #[test]
    fn the_line_names_the_gpu_its_memory_and_working_set() {
        let g = AppleGpu { name: "Apple M1 Max".into(), unified: true, working_set: 22 << 30, allocated: 0, max_buffer: 16 << 30 };
        let l = g.line(Some(32 << 30));
        assert!(l.starts_with("Apple M1 Max (Metal): unified memory") && l.contains("working-set limit"), "{l}");
    }

    /// On an Apple Silicon Mac, Metal names an Apple GPU whose memory is the computer's, with a working set; elsewhere there is none.
    #[test]
    fn a_mac_has_an_apple_gpu_and_other_systems_none() {
        let apple_silicon = std::env::consts::OS == "macos" && std::env::consts::ARCH == "aarch64";
        match probe() {
            Some(g) => {
                assert_eq!(std::env::consts::OS, "macos");
                assert!(g.name.contains("Apple") && g.working_set > 0 && g.max_buffer > 0, "{g:?}");
            }
            None => assert!(!apple_silicon, "no Metal device on this Apple Silicon Mac"),
        }
    }
}
