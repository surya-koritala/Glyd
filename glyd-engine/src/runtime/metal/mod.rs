//! The Metal backend (M5a, #186): the Apple GPU through Metal.framework, from Rust (objc2-metal), with the engine's own kernels in the Metal shading
//! language compiled from source when the backend starts (nothing beyond the system is needed to build or run it: no Xcode, no Metal toolchain, no MLX).
//!
//! What is here: the GPU as the planner and the doctor see it (`probe`: its name, whether its memory is the computer's, and the working set Metal
//! recommends, the most a program should keep on it); the device, its buffers in the memory the CPU and the GPU share and a pass of kernels (`gpu`);
//! the backend behind the layer-kind seam (`seam`); the layer kinds it runs and does not, in words (`takes`), each block's launches (`program`, with the
//! kinds' own checked launchers in `launch`); a model run whole on the GPU, or a range of its layers as a stage of a pipeline (`model`); a range worker's
//! stage on it (`stage`: `glyd-engine rangeworker` on a Mac).

pub mod takes;
pub mod towers;

#[cfg(target_os = "macos")]
mod forms;
#[cfg(target_os = "macos")]
pub mod gpu;
#[cfg(target_os = "macos")]
mod launch;
#[cfg(target_os = "macos")]
mod memory;
#[cfg(target_os = "macos")]
pub mod model;
#[cfg(target_os = "macos")]
mod pictures;
#[cfg(target_os = "macos")]
mod pools;
#[cfg(target_os = "macos")]
mod program;
#[cfg(target_os = "macos")]
pub mod quant;
#[cfg(target_os = "macos")]
pub mod saved;
#[cfg(target_os = "macos")]
pub mod seam;
#[cfg(target_os = "macos")]
pub mod sight;
#[cfg(target_os = "macos")]
pub mod stage;
#[cfg(target_os = "macos")]
mod streams;
#[cfg(target_os = "macos")]
pub mod tower;

#[cfg(all(test, feature = "dev", target_os = "macos"))]
mod families;
#[cfg(all(test, feature = "dev", target_os = "macos"))]
mod pictured;
#[cfg(all(test, feature = "dev", target_os = "macos"))]
mod seen;
#[cfg(all(test, feature = "dev"))]
mod small;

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

/// The positions of a sequence whose recurrent states the backend keeps at once (`model::States`): what a pass reads, what it writes, and the marked one.
pub const STATE_SETS: usize = 3;

/// Whether the Metal backend runs the description of the model whose config is `c`, or why not, in words (none but a Mac's build runs it).
pub fn runs(c: &crate::runtime::config::ModelConfig) -> crate::ffi::Result<()> {
    let d = crate::runtime::describe::describe_config(c)?;
    #[cfg(target_os = "macos")]
    {
        takes::runs_all(&d)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = d;
        crate::ffi::err("the Metal backend is a Mac's")
    }
}

/// What the backend holds of the model of config `c` beside its weights and its keys and values (`takes::beside`): bytes a position, and bytes.
pub fn beside(c: &crate::runtime::config::ModelConfig) -> (f64, u64) {
    crate::runtime::describe::describe_config(c).map_or((0.0, 0), |d| takes::beside(&d))
}

/// The memory a picture of the most pixels takes on its way through the vision tower of the model of config `c` (`towers::room`); None where a Mac's GPU reads
/// no pictures of it.
pub fn pictures(c: &crate::runtime::config::ModelConfig) -> Option<u64> {
    let d = crate::runtime::describe::describe_config(c).ok().filter(|d| c.has_vision() && d.blind.is_none())?;
    towers::way(&d).ok().flatten().map(|_| towers::room(&d, crate::plan::sizing::most_patches(&d)))
}

/// The model in `dir` on the Apple GPU (`model::MetalModel`), for sequences of up to `ctx` tokens, `users` at once; a Mac's build alone: a release's own
/// tensors, a save's packs where it is one (glyd.json: a lossy level's), or, of a directory that stands for an MLX checkpoint (`quantized::Native::open`),
/// the checkpoint's own matrices as its files store them.
pub fn load(dir: &std::path::Path, c: &crate::runtime::config::ModelConfig, ctx: usize, users: usize) -> crate::ffi::Result<Box<dyn crate::conv::Gen>> {
    #[cfg(target_os = "macos")]
    {
        let gpu = std::sync::Arc::new(gpu::Gpu::open()?);
        let mut m = match crate::quantized::Native::open(dir).map_err(|r| crate::ffi::Error(r.what))? {
            Some(n) => model::MetalModel::load_native(gpu, dir, &n, c, ctx)?.0,
            None if dir.join("glyd.json").exists() => model::MetalModel::load_saved(gpu, dir, c, ctx)?.0,
            None => model::MetalModel::load(gpu, dir, c, ctx)?,
        };
        m.set_users(users)?;
        if crate::dynamic::exact() {
            m.take_exact()?;
        }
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
/// Apple M4's (10-core GPU), each kernel alone; a slower Apple GPU is held by the deadline's factor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassCost {
    /// The parameters a token's products read (every matrix but the embedding's; of a mixture of experts the chosen experts'), those that go by a plain
    /// kernel counted `PLAIN` or `PLAIN_PACK` times.
    pub params: f64,
    /// Each attention layer's query width (heads times a head's width; `attn_width`) and its window (0: every position).
    pub attn: Vec<(f64, usize)>,
}

/// Seconds a prompt token's product takes per parameter by the kernels made for speed (products.metal): 512 tokens x [8192, 2560] in 6.6 to 6.9 ms.
pub const PRODUCT_S: f64 = 6.5e-13;
/// How many times that a parameter costs by the plain kernels: a dense matrix of f32 values, or of columns not in sixteens (4.7 s for 512 tokens x 1e9);
/// a pack of a layout with no kernel of its own (0.85 s for 8 tokens x 3.7e9).
pub const PLAIN: f64 = 14.0;
pub const PLAIN_PACK: f64 = 45.0;
/// How many times that a chosen expert's parameter costs by the experts' kernels (products.metal: six, five and four bits), whose pairs of one expert in a
/// prompt's chunk are fewer than its tokens: the middle of what an Apple M2 took over chunks of 32 to 512 tokens, for 32 to 128 experts of 512 to 896 rows.
pub const EXPERTS: f64 = 6.0;
/// Seconds a prompt token's attention takes per position per query width (110.5 ms for 512 tokens x 32,768 positions x 2,560), and how many times that
/// where the heads are not of the prompt's kernel (90.8 ms for 512 tokens x 3,728 positions x 2,560).
pub const ATTN_S: f64 = 2.6e-12;
pub const PLAIN_ATTN: f64 = 7.0;
/// A pass of fewer tokens costs no more than one of this many: it waits for the memory, not for the arithmetic (one token x [8192, 2560] in bf16: 0.40 ms).
pub const FEW: usize = 32;
/// Whether heads of `hd` values (their values' `vd`) are those of the attention made for a prompt's tokens: whole eights, at most 128.
pub fn in_eights(hd: usize, vd: usize) -> bool {
    hd % 8 == 0 && vd % 8 == 0 && hd.max(vd) <= 128
}

/// The query heads of one key head that a launch of attention.metal's `attention_few` takes together, the most first: each reads the key head's rows once.
pub const HEADS_AT_ONCE: [usize; 6] = [8, 5, 4, 3, 2, 1];
/// The chips on which it was timed from how many query heads of one key head on matrices whose rows are the heads (attention.metal's `attention_heads`, for
/// widths of whole eights) take less time than `attention_few`: for heads up to 64 wide, and for wider ones. On the M2 (10 cores) a head alone, and two of
/// 128, took longer by matrices whose other rows stand empty.
pub const HEADS_TIMED: [(&str, [usize; 2]); 1] = [("Apple M2", [2, 3])];
/// The same on any other chip: only where the matrices' rows are half full or more, which on the chip that was timed was far from even. What is expected
/// there, not measured: a chip on which they take longer gets a line of its own above, and `[usize::MAX; 2]` keeps `attention_few` for every shape.
pub const HEADS_UNTIMED: [usize; 2] = [4, 4];

/// The least query heads of one key head, as wide as `width` (their keys or values, whichever are wider), that go by matrices on `chip`.
pub fn heads_by_matrices(chip: &str, width: usize) -> usize {
    HEADS_TIMED.iter().find(|(c, _)| *c == chip).map_or(HEADS_UNTIMED, |&(_, least)| least)[(width > 64) as usize]
}

/// The most parts of `attention_few` and `attention_heads` (their AT_PARTS), and the threadgroup memory every Apple GPU has at least. (An older GPU may give the kernel smaller
/// groups than these parts ask for: gpu.rs, `widest`. It then has fewer parts, whose sums are added in another order.)
const ATTENTION_PARTS: usize = 16;
const THREADGROUP_BYTES: usize = 32 << 10;

/// The parts these two cut `positions` in, for `heads` query heads taken together on each of `kv` key heads, their values `vd` wide: enough SIMD
/// groups that the GPU's cores keep reading (128 in all), each of at least 32 positions, whose sums (heads x vd values a part) fit beside the kernel's own
/// two values a head and part. Measured on an Apple M4 for 8 key heads of 5 query heads of 64 values at 3,728 positions: 4 parts read 49 GB/s, 8 parts 73,
/// 16 parts 92; at 256 positions 8 parts take 0.028 ms and 16 0.036.
pub fn attention_parts(kv: usize, heads: usize, vd: usize, positions: usize) -> usize {
    let fit = (THREADGROUP_BYTES - 4 * 2 * ATTENTION_PARTS * HEADS_AT_ONCE[0]) / (4 * heads * vd).max(1);
    let most = fit.min(positions / 32).clamp(1, ATTENTION_PARTS);
    128usize.div_ceil(kv).next_power_of_two().min(1 << most.ilog2())
}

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
        tokens.max(FEW) as f64 * (PRODUCT_S * self.params + ATTN_S * attn)
    }

    /// The query width `attn` counts of `heads` heads of `hd` values (their values' `vd`).
    pub fn attn_width(heads: usize, hd: usize, vd: usize) -> f64 {
        let eights = in_eights(hd, vd);
        (heads * hd.max(vd)) as f64 * if eights { 1.0 } else { PLAIN_ATTN }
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
                Body::Mixer(Mixer::Attention(a)) => Some((Self::attn_width(a.heads, a.head_dim, a.v_head_dim), a.window.unwrap_or(0))),
                _ => None,
            })
            .collect();
        PassCost { params: sh.dense + sh.head + PLAIN_PACK * routed, attn }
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
    /// products take about 1.2 s, its attention 40 x 11.4 ms at 3,728 positions and 40 x 110.5 ms at 32,768; the estimate is at or above their sum, by at
    /// most half. The chunk is sized so its pass is under the target: whole for Granite in a context of 32,768 tokens, less for a model whose matrices go by
    /// the plain kernels, and for a 27B model of 64 layers of 5,120 in a long context. A context whose one-token pass is past the most is refused in words.
    #[test]
    fn a_pass_is_sized_under_its_deadline_by_the_measured_rates() {
        let granite = PassCost { params: 3.7e9, attn: vec![(2560.0, 0); 40] };
        for (positions, measured) in [(3728, 1.2 + 40.0 * 0.0114), (32768, 1.2 + 40.0 * 0.1105)] {
            let e = granite.seconds(512, positions);
            assert!(e >= measured * 0.95 && e <= measured * 1.5, "{positions}: {e:.2} s against {measured:.2} s");
        }
        // (a token alone: about 0.070 s in bf16, by the memory's rate)
        assert!(granite.seconds(1, 64) >= 0.070 && granite.seconds(1, 64) == granite.seconds(super::FEW, 64));
        assert_eq!(granite.chunk(32768, 512).unwrap(), 512);
        assert_eq!(granite.deadline(512, 512), std::time::Duration::from_secs_f64(super::DEADLINE_FLOOR_S));
        let plain = PassCost { params: super::PLAIN_PACK * 3.7e9, ..granite.clone() };
        let t = plain.chunk(512, 512).unwrap();
        assert!(t < 512 && plain.seconds(t, 512) <= super::PASS_TARGET_S, "{t}");
        assert!(plain.deadline(512, 512).as_secs_f64() > super::DEADLINE_FLOOR_S);
        let big = PassCost { params: 27e9, attn: vec![(5120.0, 0); 64] };
        assert!(big.chunk(512, 512).unwrap() == 512 && big.chunk(32768, 512).unwrap() < 512);
        let e = granite.chunk(1 << 23, 512).unwrap_err();
        assert!(e.msg.contains("a shorter context"), "{}", e.msg);
        // (a sliding window's attention reads its window, not the context)
        let windowed = PassCost { params: 3.7e9, attn: vec![(2560.0, 4096); 40] };
        assert_eq!(windowed.seconds(1, 1 << 20), windowed.seconds(1, 4096));
        // (heads the prompt's attention does not take)
        assert_eq!(PassCost::attn_width(8, 256, 256), super::PLAIN_ATTN * PassCost::attn_width(16, 128, 128));
    }

    /// The parts of a token's attention keep their sums in the threadgroup memory with the kernel's own arrays, whatever the shape: four query heads a key
    /// head of 128 values at 512 positions and more would fill all of it by the sums of 16 parts alone, so they are 8. Granite's (five of 64) are 16.
    #[test]
    fn the_parts_of_attention_fit_the_threadgroup_memory() {
        for positions in [512, 4096, 1 << 20] {
            assert_eq!(super::attention_parts(2, 4, 128, positions), 8, "{positions}");
            assert_eq!(super::attention_parts(8, 5, 64, positions), 16, "{positions}");
        }
        for (heads, vd) in super::HEADS_AT_ONCE.iter().flat_map(|&h| (1..=256).map(move |vd| (h, vd))) {
            for (kv, positions) in [(1, 1), (1, 31), (1, 512), (2, 4096), (8, 1 << 20), (96, 1 << 20)] {
                let parts = super::attention_parts(kv, heads, vd, positions);
                let bytes = (4 * parts * heads * vd).next_multiple_of(16) + 4 * 2 * super::ATTENTION_PARTS * heads;
                assert!(parts.is_power_of_two() && parts <= 16 && bytes <= 32 << 10, "{heads} heads of {vd} over {kv}, {positions}: {parts} parts, {bytes}");
            }
        }
    }

    /// The query heads that go by matrices: the M2's own limits by its own name alone; every other chip, one of its family too, from four on.
    #[test]
    fn a_chip_that_was_not_timed_takes_matrices_from_four_heads() {
        use super::heads_by_matrices;
        assert_eq!([64, 65, 32, 128].map(|w| heads_by_matrices("Apple M2", w)), [2, 3, 2, 3]);
        for chip in ["Apple M2 Pro", "Apple M1", "Apple M4 Max", "Apple M5", ""] {
            assert_eq!([64, 128].map(|w| heads_by_matrices(chip, w)), [4, 4], "{chip}");
        }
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
