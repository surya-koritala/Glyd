//! The Metal backend (M5a, #186): the Apple GPU through Metal.framework, from Rust (objc2-metal), with the engine's own kernels in the Metal shading
//! language compiled from source when the backend starts (nothing beyond the system is needed to build or run it: no Xcode, no Metal toolchain, no MLX).
//!
//! What is here: the GPU as the planner and the doctor see it (`probe`: its name, whether its memory is the computer's, and the working set Metal
//! recommends, the most a program should keep on it); the device, its buffers in the memory the CPU and the GPU share and a pass of kernels (`gpu`);
//! the backend behind the layer-kind seam (`seam`); a dense model run whole on the GPU (`model`).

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
        model::dense_only(&d.desc)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = d;
        crate::ffi::err("the Metal backend is a Mac's")
    }
}

/// The model in `dir` on the Apple GPU (`model::MetalModel`), for sequences of up to `ctx` tokens, `users` at once; a Mac's build alone.
pub fn load(dir: &std::path::Path, c: &crate::runtime::config::ModelConfig, ctx: usize, users: usize) -> crate::ffi::Result<Box<dyn crate::conv::Gen>> {
    #[cfg(target_os = "macos")]
    {
        let mut m = model::MetalModel::load(std::sync::Arc::new(gpu::Gpu::open()?), dir, c, ctx)?;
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
