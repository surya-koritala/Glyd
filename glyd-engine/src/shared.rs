//! A GPU with no memory of its own, which holds what it works on in the computer's: NVIDIA's DGX Spark and Jetson, AMD's Strix Halo and the other processors with a GPU in them (#188). (An
//! Apple GPU's limits are Metal's: src/runtime/metal.)
//!
//! What such a GPU may still take is not what its driver calls free. The driver leaves out the memory the system holds file pages in and gives back when asked, which after a model's files
//! were read is most of it: a Spark that has just read a 60 GB model says 50 GB free where 110 can be had. The system's own word for that is MemAvailable, and the margin the planner keeps for
//! the system (`plan::host_margin`) comes off it, as a GPU that takes all of it leaves none for the programs beside it.
//!
//! AMD's are of two kinds. The firmware sets a part of the memory apart for the GPU (the carve-out, 512 MB to 96 GB of a Strix Halo's 128), which the system never sees: the driver's word for it
//! stands. Where that part is small, the kernel's driver gives the GPU the computer's memory instead, up to a limit of its own (the GTT; `ttm.pages_limit`), and the driver's word is the limit
//! less what this GPU holds: no more of it is there than the system has available.

use std::path::Path;

/// Where a GPU that shares the computer's memory has its own from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    /// The computer's memory, as much of it as there is (NVIDIA).
    System,
    /// The computer's memory up to the kernel's limit for GPUs (AMD's GTT).
    Limited,
    /// A part of the memory set apart for the GPU by the firmware (AMD's carve-out).
    Apart,
}

impl Pool {
    /// Its name in the doctor's report.
    pub fn word(self) -> &'static str {
        match self {
            Pool::System => "system",
            Pool::Limited => "kernel-limit",
            Pool::Apart => "carve-out",
        }
    }

    /// What a load may take of the pool of `total` bytes, where the driver says `free` of it are free, the system `available` of the computer's, and `margin` are kept for the system.
    pub fn free(self, total: u64, free: u64, available: Option<u64>, margin: u64) -> u64 {
        let Some(available) = available else { return free };
        match self {
            Pool::System => available.saturating_sub(margin).min(total),
            Pool::Limited => available.saturating_sub(margin).min(free),
            Pool::Apart => free,
        }
    }
}

/// The pool of an integrated GPU of AMD's whose runtime says it has `total` bytes, where the firmware set `apart` bytes apart for it (None: the kernel does not say): the carve-out where the
/// runtime's count is no more than that. Unknown is the computer's memory, the figure that never promises more than there is.
pub fn amd_pool(total: u64, apart: Option<u64>) -> Pool {
    match apart {
        Some(a) if total <= a => Pool::Apart,
        _ => Pool::Limited,
    }
}

/// What the firmware set apart for the GPU at PCI address `at` (`0000:c4:00.0`): amdgpu's `mem_info_vram_total` under `sys` (/sys).
pub fn carve_out(sys: &Path, at: &str) -> Option<u64> {
    std::fs::read_to_string(sys.join("bus/pci/devices").join(at).join("mem_info_vram_total")).ok()?.trim().parse().ok()
}

/// Whether the system is a Linux inside Windows (WSL), whose own memory says nothing of what the GPU's driver, Windows', may take: `release` is the kernel's (/proc/sys/kernel/osrelease).
pub fn is_wsl(release: &str) -> bool {
    release.to_ascii_lowercase().contains("microsoft")
}

/// The memory the system could give now, the control group's limit aside (the GPU's memory is not counted in a group): None on WSL, and where the system does not say.
pub fn available() -> Option<u64> {
    if is_wsl(&std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default()) {
        return None;
    }
    crate::offload::parse_meminfo(&crate::os::meminfo()?)
}

/// The doctor's line on such a GPU: whose memory it is, the limit, and how to move it. `total` and `free` are the GPU's as Glyd counts them, `margin` what is kept for the system.
pub fn words(pool: Pool, total: u64, free: u64, margin: u64) -> String {
    let gib = |b: u64| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64);
    match pool {
        Pool::System => format!(
            "the GPU has none of its own and takes the computer's: {} of {} for a model now, the file cache counted (the system gives it back), {} kept for the system (--host-margin GIB sets it)",
            gib(free),
            gib(total),
            gib(margin)
        ),
        Pool::Limited => format!(
            "the GPU has none of its own to speak of and takes the computer's, up to the kernel's limit of {}: {} for a model now, {} kept for the system (--host-margin GIB sets it). To raise the \
             limit, start Linux with ttm.pages_limit=N (pages of 4 KiB: 262144 are 1 GiB)",
            gib(total),
            gib(free),
            gib(margin)
        ),
        Pool::Apart => format!(
            "{} of the computer's memory are set apart for the GPU by the firmware, {} of them free. The firmware's setup changes it (UMA frame buffer size); with a small one there, Linux gives \
             the GPU the computer's memory up to ttm.pages_limit",
            gib(total),
            gib(free)
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const G: u64 = 1 << 30;

    #[test]
    fn a_gpu_without_memory_of_its_own_may_take_what_the_system_can_give_back() {
        // (a Spark that has read a model's files: the driver counts the file cache as used)
        assert_eq!(Pool::System.free(119 * G, 50 * G, Some(110 * G), 6 * G), 104 * G);
        // (other programs hold most of it: the driver's own count is no floor)
        assert_eq!(Pool::System.free(119 * G, 20 * G, Some(8 * G), 6 * G), 2 * G);
        assert_eq!(Pool::System.free(119 * G, 20 * G, Some(4 * G), 6 * G), 0);
        // (a limit below the memory there is: never more than the GPU has in all)
        assert_eq!(Pool::System.free(30 * G, 20 * G, Some(60 * G), 6 * G), 30 * G);
        // (WSL, or a system that does not say: the driver's word)
        assert_eq!(Pool::System.free(119 * G, 50 * G, None, 6 * G), 50 * G);
    }

    #[test]
    fn amds_carve_out_is_the_gpus_and_its_kernel_limit_is_the_computers() {
        // Strix Halo of 128 GB, 96 set apart in the firmware: the runtime says 96, and the system has 32 in all
        assert_eq!(amd_pool(96 * G, Some(96 * G)), Pool::Apart);
        assert_eq!(Pool::Apart.free(96 * G, 92 * G, Some(20 * G), 6 * G), 92 * G);
        // 512 MB set apart: the runtime says the kernel's limit, half the memory unless it is raised
        assert_eq!(amd_pool(62 * G, Some(G / 2)), Pool::Limited);
        assert_eq!(Pool::Limited.free(62 * G, 61 * G, Some(110 * G), 6 * G), 61 * G);
        assert_eq!(Pool::Limited.free(120 * G, 119 * G, Some(100 * G), 6 * G), 94 * G);
        // the kernel does not say what is set apart: no more than the system has
        assert_eq!(amd_pool(96 * G, None), Pool::Limited);
    }

    /// (Linux's folders by name: Windows takes no `:` in one)
    #[cfg(unix)]
    #[test]
    fn the_carve_out_is_read_from_the_gpus_own_folder() {
        let sys = std::env::temp_dir().join(format!("glyd-shared-{}", std::process::id()));
        let at = sys.join("bus/pci/devices/0000:c4:00.0");
        std::fs::create_dir_all(&at).unwrap();
        std::fs::write(at.join("mem_info_vram_total"), "536870912\n").unwrap();
        assert_eq!(carve_out(&sys, "0000:c4:00.0"), Some(G / 2));
        assert_eq!(carve_out(&sys, "0000:c5:00.0"), None);
        std::fs::remove_dir_all(&sys).unwrap();
    }

    #[test]
    fn a_linux_inside_windows_is_known_by_its_kernel() {
        assert!(is_wsl("6.6.87.2-microsoft-standard-WSL2") && !is_wsl("6.14.0-1015-nvidia"));
    }

    #[test]
    fn the_line_says_whose_memory_it_is_and_how_the_limit_moves() {
        assert!(words(Pool::System, 119 * G, 104 * G, 6 * G).contains("104.0 GiB of 119.0 GiB for a model now"));
        assert!(words(Pool::Limited, 62 * G, 61 * G, 6 * G).contains("ttm.pages_limit=N"));
        assert!(words(Pool::Apart, 96 * G, 92 * G, 6 * G).contains("set apart for the GPU by the firmware, 92.0 GiB of them free"));
    }
}
