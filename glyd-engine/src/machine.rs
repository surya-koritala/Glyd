//! Whether this engine runs a model on this computer, said before anything is downloaded (`glyd-engine preflight MODEL`): the checks of the GPU a run would use, of its driver, of the
//! model's config.json, of the disks, and of what the lossless KV cache takes. A run that fails one is refused in words before it starts. Pure functions of what the driver and the files
//! report, so that every branch is a host test.

use crate::dev::Gpu;
use crate::ui::{gb, Refusal};
use crate::weights::Config;

/// The CUDA version a driver of the series 580 reports (13.0): what a build with CUDA 13's kernels alone runs on.
pub const DRIVER_MIN: i32 = 13000;

/// Whether this build carries CUDA 12's kernels too (build.rs: NVCC12 built them, or the nvcc was CUDA 12's: cfg `kernels12`): it then runs on a driver of CUDA 12.2 (series 535), and on
/// CUDA 12.8 (570) for Blackwell, whose code CUDA 12 has from 12.8.
pub const KERNELS12: bool = cfg!(kernels12);

/// The oldest driver, as the CUDA version it reports, that a build runs a GPU of compute capability `cc` on: where it has CUDA 12's kernels 12.2 (Blackwell, compute capability 10 and 12: 12.8), else 13.0.
pub const fn driver_min_for(kernels12: bool, cc: (i32, i32)) -> i32 {
    if !kernels12 {
        DRIVER_MIN
    } else if cc.0 >= 10 {
        12080
    } else {
        12020
    }
}

/// `driver_min_for` this build.
pub fn driver_min(cc: (i32, i32)) -> i32 {
    driver_min_for(KERNELS12, cc)
}

/// What `run`, `serve` and `fit` say on a GPU whose driver reports CUDA `driver` (12090 for 12.9) where the build carries the CUDA 12 kernels beside the CUDA 13 ones
/// (`both`, a release's): the driver takes the CUDA 12 kernels (src/backend.rs `score`; a CUDA build loads no GPU library), and says why and
/// how fast. Measured 2026-11-23: gemma-4-12B at wren on an RTX 4080 SUPER with the CUDA 12 pair against the CUDA 13 one, every load of the bench's gate suite
/// within 0.3% (decode and prompt). None on a driver of CUDA 13, or a build with one pair.
pub fn cuda12_note(driver: i32, both: bool) -> Option<String> {
    (both && driver > 0 && driver < 13000).then(|| {
        format!(
            "this driver (the {} series) reports CUDA {}.{}, not 13, so the engine runs its CUDA 12 kernels; they measured as fast as the CUDA 13 ones (gemma-4-12B on an RTX 4080 SUPER, within 0.3%). A driver of 580 or newer runs the CUDA 13 ones.",
            driver_series(driver),
            driver / 1000,
            driver % 1000 / 10
        )
    })
}

/// The driver series that reports CUDA version `cuda` (13000 for 13.0): 580 for CUDA 13.0, 575 for 12.9, 570 for 12.8, 550 for 12.4, 535 for 12.2.
pub fn driver_series(cuda: i32) -> i32 {
    match cuda {
        13000.. => 580,
        12090.. => 575,
        12080.. => 570,
        12040.. => 550,
        12020.. => 535,
        _ => 525,
    }
}

/// "CUDA 13.0 (driver 580 or newer)": what the engine needs on a GPU of compute capability `cc`, as the refusals say it.
pub fn driver_need(cc: (i32, i32)) -> String {
    driver_need_for(KERNELS12, cc)
}

/// `driver_need` for a build with or without CUDA 12's kernels.
pub fn driver_need_for(kernels12: bool, cc: (i32, i32)) -> String {
    let min = driver_min_for(kernels12, cc);
    format!("CUDA {}.{} (driver {} or newer)", min / 1000, min % 1000 / 10, driver_series(min))
}

/// What a refusal of a model this engine does not run says to do: another model, and the command that tells, before anything is downloaded, whether the engine runs one.
pub const ANOTHER_MODEL: &str = "Pick a model of a family this engine runs: glyd supports MODEL says whether it runs one, before anything is downloaded";

/// The architectures the engine plans for (`std::env::consts::ARCH`): an aarch64 computer (GH200, GB200, DGX Spark, Jetson Thor, an Arm workstation) is planned as an x86_64 one is, and is
/// refused, as one is, only by its GPU: the compute capability and the driver (#459). Another architecture is refused here.
pub const ARCHS: &[&str] = &["x86_64", "aarch64"];

/// The architectures CI builds the engine on and runs its host-side unit tests on, with no GPU (ci.yml: `ubuntu-24.04-arm` for aarch64, where the CPU expert kernels run as NEON): what a
/// refusal by `ARCHS` of another architecture says is proven where.
pub const ARCHS_BUILT: &[&str] = &["x86_64", "aarch64"];

/// The most query heads that share a KV head, which the engine's attention takes.
pub const MAX_GROUP: usize = 8;

/// The room kept on a disk beyond what a first run writes.
const SPARE: u64 = 1 << 30;

fn cannot(what: impl Into<String>, fix: impl Into<String>) -> Refusal {
    Refusal::unsupported(what, fix)
}

/// Whether `word` is in `text` between characters that are not letters, digits or underscores (a regular expression's `\bword\b`).
fn has_word(text: &str, word: &str) -> bool {
    let (b, w) = (text.as_bytes(), word.len());
    let in_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    text.match_indices(word).any(|(i, _)| (i == 0 || !in_word(b[i - 1])) && (i + w == b.len() || !in_word(b[i + w])))
}

/// A slice of a GPU (Multi-Instance GPU), which the driver names so ("NVIDIA A100-SXM4-40GB MIG 1g.5gb").
fn is_mig(name: &str) -> bool {
    has_word(name, "MIG")
}

/// The oldest NVIDIA GPU the engine has kernels for, by its compute capability: Turing (T4, the RTX 20 series; gpu/turing.h has what it lacks of
/// Ampere's machine code). Volta (7.0) is older: its tensor cores have not the products the kernels are made of.
pub const OLDEST: (i32, i32) = (7, 5);

/// Whether an NVIDIA GPU of compute capability `cc` is one the engine runs on.
pub fn new_enough(cc: (i32, i32)) -> bool {
    cc >= OLDEST
}

/// What is said of an older one, and what to do.
pub fn too_old(name: &str, cc: (i32, i32)) -> (String, &'static str) {
    (
        format!("{name} (compute capability {}.{}) is older than the engine runs on", cc.0, cc.1),
        "glyd run needs the Turing generation or newer: T4, RTX 20, 30, 40 and 50 series, A10, A100, L4, L40S, H100",
    )
}

/// The GPU a run uses: the one with the most free memory among those new enough (`new_enough`) that are not a MIG slice, and where there is none of those the freest of the new
/// enough, then the freest (the earlier release's choice, which this one keeps). With the same room, the first. The driver lists the GPUs CUDA_VISIBLE_DEVICES names, in its order, and no
/// others.
pub fn pick(gpus: &[Gpu]) -> Option<&Gpu> {
    let capable: Vec<&Gpu> = gpus.iter().filter(|g| new_enough(g.cc)).collect();
    let usable: Vec<&Gpu> = capable.iter().copied().filter(|g| !is_mig(&g.name)).collect();
    let set = if !usable.is_empty() {
        usable
    } else if !capable.is_empty() {
        capable
    } else {
        gpus.iter().collect()
    };
    set.into_iter().reduce(|best, g| if g.free > best.free { g } else { best })
}

/// Why this engine does not run a model on this GPU, or None where it does: a MIG slice or a card older than Turing, the architecture of the computer (`ARCHS`), and the driver (CUDA 13, or
/// 12.2 where the build carries CUDA 12's kernels). Every GPU of Turing or later is the engine's, measured on or not (#214, #190). `arch` is `std::env::consts::ARCH`.
pub fn gpu_refusal(g: &Gpu, arch: &str) -> Option<Refusal> {
    gpu_refusal_on(ARCHS, g, arch)
}

fn gpu_refusal_on(archs: &[&str], g: &Gpu, arch: &str) -> Option<Refusal> {
    if is_mig(&g.name) {
        return Some(cannot(format!("{} is a MIG slice of a GPU, which this engine does not size", g.name), "Use the whole GPU"));
    }
    if !new_enough(g.cc) {
        let (what, fix) = too_old(&g.name, g.cc);
        return Some(cannot(what, fix));
    }
    if !archs.contains(&arch) {
        let what = if ARCHS_BUILT.contains(&arch) {
            format!("this engine builds and passes its unit tests on {arch} computers (CI, without a GPU), but has not run a model on one yet ({})", g.name)
        } else {
            format!("this engine has not run on {arch} computers yet ({})", g.name)
        };
        return Some(cannot(what, format!("It runs on {} computers so far", archs.join(" and "))));
    }
    if g.driver < driver_min(g.cc) {
        return Some(cannot(
            format!("the NVIDIA driver here runs CUDA {}.{}, and this engine's kernels need {}", g.driver / 1000, g.driver % 1000 / 10, driver_need(g.cc)),
            driver_fix(g.driver, g.cc),
        ));
    }
    None
}

/// What a GPU under Windows' WDDM needs saying: it can be given more memory than it has, as system memory the driver pages in without an error, and the run is then many times slower than
/// the plan says. `free` and `total`: the GPU's memory now and in all, in bytes. Returns what is found and the fix: the driver's setting that makes an allocation that does not fit fail.
pub fn wddm_note(name: &str, free: u64, total: u64, held: Option<u64>) -> (String, String) {
    // (from 1 GiB: less is the display's and this look's own)
    let others = held.filter(|h| *h >= 1 << 30).map_or(String::new(), |h| {
        format!(
            ". The programs on it hold {} now, which that free memory does not leave out: Windows moves an idle program's to the computer's memory when a model needs the room, and programs that work at once share the GPU",
            gb(h)
        )
    });
    (
        format!(
            "{name} runs under Windows' WDDM: an allocation past its {} free (of {}) is given system memory without an error, and a run that does that is many times slower than the plan says{others}",
            gb(free),
            gb(total)
        ),
        format!("The plans keep {} more of the GPU free here than on Linux. Set NVIDIA Control Panel, Manage 3D settings, CUDA - Sysmem Fallback Policy, to 'Prefer No Sysmem Fallback' (driver 536 or newer): an allocation that does not fit then fails with the memory said; close programs that hold GPU memory (the browser, games) before a large model", gb(crate::plan::WDDM_EXTRA)),
    )
}

/// The exact update for a driver below `driver_min(cc)` (`driver`: the CUDA version it reports, 12080 for 12.8): the series to install and how.
pub fn driver_fix(driver: i32, cc: (i32, i32)) -> String {
    let have = format!("the driver here runs CUDA {}.{}", driver / 1000, driver % 1000 / 10);
    let series = driver_series(driver_min(cc));
    format!(
        "{have}; the engine's kernels need {}: on Ubuntu `sudo apt install nvidia-driver-{series}` (or `sudo ubuntu-drivers install`) and reboot, elsewhere the installer at https://www.nvidia.com/drivers",
        driver_need(cc)
    )
}

/// Why the model's shape does not fit the engine's KV cache, or None: its attention heads take 128 values, and up to `MAX_GROUP` query heads share a KV head.
pub fn config_refusal(name: &str, c: &Config) -> Option<Refusal> {
    if c.head_dim != 128 {
        return Some(cannot(format!("{name}: its attention heads have {} values, and the engine's KV cache takes 128", c.head_dim), ANOTHER_MODEL));
    }
    if c.kv_heads == 0 || !c.heads.is_multiple_of(c.kv_heads) || c.heads / c.kv_heads > MAX_GROUP {
        return Some(cannot(
            format!("{name} has {} query heads to {} KV heads, and the engine takes up to {MAX_GROUP} to one", c.heads, c.kv_heads),
            ANOTHER_MODEL,
        ));
    }
    None
}

/// Why the disks cannot take what a first run writes, or None. `download`: the bytes of the model still to be fetched into the models' folder; `pack`: the bytes of the packed copy the engine's
/// cache is to take (0 where it is made already); `models` and `cache`: the free bytes of the disks holding the two (None where that cannot be told); `same`: they are one filesystem, where
/// the two sums add. A gibibyte is left over on each.
pub fn disk_refusal(name: &str, models: Option<u64>, cache: Option<u64>, same: bool, download: u64, pack: u64) -> Option<Refusal> {
    let fix =
        "Free some space, keep the models on another drive: HF_HOME=/path/on/that/drive, or read the weights from the Hub as the model loads, with no copy \
               on the disk: --load-mode stream";
    let short = |free: Option<u64>, need: u64| free.filter(|&f| need > 0 && f < need + SPARE);
    if same {
        let free = models.or(cache);
        return short(free, download + pack).map(|f| {
            cannot(format!("the disk has {} left, and the first run of {name} writes {} (the download and the packed copy)", gb(f), gb(download + pack)), fix)
        });
    }
    if let Some(f) = short(models, download) {
        return Some(cannot(format!("the disk holding the downloaded models has {} left, and {name} takes {} to download", gb(f), gb(download)), fix));
    }
    short(cache, pack).map(|f| {
        cannot(
            format!("the disk holding the engine's cache has {} left, and the packed copy of {name} takes {}", gb(f), gb(pack)),
            "Free some space, or put the cache on another drive: GLYD_CACHE=/path/on/that/drive",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #151: a driver of CUDA 12 under a build with both kernels is told why it runs the CUDA 12 ones, how fast they measured, and what runs the CUDA 13 ones;
    /// a driver of CUDA 13, or a build with one pair, is told nothing.
    #[test]
    fn a_fallback_to_the_cuda_12_kernels_is_said_with_its_speed() {
        let n = cuda12_note(12090, true).unwrap();
        assert!(n.contains("575 series") && n.contains("CUDA 12.9") && n.contains("as fast as the CUDA 13") && n.contains("580"), "{n}");
        assert!(cuda12_note(12040, true).unwrap().contains("CUDA 12.4"));
        assert_eq!((cuda12_note(13000, true), cuda12_note(12090, false), cuda12_note(0, true)), (None, None, None));
    }

    fn gpu(name: &str, cc: (i32, i32), free_gib: u64, driver: i32) -> Gpu {
        Gpu { name: name.to_string(), cc, sms: 80, total: free_gib << 30, free: free_gib << 30, driver, count: 1, ordinal: 0, shares: None }
    }

    fn qwen3_8b() -> Config {
        Config {
            hidden: 4096,
            layers: 36,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 12288,
            vocab: 151936,
            eps: 1e-6,
            rope_theta: 1e6,
            max_pos: 40960,
            tie: false,
            eos: vec![],
            held: None,
        }
    }

    #[test]
    fn the_freest_gpu_is_the_one_a_run_uses() {
        let a100 = Gpu { ordinal: 0, ..gpu("NVIDIA A100-SXM4-80GB", (8, 0), 70, 13000) };
        let l4 = Gpu { ordinal: 1, ..gpu("NVIDIA L4", (8, 9), 22, 13000) };
        assert_eq!(pick(&[a100.clone(), l4.clone()]).unwrap().ordinal, 0);
        // the A100 is busy: the L4 has more room
        let busy = Gpu { free: 5 << 30, ..a100.clone() };
        assert_eq!(pick(&[busy.clone(), l4.clone()]).unwrap().ordinal, 1);
        // the same room: the first
        let twin = Gpu { ordinal: 1, ..a100.clone() };
        assert_eq!(pick(&[a100.clone(), twin.clone()]).unwrap().ordinal, 0);
        assert_eq!(pick(&[twin.clone(), a100.clone()]).unwrap().ordinal, 1);
        // an older card with the most memory is not the one to use while a new enough one is there; a MIG slice is not either
        let v100 = Gpu { ordinal: 0, ..gpu("Tesla V100-SXM2-32GB", (7, 0), 90, 13000) };
        assert_eq!(pick(&[v100.clone(), l4.clone()]).unwrap().ordinal, 1);
        let mig = Gpu { ordinal: 0, ..gpu("NVIDIA A100-SXM4-40GB MIG 1g.5gb", (8, 0), 100, 13000) };
        assert_eq!(pick(&[mig.clone(), l4.clone()]).unwrap().ordinal, 1);
        // where there is nothing else: the freest new enough (a MIG slice), then the freest of all
        assert_eq!(pick(std::slice::from_ref(&mig)).unwrap().ordinal, 0);
        let v100b = Gpu { ordinal: 1, free: 8 << 30, ..v100.clone() };
        assert_eq!(pick(&[v100b.clone(), v100.clone()]).unwrap().ordinal, 0);
        assert!(pick(&[]).is_none());
    }

    /// Every GPU of Turing or later with a driver new enough is the engine's, whether it was measured on or not; a MIG slice, a card older than Turing, an architecture the engine has
    /// not run on and an old driver are refused, in that order.
    #[test]
    #[cfg(not(kernels12))] // (a driver of CUDA 12.x is below this build's minimum only where it carries CUDA 13's kernels alone)
    fn every_reason_a_gpu_is_refused_for_and_the_order_they_are_said_in() {
        let said = |g: Gpu, arch: &str| gpu_refusal(&g, arch).map(|r| (r.code, r.what));
        for (name, cc) in [
            ("Tesla T4", (7, 5)),
            ("NVIDIA L4", (8, 9)),
            ("NVIDIA A100-SXM4-80GB", (8, 0)),
            ("NVIDIA H100 80GB HBM3", (9, 0)),
            ("NVIDIA GeForce RTX 4080 SUPER", (8, 9)),
            ("NVIDIA GeForce RTX 4090", (8, 9)),
            ("NVIDIA L40S", (8, 9)),
            ("NVIDIA A10", (8, 6)),
            ("NVIDIA B200", (10, 0)),
            ("NVIDIA GeForce RTX 5090", (12, 0)),
            ("Some Future GPU 9000", (8, 9)),
        ] {
            assert!(said(gpu(name, cc, 24, 13000), "x86_64").is_none(), "{name}");
        }
        // a slice, a card that is too old
        assert!(said(gpu("NVIDIA A100-SXM4-40GB MIG 1g.5gb", (8, 0), 5, 13000), "x86_64").unwrap().1.contains("MIG slice"));
        let old = said(gpu("Tesla V100-SXM2-16GB", (7, 0), 15, 13000), "x86_64").unwrap();
        assert!(old.0 == 3 && old.1.contains("7.0") && old.1.contains("older"), "{old:?}");
        // an aarch64 computer (a GH200 is a Grace and a Hopper) is planned as an x86_64 one: what its GPU decides, nothing for the architecture; another architecture is refused for itself
        let gh200 = gpu("NVIDIA GH200 480GB", (9, 0), 90, 13000);
        assert_eq!(said(gh200.clone(), "aarch64"), said(gh200, "x86_64"));
        let other = said(gpu("NVIDIA GH200 480GB", (9, 0), 90, 13000), "riscv64").unwrap();
        assert!(other.1.contains("has not run on riscv64 computers yet") && !other.1.contains("unit tests"), "{other:?}");
        let built = gpu_refusal_on(&["x86_64"], &gpu("NVIDIA GH200 480GB", (9, 0), 90, 13000), "aarch64").unwrap();
        assert!(built.what.contains("passes its unit tests on aarch64") && built.fix == "It runs on x86_64 computers so far", "{built:?}");
        // the driver: the CUDA 12 drivers (550 to 575) the earlier release accepted
        for (driver, text) in [(12040, "CUDA 12.4"), (12080, "CUDA 12.8"), (12090, "CUDA 12.9")] {
            let r = said(gpu("NVIDIA L4", (8, 9), 22, driver), "x86_64").unwrap();
            assert!(r.0 == 3 && r.1.contains(text) && r.1.contains("580"), "{r:?}");
        }
        assert!(said(gpu("NVIDIA L4", (8, 9), 22, 13000), "x86_64").is_none() && said(gpu("NVIDIA L4", (8, 9), 22, 13020), "x86_64").is_none());
        // a slice with an old driver is told for the slice, which comes first
        assert!(said(gpu("NVIDIA A100-SXM4-40GB MIG 1g.5gb", (8, 0), 5, 12080), "x86_64").unwrap().1.contains("MIG slice"));
    }

    #[test]
    fn the_shape_of_a_model_the_cache_takes() {
        assert!(config_refusal("Qwen3-8B", &qwen3_8b()).is_none());
        assert!(config_refusal("Qwen3-32B", &Config { heads: 64, ..qwen3_8b() }).is_none()); // (8 to a KV head: the most)
        let small_head = config_refusal("x", &Config { head_dim: 64, ..qwen3_8b() }).unwrap();
        assert!(small_head.code == 3 && small_head.what.contains("64 values"), "{small_head}");
        let wide = config_refusal("x", &Config { heads: 72, ..qwen3_8b() }).unwrap();
        assert!(wide.code == 3 && wide.what.contains("72 query heads"), "{wide}");
        assert!(config_refusal("x", &Config { heads: 30, kv_heads: 8, ..qwen3_8b() }).is_some());
        assert!(config_refusal("x", &Config { kv_heads: 0, ..qwen3_8b() }).is_some());
    }

    #[test]
    fn the_disks_for_a_first_run() {
        let gb = |n: u64| n * 1_000_000_000;
        // Qwen3-8B: 16.4 GB to download, 12.4 GB packed
        let (dl, pk) = (16_381_470_720u64, 12_400_000_000u64);
        // one disk: both together, and a gibibyte over
        assert!(disk_refusal("Qwen3-8B", Some(gb(50)), Some(gb(50)), true, dl, pk).is_none());
        let r = disk_refusal("Qwen3-8B", Some(gb(20)), Some(gb(20)), true, dl, pk).unwrap();
        assert!(r.code == 3 && r.what.contains("20.0 GB left") && r.what.contains("28.8 GB") && r.what.contains("the download and the packed copy"), "{r}");
        // the download alone fits 20 GB; with the pack made already, nothing more is written
        assert!(disk_refusal("Qwen3-8B", Some(gb(20)), Some(gb(20)), true, dl, 0).is_none());
        // the model cached already (nothing to download) and a pack to make
        assert!(disk_refusal("Qwen3-8B", Some(gb(20)), Some(gb(20)), true, 0, pk).is_none());
        assert!(disk_refusal("Qwen3-8B", Some(gb(13)), Some(gb(13)), true, 0, pk).is_some());
        // two disks: each on its own
        assert!(disk_refusal("Qwen3-8B", Some(gb(20)), Some(gb(14)), false, dl, pk).is_none());
        let r = disk_refusal("Qwen3-8B", Some(gb(10)), Some(gb(500)), false, dl, pk).unwrap();
        assert!(r.what.contains("downloaded models") && r.what.contains("10.0 GB left"), "{r}");
        let r = disk_refusal("Qwen3-8B", Some(gb(500)), Some(gb(12)), false, dl, pk).unwrap();
        assert!(r.what.contains("engine's cache") && r.what.contains("12.4 GB") && r.fix.contains("GLYD_CACHE"), "{r}");
        // a disk that cannot be asked (not Linux) is not a reason
        assert!(disk_refusal("m", None, None, true, dl, pk).is_none() && disk_refusal("m", None, None, false, dl, pk).is_none());
        // a spare gibibyte: exactly the sum is not enough
        assert!(disk_refusal("m", Some(gb(10)), None, true, gb(10) - (1 << 30), 0).is_none());
        assert!(disk_refusal("m", Some(gb(10)), None, true, gb(10) - (1 << 30) + 1, 0).is_some());
    }

    /// No refusal names another runner (there is none since v0.36.0): each says what can be done with this engine, which is another model, the driver's update or
    /// another computer.
    #[test]
    #[cfg(not(kernels12))] // (a driver of CUDA 12.x is below this build's minimum only where it carries CUDA 13's kernels alone)
    fn a_refusal_names_no_other_runner() {
        let rs = [
            gpu_refusal(&gpu("NVIDIA L4", (8, 9), 22, 13000), "riscv64").unwrap(),
            gpu_refusal(&gpu("NVIDIA L4", (8, 9), 22, 12080), "x86_64").unwrap(),
            config_refusal("x", &Config { heads: 72, ..qwen3_8b() }).unwrap(),
        ];
        for r in &rs {
            for word in ["vLLM", "vllm", "Python", "pip ", "GLYD_WITH_VLLM", "GLYD_ENGINE="] {
                assert!(!r.fix.contains(word) && !r.what.contains(word), "{word}: {r:?}");
            }
        }
        assert!(rs[0].fix.contains("x86_64 and aarch64") && rs[2].fix.contains("glyd supports MODEL"), "{rs:?}");
        // the driver's update is exact: what it has, what the engine needs, and the command
        let fix = &rs[1].fix;
        assert!(fix.contains("runs CUDA 12.8") && fix.contains("CUDA 13.0") && fix.contains("580") && fix.contains("nvidia-driver-580"), "{fix}");
    }

    /// `doctor` fails on a driver below `DRIVER_MIN` and says the update; a new enough one passes.
    #[test]
    #[cfg(not(kernels12))] // (a driver of CUDA 12.x is below this build's minimum only where it carries CUDA 13's kernels alone)
    fn doctor_fails_a_driver_below_the_minimum() {
        let said = crate::cli::driver_problem(&gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 16, 12080)).unwrap();
        assert!(said.contains("runs CUDA 12.8") && said.contains("driver 580 or newer") && said.contains("sudo apt install nvidia-driver-580"), "{said}");
        assert!(crate::cli::driver_problem(&gpu("x", (8, 9), 16, DRIVER_MIN)).is_none() && crate::cli::driver_problem(&gpu("x", (8, 9), 16, 13020)).is_none());
    }
    /// A build with CUDA 12's kernels runs on a driver of CUDA 12.2 (535), Blackwell on 12.8 (570); a build with CUDA 13's alone on 13.0 (580), whatever the GPU.
    #[test]
    fn the_driver_minimum_follows_the_kernels_the_build_carries() {
        for cc in [(8, 0), (8, 6), (8, 9), (9, 0)] {
            assert_eq!(driver_min_for(true, cc), 12020, "{cc:?}");
            assert_eq!(driver_min_for(false, cc), 13000, "{cc:?}");
        }
        for cc in [(10, 0), (12, 0), (12, 1)] {
            assert_eq!(driver_min_for(true, cc), 12080, "{cc:?}");
            assert_eq!(driver_min_for(false, cc), 13000, "{cc:?}");
        }
        assert_eq!(driver_need_for(true, (8, 9)), "CUDA 12.2 (driver 535 or newer)");
        assert_eq!(driver_need_for(true, (12, 0)), "CUDA 12.8 (driver 570 or newer)");
        assert_eq!(driver_need_for(false, (8, 9)), "CUDA 13.0 (driver 580 or newer)");
        for (cuda, series) in [(12000, 525), (12020, 535), (12040, 550), (12060, 550), (12080, 570), (12090, 575), (13000, 580), (13020, 580)] {
            assert_eq!(driver_series(cuda), series, "{cuda}");
        }
    }

    /// A GPU the build has no code for is told so, with the code the build carries and the way out; the driver is not the fix.
    #[test]
    fn a_gpu_with_no_code_is_not_told_to_update_the_driver() {
        let g = gpu("NVIDIA GeForce RTX 3050", (8, 6), 6, 13020);
        let said = crate::cli::no_code_for(&g);
        assert!(said.contains("this build has no code for NVIDIA GeForce RTX 3050") && said.contains("8.6") && !said.contains("update"), "{said}");
        let fix = crate::cli::no_code_fix(&g);
        assert!(fix.contains("GLYD_ENGINE_ARCHS=86") && !fix.to_lowercase().contains("driver") && !fix.contains("vLLM"), "{fix}");
    }
}
