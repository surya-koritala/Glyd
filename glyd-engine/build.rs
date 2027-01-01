// The engine's own CUDA kernels (kernels/engine.cu) compiled by nvcc into a fatbin that the binary embeds and loads
// with the driver (cuModuleLoadData): no CUDA runtime is linked, and no nvcc is needed to build the rest. Without nvcc
// the fatbin is empty and the CUDA paths report that the build has no kernels (`cargo check` works on any machine).
//
// GLYD_ENGINE_ARCHS: the architectures to build for, as nvcc's numbers (default "80 86 89 90a", and the compute_80 PTX; "75": Turing); NVCC: the compiler.
// GLYD_ENGINE_RELEASE=1 (release-gpu.yml): the machine code for 75, 80, 86, 89, 90a, 100 and 120 (and 110, Jetson Thor, in an aarch64 build) and the compute_89 PTX (a GPU newer than these gets its code compiled by the driver); a build without nvcc,
// or with an nvcc that has no Blackwell, is an error.
// NVCC12: a CUDA 12.9 (or newer 12) nvcc, with the one in NVCC (CUDA 13) or on PATH: the kernels are built a second time, uncompressed (a fatbin compressed for size needs a driver of
// CUDA 12.4 or newer), as engine12.fatbin, which the binary loads on a driver that reports CUDA 12 (cfg `kernels12`: dev.rs picks by the driver's version, machine.rs says what the build runs on).
// Without NVCC12 the build carries the one nvcc's kernels, and the cfg `kernels12` where that nvcc is CUDA 12's. The cfg `tensor_map_128`: NVCC (the main fatbin's) is CUDA 13's, whose cuda.h
// aligns a CUtensorMap to 128 bytes (CUDA 12's: 64), and src/device.rs's TensorMap follows it.
// Every build keeps the names engine.cu gives its kernels (the source is open: a release build is this source as it reads).
//
// GLYD_HIP: the packages for AMD's GPUs, in place of NVIDIA's (`1`: no nvcc is needed) or beside them (`also`: one program for both). kernels/engine.cu by hipcc (HIPCC: hipcc, or a
// script that runs a clang with HIP as hipcc would), a package a generation (`AMD_GENERATIONS`) with the code objects of its targets among GLYD_HIP_ARCHS: the default is every
// RDNA 2 GPU (gfx10-3-generic: the RX 6000 cards and the small GPU inside a desktop Ryzen), every RDNA 3 one (gfx11-generic: the RX 7000 cards, Strix Halo and the other 11.5 ones),
// every RDNA 4 one (gfx12-generic: the RX 9000 cards), CDNA 3 (gfx942: MI300A, MI300X, MI325X) and CDNA 4 (gfx950: MI350X, MI355X). Which vendor's GPUs the program runs on it finds as it starts (src/vendor).
//
// GLYD_HIP_RUNTIME=FILE: AMD's HIP runtime as the release has it (scripts/hip_runtime.sh makes hip-runtime-VERSION.tar.gz), whose sha256 and size the program knows: src/amd.rs brings
// it where an AMD GPU waits for it. A build without it brings none.
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The packages for AMD's GPUs (GLYD_HIP), those the cache has taken from it, the others compiled side by side.
fn amd_packages(out_dir: &Path, cache: Option<&Path>) -> Vec<Built> {
    let hipcc = PathBuf::from(env::var_os("HIPCC").unwrap_or_else(|| "hipcc".into()));
    let archs = env::var("GLYD_HIP_ARCHS").unwrap_or_else(|_| "gfx10-3-generic gfx11-generic gfx12-generic gfx942 gfx950".to_string());
    let mut v: Vec<Built> = Vec::new();
    for a in archs.split_whitespace() {
        let Some((generation, _)) = AMD_GENERATIONS.iter().find(|(_, of)| a.starts_with(of)) else {
            panic!("GLYD_HIP_ARCHS: {a} is of no generation the kernels are written for (gfx10.3, gfx11, gfx12, gfx94, gfx95)");
        };
        let name = format!("rocm-{generation}");
        if !v.iter().any(|b| b.name == name) {
            // (what HIP says of a version: seven digits after the major one. 6.4: the first with every function the engine calls, and one that loads a generic target's code)
            v.push(Built { name: name.clone(), amd: true, toolkit: String::new(), archs: Vec::new(), ptx: 0, driver: 60_400_000, file: PathBuf::new() });
        }
        v.iter_mut().find(|b| b.name == name).unwrap().archs.push(a.to_string());
    }
    let (sources, toolkit) = (sources_digest(), kernel_cache::toolkit(&says(&hipcc)));
    std::thread::scope(|s| {
        for b in &mut v {
            let (hipcc, sources, toolkit) = (&hipcc, sources.clone(), toolkit.clone());
            s.spawn(move || {
                let file = format!("{}.fatbin", b.name);
                b.file = out_dir.join(&file);
                let of = kernel_cache::Of { sources, options: hip_options(&b.archs), toolkit };
                if !cached(cache, &file, &of, &b.file) {
                    hip(hipcc, &of.options, &b.file);
                    keep(cache, &file, &of, &b.file);
                }
            });
        }
    });
    v
}

/// hipcc's options for `archs`.
fn hip_options(archs: &[String]) -> Vec<String> {
    // (the device code alone; the loops clang does not unroll are warned of by the hundred)
    let mut options: Vec<String> = ["-x", "hip", "--cuda-device-only", "-O3", "-std=c++17", "-Wno-pass-failed"].map(String::from).to_vec();
    for a in archs {
        options.push(format!("--offload-arch={a}"));
        if !a.starts_with("gfx9") {
            // (RDNA in waves of 32, the kernels' warps; CDNA has waves of 64 alone, two warps each: gpu/hip.h)
            options.extend([format!("-Xarch_{a}"), "-mno-wavefrontsize64".to_string()]);
        }
    }
    options
}

/// One of AMD's packages: kernels/engine.cu with these options (`hip_options`), one bundle of code objects at `out`, which the HIP runtime takes its GPU's from.
fn hip(hipcc: &Path, options: &[String], out: &Path) {
    let mut cmd = Command::new(hipcc);
    let ok = cmd
        .args(options)
        .arg("-o")
        .arg(out)
        .arg("kernels/engine.cu")
        .status()
        .unwrap_or_else(|e| panic!("{}: {e} (GLYD_HIP builds the AMD kernels with hipcc: set HIPCC)", hipcc.display()));
    assert!(ok.success(), "{} failed on kernels/engine.cu ({})", hipcc.display(), options.join(" "));
}

/// Whether GLYD_ENGINE_FATBIN_CACHE's folder has the kernels `file` made of the same (`kernel_cache::Of`), copied to `out` then. One made of something else is said, and compiled anew.
fn cached(cache: Option<&Path>, file: &str, of: &kernel_cache::Of, out: &Path) -> bool {
    let Some(hit) = cache.map(|c| c.join(file)) else { return false };
    let name = file.trim_end_matches(".fatbin");
    match kernel_cache::take(&hit, of) {
        None => false,
        Some(Err(why)) => {
            println!("cargo:warning=glyd-engine: {name} in GLYD_ENGINE_FATBIN_CACHE {why}: compiled anew ({})", hit.display());
            false
        }
        Some(Ok(kernels)) => {
            std::fs::write(out, kernels).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
            println!("cargo:warning=glyd-engine: {name} from GLYD_ENGINE_FATBIN_CACHE ({})", hit.display());
            true
        }
    }
}

/// The kernels at `out`, just compiled, left in that folder for the next build.
fn keep(cache: Option<&Path>, file: &str, of: &kernel_cache::Of, out: &Path) {
    if let Some(c) = cache {
        std::fs::create_dir_all(c)
            .and_then(|_| std::fs::read(out))
            .and_then(|kernels| kernel_cache::keep(&c.join(file), &kernels, of))
            .unwrap_or_else(|e| panic!("{}: {e}", c.display()));
    }
}

/// What a compiler's `--version` says; nothing where it does not run.
fn says(compiler: &Path) -> String {
    Command::new(compiler).arg("--version").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()
}

/// The digest of the kernels' sources (`kernel_cache::sources_digest`).
fn sources_digest() -> String {
    kernel_cache::sources_digest(Path::new("kernels"), Path::new("../gpu"))
}

fn find_nvcc() -> Option<PathBuf> {
    if let Some(n) = env::var_os("NVCC") {
        return Some(PathBuf::from(n));
    }
    // (nvcc.exe where the build runs on Windows)
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    if let Some(home) = env::var_os("CUDA_HOME").or_else(|| env::var_os("CUDA_PATH")) {
        let p = Path::new(&home).join("bin").join(exe);
        if p.exists() {
            return Some(p);
        }
    }
    let path = env::var_os("PATH")?;
    env::split_paths(&path).map(|d| d.join(exe)).find(|p| p.exists())
}

#[path = "build/kernel_types.rs"]
mod kernel_types;

#[path = "build/kernel_cache.rs"]
mod kernel_cache;

/// `crate::kt` (src/lib.rs): a type for each kernel of kernels/*.cu, written to OUT_DIR on every build, with or without a CUDA compiler.
fn write_kernel_types() {
    println!("cargo:rerun-if-changed=build/kernel_types.rs");
    println!("cargo:rerun-if-changed=build/kernel_cache.rs");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir("kernels")
        .expect("kernels/")
        .map(|e| e.expect("an entry of kernels/").path())
        .filter(|p| p.extension().is_some_and(|x| x == "cu"))
        .collect();
    files.sort();
    let sources: Vec<(String, String)> =
        files.iter().map(|p| (p.file_name().expect("a name").to_string_lossy().into_owned(), std::fs::read_to_string(p).expect("a kernel source"))).collect();
    let out = kernel_types::generate(&sources).unwrap_or_else(|e| panic!("the kernels' types: {e}"));
    let dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    std::fs::write(std::path::Path::new(&dir).join("kernel_types.rs"), out).expect("kernel_types.rs written");
}

/// `runtime::generic::options::FILES` (src/runtime/generic/options.rs): each family's options file of families/ (what its files do not settle), its name
/// and its text, in name order, written to OUT_DIR on every build. A family is added by adding its file: no list names them.
fn write_family_options() {
    println!("cargo:rerun-if-changed=families");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir("families")
        .expect("families/")
        .map(|e| e.expect("an entry of families/").path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    files.sort();
    let mut out = String::from(
        "/// Each options file of glyd-engine/families/: its name and its text, in name order (written by build.rs).\npub const FILES: &[(&str, &str)] = &[\n",
    );
    for p in &files {
        let name = p.file_name().expect("a name").to_string_lossy().into_owned();
        out.push_str(&format!("    ({name:?}, include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/families/{name}\"))),\n"));
    }
    out.push_str("];\n");
    let dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    std::fs::write(std::path::Path::new(&dir).join("family_options.rs"), out).expect("family_options.rs written");
}

fn main() {
    // R9's MLX spike (src/runtime/mlx.rs): mlx-c, where the `mlx` feature is on
    if env::var_os("CARGO_FEATURE_MLX").is_some() {
        let prefix = env::var("MLX_PREFIX").unwrap_or_else(|_| "/opt/homebrew".into());
        println!("cargo:rustc-link-search=native={prefix}/lib");
        println!("cargo:rerun-if-env-changed=MLX_PREFIX");
    }
    write_kernel_types();
    write_family_options();
    // (the whole folder, and the headers beside it: three files that the list below had forgotten could be changed and were not compiled where a target folder is kept)
    for watched in kernel_cache::watched(Path::new("kernels"), Path::new("../gpu")) {
        println!("cargo:rerun-if-changed={}", watched.display());
    }
    println!("cargo:rerun-if-changed=kernels/engine.cu");
    println!("cargo:rerun-if-changed=kernels/qwen35.cu");
    println!("cargo:rerun-if-changed=kernels/moe.cu");
    println!("cargo:rerun-if-changed=kernels/residual.cu");
    println!("cargo:rerun-if-changed=kernels/moe_rows.cu");
    println!("cargo:rerun-if-changed=kernels/moe_hb.cu");
    println!("cargo:rerun-if-changed=kernels/moe_hbg.cu");
    println!("cargo:rerun-if-changed=kernels/nemotron.cu");
    println!("cargo:rerun-if-changed=kernels/scan.cu");
    println!("cargo:rerun-if-changed=kernels/scan_hopper.cu");
    println!("cargo:rerun-if-changed=kernels/short_conv.cu");
    println!("cargo:rerun-if-changed=kernels/guesses.cu");
    println!("cargo:rerun-if-changed=kernels/block_draft.cu");
    println!("cargo:rerun-if-changed=kernels/delta.cu");
    println!("cargo:rerun-if-changed=kernels/delta_channels.cu");
    println!("cargo:rerun-if-changed=kernels/held.cu");
    println!("cargo:rerun-if-changed=kernels/lora.cu");
    println!("cargo:rerun-if-changed=kernels/glm.cu");
    println!("cargo:rerun-if-changed=kernels/glm_cb.cu");
    println!("cargo:rerun-if-changed=kernels/mla.cu");
    println!("cargo:rerun-if-changed=kernels/picks.cu");
    println!("cargo:rerun-if-changed=kernels/kimi.cu");
    println!("cargo:rerun-if-changed=kernels/dsv4.cu");
    println!("cargo:rerun-if-changed=kernels/muse.cu");
    println!("cargo:rerun-if-changed=kernels/cb2_prefill.cu");
    println!("cargo:rerun-if-changed=kernels/experts.cu");
    println!("cargo:rerun-if-changed=kernels/experts_tile.cu");
    println!("cargo:rerun-if-changed=kernels/experts_hopper.cu");
    println!("cargo:rerun-if-changed=kernels/calibrate.cu");
    println!("cargo:rerun-if-changed=kernels/skinny.cu");
    println!("cargo:rerun-if-changed=kernels/gguf_rows.cu");
    println!("cargo:rerun-if-changed=kernels/mix_parts.cu");
    println!("cargo:rerun-if-changed=kernels/mix_many.cu");
    println!("cargo:rerun-if-changed=kernels/mix_plain.cu");
    println!("cargo:rerun-if-changed=kernels/tile.cu");
    println!("cargo:rerun-if-changed=kernels/few_rows.cu");
    println!("cargo:rerun-if-changed=kernels/whole_rows.cu");
    println!("cargo:rerun-if-changed=kernels/qwen4x.cu");
    println!("cargo:rerun-if-changed=kernels/vision.cu");
    println!("cargo:rerun-if-changed=kernels/tower.cu");
    println!("cargo:rerun-if-changed=kernels/gemma4.cu");
    println!("cargo:rerun-if-changed=kernels/attn.cu");
    println!("cargo:rerun-if-changed=kernels/attn_prep.cu");
    println!("cargo:rerun-if-changed=kernels/prompt_attn.cu");
    println!("cargo:rerun-if-changed=kernels/step_attn.cu");
    println!("cargo:rerun-if-changed=kernels/mla_tiles.cu");
    println!("cargo:rerun-if-changed=kernels/row_steps.cu");
    println!("cargo:rerun-if-changed=kernels/steps.h");
    println!("cargo:rerun-if-changed=kernels/tp.cu");
    println!("cargo:rerun-if-changed=kernels/gemm_idx.h");
    println!("cargo:rerun-if-changed=kernels/causal_conv.h");
    println!("cargo:rerun-if-changed=../gpu/hip.h");
    println!("cargo:rerun-if-changed=../gpu/warp_emu.h");
    println!("cargo:rerun-if-changed=../gpu/glyd_gpu_kernels.h");
    println!("cargo:rerun-if-changed=kernels/fold.cu");
    println!("cargo:rerun-if-changed=kernels/dense_hopper.cu");
    println!("cargo:rerun-if-changed=kernels/step_hopper.cu");
    println!("cargo:rerun-if-changed=kernels/fed_hopper.cu");
    println!("cargo:rerun-if-env-changed=GLYD_HIP");
    println!("cargo:rerun-if-env-changed=GLYD_HIP_ARCHS");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=GLYD_HIP_RUNTIME");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=GLYD_ENGINE_ARCHS");
    println!("cargo:rerun-if-env-changed=GLYD_ENGINE_LINEINFO");
    println!("cargo:rerun-if-env-changed=GLYD_ENGINE_RELEASE");
    // GLYD_SOURCE_COMMIT: the commit the sources are (release.yml's), which /v1/glyd/info says; a build not given one says none
    println!("cargo:rerun-if-env-changed=GLYD_SOURCE_COMMIT");
    println!("cargo:rustc-env=GLYD_SOURCE_COMMIT={}", env::var("GLYD_SOURCE_COMMIT").unwrap_or_default());
    println!("cargo::rustc-check-cfg=cfg(no_kernels)");
    println!("cargo::rustc-check-cfg=cfg(kernels12)");
    println!("cargo::rustc-check-cfg=cfg(tensor_map_128)");
    println!("cargo::rustc-check-cfg=cfg(fp4_blocks)");
    println!("cargo:rerun-if-env-changed=NVCC12");
    println!("cargo:rerun-if-env-changed=GLYD_ENGINE_FATBIN_CACHE");
    println!("cargo:rerun-if-env-changed=GLYD_ENGINE_NVCC_THREADS");
    println!("cargo:rerun-if-env-changed=GLYD_ENGINE_CORE");
    println!("cargo:rerun-if-env-changed=GLYD_ENGINE_PACKAGES");
    // GLYD_ENGINE_FATBIN_CACHE=DIR: a package's kernels found there (cuda13-ada.fatbin ...: `PACKAGES`) are taken in place of compiling them, and those compiled are left there.
    // Each file says what it was made of (build/kernel_cache.rs), and one of other sources, options or another toolkit's release is compiled anew.
    // The workflows key DIR's cache by the kernels' sources, this file and the toolkits, so a build whose kernels did not change skips nvcc.
    let cache = env::var_os("GLYD_ENGINE_FATBIN_CACHE").filter(|d| !d.is_empty()).map(PathBuf::from);
    // GLYD_ENGINE_NVCC_THREADS=N: nvcc compiles N architectures at once (each takes its own memory)
    let threads = env::var("GLYD_ENGINE_NVCC_THREADS").ok().and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(1).max(1);
    // GLYD_ENGINE_PACKAGES="cuda13-ada cuda12-ada": these packages of NVIDIA kernels alone, for a build that leaves them in GLYD_ENGINE_FATBIN_CACHE for another
    // (release.yml's jobs, one for each generation, whose packages the programs of every system are then built with)
    let only: Option<Vec<String>> =
        env::var("GLYD_ENGINE_PACKAGES").ok().map(|v| v.split_whitespace().map(String::from).collect()).filter(|v: &Vec<_>| !v.is_empty());
    // GLYD_ENGINE_CORE=1: the program without the kernels, which knows each package made with it by its sha256 and fetches the one its GPU takes (src/backend.rs)
    let core = env::var_os("GLYD_ENGINE_CORE").is_some_and(|v| v == "1");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let sources = sources_digest();
    println!("cargo:rustc-env=GLYD_KERNEL_SOURCES={sources}");
    let release = env::var_os("GLYD_ENGINE_RELEASE").is_some_and(|v| v == "1");
    if release && env::var_os("GLYD_ENGINE_LINEINFO").is_some() {
        panic!("GLYD_ENGINE_RELEASE=1 with GLYD_ENGINE_LINEINFO: a release build has no line information in its machine code");
    }
    let hip = env::var("GLYD_HIP").unwrap_or_default();
    let amd = match hip.as_str() {
        "" | "0" => Vec::new(),
        "1" | "also" => amd_packages(&out_dir, cache.as_deref()),
        other => panic!("GLYD_HIP={other}: 1 builds the kernels for AMD's GPUs in place of NVIDIA's, also builds them beside NVIDIA's"),
    };
    if hip == "1" {
        println!("cargo:rustc-env=GLYD_ENGINE_SASS="); // (no NVIDIA machine code in an AMD build)
        write_packages(&out_dir, &amd, core);
        return;
    }
    // (WebAssembly, the guide's fit calculator: no GPU runs there, so no kernel is built for it, nvcc or none)
    let wasm = env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|a| a == "wasm32");
    let Some(nvcc) = find_nvcc().filter(|_| !wasm) else {
        if release || !amd.is_empty() {
            panic!("GLYD_ENGINE_RELEASE=1 or GLYD_HIP=also: no nvcc found (set NVCC or CUDA_HOME): such a build has its CUDA kernels");
        }
        write_packages(&out_dir, &[], false);
        println!("cargo:rustc-env=GLYD_ENGINE_SASS=");
        println!("cargo:rustc-cfg=no_kernels");
        if !wasm {
            println!("cargo:warning=glyd-engine: no nvcc found (set NVCC or CUDA_HOME): built without its CUDA kernels");
        }
        return;
    };
    // the architectures this nvcc has (nvcc --list-gpu-arch: compute_80 ...): a release build takes Blackwell's too, and refuses an nvcc without them
    let known = Command::new(&nvcc).arg("--list-gpu-arch").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let has = |a: &str| known.lines().any(|l| l.trim() == format!("compute_{a}"));
    let mut archs = env::var("GLYD_ENGINE_ARCHS").unwrap_or_else(|_| "80 86 89 90a".to_string());
    // (compiled for plain 90, the products made of Hopper's own instructions are a trap each, and an H100 is given them all the same: a lossless model ends in a launch failure)
    if archs.split_whitespace().any(|a| a == "90") {
        panic!("GLYD_ENGINE_ARCHS=\"{archs}\": 90 lacks the instructions of the matrix products an H100 or an H200 runs, which are built as 90a: write 90a");
    }
    if release && env::var_os("GLYD_ENGINE_ARCHS").is_none() {
        for a in ["75", "100", "120"] {
            if !has(a) {
                panic!("GLYD_ENGINE_RELEASE=1: this nvcc has no compute_{a} (CUDA 12.8 to 13 have them all): a release build needs it");
            }
            archs.push_str(&format!(" {a}"));
        }
        // Jetson Thor (sm_110, CUDA 13) is an Arm computer: the aarch64 build takes its machine code, which an x86_64 build would carry for no GPU it can run on.
        // (sm_120 is built as it is, not as the family target sm_120f: for these kernels the two are the same machine code, byte for byte in size and in the list nvcc's cuobjdump gives,
        // and sm_120 code runs on compute capability 12.0 and 12.1, GB10 included; the sm_120a code that does not run on 12.1 is not built.)
        if env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|a| a == "aarch64") && has("110") {
            archs.push_str(" 110");
        }
    }
    // an nvcc's CUDA major version (`nvcc --version`: "release 13.0, V13.0.88"): each fatbin's flags and the tensor maps' alignment follow it, so a build stops where nvcc does not say it
    let major = |nvcc: &Path| {
        let v = says(nvcc);
        v.split("release ")
            .nth(1)
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or_else(|| panic!("{}: no CUDA version in what `nvcc --version` says ({v:?})", nvcc.display()))
    };
    // CUtensorMap (cuda.h), the parameter of Hopper's kernels that src/device.rs's TensorMap makes: 128 bytes, aligned to 64 by CUDA 12's cuda.h and to 128 by CUDA 13's.
    // The binary's maps are aligned as the main fatbin's toolkit aligns them (cfg `tensor_map_128`), which a CUDA 12 fatbin's 64 divides; each nvcc's compile of
    // kernels/fold.cu holds its own cuda.h to the alignment said here for it (GLYD_TENSOR_MAP_ALIGN).
    let map_align = |nvcc: &Path| if major(nvcc) >= 13 { 128 } else { 64 };
    // one package's kernels, kernels/engine.cu compiled by `nvcc` for `archs` (or as PTX): CUDA 13's compressed for size, CUDA 12's (`cuda12`) not compressed at all (a driver
    // below CUDA 12.4 cannot read a compressed fatbin)
    let compile = |nvcc: &Path, name: &str, codes: &[String], cuda12: bool| -> PathBuf {
        let file = format!("{name}.fatbin");
        let out = out_dir.join(&file);
        let mut options: Vec<String> = ["-fatbin", "-O3", "-std=c++17", "--expt-relaxed-constexpr"].map(String::from).to_vec();
        options.push(format!("-DGLYD_TENSOR_MAP_ALIGN={}", map_align(nvcc)));
        if env::var_os("GLYD_ENGINE_LINEINFO").is_some() {
            options.push("-lineinfo".to_string()); // (for a profiler: it makes the fatbin several times larger)
        }
        options.push(if cuda12 { "--compress-mode=none" } else { "--compress-mode=size" }.to_string());
        options.extend(codes.iter().flat_map(|c| ["-gencode".to_string(), c.clone()]));
        let of = kernel_cache::Of { sources: sources.clone(), options, toolkit: kernel_cache::toolkit(&says(nvcc)) };
        if cached(cache.as_deref(), &file, &of, &out) {
            return out;
        }
        let mut cmd = Command::new(nvcc);
        cmd.args(&of.options).arg("-o").arg(&out);
        if cfg!(windows) {
            // (the host compiler's own, so not among the options a package is known by: the Windows build takes the packages compiled on Linux)
            // (MSVC says C++98 in `__cplusplus` whatever /std is, and cuda.h gives CUtensorMap its alignas only from C++11 on: without this a Windows compile
            // aligns the map to 8 and kernels/fold.cu's assertion of the alignment said above fails)
            cmd.args(["-Xcompiler", "/Zc:__cplusplus"]);
        }
        cmd.arg("kernels/engine.cu");
        if !cmd.status().unwrap_or_else(|e| panic!("{}: {e}", nvcc.display())).success() {
            panic!("nvcc ({}) failed on kernels/engine.cu for {name}", nvcc.display());
        }
        keep(cache.as_deref(), &file, &of, &out);
        out
    };
    // the packages of one toolkit: a generation's machine code each (`GENERATIONS`), and the PTX of a GPU newer than all of them, which the driver compiles at load
    // (a release build: Ada's; a development build with Ampere's machine code: Ampere's)
    let wanted = |nvcc: &Path, archs: &str, cuda12: bool| -> Vec<Built> {
        let toolkit = major(nvcc);
        let mut v: Vec<Built> = Vec::new();
        for (generation, of) in GENERATIONS {
            let here: Vec<&str> = archs.split_whitespace().filter(|a| of.contains(&number(a))).collect();
            if !here.is_empty() {
                // (Blackwell's code is CUDA 12.8's and later, which a driver of 12.8 loads; the others' a driver of 12.2)
                let driver = if toolkit >= 13 {
                    13000
                } else if here.iter().any(|a| number(a) >= 100) {
                    12080
                } else {
                    12020
                };
                v.push(Built {
                    name: format!("cuda{toolkit}-{generation}"),
                    amd: false,
                    toolkit: toolkit.to_string(),
                    archs: here.iter().map(|a| a.to_string()).collect(),
                    ptx: 0,
                    driver,
                    file: PathBuf::new(),
                });
            }
        }
        let ptx = if release {
            89
        } else if archs.split_whitespace().any(|a| a == "80") {
            80
        } else {
            0
        };
        if ptx > 0 {
            let driver = if toolkit >= 13 { 13000 } else { 12020 };
            v.push(Built {
                name: format!("cuda{toolkit}-newer"),
                amd: false,
                toolkit: toolkit.to_string(),
                archs: Vec::new(),
                ptx,
                driver,
                file: PathBuf::new(),
            });
        }
        v.retain(|b| only.as_ref().is_none_or(|o| o.contains(&b.name)));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done = std::sync::Mutex::new(vec![PathBuf::new(); v.len()]);
        std::thread::scope(|s| {
            for _ in 0..threads.min(v.len()) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(b) = v.get(i) else { return };
                    let codes: Vec<String> = match b.ptx {
                        0 => b.archs.iter().map(|a| format!("arch=compute_{a},code=sm_{a}")).collect(),
                        p => vec![format!("arch=compute_{p},code=compute_{p}")],
                    };
                    let file = compile(nvcc, &b.name, &codes, cuda12);
                    done.lock().unwrap()[i] = file;
                });
            }
        });
        for (b, f) in v.iter_mut().zip(done.into_inner().unwrap()) {
            b.file = f;
        }
        v
    };
    let primary12 = major(&nvcc) < 13;
    let mut packages = wanted(&nvcc, &archs, primary12);
    if map_align(&nvcc) == 128 {
        println!("cargo:rustc-cfg=tensor_map_128");
    }
    // the packages for drivers that report CUDA 12 (none without NVCC12)
    let mut kernels12 = primary12;
    if let Some(nvcc12) = env::var_os("NVCC12").map(PathBuf::from) {
        if major(&nvcc12) >= 13 {
            panic!("NVCC12={}: this nvcc is CUDA {}'s, not 12's", nvcc12.display(), major(&nvcc12));
        }
        let known12 = Command::new(&nvcc12).arg("--list-gpu-arch").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        // (Jetson Thor's sm_110 is CUDA 13's alone, and a driver that reports CUDA 12 runs no Thor: the CUDA 12 packages leave it out)
        const CUDA13_ONLY: &[&str] = &["110"];
        let wanted12: Vec<&str> = archs.split_whitespace().filter(|a| !CUDA13_ONLY.contains(&a.trim_end_matches(|c| c == 'a' || c == 'f'))).collect();
        // (Blackwell's code needs CUDA 12.8: the build refuses an older one, as the CUDA 13 build refuses an nvcc without it)
        let archs12: Vec<&str> =
            wanted12.iter().copied().filter(|a| known12.lines().any(|l| l.trim() == format!("compute_{}", a.trim_end_matches(['a', 'f'])))).collect(); // (nvcc lists compute_90, and takes 90a)
        if release && archs12.len() != wanted12.len() {
            panic!(
                "GLYD_ENGINE_RELEASE=1: NVCC12 has no compute_{{{}}}: a release build needs CUDA 12.8 or newer",
                wanted12.iter().filter(|a| !archs12.contains(a)).copied().collect::<Vec<_>>().join(", ")
            );
        }
        if !primary12 {
            packages.extend(wanted(&nvcc12, &archs12.join(" "), true));
        }
        kernels12 = true;
    }
    if let Some(name) = only.iter().flatten().find(|n| !packages.iter().any(|b| b.name == **n)) {
        panic!("GLYD_ENGINE_PACKAGES: this build makes no package {name}");
    }
    if kernels12 {
        println!("cargo:rustc-cfg=kernels12");
    }
    packages.extend(amd);
    // (the block-scaled FP4 instruction is the consumer Blackwell family's own target's, not sm_120's: kernels/fp4_blocks.cu. In every package of that generation, or in none)
    let mut twelve = packages.iter().filter(|b| !b.amd).flat_map(|b| &b.archs).filter(|a| matches!(number(a), 120 | 121)).peekable();
    if twelve.peek().is_some() && twelve.all(|a| a.ends_with('f')) {
        println!("cargo:rustc-cfg=fp4_blocks");
    }
    write_packages(&out_dir, &packages, core);
    // the machine code the binary carries, which the refusal of a GPU it has no code for says
    println!("cargo:rustc-env=GLYD_ENGINE_SASS={}", archs.split_whitespace().map(|a| format!("sm_{a}")).collect::<Vec<_>>().join(" "));
}

/// The GPU generations a package of kernels is made for: its name, and the compute capabilities of its machine code.
const GENERATIONS: &[(&str, &[u32])] =
    &[("turing", &[75]), ("ampere", &[80, 86, 87]), ("ada", &[89]), ("hopper", &[90]), ("blackwell", &[100, 103, 110, 120, 121])];

/// AMD's generations a package is made for: its name, and what the names of its targets start with.
const AMD_GENERATIONS: &[(&str, &str)] =
    &[("rdna2", "gfx103"), ("rdna2", "gfx10-3"), ("rdna3", "gfx11"), ("rdna4", "gfx12"), ("cdna3", "gfx94"), ("cdna4", "gfx95")];

/// The GPUs an AMD target's code runs on, by the two numbers the HIP runtime says of one (gfx1150: 11 and 5: 115): a generic RDNA 3 target's are 11.0 and 11.5 (its GPUs are
/// gfx1100 to gfx1103 and gfx1150 to gfx1153), every other target's its own.
fn amd_gpus(target: &str) -> Vec<u32> {
    match target {
        "gfx10-3-generic" => vec![103],
        "gfx11-generic" => vec![110, 115],
        "gfx12-generic" => vec![120],
        t => {
            // (gfx942: 9.4, step 2; gfx1100: 11.0, step 0: the last digit is the step)
            let digits = t.trim_start_matches("gfx");
            let n = digits.get(..digits.len().saturating_sub(1)).and_then(|d| d.parse().ok());
            vec![n.unwrap_or_else(|| panic!("GLYD_HIP_ARCHS: {t} is no target of the kernels'"))]
        }
    }
}

/// The number of an architecture as nvcc names it (`90a`: 90).
fn number(arch: &str) -> u32 {
    arch.trim_end_matches(|c: char| c.is_ascii_alphabetic()).parse().unwrap_or(0)
}

/// A package of kernels built: its name (`cuda13-ada`), whether it is for AMD's GPUs, the toolkit's major version (CUDA's), the machine code in it (or the PTX: `ptx`), the oldest
/// driver that loads it (as the driver says its version) and the file.
struct Built {
    name: String,
    amd: bool,
    toolkit: String,
    archs: Vec<String>,
    ptx: u32,
    driver: i32,
    file: PathBuf,
}

/// The table of the packages made with this build, `MADE` in OUT_DIR/packages.rs (src/backend.rs includes it): each with its kernels in the program or, in a `core` build, its sha256
/// and size alone.
fn write_packages(out_dir: &Path, packages: &[Built], core: bool) {
    use sha2::Digest as _;
    let mut t = String::from("pub static MADE: &[Made] = &[\n");
    for b in packages {
        let bytes = std::fs::read(&b.file).unwrap_or_else(|e| panic!("{}: {e}", b.file.display()));
        let sha: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        let gpus: Vec<u32> = if b.amd { b.archs.iter().flat_map(|a| amd_gpus(a)).collect() } else { b.archs.iter().map(|a| number(a)).collect() };
        let archs: Vec<String> = gpus.iter().map(u32::to_string).collect();
        let codes: Vec<String> = if b.amd { b.archs.clone() } else { gpus.iter().map(|a| format!("sm_{a}")).collect() };
        let vendor = if b.amd { "Amd" } else { "Nvidia" };
        let image = if core { "&[]".to_string() } else { format!("include_bytes!({:?})", b.file.display().to_string()) };
        t.push_str(&format!(
            "    Made {{ name: {:?}, vendor: Vendor::{vendor}, toolkit: {:?}, codes: &{codes:?}, archs: &[{}], ptx: {}, driver: {}, sha256: {sha:?}, size: {}, image: {image} }},\n",
            b.name,
            b.toolkit,
            archs.join(", "),
            b.ptx,
            b.driver,
            bytes.len()
        ));
    }
    t.push_str("];\n");
    t.push_str(&format!("/// Whether this program was built without its kernels (GLYD_ENGINE_CORE=1).\npub const CORE: bool = {core};\n"));
    t.push_str(&hip_runtime());
    std::fs::write(out_dir.join("packages.rs"), t).unwrap();
}

/// `HIP`, AMD's runtime as the release has it (GLYD_HIP_RUNTIME, a file of scripts/hip_runtime.sh's): its version, by the file's name, its sha256 and size, the bytes its tar has, and
/// the sha256 of each file in it.
fn hip_runtime() -> String {
    use sha2::Digest as _;
    let Some(file) = env::var_os("GLYD_HIP_RUNTIME").filter(|f| !f.is_empty()).map(PathBuf::from) else {
        return "pub static HIP: Option<Hip> = None;\n".to_string();
    };
    println!("cargo:rerun-if-changed={}", file.display());
    let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let version = name.strip_prefix("hip-runtime-").and_then(|n| n.strip_suffix(".tar.gz"));
    let version = version.unwrap_or_else(|| panic!("GLYD_HIP_RUNTIME={}: scripts/hip_runtime.sh makes hip-runtime-VERSION.tar.gz", file.display()));
    let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("GLYD_HIP_RUNTIME={}: {e}", file.display()));
    let sum = |b: &[u8]| sha2::Sha256::digest(b).iter().map(|b| format!("{b:02x}")).collect::<String>();
    let mut tar = Vec::new();
    std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(&bytes[..]), &mut tar).unwrap_or_else(|e| panic!("GLYD_HIP_RUNTIME={}: {e}", file.display()));
    // (a ustar of plain files, as the script writes it: a header of 512 bytes, the file, and what fills its last 512)
    let (mut files, mut at) = (Vec::new(), 0);
    while tar.get(at).is_some_and(|b| *b != 0) {
        let text = |a: usize, n: usize| String::from_utf8_lossy(&tar[at + a..at + a + n]).trim_matches(|c| c == '\0' || c == ' ').to_string();
        let (name, size) = (text(0, 100), usize::from_str_radix(&text(124, 12), 8).expect("a size in the runtime's tar"));
        assert!(tar[at + 156] == b'0' && !name.contains('/'), "GLYD_HIP_RUNTIME={}: {name} is not a plain file", file.display());
        files.push((name, sum(&tar[at + 512..at + 512 + size])));
        at += 512 + size.div_ceil(512) * 512;
    }
    let (sha, size, unpacked) = (sum(&bytes), bytes.len(), tar.len());
    format!("pub static HIP: Option<Hip> = Some(Hip {{ version: {version:?}, sha256: {sha:?}, size: {size}, unpacked: {unpacked}, files: &{files:?} }});\n")
}
