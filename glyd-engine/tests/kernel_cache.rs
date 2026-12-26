//! The compiled kernels a build leaves for the next one (build/kernel_cache.rs): taken for the same sources, options and toolkit, and for nothing else.

#[path = "../build/kernel_cache.rs"]
mod kernel_cache;

use kernel_cache::{keep, sources_digest, take, toolkit, Of};
use std::path::{Path, PathBuf};

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("glyd-kernel-cache-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("kernels")).unwrap();
    std::fs::create_dir_all(d.join("gpu")).unwrap();
    d
}

fn of(d: &Path, options: &[&str], by: Option<&str>) -> Of {
    Of {
        sources: sources_digest(&d.join("kernels"), &d.join("gpu")),
        options: options.iter().map(|o| o.to_string()).collect(),
        toolkit: by.map(str::to_string),
    }
}

#[test]
fn kernels_of_other_sources_are_not_taken() {
    let d = folder("sources");
    let (one, two, kept) = (d.join("kernels/one.cu"), d.join("kernels/two.h"), d.join("cuda13-ada.fatbin"));
    std::fs::write(&one, "void a() {}").unwrap();
    std::fs::write(&two, "int b;").unwrap();
    let now = || take(&kept, &of(&d, &["-O3"], Some("cuda 13.0")));
    assert!(now().is_none());
    // (what the kernels hold does not matter, the line's own words too)
    let kernels = b"\x50\xed\x55\xba\nglyd-kernels a b\n\0\xff".to_vec();
    keep(&kept, &kernels, &of(&d, &["-O3"], Some("cuda 13.0"))).unwrap();
    assert_eq!(now(), Some(Ok(kernels.clone())));
    let refused = |what: &str| {
        let e = now().unwrap().expect_err(what);
        assert!(e.contains("other sources"), "{what}: {e}");
    };
    std::fs::write(&two, "int c;").unwrap();
    refused("a header changed");
    std::fs::write(&two, "int b;").unwrap();
    assert_eq!(now(), Some(Ok(kernels.clone())));
    std::fs::write(d.join("kernels/three.cu"), "").unwrap();
    refused("a source more");
    std::fs::remove_file(d.join("kernels/three.cu")).unwrap();
    std::fs::rename(&one, d.join("kernels/other.cu")).unwrap();
    refused("a source of another name");
    std::fs::rename(d.join("kernels/other.cu"), &one).unwrap();
    std::fs::write(d.join("gpu/beside.h"), "").unwrap();
    refused("a header of the library beside them");
    std::fs::remove_file(d.join("gpu/beside.h")).unwrap();
    // (the library's own kernels are none of the engine's)
    std::fs::write(d.join("gpu/library.cu"), "").unwrap();
    assert_eq!(now(), Some(Ok(kernels.clone())));
    // compiled anew, the file is of the new ones, and nothing else is left in the folder
    std::fs::write(&one, "void a() { }").unwrap();
    keep(&kept, b"new", &of(&d, &["-O3"], Some("cuda 13.0"))).unwrap();
    assert_eq!(now(), Some(Ok(b"new".to_vec())));
    assert_eq!(std::fs::read_dir(&d).unwrap().count(), 3);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn kernels_of_other_options_or_another_toolkit_are_not_taken() {
    let d = folder("options");
    let kept = d.join("cuda13-ada.fatbin");
    keep(&kept, b"k", &of(&d, &["-O3", "arch=89"], Some("cuda 13.0"))).unwrap();
    let with = |options: &[&str], by: Option<&str>| take(&kept, &of(&d, options, by)).unwrap();
    assert_eq!(with(&["-O3", "arch=89"], Some("cuda 13.0")), Ok(b"k".to_vec()));
    // (where no compiler can be asked, it is the sources and the options that count)
    assert_eq!(with(&["-O3", "arch=89"], None), Ok(b"k".to_vec()));
    for options in [&["-O3"][..], &["-O3", "arch=90a"], &["-O3arch=89"], &["arch=89", "-O3"], &["-O3", "arch=89", "-lineinfo"]] {
        assert!(with(options, Some("cuda 13.0")).unwrap_err().contains("other options"), "{options:?}");
    }
    let e = with(&["-O3", "arch=89"], Some("cuda 13.1")).unwrap_err();
    assert!(e.contains("cuda 13.0") && e.contains("cuda 13.1"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_file_that_does_not_say_what_it_is_of_is_not_taken() {
    let d = folder("no-line");
    let kept = d.join("cuda13-ada.fatbin");
    let own = of(&d, &[], Some("cuda 13.0"));
    keep(&kept, b"kernels", &own).unwrap();
    let whole = std::fs::read(&kept).unwrap();
    for cut in 0..whole.len() {
        std::fs::write(&kept, &whole[..cut]).unwrap();
        assert!(take(&kept, &own).unwrap().is_err(), "cut at {cut} of {}", whole.len());
    }
    std::fs::write(&kept, [&whole[..], b"x"].concat()).unwrap();
    assert!(take(&kept, &own).unwrap().is_err());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn the_toolkit_is_read_from_what_the_compiler_says() {
    let nvcc = "nvcc: NVIDIA (R) Cuda compiler driver\nBuilt on Wed_Aug_20_01:58:59_PM_PDT_2025\nCuda compilation tools, release 13.0, V13.0.88\nBuild cuda_13.0.r13.0/compiler.36424714_0\n";
    assert_eq!(toolkit(nvcc).as_deref(), Some("cuda 13.0"));
    assert_eq!(toolkit("HIP version: 7.2.53211-e1a6bc5663\nAMD clang version 22.0.0git\n").as_deref(), Some("hip 7.2"));
    for none in ["", "release ", "release x.1", "release 13", "bash: hipcc: command not found"] {
        assert_eq!(toolkit(none), None, "{none:?}");
    }
}

/// The build script runs again when any file changes that the compiler reads for the kernels: engine.cu, what it includes and what that includes.
#[test]
fn every_file_the_kernels_are_made_of_is_watched() {
    let own = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (kernels, gpu) = (own.join("kernels"), own.join("../gpu"));
    let whole = |files: Vec<PathBuf>| -> Vec<PathBuf> { files.iter().map(|p| p.canonicalize().unwrap()).collect() };
    let (watched, counted) = (whole(kernel_cache::watched(&kernels, &gpu)), whole(kernel_cache::sources(&kernels, &gpu)));
    let mut read = vec![own.join("kernels/engine.cu").canonicalize().unwrap()];
    let mut at = 0;
    while at < read.len() {
        let file = read[at].clone();
        at += 1;
        for line in std::fs::read_to_string(&file).unwrap().lines() {
            // (the compilers' own headers are in none of our folders)
            let Some(name) = line.trim_start().strip_prefix("#include \"").and_then(|l| l.split('"').next()) else { continue };
            let Ok(next) = file.parent().unwrap().join(name).canonicalize() else { continue };
            if !read.contains(&next) {
                read.push(next);
            }
        }
    }
    for file in &read {
        assert!(watched.iter().any(|w| file.starts_with(w)), "the kernels are made of {} too, and build.rs does not watch it", file.display());
        assert!(counted.contains(file), "the kernels are made of {} too, and a package of kernels does not say it", file.display());
    }
    for name in ["dense_hb.cu", "small_linear.cu", "turing.h"] {
        assert!(read.iter().any(|f| f.ends_with(name)), "{name} is no longer included: {read:?}");
    }
}
