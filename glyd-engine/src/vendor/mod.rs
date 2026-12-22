//! What differs between the GPUs of one vendor and another's, and nothing else: NVIDIA's (cuda.rs), or in a build with GLYD_HIP=1 AMD's (rocm.rs). Both have the
//! same names, so the rest of the engine asks this module a question and never which build it is in: whose GPUs, which library the driver is, how much shared
//! memory a block has, whether the engine's own kernels take the products. The device layer over the driver's table (`crate::device`) is one for both.
//!
//! The build's choice is made here, by the two pairs of lines below (build.rs sets the cfg with the kernels it makes); a test holds the rest of the sources to that.

#[cfg(not(glyd_hip))]
mod cuda;
#[cfg(not(glyd_hip))]
pub use cuda::*;
#[cfg(glyd_hip)]
mod rocm;
#[cfg(glyd_hip)]
pub use rocm::*;

/// Whether the build is one for AMD's GPUs.
pub const AMD: bool = matches!(VENDOR, crate::plan::Vendor::Amd);

#[cfg(test)]
mod tests {
    /// No other source of the engine asks which vendor's build it is in: the cfg's name is in this file alone.
    #[test]
    fn the_vendors_cfg_is_asked_here_alone() {
        fn sources(d: &std::path::Path, found: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let p = e.path();
                match p.is_dir() {
                    true => sources(&p, found),
                    false if p.extension().is_some_and(|x| x == "rs") => found.push(p),
                    false => {}
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut all = Vec::new();
        sources(&root, &mut all);
        assert!(all.len() > 100, "{} sources", all.len());
        let name = ["glyd", "hip"].join("_");
        let asks = |p: &std::path::PathBuf| std::fs::read_to_string(p).unwrap().lines().any(|l| l.contains(&name) && !l.trim_start().starts_with("//"));
        let others: Vec<_> = all.iter().filter(|p| **p != root.join("vendor/mod.rs") && asks(p)).collect();
        assert!(others.is_empty(), "ask crate::vendor there: {others:?}");
    }
}
