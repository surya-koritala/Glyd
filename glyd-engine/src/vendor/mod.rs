//! What differs between the GPUs of one vendor and another's, and nothing else: NVIDIA's (cuda.rs) and AMD's (rocm.rs), each a table of answers (`Side`). The
//! engine is one program for both: it asks `here()`, the side of the GPUs this process runs on, and never which vendor that is: which library the driver is, how
//! much shared memory a block has, whether there is a library for a decoded matrix's product. The device layer over the driver's table (`crate::device`) is one for both,
//! and so are the kernels' sources; their machine code comes in packages of a vendor each (src/backend.rs).

mod cuda;
mod rocm;

use crate::device::TensorMap;
use crate::ffi::{CuFunction, Driver, Result, Stream};
use crate::plan::Vendor;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

/// One vendor's answers. What each says is told where the two give it (cuda.rs, rocm.rs).
pub struct Side {
    pub vendor: Vendor,
    /// The kernels, as /v1/glyd/info has them.
    pub kernels: &'static str,
    /// The most shared memory a block has, where every GPU of the vendor's has the same; else the driver says each one's.
    pub block_memory: Option<u32>,
    /// Whether there is a library for a decoded matrix's product (cuBLAS).
    pub blas: bool,
    /// Whether the driver shares GPU memory between processes (src/kept.rs).
    pub shares: bool,
    /// The number of the property that says whether atomic operations go from one GPU to another whole.
    pub p2p_atomics: c_int,
    /// The collectives' library: its file, its name, and the system's package that brings it.
    pub nccl: &'static str,
    pub nccl_name: &'static str,
    pub nccl_package: &'static str,
    /// The driver's table, its library opened; the reason there is none.
    pub driver: fn() -> std::result::Result<Driver, String>,
    /// The NVIDIA generation, as its compute capability, whose choice of kernels a GPU of a compute capability takes.
    pub like: fn((i32, i32)) -> (i32, i32),
    /// What a driver of a version (as `Gpu::driver` has it) runs, in words.
    pub runs: fn(i32) -> String,
    /// Where the integrated GPU of so many bytes at a PCI address has its memory from.
    pub shared_pool: fn(u64, Option<&str>) -> crate::shared::Pool,
    /// What the driver's refusal to start is said as.
    pub init_words: fn(c_int) -> String,
    /// Whether the kernels are written for a GPU, by its name and number; the reason they are not.
    pub takes: fn(&str, i32) -> Result<()>,
    /// `Device::tensor_map`, `max_clusters` and `launch_clusters`.
    pub tensor_map: fn(u64, (u64, u64, u64), (u32, u32)) -> Result<TensorMap>,
    pub max_clusters: unsafe fn(CuFunction, u32, u32, u32, u32) -> Result<i32>,
    pub launch_clusters: unsafe fn(CuFunction, u32, u32, u32, u32, Stream, &mut [*mut c_void]) -> Result<()>,
    /// An allocation's handle for another process, and another process's allocation by its handle.
    pub ipc_handle: fn(u64) -> Result<String>,
    pub ipc_open: fn(&str) -> Result<u64>,
}

macro_rules! side {
    ($m:ident) => {
        Side {
            vendor: $m::VENDOR,
            kernels: $m::KERNELS,
            block_memory: $m::BLOCK_MEMORY,
            blas: $m::BLAS,
            shares: $m::SHARES,
            p2p_atomics: $m::P2P_ATOMICS,
            nccl: $m::NCCL,
            nccl_name: $m::NCCL_NAME,
            nccl_package: $m::NCCL_PACKAGE,
            driver: $m::driver,
            like: $m::like,
            runs: $m::runs,
            shared_pool: $m::shared_pool,
            init_words: $m::init_words,
            takes: $m::takes,
            tensor_map: $m::tensor_map,
            max_clusters: $m::max_clusters,
            launch_clusters: $m::launch_clusters,
            ipc_handle: $m::ipc_handle,
            ipc_open: $m::ipc_open,
        }
    };
}

static NVIDIA: Side = side!(cuda);
static AMD: Side = side!(rocm);

/// A vendor's side (Apple's GPUs are Metal's: src/runtime/metal).
pub fn of(v: Vendor) -> &'static Side {
    match v {
        Vendor::Amd => &AMD,
        _ => &NVIDIA,
    }
}

/// The side of the GPUs this process runs on, chosen once (`choose`).
pub fn here() -> &'static Side {
    static HERE: OnceLock<&'static Side> = OnceLock::new();
    HERE.get_or_init(|| {
        let named = std::env::var("GLYD_BACKEND").ok().and_then(|n| crate::backend::vendor_of(n.trim()));
        of(choose(crate::backend::makes(Vendor::Nvidia), crate::backend::makes(Vendor::Amd), named, &|v| has_gpus(of(v))))
    })
}

/// Whether the GPUs this process runs on are AMD's.
pub fn amd() -> bool {
    here().vendor == Vendor::Amd
}

/// Whose GPUs a program runs on that has kernels for NVIDIA's (`nvidia`) and for AMD's (`amd`): those of the package the environment names, else the one vendor's it has
/// kernels for, and of both the one whose GPUs are here (`gpus`), NVIDIA's first. AMD's driver is not looked for where NVIDIA has a GPU, nor by a program with no kernels
/// for it.
fn choose(nvidia: bool, amd: bool, named: Option<Vendor>, gpus: &dyn Fn(Vendor) -> bool) -> Vendor {
    match (named, nvidia, amd) {
        (Some(v), ..) => v,
        (None, _, false) => Vendor::Nvidia,
        (None, false, true) => Vendor::Amd,
        (None, true, true) if gpus(Vendor::Nvidia) || !gpus(Vendor::Amd) => Vendor::Nvidia,
        (None, true, true) => Vendor::Amd,
    }
}

/// Whether the vendor's driver is here, starts and has a GPU.
fn has_gpus(s: &Side) -> bool {
    let Ok(d) = (s.driver)() else { return false };
    let mut n = 0;
    // SAFETY: no pointers but a host out-pointer, which lives for the call.
    unsafe { (d.cuInit)(0) == 0 && (d.cuDeviceGetCount)(&mut n) == 0 && n > 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_with_both_vendors_kernels_runs_on_the_gpus_that_are_here() {
        let asked = std::cell::RefCell::new(Vec::new());
        let with = |nv: bool, amd: bool| {
            let asked = &asked;
            move |v: Vendor| {
                asked.borrow_mut().push(v);
                if v == Vendor::Amd {
                    amd
                } else {
                    nv
                }
            }
        };
        assert_eq!(choose(true, true, None, &with(true, true)), Vendor::Nvidia);
        assert_eq!(*asked.borrow(), [Vendor::Nvidia], "AMD's driver was looked for beside an NVIDIA GPU");
        assert_eq!(choose(true, true, None, &with(false, true)), Vendor::Amd);
        // (no GPU at all: what is said of the driver is NVIDIA's)
        assert_eq!(choose(true, true, None, &with(false, false)), Vendor::Nvidia);
        // (one vendor's kernels alone: that vendor, no driver asked)
        asked.borrow_mut().clear();
        assert_eq!(choose(true, false, None, &with(false, true)), Vendor::Nvidia);
        assert_eq!(choose(false, false, None, &with(false, true)), Vendor::Nvidia);
        assert_eq!(choose(false, true, None, &with(true, false)), Vendor::Amd);
        // (the package the environment names says it, whatever is here)
        assert_eq!(choose(true, true, Some(Vendor::Amd), &with(true, true)), Vendor::Amd);
        assert_eq!(choose(true, true, Some(Vendor::Nvidia), &with(false, true)), Vendor::Nvidia);
        assert!(asked.borrow().is_empty(), "a driver was asked for nothing");
    }

    /// The driver's choice is made here alone: no other source names a vendor's module or takes the build for one vendor's.
    #[test]
    fn each_side_is_its_own_vendors() {
        assert_eq!((of(Vendor::Nvidia).vendor, of(Vendor::Amd).vendor), (Vendor::Nvidia, Vendor::Amd));
        assert_eq!(((NVIDIA.like)((8, 9)), (AMD.like)((11, 0))), ((8, 9), (7, 5)));
        assert_eq!(((NVIDIA.runs)(13010), (AMD.runs)(70_201_000)), ("CUDA 13.1".to_string(), "ROCm 7.2".to_string()));
    }
}
