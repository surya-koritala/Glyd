//! AMD's side of `vendor`: HIP's runtime behind the driver's table, and what the engine's kernels are on AMD's GPUs (build.rs, GLYD_HIP: made by hipcc).
//!
//! The driver's table is HIP's runtime, libamdhip64, whose functions take the driver API's calls with the same arguments and flags (the numbers of the flags the engine passes are the same in HIP: a non-blocking stream 1, a relaxed capture 2,
//! portable pinned memory 1, mapped 2, an event without timing 2, an external record 1, "not ready" 600). Two calls differ: a device's attributes go by HIP's numbers, and a kernel
//! needs no opt-in for its dynamic shared memory (a block takes up to the device's 64 KiB, RDNA 3 and 4; a launch asking more fails there).
//! The runtime is the computer's own (the `hip-runtime-amd` package of ROCm 6.4 or later), as NVIDIA's driver is: a package of kernels is data and brings no library.

use crate::device::TensorMap;
use crate::ffi::{dl, err, CuFunction, Driver, Result, Stream};
use crate::plan::Vendor;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

/// Whose GPUs these are.
pub const VENDOR: Vendor = Vendor::Amd;
/// The kernels, as /v1/glyd/info has them: AMD's code objects.
pub const KERNELS: &str = "hip";
/// The most shared memory a block has: RDNA's 64 KiB, on every GPU the kernels are written for.
pub const BLOCK_MEMORY: Option<u32> = Some(64 << 10);
/// Whether there is cuBLAS for a decoded matrix's product: no, it is the engine's own.
pub const BLAS: bool = false;
/// Whether the driver shares GPU memory between processes (src/kept.rs): not asked of HIP yet.
pub const SHARES: bool = false;
/// The number of the property that says whether atomic operations go from one GPU to another whole (HIP counts CUDA's names from 0).
pub const P2P_ATOMICS: c_int = 2;
/// RCCL by the system's name for it: its functions go by NCCL's names.
pub const NCCL: &str = "librccl.so.1";
/// Its name, and the system's package that brings it.
pub const NCCL_NAME: &str = "RCCL";
pub const NCCL_PACKAGE: &str = "Ubuntu, with AMD's ROCm repository: apt install rccl";

/// The NVIDIA generation, as its compute capability, whose choice of kernels an AMD GPU takes: Turing's, with 64 KiB of shared memory a block, no copy into it that
/// runs aside, and no bf16 tensor cores of NVIDIA's instructions. (HIP's own numbers, 9.x, 11.x and 12.x, are generations of NVIDIA's too, of other GPUs.)
pub fn like(_cc: (i32, i32)) -> (i32, i32) {
    (7, 5)
}

/// What a driver of version `v` (as `Gpu::driver` has it: HIP's own number, seven digits after the major version) runs, in words.
pub fn runs(v: i32) -> String {
    format!("ROCm {}.{}", v / 10_000_000, v / 100_000 % 100)
}

/// What the driver's refusal to start is said as.
pub fn init_words(status: c_int) -> String {
    format!("hipInit: HIP error {status} (100: no AMD GPU the runtime can use)")
}

/// Whether the kernels are written for GPU `dev`, `name`; the reason they are not: a wave is a warp of 32 lanes (RDNA 3 and 4 in wave32) or two of them (CDNA 3
/// and 4, whose waves have 64; gpu/hip.h). Whether there is machine code for the GPU its packages say (src/backend.rs).
pub fn takes(name: &str, dev: i32) -> Result<()> {
    use crate::device::{Attr, CudaDevice, Device};
    let lanes = CudaDevice::attribute(dev, Attr::WarpSize)?;
    if !matches!(lanes, 32 | 64) {
        return err(format!("{name}: waves of {lanes} lanes, where the engine's AMD kernels are written for 32 (RDNA 3 and 4) and 64 (CDNA 3 and 4)"));
    }
    Ok(())
}

/// Where the integrated GPU at PCI address `at` has its `total` bytes from.
pub fn shared_pool(total: u64, at: Option<&str>) -> crate::shared::Pool {
    crate::shared::amd_pool(total, at.and_then(|at| crate::shared::carve_out(std::path::Path::new("/sys"), at)))
}

/// `Device::tensor_map`.
pub fn tensor_map(_: u64, _: (u64, u64, u64), _: (u32, u32)) -> Result<TensorMap> {
    err("tensor maps are Hopper's: not on AMD's GPUs")
}

/// `Device::max_clusters`.
///
/// # Safety
/// As there.
pub unsafe fn max_clusters(_: CuFunction, _: u32, _: u32, _: u32, _: u32) -> Result<i32> {
    err("clusters are Hopper's: not on AMD's GPUs")
}

/// `Device::launch_clusters`.
///
/// # Safety
/// As there.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_clusters(_: CuFunction, _: u32, _: u32, _: u32, _: u32, _: bool, _: Stream, _: &mut [*mut c_void]) -> Result<()> {
    err("clusters are Hopper's: not on AMD's GPUs")
}

/// `Device::launch_early`.
///
/// # Safety
/// As there.
pub unsafe fn launch_early(_: CuFunction, _: [u32; 3], _: [u32; 3], _: u32, _: Stream, _: &mut [*mut c_void]) -> Result<()> {
    err("a launch before the one before it has ended is Hopper's: not on AMD's GPUs")
}

/// The handle of an allocation, for another process: not asked of HIP yet (`SHARES`).
pub fn ipc_handle(_: u64) -> Result<String> {
    err("GPU memory is not shared between processes on AMD's GPUs")
}

/// Another process's allocation, by its handle: as `ipc_handle`.
pub fn ipc_open(_: &str) -> Result<u64> {
    err("GPU memory is not shared between processes on AMD's GPUs")
}

#[cfg(unix)]
const LIBS: [&str; 2] = ["libamdhip64.so.7", "libamdhip64.so.6"];
#[cfg(windows)]
const LIBS: [&str; 2] = ["amdhip64_7.dll", "amdhip64_6.dll"];
// (WebAssembly, the guide's calculator: it loads no library)
#[cfg(not(any(unix, windows)))]
const LIBS: [&str; 2] = ["libamdhip64", "libamdhip64"];

/// The driver table's functions by HIP's names (ROCm 6.4 on: hipEventRecordWithFlags), all but the two adapters' below.
const NAMES: [(&str, &str); 55] = [
    ("cuInit", "hipInit"),
    ("cuDriverGetVersion", "hipDriverGetVersion"),
    ("cuDeviceGet", "hipDeviceGet"),
    ("cuDeviceGetCount", "hipGetDeviceCount"),
    ("cuDeviceGetName", "hipDeviceGetName"),
    ("cuDeviceTotalMem_v2", "hipDeviceTotalMem"),
    ("cuDevicePrimaryCtxRetain", "hipDevicePrimaryCtxRetain"),
    ("cuCtxCreate_v2", "hipCtxCreate"),
    ("cuCtxDestroy_v2", "hipCtxDestroy"),
    ("cuDevicePrimaryCtxRelease_v2", "hipDevicePrimaryCtxRelease"),
    ("cuCtxSetCurrent", "hipCtxSetCurrent"),
    ("cuCtxGetCurrent", "hipCtxGetCurrent"),
    ("cuCtxGetDevice", "hipGetDevice"),
    ("cuCtxSynchronize", "hipDeviceSynchronize"),
    ("cuDeviceCanAccessPeer", "hipDeviceCanAccessPeer"),
    ("cuDeviceGetP2PAttribute", "hipDeviceGetP2PAttribute"),
    ("cuDeviceGetPCIBusId", "hipDeviceGetPCIBusId"),
    ("cuCtxEnablePeerAccess", "hipCtxEnablePeerAccess"),
    ("cuMemGetInfo_v2", "hipMemGetInfo"),
    ("cuMemAlloc_v2", "hipMalloc"),
    ("cuMemFree_v2", "hipFree"),
    ("cuMemcpyHtoD_v2", "hipMemcpyHtoD"),
    ("cuMemcpyHtoDAsync_v2", "hipMemcpyHtoDAsync"),
    ("cuMemcpyDtoH_v2", "hipMemcpyDtoH"),
    ("cuMemcpyDtoHAsync_v2", "hipMemcpyDtoHAsync"),
    ("cuMemcpyDtoDAsync_v2", "hipMemcpyDtoDAsync"),
    ("cuMemsetD8_v2", "hipMemsetD8"),
    ("cuMemsetD8Async", "hipMemsetD8Async"),
    ("cuMemHostAlloc", "hipHostMalloc"),
    ("cuMemHostRegister_v2", "hipHostRegister"),
    ("cuMemHostUnregister", "hipHostUnregister"),
    ("cuMemFreeHost", "hipHostFree"),
    ("cuStreamCreate", "hipStreamCreateWithFlags"),
    ("cuStreamDestroy_v2", "hipStreamDestroy"),
    ("cuStreamSynchronize", "hipStreamSynchronize"),
    ("cuStreamBeginCapture_v2", "hipStreamBeginCapture"),
    ("cuStreamEndCapture", "hipStreamEndCapture"),
    ("cuGraphInstantiateWithFlags", "hipGraphInstantiateWithFlags"),
    ("cuGraphLaunch", "hipGraphLaunch"),
    ("cuGraphExecDestroy", "hipGraphExecDestroy"),
    ("cuGraphDestroy", "hipGraphDestroy"),
    ("cuEventCreate", "hipEventCreateWithFlags"),
    ("cuEventRecord", "hipEventRecord"),
    ("cuEventRecordWithFlags", "hipEventRecordWithFlags"),
    ("cuEventQuery", "hipEventQuery"),
    ("cuStreamWaitEvent", "hipStreamWaitEvent"),
    ("cuEventSynchronize", "hipEventSynchronize"),
    ("cuEventElapsedTime", "hipEventElapsedTime"),
    ("cuEventDestroy_v2", "hipEventDestroy"),
    ("cuModuleLoadData", "hipModuleLoadData"),
    ("cuModuleGetFunction", "hipModuleGetFunction"),
    ("cuModuleUnload", "hipModuleUnload"),
    ("cuLaunchKernel", "hipModuleLaunchKernel"),
    ("cuOccupancyMaxActiveBlocksPerMultiprocessor", "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor"),
    ("cuGetErrorString", "hipDrvGetErrorString"),
];

static GET_ATTRIBUTE: OnceLock<usize> = OnceLock::new();

/// cuDeviceGetAttribute by HIP's numbers (ROCm 7.1's hipDeviceAttribute_t) for the attributes the engine asks: the compute capability (75, 76: gfx11 11.x, gfx12 12.x),
/// the multiprocessors (16: CUs) and the warp size (10: dev.rs refuses waves other than 32 lanes).
unsafe extern "C" fn get_attribute(v: *mut c_int, attr: c_int, dev: c_int) -> c_int {
    let hip = match attr {
        75 => 23,
        76 => 61,
        16 => 63,
        18 => 16,
        10 => 87,
        _ => return 1, // (hipErrorInvalidValue: one the engine does not ask)
    };
    match GET_ATTRIBUTE.get() {
        // SAFETY: hipDeviceGetAttribute's address, of this signature.
        Some(&f) => std::mem::transmute::<usize, unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int>(f)(v, hip, dev),
        None => 1,
    }
}

unsafe extern "C" fn set_func_attribute(_f: *mut c_void, _attr: c_int, _v: c_int) -> c_int {
    0
}

/// (What is asked of a kernel is the class of NVIDIA's GPUs its code was made for: none.)
unsafe extern "C" fn get_func_attribute(v: *mut c_int, _attr: c_int, _f: *mut c_void) -> c_int {
    // SAFETY: the caller's out-pointer.
    unsafe { *v = 0 };
    0
}

/// The table by `sym` (HIP's name to its address; the adapters' where HIP's differ).
///
/// # Safety
/// `sym` gives the address of HIP's function of a name, with the signature HIP's headers give it, or null.
unsafe fn table(sym: &dyn Fn(&str) -> *mut c_void) -> std::result::Result<Driver, String> {
    Driver::resolve_with(&|n| match n {
        "cuDeviceGetAttribute" if !sym("hipDeviceGetAttribute").is_null() => get_attribute as *mut c_void,
        "cuFuncSetAttribute" => set_func_attribute as *mut c_void,
        "cuFuncGetAttribute" => get_func_attribute as *mut c_void,
        _ => NAMES.iter().find(|p| p.0 == n).map_or(std::ptr::null_mut(), |p| sym(p.1)),
    })
}

/// The driver's table, HIP's runtime opened; the reason there is none.
pub fn driver() -> std::result::Result<Driver, String> {
    let mut why = Vec::new();
    for lib in LIBS {
        match dl::open(lib) {
            // SAFETY: the runtime's own functions by their names.
            Ok(h) => unsafe {
                let _ = GET_ATTRIBUTE.set(dl::sym(h, "hipDeviceGetAttribute\0") as usize);
                return table(&|n| dl::sym(h, &format!("{n}\0"))).map_err(|e| format!("{lib}: {e}"));
            },
            Err(e) => why.push(e),
        }
    }
    Err(format!("no HIP runtime ({})", why.join("; ")))
}

#[cfg(test)]
mod tests {
    /// Every function of the driver table has its HIP name or an adapter (a name missing from NAMES would be a table that cannot be made).
    #[test]
    fn every_driver_function_has_a_hip_one() {
        let got = std::cell::RefCell::new(Vec::new());
        // SAFETY: nothing is called: every name is given the same non-null address.
        let t = unsafe {
            super::table(&|n| {
                got.borrow_mut().push(n.to_string());
                std::ptr::dangling_mut::<std::ffi::c_void>()
            })
        };
        assert!(t.is_ok(), "{:?}", t.err());
        assert_eq!(got.borrow().len(), super::NAMES.len() + 1); // (and hipDeviceGetAttribute's, for its adapter)
    }
}
