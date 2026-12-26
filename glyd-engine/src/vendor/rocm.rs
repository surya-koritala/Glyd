//! AMD's side of `vendor`: HIP's runtime behind the driver's table, and what the engine's kernels are on AMD's GPUs (build.rs, GLYD_HIP: made by hipcc).
//!
//! The driver's table is HIP's runtime, libamdhip64, whose functions take the driver API's calls with the same arguments and flags (the numbers of the flags the engine passes are the same in HIP: a non-blocking stream 1, a relaxed capture 2,
//! portable pinned memory 1, mapped 2, an event without timing 2, an external record 1, "not ready" 600). Two calls differ: a device's attributes go by HIP's numbers, and a kernel
//! needs no opt-in for its dynamic shared memory (a block takes up to the device's 64 KiB on every RDNA; a launch asking more fails there).
//! The runtime is the computer's own (the `hip-runtime-amd` package of ROCm 6.4 or later), else the one a release has beside its packages of kernels (src/amd.rs).
//! The few compute units inside a processor are none of the GPUs it shows, unless they are asked for (`shown`).

use crate::device::{Boxes, TensorMap};
use crate::ffi::{dl, err, CuFunction, Driver, Result, Stream};
use crate::plan::Vendor;
use std::ffi::{c_int, c_uint, c_void};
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

/// Whether the kernels are written for GPU `dev`, `name`; the reason they are not: a wave is a warp of 32 lanes (RDNA in wave32) or two of them (CDNA 3
/// and 4, whose waves have 64; gpu/hip.h). Whether there is machine code for the GPU its packages say (src/backend.rs).
pub fn takes(name: &str, dev: i32) -> Result<()> {
    use crate::device::{Attr, CudaDevice, Device};
    let lanes = CudaDevice::attribute(dev, Attr::WarpSize)?;
    if !matches!(lanes, 32 | 64) {
        return err(format!("{name}: waves of {lanes} lanes, where the engine's AMD kernels are written for 32 (RDNA 2, 3 and 4) and 64 (CDNA 3 and 4)"));
    }
    Ok(())
}

/// Where the integrated GPU at PCI address `at` has its `total` bytes from.
pub fn shared_pool(total: u64, at: Option<&str>) -> crate::shared::Pool {
    crate::shared::amd_pool(total, at.and_then(|at| crate::shared::carve_out(std::path::Path::new("/sys"), at)))
}

/// `Device::tensor_map` and `tensor_map_out`.
pub fn tensor_map(_: u64, _: (u64, u64, u64), _: (u32, u32), _: Boxes) -> Result<TensorMap> {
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
/// Where AMD's own packages put it, which the system's loader is not always told.
#[cfg(unix)]
const ROCM: &str = "/opt/rocm/lib/";
#[cfg(windows)]
const LIBS: [&str; 2] = ["amdhip64_7.dll", "amdhip64_6.dll"];
// (WebAssembly, the guide's calculator: it loads no library)
#[cfg(not(any(unix, windows)))]
const LIBS: [&str; 2] = ["libamdhip64", "libamdhip64"];

/// The driver table's functions by HIP's names (ROCm 6.4 on: hipEventRecordWithFlags), all but the adapters' below.
const NAMES: [(&str, &str); 52] = [
    ("cuInit", "hipInit"),
    ("cuDriverGetVersion", "hipDriverGetVersion"),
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

/// HIP's functions behind the adapters: hipDeviceGetAttribute, hipGetDeviceCount and hipDeviceGet.
static GET_ATTRIBUTE: OnceLock<usize> = OnceLock::new();
static GET_COUNT: OnceLock<usize> = OnceLock::new();
static GET_DEVICE: OnceLock<usize> = OnceLock::new();
/// HIP's function behind the adapter `host_alloc`.
static HOST_MALLOC: OnceLock<usize> = OnceLock::new();
/// The GPUs that are shown, by HIP's numbers, once HIP has counted them.
static SHOWN: OnceLock<Vec<c_int>> = OnceLock::new();

/// Of HIP's `all` GPUs, those the engine is shown: every one where they are `named` (`amd::named`), else not the few compute units of a processor (`units`: an
/// integrated GPU's, as HIP counts them, in pairs on RDNA; None for a card's), which a card beside them is not to share a model with.
fn shown(all: c_int, named: bool, units: &dyn Fn(c_int) -> Option<c_int>) -> Vec<c_int> {
    (0..all).filter(|&g| named || units(g).is_none_or(|n| 2 * n >= crate::amd::UNITS as c_int)).collect()
}

/// hipGetDeviceCount of the GPUs that are shown.
unsafe extern "C" fn get_count(n: *mut c_int) -> c_int {
    let Some(&f) = GET_COUNT.get() else { return 1 };
    let mut all = 0;
    // SAFETY: hipGetDeviceCount's address, of this signature, and a host out-pointer.
    let status = std::mem::transmute::<usize, unsafe extern "C" fn(*mut c_int) -> c_int>(f)(&mut all);
    if status != 0 {
        return status;
    }
    let of = |attr: c_int, g: c_int| {
        let mut v = 0;
        // SAFETY: a host out-pointer.
        (unsafe { get_attribute(&mut v, attr, g) } == 0).then_some(v)
    };
    let units = |g: c_int| of(18, g).filter(|&integrated| integrated != 0).and_then(|_| of(16, g));
    let shown = SHOWN.get_or_init(|| shown(all, crate::amd::named(), &units));
    // SAFETY: the caller's out-pointer.
    unsafe { *n = shown.len() as c_int };
    0
}

/// hipDeviceGet by a number among the GPUs that are shown.
unsafe extern "C" fn get_device(dev: *mut c_int, ordinal: c_int) -> c_int {
    let mut n = 0;
    if SHOWN.get().is_none() {
        // SAFETY: a host out-pointer.
        let status = unsafe { get_count(&mut n) };
        if status != 0 {
            return status;
        }
    }
    let of = usize::try_from(ordinal).ok().and_then(|k| SHOWN.get()?.get(k).copied());
    match (GET_DEVICE.get(), of) {
        // SAFETY: hipDeviceGet's address, of this signature.
        (Some(&f), Some(g)) => std::mem::transmute::<usize, unsafe extern "C" fn(*mut c_int, c_int) -> c_int>(f)(dev, g),
        _ => 101, // (hipErrorInvalidDevice)
    }
}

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

/// hipHostMalloc of coherent memory (hipHostMallocCoherent), what cuMemHostAlloc's always is: the host reads what a kernel or a copy left there once an event after
/// it is done, and a GPU what the host wrote before the launch. HIP's own default is memory that is held to neither before the stream or the device is waited for.
unsafe extern "C" fn host_alloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> c_int {
    match HOST_MALLOC.get() {
        // SAFETY: hipHostMalloc's address, of this signature, and the caller's out-pointer.
        Some(&f) => coherent(std::mem::transmute::<usize, HostMalloc>(f), p, bytes, flags),
        None => 1,
    }
}

type HostMalloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;

/// `host_alloc` by `malloc`.
///
/// # Safety
/// `malloc` is hipHostMalloc or takes the same arguments, and `p` is a host out-pointer.
unsafe fn coherent(malloc: HostMalloc, p: *mut *mut c_void, bytes: usize, flags: c_uint) -> c_int {
    malloc(p, bytes, flags | 0x4000_0000)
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
    let has = |name: &str| !sym(name).is_null();
    Driver::resolve_with(&|n| match n {
        "cuDeviceGetAttribute" if has("hipDeviceGetAttribute") => get_attribute as *mut c_void,
        "cuDeviceGetCount" if has("hipGetDeviceCount") => get_count as *mut c_void,
        "cuDeviceGet" if has("hipDeviceGet") => get_device as *mut c_void,
        "cuMemHostAlloc" if has("hipHostMalloc") => host_alloc as *mut c_void,
        "cuFuncSetAttribute" => set_func_attribute as *mut c_void,
        "cuFuncGetAttribute" => get_func_attribute as *mut c_void,
        _ => NAMES.iter().find(|p| p.0 == n).map_or(std::ptr::null_mut(), |p| sym(p.1)),
    })
}

/// Where a runtime is looked for, in order: the system's loader, AMD's folder, and the one brought beside the packages of kernels.
fn libraries() -> Vec<String> {
    let mut v: Vec<String> = LIBS.iter().map(|l| l.to_string()).collect();
    #[cfg(unix)]
    v.extend(LIBS.iter().map(|l| format!("{ROCM}{l}")).filter(|l| std::path::Path::new(l).exists()));
    v.extend(crate::amd::brought().map(|l| l.to_string_lossy().into_owned()));
    v
}

/// What the runtime is told before it is opened (it reads its environment once, then), where the person has not said it: every launch ends with the GPU's cache written
/// out to memory, so that its results are there for whatever reads them next. By itself the runtime writes it out where the computer reads the results, not between
/// launches; the graphics of a Ryzen (gfx1036) need it between them too.
const TOLD: [(&str, &str); 1] = [("AMD_OPT_FLUSH", "0")];

/// Those of `TOLD` that are not said yet, by `said`.
fn to_tell(said: &dyn Fn(&str) -> bool) -> Vec<(&'static str, &'static str)> {
    TOLD.into_iter().filter(|(k, _)| !said(k)).collect()
}

/// `TOLD` put into this program's environment. The program does it as it starts, before it has a second thread that could read the environment; opening the driver
/// does it again for a program that did not, and changes nothing where it is done.
pub fn tell() {
    for (k, v) in to_tell(&|k| std::env::var_os(k).is_some()) {
        std::env::set_var(k, v);
    }
}

/// The driver's table, the first HIP runtime opened that has all of it (one before ROCm 6.4 has not); the reason there is none.
pub fn driver() -> std::result::Result<Driver, String> {
    tell();
    let mut why = Vec::new();
    for lib in libraries() {
        match dl::open(&lib) {
            // SAFETY: the runtime's own functions by their names.
            Ok(h) => match unsafe { table(&|n| dl::sym(h, &format!("{n}\0"))) } {
                Ok(d) => {
                    for (at, name) in [
                        (&GET_ATTRIBUTE, "hipDeviceGetAttribute\0"),
                        (&GET_COUNT, "hipGetDeviceCount\0"),
                        (&GET_DEVICE, "hipDeviceGet\0"),
                        (&HOST_MALLOC, "hipHostMalloc\0"),
                    ] {
                        // SAFETY: as above.
                        let _ = at.set(unsafe { dl::sym(h, name) } as usize);
                    }
                    return Ok(d);
                }
                Err(e) => why.push(format!("{lib}: {e}")),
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
        // (and the four behind the adapters)
        assert_eq!(got.borrow().len(), super::NAMES.len() + 4);
        assert!(["hipDeviceGetAttribute", "hipGetDeviceCount", "hipDeviceGet", "hipHostMalloc"].iter().all(|n| got.borrow().iter().any(|g| g == n)));
    }

    /// The runtime is told to write the cache out after each launch, and what a person says themself stays.
    #[test]
    fn the_runtime_is_told_what_nobody_said() {
        assert_eq!(super::to_tell(&|_| false), [("AMD_OPT_FLUSH", "0")]);
        assert!(super::to_tell(&|k| k == "AMD_OPT_FLUSH").is_empty());
    }

    /// Every allocation of pinned memory asks HIP for coherent memory, whatever else it is asked to be, and never for the other kind beside it.
    #[test]
    fn pinned_memory_is_coherent() {
        static ASKED: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
        unsafe extern "C" fn malloc(_: *mut *mut std::ffi::c_void, _: usize, flags: std::ffi::c_uint) -> std::ffi::c_int {
            ASKED.lock().unwrap().push(flags);
            0
        }
        let mut p = std::ptr::null_mut();
        for kind in 0..4 {
            // SAFETY: the function above, which writes nothing.
            assert_eq!(unsafe { super::coherent(malloc, &mut p, 64, kind) }, 0);
        }
        assert_eq!(*ASKED.lock().unwrap(), [0, 1, 2, 3].map(|kind| kind | 0x4000_0000));
    }

    /// A desktop Ryzen's one pair of compute units is not shown, alone or beside a card, unless it is asked for; a card and a processor's larger GPU always are.
    #[test]
    fn a_processors_few_units_are_not_shown() {
        // (0 a card; 1 a desktop's two units; 2 the forty of a Strix Halo; as pairs)
        let units = |g: i32| [None, Some(1), Some(20)][g as usize];
        assert_eq!(super::shown(3, false, &units), [0, 2]);
        assert_eq!(super::shown(3, true, &units), [0, 1, 2]);
        assert!(super::shown(1, false, &|_| Some(1)).is_empty());
        assert_eq!(super::shown(1, false, &|_| Some(4)), [0]);
        assert!(super::shown(0, false, &units).is_empty());
    }
}
