//! NVIDIA's side of `vendor`: libcuda's driver API, cuBLAS, NCCL, and the driver's calls that AMD has no like of or that the engine does not use there.

use crate::device::{Boxes, TensorMap};
use crate::ffi::{cu, dl, table, CuFunction, Driver, Error, Kind, Result, Stream};
use crate::plan::Vendor;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::OnceLock;

/// Whose GPUs these are.
pub const VENDOR: Vendor = Vendor::Nvidia;
/// The kernels the build carries, as /v1/glyd/info has them: for a CUDA 12 driver, or a newer one (build.rs).
pub const KERNELS: &str = if crate::machine::KERNELS12 { "cuda12" } else { "cuda" };
/// The most shared memory a block has, where every GPU of the vendor's has the same: the driver says each one's.
pub const BLOCK_MEMORY: Option<u32> = None;
/// Whether there is cuBLAS for a decoded matrix's product.
pub const BLAS: bool = true;
/// Whether the driver shares GPU memory between processes (src/kept.rs; on Linux).
pub const SHARES: bool = cfg!(target_os = "linux");
/// The number of the property that says whether atomic operations go from one GPU to another whole (CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED).
pub const P2P_ATOMICS: c_int = 3;
/// NCCL by the system's name for it.
pub const NCCL: &str = "libnccl.so.2";
/// Its name, and the system's package that brings it.
pub const NCCL_NAME: &str = "NCCL";
pub const NCCL_PACKAGE: &str = "Ubuntu, with NVIDIA's CUDA repository: apt install libnccl2";

/// The driver's library by the system's name for it.
#[cfg(unix)]
const DRIVER: &str = "libcuda.so.1";
#[cfg(windows)]
const DRIVER: &str = "nvcuda.dll";
// (WebAssembly, the guide's calculator: it loads no library, `dl::open` refuses every one)
#[cfg(not(any(unix, windows)))]
const DRIVER: &str = "libcuda";

/// The driver's table, its library opened; the reason there is none.
pub fn driver() -> std::result::Result<Driver, String> {
    let h = dl::open(DRIVER).map_err(|e| format!("no CUDA driver ({e})"))?;
    // SAFETY: libcuda's functions of these names (CUDA 11 on: the _v2 ones).
    unsafe { Driver::resolve(h) }.map_err(|e| format!("{DRIVER}: {e}"))
}

/// The NVIDIA generation, as its compute capability, whose choice of kernels a GPU of compute capability `cc` takes: its own.
pub fn like(cc: (i32, i32)) -> (i32, i32) {
    cc
}

/// What a driver of version `v` (as `Gpu::driver` has it) runs, in words.
pub fn runs(v: i32) -> String {
    format!("CUDA {}.{}", v / 1000, v % 1000 / 10)
}

/// Where an integrated GPU has its memory from: the computer's, all of it.
pub fn shared_pool(_total: u64, _at: Option<&str>) -> crate::shared::Pool {
    crate::shared::Pool::System
}

/// What the driver's refusal to start is said as.
pub fn init_words(status: c_int) -> String {
    match status {
        100 => "the NVIDIA driver shows no GPU (cuInit: CUDA error 100)".to_string(),
        s => format!("cuInit: CUDA error {s}"),
    }
}

/// Whether the kernels are written for GPU `dev`, `name`; the reason they are not.
pub fn takes(_name: &str, _dev: i32) -> Result<()> {
    Ok(())
}

table! {
    pub struct Hopper {
        fn cuTensorMapEncodeTiled(*mut c_void, c_int, c_uint, *mut c_void, *const u64, *const u64, *const u32, *const u32, c_int, c_int, c_int, c_int) -> c_int;
        fn cuLaunchKernelEx(*const c_void, CuFunction, *mut *mut c_void, *mut *mut c_void) -> c_int;
        fn cuOccupancyMaxActiveClusters(*mut c_int, CuFunction, *const c_void) -> c_int;
    }
}

/// The driver's calls for Hopper's kernels (tensor maps, clusters: CUDA 12 on), from the driver the table came from; an error where it has none.
pub fn hopper() -> Result<&'static Hopper> {
    static H: OnceLock<std::result::Result<Hopper, String>> = OnceLock::new();
    H.get_or_init(|| {
        crate::ffi::driver().map_err(|e| e.msg)?;
        let h = dl::open(DRIVER)?;
        // SAFETY: libcuda's functions of these names and signatures (cuda.h, CUDA 12.0 on).
        unsafe { Hopper::resolve(h) }.map_err(|e| format!("{DRIVER}: {e} (a driver of CUDA 12 or later has them)"))
    })
    .as_ref()
    .map_err(|e| Error::of(Kind::NoDriver, e.clone()))
}

#[cfg(target_os = "linux")]
table! {
    pub struct Between {
        fn cuIpcGetMemHandle(*mut IpcHandle, u64) -> c_int;
        fn cuIpcOpenMemHandle_v2(*mut u64, IpcHandle, c_uint) -> c_int;
    }
}

/// cuda.h's CUipcMemHandle: 64 bytes that name an allocation to another process of this computer.
#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IpcHandle([u8; 64]);

/// The driver's calls that share GPU memory between processes (src/kept.rs).
#[cfg(target_os = "linux")]
fn between() -> Result<&'static Between> {
    static B: OnceLock<std::result::Result<Between, String>> = OnceLock::new();
    B.get_or_init(|| {
        crate::ffi::driver().map_err(|e| e.msg)?;
        let h = dl::open(DRIVER)?;
        // SAFETY: libcuda's functions of these names and signatures (cuda.h, CUDA 11 on).
        unsafe { Between::resolve(h) }
    })
    .as_ref()
    .map_err(|e| Error::of(Kind::NoDriver, e.clone()))
}

/// The handle of the allocation at `at` (the whole of one, in the current context), in hexadecimal: what another process of this account opens it by.
#[cfg(target_os = "linux")]
pub fn ipc_handle(at: u64) -> Result<String> {
    let mut h = IpcHandle([0; 64]);
    // SAFETY: a host out-pointer; `at` is an allocation of the current context (the driver says an error of any other address).
    unsafe { cu("cuIpcGetMemHandle", (between()?.cuIpcGetMemHandle)(&mut h, at))? };
    Ok(h.0.iter().map(|b| format!("{b:02x}")).collect())
}

/// Another process's allocation, by its handle, mapped in the current context: its address there, for the context's life.
#[cfg(target_os = "linux")]
pub fn ipc_open(handle: &str) -> Result<u64> {
    let mut h = IpcHandle([0; 64]);
    let digits = handle.as_bytes();
    let whole = digits.len() == 128
        && h.0.iter_mut().zip(digits.as_chunks::<2>().0).all(|(b, d)| {
            let two = std::str::from_utf8(d).ok().and_then(|t| u8::from_str_radix(t, 16).ok());
            two.map(|v| *b = v).is_some()
        });
    if !whole {
        return Err(Error("not a handle of GPU memory".into()));
    }
    let mut at = 0u64;
    // (flag 1, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: the one there is, and driver 595 takes no call without it: invalid argument)
    // SAFETY: a host out-pointer; the handle by value, as cuda.h has it.
    unsafe { cu("cuIpcOpenMemHandle", (between()?.cuIpcOpenMemHandle_v2)(&mut at, h, 1))? };
    Ok(at)
}

/// `Device::tensor_map` and `tensor_map_out`.
pub fn tensor_map(base: u64, (cols, rows, row_bytes): (u64, u64, u64), (box_cols, box_rows): (u32, u32), of: Boxes) -> Result<TensorMap> {
    let h = hopper()?;
    let mut map = TensorMap([0; 16]);
    let (dims, strides, boxes, unit) = ([cols, rows], [row_bytes], [box_cols, box_rows], [1u32, 1]);
    let (swizzle, ahead) = match of {
        Boxes::Bf16 => (3, 3),
        Boxes::Out => (0, 0),
    };
    // SAFETY: the map the driver writes, 128 bytes at an address aligned to 64 at least (the driver's rule for it); the arrays of the rank's lengths.
    // 9: bf16; 0: no interleave; 3: the 128-byte swizzle and 0: none; 3: L2's 256-byte promotion and 0: none; 0: no NaN fill.
    unsafe {
        cu(
            "cuTensorMapEncodeTiled",
            (h.cuTensorMapEncodeTiled)(
                &mut map as *mut TensorMap as *mut c_void,
                9,
                2,
                base as *mut c_void,
                dims.as_ptr(),
                strides.as_ptr(),
                boxes.as_ptr(),
                unit.as_ptr(),
                0,
                swizzle,
                ahead,
                0,
            ),
        )?
    };
    Ok(map)
}

/// `Device::max_clusters`.
///
/// # Safety
/// As there.
pub unsafe fn max_clusters(f: CuFunction, grid: u32, threads: u32, smem: u32, cluster: u32) -> Result<i32> {
    let h = hopper()?;
    let mut attr = LaunchAttribute { id: 0, _pad: 0, value: [0; 16] };
    let cfg = cluster_config(grid, threads, smem, cluster, Stream(std::ptr::null_mut()), std::slice::from_mut(&mut attr));
    let mut n = 0;
    // SAFETY: a function of a loaded module (the caller's contract); the configuration and its attribute live for the call; a host out-pointer.
    unsafe { cu("cuOccupancyMaxActiveClusters", (h.cuOccupancyMaxActiveClusters)(&mut n, f, &cfg as *const LaunchConfig as *const c_void))? };
    Ok(n)
}

/// `Device::launch_clusters`.
///
/// # Safety
/// As there.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_clusters(f: CuFunction, grid: u32, threads: u32, smem: u32, cluster: u32, early: bool, s: Stream, args: &mut [*mut c_void]) -> Result<()> {
    let h = hopper()?;
    let mut attrs = [LaunchAttribute { id: 0, _pad: 0, value: [0; 16] }, early_attribute()];
    let cfg = cluster_config(grid, threads, smem, cluster, s, &mut attrs[..1 + early as usize]);
    // SAFETY: the caller's arguments (its contract); the configuration and its attributes live for the call.
    unsafe { cu("cuLaunchKernelEx", (h.cuLaunchKernelEx)(&cfg as *const LaunchConfig as *const c_void, f, args.as_mut_ptr(), std::ptr::null_mut())) }
}

/// `Device::launch_early`, where the launch before it on the stream is a kernel's.
///
/// # Safety
/// As there.
pub unsafe fn launch_early(f: CuFunction, grid: [u32; 3], block: [u32; 3], smem: u32, s: Stream, args: &mut [*mut c_void]) -> Result<()> {
    let h = hopper()?;
    let attr = early_attribute();
    let cfg = LaunchConfig { grid, block, smem, stream: s, attrs: &attr, num_attrs: 1 };
    // SAFETY: the caller's arguments (its contract); the configuration and its attribute live for the call.
    unsafe { cu("cuLaunchKernelEx", (h.cuLaunchKernelEx)(&cfg as *const LaunchConfig as *const c_void, f, args.as_mut_ptr(), std::ptr::null_mut())) }
}

/// CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION (6) with its value, the int programmaticStreamSerializationAllowed, at 1.
fn early_attribute() -> LaunchAttribute {
    let mut attr = LaunchAttribute { id: 6, _pad: 0, value: [0; 16] };
    attr.value[0] = 1;
    attr
}

/// cuda.h's CUlaunchConfig and CUlaunchAttribute (the cluster's dimension, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION 4, `early_attribute`, or both), as cuLaunchKernelEx
/// and cuOccupancyMaxActiveClusters take them.
#[repr(C)]
struct LaunchConfig {
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    stream: Stream,
    attrs: *const LaunchAttribute,
    num_attrs: u32,
}

#[repr(C)]
struct LaunchAttribute {
    id: u32,
    _pad: u32,
    value: [u32; 16],
}

/// The launch of `grid` blocks in clusters, with `attrs`: the cluster's dimension is written to the first of them, the others are as they come.
fn cluster_config(grid: u32, threads: u32, smem: u32, cluster: u32, s: Stream, attrs: &mut [LaunchAttribute]) -> LaunchConfig {
    attrs[0] = LaunchAttribute { id: 4, _pad: 0, value: [0; 16] };
    attrs[0].value[..3].copy_from_slice(&[cluster, 1, 1]);
    LaunchConfig { grid: [grid, 1, 1], block: [threads, 1, 1], smem, stream: s, attrs: attrs.as_ptr(), num_attrs: attrs.len() as u32 }
}

/// (Where the driver shares no memory between processes, `SHARES`: nothing asks.)
#[cfg(not(target_os = "linux"))]
pub fn ipc_handle(_: u64) -> Result<String> {
    crate::ffi::err("GPU memory is shared between processes on Linux alone")
}

#[cfg(not(target_os = "linux"))]
pub fn ipc_open(_: &str) -> Result<u64> {
    crate::ffi::err("GPU memory is shared between processes on Linux alone")
}

#[cfg(test)]
mod tests {
    /// cuda.h's launch configuration and attribute: 56 and 72 bytes (the stream at 32, the attributes at 40).
    #[test]
    fn a_launch_configuration_is_cudas() {
        assert_eq!((std::mem::size_of::<super::LaunchConfig>(), std::mem::size_of::<super::LaunchAttribute>()), (56, 72));
        assert_eq!((std::mem::offset_of!(super::LaunchConfig, stream), std::mem::offset_of!(super::LaunchConfig, num_attrs)), (32, 48));
        // (the early launch's: the attribute's number, and its int behind the 8 bytes before the values)
        let early = super::early_attribute();
        assert_eq!((early.id, early.value[0], std::mem::offset_of!(super::LaunchAttribute, value)), (6, 1, 8));
        assert!(early.value[1..].iter().all(|&v| v == 0));
        // (a launch in clusters that begins early has both, the cluster's dimension first)
        let mut both = [super::early_attribute(), early];
        let cfg = super::cluster_config(48, 160, 0, 8, super::Stream(std::ptr::null_mut()), &mut both);
        assert_eq!((cfg.num_attrs, cfg.attrs), (2, both.as_ptr()));
        assert_eq!((both[0].id, &both[0].value[..4], both[1].id, both[1].value[0]), (4, &[8, 1, 1, 0][..], 6, 1));
    }
}
