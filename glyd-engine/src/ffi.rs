//! The binding: the CUDA driver (and cuBLAS) and, where `GLYD_GPU_LIB` names it or an AMD build looks for it, Glyd's GPU library (the C API of gpu/glyd_gpu.h, version
//! 26), loaded at run time; nothing is linked at build time. A CUDA build loads no library (`Lib::own`: its own kernels take every call). This is the only module that
//! names a symbol: the library's functions are resolved in `Lib::load` by their names (every function of glyd_gpu.h is exported by its name). The declarations are held to
//! gpu/glyd_gpu.h by a test (`declarations_are_the_header`).
//!
//! Device memory is a `u64` address (the driver's CUdeviceptr); the library takes it as a pointer. Every call returns
//! a `Result` with the status text of the driver or the library.

use crate::gpu_ops::{Gemm, GpuOps};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fmt;
use std::sync::OnceLock;

/// What an error is, for the parts of the program that act on it and not on its words (ROADMAP R16): `run` and the planner (the GPU's memory, no driver), the server and the service (a GPU
/// whose context is not to be used again). A call of the driver or of the GPU library that fails gives its status here and its call in the words (docs/design/runtime.md section 4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    /// None of the others: its words say what.
    #[default]
    Other,
    /// The GPU has no memory for what was asked of it (the driver's and the library's status 2).
    OutOfMemory,
    /// This computer has no GPU driver to load.
    NoDriver,
    /// The request's own doing: a prompt longer than the context, or than the cache holds with nothing else running. The server answers it 400; every other kind is the server's (500).
    Request,
    /// A bound the operator set ended the request (it waited or ran longer than the server lets one: `ops::Admission`): answered 503, as a server that is busy.
    Busy,
    /// A bound of the server's refused the request before any work, answered with this status: 413 a part of it past the bound, 429 a share of the bound
    /// that others hold (src/server/media.rs).
    Refused(u16),
    /// A call of the driver or of the GPU library failed with `status`. `sticky`: the GPU's context is not to be used after it (every later call fails the same way), so the model that ran
    /// on it stops, and the service starts it again.
    Device { status: i32, sticky: bool },
}

impl Kind {
    /// The kind of a status of the driver (CUDA_ERROR_*) or of the GPU library, whose statuses are the CUDA runtime's (the same numbers) and its own from `GLYD_GPU_BLAS_ERROR` on.
    pub fn of_status(status: c_int) -> Kind {
        match status {
            2 => Kind::OutOfMemory,
            // deinitialized, no device, an ECC error the GPU could not correct, an illegal address, a launch timed out, a hardware stack error, the context destroyed, an assert in a kernel,
            // an illegal instruction, a misaligned address, an invalid address space, an invalid program counter, a launch failed, unknown: the context is lost
            4 | 100 | 214 | 700 | 702 | 708 | 709 | 710 | 715 | 716 | 717 | 718 | 719 | 999 => Kind::Device { status, sticky: true },
            _ => Kind::Device { status, sticky: false },
        }
    }
}

/// An error in words, and what kind it is (`Kind`). `Error(words)` makes one: where the words hold those of the last error of a kind made on this thread, which is how an error is wrapped
/// (`Error(format!("layer 3: {e}"))`), it keeps that kind; else it is `Kind::Other`. `Error::of` makes one of a kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub msg: String,
    pub kind: Kind,
}

thread_local! {
    /// The last error of a kind made on this thread: its words and its kind (see `Error`).
    static LAST: std::cell::RefCell<Option<(String, Kind)>> = const { std::cell::RefCell::new(None) };
}

/// An error of these words (see the type `Error`): `Kind::Other`, or the kind of the error whose words these hold.
#[allow(non_snake_case)]
pub fn Error(msg: String) -> Error {
    let kind = LAST.with(|l| match &*l.borrow() {
        Some((m, k)) if msg.contains(m.as_str()) => *k,
        _ => Kind::Other,
    });
    if kind == Kind::Other {
        Error { msg, kind }
    } else {
        Error::of(kind, msg)
    }
}

impl Error {
    /// An error of `kind` in these words.
    pub fn of(kind: Kind, msg: impl Into<String>) -> Error {
        let msg = msg.into();
        if kind != Kind::Other {
            LAST.with(|l| *l.borrow_mut() = Some((msg.clone(), kind)));
        }
        Error { msg, kind }
    }

    /// The same error with `what` before its words ("WHAT: words").
    pub fn context(self, what: impl fmt::Display) -> Error {
        Error::of(self.kind, format!("{what}: {}", self.msg))
    }

    /// Whether the GPU's context is not to be used after it (`Kind::Device`'s `sticky`).
    pub fn sticky(&self) -> bool {
        matches!(self.kind, Kind::Device { sticky: true, .. })
    }

    /// The status of the driver's or the library's call that failed: the kind's, or, for an error that came here as words (from another process, or through a channel as text), the "(N)" its
    /// words end in, which is how `cu` and `Lib::ck` write it.
    pub fn status(&self) -> Option<i32> {
        match self.kind {
            Kind::Device { status, .. } => Some(status),
            Kind::OutOfMemory => Some(2),
            _ => self.msg.rsplit_once('(').and_then(|(_, n)| n.strip_suffix(')')).and_then(|n| n.parse().ok()),
        }
    }

    /// Whether the GPU had no memory for what was asked of it.
    pub fn out_of_memory(&self) -> bool {
        self.kind == Kind::OutOfMemory || self.status() == Some(2)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub fn err<T>(s: impl Into<String>) -> Result<T> {
    Err(Error(s.into()))
}

/// A CUDA stream (the runtime's cudaStream_t and the driver's CUstream are the same handle). Made by the device module alone (`dev::Dev`, `dev::Side`; the field is not
/// public, so a stream is not made from any pointer); `DEFAULT` is the context's legacy stream.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream(pub(crate) *mut c_void);

unsafe impl Send for Stream {}

impl Stream {
    pub const DEFAULT: Stream = Stream(std::ptr::null_mut());
}

pub type CuFunction = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuEvent = *mut c_void;

/// The CUDA driver's library, cuBLAS's and, in an AMD build, Glyd's GPU library by the system's names for them (a CUDA build loads none: `Lib::find`).
#[cfg(all(unix, not(glyd_hip)))]
pub const CUDA_DRIVER: &str = "libcuda.so.1";
#[cfg(all(windows, not(glyd_hip)))]
pub const CUDA_DRIVER: &str = "nvcuda.dll";
#[cfg(unix)]
const CUBLAS: [&str; 2] = ["libcublas.so.13", "libcublas.so.12"];
#[cfg(windows)]
const CUBLAS: [&str; 2] = ["cublas64_13.dll", "cublas64_12.dll"];
// (WebAssembly, the guide's calculator: it loads no library, `dl::open` refuses every one)
#[cfg(all(not(any(unix, windows)), not(glyd_hip)))]
pub const CUDA_DRIVER: &str = "libcuda";
#[cfg(not(any(unix, windows)))]
const CUBLAS: [&str; 1] = ["libcublas"];
// (an AMD build: the library hipcc made of the same source, gpu/build_lib_hip.sh)
#[cfg(all(unix, glyd_hip))]
const GPU_LIB: [&str; 1] = ["libglyd_gpu_hip.so"];
#[cfg(all(windows, glyd_hip))]
const GPU_LIB: [&str; 1] = ["libglyd_gpu_hip.dll"];

mod dl {
    use std::ffi::{c_char, c_void};
    #[cfg(unix)]
    use std::ffi::{c_int, CStr, CString};

    #[cfg(target_os = "macos")]
    const FLAGS: c_int = 0x2 | 0x4; // RTLD_NOW | RTLD_LOCAL
    #[cfg(all(unix, not(target_os = "macos")))]
    const FLAGS: c_int = 0x2; // RTLD_NOW

    #[cfg(unix)]
    extern "C" {
        fn dlopen(file: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    #[cfg(windows)]
    pub fn open(path: &str) -> Result<*mut c_void, String> {
        // SAFETY: a path; the search never takes the current folder (a DLL of the name planted there is not loaded: os::win::load_library).
        let h = unsafe { crate::os::win::load_library(path) };
        if h.is_null() {
            return Err(format!("{path}: {}", std::io::Error::last_os_error()));
        }
        Ok(h)
    }

    /// # Safety
    /// `handle` is one `open` gave; `name` is NUL-terminated.
    #[cfg(windows)]
    pub unsafe fn sym(handle: *mut c_void, name: &str) -> *mut c_void {
        crate::os::win::GetProcAddress(handle, name.as_ptr() as *const c_char)
    }

    #[cfg(unix)]
    pub fn open(path: &str) -> Result<*mut c_void, String> {
        let c = CString::new(path).map_err(|_| format!("{path}: a NUL in the path"))?;
        // SAFETY: a NUL-terminated path; dlerror's text is copied before another dl call.
        unsafe {
            let h = dlopen(c.as_ptr(), FLAGS);
            if h.is_null() {
                let e = dlerror();
                return Err(if e.is_null() { format!("{path}: not loaded") } else { CStr::from_ptr(e).to_string_lossy().into_owned() });
            }
            Ok(h)
        }
    }

    /// # Safety
    /// `handle` is one `open` gave; `name` is NUL-terminated.
    #[cfg(unix)]
    pub unsafe fn sym(handle: *mut c_void, name: &str) -> *mut c_void {
        dlsym(handle, name.as_ptr() as *const c_char)
    }

    #[cfg(not(any(unix, windows)))]
    pub fn open(path: &str) -> Result<*mut c_void, String> {
        Err(format!("{path}: this system loads no library"))
    }

    /// # Safety
    /// Nothing: no library is open here.
    #[cfg(not(any(unix, windows)))]
    pub unsafe fn sym(_handle: *mut c_void, _name: &str) -> *mut c_void {
        std::ptr::null_mut()
    }
}

/// A table of function pointers, each found by its field's name: `resolve` by the loader's symbol of that name, `resolve_with` by a lookup of the caller's.
macro_rules! table {
    ($vis:vis struct $name:ident { $( fn $f:ident ( $($arg:ty),* ) $(-> $ret:ty)? ; )* }) => {
        #[allow(non_snake_case, dead_code)]
        $vis struct $name { $( pub $f: unsafe extern "C" fn($($arg),*) $(-> $ret)? ),* }
        impl $name {
            /// # Safety
            /// `h` is a handle of a library whose functions of these names have these signatures.
            #[allow(dead_code)]
            unsafe fn resolve(h: *mut c_void) -> std::result::Result<$name, String> {
                Self::resolve_with(&|n| dl::sym(h, &format!("{n}\0")))
            }

            /// # Safety
            /// `find` gives, for a name, the address of a function of that name with the signature declared here (or null).
            unsafe fn resolve_with(find: &dyn Fn(&str) -> *mut c_void) -> std::result::Result<$name, String> {
                Ok($name { $( $f: {
                    let p = find(stringify!($f));
                    if p.is_null() { return Err(format!("no {}", stringify!($f))); }
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(p)
                } ),* })
            }

            /// (Tests) Each function's name and its arguments' and result's Rust types as declared here, which a test holds to the C header.
            #[cfg(test)]
            #[allow(dead_code)]
            pub(crate) const DECLARED: &'static [(&'static str, &'static [&'static str], &'static str)] =
                &[$((stringify!($f), &[$(stringify!($arg)),*], concat!("" $(, stringify!($ret))?)),)*];
        }
    };
}

table! {
    pub struct Driver {
        fn cuInit(c_uint) -> c_int;
        fn cuDriverGetVersion(*mut c_int) -> c_int;
        fn cuDeviceGet(*mut c_int, c_int) -> c_int;
        fn cuDeviceGetCount(*mut c_int) -> c_int;
        fn cuDeviceGetName(*mut c_char, c_int, c_int) -> c_int;
        fn cuDeviceGetAttribute(*mut c_int, c_int, c_int) -> c_int;
        fn cuDeviceTotalMem_v2(*mut usize, c_int) -> c_int;
        fn cuDevicePrimaryCtxRetain(*mut *mut c_void, c_int) -> c_int;
        fn cuDevicePrimaryCtxRelease_v2(c_int) -> c_int;
        fn cuCtxSetCurrent(*mut c_void) -> c_int;
        fn cuCtxGetCurrent(*mut *mut c_void) -> c_int;
        fn cuCtxGetDevice(*mut c_int) -> c_int;
        fn cuCtxCreate_v2(*mut *mut c_void, c_uint, c_int) -> c_int;
        fn cuCtxDestroy_v2(*mut c_void) -> c_int;
        fn cuCtxSynchronize() -> c_int;
        fn cuDeviceCanAccessPeer(*mut c_int, c_int, c_int) -> c_int;
        fn cuDeviceGetP2PAttribute(*mut c_int, c_int, c_int, c_int) -> c_int;
        fn cuDeviceGetPCIBusId(*mut c_char, c_int, c_int) -> c_int;
        fn cuCtxEnablePeerAccess(*mut c_void, c_uint) -> c_int;
        fn cuMemGetInfo_v2(*mut usize, *mut usize) -> c_int;
        fn cuMemAlloc_v2(*mut u64, usize) -> c_int;
        fn cuMemFree_v2(u64) -> c_int;
        fn cuMemcpyHtoD_v2(u64, *const c_void, usize) -> c_int;
        fn cuMemcpyHtoDAsync_v2(u64, *const c_void, usize, Stream) -> c_int;
        fn cuMemcpyDtoH_v2(*mut c_void, u64, usize) -> c_int;
        fn cuMemcpyDtoHAsync_v2(*mut c_void, u64, usize, Stream) -> c_int;
        fn cuMemcpyDtoDAsync_v2(u64, u64, usize, Stream) -> c_int;
        fn cuMemsetD8_v2(u64, u8, usize) -> c_int;
        fn cuMemsetD8Async(u64, u8, usize, Stream) -> c_int;
        fn cuMemHostAlloc(*mut *mut c_void, usize, c_uint) -> c_int;
        fn cuMemHostRegister_v2(*mut c_void, usize, c_uint) -> c_int;
        fn cuMemHostUnregister(*mut c_void) -> c_int;
        fn cuMemFreeHost(*mut c_void) -> c_int;
        fn cuStreamCreate(*mut Stream, c_uint) -> c_int;
        fn cuStreamDestroy_v2(Stream) -> c_int;
        fn cuStreamSynchronize(Stream) -> c_int;
        fn cuStreamBeginCapture_v2(Stream, c_int) -> c_int;
        fn cuStreamEndCapture(Stream, *mut CuGraph) -> c_int;
        fn cuGraphInstantiateWithFlags(*mut CuGraphExec, CuGraph, u64) -> c_int;
        fn cuGraphLaunch(CuGraphExec, Stream) -> c_int;
        fn cuGraphExecDestroy(CuGraphExec) -> c_int;
        fn cuGraphDestroy(CuGraph) -> c_int;
        fn cuEventCreate(*mut CuEvent, c_uint) -> c_int;
        fn cuEventRecord(CuEvent, Stream) -> c_int;
        fn cuEventRecordWithFlags(CuEvent, Stream, c_uint) -> c_int;
        fn cuEventQuery(CuEvent) -> c_int;
        fn cuStreamWaitEvent(Stream, CuEvent, c_uint) -> c_int;
        fn cuEventSynchronize(CuEvent) -> c_int;
        fn cuEventElapsedTime(*mut f32, CuEvent, CuEvent) -> c_int;
        fn cuEventDestroy_v2(CuEvent) -> c_int;
        fn cuModuleLoadData(*mut CuModule, *const c_void) -> c_int;
        fn cuModuleGetFunction(*mut CuFunction, CuModule, *const c_char) -> c_int;
        fn cuModuleUnload(CuModule) -> c_int;
        fn cuFuncSetAttribute(CuFunction, c_int, c_int) -> c_int;
        fn cuOccupancyMaxActiveBlocksPerMultiprocessor(*mut c_int, CuFunction, c_int, usize) -> c_int;
        fn cuLaunchKernel(CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Stream, *mut *mut c_void, *mut *mut c_void) -> c_int;
        fn cuGetErrorString(c_int, *mut *const c_char) -> c_int;
    }
}

#[cfg(not(glyd_hip))]
table! {
    pub struct Hopper {
        fn cuTensorMapEncodeTiled(*mut c_void, c_int, c_uint, *mut c_void, *const u64, *const u64, *const u32, *const u32, c_int, c_int, c_int, c_int) -> c_int;
        fn cuLaunchKernelEx(*const c_void, CuFunction, *mut *mut c_void, *mut *mut c_void) -> c_int;
        fn cuOccupancyMaxActiveClusters(*mut c_int, CuFunction, *const c_void) -> c_int;
    }
}

/// The driver's calls for Hopper's kernels (tensor maps, clusters: CUDA 12 on), from the driver the table came from; an error where it has none.
#[cfg(not(glyd_hip))]
pub fn hopper() -> Result<&'static Hopper> {
    static H: OnceLock<std::result::Result<Hopper, String>> = OnceLock::new();
    H.get_or_init(|| {
        driver().map_err(|e| e.msg)?;
        let h = dl::open(CUDA_DRIVER)?;
        // SAFETY: libcuda's functions of these names and signatures (cuda.h, CUDA 12.0 on).
        unsafe { Hopper::resolve(h) }.map_err(|e| format!("{CUDA_DRIVER}: {e} (a driver of CUDA 12 or later has them)"))
    })
    .as_ref()
    .map_err(|e| Error::of(Kind::NoDriver, e.clone()))
}

#[cfg(all(target_os = "linux", not(glyd_hip)))]
table! {
    pub struct Between {
        fn cuIpcGetMemHandle(*mut IpcHandle, u64) -> c_int;
        fn cuIpcOpenMemHandle_v2(*mut u64, IpcHandle, c_uint) -> c_int;
    }
}

/// cuda.h's CUipcMemHandle: 64 bytes that name an allocation to another process of this computer.
#[cfg(all(target_os = "linux", not(glyd_hip)))]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IpcHandle([u8; 64]);

/// The driver's calls that share GPU memory between processes (src/kept.rs).
#[cfg(all(target_os = "linux", not(glyd_hip)))]
fn between() -> Result<&'static Between> {
    static B: OnceLock<std::result::Result<Between, String>> = OnceLock::new();
    B.get_or_init(|| {
        driver().map_err(|e| e.msg)?;
        let h = dl::open(CUDA_DRIVER)?;
        // SAFETY: libcuda's functions of these names and signatures (cuda.h, CUDA 11 on).
        unsafe { Between::resolve(h) }
    })
    .as_ref()
    .map_err(|e| Error::of(Kind::NoDriver, e.clone()))
}

/// The handle of the allocation at `at` (the whole of one, in the current context), in hexadecimal: what another process of this account opens it by.
#[cfg(all(target_os = "linux", not(glyd_hip)))]
pub fn ipc_handle(at: u64) -> Result<String> {
    let mut h = IpcHandle([0; 64]);
    // SAFETY: a host out-pointer; `at` is an allocation of the current context (the driver says an error of any other address).
    unsafe { cu("cuIpcGetMemHandle", (between()?.cuIpcGetMemHandle)(&mut h, at))? };
    Ok(h.0.iter().map(|b| format!("{b:02x}")).collect())
}

/// Another process's allocation, by its handle, mapped in the current context: its address there, for the context's life.
#[cfg(all(target_os = "linux", not(glyd_hip)))]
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

/// AMD GPUs: a build with GLYD_HIP=1 (build.rs: the kernels by hipcc, cfg `glyd_hip`) takes the driver's table from HIP's runtime, libamdhip64, whose functions take
/// the driver API's calls with the same arguments and flags (the numbers of the flags the engine passes are the same in HIP: a non-blocking stream 1, a relaxed capture 2,
/// portable pinned memory 1, mapped 2, an event without timing 2, an external record 1, "not ready" 600). Two calls differ: a device's attributes go by HIP's numbers, and a kernel
/// needs no opt-in for its dynamic shared memory (a block takes up to the device's 64 KiB, RDNA 3 and 4; a launch asking more fails there).
/// The choice is the build's, not the machine's: a binary holds one vendor's kernels, so the other vendor's runtime could not run it anyway, and the CUDA build stays as it was.
#[cfg(glyd_hip)]
mod hip {
    use super::{dl, Driver};
    use std::ffi::{c_int, c_void};
    use std::sync::OnceLock;

    #[cfg(unix)]
    const LIBS: [&str; 2] = ["libamdhip64.so.7", "libamdhip64.so.6"];
    #[cfg(windows)]
    const LIBS: [&str; 2] = ["amdhip64_7.dll", "amdhip64_6.dll"];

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

    /// The table by `sym` (HIP's name to its address; the adapters' where HIP's differ).
    ///
    /// # Safety
    /// `sym` gives the address of HIP's function of a name, with the signature HIP's headers give it, or null.
    unsafe fn table(sym: &dyn Fn(&str) -> *mut c_void) -> Result<Driver, String> {
        Driver::resolve_with(&|n| match n {
            "cuDeviceGetAttribute" if !sym("hipDeviceGetAttribute").is_null() => get_attribute as *mut c_void,
            "cuFuncSetAttribute" => set_func_attribute as *mut c_void,
            _ => NAMES.iter().find(|p| p.0 == n).map_or(std::ptr::null_mut(), |p| sym(p.1)),
        })
    }

    pub(super) fn driver() -> Result<Driver, String> {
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
}

/// The driver, loaded and initialized once.
pub fn driver() -> Result<&'static Driver> {
    static D: OnceLock<std::result::Result<Driver, (Kind, String)>> = OnceLock::new();
    D.get_or_init(|| {
        #[cfg(glyd_hip)]
        let d = hip::driver().map_err(|e| (Kind::NoDriver, e))?;
        #[cfg(not(glyd_hip))]
        let d = {
            let h = dl::open(CUDA_DRIVER).map_err(|e| (Kind::NoDriver, format!("no CUDA driver ({e})")))?;
            // SAFETY: libcuda's functions of these names (CUDA 11 on: the _v2 ones).
            unsafe { Driver::resolve(h) }.map_err(|e| (Kind::NoDriver, format!("{CUDA_DRIVER}: {e}")))?
        };
        // SAFETY: no pointers.
        match unsafe { (d.cuInit)(0) } {
            0 => Ok(d),
            s if cfg!(glyd_hip) => Err((Kind::of_status(s), format!("hipInit: HIP error {s} (100: no AMD GPU the runtime can use)"))),
            s => Err((Kind::of_status(s), format!("cuInit: CUDA error {s}"))),
        }
    })
    .as_ref()
    .map_err(|(k, e)| Error::of(*k, e.clone()))
}

/// A driver status as a `Result`, with the driver's text.
pub fn cu(call: &str, status: c_int) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let mut text: *const c_char = std::ptr::null();
    // SAFETY: cuGetErrorString gives a static string.
    let text = unsafe {
        match driver() {
            Ok(d) if (d.cuGetErrorString)(status, &mut text) == 0 && !text.is_null() => CStr::from_ptr(text).to_string_lossy().into_owned(),
            _ => format!("CUDA error {status}"),
        }
    };
    Err(Error::of(Kind::of_status(status), format!("{call}: {text} ({status})")))
}

/// The C API version this binding is written for (glyd_gpu.h's GLYD_GPU_API_VERSION).
pub const API_VERSION: c_int = 26;

/// The name a library call goes by in an error: the function's own.
macro_rules! call {
    ($n:literal) => {
        $n
    };
}

table! {
    pub struct Api {
        fn glyd_gpu_api_version() -> c_int;
        fn glyd_gpu_cuda_version() -> c_int;
        fn glyd_gpu_error_string(c_int) -> *const c_char;
        fn glyd_gpu_gpu(*mut c_int) -> c_int;
        fn glyd_gpu_mma_way(i64, i64, i64, i64, *mut c_int, *mut i64) -> c_int;
        fn glyd_gpu_mma12_way(i64, i64, i64, i64, *mut c_int, *mut i64) -> c_int;
        fn glyd_gpu_mma12_linear_workspace(i64, i64, i64, i64, *mut usize) -> c_int;
        fn glyd_gpu_mma12_linear(*const u8, *const u32, *const i32, *const u32, i64, i64, *const u16, i64, *const u16, *mut u16, i64, *mut c_void, usize, *mut c_int, Stream) -> c_int;
        fn glyd_gpu_mma12_unpack(*const u8, *const u32, *const i32, *const u32, i64, i64, i64, *mut u16, i64, Stream) -> c_int;
        fn glyd_gpu_mma_linear_workspace(i64, i64, i64, i64, *mut usize) -> c_int;
        fn glyd_gpu_mma_linear(*const u8, *const u8, *const i32, *const u32, i64, i64, *const u16, i64, *const u16, *mut u16, i64, *mut c_void, usize, *mut c_int, Stream) -> c_int;
        fn glyd_gpu_mma_unpack(*const u8, *const u8, *const i32, *const u32, i64, i64, i64, *mut u16, i64, Stream) -> c_int;
        fn glyd_gpu_mma_rows(*const u8, *const u8, *const i32, *const u32, i64, i64, *const i64, i64, *mut u16, Stream) -> c_int;
        fn glyd_gpu_mma12_rows(*const u8, *const u32, *const i32, *const u32, i64, i64, *const i64, i64, *mut u16, Stream) -> c_int;
        fn glyd_gpu_moe_way(*const i64, i64, i64, *mut i32, Stream) -> c_int;
        fn glyd_gpu_f8_size_workspace(i64, i64, *mut usize) -> c_int;
        fn glyd_gpu_f8_size(*const u8, i64, i64, i64, *mut u32, *mut c_void, usize, *mut i64, Stream) -> c_int;
        fn glyd_gpu_f8_pack(*const u8, i64, i64, i64, *const u32, *mut u8, *mut u32, i64, Stream) -> c_int;
        fn glyd_gpu_f8_unpack(*const u8, *const u32, *const u32, i64, i64, *mut u8, i64, Stream) -> c_int;
        fn glyd_gpu_f8_linear_workspace(i64, i64, i64, *mut usize) -> c_int;
        fn glyd_gpu_f8_linear(*const u8, *const u32, *const u32, i64, i64, i64, *const c_void, i64, *const u16, i64, i64, *mut u16, i64, *mut c_void, usize, *mut c_int, Stream) -> c_int;
        fn glyd_gpu_f8_moe_workspace(i64, i64, i64, i64, *mut usize) -> c_int;
        fn glyd_gpu_f8_moe(*const u8, *const u32, *const u32, i64, i64, i64, *const f32, i64, *const u16, i64, *const i32, i64, i64, i64, i64, *mut u16, i64, *mut c_void, usize, *mut c_int, Stream) -> c_int;
        fn glyd_gpu_f8h_size(*const u8, i64, i64, i64, *mut u32, *mut c_void, usize, *mut i64, Stream) -> c_int;
        fn glyd_gpu_f8h_pack(*const u8, i64, i64, i64, *const u32, *mut u8, *mut u32, i64, Stream) -> c_int;
        fn glyd_gpu_f8h_unpack(*const u8, *const u32, *const u32, i64, i64, *mut u8, i64, Stream) -> c_int;
        fn glyd_gpu_f8h_linear(*const u8, *const u32, *const u32, i64, i64, i64, *const c_void, i64, *const u16, i64, i64, *mut u16, i64, *mut c_void, usize, *mut c_int, Stream) -> c_int;
        fn glyd_gpu_f8h_moe(*const u8, *const u32, *const u32, i64, i64, i64, *const f32, i64, *const u16, i64, *const i32, i64, i64, i64, i64, *mut u16, i64, *mut c_void, usize, *mut c_int, Stream) -> c_int;
        fn glyd_gpu_f8h_plain(c_int) -> c_int;
        fn glyd_gpu_mma_moe_workspace(i64, i64, i64, i64, i64, i64, i64, *mut usize) -> c_int;
        fn glyd_gpu_mma_moe_as(*const u8, *const u8, *const i32, *const u32, i64, i64, i64, *const u16, i64, i64, i64, *const i32, i64, *const u16, *const c_void, i64, *const i64, *mut u16, *mut c_void, usize, *mut c_int, Stream, i64, i64) -> c_int;
        fn glyd_gpu_mma_moe_placed_as(*const u8, *const u8, *const i32, *const u32, i64, i64, i64, i64, *const u16, i64, i64, i64, *const i32, i64, *const u16, *const c_void, i64, *const i64, *mut u16, *mut c_void, usize, *mut c_int, Stream, i64, i64) -> c_int;
        fn glyd_gpu_mma12_moe_workspace(i64, i64, i64, i64, i64, i64, i64, *mut usize) -> c_int;
        fn glyd_gpu_mma12_moe_as(*const u8, *const u32, *const i32, *const u32, i64, i64, i64, *const u16, i64, i64, i64, *const i32, i64, *const u16, *const c_void, i64, *const i64, *mut u16, *mut c_void, usize, *mut c_int, Stream, i64, i64) -> c_int;
        fn glyd_gpu_kv_leaf_bytes(i64, i64, i64, *mut i64) -> c_int;
        fn glyd_gpu_kv_extra_bytes(i64, *mut i64) -> c_int;
        fn glyd_gpu_kv_second_bytes(i64, i64, *mut i64) -> c_int;
        fn glyd_gpu_kv_write(*const u16, i64, *const u16, i64, *const i64, i64, *mut u8, i64, *const u8, *const u8, i64, i64, i64, *mut u8, i64, *mut u8, i64, i64, *mut u32, *mut u32, i64, i64, Stream) -> c_int;
        fn glyd_gpu_kv_release(*mut u8, i64, i64, *const i32, i64, i64, i64, i64, *mut u8, i64, *mut u8, i64, i64, *mut u32, *mut u32, i64, Stream) -> c_int;
        fn glyd_gpu_kv_unpack(*const u8, i64, *const i32, i64, *const u8, *const u8, i64, i64, i64, *const u8, i64, *const u8, i64, *mut u16, *mut u16, Stream) -> c_int;
        fn glyd_gpu_kv_image_bytes(i64, i64, i64, *mut i64) -> c_int;
        fn glyd_gpu_kv_save(*const u8, i64, i64, *const i32, i64, i64, i64, i64, *const u8, i64, *const u8, i64, i64, *mut u8, *mut u32, Stream) -> c_int;
        fn glyd_gpu_kv_load(*const u8, *const i32, i64, *mut u8, i64, i64, i64, i64, i64, *mut u8, i64, *mut u8, i64, i64, *mut u32, i64, Stream) -> c_int;
        fn glyd_gpu_kv_gather(*const u8, i64, *const i32, *const i32, i64, *const u8, *const u8, i64, i64, i64, *const u8, i64, *const u8, i64, *mut u16, Stream) -> c_int;
        fn glyd_gpu_kv_work_put(*const u16, i64, *const u16, i64, *const i64, i64, i64, i64, *mut u16, i64, Stream) -> c_int;
        fn glyd_gpu_kv_decode_shares(i64, i64, i64, *mut i64) -> c_int;
        fn glyd_gpu_kv_decode_workspace(i64, i64, i64, i64, i64, *mut usize) -> c_int;
        fn glyd_gpu_kv_floor_set(c_int) -> c_int;
        fn glyd_gpu_kv_decode(*const u16, i64, *const u8, i64, *const u8, *const u8, *const i32, i64, *const i32, i64, i64, i64, i64, i64, i64, *const u8, i64, *const u8, i64, f64, *mut u16, i64, *mut c_void, usize, Stream) -> c_int;
        fn glyd_gpu_kv_decode_from(*const u16, i64, *const u8, i64, *const u8, *const u8, *const i32, i64, *const i32, *const i32, i64, i64, i64, i64, i64, i64, i64, *const u8, i64, *const u8, i64, f64, *mut u16, i64, *mut c_void, usize, Stream) -> c_int;
        fn glyd_gpu_kv_prefill(*const u16, i64, *const u16, i64, *const u16, i64, i64, i64, i64, *const u8, i64, *const u8, *const u8, *const i32, i64, i64, i64, i64, *const u8, i64, *const u8, i64, f64, i64, f64, *const f32, *mut u16, i64, Stream) -> c_int;
        fn glyd_gpu_kv_decode_bf16(*const u16, i64, *const u16, *const u16, *const i32, i64, i64, *const i32, *const i32, i64, i64, i64, i64, i64, i64, f64, *mut u16, i64, *mut c_void, usize, Stream) -> c_int;
        fn glyd_gpu_kv_prefill_bf16(*const u16, i64, *const u16, *const u16, *const i32, i64, i64, i64, i64, i64, i64, i64, f64, i64, f64, *const f32, *mut u16, i64, Stream) -> c_int;
    }
}

table! {
    pub struct BlasApi {
        fn cublasCreate_v2(*mut *mut c_void) -> c_int;
        fn cublasDestroy_v2(*mut c_void) -> c_int;
        fn cublasSetStream_v2(*mut c_void, Stream) -> c_int;
        fn cublasGemmEx(*mut c_void, c_int, c_int, c_int, c_int, c_int, *const c_void, *const c_void, c_int, c_int, *const c_void, c_int, c_int, *const c_void, *mut c_void, c_int, c_int, c_int, c_int) -> c_int;
    }
}

/// What NCCL's communicators are named by: 128 bytes the first GPU's makes and every other is given.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcclId(pub [u8; 128]);

table! {
    pub struct NcclApi {
        fn ncclGetVersion(*mut c_int) -> c_int;
        fn ncclGetUniqueId(*mut NcclId) -> c_int;
        fn ncclCommInitRank(*mut *mut c_void, c_int, NcclId, c_int) -> c_int;
        fn ncclCommDestroy(*mut c_void) -> c_int;
        fn ncclCommAbort(*mut c_void) -> c_int;
        fn ncclCommGetAsyncError(*mut c_void, *mut c_int) -> c_int;
        fn ncclGetErrorString(c_int) -> *const c_char;
        fn ncclAllGather(*const c_void, *mut c_void, usize, c_int, *mut c_void, Stream) -> c_int;
    }
}

/// NVIDIA's NCCL, or in an AMD build AMD's RCCL, whose functions go by the same names: by the system's name for it, or the file `$GLYD_NCCL`. Opened at run
/// time, never shipped (src/nccl.rs uses it).
#[cfg(not(glyd_hip))]
pub const NCCL: &str = "libnccl.so.2";
#[cfg(glyd_hip)]
pub const NCCL: &str = "librccl.so.1";

/// The library's functions and the file they are from; what the loader said of each place where there is none.
pub fn nccl() -> std::result::Result<(NcclApi, String), String> {
    let mut said = Vec::new();
    for t in crate::tune!("GLYD_NCCL").into_iter().chain([NCCL.to_string()]) {
        // SAFETY: NCCL's functions of these names have these signatures (nccl.h, NCCL 2; rccl.h).
        match dl::open(&t).and_then(|h| unsafe { NcclApi::resolve(h) }.map_err(|e| format!("{t}: {e}"))) {
            Ok(api) => return Ok((api, t)),
            Err(e) => said.push(e),
        }
    }
    Err(said.join("; "))
}

/// NVIDIA's cuBLAS, where the machine has it (opened at run time, never shipped): the product of a matrix decoded to bf16 for a long prompt, as the vLLM plugin's route DECODE does.
pub struct Blas {
    api: BlasApi,
    handle: *mut c_void,
    pub path: String,
}

// SAFETY: a handle used by one thread at a time (the engine's); cuBLAS handles may move between threads.
unsafe impl Send for Blas {}

impl Blas {
    /// Whether `find` would find it, without making a handle.
    pub fn present() -> bool {
        Blas::candidates().iter().any(|t| dl::open(t).is_ok_and(|h| unsafe { BlasApi::resolve(h) }.is_ok()))
    }

    fn candidates() -> Vec<String> {
        let mut tries: Vec<String> = Vec::new();
        // (an AMD build has no cuBLAS: a decoded matrix's product is the library's or the engine's own)
        if cfg!(glyd_hip) || crate::tune!("GLYD_ENGINE_BLAS").is_some_and(|v| v == "off") {
            return tries;
        }
        if let Some(p) = crate::tune!("GLYD_CUBLAS") {
            tries.push(p);
        }
        let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf()));
        for n in CUBLAS {
            if let Some(b) = &beside {
                tries.push(b.join(n).to_string_lossy().into_owned());
            }
            tries.push(n.to_string());
        }
        tries
    }

    /// `$GLYD_CUBLAS` (a path), else libcublas.so.13 or .12 on the loader's path or beside the executable; None where it is not there (or GLYD_ENGINE_BLAS=off).
    pub fn find() -> Option<Blas> {
        for t in Blas::candidates() {
            let Ok(h) = dl::open(&t) else { continue };
            // SAFETY: cuBLAS's functions of these names have these signatures.
            let Ok(api) = (unsafe { BlasApi::resolve(h) }) else { continue };
            let mut handle = std::ptr::null_mut();
            // SAFETY: a host out-pointer.
            if unsafe { (api.cublasCreate_v2)(&mut handle) } != 0 {
                continue;
            }
            return Some(Blas { api, handle, path: t });
        }
        None
    }
}

impl Gemm for Blas {
    unsafe fn gemm_nt(&self, s: Stream, w: u64, x: u64, y: u64, o: i32, k: i32, m: i32) -> Result<()> {
        let (alpha, beta) = (1.0f32, 0.0f32);
        let r = (self.api.cublasSetStream_v2)(self.handle, s);
        if r != 0 {
            return err(format!("cublasSetStream: status {r}"));
        }
        // column-major: Y^T [o, m] = W (k x o, transposed) X^T (k x m)
        let r = (self.api.cublasGemmEx)(
            self.handle,
            1,
            0,
            o,
            m,
            k,
            &alpha as *const f32 as *const c_void,
            w as *const c_void,
            14,
            k,
            x as *const c_void,
            14,
            k,
            &beta as *const f32 as *const c_void,
            y as *mut c_void,
            14,
            o,
            68,
            -1,
        );
        if r != 0 {
            return err(format!("cublasGemmEx: status {r}"));
        }
        Ok(())
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        // SAFETY: the handle cublasCreate made, destroyed once.
        unsafe { (self.api.cublasDestroy_v2)(self.handle) };
    }
}

/// A packed matrix W [rows, cols] as its buffers sit in device memory: the tiered `mma` layout (10.8 bits a weight) or the 12-bit `mma12` one.
#[derive(Clone, Copy, Debug)]
pub struct Pack {
    pub data: u64,
    pub words: Words,
    pub rows: i64,
    pub cols: i64,
}

/// What a layout has besides its data.
#[derive(Clone, Copy, Debug)]
pub enum Words {
    Tiered { blocks: u64, block_base: u64, tiers: [u32; 3] },
    Twelve { exc: u64, exc_base: u64, sym: [u32; 4] },
}

impl Pack {
    pub fn is_twelve(&self) -> bool {
        matches!(self.words, Words::Twelve { .. })
    }
}

/// `KvGeom::dim` with this set: a tensor held in the keys' tile layout alone (no V tile; glyd_gpu.h).
pub const KV_ONE_STREAM: i64 = 1 << 16;

/// The paged KV cache's geometry and pools, as the kernels take them (a layer's pool is passed per call).
#[derive(Clone, Copy, Debug)]
pub struct KvGeom {
    pub heads: i64,
    pub dim: i64,
    pub arena: i64,
    pub page_stride: i64,
    pub escape: u64,
    pub nchunks: i64,
    pub raw: u64,
    pub nslabs: i64,
}

/// The engine's GPU operations (`GpuOps`): its own kernels (`fold`), and for what they do not take the library, loaded (never unloaded) and of this
/// binding's C API version; or no library (a CUDA build's default), where such a call is refused.
pub struct Lib {
    api: Option<Api>,
    pub path: String,
}

impl Lib {
    /// No library: the engine's own kernels alone (a CUDA build's default, and `GLYD_GPU_LIB=none`); a call they do not take is refused as the
    /// library refuses one.
    pub fn own() -> Lib {
        Lib { api: None, path: "none: the engine runs its own kernels (GLYD_GPU_LIB=PATH loads Glyd's GPU library)".to_string() }
    }

    /// Whether a library is loaded (`GLYD_GPU_LIB`, or an AMD build's).
    pub fn loaded(&self) -> bool {
        self.api.is_some()
    }

    /// The library's table; with none loaded, the library's refusal of the call (`call`, as `ck` names it: cudaErrorInvalidValue's words and
    /// status), which the engine's own kernels did not take: an argument they refuse, or a plan they do not have (a development build's variable's).
    fn api(&self, call: &str) -> Result<&Api> {
        self.api.as_ref().ok_or_else(|| {
            let why = "the engine's own kernels do not take this call, and no GPU library is loaded (GLYD_GPU_LIB=PATH loads one)";
            Error::of(Kind::of_status(1), format!("{call}: invalid argument (1); {why}"))
        })
    }

    /// The library at `path`.
    pub fn load(path: &str) -> Result<Lib> {
        let h = dl::open(path).map_err(Error)?;
        // the version first, by its name (every library exports it; 0.21.0's has none: 1)
        // SAFETY: glyd_gpu_api_version takes no argument in every version that has it.
        let v = unsafe {
            let f = dl::sym(h, "glyd_gpu_api_version\0");
            if f.is_null() {
                1
            } else {
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(f)()
            }
        };
        if v != API_VERSION {
            return err(format!("{path}: C API version {v}, where this engine is written for {API_VERSION}: take the library of this engine's release"));
        }
        // the functions by their names
        // SAFETY: `h` is the library's handle; its functions have the signatures declared in `Api` at this version.
        let api = unsafe { Api::resolve(h) }.map_err(|e| Error(format!("{path}: {e}")))?;
        Ok(Lib { api: Some(api), path: path.to_string() })
    }

    /// The engine's GPU operations: the library `$GLYD_GPU_LIB` names, loaded (`none`: none); else, in a CUDA build, none (`Lib::own`: its own
    /// kernels take every call; foldcheck loads the library by the variable to compare them with it), and in an AMD build, whose operations
    /// are the library's still, libglyd_gpu_hip beside the executable, else by the loader's search.
    pub fn find() -> Result<Lib> {
        if let Ok(p) = std::env::var("GLYD_GPU_LIB") {
            return if p == "none" { Ok(Lib::own()) } else { Lib::load(&p) };
        }
        #[cfg(not(glyd_hip))]
        return Ok(Lib::own());
        #[cfg(glyd_hip)]
        {
            let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf()));
            let mut why = Vec::new();
            for n in GPU_LIB {
                let mut tries = Vec::new();
                if let Some(b) = &beside {
                    tries.push(b.join(n).to_string_lossy().into_owned());
                }
                tries.push(n.to_string());
                for t in tries {
                    match Lib::load(&t) {
                        Ok(l) => return Ok(l),
                        Err(e) => why.push(e.msg),
                    }
                }
            }
            err(format!("Glyd's GPU library not found (set GLYD_GPU_LIB): {}", why.join("; ")))
        }
    }

    /// The CUDA runtime the library was built with; None where no library is loaded (`GLYD_GPU_LIB=none`).
    pub fn cuda_version(&self) -> Option<i32> {
        // SAFETY: no arguments.
        self.api.as_ref().map(|a| unsafe { (a.glyd_gpu_cuda_version)() })
    }

    fn ck(&self, call: &str, status: c_int) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: the library's static text.
        let t = unsafe {
            let p = self.api.as_ref().map_or(std::ptr::null(), |a| (a.glyd_gpu_error_string)(status));
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(Error::of(Kind::of_status(status), format!("{call}: {t} ({status})")))
    }

    /// `GpuOps::linear_workspace` by the library's own plans (`route`: the GPU's own where negative, else the route given): the oracle of the engine's
    /// (`fold::linear_workspace`), and every route it has not folded.
    pub(crate) fn library_linear_workspace(&self, twelve: bool, o: i64, k: i64, m: i64, route: i64) -> Result<usize> {
        let mut b = 0usize;
        // SAFETY: a host out-pointer.
        let r = unsafe {
            if twelve {
                (self.api(call!("linear_workspace"))?.glyd_gpu_mma12_linear_workspace)(o, k, m, route, &mut b)
            } else {
                (self.api(call!("linear_workspace"))?.glyd_gpu_mma_linear_workspace)(o, k, m, route, &mut b)
            }
        };
        self.ck(call!("linear_workspace"), r)?;
        Ok(b)
    }

    /// `GpuOps::linear` by the library's own kernels (`route` as `library_linear_workspace`'s): the oracle of the engine's (`fold::linear`), and every
    /// route it has not folded.
    ///
    /// # Safety
    /// As `GpuOps::linear`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_linear(&self, w: &Pack, x: u64, m: i64, y: u64, ws: u64, ws_bytes: usize, done: u64, route: i64, cs: Stream) -> Result<()> {
        let r = match w.words {
            Words::Tiered { blocks, block_base, tiers } => (self.api(call!("linear"))?.glyd_gpu_mma_linear)(
                w.data as *const u8,
                blocks as *const u8,
                block_base as *const i32,
                tiers.as_ptr(),
                w.rows,
                w.cols,
                x as *const u16,
                m,
                std::ptr::null(),
                y as *mut u16,
                route,
                ws as *mut c_void,
                ws_bytes,
                done as *mut c_int,
                cs,
            ),
            Words::Twelve { exc, exc_base, sym } => (self.api(call!("linear"))?.glyd_gpu_mma12_linear)(
                w.data as *const u8,
                exc as *const u32,
                exc_base as *const i32,
                sym.as_ptr(),
                w.rows,
                w.cols,
                x as *const u16,
                m,
                std::ptr::null(),
                y as *mut u16,
                route,
                ws as *mut c_void,
                ws_bytes,
                done as *mut c_int,
                cs,
            ),
        };
        self.ck(call!("linear"), r)
    }

    /// `GpuOps::kv_decode_splits` by the library's own kernels and plan: the oracle of the engine's (`fold`).
    pub(crate) fn library_kv_decode_splits(&self, b: i64, h: i64, max_pages: i64) -> Result<i64> {
        let mut s = 0;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("kv_decode_shares"))?.glyd_gpu_kv_decode_shares)(b, h, max_pages, &mut s) };
        self.ck(call!("kv_decode_shares"), r)?;
        Ok(s)
    }

    /// `GpuOps::kv_floor_set` by the library's own kernels and plan: the oracle of the engine's (`fold`).
    pub(crate) fn library_kv_floor_set(&self, floor: i32) -> Result<()> {
        // SAFETY: a plain value.
        let r = unsafe { (self.api(call!("kv_floor_set"))?.glyd_gpu_kv_floor_set)(floor) };
        self.ck(call!("kv_floor_set"), r)
    }

    /// `GpuOps::kv_decode` by the library's own kernels and plan: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::kv_decode`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_decode(
        &self,
        g: &KvGeom,
        group: i64,
        pool: u64,
        kbase: u64,
        vbase: u64,
        q: u64,
        q_stride: i64,
        block_table: u64,
        bt_stride: i64,
        seq_lens: u64,
        b: i64,
        splits: i64,
        scale: f64,
        out: u64,
        out_stride: i64,
        ws: u64,
        ws_bytes: usize,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_decode"))?.glyd_gpu_kv_decode)(
            q as *const u16,
            q_stride,
            pool as *const u8,
            g.page_stride,
            kbase as *const u8,
            vbase as *const u8,
            block_table as *const i32,
            bt_stride,
            seq_lens as *const i32,
            b,
            splits,
            g.heads,
            group,
            g.dim,
            g.arena,
            g.escape as *const u8,
            g.nchunks,
            g.raw as *const u8,
            g.nslabs,
            scale,
            out as *mut u16,
            out_stride,
            ws as *mut c_void,
            ws_bytes,
            cs,
        );
        self.ck(call!("kv_decode"), r)
    }

    /// `GpuOps::kv_decode_from` by the library's own kernels and plan: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::kv_decode_from`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_decode_from(
        &self,
        g: &KvGeom,
        group: i64,
        pool: u64,
        kbase: u64,
        vbase: u64,
        q: u64,
        q_stride: i64,
        block_table: u64,
        bt_stride: i64,
        seq_lens: u64,
        first: u64,
        round: bool,
        b: i64,
        splits: i64,
        scale: f64,
        out: u64,
        out_stride: i64,
        ws: u64,
        ws_bytes: usize,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_decode_from"))?.glyd_gpu_kv_decode_from)(
            q as *const u16,
            q_stride,
            pool as *const u8,
            g.page_stride,
            kbase as *const u8,
            vbase as *const u8,
            block_table as *const i32,
            bt_stride,
            seq_lens as *const i32,
            first as *const i32,
            round as i64,
            b,
            splits,
            g.heads,
            group,
            g.dim,
            g.arena,
            g.escape as *const u8,
            g.nchunks,
            g.raw as *const u8,
            g.nslabs,
            scale,
            out as *mut u16,
            out_stride,
            ws as *mut c_void,
            ws_bytes,
            cs,
        );
        self.ck(call!("kv_decode_from"), r)
    }

    /// Rows `ids` of W (int64 on the device, `n` of them) into `out` [n, cols] bf16, bit for bit the rows `unpack` gives: an embedding's lookup of tokens the GPU holds, one launch
    /// whatever they are (an id outside W's rows: a row of zeros). The library's `mma_rows`.
    ///
    /// # Safety
    /// As `linear`; `ids` holds n int64 on the device, `out` room for n rows.
    pub unsafe fn rows(&self, w: &Pack, ids: u64, n: i64, out: u64, cs: Stream) -> Result<()> {
        // (the engine's own kernels, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::rows(w, ids, n, out, cs)? {
            return Ok(());
        }
        self.library_rows(w, ids, n, out, cs)
    }

    /// `rows` by the library's own kernels (glyd_gpu_mma_rows, glyd_gpu_mma12_rows): the oracle of the engine's (`fold::rows`).
    ///
    /// # Safety
    /// As `rows`.
    pub(crate) unsafe fn library_rows(&self, w: &Pack, ids: u64, n: i64, out: u64, cs: Stream) -> Result<()> {
        let r = match w.words {
            Words::Tiered { blocks, block_base, tiers } => (self.api(call!("rows"))?.glyd_gpu_mma_rows)(
                w.data as *const u8,
                blocks as *const u8,
                block_base as *const i32,
                tiers.as_ptr(),
                w.cols,
                w.rows,
                ids as *const i64,
                n,
                out as *mut u16,
                cs,
            ),
            Words::Twelve { exc, exc_base, sym } => (self.api(call!("rows"))?.glyd_gpu_mma12_rows)(
                w.data as *const u8,
                exc as *const u32,
                exc_base as *const i32,
                sym.as_ptr(),
                w.cols,
                w.rows,
                ids as *const i64,
                n,
                out as *mut u16,
                cs,
            ),
        };
        self.ck(call!("rows"), r)
    }

    /// The pages of the blocks `blocks` [n] (int32, below `nblocks`) of layer `layer`'s pool cleared as a page's first token clears them: the escape chunks or the
    /// raw slab each holds back to their pools (by owner), counted in `status`. For blocks no sequence holds and whose content is not read again.
    ///
    /// # Safety
    /// As `kv_write`; `blocks` an int32 array of n the device reads, no step's.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn kv_release(&self, g: &KvGeom, pool: u64, nblocks: i64, blocks: u64, n: i64, layer: i64, status: u64, cs: Stream) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::kv_release(g, pool, nblocks, blocks, n, layer, status, cs)? {
            return Ok(());
        }
        self.library_kv_release(g, pool, nblocks, blocks, n, layer, status, cs)
    }

    /// `kv_release` by the library's own kernel: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `kv_release`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_release(
        &self,
        g: &KvGeom,
        pool: u64,
        nblocks: i64,
        blocks: u64,
        n: i64,
        layer: i64,
        status: u64,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_release"))?.glyd_gpu_kv_release)(
            pool as *mut u8,
            g.page_stride,
            nblocks,
            blocks as *const i32,
            n,
            g.heads,
            g.dim,
            g.arena,
            g.escape as *mut u8,
            g.nchunks,
            g.raw as *mut u8,
            g.nslabs,
            layer,
            status as *mut u32,
            std::ptr::null_mut(),
            0,
            cs,
        );
        self.ck(call!("kv_release"), r)
    }

    /// A page's image (`kv_save`): its bytes, its escape chunks' entries and its raw slab's places.
    pub fn kv_image_bytes(&self, g: &KvGeom) -> Result<i64> {
        crate::fold::kv_image_bytes(g.heads, g.dim, g.arena)
    }

    /// The pages of the blocks `pages` [n] (int32, below `nblocks`) of layer `layer`'s pool into n images at `out` (`kv_image_bytes` apart), their 12 bits as they are with the
    /// escape chunks and the raw slab each holds; `moved` [n] (uint32, 0: none) the bytes written for each.
    ///
    /// # Safety
    /// As `kv_write`; `pages` an int32 array of n the device reads, `out` n images' room the device writes (16-byte aligned), `moved` n uint32 where not 0.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn kv_save(&self, g: &KvGeom, pool: u64, nblocks: i64, pages: u64, n: i64, layer: i64, out: u64, moved: u64, cs: Stream) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::kv_save(g, pool, nblocks, pages, n, layer, (out, moved), cs)? {
            return Ok(());
        }
        self.library_kv_save(g, pool, nblocks, pages, n, layer, out, moved, cs)
    }

    /// `kv_save` by the library's own kernel: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `kv_save`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_save(
        &self,
        g: &KvGeom,
        pool: u64,
        nblocks: i64,
        pages: u64,
        n: i64,
        layer: i64,
        out: u64,
        moved: u64,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_save"))?.glyd_gpu_kv_save)(
            pool as *const u8,
            g.page_stride,
            nblocks,
            pages as *const i32,
            n,
            g.heads,
            g.dim,
            g.arena,
            g.escape as *const u8,
            g.nchunks,
            g.raw as *const u8,
            g.nslabs,
            layer,
            out as *mut u8,
            moved as *mut u32,
            cs,
        );
        self.ck(call!("kv_save"), r)
    }

    /// The images `img` (`kv_save`'s) into the pages of the blocks `dst` [n] (int32, below `nblocks`) of layer `layer`'s pool: their bytes, and escape chunks and raw slabs lent
    /// to these blocks for what they hold. A page that finds none is void (named in `status`'s ring of `ring` places, as `kv_write` names one).
    ///
    /// # Safety
    /// As `kv_write`; `img` n images the device reads (16-byte aligned), `dst` an int32 array of n the device reads, the blocks apart and no step's.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn kv_load(
        &self,
        g: &KvGeom,
        img: u64,
        dst: u64,
        n: i64,
        pool: u64,
        nblocks: i64,
        layer: i64,
        status: u64,
        ring: i64,
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::kv_load(g, (img, dst, n), pool, nblocks, layer, (status, ring), cs)? {
            return Ok(());
        }
        self.library_kv_load(g, img, dst, n, pool, nblocks, layer, status, ring, cs)
    }

    /// `kv_load` by the library's own kernel: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `kv_load`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_load(
        &self,
        g: &KvGeom,
        img: u64,
        dst: u64,
        n: i64,
        pool: u64,
        nblocks: i64,
        layer: i64,
        status: u64,
        ring: i64,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_load"))?.glyd_gpu_kv_load)(
            img as *const u8,
            dst as *const i32,
            n,
            pool as *mut u8,
            g.page_stride,
            nblocks,
            g.heads,
            g.dim,
            g.arena,
            g.escape as *mut u8,
            g.nchunks,
            g.raw as *mut u8,
            g.nslabs,
            layer,
            status as *mut u32,
            ring,
            cs,
        );
        self.ck(call!("kv_load"), r)
    }

    /// `GpuOps::kv_decode_bf16` by the library's own kernels and plan: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::kv_decode_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_decode_bf16(
        &self,
        q: u64,
        q_stride: i64,
        (kc, vc, block_table, bt_stride, cap): (u64, u64, u64, i64, i64),
        (seq_lens, first, b, splits): (u64, u64, i64, i64),
        (h, g, d): (i64, i64, i64),
        (scale, round): (f64, bool),
        out: u64,
        out_stride: i64,
        (workspace, workspace_bytes): (u64, usize),
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_decode_bf16"))?.glyd_gpu_kv_decode_bf16)(
            q as *const u16,
            q_stride,
            kc as *const u16,
            vc as *const u16,
            block_table as *const i32,
            bt_stride,
            cap,
            seq_lens as *const i32,
            first as *const i32,
            round as i64,
            b,
            splits,
            h,
            g,
            d,
            scale,
            out as *mut u16,
            out_stride,
            workspace as *mut c_void,
            workspace_bytes,
            cs,
        );
        self.ck(call!("kv_decode_bf16"), r)
    }

    /// `GpuOps::kv_prefill` by the library's own kernel: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::kv_prefill`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_prefill(
        &self,
        g: &KvGeom,
        group: i64,
        pool: u64,
        kbase: u64,
        vbase: u64,
        block_table: u64,
        q: u64,
        q_stride: i64,
        rows: Option<(u64, i64, u64, i64)>,
        n: i64,
        start: i64,
        window: i64,
        scale: f64,
        round: bool,
        softcap: f64,
        sinks: u64,
        out: u64,
        out_stride: i64,
        cs: Stream,
    ) -> Result<()> {
        let (key, key_stride, value, value_stride) = rows.unwrap_or((0, 0, 0, 0));
        let r = (self.api(call!("kv_prefill"))?.glyd_gpu_kv_prefill)(
            q as *const u16,
            q_stride,
            key as *const u16,
            key_stride,
            value as *const u16,
            value_stride,
            n,
            start,
            window,
            pool as *const u8,
            g.page_stride,
            kbase as *const u8,
            vbase as *const u8,
            block_table as *const i32,
            g.heads,
            group,
            g.dim,
            g.arena,
            g.escape as *const u8,
            g.nchunks,
            g.raw as *const u8,
            g.nslabs,
            scale,
            round as i64,
            softcap,
            sinks as *const f32,
            out as *mut u16,
            out_stride,
            cs,
        );
        self.ck(call!("kv_prefill"), r)
    }

    /// `GpuOps::kv_prefill_bf16` by the library's own kernel: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::kv_prefill_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_prefill_bf16(
        &self,
        q: u64,
        q_stride: i64,
        (kc, vc, block_table, cap): (u64, u64, u64, i64),
        (n, start, window): (i64, i64, i64),
        (h, g, d): (i64, i64, i64),
        (scale, round, softcap): (f64, bool, f64),
        out: u64,
        out_stride: i64,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_prefill_bf16"))?.glyd_gpu_kv_prefill_bf16)(
            q as *const u16,
            q_stride,
            kc as *const u16,
            vc as *const u16,
            block_table as *const i32,
            cap,
            n,
            start,
            window,
            h,
            g,
            d,
            scale,
            round as i64,
            softcap,
            std::ptr::null(),
            out as *mut u16,
            out_stride,
            cs,
        );
        self.ck(call!("kv_prefill_bf16"), r)
    }

    /// `GpuOps::kv_write` by the library's own kernel: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::kv_write`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_write(
        &self,
        g: &KvGeom,
        pool: u64,
        kbase: u64,
        vbase: u64,
        layer: i64,
        key: u64,
        key_stride: i64,
        value: u64,
        value_stride: i64,
        slots: u64,
        n: i64,
        status: u64,
        lost: u64,
        nlost: i64,
        ring: i64,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_write"))?.glyd_gpu_kv_write)(
            key as *const u16,
            key_stride,
            value as *const u16,
            value_stride,
            slots as *const i64,
            n,
            pool as *mut u8,
            g.page_stride,
            kbase as *const u8,
            vbase as *const u8,
            g.heads,
            g.dim,
            g.arena,
            g.escape as *mut u8,
            g.nchunks,
            g.raw as *mut u8,
            g.nslabs,
            layer,
            status as *mut u32,
            lost as *mut u32,
            nlost,
            ring,
            cs,
        );
        self.ck(call!("kv_write"), r)
    }

    /// `GpuOps::kv_unpack` by the library's own kernel: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::kv_unpack`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_unpack(
        &self,
        g: &KvGeom,
        pool: u64,
        kbase: u64,
        vbase: u64,
        pages: u64,
        n: i64,
        out_k: u64,
        out_v: u64,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_unpack"))?.glyd_gpu_kv_unpack)(
            pool as *const u8,
            g.page_stride,
            pages as *const i32,
            n,
            kbase as *const u8,
            vbase as *const u8,
            g.heads,
            g.dim,
            g.arena,
            g.escape as *const u8,
            g.nchunks,
            g.raw as *const u8,
            g.nslabs,
            out_k as *mut u16,
            out_v as *mut u16,
            cs,
        );
        self.ck(call!("kv_unpack"), r)
    }

    /// `GpuOps::kv_gather` by the library's own kernel: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::kv_gather`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_kv_gather(
        &self,
        g: &KvGeom,
        pool: u64,
        kbase: u64,
        vbase: u64,
        pages: u64,
        dst: u64,
        n: i64,
        out: u64,
        cs: Stream,
    ) -> Result<()> {
        let r = (self.api(call!("kv_gather"))?.glyd_gpu_kv_gather)(
            pool as *const u8,
            g.page_stride,
            pages as *const i32,
            dst as *const i32,
            n,
            kbase as *const u8,
            vbase as *const u8,
            g.heads,
            g.dim,
            g.arena,
            g.escape as *const u8,
            g.nchunks,
            g.raw as *const u8,
            g.nslabs,
            out as *mut u16,
            cs,
        );
        self.ck(call!("kv_gather"), r)
    }

    /// `GpuOps::moe_workspace` by the library's own kernels and plan: the oracle of the engine's (`fold`), and the routes it has not folded.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn library_moe_workspace(&self, twelve: bool, experts: i64, o: i64, cols: i64, t: i64, k: i64, act: i64, weighted: bool) -> Result<usize> {
        let mut b = 0usize;
        // SAFETY: a host out-pointer.
        let r = unsafe {
            if twelve {
                (self.api(call!("moe_workspace"))?.glyd_gpu_mma12_moe_workspace)(experts, o, cols, t, k, act, weighted as i64, &mut b)
            } else {
                (self.api(call!("moe_workspace"))?.glyd_gpu_mma_moe_workspace)(experts, o, cols, t, k, act, weighted as i64, &mut b)
            }
        };
        self.ck(call!("moe_workspace"), r)?;
        Ok(b)
    }

    /// `GpuOps::moe` by the library's own kernels and plan: the oracle of the engine's (`fold`), and the routes it has not folded.
    ///
    /// # Safety
    /// As `GpuOps::moe`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_moe(
        &self,
        w: &Pack,
        experts: i64,
        x: u64,
        t: i64,
        k: i64,
        gather: bool,
        plan: u64,
        act: i64,
        weights: u64,
        ids: u64,
        y: u64,
        ws: u64,
        ws_bytes: usize,
        done: u64,
        cs: Stream,
        whole: (i64, i64),
    ) -> Result<()> {
        let o = w.rows / experts;
        let (wf, nul) = (weights as *const c_void, std::ptr::null());
        let r = match w.words {
            Words::Tiered { blocks, block_base, tiers } => (self.api(call!("moe"))?.glyd_gpu_mma_moe_as)(
                w.data as *const u8,
                blocks as *const u8,
                block_base as *const i32,
                tiers.as_ptr(),
                experts,
                o,
                w.cols,
                x as *const u16,
                t,
                k,
                gather as i64,
                plan as *const i32,
                act,
                nul,
                wf,
                1,
                ids as *const i64,
                y as *mut u16,
                ws as *mut c_void,
                ws_bytes,
                done as *mut c_int,
                cs,
                whole.0,
                whole.1,
            ),
            Words::Twelve { exc, exc_base, sym } => (self.api(call!("moe"))?.glyd_gpu_mma12_moe_as)(
                w.data as *const u8,
                exc as *const u32,
                exc_base as *const i32,
                sym.as_ptr(),
                experts,
                o,
                w.cols,
                x as *const u16,
                t,
                k,
                gather as i64,
                plan as *const i32,
                act,
                nul,
                wf,
                1,
                ids as *const i64,
                y as *mut u16,
                ws as *mut c_void,
                ws_bytes,
                done as *mut c_int,
                cs,
                whole.0,
                whole.1,
            ),
        };
        self.ck(call!("moe"), r)
    }

    /// `GpuOps::moe_placed` by the library's own kernels and plan: the oracle of the engine's (`fold`), and the routes it has not folded.
    ///
    /// # Safety
    /// As `GpuOps::moe_placed`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_moe_placed(
        &self,
        w: &Pack,
        stride: u64,
        experts: i64,
        x: u64,
        t: i64,
        k: i64,
        gather: bool,
        plan: u64,
        act: i64,
        weights: u64,
        ids: u64,
        y: u64,
        ws: u64,
        ws_bytes: usize,
        done: u64,
        cs: Stream,
        whole: (i64, i64),
    ) -> Result<()> {
        let Words::Tiered { blocks, block_base, tiers } = w.words else {
            return err("an expert cache's places of a 12-bit pack: the tiered layout alone is placed");
        };
        let r = (self.api(call!("moe_placed"))?.glyd_gpu_mma_moe_placed_as)(
            w.data as *const u8,
            blocks as *const u8,
            block_base as *const i32,
            tiers.as_ptr(),
            stride as i64,
            experts,
            w.rows / experts,
            w.cols,
            x as *const u16,
            t,
            k,
            gather as i64,
            plan as *const i32,
            act,
            std::ptr::null(),
            weights as *const c_void,
            1,
            ids as *const i64,
            y as *mut u16,
            ws as *mut c_void,
            ws_bytes,
            done as *mut c_int,
            cs,
            whole.0,
            whole.1,
        );
        self.ck(call!("moe_placed"), r)
    }

    /// `GpuOps::f8_size` by the library's own kernels: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::f8_size`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_f8_size(&self, h: bool, w: u64, ld: i64, o: i64, k: i64, heads: u64, ws: u64, ws_bytes: usize, cs: Stream) -> Result<i64> {
        self.library_f8h_told()?;
        let mut words = 0i64;
        let f = if h { self.api(call!("f8_size"))?.glyd_gpu_f8h_size } else { self.api(call!("f8_size"))?.glyd_gpu_f8_size };
        let r = f(w as *const u8, ld, o, k, heads as *mut u32, ws as *mut c_void, ws_bytes, &mut words, cs);
        self.ck(call!("f8_size"), r)?;
        Ok(words)
    }

    /// The library told the engine's choice for layout H's packs (`GpuOps::f8h_plain`, held by `fold`): before each FP8 call of the library's own, which reads
    /// its copy (glyd_gpu_f8h_plain: the library's state for the process).
    fn library_f8h_told(&self) -> Result<()> {
        // SAFETY: a value argument.
        let Some(api) = &self.api else { return Ok(()) };
        let r = unsafe { (api.glyd_gpu_f8h_plain)(crate::fold::f8h_plain_choice().map_or(-1, |p| p as c_int)) };
        self.ck(call!("f8h_plain"), r)
    }

    /// `GpuOps::f8_size_workspace` by the library's own kernels: the oracle of the engine's (`fold`).
    #[cfg(feature = "dev")]
    pub(crate) fn library_f8_size_workspace(&self, o: i64, k: i64) -> Result<usize> {
        let mut b = 0usize;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("f8_size_workspace"))?.glyd_gpu_f8_size_workspace)(o, k, &mut b) };
        self.ck(call!("f8_size_workspace"), r)?;
        Ok(b)
    }

    /// `GpuOps::f8_pack` by the library's own kernels: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::f8_pack`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_f8_pack(
        &self,
        h: bool,
        w: u64,
        ld: i64,
        o: i64,
        k: i64,
        heads: u64,
        core: u64,
        var: u64,
        var_words: i64,
        cs: Stream,
    ) -> Result<()> {
        self.library_f8h_told()?;
        let f = if h { self.api(call!("f8_pack"))?.glyd_gpu_f8h_pack } else { self.api(call!("f8_pack"))?.glyd_gpu_f8_pack };
        let r = f(w as *const u8, ld, o, k, heads as *const u32, core as *mut u8, var as *mut u32, var_words, cs);
        self.ck(call!("f8_pack"), r)
    }

    /// `GpuOps::f8_unpack` by the library's own kernels: the oracle of the engine's (`fold`).
    ///
    /// # Safety
    /// As `GpuOps::f8_unpack`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_f8_unpack(&self, h: bool, core: u64, heads: u64, var: u64, o: i64, k: i64, out: u64, ld: i64, cs: Stream) -> Result<()> {
        self.library_f8h_told()?;
        let f = if h { self.api(call!("f8_unpack"))?.glyd_gpu_f8h_unpack } else { self.api(call!("f8_unpack"))?.glyd_gpu_f8_unpack };
        let r = f(core as *const u8, heads as *const u32, var as *const u32, o, k, out as *mut u8, ld, cs);
        self.ck(call!("f8_unpack"), r)
    }

    /// `GpuOps::f8_linear_workspace` by the library (glyd_gpu_f8_linear_workspace): the oracle of the engine's (`fold::f8_linear_workspace`).
    pub(crate) fn library_f8_linear_workspace(&self, n: i64, k: i64, m: i64) -> Result<usize> {
        self.library_f8h_told()?;
        let mut b = 0usize;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("f8_linear_workspace"))?.glyd_gpu_f8_linear_workspace)(n, k, m, &mut b) };
        self.ck(call!("f8_linear_workspace"), r)?;
        Ok(b)
    }

    /// `GpuOps::f8_linear` by the library's own kernels (glyd_gpu_f8_linear, glyd_gpu_f8h_linear): the oracle of the engine's (`fold::f8_linear`).
    ///
    /// # Safety
    /// As `GpuOps::f8_linear`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_f8_linear(
        &self,
        h: bool,
        core: u64,
        heads: u64,
        var: u64,
        n: i64,
        k: i64,
        kind: i64,
        scale: u64,
        lds: i64,
        x: u64,
        m: i64,
        y: u64,
        ws: u64,
        ws_bytes: usize,
        done: u64,
        cs: Stream,
    ) -> Result<()> {
        self.library_f8h_told()?;
        let f = if h { self.api(call!("f8_linear"))?.glyd_gpu_f8h_linear } else { self.api(call!("f8_linear"))?.glyd_gpu_f8_linear };
        let r = f(
            core as *const u8,
            heads as *const u32,
            var as *const u32,
            n,
            k,
            kind,
            scale as *const c_void,
            lds,
            x as *const u16,
            k,
            m,
            y as *mut u16,
            n,
            ws as *mut c_void,
            ws_bytes,
            done as *mut c_int,
            cs,
        );
        self.ck(call!("f8_linear"), r)
    }

    /// `GpuOps::f8_moe_workspace` by the library (glyd_gpu_f8_moe_workspace): the oracle of the engine's (`fold::f8_moe_workspace`).
    pub(crate) fn library_f8_moe_workspace(&self, n: i64, k: i64, m: i64, slots: i64) -> Result<usize> {
        self.library_f8h_told()?;
        let mut b = 0usize;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("f8_moe_workspace"))?.glyd_gpu_f8_moe_workspace)(n, k, m, slots, &mut b) };
        self.ck(call!("f8_moe_workspace"), r)?;
        Ok(b)
    }

    /// `GpuOps::f8_moe` by the library's own kernels (glyd_gpu_f8_moe, glyd_gpu_f8h_moe): the oracle of the engine's (`fold::f8_moe`).
    ///
    /// # Safety
    /// As `GpuOps::f8_moe`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn library_f8_moe(
        &self,
        h: bool,
        core: u64,
        heads: u64,
        var: u64,
        experts: i64,
        n: i64,
        k: i64,
        scale: u64,
        x: u64,
        plan: u64,
        k_: i64,
        gather: bool,
        m: i64,
        slots: i64,
        y: u64,
        ws: u64,
        ws_bytes: usize,
        done: u64,
        cs: Stream,
    ) -> Result<()> {
        self.library_f8h_told()?;
        let f = if h { self.api(call!("f8_moe"))?.glyd_gpu_f8h_moe } else { self.api(call!("f8_moe"))?.glyd_gpu_f8_moe };
        let r = f(
            core as *const u8,
            heads as *const u32,
            var as *const u32,
            experts,
            n,
            k,
            scale as *const f32,
            (k + 127) / 128,
            x as *const u16,
            k,
            plan as *const i32,
            k_,
            gather as i64,
            m,
            slots,
            y as *mut u16,
            n,
            ws as *mut c_void,
            ws_bytes,
            done as *mut c_int,
            cs,
        );
        self.ck(call!("f8_moe"), r)
    }

    /// `GpuOps::moe_way` by the library's own kernels (glyd_gpu_moe_way): the oracle of the engine's (`fold::moe_way`).
    ///
    /// # Safety
    /// As `GpuOps::moe_way`.
    pub(crate) unsafe fn library_moe_way(&self, ids: u64, pairs: i64, experts: i64, plan: u64, cs: Stream) -> Result<()> {
        let r = (self.api(call!("moe_way"))?.glyd_gpu_moe_way)(ids as *const i64, pairs, experts, plan as *mut i32, cs);
        self.ck(call!("moe_way"), r)
    }

    /// `GpuOps::unpack` by the library's own kernels (glyd_gpu_mma_unpack, glyd_gpu_mma12_unpack): the oracle of the engine's (`fold::unpack`).
    ///
    /// # Safety
    /// As `GpuOps::unpack`.
    pub(crate) unsafe fn library_unpack(&self, w: &Pack, row0: i64, rows: i64, out: u64, cs: Stream) -> Result<()> {
        let r = match w.words {
            Words::Tiered { blocks, block_base, tiers } => (self.api(call!("unpack"))?.glyd_gpu_mma_unpack)(
                w.data as *const u8,
                blocks as *const u8,
                block_base as *const i32,
                tiers.as_ptr(),
                w.cols,
                row0,
                rows,
                out as *mut u16,
                0,
                cs,
            ),
            Words::Twelve { exc, exc_base, sym } => (self.api(call!("unpack"))?.glyd_gpu_mma12_unpack)(
                w.data as *const u8,
                exc as *const u32,
                exc_base as *const i32,
                sym.as_ptr(),
                w.cols,
                row0,
                rows,
                out as *mut u16,
                0,
                cs,
            ),
        };
        self.ck(call!("unpack"), r)
    }
}

impl GpuOps for Lib {
    fn gpu(&self) -> Result<i32> {
        crate::fold::current_gpu()
    }

    fn route(&self, gpu: i64, twelve: bool, o: i64, k: i64, m: i64) -> Result<i32> {
        crate::fold::route(gpu, twelve, o, k, m)
    }

    fn linear_workspace(&self, twelve: bool, o: i64, k: i64, m: i64) -> Result<usize> {
        // (the engine's plans where its kernels take the product: R17's `fold`)
        if crate::fold::on() {
            if let Some(b) = crate::fold::linear_workspace(twelve, o, k, m)? {
                return Ok(b);
            }
        }
        self.library_linear_workspace(twelve, o, k, m, -1)
    }

    unsafe fn linear(&self, w: &Pack, x: u64, m: i64, y: u64, ws: u64, ws_bytes: usize, done: u64, cs: Stream) -> Result<()> {
        // (the engine's own kernels, from the library's source, where the route is GEMM: R17's `fold`)
        if crate::fold::on() && crate::fold::linear(w, x, m, y, ws, ws_bytes, done, cs)? {
            return Ok(());
        }
        self.library_linear(w, x, m, y, ws, ws_bytes, done, -1, cs)
    }

    unsafe fn f8_size(&self, h: bool, w: u64, ld: i64, o: i64, k: i64, heads: u64, ws: u64, ws_bytes: usize, cs: Stream) -> Result<i64> {
        // (the engine's own kernels, from the library's source: R17's `fold`)
        if crate::fold::on() {
            if let Some(words) = crate::fold::f8_size(h, w, ld, o, k, heads, (ws, ws_bytes), cs)? {
                return Ok(words);
            }
        }
        self.library_f8_size(h, w, ld, o, k, heads, ws, ws_bytes, cs)
    }

    fn f8h_plain(&self, plain: Option<bool>) -> Result<()> {
        // (the engine's own state: its packs and products read it; the library is told it where an FP8 call of its own is made, `library_f8h_told`)
        crate::fold::f8h_plain_set(plain);
        Ok(())
    }

    fn f8_size_workspace(&self, o: i64, k: i64) -> Result<usize> {
        crate::fold::f8_size_workspace(o, k)
    }

    unsafe fn f8_pack(&self, h: bool, w: u64, ld: i64, o: i64, k: i64, heads: u64, core: u64, var: u64, var_words: i64, cs: Stream) -> Result<()> {
        // (the engine's own kernels, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::f8_pack(h, w, ld, o, k, heads, (core, var, var_words), cs)? {
            return Ok(());
        }
        self.library_f8_pack(h, w, ld, o, k, heads, core, var, var_words, cs)
    }

    unsafe fn f8_unpack(&self, h: bool, core: u64, heads: u64, var: u64, o: i64, k: i64, out: u64, ld: i64, cs: Stream) -> Result<()> {
        // (the engine's own kernels, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::f8_unpack(h, (core, heads, var), o, k, (out, ld), cs)? {
            return Ok(());
        }
        self.library_f8_unpack(h, core, heads, var, o, k, out, ld, cs)
    }

    fn f8_linear_workspace(&self, n: i64, k: i64, m: i64) -> Result<usize> {
        if crate::fold::on() {
            if let Some(b) = crate::fold::f8_linear_workspace(n, k, m)? {
                return Ok(b);
            }
        }
        self.library_f8_linear_workspace(n, k, m)
    }

    unsafe fn f8_linear(
        &self,
        h: bool,
        core: u64,
        heads: u64,
        var: u64,
        n: i64,
        k: i64,
        kind: i64,
        scale: u64,
        lds: i64,
        x: u64,
        m: i64,
        y: u64,
        ws: u64,
        ws_bytes: usize,
        done: u64,
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernels, from the library's source, at the library's default plans: R17's `fold`)
        if crate::fold::on() && crate::fold::f8_linear(h, (core, heads, var), (n, k, kind, scale, lds), (x, m, y), (ws, ws_bytes, done), cs)? {
            return Ok(());
        }
        self.library_f8_linear(h, core, heads, var, n, k, kind, scale, lds, x, m, y, ws, ws_bytes, done, cs)
    }

    fn f8_moe_workspace(&self, n: i64, k: i64, m: i64, slots: i64) -> Result<usize> {
        if crate::fold::on() {
            if let Some(b) = crate::fold::f8_moe_workspace(n, k, m, slots)? {
                return Ok(b);
            }
        }
        self.library_f8_moe_workspace(n, k, m, slots)
    }

    unsafe fn f8_moe(
        &self,
        h: bool,
        core: u64,
        heads: u64,
        var: u64,
        experts: i64,
        n: i64,
        k: i64,
        scale: u64,
        x: u64,
        plan: u64,
        k_: i64,
        gather: bool,
        m: i64,
        slots: i64,
        y: u64,
        ws: u64,
        ws_bytes: usize,
        done: u64,
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernels, from the library's source, at the library's default plans: R17's `fold`)
        let f8 = (core, heads, var, experts, n, k, scale);
        if crate::fold::on() && crate::fold::f8_moe(h, f8, (x, plan, k_, gather), (m, slots, y), (ws, ws_bytes, done), cs)? {
            return Ok(());
        }
        self.library_f8_moe(h, core, heads, var, experts, n, k, scale, x, plan, k_, gather, m, slots, y, ws, ws_bytes, done, cs)
    }

    unsafe fn unpack(&self, w: &Pack, row0: i64, rows: i64, out: u64, cs: Stream) -> Result<()> {
        // (the engine's own kernels, from the library's source: R17's `fold`; the library's for the layout of v0.27 and before, which no product reads)
        match crate::fold::unpacker(w)? {
            crate::fold::Unpacker::V1 => self.library_unpack(w, row0, rows, out, cs),
            u if crate::fold::on() => crate::fold::unpack(u, w, row0, rows, out, cs),
            _ => self.library_unpack(w, row0, rows, out, cs),
        }
    }

    unsafe fn moe_way(&self, ids: u64, pairs: i64, experts: i64, plan: u64, cs: Stream) -> Result<()> {
        // (the engine's own kernels, from the library's source: R17's `fold`)
        if crate::fold::on() {
            return crate::fold::moe_way(ids, pairs, experts, plan, cs);
        }
        self.library_moe_way(ids, pairs, experts, plan, cs)
    }

    fn moe_workspace(&self, twelve: bool, experts: i64, o: i64, cols: i64, t: i64, k: i64, act: i64, weighted: bool) -> Result<usize> {
        // (the engine's plan where its kernels may take the product: R17's `fold`)
        if crate::fold::on() {
            if let Some(b) = crate::fold::moe_workspace(twelve, experts, o, cols, t, k, act, weighted)? {
                return Ok(b);
            }
        }
        self.library_moe_workspace(twelve, experts, o, cols, t, k, act, weighted)
    }

    unsafe fn moe(
        &self,
        w: &Pack,
        experts: i64,
        x: u64,
        t: i64,
        k: i64,
        gather: bool,
        plan: u64,
        act: i64,
        weights: u64,
        ids: u64,
        y: u64,
        ws: u64,
        ws_bytes: usize,
        done: u64,
        cs: Stream,
        whole: (i64, i64),
    ) -> Result<()> {
        // (the engine's own kernels, from the library's source, at a step's sizes: R17's `fold`)
        if crate::fold::on() && crate::fold::moe(w, None, experts, (x, t, k, gather), (plan, act, weights, ids), y, (ws, ws_bytes, done), cs, whole)? {
            return Ok(());
        }
        self.library_moe(w, experts, x, t, k, gather, plan, act, weights, ids, y, ws, ws_bytes, done, cs, whole)
    }

    unsafe fn moe_placed(
        &self,
        w: &Pack,
        stride: u64,
        experts: i64,
        x: u64,
        t: i64,
        k: i64,
        gather: bool,
        plan: u64,
        act: i64,
        weights: u64,
        ids: u64,
        y: u64,
        ws: u64,
        ws_bytes: usize,
        done: u64,
        cs: Stream,
        whole: (i64, i64),
    ) -> Result<()> {
        // (the engine's own kernels, from the library's source, at a step's sizes: R17's `fold`)
        let placed = Some(stride as i64);
        if crate::fold::on() && crate::fold::moe(w, placed, experts, (x, t, k, gather), (plan, act, weights, ids), y, (ws, ws_bytes, done), cs, whole)? {
            return Ok(());
        }
        self.library_moe_placed(w, stride, experts, x, t, k, gather, plan, act, weights, ids, y, ws, ws_bytes, done, cs, whole)
    }

    fn kv_page_bytes(&self, h: i64, d: i64, a: i64) -> Result<i64> {
        crate::fold::kv_page_bytes(h, d, a)
    }

    fn kv_escape_bytes(&self, nchunks: i64) -> Result<i64> {
        crate::fold::kv_escape_bytes(nchunks)
    }

    fn kv_raw_bytes(&self, nslabs: i64, h: i64) -> Result<i64> {
        crate::fold::kv_raw_bytes(nslabs, h)
    }

    unsafe fn kv_write(
        &self,
        g: &KvGeom,
        pool: u64,
        kbase: u64,
        vbase: u64,
        layer: i64,
        key: u64,
        key_stride: i64,
        value: u64,
        value_stride: i64,
        slots: u64,
        n: i64,
        status: u64,
        lost: u64,
        nlost: i64,
        ring: i64,
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        let rows = (key, key_stride, value, value_stride, slots, n);
        if crate::fold::on() && crate::fold::kv_write(g, (pool, kbase, vbase, layer), rows, (status, lost, nlost, ring), cs)? {
            return Ok(());
        }
        self.library_kv_write(g, pool, kbase, vbase, layer, key, key_stride, value, value_stride, slots, n, status, lost, nlost, ring, cs)
    }

    unsafe fn kv_unpack(&self, g: &KvGeom, pool: u64, kbase: u64, vbase: u64, pages: u64, n: i64, out_k: u64, out_v: u64, cs: Stream) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::kv_unpack(g, (pool, kbase, vbase), pages, n, (out_k, out_v), cs)? {
            return Ok(());
        }
        self.library_kv_unpack(g, pool, kbase, vbase, pages, n, out_k, out_v, cs)
    }

    unsafe fn kv_gather(&self, g: &KvGeom, pool: u64, kbase: u64, vbase: u64, pages: u64, dst: u64, n: i64, out: u64, cs: Stream) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::kv_gather(g, (pool, kbase, vbase), (pages, dst, n), out, cs)? {
            return Ok(());
        }
        self.library_kv_gather(g, pool, kbase, vbase, pages, dst, n, out, cs)
    }

    fn kv_decode_splits(&self, b: i64, h: i64, max_pages: i64) -> Result<i64> {
        // (the engine's plan, by its own kernel's occupancy: R17's `fold`)
        if crate::fold::on() {
            if let Some(s) = crate::fold::kv_decode_splits(b, h, max_pages)? {
                return Ok(s);
            }
        }
        self.library_kv_decode_splits(b, h, max_pages)
    }

    fn kv_floor_set(&self, floor: i32) -> Result<()> {
        // (both: the engine's decode plans by it, and the library's where one is loaded, which the engine's is held to)
        crate::fold::kv_floor_set(floor)?;
        if self.api.is_none() {
            return Ok(());
        }
        self.library_kv_floor_set(floor)
    }

    fn kv_decode_workspace(&self, b: i64, h: i64, g: i64, d: i64, splits: i64) -> Result<usize> {
        crate::fold::kv_decode_workspace(b, h, g, d, splits)
    }

    unsafe fn kv_decode(
        &self,
        g: &KvGeom,
        group: i64,
        pool: u64,
        kbase: u64,
        vbase: u64,
        q: u64,
        q_stride: i64,
        block_table: u64,
        bt_stride: i64,
        seq_lens: u64,
        b: i64,
        splits: i64,
        scale: f64,
        out: u64,
        out_stride: i64,
        ws: u64,
        ws_bytes: usize,
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        let tables = (block_table, bt_stride, seq_lens, 0, false);
        if crate::fold::on()
            && crate::fold::kv_decode(g, group, (pool, kbase, vbase), (q, q_stride), tables, b, splits, scale, (out, out_stride), (ws, ws_bytes), cs)?
        {
            return Ok(());
        }
        self.library_kv_decode(g, group, pool, kbase, vbase, q, q_stride, block_table, bt_stride, seq_lens, b, splits, scale, out, out_stride, ws, ws_bytes, cs)
    }

    unsafe fn kv_decode_from(
        &self,
        g: &KvGeom,
        group: i64,
        pool: u64,
        kbase: u64,
        vbase: u64,
        q: u64,
        q_stride: i64,
        block_table: u64,
        bt_stride: i64,
        seq_lens: u64,
        first: u64,
        round: bool,
        b: i64,
        splits: i64,
        scale: f64,
        out: u64,
        out_stride: i64,
        ws: u64,
        ws_bytes: usize,
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        let tables = (block_table, bt_stride, seq_lens, first, round);
        if crate::fold::on()
            && crate::fold::kv_decode(g, group, (pool, kbase, vbase), (q, q_stride), tables, b, splits, scale, (out, out_stride), (ws, ws_bytes), cs)?
        {
            return Ok(());
        }
        self.library_kv_decode_from(
            g,
            group,
            pool,
            kbase,
            vbase,
            q,
            q_stride,
            block_table,
            bt_stride,
            seq_lens,
            first,
            round,
            b,
            splits,
            scale,
            out,
            out_stride,
            ws,
            ws_bytes,
            cs,
        )
    }

    unsafe fn kv_prefill(
        &self,
        g: &KvGeom,
        group: i64,
        pool: u64,
        kbase: u64,
        vbase: u64,
        block_table: u64,
        q: u64,
        q_stride: i64,
        rows: Option<(u64, i64, u64, i64)>,
        n: i64,
        start: i64,
        window: i64,
        scale: f64,
        round: bool,
        softcap: f64,
        sinks: u64,
        out: u64,
        out_stride: i64,
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        let pages = (pool, kbase, vbase, block_table);
        if crate::fold::on()
            && crate::fold::kv_prefill(g, group, pages, (q, q_stride), rows, (n, start, window), (scale, round, softcap, sinks), (out, out_stride), cs)?
        {
            return Ok(());
        }
        self.library_kv_prefill(
            g,
            group,
            pool,
            kbase,
            vbase,
            block_table,
            q,
            q_stride,
            rows,
            n,
            start,
            window,
            scale,
            round,
            softcap,
            sinks,
            out,
            out_stride,
            cs,
        )
    }

    unsafe fn kv_decode_bf16(
        &self,
        q: u64,
        q_stride: i64,
        cache: (u64, u64, u64, i64, i64),
        seqs: (u64, u64, i64, i64),
        heads: (i64, i64, i64),
        scores: (f64, bool),
        out: u64,
        out_stride: i64,
        workspace: (u64, usize),
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::kv_decode_bf16((q, q_stride), cache, seqs, heads, scores, (out, out_stride), workspace, cs)? {
            return Ok(());
        }
        self.library_kv_decode_bf16(q, q_stride, cache, seqs, heads, scores, out, out_stride, workspace, cs)
    }

    unsafe fn kv_prefill_bf16(
        &self,
        q: u64,
        q_stride: i64,
        cache: (u64, u64, u64, i64),
        rows: (i64, i64, i64),
        heads: (i64, i64, i64),
        scores: (f64, bool, f64),
        out: u64,
        out_stride: i64,
        cs: Stream,
    ) -> Result<()> {
        // (the engine's own kernel, from the library's source: R17's `fold`)
        if crate::fold::on() && crate::fold::kv_prefill_bf16((q, q_stride), cache, rows, heads, scores, (out, out_stride), cs)? {
            return Ok(());
        }
        self.library_kv_prefill_bf16(q, q_stride, cache, rows, heads, scores, out, out_stride, cs)
    }
}

/// The library's own answers for the operations the engine has folded (`fold`, R17), for `foldcheck` to hold the engine's to; they go with the
/// library's table (R17 step 4).
#[cfg(feature = "dev")]
impl Lib {
    pub fn oracle_gpu(&self) -> Result<i32> {
        let mut g = 0;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("gpu"))?.glyd_gpu_gpu)(&mut g) };
        self.ck(call!("gpu"), r)?;
        Ok(g)
    }

    pub fn oracle_route(&self, gpu: i64, twelve: bool, o: i64, k: i64, m: i64) -> Result<i32> {
        let (mut r, mut last) = (0, 0i64);
        // SAFETY: host out-pointers.
        let s = unsafe {
            if twelve {
                (self.api(call!("way"))?.glyd_gpu_mma12_way)(gpu, o, k, m, &mut r, &mut last)
            } else {
                (self.api(call!("way"))?.glyd_gpu_mma_way)(gpu, o, k, m, &mut r, &mut last)
            }
        };
        self.ck(call!("way"), s)?;
        Ok(r)
    }

    pub fn oracle_kv_page_bytes(&self, h: i64, d: i64, a: i64) -> Result<i64> {
        let mut b = 0;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("kv_leaf_bytes"))?.glyd_gpu_kv_leaf_bytes)(h, d, a, &mut b) };
        self.ck(call!("kv_leaf_bytes"), r)?;
        Ok(b)
    }

    pub fn oracle_kv_image_bytes(&self, h: i64, d: i64, a: i64) -> Result<i64> {
        let mut b = 0;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("kv_image_bytes"))?.glyd_gpu_kv_image_bytes)(h, d, a, &mut b) };
        self.ck(call!("kv_image_bytes"), r)?;
        Ok(b)
    }

    pub fn oracle_kv_escape_bytes(&self, nchunks: i64) -> Result<i64> {
        let mut b = 0;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("kv_extra_bytes"))?.glyd_gpu_kv_extra_bytes)(nchunks, &mut b) };
        self.ck(call!("kv_extra_bytes"), r)?;
        Ok(b)
    }

    pub fn oracle_kv_raw_bytes(&self, nslabs: i64, h: i64) -> Result<i64> {
        let mut b = 0;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("kv_second_bytes"))?.glyd_gpu_kv_second_bytes)(nslabs, h, &mut b) };
        self.ck(call!("kv_second_bytes"), r)?;
        Ok(b)
    }

    pub fn oracle_kv_decode_workspace(&self, b: i64, h: i64, g: i64, d: i64, splits: i64) -> Result<usize> {
        let mut n = 0usize;
        // SAFETY: a host out-pointer.
        let r = unsafe { (self.api(call!("kv_decode_workspace"))?.glyd_gpu_kv_decode_workspace)(b, h, g, d, splits, &mut n) };
        self.ck(call!("kv_decode_workspace"), r)?;
        Ok(n)
    }
}

/// A C string for a driver call.
pub fn cstr(s: &str) -> CString {
    CString::new(s).expect("no NUL")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A C parameter's or result's type as `Api` declares it, without spaces: `const uint8_t* data` *constu8,
    /// `const uint32_t tiers[3]` *constu32, `int* done` *mutc_int, `cudaStream_t cs` Stream.
    fn rust_type(c: &str) -> String {
        let c = c.split_whitespace().collect::<Vec<_>>().join(" ").replace(" *", "*");
        let (mut ty, name) = match c.rsplit_once(' ') {
            Some((t, n)) if !n.ends_with('*') => (t.to_string(), n.to_string()),
            _ => (c.clone(), String::new()),
        };
        if name.ends_with(']') {
            ty.push('*'); // an array of host words: a pointer to them
        }
        let konst = ty.starts_with("const ");
        let ty = ty.trim_start_matches("const ");
        let (base, ptr) = match ty.strip_suffix('*') {
            Some(b) => (b, true),
            None => (ty, false),
        };
        let (base, ptr2) = match base.strip_suffix('*') {
            Some(b) => (b, true), // a pointer to a pointer
            None => (base, false),
        };
        let base = match base {
            "int64_t" => "i64",
            "uint64_t" => "u64",
            "size_t" => "usize",
            "double" => "f64",
            "int" => "c_int",
            "void" => "c_void",
            "char" => "c_char",
            "uint8_t" => "u8",
            "uint16_t" => "u16",
            "int32_t" => "i32",
            "uint32_t" => "u32",
            "float" => "f32",
            "cudaStream_t" => "Stream",
            "glyd_gpu_ring" | "glyd_gpu_blas" => "c_void", // (opaque here)
            other => panic!("a C type this test does not know: {other}"),
        };
        let base = if ptr2 { format!("*mut {base}") } else { base.to_string() };
        let ty = match (ptr, konst) {
            (true, true) => format!("*const {base}"),
            (true, false) => format!("*mut {base}"),
            _ => base,
        };
        ty.replace(' ', "")
    }

    /// Every function `Api` declares is in gpu/glyd_gpu.h with the same arguments and result, and the header's
    /// GLYD_GPU_API_VERSION is `API_VERSION` (the header is the library's C API: a signature changed there fails here).
    #[test]
    fn declarations_are_the_header() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../gpu/glyd_gpu.h");
        let h = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut text = String::new();
        let mut rest = h.as_str();
        while let Some(i) = rest.find("/*") {
            text.push_str(&rest[..i]);
            rest = &rest[i + rest[i..].find("*/").expect("a comment of the header is not closed") + 2..];
        }
        text.push_str(rest);
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut header = Vec::new();
        for part in text.split(';') {
            let Some(at) = part.find("glyd_gpu_") else { continue };
            let Some(open) = part[at..].find('(').map(|i| at + i) else { continue };
            let ret = part[..at].trim();
            if !(ret == "int" || ret.ends_with(" int") || ret.ends_with("const char*")) {
                continue;
            }
            let ret = if ret.ends_with("const char*") { "*constc_char".to_string() } else { "c_int".to_string() };
            let args = part[open + 1..part.rfind(')').unwrap()].trim();
            let args: Vec<String> = if args == "void" { vec![] } else { args.split(',').map(rust_type).collect() };
            header.push((part[at..open].to_string(), args, ret));
        }
        assert!(Api::DECLARED.len() > 40, "Api::DECLARED lists {} functions", Api::DECLARED.len());
        for (name, args, ret) in Api::DECLARED {
            let ours = (name.to_string(), args.iter().map(|a| a.replace(' ', "")).collect::<Vec<_>>(), ret.replace(' ', ""));
            match header.iter().find(|d| d.0 == *name) {
                None => panic!("{name} is declared in ffi.rs, not in gpu/glyd_gpu.h"),
                Some(d) => assert_eq!(*d, ours, "{name}: the header's declaration (left) is not ffi.rs's (right)"),
            }
        }
        let version = h
            .split("#define GLYD_GPU_API_VERSION ")
            .nth(1)
            .and_then(|v| v.split_whitespace().next())
            .and_then(|v| v.parse::<c_int>().ok())
            .expect("glyd_gpu.h has no GLYD_GPU_API_VERSION");
        assert_eq!(version, API_VERSION, "GLYD_GPU_API_VERSION is not API_VERSION");
    }

    /// A status of the driver or the library is a kind: 2 the GPU's memory, the statuses after which a context is lost sticky, the others a call that failed and no more. `cu` gives the call,
    /// the text and the status in the words and the kind beside them.
    #[test]
    fn a_status_is_a_kind() {
        assert_eq!(Kind::of_status(2), Kind::OutOfMemory);
        for s in [4, 100, 214, 700, 702, 708, 709, 710, 715, 716, 717, 718, 719, 999] {
            assert_eq!(Kind::of_status(s), Kind::Device { status: s, sticky: true }, "{s}");
        }
        for s in [1, 3, 101, 200, 209, 218, 222, 400, 600, 10000] {
            assert_eq!(Kind::of_status(s), Kind::Device { status: s, sticky: false }, "{s}");
        }
        assert!(cu("cuMemAlloc", 0).is_ok());
        let e = cu("cuMemAlloc", 2).unwrap_err();
        assert!(e.kind == Kind::OutOfMemory && e.out_of_memory() && !e.sticky() && e.status() == Some(2), "{e:?}");
        assert!(e.msg.starts_with("cuMemAlloc: ") && e.msg.ends_with(" (2)"), "{e}");
        let e = cu("cuLaunchKernel", 700).unwrap_err();
        assert!(e.sticky() && e.status() == Some(700) && !e.out_of_memory(), "{e:?}");
        let e = cu("cuModuleLoadData", 209).unwrap_err();
        assert!(!e.sticky() && e.status() == Some(209), "{e:?}");
    }

    /// An error made of another's words keeps its kind, through as many wraps as there are and through `context`; one of other words is of no kind; and an error that comes as words alone
    /// (another thread's, another process's) still tells its status by the "(N)" its words end in.
    #[test]
    fn an_error_made_of_anothers_words_keeps_its_kind() {
        let e = cu("cuLaunchKernel", 719).unwrap_err();
        let once = Error(format!("layer 3: {e}"));
        let twice = Error(format!("the step of 4 rows failed ({once})"));
        assert!(once.sticky() && twice.sticky() && twice.status() == Some(719), "{twice:?}");
        assert!(twice.msg.contains("layer 3: cuLaunchKernel"));
        let other = Error("the prompt is longer than the context".to_string());
        assert!(other.kind == Kind::Other && !other.sticky() && other.status().is_none());
        // (a later error of no kind does not take the earlier one's: its words are its own)
        assert_eq!(err::<()>("no file of that name").unwrap_err().kind, Kind::Other);
        let oom = cu("cuMemAlloc", 2).unwrap_err().context("the KV cache");
        assert!(oom.kind == Kind::OutOfMemory && oom.msg.starts_with("the KV cache: cuMemAlloc"), "{oom:?}");
        // (the wrap of the last one made, not of an older one that the words do not hold)
        assert_eq!(Error(format!("loading: {oom}")).kind, Kind::OutOfMemory);
        // words alone, on a thread that made no error of a kind
        let words = twice.msg.clone();
        let far = std::thread::spawn(move || Error(format!("the server said: {words}"))).join().unwrap();
        assert!(far.kind == Kind::Other && !far.sticky(), "a kind does not cross threads as words");
        let words = "cuMemAlloc: out of memory (2)".to_string();
        let far = std::thread::spawn(move || Error(words)).join().unwrap();
        assert!(far.kind == Kind::Other && far.status() == Some(2) && far.out_of_memory());
    }

    /// With no library (a CUDA build's default) the engine says so, and a call its own kernels did not take is refused as the library refuses one
    /// (cudaErrorInvalidValue, the call named as the library's error names it), before anything is launched; telling a library of layout H's
    /// choice is nothing to do.
    #[test]
    fn no_library_refuses_as_the_library_does() {
        #[cfg(not(glyd_hip))]
        if std::env::var_os("GLYD_GPU_LIB").is_none() {
            assert!(!Lib::find().unwrap().loaded(), "a CUDA build loads no library unless GLYD_GPU_LIB names one");
        }
        let own = Lib::own();
        assert!(!own.loaded() && own.cuda_version().is_none() && own.path.contains("its own kernels"));
        // SAFETY: refused before any pointer is read.
        let e = unsafe { own.library_moe_way(0, 8, 8, 0, Stream(std::ptr::null_mut())) }.unwrap_err();
        assert!(e.msg.starts_with("moe_way: invalid argument (1); ") && e.msg.contains("no GPU library is loaded"), "{e:?}");
        assert!(e.kind == Kind::Device { status: 1, sticky: false } && e.status() == Some(1) && !e.sticky(), "{e:?}");
        let e = own.library_linear_workspace(true, 64, 64, 16, -1).unwrap_err();
        assert!(e.msg.starts_with("linear_workspace: invalid argument (1)"), "{e:?}");
        assert!(own.library_f8h_told().is_ok());
    }
}
