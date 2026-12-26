//! A driver that a test plays in a process of its own (`ffi::PLAYED`): one whole Hopper GPU, every module of which has every kernel asked for, and a launch that does no work. It keeps the one rule the test is about as a
//! GPU's driver keeps it: a launch may ask for 48 KiB of shared memory a block, or for as much as that kernel of that module was allowed, and one that asks for more is refused. A function of the driver's that is not
//! here ends the process by its name (`Driver::refusing`).

use crate::backend::Made;
use crate::device::Attr;
use crate::ffi::{CuFunction, CuModule, Driver, Stream};
use crate::plan::Vendor;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::{Mutex, MutexGuard};

/// A package of kernels, whatever kernels this program was built with: the driver played reads nothing of its image.
pub static KERNELS: Made =
    Made { name: "played", vendor: Vendor::Nvidia, toolkit: "", codes: &[], archs: &[90], ptx: 0, driver: 0, sha256: "", size: 1, image: &[0] };

/// The most shared memory a block of a Hopper GPU has, and what a launch may ask for with no allowance.
const MOST: u32 = 227 << 10;
const UNASKED: u32 = 48 << 10;
/// The status of a call with an argument it does not take (CUDA_ERROR_INVALID_VALUE).
const INVALID: c_int = 1;

/// A kernel as it was looked up in a module (by its number, in the order they were loaded), and the shared memory it was allowed.
struct Held {
    module: usize,
    name: String,
    allowed: u32,
}

/// A launch that was not refused: the module its kernel is of, the kernel's name and the shared memory asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Launched {
    pub module: usize,
    pub name: String,
    pub smem: u32,
}

struct Gpu {
    modules: usize,
    // (a kernel's handle is its place here, from 1)
    kernels: Vec<Held>,
    launched: Vec<Launched>,
}

static GPU: Mutex<Gpu> = Mutex::new(Gpu { modules: 0, kernels: Vec::new(), launched: Vec::new() });

fn gpu() -> MutexGuard<'static, Gpu> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// This process's driver is the one played from now on. Before anything asks for a driver.
pub fn play() {
    assert!(crate::ffi::PLAYED.set(table).is_ok(), "a driver is played already");
}

/// The launches since the last look.
pub fn launched() -> Vec<Launched> {
    std::mem::take(&mut gpu().launched)
}

fn table() -> Driver {
    Driver {
        cuDeviceGet: device,
        cuDeviceGetName: name,
        cuDeviceGetAttribute: attribute,
        cuDeviceTotalMem_v2: memory,
        cuDevicePrimaryCtxRetain: primary,
        cuCtxSetCurrent: set_current,
        cuCtxGetCurrent: current,
        cuCtxGetDevice: current_device,
        cuStreamCreate: stream,
        cuModuleLoadData: module,
        cuModuleGetFunction: function,
        cuFuncSetAttribute: allow,
        cuFuncGetAttribute: made_for,
        cuOccupancyMaxActiveBlocksPerMultiprocessor: blocks,
        cuLaunchKernel: launch,
        cuGetErrorString: words,
        ..Driver::refusing()
    }
}

// Each is called as the engine calls the driver's own of that name (src/device.rs, src/ffi.rs): the out-pointers are of live values of the host's, the handles are those given here.

unsafe extern "C" fn device(out: *mut c_int, ordinal: c_int) -> c_int {
    *out = ordinal;
    0
}

unsafe extern "C" fn name(out: *mut c_char, _room: c_int, _dev: c_int) -> c_int {
    let name = c"NVIDIA H100 PCIe";
    std::ptr::copy_nonoverlapping(name.as_ptr(), out, name.to_bytes_with_nul().len());
    0
}

unsafe extern "C" fn attribute(out: *mut c_int, what: c_int, _dev: c_int) -> c_int {
    let has = [(Attr::CcMajor, 9), (Attr::Sms, 114), (Attr::WarpSize, 32), (Attr::SmemOptin, MOST as c_int)];
    *out = has.iter().find(|(a, _)| *a as c_int == what).map_or(0, |(_, value)| *value);
    0
}

unsafe extern "C" fn memory(out: *mut usize, _dev: c_int) -> c_int {
    *out = 80 << 30;
    0
}

/// The GPU's one primary context, the same however often it is asked for.
const CONTEXT: usize = 16;

unsafe extern "C" fn primary(out: *mut *mut c_void, _dev: c_int) -> c_int {
    *out = CONTEXT as *mut c_void;
    0
}

extern "C" fn set_current(_ctx: *mut c_void) -> c_int {
    0
}

unsafe extern "C" fn current(out: *mut *mut c_void) -> c_int {
    *out = CONTEXT as *mut c_void;
    0
}

unsafe extern "C" fn current_device(out: *mut c_int) -> c_int {
    *out = 0;
    0
}

/// (The stream stays the context's own.)
extern "C" fn stream(_out: *mut Stream, _flags: c_uint) -> c_int {
    0
}

unsafe extern "C" fn module(out: *mut CuModule, _image: *const c_void) -> c_int {
    let mut g = gpu();
    g.modules += 1;
    *out = g.modules as CuModule;
    0
}

/// (No class of GPU: such a kernel begins when everything before it has ended, by the launch played here.)
unsafe extern "C" fn made_for(out: *mut c_int, _what: c_int, _kernel: CuFunction) -> c_int {
    *out = 0;
    0
}

unsafe extern "C" fn function(out: *mut CuFunction, module: CuModule, name: *const c_char) -> c_int {
    let (module, name) = (module as usize, CStr::from_ptr(name).to_string_lossy().into_owned());
    let mut g = gpu();
    // (one handle a kernel of a module, however often it is looked up)
    let found = g.kernels.iter().position(|k| k.module == module && k.name == name);
    if found.is_none() {
        g.kernels.push(Held { module, name, allowed: UNASKED });
    }
    *out = found.map_or(g.kernels.len(), |at| at + 1) as CuFunction;
    0
}

extern "C" fn allow(kernel: CuFunction, what: c_int, bytes: c_int) -> c_int {
    // (8: CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
    if what != 8 || !(0..=MOST as c_int).contains(&bytes) {
        return INVALID;
    }
    gpu().kernels[kernel as usize - 1].allowed = bytes as u32;
    0
}

unsafe extern "C" fn blocks(out: *mut c_int, _kernel: CuFunction, _threads: c_int, smem: usize) -> c_int {
    *out = (MOST as usize / smem.max(1)).min(32) as c_int;
    0
}

extern "C" fn launch(
    kernel: CuFunction,
    _gx: c_uint,
    _gy: c_uint,
    _gz: c_uint,
    _bx: c_uint,
    _by: c_uint,
    _bz: c_uint,
    smem: c_uint,
    _stream: Stream,
    _args: *mut *mut c_void,
    _extra: *mut *mut c_void,
) -> c_int {
    let mut g = gpu();
    let Held { module, name, allowed } = &g.kernels[kernel as usize - 1];
    if smem > UNASKED.max(*allowed) {
        return INVALID;
    }
    let done = Launched { module: *module, name: name.clone(), smem };
    g.launched.push(done);
    0
}

unsafe extern "C" fn words(status: c_int, out: *mut *const c_char) -> c_int {
    let said = if status == INVALID { c"invalid argument" } else { c"another error" };
    *out = said.as_ptr();
    0
}
