//! R1a (#134): the CUDA and HIP device layer behind one interface (docs/design/runtime.md section 4, "Under CUDA and HIP: `Device`").
//!
//! `Device` is what a GPU vendor's device layer gives the engine: devices and their properties, contexts, memory and copies, pinned and
//! registered host memory, streams, events, graphs, modules and kernel launches, peer access. `CudaDevice` implements it over the driver
//! table `ffi.rs` loads at run time: NVIDIA's libcuda, or in an AMD build AMD's HIP runtime (src/vendor), whose functions the same table holds by
//! their HIP names. `dev.rs` (buffers, streams, events, graphs, kernels) reaches the driver through this trait alone, and is the only
//! caller of it; every other file asks `dev.rs`.
//!
//! Static dispatch: the methods are associated functions of a type that holds nothing, so a call is a direct call and never a virtual one
//! (a launch is one more inlined function, not a table lookup). Each call's error names the driver function and its status, as before.
//!
//! The GPU library's operations and the dense products are traits of their own (`gpu_ops::GpuOps`, `gpu_ops::Gemm`); the layer kinds a
//! vendor runs are `runtime::backend::Backend`, above all three.

use crate::ffi::{cu, driver, CuEvent, CuFunction, CuGraph, CuGraphExec, CuModule, Result, Stream};
use std::ffi::{c_char, c_int, c_void};

/// A device attribute the engine reads, by the driver's number for it (CU_DEVICE_ATTRIBUTE_*; an AMD build's table turns them into HIP's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attr {
    WarpSize = 10,
    Sms = 16,
    /// Whether the GPU has no memory of its own and uses the computer's (1).
    Integrated = 18,
    /// Windows' TCC mode (1) or a display driver, WDDM (0).
    Tcc = 35,
    /// The width of the bus to the GPU's memory, in bits.
    MemoryBus = 37,
    CcMajor = 75,
    CcMinor = 76,
    /// The most shared memory a block may ask for once its kernel opts in.
    SmemOptin = 97,
}

/// What pinned host memory is besides pinned (the driver's CU_MEMHOSTALLOC_* flag).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostMem {
    Pinned = 0,
    /// Pinned for every context (what two GPUs copy through).
    Portable = 1,
    /// Mapped into the device's address space (a kernel writes it through the same pointer).
    Mapped = 2,
    /// Both: pinned for every context and mapped, so that every GPU's kernels write and read it through the same pointer (the gathers of GPUs that do not reach
    /// each other directly: src/dynamic/tp.rs).
    Shared = 3,
}

/// A GPU vendor's device layer. Handles are plain values the driver gives; what owns them (and frees them once) is `dev.rs`'s.
pub trait Device {
    /// A context (the GPU's primary one, or one of its own).
    type Ctx: Copy;
    type Stream: Copy;
    type Event: Copy;
    /// A captured graph and its instance.
    type Graph: Copy;
    type Exec: Copy;
    type Module: Copy;
    type Function: Copy;

    // Devices and their properties.

    /// The CUDA (or HIP) version the driver supports (13000 for 13.0).
    fn version() -> Result<i32>;
    /// How many GPUs the driver shows (CUDA_VISIBLE_DEVICES applied).
    fn count() -> Result<i32>;
    /// GPU `ordinal`'s device handle.
    fn device(ordinal: i32) -> Result<i32>;
    fn name(dev: i32) -> Result<String>;
    fn attribute(dev: i32, a: Attr) -> Result<i32>;
    fn total_mem(dev: i32) -> Result<usize>;
    /// Whether GPU `a` can read and write GPU `b`'s memory directly.
    fn can_access_peer(a: i32, b: i32) -> Result<bool>;
    /// Whether atomic operations go from GPU `a` to GPU `b` whole, which a link between the two GPUs carries (NVLink, xGMI) and PCIe does not.
    fn peer_atomics(a: i32, b: i32) -> Result<bool>;
    /// The GPU's PCI address, in the driver's letters (`00000000:01:00.0`, `0000:01:00.0`).
    fn pci_address(dev: i32) -> Result<String>;

    // Contexts, one current a thread.

    /// The GPU's primary context, retained (for the process: `release_primary` lets it go).
    fn primary_ctx(dev: i32) -> Result<Self::Ctx>;
    fn release_primary(dev: i32) -> Result<()>;
    /// A context of its own on the GPU, current on this thread after it.
    fn new_ctx(dev: i32) -> Result<Self::Ctx>;
    /// A context `new_ctx` made destroyed, with everything in it (its memory, modules and streams), and popped where it is current.
    ///
    /// # Safety
    /// `ctx` is a context `new_ctx` made, destroyed once, and nothing of it is used after.
    unsafe fn ctx_destroy(ctx: Self::Ctx) -> Result<()>;
    /// # Safety
    /// `ctx` is a context this process retained or made and still holds.
    unsafe fn set_current(ctx: Self::Ctx) -> Result<()>;
    /// The context current on this thread (null where there is none).
    fn current() -> Result<Self::Ctx>;
    /// The device of the context current on this thread.
    fn current_device() -> Result<i32>;
    /// The current context's GPU may reach `peer`'s memory (the peer GPU's context) from now on; already on is no error.
    ///
    /// # Safety
    /// As `set_current`, for `peer`.
    unsafe fn enable_peer(peer: Self::Ctx) -> Result<()>;
    /// (free, total) bytes of the current context's GPU.
    fn mem_info() -> Result<(usize, usize)>;
    /// Waits for every stream's work in the current context.
    fn ctx_sync() -> Result<()>;

    // Device memory and copies (addresses are the driver's 64-bit device pointers).

    /// `bytes` (at least 1) of device memory in the current context.
    fn alloc(bytes: usize) -> Result<u64>;
    /// # Safety
    /// `ptr` is an allocation of `alloc` in the current context, freed once, and no queued work reads it.
    unsafe fn free(ptr: u64) -> Result<()>;
    /// Synchronous copies and fill (the legacy stream: complete when they return, but for a copy from pageable memory, which is staged).
    ///
    /// # Safety
    /// `dst .. dst + bytes` device memory the caller may write; `src .. src + bytes` host memory it may read.
    unsafe fn h2d(dst: u64, src: *const c_void, bytes: usize) -> Result<()>;
    /// # Safety
    /// `src .. src + bytes` device memory the caller may read; `dst .. dst + bytes` host memory it may write.
    unsafe fn d2h(dst: *mut c_void, src: u64, bytes: usize) -> Result<()>;
    /// # Safety
    /// `dst .. dst + bytes` device memory the caller may write.
    unsafe fn memset(dst: u64, v: u8, bytes: usize) -> Result<()>;
    /// Copies and fill queued on `s`, ordered with the work on it.
    ///
    /// # Safety
    /// As `h2d`, the host range valid until the stream has run the copy.
    unsafe fn h2d_async(dst: u64, src: *const c_void, bytes: usize, s: Self::Stream) -> Result<()>;
    /// # Safety
    /// As `d2h`, the host range valid until the stream has run the copy.
    unsafe fn d2h_async(dst: *mut c_void, src: u64, bytes: usize, s: Self::Stream) -> Result<()>;
    /// # Safety
    /// Two live device ranges of `bytes` that do not overlap, valid until the stream has run the copy.
    unsafe fn d2d_async(dst: u64, src: u64, bytes: usize, s: Self::Stream) -> Result<()>;
    /// # Safety
    /// As `memset`.
    unsafe fn memset_async(dst: u64, v: u8, bytes: usize, s: Self::Stream) -> Result<()>;

    // Host memory.

    /// `bytes` (at least 1) of pinned host memory of `kind`.
    fn host_alloc(bytes: usize, kind: HostMem) -> Result<*mut c_void>;
    /// # Safety
    /// `ptr` is an allocation of `host_alloc`, freed once, and no queued copy uses it.
    unsafe fn host_free(ptr: *mut c_void) -> Result<()>;
    /// Host memory `[ptr, ptr + bytes)` (page-aligned) registered with the driver (`flags`: CU_MEMHOSTREGISTER_*).
    ///
    /// # Safety
    /// The range is the caller's, stays mapped until `host_unregister`, and is registered once.
    unsafe fn host_register(ptr: *mut c_void, bytes: usize, flags: u32) -> Result<()>;
    /// # Safety
    /// `ptr` was registered, and no copy from it is still queued.
    unsafe fn host_unregister(ptr: *mut c_void) -> Result<()>;

    // Streams and graphs.

    /// A stream of the current context that does not wait for the legacy one (CU_STREAM_NON_BLOCKING).
    fn stream() -> Result<Self::Stream>;
    /// Waits for the work queued on `s`.
    fn stream_sync(s: Self::Stream) -> Result<()>;
    /// # Safety
    /// `s` was made by `stream`, has no work queued, and neither it nor a copy of it is used after (the engine keeps its streams: `dev::Side`).
    unsafe fn stream_destroy(s: Self::Stream) -> Result<()>;
    /// The work queued on `s` captured from now on, not run (relaxed mode: other threads may call the driver meanwhile).
    fn begin_capture(s: Self::Stream) -> Result<()>;
    /// The capture `begin_capture` began, ended.
    fn end_capture(s: Self::Stream) -> Result<Self::Graph>;
    /// # Safety
    /// `g` is a graph `end_capture` gave, not destroyed.
    unsafe fn instantiate(g: Self::Graph) -> Result<Self::Exec>;
    /// # Safety
    /// `x` is alive, and everything its capture used still is, holding what the captured work expects there.
    unsafe fn graph_launch(x: Self::Exec, s: Self::Stream) -> Result<()>;
    /// # Safety
    /// The two were made by `end_capture` and `instantiate`, are destroyed once, and no launch of them is queued.
    unsafe fn graph_destroy(g: Self::Graph, x: Self::Exec) -> Result<()>;
    /// # Safety
    /// `g` was made by `end_capture`, has no instance, and is destroyed once.
    unsafe fn graph_free(g: Self::Graph) -> Result<()>;

    // Events.

    /// An event; `timing`: one whose times can be read (else it only orders work, which the driver records more cheaply).
    fn event(timing: bool) -> Result<Self::Event>;
    /// # Safety
    /// `e` is an event `event` made and not destroyed, here and in the event calls below.
    unsafe fn record(e: Self::Event, s: Self::Stream) -> Result<()>;
    /// The event recorded as a node of the graph being captured on `s`, which a replay records again.
    ///
    /// # Safety
    /// As `record`.
    unsafe fn record_in_graph(e: Self::Event, s: Self::Stream) -> Result<()>;
    /// Work queued on `s` from now on waits for the work `e` was recorded after.
    ///
    /// # Safety
    /// As `record`.
    unsafe fn wait_event(s: Self::Stream, e: Self::Event) -> Result<()>;
    /// The calling thread waits for the work `e` was recorded after.
    ///
    /// # Safety
    /// As `record`.
    unsafe fn event_sync(e: Self::Event) -> Result<()>;
    /// Whether the work `e` was recorded after has run (an event not recorded yet has).
    ///
    /// # Safety
    /// As `record`.
    unsafe fn event_done(e: Self::Event) -> Result<bool>;
    /// Milliseconds from `a` to `b`, both recorded and complete, timing events.
    ///
    /// # Safety
    /// As `record`, for both.
    unsafe fn elapsed(a: Self::Event, b: Self::Event) -> Result<f32>;
    /// # Safety
    /// As `record`; destroyed once.
    unsafe fn event_destroy(e: Self::Event) -> Result<()>;

    // Modules and launches.

    /// A module from a fatbin (or code object bundle) in memory, in the current context.
    ///
    /// # Safety
    /// `image` is a whole fatbin the driver can read, alive for the module's life.
    unsafe fn module_load(image: *const c_void) -> Result<Self::Module>;
    /// A kernel of `m` by name (the error names the kernel).
    ///
    /// # Safety
    /// `m` is a module `module_load` made, loaded still.
    unsafe fn function(m: Self::Module, name: &str) -> Result<Self::Function>;
    /// `m` unloaded: its code's memory on the GPU given back.
    ///
    /// # Safety
    /// `m` is a module `module_load` made, unloaded once, and no kernel of it is launched or looked up after.
    unsafe fn module_unload(m: Self::Module) -> Result<()>;
    /// Whether `f` is machine code made for Hopper (sm_90a): there alone a kernel whose first statement is its wait does wait (kernels/engine.cu `waits_first`: nothing in the code of other GPUs, and nothing in
    /// PTX of an older GPU that the driver compiled for this one).
    ///
    /// # Safety
    /// As `allow_smem`.
    unsafe fn waits(f: Self::Function) -> Result<bool>;
    /// The most dynamic shared memory a launch of `f` may ask for (past 48 KiB: an opt-in).
    ///
    /// # Safety
    /// `f` is a kernel `function` found, of a module loaded still.
    unsafe fn allow_smem(f: Self::Function, bytes: u32) -> Result<()>;
    /// The most threads a block of `f` may have, and the most dynamic shared memory it was last allowed (0 where the driver does not say).
    ///
    /// # Safety
    /// As `allow_smem`.
    unsafe fn limits(f: Self::Function) -> Result<[i32; 2]>;
    /// The blocks of `threads` threads and `smem` bytes of dynamic shared memory an SM holds at once of `f` (its shared memory allowed first).
    ///
    /// # Safety
    /// As `allow_smem`.
    unsafe fn occupancy(f: Self::Function, threads: u32, smem: u32) -> Result<i32>;
    /// `f` launched on `s` with `smem` bytes of dynamic shared memory.
    ///
    /// # Safety
    /// `args` point to values of the kernel's parameter types, in order, live for the call; device addresses are of live buffers.
    unsafe fn launch(f: Self::Function, grid: [u32; 3], block: [u32; 3], smem: u32, s: Self::Stream, args: &mut [*mut c_void]) -> Result<()>;

    // Hopper (compute capability 9.0): its kernels' tensor maps and clusters. An AMD build: not supported.

    /// A tensor map of a bf16 matrix at `base` of `rows` rows of `cols` values, rows `row_bytes` apart, read in boxes of `box_cols` by `box_rows` with the
    /// 128-byte swizzle and L2's 256-byte promotion, rows past the matrix read as zeros (cuTensorMapEncodeTiled): the map a kernel takes as its parameter.
    fn tensor_map(base: u64, shape: (u64, u64, u64), boxes: (u32, u32)) -> Result<TensorMap>;
    /// The same of a bf16 matrix that boxes are written to, which lie in a block's memory row behind row: no swizzle.
    fn tensor_map_out(base: u64, shape: (u64, u64, u64), boxes: (u32, u32)) -> Result<TensorMap>;
    /// The clusters of `cluster` blocks of `threads` and `smem` the GPU runs at once of `f`, for a grid of `grid` blocks (cuOccupancyMaxActiveClusters).
    ///
    /// # Safety
    /// As `occupancy`.
    unsafe fn max_clusters(f: Self::Function, grid: u32, threads: u32, smem: u32, cluster: u32) -> Result<i32>;
    /// `launch` of a grid in clusters of `cluster` blocks along x (cuLaunchKernelEx with the cluster's dimension); with `early`, of a kernel that waits by itself, as `launch_early`.
    ///
    /// # Safety
    /// As `launch`; with `early` as `launch_early`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_clusters(
        f: Self::Function,
        grid: u32,
        threads: u32,
        smem: u32,
        cluster: u32,
        early: bool,
        s: Self::Stream,
        args: &mut [*mut c_void],
    ) -> Result<()>;
    /// `launch` of a kernel that waits by itself for the launch just before it on the stream (kernels/engine.cu `earlier_done`): it may begin before that one has ended, once that one's
    /// kernel says so (`next_may_begin`). Where this thread queued anything but a kernel on the stream last (a copy, a fill, an event, a graph), it is `launch`: the kernel's wait is for kernels alone. So it is
    /// with a driver older than CUDA 12.3.
    ///
    /// # Safety
    /// As `launch`; and what `f` reads before its wait, the launch just before it on the stream does not write.
    unsafe fn launch_early(f: Self::Function, grid: [u32; 3], block: [u32; 3], smem: u32, s: Self::Stream, args: &mut [*mut c_void]) -> Result<()>;
}

// What stands at the border of a launch that begins early. The driver lets a launch begin before the one before it has ended only where that LATER launch asks for it, by its own attribute (src/vendor/cuda.rs
// `early_attribute`). What an earlier kernel says (`next_may_begin`) is no more than a leave, and nothing that does not ask makes use of it. So these wait for the whole end of every kernel queued before them on
// their stream, one that began early like any other:
// - a copy and a fill (`h2d_async`, `d2h_async`, `d2d_async`, `memset_async`): calls that have no such attribute;
// - an event (`record`), and so the processor that waits for it (`event_sync`), and so another stream that does (`wait_event`): the event has happened once everything queued before it has ended;
// - the processor that waits for the stream (`stream_sync`); there are no calls of the processor's on a stream (`ffi::Driver` has no cuLaunchHostFunc);
// - a kernel launched by `launch`, or by `launch_clusters` without `early`, another library's kernels (cuBLAS, NCCL, the GPU library): launched without the attribute;
// - a graph's first launch, and whatever comes behind a graph.
// And a launch of the engine's asks for it only right behind a kernel that this thread queued on the same stream (`LAST`): behind any of the others, and behind a kernel on another stream, it is `launch`.
thread_local! {
    /// The stream this thread queued a kernel on last; none where it queued anything else since, on whichever stream (`Device::launch_early`).
    static LAST: std::cell::Cell<Option<Stream>> = const { std::cell::Cell::new(None) };
}

/// This thread queued work on a stream: a kernel on `on`, or something else (none).
fn queued(on: Option<Stream>) {
    LAST.set(on);
}

/// Whether launches begin early at all: where the driver's graphs hold one that does (CUDA 12.3's are the first, by its release notes: graph edges with data, for programmatic dependent launch), since a step is captured
/// into one. GLYD_ENGINE_EARLY=0 (a development build's): none does.
fn begins_early() -> bool {
    static DOES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(feature = "dev")]
    if HELD.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    *DOES.get_or_init(|| crate::tune!("GLYD_ENGINE_EARLY").as_deref() != Some("0") && CudaDevice::version().is_ok_and(|v| v >= 12030))
}

/// The most rows of a pass whose launches begin early. In a pass of more a launch fills the processors by itself: the blocks of the next one, begun beside it, take the places that are free first, several to a processor
/// and none on others, and have that spread for as long as they run. On H100s steps of 1, 4 and 16 rows were the faster for it, those of 32 and 64 the slower.
const EARLY_ROWS: usize = 16;

thread_local! {
    /// Whether this thread queues a pass of more rows than `EARLY_ROWS` (`pass_of`).
    static MANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, this thread queues a pass of so many rows (`pass_of`).
pub(crate) struct Pass(bool);

/// This thread queues a pass of `rows` rows from here on: its launches begin early where they are no more than `EARLY_ROWS` (another number: a development build's GLYD_ENGINE_EARLY_ROWS).
pub(crate) fn pass_of(rows: usize) -> Pass {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| crate::tune!("GLYD_ENGINE_EARLY_ROWS").and_then(|v| v.parse().ok()).unwrap_or(EARLY_ROWS));
    Pass(MANY.replace(rows > most))
}

/// While it lives, this thread's launches that wait for the one before them by themselves begin early in a pass of any number of rows: for a kernel whose blocks lie where they are meant to wherever there is room first, because no more
/// of them fit a processor than its grid has for each.
pub(crate) fn early_in_any_pass() -> Pass {
    Pass(MANY.replace(false))
}

impl Drop for Pass {
    fn drop(&mut self) {
        MANY.set(self.0);
    }
}

/// Whether every launch waits for the end of the one before it, as with GLYD_ENGINE_EARLY=0 (`hold_early`).
#[cfg(feature = "dev")]
static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// From here on no launch begins early, or again those that may: what a check compares in one process. A graph keeps the launches it was captured with.
#[cfg(feature = "dev")]
pub(crate) fn hold_early(on: bool) {
    HELD.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a launch on `s` that waits for the one before it by itself may begin before that one has ended: what this thread queued last is a kernel on `s`, and launches begin early at all, and in a pass of so many rows (`pass_of`).
pub(crate) fn begins_early_on(s: Stream) -> bool {
    LAST.get() == Some(s) && !MANY.get() && begins_early()
}

/// A library queued work of its own on a stream of the engine's: whatever comes next on it waits for all of it.
pub(crate) fn queued_by_a_library() {
    queued(None);
}

/// NVIDIA's device layer over libcuda's driver API, and AMD's over HIP's runtime in an AMD build (the same table, HIP's functions by CUDA's names:
/// src/vendor, which has all that differs between the two).
pub struct CudaDevice;

/// An allocation's out-of-memory with its numbers: the driver's words (`said`: "cuMemAlloc: out of memory (2)", whose status stays last, where a reader
/// of the words finds it), the bytes asked for, and what the GPU had free of its total where it says.
pub(crate) fn alloc_words(said: &str, bytes: usize, mem: Option<(usize, usize)>) -> String {
    let asked = match mem {
        Some((free, total)) => format!("cuMemAlloc of {} MiB ({} MiB of the GPU's {} MiB free): ", bytes >> 20, free >> 20, total >> 20),
        None => format!("cuMemAlloc of {} MiB: ", bytes >> 20),
    };
    match said.strip_prefix("cuMemAlloc: ") {
        Some(rest) => asked + rest,
        None => format!("{asked}{said}"),
    }
}

impl Device for CudaDevice {
    type Ctx = *mut c_void;
    type Stream = Stream;
    type Event = CuEvent;
    type Graph = CuGraph;
    type Exec = CuGraphExec;
    type Module = CuModule;
    type Function = CuFunction;

    fn version() -> Result<i32> {
        let mut v = 0;
        // SAFETY: a host out-pointer.
        unsafe { cu("cuDriverGetVersion", (driver()?.cuDriverGetVersion)(&mut v))? };
        Ok(v)
    }

    fn count() -> Result<i32> {
        let mut n = 0;
        // SAFETY: a host out-pointer.
        unsafe { cu("cuDeviceGetCount", (driver()?.cuDeviceGetCount)(&mut n))? };
        Ok(n)
    }

    fn device(ordinal: i32) -> Result<i32> {
        let mut dev = 0;
        // SAFETY: a host out-pointer.
        unsafe { cu("cuDeviceGet", (driver()?.cuDeviceGet)(&mut dev, ordinal))? };
        Ok(dev)
    }

    fn name(dev: i32) -> Result<String> {
        let mut b = [0 as c_char; 256];
        // SAFETY: a host buffer of the size passed.
        unsafe { cu("cuDeviceGetName", (driver()?.cuDeviceGetName)(b.as_mut_ptr(), b.len() as c_int, dev))? };
        // SAFETY: NUL-terminated within the buffer.
        Ok(unsafe { std::ffi::CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned())
    }

    fn attribute(dev: i32, a: Attr) -> Result<i32> {
        let mut v = 0;
        // SAFETY: a host out-pointer; the attribute's number.
        unsafe { cu("cuDeviceGetAttribute", (driver()?.cuDeviceGetAttribute)(&mut v, a as c_int, dev))? };
        Ok(v)
    }

    fn total_mem(dev: i32) -> Result<usize> {
        let mut t = 0usize;
        // SAFETY: a host out-pointer.
        unsafe { cu("cuDeviceTotalMem", (driver()?.cuDeviceTotalMem_v2)(&mut t, dev))? };
        Ok(t)
    }

    fn can_access_peer(a: i32, b: i32) -> Result<bool> {
        let mut can = 0;
        // SAFETY: a host out-pointer.
        unsafe { cu("cuDeviceCanAccessPeer", (driver()?.cuDeviceCanAccessPeer)(&mut can, a, b))? };
        Ok(can != 0)
    }

    fn peer_atomics(a: i32, b: i32) -> Result<bool> {
        let what = crate::vendor::here().p2p_atomics;
        let mut can = 0;
        // SAFETY: a host out-pointer.
        unsafe { cu("cuDeviceGetP2PAttribute", (driver()?.cuDeviceGetP2PAttribute)(&mut can, what, a, b))? };
        Ok(can != 0)
    }

    fn pci_address(dev: i32) -> Result<String> {
        let mut text = [0u8; 64];
        // SAFETY: a host buffer of the length said, which the driver ends with a nul.
        unsafe { cu("cuDeviceGetPCIBusId", (driver()?.cuDeviceGetPCIBusId)(text.as_mut_ptr().cast(), text.len() as c_int, dev))? };
        let end = text.iter().position(|&b| b == 0).unwrap_or(text.len());
        Ok(String::from_utf8_lossy(&text[..end]).into_owned())
    }

    fn primary_ctx(dev: i32) -> Result<*mut c_void> {
        let mut ctx = std::ptr::null_mut();
        // SAFETY: a host out-pointer; the context stays retained until `release_primary`.
        unsafe { cu("cuDevicePrimaryCtxRetain", (driver()?.cuDevicePrimaryCtxRetain)(&mut ctx, dev))? };
        Ok(ctx)
    }

    fn release_primary(dev: i32) -> Result<()> {
        // SAFETY: no pointers; a retain of `primary_ctx` let go.
        unsafe { cu("cuDevicePrimaryCtxRelease", (driver()?.cuDevicePrimaryCtxRelease_v2)(dev)) }
    }

    unsafe fn ctx_destroy(ctx: *mut c_void) -> Result<()> {
        // SAFETY: a context new_ctx made, destroyed once (the caller's contract).
        unsafe { cu("cuCtxDestroy", (driver()?.cuCtxDestroy_v2)(ctx)) }
    }

    fn new_ctx(dev: i32) -> Result<*mut c_void> {
        let mut ctx = std::ptr::null_mut();
        // SAFETY: a host out-pointer; the context made stays for the process and is current after it.
        unsafe { cu("cuCtxCreate", (driver()?.cuCtxCreate_v2)(&mut ctx, 0, dev))? };
        Ok(ctx)
    }

    unsafe fn set_current(ctx: *mut c_void) -> Result<()> {
        // (a thread that takes an engine over knows nothing of what another one queued on its stream last)
        queued(None);
        // SAFETY: a context the process holds (the caller's contract).
        unsafe { cu("cuCtxSetCurrent", (driver()?.cuCtxSetCurrent)(ctx)) }
    }

    fn current() -> Result<*mut c_void> {
        let mut c = std::ptr::null_mut();
        // SAFETY: a host out-pointer.
        unsafe { cu("cuCtxGetCurrent", (driver()?.cuCtxGetCurrent)(&mut c))? };
        Ok(c)
    }

    fn current_device() -> Result<i32> {
        let mut dev = 0;
        // SAFETY: a host out-pointer.
        unsafe { cu("cuCtxGetDevice", (driver()?.cuCtxGetDevice)(&mut dev))? };
        Ok(dev)
    }

    unsafe fn enable_peer(peer: *mut c_void) -> Result<()> {
        // SAFETY: a context the process holds (the caller's contract); 704: access already on.
        let r = unsafe { (driver()?.cuCtxEnablePeerAccess)(peer, 0) };
        if r != 0 && r != 704 {
            cu("cuCtxEnablePeerAccess", r)?;
        }
        Ok(())
    }

    fn mem_info() -> Result<(usize, usize)> {
        let (mut f, mut t) = (0usize, 0usize);
        // SAFETY: host out-pointers.
        unsafe { cu("cuMemGetInfo", (driver()?.cuMemGetInfo_v2)(&mut f, &mut t))? };
        Ok((f, t))
    }

    fn ctx_sync() -> Result<()> {
        // SAFETY: no pointers.
        unsafe { cu("cuCtxSynchronize", (driver()?.cuCtxSynchronize)()) }
    }

    fn alloc(bytes: usize) -> Result<u64> {
        let mut p = 0u64;
        // SAFETY: a host out-pointer; at least one byte is taken.
        let r = unsafe { cu("cuMemAlloc", (driver()?.cuMemAlloc_v2)(&mut p, bytes.max(1))) };
        // (out of memory: what was asked for and what the GPU had, with the driver's words: every caller's error says the numbers)
        r.map_err(|e| if e.out_of_memory() { crate::ffi::Error::of(e.kind, alloc_words(&e.msg, bytes, Self::mem_info().ok())) } else { e })?;
        Ok(p)
    }

    unsafe fn free(ptr: u64) -> Result<()> {
        // SAFETY: the caller's allocation (its contract).
        unsafe { cu("cuMemFree", (driver()?.cuMemFree_v2)(ptr)) }
    }

    unsafe fn h2d(dst: u64, src: *const c_void, bytes: usize) -> Result<()> {
        // SAFETY: the caller's ranges (its contract).
        unsafe { cu("cuMemcpyHtoD", (driver()?.cuMemcpyHtoD_v2)(dst, src, bytes)) }
    }

    unsafe fn d2h(dst: *mut c_void, src: u64, bytes: usize) -> Result<()> {
        // SAFETY: the caller's ranges (its contract).
        unsafe { cu("cuMemcpyDtoH", (driver()?.cuMemcpyDtoH_v2)(dst, src, bytes)) }
    }

    unsafe fn memset(dst: u64, v: u8, bytes: usize) -> Result<()> {
        // SAFETY: the caller's range (its contract).
        unsafe { cu("cuMemsetD8", (driver()?.cuMemsetD8_v2)(dst, v, bytes)) }
    }

    unsafe fn h2d_async(dst: u64, src: *const c_void, bytes: usize, s: Stream) -> Result<()> {
        queued(None);
        // SAFETY: the caller's ranges (its contract).
        unsafe { cu("cuMemcpyHtoDAsync", (driver()?.cuMemcpyHtoDAsync_v2)(dst, src, bytes, s)) }
    }

    unsafe fn d2h_async(dst: *mut c_void, src: u64, bytes: usize, s: Stream) -> Result<()> {
        queued(None);
        // SAFETY: the caller's ranges (its contract).
        unsafe { cu("cuMemcpyDtoHAsync", (driver()?.cuMemcpyDtoHAsync_v2)(dst, src, bytes, s)) }
    }

    unsafe fn d2d_async(dst: u64, src: u64, bytes: usize, s: Stream) -> Result<()> {
        queued(None);
        // SAFETY: the caller's ranges (its contract).
        unsafe { cu("cuMemcpyDtoDAsync", (driver()?.cuMemcpyDtoDAsync_v2)(dst, src, bytes, s)) }
    }

    unsafe fn memset_async(dst: u64, v: u8, bytes: usize, s: Stream) -> Result<()> {
        queued(None);
        // SAFETY: the caller's range (its contract).
        unsafe { cu("cuMemsetD8Async", (driver()?.cuMemsetD8Async)(dst, v, bytes, s)) }
    }

    fn host_alloc(bytes: usize, kind: HostMem) -> Result<*mut c_void> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a host out-pointer and the flag's number.
        unsafe { cu("cuMemHostAlloc", (driver()?.cuMemHostAlloc)(&mut p, bytes.max(1), kind as u32))? };
        Ok(p)
    }

    unsafe fn host_free(ptr: *mut c_void) -> Result<()> {
        // SAFETY: the caller's allocation (its contract).
        unsafe { cu("cuMemFreeHost", (driver()?.cuMemFreeHost)(ptr)) }
    }

    unsafe fn host_register(ptr: *mut c_void, bytes: usize, flags: u32) -> Result<()> {
        // SAFETY: the caller's range (its contract).
        unsafe { cu("cuMemHostRegister", (driver()?.cuMemHostRegister_v2)(ptr, bytes, flags)) }
    }

    unsafe fn host_unregister(ptr: *mut c_void) -> Result<()> {
        // SAFETY: the caller's registration (its contract).
        unsafe { cu("cuMemHostUnregister", (driver()?.cuMemHostUnregister)(ptr)) }
    }

    fn stream() -> Result<Stream> {
        let mut s = Stream::DEFAULT;
        // SAFETY: a host out-pointer; 1: CU_STREAM_NON_BLOCKING.
        unsafe { cu("cuStreamCreate", (driver()?.cuStreamCreate)(&mut s, 1))? };
        Ok(s)
    }

    fn stream_sync(s: Stream) -> Result<()> {
        // SAFETY: a stream made by `stream` (a `Stream` is made nowhere else) or the legacy one, never destroyed.
        unsafe { cu("cuStreamSynchronize", (driver()?.cuStreamSynchronize)(s)) }
    }

    unsafe fn stream_destroy(s: Stream) -> Result<()> {
        // SAFETY: the caller's stream, idle and not used again (its contract).
        unsafe { cu("cuStreamDestroy", (driver()?.cuStreamDestroy_v2)(s)) }
    }

    fn begin_capture(s: Stream) -> Result<()> {
        queued(None);
        // SAFETY: as `stream_sync`; 2: CU_STREAM_CAPTURE_MODE_RELAXED.
        unsafe { cu("cuStreamBeginCapture", (driver()?.cuStreamBeginCapture_v2)(s, 2)) }
    }

    fn end_capture(s: Stream) -> Result<CuGraph> {
        queued(None);
        let mut g: CuGraph = std::ptr::null_mut();
        // SAFETY: as `stream_sync`; a host out-pointer.
        unsafe { cu("cuStreamEndCapture", (driver()?.cuStreamEndCapture)(s, &mut g))? };
        Ok(g)
    }

    unsafe fn instantiate(g: CuGraph) -> Result<CuGraphExec> {
        let mut x: CuGraphExec = std::ptr::null_mut();
        // SAFETY: a captured graph (the caller's contract); a host out-pointer.
        unsafe { cu("cuGraphInstantiate", (driver()?.cuGraphInstantiateWithFlags)(&mut x, g, 0))? };
        Ok(x)
    }

    unsafe fn graph_launch(x: CuGraphExec, s: Stream) -> Result<()> {
        queued(None);
        // SAFETY: an instantiated graph whose buffers are alive (the caller's contract).
        unsafe { cu("cuGraphLaunch", (driver()?.cuGraphLaunch)(x, s)) }
    }

    unsafe fn graph_destroy(g: CuGraph, x: CuGraphExec) -> Result<()> {
        let d = driver()?;
        // SAFETY: made by `end_capture` and `instantiate`, destroyed once (the caller's contract); the graph goes whether its instance went or not.
        let (rx, rg) = unsafe { ((d.cuGraphExecDestroy)(x), (d.cuGraphDestroy)(g)) };
        cu("cuGraphExecDestroy", rx).and(cu("cuGraphDestroy", rg))
    }

    unsafe fn graph_free(g: CuGraph) -> Result<()> {
        // SAFETY: made by `end_capture`, with no instance, destroyed once (the caller's contract).
        unsafe { cu("cuGraphDestroy", (driver()?.cuGraphDestroy)(g)) }
    }

    fn event(timing: bool) -> Result<CuEvent> {
        let mut e = std::ptr::null_mut();
        // SAFETY: a host out-pointer; 2: CU_EVENT_DISABLE_TIMING.
        unsafe { cu("cuEventCreate", (driver()?.cuEventCreate)(&mut e, if timing { 0 } else { 2 }))? };
        Ok(e)
    }

    unsafe fn record(e: CuEvent, s: Stream) -> Result<()> {
        queued(None);
        // SAFETY: an event the caller holds (its contract).
        unsafe { cu("cuEventRecord", (driver()?.cuEventRecord)(e, s)) }
    }

    unsafe fn record_in_graph(e: CuEvent, s: Stream) -> Result<()> {
        queued(None);
        // SAFETY: as `record`; 1 is CU_EVENT_RECORD_EXTERNAL.
        unsafe { cu("cuEventRecordWithFlags", (driver()?.cuEventRecordWithFlags)(e, s, 1)) }
    }

    unsafe fn wait_event(s: Stream, e: CuEvent) -> Result<()> {
        queued(None);
        // SAFETY: as `record`.
        unsafe { cu("cuStreamWaitEvent", (driver()?.cuStreamWaitEvent)(s, e, 0)) }
    }

    unsafe fn event_sync(e: CuEvent) -> Result<()> {
        // SAFETY: as `record`.
        unsafe { cu("cuEventSynchronize", (driver()?.cuEventSynchronize)(e)) }
    }

    unsafe fn event_done(e: CuEvent) -> Result<bool> {
        // SAFETY: as `record`; 600 is CUDA_ERROR_NOT_READY.
        match unsafe { (driver()?.cuEventQuery)(e) } {
            0 => Ok(true),
            600 => Ok(false),
            r => cu("cuEventQuery", r).map(|_| false),
        }
    }

    unsafe fn elapsed(a: CuEvent, b: CuEvent) -> Result<f32> {
        let mut ms = 0f32;
        // SAFETY: as `record`; a host out-pointer.
        unsafe { cu("cuEventElapsedTime", (driver()?.cuEventElapsedTime)(&mut ms, a, b))? };
        Ok(ms)
    }

    unsafe fn event_destroy(e: CuEvent) -> Result<()> {
        // SAFETY: as `record`, destroyed once.
        unsafe { cu("cuEventDestroy", (driver()?.cuEventDestroy_v2)(e)) }
    }

    unsafe fn module_load(image: *const c_void) -> Result<CuModule> {
        let mut m = std::ptr::null_mut();
        // SAFETY: a fatbin alive for the module's life (the caller's contract); a host out-pointer.
        unsafe { cu("cuModuleLoadData", (driver()?.cuModuleLoadData)(&mut m, image))? };
        Ok(m)
    }

    unsafe fn module_unload(m: CuModule) -> Result<()> {
        // SAFETY: a loaded module, unloaded once (the caller's contract).
        unsafe { cu("cuModuleUnload", (driver()?.cuModuleUnload)(m)) }
    }

    unsafe fn function(m: CuModule, name: &str) -> Result<CuFunction> {
        let c = crate::ffi::cstr(name);
        let mut f = std::ptr::null_mut();
        // SAFETY: a host out-pointer and a NUL-terminated name; a loaded module (the caller's contract).
        unsafe { cu(name, (driver()?.cuModuleGetFunction)(&mut f, m, c.as_ptr()))? };
        Ok(f)
    }

    unsafe fn waits(f: CuFunction) -> Result<bool> {
        // (5 and 6: CU_FUNC_ATTRIBUTE_PTX_VERSION and CU_FUNC_ATTRIBUTE_BINARY_VERSION, the class the source was compiled for and the machine code's; build.rs makes no code for plain 90)
        for what in [5, 6] {
            let mut class = 0;
            // SAFETY: a host out-pointer; a function of a loaded module (the caller's contract).
            unsafe { cu("cuFuncGetAttribute", (driver()?.cuFuncGetAttribute)(&mut class, what, f))? };
            if class != 90 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    unsafe fn allow_smem(f: CuFunction, bytes: u32) -> Result<()> {
        // SAFETY: a function of a loaded module (the caller's contract) and a plain integer; 8: CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.
        cu("cuFuncSetAttribute", unsafe { (driver()?.cuFuncSetAttribute)(f, 8, bytes as c_int) }).map_err(|e| {
            let most = Self::current_device().and_then(|d| Self::attribute(d, Attr::SmemOptin)).unwrap_or(0);
            if most > 0 && bytes as i64 > most as i64 {
                crate::ffi::Error::of(
                    crate::ffi::Kind::of_status(801),
                    format!("a kernel takes {bytes} bytes of shared memory a block, and a block of this GPU has {most}"),
                )
            } else {
                e
            }
        })
    }

    unsafe fn limits(f: CuFunction) -> Result<[i32; 2]> {
        // (0 and 8: CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK and CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
        let mut most = [0; 2];
        for (v, what) in most.iter_mut().zip([0, 8]) {
            // SAFETY: a host out-pointer; a function of a loaded module (the caller's contract).
            unsafe { cu("cuFuncGetAttribute", (driver()?.cuFuncGetAttribute)(v, what, f))? };
        }
        Ok(most)
    }

    unsafe fn occupancy(f: CuFunction, threads: u32, smem: u32) -> Result<i32> {
        let mut n = 0;
        // SAFETY: a function of a loaded module (the caller's contract); a host out-pointer.
        unsafe {
            cu(
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                (driver()?.cuOccupancyMaxActiveBlocksPerMultiprocessor)(&mut n, f, threads as c_int, smem as usize),
            )?
        };
        Ok(n)
    }

    unsafe fn launch(f: CuFunction, grid: [u32; 3], block: [u32; 3], smem: u32, s: Stream, args: &mut [*mut c_void]) -> Result<()> {
        queued(Some(s));
        // SAFETY: the caller's arguments (its contract).
        unsafe {
            cu(
                "cuLaunchKernel",
                (driver()?.cuLaunchKernel)(f, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, s, args.as_mut_ptr(), std::ptr::null_mut()),
            )
        }
    }

    fn tensor_map(base: u64, extent: (u64, u64, u64), tile: (u32, u32)) -> Result<TensorMap> {
        (crate::vendor::here().tensor_map)(base, extent, tile, Boxes::Bf16)
    }

    fn tensor_map_out(base: u64, extent: (u64, u64, u64), tile: (u32, u32)) -> Result<TensorMap> {
        (crate::vendor::here().tensor_map)(base, extent, tile, Boxes::Out)
    }

    unsafe fn max_clusters(f: CuFunction, grid: u32, threads: u32, smem: u32, cluster: u32) -> Result<i32> {
        // SAFETY: the caller's function (its contract).
        unsafe { (crate::vendor::here().max_clusters)(f, grid, threads, smem, cluster) }
    }

    unsafe fn launch_clusters(f: CuFunction, grid: u32, threads: u32, smem: u32, cluster: u32, early: bool, s: Stream, args: &mut [*mut c_void]) -> Result<()> {
        let early = early && begins_early_on(s);
        queued(Some(s));
        // SAFETY: the caller's arguments (its contract).
        unsafe { (crate::vendor::here().launch_clusters)(f, grid, threads, smem, cluster, early, s, args) }
    }

    unsafe fn launch_early(f: CuFunction, grid: [u32; 3], block: [u32; 3], smem: u32, s: Stream, args: &mut [*mut c_void]) -> Result<()> {
        if !begins_early_on(s) {
            // SAFETY: the caller's arguments (its contract).
            return unsafe { Self::launch(f, grid, block, smem, s, args) };
        }
        // SAFETY: the caller's arguments (its contract). (`LAST` stays: a kernel on `s`)
        unsafe { (crate::vendor::here().launch_early)(f, grid, block, smem, s, args) }
    }
}

/// What the boxes of a tensor map hold and how they lie in a block's memory: `Device::tensor_map`'s or `tensor_map_out`'s.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Boxes {
    Bf16,
    Out,
}

/// cuda.h's CUtensorMap: the 128 bytes cuTensorMapEncodeTiled writes (at an address aligned to 64, the driver's rule) and Hopper's kernels take by value, aligned as the toolkit
/// of the main fatbin aligns it (build.rs: 128 by CUDA 13's cuda.h, cfg `tensor_map_128`; 64 by CUDA 12's, whose fatbin a binary of both also carries: 64 divides 128).
/// kernels/fold.cu holds each toolkit's to it.
#[cfg_attr(tensor_map_128, repr(C, align(128)))]
#[cfg_attr(not(tensor_map_128), repr(C, align(64)))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorMap(pub [u64; 16]);

#[cfg(test)]
mod tests {
    /// An allocation the GPU has no memory for says what was asked and what the GPU had, the driver's status last (`ffi::Error::status` reads it there).
    #[test]
    fn an_out_of_memory_says_its_numbers() {
        let said = super::alloc_words("cuMemAlloc: out of memory (2)", 5120 << 20, Some((311 << 20, 16376 << 20)));
        assert_eq!(said, "cuMemAlloc of 5120 MiB (311 MiB of the GPU's 16376 MiB free): out of memory (2)");
        assert_eq!(super::alloc_words("cuMemAlloc: out of memory (2)", 3 << 20, None), "cuMemAlloc of 3 MiB: out of memory (2)");
        let e = crate::ffi::Error::of(crate::ffi::Kind::Other, said);
        assert_eq!((e.status(), e.out_of_memory()), (Some(2), true));
    }

    use super::{Attr, CudaDevice, Device, HostMem};

    /// Launches begin early in a pass of 1 to 16 rows and outside of a pass, and not from 17 rows on; a pass within a pass leaves the one around it as it was.
    #[test]
    fn a_pass_of_many_rows_begins_no_launch_early() {
        use super::{pass_of, MANY};
        assert!(!MANY.get());
        let step = pass_of(16);
        assert!(!MANY.get());
        let prompt = pass_of(17);
        assert!(MANY.get());
        {
            let _head = pass_of(4);
            assert!(!MANY.get());
        }
        assert!(MANY.get());
        drop(prompt);
        assert!(!MANY.get());
        drop(step);
        assert!(!MANY.get());
    }

    /// The attribute and flag numbers are the driver's (CUDA's cuda.h; an AMD build's table maps the attributes to HIP's).
    #[test]
    fn the_numbers_are_the_drivers() {
        let attrs =
            [(Attr::WarpSize, 10), (Attr::Sms, 16), (Attr::Tcc, 35), (Attr::MemoryBus, 37), (Attr::CcMajor, 75), (Attr::CcMinor, 76), (Attr::SmemOptin, 97)];
        assert!(attrs.iter().all(|&(a, n)| a as i32 == n));
        assert_eq!([HostMem::Pinned as u32, HostMem::Portable as u32, HostMem::Mapped as u32, HostMem::Shared as u32], [0, 1, 2, 3]);
        // cuda.h's CUtensorMap: 128 bytes, aligned to 128 by CUDA 13's toolkit and to 64 by CUDA 12's (the main fatbin's, build.rs's cfg)
        let align = if cfg!(tensor_map_128) { 128 } else { 64 };
        assert_eq!((std::mem::size_of::<super::TensorMap>(), std::mem::align_of::<super::TensorMap>()), (128, align));
    }

    /// Where there is no driver, or one that shows no GPU (a machine with no GPU, a CPU runner), a call is an error of the kind that says so, not a crash.
    #[test]
    fn without_a_gpu_a_call_says_so() {
        if crate::ffi::driver().is_ok() {
            return;
        }
        for r in [CudaDevice::count().map(|_| ()), CudaDevice::alloc(1).map(|_| ()), CudaDevice::stream().map(|_| ())] {
            let e = r.unwrap_err();
            assert!(e.no_gpu() && !e.sticky(), "{e:?}");
        }
    }
}
