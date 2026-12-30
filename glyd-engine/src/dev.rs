//! A GPU as the engine uses it: its primary context made current on this thread, one non-blocking stream, device
//! memory with an owner, the engine's own kernels (the fatbin build.rs made) and CUDA graphs. One `Dev` a thread.
//! What it asks of the driver goes through the device layer's trait (`device::Device`, NVIDIA's or, in an AMD build, HIP's).

use crate::device::{Attr, CudaDevice as D, Device, HostMem};
use crate::ffi::{err, CuEvent, CuFunction, CuGraph, CuGraphExec, CuModule, Result, Stream};
use crate::shared::Pool;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Whether this build has the kernels for a driver of CUDA 12 beside its own (a release's, built with NVCC12), which a driver of CUDA 12 runs.
pub fn has_kernels12() -> bool {
    // (WebAssembly, the guide's calculator, carries no kernels: it says what the release's build says, whose cfg `kernels12` it is built with)
    if cfg!(target_arch = "wasm32") {
        return cfg!(kernels12);
    }
    let of = |t: &str| crate::backend::MADE.iter().any(|m| m.toolkit == t);
    of("12") && of("13")
}

/// `Dev::wddm` from what is read: `windows` the operating system, `tcc` the TCC attribute (1: the TCC mode, which a datacenter card on Windows can be put in; 0: a display driver, WDDM).
pub(crate) fn wddm_from(windows: bool, tcc: Option<i32>) -> bool {
    windows && tcc == Some(0)
}

/// The seconds GPU discovery may take (`GLYD_PROBE_TIMEOUT`: a number, 0 for no limit): 30 on Windows, where a first call into the driver can stall for the antivirus or a sleeping GPU,
/// and no limit elsewhere.
pub(crate) fn probe_timeout(env: Option<&str>, windows: bool) -> u64 {
    env.and_then(|v| v.trim().parse().ok()).unwrap_or(if windows { 30 } else { 0 })
}

/// `f` run on a thread of its own, waited for `secs` seconds: its result, or None where it is still running (the thread is left to finish; it holds nothing the caller needs).
pub(crate) fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(std::time::Duration::from_secs(secs)).ok()
}

/// A GPU as the driver reports it, before an engine is built on it.
#[derive(Clone, Debug)]
pub struct Gpu {
    pub name: String,
    pub cc: (i32, i32),
    pub sms: i32,
    pub total: u64,
    pub free: u64,
    /// The CUDA version the driver supports (13000 for 13.0).
    pub driver: i32,
    /// How many GPUs the driver shows (CUDA_VISIBLE_DEVICES applied), and this one's place among them.
    pub count: i32,
    pub ordinal: i32,
    /// It has no memory of its own and uses the computer's (src/shared.rs): where from. Its `free` is then what a load may take of that.
    pub shares: Option<Pool>,
}

pub struct Dev {
    pub ordinal: i32,
    pub name: String,
    pub cc: (i32, i32),
    pub sms: i32,
    pub total_mem: usize,
    pub stream: Stream,
    module: CuModule,
    /// The context the Dev's memory, stream and kernels are in (the GPU's primary one, or its own: `new_own`).
    ctx: *mut c_void,
    /// Its context is its own (`new_own`): `let_go` destroys it.
    own: bool,
    /// `Gpu::shares` of its GPU.
    shares: Option<Pool>,
}

/// Where GPU `ordinal`, `total` bytes by the driver's count, has its memory from where it has none of its own (src/shared.rs); None for one that has.
fn shares(ordinal: i32, total: u64) -> Option<Pool> {
    let whole = D::device(ordinal).and_then(|dev| D::attribute(dev, Attr::Integrated)).is_ok_and(|v| v != 0);
    whole.then(|| (crate::vendor::here().shared_pool)(total, pci_address(ordinal).as_deref()))
}

/// The driver's (free, total) of a GPU that `shares` the computer's memory or has its own, as Glyd counts them.
fn counted(shares: Option<Pool>, (free, total): (usize, usize)) -> (usize, usize) {
    let free = shares.map_or(free, |p| p.free(total as u64, free as u64, crate::shared::available(), crate::plan::host_margin()) as usize);
    (free, total)
}

impl Dev {
    /// The most shared memory a block may ask for on this GPU once its kernel opts in (`Kernel::allow_smem`): CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
    /// (an AMD build: RDNA's 64 KiB).
    pub fn smem_optin(&self) -> Result<u32> {
        if let Some(most) = crate::vendor::here().block_memory {
            return Ok(most);
        }
        Ok(D::attribute(D::device(self.ordinal)?, Attr::SmemOptin)? as u32)
    }

    /// Whether this GPU's machine code has the shapes that fit 64 KiB of shared memory a block (kernels/engine.cu GLYD_BLOCK64: Turing's and an AMD build's), which the
    /// host gives their sizes to. `smem64` is what chooses between kernels, for all the process's GPUs at once.
    pub fn block64(&self) -> bool {
        crate::vendor::here().block_memory.is_some_and(|b| b <= 64 << 10) || self.cc.0 < 8
    }

    /// Whether GPU `ordinal` runs under Windows' WDDM (the display driver model: the memory it has is the card's and, past that, system memory the driver pages in without an error): on Windows, a
    /// GPU that is not in the TCC mode (CU_DEVICE_ATTRIBUTE_TCC_DRIVER, 35). False elsewhere and where the driver does not say.
    pub fn wddm(ordinal: i32) -> bool {
        wddm_from(cfg!(windows), D::device(ordinal).and_then(|dev| D::attribute(dev, Attr::Tcc)).ok())
    }

    /// The memory of GPU `ordinal` that all programs hold together, by NVIDIA's management library; None off Windows, where the driver's free memory leaves it out
    /// already. Under WDDM that figure is what Windows would let this process have, whatever others hold: 21.1 GiB with 17 GB of a 24 GB card taken.
    pub fn held(ordinal: i32) -> Option<u64> {
        #[cfg(windows)]
        return pci_address(ordinal).and_then(|bus| crate::os::win::card_memory(&bus)).map(|(_, used)| used);
        #[cfg(not(windows))]
        {
            let _ = ordinal;
            None
        }
    }

    /// The compute capability (major, minor) whose choices of layouts and kernels this GPU takes: its own on NVIDIA's.
    pub fn cc_pair(&self) -> (i32, i32) {
        (crate::vendor::here().like)(self.cc)
    }

    /// The GPU `ordinal`: its name, compute capability, memory (total and free now) and the driver's CUDA version. A look: the context current on this thread
    /// is the same after it (`keeping_context`), so a look at any GPU leaves an engine on another one its own context on the thread it runs on.
    pub fn probe(ordinal: i32) -> Result<Gpu> {
        keeping_context(|| Dev::probe_now(ordinal))
    }

    fn probe_now(ordinal: i32) -> Result<Gpu> {
        let (count, version) = (D::count()?, D::version()?);
        if count == 0 || ordinal >= count {
            return err(format!("no GPU {ordinal}: the driver sees {count}"));
        }
        let dev = D::device(ordinal)?;
        // (the primary context stays retained for the process, as `new` does)
        let ctx = D::primary_ctx(dev).map_err(|e| {
            let free = free_said(ordinal);
            match full(&e, free) {
                true => no_room(ordinal, &D::name(dev).unwrap_or_default(), D::total_mem(dev).ok().map(|t| t as u64), free, &e),
                false => e,
            }
        })?;
        // SAFETY: the context just retained.
        unsafe { D::set_current(ctx)? };
        let name = D::name(dev)?;
        let (major, minor, sms) = (D::attribute(dev, Attr::CcMajor)?, D::attribute(dev, Attr::CcMinor)?, D::attribute(dev, Attr::Sms)?);
        let (free, total) = D::mem_info()?;
        let shares = shares(ordinal, total as u64);
        let (free, total) = counted(shares, (free, total));
        Ok(Gpu { name, cc: (major, minor), sms, total: total as u64, free: free as u64, driver: version, count, ordinal, shares })
    }

    /// Every GPU the driver shows, as `probe` reports it (one that cannot be read is left out; where none can, the first one's error). Each holds a context of its own after this, which `release` lets go
    /// of for the GPUs not used.
    pub fn probe_all() -> Result<Vec<Gpu>> {
        let secs = probe_timeout(std::env::var("GLYD_PROBE_TIMEOUT").ok().as_deref(), cfg!(windows));
        if secs == 0 {
            return Dev::probe_all_now();
        }
        // (a driver that stalls: Windows' first cuInit while the antivirus scans nvcuda.dll or the GPU wakes from a power state: the caller says so instead of hanging)
        within(secs, Dev::probe_all_now).unwrap_or_else(|| {
            err(format!(
                "the GPU's driver did not answer in {secs} s (the first call into it, or reading the GPU): wait for the antivirus or the GPU to settle and run this again, or GLYD_PROBE_TIMEOUT=0 waits as long as it takes"
            ))
        })
    }

    fn probe_all_now() -> Result<Vec<Gpu>> {
        let count = D::count()?;
        let all: Vec<Gpu> = (0..count).filter_map(|i| Dev::probe(i).ok()).collect();
        if all.is_empty() {
            return Dev::probe(0).map(|g| vec![g]);
        }
        // (a GPU under WDDM pages what does not fit into system memory without an error: the plans keep more of it free)
        crate::plan::set_wddm(all.iter().any(|g| Dev::wddm(g.ordinal)));
        // (what a crash record says of the GPUs: read here, so that a crash asks the driver nothing)
        crate::crash::note_gpus(&all);
        Ok(all)
    }

    /// `probe_all`'s GPUs, or the one a program's load names (src/load_watch.rs `device`) alone, the others' contexts let go.
    pub fn probe_asked() -> Result<Vec<Gpu>> {
        let all = Dev::probe_all()?;
        let Some(d) = crate::load_watch::device() else { return Ok(all) };
        if !all.iter().any(|g| g.ordinal == d) {
            let shown: Vec<String> = all.iter().map(|g| g.ordinal.to_string()).collect();
            return err(format!("no GPU {d}: the driver shows GPU {}", shown.join(", ")));
        }
        for g in all.iter().filter(|g| g.ordinal != d) {
            Dev::release(g.ordinal);
        }
        Ok(all.into_iter().filter(|g| g.ordinal == d).collect())
    }

    /// `probe_asked`'s GPUs, held to the ones `only` names where it names some (a command's `--devices`): the others' contexts are let go, and a
    /// number the driver does not show is refused in words. A watched load's one GPU (`probe_asked`) comes first: it is that one alone.
    pub fn probe_named(only: Option<&[i32]>) -> Result<Vec<Gpu>> {
        let all = Dev::probe_asked()?;
        let Some(only) = only.filter(|_| crate::load_watch::device().is_none()) else { return Ok(all) };
        Dev::named(all, only, Dev::release)
    }

    /// `gpus` held to those `only` names, `release` called for each other one; Err where `only` names one that is not among them.
    fn named(gpus: Vec<Gpu>, only: &[i32], release: impl Fn(i32)) -> Result<Vec<Gpu>> {
        if let Some(d) = only.iter().find(|d| !gpus.iter().any(|g| g.ordinal == **d)) {
            let shown: Vec<String> = gpus.iter().map(|g| g.ordinal.to_string()).collect();
            return err(format!("--devices names GPU {d}: the driver shows GPU {}", shown.join(", ")));
        }
        gpus.iter().filter(|g| !only.contains(&g.ordinal)).for_each(|g| release(g.ordinal));
        Ok(gpus.into_iter().filter(|g| only.contains(&g.ordinal)).collect())
    }

    /// The context a look at every GPU (`probe_all`) retained on each let go, once each: for a process that looks at the GPUs and runs nothing on them (the
    /// service, which plans a pull's model for the pull's first line while each model runs in a process of its own), so that the look leaves none of a GPU's
    /// memory held (a context on an L4 holds 186 MiB) once nothing else in the process holds the context.
    pub fn release_looks() {
        if let Ok(n) = D::count() {
            for i in 0..n {
                Dev::release(i);
            }
        }
    }

    /// The context `probe` made on GPU `ordinal` let go (the memory it held is the GPU's again).
    pub fn release(ordinal: i32) {
        // (a context `probe` retained, released once)
        if let Ok(dev) = D::device(ordinal) {
            let _ = D::release_primary(dev);
        }
    }

    pub fn new(ordinal: i32) -> Result<Dev> {
        Dev::open(ordinal, false, None)
    }

    /// GPU `ordinal` in a context of its own with the kernels of package `m` and no other: what a package's own process does to prove it (src/backend.rs).
    pub fn with_package(ordinal: i32, m: &'static crate::backend::Made) -> Result<Dev> {
        Dev::open(ordinal, true, Some(m))
    }

    /// (Tests) GPU `ordinal` as `new` opens it, in the context every `new` shares, with the kernels of package `m` whatever this program was built with.
    #[cfg(test)]
    pub(crate) fn new_of(ordinal: i32, m: &'static crate::backend::Made) -> Result<Dev> {
        Dev::open(ordinal, false, Some(m))
    }

    /// GPU `ordinal` as its package of kernels is chosen for it: what the driver says of it, with no context made on it.
    pub fn seen(ordinal: i32) -> Result<crate::backend::On> {
        let dev = D::device(ordinal)?;
        Ok(crate::backend::On {
            gpu: pci_address(ordinal).unwrap_or_else(|| format!("gpu{ordinal}")),
            vendor: crate::vendor::here().vendor,
            name: D::name(dev)?,
            cc: (D::attribute(dev, Attr::CcMajor)?, D::attribute(dev, Attr::CcMinor)?),
            driver: D::version()?,
        })
    }

    /// How many GPUs the driver shows.
    pub fn count() -> Result<i32> {
        D::count()
    }

    /// The GPU in a context of its own, not its primary one (what a second GPU is to the engine, where there is one GPU: the check of a model split over GPUs, `--gpus 0,0`; a
    /// rate measured, destroyed after by `let_go`). Current on this thread after it.
    pub fn new_own(ordinal: i32) -> Result<Dev> {
        Dev::open(ordinal, true, None)
    }

    /// This Dev's context made current on this thread: its work and the memory made for it go to its GPU (a model split over GPUs runs each GPU's part in turn on one thread).
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: a context this Dev retained or made, alive for the process.
        unsafe { D::set_current(self.ctx) }
    }

    /// This Dev's GPU may read and write GPU `peer`'s memory directly from now on (peer access); already on is no error. The error names the two where the GPUs cannot
    /// reach each other (`can_reach`). This Dev's context is current on the thread after it.
    pub fn reach_peer(&self, peer: i32) -> Result<()> {
        if !can_reach(self.ordinal, peer) {
            return err(format!("GPU {} cannot reach GPU {peer} directly (no peer access)", self.ordinal));
        }
        self.make_current()?;
        // (the peer's primary context is retained for the process, as `Dev::new` does)
        let ctx = D::primary_ctx(D::device(peer)?)?;
        // SAFETY: the context just retained.
        unsafe { D::enable_peer(ctx)? };
        self.make_current()
    }

    fn open(ordinal: i32, own: bool, only: Option<&'static crate::backend::Made>) -> Result<Dev> {
        let dev = D::device(ordinal)?;
        // (the primary context, or the one made, stays for the process)
        let ctx = if own { D::new_ctx(dev)? } else { D::primary_ctx(dev)? };
        // SAFETY: the context just retained or made.
        unsafe { D::set_current(ctx)? };
        // (the context's counts named by its GPU)
        if let Some(c) = count(ctx as usize) {
            c.gpu.store(ordinal, Relaxed);
        }
        let name = D::name(dev)?;
        let (major, minor, sms, total) =
            (D::attribute(dev, Attr::CcMajor)?, D::attribute(dev, Attr::CcMinor)?, D::attribute(dev, Attr::Sms)?, D::total_mem(dev)?);
        (crate::vendor::here().takes)(&name, dev)?;
        let s = D::stream()?;
        // (the package of kernels this GPU takes, and where the driver does not load it the next: src/backend.rs)
        let packages = match only {
            Some(m) => crate::backend::kernels_of(m)?,
            None => crate::backend::kernels(&Dev::seen(ordinal)?)?,
        };
        let (mut module, mut refused) = (std::ptr::null_mut(), None);
        for (m, image) in packages {
            // SAFETY: the fatbin nvcc made, whole (its sha256 is the one this program was built with) and living for the process.
            match unsafe { D::module_load(image.as_ptr() as *const c_void) } {
                Ok(loaded) => {
                    // (a development build's: the package a model's server ends with, though it runs when it is asked alone, for the check of what the service does then)
                    if only.is_none() && crate::tune!("GLYD_BACKEND_MODEL_CRASH").as_deref() == Some(m.name) {
                        std::process::abort();
                    }
                    module = loaded;
                    MODULES.lock().unwrap_or_else(|e| e.into_inner()).push((ctx as usize, module as usize));
                    break;
                }
                Err(e) => {
                    refused.get_or_insert(crate::ffi::Error(format!("the driver does not load the kernels {}: {}", m.name, e.msg)));
                }
            }
        }
        if let (true, Some(e)) = (module.is_null(), refused) {
            return Err(e);
        }
        let shares = shares(ordinal, total as u64);
        Ok(Dev { ordinal, name, cc: (major, minor), sms, total_mem: total, stream: s, module, ctx, own, shares })
    }

    /// A kernel of kernels/engine.cu by name.
    /// A kernel of the engine's by its type (`crate::kt`), which says its arguments' types.
    pub fn typed<T: Typed>(&self) -> Result<T> {
        self.kernel(T::NAME).map(T::of)
    }

    /// The kernel of type `T`, held by its arguments' types alone (`ByArgs`).
    pub fn by_args<T: Typed>(&self) -> Result<ByArgs<T::Args>> {
        self.kernel(T::NAME).map(|k| ByArgs(k, std::marker::PhantomData))
    }

    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        if self.module.is_null() {
            return err("this build has no CUDA kernels (it was built without nvcc: set NVCC or CUDA_HOME and build again)");
        }
        // SAFETY: the module this Dev loaded, for the process.
        unsafe { function_in(self.module, name) }
    }

    pub fn sync(&self) -> Result<()> {
        D::stream_sync(self.stream)
    }

    /// (free, total) device memory of this Dev's GPU in bytes, whichever context is current on the thread (it is the same after); of a GPU that uses the computer's
    /// memory, what a load may take of it.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        in_ctx(self.ctx as usize, D::mem_info).map(|m| counted(self.shares, m))
    }

    /// This Dev let go of what it made: its stream and the engine's module it loaded (the kernels `here` looked up in its context are looked up again, from a
    /// module still loaded there), and a context of its own (`new_own`) destroyed with all it held. A Dev in a context of its own let go leaves the GPU's memory
    /// as it was before it; one in the primary context leaves what that context keeps once a kernel has run in it. What a short look at a GPU opens and leaves
    /// behind it (a rate measured, `costs::probe_rates`), so a command that measures one before its plan reads the GPU's free memory as one that does not
    /// (`fit` reads it before it measures, `run` and `serve` after: 39.1 and 39.0 GiB free of an A100 in their plans; 28 MiB apart on an RTX A6000 with the
    /// module unloaded, none with the context destroyed). Every buffer, event and kernel of it are gone before.
    pub fn let_go(self) -> Result<()> {
        self.sync()?;
        let (ctx, module) = (self.ctx as usize, self.module as usize);
        MODULES.lock().unwrap_or_else(|e| e.into_inner()).retain(|&m| m != (ctx, module));
        if let Some(f) = FOUND.get() {
            f.lock().unwrap_or_else(|e| e.into_inner()).retain(|k, _| k.0 != ctx);
        }
        in_ctx(ctx, || {
            // SAFETY: the Dev's own stream, synchronized, and its own module, of whose kernels nothing is held past this (the caller's buffers, kernels and
            // events of it dropped; `here`'s looked up ones forgotten above); each let go once, as the Dev is consumed.
            unsafe {
                D::stream_destroy(self.stream)?;
                if !self.module.is_null() {
                    D::module_unload(self.module)?;
                }
            }
            Ok(())
        })?;
        if self.own {
            // SAFETY: the context `new_own` made for this Dev alone, of which nothing is used after (its buffers dropped, its module and stream let go above);
            // the thread's current context is set again by the caller where it was this one (`keeping_context`).
            unsafe { D::ctx_destroy(self.ctx)? };
        }
        Ok(())
    }

    /// The work queued on the stream captured into a graph: `body` runs with the stream capturing, nothing in it executes.
    pub fn capture(&self, body: impl FnOnce() -> Result<()>) -> Result<Graph> {
        self.begin_capture()?;
        let r = body();
        // (ended whether the body worked or not)
        let g = self.end_capture();
        r?;
        g
    }

    /// The work queued on this stream from now on captured, not run, until `end_capture` (relaxed mode: other threads' calls are not refused).
    pub fn begin_capture(&self) -> Result<()> {
        D::begin_capture(self.stream)?;
        crate::launches::capture_begins();
        Ok(())
    }

    /// The work captured since `begin_capture`, as a graph to launch; the stream runs what is queued again (also where the capture failed: an error then).
    pub fn end_capture(&self) -> Result<Graph> {
        let kernels = crate::launches::capture_ends();
        let g = D::end_capture(self.stream)?;
        // SAFETY: a captured graph.
        let x = match unsafe { D::instantiate(g) } {
            Ok(x) => x,
            Err(e) => {
                // SAFETY: the graph just captured, which nothing else holds.
                let _ = unsafe { D::graph_free(g) };
                return Err(e);
            }
        };
        Ok(Graph { graph: g, exec: x, kernels })
    }
}

/// Kernel `name` of `module`, counted in the census.
///
/// # Safety
/// `module` is a module a `Dev` loaded, for the process.
unsafe fn function_in(module: CuModule, name: &str) -> Result<Kernel> {
    // SAFETY: the caller's module.
    let f = unsafe { D::function(module, name)? };
    kprof_table()
        .lock()
        .map_err(|_| crate::ffi::Error("the kernel census is poisoned".into()))?
        .entry(f as usize)
        .or_insert_with(|| (name.to_string(), 0, 0.0, 0));
    // SAFETY: the function just found.
    let early = crate::kt::WAITS.binary_search(&name).is_ok() && !AS_EVER.iter().any(|n| name.starts_with(n)) && !kept_back(name) && unsafe { D::waits(f)? };
    Ok(Kernel(f, early))
}

/// Kernels, each by the beginning of its name, that are launched when everything before them has ended, though they wait by themselves: what they read is written long before them, so that `earlycheck --plant` could not
/// show that it would see one of them without its wait. They run once a step or once a pass of the draft head: the rows' ids, tables and embeddings, and what becomes of its choices.
const AS_EVER: [&str; 6] = ["copy_rows", "fold_rows_", "g4_draft_in", "row_chances", "row_tables", "step_ids"];

/// Whether kernel `name` begins after the launch before it, though it waits by itself: GLYD_ENGINE_EARLY_NOT=NAME,NAME (a development build's), each the beginning of a kernel's name. What tells which kind of launch gains
/// by beginning early, and which loses.
fn kept_back(name: &str) -> bool {
    crate::tune!("GLYD_ENGINE_EARLY_NOT").is_some_and(|not| not.split(',').any(|n| !n.is_empty() && name.starts_with(n)))
}

/// The engine's modules by context, as the Devs loaded them (a module is kept for the process, but a Dev let go: `Dev::let_go`).
static MODULES: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

type Found = std::sync::Mutex<std::collections::HashMap<(usize, &'static str), (usize, bool)>>;

/// The kernels `here` looked up, by context and name.
static FOUND: std::sync::OnceLock<Found> = std::sync::OnceLock::new();

/// A kernel of the engine's by its type, in a module of the context current on this thread: what code with no `Dev` at hand launches (the library's
/// operations the engine runs from its own fatbin, `fold.rs`). Looked up once a context and kept.
pub fn here<T: Typed>() -> Result<T> {
    here_named(T::NAME).map(T::of)
}

/// `here` by the kernel's name alone (an untyped kernel: for its occupancy, not a launch).
pub fn here_named(name: &'static str) -> Result<Kernel> {
    let ctx = current_ctx()?;
    let found = FOUND.get_or_init(Default::default);
    if let Some(&(f, early)) = found.lock().unwrap_or_else(|e| e.into_inner()).get(&(ctx, name)) {
        return Ok(Kernel(f as CuFunction, early));
    }
    let module = MODULES.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|m| m.0 == ctx).map(|m| m.1);
    let Some(module) = module else { return err(format!("{name}: no engine module in this context (no Dev opened it, or a build without kernels)")) };
    // SAFETY: a module a Dev loaded in this context, kept for the process.
    let k = unsafe { function_in(module as CuModule, name)? };
    found.lock().unwrap_or_else(|e| e.into_inner()).insert((ctx, name), (k.0 as usize, k.1));
    Ok(k)
}

/// A kernel of the engine's module, and whether each launch of it may begin before the one just before it on the stream has ended: it waits for that one first of all (`crate::kt::WAITS`).
#[derive(Clone, Copy)]
pub struct Kernel(CuFunction, bool);

impl Kernel {
    /// # Safety
    /// `args` point to values of the kernel's parameter types, in order, live for the call; device addresses are of live buffers.
    pub unsafe fn launch(&self, grid: [u32; 3], block: [u32; 3], stream: Stream, args: &mut [*mut c_void]) -> Result<()> {
        self.launch_smem(grid, block, 0, stream, args)
    }

    /// `launch` with `smem` bytes of dynamic shared memory (more than 48 KiB: `allow_smem` first).
    ///
    /// # Safety
    /// As `launch`.
    pub unsafe fn launch_smem(&self, grid: [u32; 3], block: [u32; 3], smem: u32, stream: Stream, args: &mut [*mut c_void]) -> Result<()> {
        // SAFETY: the caller's arguments (its contract).
        unsafe { self.launch_as(false, 1, grid, block, smem, stream, args) }
    }

    /// `launch_smem` of a kernel that may begin before the launch just before it on the stream has ended, and waits for it itself (Hopper's; `Device::launch_early`).
    ///
    /// # Safety
    /// As `launch`; and what the kernel reads before its wait, the launch just before it on the stream does not write.
    pub unsafe fn launch_early(&self, grid: [u32; 3], block: [u32; 3], smem: u32, stream: Stream, args: &mut [*mut c_void]) -> Result<()> {
        // SAFETY: the caller's arguments (its contract).
        unsafe { self.launch_as(true, 1, grid, block, smem, stream, args) }
    }

    /// A launch, in clusters of `cluster` blocks along x where that is more than one.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_as(&self, early: bool, cluster: u32, grid: [u32; 3], block: [u32; 3], smem: u32, stream: Stream, args: &mut [*mut c_void]) -> Result<()> {
        let early = early || self.1;
        // SAFETY: the caller's arguments (its contract), on the stream a check asks for.
        let once = |early: bool, s: Stream, args: &mut [*mut c_void]| unsafe {
            match (cluster, early) {
                (1, true) => D::launch_early(self.0, grid, block, smem, s, args),
                (1, false) => D::launch(self.0, grid, block, smem, s, args),
                _ => D::launch_clusters(self.0, grid[0], block[0], smem, cluster, early, s, args),
            }
        };
        let mut go = || {
            #[cfg(feature = "dev")]
            if crate::early::watched() {
                return crate::early::launch(self.0 as usize, early, stream, &mut |early, s| once(early, s, args));
            }
            let r = once(early, stream, args);
            // (a development build names the kernel and its launch where it fails, and what the kernel may take beside it: a launch of more is refused as an invalid argument)
            if cfg!(feature = "dev") {
                if let Err(e) = r {
                    let name = kernel_name(self.0 as usize);
                    // SAFETY: a function of the loaded module.
                    let [threads, most] = unsafe { D::limits(self.0) }.unwrap_or_default();
                    return Err(crate::ffi::Error(format!(
                        "{} ({name}: grid {grid:?}, block {block:?}, smem {smem}; a block of it may have {threads} threads and {most} bytes)",
                        e.msg
                    )));
                }
            }
            r
        };
        let watch = WATCH.load(std::sync::atomic::Ordering::Relaxed);
        if watch == 0 {
            return go();
        }
        #[cfg(feature = "dev")]
        self.note(watch);
        if watch & W_COUNTED != 0 {
            crate::launches::launched();
        }
        if watch & W_TIMED == 0 {
            return go();
        }
        // (the census: the launch timed alone on its stream)
        KTIMER.with(|t| -> Result<()> {
            if t.get().is_none() {
                let _ = t.set(Timer::new()?);
            }
            let t = t.get().expect("a timer");
            t.start(stream)?;
            go()?;
            let ms = t.stop(stream)?;
            if let Some(x) = kprof_table().lock().ok().as_mut().and_then(|m| m.get_mut(&(self.0 as usize))) {
                x.1 += 1;
                x.2 += ms as f64 * 1e3;
                x.3 = grid.iter().product();
            }
            Ok(())
        })
    }

    /// This launch kept for `launched_in`, where this thread asks for it.
    #[cfg(feature = "dev")]
    fn note(&self, watch: u8) {
        if watch & W_NAMED != 0 {
            NOTED.with(|n| n.borrow_mut().iter_mut().for_each(|n| n.push(self.0 as usize)));
        }
    }

    /// The blocks of `threads` threads with `smem` bytes of dynamic shared memory an SM holds at once of this kernel, its shared memory allowed first (at
    /// least 1): what the GPU library's `per_sm` asks of the runtime, for the plans folded from it (`fold`).
    pub fn blocks_per_sm(&self, threads: u32, smem: u32) -> Result<i64> {
        self.allow_smem(smem)?;
        self.blocks_per_sm_allowed(threads, smem)
    }

    /// The clusters of `cluster` blocks of `threads` and `smem` (allowed first) the GPU holds at once of this kernel, for a grid of `grid` blocks (at least 1).
    pub fn max_clusters(&self, grid: u32, threads: u32, smem: u32, cluster: u32) -> Result<i64> {
        self.allow_smem(smem)?;
        // SAFETY: a function of the loaded module.
        Ok(unsafe { D::max_clusters(self.0, grid, threads, smem, cluster)? }.max(1) as i64)
    }

    /// A launch of `grid` blocks in clusters of `cluster` (two or more) along x (Hopper's). It begins early as any other launch of a kernel that waits first of all.
    ///
    /// # Safety
    /// As `launch`.
    pub unsafe fn launch_clusters(&self, grid: u32, threads: u32, smem: u32, cluster: u32, stream: Stream, args: &mut [*mut c_void]) -> Result<()> {
        // SAFETY: the caller's arguments (its contract).
        unsafe { self.launch_as(false, cluster, [grid, 1, 1], [threads, 1, 1], smem, stream, args) }
    }

    /// `blocks_per_sm` where the kernel's shared memory is already allowed (`allow_smem`) to `smem` bytes or more.
    pub fn blocks_per_sm_allowed(&self, threads: u32, smem: u32) -> Result<i64> {
        // SAFETY: a function of the loaded module.
        Ok(unsafe { D::occupancy(self.0, threads, smem)? }.max(1) as i64)
    }

    /// The most dynamic shared memory a launch of this kernel may ask for (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES).
    pub fn allow_smem(&self, bytes: u32) -> Result<()> {
        // SAFETY: a function of the loaded module.
        unsafe { D::allow_smem(self.0, bytes) }
    }
}

/// A kernel's arguments as the driver takes them: pointers to values of the kernel's parameter types, in order.
pub trait KernelArgs {
    fn ptrs(&mut self) -> Vec<*mut c_void>;
}

impl KernelArgs for () {
    fn ptrs(&mut self) -> Vec<*mut c_void> {
        Vec::new()
    }
}

/// A kernel of the engine's with its arguments' types (`crate::kt`, made by build.rs from kernels/*.cu): `launch!` with it takes exactly those types, in order, or does not
/// compile. `Dev::typed` loads one.
pub trait Typed {
    const NAME: &'static str;
    type Args: KernelArgs;
    fn of(k: Kernel) -> Self;
    fn kernel(&self) -> &Kernel;
}

/// What `launch!` launches with arguments `A`: a typed kernel for its own arguments' types only, an untyped `Kernel` for any (as before the types).
pub trait Launch<A> {
    fn kernel_of(&self) -> &Kernel;
}

impl<A: KernelArgs> Launch<A> for Kernel {
    fn kernel_of(&self) -> &Kernel {
        self
    }
}

impl<A: KernelArgs> Launch<A> for &Kernel {
    fn kernel_of(&self) -> &Kernel {
        self
    }
}

// (a typed kernel's own `Launch`, for it and for a reference to it, is in `crate::kt`: one impl a kernel, so that the arguments' types follow from it)

/// A typed kernel seen by its arguments' types alone (`crate::kt`'s `sig`): what a choice between kernels that take the same arguments is (`attn_parts256` or `attn_parts512`
/// by the head's width), still launched with those types only.
pub struct Sig<'a, A>(&'a Kernel, std::marker::PhantomData<fn(A)>);

impl<A> Clone for Sig<'_, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> Copy for Sig<'_, A> {}

impl<'a, A> Sig<'a, A> {
    pub(crate) fn of(k: &'a Kernel) -> Self {
        Sig(k, std::marker::PhantomData)
    }
}

impl<A: KernelArgs> Launch<A> for Sig<'_, A> {
    fn kernel_of(&self) -> &Kernel {
        self.0
    }
}

/// The arguments' types of a typed kernel (`crate::kt::g4_draft_in`'s `(u64, f32, u64, u64, i32, i32)`).
pub type ArgsOf<T> = <T as Typed>::Args;

/// A typed kernel held by its arguments' types alone (`Dev::by_args`): what an array of kernels that take the same arguments holds (`moe_select8`, `16`, `32`, `80`); an
/// array of kernels that take others does not compile.
pub struct ByArgs<A>(Kernel, std::marker::PhantomData<fn(A)>);

impl<A> Clone for ByArgs<A> {
    fn clone(&self) -> Self {
        ByArgs(self.0, std::marker::PhantomData)
    }
}

impl<A: KernelArgs> Launch<A> for ByArgs<A> {
    fn kernel_of(&self) -> &Kernel {
        &self.0
    }
}

impl<A: KernelArgs> Launch<A> for &ByArgs<A> {
    fn kernel_of(&self) -> &Kernel {
        &self.0
    }
}

impl<A> std::ops::Deref for ByArgs<A> {
    type Target = Kernel;
    fn deref(&self) -> &Kernel {
        &self.0
    }
}

/// The kernel `l` is, where `A` are arguments it takes (`launch!`'s check of their types).
pub fn kernel_for<'a, A: KernelArgs, L: Launch<A>>(l: &'a L, _args: &A) -> &'a Kernel {
    l.kernel_of()
}

macro_rules! impl_args {
    ($($t:ident $i:tt),+) => {
        impl<$($t),+> KernelArgs for ($($t,)+) {
            fn ptrs(&mut self) -> Vec<*mut c_void> {
                vec![$(&mut self.$i as *mut $t as *mut c_void),+]
            }
        }
    };
}
impl_args!(A 0);
impl_args!(A 0, B 1);
impl_args!(A 0, B 1, C 2);
impl_args!(A 0, B 1, C 2, D 3);
impl_args!(A 0, B 1, C 2, D 3, E 4);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20, V 21);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20, V 21, W 22);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20, V 21, W 22, X 23);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20, V 21, W 22, X 23, Y 24);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20, V 21, W 22, X 23, Y 24, Z 25);

/// `launch!(kernel, [gx, gy, gz], [bx, by, bz], stream; a, b, c)`: the arguments are held in a tuple of their own types
/// for the call (each exactly the kernel's parameter type: `0i32`, not `0`). `smem N` before the stream: with N bytes of dynamic shared memory; `early B` after it: by
/// `Kernel::launch_early` where B.
#[macro_export]
macro_rules! launch {
    ($k:expr, $grid:expr, $block:expr, $s:expr; $($a:expr),+ $(,)?) => {{
        let mut vals = ($($a,)+);
        let held = &$k;
        let k = $crate::dev::kernel_for(held, &vals);
        let mut ptrs = $crate::dev::KernelArgs::ptrs(&mut vals);
        k.launch($grid, $block, $s, &mut ptrs)
    }};
    ($k:expr, $grid:expr, $block:expr, smem $smem:expr, early $early:expr, $s:expr; $($a:expr),+ $(,)?) => {{
        let mut vals = ($($a,)+);
        let held = &$k;
        let k = $crate::dev::kernel_for(held, &vals);
        let mut ptrs = $crate::dev::KernelArgs::ptrs(&mut vals);
        if $early {
            k.launch_early($grid, $block, $smem, $s, &mut ptrs)
        } else {
            k.launch_smem($grid, $block, $smem, $s, &mut ptrs)
        }
    }};
    ($k:expr, $grid:expr, $block:expr, smem $smem:expr, $s:expr; $($a:expr),+ $(,)?) => {{
        let mut vals = ($($a,)+);
        let held = &$k;
        let k = $crate::dev::kernel_for(held, &vals);
        let mut ptrs = $crate::dev::KernelArgs::ptrs(&mut vals);
        k.launch_smem($grid, $block, $smem, $s, &mut ptrs)
    }};
}

/// Whether kernels take the shapes that fit 64 KiB of shared memory a block: an AMD build's (RDNA 3 and 4 have no more), where a GPU the driver shows has no more
/// (NVIDIA's Turing; asked once, for all of them), or any GPU's in a development build with GLYD_SMEM64=1 (those shapes checked where no such GPU is at hand).
/// Elsewhere every kernel keeps the shape it has on NVIDIA's other GPUs.
pub fn smem64() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let small = |i: i32| D::device(i).and_then(|d| D::attribute(d, Attr::SmemOptin)).is_ok_and(|b| b <= 64 << 10);
        crate::vendor::here().block_memory.is_some_and(|b| b <= 64 << 10)
            || crate::tune!("GLYD_SMEM64").is_some_and(|v| v == "1")
            || (0..D::count().unwrap_or(0)).any(small)
    })
}

/// A type whose values are any of its bytes, with no padding: what may be copied to and from device memory as bytes (`Buf::read`, `Buf::write`, `read_dev`,
/// `Pinned::as_slice_mut`). A `bool`, a `char`, an enum or a struct with padding is not.
///
/// # Safety
/// Every bit pattern of `size_of::<Self>()` bytes is a value of the type, and the type has no padding bytes.
pub unsafe trait Plain: Copy + 'static {}

macro_rules! plain {
    ($($t:ty),*) => { $(
        // SAFETY: a primitive number: any bits are a value, and it has no padding.
        unsafe impl Plain for $t {}
    )* };
}
plain!(u8, i8, u16, i16, u32, i32, u64, i64, u128, i128, usize, isize, f32, f64);
// SAFETY: an array of plain values has no padding between them, and its bits are its elements'.
unsafe impl<T: Plain, const N: usize> Plain for [T; N] {}

/// `out` read from device memory at `src` (synchronously: the caller has waited for the work that writes it).
///
/// # Safety
/// `src .. src + size_of_val(out)` is device memory the caller may read.
pub unsafe fn read_dev<T: Plain>(src: u64, out: &mut [T]) -> Result<()> {
    let n = std::mem::size_of_val(out);
    // SAFETY: n bytes of host memory from n of device memory the caller names (its contract); T takes any bytes.
    unsafe { D::d2h(out.as_mut_ptr() as *mut c_void, src, n) }
}

/// Device memory, freed when dropped. It belongs to the context it was made in (its GPU's, for a model split over GPUs or a second model of the process): what it
/// reads, writes and frees, it does in that context, whichever is current on the thread then. `ptr` and `bytes` are for kernels' arguments; what the buffer does is by
/// its own copies of them, so a buffer is made only here and changing the two does not change what it frees.
pub struct Buf {
    pub ptr: u64,
    pub bytes: usize,
    at: u64,
    len: usize,
    ctx: usize,
    /// Another process's memory (src/kept.rs), which is not freed here.
    lent: bool,
    /// The allocation it is a part of (`Buf::zeroed_parts`), freed with the last of its parts and counted as one; none: its own.
    whole: Option<std::sync::Arc<Buf>>,
}

/// Where the parts of one allocation begin (`Buf::zeroed_parts`), and its bytes: each at a multiple of `PART_ALIGN`.
fn part_places(bytes: &[usize]) -> (Vec<usize>, usize) {
    let (mut at, mut end) = (Vec::with_capacity(bytes.len()), 0);
    for b in bytes {
        at.push(end);
        end += b.next_multiple_of(PART_ALIGN);
    }
    (at, end)
}

/// A part's alignment within its allocation: what the driver gives an allocation of its own at the least.
const PART_ALIGN: usize = 256;

/// The context current on this thread (0: none).
fn current_ctx() -> Result<usize> {
    Ok(D::current()? as usize)
}

/// `f` run, the context current on this thread as it was again after: a look at a GPU (`Dev::probe`) or a rate measured on one (`Dev::new` of each GPU) makes
/// its context current, and an engine on one GPU runs its work on the thread that loaded it, whose current context is its GPU's.
pub fn keeping_context<R>(f: impl FnOnce() -> R) -> R {
    let now = D::current().ok();
    let r = f();
    if let Some(c) = now {
        // SAFETY: the context current before (a Dev's or a probe's, retained for the process; or none).
        let _ = unsafe { D::set_current(c) };
    }
    r
}

/// `f` run with context `ctx` current (as it was again after; `ctx` 0: as it is).
fn in_ctx<R>(ctx: usize, f: impl FnOnce() -> Result<R>) -> Result<R> {
    let now = current_ctx()?;
    if ctx == 0 || ctx == now {
        return f();
    }
    // SAFETY: a context a Dev retained or made for the process (a buffer's), then the thread's own again.
    unsafe { D::set_current(ctx as *mut c_void)? };
    let r = f();
    // SAFETY: as above.
    unsafe { D::set_current(now as *mut c_void)? };
    r
}

/// The bytes the engine's buffers hold on the GPUs now, the most they have held since the program started and when (milliseconds since 1970): counted where `Buf` allocates and frees, so
/// what the CUDA context, the kernels' code, a graph and a library's own allocations (cuBLAS's) take is not in them. The process's, and each context's (`held_by_context`).
static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static PEAK_AT: AtomicU64 = AtomicU64::new(0);

/// The same counts by context: a slot per context a `Dev` opened or that has held a buffer, taken in order and kept for the process (its GPU's ordinal where a `Dev` opened it, else -1);
/// a context past the slots is in the process's counts alone.
struct Count {
    ctx: AtomicUsize,
    gpu: AtomicI32,
    live: AtomicU64,
    peak: AtomicU64,
    peak_at: AtomicU64,
}

const COUNTED: usize = 32;
static COUNTS: [Count; COUNTED] =
    [const { Count { ctx: AtomicUsize::new(0), gpu: AtomicI32::new(-1), live: AtomicU64::new(0), peak: AtomicU64::new(0), peak_at: AtomicU64::new(0) } };
        COUNTED];

/// Context `ctx`'s slot (taken where it has none: the slots taken are the first ones, so a context's slot comes before any free one).
fn count(ctx: usize) -> Option<&'static Count> {
    if ctx == 0 {
        return None;
    }
    COUNTS.iter().find(|c| match c.ctx.compare_exchange(0, ctx, Relaxed, Relaxed) {
        Ok(_) => true,
        Err(x) => x == ctx,
    })
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// `bytes` more held in context `ctx` (fewer where `free`), the process's and the context's peaks moved on.
fn held_add(ctx: usize, bytes: u64, free: bool) {
    let add = |live: &AtomicU64, peak: &AtomicU64, at: &AtomicU64| {
        if free {
            live.fetch_sub(bytes, Relaxed);
            return;
        }
        let now = live.fetch_add(bytes, Relaxed) + bytes;
        if peak.fetch_max(now, Relaxed) < now {
            at.store(now_ms(), Relaxed);
        }
    };
    add(&LIVE, &PEAK, &PEAK_AT);
    if let Some(c) = count(ctx) {
        add(&c.live, &c.peak, &c.peak_at);
    }
}

/// (now, peak, the peak's time in ms since 1970) of the engine's buffers, on every GPU together.
pub fn held_now() -> (u64, u64, u64) {
    (LIVE.load(Relaxed), PEAK.load(Relaxed), PEAK_AT.load(Relaxed))
}

/// What one context's buffers hold: its GPU (-1 where no `Dev` opened it), the bytes now, the most since the program started and when.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeldOn {
    pub gpu: i32,
    pub live: u64,
    pub peak: u64,
    pub peak_at: u64,
}

/// Each context's counts, in the order they were first seen: a GPU's primary context, and any context of its own a check made on it.
pub fn held_by_context() -> Vec<HeldOn> {
    COUNTS
        .iter()
        .take_while(|c| c.ctx.load(Relaxed) != 0)
        .map(|c| HeldOn { gpu: c.gpu.load(Relaxed), live: c.live.load(Relaxed), peak: c.peak.load(Relaxed), peak_at: c.peak_at.load(Relaxed) })
        .collect()
}

/// One context's bytes now (none where it has no slot).
#[cfg(feature = "dev")]
fn held_in(ctx: usize) -> Option<u64> {
    COUNTS.iter().take_while(|c| c.ctx.load(Relaxed) != 0).find(|c| c.ctx.load(Relaxed) == ctx).map(|c| c.live.load(Relaxed))
}

/// What a model holds on the GPU by what it is for, allocated once when it loads: its weights, the keys and values for its whole context, the states a sequence carries (Gated DeltaNet's), and
/// what they are held in. The rest of `held_now` is the engine's working memory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Held {
    pub weights: u64,
    pub kv: u64,
    pub state: u64,
    pub kv_type: &'static str,
    pub state_type: &'static str,
}

#[cfg(feature = "dev")]
thread_local! {
    /// A check's (`usercheck --remade`): this thread's next buffer of this many bytes or more is refused, once, as a GPU without the memory refuses it.
    pub(crate) static REFUSE_NEXT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// A check's: the byte that new memory is filled with, a GPU's and pinned (`GLYD_ENGINE_FILL_NEW=171`). A driver that hands out zeroed pages hides a buffer that is read
/// before it is written; with a byte that means nothing the check's own comparison sees it.
#[cfg(feature = "dev")]
fn new_is_filled_with() -> Option<u8> {
    static BYTE: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    *BYTE.get_or_init(|| std::env::var("GLYD_ENGINE_FILL_NEW").ok().and_then(|v| v.parse().ok()))
}

impl Buf {
    /// `bytes` bytes of device memory in the context current on this thread.
    pub fn new(bytes: usize) -> Result<Buf> {
        // (a load a program watches is told, and stops here where it says so: src/load_watch.rs)
        crate::load_watch::gpu_alloc(bytes as u64)?;
        #[cfg(feature = "dev")]
        if REFUSE_NEXT.get().is_some_and(|least| bytes >= least) {
            REFUSE_NEXT.set(None);
            return Err(crate::ffi::Error::of(crate::ffi::Kind::OutOfMemory, format!("{bytes} bytes refused on purpose, as a full GPU refuses them")));
        }
        let ctx = current_ctx()?;
        // (at least one byte is taken)
        let p = D::alloc(bytes)?;
        held_add(ctx, bytes as u64, false);
        let b = Buf { ptr: p, bytes, at: p, len: bytes, ctx, lent: false, whole: None };
        #[cfg(feature = "dev")]
        if let Some(v) = new_is_filled_with() {
            b.fill(v)?;
        }
        Ok(b)
    }

    /// `bytes` bytes at `at` in the context current on this thread, memory another process holds and shares (src/kept.rs): read and written as this one's own, and
    /// left where it is when the buffer goes.
    ///
    /// # Safety
    /// The bytes are mapped in this context for as long as the buffer lives.
    pub unsafe fn lent(at: u64, bytes: usize) -> Result<Buf> {
        crate::load_watch::gpu_alloc(bytes as u64)?;
        let ctx = current_ctx()?;
        held_add(ctx, bytes as u64, false);
        Ok(Buf { ptr: at, bytes, at, len: bytes, ctx, lent: true, whole: None })
    }

    /// The context it is in.
    pub fn context(&self) -> usize {
        self.ctx
    }

    /// A buffer of no bytes that holds nothing (a stand-in where a kernel's argument is not read).
    pub fn none() -> Buf {
        Buf { ptr: 0, bytes: 0, at: 0, len: 0, ctx: 0, lent: false, whole: None }
    }

    pub fn zeroed(bytes: usize) -> Result<Buf> {
        Buf::filled(bytes, 0)
    }

    /// `bytes` bytes, each `v`, complete when this returns.
    pub fn filled(bytes: usize, v: u8) -> Result<Buf> {
        let b = Buf::new(bytes)?;
        b.fill(v)?;
        Ok(b)
    }

    /// Zeroed buffers of `bytes` each, all in one allocation, which is freed when the last of them goes. The driver gives an allocation of megabytes whole pages of 2 MiB, and
    /// what it does not fill of the last one nothing else gets: 48 buffers of 3 MiB (a hybrid model's recurrent states) took 228 MiB of a GPU made one by one, and
    /// take 144 so. For buffers made and freed together, many a user or a layer.
    pub fn zeroed_parts(bytes: &[usize]) -> Result<Vec<Buf>> {
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        let (places, all) = part_places(bytes);
        let whole = std::sync::Arc::new(Buf::zeroed(all)?);
        let part = |(&off, &len): (&usize, &usize)| {
            let at = whole.at + off as u64;
            Buf { ptr: at, bytes: len, at, len, ctx: whole.ctx, lent: false, whole: Some(whole.clone()) }
        };
        Ok(places.iter().zip(bytes).map(part).collect())
    }

    /// `n` zeroed buffers of `bytes` each, each an allocation of its own; none where the GPU has no memory for all of them.
    pub fn zeroed_each(n: usize, bytes: usize) -> Vec<Buf> {
        (0..n).map(|_| Buf::zeroed(bytes)).collect::<Result<_>>().unwrap_or_default()
    }

    /// `data` copied to the buffer at byte `offset`, complete when this returns.
    pub fn write<T: Plain>(&self, offset: usize, data: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(data);
        if offset.checked_add(n).is_none_or(|end| end > self.len) {
            return err(format!("a write of {n} bytes at {offset}, past the buffer's {}", self.len));
        }
        in_ctx(self.ctx, || {
            // SAFETY: n bytes of host memory to n of this buffer's (checked above), in its context.
            unsafe { D::h2d(self.at + offset as u64, data.as_ptr() as *const c_void, n)? };
            settle()
        })
    }

    /// `write` with no wait for the copy to be complete on the device (the driver may return from a small copy of pageable memory before it is): for many
    /// writes one after another, complete once `writes_done` returns.
    pub fn write_later(&self, offset: usize, data: &[u8]) -> Result<()> {
        if offset.checked_add(data.len()).is_none_or(|end| end > self.len) {
            return err(format!("a write of {} bytes at {offset}, past the buffer's {}", data.len(), self.len));
        }
        // SAFETY: the bytes of `data` to as many of this buffer's (checked above), in its context.
        in_ctx(self.ctx, || unsafe { D::h2d(self.at + offset as u64, data.as_ptr() as *const c_void, data.len()) })
    }

    /// The writes `write_later` made of this buffer's context are complete.
    pub fn writes_done(&self) -> Result<()> {
        in_ctx(self.ctx, settle)
    }

    /// `n` of the buffer's bytes at `offset` appended to `out` (synchronously, as `read`), which is not passed over first: a block of megabytes read part by
    /// part into the vector that keeps it is written once.
    pub fn read_onto(&self, offset: usize, n: usize, out: &mut Vec<u8>) -> Result<()> {
        if offset.checked_add(n).is_none_or(|end| end > self.len) {
            return err(format!("a read of {n} bytes at {offset}, past the buffer's {}", self.len));
        }
        out.reserve(n);
        // SAFETY: n of this buffer's bytes (checked above) to the n bytes past the vector's length, which the reserve above made its own, in its context.
        in_ctx(self.ctx, || unsafe { D::d2h(out.as_mut_ptr().add(out.len()) as *mut c_void, self.at + offset as u64, n) })?;
        // SAFETY: the copy wrote the n bytes past the length, within the capacity.
        unsafe { out.set_len(out.len() + n) };
        Ok(())
    }

    /// The buffer's bytes at `offset` into `out` (synchronously; the work queued on the stream is waited for by the caller).
    pub fn read<T: Plain>(&self, offset: usize, out: &mut [T]) -> Result<()> {
        let n = std::mem::size_of_val(out);
        if offset.checked_add(n).is_none_or(|end| end > self.len) {
            return err(format!("a read of {n} bytes at {offset}, past the buffer's {}", self.len));
        }
        in_ctx(self.ctx, || {
            // SAFETY: n of this buffer's bytes (checked above) to n of host memory, in its context; T takes any bytes.
            unsafe { D::d2h(out.as_mut_ptr() as *mut c_void, self.at + offset as u64, n) }
        })
    }

    /// Every byte of the buffer set to `v`, queued on `s` (ordered with the work on it).
    pub fn fill_async(&self, v: u8, s: Stream) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        // SAFETY: the buffer's own bytes.
        unsafe { memset_async(self.at, v, self.len, s) }
    }

    /// The buffer's bytes set to zero, complete when this returns.
    pub fn zero(&self) -> Result<()> {
        self.fill(0)
    }

    /// The buffer's bytes set to `v`, complete when this returns.
    fn fill(&self, v: u8) -> Result<()> {
        if self.at == 0 {
            return Ok(());
        }
        in_ctx(self.ctx, || {
            // SAFETY: the buffer's own bytes (at least the one byte allocated), in its context.
            unsafe { D::memset(self.at, v, self.len.max(1))? };
            settle()
        })
    }
}

/// The legacy stream waited for. `Buf::write`'s copy from pageable memory returns once the data is staged, before it reaches the GPU, and `cuMemsetD8` returns at once; both run
/// on the legacy stream, which a kernel on a `Dev`'s stream (a non-blocking one) is not ordered after.
fn settle() -> Result<()> {
    // (the null stream is the context's legacy stream: these functions are not the per-thread-stream variants)
    D::stream_sync(Stream::DEFAULT)
}

impl Drop for Buf {
    fn drop(&mut self) {
        // (a part's allocation goes with the last of them, as the buffer it is)
        if self.at == 0 || self.whole.is_some() {
            return;
        }
        // (weights another machine may be reading: src/held.rs)
        crate::held::gone(self.ctx, self.at, self.len as u64);
        if self.lent {
            held_add(self.ctx, self.len as u64, true);
            return;
        }
        let free = || {
            // SAFETY: allocated by Buf::new, freed once.
            unsafe { D::free(self.at) }
        };
        // (in its context; where the thread's context cannot be read, as it is)
        let _ = match current_ctx() {
            Ok(_) => in_ctx(self.ctx, free),
            Err(_) => free(),
        };
        held_add(self.ctx, self.len as u64, true);
    }
}

/// Pinned host memory (for async copies), freed when dropped.
pub struct Pinned {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

/// The bytes of pinned host memory the process holds now (`Pinned`): page-locked by the driver, whatever the load mode (/v1/glyd/info's `load.pinned_bytes`).
static PINNED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `PINNED_BYTES`.
pub fn pinned_bytes() -> u64 {
    PINNED_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

impl Pinned {
    fn counted(ptr: *mut c_void, bytes: usize) -> Pinned {
        PINNED_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "dev")]
        if let Some(v) = new_is_filled_with() {
            // SAFETY: the allocation's own bytes, which nothing else has yet.
            unsafe { std::ptr::write_bytes(ptr as *mut u8, v, bytes) };
        }
        Pinned { ptr, bytes }
    }

    pub fn new(bytes: usize) -> Result<Pinned> {
        Ok(Pinned::counted(D::host_alloc(bytes, HostMem::Pinned)?, bytes))
    }

    /// Pinned host memory mapped into the device's address space (CU_MEMHOSTALLOC_DEVICEMAP; with unified addressing a kernel writes it through the same pointer): what a kernel hands the host without a copy.
    pub fn mapped(bytes: usize) -> Result<Pinned> {
        Ok(Pinned::counted(D::host_alloc(bytes, HostMem::Mapped)?, bytes))
    }

    /// Pinned host memory every context takes as pinned (CU_MEMHOSTALLOC_PORTABLE): what two GPUs copy through.
    pub fn portable(bytes: usize) -> Result<Pinned> {
        Ok(Pinned::counted(D::host_alloc(bytes, HostMem::Portable)?, bytes))
    }

    /// Pinned host memory every context takes as pinned and maps (CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP), zeroed: what every GPU's kernels write and read
    /// through the same pointer (unified addressing), whether or not the GPUs reach each other directly.
    pub fn shared(bytes: usize) -> Result<Pinned> {
        let mut p = Pinned::counted(D::host_alloc(bytes, HostMem::Shared)?, bytes);
        p.as_slice_mut::<u8>().fill(0);
        Ok(p)
    }

    pub fn as_slice_mut<T: Plain>(&mut self) -> &mut [T] {
        assert!((self.ptr as usize).is_multiple_of(std::mem::align_of::<T>()), "pinned memory not aligned for the type");
        // SAFETY: the allocation holds bytes / size_of::<T>() elements, aligned (checked; the driver's are page-aligned), and T takes any bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.bytes / std::mem::size_of::<T>()) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        PINNED_BYTES.fetch_sub(self.bytes as u64, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: allocated by Pinned::new, freed once.
        let _ = unsafe { D::host_free(self.ptr) };
    }
}

/// An async copy of plain host data (pinned, or pageable which the driver stages) to the device on `s`.
///
/// # Safety
/// `src` stays valid until the stream has run the copy.
pub unsafe fn copy_h2d_async(dst: u64, src: *const c_void, bytes: usize, s: Stream) -> Result<()> {
    D::h2d_async(dst, src, bytes, s)
}

/// # Safety
/// `dst` stays valid until the stream has run the copy.
pub unsafe fn copy_d2h_async(dst: *mut c_void, src: u64, bytes: usize, s: Stream) -> Result<()> {
    D::d2h_async(dst, src, bytes, s)
}

/// A device-to-device copy on `s`.
///
/// # Safety
/// Two live device ranges of `bytes` that do not overlap, valid until the stream has run the copy.
pub unsafe fn copy_d2d_async(dst: u64, src: u64, bytes: usize, s: Stream) -> Result<()> {
    D::d2d_async(dst, src, bytes, s)
}

/// `bytes` bytes of device memory at `dst` set to `v`, queued on `s` (a whole buffer: `Buf::fill_async`).
///
/// # Safety
/// `dst .. dst + bytes` is device memory the caller may write, and nothing queued reads it before this runs unless it is to see the bytes set.
pub unsafe fn memset_async(dst: u64, v: u8, bytes: usize, s: Stream) -> Result<()> {
    // SAFETY: the caller's device range (its contract).
    unsafe { D::memset_async(dst, v, bytes, s) }
}

// What is watched of every launch, bits of one word, so that a launch with nothing watched costs one atomic load: a development census of the kernels (`kprof_start`,
// `kprof_stop`: each launch timed alone on its stream, by kernel), and the count the profile prints (`count_launches`: src/launches.rs).
static WATCH: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
const W_TIMED: u8 = 1;
const W_COUNTED: u8 = 2;
#[cfg(feature = "dev")]
const W_NAMED: u8 = 4;
thread_local!(static KTIMER: std::cell::OnceCell<Timer> = const { std::cell::OnceCell::new() });

/// By kernel: its name, its launches, their microseconds in all, and the blocks of the last one.
type KTable = std::sync::Mutex<std::collections::HashMap<usize, (String, u64, f64, u32)>>;

fn kprof_table() -> &'static KTable {
    static T: std::sync::OnceLock<KTable> = std::sync::OnceLock::new();
    T.get_or_init(Default::default)
}

/// The name of the kernel that the driver calls `f`, where one of the engine's.
pub(crate) fn kernel_name(f: usize) -> String {
    kprof_table().lock().ok().and_then(|t| t.get(&f).map(|v| v.0.clone())).unwrap_or_default()
}

/// The census begun (counts zeroed); a graph may not be captured while it runs (its launches wait for the stream).
pub fn kprof_start() {
    if let Ok(mut m) = kprof_table().lock() {
        m.values_mut().for_each(|x| (x.1, x.2) = (0, 0.0));
    }
    WATCH.fetch_or(W_TIMED, std::sync::atomic::Ordering::Relaxed);
}

pub fn kprof_on() -> bool {
    WATCH.load(std::sync::atomic::Ordering::Relaxed) & W_TIMED != 0
}

/// Every launch from here on counted (src/launches.rs), those captured into a graph for its replays: called before the graphs are captured (GLYD_PROF=1's first reading).
pub fn count_launches() {
    WATCH.fetch_or(W_COUNTED, std::sync::atomic::Ordering::Relaxed);
}

/// The census ended: (kernel, launches, microseconds in all), the most time first.
pub fn kprof_stop() -> Vec<(String, u64, f64)> {
    WATCH.fetch_and(!W_TIMED, std::sync::atomic::Ordering::Relaxed);
    let mut v: Vec<(String, u64, f64)> =
        kprof_table().lock().map(|m| m.values().filter(|x| x.1 > 0).map(|x| (x.0.clone(), x.1, x.2)).collect()).unwrap_or_default();
    v.sort_by(|a, b| b.2.total_cmp(&a.2));
    v
}

/// The kernels of the census that ended last, and the blocks of each one's last launch (`sumcheck`).
#[cfg(feature = "dev")]
pub fn kprof_blocks() -> Vec<(String, u32)> {
    kprof_table().lock().map(|m| m.values().filter(|x| x.1 > 0).map(|x| (x.0.clone(), x.3)).collect()).unwrap_or_default()
}

#[cfg(feature = "dev")]
thread_local! {
    /// The kernels this thread has launched since `launched_in` began (None: nobody asks).
    static NOTED: std::cell::RefCell<Option<Vec<usize>>> = const { std::cell::RefCell::new(None) };
}

/// What `f` gave, and the names of the kernels it launched from this thread, those captured into a graph too, each once, by name. A call within another's `f`: the outer one's are its launches too.
#[cfg(feature = "dev")]
pub fn launched_in<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    launched_by(f, true)
}

/// `launched_in` of a part of another's `f` whose launches are to be this one's alone.
#[cfg(feature = "dev")]
pub fn launched_apart<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    launched_by(f, false)
}

#[cfg(feature = "dev")]
fn launched_by<R>(f: impl FnOnce() -> R, outer_too: bool) -> (R, Vec<String>) {
    WATCH.fetch_or(W_NAMED, std::sync::atomic::Ordering::Relaxed);
    let outer = NOTED.with(|n| n.borrow_mut().replace(Vec::new()));
    let r = f();
    let noted = NOTED.with(|n| std::mem::replace(&mut *n.borrow_mut(), outer)).unwrap_or_default();
    if outer_too {
        NOTED.with(|n| n.borrow_mut().iter_mut().for_each(|o| o.extend(&noted)));
    }
    let mut names: Vec<String> = kprof_table().lock().map(|t| noted.iter().filter_map(|k| t.get(k).map(|v| v.0.clone())).collect()).unwrap_or_default();
    names.sort();
    names.dedup();
    (r, names)
}

/// An instantiated CUDA graph.
pub struct Graph {
    graph: CuGraph,
    exec: CuGraphExec,
    /// The kernels captured in it (0 where launches are not counted: `count_launches`), which each replay launches.
    kernels: u32,
}

impl Graph {
    /// The captured work queued again on `s`, with the addresses and arguments it was captured with.
    ///
    /// # Safety
    /// Every buffer, table and kernel the capture used is still alive and still holds what the captured work expects there (the graph holds none of them).
    pub unsafe fn launch(&self, s: Stream) -> Result<()> {
        if self.kernels > 0 {
            crate::launches::replayed(self.kernels);
        }
        // SAFETY: an instantiated graph; what it reads and writes is alive (the caller's contract).
        unsafe { D::graph_launch(self.exec, s) }
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: made by capture, destroyed once.
        let _ = unsafe { D::graph_destroy(self.graph, self.exec) };
    }
}

/// A timing event pair on the stream.
pub struct Timer {
    a: CuEvent,
    b: CuEvent,
}

impl Timer {
    pub fn new() -> Result<Timer> {
        Ok(Timer { a: D::event(true)?, b: D::event(true)? })
    }

    pub fn start(&self, s: Stream) -> Result<()> {
        // SAFETY: an event of this timer.
        unsafe { D::record(self.a, s) }
    }

    /// Milliseconds from `start` to now on the stream.
    pub fn stop(&self, s: Stream) -> Result<f32> {
        // SAFETY: events of this timer.
        unsafe {
            D::record(self.b, s)?;
            D::event_sync(self.b)?;
            D::elapsed(self.a, self.b)
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        // SAFETY: made in new, destroyed once.
        unsafe {
            let _ = D::event_destroy(self.a);
            let _ = D::event_destroy(self.b);
        }
    }
}

/// Whether GPU `a` can read and write GPU `b`'s memory directly (peer access; `Dev::reach_peer` turns it on). False where the driver cannot say.
pub fn can_reach(a: i32, b: i32) -> bool {
    D::can_access_peer(a, b).unwrap_or(false)
}

/// How GPU `a` meets GPU `b`, by the driver's word: whether it reads and writes the other's memory directly, and whether a link between the two GPUs carries
/// that (NVLink, xGMI) rather than PCIe. False where the driver cannot say.
pub fn pair_kind(a: i32, b: i32) -> (bool, bool) {
    let direct = can_reach(a, b);
    (direct, direct && D::device(a).and_then(|a| D::peer_atomics(a, D::device(b)?)).unwrap_or(false))
}

/// The memory free on GPU `ordinal` as `nvidia-smi` reads it, which makes no context on the GPU (one takes memory of its own, and the driver says what is free only
/// in one); None where there is no `nvidia-smi` (an AMD GPU's computer) or it does not say.
fn free_said(ordinal: i32) -> Option<u64> {
    let id = format!("--id={}", pci_address(ordinal)?);
    let args = [id.as_str(), "--query-gpu=memory.free", "--format=csv,noheader,nounits"];
    let o = crate::ops::beside("nvidia-smi").args(args).stderr(std::process::Stdio::null()).output().ok()?;
    o.status.success().then(|| crate::service::parse_free_mib(&String::from_utf8_lossy(&o.stdout))).flatten()
}

/// Whether the error `e` of making a context on a GPU with `free` bytes free (None: not known) is of its memory: the driver says so, or there is less free than
/// `CONTEXT_ROOM`, where it may answer with another status (an L4 with 10 MiB free: 210, a resource already acquired).
fn full(e: &crate::ffi::Error, free: Option<u64>) -> bool {
    e.out_of_memory() || free.is_some_and(|f| f < CONTEXT_ROOM)
}

/// Less memory free than this may be too little for a context: an L4 gave one with 200 MiB free and none with 100.
const CONTEXT_ROOM: u64 = 200 << 20;

/// The error of a GPU that is there and has too little memory free for a context, for which the driver gave `e`: the GPU found, and how much of its memory is free
/// where that is known. It is an error of memory whatever the driver's status.
fn no_room(ordinal: i32, name: &str, total: Option<u64>, free: Option<u64>, e: &crate::ffi::Error) -> crate::ffi::Error {
    let name = if name.is_empty() { format!("GPU {ordinal}") } else { format!("GPU {ordinal} ({name})") };
    let of = total.map_or("its memory".into(), |t| format!("its {} of memory", crate::ui::gib(t)));
    let free = match free {
        Some(f) => format!("{} MiB of {of} is free", f >> 20),
        None => format!("almost none of {of} is free"),
    };
    crate::ffi::Error::of(crate::ffi::Kind::OutOfMemory, format!("{name} was found, but {free}, too little to start on it: {}", e.msg))
}

/// GPU `ordinal`'s PCI address as Linux's sysfs writes it (`0000:01:00.0`); None where the driver does not say.
pub fn pci_address(ordinal: i32) -> Option<String> {
    crate::topology::address(&D::pci_address(D::device(ordinal).ok()?).ok()?)
}

/// The rate of copies from GPU `a` to GPU `b`, bytes a second, measured now (64 MiB, 4 passes after one more): directly where they reach each other (`direct`),
/// else through the computer's pinned memory, one half after the other, as two stages of a model hand their rows over. In contexts of its own, destroyed after.
pub fn pair_rate(a: i32, b: i32, direct: bool) -> Result<f64> {
    const BYTES: usize = 64 << 20;
    const PASSES: usize = 4;
    keeping_context(|| {
        let (from, to) = (Dev::new_own(a)?, Dev::new_own(b)?);
        let rate = (|| {
            to.make_current()?;
            let dst = Buf::zeroed(BYTES)?;
            from.make_current()?;
            let src = Buf::zeroed(BYTES)?;
            let host = if direct {
                // SAFETY: the other GPU's context, which this call made and holds to its end.
                unsafe { D::enable_peer(to.ctx)? };
                None
            } else {
                Some(Pinned::new(BYTES)?)
            };
            let pass = || -> Result<()> {
                from.make_current()?;
                match &host {
                    // SAFETY: two live buffers of BYTES on GPUs that reach each other, waited for below.
                    None => unsafe { copy_d2d_async(dst.ptr, src.ptr, BYTES, from.stream)? },
                    // SAFETY: live buffers of BYTES; the stream is waited for before the host's bytes are read.
                    Some(h) => unsafe { copy_d2h_async(h.ptr, src.ptr, BYTES, from.stream)? },
                }
                from.sync()?;
                if let Some(h) = &host {
                    to.make_current()?;
                    // SAFETY: live buffers of BYTES, waited for below.
                    unsafe { copy_h2d_async(dst.ptr, h.ptr, BYTES, to.stream)? };
                    to.sync()?;
                }
                Ok(())
            };
            pass()?;
            let t0 = std::time::Instant::now();
            for _ in 0..PASSES {
                pass()?;
            }
            Ok((BYTES * PASSES) as f64 / t0.elapsed().as_secs_f64())
        })();
        from.let_go()?;
        to.let_go()?;
        rate
    })
}

/// The calling thread works on GPU `ordinal` from now on, in its primary context (the one `Dev::new` retains for the process): a thread of the engine's that copies
/// for it (the expert stores' copy threads).
pub fn bind_thread(ordinal: i32) -> Result<()> {
    // (the device's primary context, which the engine retains for the process)
    let ctx = D::primary_ctx(D::device(ordinal)?)?;
    // SAFETY: the context just retained.
    unsafe { D::set_current(ctx) }
}

/// Host memory `[ptr, ptr + bytes)` (page-aligned) registered with the driver, so that copies from it go at the link's speed without a pinned copy (`flags`: the driver's
/// CU_MEMHOSTREGISTER flags; 8 for a file's pages, read only).
///
/// # Safety
/// The range is the caller's, stays mapped until `unregister_host`, and is registered once.
pub unsafe fn register_host(ptr: *mut c_void, bytes: usize, flags: u32) -> Result<()> {
    // SAFETY: as the caller promises.
    unsafe { D::host_register(ptr, bytes, flags) }
}

/// The registration of `register_host` at `ptr` undone.
///
/// # Safety
/// `ptr` was registered, and no copy from it is still queued.
pub unsafe fn unregister_host(ptr: *mut c_void) -> Result<()> {
    // SAFETY: as the caller promises.
    unsafe { D::host_unregister(ptr) }
}

/// An event: a timing one (`new`), or one that only orders work (`untimed`, which the driver records more cheaply).
pub struct Ev(CuEvent);

impl Ev {
    pub fn new() -> Result<Ev> {
        Ok(Ev(D::event(true)?))
    }

    /// An event with no timing (CU_EVENT_DISABLE_TIMING): for ordering work between streams and threads.
    pub fn untimed() -> Result<Ev> {
        Ok(Ev(D::event(false)?))
    }

    pub fn record(&self, s: Stream) -> Result<()> {
        // SAFETY: an event of this wrapper.
        unsafe { D::record(self.0, s) }
    }

    /// The event recorded as a node of the graph being captured on `s` (CU_EVENT_RECORD_EXTERNAL), which a replay records again: its time can be read after the replay (outside a capture the driver refuses it: CUDA_ERROR_ILLEGAL_STATE).
    pub fn record_in_graph(&self, s: Stream) -> Result<()> {
        // SAFETY: an event of this wrapper.
        unsafe { D::record_in_graph(self.0, s) }
    }

    /// Work queued on `s` from now on waits for the work this event was recorded after (a no-op for an event not recorded yet).
    pub fn wait(&self, s: Stream) -> Result<()> {
        // SAFETY: an event of this wrapper and a stream of the caller's.
        unsafe { D::wait_event(s, self.0) }
    }

    /// The calling thread waits until the work this event was recorded after has run (the engine's stream may have more queued after it).
    pub fn wait_host(&self) -> Result<()> {
        // SAFETY: an event of this wrapper.
        unsafe { D::event_sync(self.0) }
    }

    /// Whether the work this event was recorded after has run (an event not recorded yet has).
    pub fn done(&self) -> Result<bool> {
        // SAFETY: an event of this wrapper.
        unsafe { D::event_done(self.0) }
    }

    /// Milliseconds from `earlier` to this event (both recorded and complete).
    pub fn since(&self, earlier: &Ev) -> Result<f32> {
        // SAFETY: events of this wrapper.
        unsafe {
            D::event_sync(self.0)?;
            D::elapsed(earlier.0, self.0)
        }
    }

    /// Milliseconds from this event to `later` (`since`, as the profile reads them).
    pub fn ms_to(&self, later: &Ev) -> Result<f64> {
        Ok(later.since(self)? as f64)
    }
}

/// A handle to an event that another thread may record or make a stream wait for. Made only by `Ev::as_ref`, whose caller promises that the event outlives every use.
#[derive(Clone, Copy)]
pub struct EvRef(usize);

impl EvRef {
    pub fn record(&self, s: Stream) -> Result<()> {
        // SAFETY: the handle of an event that is alive (the caller keeps it so).
        unsafe { D::record(self.0 as CuEvent, s) }
    }

    pub fn wait(&self, s: Stream) -> Result<()> {
        // SAFETY: as above.
        unsafe { D::wait_event(s, self.0 as CuEvent) }
    }

    /// The calling thread waits until the work the event was last recorded after has run (a no-op for an event not recorded yet).
    pub fn wait_host(&self) -> Result<()> {
        // SAFETY: as above.
        unsafe { D::event_sync(self.0 as CuEvent) }
    }
}

impl Ev {
    /// A handle for another thread to record the event with, or to wait on (see `EvRef`).
    ///
    /// # Safety
    /// The event outlives every use of the handle and of its copies.
    pub unsafe fn as_ref(&self) -> EvRef {
        EvRef(self.0 as usize)
    }
}

impl Drop for Ev {
    fn drop(&mut self) {
        // SAFETY: made in new, destroyed once.
        let _ = unsafe { D::event_destroy(self.0) };
    }
}

/// Streams that sides gave back, by context (R15, #236). A `Stream` is a plain handle that can be copied, so a side's stream is never destroyed: one that a side's
/// copy outlived would be a handle the driver may give to anything. A side's stream goes back here when the side is dropped, idle, and the next side of that context
/// takes it; the streams made are as many as the most sides alive at once.
struct Spare(Vec<(usize, usize)>);

impl Spare {
    /// A stream context `ctx`'s sides gave back, the latest first.
    fn take(&mut self, ctx: usize) -> Option<usize> {
        let i = self.0.iter().rposition(|&(c, _)| c == ctx)?;
        Some(self.0.remove(i).1)
    }

    fn give(&mut self, ctx: usize, stream: usize) {
        self.0.push((ctx, stream));
    }
}

static SPARE: std::sync::Mutex<Spare> = std::sync::Mutex::new(Spare(Vec::new()));

/// Streams sides made (never destroyed: `Spare`), for `bufcheck`.
static SIDES_MADE: AtomicU64 = AtomicU64::new(0);

/// A second stream on the engine's device (non-blocking, as the engine's own), for work that runs beside the engine's: the expert cache's copies. Ordered against the engine's stream by events only.
pub struct Side {
    pub stream: Stream,
    /// The context it is in, whose sides take it when this one is dropped.
    ctx: usize,
}

impl Side {
    /// A side in the thread's current context: one a dropped side of it gave back, else a new stream.
    pub fn new() -> Result<Side> {
        let ctx = current_ctx()?;
        if let Some(s) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(ctx) {
            return Ok(Side { stream: Stream(s as *mut c_void), ctx });
        }
        let s = D::stream()?;
        SIDES_MADE.fetch_add(1, Relaxed);
        Ok(Side { stream: s, ctx })
    }

    pub fn sync(&self) -> Result<()> {
        D::stream_sync(self.stream)
    }
}

/// `out.len()` bytes of context `ctx` at `src` read into `out` beside what the engine runs: on a stream of their own, from any thread.
///
/// # Safety
/// The bytes are allocated in that context and stay so until this returns.
pub unsafe fn read_beside(ctx: usize, src: u64, out: &mut [u8]) -> Result<()> {
    in_ctx(ctx, || {
        let side = Side::new()?;
        // SAFETY: the caller's: `out.len()` bytes at `src`; `out` is written until the stream is waited for, here.
        let copied = unsafe { copy_d2h_async(out.as_mut_ptr() as *mut c_void, src, out.len(), side.stream) };
        copied.and(side.sync())
    })
}

impl Drop for Side {
    fn drop(&mut self) {
        // (its work finished, in its own context, before another side takes it; a stream whose work failed is kept back: the next side would find the error)
        if in_ctx(self.ctx, || self.sync()).is_ok() {
            SPARE.lock().unwrap_or_else(|e| e.into_inner()).give(self.ctx, self.stream.0 as usize);
        }
    }
}

/// `bufcheck` (R1a: a buffer belongs to its context): two contexts on GPU 0, its primary one and one of its own (as the split's check on one GPU makes). A buffer of the
/// second is written, read, zeroed and freed while the first is current, and the other way round: each does it in its own context, the thread's context is the same
/// after, and the GPU's free memory comes back when the buffer goes (it was freed, not lost). A look at the GPU (`Dev::probe`, as a report or the planner makes
/// one after a load) and a Dev's free memory leave the thread's context the one current before, as an engine on another GPU needs of the thread it runs on.
#[cfg(feature = "dev")]
pub fn buf_check() -> Result<()> {
    let a = Dev::new(0)?;
    let b = Dev::new_own(0)?;
    let ctx = |d: &Dev| d.ctx as usize;
    let mut fails = 0;
    let mut say = |ok: bool, what: String| {
        println!("{} {what}", if ok { "PASS" } else { "FAIL" });
        fails += !ok as usize;
    };
    const MB: usize = 256 << 20;
    for (made, other, name) in [(&b, &a, "a context of its own"), (&a, &b, "the primary context")] {
        made.make_current()?;
        let before = made.mem_info()?.0;
        let buf = Buf::new(MB)?;
        let pattern: Vec<u32> = (0..1024u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        other.make_current()?;
        buf.write(4096, &pattern)?;
        let mut back = vec![0u32; 1024];
        buf.read(4096, &mut back)?;
        say(
            back == pattern && current_ctx()? == ctx(other),
            format!("a buffer of {name}, written and read while the other is current: the bytes back, the thread's context the same"),
        );
        buf.zero()?;
        buf.read(4096, &mut back)?;
        say(back.iter().all(|&x| x == 0), "the same buffer zeroed while the other is current".to_string());
        let held = other.mem_info()?.0;
        let (mine, theirs) = (held_in(ctx(made)).unwrap_or(0), held_in(ctx(other)).unwrap_or(0));
        drop(buf);
        let after = other.mem_info()?.0;
        say(
            current_ctx()? == ctx(other) && after >= held + MB / 2 && after + MB / 2 >= before,
            format!("the same buffer freed while the other is current: {} MB came back, the thread's context the same", (after.saturating_sub(held)) >> 20),
        );
        let (mine_after, theirs_after) = (held_in(ctx(made)).unwrap_or(0), held_in(ctx(other)).unwrap_or(0));
        say(
            mine >= MB as u64 && mine.saturating_sub(mine_after) == MB as u64 && theirs == theirs_after,
            format!(
                "its bytes counted in {name}'s figures, not the other's: {} MB there while it was held, {} MB fewer after",
                mine >> 20,
                mine.saturating_sub(mine_after) >> 20
            ),
        );
    }
    drop(Buf::none());
    say(true, "a buffer of no bytes dropped".to_string());
    // (a look made the GPU's primary context current, and an engine in another context then launched that one's kernels: a model on GPU 1 of two, 2026-11-26)
    b.make_current()?;
    let seen = Dev::probe(0)?;
    say(current_ctx()? == ctx(&b), format!("a look at GPU 0 ({}) while another context is current: the thread's context the same after", seen.name));
    let mine = a.mem_info()?;
    say(
        current_ctx()? == ctx(&b) && mine.1 == seen.total as usize,
        "a Dev's free memory read while another context is current: its GPU's, the thread's context the same".to_string(),
    );
    // (a rate measured left its module and stream in the GPU's context: `fit` read the free memory before it measured, `run` and `serve` after, 39.1 and
    // 39.0 GiB of an A100's in their plans)
    // (up to four times: what a rate leaves behind it leaves each time, and a desktop's program that takes memory as one is measured takes it once: 24 MiB,
    // a browser started three seconds before, on the project's RTX 4080 SUPER on 2026-12-21)
    let (mut before, mut after) = (0, 0);
    for _ in 0..4 {
        before = Dev::probe(0)?.free;
        crate::costs::probe_rates(0)?;
        after = Dev::probe(0)?.free;
        if after >= before {
            break;
        }
    }
    // (no less free after: the GPU is not this check's alone on a desktop, and another program giving memory back while the rate was measured read as a
    // failure, 2 MiB MORE free after, on the project's RTX 4080 SUPER on 2026-11-28)
    say(
        after >= before && current_ctx()? == ctx(&b),
        format!("a rate measured on the GPU leaves no less of its memory free: {before} bytes free before, {after} after; the thread's context the same"),
    );
    a.make_current()?;
    // a side's stream, copied, outlives the side as a stream: an event records on it, and the next side of the context takes it; a hundred sides one after
    // another make no stream past the first
    let made = SIDES_MADE.load(Relaxed);
    let side = Side::new()?;
    let kept = side.stream;
    drop(side);
    let ev = Ev::new()?;
    let recorded = ev.record(kept).and_then(|_| ev.wait_host()).is_ok();
    let again = Side::new()?;
    say(recorded && again.stream == kept, "a side's stream, its copy kept past the side, is still a stream, and the next side takes it".to_string());
    drop(again);
    for _ in 0..100 {
        drop(Side::new()?);
    }
    let extra = SIDES_MADE.load(Relaxed) - made;
    say(extra <= 1, format!("a hundred sides one after another: {extra} streams made"));
    if fails > 0 {
        return err(format!("bufcheck: {fails} failed"));
    }
    println!("bufcheck: PASS");
    Ok(())
}

#[cfg(test)]
mod probe_tests {
    #[test]
    fn wddm_is_a_windows_gpu_that_is_not_in_the_tcc_mode() {
        use super::wddm_from;
        assert!(wddm_from(true, Some(0)));
        assert!(!wddm_from(true, Some(1)), "TCC is not WDDM");
        assert!(!wddm_from(true, None), "the driver did not say");
        assert!(!wddm_from(false, Some(0)), "Linux reports 0 and has no WDDM");
    }

    #[test]
    fn discovery_gives_up_on_a_driver_that_stalls() {
        use super::{probe_timeout, within};
        assert_eq!(within(5, || 7), Some(7));
        assert_eq!(within(1, || std::thread::sleep(std::time::Duration::from_secs(3))), None);
        assert_eq!((probe_timeout(None, true), probe_timeout(None, false)), (30, 0));
        assert_eq!((probe_timeout(Some("5"), false), probe_timeout(Some(" 0 "), true), probe_timeout(Some("x"), true)), (5, 0, 30));
    }
}

/// Waits for the work queued on stream `s` (a Dev's, or a wrapper's) to finish.
pub fn sync_stream(s: Stream) -> Result<()> {
    D::stream_sync(s)
}

#[cfg(test)]
mod tests {
    /// A GPU whose memory another program holds is said to be there, with what is free on it, and stays an error of memory (not of a computer with no GPU).
    #[test]
    fn a_full_gpu_is_found_and_its_free_memory_said() {
        let e = crate::ffi::cu("cuDevicePrimaryCtxRetain", 2).unwrap_err();
        let full = super::no_room(0, "NVIDIA L4", Some(23034 << 20), Some(84 << 20), &e);
        assert!(full.msg.starts_with("GPU 0 (NVIDIA L4) was found, but 84 MiB of its 22.5 GiB of memory is free, too little to start on it: "), "{}", full.msg);
        assert!(full.out_of_memory() && !full.no_gpu() && full.status() == Some(2) && full.msg.ends_with(&e.msg));
        // (another status with next to nothing free is of the memory too; with memory free, or where that is not known, it is what the driver says)
        let other = crate::ffi::cu("cuDevicePrimaryCtxRetain", 210).unwrap_err();
        let told = [(&other, Some(10 << 20)), (&other, Some(8 << 30)), (&other, None), (&e, None)].map(|(e, free)| super::full(e, free));
        assert_eq!(told, [true, false, false, true]);
        let full = super::no_room(0, "NVIDIA L4", Some(23034 << 20), Some(10 << 20), &other);
        assert!(full.out_of_memory() && full.msg.contains("but 10 MiB of its 22.5 GiB of memory is free") && full.msg.ends_with("(210)"), "{}", full.msg);
        let unsaid = super::no_room(1, "", None, None, &e);
        assert!(unsaid.msg.starts_with("GPU 1 was found, but almost none of its memory is free, "), "{}", unsaid.msg);
    }

    /// The parts of one allocation lie one after another, each at a multiple of what the driver aligns an allocation to, and none reaches into the next.
    #[test]
    fn parts_of_one_allocation_do_not_overlap() {
        let bytes = [3 << 20, 60_000, 4, 256, 1];
        let (at, all) = super::part_places(&bytes);
        assert!(at.iter().all(|a| a % super::PART_ALIGN == 0));
        assert!(at.iter().zip(&bytes).zip(at.iter().skip(1).chain([&all])).all(|((a, b), next)| a + b <= *next && next - (a + b) < super::PART_ALIGN));
        assert_eq!(super::part_places(&[]), (vec![], 0));
    }

    /// `--devices` holds a command to the GPUs it names (#257: each replica of a model on its own GPU): the others are let go, a model that one GPU
    /// holds is planned on a named one, and a number the driver does not show is refused in words.
    #[test]
    fn a_command_is_held_to_the_gpus_it_names() {
        use super::{Dev, Gpu};
        let gpu =
            |ordinal: i32, free: u64| Gpu { name: "A10G".into(), cc: (8, 6), sms: 80, total: 24 << 30, free, driver: 13000, count: 4, ordinal, shares: None };
        // (GPU 3 has the most room: a command that names GPU 1 is given GPU 1 alone)
        let all = || vec![gpu(0, 10 << 30), gpu(1, 20 << 30), gpu(2, 20 << 30), gpu(3, 23 << 30)];
        let let_go = std::cell::RefCell::new(Vec::new());
        let got = Dev::named(all(), &[1], |d| let_go.borrow_mut().push(d)).unwrap();
        assert_eq!((got.iter().map(|g| g.ordinal).collect::<Vec<_>>(), let_go.borrow().clone()), (vec![1], vec![0, 2, 3]));
        let two = Dev::named(all(), &[2, 0], |_| {}).unwrap();
        assert_eq!(two.iter().map(|g| g.ordinal).collect::<Vec<_>>(), [0, 2]);
        let e = Dev::named(all(), &[1, 7], |_| panic!("nothing is let go where the list is refused")).unwrap_err();
        assert!(e.msg.contains("--devices names GPU 7: the driver shows GPU 0, 1, 2, 3"), "{}", e.msg);
    }

    /// A context's sides take back its own streams alone, the latest first.
    #[test]
    fn a_context_takes_its_own_spare_streams() {
        let mut sp = super::Spare(Vec::new());
        sp.give(1, 10);
        sp.give(2, 20);
        sp.give(1, 11);
        assert_eq!(sp.take(3), None);
        assert_eq!(sp.take(1), Some(11));
        assert_eq!(sp.take(2), Some(20));
        assert_eq!(sp.take(1), Some(10));
        assert_eq!(sp.take(1), None);
    }
}
