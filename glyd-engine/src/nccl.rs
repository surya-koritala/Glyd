//! NVIDIA's NCCL (AMD's RCCL in an AMD build) as what the GPUs that share every layer gather each other's slices with (src/dynamic/tp.rs), where
//! `--collectives nccl` asks for it: opened at run time, from the computer's own copy of it (glyd ships none, and runs without it).
//!
//! The engine's own gathers (kernels/tp.cu) stay the default. NCCL picks the way between two GPUs itself, so it also serves pairs that do not write each other's
//! memory directly.
//!
//! A group of GPUs has a communicator a stream it gathers on. The first GPU's thread makes each one's id (`ids`), the others are given them through the group
//! (`tp::Group`), and every thread then joins at once (`Communicator::join` returns when all have).

use crate::args::Args;
use crate::ffi::{err, Error, Kind, NcclApi, NcclId, Result, Stream};
use crate::ui::Refusal;
use std::ffi::{c_int, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, OnceLock};

/// NCCL's name for bytes (nccl.h, ncclUint8).
const BYTES: c_int = 1;

/// What a group's two communicators take of each GPU's memory: 0.17 GiB with NCCL 2.32, on 2 GPUs as on 4.
pub const GPU_BYTES: u64 = 192 << 20;

/// The time a decode step of `layers` layers across `n` GPUs gathers, in seconds: about four gathers a layer (the attention's two, the feed-forward's two) and
/// the head's, each 12 us on 2 GPUs and 20 us on 4 (`tpgather`, 9 KB a GPU, L40S cards that do not reach each other), taken to grow as evenly past them.
pub fn step_s(layers: usize, n: usize) -> f64 {
    (4 * layers + 1) as f64 * (4 + 4 * n) as f64 * 1e-6
}

/// Whether the command that loads a model gave `--collectives nccl` (`ask`).
static ASKED: AtomicBool = AtomicBool::new(false);

pub fn asked() -> bool {
    ASKED.load(Ordering::Relaxed)
}

/// Whether a command line's `--collectives own|nccl` says NCCL: what the plan goes by, on this computer or for another.
pub fn wanted(a: &Args) -> std::result::Result<bool, Refusal> {
    match a.flag("collectives") {
        // (a group over several machines gathers with NCCL alone: src/dynamic/span/)
        None if crate::dynamic::span::wanted(a) => Ok(true),
        None | Some("own") => Ok(false),
        Some("nccl") => Ok(true),
        Some(v) => Err(Refusal::new(format!("--collectives {v}: own or nccl"), "")),
    }
}

/// The same of a command that loads a model, for the groups it makes: refused where it asks for a NCCL this computer does not have.
pub fn ask(a: &Args) -> std::result::Result<(), Refusal> {
    let nccl = wanted(a)?;
    if let (true, Err(e)) = (nccl, lib()) {
        let (name, package) = (crate::vendor::here().nccl_name, crate::vendor::here().nccl_package);
        if crate::dynamic::span::wanted(a) {
            return Err(Refusal::new(
                format!("a group of machines gathers with {name}, which is not on this computer ({})", e.msg),
                format!("Install it where the loader finds it ({package}), the same version on every machine"),
            ));
        }
        return Err(Refusal::new(
            format!("--collectives nccl: {name} is not on this computer ({})", e.msg),
            format!("Install it where the loader finds it ({package}), or leave --collectives out: glyd's own gathers need nothing installed"),
        ));
    }
    ASKED.store(nccl, Ordering::Relaxed);
    Ok(())
}

/// The library as it was opened: its functions, the file and its version (2.27.3).
pub struct Nccl {
    api: NcclApi,
    pub path: String,
    pub version: String,
}

/// The computer's NCCL, opened once.
pub fn lib() -> Result<&'static Nccl> {
    static LIB: OnceLock<std::result::Result<Nccl, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        let (api, path) = crate::ffi::nccl()?;
        let mut v = 0;
        // SAFETY: a host out-pointer.
        let r = unsafe { (api.ncclGetVersion)(&mut v) };
        if r != 0 {
            return Err(format!("{path}: ncclGetVersion: status {r}"));
        }
        Ok(Nccl { api, path, version: version(v) })
    })
    .as_ref()
    .map_err(|e| Error(e.clone()))
}

/// ncclGetVersion's number in words: 22703 is 2.27.3.
fn version(v: c_int) -> String {
    format!("{}.{}.{}", v / 10_000, v / 100 % 100, v % 100)
}

impl Nccl {
    fn ok(&self, call: &str, r: c_int) -> Result<()> {
        if r == 0 {
            return Ok(());
        }
        // SAFETY: a static NUL-terminated text of the library's.
        let what = unsafe {
            let p = (self.api.ncclGetErrorString)(r);
            if p.is_null() {
                "an unknown error".into()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        err(format!("NCCL {}: {call}: {what} (status {r}; NCCL_DEBUG=INFO in the environment has it say more)", self.version))
    }

    /// The id of a communicator to be made: every GPU of the group joins with the same one.
    pub fn id(&self) -> Result<NcclId> {
        let mut id = NcclId([0; 128]);
        // SAFETY: a host out-pointer to 128 bytes, which NCCL fills.
        self.ok("ncclGetUniqueId", unsafe { (self.api.ncclGetUniqueId)(&mut id) })?;
        Ok(id)
    }
}

/// This thread's GPU among the `n` of a group, as NCCL holds it.
pub struct Communicator {
    lib: &'static Nccl,
    comm: Arc<Handle>,
}

/// A communicator's handle, null once it is let go or stopped: another thread stops it (`stop`) where the group's GPU that this one waits for has failed, as
/// NCCL itself waits for as long as it takes.
pub struct Handle(AtomicPtr<c_void>);

impl Handle {
    /// The gathers that wait in it end, and every later one is an error.
    pub fn stop(&self) {
        let comm = self.0.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if let (false, Ok(lib)) = (comm.is_null(), lib()) {
            // SAFETY: a communicator `join` made, taken out of its handle here, so neither stopped nor let go again; NCCL allows it of any thread.
            unsafe { (lib.api.ncclCommAbort)(comm) };
        }
    }

    fn get(&self) -> Result<*mut c_void> {
        let comm = self.0.load(Ordering::Acquire);
        if comm.is_null() {
            // (nothing the group is asked from here on works: the kind of error after which a model is loaded again, as after a kernel's trap)
            return Err(Error::of(Kind::Device { status: 719, sticky: true }, "the GPUs' NCCL communicator was stopped: a GPU of the group failed (719)"));
        }
        Ok(comm)
    }
}

impl Communicator {
    /// The GPU current on this thread joins the `n` GPUs of the communicator `id` as `rank`: returns when all have.
    pub fn join(id: NcclId, n: usize, rank: usize) -> Result<Communicator> {
        let lib = lib()?;
        let mut comm = std::ptr::null_mut();
        // SAFETY: a host out-pointer; the id is one `Nccl::id` made; the GPU's primary context is current (dev.rs).
        lib.ok("ncclCommInitRank", unsafe { (lib.api.ncclCommInitRank)(&mut comm, n as c_int, id, rank as c_int) })?;
        Ok(Communicator { lib, comm: Arc::new(Handle(AtomicPtr::new(comm))) })
    }

    /// The handle another thread may stop it by.
    pub fn handle(&self) -> Arc<Handle> {
        self.comm.clone()
    }

    /// `y` of every GPU's `bytes` at `x`, one after another in the GPUs' order, on stream `s`.
    ///
    /// # Safety
    /// x (`bytes`) and y (`n` times as many) are live buffers on this GPU, valid until the stream has run the gather; every GPU of the group makes the same
    /// calls in the same order.
    pub unsafe fn all_gather(&self, s: Stream, x: u64, y: u64, bytes: usize) -> Result<()> {
        crate::device::queued_by_a_library();
        // SAFETY: the caller's buffers (its contract).
        let r = unsafe { (self.lib.api.ncclAllGather)(x as *const c_void, y as *mut c_void, bytes, BYTES, self.comm.get()?, s) };
        self.lib.ok("ncclAllGather", r)
    }

    /// What went wrong in a call the stream ran since (a GPU of the group that is gone), if anything did.
    pub fn failed(&self) -> Result<()> {
        let mut what = 0;
        // SAFETY: a host out-pointer.
        self.lib.ok("ncclCommGetAsyncError", unsafe { (self.lib.api.ncclCommGetAsyncError)(self.comm.get()?, &mut what) })?;
        self.lib.ok("a gather", what)
    }
}

impl Drop for Communicator {
    fn drop(&mut self) {
        let comm = self.comm.0.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !comm.is_null() {
            // SAFETY: the communicator `join` made, let go once (its handle is null from here on), on the thread that made it.
            unsafe { (self.lib.api.ncclCommDestroy)(comm) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_is_read_as_nccl_numbers_it() {
        assert_eq!((version(22703), version(21005)), ("2.27.3".to_string(), "2.10.5".to_string()));
    }

    /// `--collectives` is one of two words, and nccl is refused, with what to install, where the computer has none.
    #[test]
    fn collectives_are_glyds_own_or_nccls() {
        let args = |v: &str| Args::from(["serve", "x/y", "--collectives", v].map(String::from));
        assert!(ask(&args("own")).is_ok() && !asked());
        assert!(ask(&args("mpi")).unwrap_err().what.contains("own or nccl"));
        if lib().is_err() {
            let r = ask(&args("nccl")).unwrap_err();
            assert!(r.what.contains("NCCL is not on this computer") && r.fix.contains("libnccl2") && !asked(), "{} {}", r.what, r.fix);
        }
    }
}
