//! A file mapped read-only into memory: its pages are the system's page cache's, not pinned, and given back under memory pressure (the expert cache's host tier for a directory that does not fit in the memory the
//! computer can spare; src/offload.rs `HostMem`).

use crate::ffi::{err, Error, Result};
use glyd_gpu::safetensors;
use std::collections::HashMap;
use std::ffi::c_void;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The files mapped so far, one mapping each (`Mapping::tensor`).
pub type Maps = HashMap<PathBuf, Arc<Mapping>>;

#[cfg(unix)]
extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 2;
#[cfg(unix)]
const MADV_RANDOM: i32 = 1;
#[cfg(unix)]
const MADV_WILLNEED: i32 = 3;

/// The parts of files the host reads while a model is served (`Mapping::serves`), of the mappings alive: what `Mapping::drop_cache` leaves in the page cache.
static SERVED: Mutex<Vec<Served>> = Mutex::new(Vec::new());

/// A part of a file read through a mapping while a model is served: the file (`file_id`), the mapping's address, the part's offset and its bytes.
struct Served {
    file: (u64, u64),
    map: usize,
    at: u64,
    len: u64,
}

fn served() -> std::sync::MutexGuard<'static, Vec<Served>> {
    SERVED.lock().unwrap_or_else(|e| e.into_inner())
}

/// What names an open file whatever path led to it (a release's files in the Hub's cache are links): its device and its number there. None on a system that takes
/// no advice about its page cache, where nothing is dropped.
fn file_id(f: &std::fs::File) -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        f.metadata().ok().map(|m| (m.dev(), m.ino()))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = f;
        None
    }
}

/// An open file read only where its bytes are in memory (Linux's preadv2 with RWF_NOWAIT), as long as its file system takes such reads.
struct Now {
    #[cfg(target_os = "linux")]
    file: std::fs::File,
    #[cfg(target_os = "linux")]
    refused: std::sync::atomic::AtomicBool,
}

impl Now {
    #[cfg(target_os = "linux")]
    fn open(path: &Path) -> Option<Now> {
        let file = std::fs::File::open(path).ok()?;
        // (a read that does not wait still has the system fetch what is missing, and without this advice its neighbours with it: a table's rows would fill the
        // memory with rows no one asked for)
        // SAFETY: an open descriptor; an advice changes no byte.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        Some(Now { file, refused: Default::default() })
    }

    #[cfg(not(target_os = "linux"))]
    fn open(_path: &Path) -> Option<Now> {
        None
    }

    #[cfg(target_os = "linux")]
    fn read(&self, offset: usize, out: &mut [u8], wait: bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.refused.load(Relaxed) {
            return false;
        }
        let v = libc::iovec { iov_base: out.as_mut_ptr() as *mut c_void, iov_len: out.len() };
        // (by its number: not every C library the engine is built against has the call)
        // SAFETY: an open descriptor and one buffer of its length, written by the system for the call's time; the offset in the call's low word (64-bit systems).
        let n = unsafe {
            libc::syscall(libc::SYS_preadv2, self.file.as_raw_fd(), &v as *const libc::iovec, 1usize, offset, 0usize, if wait { 0 } else { libc::RWF_NOWAIT })
        };
        if n < 0 && !wait && !matches!(std::io::Error::last_os_error().raw_os_error(), Some(libc::EAGAIN | libc::EINTR)) {
            // (EOPNOTSUPP from a file system without such reads, ENOSYS from a system without the call: not asked again)
            self.refused.store(true, Relaxed);
        }
        // (fewer bytes than asked for: the rest is on a page that is not in memory)
        n == out.len() as i64
    }

    #[cfg(not(target_os = "linux"))]
    fn read(&self, _offset: usize, _out: &mut [u8], _wait: bool) -> bool {
        false
    }
}

/// The parts of a file of `len` bytes outside `parts` (offset, bytes), in order: none is empty.
fn outside(len: u64, mut parts: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    parts.sort_unstable();
    let (mut out, mut at) = (Vec::new(), 0u64);
    for (from, n) in parts.into_iter().chain([(len, 0)]) {
        if from > at {
            out.push((at, from - at));
        }
        at = at.max(from + n);
    }
    out
}

/// A file's bytes at an address, unmapped when dropped; or bytes of pinned host memory (`Mapping::pinned`: a copy the GPU's copies read by DMA), freed when dropped; or a
/// tensor's bytes in plain memory (`tensor`, of a file that is not here).
pub struct Mapping {
    pub ptr: *mut c_void,
    pub len: usize,
    pinned: Option<crate::dev::Pinned>,
    held: Option<Vec<u8>>,
    // the file mapped (`file_id`)
    file: Option<(u64, u64)>,
    // the file open, for the reads that do not wait (`read_now`)
    now: Option<Now>,
    // the ranges `lock_range` locked in RAM (offset, bytes), unlocked and taken off the load's count when the mapping goes
    locked: Mutex<Vec<(usize, usize)>>,
}

// SAFETY: the mapping is read-only and lives until dropped; the pointer is only read through.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    pub fn open(path: &Path) -> Result<Mapping> {
        // (a cluster's stage maps only the weight files its machine verified: `glyd_gpu::safetensors::only`)
        if !glyd_gpu::safetensors::allowed(path) {
            return err(format!("{}: a weight file this stage's machine did not verify (not of its layers)", path.display()));
        }
        // (a file streamed, src/stream.rs: its header alone is here)
        if glyd_gpu::safetensors::away(path).is_some() {
            return err(format!(
                "{}: its weights are not on this computer (--load-mode stream), and this part of the model is read from its files as it runs",
                path.display()
            ));
        }
        let f = std::fs::File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let len = f.metadata().map_err(|e| Error(format!("{}: {e}", path.display())))?.len() as usize;
        if len == 0 {
            return err(format!("{}: an empty file", path.display()));
        }
        // SAFETY: a read-only private mapping of a file we hold open; the mapping outlives the descriptor.
        #[cfg(unix)]
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        #[cfg(unix)]
        if ptr as usize == usize::MAX {
            return err(format!("{}: cannot be mapped: {}", path.display(), std::io::Error::last_os_error()));
        }
        #[cfg(windows)]
        let ptr = crate::os::win::map_read(&f).map_err(|e| Error(format!("{}: cannot be mapped: {e}", path.display())))?;
        // (WebAssembly, the guide's calculator: no file is mapped there)
        #[cfg(not(any(unix, windows)))]
        return err(format!("{}: cannot be mapped on this system", path.display()));
        #[cfg(any(unix, windows))]
        Ok(Mapping { ptr, len, pinned: None, held: None, file: file_id(&f), now: None, locked: Default::default() })
    }

    /// A file mapped to be read a few rows here and there (`read_now` beside the mapping's own reads): `open`, the file kept open.
    pub fn open_rows(path: &Path) -> Result<Mapping> {
        let mut m = Mapping::open(path)?;
        m.now = Now::open(path);
        Ok(m)
    }

    /// `out.len()` bytes from `offset` copied into `out` where they are in memory now, with no wait for a disk; false where they are not, `out` then of no meaning,
    /// and wherever the system or the file's file system has no such read (all but Linux; a file `open_rows` did not open): the mapping reads them as ever.
    ///
    /// A page the program has not touched costs its first reader a page fault, and the question whether it is in memory costs as much again; this one call is less
    /// than either, and many threads make it side by side.
    pub fn read_now(&self, offset: usize, out: &mut [u8]) -> bool {
        self.now.as_ref().is_some_and(|n| n.read(offset, out, false))
    }

    /// `read_now` with the wait for the disk; false where the mapping is to be read instead: where `read_now` reads nothing, and where the disk gives an error.
    ///
    /// A row that has just come from the disk costs less to copy by a read than through the mapping, where its page is not in the program's page tables yet.
    pub fn read_waiting(&self, offset: usize, out: &mut [u8]) -> bool {
        self.now.as_ref().is_some_and(|n| n.read(offset, out, true))
    }

    /// From here on `read_now` reads nothing, as on a system or a file system without such reads.
    #[cfg(test)]
    pub fn refuse_now(&self) {
        #[cfg(target_os = "linux")]
        if let Some(n) = &self.now {
            n.refused.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// `len` bytes of pinned host memory (cuMemHostAlloc, the context current), to be filled by the caller.
    pub fn pinned(len: usize) -> Result<Mapping> {
        let p = crate::dev::Pinned::new(len)?;
        Ok(Mapping { ptr: p.ptr, len, pinned: Some(p), held: None, file: None, now: None, locked: Default::default() })
    }

    /// The bytes of the tensor `t` of the file `f`: the file's mapping, one for all its tensors (`maps`), and where in it they are; or, where the file is not on
    /// this computer (`--load-mode stream`), the tensor's bytes alone, read into memory.
    pub fn tensor(maps: &mut Maps, f: &safetensors::File, t: &safetensors::TensorInfo) -> Result<(Arc<Mapping>, usize, usize)> {
        let bytes = t.bytes as usize;
        if safetensors::away(&f.path).is_some() {
            let mut held = f.read(t).map_err(|e| Error(e.to_string()))?;
            let ptr = held.as_mut_ptr() as *mut c_void;
            return Ok((Arc::new(Mapping { ptr, len: bytes, pinned: None, held: Some(held), file: None, now: None, locked: Default::default() }), 0, bytes));
        }
        let map = match maps.get(&f.path) {
            Some(m) => m.clone(),
            None => {
                let m = Arc::new(Mapping::open(&f.path)?);
                maps.insert(f.path.clone(), m.clone());
                m
            }
        };
        if (t.offset + t.bytes) as usize > map.len {
            return err(format!("past the end of {}", f.path.display()));
        }
        // (a tower's weights, copied to the GPU from here for each image or sound)
        map.serves(t.offset as usize, bytes);
        Ok((map, t.offset as usize, bytes))
    }

    /// Whether the bytes are pinned host memory.
    pub fn is_pinned(&self) -> bool {
        self.pinned.is_some()
    }

    /// `len` bytes from `offset` are read from here while the model is served: `drop_cache` leaves their pages in the page cache for as long as the mapping lives.
    pub fn serves(&self, offset: usize, len: usize) {
        let len = len.min(self.len.saturating_sub(offset));
        if let Some(file) = self.file.filter(|_| len > 0) {
            served().push(Served { file, map: self.ptr as usize, at: offset as u64, len: len as u64 });
        }
    }

    /// `len` bytes from `offset` (`what` they hold, for a warning) are the host tier's: read from here while the model is served (`serves`), and locked in RAM
    /// where the load mode locks the host tier (src/load_mode.rs `lock_host`): whether they are locked. Pinned bytes are the driver's, locked already; a range the mode does not lock, or the system's limit does not hold, is left as it was (the
    /// warning says why), and the mapping reads the same either way.
    pub fn lock_range(&self, offset: usize, len: usize, what: &str) -> bool {
        if self.pinned.is_some() {
            return true;
        }
        self.serves(offset, len);
        let len = len.min(self.len.saturating_sub(offset));
        // SAFETY: a range inside the mapping, which lives as long as `self` (the lock is taken off in `drop`, before the mapping goes).
        let locked = len > 0 && unsafe { crate::load_mode::lock_host((self.ptr as *const u8).add(offset), len, what) };
        if locked {
            self.locked.lock().unwrap_or_else(|e| e.into_inner()).push((offset, len));
        }
        locked
    }

    /// The bytes of the mapping `lock_range` has locked.
    pub fn locked_bytes(&self) -> usize {
        self.locked.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|r| r.1).sum()
    }

    /// The system told it need not keep `path`'s pages in its cache (posix_fadvise DONTNEED): a file whose bytes were copied elsewhere is not held twice. The parts
    /// of it a mapping serves from (`serves`) keep theirs: the system itself keeps only the pages a program has touched through its mapping, which are none
    /// of a table's when its load ends, and a table read before the start (or by the server before this one) would be read from the disk again, a few rows a token.
    pub fn drop_cache(path: &Path) {
        // (Windows and macOS: no such advice; the system gives the pages back under pressure)
        let Ok(f) = std::fs::File::open(path) else { return };
        let Ok(len) = f.metadata().map(|m| m.len()) else { return };
        let id = file_id(&f);
        let parts = served().iter().filter(|s| Some(s.file) == id).map(|s| (s.at, s.len)).collect();
        for (at, n) in outside(len, parts) {
            crate::os::drop_cached(&f, at, n);
        }
    }

    /// The page tables of `len` bytes from `offset` filled now (MADV_POPULATE_READ, Linux 5.14 on: the pages read in where they are not in memory), so that the first reads of them take no page faults; whether the system did.
    #[cfg(unix)]
    pub fn populate(&self, offset: usize, len: usize) -> bool {
        const MADV_POPULATE_READ: i32 = 22;
        let page = 4096;
        let start = offset / page * page;
        let end = (offset + len).min(self.len);
        // SAFETY: a range inside the mapping, page aligned at its start; the pages are only read in.
        end > start && unsafe { madvise((self.ptr as *mut u8).add(start) as *mut c_void, end - start, MADV_POPULATE_READ) } == 0
    }

    /// The same asked of Windows: a prefetch of the pages (PrefetchVirtualMemory), not a wait for them; whether the system took the request.
    #[cfg(windows)]
    pub fn populate(&self, offset: usize, len: usize) -> bool {
        let page = 4096;
        let start = offset / page * page;
        let end = (offset + len).min(self.len);
        // SAFETY: a range inside the mapping, page aligned at its start; the pages are only read in.
        end > start && unsafe { crate::os::win::prefetch((self.ptr as *mut u8).add(start) as *mut c_void, end - start) }
    }

    /// (WebAssembly, the guide's calculator: no mapping is made there)
    #[cfg(not(any(unix, windows)))]
    pub fn populate(&self, _offset: usize, _len: usize) -> bool {
        false
    }

    /// Asks the system to read `len` bytes from `offset` ahead of their use.
    pub fn will_need(&self, offset: usize, len: usize) {
        let page = 4096;
        let start = offset / page * page;
        let end = (offset + len).min(self.len);
        if end > start {
            // SAFETY: a range inside the mapping, page aligned at its start; an advice only.
            #[cfg(unix)]
            unsafe {
                madvise((self.ptr as *mut u8).add(start) as *mut c_void, end - start, MADV_WILLNEED)
            };
            #[cfg(windows)]
            unsafe {
                crate::os::win::prefetch((self.ptr as *mut u8).add(start) as *mut c_void, end - start)
            };
        }
    }
}

impl Mapping {
    /// Tells the system that `len` bytes from `offset` are read at random (rows of a table): a page not in memory is read alone, without the read-ahead that would fill the page cache with its neighbours.
    pub fn random(&self, offset: usize, len: usize) {
        let page = 4096;
        let start = offset / page * page;
        let end = (offset + len).min(self.len);
        if end > start {
            // SAFETY: a range inside the mapping, page aligned at its start; an advice only.
            #[cfg(unix)]
            unsafe {
                madvise((self.ptr as *mut u8).add(start) as *mut c_void, end - start, MADV_RANDOM)
            };
            // ponytail: Windows has no random-access advice for a view; if a table's row reads pull its neighbours into the page cache and evict the pack (Linux's 2026-10-11 case), read those rows with ReadFile instead
            #[cfg(windows)]
            let _ = (start, end);
        }
    }
}

impl Mapping {
    /// `random` taken back: what is read through these bytes is counted as used again.
    pub fn ordinary(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        {
            const MADV_NORMAL: i32 = 0;
            let start = offset / 4096 * 4096;
            let end = (offset + len).min(self.len);
            if end > start {
                // SAFETY: a range inside the mapping, page aligned at its start; an advice only.
                unsafe { madvise((self.ptr as *mut u8).add(start) as *mut c_void, end - start, MADV_NORMAL) };
            }
        }
        // (Windows: no advice was given)
        #[cfg(not(unix))]
        let _ = (offset, len);
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        for (offset, len) in std::mem::take(self.locked.get_mut().unwrap_or_else(|e| e.into_inner())) {
            // SAFETY: a range `lock_range` locked inside the mapping, which is still mapped here.
            unsafe { crate::load_mode::unlock_host((self.ptr as *const u8).add(offset), len) };
        }
        if self.file.is_some() {
            served().retain(|s| s.map != self.ptr as usize);
        }
        if self.pinned.is_none() && self.held.is_none() {
            // SAFETY: mapped by `open`, unmapped once.
            #[cfg(unix)]
            unsafe {
                munmap(self.ptr, self.len)
            };
            #[cfg(windows)]
            unsafe {
                crate::os::win::unmap(self.ptr)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parts of a file outside the ones given: in order, none empty, whatever order the given come in and wherever they touch or lie over each other.
    #[test]
    fn what_is_dropped_is_the_file_but_for_the_parts_served() {
        assert_eq!(outside(100, vec![]), [(0, 100)]);
        assert_eq!(outside(100, vec![(0, 100)]), []);
        assert_eq!(outside(100, vec![(60, 10), (20, 30)]), [(0, 20), (50, 10), (70, 30)]);
        assert_eq!(outside(100, vec![(0, 40), (10, 5), (40, 20), (90, 10)]), [(60, 30)]);
        assert_eq!(outside(0, vec![]), []);
    }
}
