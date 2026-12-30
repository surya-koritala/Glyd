//! The tables read by rows held in the computer's memory (src/dynamic/tables.rs reads them): behind a server's start a thread of low priority reads them in, block after
//! block in the files' order, where the memory has the room for all of them; until a block is there, and wherever it is not, a row is read as before.
//!
//! What is held is the system's page cache, with this program's page tables filled over it, not memory of the program's own: the system takes it back when anything
//! needs it, so nothing is refused memory for a table's sake. A row of a block that is there costs a copy of its bytes; one whose page the program has not touched costs a
//! page fault or a call to the system besides, many times the copy, though its bytes are in memory.

use crate::mapped::Mapping;
use crate::plan::gb;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// The bytes of a file brought in at once, between two looks at the memory that is free.
const BLOCK: usize = 64 << 20;

/// A table's part of a mapped file and which blocks of it are in memory with the page tables filled.
pub(super) struct HeldPart {
    map: Arc<Mapping>,
    path: PathBuf,
    off: usize,
    len: usize,
    block: usize,
    there: Vec<AtomicBool>,
    /// A thread holds it (`begin`).
    taken: AtomicBool,
}

/// The parts of the tables open in this process.
static PARTS: Mutex<Vec<Weak<HeldPart>>> = Mutex::new(Vec::new());

impl HeldPart {
    /// `len` bytes from `off` of the file at `path`, mapped as `map`; `locked`: the system holds them in memory already (`Mapping::lock_range`).
    pub(super) fn new(map: &Arc<Mapping>, path: &Path, off: usize, len: usize, locked: bool) -> Arc<HeldPart> {
        let p = Arc::new(HeldPart::of(map, path, off, len, BLOCK));
        p.there.iter().for_each(|b| b.store(locked, Ordering::Release));
        p.taken.store(locked, Ordering::Relaxed);
        let mut all = PARTS.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|x| x.strong_count() > 0);
        all.push(Arc::downgrade(&p));
        p
    }

    fn of(map: &Arc<Mapping>, path: &Path, off: usize, len: usize, block: usize) -> HeldPart {
        let there = (0..len.div_ceil(block)).map(|_| AtomicBool::new(false)).collect();
        HeldPart { map: map.clone(), path: path.into(), off, len, block, there, taken: AtomicBool::new(false) }
    }

    /// The `n` bytes from byte `at` of the part, where every block they lie in is there.
    #[inline]
    pub(super) fn bytes(&self, at: usize, n: usize) -> Option<&[u8]> {
        let there = |b: usize| self.there.get(b).is_some_and(|x| x.load(Ordering::Acquire));
        if n == 0 || at + n > self.len || !(at / self.block..=(at + n - 1) / self.block).all(there) {
            return None;
        }
        // SAFETY: inside the part, which is inside the mapping (`HostTable::open` checked it), read-only and alive with `self`.
        Some(unsafe { std::slice::from_raw_parts((self.map.ptr as *const u8).add(self.off + at), n) })
    }

    /// Block `b` read into memory and the page tables over it filled; false where the file cannot be read.
    fn fill(&self, b: usize, file: &mut std::fs::File, room: &mut [u8]) -> bool {
        let (from, to) = (b * self.block, ((b + 1) * self.block).min(self.len));
        // (read as a file is read, many pages at once: through the mapping, which is said to be read at random, each page would be a read of its own)
        let mut at = from;
        if file.seek(SeekFrom::Start((self.off + from) as u64)).is_err() {
            return false;
        }
        while at < to {
            let n = room.len().min(to - at);
            match file.read(&mut room[..n]) {
                Ok(0) | Err(_) => return false,
                Ok(k) => at += k,
            }
        }
        // (no longer read at random: the system does not count what is read through a mapping of random reads as used, and gives such pages up before any other)
        self.map.ordinary(self.off + from, to - from);
        if !self.map.populate(self.off + from, to - from) {
            // (a system without the call: a byte of each page read)
            // SAFETY: inside the mapping, as above.
            (from..to).step_by(4096).chain([to - 1]).for_each(|i| unsafe {
                std::ptr::read_volatile((self.map.ptr as *const u8).add(self.off + i));
            });
        }
        self.there[b].store(true, Ordering::Release);
        true
    }

    /// Every block brought in, as `begin`'s thread does one after another.
    #[cfg(test)]
    pub(super) fn hold_all(&self) {
        let mut f = std::fs::File::open(&self.path).unwrap();
        assert!((0..self.there.len()).all(|b| self.fill(b, &mut f, &mut vec![0u8; 1 << 16])));
    }

    /// The blocks read as before from here on, for the memory is wanted for something else; whether any was there.
    fn let_go(&self) -> bool {
        let any = self.there.iter().filter(|b| b.swap(false, Ordering::AcqRel)).count() > 0;
        if any {
            self.map.random(self.off, self.len);
        }
        any
    }
}

/// The bytes of the tables open in this process that a thread holds, or is to.
fn wanted() -> u64 {
    let all = PARTS.lock().unwrap_or_else(|e| e.into_inner());
    all.iter().filter_map(Weak::upgrade).filter(|p| p.taken.load(Ordering::Relaxed)).map(|p| p.len as u64).sum()
}

/// Whether tables of `tables` bytes stay in memory where `free` can be had (what holds them now among it: the system can take it back) and `margin` is kept
/// for the system: they come in where all of it is there, and once in they go when half the margin is used, so that they do not come and go.
fn fits(tables: u64, free: Option<u64>, margin: u64, held: bool) -> bool {
    free.is_some_and(|f| f >= tables.saturating_add(if held { margin / 2 } else { margin }))
}

/// The tables read by rows that no thread holds yet brought into the computer's memory by one from here on, where there is room for them, and held there for as
/// long as there is: what the start says of it, and `say` what there is to say later. None: there is no such table.
pub fn begin(say: impl Fn(String) + Send + 'static) -> Option<String> {
    let parts: Vec<Arc<HeldPart>> = {
        let all = PARTS.lock().unwrap_or_else(|e| e.into_inner());
        all.iter().filter_map(Weak::upgrade).filter(|p| !p.taken.load(Ordering::Relaxed)).collect()
    };
    let bytes: u64 = parts.iter().map(|p| p.len as u64).sum();
    if bytes == 0 || crate::tune!("GLYD_TABLES_HELD").is_some_and(|v| v == "0") {
        return None;
    }
    let (free, margin) = (crate::offload::host_memory(), crate::plan::host_margin());
    if !fits(wanted() + bytes, free, margin, false) {
        let has = free.map_or("does not say what it has free".to_string(), |f| format!("has {} free, {} of it kept for the system", gb(f), gb(margin)));
        return Some(format!("Its tables read by rows ({}) are read from the disk as rows are needed: the computer's memory {has}.", gb(bytes)));
    }
    parts.iter().for_each(|p| p.taken.store(true, Ordering::Relaxed));
    let parts: Vec<Weak<HeldPart>> = parts.iter().map(Arc::downgrade).collect();
    let made = std::thread::Builder::new().name("glyd-tables".into()).spawn(move || hold(&parts, bytes, margin, say));
    made.ok()?;
    Some(format!(
        "Its tables read by rows ({}) are read into the computer's memory behind the start; a row that is not there yet is read from the disk.",
        gb(bytes)
    ))
}

/// How a reading of the blocks that are not there ended (`bring_in`).
enum Brought {
    /// Every block of the tables that are open is there.
    All,
    /// The memory was wanted for something else before all were.
    Left,
    /// No table is open any more, or a file cannot be read: the blocks that are there stay, the rest is read as before, through the mapping.
    Over,
}

/// The blocks of `parts` that are not there brought in, one after another, while `fit` says that there is room.
fn bring_in(parts: &[Weak<HeldPart>], fit: &dyn Fn() -> bool) -> Brought {
    let mut room = vec![0u8; 1 << 20];
    let mut open = false;
    for part in parts {
        let Some(blocks) = part.upgrade().map(|p| p.there.len()) else { continue };
        open = true;
        let mut file = None;
        for b in 0..blocks {
            // (held a block at a time: a model that is closed meanwhile is not kept by its tables)
            let Some(p) = part.upgrade() else { break };
            if p.there[b].load(Ordering::Acquire) {
                continue;
            }
            if !fit() {
                return Brought::Left;
            }
            if file.is_none() {
                file = std::fs::File::open(&p.path).ok();
            }
            if !file.as_mut().is_some_and(|f| p.fill(b, f, &mut room)) {
                return Brought::Over;
            }
        }
    }
    if open {
        Brought::All
    } else {
        Brought::Over
    }
}

/// `begin`'s thread: the blocks of `parts` that are not there brought in while there is room, let go when there is none, until the tables are closed.
///
/// The reading is another thread's, of low priority, which ends with it. This one lives as long as the server and keeps its priority: a program ends when its last thread has had the processor once more,
/// and on a computer whose processors are all busy a thread of the least priority was seen to wait 24 seconds for that.
fn hold(parts: &[Weak<HeldPart>], bytes: u64, margin: u64, say: impl Fn(String)) {
    let (mut on, mut start, mut told, mut told_off) = (false, Instant::now(), false, false);
    let fit = |on: bool| fits(wanted(), crate::offload::host_memory(), margin, on);
    loop {
        if !on && fit(false) {
            (on, start) = (true, Instant::now());
        }
        let open: Vec<_> = parts.iter().filter_map(Weak::upgrade).collect();
        if open.is_empty() {
            return;
        }
        let missing = open.iter().any(|p| p.there.iter().any(|b| !b.load(Ordering::Acquire)));
        drop(open);
        if on && missing {
            let read = std::thread::scope(|s| {
                let low = || {
                    low_priority();
                    bring_in(parts, &|| fit(true))
                };
                std::thread::Builder::new().name("glyd-tables-in".into()).spawn_scoped(s, low).ok()?.join().ok()
            });
            match read {
                Some(Brought::All) => {}
                Some(Brought::Left) => on = false,
                Some(Brought::Over) | None => return,
            }
        }
        if on && !std::mem::replace(&mut told, true) {
            say(format!("Its tables read by rows are in the computer's memory now ({}, read in {:.0} s).", gb(bytes), start.elapsed().as_secs_f64()));
        }
        std::thread::sleep(Duration::from_secs(5));
        if !fit(true) {
            let gone = parts.iter().filter_map(Weak::upgrade).filter(|p| p.let_go()).count();
            on = false;
            // (said once: what else runs on the computer may come and go)
            if gone > 0 && !std::mem::replace(&mut told_off, true) {
                say("Its tables read by rows are read from the disk again: something else needs the computer's memory. They come back when there is room."
                    .to_string());
            }
        }
    }
}

/// This thread's work after everyone else's: the processor's, but not so far that it is never its turn, and, where the disk's scheduler asks, the disk's.
fn low_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: plain calls about the calling thread (0); a refusal leaves it as it was.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 10);
        // (IOPRIO_WHO_PROCESS, this thread, the last of the best-effort class)
        libc::syscall(libc::SYS_ioprio_set, 1, 0, (2 << 13) | 7);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tables come in where the memory holds them beside the whole margin, stay until half of it is used, and never where the system does not say what is free.
    #[test]
    fn tables_come_in_with_the_margin_free_and_go_when_half_of_it_is_used() {
        let gib = 1u64 << 30;
        assert!(fits(40 * gib, Some(48 * gib), 8 * gib, false) && !fits(40 * gib, Some(47 * gib), 8 * gib, false));
        assert!(fits(40 * gib, Some(44 * gib), 8 * gib, true) && !fits(40 * gib, Some(43 * gib), 8 * gib, true));
        assert!(!fits(1, None, 0, true) && !fits(u64::MAX, Some(gib), 8 * gib, true));
    }

    /// The blocks are brought in by a thread that ends with it, as far as there is room, the rest when there is again; a file that is gone or tables that are closed end it.
    #[test]
    fn what_is_missing_is_brought_in_while_there_is_room() {
        let path = std::env::temp_dir().join(format!("glyd-held-in-{}", std::process::id()));
        std::fs::write(&path, vec![7u8; 5000]).unwrap();
        let p = Arc::new(HeldPart::of(&Arc::new(Mapping::open_rows(&path).unwrap()), &path, 0, 5000, 1000));
        let parts = [Arc::downgrade(&p)];
        let left = std::cell::Cell::new(2);
        let two = || left.replace(left.get() - 1) > 0;
        assert!(matches!(bring_in(&parts, &two), Brought::Left) && p.bytes(0, 2000).is_some() && p.bytes(2000, 1).is_none());
        assert!(matches!(bring_in(&parts, &|| true), Brought::All) && p.bytes(0, 5000).is_some());
        // (nothing is missing: nothing is asked)
        assert!(matches!(bring_in(&parts, &|| unreachable!()), Brought::All));
        p.let_go();
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(bring_in(&parts, &|| true), Brought::Over));
        drop(p);
        assert!(matches!(bring_in(&parts, &|| true), Brought::Over));
    }

    /// A part's bytes are given from the blocks that are there and from no other, the file's own, a row that lies over two blocks only with both; let go, none is.
    #[test]
    fn a_part_gives_the_bytes_of_the_blocks_that_are_there() {
        let d = std::env::temp_dir().join(format!("glyd-held-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let path = d.join("t.bin");
        let data: Vec<u8> = (0..1_000_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let (off, len, block) = (12_345usize, 900_000usize, 1usize << 18);
        let p = HeldPart::of(&Arc::new(Mapping::open_rows(&path).unwrap()), &path, off, len, block);
        let (mut f, mut room) = (std::fs::File::open(&path).unwrap(), vec![0u8; 50_000]);
        assert_eq!(p.there.len(), 4);
        assert!(p.bytes(0, 256).is_none());
        assert!(p.fill(1, &mut f, &mut room));
        let want = |at: usize, n: usize| Some(&data[off + at..off + at + n]);
        assert_eq!((p.bytes(block, 256), p.bytes(2 * block - 256, 256)), (want(block, 256), want(2 * block - 256, 256)));
        assert!(p.bytes(block - 1, 256).is_none() && p.bytes(2 * block - 255, 256).is_none(), "a row over the edge of a block that is not there");
        assert!([0, 2, 3].iter().all(|&b| p.fill(b, &mut f, &mut room)));
        assert_eq!((p.bytes(block - 1, 256), p.bytes(0, len)), (want(block - 1, 256), want(0, len)));
        assert!(p.bytes(len - 255, 256).is_none(), "past the part's end");
        assert!(p.let_go() && !p.let_go());
        assert!(p.bytes(block, 256).is_none());
        std::fs::remove_dir_all(&d).ok();
    }
}
