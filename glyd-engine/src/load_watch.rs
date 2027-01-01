//! What a model's load says while it runs, to whoever watches it on the loading thread (the library's progress callback, src/library.rs): the bytes of a
//! download or a packing (`ui::Bar`), then the GPU memory taken (`dev::Buf::new`) of what the plan holds (`expect_gpu`). A watcher that says stop fails the
//! next allocation and every one after it: the loader's error comes back through its `?`s, and what it had allocated is freed as it unwinds. A watcher may
//! also name the one GPU the load is to use (`device`). Nothing is watched on a thread that did not ask (`watching`): `glyd run`'s and `serve`'s loads are
//! as they were.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

/// The words of the error an allocation gives once the watcher said stop.
pub const STOPPED: &str = "the load was cancelled";

/// Where a load is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The model's files: found, downloaded or packed where they must be.
    Files,
    /// The weights, the cache and the working memory on the GPU.
    Gpu,
}

/// What a watcher is told: the step, the bytes done of it and the bytes in all (0: not known). It returns false to stop the load.
pub type Tell = Box<dyn FnMut(Step, u64, u64) -> bool>;

struct Watch {
    tell: Tell,
    device: Option<i32>,
    gpu_total: u64,
    gpu_done: u64,
    stopped: bool,
}

thread_local! {
    static WATCH: RefCell<Option<Watch>> = const { RefCell::new(None) };
}

/// `f` run with its load watched by `tell`, on the GPU `device` alone where one is named; the watch ends with `f`, however it ends.
pub fn watching<R>(device: Option<i32>, tell: Tell, f: impl FnOnce() -> R) -> R {
    struct Unwatch;
    impl Drop for Unwatch {
        fn drop(&mut self) {
            WATCH.with(|w| {
                if let Ok(mut w) = w.try_borrow_mut() {
                    *w = None;
                }
            });
        }
    }
    WATCH.with(|w| *w.borrow_mut() = Some(Watch { tell, device, gpu_total: 0, gpu_done: 0, stopped: false }));
    let _unwatch = Unwatch;
    f()
}

/// The watch of this thread, where there is one (and it is not being told already: what it is told never comes back here).
fn with<T>(f: impl FnOnce(&mut Watch) -> T) -> Option<T> {
    WATCH.with(|w| w.try_borrow_mut().ok().and_then(|mut w| w.as_mut().map(f)))
}

/// The watcher told `step`'s bytes: whether the load goes on (once it says stop, it stops).
fn tell(w: &mut Watch, step: Step, done: u64, total: u64) -> bool {
    if !w.stopped && !(w.tell)(step, done, total) {
        w.stopped = true;
    }
    !w.stopped
}

/// A download's or a packing's bytes (`ui::Bar`). A stop said here fails the load's first allocation after it.
pub fn files(done: u64, total: u64) {
    with(|w| tell(w, Step::Files, done, total));
}

/// The GPU memory the load's plan holds (its weights and its cache), said before the load (src/cli.rs): what the allocations after it are counted against,
/// from 0. The allocations before it (a look at the GPU's bandwidth, the planner's) are not the load's: they are not told.
pub fn expect_gpu(total: u64) {
    DONE.store(0, Relaxed);
    TOTAL.store(total, Relaxed);
    with(|w| (w.gpu_total, w.gpu_done) = (total, 0));
}

/// `bytes` of GPU memory about to be allocated (`dev::Buf::new`): an error where the watcher said stop, now or before.
pub fn gpu_alloc(bytes: u64) -> crate::ffi::Result<()> {
    DONE.fetch_add(bytes, Relaxed);
    beside_the_log();
    let go = with(|w| {
        if w.gpu_total == 0 {
            return !w.stopped;
        }
        w.gpu_done += bytes;
        let (done, total) = (w.gpu_done, w.gpu_total);
        // (the working memory may take the count past the plan's: said as the plan's whole until the load ends)
        tell(w, Step::Gpu, if total > 0 { done.min(total) } else { done }, total)
    });
    match go {
        Some(false) => crate::ffi::err(STOPPED),
        _ => Ok(()),
    }
}

/// The load of this process, whichever thread it is on: the GPU memory it has taken, of what its plan holds (0: none is known).
static DONE: AtomicU64 = AtomicU64::new(0);
static TOTAL: AtomicU64 = AtomicU64::new(0);

/// How far the load of this process is, for the line that a person reads meanwhile: the bytes on the GPU, of those that the plan holds. None: no load has said them.
pub fn on_the_gpu() -> Option<(u64, u64)> {
    let total = TOTAL.load(Relaxed);
    (total > 0).then(|| (DONE.load(Relaxed).min(total), total))
}

/// Where a model's server says how far its load is, for the service or the window that started it: beside its log, which they name to it.
fn beside(log: &Path) -> PathBuf {
    log.with_extension("load")
}

/// `on_the_gpu` of this process written there, a few times a second.
fn beside_the_log() {
    static AT: OnceLock<Option<(PathBuf, Instant)>> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let log = || std::env::var_os("GLYD_WORKER_LOG").filter(|v| !v.is_empty());
    let (Some((at, since)), Some((done, total))) = (AT.get_or_init(|| Some((beside(Path::new(&log()?)), Instant::now()))), on_the_gpu()) else { return };
    let (now, last) = (since.elapsed().as_millis() as u64 + 1000, LAST.load(Relaxed));
    if now >= last + 250 && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        let _ = std::fs::write(at, format!("{done} {total}"));
    }
}

/// How far the load is of the server whose log is `log`: the bytes on the GPU, of those that its plan holds. None: it has said nothing of it.
pub fn of_the_server(log: &Path) -> Option<(u64, u64)> {
    let said = std::fs::read_to_string(beside(log)).ok()?;
    let (done, total) = said.split_once(' ')?;
    Some((done.parse().ok()?, total.parse().ok().filter(|t| *t > 0)?))
}

/// That load is over: nothing of it is kept.
pub fn is_over(log: &Path) {
    let _ = std::fs::remove_file(beside(log));
}

/// The one GPU the watched load is to use, where its watcher names one (`dev::Dev::probe_all` shows that one alone).
pub fn device() -> Option<i32> {
    with(|w| w.device).flatten()
}

/// Whether the watcher of this thread said stop.
pub fn stopped() -> bool {
    with(|w| w.stopped).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// A load watched hears its files' bytes and its allocations against the plan's; once the watcher says stop every allocation after fails, and the watch
    /// ends with the load: an allocation after it, or on a thread that did not ask, is not watched.
    /// What a server says of its load beside its log is read there, a piece of it or none is no figure, and it goes with the load.
    #[test]
    fn a_servers_load_is_read_beside_its_log() {
        let log = std::env::temp_dir().join(format!("glyd-load-{}.log", std::process::id()));
        assert_eq!(of_the_server(&log), None);
        for (said, is) in [("5 9", Some((5, 9))), ("", None), ("5", None), ("5 ", None), ("5 0", None)] {
            std::fs::write(beside(&log), said).unwrap();
            assert_eq!(of_the_server(&log), is, "{said:?}");
        }
        is_over(&log);
        assert!(!beside(&log).exists());
    }

    #[test]
    fn a_watched_load_is_told_and_stopped() {
        let heard = Arc::new(Mutex::new(Vec::new()));
        let h = heard.clone();
        watching(
            Some(1),
            Box::new(move |s, d, t| {
                h.lock().unwrap().push((s, d, t));
                d < 300
            }),
            || {
                assert_eq!(device(), Some(1));
                files(5, 10);
                expect_gpu(400);
                assert!(gpu_alloc(100).is_ok() && gpu_alloc(100).is_ok() && !stopped());
                // (the third takes the count to 300: the watcher says stop, and this allocation and every one after fail)
                let third = gpu_alloc(100).unwrap_err();
                assert_eq!(third.msg, STOPPED);
                assert!(stopped() && gpu_alloc(1).is_err());
                files(10, 10);
            },
        );
        assert_eq!(*heard.lock().unwrap(), vec![(Step::Files, 5, 10), (Step::Gpu, 100, 400), (Step::Gpu, 200, 400), (Step::Gpu, 300, 400)]);
        assert!(gpu_alloc(1 << 40).is_ok() && device().is_none() && !stopped());
        // (an allocation before the plan is said is not the load's: not told; the count starts at the plan, and past the plan's bytes it is the plan's)
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = seen.clone();
        watching(
            None,
            Box::new(move |_, d, t| {
                s.lock().unwrap().push((d, t));
                true
            }),
            || {
                gpu_alloc(256).unwrap();
                expect_gpu(10);
                gpu_alloc(7).unwrap();
                gpu_alloc(7).unwrap();
            },
        );
        assert_eq!(*seen.lock().unwrap(), vec![(7, 10), (10, 10)]);
        // (and a stop said before the plan fails the first allocation all the same)
        watching(None, Box::new(|_, _, _| false), || {
            files(1, 2);
            assert_eq!(gpu_alloc(1).unwrap_err().msg, STOPPED);
        });
        std::thread::spawn(|| assert!(gpu_alloc(1).is_ok() && device().is_none())).join().unwrap();
    }
}
