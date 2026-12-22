//! Memory freed after requests given back to the system (#1156). glibc's allocator keeps what a thread frees in that thread's arena for the thread's next
//! allocations, and the program tells it at start never to give the top of its heaps back (`entry::keep_buffers`, for the load's speed). So after large
//! requests the process looks as large as at their peak (its resident size), though that memory is free inside it, until the requests that come use it
//! again. Here a thread looks every `EVERY`: where requests were served since it last looked and none is in flight now (no request being answered, no body
//! held), or where `MOST` has passed with requests served, it asks the allocator to give the free pages of every arena back (`malloc_trim(0)`: whole
//! pages, by `madvise`, the memory in use untouched). Elsewhere (macOS, Windows, another C library) nothing is done: their allocators give memory back.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// How often the thread looks.
pub const EVERY: Duration = Duration::from_secs(2);

/// The longest the memory freed is kept while requests are served without a pause.
pub const MOST: Duration = Duration::from_secs(30);

/// Requests dispatched since the process began (`touch`).
static SEEN: AtomicU64 = AtomicU64::new(0);

/// Pages given back so far (the times the allocator was asked).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub static TRIMS: AtomicU64 = AtomicU64::new(0);

/// A request came: the thread trims once the server is idle again.
pub fn touch() {
    SEEN.fetch_add(1, Relaxed);
}

/// Whether the thread asks the allocator now: `seen` requests came since its last ask, `idle` none is in flight, `since` the time since its last ask.
pub fn due(seen: bool, idle: bool, since: Duration) -> bool {
    seen && (idle || since >= MOST)
}

/// Whether no request is being answered and no body is held now.
fn idle() -> bool {
    crate::ops::Life::global().inflight() == 0 && super::conns::BODIES.available_permits() == super::conns::BODIES_BYTES
}

/// The free pages of every arena given back to the system.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn trim() {
    extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    // SAFETY: malloc_trim takes the allocator's own locks and only gives back pages no allocation is using.
    unsafe {
        malloc_trim(0);
    }
    TRIMS.fetch_add(1, Relaxed);
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn trim() {}

/// The thread (once a process).
pub fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !cfg!(all(target_os = "linux", target_env = "gnu")) {
        return;
    }
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("glyd-trim".into()).spawn(|| {
            let (mut last, mut at) = (SEEN.load(Relaxed), Instant::now());
            loop {
                std::thread::sleep(EVERY);
                let now = SEEN.load(Relaxed);
                if due(now != last, idle(), at.elapsed()) {
                    trim();
                    (last, at) = (now, Instant::now());
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule: only after requests came, and then once the server is idle, or after `MOST` with requests served throughout.
    #[test]
    fn memory_is_given_back_once_idle_after_requests_or_after_a_while() {
        assert!(!due(false, true, Duration::from_secs(3600)), "no request since: nothing to give back");
        assert!(due(true, true, Duration::ZERO));
        assert!(!due(true, false, MOST - Duration::from_secs(1)));
        assert!(due(true, false, MOST));
    }

    /// On glibc, memory a thread freed is given back: in a process of its own (this test binary again, so that no other test's memory moves the figures),
    /// under the allocator settings the program starts with, a thread allocates 400 MB in pieces of 64 KiB (below the size glibc maps on its own) and frees
    /// every other piece; the process's resident size falls by most of the 200 MB freed once `trim` has run, and the pieces in use are as they were.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn freed_memory_is_given_back_on_glibc() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "server::trim::tests::child_gives_freed_memory_back", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && said.contains("given back:"), "{said}");
    }

    /// The child of the test above (nothing where it is not that child).
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    const CHILD: &str = "GLYD_TRIM_CHILD";

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn child_gives_freed_memory_back() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        fn rss() -> u64 {
            let s = std::fs::read_to_string("/proc/self/statm").unwrap();
            s.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 4096
        }
        // (the allocator told what the program tells it at start, never to give the top of a heap back: else it gives what this frees back by itself)
        crate::entry::keep_buffers();
        // (on a thread of its own, as a request's handler: 400 MB in pieces of 64 KiB, every other piece freed and the rest kept, so that the freed memory
        // is in holes between pieces in use, which the allocator never gives back by itself, whatever its settings)
        let kept = std::thread::spawn(|| {
            let mut v: Vec<Vec<u8>> = (0..6400).map(|i| vec![(i % 251) as u8; 64 << 10]).collect();
            let kept: Vec<Vec<u8>> = v.drain(..).enumerate().filter(|(i, _)| i % 2 == 0).map(|(_, p)| p).collect();
            std::hint::black_box(&kept);
            kept
        })
        .join()
        .unwrap();
        let before = rss();
        trim();
        let after = rss();
        println!("given back: {before} -> {after}");
        assert!(before.saturating_sub(after) > 120 << 20, "{before} -> {after}");
        assert_eq!(kept.iter().map(|p| p[0] as usize).sum::<usize>(), (0..6400).step_by(2).map(|i| i % 251).sum::<usize>(), "what is in use is untouched");
    }
}
