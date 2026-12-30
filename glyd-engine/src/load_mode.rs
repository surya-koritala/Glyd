//! How a model's weights are read and held (#577, `--load-mode`; docs/serve-api.md, Load modes): as the loaders have always read them (`mmap`: files mapped or read
//! through the page cache, which keeps their pages until the system needs the room), with the host tier's mapped weights locked in RAM (`lock`), with the
//! weights bound for the GPU read past the page cache (`direct`), or each by where the plan puts it (`auto`, the default: the GPU's weights read past the cache where
//! the plan keeps weights in the computer's memory, whose room the cache would crowd; nothing locked).
//!
//! The host tier is the weights the plan keeps in the computer's memory: the experts there and the dense layers there (pinned by the driver, page-locked in every
//! mode: `dev::pinned_bytes`) and the files mapped for the host's reads (the tables read by rows, the experts of a layer a codes pack leaves mapped), which `lock`
//! locks (`Mapping::lock_range`). The system's limit of locked memory is read first (`os::lock_limit`); a range it does not hold, or the system refuses, stays
//! mapped and the start says so, with the limit and what raises it: a lock that does not take is a warning, never a failure of the load.
//!
//! Reads past the cache are src/disk.rs's (O_DIRECT on Linux, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING on Windows), given to glyd-gpu's safetensors reader for
//! the load (`begin`); after it (`finish`) the pages of the model's files are dropped where the system takes the advice (Linux), a GGUF's that were copied to the
//! GPU among them, but for the parts the host tier reads while the model is served. What a load did is `report`, /v1/glyd/info's `load`.

use crate::args::Args;
use crate::os::LockLimit;
use crate::ui::{Done, Refusal};
use serde_json::json;
use std::path::Path;
use std::sync::Mutex;

/// The ways a load reads and holds the weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Auto,
    Mmap,
    Lock,
    Direct,
    /// The weights read from where the model is as it loads, with no copy on this computer's disk (src/stream.rs).
    Stream,
}

impl Mode {
    pub const ALL: [Mode; 5] = [Mode::Auto, Mode::Mmap, Mode::Lock, Mode::Direct, Mode::Stream];

    pub fn name(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Mmap => "mmap",
            Mode::Lock => "lock",
            Mode::Direct => "direct",
            Mode::Stream => "stream",
        }
    }

    /// A mode by its name, or by llama.cpp's for the same thing (`ALIASES`), in any case.
    pub fn parse(s: &str) -> Option<Mode> {
        let s = s.trim();
        Mode::ALL.into_iter().find(|m| m.name().eq_ignore_ascii_case(s)).or_else(|| ALIASES.iter().find(|(a, _)| a.eq_ignore_ascii_case(s)).map(|&(_, m)| m))
    }
}

/// llama.cpp's names of its load modes that are one of ours (its `--load-mode`): `mlock` and `mmap+mlock` lock the weights the computer's memory keeps, `dio`
/// reads past the page cache. Its `none` (a plain read, no mapping) is not one: the host tier's tables and experts are read through a mapping (`of` refuses it).
pub const ALIASES: [(&str, Mode); 3] = [("mlock", Mode::Lock), ("mmap+mlock", Mode::Lock), ("dio", Mode::Direct)];

/// `--load-mode` of `a` (auto where it is not given); a word that is none of the modes, nor llama.cpp's name of one, is refused.
pub fn of(a: &Args) -> Done<Mode> {
    const FIX: &str = "One of auto (the default), mmap, lock (the weights kept in the computer's memory locked there) direct (the GPU's weights read past the page cache) or stream (the weights \
                       of a model that is not on this computer read from the Hub, a bucket or a web server as it loads, with no copy on the disk); \
                       llama.cpp's mlock and mmap+mlock are taken as lock, dio as direct";
    match a.flag("load-mode") {
        None => Ok(Mode::Auto),
        Some(v) if v.trim().eq_ignore_ascii_case("none") => Err(Refusal::new(
            "--load-mode none: a plain read with no mapping (llama.cpp's none) is not a load mode here: the weights the computer's memory keeps (tables read by \
             rows, the experts a codes pack leaves mapped) are read through a mapping",
            "Give mmap for reads through the page cache, or direct for the GPU's weights read past it",
        )),
        Some(v) => Mode::parse(v).ok_or_else(|| Refusal::new(format!("--load-mode {v}: not a load mode"), FIX)),
    }
}

/// What a mode does with a plan's weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    pub mode: Mode,
    /// The weights bound for the GPU are read past the page cache, and their pages dropped after the load where the system takes the advice.
    pub uncached: bool,
    /// The host tier's mapped weights are locked in RAM.
    pub lock: bool,
}

/// The choice of `mode` for a plan that keeps `host_tier` bytes of weights in the computer's memory: `direct` reads past the cache, `lock` locks, `mmap` does
/// neither (nor `stream`, whose bytes come from no file here), and `auto` reads past the cache where the plan has a host tier (a cache of the GPU's weights would crowd it) and locks nothing.
pub fn choose(mode: Mode, host_tier: u64) -> Choice {
    let (uncached, lock) = match mode {
        Mode::Auto => (host_tier > 0, false),
        Mode::Mmap | Mode::Stream => (false, false),
        Mode::Lock => (false, true),
        Mode::Direct => (true, false),
    };
    Choice { mode, uncached, lock }
}

/// Bytes in the unit that says them: GiB from one, MiB from one, else KiB (a lock limit is often 64 KiB or 8 MiB).
pub fn size(n: u64) -> String {
    match n {
        n if n >= 1 << 30 => format!("{:.1} GiB", n as f64 / (1u64 << 30) as f64),
        n if n >= 1 << 20 => format!("{:.0} MiB", n as f64 / (1u64 << 20) as f64),
        n => format!("{:.0} KiB", n as f64 / 1024.0),
    }
}

/// Whether `want` bytes more of `what` may be locked with `held` locked already under `limit`: Err, the warning, with the limit and what raises it.
pub fn lock_room(want: u64, held: u64, limit: &LockLimit, what: &str) -> Result<(), String> {
    match limit.bytes {
        Some(l) if held.saturating_add(want) > l => Err(format!(
            "--load-mode lock: {what} ({}) stays unlocked: the system's limit of locked memory is {} ({}), {} of it locked already; {}",
            size(want),
            size(l),
            limit.what,
            size(held),
            crate::os::lock_fix()
        )),
        _ => Ok(()),
    }
}

/// What a load in progress has done: its choice, the bytes it locked, those a lock was refused for, and its warnings.
#[derive(Clone, Debug, Default)]
struct State {
    choice: Choice,
    /// The weights the plan keeps in the computer's memory for the GPU's use (`HostLoad::pinned`).
    host: u64,
    /// The load was a sleeping server's wake, whose files are held in memory: read from there, and their pages the system's again after it (`woken`).
    held: bool,
    locked: u64,
    refused: u64,
    warnings: Vec<String>,
}

/// The most warnings a load keeps (each is said once on the terminal as well).
const WARNINGS: usize = 8;

impl State {
    fn warn(&mut self, w: String) {
        if !self.warnings.contains(&w) && self.warnings.len() < WARNINGS {
            eprintln!("glyd: {w}");
            self.warnings.push(w);
        }
    }
}

/// The process's load: None before one begins (a command that loads nothing, a test's made-up server).
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A load's start (`run`, `serve`, a worker of the service), after its plan and before it reads a weight: the mode `a` asks for, chosen for the plan's host tier
/// (`LoadPlan::host_tier`); its reads made past the page cache where it is so chosen; and, where it locks, the system's limit checked against what the plan
/// would lock. The lines the start says of it (none for the default with nothing to say). Before any of it, on Windows, the room the plan takes on the GPUs
/// `devices` and in the computer's memory is made, or the load refused (src/room.rs; `say`: its line while it waits).
pub fn begin(a: &Args, plan: &crate::plan::LoadPlan, devices: &[i32], say: &dyn Fn(&str)) -> Done<Vec<String>> {
    let mode = of(a)?;
    if let Some(r) = crate::stream::refusal(plan) {
        return Err(r);
    }
    crate::room::before_a_load(plan, devices, say)?;
    let mut choice = choose(mode, plan.host_tier());
    // (a server that wakes holds the files in memory: src/server/sleep.rs)
    let held = mode == Mode::Auto && choice.uncached && crate::runtime::context::Context::current().rest.now().held > 0;
    choice.uncached &= !held;
    let load = plan.host_load(choice);
    let mut st = State { choice, host: load.pinned, held, ..State::default() };
    glyd_gpu::safetensors::set_uncached(choice.uncached.then_some(crate::disk::read_uncached as glyd_gpu::safetensors::Uncached));
    let mut lines = Vec::new();
    if mode == Mode::Stream {
        // (a model already on this computer is read from here)
        let from = crate::stream::from().map_or("the model's files are on this computer, and are read here".to_string(), |s| {
            format!("the weights are read from {s} as the model loads, and nothing of them is written to this disk")
        });
        lines.push(format!("Load mode stream: {from}."));
    } else if mode != Mode::Auto {
        lines.push(format!("Load mode {}: {}.", mode.name(), load.text()));
    }
    if choice.lock {
        if let Err(w) = lock_room(load.lockable, 0, &crate::os::lock_limit(), "the weights the computer's memory holds") {
            lines.push(format!("Warning: {w}."));
            st.warnings.push(w);
        }
    }
    *state() = Some(st);
    Ok(lines)
}

/// A load's end: the reads past the page cache stopped (what reads a file after the load reads it as before), and where the load read the GPU's weights past
/// the cache, the pages of the model's files in `dir` dropped from it (Linux), but for the parts mapped for the host tier, which are read from there while the
/// model is served (`Mapping::drop_cache`).
pub fn finish(dir: &Path) {
    glyd_gpu::safetensors::set_uncached(None);
    if state().as_ref().is_some_and(|s| s.choice.uncached) {
        for f in weight_files(dir) {
            crate::mapped::Mapping::drop_cache(&f);
        }
    }
}

/// A sleeping server woke, and holds its files in `dir` no longer: the pages of them that its load read from memory are dropped from the page cache as `finish`
/// drops a start's, where the plan keeps weights in the computer's memory.
pub fn woken(dir: &Path) {
    if state().as_ref().is_some_and(|s| s.held) {
        weight_files(dir).iter().for_each(|f| crate::mapped::Mapping::drop_cache(f));
    }
}

/// The files of weights in a model's directory and its folders one deep (a release's shards in folders: `shard_path`): `.safetensors`, `.gguf`, `.bin`.
pub fn weight_files(dir: &Path) -> Vec<std::path::PathBuf> {
    let weights = |p: &Path| p.extension().and_then(|e| e.to_str()).is_some_and(|e| matches!(e, "safetensors" | "gguf" | "bin"));
    let list = |d: &Path| std::fs::read_dir(d).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect::<Vec<_>>()).unwrap_or_default();
    let mut out = Vec::new();
    for p in list(dir) {
        if p.is_dir() {
            out.extend(list(&p).into_iter().filter(|q| q.is_file() && weights(q)));
        } else if p.is_file() && weights(&p) {
            // (a GGUF read in place: its own files hold the weights, wherever they are)
            match crate::gguf_served::files(&p) {
                Some(own) => out.extend(own),
                None => out.push(p),
            }
        }
    }
    out.sort();
    out
}

/// `len` bytes from `ptr` (`what` they hold) locked in RAM where the load locks the host tier and the system's limit holds them: whether they are. A range
/// the limit does not hold, or the system refuses, is left as it was, and the load's warning says why.
///
/// # Safety
/// The range lies in memory the caller has mapped, and is passed to `unlock_host` before it is unmapped.
pub unsafe fn lock_host(ptr: *const u8, len: usize, what: &str) -> bool {
    let mut g = state();
    let Some(st) = g.as_mut().filter(|s| s.choice.lock) else { return false };
    if let Err(w) = lock_room(len as u64, st.locked, &crate::os::lock_limit(), what) {
        st.refused += len as u64;
        st.warn(w);
        return false;
    }
    // SAFETY: the caller's mapped range.
    match unsafe { crate::os::lock_memory(ptr, len) } {
        Ok(()) => {
            st.locked += len as u64;
            true
        }
        Err(e) => {
            st.refused += len as u64;
            st.warn(format!("--load-mode lock: {what} ({}) stays unlocked: the system refused the lock ({e}); {}", size(len as u64), crate::os::lock_fix()));
            false
        }
    }
}

/// A range `lock_host` locked, unlocked and taken off the load's count.
///
/// # Safety
/// As `lock_host`: the range it locked, still mapped.
pub unsafe fn unlock_host(ptr: *const u8, len: usize) {
    // SAFETY: the caller's range, locked by `lock_host`.
    unsafe { crate::os::unlock_memory(ptr, len) };
    if let Some(st) = state().as_mut() {
        st.locked = st.locked.saturating_sub(len as u64);
    }
}

/// What the plan expects a load to leave in the computer's memory under a choice (`LoadPlan::host_load`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostLoad {
    pub choice: Choice,
    /// The host tier's pinned bytes (the experts and the dense layers in the computer's memory): page-locked by the driver in every mode.
    pub pinned: u64,
    /// The host tier's mapped bytes (the tables read by rows on the host): what `lock` locks.
    pub lockable: u64,
    /// What `lock` locks in RAM: the mapped tables, where the mode locks, and nothing else. The pinned bytes are not in it: the driver page-locks those in
    /// every mode, and the system does not count them as locked (`VmLck`), which is what /v1/glyd/info's `load.locked_bytes` counts too.
    pub locked: u64,
    /// What the load leaves in the page cache: the GPU's weights as read, where they are not read past it, and the mapped host tier where it is not locked.
    pub page_cache: u64,
}

impl HostLoad {
    /// The plan's words for it.
    pub fn text(&self) -> String {
        let gpu = match self.choice {
            Choice { mode: Mode::Stream, .. } => "the weights of a model that is not on this computer read from where it is, none written to the disk",
            Choice { uncached: true, .. } => "the GPU's weights read past the page cache",
            _ => "the GPU's weights read through the page cache",
        };
        format!(
            "{gpu}; {} pinned by the driver, {} locked by the load mode, {} left in the page cache",
            size(self.pinned),
            size(self.locked),
            size(self.page_cache)
        )
    }

    /// `fit --json`'s `load`: the mode and the bytes, and this computer's limit of locked memory where the plan is for it (`limit`; null for another machine's).
    /// `pinned_bytes` is the host tier's experts and dense layers the driver page-locks in every mode, `locked_bytes` what the mode `lock` locks besides (the
    /// mapped `lockable_bytes`), as /v1/glyd/info's `load` names the same two things.
    pub fn json(&self, limit: Option<&LockLimit>) -> serde_json::Value {
        json!({
            "mode": self.choice.mode.name(), "uncached": self.choice.uncached, "lock": self.choice.lock,
            "pinned_bytes": self.pinned, "locked_bytes": self.locked, "lockable_bytes": self.lockable, "page_cache_bytes": self.page_cache,
            "lock_limit_bytes": limit.and_then(|l| l.bytes),
        })
    }
}

/// /v1/glyd/info's `load`: the mode asked for and what it chose (reads past the page cache, locks), the bytes locked in RAM by the load's locks and those a lock
/// was refused for, the pinned memory the process holds now (the driver's, page-locked), the weights the plan keeps in the computer's memory (experts and dense
/// layers; part of the pinned memory), the system's limit of locked memory, and the load's warnings. Before a load (a made-up server) the default mode with
/// nothing done.
pub fn report() -> serde_json::Value {
    let st = state().clone().unwrap_or_default();
    let limit = crate::os::lock_limit();
    json!({
        "mode": st.choice.mode.name(), "uncached": st.choice.uncached, "lock": st.choice.lock,
        "locked_bytes": st.locked, "lock_refused_bytes": st.refused, "pinned_bytes": crate::dev::pinned_bytes(),
        "host_weights_bytes": st.host,
        "lock_limit_bytes": limit.bytes, "lock_limit": limit.what,
        "streamed": crate::stream::read_so_far().map(|(bytes, requests)| json!({ "bytes": bytes, "requests": requests })),
        "warnings": st.warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Held by a test that sets the load's state, which is the process's.
    static LOAD: Mutex<()> = Mutex::new(());

    /// The four modes by name (in any case), auto where none is given, and a word that is none refused with the four.
    #[test]
    fn the_load_mode_is_one_of_four_words() {
        for m in Mode::ALL {
            assert_eq!(Mode::parse(m.name()), Some(m));
            assert_eq!(Mode::parse(&m.name().to_uppercase()), Some(m));
        }
        let given = |v: Option<&str>| {
            let mut w = vec!["serve".to_string(), "m".to_string()];
            if let Some(v) = v {
                w.extend(["--load-mode".to_string(), v.to_string()]);
            }
            of(&Args::from(w))
        };
        assert_eq!(given(None).unwrap(), Mode::Auto);
        assert_eq!(given(Some("lock")).unwrap(), Mode::Lock);
        let r = given(Some("pinned")).unwrap_err();
        assert!(r.what.contains("--load-mode pinned") && ["auto", "mmap", "lock", "direct"].iter().all(|m| r.fix.contains(m)), "{r}");
        // llama.cpp's names of the same modes, so that its users' configs work; its plain read with no mapping is refused in words
        assert_eq!(given(Some("mlock")).unwrap(), Mode::Lock);
        assert_eq!(given(Some("mmap+mlock")).unwrap(), Mode::Lock);
        assert_eq!(given(Some("DIO")).unwrap(), Mode::Direct);
        let none = given(Some("none")).unwrap_err();
        assert!(none.what.contains("no mapping") && none.fix.contains("mmap") && none.fix.contains("direct"), "{none}");
    }

    /// Each mode's choice: auto reads the GPU's weights past the page cache only where the plan keeps weights in the computer's memory, and locks nothing; lock
    /// locks and direct reads past the cache whatever the plan; mmap does neither.
    #[test]
    fn auto_chooses_by_where_the_plan_puts_the_weights() {
        let c = |m, h| {
            let x = choose(m, h);
            (x.uncached, x.lock)
        };
        assert_eq!((c(Mode::Auto, 0), c(Mode::Auto, 1 << 30)), ((false, false), (true, false)));
        assert_eq!((c(Mode::Mmap, 0), c(Mode::Mmap, 1 << 30)), ((false, false), (false, false)));
        assert_eq!((c(Mode::Lock, 0), c(Mode::Lock, 1 << 30)), ((false, true), (false, true)));
        assert_eq!((c(Mode::Direct, 0), c(Mode::Direct, 1 << 30)), ((true, false), (true, false)));
    }

    /// A lock the system's limit does not hold is refused before it is tried, the refusal saying the limit, what sets it, what is locked already and what raises it;
    /// no limit holds everything.
    #[test]
    fn a_limit_too_low_refuses_with_the_limit_and_the_fix() {
        let low = LockLimit { bytes: Some(64 << 10), what: "RLIMIT_MEMLOCK (ulimit -l)".into() };
        assert!(lock_room(32 << 10, 0, &low, "a table").is_ok());
        let w = lock_room(32 << 10, 48 << 10, &low, "a table").unwrap_err();
        assert!(w.contains("a table") && w.contains("RLIMIT_MEMLOCK") && w.contains(crate::os::lock_fix()), "{w}");
        assert!(w.contains(&size(64 << 10)) && w.contains(&size(48 << 10)), "{w}");
        assert!(lock_room(u64::MAX / 2, u64::MAX / 2, &LockLimit { bytes: None, what: "none".into() }, "all").is_ok());
        // (what raises it is each thing to run, as written: the shell's command, the hard limit's line, a container's flag, the service's unit setting)
        let fix = crate::os::lock_fix_on("linux");
        for run in [
            "`ulimit -l unlimited`",
            "`* - memlock unlimited`",
            "/etc/security/limits.conf",
            "`--ulimit memlock=-1:-1`",
            "`LimitMEMLOCK=infinity`",
            "[Service]",
            "`systemctl --user restart glyd`",
        ] {
            assert!(fix.contains(run), "{run}: {fix}");
        }
        assert_eq!(crate::os::lock_fix(), crate::os::lock_fix_on(std::env::consts::OS));
        assert!(crate::os::lock_fix_on("macos").contains("`ulimit -l unlimited`") && !crate::os::lock_fix_on("windows").contains("ulimit"));
        // (Linux's capability that lifts the limit, read from /proc/self/status)
        assert!(crate::os::cap_ipc_lock("Name:\tx\nCapEff:\t0000000000004000\n") && !crate::os::cap_ipc_lock("CapEff:\t0000000000000000\n"));
    }

    /// A file mapped and a page of it locked: where the system holds the lock the mapping counts it and gives it back when it goes; where it refuses (a limit
    /// below a page), the bytes read the same and nothing fails. Outside a load that locks, a lock is not tried. No raised limit is needed: one page is locked.
    #[test]
    fn a_mapping_locks_a_range_or_says_why_not() {
        let d = std::env::temp_dir().join(format!("glyd-load-mode-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let path = d.join("w.bin");
        let data: Vec<u8> = (0..3 * 65536u32).map(|i| (i * 7 + 3) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let m = crate::mapped::Mapping::open(&path).unwrap();
        let _load = LOAD.lock().unwrap_or_else(|e| e.into_inner());
        *state() = None;
        assert!(!m.lock_range(0, 4096, "w") && m.locked_bytes() == 0, "no load: nothing is locked");
        *state() = Some(State { choice: choose(Mode::Lock, 1), ..State::default() });
        let locked = m.lock_range(65536, 4096, "a page of w");
        let st = state().clone().unwrap();
        if locked {
            assert_eq!((m.locked_bytes(), st.locked), (4096, 4096));
        } else {
            assert!(st.refused == 4096 && st.warnings.len() == 1 && st.warnings[0].contains("a page of w"), "{:?}", st.warnings);
        }
        // SAFETY: inside the live mapping.
        let back = unsafe { std::slice::from_raw_parts(m.ptr as *const u8, m.len) };
        assert_eq!(back, &data[..]);
        drop(m);
        assert_eq!(state().as_ref().unwrap().locked, 0, "the mapping's lock is taken off the count when it goes");
        *state() = None;
        let r = report();
        assert_eq!((r["mode"].as_str(), r["lock"].as_bool(), r["locked_bytes"].as_u64()), (Some("auto"), Some(false), Some(0)));
        // the model's weight files, a folder's among them, and no other file
        std::fs::create_dir_all(d.join("sub")).unwrap();
        for f in ["a.safetensors", "sub/b.safetensors", "c.gguf", "config.json"] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        let names: Vec<String> = weight_files(&d).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["a.safetensors", "c.gguf", "b.safetensors", "w.bin"]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Which pages of the first `len` bytes of the file at `path` are in memory.
    #[cfg(target_os = "linux")]
    fn in_memory(path: &Path, len: usize) -> Vec<bool> {
        let m = crate::mapped::Mapping::open(path).unwrap();
        // SAFETY: a plain question to the system.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let mut v = vec![0u8; len.min(m.len).div_ceil(page)];
        // SAFETY: whole pages of a live mapping, a byte of `v` for each.
        assert_eq!(unsafe { libc::mincore(m.ptr as *mut _, len.min(m.len), v.as_mut_ptr() as *mut _) }, 0);
        v.iter().map(|b| b & 1 == 1).collect()
    }

    /// Whether `dir` is on a file system held in memory (tmpfs).
    #[cfg(target_os = "linux")]
    fn in_ram(dir: &Path) -> bool {
        let name = std::ffi::CString::new(dir.to_str().unwrap()).unwrap();
        // SAFETY: zeros are a value of this plain struct, and the call fills it for a name that ends in a zero byte.
        let mut at: libc::statfs = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::statfs(name.as_ptr(), &mut at) }, 0);
        at.f_type as i64 == libc::TMPFS_MAGIC as i64
    }

    /// A load that read past the page cache ends: of a file in the cache the part a mapping serves from is still there, though nothing has touched it through the
    /// mapping, and the rest is let go; once the mapping is gone the next load's end lets go of all of it. (Beside the test's own program and not in the
    /// system's folder for temporary files, which may be held in memory: such a file has no pages to let go, and the test would say nothing. Where the program itself
    /// lies in memory, a build folder in /dev/shm, the test says so and ends.)
    #[cfg(target_os = "linux")]
    #[test]
    fn a_loads_end_leaves_the_pages_that_are_read_while_serving() {
        // (the system keeps a file's pages in blocks of up to 2 MiB and lets go of whole ones: one that lies over a served part's edge stays, so the parts are
        // many blocks long and a part let go may keep a little at its edge)
        const PART: usize = 16 << 20;
        let d = std::env::current_exe().unwrap().with_file_name(format!("glyd-load-end-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        if in_ram(&d) {
            println!("skipped: {} lies in memory (tmpfs), whose files have no pages to let go", d.display());
            return std::fs::remove_dir_all(&d).unwrap();
        }
        let path = d.join("w.safetensors");
        std::fs::write(&path, vec![7u8; 3 * PART]).unwrap();
        // (only pages the disk has are let go)
        std::fs::File::open(&path).unwrap().sync_all().unwrap();
        let part = |v: &[bool], k: usize| v[k * v.len() / 3..(k + 1) * v.len() / 3].iter().filter(|&&b| b).count() * 3 * 100 / v.len();
        let _load = LOAD.lock().unwrap_or_else(|e| e.into_inner());
        *state() = Some(State { choice: choose(Mode::Direct, 1), ..State::default() });
        let table = crate::mapped::Mapping::open(&path).unwrap();
        table.serves(PART, PART);
        std::fs::read(&path).unwrap();
        let v = in_memory(&path, 3 * PART);
        assert_eq!([0, 1, 2].map(|k| part(&v, k)), [100; 3], "the file read into the cache");
        finish(&d);
        let v = in_memory(&path, 3 * PART);
        let left = [0, 1, 2].map(|k| part(&v, k));
        assert!(left[1] == 100 && left[0] <= 15 && left[2] <= 15, "a load's end: the part served stays, the rest goes: {left:?} in a hundred");
        drop(table);
        finish(&d);
        let v = in_memory(&path, 3 * PART);
        assert_eq!([0, 1, 2].map(|k| part(&v, k)), [0; 3], "with no mapping that serves it, all of it goes");
        *state() = None;
        std::fs::remove_dir_all(&d).unwrap();
    }
}
