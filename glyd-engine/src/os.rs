//! What differs by system, in one place: positioned reads and writes of a file, /proc/meminfo's text, and Windows' own calls (kernel32) for the
//! engine's Windows paths (src/mapped.rs, src/ffi.rs). Linux and macOS take what they took before; only Windows takes the rest.

/// How many columns the terminal of the standard error has. None: it is none, or does not say.
#[cfg(unix)]
pub(crate) fn columns() -> Option<usize> {
    // SAFETY: a winsize is four numbers, of which nought is one.
    let mut w: libc::winsize = unsafe { std::mem::zeroed() };
    // SAFETY: TIOCGWINSZ on the standard error's descriptor, with a winsize to fill.
    (unsafe { libc::ioctl(2, libc::TIOCGWINSZ, &mut w as *mut libc::winsize) } == 0).then_some(usize::from(w.ws_col))
}

#[cfg(windows)]
pub(crate) fn columns() -> Option<usize> {
    use std::os::windows::io::AsRawHandle;
    // (CONSOLE_SCREEN_BUFFER_INFO, eleven numbers of 16 bits: the buffer's size, the cursor, the colours, then the window's left, top, right and bottom)
    extern "system" {
        fn GetConsoleScreenBufferInfo(console: *mut std::ffi::c_void, info: *mut [i16; 11]) -> i32;
    }
    let mut info = [0i16; 11];
    // SAFETY: the standard error's handle, and room for the whole of the structure.
    let there = unsafe { GetConsoleScreenBufferInfo(std::io::stderr().as_raw_handle().cast(), &mut info) } != 0;
    there.then(|| usize::try_from(i32::from(info[7]) - i32::from(info[5]) + 1).ok()).flatten()
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn columns() -> Option<usize> {
    None
}

/// Positioned reads and writes: pread and pwrite on Unix (std's), ReadFile and WriteFile at an offset on Windows (`seek_read`, `seek_write`: these
/// also move the file's cursor, and no file of the engine's is read through its cursor while it is read at offsets).
#[cfg(unix)]
pub use std::os::unix::fs::FileExt;

#[cfg(not(unix))]
pub trait FileExt {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize>;
    fn write_at(&self, buf: &[u8], offset: u64) -> std::io::Result<usize>;

    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        while !buf.is_empty() {
            match self.read_at(buf, offset) {
                Ok(0) => return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "failed to fill whole buffer")),
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
        while !buf.is_empty() {
            match self.write_at(buf, offset) {
                Ok(0) => return Err(std::io::Error::new(std::io::ErrorKind::WriteZero, "failed to write whole buffer")),
                Ok(n) => {
                    buf = &buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

#[cfg(windows)]
impl FileExt for std::fs::File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        std::os::windows::fs::FileExt::seek_read(self, buf, offset)
    }
    fn write_at(&self, buf: &[u8], offset: u64) -> std::io::Result<usize> {
        std::os::windows::fs::FileExt::seek_write(self, buf, offset)
    }
}

/// (WebAssembly, the guide's calculator: no file is opened there, and none is read or written at an offset)
#[cfg(not(any(unix, windows)))]
impl FileExt for std::fs::File {
    fn read_at(&self, _buf: &mut [u8], _offset: u64) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
    fn write_at(&self, _buf: &[u8], _offset: u64) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

/// The user's home folder: $HOME (on Windows, where it is seldom set, %USERPROFILE%); empty where neither is set.
pub fn home() -> std::ffi::OsString {
    glyd_gpu::save::home()
}

/// `p` as a line a user reads says it: a path under the home folder with `~` for that folder (`~/.cache/glyd/engine`), so that a line pasted into an issue
/// does not carry the home folder's path (the account's name); another path as it is.
pub fn tilde(p: &std::path::Path) -> String {
    tilde_in(p, std::path::Path::new(&home()))
}

/// `tilde` with the home folder given.
pub fn tilde_in(p: &std::path::Path, home: &std::path::Path) -> String {
    match p.strip_prefix(home) {
        Ok(rest) if home.components().count() > 1 && rest.as_os_str().is_empty() => "~".to_string(),
        Ok(rest) if home.components().count() > 1 => format!("~{}{}", std::path::MAIN_SEPARATOR, rest.display()),
        _ => p.display().to_string(),
    }
}

/// A file whose ranges are written out of order made sparse first, where the system needs that (Windows: NTFS zero-fills up to each write
/// past the written end of a file that is not sparse, one write at a time: 8 downloaders made 46 MB/s of a link curl gets 290 from); nothing on Unix.
pub fn sparse(f: &std::fs::File) {
    #[cfg(windows)]
    win::set_sparse(f);
    #[cfg(not(windows))]
    let _ = f;
}

/// The allocator's freed memory given back to the system (glibc's `malloc_trim`; nothing where the allocator is another's): after a pack is written,
/// the packer's buffers are freed and a good part of them is still the process's until this is asked.
pub fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's own call, which takes no pointer and may be made at any time; it returns whether it gave anything back.
        unsafe { malloc_trim(0) };
    }
}

/// /proc/meminfo's text, for the parsers that read it; on Windows its MemTotal and MemAvailable lines, made from GlobalMemoryStatusEx, and on macOS from
/// sysctl (`unix::memory`: hw.memsize, and the share kern.memorystatus_level says is available). None where the system does not say.
pub fn meminfo() -> Option<String> {
    #[cfg(windows)]
    {
        let (total, avail) = win::memory()?;
        Some(format!("MemTotal: {} kB\nMemAvailable: {} kB\n", total / 1024, avail / 1024))
    }
    #[cfg(target_os = "macos")]
    {
        let (total, avail) = unix::memory()?;
        Some(format!("MemTotal: {} kB\nMemAvailable: {} kB\n", total / 1024, avail / 1024))
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    std::fs::read_to_string("/proc/meminfo").ok()
}

/// What all programs together may commit on Windows, RAM and page file (its commit limit; a job's, where this process is in one with less), and what is free of it, in
/// bytes. None on another system, or where Windows does not say.
pub fn commit() -> Option<(u64, u64)> {
    #[cfg(windows)]
    return win::commit();
    #[cfg(not(windows))]
    None
}

/// The page files as Windows' settings have them, a line each (`room::page_file` reads them); none: there is no page file. None on another system, or where
/// the setting cannot be read.
pub fn page_files() -> Option<Vec<String>> {
    #[cfg(windows)]
    return win::page_files();
    #[cfg(not(windows))]
    None
}

/// The processor's name: /proc/cpuinfo's on Linux (`cpu_of`), machdep.cpu.brand_string on macOS, the registry's ProcessorNameString on Windows. None where
/// the system does not say.
pub fn cpu_name() -> Option<String> {
    #[cfg(windows)]
    {
        win::processor()
    }
    #[cfg(target_os = "macos")]
    {
        unix::text(c"machdep.cpu.brand_string")
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    cpu_of(&std::fs::read_to_string("/proc/cpuinfo").ok()?)
}

/// The kernel's release: /proc/sys/kernel/osrelease on Linux, kern.osrelease on macOS, the version and build on Windows (10.0.26100). None where the system does not say.
pub fn kernel_release() -> Option<String> {
    #[cfg(windows)]
    {
        win::version()
    }
    #[cfg(target_os = "macos")]
    {
        unix::text(c"kern.osrelease")
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    std::fs::read_to_string("/proc/sys/kernel/osrelease").ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

/// The processor of a /proc/cpuinfo's text: its first `model name`; on an Arm computer, whose kernel writes each core's maker and part number and no name, the
/// names of those (`ARM_CORES`), with how many of each where they are not all one (a DGX Spark has ten of each of two).
pub fn cpu_of(text: &str) -> Option<String> {
    let field = |l: &str, key: &str| l.strip_prefix(key)?.trim_start().strip_prefix(':').map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    if let Some(l) = text.lines().find(|l| l.starts_with("model name")) {
        return field(l, "model name");
    }
    let hex = |v: String| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok();
    let (mut maker, mut kinds) = (None, Vec::<((u32, u32), usize)>::new());
    for l in text.lines() {
        if let Some(m) = field(l, "CPU implementer").and_then(hex) {
            maker = Some(m);
        }
        if let (Some(m), Some(p)) = (maker, field(l, "CPU part").and_then(hex)) {
            match kinds.iter_mut().find(|k| k.0 == (m, p)) {
                Some(k) => k.1 += 1,
                None => kinds.push(((m, p), 1)),
            }
        }
    }
    let name = |(m, p): (u32, u32)| {
        ARM_CORES.iter().find(|c| (c.0, c.1) == (m, p)).map_or_else(|| format!("Arm core {p:#05x} of maker {m:#04x}"), |c| c.2.to_string())
    };
    match &kinds[..] {
        [] => None,
        [(k, _)] => Some(name(*k)),
        many => Some(many.iter().map(|(k, n)| format!("{n} {}", name(*k))).collect::<Vec<_>>().join(" and ")),
    }
}

/// The names of Arm cores by their maker's and part's numbers (the MIDR's, as Linux's arch/arm64/include/asm/cputype.h lists them): the server parts, and those of
/// NVIDIA's own computers (Grace is Neoverse V2, a DGX Spark Cortex-X925 and A725, Jetson Orin Cortex-A78AE, Jetson Thor Neoverse V3AE).
const ARM_CORES: &[(u32, u32, &str)] = &[
    (0x41, 0xd08, "Arm Cortex-A72"),
    (0x41, 0xd0b, "Arm Cortex-A76"),
    (0x41, 0xd0c, "Arm Neoverse N1"),
    (0x41, 0xd40, "Arm Neoverse V1"),
    (0x41, 0xd42, "Arm Cortex-A78AE"),
    (0x41, 0xd49, "Arm Neoverse N2"),
    (0x41, 0xd4f, "Arm Neoverse V2"),
    (0x41, 0xd81, "Arm Cortex-A720"),
    (0x41, 0xd83, "Arm Neoverse V3AE"),
    (0x41, 0xd84, "Arm Neoverse V3"),
    (0x41, 0xd85, "Arm Cortex-X925"),
    (0x41, 0xd87, "Arm Cortex-A725"),
    (0x41, 0xd8e, "Arm Neoverse N3"),
    (0x4e, 0x004, "NVIDIA Carmel"),
    (0x4e, 0x010, "NVIDIA Olympus"),
    (0x6d, 0xd49, "Azure Cobalt 100"),
    (0xc0, 0xac3, "AmpereOne"),
    (0xc0, 0xac4, "AmpereOne A"),
];

// ---- memory locked in RAM, and the page cache (#577: --load-mode) --------------------------------------------------------------------------------------------------------------

/// How much memory this process may lock in RAM, as the system says: `bytes` None where it sets no bound (an unlimited RLIMIT_MEMLOCK, CAP_IPC_LOCK on Linux;
/// Windows, whose working set is raised for each lock), and what sets it, in words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockLimit {
    pub bytes: Option<u64>,
    pub what: String,
}

/// The limit of memory locked in RAM (`LockLimit`).
pub fn lock_limit() -> LockLimit {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        // (CAP_IPC_LOCK, bit 14 of the effective capabilities, lifts the limit: root's, or a unit's AmbientCapabilities)
        #[cfg(target_os = "linux")]
        if std::fs::read_to_string("/proc/self/status").is_ok_and(|s| cap_ipc_lock(&s)) {
            return LockLimit { bytes: None, what: "none: the process has CAP_IPC_LOCK".into() };
        }
        let r = unix::memlock();
        // (macOS also caps the memory all programs wire at vm.user_wire_limit)
        #[cfg(target_os = "macos")]
        let wire = unix::user_wire_limit();
        #[cfg(not(target_os = "macos"))]
        let wire: Option<u64> = None;
        match (r, wire) {
            (Some(Some(b)), Some(w)) if w < b => LockLimit { bytes: Some(w), what: "sysctl vm.user_wire_limit".into() },
            (Some(Some(b)), _) => LockLimit { bytes: Some(b), what: "RLIMIT_MEMLOCK (ulimit -l)".into() },
            (Some(None), Some(w)) => LockLimit { bytes: Some(w), what: "sysctl vm.user_wire_limit".into() },
            (Some(None), None) => LockLimit { bytes: None, what: "none: RLIMIT_MEMLOCK is unlimited".into() },
            (None, _) => LockLimit { bytes: None, what: "unknown: the system did not say".into() },
        }
    }
    #[cfg(windows)]
    {
        LockLimit { bytes: None, what: "the working set's minimum, raised for each lock (SetProcessWorkingSetSize)".into() }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        LockLimit { bytes: None, what: "unknown on this system".into() }
    }
}

/// Whether /proc/self/status's text gives the process CAP_IPC_LOCK among its effective capabilities (`CapEff`, hexadecimal; the capability is bit 14).
pub fn cap_ipc_lock(status: &str) -> bool {
    status.lines().find_map(|l| l.strip_prefix("CapEff:")).and_then(|h| u64::from_str_radix(h.trim(), 16).ok()).is_some_and(|c| c & (1 << 14) != 0)
}

/// What raises the limit of memory locked in RAM on this system, in one line: the warning of a lock that does not take ends with it, and `glyd doctor`
/// gives it under a low limit.
pub fn lock_fix() -> &'static str {
    lock_fix_on(std::env::consts::OS)
}

/// `lock_fix` for the system `os` names (`std::env::consts::OS`). On Linux it is each thing to run, as written: the shell's own command, the line that lifts
/// the hard limit where the shell refuses, the container's flag and the service's unit setting.
pub fn lock_fix_on(os: &str) -> &'static str {
    match os {
        "linux" => {
            "to raise it, run `ulimit -l unlimited` in the shell that starts glyd; where the shell refuses (the hard limit is lower), add the line \
             `* - memlock unlimited` to /etc/security/limits.conf as root and log in again; in a container start it with `--ulimit memlock=-1:-1`; \
             for the service add `LimitMEMLOCK=infinity` under [Service] in its systemd unit, then run `systemctl --user daemon-reload` and \
             `systemctl --user restart glyd`"
        }
        "macos" => "raise it with `ulimit -l unlimited` in the shell that starts glyd; macOS also caps wired memory at sysctl vm.user_wire_limit",
        "windows" => "Windows raises the process's working set for each lock: one that is refused needs memory the system can spare, or a smaller host tier",
        _ => "this system's limit of locked memory",
    }
}

/// `len` bytes from `ptr` locked in RAM (mlock; VirtualLock on Windows, the working set's minimum raised by them first): the system's refusal where it refuses.
/// The range is widened to whole pages.
///
/// # Safety
/// `ptr..ptr + len` lies in memory this process has mapped (a lock changes no byte, but a range that is not mapped is the caller's error to the system).
pub unsafe fn lock_memory(ptr: *const u8, len: usize) -> std::io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let (start, bytes) = unix::pages(ptr, len);
        // SAFETY: whole pages of a range the caller has mapped; a lock reads the pages in and changes no byte.
        if unsafe { unix::mlock(start, bytes) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        // SAFETY: the caller's range, mapped.
        unsafe { win::lock(ptr, len) }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = ptr;
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

/// The lock of `lock_memory` taken off the same range (munlock; VirtualUnlock): the pages may be paged out again.
///
/// # Safety
/// As `lock_memory`: the range is mapped, and was locked by it.
pub unsafe fn unlock_memory(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(unix)]
    {
        let (start, bytes) = unix::pages(ptr, len);
        // SAFETY: the pages `lock_memory` locked; an unlock changes no byte.
        unsafe { unix::munlock(start, bytes) };
    }
    // SAFETY: the range `lock_memory` locked.
    #[cfg(windows)]
    unsafe {
        win::unlock(ptr, len)
    };
    #[cfg(not(any(unix, windows)))]
    let _ = ptr;
}

/// The pages of `len` bytes of `f` from `offset` dropped from the page cache, where the system takes the advice (Linux's posix_fadvise DONTNEED: clean pages
/// no process maps). `len` 0 is to the file's end. macOS and Windows take no such advice of a file: their reads past the cache are made so from the start
/// (F_NOCACHE, FILE_FLAG_NO_BUFFERING: src/disk.rs).
pub fn drop_cached(f: &std::fs::File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: an open descriptor; POSIX_FADV_DONTNEED is 4; an advice changes no byte, and a failure leaves the pages where they are.
        unsafe { unix::posix_fadvise(f.as_raw_fd(), offset as i64, len as i64, 4) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (f, offset, len);
}

/// `c` started with the listener `l` open in it too: as long as it runs, no other program can have `l`'s port, whatever becomes of this process. (It is not told of
/// it; a program does not close what it does not know. `c` is started once.)
#[cfg(unix)]
pub fn spawn_holding(c: &mut std::process::Command, l: &std::net::TcpListener) -> std::io::Result<std::process::Child> {
    use std::os::{fd::AsRawFd, unix::process::CommandExt};
    extern "C" {
        fn fcntl(fd: i32, command: i32, ...) -> i32;
    }
    let fd = l.as_raw_fd();
    // SAFETY: between the fork and the exec only fcntl is called, which may be there; F_SETFD (2) with no flag keeps the descriptor, open here until after the
    // start, across the exec.
    unsafe {
        c.pre_exec(move || match fcntl(fd, 2, 0i32) {
            -1 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        });
    }
    c.spawn()
}

#[cfg(windows)]
pub fn spawn_holding(c: &mut std::process::Command, l: &std::net::TcpListener) -> std::io::Result<std::process::Child> {
    win::inherited(l, || c.spawn())
}

/// A socket that a second handle is made of (`another`).
pub trait Socket: Sized {
    #[doc(hidden)]
    fn doubled(&self) -> std::io::Result<Self>;
    #[cfg(windows)]
    #[doc(hidden)]
    fn number(&self) -> std::os::windows::io::RawSocket;
}

macro_rules! sockets {
    ($($s:ty),*) => {$(
        impl Socket for $s {
            // (the one place that may: what it gives is made this process's own by `another`)
            #[allow(clippy::disallowed_methods)]
            fn doubled(&self) -> std::io::Result<Self> {
                self.try_clone()
            }
            #[cfg(windows)]
            fn number(&self) -> std::os::windows::io::RawSocket {
                std::os::windows::io::AsRawSocket::as_raw_socket(self)
            }
        }
    )*};
}
sockets!(std::net::TcpStream, std::net::TcpListener);

/// A second handle of the connection or the listener `s`, this process's alone as the first is: what it starts is not given it, and a connection ends as it is closed here. std's `try_clone`
/// asks Windows for the same, and Windows gives one that every program gets which is started while it is open; clippy.toml keeps that call out of the engine.
pub fn another<S: Socket>(s: &S) -> std::io::Result<S> {
    let own = s.doubled()?;
    // (a program that another thread starts in the moment between the two calls gets it all the same: Windows has no call that does both)
    #[cfg(windows)]
    win::not_inherited(own.number())?;
    Ok(own)
}

#[cfg(windows)]
pub use win::Job;

/// The number `l` has in a program that `spawn_holding` started with it.
pub fn number_of(l: &std::net::TcpListener) -> u64 {
    #[cfg(unix)]
    let n = std::os::fd::AsRawFd::as_raw_fd(l) as u64;
    #[cfg(windows)]
    let n = std::os::windows::io::AsRawSocket::as_raw_socket(l);
    #[cfg(not(any(unix, windows)))]
    let n = {
        let _ = l;
        0
    };
    n
}

/// The listener of the number `n` that this process was started with (`spawn_holding`, `number_of`), from here on this process's alone: what it starts is not given it.
#[cfg(any(unix, windows))]
pub fn listener_of(n: u64) -> std::net::TcpListener {
    #[cfg(unix)]
    {
        extern "C" {
            fn fcntl(fd: i32, command: i32, ...) -> i32;
        }
        // SAFETY: the number is of a listener this process was given for this one use; nothing else here has it. F_SETFD (2) with FD_CLOEXEC (1) closes it in what is started from here.
        unsafe {
            fcntl(n as i32, 2, 1i32);
            std::os::fd::FromRawFd::from_raw_fd(n as i32)
        }
    }
    #[cfg(windows)]
    {
        // (Windows' sockets are started for a process by the first one std makes)
        let _ = std::net::TcpListener::bind("127.0.0.1:0");
        let _ = win::not_inherited(n);
        // SAFETY: as above.
        unsafe { std::os::windows::io::FromRawSocket::from_raw_socket(n) }
    }
}

#[cfg(not(any(unix, windows)))]
pub fn listener_of(_n: u64) -> std::net::TcpListener {
    unreachable!("no program is started here")
}

#[cfg(not(any(unix, windows)))]
pub fn spawn_holding(c: &mut std::process::Command, _l: &std::net::TcpListener) -> std::io::Result<std::process::Child> {
    c.spawn()
}

#[cfg(unix)]
mod unix {
    use std::ffi::c_void;

    extern "C" {
        pub fn mlock(addr: *const c_void, len: usize) -> i32;
        pub fn munlock(addr: *const c_void, len: usize) -> i32;
        fn getpagesize() -> i32;
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        fn getrlimit(resource: i32, r: *mut Rlimit) -> i32;
        #[cfg(target_os = "linux")]
        pub fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        #[cfg(target_os = "macos")]
        fn sysctlbyname(name: *const std::ffi::c_char, old: *mut c_void, oldlen: *mut usize, new: *const c_void, newlen: usize) -> i32;
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[repr(C)]
    struct Rlimit {
        cur: u64,
        max: u64,
    }

    /// The whole pages that hold `len` bytes from `ptr`: their first address and their bytes.
    pub fn pages(ptr: *const u8, len: usize) -> (*const c_void, usize) {
        // SAFETY: getpagesize reads a constant of the system.
        let page = (unsafe { getpagesize() }).max(4096) as usize;
        let start = ptr as usize / page * page;
        let end = (ptr as usize + len).next_multiple_of(page);
        (start as *const c_void, end - start)
    }

    /// RLIMIT_MEMLOCK's soft limit: Some(None) unlimited, None where the system did not say.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn memlock() -> Option<Option<u64>> {
        #[cfg(target_os = "linux")]
        const MEMLOCK: i32 = 8;
        #[cfg(target_os = "macos")]
        const MEMLOCK: i32 = 6;
        let mut r = Rlimit { cur: 0, max: 0 };
        // SAFETY: getrlimit fills the struct, which has struct rlimit's layout (two 64-bit counts) on the 64-bit Linux and macOS this builds for.
        if unsafe { getrlimit(MEMLOCK, &mut r) } != 0 {
            return None;
        }
        // (RLIM_INFINITY is all ones on Linux, 2^63 - 1 on macOS)
        Some((r.cur < 1 << 62).then_some(r.cur))
    }

    /// macOS's cap on the memory programs wire (sysctl vm.user_wire_limit), where it says.
    #[cfg(target_os = "macos")]
    pub fn user_wire_limit() -> Option<u64> {
        number(c"vm.user_wire_limit")
    }

    /// A sysctl number of 4 or 8 bytes, by name; None where the system does not say.
    #[cfg(target_os = "macos")]
    fn number(name: &std::ffi::CStr) -> Option<u64> {
        let (mut v, mut n) = (0u64, std::mem::size_of::<u64>());
        // SAFETY: the name is a NUL-terminated string; the call writes at most `n` bytes into `v`, which has them, and sets nothing (no new value).
        let ok = unsafe { sysctlbyname(name.as_ptr(), &mut v as *mut u64 as *mut c_void, &mut n, std::ptr::null(), 0) } == 0;
        (ok && (n == 4 || n == 8)).then_some(if n == 4 { v & 0xffff_ffff } else { v })
    }

    /// A sysctl's text, by name; None where the system does not say or says nothing.
    #[cfg(target_os = "macos")]
    pub fn text(name: &std::ffi::CStr) -> Option<String> {
        let mut v = [0u8; 256];
        let mut n = v.len();
        // SAFETY: the name is a NUL-terminated string; the call writes at most `n` bytes into `v`, which has them, and sets nothing (no new value).
        let ok = unsafe { sysctlbyname(name.as_ptr(), v.as_mut_ptr() as *mut c_void, &mut n, std::ptr::null(), 0) } == 0;
        let s = std::ffi::CStr::from_bytes_until_nul(&v).ok()?.to_str().ok()?.trim().to_string();
        (ok && !s.is_empty()).then_some(s)
    }

    /// The Mac's memory in all (hw.memsize) and what is available of it: the share kern.memorystatus_level gives (the percentage of memory the
    /// system counts free or reclaimable, which its memory pressure is read from). None where either is not said.
    #[cfg(target_os = "macos")]
    pub fn memory() -> Option<(u64, u64)> {
        let total = number(c"hw.memsize")?;
        let level = number(c"kern.memorystatus_level").filter(|&l| l <= 100)?;
        Some((total, total / 100 * level))
    }
}

#[cfg(windows)]
#[allow(non_snake_case, clippy::upper_case_acronyms)]
pub mod win {
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[repr(C)]
    struct MemoryRange {
        address: *mut c_void,
        bytes: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn AddDllDirectory(dir: *const u16) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn CreateFileMappingW(file: *mut c_void, attributes: *mut c_void, protect: u32, size_high: u32, size_low: u32, name: *const u16) -> *mut c_void;
        fn MapViewOfFile(mapping: *mut c_void, access: u32, offset_high: u32, offset_low: u32, bytes: usize) -> *mut c_void;
        fn UnmapViewOfFile(address: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn PrefetchVirtualMemory(process: *mut c_void, entries: usize, ranges: *const MemoryRange, flags: u32) -> i32;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
        pub fn GetCurrentProcessorNumber() -> u32;
        fn DeviceIoControl(
            device: *mut c_void,
            code: u32,
            input: *mut c_void,
            in_bytes: u32,
            output: *mut c_void,
            out_bytes: u32,
            returned: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut [usize; 10], bytes: u32) -> i32;
        fn VirtualAlloc(address: *mut c_void, bytes: usize, kind: u32, protect: u32) -> *mut c_void;
        fn VirtualFree(address: *mut c_void, bytes: usize, kind: u32) -> i32;
        fn VirtualLock(address: *const c_void, bytes: usize) -> i32;
        fn VirtualUnlock(address: *const c_void, bytes: usize) -> i32;
        fn GetProcessWorkingSetSize(process: *mut c_void, min: *mut usize, max: *mut usize) -> i32;
        fn SetProcessWorkingSetSize(process: *mut c_void, min: usize, max: usize) -> i32;
        fn GetConsoleMode(console: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(console: *mut c_void, mode: u32) -> i32;
    }

    /// The console told to read this program's escape codes (a dimmed line, a progress line written over): a console that is not told prints them as they are,
    /// `\u{2190}[2m`, which is what cmd.exe's window and Windows Server's do. The two streams that are a console's; a file or a pipe is left as it is.
    pub fn read_escape_codes() {
        const STD_OUTPUT: u32 = -11i32 as u32;
        const STD_ERROR: u32 = -12i32 as u32;
        const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 4;
        for stream in [STD_OUTPUT, STD_ERROR] {
            // SAFETY: this process's own standard handles (null or invalid where it has none: GetConsoleMode then answers 0), and a u32 to fill.
            unsafe {
                let h = GetStdHandle(stream);
                let mut mode = 0u32;
                if GetConsoleMode(h, &mut mode) != 0 && mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING == 0 {
                    SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
                }
            }
        }
    }

    /// `bytes` from `address` locked in RAM: the working set's minimum (which bounds what VirtualLock holds) raised by them first, its maximum with it where
    /// it would be below; the system's refusal where it refuses.
    ///
    /// # Safety
    /// The range lies in memory this process has mapped.
    pub unsafe fn lock(address: *const u8, bytes: usize) -> std::io::Result<()> {
        let (mut min, mut max) = (0usize, 0usize);
        let me = GetCurrentProcess();
        if GetProcessWorkingSetSize(me, &mut min, &mut max) == 0 {
            return Err(std::io::Error::last_os_error());
        }
        // (a page more for the ends of a range that is not whole pages)
        let want = min.saturating_add(bytes).saturating_add(2 << 16);
        if SetProcessWorkingSetSize(me, want, max.max(want)) == 0 {
            return Err(std::io::Error::last_os_error());
        }
        if VirtualLock(address as *const c_void, bytes) == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    /// # Safety
    /// The range was locked by `lock`.
    pub unsafe fn unlock(address: *const u8, bytes: usize) {
        VirtualUnlock(address as *const c_void, bytes);
    }

    /// The process's peak working set in bytes (PROCESS_MEMORY_COUNTERS on 64-bit Windows: cb and a count as the first word, then eight SIZE_Ts, the peak first).
    pub fn peak_working_set() -> Option<u64> {
        let mut c = [0usize; 10];
        // SAFETY: an 80-byte buffer for the 72-byte struct, its size given; the call fills it.
        (unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, 80) } != 0).then_some(c[1] as u64)
    }

    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x1000; // (the program's folder, System32 and the folders AddDllDirectory added: never the current folder or PATH)

    /// A DLL loaded from the program's folder, System32 (the driver's nvcuda.dll) or %CUDA_PATH%\bin (cuBLAS), or from the absolute path given (its own folder
    /// then searched for what it needs): a bare name is never looked for in the current folder, where a planted DLL of that name would load instead.
    ///
    /// # Safety
    /// Loading a library runs its initialization.
    pub unsafe fn load_library(path: &str) -> *mut c_void {
        static DIRS: std::sync::Once = std::sync::Once::new();
        DIRS.call_once(|| {
            if let Some(bin) = std::env::var_os("CUDA_PATH").map(|p| std::path::PathBuf::from(p).join("bin")).filter(|p| p.is_absolute() && p.is_dir()) {
                let w: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(bin.as_os_str()).chain([0]).collect();
                AddDllDirectory(w.as_ptr());
            }
        });
        let w: Vec<u16> = path.encode_utf16().chain([0]).collect();
        let flags = LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | if std::path::Path::new(path).is_absolute() { LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR } else { 0 };
        LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), flags)
    }

    #[repr(C)]
    #[derive(Default)]
    struct CardMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    use crate::ffi::dl;
    use std::ffi::c_int;
    crate::ffi::table! {
        struct Nvml {
            fn nvmlInit_v2() -> c_int;
            fn nvmlDeviceGetHandleByPciBusId_v2(*const c_char, *mut *mut c_void) -> c_int;
            fn nvmlDeviceGetMemoryInfo(*mut c_void, *mut CardMemory) -> c_int;
        }
    }

    /// The memory of the NVIDIA GPU at the PCI address `bus`, (all, used by every program), from the driver's management library (nvml.dll, in System32 with
    /// the driver; what nvidia-smi prints). None where the library or the GPU is not to be had.
    pub fn card_memory(bus: &str) -> Option<(u64, u64)> {
        static NVML: std::sync::OnceLock<Option<Nvml>> = std::sync::OnceLock::new();
        let lib = NVML
            .get_or_init(|| {
                let h = dl::open("nvml.dll").ok()?;
                // SAFETY: the driver's own library, whose functions of these names have these signatures (nvml.h); started once, for the process's life.
                unsafe { Nvml::resolve(h).ok().filter(|l| (l.nvmlInit_v2)() == 0) }
            })
            .as_ref()?;
        let bus = std::ffi::CString::new(bus).ok()?;
        let (mut gpu, mut m) = (std::ptr::null_mut(), CardMemory::default());
        // SAFETY: a NUL-terminated address and host out-pointers of the header's shapes; the handle is the library's own.
        let got = unsafe { (lib.nvmlDeviceGetHandleByPciBusId_v2)(bus.as_ptr(), &mut gpu) == 0 && (lib.nvmlDeviceGetMemoryInfo)(gpu, &mut m) == 0 };
        (got && m.total > 0).then_some((m.total, m.used))
    }

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    /// The whole of an open file mapped read-only (the view keeps the mapping's section: its handle is closed here).
    pub fn map_read(f: &std::fs::File) -> std::io::Result<*mut c_void> {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: a file handle we hold open; the section's handle is closed once the view holds it.
        unsafe {
            let section = CreateFileMappingW(f.as_raw_handle(), std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null());
            if section.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let view = MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0);
            let why = std::io::Error::last_os_error();
            CloseHandle(section);
            if view.is_null() {
                return Err(why);
            }
            Ok(view)
        }
    }

    /// # Safety
    /// `address` is a view `map_read` gave, unmapped once.
    pub unsafe fn unmap(address: *mut c_void) {
        UnmapViewOfFile(address);
    }

    /// Asks the system to read `bytes` from `address` (inside a view) into memory ahead of their use; whether it took the request.
    ///
    /// # Safety
    /// The range lies inside a live view.
    pub unsafe fn prefetch(address: *mut c_void, bytes: usize) -> bool {
        let range = MemoryRange { address, bytes };
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0) != 0
    }

    #[repr(C)]
    struct TimeZoneInformation {
        bias: i32,
        standard_name: [u16; 32],
        standard_date: [u16; 8],
        standard_bias: i32,
        daylight_name: [u16; 32],
        daylight_date: [u16; 8],
        daylight_bias: i32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetTimeZoneInformation(info: *mut TimeZoneInformation) -> u32;
    }

    /// The local time's offset from UTC now, in seconds (east positive), as `localtime_r`'s tm_gmtoff on Unix.
    pub fn utc_offset() -> i64 {
        let mut z = TimeZoneInformation {
            bias: 0,
            standard_name: [0; 32],
            standard_date: [0; 8],
            standard_bias: 0,
            daylight_name: [0; 32],
            daylight_date: [0; 8],
            daylight_bias: 0,
        };
        // SAFETY: a struct of TIME_ZONE_INFORMATION's layout, filled by the call.
        let state = unsafe { GetTimeZoneInformation(&mut z) };
        let bias = z.bias
            + match state {
                1 => z.standard_bias,
                2 => z.daylight_bias,
                _ => 0,
            };
        -(bias as i64) * 60
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn GetHandleInformation(handle: *mut c_void, flags: *mut u32) -> i32;
        fn SetHandleInformation(handle: *mut c_void, mask: u32, flags: u32) -> i32;
    }

    /// `spawn` run while this process's own standard input, output and error are not inheritable, then marked as they were. A process
    /// started to outlive this one would otherwise also hold the caller's pipe (Windows hands a child every inheritable handle, whatever
    /// its own standard handles are), and a caller reading this one's output to its end, `glyd service install | Out-File x`, would wait
    /// for that process to exit. A child given a standard handle by `Stdio::inherit` still gets it: std makes it a copy of its own.
    pub fn without_inherited_std<T>(spawn: impl FnOnce() -> T) -> T {
        const HANDLE_FLAG_INHERIT: u32 = 1;
        // (STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE)
        let mut was = Vec::new();
        for which in [-10i32 as u32, -11i32 as u32, -12i32 as u32] {
            // SAFETY: the process's own standard handles; a missing one is null or INVALID_HANDLE_VALUE and the calls refuse it.
            unsafe {
                let h = GetStdHandle(which);
                let mut flags = 0u32;
                if !h.is_null() && h as isize != -1 && GetHandleInformation(h, &mut flags) != 0 && flags & HANDLE_FLAG_INHERIT != 0 {
                    SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
                    was.push(h);
                }
            }
        }
        let out = spawn();
        for h in was {
            // SAFETY: a handle read above, still this process's.
            unsafe { SetHandleInformation(h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) };
        }
        out
    }

    /// The socket `n` of this process kept from the processes it starts.
    pub fn not_inherited(n: std::os::windows::io::RawSocket) -> std::io::Result<()> {
        const HANDLE_FLAG_INHERIT: u32 = 1;
        // SAFETY: a handle of this process's own, open here; the call changes a flag of it.
        match unsafe { SetHandleInformation(n as *mut c_void, HANDLE_FLAG_INHERIT, 0) } {
            0 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        }
    }

    /// `spawn` run while `socket` is one that a process started now gets too.
    pub fn inherited<T>(socket: &impl std::os::windows::io::AsRawSocket, spawn: impl FnOnce() -> std::io::Result<T>) -> std::io::Result<T> {
        const HANDLE_FLAG_INHERIT: u32 = 1;
        let handle = socket.as_raw_socket() as *mut c_void;
        // SAFETY: a handle of this process's own, open here until after the start; the call changes a flag of it.
        if unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let out = spawn();
        // SAFETY: as above.
        unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) };
        out
    }

    /// A program and all that come from it, held together (a job object of Windows; it may be inside of another).
    pub struct Job(*mut c_void);

    /// JOBOBJECT_EXTENDED_LIMIT_INFORMATION.
    #[repr(C)]
    #[derive(Default)]
    struct JobLimits {
        process_time: i64,
        job_time: i64,
        flags: u32,
        least_working_set: usize,
        most_working_set: usize,
        most_processes: u32,
        affinity: usize,
        priority: u32,
        scheduling: u32,
        io: [u64; 6],
        memory: [usize; 4],
    }

    /// JOBOBJECT_BASIC_ACCOUNTING_INFORMATION.
    #[repr(C)]
    #[derive(Default)]
    struct JobCounts {
        times: [i64; 4],
        page_faults: u32,
        all: u32,
        running: u32,
        ended_by_a_limit: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, bytes: u32) -> i32;
        fn QueryInformationJobObject(job: *mut c_void, class: i32, info: *mut c_void, bytes: u32, wrote: *mut u32) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn TerminateJobObject(job: *mut c_void, code: u32) -> i32;
        fn DuplicateHandle(from: *mut c_void, handle: *mut c_void, to: *mut c_void, made: *mut *mut c_void, access: u32, inherit: i32, options: u32) -> i32;
    }

    #[link(name = "ntdll")]
    extern "system" {
        fn NtResumeProcess(process: *mut c_void) -> i32;
    }

    impl Job {
        /// An empty one. What is in it ends with the last process that has it (`give`), until `let_go`. A program that asks for it at its start leaves it.
        pub fn new() -> std::io::Result<Job> {
            const ENDS_WITH_ITS_LAST_HANDLE: u32 = 0x2000;
            // SAFETY: no name and no attributes; a handle of this process's own, or none.
            let job = Job(unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) });
            match job.0.is_null() {
                true => Err(std::io::Error::last_os_error()),
                false => job.limit(ENDS_WITH_ITS_LAST_HANDLE).map(|()| job),
            }
        }

        fn limit(&self, flags: u32) -> std::io::Result<()> {
            const MAY_BE_LEFT: u32 = 0x800;
            const EXTENDED_LIMITS: i32 = 9;
            let l = JobLimits { flags: flags | MAY_BE_LEFT, ..Default::default() };
            // SAFETY: a handle of this process's own, and a struct of the size said, which is read.
            match unsafe { SetInformationJobObject(self.0, EXTENDED_LIMITS, (&raw const l).cast(), std::mem::size_of_val(&l) as u32) } {
                0 => Err(std::io::Error::last_os_error()),
                _ => Ok(()),
            }
        }

        /// What is in it outlives the processes that have it.
        pub fn let_go(&self) {
            let _ = self.limit(0);
        }

        /// The one that this process was given by the number `n`.
        pub fn given(n: u64) -> Job {
            Job(n as usize as *mut c_void)
        }

        /// It is `process`'s too: its number there.
        pub fn give(&self, process: &std::process::Child) -> std::io::Result<u64> {
            use std::os::windows::io::AsRawHandle;
            const AS_THIS_ONE: u32 = 2;
            let mut there = std::ptr::null_mut();
            // SAFETY: handles of this process's own, open here; the number that is written is of the other process.
            let r = unsafe { DuplicateHandle(GetCurrentProcess(), self.0, process.as_raw_handle().cast(), &mut there, 0, 0, AS_THIS_ONE) };
            if r == 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(there as usize as u64)
            }
        }

        /// `c` started in it. (One that cannot be held so runs all the same.)
        pub fn start(&self, c: &mut std::process::Command) -> std::io::Result<std::process::Child> {
            use std::os::windows::{io::AsRawHandle, process::CommandExt};
            const SUSPENDED: u32 = 4;
            let mut child = c.creation_flags(SUSPENDED).spawn()?;
            let process = child.as_raw_handle().cast();
            // (nothing of it has run until it is in the job, so nothing that it starts is outside)
            // SAFETY: handles of this process's own, open here.
            let r = unsafe {
                AssignProcessToJobObject(self.0, process);
                NtResumeProcess(process)
            };
            if r < 0 {
                let _ = child.kill();
                return Err(std::io::Error::other(format!("Windows did not let it run: {r:#x}")));
            }
            Ok(child)
        }

        /// How many run in it.
        pub fn running(&self) -> u32 {
            const COUNTS: i32 = 1;
            let mut c = JobCounts::default();
            // SAFETY: a handle of this process's own, and a struct of the size said, which is written.
            let r = unsafe { QueryInformationJobObject(self.0, COUNTS, (&raw mut c).cast(), std::mem::size_of_val(&c) as u32, std::ptr::null_mut()) };
            if r == 0 {
                0
            } else {
                c.running
            }
        }

        /// All of them ended, at once.
        pub fn end(&self) {
            // SAFETY: a handle of this process's own.
            unsafe { TerminateJobObject(self.0, 1) };
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            // SAFETY: a handle of this process's own, which nothing else closes.
            unsafe { CloseHandle(self.0) };
        }
    }

    /// The file marked sparse (FSCTL_SET_SPARSE); a refusal leaves it as it was, only slower to fill out of order.
    pub fn set_sparse(f: &std::fs::File) {
        use std::os::windows::io::AsRawHandle;
        let mut got = 0u32;
        // SAFETY: a file handle we hold open; the control takes no buffers.
        unsafe { DeviceIoControl(f.as_raw_handle(), 0x0009_00C4, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, &mut got, std::ptr::null_mut()) };
    }

    /// RTL_OSVERSIONINFOW.
    #[repr(C)]
    struct OsVersion {
        size: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform: u32,
        pack: [u16; 128],
    }

    #[link(name = "ntdll")]
    extern "system" {
        fn RtlGetVersion(info: *mut OsVersion) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(key: isize, sub: *const u16, value: *const u16, flags: u32, kind: *mut u32, data: *mut c_void, bytes: *mut u32) -> i32;
    }

    /// Windows' own version and build (RtlGetVersion, which tells a program without a manifest the truth, as GetVersionEx does not).
    pub fn version() -> Option<String> {
        let mut v = OsVersion { size: std::mem::size_of::<OsVersion>() as u32, major: 0, minor: 0, build: 0, platform: 0, pack: [0; 128] };
        // SAFETY: a struct of the size its first field says, filled by the call.
        (unsafe { RtlGetVersion(&mut v) } == 0).then(|| format!("{}.{}.{}", v.major, v.minor, v.build))
    }

    /// The processor's name as the registry has it (HKLM's `HARDWARE\DESCRIPTION\System\CentralProcessor\0`, ProcessorNameString).
    pub fn processor() -> Option<String> {
        const LOCAL_MACHINE: isize = 0x8000_0002u32 as i32 as isize;
        const TEXT_ONLY: u32 = 2; // (RRF_RT_REG_SZ)
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (sub, value) = (wide(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"), wide("ProcessorNameString"));
        let mut text = [0u16; 128];
        let mut bytes = std::mem::size_of_val(&text) as u32;
        // SAFETY: two NUL-terminated names and a buffer of the bytes said; the call writes at most those, ended by a NUL.
        let r =
            unsafe { RegGetValueW(LOCAL_MACHINE, sub.as_ptr(), value.as_ptr(), TEXT_ONLY, std::ptr::null_mut(), text.as_mut_ptr() as *mut c_void, &mut bytes) };
        let s = String::from_utf16_lossy(&text[..text.iter().position(|&c| c == 0)?]).trim().to_string();
        (r == 0 && !s.is_empty()).then_some(s)
    }

    /// Physical memory: the total and what is available, in bytes.
    pub fn memory() -> Option<(u64, u64)> {
        status().map(|s| (s.total_phys, s.avail_phys))
    }

    /// The commit limit and what is free of it, in bytes (the call names them after the page file; they are RAM and page file together).
    pub fn commit() -> Option<(u64, u64)> {
        status().map(|s| (s.total_page_file, s.avail_page_file))
    }

    fn status() -> Option<MemoryStatusEx> {
        let mut s = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: a struct of the size its length says.
        (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some(s)
    }

    /// Memory committed and never touched, in blocks (src/room.rs): it counts in the commit charge and takes no RAM. Dropped, all of it is given back.
    pub struct Committed(Vec<(*mut c_void, usize)>);

    impl Committed {
        /// None held yet, with the list's own room for `blocks` of them (the list is not to grow while memory is short).
        pub fn with_room_for(blocks: usize) -> Committed {
            Committed(Vec::with_capacity(blocks))
        }

        /// A block of `bytes` more: whether Windows gave it.
        pub fn take(&mut self, bytes: usize) -> bool {
            const COMMIT_AND_RESERVE: u32 = 0x1000 | 0x2000;
            const PAGE_READWRITE: u32 = 0x04;
            // SAFETY: a new range of the system's choosing, which nothing reads or writes; null where it is refused.
            let p = unsafe { VirtualAlloc(std::ptr::null_mut(), bytes, COMMIT_AND_RESERVE, PAGE_READWRITE) };
            if !p.is_null() {
                self.0.push((p, bytes));
            }
            !p.is_null()
        }

        /// The last block given back: its bytes; 0 where none is held.
        pub fn give(&mut self) -> usize {
            const RELEASE: u32 = 0x8000;
            let Some((p, bytes)) = self.0.pop() else { return 0 };
            // SAFETY: a range `take` was given, released once and whole (the size is then 0, as the call asks).
            unsafe { VirtualFree(p, 0, RELEASE) };
            bytes
        }
    }

    impl Drop for Committed {
        fn drop(&mut self) {
            while self.give() > 0 {}
        }
    }

    /// The registry's PagingFiles (HKLM's `SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management`), its lines.
    pub fn page_files() -> Option<Vec<String>> {
        const LOCAL_MACHINE: isize = 0x8000_0002u32 as i32 as isize;
        const LINES_ONLY: u32 = 0x20; // (RRF_RT_REG_MULTI_SZ)
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (sub, value) = (wide(r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"), wide("PagingFiles"));
        let mut text = [0u16; 2048];
        let mut bytes = std::mem::size_of_val(&text) as u32;
        // SAFETY: two NUL-terminated names and a buffer of the bytes said; the call writes at most those.
        let r = unsafe {
            RegGetValueW(LOCAL_MACHINE, sub.as_ptr(), value.as_ptr(), LINES_ONLY, std::ptr::null_mut(), text.as_mut_ptr() as *mut c_void, &mut bytes)
        };
        let said = &text[..(bytes as usize / 2).min(text.len())];
        (r == 0).then(|| said.split(|&c| c == 0).map(|l| String::from_utf16_lossy(l).trim().to_string()).filter(|l| !l.is_empty()).collect())
    }
}

#[cfg(test)]
mod socket_tests {
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    /// A program that is started while a connection has a second handle does not get it: the connection ends as it is closed here, and not as that program ends; and a listener's port is
    /// nobody's once it is closed.
    #[test]
    fn a_started_program_has_no_handle_of_a_connection_or_a_listener() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let mut c = TcpStream::connect(at).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let (s, _) = l.accept().unwrap();
        let (second, listener) = (super::another(&s).unwrap(), super::another(&l).unwrap());
        assert_eq!((second.peer_addr().unwrap(), listener.local_addr().unwrap()), (c.local_addr().unwrap(), at));
        let mut waits = if cfg!(windows) { Command::new("ping") } else { Command::new("sleep") };
        waits.args(if cfg!(windows) { &["-n", "8", "127.0.0.1"][..] } else { &["7"] });
        let mut program = waits.stdin(Stdio::null()).stdout(Stdio::null()).spawn().unwrap();
        drop((s, second));
        let since = Instant::now();
        assert_eq!(c.read(&mut [0; 1]).unwrap(), 0, "the connection's end");
        assert!(since.elapsed() < Duration::from_secs(3), "it ends as it is closed: {:?}", since.elapsed());
        drop((l, listener));
        assert!(TcpStream::connect_timeout(&at, Duration::from_secs(3)).is_err(), "nobody listens there any more");
        assert!(program.try_wait().unwrap().is_none(), "the program ran all the while");
        let _ = program.kill();
        let _ = program.wait();
    }
}

#[cfg(all(test, windows))]
mod win_tests {
    /// Windows says its commit limit, no less than what is free of it; blocks are taken and given back, and more than any computer has is refused; the page
    /// files' setting is read.
    #[test]
    fn windows_says_and_gives_what_programs_may_commit() {
        let (limit, left) = super::commit().expect("the commit limit");
        assert!(limit >= 1 << 30 && left <= limit, "{limit} {left}");
        let mut c = super::win::Committed::with_room_for(2);
        assert!(c.take(1 << 20) && c.take(2 << 20) && !c.take(1 << 46));
        assert_eq!((c.give(), c.give(), c.give()), (2 << 20, 1 << 20, 0));
        let files = super::page_files().expect("the setting");
        println!("{files:?}: {:?}", crate::room::page_file(&files));
    }
}

/// What this process says on its standard error, kept off the terminal while another program has the screen there: it goes to the end of the file `to`, and with it what the
/// programs say that are started meanwhile. The terminal has it again once this is dropped.
#[cfg(any(unix, windows))]
pub struct Aside {
    /// The terminal's own.
    #[cfg(unix)]
    before: std::os::fd::OwnedFd,
    #[cfg(windows)]
    before: *mut std::ffi::c_void,
    #[cfg(windows)]
    _to: std::fs::File,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
    fn SetStdHandle(which: u32, handle: *mut std::ffi::c_void) -> i32;
}

/// (the fit calculator, in a web page: no terminal, and no program that has it)
#[cfg(not(any(unix, windows)))]
pub struct Aside;

#[cfg(not(any(unix, windows)))]
impl Aside {
    pub fn to(_: &std::path::Path) -> std::io::Result<Aside> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

/// STD_ERROR_HANDLE
#[cfg(windows)]
const STANDARD_ERROR: u32 = -12i32 as u32;

#[cfg(any(unix, windows))]
impl Aside {
    pub fn to(at: &std::path::Path) -> std::io::Result<Aside> {
        let mut o = std::fs::OpenOptions::new();
        o.append(true).create(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let to = o.open(at)?;
        #[cfg(unix)]
        {
            use std::os::fd::{AsRawFd, FromRawFd};
            // SAFETY: a new descriptor of this process's standard error, which the programs it starts do not get.
            let before = unsafe { libc::fcntl(2, libc::F_DUPFD_CLOEXEC, 3) };
            if before < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: it was made above, and nothing else has it.
            let before = unsafe { std::os::fd::OwnedFd::from_raw_fd(before) };
            // SAFETY: both are open; the standard error is the file from here on.
            if unsafe { libc::dup2(to.as_raw_fd(), 2) } < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Aside { before })
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            // SAFETY: the system's own calls; the file's handle is open for as long as this is.
            let before = unsafe { GetStdHandle(STANDARD_ERROR) };
            // SAFETY: as above.
            if unsafe { SetStdHandle(STANDARD_ERROR, to.as_raw_handle().cast()) } == 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Aside { before, _to: to })
        }
    }
}

#[cfg(any(unix, windows))]
impl Drop for Aside {
    fn drop(&mut self) {
        // SAFETY: what was the standard error before, which this has kept open.
        #[cfg(unix)]
        unsafe {
            libc::dup2(std::os::fd::AsRawFd::as_raw_fd(&self.before), 2);
        }
        // SAFETY: as above; the file is closed after it.
        #[cfg(windows)]
        unsafe {
            SetStdHandle(STANDARD_ERROR, self.before);
        }
    }
}

#[cfg(test)]
mod system_tests {
    use super::cpu_of;

    /// An Arm computer's /proc/cpuinfo has numbers and no name (AWS's Graviton2 and Graviton4, a DGX Spark's two kinds of core): the core is named by them, and one
    /// not in the table by its numbers. An x86 computer's is its `model name`, whatever else stands there.
    #[test]
    fn a_processor_is_named_on_arm_too() {
        let core = |maker: &str, part: &str| {
            format!("processor\t: 0\nBogoMIPS\t: 243.75\nCPU implementer\t: {maker}\nCPU architecture: 8\nCPU variant\t: 0x3\nCPU part\t: {part}\n\n")
        };
        assert_eq!(cpu_of(&core("0x41", "0xd0c").repeat(8)).as_deref(), Some("Arm Neoverse N1"));
        assert_eq!(cpu_of(&core("0x41", "0xd4f")).as_deref(), Some("Arm Neoverse V2"));
        assert_eq!(cpu_of(&core("0x6d", "0xd49")).as_deref(), Some("Azure Cobalt 100"));
        let spark = core("0x41", "0xd85").repeat(10) + &core("0x41", "0xd87").repeat(10);
        assert_eq!(cpu_of(&spark).as_deref(), Some("10 Arm Cortex-X925 and 10 Arm Cortex-A725"));
        assert_eq!(cpu_of(&core("0x99", "0x123")).as_deref(), Some("Arm core 0x123 of maker 0x99"));
        let amd = "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel\t\t: 97\nmodel name\t: AMD Ryzen 7 7800X3D 8-Core Processor\nmodel name\t: other\n";
        assert_eq!(cpu_of(amd).as_deref(), Some("AMD Ryzen 7 7800X3D 8-Core Processor"));
        assert_eq!((cpu_of("processor\t: 0\nBogoMIPS\t: 2.00\n"), cpu_of("model name\t:\n")), (None, None));
    }

    /// This computer says its kernel and its processor on every system the engine is built for (Windows and an Arm Linux said neither, or not the second).
    #[test]
    fn this_computer_says_what_it_is() {
        let (kernel, cpu) = (super::kernel_release().expect("a kernel's release"), super::cpu_name().expect("a processor's name"));
        assert!(kernel.starts_with(|c: char| c.is_ascii_digit()) && kernel.contains('.'), "{kernel}");
        assert!(!cpu.trim().is_empty() && cpu.trim() == cpu && !cpu.contains('\0'), "{cpu:?}");
    }
}

#[cfg(all(test, target_os = "macos"))]
mod mac_tests {
    /// A Mac says its memory through sysctl, in all (hw.memsize) and what is available of it, and the plans read it as Linux's MemTotal and
    /// MemAvailable (the CPU backend's plan on a Mac stands on it).
    #[test]
    fn a_mac_says_its_memory() {
        let (total, avail) = super::unix::memory().expect("a Mac's memory");
        assert!(total >= 1 << 30 && avail <= total, "{total} {avail}");
        let text = super::meminfo().expect("its text");
        assert_eq!(crate::offload::parse_meminfo(&text), Some(avail / 1024 * 1024));
    }
}

/// A file's bytes held in the computer's memory: mapped, read in, and locked there where the account may lock that much (else they stay as the page
/// cache keeps them). While it is held, a program that reads the file reads memory, not the disk. Dropped, the memory is the system's again.
pub struct HeldFile {
    #[cfg(unix)]
    ptr: *mut std::ffi::c_void,
    len: usize,
    locked: bool,
}

// SAFETY: the mapping is read-only and owned by this value alone; nothing is written through it and it is unmapped once, when the value is dropped.
unsafe impl Send for HeldFile {}
// SAFETY: as above: shared reads of a read-only mapping.
unsafe impl Sync for HeldFile {}

impl HeldFile {
    /// The bytes held, and whether they are locked in memory.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn locked(&self) -> bool {
        self.locked
    }
}

/// `path`'s bytes held in memory (`HeldFile`). Err: the file cannot be opened or mapped, or this system has no such holding (Windows).
pub fn hold_file(path: &std::path::Path) -> std::io::Result<HeldFile> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let f = std::fs::File::open(path)?;
        let len = usize::try_from(f.metadata()?.len()).map_err(std::io::Error::other)?;
        if len == 0 {
            return Ok(HeldFile { ptr: std::ptr::null_mut(), len: 0, locked: false });
        }
        // SAFETY: a read-only shared mapping of an open file of `len` bytes; the result is checked against MAP_FAILED before it is used.
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `ptr` is a live mapping of `len` bytes; mlock reads it in and holds it, and where it is refused (the account's limit) the pages are
        // read in by touching one byte of each, which stays within the mapping.
        let locked = unsafe { libc::mlock(ptr, len) } == 0;
        if !locked {
            let page = 4096;
            let mut sum = 0u8;
            let mut at = 0;
            while at < len {
                // SAFETY: `at < len`, inside the mapping.
                sum = sum.wrapping_add(unsafe { std::ptr::read_volatile((ptr as *const u8).add(at)) });
                at += page;
            }
            std::hint::black_box(sum);
        }
        Ok(HeldFile { ptr, len, locked })
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "files are not held in memory on this system"))
    }
}

impl Drop for HeldFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.len > 0 {
            // SAFETY: the mapping made in `hold_file`, unmapped once (a locked range is unlocked by its unmapping).
            unsafe { libc::munmap(self.ptr, self.len) };
        }
    }
}
