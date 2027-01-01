//! The Unix socket listener (`glyd serve --uds PATH`, #586): the API on a socket in the file system, for programs on this computer that are the account's own
//! (a gateway beside it, a sidecar, a script), with no port.
//!
//! The socket is the owner's alone, from the first moment it exists at its path, and the process's umask is never touched (it is the process's: a folder or a file
//! another thread makes in that moment must get the mode its umask gives, #1383). The socket is made inside a fresh folder of mode 0700, made in the socket's own
//! (checked) folder with `mkdir`'s own mode argument, which only this account can enter: it is bound there, given mode 0600 (`chmod` on the path inside that folder,
//! where no other account can reach it), checked (a socket, ours, 0600), and only then given its name in the socket's folder, by a hard link (`link` takes a name
//! that is not there and never replaces what is: a file or a socket put at the path since is not overwritten, which a `rename` would do). The private name and folder
//! are then taken away; the one node has its name at the path alone, and was never connectable by another account under any name. The socket is checked at once
//! (a socket, ours, 0600) before the listener is used. What is at the path first is looked at without following a link (`symlink_metadata`): nothing there is the common case; a socket of ours that nobody answers on
//! (the one a server that was killed left) is replaced; a socket somebody answers on is a server that runs, and the start is refused; anything else (a file, a link, a
//! folder, another account's socket) is refused and left as it is, never deleted. The folder the socket is in is
//! resolved (links followed, once) and the socket is made at the resolved path; that folder and every folder above it up to `/` must be this account's or root's, and
//! none may be one the group or others can write unless it is sticky and above the socket's own folder (as `/tmp`, where the entry below must be this account's or root's; the
//! socket's own folder is the account's alone, sticky or not, so a socket is made in a folder of one's own in `/tmp`, not in `/tmp`): another account that owns or
//! can write one could rename the folder or put a socket of its own in the socket's place, and a client would send its API key there. The chain is looked at before
//! anything is asked of what is in the folder, again right before the socket is made, and once more after, where the folder must be the same one. The node is removed when the process ends (`remove_ours`: on exit, and on SIGINT and SIGHUP), and only if it is still the
//! node this process made (its device and inode), a socket.
//!
//! What it does not do: it takes no TLS (the socket is the owner's, the process's TLS flags are refused with it, `cli::unix_check`), and a request over it comes from no
//! address, so the requests that manage the server (which are taken from this computer's own address, with the account's secret) are not served on it.

use std::io;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::time::Duration;

/// How long a socket found at the path is given to answer a connection before it is taken for one that runs (a server whose queue of connections is full does not
/// answer in time, and it is not one nobody answers on).
const PROBE: Duration = Duration::from_secs(2);

/// The longest path (in bytes) the system's socket address holds, with the end mark.
fn longest() -> usize {
    // SAFETY: an all-zero sockaddr_un is a valid value of the struct (plain integers and a byte array).
    let a: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    a.sun_path.len() - 1
}

/// The account this process runs as.
fn me() -> u32 {
    // SAFETY: geteuid takes nothing and cannot fail.
    unsafe { libc::geteuid() }
}

/// Whether a connection's peer (its account, as the system says it for the connection: `SO_PEERCRED`, `LOCAL_PEERCRED`) is the account this server runs as, or root: a
/// check beside the socket's mode (0600), for a file system or a mount that does not keep the mode.
pub(crate) fn same_account(uid: u32) -> bool {
    uid == me() || uid == 0
}

/// Whether the node at `path` is a socket of the account's own that nobody answers on (a refused connection is the whole sign: any other answer, a connection
/// taken or one that waits, is a server that runs, and any other failure is not known to be none).
fn stale(path: &Path) -> Result<bool, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    let at = path.to_path_buf();
    // (a connection that waits, for a queue that is full, is not waited for here for ever: it is a server's)
    std::thread::spawn(move || {
        let _ = tx.send(UnixStream::connect(&at).map(drop));
    });
    match rx.recv_timeout(PROBE) {
        Ok(Ok(())) => Ok(false),
        Ok(Err(e)) if e.kind() == io::ErrorKind::ConnectionRefused => Ok(true),
        // (gone as it was looked at: nothing is in the way)
        Ok(Err(e)) if e.kind() == io::ErrorKind::NotFound => Ok(true),
        Ok(Err(e)) => Err(format!("{}: cannot tell whether a server answers on it ({e}): glyd does not replace it", path.display())),
        Err(_) => Ok(false),
    }
}

/// What is wrong with a folder of the chain from the socket's folder up to `/` (`checked_folder`), by its owner and mode and the owner of the entry below it.
#[derive(Debug, PartialEq, Eq)]
enum Fault {
    /// Owned by an account that is neither this process's nor root: it can rename the folder or take what is in it away, whatever its mode says to others.
    Owner,
    /// Writable by the group or others, with no sticky bit: they can rename what is in it or put their own in its place.
    Writable,
    /// Sticky, so that its entries are their owners' to rename, and the entry below it is another account's.
    Entry,
    /// The socket's own folder, writable by the group or others although it is sticky: the sticky bit is for a folder many share (`/tmp`) that holds a folder of one's
    /// own, not for the socket's folder, where the other accounts that can write could put files of their own beside the socket and a client's key is only as safe as
    /// that folder is private.
    Shared,
}

/// Whether a folder of `owner` and `mode` (the file's full mode) may be in the chain of a socket's folder for the account `me`, where the entry below it is owned
/// by `below` (None: there is none yet, the socket is being made). Root's own, and this account's; and not one the group or others can write, unless it is sticky
/// (`/tmp`), where only an entry's owner may rename it, so that the entry below must be this account's or root's. The socket's own folder (`own`) is not let be
/// writable by the group or others even where it is sticky: the sticky rule is for the folders above it.
fn folder_fault(owner: u32, mode: u32, me: u32, below: Option<u32>, own: bool) -> Option<Fault> {
    let shared = mode & 0o022 != 0;
    if owner != me && owner != 0 {
        Some(Fault::Owner)
    } else if shared && mode & 0o1000 == 0 {
        Some(Fault::Writable)
    } else if shared && own {
        Some(Fault::Shared)
    } else if shared && below.is_some_and(|b| b != me && b != 0) {
        Some(Fault::Entry)
    } else {
        None
    }
}

/// The folder `dir` the socket is made in, resolved (links followed once, here: the socket is made at the resolved path), and looked at as far as `/`: it and every
/// folder above it must be this account's or root's, and none may be one the group or others can write unless it is sticky and above the socket's own folder
/// (`folder_fault`: the socket's own folder is the account's alone, sticky or not). Another account that
/// owns or can write a folder of the chain can rename it, or put a socket of its own where this one is expected, and a client would send its key there. Returns the
/// resolved folder and its device and inode (looked at again right before the socket is made, and after). Err: which folder and why, and what to do.
fn checked_folder(dir: &Path) -> Result<(PathBuf, (u64, u64)), String> {
    let real = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let me = me();
    let (mut below, mut ident) = (None, None);
    for d in real.ancestors() {
        let m = std::fs::symlink_metadata(d).map_err(|e| format!("{}: {e}", d.display()))?;
        if !m.is_dir() {
            return Err(format!("{}: not a folder", d.display()));
        }
        if let Some(f) = folder_fault(m.uid(), m.permissions().mode(), me, below, d == real) {
            let which = if d == real { "the socket's folder".to_string() } else { format!("a folder above the socket's, {}", real.display()) };
            let (why, fix) = match f {
                Fault::Owner => (
                    format!("owned by another account (uid {})", m.uid()),
                    "it could rename the folder or put a socket of its own where this one is expected, and a client would send the API key there. Use a folder under one you own, \
                     only you can write (mkdir -m 700 ~/.glyd)",
                ),
                Fault::Writable => (
                    "writable by the group or others, with no sticky bit".to_string(),
                    "they could rename what is in it or put a socket of their own where this one is expected, and a client would send the API key there. Take the write bit \
                     away (chmod go-w FOLDER), or use a folder only you can write (mkdir -m 700 ~/.glyd)",
                ),
                Fault::Shared => (
                    "writable by the group or others (its sticky bit does not make it the socket's alone)".to_string(),
                    "the socket's own folder must be one only you can write: others who can write it could put files of their own beside the socket. Make a folder of your \
                     own in it (mkdir -m 700 FOLDER/glyd) and give the socket's path there, or take the write bit away (chmod go-w FOLDER)",
                ),
                Fault::Entry => (
                    "sticky, with an entry below it that is another account's".to_string(),
                    "another account owns what leads to the socket and could rename it. Use a folder only you can write (mkdir -m 700 ~/.glyd)",
                ),
            };
            return Err(format!("{}: {which} is {why}: {fix}", d.display()));
        }
        ident.get_or_insert((m.dev(), m.ino()));
        below = Some(m.uid());
    }
    Ok((real, ident.expect("a path has a folder")))
}

/// A listener on a socket at `path`, made as the module's text says: owner-only from the first moment, an old socket nobody answers on replaced, nothing else at
/// the path touched. Err: why not, in words.
pub(crate) fn bind(path: &Path) -> Result<(UnixListener, PathBuf), String> {
    if path.as_os_str().is_empty() || path.as_os_str().to_string_lossy().ends_with('/') {
        return Err(format!("{}: a socket's path names a file, not a folder", path.display()));
    }
    let path = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let name = path.file_name().ok_or_else(|| format!("{}: a socket's path names a file, not a folder", path.display()))?.to_owned();
    let dir = path.parent().ok_or_else(|| format!("{}: no folder to make it in", path.display()))?;
    // (the socket's folder may not be there yet, as ~/.glyd is not at first: it is made for this account alone, in a folder that is there, and looked at as any other)
    let made = match std::fs::DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => false,
        Err(e) => return Err(format!("{}: the folder is not there and cannot be made ({e})", dir.display())),
    };
    // (the folder resolved and looked at before anything is asked of what is in it, and the socket made at the resolved path: a link in the path is followed here, once)
    let (dir, ident) = checked_folder(dir).inspect_err(|_| {
        if made {
            let _ = std::fs::remove_dir(dir);
        }
    })?;
    // (the private folders a start killed in its bind left there, ours and empty: taken away)
    clear_left(&dir);
    let path = dir.join(name);
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str()).len();
    if bytes > longest() {
        return Err(format!("{}: {bytes} bytes, and a socket's path may be at most {} on this system: give a shorter one", path.display(), longest()));
    }
    match std::fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", path.display())),
        Ok(m) if !m.file_type().is_socket() => {
            let what = if m.file_type().is_symlink() {
                "a link"
            } else if m.is_dir() {
                "a folder"
            } else {
                "a file"
            };
            return Err(format!("{}: {what} is there, not a socket: glyd does not remove it (give another path, or take it away yourself)", path.display()));
        }
        Ok(m) if m.uid() != me() => return Err(format!("{}: a socket of another account is there: glyd does not remove it", path.display())),
        Ok(m) => {
            if !stale(&path)? {
                return Err(format!("{}: a server is listening on it already (give another path, or stop that server)", path.display()));
            }
            // (once more, as it is taken away: still the node that was looked at, and still a socket; a file put there meanwhile is left)
            match std::fs::symlink_metadata(&path) {
                Ok(n) if n.file_type().is_socket() && n.dev() == m.dev() && n.ino() == m.ino() => {
                    std::fs::remove_file(&path).map_err(|e| format!("{}: the old socket cannot be removed: {e}", path.display()))?
                }
                Ok(_) => return Err(format!("{}: changed as it was looked at: glyd does not remove it", path.display())),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        }
    }
    // (right before the socket is made: the chain looked at again, and it is the folder that was looked at first)
    let again = checked_folder(&dir)?;
    if again != (dir.clone(), ident) {
        return Err(format!("{}: the folder changed as it was looked at: glyd does not make the socket there", dir.display()));
    }
    // (the socket is made inside a private folder of its own, and takes its name in the socket's folder once it is private and checked: the process's umask is not touched)
    let work = private_folder(&dir, bytes)?;
    let made = make_in(&work, &path);
    // (the private name and folder go whatever came of it: the socket has its name at the path now, or is not made)
    let _ = std::fs::remove_file(work.join(SOCKET));
    let _ = std::fs::remove_dir(&work);
    let listener = made?;
    // (and the folder is still the one that was looked at: a folder that was swapped as the socket was made is refused, the node taken away)
    if checked_folder(&dir).map(|(d, i)| (d, i)).ok() != Some((dir.clone(), ident)) {
        discard(&path);
        return Err(format!("{}: the folder changed as the socket was made: glyd does not use it", dir.display()));
    }
    Ok((listener, path))
}

/// The name of the socket inside the private folder it is first made in.
const SOCKET: &str = "s";

/// What a private folder's name takes beyond the folder it is made in: `/` and its name (a dot, `g` and 8 hex digits), then `/` and `SOCKET`.
const PRIVATE_NAME: usize = 1 + 10 + 1 + SOCKET.len();

/// A fresh folder in `dir` (the socket's own folder, checked) that only this account can enter: made by `mkdir` with mode 0700 as its own argument (never a
/// `chmod` after, and never the process's umask changed), with a name of 32 random bits tried again where it is taken, and looked at (a folder, ours, 0700: a
/// umask that takes the owner's bits away is put right on the new folder, which nobody else can reach before). `final_bytes`: the length of the socket's path,
/// which with the private folder in it is `PRIVATE_NAME` more. Err: why not, in words.
fn private_folder(dir: &Path, final_bytes: usize) -> Result<PathBuf, String> {
    use std::io::Read;
    use std::os::unix::fs::DirBuilderExt;
    let dir_bytes = std::os::unix::ffi::OsStrExt::as_bytes(dir.as_os_str()).len();
    if dir_bytes + PRIVATE_NAME > longest() {
        return Err(format!(
            "{}: {final_bytes} bytes, and the socket is first made in a private folder beside it, which takes {PRIVATE_NAME} more: a socket's path may be at most {} on this system: give a shorter one",
            dir.display(),
            longest()
        ));
    }
    for _ in 0..16 {
        let mut r = [0u8; 4];
        std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut r)).map_err(|e| format!("/dev/urandom: {e}"))?;
        let work = dir.join(format!(".g{:08x}", u32::from_le_bytes(r)));
        match std::fs::DirBuilder::new().mode(0o700).create(&work) {
            Ok(()) => {
                let mut m = std::fs::symlink_metadata(&work).map_err(|e| format!("{}: {e}", work.display()))?;
                if m.is_dir() && m.uid() == me() && m.permissions().mode() & 0o777 != 0o700 {
                    std::fs::set_permissions(&work, std::fs::Permissions::from_mode(0o700)).map_err(|e| format!("{}: {e}", work.display()))?;
                    m = std::fs::symlink_metadata(&work).map_err(|e| format!("{}: {e}", work.display()))?;
                }
                if !m.is_dir() || m.uid() != me() || m.permissions().mode() & 0o777 != 0o700 {
                    let _ = std::fs::remove_dir(&work);
                    return Err(format!("{}: the private folder for the socket was not made as a folder of the account's alone, mode 700", work.display()));
                }
                return Ok(work);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", work.display())),
        }
    }
    Err(format!("{}: no private folder for the socket could be made", dir.display()))
}

/// How old a private folder (`private_folder`) must be before a start takes it for one a killed start left: a start that runs holds its own for a moment.
const LEFT_AGE: Duration = Duration::from_secs(60);

/// Whether `name` is a private folder's (`private_folder`): a dot, `g` and 8 lowercase hex digits.
fn private_name(name: &std::ffi::OsStr) -> bool {
    let b = std::os::unix::ffi::OsStrExt::as_bytes(name);
    b.len() == 10 && b.starts_with(b".g") && b[2..].iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

/// The private folders (`private_folder`) a start that was killed in its bind left in the socket's folder `dir` (checked) taken away (#1329): only one of a
/// private folder's name, a folder (looked at without following a link), this account's, mode 0700, older than `LEFT_AGE` (so never a start's that runs),
/// and empty (`rmdir`, which takes away nothing else: a folder that holds anything, or a link, is left). Nothing else in `dir` is touched.
fn clear_left(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        if !private_name(&e.file_name()) {
            continue;
        }
        let path = e.path();
        let Ok(m) = std::fs::symlink_metadata(&path) else { continue };
        let old = m.modified().ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age >= LEFT_AGE);
        if m.file_type().is_dir() && m.uid() == me() && m.permissions().mode() & 0o777 == 0o700 && old {
            take_left_socket(&path);
            let _ = std::fs::remove_dir(&path);
        }
    }
}

/// In a private folder a killed start left (`clear_left`), the socket it was making (`SOCKET`), taken away where it is the folder's one entry and a socket of
/// this account's that nobody answers on (`stale`): the folder opened once without following a link and checked on that handle (a folder, ours, 0700), the
/// socket looked at and taken away through it, and only if it is still the node that was asked: a start killed after its bind leaves it so, and the
/// folder is then not empty. Anything else in the folder, or another entry beside it, is left (and so is the folder).
fn take_left_socket(work: &Path) {
    use std::os::fd::{AsRawFd, FromRawFd};
    // (the folder opened once without following a link, and checked on that handle: a folder, ours, 0700; what is in it is then looked at and taken away
    // through the handle, so that a folder swapped for a link cannot make a start take a socket elsewhere away)
    let Ok(c) = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(work.as_os_str())) else { return };
    // SAFETY: a C string that lives through the call; the descriptor returned is owned by the File made of it alone.
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC) };
    if fd < 0 {
        return;
    }
    // SAFETY: `fd` was just opened and nothing else holds it.
    let dir = unsafe { std::fs::File::from_raw_fd(fd) };
    let Ok(dm) = dir.metadata() else { return };
    if !dm.is_dir() || dm.uid() != me() || dm.permissions().mode() & 0o777 != 0o700 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(work) else { return };
    let names: Vec<_> = entries.flatten().take(2).map(|e| e.file_name()).collect();
    if names.len() != 1 || names[0] != SOCKET {
        return;
    }
    let name = std::ffi::CString::new(SOCKET).expect("a plain name");
    // (the socket's node as the handle's folder holds it, without following a link)
    let at = |out: &mut libc::stat| {
        // SAFETY: the folder's descriptor is open, `name` lives through the call, `out` is a stat to fill.
        unsafe { libc::fstatat(dir.as_raw_fd(), name.as_ptr(), out, libc::AT_SYMLINK_NOFOLLOW) == 0 }
    };
    // SAFETY: a zeroed stat is a valid value to be filled.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    #[allow(clippy::unnecessary_cast)]
    let is_ours = |st: &libc::stat| (st.st_mode as u32 & libc::S_IFMT as u32) == libc::S_IFSOCK as u32 && st.st_uid as u32 == me();
    if !at(&mut st) || !is_ours(&st) {
        return;
    }
    let s = work.join(SOCKET);
    // (nobody answers on it, asked by its path: the node asked is the handle's, before and after)
    #[allow(clippy::unnecessary_cast)]
    let node_of = |st: &libc::stat| (st.st_dev as u64, st.st_ino as u64);
    if node(&s) != Some(node_of(&st)) || !matches!(stale(&s), Ok(true)) {
        return;
    }
    // SAFETY: a zeroed stat is a valid value to be filled.
    let mut again: libc::stat = unsafe { std::mem::zeroed() };
    if !at(&mut again) || node_of(&again) != node_of(&st) || node(&s) != Some(node_of(&st)) {
        return;
    }
    // SAFETY: the folder's descriptor is open and `name` lives through the call; the entry is taken away from that folder alone.
    unsafe {
        libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), 0);
    }
}

/// The socket bound in the private folder `work`, given mode 0600 there and checked (a socket, ours, 0600), and then given its name `path`, which it takes by a hard
/// link: `link` fails where the name is taken and never replaces what is there. Another account cannot reach `work`, so the socket is connectable by none but this account
/// under every name it has. Err: why not, in words (the socket taken away from `path` where it got there and cannot be used).
fn make_in(work: &Path, path: &Path) -> Result<UnixListener, String> {
    let private = work.join(SOCKET);
    let listener = UnixListener::bind(&private).map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o600)).map_err(|e| format!("{}: {e}", path.display()))?;
    let m = std::fs::symlink_metadata(&private).map_err(|e| format!("{}: {e}", path.display()))?;
    if !m.file_type().is_socket() || m.uid() != me() || m.permissions().mode() & 0o777 != 0o600 {
        let mode = m.permissions().mode() & 0o777;
        return Err(format!("{}: the socket was made with mode {mode:o}, not 600: this file system does not keep a socket private", path.display()));
    }
    std::fs::hard_link(&private, path).map_err(|e| match e.kind() {
        io::ErrorKind::AlreadyExists => format!("{}: something was made there as the socket was: glyd does not remove it", path.display()),
        _ => format!("{}: the socket cannot be given its name there ({e}): this file system takes no hard link to a socket", path.display()),
    })?;
    // (the name at the path is the node that was made, a socket, ours, 0600)
    let n = std::fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !n.file_type().is_socket() || n.uid() != me() || n.permissions().mode() & 0o777 != 0o600 || (n.dev(), n.ino()) != (m.dev(), m.ino()) {
        discard(path);
        return Err(format!("{}: what is at the path is not the socket that was made: glyd does not use it", path.display()));
    }
    Ok(listener)
}

/// The socket at `path`, which this process has just made and cannot use, taken away: only where it is a socket of the account's own.
pub(crate) fn discard(path: &Path) {
    if let Ok(m) = std::fs::symlink_metadata(path) {
        if m.file_type().is_socket() && m.uid() == me() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// The socket this process made, for its removal: its path (a C string, leaked) and its node's device and inode. A signal's handler reads them, so they are atomics.
static PATH: AtomicPtr<libc::c_char> = AtomicPtr::new(std::ptr::null_mut());
static DEV: AtomicU64 = AtomicU64::new(0);
static INO: AtomicU64 = AtomicU64::new(0);

/// The node `path` as it is now: its device and inode, where it is a socket.
fn node(path: &Path) -> Option<(u64, u64)> {
    let m = std::fs::symlink_metadata(path).ok()?;
    m.file_type().is_socket().then(|| (m.dev(), m.ino()))
}

/// The socket at `path` (made by `bind`) is taken away when the process ends: on its exit, and at SIGINT (Ctrl-C) and SIGHUP (the terminal closing), which end it.
/// A socket a process that is killed leaves is replaced by the next `bind`.
pub(crate) fn remove_at_exit(path: &Path) {
    use std::os::unix::ffi::OsStrExt;
    let Some((dev, ino)) = node(path) else { return };
    let Ok(c) = std::ffi::CString::new(path.as_os_str().as_bytes()) else { return };
    DEV.store(dev, Ordering::SeqCst);
    INO.store(ino, Ordering::SeqCst);
    PATH.store(c.into_raw(), Ordering::SeqCst);
    extern "C" fn at_exit() {
        remove_ours();
    }
    extern "C" fn on_signal(sig: libc::c_int) {
        remove_ours();
        // SAFETY: _exit is async-signal-safe.
        unsafe { libc::_exit(128 + sig) }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: atexit registers a function that takes nothing; signal sets a handler that does what async-signal-safe calls allow (lstat, unlink, _exit). A signal
        // that was ignored (a program started in the background, nohup) stays ignored.
        unsafe {
            libc::atexit(at_exit);
            for sig in [libc::SIGINT, libc::SIGHUP] {
                let old = libc::signal(sig, on_signal as *const () as libc::sighandler_t);
                if old == libc::SIG_IGN {
                    libc::signal(sig, libc::SIG_IGN);
                }
            }
        }
    });
}

/// The socket this process made, taken away where it is still there as it was made (a socket, the same device and inode): once. Only calls that are safe in a signal's
/// handler (`lstat`, `unlink`): it is called from one.
#[allow(clippy::unnecessary_cast)]
pub(crate) fn remove_ours() {
    let p = PATH.swap(std::ptr::null_mut(), Ordering::SeqCst);
    if p.is_null() {
        return;
    }
    // SAFETY: p is the C string `remove_at_exit` leaked, kept for as long as the process runs; lstat fills a zeroed stat; unlink takes the path.
    unsafe {
        let mut st: libc::stat = std::mem::zeroed();
        if libc::lstat(p, &mut st) == 0
            && (st.st_mode as u32 & libc::S_IFMT as u32) == libc::S_IFSOCK as u32
            && st.st_dev as u64 == DEV.load(Ordering::SeqCst)
            && st.st_ino as u64 == INO.load(Ordering::SeqCst)
        {
            libc::unlink(p);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::Arc;

    /// A folder only its owner can enter, in the system's temporary folder (or `/tmp`, where the chain above the temporary folder is one a socket may not be
    /// made under: a folder of the group that its owner's umask made). Its name is short: macOS's temporary folder takes 57 of the 103 bytes a socket's path may have.
    pub(crate) fn private_dir(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let base = if checked_folder(&base).is_ok() { base } else { PathBuf::from("/tmp") };
        let d = base.join(format!("gl-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o700)).unwrap();
        // (by its real path, as the server names its socket: macOS's temporary folder is under /var, a link to /private/var)
        d.canonicalize().unwrap()
    }

    fn mode(p: &Path) -> u32 {
        std::fs::symlink_metadata(p).unwrap().permissions().mode() & 0o777
    }

    /// The forced race of #1383, run in a process of its own (the umask is the process's: the cases below start this test again with `GLYD_UDS_CHILD=umask`, the mask
    /// and a folder set). Sockets are bound in a loop, each watched from the first moment it exists at its path: it is a socket, ours, mode 600, whatever the mask is.
    /// Meanwhile threads make folders and files in a loop, and each has the mode the process's umask gives, never that of a mask a bind put on for its own sake;
    /// and the umask is the process's, unchanged, at the end.
    fn forced_race(base: &Path, mask: u32) {
        use std::sync::atomic::AtomicBool;
        // SAFETY: umask takes a mode and returns the old one; this is the child process's own.
        unsafe { libc::umask(mask as libc::mode_t) };
        let (made, sockets) = (base.join("m"), base.join("s"));
        for d in [&made, &sockets] {
            std::fs::create_dir(d).unwrap();
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let (stop, count) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let makers: Vec<_> = (0..4)
            .map(|t| {
                let (made, stop, count) = (made.clone(), stop.clone(), count.clone());
                std::thread::spawn(move || {
                    let mut n = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        n += 1;
                        let (d, f) = (made.join(format!("d{t}-{n}")), made.join(format!("f{t}-{n}")));
                        std::fs::create_dir(&d).unwrap();
                        let dm = mode(&d);
                        std::fs::write(&f, b"x").unwrap();
                        let fm = mode(&f);
                        assert_eq!(
                            (dm, fm),
                            (0o777 & !mask, 0o666 & !mask),
                            "a folder and a file made while sockets are bound have the modes the umask {mask:o} gives"
                        );
                        std::fs::remove_dir(&d).unwrap();
                        std::fs::remove_file(&f).unwrap();
                        count.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for i in 0..300 {
            let p = sockets.join(format!("{i}.s"));
            // (a watcher that looks at the path as fast as it can, and says what it first finds there)
            let watcher = {
                let p = p.clone();
                std::thread::spawn(move || {
                    let t = std::time::Instant::now();
                    loop {
                        if let Ok(m) = std::fs::symlink_metadata(&p) {
                            return (m.file_type().is_socket(), m.uid() == me(), m.permissions().mode() & 0o777);
                        }
                        assert!(t.elapsed() < Duration::from_secs(20), "the socket never came");
                        std::hint::spin_loop();
                    }
                })
            };
            let (l, at) = bind(&p).unwrap();
            assert_eq!(watcher.join().unwrap(), (true, true, 0o600), "the socket as it was first found at its path (umask {mask:o})");
            assert_eq!(at, p);
            drop(l);
        }
        stop.store(true, Ordering::Relaxed);
        for m in makers {
            m.join().unwrap();
        }
        assert!(count.load(Ordering::Relaxed) > 100, "the folders and files were made beside the binds: {}", count.load(Ordering::Relaxed));
        // SAFETY: as above.
        assert_eq!(unsafe { libc::umask(mask as libc::mode_t) } as u32, mask, "the umask is the process's, as it was, after the binds");
        // (and no private folder was left beside the sockets)
        assert!(std::fs::read_dir(&sockets).unwrap().all(|e| e.unwrap().file_name().to_string_lossy().ends_with(".s")));
    }

    /// The forced race, for the masks a user has (0o022, and 0 where a file is made for everyone): in a process of its own, as the umask is the process's.
    #[test]
    fn a_bind_never_changes_what_other_threads_make_and_the_socket_is_private_from_its_first_moment() {
        for mask in ["22", "0"] {
            let d = private_dir("r");
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "server::unix::tests::the_process_whose_socket_is_taken_away_at_its_end", "--nocapture", "--test-threads=1"])
                .env("GLYD_UDS_CHILD", "umask")
                .env("GLYD_UDS_PATH", &d)
                .env("GLYD_UDS_UMASK", mask)
                .output()
                .unwrap();
            assert!(out.status.success(), "umask {mask}: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            let _ = std::fs::remove_dir_all(&d);
        }
    }

    /// What a server that was killed leaves is replaced; one that runs is not, and is not disturbed.
    #[test]
    fn a_socket_nobody_answers_on_is_replaced_and_one_that_is_answered_is_not() {
        let d = private_dir("stale");
        let p = d.join("s.sock");
        // (a listener dropped leaves its node: what a process that was killed leaves)
        drop(UnixListener::bind(&p).unwrap());
        // (a process another test starts in this moment holds a copy of the dropped listener's file until it has exec'd, and the socket answers until then: the case here is
        // the one nobody answers on, so it is waited for)
        let t = std::time::Instant::now();
        while UnixStream::connect(&p).is_ok() {
            assert!(t.elapsed() < Duration::from_secs(20), "a listener that was dropped still answers");
            std::thread::sleep(Duration::from_millis(5));
        }
        let old = std::fs::symlink_metadata(&p).unwrap().ino();
        let (live, _) = bind(&p).expect("a socket nobody answers on is replaced");
        assert!(std::fs::symlink_metadata(&p).unwrap().file_type().is_socket());
        assert_eq!(mode(&p), 0o600);
        let _ = old;
        // the one that runs answers: a second server is refused, and the first still takes connections
        let e = bind(&p).map(|_| ()).unwrap_err();
        assert!(e.contains("listening on it already"), "{e}");
        let me = std::thread::spawn({
            let p = p.clone();
            move || UnixStream::connect(p).is_ok()
        });
        assert!(live.accept().is_ok() && me.join().unwrap(), "the server that runs is as it was");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Nothing but a socket is replaced: a file, a link (to a file, and to a socket nobody answers on), a folder and a link to a folder are refused in words and
    /// left as they were, their targets too.
    #[test]
    fn nothing_but_a_socket_is_ever_removed_and_no_link_is_followed() {
        let d = private_dir("keep");
        let (file, link_file, link_sock, dir, link_dir, sock) = (d.join("f"), d.join("lf"), d.join("ls"), d.join("d"), d.join("ld"), d.join("old.sock"));
        std::fs::write(&file, b"precious").unwrap();
        std::fs::create_dir(&dir).unwrap();
        drop(UnixListener::bind(&sock).unwrap());
        std::os::unix::fs::symlink(&file, &link_file).unwrap();
        std::os::unix::fs::symlink(&sock, &link_sock).unwrap();
        std::os::unix::fs::symlink(&dir, &link_dir).unwrap();
        for (p, what) in [(&file, "a file"), (&link_file, "a link"), (&link_sock, "a link"), (&dir, "a folder"), (&link_dir, "a link")] {
            let e = bind(p).map(|_| ()).unwrap_err();
            assert!(e.contains(what) && e.contains("not a socket") && e.contains("does not remove"), "{}: {e}", p.display());
        }
        assert_eq!(std::fs::read(&file).unwrap(), b"precious");
        assert!(std::fs::symlink_metadata(&link_file).unwrap().file_type().is_symlink());
        assert!(std::fs::symlink_metadata(&link_sock).unwrap().file_type().is_symlink());
        assert!(std::fs::symlink_metadata(&sock).unwrap().file_type().is_socket(), "the socket a link points to is not taken away through the link");
        assert!(dir.is_dir() && std::fs::symlink_metadata(&link_dir).unwrap().file_type().is_symlink());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A connection from the account itself, or root, is let in; another account's is not.
    /// A start takes away the private folders a start killed in its bind left beside the socket (#1329): ours, of that name, older than a running start's,
    /// empty or holding only its socket that nobody answers on; one that holds anything else, a socket answered on, a younger one, one of another mode, a
    /// link of that name and a file of that name are left.
    #[test]
    fn a_start_takes_away_the_empty_private_folders_a_killed_start_left() {
        use std::os::unix::fs::DirBuilderExt;
        let dir = private_dir("left");
        let make = |name: &str, mode: u32, age: Duration| {
            let p = dir.join(name);
            std::fs::DirBuilder::new().mode(mode).create(&p).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode)).unwrap();
            std::fs::File::open(&p).unwrap().set_modified(std::time::SystemTime::now() - age).unwrap();
            p
        };
        let hour = Duration::from_secs(3600);
        let left = [make(".g0123abcd", 0o700, hour), make(".gffffffff", 0o700, hour)];
        let full = make(".g00000001", 0o700, hour);
        std::fs::write(full.join("keep"), b"x").unwrap();
        std::fs::File::open(&full).unwrap().set_modified(std::time::SystemTime::now() - hour).unwrap();
        let young = make(".g00000002", 0o700, Duration::ZERO);
        let open = make(".g00000003", 0o755, hour);
        let other = make(".gABCDEF01", 0o700, hour);
        let long = make(".g000000001", 0o700, hour);
        // (what a start killed after its bind leaves: its socket, which nobody answers on, the folder's one entry; one answered on, one beside a file,
        // and a file of the socket's name are left)
        let killed = make(".g00000006", 0o700, hour);
        drop(UnixListener::bind(killed.join(SOCKET)).unwrap());
        std::fs::File::open(&killed).unwrap().set_modified(std::time::SystemTime::now() - hour).unwrap();
        let alive = make(".g00000007", 0o700, hour);
        let _answers = UnixListener::bind(alive.join(SOCKET)).unwrap();
        std::fs::File::open(&alive).unwrap().set_modified(std::time::SystemTime::now() - hour).unwrap();
        let beside = make(".g00000008", 0o700, hour);
        drop(UnixListener::bind(beside.join(SOCKET)).unwrap());
        std::fs::write(beside.join("other"), b"x").unwrap();
        std::fs::File::open(&beside).unwrap().set_modified(std::time::SystemTime::now() - hour).unwrap();
        let plain = make(".g00000009", 0o700, hour);
        std::fs::write(plain.join(SOCKET), b"x").unwrap();
        std::fs::File::open(&plain).unwrap().set_modified(std::time::SystemTime::now() - hour).unwrap();
        let target = make("target", 0o700, hour);
        std::os::unix::fs::symlink(&target, dir.join(".g00000004")).unwrap();
        std::fs::write(dir.join(".g00000005"), b"").unwrap();
        let (l, at) = bind(&dir.join("s.sock")).unwrap();
        drop(l);
        // (the removal itself, given a name that is a link to such a folder elsewhere, as a swap between the look and the removal would make it: it opens
        // nothing through the link, and the socket there stays)
        let elsewhere = make("elsewhere", 0o700, hour);
        drop(UnixListener::bind(elsewhere.join(SOCKET)).unwrap());
        std::os::unix::fs::symlink(&elsewhere, dir.join(".g0000000a")).unwrap();
        take_left_socket(&dir.join(".g0000000a"));
        assert!(std::fs::symlink_metadata(elsewhere.join(SOCKET)).is_ok(), "a socket was taken away through a link");
        for p in left.iter().chain([&killed]) {
            assert!(std::fs::symlink_metadata(p).is_err(), "{} left", p.display());
        }
        for p in [alive.join(SOCKET), beside.join(SOCKET), beside.join("other"), plain.join(SOCKET)] {
            assert!(std::fs::symlink_metadata(&p).is_ok(), "{} taken", p.display());
        }
        for p in [&full, &young, &open, &other, &long, &target, &dir.join(".g00000004"), &dir.join(".g00000005")] {
            assert!(std::fs::symlink_metadata(p).is_ok(), "{} taken", p.display());
        }
        assert!(full.join("keep").exists() && target.is_dir());
        discard(&at);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_the_account_and_root_are_let_in() {
        let me = me();
        assert!(same_account(me) && same_account(0));
        assert!(!same_account(me.wrapping_add(1)));
    }

    /// What may be in the chain of a socket's folder, by made-up owners and modes (so that every case runs whoever runs the test): this account's folder and root's;
    /// not another's, whatever its mode; not one the group or others can write, unless it is sticky and above the socket's own folder, and then the entry below it is
    /// this account's or root's; the socket's own folder is not writable by the group or others, sticky or not.
    #[test]
    fn a_folder_of_the_chain_is_the_accounts_or_roots_and_not_writable_by_others_unless_sticky_and_above() {
        let (me, other) = (1000, 1001);
        // (owner, mode, the entry below's owner, the socket's own folder) -> the fault, if any
        for (owner, mode, below, own, want) in [
            (me, 0o40700, None, true, None),
            (me, 0o40755, Some(me), false, None),
            (me, 0o40755, None, true, None),
            (0, 0o40755, Some(me), false, None),
            (0, 0o41777, Some(me), false, None),
            (0, 0o41777, Some(0), false, None),
            (me, 0o41777, Some(me), false, None),
            (other, 0o40755, Some(me), false, Some(Fault::Owner)),
            (other, 0o40700, None, true, Some(Fault::Owner)),
            (other, 0o41777, Some(me), false, Some(Fault::Owner)),
            (me, 0o40775, Some(me), false, Some(Fault::Writable)),
            (me, 0o40757, Some(me), false, Some(Fault::Writable)),
            (0, 0o40777, Some(me), false, Some(Fault::Writable)),
            (0, 0o41777, Some(other), false, Some(Fault::Entry)),
            (me, 0o41770, Some(other), false, Some(Fault::Entry)),
            // (the socket's own folder: /tmp itself, a sticky folder of the account's, a group's: none)
            (0, 0o41777, None, true, Some(Fault::Shared)),
            (me, 0o41777, None, true, Some(Fault::Shared)),
            (me, 0o41770, None, true, Some(Fault::Shared)),
            (me, 0o41707, None, true, Some(Fault::Shared)),
            (me, 0o40777, None, true, Some(Fault::Writable)),
            (me, 0o40775, None, true, Some(Fault::Writable)),
        ] {
            assert_eq!(folder_fault(owner, mode, me, below, own), want, "owner {owner}, mode {mode:o}, below {below:?}, own {own}");
        }
    }

    /// The folder the socket is made in is refused where the group or others can write it, the sticky bit or not; a folder above it is refused the same unless it is
    /// sticky (as /tmp), which another account could rename the folder in otherwise.
    #[test]
    fn a_folder_others_can_write_to_is_refused_and_an_ancestor_too_unless_it_is_sticky() {
        let d = private_dir("folder");
        for (m, ok) in [(0o777, false), (0o770, false), (0o707, false), (0o755, true), (0o1777, false), (0o1770, false), (0o1707, false)] {
            std::fs::set_permissions(&d, std::fs::Permissions::from_mode(m)).unwrap();
            let p = d.join("s.sock");
            let r = bind(&p);
            assert_eq!(r.is_ok(), ok, "mode {m:o}: {:?}", r.as_ref().map(|_| ()));
            if let Err(e) = &r {
                assert!(e.contains("writable by the group or others") && e.contains("chmod go-w") && e.contains(&d.display().to_string()), "{e}");
            }
            drop(r);
            let _ = std::fs::remove_file(&p);
        }
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o700)).unwrap();
        // an ancestor: the socket's own folder is private, the one above it is not
        let open = d.join("open");
        std::fs::create_dir(&open).unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o777)).unwrap();
        let inner = open.join("inner");
        std::fs::create_dir(&inner).unwrap();
        std::fs::set_permissions(&inner, std::fs::Permissions::from_mode(0o700)).unwrap();
        let e = bind(&inner.join("s.sock")).map(|_| ()).unwrap_err();
        assert!(e.contains(&format!("{}: a folder above the socket's", open.display())) && e.contains("writable by the group or others"), "{e}");
        assert!(!inner.join("s.sock").exists(), "nothing was made");
        // (sticky, as /tmp: the same chain is let be, the socket's own folder being private)
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o1777)).unwrap();
        assert!(bind(&inner.join("s.sock")).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A link in the path is followed once, before anything is looked at, and the socket is made at the resolved path: a link to a folder others can write is refused
    /// for that folder, and a link to a private one is let be, the socket in the folder it leads to.
    #[test]
    fn a_link_to_a_folder_is_resolved_and_the_folder_it_leads_to_is_the_one_looked_at() {
        let d = private_dir("link");
        let open = d.join("open");
        let private = d.join("private");
        for (f, m) in [(&open, 0o777), (&private, 0o700)] {
            std::fs::create_dir(f).unwrap();
            std::fs::set_permissions(f, std::fs::Permissions::from_mode(m)).unwrap();
        }
        std::os::unix::fs::symlink(&open, d.join("to-open")).unwrap();
        std::os::unix::fs::symlink(&private, d.join("to-private")).unwrap();
        let e = bind(&d.join("to-open").join("s.sock")).map(|_| ()).unwrap_err();
        let real = std::fs::canonicalize(&open).unwrap();
        assert!(e.contains(&format!("{}: the socket's folder is writable by the group or others", real.display())), "{e}");
        assert!(!open.join("s.sock").exists());
        let (_l, at) = bind(&d.join("to-private").join("s.sock")).unwrap();
        assert_eq!(at, std::fs::canonicalize(&private).unwrap().join("s.sock"), "made at the resolved path");
        assert!(private.join("s.sock").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The system's own temporary folder (root's, sticky) is above a socket's folder, not the socket's folder: a socket made in `/tmp` itself is refused, in words, and a
    /// folder of the account's own in it, or any private folder, is where a socket may be.
    #[test]
    fn the_temporary_folder_is_above_the_sockets_folder_and_a_private_folder_is_where_it_is() {
        let p = PathBuf::from(format!("/tmp/glyd-uds-tmp-{}.sock", std::process::id()));
        let e = bind(&p).map(|_| ()).unwrap_err();
        assert!(
            e.contains("/tmp: the socket's folder is") && e.contains("sticky bit does not make it the socket's alone") && e.contains("mkdir -m 700"),
            "{e}"
        );
        assert!(!p.exists(), "nothing was made in it");
        let d = std::path::PathBuf::from(format!("/tmp/glyd-uds-mine-{}", std::process::id()));
        std::fs::create_dir(&d).unwrap();
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o700)).unwrap();
        let (l, at) = bind(&d.join("s.sock")).expect("a folder of the account's own in /tmp, which is root's and sticky");
        assert_eq!(mode(&at), 0o600);
        drop(l);
        let _ = std::fs::remove_dir_all(&d);
        let d = private_dir("usual");
        assert!(bind(&d.join("s.sock")).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The folder of the usual path (~/.glyd) is not there at first: it is made, the account's own; one in a folder that is not there is not, and one that would be refused does not stay.
    #[test]
    fn a_folder_that_is_not_there_is_made_for_the_account_alone() {
        let home = private_dir("home");
        let (l, at) = bind(&home.join(".glyd/glyd.sock")).expect("its folder is made");
        assert_eq!((mode(at.parent().unwrap()) & 0o777, mode(&at)), (0o700, 0o600));
        drop(l);
        let e = bind(&home.join("no/such/glyd.sock")).map(|_| ()).unwrap_err();
        assert!(e.contains("is not there and cannot be made") && !home.join("no").exists(), "{e}");
        let open = home.join("open");
        std::fs::create_dir(&open).unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert!(bind(&open.join("mine/glyd.sock")).is_err() && !open.join("mine").exists());
        let _ = std::fs::remove_dir_all(&home);
    }

    /// A folder, or an ancestor, owned by another account is refused whatever its mode (where the test may make one: as root).
    #[test]
    fn a_folder_or_an_ancestor_of_another_account_is_refused() {
        if me() != 0 {
            eprintln!("skipped: a folder of another account can be made as root only; the decision is held by a_folder_of_the_chain_is_the_accounts_or_roots_and_not_writable_by_others_unless_sticky");
            return;
        }
        let d = private_dir("owner");
        let theirs = d.join("theirs");
        let inner = theirs.join("inner");
        std::fs::create_dir_all(&inner).unwrap();
        for f in [&theirs, &inner] {
            std::fs::set_permissions(f, std::fs::Permissions::from_mode(0o755)).unwrap();
            std::os::unix::fs::chown(f, Some(65534), Some(65534)).unwrap();
        }
        // the socket's folder is theirs; the ancestor is theirs (its own folder is root's here: it is the one above that is refused)
        let e = bind(&theirs.join("s.sock")).map(|_| ()).unwrap_err();
        assert!(e.contains(&format!("{}: the socket's folder is owned by another account (uid 65534)", theirs.display())) && e.contains("mkdir -m 700"), "{e}");
        std::os::unix::fs::chown(&inner, Some(0), Some(0)).unwrap();
        let e = bind(&inner.join("s.sock")).map(|_| ()).unwrap_err();
        assert!(e.contains(&format!("{}: a folder above the socket's", theirs.display())) && e.contains("owned by another account"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A path past the system's limit is refused in words (not a bare error of the system), a path that is a folder's too.
    #[test]
    fn a_path_that_is_too_long_or_names_no_file_is_refused_in_words() {
        let d = private_dir("long");
        let e = bind(&d.join("x".repeat(200))).map(|_| ()).unwrap_err();
        assert!(e.contains("at most") && e.contains("shorter"), "{e}");
        let e = bind(&PathBuf::from(format!("{}/", d.display()))).map(|_| ()).unwrap_err();
        assert!(e.contains("names a file") || e.contains("a folder is there"), "{e}");
        let e = bind(&d.join("missing").join("s.sock")).map(|_| ()).unwrap_err();
        assert!(e.contains("missing"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The socket is taken away only where it is still the node that was made: a file put at the path since, or another socket, is left.
    #[test]
    fn the_socket_removed_at_exit_is_the_one_that_was_made() {
        let d = private_dir("exit");
        let p = d.join("s.sock");
        let (l, _) = bind(&p).unwrap();
        let (dev, ino) = node(&p).unwrap();
        // (the process's own record is one, for the one server it runs: set here for this test's node, and read as the exit's handler reads it)
        let c = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(p.as_os_str())).unwrap();
        DEV.store(dev, Ordering::SeqCst);
        INO.store(ino, Ordering::SeqCst);
        PATH.store(c.into_raw(), Ordering::SeqCst);
        // replaced by a file with the same name: not removed
        drop(l);
        std::fs::remove_file(&p).unwrap();
        std::fs::write(&p, b"mine").unwrap();
        remove_ours();
        assert_eq!(std::fs::read(&p).unwrap(), b"mine", "a file at the path is not removed");
        // the node as it was made: removed, once
        std::fs::remove_file(&p).unwrap();
        let (l, _) = bind(&p).unwrap();
        let (dev, ino) = node(&p).unwrap();
        let c = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(p.as_os_str())).unwrap();
        DEV.store(dev, Ordering::SeqCst);
        INO.store(ino, Ordering::SeqCst);
        PATH.store(c.into_raw(), Ordering::SeqCst);
        remove_ours();
        assert!(std::fs::symlink_metadata(&p).is_err(), "the socket is taken away");
        remove_ours();
        drop(l);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The process that runs the next test's cases: it makes a socket as a server does and waits to be ended (the cases below start this test again with
    /// `GLYD_UDS_CHILD` and the path set); run by itself it does nothing.
    #[test]
    fn the_process_whose_socket_is_taken_away_at_its_end() {
        let (Ok(how), Ok(p)) = (std::env::var("GLYD_UDS_CHILD"), std::env::var("GLYD_UDS_PATH")) else { return };
        if how == "umask" {
            let mask = u32::from_str_radix(&std::env::var("GLYD_UDS_UMASK").unwrap(), 8).unwrap();
            return forced_race(Path::new(&p), mask);
        }
        let (_l, path) = bind(Path::new(&p)).unwrap();
        // (a test run started in the background has these two ignored, as a shell leaves them, and `remove_at_exit` leaves an ignored signal ignored: this process is
        // the one the test ends with them, so they are what a server started in the foreground has)
        // SAFETY: signal sets the default action of two signals, in a process that is about to make its own handlers.
        unsafe {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::signal(libc::SIGHUP, libc::SIG_DFL);
        }
        remove_at_exit(&path);
        println!("READY");
        let _ = std::io::stdout().flush();
        if how == "exit" {
            std::process::exit(0);
        }
        loop {
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// A server that ends (its exit, Ctrl-C, the terminal closing) takes its socket away; one that is killed leaves it, which the next start replaces.
    #[test]
    fn the_socket_is_taken_away_when_the_process_ends() {
        use std::io::BufRead;
        for (how, signal) in [("exit", 0), ("wait", libc::SIGINT), ("wait", libc::SIGHUP), ("wait", libc::SIGKILL)] {
            let d = private_dir("end");
            let p = d.join("s.sock");
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "server::unix::tests::the_process_whose_socket_is_taken_away_at_its_end", "--nocapture", "--test-threads=1"])
                .env("GLYD_UDS_CHILD", how)
                .env("GLYD_UDS_PATH", &p)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::inherit())
                .spawn()
                .unwrap();
            let mut out = std::io::BufReader::new(child.stdout.take().unwrap());
            let mut line = String::new();
            while !line.contains("READY") {
                line.clear();
                assert!(out.read_line(&mut line).unwrap() > 0, "the process ended before it made its socket");
            }
            // (the one that exits at once is gone before it can be looked at)
            assert!(how == "exit" || std::fs::symlink_metadata(&p).unwrap().file_type().is_socket());
            if signal != 0 {
                // SAFETY: kill sends a signal to the child process this test started.
                unsafe { libc::kill(child.id() as libc::pid_t, signal) };
            }
            // (bounded: a process that does not end is a failure of the test, not a wait for ever)
            let t = std::time::Instant::now();
            let status = loop {
                if let Some(s) = child.try_wait().unwrap() {
                    break s;
                }
                if t.elapsed() > Duration::from_secs(30) {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("the process did not end ({how}, signal {signal})");
                }
                std::thread::sleep(Duration::from_millis(20));
            };
            let left = std::fs::symlink_metadata(&p).is_ok();
            if signal == libc::SIGKILL {
                assert!(left, "a process that is killed cannot take its socket away");
                // ... and the next start replaces it
                assert!(bind(&p).is_ok(), "the socket a killed server left is replaced");
            } else {
                assert!(!left, "the socket is taken away as the process ends ({how}, signal {signal}: {status:?})");
            }
            let _ = std::fs::remove_dir_all(&d);
        }
    }

    /// A made-up model's server on the socket at `p` (`Fake`: its answers are a hash of the prompt, what a client of the API sees, with no GPU), with its own bounds of
    /// connections.
    fn serve_on(p: &Path, key: Option<&str>, conns: Arc<crate::server::conns::Conns>) {
        use crate::server::*;
        let f = crate::sched::tests::Fake::new(512, 64);
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let window = f.store.len() * crate::kv::PAGE;
        let rt = crate::runtime::context::Context::new();
        let shared = Arc::new(Shared {
            tok: crate::tok::tests::toy(&refs),
            chat: None,
            name: "fake".to_string(),
            defaults: crate::sampler::Params { temperature: 1.0, ..Default::default() },
            window,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: rt.clone(),
        });
        describe(&shared);
        let (tx, rx) = std::sync::mpsc::channel();
        listen_unix_in(p, "fake", window, key.map(str::to_string), tx.clone(), Arc::default(), rt, conns).unwrap();
        std::thread::spawn(move || work_with(&mut crate::sched::Sched::new(f, 4), shared, &rx, &tx));
    }

    fn req(method: &str, path: &str, headers: &str, body: &str) -> String {
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len())
    }

    /// The API answers on the socket: with the key the server was given (a request with none, or the wrong one, is 401; the page and the health check are open),
    /// through the same Host and Origin checks, and what a client sends is answered by the model.
    #[test]
    fn the_api_answers_on_the_socket_with_the_checks_it_has_over_a_port() {
        let d = private_dir("api");
        let p = d.join("s.sock");
        serve_on(&p, Some("sesame"), crate::server::conns::unshared());
        assert_eq!(ask(&p, &req("GET", "/health", "", "")).0, 200, "the health check is open");
        assert_eq!(ask(&p, &req("GET", "/ping", "", "")).0, 200, "so is SageMaker's");
        let (st, out) = ask(&p, &req("GET", "/v1/models", "", ""));
        assert!(st == 401 && out.contains("WWW-Authenticate: Bearer"), "{out}");
        assert_eq!(ask(&p, &req("GET", "/v1/models", "Authorization: Bearer wrong\r\n", "")).0, 401);
        let (st, out) = ask(&p, &req("GET", "/v1/models", "Authorization: Bearer sesame\r\n", ""));
        assert!(st == 200 && out.contains("\"fake\""), "{out}");
        let body = r#"{"messages":[{"role":"user","content":"hello there"}],"max_tokens":6,"temperature":0}"#;
        let (st, out) = ask(&p, &req("POST", "/v1/chat/completions", "Content-Type: application/json\r\nAuthorization: Bearer sesame\r\n", body));
        assert!(st == 200 && out.contains("chat.completion"), "{st}: {out}");
        let (st, _) = ask(&p, &req("POST", "/v1/chat/completions", "Content-Type: application/json\r\n", body));
        assert_eq!(st, 401, "a request for the model needs the key on the socket as on a port");
        // the Host and the Origin: another name, another page's script (a socket is this computer's own: the checks of its own address)
        let other = req("GET", "/health", "", "").replace("Host: localhost", "Host: evil.example");
        assert_eq!(ask(&p, &other).0, 421);
        assert_eq!(ask(&p, &req("GET", "/health", "Origin: http://evil.example\r\n", "")).0, 403);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The requests that manage the server are taken from this computer's own address with the account's secret; a request on the socket has no address, so they are
    /// refused on it, the secret or not, as they are from another address.
    #[test]
    fn the_requests_that_manage_the_server_are_not_taken_on_the_socket() {
        let d = private_dir("manage");
        let p = d.join("s.sock");
        serve_on(&p, None, crate::server::conns::unshared());
        let all = r#"{"abort_all":true}"#;
        let mac = crate::service::control_auth(crate::service::tests::SECRET, 0, "POST", "/abort_request", all, crate::service::now_secs());
        for auth in ["", mac.as_str()] {
            let h = if auth.is_empty() { String::new() } else { format!("X-Glyd-Auth: {auth}\r\n") };
            let (st, out) = ask(&p, &req("POST", "/abort_request", &h, all));
            assert!(st == 403 && out.contains("this computer's own address only"), "{st}: {out}");
        }
        // (and what is no management is as it is: a request to end one request by its id is the key's)
        assert_eq!(ask(&p, &req("POST", "/abort_request", "Content-Type: application/json\r\n", r#"{"rid":"nothing"}"#)).0, 200);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Every connection of the socket is one client in the shares of one client: it holds as many connections and bytes of bodies as one address may, and no more,
    /// while the places and the bytes it gives back are its own again.
    #[test]
    fn the_socket_is_one_client_with_the_share_of_one_address() {
        use crate::server::conns::{Conns, Limits};
        let d = private_dir("share");
        let p = d.join("s.sock");
        let conns = Conns::new(Limits { open: 64, per_address: 3, body_per_address: 1000 });
        serve_on(&p, None, conns.clone());
        let keep = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n";
        let mut held: Vec<UnixStream> = (0..3)
            .map(|_| {
                let mut c = UnixStream::connect(&p).unwrap();
                c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                c.write_all(keep.as_bytes()).unwrap();
                let mut got = [0u8; 12];
                c.read_exact(&mut got).unwrap();
                assert!(got.starts_with(b"HTTP/1.1 200"));
                c
            })
            .collect();
        assert_eq!(conns.of(crate::server::frontend::UNIX_CLIENT), 3);
        // (past the share the server answers 503 as it accepts the connection, and lets it go: read before anything is sent, the order that raced
        // under load, where the request's write found the connection already let go)
        let mut c = UnixStream::connect(&p).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut out = String::new();
        let _ = c.read_to_string(&mut out);
        assert!(out.starts_with("HTTP/1.1 503") && out.contains("from this address") && out.contains("Retry-After: 1"), "{out}");
        drop(held.pop());
        let t = std::time::Instant::now();
        while conns.of(crate::server::frontend::UNIX_CLIENT) != 2 {
            assert!(t.elapsed() < Duration::from_secs(20), "the place given back");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(ask(&p, &req("GET", "/health", "", "")).0, 200, "the place it gave back is its own again");
        // the bodies: past the share, 503 at once (the head says the length; the bytes that arrive are counted)
        drop(held);
        let t = std::time::Instant::now();
        while conns.open() != 0 {
            assert!(t.elapsed() < Duration::from_secs(20), "all places given back");
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut c = UnixStream::connect(&p).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        // (the head and 1,200 bytes of the body, past the share of 1,000, in one write the socket takes whole, then the answer read: in two writes, under
        // load, the server's refusal and close came between them and the second write found the socket closed)
        let mut first = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 4000\r\n\r\n".to_vec();
        first.extend_from_slice(&[b' '; 1200]);
        c.write_all(&first).unwrap();
        let mut out = String::new();
        let _ = c.read_to_string(&mut out);
        assert!(out.starts_with("HTTP/1.1 503") && out.contains("request bodies"), "{out}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// (a request on a connection to the socket, its answer read to the end of the connection)
    pub(crate) fn ask(p: &Path, request: &str) -> (u16, String) {
        let mut c = UnixStream::connect(p).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        // (a server that refused the connection as it accepted it has answered and let it go: the write may find it gone, the answer is still read)
        let _ = c.write_all(request.as_bytes());
        let mut out = String::new();
        let _ = c.read_to_string(&mut out);
        (out.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0), out)
    }
}
