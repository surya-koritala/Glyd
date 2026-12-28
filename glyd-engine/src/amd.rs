//! AMD's GPUs as Linux itself lists them, and AMD's HIP runtime brought along where the computer has none (#184).
//!
//! Linux's driver for AMD's GPUs (amdgpu) is in the kernel, and its compute side (KFD) names each GPU a program can run on, its generation and its compute units, to
//! anyone who reads /sys. What a program needs besides is HIP's runtime, libamdhip64 and the libraries it opens, which a system's packages put in with
//! administrator rights. A release has it as a file beside the packages of kernels (scripts/hip_runtime.sh makes it), known to the program by its sha256 as they
//! are, and `bring` fetches it into Glyd's own folder: where a GPU of AMD's is here that Glyd has kernels for, none of NVIDIA's is, and the computer has no
//! runtime of its own that does. On Windows the runtime comes with AMD's graphics driver, and nothing is brought.

use crate::backend::Hip;
use crate::ffi::{err, Error, Result};
use std::path::{Path, PathBuf};

/// Fewer compute units than this are no gain over the processor they sit in: the two units a desktop Ryzen shows a screen with. They are used where they are asked for
/// by name (`GLYD_BACKEND`, `HIP_VISIBLE_DEVICES`), else not. (Every card of a generation the kernels are written for has 12 or more.)
pub const UNITS: u32 = 8;

/// A GPU of AMD's as the kernel lists it: its generation, as HIP's compute capability (gfx1100: 11, 0; gfx942: 9, 4), its compute units, and the number of its render
/// node (/dev/dri/renderD128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Card {
    pub cc: (i32, i32),
    pub units: u32,
    pub render: u32,
}

/// What of AMD's is on this computer, and what stands between it and Glyd.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// No GPU of AMD's.
    None,
    /// The few compute units inside a processor, and no more.
    Small,
    /// None that this program has kernels for.
    Other,
    /// The kernel lists one, and /dev/kfd is not here: a container that was not given it.
    NoDevice,
    /// The kernel lists one and does not say to this program what it is: a container that was not given it, and nothing here asks for it by name.
    Closed,
    /// The user may not open /dev/kfd or the GPU's render node.
    Shut,
    /// All a program needs but AMD's runtime, which this computer has not and Glyd has not brought.
    NoRuntime,
    /// A GPU, and a runtime that starts.
    Ready,
}

/// The GPUs of AMD's that the kernel lists under `sys` (/sys), in its order.
pub fn cards(sys: &Path) -> Vec<Card> {
    let nodes = sys.join("class/kfd/kfd/topology/nodes");
    let mut at: Vec<(u32, PathBuf)> = std::fs::read_dir(nodes)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some((e.file_name().to_string_lossy().parse().ok()?, e.path().join("properties"))))
        .collect();
    at.sort();
    at.iter().filter_map(|(_, p)| card(&std::fs::read_to_string(p).ok()?)).collect()
}

/// Whether the kernel lists a GPU of AMD's under `sys` whose properties it keeps from this program: a container's that was not given the GPU (a processor's node is open to
/// every program).
fn closed(sys: &Path) -> bool {
    let nodes = std::fs::read_dir(sys.join("class/kfd/kfd/topology/nodes"));
    nodes.into_iter().flatten().flatten().any(|n| {
        let told = std::fs::read(n.path().join("properties"));
        told.is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied)
    })
}

/// A GPU by its node's properties; None for a processor's node, which has no compute units.
fn card(properties: &str) -> Option<Card> {
    let of = |name: &str| properties.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.trim().parse::<u32>().ok());
    // (110001: 11.0, step 1; 90402: 9.4, step 2)
    let version = of("gfx_target_version").filter(|v| *v > 0)?;
    let units = of("simd_count")? / of("simd_per_cu").filter(|n| *n > 0)?;
    Some(Card { cc: ((version / 10_000) as i32, (version / 100 % 100) as i32), units, render: of("drm_render_minor").unwrap_or(0) })
}

/// Whether the environment names what of AMD's is used: a package of kernels for its GPUs, or the GPUs themselves.
pub fn named() -> bool {
    let set = |k: &str| std::env::var(k).is_ok_and(|v| !v.trim().is_empty());
    set("HIP_VISIBLE_DEVICES")
        || set("ROCR_VISIBLE_DEVICES")
        || std::env::var("GLYD_BACKEND").is_ok_and(|n| crate::backend::vendor_of(n.trim()) == Some(crate::plan::Vendor::Amd))
}

/// `State` of `cards`: `named` (`named`), whether this program has kernels for a compute capability (`runs`), whether a device's file opens (`opens`), and whether
/// there is a runtime (`runtime`), asked last and only where all else is there.
fn state_of(cards: &[Card], named: bool, runs: &dyn Fn((i32, i32)) -> bool, opens: &dyn Fn(&str) -> std::io::Result<()>, runtime: &dyn Fn() -> bool) -> State {
    if cards.is_empty() {
        return State::None;
    }
    let mine: Vec<&Card> = cards.iter().filter(|c| runs(c.cc)).collect();
    if mine.is_empty() {
        return if cards.iter().all(|c| c.units < UNITS) { State::Small } else { State::Other };
    }
    let Some(card) = mine.iter().find(|c| named || c.units >= UNITS) else {
        return if cards.iter().all(|c| c.units < UNITS) { State::Small } else { State::Other };
    };
    for file in ["/dev/kfd".to_string(), format!("/dev/dri/renderD{}", card.render)] {
        match opens(&file) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return State::NoDevice,
            Err(_) => return State::Shut,
        }
    }
    if runtime() {
        State::Ready
    } else {
        State::NoRuntime
    }
}

/// `State` of this computer (Linux: None elsewhere, where the driver's own runtime says it).
pub fn state() -> State {
    if !cfg!(target_os = "linux") || !crate::backend::makes(crate::plan::Vendor::Amd) {
        return State::None;
    }
    let (sys, named) = (Path::new("/sys"), named());
    let cards = cards(sys);
    if cards.is_empty() && closed(sys) {
        // (beside a card of NVIDIA's it is most likely the processor's own)
        let nvidia = || crate::topology::probe().gpus.iter().any(|g| g.vendor == "NVIDIA");
        return match named {
            true => State::NoDevice,
            false if nvidia() => State::None,
            false => State::Closed,
        };
    }
    let opens = |f: &str| std::fs::OpenOptions::new().read(true).write(true).open(f).map(|_| ());
    state_of(&cards, named, &crate::backend::runs_on_amd, &opens, &|| (crate::vendor::of(crate::plan::Vendor::Amd).driver)().is_ok())
}

impl State {
    /// Why a GPU of AMD's that is here is not used, and what to do about it; None where nothing is in the way, and where one that could not be used anyway sits
    /// beside a card of NVIDIA's (`nvidia`), which is what the user asks after.
    pub fn trouble(self, nvidia: bool) -> Option<(&'static str, &'static str)> {
        Some(match self {
            State::None | State::Ready => return None,
            State::Small | State::Other | State::Closed if nvidia => return None,
            State::Small => (
                "only the small AMD GPU inside this processor: the processor is faster, and models run on it",
                "Nothing to fix; GLYD_BACKEND with a package's name (glyd backend list) uses that GPU all the same",
            ),
            State::Other => (
                "an AMD GPU that Glyd has no kernels for: models run on the processor (correct and slow)",
                "Radeon RX 6000, 7000 and 9000, Ryzen AI's larger GPUs and Instinct MI300 and later have kernels",
            ),
            State::NoDevice | State::Closed => (
                "an AMD GPU, but this program was not given it (/dev/kfd is not here)",
                "In a container: --device /dev/kfd --device /dev/dri; else a Linux whose amdgpu driver has its compute part",
            ),
            State::Shut => ("an AMD GPU that this user may not open (/dev/kfd)", "sudo usermod -aG render,video \"$USER\", then sign out and in again"),
            State::NoRuntime => ("an AMD GPU, but AMD's runtime (HIP) is not here", "glyd backend fetch brings it (no administrator rights needed)"),
        })
    }

    /// `trouble` where a step of the user's would put a GPU to work, or may.
    pub fn step(self) -> Option<(&'static str, &'static str)> {
        self.trouble(false).filter(|_| self.mends() || self == State::Closed)
    }

    /// Whether what stands in the way can be put right, and a GPU that Glyd runs on is waiting.
    pub fn mends(self) -> bool {
        matches!(self, State::NoDevice | State::Shut | State::NoRuntime)
    }
}

// ---- the runtime ---------------------------------------------------------------------------------------------------------------------------------------------

/// The library the engine opens (src/vendor/rocm.rs); the rest it finds beside itself.
const LIBRARY: &str = "libamdhip64.so.7";

fn folder_name(h: &Hip) -> String {
    format!("hip-{}-{}", h.version, &h.sha256[..16.min(h.sha256.len())])
}

/// The library of the runtime in folder `dir`, where that is the runtime `h` and nothing else: its files alone, each with the sha256 the program knows, the folder and
/// they this user's or the system's alone to write. The path is through the folder as it was opened here (/proc/self/fd), which stays open while the program runs:
/// what is loaded is what was read, whatever is put in the folder's place.
#[cfg(target_os = "linux")]
fn whole(dir: &Path, h: &Hip) -> Option<PathBuf> {
    use std::io::Read;
    use std::os::fd::{AsRawFd, IntoRawFd};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    // SAFETY: geteuid takes nothing and cannot fail.
    let me = unsafe { libc::geteuid() };
    let held = |m: &std::fs::Metadata| (m.uid() == me || m.uid() == 0) && m.mode() & 0o022 == 0;
    let open = |p: &Path, flags: i32| std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | flags).open(p).ok();
    let folder = open(dir, libc::O_DIRECTORY)?;
    if !held(&folder.metadata().ok()?) {
        return None;
    }
    let at = PathBuf::from(format!("/proc/self/fd/{}", folder.as_raw_fd()));
    let known = |(name, sha): &(&str, &str)| {
        let Some(mut f) = open(&at.join(name), 0) else { return false };
        let mut b = Vec::new();
        f.metadata().is_ok_and(|m| m.is_file() && held(&m)) && f.read_to_end(&mut b).is_ok() && crate::backend::sha256_of(&b) == *sha
    };
    let alone = std::fs::read_dir(&at).ok()?.count() == h.files.len();
    if !(alone && h.files.iter().any(|f| f.0 == LIBRARY) && h.files.iter().all(known)) {
        return None;
    }
    let _ = folder.into_raw_fd();
    Some(at.join(LIBRARY))
}

#[cfg(not(target_os = "linux"))]
fn whole(_: &Path, _: &Hip) -> Option<PathBuf> {
    None
}

/// The runtime that was brought for this program, where it is here (looked for until it is: `bring` puts it there).
pub fn brought() -> Option<PathBuf> {
    static FOUND: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);
    let h = crate::backend::HIP.as_ref()?;
    let mut found = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    if found.is_none() {
        *found = crate::backend::folders().iter().find_map(|d| whole(&d.join(folder_name(h)), h));
    }
    found.clone()
}

/// The files of the runtime's archive put in `dir`, all of them or none.
fn unpack(archive: &[u8], h: &Hip, dir: &Path) -> std::result::Result<PathBuf, String> {
    use std::io::Read;
    let sha = crate::backend::sha256_of(archive);
    if sha != h.sha256 {
        return Err(format!("it is not the file this Glyd was built with (its sha256 is {sha})"));
    }
    let mut t = Vec::new();
    flate2::read::GzDecoder::new(archive).take(h.unpacked + (1 << 20)).read_to_end(&mut t).map_err(|e| format!("it cannot be read ({e})"))?;
    let said = |e: std::io::Error| format!("{}: {e}", dir.display());
    let to = dir.join(folder_name(h));
    let new = dir.join(format!(".{}.{}", folder_name(h), std::process::id()));
    let _ = std::fs::remove_dir_all(&new);
    std::fs::create_dir_all(&new).map_err(said)?;
    for (name, bytes) in crate::backend::untar(&t)? {
        std::fs::write(new.join(name), bytes).map_err(said)?;
    }
    if !new.join(LIBRARY).is_file() {
        let _ = std::fs::remove_dir_all(&new);
        return Err(format!("it holds no {LIBRARY}"));
    }
    shut(&new).map_err(said)?;
    // (a folder that is there and was not taken is not the runtime as it is known, or another user could write to it: removed, never written into)
    let _ = std::fs::remove_dir_all(&to);
    std::fs::rename(&new, &to).map_err(said)?;
    Ok(to)
}

/// The runtime put in `dir` from the release's file, or from a folder that holds it: for a computer with no network. None where `from` is or has no such file, or
/// where this program wants none.
pub(crate) fn install(from: &Path, dir: &Path) -> std::result::Result<Option<PathBuf>, String> {
    let Some(h) = crate::backend::HIP.as_ref() else { return Ok(None) };
    let file = if from.is_dir() { from.join(crate::backend::hip_asset()) } else { from.to_path_buf() };
    if !file.is_file() || !file.file_name().is_some_and(|n| n.to_string_lossy().starts_with("glyd-hip-runtime-")) {
        return Ok(None);
    }
    let said = |e: String| format!("{}: {e}", file.display());
    let bytes = std::fs::read(&file).map_err(|e| said(e.to_string()))?;
    let _held = crate::backend::one_at_a_time(dir)?;
    unpack(&bytes, h, dir).map(Some).map_err(said)
}

/// The runtimes in `dir` that other versions of Glyd brought.
pub(crate) fn old(dir: &Path) -> Vec<PathBuf> {
    let mine = crate::backend::HIP.as_ref().map(folder_name);
    let named = |p: &PathBuf| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("hip-") && Some(n.to_string_lossy().as_ref()) != mine.as_deref());
    std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| named(p) && p.join(LIBRARY).is_file()).collect()
}

/// The new folder's files written by their owner alone, whatever the user's umask is.
#[cfg(unix)]
fn shut(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    for f in std::fs::read_dir(dir)? {
        std::fs::set_permissions(f?.path(), std::fs::Permissions::from_mode(0o755))?;
    }
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o755))
}

#[cfg(not(unix))]
fn shut(_: &Path) -> std::io::Result<()> {
    Ok(())
}

/// AMD's runtime fetched where a GPU of AMD's waits for it and for nothing else, and no GPU of NVIDIA's is what Glyd uses: before the first question to a driver, which
/// settles whose GPUs this process runs on. `say` gets a line for each step; nothing is said, and nothing done, on every other computer.
pub fn bring(say: &dyn Fn(&str)) -> Result<()> {
    let Some(h) = crate::backend::HIP.as_ref() else { return Ok(()) };
    if state() != State::NoRuntime || (!named() && crate::vendor::nvidia_here()) {
        return Ok(());
    }
    let bad = |e: String| Error(format!("AMD's runtime (HIP) could not be fetched: {e}"));
    let dir = crate::backend::folder();
    let _held = crate::backend::one_at_a_time(&dir).map_err(bad)?;
    if brought().is_some() {
        return Ok(());
    }
    let from = crate::backend::Source::of(&crate::backend::hip_asset()).map_err(bad)?;
    say(&format!("Fetching AMD's runtime for this GPU: HIP {}, {:.0} MB ({})", h.version, h.size as f64 / 1e6, from.shown));
    let bytes = from.read(h.size + 1).map_err(|e| bad(format!("{}: {e}", from.shown)))?;
    let to = unpack(&bytes, h, &dir).map_err(|e| bad(format!("{}: {e}", from.shown)))?;
    say(&format!("HIP {} is in {}", h.version, crate::os::tilde(&to)));
    match (crate::vendor::of(crate::plan::Vendor::Amd).driver)() {
        Ok(_) => Ok(()),
        Err(e) => err(format!("AMD's runtime was fetched and does not start here: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::ErrorKind;

    /// (the two nodes of a Ryzen 9000 desktop, as Linux 7.0 lists them)
    const PROCESSOR: &str = "cpu_cores_count 32\nsimd_count 0\nsimd_per_cu 0\ngfx_target_version 0\nvendor_id 0\ndrm_render_minor 0\n";
    const RYZEN: &str = "cpu_cores_count 0\nsimd_count 4\nsimd_per_cu 2\nwave_front_size 32\ngfx_target_version 100306\nvendor_id 4098\ndrm_render_minor 129\n";

    fn gfx(version: u32, units: u32) -> Card {
        card(&format!("simd_count {}\nsimd_per_cu 2\ngfx_target_version {version}\ndrm_render_minor 128\n", 2 * units)).unwrap()
    }

    #[test]
    fn the_kernels_list_says_each_gpus_generation_and_units() {
        assert_eq!(card(PROCESSOR), None);
        assert_eq!(card(RYZEN), Some(Card { cc: (10, 3), units: 2, render: 129 }));
        assert_eq!((gfx(110_000, 96).cc, gfx(110_501, 40).cc, gfx(120_001, 64).cc, gfx(90_402, 304).cc), ((11, 0), (11, 5), (12, 0), (9, 4)));
        assert_eq!(card("simd_count 4\nsimd_per_cu 0\ngfx_target_version 100306\n"), None);
        assert_eq!(card(""), None);

        let sys = std::env::temp_dir().join(format!("glyd-amd-{}", std::process::id()));
        for (n, p) in [("0", PROCESSOR), ("10", RYZEN), ("2", "simd_count 192\nsimd_per_cu 2\ngfx_target_version 110000\ndrm_render_minor 128\n")] {
            let d = sys.join("class/kfd/kfd/topology/nodes").join(n);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("properties"), p).unwrap();
        }
        assert_eq!(cards(&sys).iter().map(|c| c.units).collect::<Vec<_>>(), [96, 2], "the kernel's order is by number");
        assert!(!closed(&sys));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let kept = sys.join("class/kfd/kfd/topology/nodes/2/properties");
            std::fs::set_permissions(&kept, std::fs::Permissions::from_mode(0o000)).unwrap();
            // (root reads it all the same)
            assert_eq!(closed(&sys), std::fs::read(&kept).is_err());
        }
        std::fs::remove_dir_all(&sys).unwrap();
        assert!(cards(&sys).is_empty() && !closed(&sys));
    }

    #[test]
    fn what_stands_between_an_amd_gpu_and_glyd_is_named() {
        let runs = |cc: (i32, i32)| cc.0 >= 10;
        let all = |_: &str| Ok(());
        let is = |cards: &[Card], named: bool| state_of(cards, named, &runs, &all, &|| true);
        let (card, small, old) = (gfx(110_000, 96), gfx(100_306, 2), gfx(90_012, 60));
        assert_eq!((is(&[], false), is(&[card], false)), (State::None, State::Ready));
        // (a desktop's own two units: not used unless they are asked for, and no hindrance to the card beside them)
        assert_eq!((is(&[small], false), is(&[small], true), is(&[small, card], false)), (State::Small, State::Ready, State::Ready));
        assert_eq!((is(&[old], false), is(&[old, small], false)), (State::Other, State::Other));

        let with = |file: &'static str, kind: ErrorKind| {
            let opens = move |f: &str| if f == file { Err(std::io::Error::from(kind)) } else { Ok(()) };
            state_of(&[card], false, &runs, &opens, &|| panic!("the runtime was looked for behind a shut door"))
        };
        assert_eq!(with("/dev/kfd", ErrorKind::NotFound), State::NoDevice);
        assert_eq!(with("/dev/kfd", ErrorKind::PermissionDenied), State::Shut);
        assert_eq!(with("/dev/dri/renderD128", ErrorKind::PermissionDenied), State::Shut);
        assert_eq!(state_of(&[card], false, &runs, &all, &|| false), State::NoRuntime);

        assert!([State::None, State::Ready].iter().all(|s| s.trouble(false).is_none() && !s.mends()));
        assert!([State::NoDevice, State::Shut, State::NoRuntime].iter().all(|s| s.trouble(true).is_some() && s.mends()));
        // (a desktop with a card of NVIDIA's and no driver for it yet: its processor's two units are not what is said)
        // (nor is a GPU that the kernel does not describe to a container, which may be those two)
        assert!([State::Small, State::Other, State::Closed].iter().all(|s| s.trouble(false).is_some() && s.trouble(true).is_none() && !s.mends()));
        assert_eq!(State::Closed.trouble(false), State::NoDevice.trouble(false));
        assert!([State::Small, State::Other, State::None, State::Ready].iter().all(|s| s.step().is_none()));
        assert!([State::Closed, State::NoDevice, State::Shut, State::NoRuntime].iter().all(|s| s.step() == s.trouble(false)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_runtime_is_put_in_whole_and_only_where_it_is_the_one_known() {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;
        let packed = |files: &[(&str, &[u8])]| {
            let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            z.write_all(&crate::backend::tar(files)).unwrap();
            z.finish().unwrap()
        };
        let sum = |b: &[u8]| -> &'static str { Box::leak(crate::backend::sha256_of(b).into_boxed_str()) };
        let files: &'static [_] = Box::leak(Box::new([(LIBRARY, sum(b"the library")), ("LICENSES.txt", sum(b"its licences"))]));
        let known = |archive: &[u8]| Hip { version: "7.2.1", sha256: sum(archive), size: archive.len() as u64, unpacked: 4096, files };
        let dir = std::env::temp_dir().join(format!("glyd-hip-{}", std::process::id()));
        let good = packed(&[(LIBRARY, b"the library"), ("LICENSES.txt", b"its licences")]);
        let h = known(&good);
        let to = unpack(&good, &h, &dir).unwrap();
        assert_eq!(std::fs::read(to.join(LIBRARY)).unwrap(), b"the library");
        // (what is opened is the folder that was read, also where another is put in its place)
        let lib = whole(&to, &h).unwrap();
        let aside = dir.join("aside");
        std::fs::rename(&to, &aside).unwrap();
        std::fs::create_dir(&to).unwrap();
        std::fs::write(to.join(LIBRARY), b"another library").unwrap();
        assert_eq!(std::fs::read(&lib).unwrap(), b"the library");
        assert!(whole(&to, &h).is_none());
        std::fs::remove_dir_all(&aside).unwrap();
        // (again over the one that is there; and one that others may write to, or that is not the known files and those alone, is not taken)
        let mode = |p: &Path, m: u32| std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        let anew = || {
            assert_eq!(unpack(&good, &h, &dir).unwrap(), to);
            assert!(whole(&to, &h).is_some());
        };
        for spoil in [
            &|| mode(&to.join(LIBRARY), 0o775) as (),
            &|| mode(&to.join("LICENSES.txt"), 0o666),
            &|| mode(&to, 0o777),
            &|| std::fs::write(to.join(LIBRARY), b"the librarY").unwrap(),
            &|| std::fs::write(to.join("libnuma.so.1"), b"one more").unwrap(),
            &|| std::fs::remove_file(to.join("LICENSES.txt")).unwrap(),
            &|| {
                std::fs::rename(to.join(LIBRARY), dir.join("elsewhere")).unwrap();
                std::os::unix::fs::symlink(dir.join("elsewhere"), to.join(LIBRARY)).unwrap();
            },
        ] as [&dyn Fn(); 7]
        {
            anew();
            spoil();
            assert!(whole(&to, &h).is_none());
        }
        std::fs::remove_file(dir.join("elsewhere")).unwrap();
        anew();
        std::os::unix::fs::symlink(&to, dir.join("link")).unwrap();
        assert!(whole(&dir.join("link"), &h).is_none());
        std::fs::remove_file(dir.join("link")).unwrap();

        let other = packed(&[(LIBRARY, b"another library")]);
        assert!(unpack(&other, &h, &dir).unwrap_err().contains("not the file this Glyd was built with"));
        let without = packed(&[("README", b"no library")]);
        assert!(unpack(&without, &known(&without), &dir).unwrap_err().contains("holds no libamdhip64"));
        // (nothing half done is left beside it, and one of another version is an old one)
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(old(&dir), [to], "this test's own is not the one this program was built with");
        std::fs::create_dir(dir.join("hip-empty")).unwrap();
        assert_eq!(old(&dir).len(), 1, "a folder without the library is not one of ours");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
