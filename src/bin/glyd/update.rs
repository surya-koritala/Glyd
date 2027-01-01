//! `glyd update [VERSION] [--check]`: this program moves itself to another release of Glyd, the latest or the one named (to go back), by the rules of
//! scripts/install.sh, which is the contract: the same files for each system (the compression program's tarball, and on Linux the engine's beside it where the
//! engine is installed; the zip on Windows), the same folder (install.sh's `~/.local/share/glyd/cli`, install.ps1's `%LOCALAPPDATA%\Glyd`), each file checked
//! against the sha256 the release lists (its SHA256SUMS, fetched over TLS) and its Sigstore signature with cosign, as the installer checks it.
//!
//! The files are downloaded into a staging folder beside the install (`staging_of`), where a download that is cut off goes on from where it stopped (an HTTP
//! range), checked there, and laid out as the install's new folder before anything of the install changes; `--download` stops there (`glyd run` and `glyd
//! serve` start it in the background when they find a newer release: glyd-engine/src/update_check.rs), and the next `glyd update` puts that build in place
//! with no download. The swap keeps the build it replaces (`previous_of`: `glyd update OLD` puts it back with no download), is finished by the next run
//! where it was cut off, and the background service is restarted on the new build when it answers no request (systemd, launchd, or Windows' scheduled task).
//!
//! A glyd that a package manager installed (Homebrew, pip or uv, cargo) is not replaced: the one command of that manager is said instead. Models, the config
//! file and the service's settings are not touched. `--check` reports and changes nothing; offline (`--offline`, GLYD_OFFLINE, HF_HUB_OFFLINE) nothing is asked
//! of the network, so the update is refused in words (unless GLYD_RELEASE_URL names a folder and a version is named, or a release is staged).

#![cfg_attr(not(feature = "update"), allow(dead_code))]

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The repository whose releases these are (install.sh's REPO).
pub const REPO: &str = "https://github.com/surya-koritala/Glyd";
/// The first release whose files are signed and listed in SHA256SUMS (install.sh's SIGNED_FROM): the oldest one `glyd update` moves to.
pub const SIGNED_FROM: &str = "0.34.0";
/// The cosign the release workflows sign with, and its sha256 for each platform this program downloads it for (install.sh's COSIGN_VERSION and COSIGN_SHA256_*,
/// held equal to them by a test).
const COSIGN_VERSION: &str = "v3.1.4";
const COSIGN: &[(&str, &str, &str, &str)] = &[
    ("linux", "x86_64", "linux-amd64", "424e2c97d0b45fd7a6b608a87f090f35633f4c23ece5f092d48bba11aaf4bbfa"),
    ("linux", "aarch64", "linux-arm64", "ade83b7aac62e131cacfe96d958948b2150cc9efec46a570a2649b8e27dedad2"),
    ("macos", "aarch64", "darwin-arm64", "9f9b8cd557cf2e5b3df3373a00baa005a86b02391e3e06dd0ce37b3a1533d3a4"),
];
/// Who signs a release's files: GitHub's token issuer, for the release workflow that built the file, at the release's tag.
const ISSUER: &str = "https://token.actions.githubusercontent.com";
const INSTALL_SH: &str = "curl -LsSf https://getglyd.com/install.sh | sh";
const INSTALL_PS1: &str = "irm https://getglyd.com/install.ps1 | iex";

// ---- versions ------------------------------------------------------------------------------------------------------------------------------------------

/// A release's version: three numbers and a pre-release (`0.26.0rc3`, `0.36.0-rc.1`), as given (`text`, which the release's tag is `v` and).
#[derive(Clone, Debug)]
pub struct Version {
    nums: [u64; 3],
    pre: Option<(String, u64)>,
    pub text: String,
}

impl Version {
    pub fn parse(s: &str) -> Option<Version> {
        let t = s.trim();
        let t = t.strip_prefix('v').unwrap_or(t);
        let end = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
        let (base, rest) = t.split_at(end);
        let parts: Vec<&str> = base.split('.').collect();
        if parts.len() != 3 || parts.iter().any(|p| p.is_empty()) {
            return None;
        }
        let mut nums = [0u64; 3];
        for (n, p) in nums.iter_mut().zip(&parts) {
            *n = p.parse().ok()?;
        }
        let pre = if rest.is_empty() {
            None
        } else {
            let r = rest.strip_prefix(['-', '.']).unwrap_or(rest);
            let letters: String = r.chars().take_while(|c| c.is_ascii_lowercase()).collect();
            let n = r[letters.len()..].strip_prefix('.').unwrap_or(&r[letters.len()..]);
            if letters.is_empty() || n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            Some((letters, n.parse().ok()?))
        };
        Some(Version { nums, pre, text: t.to_string() })
    }

    /// The same version as a release's tag and files spell it: `0.44.0-rc.1`, as Cargo has it, is `0.44.0rc1` (release.yml).
    fn as_tagged(&self) -> Version {
        let [x, y, z] = self.nums;
        let pre = self.pre.as_ref().map(|(l, n)| format!("{}{n}", if l == "rc" { "rc" } else { &l[..1] })).unwrap_or_default();
        Version { text: format!("{x}.{y}.{z}{pre}"), ..self.clone() }
    }
}

impl Ord for Version {
    fn cmp(&self, o: &Version) -> Ordering {
        // (a pre-release comes before its release)
        self.nums.cmp(&o.nums).then_with(|| match (&self.pre, &o.pre) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            (Some(a), Some(b)) => a.cmp(b),
        })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, o: &Version) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl PartialEq for Version {
    fn eq(&self, o: &Version) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}

impl Eq for Version {}

// ---- how this glyd was installed -----------------------------------------------------------------------------------------------------------------------

/// Which Python installer put the wheel's glyd where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Py {
    /// `uv tool install glyd`
    UvTool,
    /// `uv pip install glyd` into an environment
    Uv,
    Pip,
}

/// How the glyd at a path was installed.
#[derive(Clone, Debug, PartialEq)]
pub enum Method {
    /// install.sh: the program in `<data>/glyd/cli` (links to it in ~/.local/bin); `engine`: the engine's bundle is installed there too (LICENSE-engine, the
    /// glyd-engine link), so its tarball is the one glyd comes from.
    Script {
        dir: PathBuf,
        engine: bool,
    },
    /// install.ps1: glyd.exe in `%LOCALAPPDATA%\Glyd` (or GLYD_HOME), with LICENSE-engine and glyd-engine.exe beside it.
    Windows {
        dir: PathBuf,
    },
    Homebrew,
    Python(Py),
    Cargo,
    /// None of these: a build of one's own, or a copy.
    Other(PathBuf),
}

/// The installer named in a wheel's dist-info beside the environment whose `bin` (or `Scripts`) folder is `dir`, where glyd's is there.
fn wheel_installer(dir: &Path) -> Option<String> {
    let root = dir.parent()?;
    let mut sites: Vec<PathBuf> = vec![root.join("Lib/site-packages"), root.join("site-packages"), root.join("lib/site-packages")];
    for lib in ["lib", "lib64"] {
        for e in std::fs::read_dir(root.join(lib)).into_iter().flatten().flatten() {
            if e.file_name().to_string_lossy().starts_with("python") {
                sites.push(e.path().join("site-packages"));
            }
        }
    }
    for site in sites {
        for e in std::fs::read_dir(&site).into_iter().flatten().flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with("glyd-") && n.ends_with(".dist-info") {
                let who = std::fs::read_to_string(e.path().join("INSTALLER")).unwrap_or_default();
                return Some(if who.trim().is_empty() { "pip".to_string() } else { who.trim().to_string() });
            }
        }
    }
    None
}

/// How the program at `exe` (its path with links resolved) was installed: by its path, and the files install.sh and install.ps1 put beside it.
pub fn detect(exe: &Path) -> Method {
    let s = exe.to_string_lossy().replace('\\', "/");
    if s.contains("/Cellar/glyd/") {
        return Method::Homebrew;
    }
    if s.contains("/uv/tools/glyd/") {
        return Method::Python(Py::UvTool);
    }
    let Some(dir) = exe.parent() else { return Method::Other(exe.to_path_buf()) };
    if let Some(who) = wheel_installer(dir) {
        return Method::Python(if who == "uv" { Py::Uv } else { Py::Pip });
    }
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let licensed = dir.join("LICENSE-engine").is_file();
    if name(exe) == "glyd.exe" && licensed {
        return Method::Windows { dir: dir.to_path_buf() };
    }
    if name(exe) == "glyd" && name(dir) == "cli" && dir.parent().is_some_and(|g| name(g) == "glyd") {
        let engine = licensed || dir.join("glyd-engine").symlink_metadata().is_ok();
        return Method::Script { dir: dir.to_path_buf(), engine };
    }
    if s.contains("/.cargo/bin/") {
        return Method::Cargo;
    }
    Method::Other(exe.to_path_buf())
}

/// What a package manager's glyd is moved with, `to` the release asked for (None: the latest), and who that manager is.
pub fn instead(m: &Method, to: Option<&str>) -> Option<(&'static str, String)> {
    let py = if cfg!(windows) { "py -m pip" } else { "python3 -m pip" };
    Some(match (m, to) {
        (Method::Homebrew, None) => ("Homebrew", "brew upgrade glyd".to_string()),
        (Method::Homebrew, Some(v)) => (
            "Homebrew",
            format!("brew upgrade glyd (Homebrew has its formula's release alone; for glyd {v}: brew uninstall glyd, then curl -LsSf https://getglyd.com/install.sh | GLYD_VERSION={v} sh)"),
        ),
        (Method::Python(Py::UvTool), None) => ("uv (uv tool install)", "uv tool upgrade glyd".to_string()),
        (Method::Python(Py::UvTool), Some(v)) => ("uv (uv tool install)", format!("uv tool install --force glyd=={v}")),
        (Method::Python(Py::Uv), None) => ("uv (uv pip install)", "uv pip install --upgrade glyd".to_string()),
        (Method::Python(Py::Uv), Some(v)) => ("uv (uv pip install)", format!("uv pip install glyd=={v}")),
        (Method::Python(Py::Pip), None) => ("pip", format!("{py} install --upgrade glyd")),
        (Method::Python(Py::Pip), Some(v)) => ("pip", format!("{py} install glyd=={v}")),
        (Method::Cargo, None) => ("cargo install", format!("cargo install --locked --force --git {REPO} glyd glyd-store")),
        (Method::Cargo, Some(v)) => ("cargo install", format!("cargo install --locked --force --git {REPO} --tag v{v} glyd glyd-store")),
        _ => return None,
    })
}

// ---- the release's files -------------------------------------------------------------------------------------------------------------------------------

/// One file of a release to install: its name, the list of sums that names it (SHA256SUMS, SHA256SUMS-engine) and the workflow that signs it.
#[derive(Clone, Debug, PartialEq)]
pub struct Asset {
    pub name: String,
    pub sums: &'static str,
    pub workflow: &'static str,
}

/// The files of release `v` that install.sh (install.ps1 on Windows) installs on this system (`os`, `arch`: Rust's names), the engine's bundle where `engine`.
pub fn assets(v: &Version, os: &str, arch: &str, engine: bool) -> Result<Vec<Asset>, String> {
    let codec = |plat: &str| Asset { name: format!("glyd-v{}-{plat}.tar.gz", v.text), sums: "SHA256SUMS", workflow: "release.yml" };
    let bundle =
        |plat: &str, ext: &str| Asset { name: format!("glyd-engine-v{}-{plat}.{ext}", v.text), sums: "SHA256SUMS-engine", workflow: "release-gpu.yml" };
    Ok(match (os, arch) {
        ("macos", "aarch64") => vec![codec("macos-arm64")],
        ("linux", "x86_64" | "aarch64") => {
            let plat = format!("linux-{arch}");
            let mut a = vec![codec(&plat)];
            if engine {
                a.push(bundle(&plat, "tar.gz"));
            }
            a
        }
        ("windows", "x86_64") => vec![bundle("windows-x86_64", "zip")],
        _ => {
            return Err(format!(
                "there is no prebuilt glyd for {os} on {arch}: update it the way it was built (cargo install --locked --force --git {REPO} glyd glyd-store)"
            ))
        }
    })
}

/// Glyd Code's archive of release `v` for this system, the agent `glyd code` opens. It is signed and listed with the release's own files.
pub fn code_asset(v: &Version, os: &str, arch: &str) -> Result<Asset, String> {
    let (plat, ext) = match (os, arch) {
        ("macos", "aarch64") => ("macos-arm64", "tar.gz"),
        ("linux", "x86_64") => ("linux-x86_64", "tar.gz"),
        ("linux", "aarch64") => ("linux-aarch64", "tar.gz"),
        ("windows", "x86_64") => ("windows-x86_64", "zip"),
        _ => return Err(format!("there is no Glyd Code for {os} on {arch}")),
    };
    Ok(Asset { name: format!("glyd-code-v{}-{plat}.{ext}", v.text), sums: "SHA256SUMS", workflow: "release.yml" })
}

/// Whether the releases have Glyd Code's files: the first word of `code/released.txt`, which the release's own job reads too.
pub fn code_released() -> bool {
    include_str!("../../../code/released.txt").lines().find(|l| !l.starts_with('#')).and_then(|l| l.split_whitespace().next()) == Some("yes")
}

/// Where Glyd Code's programs are kept, one folder for each version: `programs` in Glyd's cache (the engine's `store::cache_root`, by the same rule).
pub fn programs_dir(env: &dyn Fn(&str) -> Option<std::ffi::OsString>) -> PathBuf {
    let cache = env("GLYD_CACHE").map(PathBuf::from).or_else(|| env("XDG_CACHE_HOME").map(|c| PathBuf::from(c).join("glyd")));
    let home = || PathBuf::from(env("HOME").filter(|h| !h.is_empty()).or_else(|| env("USERPROFILE")).unwrap_or_default());
    cache.unwrap_or_else(|| home().join(".cache").join("glyd")).join("programs")
}

/// The engine's bundle `a` without its GPU kernels (`glyd-core-*` for `glyd-engine-*`), which a release from 0.42.0 on has beside it; None for another file.
pub fn core_of(a: &Asset) -> Option<Asset> {
    a.name.strip_prefix("glyd-engine-").map(|rest| Asset { name: format!("glyd-core-{rest}"), ..a.clone() })
}

/// The sha256 a release's list of sums (SHA256SUMS: `HASH  NAME` a line, `*NAME` for a binary file) gives `name`, in small letters.
pub fn sum_of(sums: &str, name: &str) -> Option<String> {
    sums.lines().find_map(|l| {
        let mut w = l.split_whitespace();
        let (h, f) = (w.next()?, w.next()?);
        (f.strip_prefix('*').unwrap_or(f) == name && h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())).then(|| h.to_ascii_lowercase())
    })
}

// ---- the staging folder and the build an update replaced ------------------------------------------------------------------------------------------------

/// The last part of a folder's path.
fn base_of(dir: &Path) -> String {
    dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The update's own folder beside the install (`.cli.update` beside install.sh's `cli`, `.Glyd.update` beside install.ps1's `Glyd`). A release's files are
/// downloaded into its `vVERSION` folder (a file that is cut off is `NAME.part` there, and goes on from where it stopped), checked, and laid out as the install's
/// new folder in `vVERSION/new`; its file `staged` names the release whose new folder is complete and checked. It is removed once that build is in place.
/// The engine reads the same file for `glyd ps` and the start-up notice (glyd-engine/src/update_check.rs, `staged_in`).
pub fn staging_of(dir: &Path) -> PathBuf {
    dir.with_file_name(format!(".{}.update", base_of(dir)))
}

/// The build the last update replaced, kept beside the install (`cli.previous`, `Glyd.previous`): `glyd update OLD` puts it back with no download.
pub fn previous_of(dir: &Path) -> PathBuf {
    dir.with_file_name(format!("{}.previous", base_of(dir)))
}

/// Where a swap that was cut off left the build it replaced (install.sh's layout: `cli.previous.new`, made before the first file is moved, renamed to
/// `cli.previous` after the last).
fn keeping_of(dir: &Path) -> PathBuf {
    dir.with_file_name(format!("{}.previous.new", base_of(dir)))
}

/// The release named by the staging folder's `staged` file, where its new folder holds the program `exe` and every file the lay-out listed (`new.list`).
pub fn staged(dir: &Path, exe: &str) -> Option<Version> {
    let w = staging_of(dir);
    let v = Version::parse(&std::fs::read_to_string(w.join("staged")).ok()?)?;
    let at = w.join(format!("v{}", v.text));
    let list = std::fs::read_to_string(at.join("new.list")).ok()?;
    let complete = at.join("new").join(exe).is_file() && list.lines().filter(|l| !l.is_empty()).all(|n| at.join("new").join(n).symlink_metadata().is_ok());
    complete.then_some(v)
}

/// The downloads cut off in the staging folder: each file's name and the bytes it has so far.
pub fn cut_off(dir: &Path) -> Vec<(String, u64)> {
    let mut found = Vec::new();
    for v in std::fs::read_dir(staging_of(dir)).into_iter().flatten().flatten() {
        for f in std::fs::read_dir(v.path()).into_iter().flatten().flatten() {
            let n = f.file_name().to_string_lossy().into_owned();
            if let Some(name) = n.strip_suffix(".part") {
                found.push((name.to_string(), f.metadata().map_or(0, |m| m.len())));
            }
        }
    }
    found.sort();
    found
}

/// A number of bytes in words (`12.3 MB`).
fn size(b: u64) -> String {
    if b >= 1 << 20 {
        format!("{:.1} MB", b as f64 / (1u64 << 20) as f64)
    } else {
        format!("{} KB", b.div_ceil(1024))
    }
}

/// A file, or a link (made again, not followed), or a folder (each of its entries so), put at `to` as hard links where the file system has them, else copies:
/// the build an update replaces is kept so, at no cost of space, and a file of it is never written in place.
fn link_one(from: &Path, to: &Path) -> std::io::Result<()> {
    let md = from.symlink_metadata()?;
    if md.file_type().is_symlink() {
        #[cfg(unix)]
        return std::os::unix::fs::symlink(std::fs::read_link(from)?, to);
    }
    if md.is_dir() {
        return link_tree(from, to);
    }
    std::fs::hard_link(from, to).or_else(|_| std::fs::copy(from, to).map(|_| ()))
}

fn link_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        link_one(&e.path(), &to.join(e.file_name()))?;
    }
    Ok(())
}

/// Removes a file, a link or a folder.
fn remove_any(p: &Path) {
    match p.symlink_metadata() {
        Ok(m) if m.is_dir() => {
            let _ = std::fs::remove_dir_all(p);
        }
        Ok(_) => {
            let _ = std::fs::remove_file(p);
        }
        Err(_) => {}
    }
}

/// Whether Windows refused it because another program has the file, or one in the folder, in use: a virus scanner does for a moment at a download that has just ended, and at a
/// program that has run for the first time. (5: access is denied; 32: another program uses the file; 145: the folder is not empty, which one whose last file is still in use is not)
fn in_use_now(e: &std::io::Error) -> bool {
    cfg!(windows) && matches!(e.raw_os_error(), Some(5 | 32 | 145))
}

/// `work`, done again for up to `most` for as long as it fails as `busy` says; `waits` is called once, where it has taken some seconds.
fn done_soon(
    most: Duration,
    busy: &dyn Fn(&std::io::Error) -> bool,
    waits: &mut dyn FnMut(),
    mut work: impl FnMut() -> std::io::Result<()>,
) -> std::io::Result<()> {
    let (began, mut said) = (std::time::Instant::now(), false);
    loop {
        match work() {
            Err(e) if busy(&e) && began.elapsed() < most => {
                if !said && began.elapsed() >= Duration::from_secs(3) {
                    said = true;
                    waits();
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            done => return done,
        }
    }
}

/// `from` renamed to `to`, which takes its place where there is one: tried again for up to `most` while another program has a file of it in use (Windows).
fn rename_soon(from: &Path, to: &Path, most: Duration) -> std::io::Result<()> {
    put_soon(from, to, most, &|| {})
}

/// That, with `first` done before each try.
fn put_soon(from: &Path, to: &Path, most: Duration, first: &dyn Fn()) -> std::io::Result<()> {
    let mut waits = || {
        let name = to.file_name().unwrap_or_default().to_string_lossy();
        eprintln!("==> Windows has {name} in use still, most often for its virus scanner: waiting for that, {} seconds at the most", most.as_secs());
    };
    done_soon(most, &in_use_now, &mut waits, || {
        first();
        std::fs::rename(from, to)
    })
}

/// A file, a link or a folder removed, tried again for up to `most` while another program has a file of it in use (Windows): what is left then is nobody's loss but the disk's.
fn remove_soon(p: &Path, most: Duration) {
    let _ = done_soon(most, &in_use_now, &mut || {}, || match p.symlink_metadata() {
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(p),
        Ok(_) => std::fs::remove_file(p),
        Err(_) => Ok(()),
    });
}

/// How long a file that is ready waits for its place, while nothing has been changed yet.
const PLACE: Duration = Duration::from_secs(60);
/// How long one waits while others have been changed already, and what is taken away at the end. (Eight of a thousand programs just started were held by GitHub's Windows, most for less
/// than half a second, two for 7 and 10.)
const SHORT: Duration = Duration::from_secs(30);

/// Where a test cuts off the swap (`Cut::No` in the program): `Stop(i)` before the i-th file as a power cut or a kill would (nothing is undone), `Fail(i)`
/// at the i-th file as a file that cannot be moved would (what was done is undone), `Lost(i)` too, and none of those moved aside before it can be put back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cut {
    No,
    Stop(usize),
    Fail(usize),
    Lost(usize),
}

/// The swap on Linux and macOS, in which the install's folder `dir` always holds a program that runs: the installed build kept first, as links, in
/// `keeping_of(dir)` (where a swap that was cut off made it already, that one is kept: it is the build before that swap); then each file of the new build
/// `new` renamed over the install's own, which the system does in one step a file; the install's files the new build has none of removed; and the kept
/// build named `previous_of(dir)`. A file that cannot be moved undoes those moved before it from the kept build. Cut off at any point, the next `glyd
/// update` finishes it from the staging folder.
pub fn swap_unix(dir: &Path, new: &Path, cut: Cut) -> Result<(), String> {
    let keep = keeping_of(dir);
    if !keep.is_dir() {
        let tmp = dir.with_file_name(format!("{}.previous.tmp", base_of(dir)));
        remove_any(&tmp);
        link_tree(dir, &tmp)
            .and_then(|_| std::fs::rename(&tmp, &keep))
            .map_err(|e| format!("could not keep the installed build beside it ({}): {e}: nothing was changed", keep.display()))?;
    }
    let mut names: Vec<String> =
        std::fs::read_dir(new).map_err(|e| format!("{}: {e}", new.display()))?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    let mut done: Vec<&str> = Vec::new();
    for (i, n) in names.iter().enumerate() {
        if cut == Cut::Stop(i) {
            return Err(format!("cut off before {n}"));
        }
        let moved = if cut == Cut::Fail(i) { Err(std::io::Error::other("a failure the test made")) } else { std::fs::rename(new.join(n), dir.join(n)) };
        if let Err(e) = moved {
            for d in done.iter().rev() {
                let (k, to, t) = (keep.join(d), dir.join(d), dir.join(format!(".{d}.undo")));
                remove_any(&t);
                // (the new file back in the new folder, which stays complete for the next run; then the old one in its place)
                let _ = link_one(&to, &new.join(d));
                if k.symlink_metadata().is_ok() {
                    if link_one(&k, &t).is_ok() {
                        let _ = std::fs::rename(&t, &to);
                    }
                } else {
                    remove_any(&to);
                }
            }
            remove_any(&keep);
            return Err(format!("could not put {n} in {}: {e}: the install is as it was", dir.display()));
        }
        done.push(n);
    }
    for e in std::fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
        if !names.iter().any(|n| *n == e.file_name().to_string_lossy()) {
            remove_any(&e.path());
        }
    }
    let previous = previous_of(dir);
    remove_any(&previous);
    if let Err(e) = std::fs::rename(&keep, &previous) {
        eprintln!("glyd update: the build it replaced could not be kept as {} ({e}): glyd update OLD downloads it again", previous.display());
        remove_any(&keep);
    }
    Ok(())
}

/// The build install.ps1 installed in `dir` kept as `previous_of(dir)` before the swap of Windows (`swap_files`), as copies of its files: glyd.exe,
/// glyd-engine.exe, glyd-tray.exe (the icon), LICENSE-engine, NOTICE-engine and the GPU libraries, those it has.
pub fn keep_windows(dir: &Path) -> Result<(), String> {
    let (previous, tmp) = (previous_of(dir), dir.with_file_name(format!("{}.previous.tmp", base_of(dir))));
    remove_any(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    for f in ["glyd.exe", "glyd-engine.exe", "glyd-tray.exe", "LICENSE-engine", "NOTICE-engine", "libglyd_gpu_cuda13.dll", "libglyd_gpu_cuda12.dll"] {
        if dir.join(f).is_file() {
            std::fs::copy(dir.join(f), tmp.join(f)).map_err(|e| format!("could not keep {} ({e}): nothing was changed", dir.join(f).display()))?;
        }
    }
    remove_any(&previous);
    rename_soon(&tmp, &previous, PLACE).map_err(|e| format!("could not keep the installed build as {} ({e}): nothing was changed", previous.display()))
}

/// Whether the icon (glyd tray) is shown to this account: it holds `glyd/tray.lock` in the state folder `state` for as long as it runs (glyd-tray/src/main.rs).
pub fn icon_shown(state: &Path) -> bool {
    let Ok(f) = std::fs::File::options().write(true).open(state.join("glyd").join("tray.lock")) else { return false };
    matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock))
}

// ---- the background service ----------------------------------------------------------------------------------------------------------------------------

/// The background service of this account, where `glyd service install` (or install.sh's unit) set one up: how its manager is asked whether it runs, and
/// how it is restarted. Its names are the ones glyd-engine/src/service.rs gives it (a test holds them equal).
#[derive(Clone, Debug, PartialEq)]
pub struct Service {
    /// The service as its manager names it, said to the user.
    pub what: String,
    /// The command whose success (and, where `running_says` is given, whose output being that word) says it is running.
    pub running: Vec<String>,
    pub running_says: Option<&'static str>,
    /// The commands that restart it, in order.
    pub restart: Vec<Vec<String>>,
    /// The file or command that holds its flags (for its port).
    pub unit: Option<PathBuf>,
}

/// The launchd label, the scheduled task and the systemd unit of the service (glyd-engine/src/service.rs).
pub const LAUNCHD_LABEL: &str = "com.getglyd.glyd";
pub const TASK: &str = "GlydService";
pub const UNIT: &str = "glyd.service";

fn words(w: &[&str]) -> Vec<String> {
    w.iter().map(|s| s.to_string()).collect()
}

/// The service on system `os` where its unit is set up: on Linux the systemd user unit (`config`/systemd/user/glyd.service), on macOS the launchd agent
/// (`home`/Library/LaunchAgents/com.getglyd.glyd.plist), on Windows the scheduled task (`task_exists`). `uid` is this account's number (launchd's domain).
pub fn service_of(os: &str, home: &Path, config: &Path, uid: &str, task_exists: &dyn Fn() -> bool) -> Option<Service> {
    match os {
        "linux" => {
            let unit = config.join("systemd/user").join(UNIT);
            unit.is_file().then(|| Service {
                what: format!("the systemd user unit {UNIT}"),
                running: words(&["systemctl", "--user", "is-active", "--quiet", UNIT]),
                running_says: None,
                restart: vec![words(&["systemctl", "--user", "try-restart", UNIT])],
                unit: Some(unit),
            })
        }
        "macos" => {
            // (one that does not start at login, `glyd service login off`, has its agent's file beside its logs)
            let plist = ["Library/LaunchAgents", ".local/state/glyd/logs"]
                .map(|d| home.join(d).join(format!("{LAUNCHD_LABEL}.plist")))
                .into_iter()
                .find(|p| p.is_file());
            let target = format!("gui/{uid}/{LAUNCHD_LABEL}");
            plist.map(|plist| Service {
                what: format!("the launchd agent {LAUNCHD_LABEL}"),
                running: vec!["launchctl".into(), "print".into(), target.clone()],
                running_says: None,
                restart: vec![vec!["launchctl".into(), "kickstart".into(), "-k".into(), target]],
                unit: Some(plist),
            })
        }
        "windows" => task_exists().then(|| Service {
            what: format!("the scheduled task {TASK}"),
            running: words(&["powershell", "-NoProfile", "-NonInteractive", "-Command", &format!("(Get-ScheduledTask -TaskName {TASK}).State")]),
            running_says: Some("Running"),
            restart: vec![words(&["schtasks", "/End", "/TN", TASK]), words(&["schtasks", "/Run", "/TN", TASK])],
            unit: None,
        }),
        _ => None,
    }
}

/// The port named in a service's unit (systemd's ExecStart line, launchd's ProgramArguments, the task's XML): the word after `--port`.
pub fn port_in(unit: &str) -> Option<u16> {
    let flat = unit.replace("<string>", " ").replace("</string>", " ").replace("<Arguments>", " ").replace("</Arguments>", " ");
    let mut w = flat.split_whitespace();
    while let Some(x) = w.next() {
        if x == "--port" {
            return w.next()?.parse().ok();
        }
    }
    None
}

/// The requests the service is answering, from `glyd ps --json` (each model's `in_flight`).
pub fn in_flight(ps_json: &str) -> u64 {
    ps_json.split("\"in_flight\":").skip(1).filter_map(|r| r.trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok()).sum()
}

/// What became of the service after an update.
#[derive(Debug, PartialEq)]
pub enum Restarted {
    /// Not running: it starts the new build when it next starts.
    NotRunning,
    /// Restarted on the new build (after the requests it was answering ended, where it was answering any).
    Yes,
    /// Still answering requests when the wait ended: not restarted.
    Busy(u64),
    /// Its manager would not restart it.
    Refused,
}

/// The service restarted on the new build when it is idle: asked whether it runs (`run` gives a command's success and output), then whether it is answering
/// requests (`busy`: the requests in flight, None where that cannot be told), waiting for them to end for `wait` at most, a look every `tick`; a service that is
/// still busy is left on the old build.
pub fn restart_when_idle(
    s: &Service,
    run: &dyn Fn(&[String]) -> Option<(bool, String)>,
    busy: &dyn Fn() -> Option<u64>,
    wait: std::time::Duration,
    tick: std::time::Duration,
    said: &mut dyn FnMut(String),
) -> Restarted {
    let running = match run(&s.running) {
        Some((true, out)) => s.running_says.is_none_or(|w| out.trim() == w),
        _ => false,
    };
    if !running {
        return Restarted::NotRunning;
    }
    let start = std::time::Instant::now();
    let mut told = false;
    loop {
        match busy() {
            Some(n) if n > 0 => {
                if start.elapsed() >= wait {
                    return Restarted::Busy(n);
                }
                if !told {
                    said(format!(
                        "The background service is answering {n} request{}: it is restarted on the new build when they end ({} at most; Ctrl-C leaves it on the old build until it starts again)",
                        if n == 1 { "" } else { "s" },
                        if wait.as_secs() >= 60 { format!("{} minutes", wait.as_secs() / 60) } else { format!("{} seconds", wait.as_secs()) }
                    ));
                    told = true;
                }
                std::thread::sleep(tick);
            }
            _ => break,
        }
    }
    if s.restart.iter().all(|c| run(c).is_some_and(|(ok, _)| ok)) {
        Restarted::Yes
    } else {
        Restarted::Refused
    }
}

// ---- the network and the work --------------------------------------------------------------------------------------------------------------------------

#[cfg(feature = "update")]
pub use online::*;

#[cfg(feature = "update")]
mod online {
    use super::*;
    use crate::net;
    use sha2::{Digest, Sha256};
    use std::io::{Read, Write};
    use std::process::Command;
    use std::time::Duration;

    /// Where the release's files are fetched from: the GitHub release of `repo`, or `mirror` (GLYD_RELEASE_URL: https://..., or a folder: file:///DIR, on
    /// Windows C:\DIR too) for every file.
    pub struct Source {
        pub repo: String,
        pub mirror: Option<String>,
    }

    impl Source {
        /// The files are in a folder of this computer or its network: nothing is asked of a server.
        fn is_folder(&self) -> bool {
            self.mirror.as_deref().is_some_and(|m| net::folder(m).is_some())
        }

        pub fn url(&self, v: &Version, name: &str) -> String {
            match &self.mirror {
                // (a folder as Windows writes it)
                Some(m) if self.is_folder() && !m.starts_with("file://") => format!("{}\\{name}", m.trim_end_matches(['/', '\\'])),
                Some(m) => format!("{}/{name}", m.trim_end_matches('/')),
                None => format!("{}/releases/download/v{}/{name}", self.repo, v.text),
            }
        }
    }

    /// How the files are fetched: the latest release's version, and a file saved.
    pub trait Fetch {
        fn latest(&self, repo: &str) -> Result<String, String>;
        fn save(&self, url: &str, to: &Path) -> Result<(), String>;
        /// How long the file at `url` is. None: it is not there, or nobody says.
        fn size(&self, _url: &str) -> Option<u64> {
            None
        }
    }

    /// The network, by the repository's one set of rules (net.rs: the environment's proxies, the system's and a company's certificate authorities): https only
    /// (and file:// for a mirror that is a folder). `loopback_http`: plain http to this computer too, for the tests' release server.
    pub struct Web {
        files: net::Client,
        latest: net::Client,
        loopback_http: bool,
    }

    const NAME: &str = concat!("glyd/", env!("CARGO_PKG_VERSION"));

    impl Web {
        pub fn new(loopback_http: bool) -> Web {
            let tune = |b: net::Builder| b.user_agent(NAME).timeout_connect(Some(Duration::from_secs(30))).timeout_recv_response(Some(Duration::from_secs(60)));
            Web { files: net::Client::new(tune), latest: net::Client::new(move |b| tune(b).max_redirects(0)), loopback_http }
        }

        fn allowed(&self, url: &str) -> Result<(), String> {
            match net::parts(url) {
                Some((true, _, _)) => Ok(()),
                Some((false, h, _)) if self.loopback_http && (h == "127.0.0.1" || h == "localhost" || h == "::1") => Ok(()),
                _ => Err(format!(
                    "{} is not an https address: glyd update fetches over https alone (or from a folder: file:///DIR, on Windows C:\\DIR too)",
                    net::shown(url)
                )),
            }
        }

        fn call(&self, c: &net::Client, url: &str) -> Result<ureq::http::Response<ureq::Body>, String> {
            self.call_from(c, url, 0).map_err(|e| e.1)
        }

        /// A GET of `url`, from byte `from` on where it is not 0 (`Range: bytes=FROM-`); an error with the status the server answered, where it answered one.
        fn call_from(&self, c: &net::Client, url: &str, from: u64) -> Result<ureq::http::Response<ureq::Body>, (Option<u16>, String)> {
            self.allowed(url).map_err(|e| (None, e))?;
            let via = c.route(url).map_err(|e| (None, e))?;
            let mut req = c.agent(via.as_ref()).get(url);
            if from > 0 {
                req = req.header("Range", format!("bytes={from}-"));
            }
            req.call().map_err(|e| {
                let code = if let ureq::Error::StatusCode(c) = e { Some(c) } else { None };
                (code, format!("{}: {}", net::shown(url), net::why(&e, url, via.as_ref())))
            })
        }
    }

    /// The part of a download that is written so far, beside where the whole file goes (`NAME.part`).
    pub fn part_of(to: &Path) -> PathBuf {
        to.with_file_name(format!("{}.part", to.file_name().unwrap_or_default().to_string_lossy()))
    }

    impl Fetch for Web {
        /// The latest release: where `REPO/releases/latest` sends to (`.../releases/tag/vX.Y.Z`), which needs no API and no token.
        fn latest(&self, repo: &str) -> Result<String, String> {
            let url = format!("{repo}/releases/latest");
            let r = self.call(&self.latest, &url)?;
            let to = r.headers().get("location").and_then(|l| l.to_str().ok()).unwrap_or_default();
            match to.rsplit_once("/releases/tag/") {
                Some((_, tag)) if !tag.is_empty() => Ok(tag.trim_start_matches('v').to_string()),
                _ => Err(format!(
                    "{url} did not name the latest release (status {}{})",
                    r.status().as_u16(),
                    if to.is_empty() { String::new() } else { format!(", to {to}") }
                )),
            }
        }

        fn size(&self, url: &str) -> Option<u64> {
            self.allowed(url).ok()?;
            let via = self.files.route(url).ok()?;
            let r = self.files.agent(via.as_ref()).get(url).header("Range", "bytes=0-0").call().ok()?;
            r.headers().get("content-range")?.to_str().ok()?.rsplit('/').next()?.trim().parse().ok()
        }

        /// The file at `url` saved as `to`, through `NAME.part`: a download that is cut off leaves its part, and the next save of that file asks the server for
        /// the rest of it (`Range`); a server that sends the whole file instead, or a part that is no beginning of it, starts it again.
        fn save(&self, url: &str, to: &Path) -> Result<(), String> {
            let part = part_of(to);
            if let Some(p) = net::folder(url) {
                return std::fs::copy(&p, &part)
                    .map(|_| ())
                    .map_err(|e| format!("{}: {e}", p.display()))
                    .and_then(|_| std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display())))
                    .inspect_err(|_| {
                        let _ = std::fs::remove_file(&part);
                    });
            }
            let have = std::fs::metadata(&part).map_or(0, |m| m.len());
            let r = match self.call_from(&self.files, url, have) {
                Ok(r) => r,
                // (416: the part is no beginning of the file the server has now: from the start)
                Err((Some(416), _)) if have > 0 => {
                    let _ = std::fs::remove_file(&part);
                    self.call_from(&self.files, url, 0).map_err(|e| e.1)?
                }
                Err(e) => return Err(e.1),
            };
            // (206 with the range asked for: the rest, after the part; anything else is the whole file)
            let range = r.headers().get("content-range").and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
            let goes_on = have > 0 && r.status().as_u16() == 206 && range.starts_with(&format!("bytes {have}-"));
            let mut f = if goes_on { std::fs::OpenOptions::new().append(true).open(&part) } else { std::fs::File::create(&part) }
                .map_err(|e| format!("{}: {e}", part.display()))?;
            let mut body = r.into_body().into_reader();
            std::io::copy(&mut body, &mut f).and_then(|_| f.flush()).map_err(|e| {
                let so_far = std::fs::metadata(&part).map_or(0, |m| m.len());
                format!("{}: {e} (cut off at {}: run it again and it goes on from there)", net::shown(url), size(so_far))
            })?;
            drop(f);
            rename_soon(&part, to, PLACE).map_err(|e| format!("{}: {e} (all of it has come, and it is taken from there the next time)", to.display()))
        }
    }

    pub fn sha256_file(p: &Path) -> Result<String, String> {
        let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf).map_err(|e| format!("{}: {e}", p.display()))?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
    }

    /// What the environment says for the update: install.sh's variables, read once.
    #[derive(Default)]
    pub struct Settings {
        /// GLYD_SKIP_VERIFY=1: the signature is not checked (the sha256 still is).
        pub skip_verify: bool,
        /// GLYD_VERIFY_IDENTITY: who signed, in place of the release workflow at the release's tag.
        pub identity: Option<String>,
        /// GLYD_RELEASE_URL: a mirror or a folder holding the release's files.
        pub mirror: Option<String>,
        /// What asked for no network (`--offline`, GLYD_OFFLINE, HF_HUB_OFFLINE), where anything did.
        pub offline: Option<&'static str>,
        /// Whether the background service of this account is restarted on the new build (the program: yes; the tests: no, they touch no service of the
        /// computer they run on).
        pub service: bool,
    }

    /// Say a line of the update's progress.
    fn say(s: &str) {
        println!("==> {s}");
    }

    /// What `glyd update` is asked to do: say what it would do (`--check`), download and check a release into the staging folder and stop there (`--download`,
    /// which `glyd run` and `glyd serve` start in the background when a newer release is out), or put it in place.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Mode {
        Check,
        Download,
        Install,
        /// Glyd Code of this program's own version, and nothing of the install (`glyd_code`).
        GlydCode,
    }

    /// The staging folder, held by one `glyd update` at a time (a lock on its file `lock`, which the system lets go of when the process ends, however it ends).
    pub(crate) struct Held(#[allow(dead_code)] std::fs::File);

    /// The lines that say what downloads in the staging folder of the install `dir` were cut off, none where another `glyd update` is downloading into it now: a
    /// part it is writing is not cut off, and the refusal that follows (`hold`) says what runs. (A second `glyd update` once said "A download was cut off" of the
    /// first one's, then refused.)
    pub(crate) fn cut_off_lines(dir: &Path) -> Vec<String> {
        if in_use(&staging_of(dir)) {
            return Vec::new();
        }
        cut_off(dir).into_iter().map(|(name, have)| format!("A download was cut off: {name}, {} so far; glyd update goes on from there", size(have))).collect()
    }

    /// Whether another `glyd update` holds the staging folder `w` now (`hold`'s lock is taken, so this one would be refused).
    pub(crate) fn in_use(w: &Path) -> bool {
        let Ok(f) = std::fs::OpenOptions::new().read(true).write(true).open(w.join("lock")) else { return false };
        matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock))
    }

    pub(crate) fn hold(w: &Path) -> Result<Held, String> {
        std::fs::create_dir_all(w).map_err(|e| format!("could not make {}: {e}", w.display()))?;
        let p = w.join("lock");
        let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut tries = 0;
        loop {
            match f.try_lock() {
                Ok(()) => return Ok(Held(f)),
                // (a lock just let go can be held a moment longer by a program another thread of this process was starting, whose copy of the file ends
                // at its exec: tried again for up to a second; a download of another glyd update holds it for minutes)
                Err(std::fs::TryLockError::WouldBlock) if tries < 20 => {
                    tries += 1;
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(std::fs::TryLockError::WouldBlock) => {
                    return Err(format!(
                        "another glyd update is downloading into {} (glyd run and glyd serve start one in the background when a newer release is out): run this again when it has ended",
                        w.display()
                    ))
                }
                Err(std::fs::TryLockError::Error(e)) => return Err(format!("{}: {e}", p.display())),
            }
        }
    }

    /// The asked-for update of the install `m` (install.sh's or install.ps1's), at `installed`: Ok(the exit status). The release is downloaded into the staging
    /// folder beside the install (`staging_of`), going on from where a download that was cut off stopped, checked there, and laid out as the install's new
    /// folder; `Mode::Download` stops there. A release staged before (by `--download`), or the build the last update replaced (`previous_of`), is put in place
    /// with no download. The swap keeps the build it replaces as `previous_of(dir)`, and the background service is restarted on the new build when it is idle.
    pub fn update(
        m: &Method,
        installed: &Version,
        to: Option<&Version>,
        mode: Mode,
        set: &Settings,
        fetch: &dyn Fetch,
        src: &Source,
        (os, arch): (&str, &str),
    ) -> Result<i32, String> {
        let (dir, engine) = match m {
            Method::Script { dir, engine } => (dir.clone(), *engine),
            Method::Windows { dir } => (dir.clone(), true),
            _ => unreachable!("an install of install.sh's or install.ps1's"),
        };
        let windows = matches!(m, Method::Windows { .. });
        let exe = if windows { "glyd.exe" } else { "glyd" };
        let folder = src.is_folder();
        // (offline: a folder of the named release's files, or a release staged before, which needs no network to be put in place)
        let staged_here = staged(&dir, exe);
        let offline_staged = mode == Mode::Install && staged_here.as_ref().is_some_and(|s| to.is_none_or(|t| t == s) && s != installed);
        if let Some(why) = set.offline {
            if !(folder && to.is_some()) && !offline_staged {
                return Err(format!(
                    "{why} is set, so nothing is asked of the network: glyd update cannot look up or download a release. Without it, run glyd update again; with no \
                     network at all, put the release's files in a folder and run GLYD_RELEASE_URL=file:///DIR glyd update VERSION."
                ));
            }
        }
        let how = if windows { "install.ps1" } else { "install.sh" };
        say(&format!("Installed: glyd {} ({how}, {})", installed.text, dir.display()));
        let w = staging_of(&dir);
        // (a swap that was cut off, on Linux and macOS: the build it replaced is still kept aside, and the staging folder names the release)
        let unfinished =
            if !windows && keeping_of(&dir).is_dir() { std::fs::read_to_string(w.join("staged")).ok().and_then(|s| Version::parse(&s)) } else { None };
        if let Some(v) = &unfinished {
            if mode != Mode::Install {
                say(&format!("The last update was cut off while it put glyd {} in place: glyd update finishes it", v.text));
                return Ok(0);
            }
            say(&format!("The last update was cut off while it put glyd {} in place: it is finished now", v.text));
        }
        let mut ready = staged(&dir, exe);
        if unfinished.is_none() && ready.as_ref() == Some(installed) {
            // (the release staged is the one installed: nothing of it is left to put in place)
            let _ = std::fs::remove_dir_all(&w);
            ready = None;
        }
        if let (Some(v), None) = (&ready, &unfinished) {
            say(&format!("Staged: glyd {} (downloaded and checked, in {}): glyd update puts it in place with no download", v.text, w.display()));
        }
        for line in cut_off_lines(&dir) {
            say(&line);
        }
        let target = match (&unfinished, to) {
            (Some(v), _) => v.clone(),
            (None, Some(v)) => {
                say(&format!("Asked for: glyd {}", v.text));
                v.clone()
            }
            (None, None) if set.offline.is_some() => {
                let s = staged_here.clone().expect("offline only with a release staged");
                say(&format!("Offline: the staged glyd {} is put in place", s.text));
                s
            }
            (None, None) => {
                if src.mirror.is_some() {
                    return Err("GLYD_RELEASE_URL names one release's files, not the latest: name the version (glyd update VERSION)".to_string());
                }
                match fetch.latest(&src.repo) {
                    Ok(t) => {
                        let v = Version::parse(&t).ok_or_else(|| format!("the latest release's tag, {t}, is not a version"))?;
                        say(&format!("Newest release: glyd {}", v.text));
                        v
                    }
                    // (no network: a release staged before is put in place all the same)
                    Err(e) => match &ready {
                        Some(s) if mode == Mode::Install && s > installed => {
                            say(&format!("The newest release could not be asked ({e}): the staged glyd {} is put in place", s.text));
                            s.clone()
                        }
                        _ => return Err(e),
                    },
                }
            }
        };
        if mode == Mode::Check {
            let s = match target.cmp(installed) {
                Ordering::Greater => format!("glyd update moves this install to {} (nothing was changed)", target.text),
                Ordering::Equal => "this install is that release already".to_string(),
                Ordering::Less if to.is_some() => format!("glyd update {} moves this install back to it (nothing was changed)", target.text),
                Ordering::Less => "this install is newer than the latest release".to_string(),
            };
            say(&s);
            return Ok(0);
        }
        if unfinished.is_none() {
            if target == *installed {
                say(&format!("glyd {} is installed already: nothing to do", target.text));
                return Ok(0);
            }
            if to.is_none() && target < *installed {
                say("this install is newer than the latest release: nothing to do (glyd update VERSION moves it to a release)");
                return Ok(0);
            }
        }
        let floor = Version::parse(SIGNED_FROM).expect("a version");
        if target < floor {
            return Err(format!(
                "glyd update moves to releases from {SIGNED_FROM} on (signed, with SHA256SUMS); for glyd {}: curl -LsSf https://getglyd.com/install.sh | GLYD_VERSION={} sh",
                target.text, target.text
            ));
        }
        let files = assets(&target, os, arch, engine)?;
        let held = hold(&w)?;
        let at = w.join(format!("v{}", target.text));
        let new = at.join("new");
        let previous = previous_of(&dir);
        if ready.as_ref() == Some(&target) && version_of(&new.join(exe)).as_ref() == Some(&target) {
            say(&format!("glyd {} was downloaded and checked before: it is put in place with no download", target.text));
        } else if mode == Mode::Install && unfinished.is_none() && version_of(&previous.join(exe)).as_ref() == Some(&target) {
            // (the build the last update replaced, as it was kept: no download, and no check but that it starts and says it is that release)
            only(&w, &target);
            remove_any(&at);
            link_tree(&previous, &new).map_err(|e| format!("could not lay out {} again ({e}): nothing was changed", previous.display()))?;
            mark(&w, &target)?;
            say(&format!("glyd {} is the build the last update replaced ({}): it is put back with no download", target.text, previous.display()));
        } else {
            stage(&files, &target, set, fetch, src, &w, exe, (os, arch))?;
        }
        if mode == Mode::Download {
            say(&format!("glyd {} is downloaded and checked, in {}: glyd update puts it in place, in one step and with no download", target.text, w.display()));
            return Ok(0);
        }
        if windows {
            keep_windows(&dir)?;
            swap_files(&dir, &new, Cut::No)?;
        } else {
            swap_unix(&dir, &new, Cut::No)?;
        }
        drop(held);
        let _ = std::fs::remove_dir_all(&w);
        say(&format!("glyd {} is installed in {} (it was {})", target.text, dir.display(), installed.text));
        if set.service {
            restart_service(&dir, exe, os);
            // (the icon is a program of its own, which an update replaces on the disk and does not restart)
            let folder = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
            let home = || folder("HOME").or_else(|| folder("USERPROFILE").filter(|_| windows)).unwrap_or_default();
            if icon_shown(&folder("XDG_STATE_HOME").unwrap_or_else(|| home().join(".local").join("state"))) {
                say("The icon that is shown is the old build's until it is quit and shown again (glyd tray)");
            }
        }
        let kept = if previous.is_dir() { format!(" (the build it replaced is kept in {}: no download)", previous.display()) } else { String::new() };
        if target < *installed {
            say(&format!(
                "To go forward again: glyd update, where glyd {} has it (a release before glyd update came has not: {INSTALL_SH}){kept}",
                target.text
            ));
        } else if unfinished.is_none() {
            say(&format!("To go back: glyd update {}{kept}", installed.text));
        }
        Ok(0)
    }

    /// `glyd update --glyd-code`: Glyd Code of release `v`, this program's own, in `programs/glyd-code-VERSION`: downloaded beside it, going on from where a
    /// download stopped, checked as a release's other files are, started once, and moved there in one step; the versions before it are removed. A copy that
    /// is there already is left as it is.
    pub fn glyd_code(v: &Version, programs: &Path, set: &Settings, fetch: &dyn Fetch, src: &Source, sys: (&str, &str)) -> Result<(), String> {
        let exe = if sys.0 == "windows" { "glyd-code.exe" } else { "glyd-code" };
        let tag = v.as_tagged();
        let mut files = [code_asset(&tag, sys.0, sys.1)?];
        // (the folder under Cargo's spelling, by which the program that looks for it knows itself: the engine's code.rs)
        let to = programs.join(format!("glyd-code-{}", v.text));
        let w = programs.join(".glyd-code.update");
        if code_version(&to.join(exe)).as_ref() == Some(v) {
            // (what the last download could not take away, as Windows had it in use)
            if w.is_dir() && !in_use(&w) {
                remove_any(&w);
            }
            say(&format!("Glyd Code {} is here already: {}", v.text, to.display()));
            return Ok(());
        }
        if let Some(why) = set.offline.filter(|_| !src.is_folder()) {
            return Err(format!("{why} is set, so nothing is asked of the network and Glyd Code cannot be downloaded: run it again without"));
        }
        let held = hold(&w)?;
        let at = download(&mut files, &tag, set, fetch, src, &w, sys)?;
        let x = at.join("x");
        remove_any(&x);
        let top = unpack(&at, &files[0].name, &x)?;
        let program = top.join(exe);
        #[cfg(unix)]
        if program.is_file() {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
        }
        let wrong = match code_version(&program) {
            Some(said) if said == *v => None,
            Some(said) => Some(format!("the release's Glyd Code says it is {}, not {}: nothing was changed", said.text, v.text)),
            None => Some(format!("the Glyd Code of release {} does not start on this computer ({exe} --version): nothing was changed", v.text)),
        };
        if let Some(why) = wrong {
            // (the next run asks the release again, and does not take this file for the one it wants)
            remove_any(&at);
            return Err(why);
        }
        // (one that is there is not whole, and can have a file in use too)
        put_soon(&top, &to, PLACE, &|| remove_any(&to)).map_err(|e| {
            let why = if in_use_now(&e) { ": another program has a file of it in use, most often a virus scanner" } else { "" };
            format!(
                "Glyd Code {} was downloaded and checked, and could not be put in {} ({e}){why}. The next time it is put there with no download",
                v.text,
                to.display()
            )
        })?;
        drop(held);
        remove_soon(&w, SHORT);
        // (an older one that is open now is left on Windows, which removes no running program, and goes at the next update)
        for old in std::fs::read_dir(programs).into_iter().flatten().flatten() {
            if old.path() != to && old.file_name().to_string_lossy().strip_prefix("glyd-code-").is_some_and(|n| Version::parse(n).is_some()) {
                remove_any(&old.path());
            }
        }
        say(&format!("Glyd Code {} is in {}", v.text, to.display()));
        Ok(())
    }

    /// The version a Glyd Code program says it is (`Glyd Code 0.44.0`, the first line of its `--version`).
    fn code_version(exe: &Path) -> Option<Version> {
        let line = first_line(exe)?;
        Version::parse(line.strip_prefix("Glyd Code ")?.split_whitespace().next()?)
    }

    /// The staging folder `w` holding release `v` alone: another release's files, and the `staged` file, removed (one release is staged at a time).
    fn only(w: &Path, v: &Version) {
        let mine = format!("v{}", v.text);
        for e in std::fs::read_dir(w).into_iter().flatten().flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n == "staged" || (n.starts_with('v') && n != mine) {
                remove_any(&e.path());
            }
        }
    }

    /// Release `v`'s `files` in the staging folder `w` (its `vVERSION` folder, which is returned): each downloaded, going on from where a download of it was cut
    /// off (a file there already whose sha256 the release lists is taken as it is), and checked against the release's sums and its signature. A file that fails
    /// a check is removed, so that the next run downloads it again.
    pub(super) fn download(
        files: &mut [Asset],
        v: &Version,
        set: &Settings,
        fetch: &dyn Fetch,
        src: &Source,
        w: &Path,
        sys: (&str, &str),
    ) -> Result<PathBuf, String> {
        only(w, v);
        let at = w.join(format!("v{}", v.text));
        std::fs::create_dir_all(&at).map_err(|e| format!("could not make {}: {e}", at.display()))?;
        let mut sums: Vec<(&str, String)> = Vec::new();
        for a in files.iter_mut() {
            let list_at = at.join(a.sums);
            if !sums.iter().any(|(n, _)| *n == a.sums) {
                if !list_at.is_file() {
                    fetch.save(&src.url(v, a.sums), &list_at).map_err(|e| format!("could not download release {}'s {}: {e}", v.text, a.sums))?;
                }
                sums.push((a.sums, std::fs::read_to_string(&list_at).map_err(|e| format!("{}: {e}", list_at.display()))?));
            }
            let list = &sums.iter().find(|(n, _)| *n == a.sums).expect("read above").1;
            // (the engine without its GPU kernels, where the release has it: this GPU's are fetched below; docs/backends.md)
            if let Some(core) = core_of(a).filter(|c| sum_of(list, &c.name).is_some()) {
                *a = core;
            }
            let want = sum_of(list, &a.name).ok_or_else(|| {
                remove_any(&list_at);
                format!("release {}'s {} does not list {}: nothing was changed", v.text, a.sums, a.name)
            })?;
            let file = at.join(&a.name);
            if file.is_file() && sha256_file(&file)? == want {
                say(&format!("{} was downloaded before (its sha256 is the one {} lists)", a.name, a.sums));
            } else {
                remove_any(&file);
                match std::fs::metadata(part_of(&file)).map_or(0, |m| m.len()) {
                    0 => say(&format!("Downloading {}", a.name)),
                    have => say(&format!("Downloading {}, going on from {} where it was cut off", a.name, size(have))),
                }
                fetch.save(&src.url(v, &a.name), &file).map_err(|e| format!("could not download {}: {e}. Nothing was changed.", a.name))?;
                let got = sha256_file(&file)?;
                if got != want {
                    remove_any(&file);
                    remove_any(&list_at);
                    return Err(format!(
                        "{} is not the file the release lists (its sha256 is {got}, {} says {want}): nothing was changed. Run glyd update again; if it happens again, tell the Glyd project.",
                        a.name, a.sums
                    ));
                }
                say(&format!("{} checked against the release's {} (sha256)", a.name, a.sums));
            }
            signature(fetch, src, v, &file, a, set, &at, sys).inspect_err(|_| remove_any(&file))?;
        }
        Ok(at)
    }

    /// Release `v`'s files for this install in the staging folder `w` (`download`), and the install's new folder laid out from them in `vVERSION/new` and started
    /// once; then `new.list` names its files and the folder's `staged` file names the release.
    #[allow(clippy::too_many_arguments)]
    fn stage(files: &[Asset], v: &Version, set: &Settings, fetch: &dyn Fetch, src: &Source, w: &Path, exe: &str, sys: (&str, &str)) -> Result<(), String> {
        let mut files = files.to_vec();
        let at = download(&mut files, v, set, fetch, src, w, sys)?;
        // the new build, laid out in full and started once, before anything of the install is changed
        let new = at.join("new");
        remove_any(&new);
        std::fs::create_dir_all(&new).map_err(|e| e.to_string())?;
        let laid = lay_out(&at, &files, &new, exe);
        for i in 0..files.len() {
            remove_any(&at.join(format!("x{i}")));
        }
        laid?;
        let said = version_of(&new.join(exe)).ok_or_else(|| format!("the new glyd does not start on this computer ({exe} --version): nothing was changed"))?;
        if said != *v {
            return Err(format!("the release's glyd says it is {}, not {}: nothing was changed", said.text, v.text));
        }
        // (this GPU's kernels for the new glyd, now, so that putting it in place asks nothing of the network: it fetches and checks its own)
        if files.iter().any(|a| a.name.starts_with("glyd-core-")) {
            let ok = Command::new(new.join(exe)).args(["backend", "fetch"]).status().is_ok_and(|s| s.success());
            if !ok {
                return Err("this GPU's kernels for the new glyd could not be fetched (above): nothing was changed".to_string());
            }
        }
        mark(w, v)
    }

    /// The new folder of release `v` in the staging folder `w` named complete: its files listed in `vVERSION/new.list`, then the release in `staged` (each
    /// written whole, by a rename).
    fn mark(w: &Path, v: &Version) -> Result<(), String> {
        let at = w.join(format!("v{}", v.text));
        let mut names: Vec<String> =
            std::fs::read_dir(at.join("new")).map_err(|e| e.to_string())?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        let write = |p: &Path, text: String| {
            let tmp = p.with_file_name(format!("{}.tmp", p.file_name().unwrap_or_default().to_string_lossy()));
            std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, p)).map_err(|e| format!("{}: {e}", p.display()))
        };
        write(&at.join("new.list"), names.iter().map(|n| format!("{n}\n")).collect())?;
        write(&w.join("staged"), format!("{}\n", v.text))
    }

    /// The signature of `file` (the cosign bundle beside it in the release) checked as install.sh checks it: cosign's (on PATH, else the pinned release from GitHub,
    /// checked against its sha256), signed by the release workflow that built the file, at the release's tag.
    fn signature(
        fetch: &dyn Fetch,
        src: &Source,
        v: &Version,
        file: &Path,
        a: &Asset,
        set: &Settings,
        w: &Path,
        (os, arch): (&str, &str),
    ) -> Result<(), String> {
        if set.skip_verify {
            eprintln!("glyd update: GLYD_SKIP_VERIFY=1: the signature of {} is not checked (its sha256 was).", a.name);
            return Ok(());
        }
        let bundle = w.join(format!("{}.sigstore.json", a.name));
        fetch.save(&src.url(v, &format!("{}.sigstore.json", a.name)), &bundle).map_err(|e| {
            format!(
                "the signature of release {}'s {} could not be had ({e}), so it is not installed. Where the release has none and you trust where it comes from, GLYD_SKIP_VERIFY=1 \
                 installs it anyway.",
                v.text, a.name
            )
        })?;
        let cosign = match find_cosign(fetch, w, os, arch)? {
            Some(c) => c,
            None => {
                eprintln!(
                    "glyd update: there is no cosign on PATH and none to download for {os} on {arch}: the signature of {} is not checked (its sha256 was). \
                     docs/verify-releases.md says how to check it.",
                    a.name
                );
                return Ok(());
            }
        };
        let identity = set.identity.clone().unwrap_or_else(|| format!("{REPO}/.github/workflows/{}@refs/tags/v{}", a.workflow, v.text));
        let out = Command::new(&cosign)
            .arg("verify-blob")
            .arg("--bundle")
            .arg(&bundle)
            .args(["--certificate-identity", &identity, "--certificate-oidc-issuer", ISSUER])
            .arg(file)
            .output()
            .map_err(|e| format!("could not run cosign ({}): {e}", cosign.display()))?;
        if !out.status.success() {
            eprint!("{}", String::from_utf8_lossy(&out.stderr));
            return Err(format!("{} is not signed by Glyd's release workflows (cosign refused it, above): nothing was changed.", a.name));
        }
        say(&format!("Signature of {} checked (Sigstore, signed by Glyd's release workflow)", a.name));
        Ok(())
    }

    /// cosign: the one on PATH, else the pinned release from GitHub for this platform, checked against its sha256; None where neither is (Windows).
    fn find_cosign(fetch: &dyn Fetch, w: &Path, os: &str, arch: &str) -> Result<Option<PathBuf>, String> {
        let name = if cfg!(windows) { "cosign.exe" } else { "cosign" };
        if let Some(p) = std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(name)).find(|c| c.is_file())) {
            return Ok(Some(p));
        }
        let Some(&(_, _, plat, want)) = COSIGN.iter().find(|c| c.0 == os && c.1 == arch) else { return Ok(None) };
        let to = w.join("cosign");
        let url = format!("https://github.com/sigstore/cosign/releases/download/{COSIGN_VERSION}/cosign-{plat}");
        fetch.save(&url, &to).map_err(|e| {
            format!(
                "cosign is needed to check the signature, and could not be downloaded ({e}). Install it, or GLYD_SKIP_VERIFY=1 to update without the check."
            )
        })?;
        if sha256_file(&to)? != want {
            return Err(format!(
                "the cosign downloaded from {url} is not the one this program names (sha256): the signature cannot be checked, and nothing was changed."
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&to, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
        }
        Ok(Some(to))
    }

    /// The archive `a` unpacked with the system's tar (bsdtar on Windows and macOS, which reads a zip too), into `into`; the folder inside it named as the archive.
    fn unpack(w: &Path, a: &str, into: &Path) -> Result<PathBuf, String> {
        std::fs::create_dir_all(into).map_err(|e| e.to_string())?;
        let ok = Command::new("tar").arg("-xf").arg(w.join(a)).arg("-C").arg(into).status().map_err(|e| format!("could not run tar: {e}"))?.success();
        let top = into.join(a.trim_end_matches(".tar.gz").trim_end_matches(".zip"));
        if !ok || !top.is_dir() {
            return Err(format!(
                "{a} is not laid out as glyd update expects ({}/...): nothing was changed",
                top.file_name().unwrap_or_default().to_string_lossy()
            ));
        }
        Ok(top)
    }

    fn copy(from: &Path, to: &Path) -> Result<(), String> {
        std::fs::copy(from, to).map(|_| ()).map_err(|e| format!("{} to {}: {e}", from.display(), to.display()))
    }

    /// The install's new folder in `stage`, as install.sh lays it out (install.ps1 on Windows): the compression program's glyd, glyd-store and LICENSE; where the
    /// engine's bundle is installed, its glyd (the engine linked) over it, its LICENSE as LICENSE-engine, glyd-engine (a link to glyd; a copy on Windows) and the
    /// GPU libraries an earlier bundle had. NOTICE, the credits of others' work, goes where the licence it stands beside goes (NOTICE, NOTICE-engine), from a
    /// release that has it.
    fn lay_out(w: &Path, files: &[Asset], stage: &Path, exe: &str) -> Result<(), String> {
        for (i, a) in files.iter().enumerate() {
            let top = unpack(w, &a.name, &w.join(format!("x{i}")))?;
            let need = |f: &str| {
                let p = top.join(f);
                if p.is_file() {
                    Ok(p)
                } else {
                    Err(format!("{} has no {f}: nothing was changed", a.name))
                }
            };
            // (an earlier release has none, and is installed as it is)
            let credits = |to: &str| if top.join("NOTICE").is_file() { copy(&top.join("NOTICE"), &stage.join(to)) } else { Ok(()) };
            if a.sums == "SHA256SUMS" {
                for f in ["glyd", "glyd-store", "LICENSE"] {
                    copy(&need(f)?, &stage.join(f))?;
                }
                credits("NOTICE")?;
            }
            // (the icon's program, glyd tray: in the Mac's tarball and the engine's, from 0.42.0)
            let tray = if exe == "glyd.exe" { "glyd-tray.exe" } else { "glyd-tray" };
            if top.join(tray).is_file() {
                copy(&top.join(tray), &stage.join(tray))?;
            }
            if a.sums == "SHA256SUMS" {
                continue;
            }
            copy(&need(exe)?, &stage.join(exe))?;
            copy(&need("LICENSE")?, &stage.join("LICENSE-engine"))?;
            credits("NOTICE-engine")?;
            for lib in ["libglyd_gpu_cuda13.so", "libglyd_gpu_cuda12.so", "libglyd_gpu_cuda13.dll", "libglyd_gpu_cuda12.dll"] {
                if top.join(lib).is_file() {
                    copy(&top.join(lib), &stage.join(lib))?;
                }
            }
            if exe == "glyd.exe" {
                copy(&stage.join(exe), &stage.join("glyd-engine.exe"))?;
            } else {
                #[cfg(unix)]
                std::os::unix::fs::symlink("glyd", stage.join("glyd-engine")).map_err(|e| e.to_string())?;
            }
        }
        #[cfg(unix)]
        for f in ["glyd", "glyd-store", "glyd-tray"] {
            use std::os::unix::fs::PermissionsExt;
            if stage.join(f).is_file() {
                std::fs::set_permissions(stage.join(f), std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// The version a glyd program says it is (`glyd --version`'s first line).
    pub fn version_of(exe: &Path) -> Option<Version> {
        let line = first_line(exe)?;
        Version::parse(line.strip_prefix("glyd ")?.split_whitespace().next()?)
    }

    /// The first line `exe --version` says. A program file just written can be busy for a moment (ETXTBSY: another thread of this process started a program
    /// while the file was open for writing, and the child holds it until its own exec): it is tried again, for up to a second, before the program is taken
    /// not to start.
    fn first_line(exe: &Path) -> Option<String> {
        let mut tries = 0;
        let out = loop {
            match Command::new(exe).arg("--version").output() {
                Err(e) if cfg!(unix) && e.raw_os_error() == Some(26) && tries < 20 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                r => break r.ok().filter(|o| o.status.success())?,
            }
        };
        Some(String::from_utf8_lossy(&out.stdout).lines().next()?.to_string())
    }

    /// install.ps1's swap in `dir` (Windows does not let a running program's file be replaced, nor its folder moved, but lets it be renamed): the files of `stage` are written beside
    /// those they replace first (`NAME.new`), which takes seconds, and then each is renamed into its place with the old one renamed `NAME.old`, which takes none: an update that is cut
    /// off while it copies has changed nothing. Each has its name `NAME.new` by a rename too, which waits for the virus scanner that looks at what was just written: once all have it
    /// nobody is at them any more, and the changes come one right after the other. glyd.exe is the last: until all else is there the old one answers, and updates again. Where a file
    /// cannot be moved those done are undone, and one that cannot be put back is named. The GPU libraries and NOTICE-engine, where the new build has none, are removed, and the `.old`
    /// files are removed where they can be (a running glyd.exe's, at the next update).
    pub fn swap_files(dir: &Path, stage: &Path, cut: Cut) -> Result<(), String> {
        let mut names: Vec<String> =
            std::fs::read_dir(stage).map_err(|e| e.to_string())?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort_by_key(|n| (n == "glyd.exe", n.clone()));
        let beside = |n: &str, what: &str| dir.join(format!("{n}.{what}"));
        let none_new = || {
            for n in &names {
                ["new", "writing"].iter().for_each(|what| remove_soon(&beside(n, what), Duration::from_secs(1)));
            }
        };
        let written = names.iter().try_for_each(|n| {
            let (new, now) = (beside(n, "new"), beside(n, "writing"));
            let put = std::fs::copy(stage.join(n), &now).and_then(|_| std::fs::OpenOptions::new().write(true).open(&now)?.sync_all());
            put.map_err(|e| format!("could not write {}: {e}: the install is as it was", new.display()))
        });
        let named = written.and_then(|()| {
            names.iter().try_for_each(|n| {
                let new = beside(n, "new");
                rename_soon(&beside(n, "writing"), &new, PLACE).map_err(|e| format!("could not write {}: {e}: the install is as it was", new.display()))
            })
        });
        if named.is_err() {
            none_new();
            return named;
        }
        let mut done: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
        // (what the install is now: as it was, or without those that Windows would not let be put back)
        let undo = |done: &[(PathBuf, Option<PathBuf>)]| -> String {
            let mut gone = Vec::new();
            for (dest, old) in done.iter().rev() {
                remove_soon(dest, SHORT);
                let Some(o) = old else { continue };
                let back = if matches!(cut, Cut::Lost(_)) { Err(std::io::Error::other("a failure the test made")) } else { rename_soon(o, dest, SHORT) };
                if back.is_err() {
                    gone.push(dest.file_name().unwrap_or_default().to_string_lossy().into_owned());
                }
            }
            none_new();
            if gone.is_empty() {
                return "the install is as it was".into();
            }
            gone.reverse();
            format!(
                "the install was put back but for {}, which Windows did not let go: each is in {} still, as NAME.old. Run the installer again, which puts all of it in place: {INSTALL_PS1}",
                gone.join(" and "),
                dir.display()
            )
        };
        for (i, n) in names.iter().enumerate() {
            if cut == Cut::Stop(i) {
                return Err(format!("cut off before {n}"));
            }
            let (dest, old) = (dir.join(n), beside(n, "old"));
            let _ = std::fs::remove_file(&old);
            let moved = if dest.exists() {
                if let Err(e) = rename_soon(&dest, &old, SHORT) {
                    let is = undo(&done);
                    return Err(format!("could not move {} aside: {e}: {is}", dest.display()));
                }
                Some(old)
            } else {
                None
            };
            let fails = cut == Cut::Fail(i) || cut == Cut::Lost(i);
            let put = if fails { Err(std::io::Error::other("a failure the test made")) } else { rename_soon(&beside(n, "new"), &dest, SHORT) };
            done.push((dest.clone(), moved));
            if let Err(e) = put {
                let is = undo(&done);
                return Err(format!("could not put {} in place: {e}: {is}", dest.display()));
            }
        }
        for f in ["NOTICE-engine", "libglyd_gpu_cuda13.dll", "libglyd_gpu_cuda12.dll"] {
            if !names.iter().any(|n| n == f) {
                let _ = std::fs::remove_file(dir.join(f));
            }
        }
        for (_, old) in &done {
            if let Some(o) = old {
                let _ = std::fs::remove_file(o);
            }
        }
        Ok(())
    }

    /// A command's success and its standard output, where it ran.
    fn run(c: &[String]) -> Option<(bool, String)> {
        let (prog, args) = c.split_first()?;
        Command::new(prog).args(args).output().ok().map(|o| (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned()))
    }

    /// The background service runs the old build until it starts again: where one is set up for this account (`glyd service install`'s launchd agent on macOS,
    /// its scheduled task on Windows, its systemd user unit or install.sh's on Linux) and running, it is restarted on the new build when it answers no request,
    /// asked with the new build's `glyd ps --json` on the port its unit names; still busy after ten minutes, it is left on the old build and the command is said.
    fn restart_service(dir: &Path, exe: &str, os: &str) {
        let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from).unwrap_or_default();
        let config = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| home.join(".config"));
        let uid = if cfg!(unix) { run(&words(&["id", "-u"])).map(|(_, o)| o.trim().to_string()).unwrap_or_default() } else { String::new() };
        let task = || run(&words(&["schtasks", "/Query", "/TN", TASK])).is_some_and(|(ok, _)| ok);
        let Some(s) = service_of(os, &home, &config, &uid, &task) else { return };
        let port = match &s.unit {
            Some(p) => std::fs::read_to_string(p).ok().and_then(|t| port_in(&t)),
            None => run(&words(&["schtasks", "/Query", "/TN", TASK, "/XML", "ONE"])).and_then(|(_, xml)| port_in(&xml)),
        };
        let glyd = dir.join(exe);
        let busy = || {
            let mut c = Command::new(&glyd);
            c.args(["ps", "--json"]);
            if let Some(p) = port {
                c.args(["--port", &p.to_string()]);
            }
            c.output().ok().filter(|o| o.status.success()).map(|o| in_flight(&String::from_utf8_lossy(&o.stdout)))
        };
        let how = s.restart.iter().map(|c| c.join(" ")).collect::<Vec<_>>().join(" && ");
        let wait = std::time::Duration::from_secs(600);
        match restart_when_idle(&s, &run, &busy, wait, std::time::Duration::from_secs(2), &mut |l| say(&l)) {
            Restarted::NotRunning => say(&format!("The background service ({}) is not running: it starts on the new build when it next starts", s.what)),
            Restarted::Yes => say(&format!("The background service runs the new build ({how})")),
            Restarted::Busy(n) => {
                eprintln!("glyd update: the background service is still answering {n} requests: it runs the old build until it is restarted ({how})")
            }
            Restarted::Refused => eprintln!("glyd update: the background service ({}) could not be restarted: it runs the old build until {how}", s.what),
        }
    }

    /// `glyd update`'s words after the command: Ok(the version named, what to do, --offline).
    pub fn parse_args(args: &[String]) -> Result<(Option<Version>, Mode, bool), String> {
        let (mut to, mut mode, mut offline) = (None, Mode::Install, false);
        for a in args {
            match a.as_str() {
                f @ ("--check" | "--download" | "--glyd-code") => {
                    let m = match f {
                        "--check" => Mode::Check,
                        "--download" => Mode::Download,
                        _ => Mode::GlydCode,
                    };
                    if mode != Mode::Install && mode != m {
                        return Err("--check, --download or --glyd-code: one of them".to_string());
                    }
                    mode = m;
                }
                "--offline" => offline = true,
                // (a flag that is not this command's is refused in the words every command refuses one in, naming the commands that take it: `--users` is serve's)
                f if f.starts_with('-') => {
                    let name = f.trim_start_matches('-').split('=').next().unwrap_or_default();
                    return Err(match glyd::cmdtable::refuse_flag("glyd", "update", &[name]) {
                        Some(why) => why.strip_prefix("glyd update: ").map_or_else(|| why.clone(), str::to_string),
                        None => format!("{f} is not a flag of this command (glyd help update lists them)"),
                    });
                }
                v if to.is_none() => to = Some(Version::parse(v).ok_or_else(|| format!("{v} is not a release's version (as 0.36.2)"))?),
                v => return Err(format!("one version at most: {v} is a second")),
            }
        }
        if mode == Mode::GlydCode && to.is_some() {
            return Err("--glyd-code takes no version: Glyd Code is the one of this glyd's own release".to_string());
        }
        Ok((to, mode, offline))
    }

    /// `glyd update --check --json`: what `--check` says, for a program to read. What is not known is null: a newest release that could not be asked (`why`), a size.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn looked(
        m: &Method,
        installed: &Version,
        to: Option<&Version>,
        set: &Settings,
        fetch: &dyn Fetch,
        src: &Source,
        (os, arch): (&str, &str),
    ) -> String {
        let text = |s: Option<&str>| s.map_or("null".to_string(), glyd::cmdtable::json_str);
        let (dir, exe, engine) = match m {
            Method::Script { dir, engine } => (Some(dir), "glyd", *engine),
            Method::Windows { dir } => (Some(dir), "glyd.exe", true),
            _ => (None, "glyd", true),
        };
        let newest = match (to, set.offline) {
            (Some(v), _) => Ok(v.clone()),
            (None, Some(why)) => Err(format!("{why} is set, so nothing is asked of the network")),
            (None, None) if src.mirror.is_some() => Err("GLYD_RELEASE_URL names one release's files, not the latest".to_string()),
            (None, None) => fetch.latest(&src.repo).and_then(|t| Version::parse(&t).ok_or_else(|| format!("the latest release's tag, {t}, is not a version"))),
        };
        let staged = dir.and_then(|d| staged(d, exe)).filter(|v| v != installed);
        let later = newest.as_ref().ok().filter(|v| *v > installed);
        // (what `--download` would get: the engine without its GPU kernels where the release has it so)
        let bytes = later.filter(|v| dir.is_some() && staged.as_ref() != Some(v) && set.offline.is_none()).and_then(|v| {
            let size = |a: &Asset| core_of(a).and_then(|c| fetch.size(&src.url(v, &c.name))).or_else(|| fetch.size(&src.url(v, &a.name)));
            assets(v, os, arch, engine).ok()?.iter().map(size).sum::<Option<u64>>()
        });
        let (by, command) = instead(m, None).unzip();
        format!(
            "{{\"installed\":{},\"newest\":{},\"later\":{},\"staged\":{},\"bytes\":{},\"moves\":{},\"by\":{},\"command\":{},\"why\":{}}}",
            text(Some(&installed.text)),
            text(newest.as_ref().ok().map(|v| v.text.as_str())),
            later.is_some(),
            text(staged.as_ref().map(|v| v.text.as_str())),
            bytes.map_or("null".to_string(), |b| b.to_string()),
            dir.is_some(),
            text(by),
            text(command.as_deref()),
            text(newest.as_ref().err().map(String::as_str)),
        )
    }

    /// Why this is refused in a shell of Glyd Code's agent, where `key` is what the environment has for it: which release this is, is the person's to change. None: it
    /// only looks (`--check`), or this is no such shell.
    pub(crate) fn agents(mode: Mode, key: Option<std::ffi::OsString>) -> Option<String> {
        (mode != Mode::Check).then(|| glyd::cmdtable::for_the_person("glyd update", key)).flatten()
    }

    /// `glyd update ...` of this process: the exit status.
    pub fn main(args: &[String]) -> i32 {
        let (json, args): (Vec<String>, Vec<String>) = args.iter().cloned().partition(|a| a == "--json");
        let (to, mode, offline) = match parse_args(&args) {
            Ok((_, mode, _)) if !json.is_empty() && mode != Mode::Check => {
                eprintln!("glyd update: --json says what --check found: give both");
                return 1;
            }
            Ok(x) => x,
            Err(e) => {
                eprintln!("glyd update: {e}");
                return 1;
            }
        };
        if let Some(why) = agents(mode, std::env::var_os(glyd::cmdtable::AGENTS_SHELL)) {
            eprintln!("{why}");
            return 1;
        }
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let set = Settings {
            skip_verify: var("GLYD_SKIP_VERIFY").as_deref() == Some("1"),
            identity: var("GLYD_VERIFY_IDENTITY"),
            mirror: var("GLYD_RELEASE_URL"),
            offline: net::offline_by(offline, &|k: &str| std::env::var(k).ok()),
            service: true,
        };
        let src = Source { repo: REPO.to_string(), mirror: set.mirror.clone() };
        let sys = (std::env::consts::OS, std::env::consts::ARCH);
        if mode == Mode::GlydCode {
            if !code_released() {
                eprintln!("glyd update --glyd-code: Glyd Code is in none of Glyd's releases yet; glyd code opens the OpenCode that is installed");
                return 1;
            }
            let own = Version::parse(env!("CARGO_PKG_VERSION")).expect("this program's version");
            return match glyd_code(&own, &programs_dir(&|k| std::env::var_os(k)), &set, &Web::new(false), &src, sys) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("glyd update --glyd-code: {e}");
                    1
                }
            };
        }
        // GLYD_UPDATE_DIR: the folder of an install to update in place of this program's own (an install's program before glyd update came, from a newer one)
        let (exe, installed) = match var("GLYD_UPDATE_DIR") {
            Some(d) => {
                let exe = Path::new(&d).join(if cfg!(windows) { "glyd.exe" } else { "glyd" });
                let exe = exe.canonicalize().map(|p| as_typed(&p)).unwrap_or(exe);
                match version_of(&exe) {
                    Some(v) => (exe, v),
                    None => {
                        eprintln!("glyd update: GLYD_UPDATE_DIR={d} holds no glyd that runs ({} --version)", exe.display());
                        return 1;
                    }
                }
            }
            None => {
                let exe = std::env::current_exe().ok().map(|p| p.canonicalize().map_or(p, |p| as_typed(&p))).unwrap_or_default();
                (exe, Version::parse(env!("CARGO_PKG_VERSION")).expect("this program's version"))
            }
        };
        let m = detect(&exe);
        if !json.is_empty() {
            println!("{}", looked(&m, &installed, to.as_ref(), &set, &Web::new(false), &src, sys));
            return 0;
        }
        if let Some(code) = not_ours(&m, &installed, to.as_ref(), mode == Mode::Check) {
            return code;
        }
        match update(&m, &installed, to.as_ref(), mode, &set, &Web::new(false), &src, sys) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("glyd update: {e}");
                1
            }
        }
    }
}

/// A canonical path as it is typed: Windows gives `\\?\C:\...`, which is what its own calls take and not what a person reads or gives another program.
fn as_typed(p: &Path) -> PathBuf {
    let text = p.to_string_lossy();
    match text.strip_prefix(r"\\?\") {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => rest.into(),
        _ => p.to_path_buf(),
    }
}

/// Where the install is not install.sh's or install.ps1's: what is said (a package manager's one command, or that this glyd is not an install's), and the exit
/// status (0 for --check, 1 for an update not made). None: an install glyd update moves.
pub fn not_ours(m: &Method, installed: &Version, to: Option<&Version>, check: bool) -> Option<i32> {
    if matches!(m, Method::Script { .. } | Method::Windows { .. }) {
        return None;
    }
    if let Some((who, cmd)) = instead(m, to.map(|v| v.text.as_str())) {
        println!("glyd {} was installed by {who}: glyd update does not replace it. To update it:\n    {cmd}", installed.text);
    } else {
        let at = if let Method::Other(p) = m { p.display().to_string() } else { String::new() };
        eprintln!(
            "glyd update: this glyd ({at}) is not one install.sh or install.ps1 installed, so glyd update does not replace it. Install a release with: {INSTALL_SH} \
             (Windows: irm https://getglyd.com/install.ps1 | iex)"
        );
        return Some(1);
    }
    Some(if check { 0 } else { 1 })
}

/// `glyd update` of a program built without the `update` feature: what a package manager's glyd is moved with, else that this build has no glyd update.
#[cfg(not(feature = "update"))]
pub fn main(_args: &[String]) -> i32 {
    let exe = std::env::current_exe().ok().map(|p| p.canonicalize().map_or(p, |p| as_typed(&p))).unwrap_or_default();
    let installed = Version::parse(env!("CARGO_PKG_VERSION")).expect("this program's version");
    let m = detect(&exe);
    if instead(&m, None).is_some() {
        return not_ours(&m, &installed, None, false).unwrap_or(1);
    }
    eprintln!("glyd update: this glyd was built without glyd update (the `update` feature). Install a release with: {INSTALL_SH}");
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap_or_else(|| panic!("{s}"))
    }

    /// The install's folder is said as a person types it, whatever form the system's canonical path has.
    #[test]
    fn a_canonical_windows_path_is_said_as_it_is_typed() {
        for (canonical, typed) in [
            (r"\\?\C:\Users\a b\AppData\Local\Glyd\glyd.exe", r"C:\Users\a b\AppData\Local\Glyd\glyd.exe"),
            (r"\\?\UNC\there\x\glyd.exe", r"\\?\UNC\there\x\glyd.exe"),
            ("/home/a/.local/share/glyd/cli/glyd", "/home/a/.local/share/glyd/cli/glyd"),
        ] {
            assert_eq!(as_typed(Path::new(canonical)), Path::new(typed));
        }
    }

    /// What another program looks into for a moment gets its new name all the same; what it looks into for longer, and what is not there, is said.
    #[test]
    fn a_new_name_waits_for_who_looks_into_it() {
        use std::time::{Duration, Instant};
        let dir = std::env::temp_dir().join(format!("glyd-rename-soon-{}", std::process::id()));
        remove_any(&dir);
        let (made, kept) = (dir.join("made"), dir.join("kept"));
        std::fs::create_dir_all(&made).unwrap();
        std::fs::write(made.join("program"), "x").unwrap();
        #[cfg(windows)]
        let looks = {
            use std::os::windows::fs::OpenOptionsExt;
            // (as a virus scanner has it: others may read the file meanwhile)
            let open = std::fs::OpenOptions::new().read(true).share_mode(1).open(made.join("program")).unwrap();
            assert!(std::fs::rename(&made, &kept).is_err(), "Windows renames a folder with an open file in it now: rename_soon has nothing to do");
            let e = rename_soon(&made, &kept, Duration::from_millis(300)).unwrap_err();
            assert!(matches!(e.raw_os_error(), Some(5 | 32)) && made.is_dir() && !kept.exists(), "{e}");
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(700));
                drop(open)
            })
        };
        rename_soon(&made, &kept, Duration::from_secs(30)).unwrap();
        assert!(!made.exists() && kept.join("program").is_file());
        #[cfg(windows)]
        looks.join().unwrap();
        let began = Instant::now();
        assert!(rename_soon(&made, &dir.join("other"), Duration::from_secs(30)).is_err());
        assert!(began.elapsed() < Duration::from_secs(10), "what is not there is not waited for");
        remove_any(&dir);
    }

    /// It is done again while another has the file in use, for as long as that may take, and no longer; any other failure is said at once.
    #[test]
    fn what_is_in_use_is_tried_again_and_nothing_else() {
        let busy = |e: &std::io::Error| e.kind() == std::io::ErrorKind::ResourceBusy;
        let tries = |fails: usize, most: Duration, kind: std::io::ErrorKind| {
            let mut n = 0;
            let done = done_soon(most, &busy, &mut || {}, || {
                n += 1;
                if n > fails {
                    Ok(())
                } else {
                    Err(kind.into())
                }
            });
            (n, done.is_ok())
        };
        let (long, busy_now) = (Duration::from_secs(60), std::io::ErrorKind::ResourceBusy);
        assert_eq!(tries(0, long, busy_now), (1, true));
        assert_eq!(tries(3, long, busy_now), (4, true));
        assert_eq!(tries(3, long, std::io::ErrorKind::NotFound), (1, false));
        assert_eq!(tries(3, Duration::ZERO, busy_now), (1, false));
    }

    #[test]
    fn versions_compare_as_releases_do() {
        assert!(v("0.36.2") > v("0.36.1") && v("0.36.10") > v("0.36.9") && v("1.0.0") > v("0.99.99"));
        assert!(v("0.26.0rc3") < v("0.26.0") && v("0.26.0rc3") > v("0.26.0rc2") && v("0.26.0rc3") > v("0.25.9"));
        assert_eq!(v("v0.36.0-rc.1"), v("0.36.0rc1"));
        assert_eq!(v("v0.36.2").text, "0.36.2");
        for bad in ["", "0.36", "0.36.x", "0.36.2.1", "latest", "0.36.2-", "0.36.2rc", "..1"] {
            assert!(Version::parse(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn the_files_for_each_system_are_the_installers() {
        let names = |os, arch, engine| assets(&v("0.36.2"), os, arch, engine).map(|a| a.into_iter().map(|a| (a.name, a.sums, a.workflow)).collect::<Vec<_>>());
        assert_eq!(names("macos", "aarch64", false).unwrap(), [("glyd-v0.36.2-macos-arm64.tar.gz".to_string(), "SHA256SUMS", "release.yml")]);
        assert_eq!(names("linux", "x86_64", false).unwrap(), [("glyd-v0.36.2-linux-x86_64.tar.gz".to_string(), "SHA256SUMS", "release.yml")]);
        assert_eq!(
            names("linux", "aarch64", true).unwrap(),
            [
                ("glyd-v0.36.2-linux-aarch64.tar.gz".to_string(), "SHA256SUMS", "release.yml"),
                ("glyd-engine-v0.36.2-linux-aarch64.tar.gz".to_string(), "SHA256SUMS-engine", "release-gpu.yml")
            ]
        );
        assert_eq!(names("windows", "x86_64", true).unwrap(), [("glyd-engine-v0.36.2-windows-x86_64.zip".to_string(), "SHA256SUMS-engine", "release-gpu.yml")]);
        assert!(names("macos", "x86_64", false).unwrap_err().contains("no prebuilt glyd for macos on x86_64"));
        assert!(names("windows", "aarch64", true).is_err());
    }

    #[test]
    fn the_sums_list_gives_a_files_hash_and_nothing_else() {
        let h = "6e3c5be4a6e8a2e86116bda764e2fa55f390eff7181f60581dd2f3aed8341a43";
        let list = format!(
            "{}  glyd-v0.36.2-linux-x86_64.tar.gz.bak\n{h}  glyd-v0.36.2-linux-x86_64.tar.gz\nABC  short\n{}  *glyd.zip\n",
            "0".repeat(64),
            "F".repeat(64)
        );
        assert_eq!(sum_of(&list, "glyd-v0.36.2-linux-x86_64.tar.gz").as_deref(), Some(h));
        assert_eq!(sum_of(&list, "glyd.zip"), Some("f".repeat(64)));
        assert_eq!(sum_of(&list, "short"), None);
        assert_eq!(sum_of(&list, "glyd-v0.36.2-macos-arm64.tar.gz"), None);
    }

    /// A folder of the test's own, removed at its end.
    struct Tmp(PathBuf);
    impl Tmp {
        fn new(tag: &str) -> Tmp {
            let p = std::env::temp_dir().join(format!("glyd-update-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Tmp(p)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn touch(p: &Path) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, "x").unwrap();
    }

    #[test]
    fn a_package_managers_glyd_is_told_its_command_and_an_installers_is_found() {
        let t = Tmp::new("detect");
        let r = &t.0;
        assert_eq!(detect(Path::new("/opt/homebrew/Cellar/glyd/0.36.2/bin/glyd")), Method::Homebrew);
        assert_eq!(detect(Path::new("/home/me/.local/share/uv/tools/glyd/bin/glyd")), Method::Python(Py::UvTool));
        // a wheel's: the environment's dist-info, and who installed it
        touch(&r.join("venv/lib/python3.12/site-packages/glyd-0.36.2.dist-info/RECORD"));
        assert_eq!(detect(&r.join("venv/bin/glyd")), Method::Python(Py::Pip));
        std::fs::write(r.join("venv/lib/python3.12/site-packages/glyd-0.36.2.dist-info/INSTALLER"), "uv\n").unwrap();
        assert_eq!(detect(&r.join("venv/bin/glyd")), Method::Python(Py::Uv));
        touch(&r.join("win/Lib/site-packages/glyd-0.36.2.dist-info/INSTALLER"));
        assert_eq!(detect(&r.join("win/Scripts/glyd.exe")), Method::Python(Py::Pip));
        // install.sh's: <data>/glyd/cli, with the engine's bundle or not
        let cli = r.join("home/.local/share/glyd/cli");
        touch(&cli.join("glyd"));
        assert_eq!(detect(&cli.join("glyd")), Method::Script { dir: cli.clone(), engine: false });
        touch(&cli.join("LICENSE-engine"));
        assert_eq!(detect(&cli.join("glyd")), Method::Script { dir: cli.clone(), engine: true });
        // install.ps1's
        let win = r.join("AppData/Local/Glyd");
        touch(&win.join("LICENSE-engine"));
        assert_eq!(detect(&win.join("glyd.exe")), Method::Windows { dir: win.clone() });
        assert_eq!(detect(Path::new("/home/me/.cargo/bin/glyd")), Method::Cargo);
        assert_eq!(detect(&r.join("target/release/glyd")), Method::Other(r.join("target/release/glyd")));
        // what each is told
        assert_eq!(instead(&Method::Homebrew, None).unwrap().1, "brew upgrade glyd");
        assert!(instead(&Method::Homebrew, Some("0.36.1")).unwrap().1.contains("GLYD_VERSION=0.36.1"));
        assert_eq!(instead(&Method::Python(Py::UvTool), Some("0.36.1")).unwrap().1, "uv tool install --force glyd==0.36.1");
        assert!(instead(&Method::Python(Py::Pip), None).unwrap().1.ends_with("pip install --upgrade glyd"));
        assert!(instead(&Method::Cargo, Some("0.36.1")).unwrap().1.contains("--tag v0.36.1"));
        assert!(instead(&Method::Script { dir: cli, engine: false }, None).is_none());
        assert_eq!(not_ours(&Method::Homebrew, &v("0.36.2"), None, true), Some(0));
        assert_eq!(not_ours(&Method::Homebrew, &v("0.36.2"), None, false), Some(1));
        assert_eq!(not_ours(&Method::Other(r.clone()), &v("0.36.2"), None, true), Some(1));
        assert_eq!(not_ours(&Method::Windows { dir: win }, &v("0.36.2"), None, false), None);
    }

    /// The cosign this program downloads, and the first signed release, are install.sh's.
    #[test]
    fn the_pinned_cosign_is_the_installers() {
        let sh = include_str!("../../../scripts/install.sh");
        assert!(sh.contains(&format!("COSIGN_VERSION={COSIGN_VERSION} ")), "COSIGN_VERSION");
        assert!(sh.contains(&format!("SIGNED_FROM={SIGNED_FROM} ")), "SIGNED_FROM");
        assert!(sh.contains(&format!("REPO={REPO}\n")), "REPO");
        for (os, arch, _, sum) in COSIGN {
            let var = format!("COSIGN_SHA256_{}_{arch}={sum}\n", if *os == "macos" { "darwin" } else { os });
            let var = if *os == "macos" { var.replace("aarch64", "arm64") } else { var };
            assert!(sh.contains(&var), "{var}");
        }
    }

    /// The build an update replaces is kept whole on Windows, the icon's program and the credits with it: `glyd update OLD` puts back every file of it.
    #[test]
    fn the_build_kept_on_windows_has_the_icons_program() {
        let root = std::env::temp_dir().join(format!("glyd-update-keep-{}", std::process::id()));
        let dir = root.join("Glyd");
        std::fs::create_dir_all(&dir).unwrap();
        let files = ["LICENSE-engine", "NOTICE-engine", "glyd-engine.exe", "glyd-tray.exe", "glyd.exe"];
        files.iter().for_each(|f| std::fs::write(dir.join(f), f).unwrap());
        keep_windows(&dir).unwrap();
        let mut kept: Vec<String> = std::fs::read_dir(previous_of(&dir)).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        kept.sort();
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(kept, files);
    }

    /// The icon is known by the lock it holds: not where it was never shown, nor where its lock file is left and nothing holds it.
    #[test]
    fn the_icon_that_is_shown_is_known_by_its_lock() {
        if !alone("the_icon_that_is_shown_is_known_by_its_lock") {
            return;
        }
        let state = std::env::temp_dir().join(format!("glyd-update-icon-{}", std::process::id()));
        assert!(!icon_shown(&state));
        std::fs::create_dir_all(state.join("glyd")).unwrap();
        let held = std::fs::File::options().create(true).truncate(false).write(true).open(state.join("glyd/tray.lock")).unwrap();
        assert!(!icon_shown(&state));
        held.try_lock().unwrap();
        assert!(icon_shown(&state));
        drop(held);
        assert!(!icon_shown(&state));
        std::fs::remove_dir_all(&state).unwrap();
    }

    /// The service of each system where `glyd service install` (or install.sh) set it up, and the commands that ask whether it runs and restart it: those
    /// of Windows and macOS are held here as data (this test runs them on no system); their names are glyd-engine/src/service.rs's.
    #[test]
    fn the_service_of_each_system_and_how_it_is_restarted() {
        let t = Tmp::new("service");
        let (home, config) = (t.0.join("home"), t.0.join("home/.config"));
        let no_task = || false;
        for os in ["linux", "macos", "windows", "freebsd"] {
            assert_eq!(service_of(os, &home, &config, "501", &no_task), None, "{os}: no unit, no service");
        }
        touch(&config.join("systemd/user/glyd.service"));
        let s = service_of("linux", &home, &config, "1000", &no_task).unwrap();
        assert_eq!(s.running, ["systemctl", "--user", "is-active", "--quiet", "glyd.service"]);
        assert_eq!(s.restart, [["systemctl", "--user", "try-restart", "glyd.service"]]);
        assert_eq!(s.unit.as_deref(), Some(config.join("systemd/user/glyd.service").as_path()));
        touch(&home.join("Library/LaunchAgents/com.getglyd.glyd.plist"));
        let s = service_of("macos", &home, &config, "501", &no_task).unwrap();
        assert_eq!(s.running, ["launchctl", "print", "gui/501/com.getglyd.glyd"]);
        assert_eq!((s.running_says, s.restart), (None, vec![words(&["launchctl", "kickstart", "-k", "gui/501/com.getglyd.glyd"])]));
        let parked = home.join(".local/state/glyd/logs/com.getglyd.glyd.plist");
        touch(&parked);
        std::fs::remove_file(home.join("Library/LaunchAgents/com.getglyd.glyd.plist")).unwrap();
        assert_eq!(service_of("macos", &home, &config, "501", &no_task).unwrap().unit.as_deref(), Some(parked.as_path()), "one that does not start at login");
        let s = service_of("windows", &home, &config, "", &|| true).unwrap();
        assert_eq!(s.running, ["powershell", "-NoProfile", "-NonInteractive", "-Command", "(Get-ScheduledTask -TaskName GlydService).State"]);
        assert_eq!(s.running_says, Some("Running"));
        assert_eq!(s.restart, [words(&["schtasks", "/End", "/TN", "GlydService"]), words(&["schtasks", "/Run", "/TN", "GlydService"])]);
        // (the names glyd service install gives them)
        let svc = include_str!("../../../glyd-engine/src/service.rs");
        assert!(svc.contains(&format!("Library/LaunchAgents/{LAUNCHD_LABEL}.plist")), "launchd's label");
        assert!(svc.contains(&format!("log_dir().join(\"{LAUNCHD_LABEL}.plist\")")), "and where it is while it does not start at login");
        assert!(svc.contains(&format!("const TASK: &str = \"{TASK}\";")), "the task's name");
        assert!(svc.contains(&format!("join(\"systemd/user/{UNIT}\")")), "the unit's name");
        // the port each unit names, which `glyd ps` is asked on
        assert_eq!(port_in("[Service]\nExecStart=/h/glyd service --port 11435 --keep-alive 10m\n"), Some(11435));
        assert_eq!(
            port_in("  <array>\n    <string>/h/glyd</string>\n    <string>service</string>\n    <string>--port</string>\n    <string>11436</string>\n"),
            Some(11436)
        );
        assert_eq!(port_in("<Exec><Command>C:\\g\\glyd.exe</Command><Arguments>service --background --port 11437</Arguments></Exec>"), Some(11437));
        assert_eq!(port_in("ExecStart=/h/glyd service --keep-alive 10m"), None);
        assert_eq!(in_flight(r#"{"models":[{"name":"a","in_flight":2},{"name":"b","in_flight": 1,"requests":9}],"up_secs":5}"#), 3);
        assert_eq!(in_flight(r#"{"models":[],"up_secs":5}"#), 0);
    }

    /// The staging folder and its `staged` file are where the engine looks for them (`glyd ps` and the start-up notice, glyd-engine/src/update_check.rs), and
    /// the engine finds an installer's install as `detect` does.
    #[test]
    fn the_engine_reads_the_staging_folder_where_it_is() {
        assert_eq!(staging_of(Path::new("/h/glyd/cli")), Path::new("/h/glyd/.cli.update"));
        assert_eq!(previous_of(Path::new("/h/glyd/cli")), Path::new("/h/glyd/cli.previous"));
        let engine = include_str!("../../../glyd-engine/src/update_check.rs");
        for said in [r#"format!(".{}.update""#, r#"join("staged")"#, r#".join("new").join(exe)"#, r#"name(dir) == "cli""#, r#"dir.join("LICENSE-engine")"#] {
            assert!(engine.contains(said), "{said}");
        }
    }

    /// The service is restarted when it answers no request: not at all where it is not running, at once where it is idle, after its requests end where it
    /// is busy (said once), never where it is still busy when the wait ends; a manager that refuses is said.
    #[test]
    fn the_service_is_restarted_when_it_is_idle_and_left_alone_while_busy() {
        use std::cell::{Cell, RefCell};
        use std::time::Duration;
        let s = Service {
            what: "the task".into(),
            running: words(&["state"]),
            running_says: Some("Running"),
            restart: vec![words(&["end"]), words(&["run"])],
            unit: None,
        };
        let (ran, state, left) = (RefCell::new(Vec::<String>::new()), Cell::new("Ready"), Cell::new(0u64));
        let run = |c: &[String]| {
            ran.borrow_mut().push(c.join(" "));
            Some((true, if c[0] == "state" { format!("{}\r\n", state.get()) } else { String::new() }))
        };
        let busy = || {
            let n = left.get();
            left.set(n.saturating_sub(1));
            Some(n)
        };
        let ms = Duration::from_millis;
        let mut said = Vec::new();
        assert_eq!(restart_when_idle(&s, &run, &busy, ms(50), ms(1), &mut |l| said.push(l)), Restarted::NotRunning);
        assert_eq!(ran.take(), ["state"]);
        state.set("Running");
        assert_eq!(restart_when_idle(&s, &run, &busy, ms(50), ms(1), &mut |l| said.push(l)), Restarted::Yes);
        assert_eq!(ran.take(), ["state", "end", "run"]);
        left.set(3);
        assert_eq!(restart_when_idle(&s, &run, &busy, ms(5000), ms(1), &mut |l| said.push(l)), Restarted::Yes);
        assert_eq!(ran.take(), ["state", "end", "run"]);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("answering 3 requests") && said[0].contains("when they end"), "{}", said[0]);
        left.set(u64::MAX);
        assert!(matches!(restart_when_idle(&s, &run, &busy, ms(30), ms(1), &mut |l| said.push(l)), Restarted::Busy(_)));
        assert_eq!(ran.take(), ["state"], "still busy: not restarted");
        assert_eq!(restart_when_idle(&s, &run, &|| None, ms(30), ms(1), &mut |l| said.push(l)), Restarted::Yes, "busy or not cannot be told: restarted");
        let refuse = |c: &[String]| Some((c[0] == "state", "Running".to_string()));
        assert_eq!(restart_when_idle(&s, &refuse, &|| Some(0), ms(30), ms(1), &mut |l| said.push(l)), Restarted::Refused);
        // (systemd's and launchd's say it runs by their exit status alone)
        let unit = Service { running_says: None, ..s.clone() };
        let down = |c: &[String]| Some((c[0] != "state", String::new()));
        assert_eq!(restart_when_idle(&unit, &down, &|| Some(0), ms(30), ms(1), &mut |l| said.push(l)), Restarted::NotRunning);
    }

    /// A program whose file is still open for writing when it is started (ETXTBSY on Linux: a thread of this process forked while another wrote it) is
    /// tried again until it starts, and its version read; it was said not to start.
    #[cfg(all(feature = "update", target_os = "linux"))]
    #[test]
    fn a_program_busy_for_a_moment_is_tried_again() {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let t = Tmp::new("busy");
        let exe = t.0.join("glyd");
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o755).open(&exe).unwrap();
        f.write_all(b"#!/bin/sh\necho 'glyd 0.36.2'\n").unwrap();
        f.flush().unwrap();
        assert_eq!(std::process::Command::new(&exe).output().unwrap_err().raw_os_error(), Some(26), "a file open for writing is busy");
        let held = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            drop(f);
        });
        assert_eq!(super::version_of(&exe).map(|v| v.text), Some("0.36.2".to_string()));
        held.join().unwrap();
    }

    /// The staging folder's lock let go a moment after it is asked for (as a program another thread was starting can hold it) is taken; one held on is
    /// refused, saying another update holds it. It was refused at once.
    #[cfg(feature = "update")]
    #[test]
    fn a_lock_let_go_a_moment_later_is_taken() {
        let t = Tmp::new("lock");
        let first = super::hold(&t.0).unwrap();
        let held = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            drop(first);
        });
        assert!(super::hold(&t.0).is_ok());
        held.join().unwrap();
        let _kept = super::hold(&t.0).unwrap();
        assert!(super::hold(&t.0).err().unwrap_or_default().contains("another glyd update is downloading"));
    }

    /// Whether the test `name` of this module runs here: yes in a process of its own (this test program started again with that test alone), no in this
    /// one once that process passed. A lock let go of here is held on by a program another test's thread was starting, until that program's exec; a test
    /// that lets go of a lock and asks at once whether it is free needs a process where no other thread starts programs. (On an arm64 machine of
    /// CI's the lock let go of was said to be held.)
    fn alone(name: &str) -> bool {
        if std::env::var_os("GLYD_UPDATE_TEST_ALONE").is_some() {
            return true;
        }
        let name = format!("update::tests::{name}");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--test-threads", "1"])
            .env("GLYD_UPDATE_TEST_ALONE", "1")
            .output()
            .unwrap();
        let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(" 1 passed"), "{name} in a process of its own:\n{said}");
        false
    }

    /// A second `glyd update` while one is downloading said "A download was cut off: cosign, 114.2 MB so far" of the download that was running, then refused:
    /// the part of a download another update is making is not cut off, and only the refusal is said. A part left by one that ended is cut off still.
    #[cfg(feature = "update")]
    #[test]
    fn the_download_another_update_is_making_is_not_said_to_be_cut_off() {
        if !alone("the_download_another_update_is_making_is_not_said_to_be_cut_off") {
            return;
        }
        let t = Tmp::new("running");
        let cli = t.0.join("cli");
        let w = staging_of(&cli);
        let part = w.join("v0.36.2").join("cosign.part");
        std::fs::create_dir_all(part.parent().unwrap()).unwrap();
        std::fs::write(&part, vec![0u8; 3 << 20]).unwrap();
        assert_eq!(super::cut_off_lines(&cli), ["A download was cut off: cosign, 3.0 MB so far; glyd update goes on from there"]);
        // (one that ended: its lock is let go with its process)
        drop(super::hold(&w).unwrap());
        assert_eq!(super::cut_off_lines(&cli).len(), 1);
        // (one that runs: nothing is said of its part, and this one is refused in words)
        let running = super::hold(&w).unwrap();
        assert!(super::in_use(&w) && super::cut_off_lines(&cli).is_empty());
        assert!(super::hold(&w).err().unwrap_or_default().contains("another glyd update is downloading"));
        drop(running);
        assert!(!super::in_use(&w) && super::cut_off_lines(&cli).len() == 1);
    }

    #[cfg(feature = "update")]
    mod online {
        use super::super::*;
        use super::{v, Tmp};
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;

        /// A release server in this process: each path its status and body (`Location` for a 302's body).
        fn server(files: Vec<(String, u16, Vec<u8>)>) -> String {
            server_cut(files, None).0
        }

        type Asked = std::sync::Arc<std::sync::Mutex<Vec<(String, Option<String>)>>>;

        /// The release server, which answers `Range: bytes=N-` as GitHub's does (206 and the rest of the file, 416 past its end) and cuts off its first whole
        /// answer for the path `cut` names after that many bytes (the length it says is the whole file's), as a dropped connection would; and each request
        /// it was sent, its path and its Range, in order.
        fn server_cut(files: Vec<(String, u16, Vec<u8>)>, cut: Option<(String, usize)>) -> (String, Asked) {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            let asked: Asked = Default::default();
            let seen = asked.clone();
            std::thread::spawn(move || {
                let mut cut = cut;
                for s in l.incoming().flatten() {
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap();
                    let mut range = None;
                    loop {
                        let mut h = String::new();
                        if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                            break;
                        }
                        if let Some(v) = h.to_ascii_lowercase().strip_prefix("range:") {
                            range = Some(v.trim().to_string());
                        }
                    }
                    let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                    seen.lock().unwrap().push((path.clone(), range.clone()));
                    let from = range.as_deref().and_then(|r| r.strip_prefix("bytes=")?.strip_suffix('-')?.parse::<usize>().ok());
                    let mut s = s;
                    match (files.iter().find(|f| f.0 == path), from) {
                        (Some((_, 302, to)), _) => {
                            let _ =
                                write!(s, "HTTP/1.1 302 Found\r\nLocation: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", String::from_utf8_lossy(to));
                        }
                        (Some((_, 200, body)), Some(f)) if f < body.len() => {
                            let n = body.len();
                            let _ = write!(
                                s,
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {f}-{}/{n}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                n - 1,
                                n - f
                            );
                            let _ = s.write_all(&body[f..]);
                        }
                        (Some((_, 200, _)), Some(_)) => {
                            let _ = write!(s, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        }
                        (Some((_, code, body)), _) => {
                            let _ = write!(s, "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                            let upto = match cut.take_if(|(p, _)| *p == path) {
                                Some((_, n)) => n.min(body.len()),
                                None => body.len(),
                            };
                            let _ = s.write_all(&body[..upto]);
                        }
                        (None, _) => {
                            let _ = write!(s, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        }
                    }
                }
            });
            (format!("http://{addr}"), asked)
        }

        /// A release's compression-program tarball for this test: a glyd that says `version`, glyd-store and LICENSE, packed by the system's tar.
        #[cfg(unix)]
        fn tarball(w: &Path, version: &str, plat: &str) -> (String, Vec<u8>) {
            use std::os::unix::fs::PermissionsExt;
            let name = format!("glyd-v{version}-{plat}");
            let d = w.join(&name);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("glyd"), format!("#!/bin/sh\necho 'glyd {version}'\n")).unwrap();
            std::fs::set_permissions(d.join("glyd"), std::fs::Permissions::from_mode(0o755)).unwrap();
            std::fs::write(d.join("glyd-store"), format!("#!/bin/sh\necho 'glyd-store {version}'\n")).unwrap();
            std::fs::write(d.join("LICENSE"), "license").unwrap();
            let file = format!("{name}.tar.gz");
            assert!(std::process::Command::new("tar").arg("-czf").arg(w.join(&file)).arg("-C").arg(w).arg(&name).status().unwrap().success());
            (file.clone(), std::fs::read(w.join(&file)).unwrap())
        }

        fn sums(files: &[(&str, &[u8])]) -> Vec<u8> {
            use sha2::{Digest, Sha256};
            files
                .iter()
                .map(|(n, b)| format!("{}  {n}\n", Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect::<String>()))
                .collect::<String>()
                .into_bytes()
        }

        #[test]
        fn the_latest_release_is_where_releases_latest_sends_to() {
            let base = server(vec![("/releases/latest".into(), 302, b"https://github.com/surya-koritala/Glyd/releases/tag/v0.36.2".to_vec())]);
            assert_eq!(Web::new(true).latest(&base).unwrap(), "0.36.2");
            let none = server(vec![]);
            assert!(Web::new(true).latest(&none).unwrap_err().contains("404"));
            // (plain http is the tests' alone)
            assert!(Web::new(false).latest(&base).unwrap_err().contains("not an https address"));
        }

        #[test]
        fn offline_the_update_is_refused_in_words() {
            let set = Settings { offline: Some("GLYD_OFFLINE"), ..Settings::default() };
            let m = Method::Script { dir: PathBuf::from("/nowhere/glyd/cli"), engine: false };
            let src = Source { repo: "https://example.invalid".into(), mirror: None };
            let e = update(&m, &v("0.36.1"), None, Mode::Install, &set, &Web::new(false), &src, ("macos", "aarch64")).unwrap_err();
            assert!(e.starts_with("GLYD_OFFLINE is set, so nothing is asked of the network"), "{e}");
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Check, &set, &Web::new(false), &src, ("macos", "aarch64")).unwrap_err();
            assert!(e.contains("nothing is asked of the network"), "{e}");
        }

        /// A release page that names `.0` as the latest, and the lengths of its files.
        struct Page(Result<&'static str, &'static str>, &'static [(&'static str, u64)]);

        impl Fetch for Page {
            fn latest(&self, _: &str) -> Result<String, String> {
                self.0.map(str::to_string).map_err(str::to_string)
            }
            fn save(&self, url: &str, _: &Path) -> Result<(), String> {
                panic!("--check downloads nothing: {url}")
            }
            fn size(&self, url: &str) -> Option<u64> {
                self.1.iter().find(|(n, _)| url.ends_with(n)).map(|(_, b)| *b)
            }
        }

        /// What `--check --json` says: the releases, what a download takes (the engine without its GPU kernels where there is one), and for a glyd that another
        /// program installed, that program's command. A release page that does not answer is said, and is no later release.
        #[test]
        fn the_look_as_json_says_what_an_update_takes() {
            let t = Tmp::new("look");
            let dir = t.0.join("home/.local/share/glyd/cli");
            std::fs::create_dir_all(&dir).unwrap();
            let src = Source { repo: "https://example.invalid".into(), mirror: None };
            let (own, linux) = (Method::Script { dir: dir.clone(), engine: true }, ("linux", "x86_64"));
            let look = |m: &Method, page: &Page, set: &Settings| looked(m, &v("0.48.0"), None, set, page, &src, linux);
            const FILES: &[(&str, u64)] =
                &[("glyd-v0.49.0-linux-x86_64.tar.gz", 5), ("glyd-core-v0.49.0-linux-x86_64.tar.gz", 100), ("glyd-engine-v0.49.0-linux-x86_64.tar.gz", 900)];
            let set = Settings::default();
            assert_eq!(
                look(&own, &Page(Ok("0.49.0"), FILES), &set),
                r#"{"installed":"0.48.0","newest":"0.49.0","later":true,"staged":null,"bytes":105,"moves":true,"by":null,"command":null,"why":null}"#
            );
            assert!(look(&own, &Page(Ok("0.49.0"), &FILES[..1]), &set).contains(r#""later":true,"staged":null,"bytes":null"#), "a size nobody says is none");
            assert!(look(&own, &Page(Ok("0.48.0"), FILES), &set).contains(r#""later":false,"staged":null,"bytes":null"#));
            let brew = look(&Method::Homebrew, &Page(Ok("0.49.0"), FILES), &set);
            assert!(brew.contains(r#""later":true,"staged":null,"bytes":null,"moves":false,"by":"Homebrew","command":"brew upgrade glyd""#), "{brew}");
            let none = look(&own, &Page(Err("no \"route\""), FILES), &set);
            assert!(none.contains(r#""newest":null,"later":false"#) && none.ends_with(r#""why":"no \"route\""}"#), "{none}");
            let off = look(&own, &Page(Ok("0.49.0"), FILES), &Settings { offline: Some("GLYD_OFFLINE"), ..Settings::default() });
            assert!(off.contains(r#""newest":null,"later":false"#) && off.contains("GLYD_OFFLINE is set"), "{off}");
            // (one that is downloaded already takes no more)
            let new = staging_of(&dir).join("v0.49.0/new");
            std::fs::create_dir_all(&new).unwrap();
            std::fs::write(new.join("glyd"), "").unwrap();
            std::fs::write(new.with_file_name("new.list"), "glyd\n").unwrap();
            std::fs::write(staging_of(&dir).join("staged"), "0.49.0\n").unwrap();
            assert!(look(&own, &Page(Ok("0.49.0"), FILES), &set).contains(r#""later":true,"staged":"0.49.0","bytes":null"#));
        }

        /// In a shell of Glyd Code's agent the look alone is done.
        #[test]
        fn an_agent_looks_and_does_not_update() {
            let key = || Some(std::ffi::OsString::from("sk-way"));
            for mode in [Mode::Install, Mode::Download, Mode::GlydCode] {
                let why = agents(mode, key()).unwrap();
                assert!(why.contains("for the person to do") && why.contains("Health") && !why.contains("sk-way"), "{why}");
                assert_eq!((agents(mode, None), agents(mode, Some("".into()))), (None, None));
            }
            assert_eq!(agents(Mode::Check, key()), None);
        }

        /// An install of install.sh's moved to the latest release and back to the one named, each file checked against the release's SHA256SUMS; a file the list
        /// does not match, a list that does not name it, and a release with no signature are refused and the install is as it was; --check changes nothing.
        #[cfg(unix)]
        #[test]
        fn an_install_moves_between_two_releases_and_back_and_a_bad_file_changes_nothing() {
            let t = Tmp::new("move");
            let w = t.0.join("release");
            std::fs::create_dir_all(&w).unwrap();
            // (0.36.2 stands for a release with the credits of others' work in its tarball, 0.36.1 for one from before)
            std::fs::create_dir_all(w.join("glyd-v0.36.2-macos-arm64")).unwrap();
            std::fs::write(w.join("glyd-v0.36.2-macos-arm64/NOTICE"), "notice").unwrap();
            let (n1, b1) = tarball(&w, "0.36.1", "macos-arm64");
            let (n2, b2) = tarball(&w, "0.36.2", "macos-arm64");
            let good = |n: &str, b: &[u8], tag: &str| {
                vec![
                    (format!("/releases/download/v{tag}/{n}"), 200, b.to_vec()),
                    (format!("/releases/download/v{tag}/SHA256SUMS"), 200, sums(&[(n, b), ("other.whl", b"x")])),
                ]
            };
            let mut files = good(&n1, &b1, "0.36.1");
            files.extend(good(&n2, &b2, "0.36.2"));
            files.push(("/releases/latest".into(), 302, b"/releases/tag/v0.36.2".to_vec()));
            let src = Source { repo: server(files), mirror: None };
            // the install: install.sh's folder, as 0.36.1 left it
            let cli = t.0.join("home/.local/share/glyd/cli");
            std::fs::create_dir_all(&cli).unwrap();
            assert!(std::process::Command::new("tar").arg("-xzf").arg(w.join(&n1)).arg("-C").arg(&cli).arg("--strip-components=1").status().unwrap().success());
            let m = detect(&cli.join("glyd"));
            assert_eq!(m, Method::Script { dir: cli.clone(), engine: false });
            let set = Settings { skip_verify: true, ..Settings::default() };
            let web = Web::new(true);
            let sys = ("macos", "aarch64");
            let at = || version_of(&cli.join("glyd")).unwrap().text;
            assert_eq!(at(), "0.36.1");
            assert_eq!(update(&m, &v("0.36.1"), None, Mode::Check, &set, &web, &src, sys), Ok(0));
            assert_eq!(at(), "0.36.1", "--check changes nothing");
            assert_eq!(update(&m, &v("0.36.1"), None, Mode::Install, &set, &web, &src, sys), Ok(0));
            assert_eq!(at(), "0.36.2");
            assert!(cli.join("glyd-store").is_file() && cli.join("LICENSE").is_file());
            assert_eq!(std::fs::read_to_string(cli.join("NOTICE")).unwrap(), "notice");
            // the build it replaced is kept, and going back to it downloads nothing (a server with no files)
            let previous = previous_of(&cli);
            assert_eq!(version_of(&previous.join("glyd")).unwrap().text, "0.36.1");
            let none = Source { repo: server(vec![]), mirror: None };
            assert_eq!(update(&m, &v("0.36.2"), Some(&v("0.36.1")), Mode::Install, &set, &web, &none, sys), Ok(0));
            assert_eq!(at(), "0.36.1");
            assert!(!cli.join("NOTICE").exists(), "a release without it installs, and the later one's does not stay");
            assert_eq!(version_of(&previous.join("glyd")).unwrap().text, "0.36.2", "and the build it replaced is kept in its turn");
            assert_eq!(update(&m, &v("0.36.1"), Some(&v("0.36.1")), Mode::Install, &set, &web, &src, sys), Ok(0), "the one installed: nothing to do");
            assert_eq!(folders(&cli), ["cli", "cli.previous"], "no staging folder is left");
            let e = update(&m, &v("0.36.1"), Some(&v("0.33.1")), Mode::Install, &set, &web, &src, sys).unwrap_err();
            assert!(e.contains("from 0.34.0 on") && e.contains("GLYD_VERSION=0.33.1"), "{e}");

            // a file that is not the one the list names, a list that does not name it, an unsigned release: refused, and the install is as it was
            std::fs::remove_dir_all(&previous).unwrap();
            let bad = |sums_body: Vec<u8>| Source {
                repo: server(vec![
                    (format!("/releases/download/v0.36.2/{n2}"), 200, b2.clone()),
                    ("/releases/download/v0.36.2/SHA256SUMS".into(), 200, sums_body),
                ]),
                mirror: None,
            };
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Install, &set, &web, &bad(sums(&[(&n2, b"not it")])), sys).unwrap_err();
            assert!(e.contains("is not the file the release lists") && e.contains("nothing was changed"), "{e}");
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Install, &set, &web, &bad(sums(&[("other", b"x")])), sys).unwrap_err();
            assert!(e.contains("does not list glyd-v0.36.2-macos-arm64.tar.gz"), "{e}");
            let signed = Settings::default();
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Install, &signed, &web, &bad(sums(&[(&n2, &b2)])), sys).unwrap_err();
            assert!(e.contains("the signature of") && e.contains("could not be had") && e.contains("GLYD_SKIP_VERIFY=1"), "{e}");
            assert_eq!(at(), "0.36.1");
            assert_eq!(staged(&cli, "glyd"), None, "nothing that failed a check is staged");
            assert!(!staging_of(&cli).join("v0.36.2").join(&n2).exists(), "a file that failed a check is not kept");

            // a folder of the release's files (GLYD_RELEASE_URL=file:///DIR), offline, with the version named
            std::fs::write(w.join("SHA256SUMS"), sums(&[(&n2, &b2)])).unwrap();
            let folder = Source { repo: "https://example.invalid".into(), mirror: Some(format!("file://{}", w.display())) };
            let off = Settings { skip_verify: true, offline: Some("GLYD_OFFLINE"), ..Settings::default() };
            assert_eq!(update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Install, &off, &web, &folder, sys), Ok(0));
            assert_eq!(at(), "0.36.2");
            assert_eq!(folders(&cli), ["cli", "cli.previous"]);
        }

        /// A folder of the release's files as Windows writes it (GLYD_RELEASE_URL=C:\dir, as install.ps1 takes it): its files are copied from there, with or without a
        /// separator at its end, and each is held to the release's list like a download.
        #[cfg(windows)]
        #[test]
        fn a_folder_is_taken_as_windows_writes_it() {
            let t = Tmp::new("windows folder");
            let (from, w) = (t.0.join("release files"), t.0.join("staging"));
            std::fs::create_dir_all(&from).unwrap();
            let asset = || code_asset(&v("0.44.0"), "windows", "x86_64").unwrap();
            let (name, list_name) = (asset().name, asset().sums);
            std::fs::write(from.join(&name), b"the file").unwrap();
            let set = Settings { skip_verify: true, ..Settings::default() };
            let get = |mirror: String| {
                let _ = std::fs::remove_dir_all(&w);
                std::fs::create_dir_all(&w).unwrap();
                let src = Source { repo: "https://example.invalid".into(), mirror: Some(mirror) };
                download(&mut [asset()], &v("0.44.0"), &set, &Web::new(false), &src, &w, ("windows", "x86_64"))
            };
            let folder = from.display().to_string();
            assert!(folder.as_bytes()[1] == b':', "{folder}");
            let list = |body: &[u8]| std::fs::write(from.join(list_name), sums(&[(&name, body)])).unwrap();
            list(b"the file");
            for m in [folder.clone(), format!("{folder}\\"), folder.replace('\\', "/"), format!("file:///{}", folder.replace('\\', "/"))] {
                let at = get(m.clone()).unwrap_or_else(|e| panic!("{m}: {e}"));
                assert_eq!(std::fs::read(at.join(&name)).unwrap(), b"the file", "{m}");
            }
            list(b"another file");
            assert!(get(folder).unwrap_err().contains("is not the file the release lists"));
        }

        /// #160: a release that has the engine without its GPU kernels beside the whole one: the smaller is taken, and the new program fetches this GPU's kernels
        /// before anything of the install is changed (here it writes down that it was asked). Where they cannot be fetched the install is as it was. A release
        /// that has the whole one alone is taken as before.
        #[cfg(unix)]
        #[test]
        fn a_release_with_the_kernels_apart_is_taken_with_this_gpus_alone() {
            use std::os::unix::fs::PermissionsExt;
            let t = Tmp::new("core");
            let w = t.0.join("release");
            std::fs::create_dir_all(&w).unwrap();
            let asked = t.0.join("asked");
            // the engine's tarball of `kind` (engine, core): a glyd that says `version`, and writes down each `glyd backend fetch` with who it is
            let bundle = |kind: &str, version: &str, fetched: i32| {
                let name = format!("glyd-{kind}-v{version}-linux-x86_64");
                let d = w.join(&name);
                std::fs::create_dir_all(&d).unwrap();
                let body = format!(
                    "#!/bin/sh\nif [ \"$1 $2\" = 'backend fetch' ]; then echo '{kind} {version}' >> '{}'; exit {fetched}; fi\necho 'glyd {version}'\n",
                    asked.display()
                );
                std::fs::write(d.join("glyd"), body).unwrap();
                std::fs::set_permissions(d.join("glyd"), std::fs::Permissions::from_mode(0o755)).unwrap();
                std::fs::write(d.join("LICENSE"), "license").unwrap();
                if version == "0.42.0" {
                    std::fs::write(d.join("NOTICE"), "notice").unwrap();
                }
                let file = format!("{name}.tar.gz");
                assert!(std::process::Command::new("tar").arg("-czf").arg(w.join(&file)).arg("-C").arg(&w).arg(&name).status().unwrap().success());
                (file.clone(), std::fs::read(w.join(&file)).unwrap())
            };
            let mut files = Vec::new();
            for (v, core) in [("0.41.0", None), ("0.42.0", Some(0)), ("0.43.0", Some(1))] {
                let mut codec = vec![tarball(&w, v, "linux-x86_64")];
                let mut engine = vec![bundle("engine", v, 0)];
                engine.extend(core.map(|c| bundle("core", v, c)));
                for (list, of) in [("SHA256SUMS", &mut codec), ("SHA256SUMS-engine", &mut engine)] {
                    let named: Vec<(&str, &[u8])> = of.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
                    files.push((format!("/releases/download/v{v}/{list}"), 200, sums(&named)));
                    files.extend(of.iter().map(|(n, b)| (format!("/releases/download/v{v}/{n}"), 200, b.clone())));
                }
            }
            let (base, seen) = server_cut(files, None);
            let src = Source { repo: base, mirror: None };
            let cli = installed_from(&w, "glyd-engine-v0.41.0-linux-x86_64.tar.gz", &t.0.join("home"));
            let m = Method::Script { dir: cli.clone(), engine: true };
            let set = Settings { skip_verify: true, ..Settings::default() };
            let to = |from: &str, v2: &str| update(&m, &v(from), Some(&v(v2)), Mode::Install, &set, &Web::new(true), &src, ("linux", "x86_64"));
            assert_eq!(to("0.41.0", "0.42.0"), Ok(0));
            assert_eq!(says(&asked), "core 0.42.0\n", "the new program was asked for this GPU's kernels, once");
            assert_eq!(std::fs::read_to_string(cli.join("NOTICE-engine")).unwrap(), "notice", "the engine's credits beside its licence");
            assert_eq!(version_of(&cli.join("glyd")).unwrap().text, "0.42.0");
            let paths: Vec<String> = seen.lock().unwrap().iter().map(|(p, _)| p.clone()).collect();
            assert!(
                paths.iter().any(|p| p.ends_with("glyd-core-v0.42.0-linux-x86_64.tar.gz")) && !paths.iter().any(|p| p.contains("glyd-engine-v0.42.0")),
                "{paths:?}"
            );
            let e = to("0.42.0", "0.43.0").unwrap_err();
            assert!(e.contains("kernels for the new glyd could not be fetched") && e.contains("nothing was changed"), "{e}");
            assert_eq!((version_of(&cli.join("glyd")).unwrap().text.as_str(), staged(&cli, "glyd")), ("0.42.0", None));
            // (and back to a release before them: the build the update replaced, or its whole engine)
            std::fs::remove_dir_all(previous_of(&cli)).unwrap();
            assert_eq!(to("0.42.0", "0.41.0"), Ok(0));
            assert_eq!(version_of(&cli.join("glyd")).unwrap().text, "0.41.0");
            assert!(cli.join("LICENSE-engine").is_file() && !cli.join("NOTICE-engine").exists());
            assert_eq!(says(&asked), "core 0.42.0\ncore 0.43.0\n");
        }

        /// The folders beside an install's folder, by name.
        fn folders(cli: &Path) -> Vec<String> {
            let mut v: Vec<String> =
                std::fs::read_dir(cli.parent().unwrap()).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
            v.sort();
            v
        }

        /// install.sh's folder in `home` as release `n`'s tarball (in `w`) leaves it.
        #[cfg(unix)]
        fn installed_from(w: &Path, n: &str, home: &Path) -> PathBuf {
            let cli = home.join(".local/share/glyd/cli");
            std::fs::create_dir_all(&cli).unwrap();
            assert!(std::process::Command::new("tar").arg("-xzf").arg(w.join(n)).arg("-C").arg(&cli).arg("--strip-components=1").status().unwrap().success());
            cli
        }

        /// The text of a file of the install (the tests' programs say their release in it).
        fn says(p: &Path) -> String {
            std::fs::read_to_string(p).unwrap_or_default()
        }

        /// A download cut off part way leaves its part, and the next save asks for the rest of it (`Range`) and gets the whole file; a server that answers
        /// the range with the whole file, or a part longer than the file, starts it again.
        #[test]
        fn a_cut_off_download_goes_on_from_where_it_stopped() {
            let t = Tmp::new("resume");
            let body: Vec<u8> = (0..200_000u32).map(|i| (i * 7 % 251) as u8).collect();
            let (base, asked) = server_cut(vec![("/f".into(), 200, body.clone())], Some(("/f".into(), 70_000)));
            let to = t.0.join("f");
            let web = Web::new(true);
            let e = web.save(&format!("{base}/f"), &to).unwrap_err();
            assert!(e.contains("cut off at") && e.contains("goes on from there"), "{e}");
            assert!(!to.exists());
            assert_eq!(std::fs::metadata(part_of(&to)).unwrap().len(), 70_000, "the part it got is kept");
            web.save(&format!("{base}/f"), &to).unwrap();
            assert_eq!(std::fs::read(&to).unwrap(), body);
            assert!(!part_of(&to).exists());
            let ranges: Vec<Option<String>> = asked.lock().unwrap().iter().map(|a| a.1.clone()).collect();
            assert_eq!(ranges, [None, Some("bytes=70000-".to_string())], "the second asked for the rest alone");
            // a part longer than the file (the server's file changed): 416, and the file from the start
            std::fs::remove_file(&to).unwrap();
            std::fs::write(part_of(&to), vec![1u8; 300_000]).unwrap();
            web.save(&format!("{base}/f"), &to).unwrap();
            assert_eq!(std::fs::read(&to).unwrap(), body);
            // a server that does not take ranges (a success that is not 206, with the whole file): the part is written again from the start
            let plain = server(vec![("/g".into(), 201, body.clone())]);
            let g = t.0.join("g");
            std::fs::write(part_of(&g), vec![9u8; 5000]).unwrap();
            web.save(&format!("{plain}/g"), &g).unwrap();
            assert_eq!(std::fs::read(&g).unwrap(), body);
        }

        /// An update whose download is cut off changes nothing, and the install's program runs; the next `glyd update` goes on from where the download
        /// stopped (it asks for the rest alone) and puts the release in place.
        #[cfg(unix)]
        #[test]
        fn an_update_whose_download_is_cut_off_goes_on_from_there_the_next_time() {
            let t = Tmp::new("cutdl");
            let w = t.0.join("release");
            std::fs::create_dir_all(&w).unwrap();
            let (n1, _) = tarball(&w, "0.36.1", "linux-x86_64");
            let (n2, b2) = tarball(&w, "0.36.2", "linux-x86_64");
            let path = format!("/releases/download/v0.36.2/{n2}");
            let half = b2.len() / 2;
            let (repo, asked) = server_cut(
                vec![(path.clone(), 200, b2.clone()), ("/releases/download/v0.36.2/SHA256SUMS".into(), 200, sums(&[(&n2, &b2)]))],
                Some((path.clone(), half)),
            );
            let src = Source { repo, mirror: None };
            let cli = installed_from(&w, &n1, &t.0.join("home"));
            let m = detect(&cli.join("glyd"));
            let set = Settings { skip_verify: true, ..Settings::default() };
            let (web, sys) = (Web::new(true), ("linux", "x86_64"));
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Install, &set, &web, &src, sys).unwrap_err();
            assert!(e.contains("could not download") && e.contains("Nothing was changed"), "{e}");
            assert_eq!(version_of(&cli.join("glyd")).unwrap().text, "0.36.1", "the installed build runs");
            assert_eq!(cut_off(&cli), [(n2.clone(), half as u64)]);
            assert_eq!(update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Install, &set, &web, &src, sys), Ok(0));
            assert_eq!(version_of(&cli.join("glyd")).unwrap().text, "0.36.2");
            assert!(says(&cli.join("glyd-store")).contains("glyd-store 0.36.2"));
            let archive: Vec<Option<String>> = asked.lock().unwrap().iter().filter(|a| a.0 == path).map(|a| a.1.clone()).collect();
            assert_eq!(archive, [None, Some(format!("bytes={half}-"))]);
        }

        /// `glyd update --download` downloads and checks the release into the staging folder and changes nothing of the install; `staged` names it, and the
        /// next `glyd update` puts it in place with no download (its server has no files), even where the newest release cannot be asked.
        #[cfg(unix)]
        #[test]
        fn a_staged_release_is_put_in_place_with_no_download() {
            let t = Tmp::new("staged");
            let w = t.0.join("release");
            std::fs::create_dir_all(&w).unwrap();
            let (n1, _) = tarball(&w, "0.36.1", "macos-arm64");
            let (n2, b2) = tarball(&w, "0.36.2", "macos-arm64");
            let src = Source {
                repo: server(vec![
                    (format!("/releases/download/v0.36.2/{n2}"), 200, b2.clone()),
                    ("/releases/download/v0.36.2/SHA256SUMS".into(), 200, sums(&[(&n2, &b2)])),
                    ("/releases/latest".into(), 302, b"/releases/tag/v0.36.2".to_vec()),
                ]),
                mirror: None,
            };
            let cli = installed_from(&w, &n1, &t.0.join("home"));
            let m = detect(&cli.join("glyd"));
            let set = Settings { skip_verify: true, ..Settings::default() };
            let (web, sys) = (Web::new(true), ("macos", "aarch64"));
            assert_eq!(update(&m, &v("0.36.1"), None, Mode::Download, &set, &web, &src, sys), Ok(0));
            assert_eq!(version_of(&cli.join("glyd")).unwrap().text, "0.36.1", "--download changes nothing of the install");
            assert_eq!(staged(&cli, "glyd").map(|v| v.text), Some("0.36.2".to_string()));
            assert_eq!(update(&m, &v("0.36.1"), None, Mode::Check, &set, &web, &src, sys), Ok(0));
            assert_eq!(update(&m, &v("0.36.1"), None, Mode::Download, &set, &web, &src, sys), Ok(0), "staged already: nothing to download");
            // (no file on the server, and no answer to the newest release: the staged one is put in place)
            let none = Source { repo: server(vec![]), mirror: None };
            assert_eq!(update(&m, &v("0.36.1"), None, Mode::Install, &set, &web, &none, sys), Ok(0));
            assert_eq!(version_of(&cli.join("glyd")).unwrap().text, "0.36.2");
            assert!(says(&cli.join("glyd-store")).contains("glyd-store 0.36.2"));
            assert_eq!(folders(&cli), ["cli", "cli.previous"], "the staging folder is gone once its build is in place");
            // back to the build it replaced, then the release staged again and put in place offline
            assert_eq!(update(&m, &v("0.36.2"), Some(&v("0.36.1")), Mode::Install, &set, &web, &none, sys), Ok(0));
            assert_eq!(update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Download, &set, &web, &src, sys), Ok(0));
            let off = Settings { skip_verify: true, offline: Some("GLYD_OFFLINE"), ..Settings::default() };
            assert!(update(&m, &v("0.36.1"), Some(&v("0.36.3")), Mode::Install, &off, &web, &none, sys).unwrap_err().contains("GLYD_OFFLINE is set"));
            assert_eq!(update(&m, &v("0.36.1"), None, Mode::Install, &off, &web, &none, sys), Ok(0));
            assert_eq!(version_of(&cli.join("glyd")).unwrap().text, "0.36.2");
            // a second update in the staging folder while one holds it is refused
            let _held = hold(&staging_of(&cli)).unwrap();
            let e = update(&m, &v("0.36.2"), Some(&v("0.36.1")), Mode::Download, &set, &web, &src, sys).unwrap_err();
            assert!(e.contains("another glyd update is downloading"), "{e}");
        }

        /// The swap cut off part way (as a kill or a power cut leaves it) leaves an install whose program runs, and the next `glyd update` finishes it from the
        /// staging folder with no download; a file that cannot be moved undoes the swap, and the install is as it was.
        #[cfg(unix)]
        #[test]
        fn a_cut_off_swap_leaves_a_program_that_runs_and_the_next_update_finishes_it() {
            let t = Tmp::new("cutswap");
            let w = t.0.join("release");
            std::fs::create_dir_all(&w).unwrap();
            let (n1, _) = tarball(&w, "0.36.1", "macos-arm64");
            let (n2, b2) = tarball(&w, "0.36.2", "macos-arm64");
            let src = Source {
                repo: server(vec![
                    (format!("/releases/download/v0.36.2/{n2}"), 200, b2.clone()),
                    ("/releases/download/v0.36.2/SHA256SUMS".into(), 200, sums(&[(&n2, &b2)])),
                ]),
                mirror: None,
            };
            let none = Source { repo: server(vec![]), mirror: None };
            let set = Settings { skip_verify: true, ..Settings::default() };
            let (web, sys) = (Web::new(true), ("macos", "aarch64"));
            // (the new build's files in order: LICENSE, glyd, glyd-store)
            for (i, cut) in [Cut::Fail(2), Cut::Fail(0), Cut::Stop(0), Cut::Stop(1), Cut::Stop(2)].into_iter().enumerate() {
                let cli = installed_from(&w, &n1, &t.0.join(format!("home{i}")));
                let m = detect(&cli.join("glyd"));
                assert_eq!(update(&m, &v("0.36.1"), Some(&v("0.36.2")), Mode::Download, &set, &web, &src, sys), Ok(0));
                let new = staging_of(&cli).join("v0.36.2/new");
                let e = swap_unix(&cli, &new, cut).unwrap_err();
                let running = version_of(&cli.join("glyd")).unwrap_or_else(|| panic!("{cut:?}: the install's glyd does not run"));
                if let Cut::Fail(_) = cut {
                    assert!(e.contains("the install is as it was"), "{e}");
                    assert_eq!(running.text, "0.36.1");
                    assert!(says(&cli.join("glyd-store")).contains("glyd-store 0.36.1"));
                    assert!(!keeping_of(&cli).exists() && !previous_of(&cli).exists(), "nothing of the swap is left");
                }
                // the next update (by the program that runs) finishes it, with no download and no answer to the newest release
                assert_eq!(update(&m, &running, None, Mode::Install, &set, &web, &none, sys), Ok(0), "{cut:?}");
                assert_eq!(version_of(&cli.join("glyd")).unwrap().text, "0.36.2", "{cut:?}");
                assert!(says(&cli.join("glyd-store")).contains("glyd-store 0.36.2"), "{cut:?}");
                assert_eq!(version_of(&previous_of(&cli).join("glyd")).unwrap().text, "0.36.1", "{cut:?}: the build before the swap is the one kept");
                assert_eq!(folders(&cli), ["cli", "cli.previous"], "{cut:?}");
            }
        }

        /// install.ps1's swap, file by file: the files replaced, a GPU library and the credits the new build has none of removed, no `.old` left where none is running.
        #[test]
        fn the_windows_swap_replaces_file_by_file() {
            let t = Tmp::new("swap");
            let (dir, stage) = (t.0.join("Glyd"), t.0.join("new"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::create_dir_all(&stage).unwrap();
            for (f, s) in [("glyd.exe", "old"), ("glyd-engine.exe", "old"), ("libglyd_gpu_cuda13.dll", "old"), ("NOTICE-engine", "old"), ("keep.txt", "mine")] {
                std::fs::write(dir.join(f), s).unwrap();
            }
            for f in ["glyd.exe", "glyd-engine.exe", "LICENSE-engine"] {
                std::fs::write(stage.join(f), "new").unwrap();
            }
            swap_files(&dir, &stage, Cut::No).unwrap();
            let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
            names.sort();
            assert_eq!(names, ["LICENSE-engine", "glyd-engine.exe", "glyd.exe", "keep.txt"]);
            assert_eq!(std::fs::read_to_string(dir.join("glyd.exe")).unwrap(), "new");
            assert_eq!(std::fs::read_to_string(dir.join("keep.txt")).unwrap(), "mine");
            // (and a new build that has them puts them down)
            std::fs::write(stage.join("NOTICE-engine"), "new").unwrap();
            swap_files(&dir, &stage, Cut::No).unwrap();
            assert_eq!(std::fs::read_to_string(dir.join("NOTICE-engine")).unwrap(), "new");
        }

        /// Cut off before any of its files, the swap of Windows leaves a glyd.exe that is whole: the old one until all else is in place, so that it is the one that updates again. And one
        /// that cannot put a file in place leaves what was there.
        #[test]
        fn a_windows_swap_that_is_cut_off_leaves_a_whole_glyd() {
            let has = |dir: &Path| {
                let mut all: Vec<(String, String)> = std::fs::read_dir(dir)
                    .unwrap()
                    .flatten()
                    .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read_to_string(e.path()).unwrap()))
                    .collect();
                all.sort();
                all
            };
            let new = ["LICENSE-engine", "glyd-engine.exe", "glyd-tray.exe", "glyd.exe"];
            for cut in (0..4).flat_map(|i| [Cut::Stop(i), Cut::Fail(i)]) {
                let t = Tmp::new("cut");
                let (dir, stage) = (t.0.join("Glyd"), t.0.join("new"));
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::create_dir_all(&stage).unwrap();
                ["LICENSE-engine", "glyd-engine.exe", "glyd.exe"].iter().for_each(|f| std::fs::write(dir.join(f), "old").unwrap());
                new.iter().for_each(|f| std::fs::write(stage.join(f), "new").unwrap());
                let before = has(&dir);
                swap_files(&dir, &stage, cut).unwrap_err();
                assert_eq!(std::fs::read_to_string(dir.join("glyd.exe")).unwrap(), "old", "{cut:?}");
                if matches!(cut, Cut::Fail(_)) {
                    assert_eq!(has(&dir), before, "{cut:?}");
                }
                swap_files(&dir, &stage, Cut::No).unwrap();
                assert_eq!(has(&dir), new.map(|f| (f.to_string(), "new".to_string())), "{cut:?}");
            }
        }

        /// "The install is as it was" is said only where it is: a file that could not be put back is named, with what to do, and the next update puts all in place.
        #[test]
        fn a_windows_swap_that_cannot_be_undone_names_what_is_missing() {
            let names = ["LICENSE-engine", "glyd-engine.exe", "glyd.exe"];
            for i in 0..3 {
                let t = Tmp::new("lost");
                let (dir, stage) = (t.0.join("Glyd"), t.0.join("new"));
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::create_dir_all(&stage).unwrap();
                names.iter().for_each(|f| std::fs::write(dir.join(f), "old").unwrap());
                names.iter().for_each(|f| std::fs::write(stage.join(f), "new").unwrap());
                let e = swap_files(&dir, &stage, Cut::Lost(i)).unwrap_err();
                assert!(!e.contains("as it was") && e.contains(INSTALL_PS1), "{e}");
                for (k, f) in names.iter().enumerate() {
                    // (those before it, and the one itself)
                    assert_eq!((dir.join(f).exists(), dir.join(format!("{f}.old")).exists()), (k > i, k <= i), "{f} at {i}");
                }
                assert!(e.contains(&format!("put back but for {},", names[..=i].join(" and "))), "{e}");
                swap_files(&dir, &stage, Cut::No).unwrap();
                assert!(names.iter().all(|f| std::fs::read_to_string(dir.join(f)).unwrap() == "new" && !dir.join(format!("{f}.old")).exists()));
            }
        }

        #[test]
        fn glyd_codes_archive_is_named_for_each_system_and_kept_in_the_cache() {
            let name = |os, arch| code_asset(&v("0.44.0"), os, arch).map(|a| (a.name, a.sums, a.workflow));
            let is = |plat: &str| Ok((format!("glyd-code-v0.44.0-{plat}"), "SHA256SUMS", "release.yml"));
            assert_eq!(name("linux", "x86_64"), is("linux-x86_64.tar.gz"));
            assert_eq!(name("linux", "aarch64"), is("linux-aarch64.tar.gz"));
            assert_eq!(name("macos", "aarch64"), is("macos-arm64.tar.gz"));
            assert_eq!(name("windows", "x86_64"), is("windows-x86_64.zip"));
            assert!(name("freebsd", "x86_64").is_err());
            // (a version before a release, as Cargo spells it and as its files do)
            for (cargo, tag) in [("0.44.0-rc.2", "0.44.0rc2"), ("0.44.0-beta.1", "0.44.0b1"), ("0.44.0-alpha.3", "0.44.0a3"), ("0.44.0", "0.44.0")] {
                assert_eq!(v(cargo).as_tagged().text, tag);
            }
            let at = |set: &[(&str, &str)]| programs_dir(&|k| set.iter().find(|(n, _)| *n == k).map(|(_, v)| v.into()));
            assert_eq!(at(&[("HOME", "/h")]), Path::new("/h/.cache/glyd/programs"));
            assert_eq!(at(&[("HOME", "/h"), ("XDG_CACHE_HOME", "/c")]), Path::new("/c/glyd/programs"));
            assert_eq!(at(&[("HOME", "/h"), ("XDG_CACHE_HOME", "/c"), ("GLYD_CACHE", "/g")]), Path::new("/g/programs"));
        }

        /// Glyd Code's archive as a release has it: a folder of the archive's name with a program that says `version`.
        #[cfg(unix)]
        fn code_archive(w: &Path, name: &str, said: &str) -> Vec<u8> {
            use std::os::unix::fs::PermissionsExt;
            let (d, file) = (w.join(name), w.join(format!("{name}.tar.gz")));
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("glyd-code"), format!("#!/bin/sh\necho 'Glyd Code {said}'\necho 'Based on OpenCode 2.6.7'\n")).unwrap();
            std::fs::set_permissions(d.join("glyd-code"), std::fs::Permissions::from_mode(0o755)).unwrap();
            std::fs::write(d.join("LICENSES.txt"), "theirs").unwrap();
            assert!(std::process::Command::new("tar").arg("-czf").arg(&file).arg("-C").arg(w).arg(name).status().unwrap().success());
            std::fs::read(file).unwrap()
        }

        #[cfg(unix)]
        #[test]
        fn glyd_code_is_downloaded_checked_and_put_in_place_of_the_one_before() {
            let dir = Tmp::new("glyd-code");
            let w = &dir.0;
            let programs = w.join("cache").join("programs");
            for old in ["glyd-code-0.43.0", "glyd-code-0.44.0"] {
                std::fs::create_dir_all(programs.join(old)).unwrap();
            }
            std::fs::write(programs.join("another"), "mine").unwrap();
            let held = || {
                let mut n: Vec<String> = std::fs::read_dir(&programs).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
                n.sort();
                n
            };
            let name = "glyd-code-v0.44.0-linux-x86_64";
            let file = format!("{name}.tar.gz");
            let good = code_archive(w, name, "0.44.0");
            let release = |list: Vec<u8>, body: &[u8]| Source {
                repo: server(vec![
                    ("/releases/download/v0.44.0/SHA256SUMS".into(), 200, list),
                    (format!("/releases/download/v0.44.0/{file}"), 200, body.to_vec()),
                ]),
                mirror: None,
            };
            let set = Settings { skip_verify: true, ..Settings::default() };
            let get = |set: &Settings, src: &Source| glyd_code(&v("0.44.0"), &programs, set, &Web::new(true), src, ("linux", "x86_64"));

            // what is not the release's file, is not signed, or is another version's changes nothing
            let src = release(sums(&[(&file, b"another")]), &good);
            assert!(get(&set, &src).unwrap_err().contains("is not the file the release lists"));
            let src = release(sums(&[(&file, &good)]), &good);
            assert!(get(&Settings::default(), &src).unwrap_err().contains("the signature of release 0.44.0's"));
            // (the list of a release is kept for the next run, which goes on from it: this release is another one)
            remove_any(&programs.join(".glyd-code.update").join("v0.44.0"));
            let other = code_archive(&w.join("other"), name, "0.43.0");
            let e = get(&set, &release(sums(&[(&file, &other)]), &other)).unwrap_err();
            assert!(e.contains("says it is 0.43.0, not 0.44.0"), "{e}");
            let off = Settings { skip_verify: true, offline: Some("GLYD_OFFLINE"), ..Settings::default() };
            assert!(get(&off, &src).unwrap_err().contains("GLYD_OFFLINE is set"));
            assert_eq!(held(), [".glyd-code.update", "another", "glyd-code-0.43.0", "glyd-code-0.44.0"]);
            assert!(!programs.join("glyd-code-0.44.0").join("glyd-code").exists());

            // the release's own, right after the one that said it was another (nothing of that is taken again): in place whole, the version before it removed,
            // nothing else touched
            assert_eq!(get(&set, &src), Ok(()));
            assert_eq!(held(), ["another", "glyd-code-0.44.0"]);
            assert!(programs.join("glyd-code-0.44.0").join("LICENSES.txt").is_file());
            // and once there nothing is asked of the network, offline or not
            let none = Source { repo: "https://example.invalid".into(), mirror: None };
            assert_eq!(get(&off, &none), Ok(()));
        }

        #[test]
        fn the_words_after_update_are_read() {
            let a = |w: &[&str]| parse_args(&w.iter().map(|s| s.to_string()).collect::<Vec<_>>());
            assert_eq!(a(&[]).unwrap().1, Mode::Install);
            let (to, mode, off) = a(&["0.36.1", "--check", "--offline"]).unwrap();
            assert_eq!((to.unwrap().text, mode, off), ("0.36.1".to_string(), Mode::Check, true));
            assert_eq!(a(&["--download"]).unwrap().1, Mode::Download);
            assert!(a(&["--check", "--download"]).unwrap_err().contains("one of them"));
            assert_eq!(a(&["--glyd-code"]).unwrap().1, Mode::GlydCode);
            assert!(a(&["--glyd-code", "--check"]).unwrap_err().contains("one of them"));
            assert!(a(&["--glyd-code", "0.44.0"]).unwrap_err().contains("takes no version"));
            assert!(a(&["--force"]).unwrap_err().starts_with("--force is not a flag of this command"));
            // (a flag another command takes names it, as `glyd run --port` does; and `--flag=value` is the flag)
            let users = a(&["--users", "2"]).unwrap_err();
            assert!(
                users.starts_with("--users is not a flag of this command (") && users.contains("Those that take it: ") && users.contains("serve"),
                "{users}"
            );
            assert!(a(&["--users=2"]).unwrap_err().contains("Those that take it: "));
            assert!(a(&["latest"]).unwrap_err().contains("is not a release's version"));
            assert!(a(&["0.36.1", "0.36.2"]).unwrap_err().contains("one version at most"));
        }
    }
}
