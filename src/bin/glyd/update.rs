//! `glyd update [VERSION] [--check]`: this program moves itself to another release of Glyd, the latest or the one named (to go back), by the rules of
//! scripts/install.sh, which is the contract: the same files for each system (the compression program's tarball, and on Linux the engine's beside it where the
//! engine is installed; the zip on Windows), the same folder (install.sh's `~/.local/share/glyd/cli`, install.ps1's `%LOCALAPPDATA%\Glyd`), each file checked
//! against the sha256 the release lists (its SHA256SUMS, fetched over TLS) and its Sigstore signature with cosign, as the installer checks it.
//!
//! A glyd that a package manager installed (Homebrew, pip or uv, cargo) is not replaced: the one command of that manager is said instead. Models, the config
//! file and the service's settings are not touched. `--check` reports and changes nothing; offline (`--offline`, GLYD_OFFLINE, HF_HUB_OFFLINE) nothing is asked
//! of the network, so the update is refused in words (unless GLYD_RELEASE_URL names a folder and a version is named).

#![cfg_attr(not(feature = "update"), allow(dead_code))]

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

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

/// The sha256 a release's list of sums (SHA256SUMS: `HASH  NAME` a line, `*NAME` for a binary file) gives `name`, in small letters.
pub fn sum_of(sums: &str, name: &str) -> Option<String> {
    sums.lines().find_map(|l| {
        let mut w = l.split_whitespace();
        let (h, f) = (w.next()?, w.next()?);
        (f.strip_prefix('*').unwrap_or(f) == name && h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())).then(|| h.to_ascii_lowercase())
    })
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

    /// Where the release's files are fetched from: the GitHub release of `repo`, or `mirror` (GLYD_RELEASE_URL: https://..., or file:///DIR) for every file.
    pub struct Source {
        pub repo: String,
        pub mirror: Option<String>,
    }

    impl Source {
        pub fn url(&self, v: &Version, name: &str) -> String {
            match &self.mirror {
                Some(m) => format!("{}/{name}", m.trim_end_matches('/')),
                None => format!("{}/releases/download/v{}/{name}", self.repo, v.text),
            }
        }
    }

    /// How the files are fetched: the latest release's version, and a file saved.
    pub trait Fetch {
        fn latest(&self, repo: &str) -> Result<String, String>;
        fn save(&self, url: &str, to: &Path) -> Result<(), String>;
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
                _ => Err(format!("{} is not an https address: glyd update fetches over https alone (or from a folder, file:///DIR)", net::shown(url))),
            }
        }

        fn call(&self, c: &net::Client, url: &str) -> Result<ureq::http::Response<ureq::Body>, String> {
            self.allowed(url)?;
            let via = c.route(url)?;
            c.agent(via.as_ref()).get(url).call().map_err(|e| format!("{}: {}", net::shown(url), net::why(&e, url, via.as_ref())))
        }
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

        fn save(&self, url: &str, to: &Path) -> Result<(), String> {
            let part = to.with_extension("part");
            let wrote = if let Some(p) = url.strip_prefix("file://") {
                // (file:///C:/dir on Windows is the folder C:/dir)
                let p = if cfg!(windows) && p.as_bytes().get(2) == Some(&b':') { &p[1..] } else { p };
                std::fs::copy(p, &part).map(|_| ()).map_err(|e| format!("{p}: {e}"))
            } else {
                let r = self.call(&self.files, url)?;
                let mut body = r.into_body().into_reader();
                let mut f = std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
                std::io::copy(&mut body, &mut f).and_then(|_| f.flush()).map_err(|e| format!("{}: {e}", net::shown(url)))
            };
            wrote.and_then(|_| std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))).inspect_err(|_| {
                let _ = std::fs::remove_file(&part);
            })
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
    }

    /// Say a line of the update's progress.
    fn say(s: &str) {
        println!("==> {s}");
    }

    /// A folder of the update's own beside the install, removed when the update ends however it ends.
    struct Work(PathBuf);

    impl Drop for Work {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The asked-for update of the install `m` (install.sh's or install.ps1's), at `installed`: Ok(the exit status).
    pub fn update(
        m: &Method,
        installed: &Version,
        to: Option<&Version>,
        check: bool,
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
        let folder = src.mirror.as_deref().is_some_and(|u| u.starts_with("file://"));
        if let Some(why) = set.offline {
            if !(folder && to.is_some()) {
                return Err(format!(
                    "{why} is set, so nothing is asked of the network: glyd update cannot look up or download a release. Without it, run glyd update again; with no \
                     network at all, put the release's files in a folder and run GLYD_RELEASE_URL=file:///DIR glyd update VERSION."
                ));
            }
        }
        let how = if matches!(m, Method::Windows { .. }) { "install.ps1" } else { "install.sh" };
        say(&format!("Installed: glyd {} ({how}, {})", installed.text, dir.display()));
        let target = match to {
            Some(v) => {
                say(&format!("Asked for: glyd {}", v.text));
                v.clone()
            }
            None => {
                if src.mirror.is_some() {
                    return Err("GLYD_RELEASE_URL names one release's files, not the latest: name the version (glyd update VERSION)".to_string());
                }
                let t = fetch.latest(&src.repo)?;
                let v = Version::parse(&t).ok_or_else(|| format!("the latest release's tag, {t}, is not a version"))?;
                say(&format!("Newest release: glyd {}", v.text));
                v
            }
        };
        if check {
            let s = match target.cmp(installed) {
                Ordering::Greater => format!("glyd update moves this install to {} (nothing was changed)", target.text),
                Ordering::Equal => "this install is that release already".to_string(),
                Ordering::Less if to.is_some() => format!("glyd update {} moves this install back to it (nothing was changed)", target.text),
                Ordering::Less => "this install is newer than the latest release".to_string(),
            };
            say(&s);
            return Ok(0);
        }
        if target == *installed {
            say(&format!("glyd {} is installed already: nothing to do", target.text));
            return Ok(0);
        }
        if to.is_none() && target < *installed {
            say("this install is newer than the latest release: nothing to do (glyd update VERSION moves it to a release)");
            return Ok(0);
        }
        let floor = Version::parse(SIGNED_FROM).expect("a version");
        if target < floor {
            return Err(format!(
                "glyd update moves to releases from {SIGNED_FROM} on (signed, with SHA256SUMS); for glyd {}: curl -LsSf https://getglyd.com/install.sh | GLYD_VERSION={} sh",
                target.text, target.text
            ));
        }
        let files = assets(&target, os, arch, engine)?;
        let parent = dir.parent().ok_or_else(|| format!("{} has no parent folder", dir.display()))?;
        let base = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let work = Work(parent.join(format!(".{base}.update")));
        let _ = std::fs::remove_dir_all(&work.0);
        std::fs::create_dir_all(&work.0).map_err(|e| format!("could not make {}: {e}", work.0.display()))?;
        let w = &work.0;
        // each file: downloaded, its sha256 against the release's list of sums, its signature
        let mut sums: Vec<(&str, String)> = Vec::new();
        for a in &files {
            if !sums.iter().any(|(n, _)| *n == a.sums) {
                let p = w.join(a.sums);
                fetch.save(&src.url(&target, a.sums), &p).map_err(|e| format!("could not download release {}'s {}: {e}", target.text, a.sums))?;
                sums.push((a.sums, std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?));
            }
            let list = &sums.iter().find(|(n, _)| *n == a.sums).expect("fetched above").1;
            let want = sum_of(list, &a.name).ok_or_else(|| format!("release {}'s {} does not list {}: nothing was changed", target.text, a.sums, a.name))?;
            say(&format!("Downloading {}", a.name));
            let file = w.join(&a.name);
            fetch.save(&src.url(&target, &a.name), &file).map_err(|e| format!("could not download {}: {e}", a.name))?;
            let got = sha256_file(&file)?;
            if got != want {
                return Err(format!(
                    "{} is not the file the release lists (its sha256 is {got}, {} says {want}): nothing was changed. Run glyd update again; if it happens again, tell the Glyd project.",
                    a.name, a.sums
                ));
            }
            say(&format!("{} checked against the release's {} (sha256)", a.name, a.sums));
            signature(fetch, src, &target, &file, a, set, w, (os, arch))?;
        }
        // the new build, laid out in full and started once, before anything of the install is changed
        let exe = if matches!(m, Method::Windows { .. }) { "glyd.exe" } else { "glyd" };
        let stage = w.join("new");
        std::fs::create_dir_all(&stage).map_err(|e| e.to_string())?;
        lay_out(w, &files, &stage, exe)?;
        let said =
            version_of(&stage.join(exe)).ok_or_else(|| format!("the new glyd does not start on this computer ({} --version): nothing was changed", exe))?;
        if said != target {
            return Err(format!("the release's glyd says it is {}, not {}: nothing was changed", said.text, target.text));
        }
        if matches!(m, Method::Windows { .. }) {
            swap_files(&dir, &stage)?;
        } else {
            swap_dir(&dir, &stage)?;
        }
        say(&format!("glyd {} is installed in {} (it was {})", target.text, dir.display(), installed.text));
        if engine && os == "linux" {
            restart_service();
        }
        if target < *installed {
            say(&format!("To go forward again: glyd update, where glyd {} has it (a release before glyd update came has not: {INSTALL_SH})", target.text));
        } else {
            say(&format!("To go back: glyd update {}", installed.text));
        }
        Ok(0)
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
                "release {} has no signature for {} ({e}), so it is not installed. If you trust where it comes from, GLYD_SKIP_VERIFY=1 installs it anyway.",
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
    /// GPU libraries an earlier bundle had.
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
            if a.sums == "SHA256SUMS" {
                for f in ["glyd", "glyd-store", "LICENSE"] {
                    copy(&need(f)?, &stage.join(f))?;
                }
                continue;
            }
            copy(&need(exe)?, &stage.join(exe))?;
            copy(&need("LICENSE")?, &stage.join("LICENSE-engine"))?;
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
        for f in ["glyd", "glyd-store"] {
            use std::os::unix::fs::PermissionsExt;
            if stage.join(f).is_file() {
                std::fs::set_permissions(stage.join(f), std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// The version a glyd program says it is (`glyd --version`'s first line).
    pub fn version_of(exe: &Path) -> Option<Version> {
        let out = Command::new(exe).arg("--version").output().ok().filter(|o| o.status.success())?;
        let line = String::from_utf8_lossy(&out.stdout).lines().next()?.to_string();
        Version::parse(line.strip_prefix("glyd ")?.split_whitespace().next()?)
    }

    /// install.sh's swap: the install's folder `dir` moved aside, `stage` put in its place, the old folder removed; where the second move fails the first is undone.
    pub fn swap_dir(dir: &Path, stage: &Path) -> Result<(), String> {
        let old = dir.with_file_name(format!("{}.old", dir.file_name().unwrap_or_default().to_string_lossy()));
        let _ = std::fs::remove_dir_all(&old);
        std::fs::rename(dir, &old).map_err(|e| format!("could not move {} aside: {e}: nothing was changed", dir.display()))?;
        if let Err(e) = std::fs::rename(stage, dir) {
            let _ = std::fs::rename(&old, dir);
            return Err(format!("could not put the new build in {}: {e}: the install is as it was", dir.display()));
        }
        let _ = std::fs::remove_dir_all(&old);
        Ok(())
    }

    /// install.ps1's swap, file by file in `dir` (Windows does not let a running program's file be replaced, nor its folder moved, but lets it be renamed):
    /// each file of `stage` is put in place with the one it replaces renamed `NAME.old` first; where one fails, those done are undone. The GPU libraries the
    /// new build has none of are removed, and the `.old` files are removed where they can be (a running glyd.exe's, at the next update).
    pub fn swap_files(dir: &Path, stage: &Path) -> Result<(), String> {
        let mut names: Vec<String> =
            std::fs::read_dir(stage).map_err(|e| e.to_string())?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        let mut done: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
        let undo = |done: &[(PathBuf, Option<PathBuf>)]| {
            for (dest, old) in done.iter().rev() {
                let _ = std::fs::remove_file(dest);
                if let Some(o) = old {
                    let _ = std::fs::rename(o, dest);
                }
            }
        };
        for n in &names {
            let (dest, old) = (dir.join(n), dir.join(format!("{n}.old")));
            let _ = std::fs::remove_file(&old);
            let moved = if dest.exists() {
                if let Err(e) = std::fs::rename(&dest, &old) {
                    undo(&done);
                    return Err(format!("could not move {} aside: {e}: the install is as it was", dest.display()));
                }
                Some(old)
            } else {
                None
            };
            if let Err(e) = std::fs::copy(stage.join(n), &dest) {
                done.push((dest.clone(), moved));
                undo(&done);
                return Err(format!("could not write {}: {e}: the install is as it was", dest.display()));
            }
            done.push((dest, moved));
        }
        for lib in ["libglyd_gpu_cuda13.dll", "libglyd_gpu_cuda12.dll"] {
            if !names.iter().any(|n| n == lib) {
                let _ = std::fs::remove_file(dir.join(lib));
            }
        }
        for (_, old) in &done {
            if let Some(o) = old {
                let _ = std::fs::remove_file(o);
            }
        }
        Ok(())
    }

    /// The background service (a user unit of this account, where install.sh set it up) runs the old build until it starts again: restarted where it is running.
    fn restart_service() {
        let Some(cfg) = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".config")))
        else {
            return;
        };
        if !cfg.join("systemd/user/glyd.service").is_file() {
            return;
        }
        match Command::new("systemctl").args(["--user", "try-restart", "glyd.service"]).status() {
            Ok(s) if s.success() => say("The background service runs the new build (systemctl --user try-restart glyd.service)"),
            _ => eprintln!("glyd update: the background service could not be restarted: it runs the old build until systemctl --user restart glyd.service"),
        }
    }

    /// `glyd update`'s words after the command: Ok(the version named, --check, --offline).
    pub fn parse_args(args: &[String]) -> Result<(Option<Version>, bool, bool), String> {
        let (mut to, mut check, mut offline) = (None, false, false);
        for a in args {
            match a.as_str() {
                "--check" => check = true,
                "--offline" => offline = true,
                f if f.starts_with('-') => return Err(format!("{f} is not a flag of glyd update (glyd help update lists them)")),
                v if to.is_none() => to = Some(Version::parse(v).ok_or_else(|| format!("{v} is not a release's version (as 0.36.2)"))?),
                v => return Err(format!("one version at most: {v} is a second")),
            }
        }
        Ok((to, check, offline))
    }

    /// `glyd update ...` of this process: the exit status.
    pub fn main(args: &[String]) -> i32 {
        let (to, check, offline) = match parse_args(args) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("glyd update: {e}");
                return 1;
            }
        };
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        // GLYD_UPDATE_DIR: the folder of an install to update in place of this program's own (an install's program before glyd update came, from a newer one)
        let (exe, installed) = match var("GLYD_UPDATE_DIR") {
            Some(d) => {
                let exe = Path::new(&d).join(if cfg!(windows) { "glyd.exe" } else { "glyd" });
                let exe = exe.canonicalize().unwrap_or(exe);
                match version_of(&exe) {
                    Some(v) => (exe, v),
                    None => {
                        eprintln!("glyd update: GLYD_UPDATE_DIR={d} holds no glyd that runs ({} --version)", exe.display());
                        return 1;
                    }
                }
            }
            None => {
                let exe = std::env::current_exe().ok().map(|p| p.canonicalize().unwrap_or(p)).unwrap_or_default();
                (exe, Version::parse(env!("CARGO_PKG_VERSION")).expect("this program's version"))
            }
        };
        let m = detect(&exe);
        if let Some(code) = not_ours(&m, &installed, to.as_ref(), check) {
            return code;
        }
        let set = Settings {
            skip_verify: var("GLYD_SKIP_VERIFY").as_deref() == Some("1"),
            identity: var("GLYD_VERIFY_IDENTITY"),
            mirror: var("GLYD_RELEASE_URL"),
            offline: net::offline_by(offline, &|k: &str| std::env::var(k).ok()),
        };
        let src = Source { repo: REPO.to_string(), mirror: set.mirror.clone() };
        match update(&m, &installed, to.as_ref(), check, &set, &Web::new(false), &src, (std::env::consts::OS, std::env::consts::ARCH)) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("glyd update: {e}");
                1
            }
        }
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
    let exe = std::env::current_exe().ok().map(|p| p.canonicalize().unwrap_or(p)).unwrap_or_default();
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

    #[cfg(feature = "update")]
    mod online {
        use super::super::*;
        use super::{v, Tmp};
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;

        /// A release server in this process: each path its status and body (`Location` for a 302's body).
        fn server(files: Vec<(String, u16, Vec<u8>)>) -> String {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            std::thread::spawn(move || {
                for s in l.incoming().flatten() {
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap();
                    loop {
                        let mut h = String::new();
                        if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                            break;
                        }
                    }
                    let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                    let mut s = s;
                    match files.iter().find(|f| f.0 == path) {
                        Some((_, 302, to)) => {
                            let _ =
                                write!(s, "HTTP/1.1 302 Found\r\nLocation: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", String::from_utf8_lossy(to));
                        }
                        Some((_, code, body)) => {
                            let _ = write!(s, "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                            let _ = s.write_all(body);
                        }
                        None => {
                            let _ = write!(s, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        }
                    }
                }
            });
            format!("http://{addr}")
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
            std::fs::write(d.join("glyd-store"), "#!/bin/sh\n").unwrap();
            std::fs::write(d.join("LICENSE"), "license").unwrap();
            let file = format!("{name}.tar.gz");
            assert!(std::process::Command::new("tar").arg("-czf").arg(w.join(&file)).arg("-C").arg(w).arg(&name).status().unwrap().success());
            (file.clone(), std::fs::read(w.join(&file)).unwrap())
        }

        #[cfg(unix)]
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
            let e = update(&m, &v("0.36.1"), None, false, &set, &Web::new(false), &src, ("macos", "aarch64")).unwrap_err();
            assert!(e.starts_with("GLYD_OFFLINE is set, so nothing is asked of the network"), "{e}");
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), true, &set, &Web::new(false), &src, ("macos", "aarch64")).unwrap_err();
            assert!(e.contains("nothing is asked of the network"), "{e}");
        }

        /// An install of install.sh's moved to the latest release and back to the one named, each file checked against the release's SHA256SUMS; a file the list
        /// does not match, a list that does not name it, and a release with no signature are refused and the install is as it was; --check changes nothing.
        #[cfg(unix)]
        #[test]
        fn an_install_moves_between_two_releases_and_back_and_a_bad_file_changes_nothing() {
            let t = Tmp::new("move");
            let w = t.0.join("release");
            std::fs::create_dir_all(&w).unwrap();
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
            assert_eq!(update(&m, &v("0.36.1"), None, true, &set, &web, &src, sys), Ok(0));
            assert_eq!(at(), "0.36.1", "--check changes nothing");
            assert_eq!(update(&m, &v("0.36.1"), None, false, &set, &web, &src, sys), Ok(0));
            assert_eq!(at(), "0.36.2");
            assert!(cli.join("glyd-store").is_file() && cli.join("LICENSE").is_file());
            assert_eq!(update(&m, &v("0.36.2"), Some(&v("0.36.1")), false, &set, &web, &src, sys), Ok(0));
            assert_eq!(at(), "0.36.1");
            assert_eq!(update(&m, &v("0.36.1"), Some(&v("0.36.1")), false, &set, &web, &src, sys), Ok(0), "the one installed: nothing to do");
            let leftovers: Vec<_> = std::fs::read_dir(cli.parent().unwrap()).unwrap().flatten().map(|e| e.file_name()).collect();
            assert_eq!(leftovers, ["cli"], "no work folder or old build is left");
            let e = update(&m, &v("0.36.1"), Some(&v("0.33.1")), false, &set, &web, &src, sys).unwrap_err();
            assert!(e.contains("from 0.34.0 on") && e.contains("GLYD_VERSION=0.33.1"), "{e}");

            // a file that is not the one the list names, a list that does not name it, an unsigned release: refused, and the install is as it was
            let bad = |sums_body: Vec<u8>| Source {
                repo: server(vec![
                    (format!("/releases/download/v0.36.2/{n2}"), 200, b2.clone()),
                    ("/releases/download/v0.36.2/SHA256SUMS".into(), 200, sums_body),
                ]),
                mirror: None,
            };
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), false, &set, &web, &bad(sums(&[(&n2, b"not it")])), sys).unwrap_err();
            assert!(e.contains("is not the file the release lists") && e.contains("nothing was changed"), "{e}");
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), false, &set, &web, &bad(sums(&[("other", b"x")])), sys).unwrap_err();
            assert!(e.contains("does not list glyd-v0.36.2-macos-arm64.tar.gz"), "{e}");
            let signed = Settings::default();
            let e = update(&m, &v("0.36.1"), Some(&v("0.36.2")), false, &signed, &web, &bad(sums(&[(&n2, &b2)])), sys).unwrap_err();
            assert!(e.contains("has no signature for") && e.contains("GLYD_SKIP_VERIFY=1"), "{e}");
            assert_eq!(at(), "0.36.1");
            let leftovers: Vec<_> = std::fs::read_dir(cli.parent().unwrap()).unwrap().flatten().map(|e| e.file_name()).collect();
            assert_eq!(leftovers, ["cli"]);

            // a folder of the release's files (GLYD_RELEASE_URL=file:///DIR), offline, with the version named
            std::fs::write(w.join("SHA256SUMS"), sums(&[(&n2, &b2)])).unwrap();
            let folder = Source { repo: "https://example.invalid".into(), mirror: Some(format!("file://{}", w.display())) };
            let off = Settings { skip_verify: true, offline: Some("GLYD_OFFLINE"), ..Settings::default() };
            assert_eq!(update(&m, &v("0.36.1"), Some(&v("0.36.2")), false, &off, &web, &folder, sys), Ok(0));
            assert_eq!(at(), "0.36.2");
        }

        /// install.ps1's swap, file by file: the files replaced, a GPU library the new build has none of removed, no `.old` left where none is running.
        #[test]
        fn the_windows_swap_replaces_file_by_file() {
            let t = Tmp::new("swap");
            let (dir, stage) = (t.0.join("Glyd"), t.0.join("new"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::create_dir_all(&stage).unwrap();
            for (f, s) in [("glyd.exe", "old"), ("glyd-engine.exe", "old"), ("libglyd_gpu_cuda13.dll", "old"), ("keep.txt", "mine")] {
                std::fs::write(dir.join(f), s).unwrap();
            }
            for f in ["glyd.exe", "glyd-engine.exe", "LICENSE-engine"] {
                std::fs::write(stage.join(f), "new").unwrap();
            }
            swap_files(&dir, &stage).unwrap();
            let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
            names.sort();
            assert_eq!(names, ["LICENSE-engine", "glyd-engine.exe", "glyd.exe", "keep.txt"]);
            assert_eq!(std::fs::read_to_string(dir.join("glyd.exe")).unwrap(), "new");
            assert_eq!(std::fs::read_to_string(dir.join("keep.txt")).unwrap(), "mine");
        }

        #[test]
        fn the_words_after_update_are_read() {
            let a = |w: &[&str]| parse_args(&w.iter().map(|s| s.to_string()).collect::<Vec<_>>());
            assert!(!a(&[]).unwrap().1);
            let (to, check, off) = a(&["0.36.1", "--check", "--offline"]).unwrap();
            assert_eq!((to.unwrap().text, check, off), ("0.36.1".to_string(), true, true));
            assert!(a(&["--force"]).unwrap_err().contains("--force is not a flag of glyd update"));
            assert!(a(&["latest"]).unwrap_err().contains("is not a release's version"));
            assert!(a(&["0.36.1", "0.36.2"]).unwrap_err().contains("one version at most"));
        }
    }
}
