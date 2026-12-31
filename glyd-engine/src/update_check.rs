//! The notice that a newer release is out (#250): `glyd run` and `glyd serve` look at the latest release when they start, at most once a day, and say in one line
//! on the standard error where there is one. It asks one thing, where `releases/latest` of the repository sends (the page of the newest release, whose
//! address ends in its tag): no API and no token, and nothing about this computer is sent but what any request carries.
//!
//! It is off with `GLYD_NO_UPDATE_CHECK=1` or `update_check = false` in the config file's `[global]` (docs/config.md), and it is never made where nothing may
//! be asked of the network (`--offline`, GLYD_OFFLINE, HF_HUB_OFFLINE, which the service sets for the servers it starts), nor in a CI job (`CI` is set). It never holds
//! a start up for more than two seconds, and whatever goes wrong with it (no network, a page that is not as expected, a stamp that cannot be written) is not
//! said. Where a newer release is out and this glyd is install.sh's or install.ps1's, `glyd update --download` is started in the background
//! (src/bin/glyd/update.rs): the release is downloaded and checked into a staging folder beside the install, going on from where a download that was cut off
//! stopped, and nothing of the install changes; `glyd update` puts it in place, and `glyd ps` says it is staged. `GLYD_NO_UPDATE_DOWNLOAD=1` keeps the notice
//! and stops the download. A package manager's glyd is told the command of its manager by `glyd update`.

use crate::args::Args;
use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Where the newest release is: the address it sends to ends in `/releases/tag/vX.Y.Z`.
const LATEST: &str = "https://github.com/surya-koritala/Glyd/releases/latest";

/// How long the look may take, all of it.
const BOUND: Duration = Duration::from_secs(2);

/// The words `GLYD_NO_UPDATE_CHECK` and `CI` may hold to say no.
const NO: [&str; 5] = ["", "0", "false", "no", "off"];

/// Whether a variable is set to something: a value that is empty, `0`, `false`, `no` or `off` (in any case) is not.
fn set(env: &dyn Fn(&str) -> Option<String>, name: &str) -> bool {
    env(name).is_some_and(|v| !NO.contains(&v.trim().to_ascii_lowercase().as_str()))
}

/// Why no look is taken at all, where there is a reason the environment gives: switched off, a CI job, or no network asked for.
pub fn reason_not(env: &dyn Fn(&str) -> Option<String>, offline: Option<&str>) -> Option<&'static str> {
    if set(env, "GLYD_NO_UPDATE_CHECK") {
        Some("GLYD_NO_UPDATE_CHECK is set")
    } else if set(env, "CI") {
        Some("this is a CI job (CI is set)")
    } else if offline.is_some() {
        Some("nothing may be asked of the network")
    } else {
        None
    }
}

/// A release's version as three numbers, and whether it is a pre-release (`0.37.0rc1`, `0.37.0-rc.1`).
fn parse(v: &str) -> Option<([u64; 3], bool)> {
    let t = v.trim().trim_start_matches('v');
    let end = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
    let parts: Vec<&str> = t[..end].split('.').collect();
    if parts.len() != 3 || parts.iter().any(|p| p.is_empty()) {
        return None;
    }
    let mut n = [0u64; 3];
    for (x, p) in n.iter_mut().zip(&parts) {
        *x = p.parse().ok()?;
    }
    Some((n, end < t.len()))
}

/// Whether `latest` is a later release than `installed`: by the three numbers, and a pre-release before its own release. A version that is no version is not later.
pub fn newer(latest: &str, installed: &str) -> bool {
    let (Some((l, lpre)), Some((i, ipre))) = (parse(latest), parse(installed)) else { return false };
    match l.cmp(&i) {
        Ordering::Greater => true,
        Ordering::Equal => ipre && !lpre,
        Ordering::Less => false,
    }
}

/// The tag a release page's address ends in, as a version (`.../releases/tag/v0.38.0`: `0.38.0`).
pub fn tag_of(location: &str) -> Option<String> {
    let tag = location.rsplit_once("/releases/tag/")?.1.trim_end_matches('/');
    parse(tag).map(|_| tag.trim_start_matches('v').to_string())
}

/// The latest release of `url`'s repository, by where its address sends, in at most `bound`: the answer is read on a thread of its own and left behind where it is
/// not in time (the whole look is bounded, the name lookup and the connection too).
pub fn latest(url: &str, bound: Duration) -> Option<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    let url = url.to_string();
    std::thread::spawn(move || {
        let client = crate::net::Client::new(move |b| b.timeout_global(Some(bound)).max_redirects(0));
        let found = client.get(&url).ok().and_then(|r| r.call().ok()).and_then(|r| tag_of(r.headers().get("location")?.to_str().ok()?));
        let _ = tx.send(found);
    });
    rx.recv_timeout(bound).ok().flatten()
}

/// The newer release, where a notice is due: `Some(its version)` when no reason of the environment stops the look (`reason_not`), the config file does not (`config_off`, read
/// only here), the last look was a day ago or more (`stamp`: the seconds of the last, in the file at `stamp_path`, written before this one is taken: tried, hit or miss,
/// not again for a day), and `look` finds a release later than `installed`. `look` is not called otherwise.
pub fn check(
    env: &dyn Fn(&str) -> Option<String>,
    offline: Option<&str>,
    config_off: &dyn Fn() -> bool,
    stamp_path: &Path,
    now: u64,
    installed: &str,
    look: &dyn Fn() -> Option<String>,
) -> Option<String> {
    if reason_not(env, offline).is_some() || !crate::models::refresh_due(std::fs::read_to_string(stamp_path).ok().as_deref(), now, false) || config_off() {
        return None;
    }
    if let Some(d) = stamp_path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let _ = std::fs::write(stamp_path, now.to_string());
    look().filter(|l| newer(l, installed))
}

/// The notice of release `latest` (this program is `installed`), in a line; where the release is being downloaded in the background, it says so.
pub fn line(latest: &str, installed: &str, downloading: bool) -> String {
    let what = if downloading {
        "it is downloaded and checked in the background (GLYD_NO_UPDATE_DOWNLOAD=1 stops that), and glyd update puts it in place in one step"
    } else {
        "glyd update moves to it"
    };
    format!("glyd {latest} is out (this is {installed}): {what}. To stop looking: GLYD_NO_UPDATE_CHECK=1, or update_check = false in the config file.")
}

/// The folder this program is installed in, where install.sh or install.ps1 installed it (as `glyd update` finds it, src/bin/glyd/update.rs `detect`: `glyd`
/// in the `cli` folder of a `glyd` folder, or `glyd.exe` with LICENSE-engine beside it): the folder `glyd update` replaces, beside which it stages a release.
pub fn install_dir(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let script = name(exe) == "glyd" && name(dir) == "cli" && dir.parent().is_some_and(|g| name(g) == "glyd");
    let windows = name(exe) == "glyd.exe" && dir.join("LICENSE-engine").is_file();
    (script || windows).then(|| dir.to_path_buf())
}

/// The release `glyd update --download` staged beside the install `dir`, ready to be put in place: the version in the file `staged` of the folder `.NAME.update`
/// beside it, whose new folder holds the program `exe` (src/bin/glyd/update.rs, `staging_of` and `staged`).
pub fn staged_in(dir: &Path, exe: &str) -> Option<String> {
    let w = dir.with_file_name(format!(".{}.update", dir.file_name()?.to_string_lossy()));
    let v = std::fs::read_to_string(w.join("staged")).ok()?.trim().to_string();
    (parse(&v).is_some() && w.join(format!("v{v}")).join("new").join(exe).is_file()).then_some(v)
}

/// This program's path, its links resolved.
fn this_program() -> Option<PathBuf> {
    std::env::current_exe().ok().map(|p| p.canonicalize().unwrap_or(p))
}

/// The release later than this program that is staged beside its install.
pub fn staged() -> Option<String> {
    let exe = this_program()?;
    staged_in(&install_dir(&exe)?, &exe.file_name()?.to_string_lossy()).filter(|v| newer(v, env!("CARGO_PKG_VERSION")))
}

/// The line `glyd ps` says where a release later than this program is staged beside its install.
pub fn staged_line() -> Option<String> {
    let (v, this) = (staged()?, env!("CARGO_PKG_VERSION"));
    Some(format!("An update is staged: glyd {v} is downloaded and checked (this is {this}); glyd update puts it in place, in one step."))
}

/// `glyd update --download LATEST` started in the background, where this program is an install of install.sh's or install.ps1's (a package manager's glyd is
/// updated by its manager), that release is not staged already, and GLYD_NO_UPDATE_DOWNLOAD is not set: the release is downloaded and checked into the
/// staging folder beside the install (a download that was cut off goes on from where it stopped), its words in `update.log` of the cache folder, and nothing
/// of the install changes; it goes on when this program ends. Whether it was started.
fn download_in_background(latest: &str, env: &dyn Fn(&str) -> Option<String>) -> bool {
    if set(env, "GLYD_NO_UPDATE_DOWNLOAD") {
        return false;
    }
    let Some(exe) = this_program() else { return false };
    let Some(dir) = install_dir(&exe) else { return false };
    if staged_in(&dir, &exe.file_name().unwrap_or_default().to_string_lossy()).as_deref() == Some(latest) {
        return false;
    }
    let log = crate::store::cache_root().join("update.log");
    if let Some(d) = log.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let Ok(out) = std::fs::File::create(&log) else { return false };
    let Ok(err) = out.try_clone() else { return false };
    let mut c = std::process::Command::new(&exe);
    c.args(["update", "--download", latest]).stdin(std::process::Stdio::null()).stdout(out).stderr(err);
    // (a process group of its own: the terminal's Ctrl-C and hang-up are this program's, not the download's)
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        c.process_group(0);
    }
    // (DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP: no console, and not the console's Ctrl-C)
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0000_0008 | 0x0000_0200);
    }
    match c.spawn() {
        Ok(mut child) => {
            // (waited for on a thread of its own, so that it leaves nothing behind where it ends before this program does)
            std::thread::spawn(move || {
                let _ = child.wait();
            });
            true
        }
        Err(_) => false,
    }
}

/// The notice for `glyd run` and `glyd serve` of the arguments `a`, said on the standard error: the check with this computer's environment, config file, clock and cache.
pub fn notice(a: &Args) {
    let env = |k: &str| std::env::var(k).ok();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    // (the config file: the one named, else the default; one that does not read says nothing here: `serve` says so itself, and a look is not given up for it)
    let config_off = || crate::config::File::load(a, &env).is_ok_and(|f| f.update_check == Some(false));
    let stamp = crate::store::cache_root().join("update.checked");
    let found = check(&env, crate::net::offline(), &config_off, &stamp, now, env!("CARGO_PKG_VERSION"), &|| latest(LATEST, BOUND));
    if let Some(v) = found {
        let downloading = download_in_background(&v, &env);
        eprintln!("{}", line(&v, env!("CARGO_PKG_VERSION"), downloading));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::io::{Read, Write};

    fn env_of<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("glyd-update-check-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn a_release_is_later_by_its_numbers_and_a_pre_release_is_before_its_own() {
        assert!(newer("0.38.0", "0.37.0") && newer("0.37.1", "0.37.0") && newer("1.0.0", "0.99.9") && newer("0.37.10", "0.37.9"), "by numbers, not by text");
        assert!(!newer("0.37.0", "0.37.0") && !newer("0.36.2", "0.37.0") && !newer("0.37.0", "0.38.0"));
        assert!(newer("0.37.0", "0.37.0-rc.1") && newer("0.37.0", "0.37.0rc3"), "a pre-release is before its release");
        assert!(!newer("0.37.0", "0.37.1-rc.1") && !newer("0.37.0-rc.1", "0.37.0"));
        for bad in ["", "latest", "0.37", "0.37.x", "v", "1.2.3.4"] {
            assert!(!newer(bad, "0.37.0") && !newer("0.38.0", bad), "{bad:?} is no version");
        }
        assert_eq!(tag_of("https://github.com/surya-koritala/Glyd/releases/tag/v0.38.0").as_deref(), Some("0.38.0"));
        assert_eq!(tag_of("/surya-koritala/Glyd/releases/tag/v0.38.0/").as_deref(), Some("0.38.0"));
        assert_eq!(tag_of("https://github.com/surya-koritala/Glyd/releases"), None);
        assert_eq!(tag_of("https://github.com/surya-koritala/Glyd/releases/tag/nightly"), None);
    }

    #[test]
    fn the_environment_switches_the_look_off_and_never_in_ci_or_offline() {
        let no = |vars: &[(&str, &str)], offline| reason_not(&env_of(vars), offline);
        assert_eq!(no(&[], None), None, "on by default");
        assert!(no(&[("GLYD_NO_UPDATE_CHECK", "1")], None).is_some_and(|w| w.contains("GLYD_NO_UPDATE_CHECK")));
        assert!(no(&[("GLYD_NO_UPDATE_CHECK", "true")], None).is_some() && no(&[("GLYD_NO_UPDATE_CHECK", "yes")], None).is_some());
        // (a variable that says no is not a yes)
        for v in ["", "0", "false", "False", "no", "off"] {
            assert_eq!(no(&[("GLYD_NO_UPDATE_CHECK", v)], None), None, "GLYD_NO_UPDATE_CHECK={v:?}");
            assert_eq!(no(&[("CI", v)], None), None, "CI={v:?}");
        }
        assert!(no(&[("CI", "true")], None).is_some_and(|w| w.contains("CI")) && no(&[("CI", "1")], None).is_some());
        assert!(no(&[], Some("GLYD_OFFLINE")).is_some() && no(&[], Some("HF_HUB_OFFLINE")).is_some());
    }

    /// The look is made at most once a day, and the stamp is kept whether it found anything or not; it is never made for a reason of the environment or the
    /// config file; a later release is a line, the same or an earlier one is nothing, and a look that finds nothing says nothing.
    #[test]
    fn a_look_is_made_once_a_day_and_says_a_later_release_in_a_line_and_nothing_else() {
        let dir = scratch("day");
        let stamp = dir.join("cache").join("update.checked");
        let calls = Cell::new(0);
        let on = |latest: Option<&'static str>, now: u64, vars: &[(&str, &str)], offline: Option<&str>, config_off: bool| {
            check(&env_of(vars), offline, &|| config_off, &stamp, now, "0.37.0", &|| {
                calls.set(calls.get() + 1);
                latest.map(str::to_string)
            })
        };
        // never: switched off, a CI job, offline, the config file's no; nothing is asked and no stamp is kept
        for (vars, offline, config_off) in [
            (vec![("GLYD_NO_UPDATE_CHECK", "1")], None, false),
            (vec![("CI", "true")], None, false),
            (vec![], Some("GLYD_OFFLINE"), false),
            (vec![], Some("HF_HUB_OFFLINE"), false),
            (vec![], None, true),
        ] {
            assert_eq!(on(Some("0.38.0"), 1_000_000, &vars, offline, config_off), None, "{vars:?} {offline:?} {config_off}");
        }
        assert_eq!((calls.get(), stamp.exists()), (0, false), "nothing was asked, nothing kept");
        // a first look finds a later release: the line, once; the stamp is the time of the look
        let found = on(Some("0.38.0"), 1_000_000, &[], None, false).expect("a later release is a notice");
        let line = super::line(&found, "0.37.0", false);
        assert!(line.starts_with("glyd 0.38.0 is out (this is 0.37.0)") && line.contains("glyd update") && !line.contains('\n'), "{line}");
        assert!(line.contains("GLYD_NO_UPDATE_CHECK=1") && line.contains("update_check = false"), "it says how to stop it: {line}");
        assert_eq!((calls.get(), std::fs::read_to_string(&stamp).unwrap()), (1, "1000000".to_string()));
        // not again within the day, at the same release or a later look
        assert_eq!(on(Some("0.39.0"), 1_000_000 + 86_399, &[], None, false), None);
        assert_eq!(calls.get(), 1, "not asked again inside a day");
        // a day on: asked again, and the same release is no notice; the stamp moves
        assert_eq!(on(Some("0.37.0"), 1_000_000 + 86_400, &[], None, false), None);
        assert_eq!((calls.get(), std::fs::read_to_string(&stamp).unwrap()), (2, "1086400".to_string()));
        // a look that finds nothing (no network, a page that is not as expected) is silent, and is not repeated for a day: it is not a failure to say
        assert_eq!(on(None, 1_086_400 + 86_400, &[], None, false), None);
        assert_eq!((calls.get(), std::fs::read_to_string(&stamp).unwrap()), (3, "1172800".to_string()));
        assert_eq!(on(Some("0.38.0"), 1_172_800 + 100, &[], None, false), None);
        assert_eq!(calls.get(), 3);
        // an earlier release than this one's is no notice; a stamp that is not a number is no stamp
        assert_eq!(on(Some("0.36.2"), 1_172_800 + 86_400, &[], None, false), None);
        std::fs::write(&stamp, "yesterday").unwrap();
        assert!(on(Some("0.38.0"), 5, &[], None, false).is_some(), "an unreadable stamp is no stamp");
        // the config file is read only where a look would be made (a day later is the first such time again)
        let read = Cell::new(0);
        let _ = check(
            &env_of(&[]),
            None,
            &|| {
                read.set(read.get() + 1);
                false
            },
            &stamp,
            6,
            "0.37.0",
            &|| None,
        );
        assert_eq!(read.get(), 0, "the file is not read inside the day");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An install of install.sh's or install.ps1's is found by its layout, and the release staged beside it by the staging folder's `staged` file and the
    /// program in its new folder; the notice says the download where one was started; a program that is no installer's starts none.
    #[test]
    fn an_installers_folder_and_the_release_staged_beside_it_are_found() {
        let d = scratch("staged");
        let cli = d.join("share/glyd/cli");
        std::fs::create_dir_all(&cli).unwrap();
        assert_eq!(install_dir(&cli.join("glyd")), Some(cli.clone()));
        assert_eq!(install_dir(&d.join("target/release/glyd")), None);
        assert_eq!(install_dir(&d.join("share/glyd/bin/glyd")), None);
        let win = d.join("Glyd");
        std::fs::create_dir_all(&win).unwrap();
        assert_eq!(install_dir(&win.join("glyd.exe")), None, "no LICENSE-engine beside it: no installer's");
        std::fs::write(win.join("LICENSE-engine"), "").unwrap();
        assert_eq!(install_dir(&win.join("glyd.exe")), Some(win.clone()));
        let w = d.join("share/glyd/.cli.update");
        assert_eq!(staged_in(&cli, "glyd"), None);
        std::fs::create_dir_all(w.join("v0.40.0/new")).unwrap();
        std::fs::write(w.join("staged"), "0.40.0\n").unwrap();
        assert_eq!(staged_in(&cli, "glyd"), None, "no program in its new folder: not staged");
        std::fs::write(w.join("v0.40.0/new/glyd"), "").unwrap();
        assert_eq!(staged_in(&cli, "glyd").as_deref(), Some("0.40.0"));
        std::fs::write(w.join("staged"), "not a version").unwrap();
        assert_eq!(staged_in(&cli, "glyd"), None);
        let l = line("0.40.0", "0.39.0", true);
        assert!(l.starts_with("glyd 0.40.0 is out (this is 0.39.0): it is downloaded and checked in the background") && !l.contains('\n'), "{l}");
        assert!(l.contains("GLYD_NO_UPDATE_DOWNLOAD=1") && l.contains("glyd update puts it in place") && l.contains("GLYD_NO_UPDATE_CHECK=1"), "{l}");
        // (this test's program is no installer's: no download is started, nor where it is switched off)
        assert!(!download_in_background("0.40.0", &env_of(&[])));
        assert!(!download_in_background("0.40.0", &env_of(&[("GLYD_NO_UPDATE_DOWNLOAD", "1")])));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The release is found where `releases/latest` sends (a redirect to `.../releases/tag/vX.Y.Z`), and a server that does not answer, one that answers with
    /// no such redirect, and one that sends elsewhere give nothing, the first within the bound.
    #[test]
    fn the_latest_release_is_where_its_page_sends_and_a_look_is_bounded() {
        fn serve(reply: Option<String>) -> String {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://127.0.0.1:{}/surya-koritala/Glyd/releases/latest", l.local_addr().unwrap().port());
            std::thread::spawn(move || {
                for c in l.incoming().flatten() {
                    let mut c = c;
                    let mut buf = [0u8; 2048];
                    let _ = c.read(&mut buf);
                    match &reply {
                        Some(r) => {
                            let _ = c.write_all(r.as_bytes());
                        }
                        // (one that never answers: held open until the test ends)
                        None => std::thread::sleep(Duration::from_secs(30)),
                    }
                }
            });
            url
        }
        let sends = |to: &str| format!("HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let bound = Duration::from_secs(5);
        assert_eq!(latest(&serve(Some(sends("https://github.com/surya-koritala/Glyd/releases/tag/v0.38.0"))), bound).as_deref(), Some("0.38.0"));
        assert_eq!(latest(&serve(Some(sends("https://github.com/surya-koritala/Glyd/releases"))), bound), None, "it sends to no release");
        assert_eq!(latest(&serve(Some("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".to_string())), bound), None, "it sends nowhere");
        assert_eq!(latest(&serve(Some("HTTP/1.1 500 Oops\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string())), bound), None);
        assert_eq!(latest("http://127.0.0.1:1/releases/latest", bound), None, "nothing listens");
        let t0 = std::time::Instant::now();
        assert_eq!(latest(&serve(None), Duration::from_millis(400)), None);
        assert!(t0.elapsed() < Duration::from_secs(5), "a server that does not answer holds nothing up past the bound: {:?}", t0.elapsed());
    }
}
