//! The `glyd` program beside this one: what the icon does that is not the running service's to do (its start, its settings, an update) is a command of it.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const NAME: &str = if cfg!(windows) { "glyd.exe" } else { "glyd" };

/// `p` as it is typed: Windows' own calls take a canonical path's `\\?\C:\...`, and what is kept for later (a login's entry, a scheduled task) may not.
pub fn plain(p: &Path) -> PathBuf {
    let text = p.to_string_lossy();
    match text.strip_prefix("\\\\?\\") {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => rest.into(),
        _ => p.to_path_buf(),
    }
}

/// An update on Windows that was cut off as it put the new glyd.exe in place (`glyd update`) left none, or half of one, and the old one whole beside it: the icon, which starts at
/// login, puts that one back, and it updates again. `starts`: whether a program runs. An update that is at work (it holds the lock of its folder) is left alone.
fn mend(dir: &Path, starts: &dyn Fn(&Path) -> bool) {
    let (glyd, old) = (dir.join("glyd.exe"), dir.join("glyd.exe.old"));
    if !old.is_file() || glyd.is_file() && starts(&glyd) {
        return;
    }
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    let lock = std::fs::OpenOptions::new().read(true).write(true).open(dir.with_file_name(format!(".{name}.update")).join("lock"));
    if lock.is_ok_and(|f| matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock))) {
        return;
    }
    let _ = std::fs::remove_file(&glyd);
    let _ = std::fs::rename(&old, &glyd);
}

/// The `glyd` to run: the one beside this program (an install's folder has both), else the first on the PATH, else one where the installers put it (a program
/// started at login has a short PATH).
pub fn find() -> Option<PathBuf> {
    let beside = std::env::current_exe().ok().and_then(|e| e.canonicalize().ok()).and_then(|e| plain(&e).parent().map(Path::to_path_buf));
    if let Some(dir) = beside.as_deref().filter(|_| cfg!(windows)) {
        mend(dir, &|p| run(p, &["--version"]).is_ok());
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    let home = crate::client::home();
    beside
        .into_iter()
        .chain(std::env::split_paths(&path))
        .chain([home.join(".local/bin"), "/opt/homebrew/bin".into(), "/usr/local/bin".into(), "/home/linuxbrew/.linuxbrew/bin".into()])
        .map(|d| d.join(NAME))
        .find(|p| p.is_file())
}

/// A command with no console window of its own (Windows) and nothing of this program's input.
pub fn quiet(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut c = Command::new(program);
    c.stdin(Stdio::null());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
    c
}

/// `glyd WORDS...`: what it printed, or what it said of why not.
pub fn run(glyd: &Path, words: &[&str]) -> Result<String, String> {
    let out = quiet(glyd).args(words).output().map_err(|e| format!("{}: {e}", glyd.display()))?;
    if out.status.success() {
        return Ok(String::from_utf8_lossy(&out.stdout).trim().to_string());
    }
    let said = |b: &[u8]| String::from_utf8_lossy(b).trim().to_string();
    let why = Some(said(&out.stderr)).filter(|s| !s.is_empty()).unwrap_or_else(|| said(&out.stdout));
    Err(if why.is_empty() { format!("glyd {} failed", words.join(" ")) } else { why })
}

/// What the icon says when `glyd update` has ended with the words `said`: the last of them, and that the icon itself is the old one where the program that is
/// installed now (`now`: what its `--version` prints) is of another version than the icon's `own`.
pub fn updated(said: &str, now: Option<&str>, own: &str) -> String {
    let last = said.lines().last().unwrap_or("Glyd is updated").trim_start_matches("==> ").trim_end_matches('.');
    match now.and_then(|t| t.lines().next()?.strip_prefix("glyd ")?.split_whitespace().next()) {
        Some(v) if v != own => format!("{last}. This icon is the old one until it is quit and shown again (glyd tray)"),
        _ => last.to_string(),
    }
}

pub fn json(glyd: &Path, words: &[&str]) -> Option<serde_json::Value> {
    serde_json::from_str(&run(glyd, words).ok()?).ok()
}

/// A program started and left to itself (a browser, an editor).
fn start(c: &mut Command) -> Result<(), String> {
    c.stdout(Stdio::null()).stderr(Stdio::null());
    let mut child = c.spawn().map_err(|e| format!("{}: {e}", c.get_program().to_string_lossy()))?;
    // (waited for by a thread, so that none is left a zombie)
    std::thread::spawn(move || child.wait());
    Ok(())
}

/// The page at `url` in the user's browser. `url` is one this program made: this computer's own address, and a name in percent-encoding.
pub fn browse(url: &str) -> Result<(), String> {
    if cfg!(windows) {
        start(quiet("rundll32").args(["url.dll,FileProtocolHandler", url]))
    } else {
        start(quiet(if cfg!(target_os = "macos") { "open" } else { "xdg-open" }).arg(url))
    }
}

/// A text file in the user's editor.
pub fn edit(file: &Path) -> Result<(), String> {
    if cfg!(windows) {
        start(quiet("notepad").arg(file))
    } else if cfg!(target_os = "macos") {
        start(quiet("open").arg("-t").arg(file))
    } else {
        start(quiet("xdg-open").arg(file))
    }
}

/// The text on the clipboard, by the system's own command for it.
pub fn clipboard() -> Result<String, String> {
    let ways: &[&[&str]] = if cfg!(windows) {
        &[&["powershell", "-NoProfile", "-NonInteractive", "-Command", "Get-Clipboard"]]
    } else if cfg!(target_os = "macos") {
        &[&["pbpaste"]]
    } else {
        &[&["wl-paste", "--no-newline"], &["xclip", "-selection", "clipboard", "-o"], &["xsel", "--clipboard", "--output"]]
    };
    for way in ways {
        if let Ok(o) = quiet(way[0]).args(&way[1..]).stderr(Stdio::null()).output() {
            if o.status.success() {
                return Ok(String::from_utf8_lossy(&o.stdout).into_owned());
            }
        }
    }
    Err("the clipboard could not be read (on Linux: wl-clipboard, xclip or xsel reads it)".into())
}

/// The model a copied text names: `NAME[:SIZE][:LEVEL]`, `ORG/NAME`, or a model's page on Hugging Face.
pub fn model_in(text: &str) -> Option<String> {
    let t = text.trim();
    let t = t.strip_prefix("glyd pull ").unwrap_or(t);
    let t = ["https://huggingface.co/", "https://hf.co/", "huggingface.co/", "hf.co/"].iter().find_map(|p| t.strip_prefix(p)).unwrap_or(t);
    let t = t.trim().trim_end_matches('/');
    let word = |w: &str| w.starts_with(|c: char| c.is_ascii_alphanumeric()) && w.chars().all(|c| c.is_ascii_alphanumeric() || ".-_:".contains(c));
    (t.len() <= 120 && t.matches('/').count() <= 1 && t.split('/').all(word)).then(|| t.to_string())
}

/// `s` as a value in an address's query.
pub fn percent(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The icon says that it is the old one after an update that put another version in place, and not where nothing was newer.
    /// What a cut-off update left is put right: no glyd.exe, or one that does not start, gives way to the old one beside it; one that starts stays, and so does all while an update is at work.
    #[test]
    fn what_a_cut_off_update_left_is_put_right() {
        let t = std::env::temp_dir().join(format!("glyd-tray-mend-{}", std::process::id()));
        let (dir, lock) = (t.join("Glyd"), t.join(".Glyd.update"));
        let starts = |p: &Path| std::fs::read_to_string(p).is_ok_and(|s| s != "half");
        for (now, old, held, then) in [
            (None, Some("old"), false, Some("old")),
            (Some("half"), Some("old"), false, Some("old")),
            (Some("new"), Some("old"), false, Some("new")),
            (Some("half"), None, false, Some("half")),
            (None, Some("old"), true, None),
        ] {
            let _ = std::fs::remove_dir_all(&t);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::create_dir_all(&lock).unwrap();
            let f = std::fs::File::create(lock.join("lock")).unwrap();
            if held {
                f.lock().unwrap();
            }
            now.iter().for_each(|s| std::fs::write(dir.join("glyd.exe"), s).unwrap());
            old.iter().for_each(|s| std::fs::write(dir.join("glyd.exe.old"), s).unwrap());
            mend(&dir, &starts);
            assert_eq!(std::fs::read_to_string(dir.join("glyd.exe")).ok().as_deref(), then, "{now:?} {old:?} {held}");
        }
        std::fs::remove_dir_all(&t).unwrap();
    }

    #[test]
    fn the_icon_is_said_to_be_the_old_one_only_after_another_version_came() {
        let said = "==> glyd 0.44.0 is installed in /x (it was 0.43.0)\n==> To go back: glyd update 0.43.0";
        assert_eq!(
            updated(said, Some("glyd 0.44.0\nengine 0.44.0"), "0.43.0"),
            "To go back: glyd update 0.43.0. This icon is the old one until it is quit and shown again (glyd tray)"
        );
        assert_eq!(updated("==> glyd 0.43.0 is the latest release.", Some("glyd 0.43.0"), "0.43.0"), "glyd 0.43.0 is the latest release");
        assert_eq!(updated("", None, "0.43.0"), "Glyd is updated");
    }

    #[test]
    fn a_canonical_path_of_windows_is_written_as_it_is_typed() {
        for (p, want) in [
            (r"\\?\C:\Users\a b\glyd-tray.exe", r"C:\Users\a b\glyd-tray.exe"),
            (r"\\?\UNC\there\x\glyd-tray.exe", r"\\?\UNC\there\x\glyd-tray.exe"),
            ("/home/a/glyd-tray", "/home/a/glyd-tray"),
        ] {
            assert_eq!(plain(Path::new(p)), Path::new(want));
        }
    }

    #[test]
    fn a_copied_text_is_taken_for_a_model_only_where_it_names_one() {
        for (t, want) in [
            ("granite4.2:3b\n", "granite4.2:3b"),
            (" ibm-granite/granite-4.2-3b ", "ibm-granite/granite-4.2-3b"),
            ("https://huggingface.co/ibm-granite/granite-4.2-3b/", "ibm-granite/granite-4.2-3b"),
            ("glyd pull qwen3.8", "qwen3.8"),
        ] {
            assert_eq!(model_in(t).as_deref(), Some(want));
        }
        for t in ["", "two words", "../x", "/etc/passwd", "https://example.com/a", "a/b/c", "-rf", "a/-b", "x;y", "a\nb"] {
            assert_eq!(model_in(t), None, "{t:?}");
        }
        assert_eq!(percent("org/a b:3b&x"), "org%2Fa%20b%3A3b%26x");
    }
}
