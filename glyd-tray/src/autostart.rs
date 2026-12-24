//! The icon shown at login: a file (Linux, macOS) or a value of the account's own Run key (Windows), made and removed by the menu's tick alone.

#[cfg(not(windows))]
use crate::client::home;
#[cfg(not(windows))]
use std::path::PathBuf;

#[cfg(not(windows))]
fn file() -> PathBuf {
    if cfg!(target_os = "macos") {
        return home().join("Library/LaunchAgents/com.getglyd.tray.plist");
    }
    let config = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()).map_or_else(|| home().join(".config"), PathBuf::from);
    config.join("autostart/com.getglyd.tray.desktop")
}

/// The file's text for the program `exe`: a launch agent on macOS, else a desktop entry (freedesktop.org's autostart).
#[cfg(not(windows))]
fn text(exe: &str, mac: bool) -> String {
    if mac {
        let exe = exe.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        return format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n  <key>Label</key>\n  <string>com.getglyd.tray</string>\n  <key>ProgramArguments</key>\n  <array>\n    <string>{exe}</string>\n  </array>\n  <key>RunAtLoad</key>\n  <true/>\n  <key>LimitLoadToSessionType</key>\n  <string>Aqua</string>\n</dict>\n</plist>\n"
        );
    }
    // (a word of Exec= is quoted, with ", `, $ and \ escaped in it, and the whole value escaped once more as every string of the file; a % is doubled)
    let word: String = exe.chars().flat_map(|c| if "\"`$\\".contains(c) { vec!['\\', c] } else { vec![c] }).collect();
    let word = word.replace('\\', "\\\\").replace('%', "%%");
    format!("[Desktop Entry]\nType=Application\nName=Glyd\nComment=Glyd's icon: its models and its service\nExec=\"{word}\" --login\nTerminal=false\nX-GNOME-Autostart-enabled=true\n")
}

/// The program as it is found again after an update: its own path, as it was when the icon was started (`start`). Asked later, Linux names the file that runs,
/// which `glyd update` has replaced by then: `.../glyd-tray (deleted)`, a path that starts nothing at the next login.
fn exe() -> Result<String, String> {
    static AT_START: std::sync::OnceLock<Result<String, String>> = std::sync::OnceLock::new();
    AT_START
        .get_or_init(|| match std::env::current_exe() {
            Ok(e) => Ok(crate::glyd::plain(&e).to_string_lossy().into_owned()),
            Err(e) => Err(e.to_string()),
        })
        .clone()
}

/// The program's own path noted as the icon starts, before an update can replace the file.
pub fn start() {
    let _ = exe();
}

#[cfg(not(windows))]
pub fn on() -> bool {
    file().is_file()
}

#[cfg(not(windows))]
pub fn set(on: bool) -> Result<(), String> {
    let f = file();
    let said = |e: std::io::Error| format!("{}: {e}", f.display());
    if !on {
        return match std::fs::remove_file(&f) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(said(e)),
            _ => Ok(()),
        };
    }
    if let Some(d) = f.parent() {
        std::fs::create_dir_all(d).map_err(said)?;
    }
    std::fs::write(&f, text(&exe()?, cfg!(target_os = "macos"))).map_err(said)
}

#[cfg(windows)]
const KEY: &str = "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run";

#[cfg(windows)]
pub fn on() -> bool {
    crate::glyd::quiet("reg").args(["query", KEY, "/v", "GlydTray"]).output().is_ok_and(|o| o.status.success())
}

#[cfg(windows)]
pub fn set(on: bool) -> Result<(), String> {
    let command = format!("\"{}\"", exe()?);
    let words: Vec<&str> =
        if on { vec!["add", KEY, "/v", "GlydTray", "/t", "REG_SZ", "/d", &command, "/f"] } else { vec!["delete", KEY, "/v", "GlydTray", "/f"] };
    let out = crate::glyd::quiet("reg").args(&words).output().map_err(|e| format!("reg: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!("reg: {}", String::from_utf8_lossy(&out.stderr).trim()))
    }
}

#[cfg(all(test, not(windows)))]
mod tests {
    use super::*;

    #[test]
    fn the_programs_path_is_one_word_of_the_file_whatever_is_in_it() {
        let linux = text("/home/a b/50%/$x/\"q\"/glyd-tray", false);
        assert!(linux.contains("\nExec=\"/home/a b/50%%/\\\\$x/\\\\\"q\\\\\"/glyd-tray\" --login\n"), "{linux}");
        let mac = text("/Users/a & b/<x>/glyd-tray", true);
        assert!(mac.contains("<string>/Users/a &amp; b/&lt;x&gt;/glyd-tray</string>"), "{mac}");
    }
}
