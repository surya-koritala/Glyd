//! Glyd's settings on the page: the word that this page's own part of Glyd asks for them with, and what no plugin of the page asks for. Our own file, not OpenCode's.

use std::sync::OnceLock;

/// The rpc of Glyd's settings.
const SETTINGS: &str = "glyd-settings";

static WORD: OnceLock<String> = OnceLock::new();

/// Keeps the word that the server put into the page, the first one that comes.
pub fn keep(word: String) {
    if !word.is_empty() {
        let _ = WORD.set(word);
    }
}

/// The word, where the page came with one.
pub fn word() -> Option<&'static str> {
    WORD.get().map(String::as_str)
}

/// Whether `path`, a plugin's, leads to Glyd's settings, as a browser or a server may read it: with `%72` for a letter, with a tab or a new line in it, which a browser
/// takes out, or with `\` for `/`. (The server asks for the word besides: this is a second fence.)
pub fn is_apart(path: &str) -> bool {
    let mut path = path.to_string();
    // (read again until nothing changes: `%2572` is `%72` is `r`)
    loop {
        let read = decoded(&path);
        if read == path {
            break;
        }
        path = read;
    }
    path.split(['/', '\\', '?', '#', '&', '=', ':']).any(|part| part.trim().eq_ignore_ascii_case(SETTINGS))
}

/// `text` without its control characters, each `%XX` of it as what it stands for.
fn decoded(text: &str) -> String {
    let b: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_control()).collect();
    let digit = |at: usize| b.get(at).and_then(|d| (*d as char).to_digit(16));
    let (mut out, mut at) = (Vec::with_capacity(b.len()), 0);
    while at < b.len() {
        match (b[at], digit(at + 1), digit(at + 2)) {
            (b'%', Some(hi), Some(lo)) => {
                out.push((hi * 16 + lo) as u8);
                at += 3;
            }
            (other, ..) => {
                out.push(other);
                at += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_to_glyds_settings_is_told_however_it_is_written() {
        for path in [
            "/api/rpc/glyd-settings/save",
            "/api/%72pc/glyd-settings/save",
            "/api/rpc/glyd%2dsettings/save",
            "/api/rpc/%2567lyd-settings/save",
            "/api/rpc/glyd-\tsettings/save",
            "/api/r\npc/glyd-set\r\ntings/save",
            "/api/rpc\\glyd-settings\\save",
            "/api/x/../rpc/GLYD-settings/show",
            "local:/api/rpc/glyd-settings?x=1",
            "http://127.0.0.1:1/api/rpc/glyd%2Dsettings/save",
            " glyd-settings ",
        ] {
            assert!(is_apart(path), "{path:?}");
        }
        for path in ["/api/rpc/glyd/models", "/api/session/a%2Fb/command", "/api/rpc/my-glyd-settings/x", "/api/config?directory=%2Fhome%2Fme", "", "%", "/a%zz"] {
            assert!(!is_apart(path), "{path:?}");
        }
    }

    #[test]
    fn the_first_word_is_kept() {
        keep(String::new());
        assert_eq!(word(), None);
        keep("one".into());
        keep("two".into());
        assert_eq!(word(), Some("one"));
    }
}
