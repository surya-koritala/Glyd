//! The records that Glyd writes into the folders it makes in its cache for a model given in another form: a GGUF's (`gguf-source.json`), a quantized checkpoint's (`quantized-source.json`), and, of a
//! checkpoint that is read as stored, where it lies (`quantized-native.json`).
//!
//! A record that names a place on this computer is read only in a folder that Glyd made in its cache (`made_here`), and the place only where it is written out in full (`place`). None of these files is
//! part of a model: none is downloaded with one, and none is taken along by a packed copy that names a place.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The records' names.
pub(crate) const NAMES: [&str; 3] = ["gguf-source.json", "quantized-source.json", NATIVE];

/// The record that names where a checkpoint lies.
pub(crate) const NATIVE: &str = "quantized-native.json";

/// Whether the file at `path`, a name in a repo or a folder, is one of them by its name.
pub(crate) fn is_one(path: &str) -> bool {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    NAMES.iter().any(|n| n.eq_ignore_ascii_case(name))
}

/// The folders this process made such folders in: the cache's own, or a check's.
static ROOTS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// This process makes such folders in `root`, which is there.
pub(crate) fn made_in(root: &Path) {
    let Ok(root) = root.canonicalize() else { return };
    let mut all = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    if !all.contains(&root) {
        all.push(root);
    }
}

/// The folder `dir` itself, links followed, where Glyd made it: it lies directly in the cache's folder `kind`, or in the folder of a Hub repo there (`models--ORG--NAME`). None: a record in it is not read.
pub(crate) fn made_here(dir: &Path, kinds: &[&str]) -> Option<PathBuf> {
    let cache = crate::store::cache_root();
    let made = ROOTS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let roots: Vec<PathBuf> = kinds.iter().filter_map(|k| cache.join(k).canonicalize().ok()).chain(made).collect();
    made_under(dir, &roots)
}

fn made_under(dir: &Path, roots: &[PathBuf]) -> Option<PathBuf> {
    // (a check's planted fault: any folder is taken)
    if crate::tune!("GLYD_ENGINE_RECORDS_ANYWHERE").is_some() {
        return dir.canonicalize().ok();
    }
    let dir = dir.canonicalize().ok()?;
    let parent = dir.parent()?;
    let of_a_repo = parent.file_name().is_some_and(|n| n.to_string_lossy().starts_with("models--"));
    let there = |p: &Path| roots.iter().any(|r| r == p);
    (there(parent) || of_a_repo && parent.parent().is_some_and(there)).then_some(dir)
}

/// The text of the record `name` in the folder `dir`, where Glyd made it: a file of its own there, not a link.
pub(crate) fn read(dir: &Path, kinds: &[&str], name: &str) -> Option<String> {
    let at = made_here(dir, kinds)?.join(name);
    std::fs::symlink_metadata(&at).ok().filter(|m| m.is_file())?;
    std::fs::read_to_string(at).ok()
}

/// The place `text` names, judged by its words before anything is asked of the file system: a whole path from the root of a disk of this computer, with no step up and no share or device in it.
pub(crate) fn place(text: &str) -> Option<PathBuf> {
    place_on(text, cfg!(windows)).then(|| PathBuf::from(text))
}

fn place_on(text: &str, windows: bool) -> bool {
    let rest = if windows {
        // (`C:\...`, as it is or as Windows writes a path in full: `\\?\C:\...`)
        let t = text.strip_prefix(r"\\?\").unwrap_or(text);
        match t.as_bytes() {
            [d, b':', b'\\' | b'/', ..] if d.is_ascii_alphabetic() => &t[3..],
            _ => return false,
        }
    } else {
        match text.strip_prefix('/') {
            Some(rest) => rest,
            None => return false,
        }
    };
    let step = |c: char| c == '/' || windows && c == '\\';
    let device = |s: &str| {
        let stem = s.split('.').next().unwrap_or(s).trim_end().to_ascii_uppercase();
        matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
            || (stem.starts_with("COM") || stem.starts_with("LPT")) && stem.chars().count() == 4 && stem.ends_with(|c: char| !c.is_ascii_alphabetic())
    };
    !rest.is_empty() && !text.contains('\0') && rest.split(step).all(|s| s != ".." && s != "." && !(windows && (s.contains(':') || device(s))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_is_written_out_in_full() {
        for (text, unix, windows) in [
            ("/home/me/models/m.gguf", true, false),
            ("/home/me/a..b/m.gguf", true, false),
            ("/home/me/../you/m.gguf", false, false),
            ("/home/me/./m.gguf", false, false),
            ("/", false, false),
            ("", false, false),
            ("m.gguf", false, false),
            ("../m.gguf", false, false),
            ("~/m.gguf", false, false),
            ("/home/me/m\0.gguf", false, false),
            (r"C:\Users\me\m.gguf", false, true),
            (r"\\?\C:\Users\me\m.gguf", false, true),
            (r"C:/Users/me/m.gguf", false, true),
            (r"C:m.gguf", false, false),
            (r"\Users\me\m.gguf", false, false),
            (r"C:\Users\..\m.gguf", false, false),
            (r"C:\Users/../m.gguf", false, false),
            (r"C:\Users\me\m.gguf:other", false, false),
            (r"C:\Users\me\nul.gguf", false, false),
            (r"C:\COM1", false, false),
            (r"\\server\share\m.gguf", false, false),
            (r"//server/share/m.gguf", true, false),
            (r"\\?\UNC\server\share\m.gguf", false, false),
            (r"\\.\PhysicalDrive0", false, false),
            (r"\\?\GLOBALROOT\Device\x", false, false),
        ] {
            assert_eq!((place_on(text, false), place_on(text, true)), (unix, windows), "{text:?}");
        }
    }

    /// A packed copy takes a model's other files along, and none of the records.
    #[test]
    fn no_record_is_taken_along() {
        let root = std::env::temp_dir().join(format!("glyd-records-copy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (from, to) = (root.join("from"), root.join("to"));
        std::fs::create_dir_all(from.join("inner")).unwrap();
        std::fs::create_dir_all(&to).unwrap();
        for f in NAMES.iter().copied().chain(["config.json", "inner/tokenizer.json", "inner/gguf-source.json"]) {
            std::fs::write(from.join(f), "{}").unwrap();
        }
        assert_eq!(crate::hb_pack::copy_files(&from, &to).unwrap(), 2);
        assert!(to.join("config.json").exists() && to.join("inner/tokenizer.json").exists() && !to.join("inner/gguf-source.json").exists());
        assert!(NAMES.iter().all(|n| !to.join(n).exists()));
        assert!(is_one("a/b/GGUF-Source.json") && is_one(r"a\gguf-source.json") && !is_one("my-gguf-source.json") && !is_one("config.json"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A record is read in a folder that lies where Glyd makes them, and in no other: not in a model's folder elsewhere, not deeper in the cache, not through a link in the cache to a folder elsewhere;
    /// through a link elsewhere to a folder of the cache's own it is that folder's. A record that is itself a link is none.
    #[test]
    fn a_record_is_read_only_in_a_folder_that_glyd_made() {
        let root = std::env::temp_dir().join(format!("glyd-records-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (made, else_) = (root.join("cache/quantized-native"), root.join("elsewhere"));
        for d in [made.join("m-0123"), made.join("models--org--m/0123"), made.join("m-0123/inner"), made.join("other/m"), else_.join("m-0123")] {
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(NATIVE), "{}").unwrap();
        }
        let roots = [made.canonicalize().unwrap()];
        let under = |d: PathBuf| made_under(&d, &roots);
        assert_eq!(under(made.join("m-0123")), made.join("m-0123").canonicalize().ok());
        assert!(under(made.join("models--org--m/0123")).is_some());
        for d in [made.join("m-0123/inner"), made.join("other/m"), else_.join("m-0123"), made.clone(), made.join("gone")] {
            assert_eq!(under(d.clone()), None, "{}", d.display());
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(else_.join("m-0123"), made.join("linked")).unwrap();
            std::os::unix::fs::symlink(made.join("m-0123"), else_.join("linked")).unwrap();
            assert_eq!(under(made.join("linked")), None);
            assert_eq!(under(else_.join("linked")), made.join("m-0123").canonicalize().ok());
            made_in(&made);
            assert_eq!(read(&made.join("m-0123"), &[], NATIVE).as_deref(), Some("{}"));
            std::fs::remove_file(made.join("m-0123").join(NATIVE)).unwrap();
            std::os::unix::fs::symlink(else_.join("m-0123").join(NATIVE), made.join("m-0123").join(NATIVE)).unwrap();
            assert_eq!(read(&made.join("m-0123"), &[], NATIVE), None);
        }
        assert_eq!(read(&else_.join("m-0123"), &[], NATIVE), None);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
