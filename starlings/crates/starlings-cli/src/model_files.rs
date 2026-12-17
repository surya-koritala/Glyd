//! Content identity for the beta's local checkpoint, independent of its absolute path.
use starlings_protocol::Digest;
use std::{collections::BTreeMap, fs, path::Path};

/// Every file of a model directory that is hashed, by its name there: its bytes and digest.
pub type Assets = BTreeMap<String, (u64, Digest)>;

/// Hash every root file and chat template, including all weight shards. Hub
/// snapshots may use file symlinks into their blob store; directory symlinks are refused.
/// This verifies files at load time, not hostile same-user mutation while a model is running.
pub fn digest(model: &Path) -> Result<Digest, String> {
    identity(&assets(model)?)
}

/// The files `digest` hashes, each with its bytes and digest.
pub fn assets(model: &Path) -> Result<Assets, String> {
    let mut assets = BTreeMap::new();
    let mut directories = vec![(model.to_path_buf(), String::new())];
    while let Some((directory, prefix)) = directories.pop() {
        for entry in fs::read_dir(&directory).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| "non-UTF-8 model filename")?;
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            if prefix.is_empty() && name == "chat_templates" {
                if !kind.is_dir() {
                    return Err("chat_templates must be a real directory".into());
                }
                directories.push((entry.path(), "chat_templates/".into()));
                continue;
            }
            if kind.is_dir() && prefix.is_empty() {
                // The supported engine reads root assets and chat_templates only.
                continue;
            }
            let metadata = fs::metadata(entry.path()).map_err(|e| e.to_string())?;
            if !metadata.is_file() || assets.len() >= 65_536 {
                return Err("invalid model asset or too many files".into());
            }
            let mut file = fs::File::open(entry.path()).map_err(|e| e.to_string())?;
            let before = file.metadata().map_err(|e| e.to_string())?;
            if !before.is_file() {
                return Err("model asset is not a regular file".into());
            }
            let hash = starlings_security::catalog::fingerprint(&mut file, before.len())
                .map_err(|e| format!("model asset {name}: {e:?}"))?;
            let after = file.metadata().map_err(|e| e.to_string())?;
            if before.len() != after.len() || before.modified().ok() != after.modified().ok() {
                return Err("model changed while hashing".into());
            }
            assets.insert(format!("{prefix}{name}"), (before.len(), hash));
        }
    }
    if !assets.contains_key("config.json")
        || !assets.contains_key("tokenizer.json")
        || !assets.keys().any(|name| name.ends_with(".safetensors"))
    {
        return Err("model needs config.json, tokenizer.json and safetensors weights".into());
    }
    Ok(assets)
}

/// The identity of a model's files (`digest`).
pub fn identity(assets: &Assets) -> Result<Digest, String> {
    starlings_protocol::content_hash(&(1u32, assets)).map_err(|e| format!("model identity: {e:?}"))
}

/// The most files a listing names (`listing`): a code with it still fits one pasted line.
pub const MAX_LISTED: usize = 64;
/// Hex digits of a name's tag and of a file's in a listing.
const TAG: usize = 6;

fn tag(text: &str) -> String {
    starlings_protocol::byte_digest(text.as_bytes()).as_str()[..TAG].to_owned()
}

/// Each file as another machine can compare it with its own, in name order: a tag of its name and
/// a tag of its digest (6 hex digits each). Empty past `MAX_LISTED` files: then only the whole
/// digest is compared.
pub fn listing(assets: &Assets) -> String {
    if assets.len() > MAX_LISTED {
        return String::new();
    }
    assets
        .iter()
        .map(|(name, (_, digest))| format!("{}{}", tag(name), &digest.as_str()[..TAG]))
        .collect()
}

/// Which files differ between this machine's (`mine`) and another's (`theirs`, its `listing`), in
/// words: the files of this machine whose bytes differ there or that are only here, and how many
/// are only there. None where the other machine sent no listing (or not one `listing` makes).
pub fn which_differ(mine: &Assets, theirs: &str, here: &str, there: &str) -> Option<String> {
    let entry = 2 * TAG;
    if theirs.is_empty()
        || !theirs.len().is_multiple_of(entry)
        || theirs.len() / entry > MAX_LISTED
        || !theirs
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }
    let theirs: BTreeMap<&str, &str> = (0..theirs.len() / entry)
        .map(|i| theirs[i * entry..(i + 1) * entry].split_at(TAG))
        .collect();
    let named = |names: Vec<&String>| {
        let shown: Vec<String> = names
            .iter()
            .take(8)
            .map(|n| crate::cluster_plan::shown(n, 80))
            .collect();
        match names.len() {
            n if n > 8 => format!("{} and {} more", shown.join(", "), n - 8),
            _ => shown.join(", "),
        }
    };
    let (mut changed, mut only_here) = (Vec::new(), Vec::new());
    for (name, (_, digest)) in mine {
        match theirs.get(tag(name).as_str()) {
            Some(t) if *t != &digest.as_str()[..TAG] => changed.push(name),
            Some(_) => {}
            None => only_here.push(name),
        }
    }
    let ours: std::collections::BTreeSet<String> = mine.keys().map(|n| tag(n)).collect();
    let only_there = theirs.keys().filter(|t| !ours.contains(**t)).count();
    let mut words = Vec::new();
    if !changed.is_empty() {
        words.push(format!("different bytes in {}", named(changed)));
    }
    if !only_here.is_empty() {
        words.push(format!("only on {here}: {}", named(only_here)));
    }
    if only_there > 0 {
        words.push(format!(
            "{only_there} file{} only on {there}",
            if only_there == 1 { "" } else { "s" }
        ));
    }
    (!words.is_empty()).then(|| words.join("; "))
}

/// What a model directory holds, in words another machine's are named beside: a pack (its
/// glyd.json's format and level), or a release (its weight files and their bytes). The words name
/// files; `digest` is what proves two machines hold the same ones.
pub fn kind(model: &Path) -> String {
    let manifest: Option<serde_json::Value> = fs::read(model.join("glyd.json"))
        .ok()
        .filter(|b| b.len() <= 1 << 20)
        .and_then(|b| serde_json::from_slice(&b).ok());
    let word = |v: &serde_json::Value| -> String {
        v.as_str()
            .unwrap_or("")
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '.')
            .take(24)
            .collect()
    };
    if let Some(m) = manifest {
        let level = match word(&m["level"]) {
            l if l.is_empty() => format!("layout {}", word(&m["layout"])),
            l => l,
        };
        return format!("a {} pack at {level}", word(&m["format"]));
    }
    let (mut files, mut bytes) = (0u64, 0u64);
    for entry in fs::read_dir(model).into_iter().flatten().flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().ends_with(".safetensors") {
            files += 1;
            bytes += fs::metadata(entry.path()).map_or(0, |m| m.len());
        }
    }
    format!(
        "a release of {files} weight file{} ({:.1} GB)",
        if files == 1 { "" } else { "s" },
        bytes as f64 / 1e9
    )
}

pub fn verify(model: &Path, expected: &Digest) -> Result<(), String> {
    if &digest(model)? != expected {
        return Err(
            "model files changed; approve the checkpoint again in a new state directory".into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_covers_bytes_names_and_templates_but_not_absolute_paths() {
        let a = crate::private_tempdir().unwrap();
        let b = crate::private_tempdir().unwrap();
        for root in [a.path(), b.path()] {
            for (name, bytes) in [
                ("config.json", b"config".as_slice()),
                ("tokenizer.json", b"tokens"),
                ("model.safetensors", b"weights"),
            ] {
                fs::write(root.join(name), bytes).unwrap();
            }
            fs::create_dir(root.join("chat_templates")).unwrap();
            fs::write(root.join("chat_templates/default.jinja"), b"template").unwrap();
        }
        let approved = digest(a.path()).unwrap();
        assert_eq!(approved, digest(b.path()).unwrap());
        assert_eq!(kind(a.path()), "a release of 1 weight file (0.0 GB)");
        fs::write(
            a.path().join("glyd.json"),
            br#"{"format": "glyd-v7", "layout": "i5", "level": "linnet\u001b[2J"}"#,
        )
        .unwrap();
        assert_eq!(kind(a.path()), "a glyd-v7 pack at linnet2J");
        assert_ne!(digest(a.path()).unwrap(), approved);
        fs::remove_file(a.path().join("glyd.json")).unwrap();
        for name in [
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "chat_templates/default.jinja",
        ] {
            let path = b.path().join(name);
            let original = fs::read(&path).unwrap();
            fs::write(&path, vec![b'x'; original.len()]).unwrap();
            assert!(verify(b.path(), &approved).is_err(), "{name}");
            fs::write(&path, original).unwrap();
        }
        fs::write(b.path().join("extra.safetensors"), b"extra").unwrap();
        assert!(verify(b.path(), &approved).is_err());
        fs::remove_file(b.path().join("extra.safetensors")).unwrap();
        fs::remove_file(b.path().join("tokenizer.json")).unwrap();
        assert!(digest(b.path()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn hub_blob_symlinks_are_hashed_and_directory_symlinks_are_refused() {
        let root = crate::private_tempdir().unwrap();
        let blob = tempfile::NamedTempFile::new().unwrap();
        fs::write(blob.path(), b"weights").unwrap();
        fs::write(root.path().join("config.json"), b"{}").unwrap();
        fs::write(root.path().join("tokenizer.json"), b"{}").unwrap();
        std::os::unix::fs::symlink(blob.path(), root.path().join("model.safetensors")).unwrap();
        let approved = digest(root.path()).unwrap();
        fs::write(blob.path(), b"changed").unwrap();
        assert!(verify(root.path(), &approved).is_err());
        std::os::unix::fs::symlink(root.path(), root.path().join("chat_templates")).unwrap();
        assert!(digest(root.path()).is_err());
    }

    /// #1297: a mismatch names the files that differ, not a prefix of two digests.
    #[test]
    fn a_listing_names_the_files_that_differ() {
        let file = |bytes: &[u8]| (bytes.len() as u64, starlings_protocol::byte_digest(bytes));
        let mine: Assets = [
            ("config.json", file(b"{}")),
            ("model-00001.safetensors", file(b"one")),
            ("model-00002.safetensors", file(b"two")),
            ("tokenizer.json", file(b"tokens")),
        ]
        .into_iter()
        .map(|(n, f)| (n.to_owned(), f))
        .collect();
        assert_eq!(which_differ(&mine, &listing(&mine), "here", "there"), None);
        let mut theirs = mine.clone();
        theirs.insert("model-00002.safetensors".into(), file(b"TWO"));
        theirs.remove("tokenizer.json");
        theirs.insert("extra.json".into(), file(b"x"));
        assert_eq!(
            which_differ(
                &mine,
                &listing(&theirs),
                "this machine",
                "the first machine"
            )
            .unwrap(),
            "different bytes in model-00002.safetensors; only on this machine: tokenizer.json; \
             1 file only on the first machine"
        );
        // (no listing, or not one a machine makes: none named, the digests are)
        for bad in [
            "",
            "abc",
            &"g".repeat(12),
            &"a".repeat(12 * (MAX_LISTED + 1)),
        ] {
            assert_eq!(which_differ(&mine, bad, "a", "b"), None, "{bad}");
        }
        let many: Assets = (0..=MAX_LISTED)
            .map(|i| (format!("{i}.safetensors"), file(b"w")))
            .collect();
        assert_eq!(listing(&many), "");
        assert_eq!(listing(&mine).len(), 4 * 12);
    }
}
