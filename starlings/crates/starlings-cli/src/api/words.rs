//! What a machine reads of a model to answer in its API's forms: every file but the weights.
use starlings_protocol::{Digest, byte_digest};
use std::{collections::BTreeMap, fs, io::Read, path::Path};

/// The most files read, and the most bytes of them together.
const MOST_FILES: usize = 1024;
const MOST_BYTES: u64 = 512 << 20;
/// The endings of weight files: a coordinator and its machines hold those to the plan's digests
/// (`model_files`), and none is read here.
const WEIGHTS: [&str; 8] = [
    ".safetensors",
    ".gguf",
    ".bin",
    ".pt",
    ".pth",
    ".h5",
    ".onnx",
    ".msgpack",
];

/// The digest of the model's files at `model` that are no weights (its tokenizer, its chat
/// templates, its settings), each by its name and its bytes as they are read now, with the
/// context the model runs with. Two machines with the same digest make the same tokens of a
/// request, and the same text of a reply's tokens.
pub fn words(model: &Path, context: u32) -> Result<Digest, String> {
    let mut files = BTreeMap::new();
    let mut left = MOST_BYTES;
    let mut directories = vec![(model.to_path_buf(), "")];
    while let Some((directory, prefix)) = directories.pop() {
        for entry in
            fs::read_dir(&directory).map_err(|e| format!("{}: {e}", directory.display()))?
        {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| "a file of the model has a name that is not UTF-8")?;
            if entry.file_type().map_err(|e| e.to_string())?.is_dir() {
                if prefix.is_empty() && name == "chat_templates" {
                    directories.push((path, "chat_templates/"));
                }
                continue;
            }
            if WEIGHTS.iter().any(|w| name.ends_with(w)) {
                continue;
            }
            let said = |e: std::io::Error| format!("{}: {e}", path.display());
            let mut bytes = Vec::new();
            fs::File::open(&path)
                .map_err(said)?
                .take(left + 1)
                .read_to_end(&mut bytes)
                .map_err(said)?;
            left = left
                .checked_sub(bytes.len() as u64)
                .ok_or("the model's files besides its weights are more than 512 MB")?;
            files.insert(format!("{prefix}{name}"), byte_digest(&bytes));
            if files.len() > MOST_FILES {
                return Err("the model has too many files".into());
            }
        }
    }
    if files.is_empty() {
        return Err(format!("{}: no files of a model", model.display()));
    }
    starlings_protocol::content_hash(&(context, files)).map_err(|e| e.to_string())
}

/// What the coordinator of the model at `model`, which clients know as `name`, holds the
/// cluster's machines to.
pub(crate) fn held_to(
    model: &Path,
    name: String,
    level: &str,
    context: u32,
) -> Result<crate::routes::PipelineFront, String> {
    let read = fs::read(model.join("config.json"));
    let config: serde_json::Value = read
        .map_err(|e| e.to_string())
        .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|e| e.to_string()))
        .map_err(|e| format!("{}: config.json: {e}", model.display()))?;
    let size = |of: &serde_json::Value| of["vocab_size"].as_u64();
    let vocabulary = size(&config)
        .or_else(|| size(&config["text_config"]))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or("the model's config.json does not say its vocab_size")?;
    Ok(crate::routes::PipelineFront {
        name,
        level: level.into(),
        words: words(model, context)?,
        vocabulary,
    })
}

/// The model's name to a client: the Hub's, of a folder of its cache
/// (`models--ORG--NAME/snapshots/REVISION`), else its folder's.
pub(crate) fn name(model: &Path) -> String {
    let model = fs::canonicalize(model).unwrap_or_else(|_| model.into());
    let of = |path: Option<&Path>| Some(path?.file_name()?.to_str()?.to_owned());
    model
        .parent()
        .filter(|p| of(Some(p)).as_deref() == Some("snapshots"))
        .and_then(|p| {
            of(p.parent())?
                .strip_prefix("models--")
                .map(|n| n.replacen("--", "/", 1))
        })
        .or_else(|| of(Some(&model)))
        .unwrap_or_else(|| "model".into())
}
/// The name that the cluster's first machine told: the model is named alike on every machine,
/// also where its files were taken from the first, or are in a folder of another name. By the
/// files here where it told none, or none that could be one.
pub(crate) fn told(name: &str, model: &Path) -> String {
    let one = (1..=200).contains(&name.len()) && !name.contains(char::is_control);
    if one { name.into() } else { self::name(model) }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Two revisions of one release differ by one letter of a template, a setting or the context;
    /// the weights and other folders do not count, and a copy elsewhere is the same.
    #[test]
    fn two_revisions_of_a_model_have_other_words() {
        let made = |template: &str| {
            let dir = tempfile::tempdir().unwrap();
            fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
            fs::write(dir.path().join("model.safetensors"), template).unwrap();
            fs::create_dir(dir.path().join("chat_templates")).unwrap();
            fs::write(dir.path().join("chat_templates/default.jinja"), template).unwrap();
            fs::create_dir(dir.path().join("other")).unwrap();
            fs::write(dir.path().join("other/file"), template).unwrap();
            dir
        };
        let (a, b, c) = (made("one"), made("one"), made("onE"));
        let of = |dir: &tempfile::TempDir, context| words(dir.path(), context).unwrap();
        assert_eq!(of(&a, 4096), of(&b, 4096));
        assert_ne!(of(&a, 4096), of(&c, 4096));
        assert_ne!(of(&a, 4096), of(&a, 8192));
        fs::write(a.path().join("model.safetensors"), "other weights").unwrap();
        fs::write(a.path().join("other/file"), "other").unwrap();
        assert_eq!(of(&a, 4096), of(&b, 4096));
        fs::write(a.path().join("generation_config.json"), "{}").unwrap();
        assert_ne!(of(&a, 4096), of(&b, 4096));
        assert!(words(tempfile::tempdir().unwrap().path(), 1).is_err());
    }
    #[test]
    fn a_model_is_named_as_the_hub_names_it() {
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("models--org--a--b/snapshots/0123");
        fs::create_dir_all(&snapshot).unwrap();
        assert_eq!(name(&snapshot), "org/a--b");
        assert_eq!(
            name(&dir.path().join("models--org--a--b")),
            "models--org--a--b"
        );
        // (as told, wherever the files are; a name that could be none is not taken over)
        assert_eq!(told("org/b", &snapshot), "org/b");
        for none in ["", "a\nb", &"a".repeat(201)] {
            assert_eq!(told(none, &snapshot), "org/a--b");
        }
        fs::write(
            snapshot.join("config.json"),
            r#"{"text_config":{"vocab_size":300}}"#,
        )
        .unwrap();
        assert_eq!(
            held_to(&snapshot, "org/b".into(), "penguin", 64)
                .unwrap()
                .vocabulary,
            300
        );
        fs::write(snapshot.join("config.json"), "{}").unwrap();
        assert!(held_to(&snapshot, "org/b".into(), "penguin", 64).is_err());
    }
}
