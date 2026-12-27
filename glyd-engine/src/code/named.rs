//! What the model of a `glyd code` is: a name, or a folder or a file where the word is written as a path. And where this command's own programs run: apart from the
//! project it is opened in.

use super::Stop;
use crate::own_folder::{self, is_a_path};
use std::path::{Path, PathBuf};

/// A name is a name whatever folders are here; a path is a whole one.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Model {
    Name(String),
    At(PathBuf),
}

/// `at` is there, with the level that may stand after it (`./NAME:wren`) or without.
pub(super) fn is_there(at: &Path) -> bool {
    at.exists() || at.to_str().is_some_and(|w| Path::new(crate::levels::split_tag(w).0).exists())
}

impl Model {
    /// The model that the person named by `word` in the folder `from`; and a line for them where a name has a folder or a file beside it.
    pub(super) fn of(word: &str, from: &Path) -> Result<(Model, Option<String>), Stop> {
        if matches!(word, "." | "..") {
            return Err(Stop::Why(format!(
                "{word} is no model's name. The agent works in the folder it is opened in (--dir FOLDER for another one); a model's own folder is written as a \
                 path, as in ./NAME"
            )));
        }
        if !is_a_path(word, cfg!(windows)) {
            let kind = if from.join(word).is_file() { "file" } else { "folder" };
            let beside = is_there(&from.join(word)).then(|| format!("{word} is taken as a model's name; for the {kind} here: glyd code ./{word}"));
            return Ok((Model::Name(word.to_string()), beside));
        }
        let at = match word.strip_prefix('~') {
            Some(rest) => Path::new(&crate::os::home()).join(rest.trim_start_matches(['/', '\\'])),
            None => from.join(word),
        };
        let at = std::path::absolute(&at).map_err(|e| format!("{word}: {e}"))?;
        if !is_there(&at) {
            return Err(Stop::Why(format!("{word}: no such folder or file")));
        }
        Ok((Model::At(at), None))
    }

    /// The model that `kept` names, from the last time: a whole path is one, all else is a name.
    pub(super) fn of_kept(kept: &str) -> Model {
        match Path::new(kept) {
            p if p.is_absolute() => Model::At(p.into()),
            _ => Model::Name(kept.to_string()),
        }
    }

    /// The word for Glyd's other commands.
    pub(super) fn word(&self) -> String {
        match self {
            Model::Name(n) => n.clone(),
            Model::At(p) => p.display().to_string(),
        }
    }

    /// What is kept of it for the next time. A path is kept only where this command itself had it loaded from there (`loaded`); else the name that its server
    /// or service has for it, `name`, where that is one.
    pub(super) fn to_keep(&self, loaded: bool, name: &str) -> Option<String> {
        match self {
            Model::At(_) if loaded => Some(self.word()),
            _ => (!is_a_path(name, cfg!(windows))).then(|| name.to_string()),
        }
    }
}

/// This process goes to the folder of this account's own files, and with it all that it starts there: `glyd fit`, `pull`, `serve` and the service take a word for a
/// path where such a folder is beside them, and beside them is then nothing of the project. The agent alone is started in the project (`Agent::opened`). With a line for the person, where there is one.
pub(super) fn leave_the_project() -> Result<Option<String>, Stop> {
    Ok(own_folder::go(&mut [])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_by_a_models_name_is_only_told_of() {
        let here = std::env::temp_dir().join(format!("glyd-code-named-{}", std::process::id()));
        std::fs::create_dir_all(here.join("org/model")).unwrap();
        let of = |word: &str| Model::of(word, &here).map_err(|e| matches!(e, Stop::Why(_)));
        for word in ["org/model", "org/model:wren"] {
            let line = format!("{word} is taken as a model's name; for the folder here: glyd code ./{word}");
            assert_eq!(of(word), Ok((Model::Name(word.into()), Some(line))));
            assert_eq!(of(&format!("./{word}")), Ok((Model::At(here.join(word)), None)));
        }
        assert_eq!(of("org/other"), Ok((Model::Name("org/other".into()), None)));
        assert_eq!([of("./org/other"), of("."), of("..")], [Err(true), Err(true), Err(true)]);
        std::fs::remove_dir_all(&here).unwrap();
    }

    /// What is kept is opened the next time with nothing said, in whatever folder that is.
    #[test]
    fn a_path_is_kept_only_where_the_model_was_loaded_from_it() {
        let (at, name) = (std::env::temp_dir().join("mine"), Model::Name("org/model".into()));
        let whole = at.display().to_string();
        assert_eq!(Model::At(at.clone()).to_keep(true, "mine"), Some(whole.clone()));
        assert_eq!(Model::At(at.clone()).to_keep(false, "mine"), Some("mine".into()));
        assert_eq!(name.to_keep(true, "org/model:wren"), Some("org/model:wren".into()));
        // (a server that calls its model by a path: that one is the server's)
        assert_eq!([name.to_keep(false, &whole), name.to_keep(false, "./mine")], [None, None]);
        assert_eq!((Model::of_kept(&whole), Model::of_kept("./mine")), (Model::At(at), Model::Name("./mine".into())));
    }
}
