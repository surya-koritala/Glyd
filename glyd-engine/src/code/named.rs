//! What the model of a `glyd code` is: a name, or a folder or a file where the word is written as a path. And where this command's own programs run: apart from the
//! project it is opened in.

use super::Stop;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// A name is a name whatever folders are here; a path is a whole one.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Model {
    Name(String),
    At(PathBuf),
}

/// Whether `word` is written as a path: a whole one, or one that begins with `./`, `../` or `~/` (on Windows with a drive, and with `\` for `/` too).
fn is_a_path(word: &str, windows: bool) -> bool {
    let word = if windows { word.replace('\\', "/") } else { word.to_string() };
    let drive = windows && matches!(word.as_bytes(), [d, b':', b'/', ..] if d.is_ascii_alphabetic());
    drive || ["/", "./", "../", "~/"].iter().any(|b| word.starts_with(b))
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

/// The variables that name a folder or a file, besides those of the flags (`GLYD_` and the flag's name).
const PLACES: [&str; 20] = [
    "GLYD_CACHE",
    "GLYD_MODELS",
    "GLYD_CODE_PROGRAM",
    "GLYD_GPU_LIB",
    "GLYD_BESIDE",
    "GLYD_UPDATE_DIR",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_TOKEN_PATH",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HOME",
];

/// The variables with a place that is not a whole path, each with the whole one that it is from the folder `from`.
fn whole(var: &dyn Fn(&str) -> Option<OsString>, from: &Path) -> Vec<(String, OsString)> {
    let flags = crate::cmdtable::FLAGS.iter().filter(|f| ["FILE", "DIR", "PATH"].contains(&f.value)).map(|f| f.env());
    let all = PLACES.iter().map(|p| p.to_string()).chain(flags);
    let one = |k: String| -> Option<(String, OsString)> {
        let said = var(&k).filter(|v| !v.is_empty())?;
        let stays = match k.as_str() {
            // (no file; and a library by its name alone, which the system looks for)
            "GLYD_CONFIG" => said == "none",
            "GLYD_GPU_LIB" => Path::new(&said).components().count() == 1,
            _ => false,
        };
        // (SSL_CERT_DIR is a list of folders, as PATH is)
        let parts: Vec<PathBuf> = if k == "SSL_CERT_DIR" { std::env::split_paths(&said).collect() } else { vec![PathBuf::from(&said)] };
        if stays || parts.iter().all(|p| p.is_absolute()) {
            return None;
        }
        Some((k, std::env::join_paths(parts.iter().map(|p| from.join(p))).unwrap_or_else(|_| from.join(&said).into())))
    };
    all.filter_map(one).collect()
}

/// This process goes to the folder of this account's own files, and with it all that it starts there: `glyd fit`, `pull`, `serve` and the service take a word for a
/// path where such a folder is beside them, and beside them is then nothing of the project. The agent alone is started in the project (`Agent::opened`).
pub(super) fn leave_the_project(from: &Path) -> Result<(), Stop> {
    for (k, v) in whole(&|k| std::env::var_os(k), from) {
        std::env::set_var(k, v);
    }
    let to = crate::service::state_dir();
    if !to.is_absolute() {
        return Err(Stop::Why("this account has no home folder (HOME is not set), and Glyd keeps its own files there".into()));
    }
    std::fs::create_dir_all(&to).and_then(|_| std::env::set_current_dir(&to)).map_err(|e| Stop::Why(format!("{}: {e}", to.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_is_a_path_only_where_it_is_written_as_one() {
        for (word, unix, windows) in [
            ("Qwen/Qwen4-35B-A3B", false, false),
            ("qwen3.8:27b", false, false),
            ("a:8b", false, false),
            ("models/mine", false, false),
            (".hidden", false, false),
            ("~me/x", false, false),
            ("s3://bucket/model", false, false),
            ("/models/mine", true, true),
            ("./mine", true, true),
            ("../mine:wren", true, true),
            ("~/mine", true, true),
            (r".\mine", false, true),
            (r"..\mine", false, true),
            (r"C:\models\mine", false, true),
            ("c:/models/mine", false, true),
            (r"\\server\models", false, true),
        ] {
            assert_eq!((is_a_path(word, false), is_a_path(word, true)), (unix, windows), "{word}");
        }
    }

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

    #[test]
    fn a_place_said_from_the_folder_here_is_the_same_place_from_another() {
        let from = std::env::temp_dir();
        let var = |k: &str| -> Option<OsString> {
            Some(match k {
                "HF_HOME" => "models".into(),
                "GLYD_CACHE" => from.join("kept").into(),
                "GLYD_CONFIG" => "none".into(),
                "GLYD_GPU_LIB" => "libglyd.so".into(),
                "GLYD_CHAT_TEMPLATE" => "t/x.jinja".into(),
                "GLYD_LORA_DIR" => "adapters".into(),
                "XDG_STATE_HOME" => "".into(),
                "SSL_CERT_DIR" => std::env::join_paths([from.join("a"), "b".into()]).unwrap(),
                _ => return None,
            })
        };
        let mut all = whole(&var, &from);
        all.sort();
        let certificates = std::env::join_paths([from.join("a"), from.join("b")]).unwrap();
        let of = |k: &str, v: OsString| (k.to_string(), v);
        assert_eq!(
            all,
            [
                of("GLYD_CHAT_TEMPLATE", from.join("t/x.jinja").into()),
                of("GLYD_LORA_DIR", from.join("adapters").into()),
                of("HF_HOME", from.join("models").into()),
                of("SSL_CERT_DIR", certificates)
            ]
        );
    }
}
