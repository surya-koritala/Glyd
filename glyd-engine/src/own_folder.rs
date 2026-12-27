//! A command that works for the whole account runs in the account's own folder, whatever folder it was started in: `glyd code` and the background service. `glyd fit`,
//! `pull` and `serve`, which they start, take a word for a path where such a folder is beside them, so a model's name is then the model by that name. What the person
//! said of a place counts from the folder they said it in.

use crate::cmdtable::{Flag, FLAGS};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Whether `word` is written as a path: a whole one, or one that begins with `./`, `../` or `~/` (on Windows with a drive, and with `\` for `/` too).
pub(crate) fn is_a_path(word: &str, windows: bool) -> bool {
    let word = if windows { word.replace('\\', "/") } else { word.to_string() };
    let drive = windows && matches!(word.as_bytes(), [d, b':', b'/', ..] if d.is_ascii_alphabetic());
    drive || ["/", "./", "../", "~/"].iter().any(|b| word.starts_with(b))
}

/// The variables that name a folder or a file, besides those of the flags (`Flag::env`).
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

/// Whether the flag's value is a folder or a file.
fn is_a_place(f: &Flag) -> bool {
    ["FILE", "DIR", "PATH"].contains(&f.value)
}

/// `said`, a place seen from the folder `from`, as a whole path. None: it is one, or it is none.
fn whole(said: &Path, from: &Path) -> Option<PathBuf> {
    let at = from.join(said);
    (!said.as_os_str().is_empty() && !said.is_absolute()).then(|| std::path::absolute(&at).unwrap_or(at))
}

/// The value `said` of the flag `f`, or of its variable, with its place whole. None: it stays as it is.
fn whole_value(f: &Flag, said: &str, from: &Path) -> Option<String> {
    let place = |p: &str| whole(Path::new(p), from).map(|p| p.display().to_string());
    match f.name {
        "config" if said == "none" => None,
        // (NAME=PATH, or NAME=ORG/REPO: a path only where it is written as one)
        "lora" => {
            let (name, source) = said.split_once('=')?;
            is_a_path(source.trim(), cfg!(windows)).then(|| place(source.trim())).flatten().map(|p| format!("{name}={p}"))
        }
        _ if is_a_place(f) => place(said),
        _ => None,
    }
}

/// The variables with a place that is not a whole path, each with the whole one that it is from the folder `from`.
fn whole_vars(var: &dyn Fn(&str) -> Option<OsString>, from: &Path) -> Vec<(String, OsString)> {
    let place = |k: &str, said: OsString| -> Option<OsString> {
        match k {
            // (a library by its name alone is one that the system looks for)
            "GLYD_GPU_LIB" if Path::new(&said).components().count() == 1 => None,
            // (a list of folders, as PATH is)
            "SSL_CERT_DIR" => {
                let all: Vec<PathBuf> = std::env::split_paths(&said).collect();
                let new: Vec<PathBuf> = all.iter().map(|p| whole(p, from).unwrap_or_else(|| p.clone())).collect();
                (new != all).then(|| std::env::join_paths(new).ok()).flatten()
            }
            _ => whole(Path::new(&said), from).map(PathBuf::into_os_string),
        }
    };
    let places = PLACES.iter().filter_map(|k| Some((k.to_string(), place(k, var(k)?)?)));
    let flags = FLAGS.iter().filter_map(|f| Some((f.env(), whole_value(f, var(&f.env())?.to_str()?, from)?.into())));
    places.chain(flags).collect()
}

/// The values of `flags` (by their names, without the dashes) with their places whole, seen from the folder `from`.
fn whole_flags<'f>(flags: impl Iterator<Item = (&'f str, &'f mut Option<String>)>, from: &Path) {
    for (name, value) in flags {
        let flag = FLAGS.iter().find(|f| f.name == name || f.also.contains(&name));
        if let Some(v) = flag.zip(value.as_deref()).and_then(|(f, v)| whole_value(f, v, from)) {
            *value = Some(v);
        }
    }
}

/// The folder this process was started in, where it has left it (`go`).
static FROM: OnceLock<PathBuf> = OnceLock::new();

/// `state`, the folder of this account's own files (`service::state_dir`), where it is one place whatever folder a command is started in.
fn own(state: PathBuf) -> Result<PathBuf, String> {
    if state.is_absolute() {
        return Ok(state);
    }
    let home = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    Err(format!("this account has no home folder ({home} is not set), and Glyd keeps its own files there: set {home}, or XDG_STATE_HOME to a whole path"))
}

/// Whether a service started in `from` is one of the system's own, with no account named: systemd starts it in `/` and sets no HOME (systemd.exec: WorkingDirectory=,
/// SetLoginEnvironment=). Its files are under `/`, and it stays there.
fn of_the_system(from: &Path, state: &Path) -> bool {
    cfg!(unix) && from == Path::new("/") && !state.is_absolute()
}

/// What the person is told where `lora` (GLYD_LORA: NAME=PATH, or NAME=ORG/REPO) is taken for a Hub id and a folder by that name is in `from`.
fn beside(lora: &str, from: &Path) -> Option<String> {
    let (name, source) = lora.split_once('=')?;
    let folder = !source.trim().is_empty() && !is_a_path(source.trim(), cfg!(windows)) && from.join(source.trim()).is_dir();
    folder.then(|| format!("{lora} is taken as a Hub id; for the folder here: {name}=./{}", source.trim()))
}

/// `go`, for the background service.
pub(crate) fn go_as_service(flags: &mut [(String, Option<String>)]) -> Result<Option<String>, String> {
    match std::env::current_dir() {
        Ok(from) if of_the_system(&from, &crate::service::state_dir()) => Ok(None),
        _ => go(flags),
    }
}

/// This process goes to the folder of this account's own files, with all that it starts from here on; its variables and `flags` that name a place from the folder it was
/// started in name the same place then. With a line for the person, where there is one (`beside`). Err: it cannot, and why.
pub(crate) fn go(flags: &mut [(String, Option<String>)]) -> Result<Option<String>, String> {
    let from = std::env::current_dir().map_err(|e| format!("this folder: {e}"))?;
    let line = std::env::var("GLYD_LORA").ok().and_then(|l| beside(&l, &from));
    for (k, v) in whole_vars(&|k| std::env::var_os(k), &from) {
        std::env::set_var(k, v);
    }
    let to = own(crate::service::state_dir())?;
    std::fs::create_dir_all(&to).and_then(|_| std::env::set_current_dir(&to)).map_err(|e| format!("{}: {e}", to.display()))?;
    whole_flags(flags.iter_mut().map(|(k, v)| (k.as_str(), v)), &from);
    let _ = FROM.set(from);
    Ok(line)
}

/// The config file's own values, whose places count from the folder the process was started in where the file does not make them whole itself.
pub(crate) fn of_the_file(file: &mut crate::config::File) {
    if let Some(from) = FROM.get() {
        let sections = file.models.iter_mut().flat_map(|s| s.set.iter_mut());
        whole_flags(file.global.iter_mut().chain(sections).map(|(k, v)| (*k, v)), from);
    }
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
    fn a_place_said_from_the_folder_here_is_the_same_place_from_another() {
        let from = std::env::temp_dir();
        let at = |p: &str| from.join(p).into_os_string();
        let var = |k: &str| -> Option<OsString> {
            Some(match k {
                "HF_HOME" => "models".into(),
                "GLYD_CACHE" => at("kept"),
                "GLYD_CONFIG" => "none".into(),
                "GLYD_GPU_LIB" => "libglyd.so".into(),
                "GLYD_CHAT_TEMPLATE" => "t/x.jinja".into(),
                "GLYD_LORA_DIR" => "adapters".into(),
                "GLYD_LORA" => "sql=./sql".into(),
                "GLYD_CONTEXT" => "4096".into(),
                "XDG_STATE_HOME" => "".into(),
                "SSL_CERT_DIR" => std::env::join_paths([from.join("a"), "b".into()]).unwrap(),
                _ => return None,
            })
        };
        let mut all = whole_vars(&var, &from);
        all.sort();
        let mut adapter = OsString::from("sql=");
        adapter.push(at("sql"));
        let certificates = std::env::join_paths([at("a"), at("b")]).unwrap();
        let expected = [
            ("GLYD_CHAT_TEMPLATE", std::path::absolute(from.join("t/x.jinja")).unwrap().into_os_string()),
            ("GLYD_LORA", adapter),
            ("GLYD_LORA_DIR", at("adapters")),
            ("HF_HOME", at("models")),
            ("SSL_CERT_DIR", certificates),
        ];
        assert_eq!(all, expected.map(|(k, v)| (k.to_string(), v)));
    }

    #[test]
    fn a_flags_place_is_whole_and_an_adapters_repo_stays_its_name() {
        let from = std::env::temp_dir();
        let at = |p: &str| from.join(p).display().to_string();
        let one = |name: &str, said: &str| {
            let mut v = Some(said.to_string());
            whole_flags([(name, &mut v)].into_iter(), &from);
            v.unwrap()
        };
        assert_eq!([one("tls-cert", "cert.pem"), one("chat-template-file", "x.jinja"), one("kv-file-dir", "kv")], [at("cert.pem"), at("x.jinja"), at("kv")]);
        assert_eq!([one("config", "none"), one("config", "c.toml"), one("tls-cert", "")], ["none".into(), at("c.toml"), "".into()]);
        assert_eq!([one("lora", "sql=org/sql"), one("lora", "sql=./sql")], ["sql=org/sql".to_string(), format!("sql={}", at("sql"))]);
        assert_eq!(one("host", "here"), "here", "a flag of no place is as it was");
    }

    #[test]
    fn an_adapter_that_is_taken_as_a_hub_id_beside_its_folder_is_said() {
        let from = std::env::temp_dir().join(format!("glyd-own-folder-{}", std::process::id()));
        std::fs::create_dir_all(from.join("adapters").join("sql")).unwrap();
        let said = |lora: &str| beside(lora, &from);
        assert_eq!(said("sql=adapters/sql").as_deref(), Some("sql=adapters/sql is taken as a Hub id; for the folder here: sql=./adapters/sql"));
        for quiet in ["sql=./adapters/sql", "sql=org/sql", "sql=", "adapters/sql"] {
            assert_eq!(said(quiet), None, "{quiet}");
        }
        std::fs::remove_dir_all(&from).unwrap();
    }

    #[test]
    fn a_folder_of_its_own_is_the_same_one_from_everywhere() {
        let whole = std::env::temp_dir().join("glyd");
        assert_eq!(own(whole.clone()), Ok(whole.clone()));
        let why = own(Path::new(".local").join("state").join("glyd")).unwrap_err();
        assert!(why.contains("no home folder") && why.contains("XDG_STATE_HOME"), "{why}");
        let (root, here) = (Path::new("/"), Path::new(".local/state/glyd"));
        assert_eq!(of_the_system(root, here), cfg!(unix), "a unit of the system's own with no User=");
        assert!(!of_the_system(Path::new("/srv"), here) && !of_the_system(&std::env::temp_dir(), here), "any other folder is no place of its own");
        assert!(!of_the_system(root, &whole), "with a home, the service goes to its folder");
    }
}
