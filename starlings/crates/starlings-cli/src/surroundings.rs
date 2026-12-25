//! What this computer's engine is told of the environment that `up` or `join` was started in.
//!
//! A stage's engine starts with an empty environment: it is the program the operator approved,
//! byte for byte, so nothing around it may change what it runs (no LD_LIBRARY_PATH: a route with
//! one is refused), and it holds no secret it has no use for (no Hub token, no API key). What
//! `glyd serve` finds through the user's environment and a stage needs as well is named by
//! `of_engine`, and by nothing else: the engine's cache folder, which has the GPU kernels a
//! default installation fetched, and which package of them the user chose.
//!
//! A stage asks nothing of the network either. What it needs is made ready by `up` and `join`
//! before (`kernels`), in a process that does have the user's settings (a proxy, a company's
//! certificates, a mirror, offline) and says on the screen what it downloads.
use std::{
    collections::{BTreeMap, VecDeque},
    ffi::{OsStr, OsString},
    io::{BufRead, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// The environment as a function, so that a test gives its own.
type Env<'a> = &'a dyn Fn(&str) -> Option<OsString>;

fn own(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}
fn set(env: Env, name: &str) -> Option<OsString> {
    env(name).filter(|v| !v.is_empty())
}
/// The user's home folder, by the engine's rule.
fn home(env: Env) -> Option<PathBuf> {
    set(env, "HOME")
        .or_else(|| set(env, "USERPROFILE").filter(|_| cfg!(windows)))
        .map(PathBuf::from)
        .or_else(dirs::home_dir)
}
/// The engine's cache folder, by the engine's rule (`cache_root`, glyd-engine/src/store.rs).
fn cache(env: Env) -> Option<PathBuf> {
    set(env, "GLYD_CACHE")
        .map(PathBuf::from)
        .or_else(|| set(env, "XDG_CACHE_HOME").map(|c| PathBuf::from(c).join("glyd")))
        .or_else(|| home(env).map(|h| h.join(".cache").join("glyd")))
}
/// The Hugging Face cache models are in, by the engine's rule (`hub_cache`,
/// glyd-gpu/src/save.rs).
pub fn hub_cache() -> Option<PathBuf> {
    hub_cache_of(&own)
}
fn hub_cache_of(env: Env) -> Option<PathBuf> {
    let hub = |h: PathBuf| h.join("hub");
    set(env, "HF_HUB_CACHE")
        .or_else(|| set(env, "HUGGINGFACE_HUB_CACHE"))
        .map(PathBuf::from)
        .or_else(|| set(env, "HF_HOME").map(|h| hub(h.into())))
        .or_else(|| set(env, "XDG_CACHE_HOME").map(|c| hub(PathBuf::from(c).join("huggingface"))))
        .or_else(|| home(env).map(|h| hub(h.join(".cache").join("huggingface"))))
}

/// The environment of an engine process of this computer's: a stage's (its GPU beside it) and
/// those that describe, plan and measure for it, which must find what the stage finds.
pub fn of_engine(program: &Path, gpu_lib: Option<&Path>) -> BTreeMap<String, String> {
    of_engine_in(&own, program, gpu_lib)
}
fn of_engine_in(env: Env, program: &Path, gpu_lib: Option<&Path>) -> BTreeMap<String, String> {
    let mut given = BTreeMap::new();
    let mut give = |name: &str, value: Option<&OsStr>| {
        // (a value that is no text is left out: a route's record is text)
        if let Some(value) = value.and_then(OsStr::to_str) {
            given.insert(name.to_owned(), value.to_owned());
        }
    };
    // (whole paths: a daemon's working folder is not the user's)
    let whole = |p: PathBuf| std::path::absolute(p).ok().map(PathBuf::into_os_string);
    give("GLYD_GPU_LIB", gpu_lib.map(Path::as_os_str));
    give("GLYD_CACHE", cache(env).and_then(whole).as_deref());
    let packages = set(env, "GLYD_BACKENDS").and_then(|d| whole(d.into()));
    give("GLYD_BACKENDS", packages.as_deref());
    // (a stage runs a sealed copy of the program, which lies beside nothing)
    let beside = program
        .canonicalize()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let beside = beside.filter(|d| d.join("backends").is_dir());
    give("GLYD_BESIDE", beside.as_deref().map(Path::as_os_str));
    for choice in ["GLYD_BACKEND", "GLYD_ENGINE_CUDA"] {
        give(choice, set(env, choice).as_deref());
    }
    give("GLYD_OFFLINE", Some(OsStr::new("1")));
    // (a GPU's number is the driver's own order here, `nvidia-smi`'s, which the plan went by;
    // CUDA's own order puts the fastest first)
    give("CUDA_DEVICE_ORDER", Some(OsStr::new("PCI_BUS_ID")));
    given
}

/// The secrets of the user's environment: no engine process of a cluster has a use for them.
const SECRETS: [&str; 4] = [
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN_PATH",
    "GLYD_API_KEY",
];

/// The kernels this computer's NVIDIA GPUs take, fetched where they are not here yet, before a
/// stage needs them: by the engine itself, which knows each package by its SHA-256, with the
/// user's network settings and its words on this screen. Where that fails the engine's reason is
/// said and the start goes on, as `glyd serve` does: another package that is here may do, and a
/// stage that has none refuses in the engine's words.
pub fn kernels(program: &Path, gpu_lib: Option<&Path>) {
    if gpu_lib.is_some() {
        return;
    }
    let mut given = of_engine(program, None);
    given.remove("GLYD_OFFLINE");
    let mut command = Command::new(program);
    command
        .args(["backend", "fetch"])
        .envs(given)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for secret in SECRETS {
        command.env_remove(secret);
    }
    let Ok(mut child) = command.spawn() else {
        return;
    };
    // (both pipes are read at once: one that is full would hold the engine up, and `up` with it)
    let errors = child.stderr.take();
    let why = std::thread::spawn(move || errors.map(last_of).unwrap_or_default());
    if let Some(out) = child.stdout.take() {
        for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
            // (what is here already needs no line at every start)
            if !line.ends_with("nothing to fetch.") && !line.contains(" is here already: ") {
                println!("{}", plain(&line));
            }
        }
    }
    let (done, why) = (child.wait(), why.join().unwrap_or_default());
    if !done.is_ok_and(|status| status.success()) {
        for line in why {
            eprintln!("{line}");
        }
    }
}

/// The last lines of `errors`, which is read to its end.
fn last_of(errors: impl Read) -> VecDeque<String> {
    let mut last = VecDeque::new();
    let lines = std::io::BufReader::new(errors).split(b'\n');
    for line in lines.map_while(Result::ok) {
        let line = plain(&String::from_utf8_lossy(&line));
        if !line.trim().is_empty() {
            last.push_back(line);
            last.drain(..last.len().saturating_sub(4));
        }
    }
    last
}

/// A line of the engine's for the screen: cut, its control characters escaped.
fn plain(line: &str) -> String {
    let mut shown = String::new();
    for c in line.chars().take(600) {
        match c.is_control() {
            true => shown.extend(c.escape_debug()),
            false => shown.push(c),
        }
    }
    shown
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(of: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |name| {
            of.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| OsString::from(v))
        }
    }

    /// A stage is given these names and no others: no token, no key, no library path, no proxy.
    #[test]
    fn a_stage_is_given_what_it_needs_and_no_secret() {
        let user = env(&[
            ("HOME", "/home/u"),
            ("PATH", "/usr/bin"),
            ("HF_TOKEN", "hf_secret"),
            ("GLYD_API_KEY", "key"),
            ("LD_LIBRARY_PATH", "/opt/lib"),
            ("HTTPS_PROXY", "http://u:p@proxy:3128"),
            ("CUDA_VISIBLE_DEVICES", "1"),
        ]);
        let given = of_engine_in(&user, Path::new("/no/glyd"), None);
        let names: Vec<&str> = given.keys().map(String::as_str).collect();
        assert_eq!(names, ["CUDA_DEVICE_ORDER", "GLYD_CACHE", "GLYD_OFFLINE"]);
        assert_eq!(given["CUDA_DEVICE_ORDER"], "PCI_BUS_ID");
        assert_eq!(given["GLYD_OFFLINE"], "1");
        #[cfg(unix)]
        assert_eq!(given["GLYD_CACHE"], "/home/u/.cache/glyd");
        let user = env(&[
            ("HOME", "/home/u"),
            ("XDG_CACHE_HOME", "/big/cache"),
            ("GLYD_BACKENDS", "kernels"),
            ("GLYD_BACKEND", "cuda12-ada"),
            ("GLYD_ENGINE_CUDA", ""),
        ]);
        let given = of_engine_in(&user, Path::new("/no/glyd"), Some(Path::new("/opt/lib.so")));
        let names: Vec<&str> = given.keys().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "CUDA_DEVICE_ORDER",
                "GLYD_BACKEND",
                "GLYD_BACKENDS",
                "GLYD_CACHE",
                "GLYD_GPU_LIB",
                "GLYD_OFFLINE"
            ]
        );
        assert!(Path::new(&given["GLYD_BACKENDS"]).is_absolute());
        #[cfg(unix)]
        assert_eq!(given["GLYD_CACHE"], "/big/cache/glyd");
        #[cfg(unix)]
        assert_eq!(
            of_engine_in(
                &env(&[("GLYD_CACHE", "/g"), ("XDG_CACHE_HOME", "/x")]),
                Path::new("/no/glyd"),
                None
            )["GLYD_CACHE"],
            "/g"
        );
    }

    /// The folder of the program is named where it has kernels beside it.
    #[test]
    fn the_folder_beside_the_program_is_named_where_it_has_kernels() {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("glyd");
        std::fs::write(&program, b"").unwrap();
        let user = env(&[("HOME", "/home/u")]);
        assert!(!of_engine_in(&user, &program, None).contains_key("GLYD_BESIDE"));
        std::fs::create_dir(dir.path().join("backends")).unwrap();
        let given = of_engine_in(&user, &program, None);
        let own = dir.path().canonicalize().unwrap();
        assert_eq!(Path::new(&given["GLYD_BESIDE"]), own);
    }

    /// All that the engine writes is read, and its last words are kept.
    #[test]
    fn the_engines_last_words_are_kept_however_much_it_writes() {
        let mut wrote = b"a driver's warning\n".repeat(20_000);
        wrote.extend(b"glyd: nothing is downloaded offline");
        let kept = last_of(std::io::Cursor::new(wrote));
        assert_eq!(kept.len(), 4);
        assert_eq!(kept[3], "glyd: nothing is downloaded offline");
    }

    /// The Hub's cache is found where the engine puts it.
    #[test]
    fn models_are_looked_for_where_the_engine_puts_them() {
        let at = |of: &[(&str, &str)]| hub_cache_of(&env(of)).unwrap();
        let all = [
            ("HF_HUB_CACHE", "/a"),
            ("HUGGINGFACE_HUB_CACHE", "/b"),
            ("HF_HOME", "/c"),
            ("XDG_CACHE_HOME", "/d"),
            ("HOME", "/e"),
        ];
        let want = [
            "/a",
            "/b",
            "/c/hub",
            "/d/huggingface/hub",
            "/e/.cache/huggingface/hub",
        ];
        for (k, want) in want.into_iter().enumerate() {
            assert_eq!(at(&all[k..]), Path::new(want));
        }
        assert_eq!(
            at(&[("HF_HUB_CACHE", ""), ("HOME", "/e")]),
            Path::new(want[4])
        );
    }
}
