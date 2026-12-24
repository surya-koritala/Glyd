//! The crash record (#253): where `glyd run`, `glyd serve` or `glyd service` ends by a panic, or by an engine error it cannot go on after (the GPU's context lost), a small
//! text file is left in the state folder (`crashes/`, beside the service's logs): the version, the command's flags, the GPU and its driver, the panic's message and
//! place, and the last lines of the engine's own log where it has one (a model's worker of the service). It is for the user: `glyd doctor --report` includes the latest
//! one (without the log's lines), and nothing is sent anywhere. `GLYD_NO_CRASH_RECORD=1` turns it off, and the last `KEEP` are kept.
//!
//! What it holds goes through the taking-out the report's text goes through (`doctor::redact_with`, `doctor::no_home_paths`): no path under the home folder, no token or
//! key. Beyond that, no prompt: a flag's value is kept only where it is a number, a time or a word the engine itself defines (`flag_words`), and a panic's message is cut
//! where it quotes text (`message_words`: a slice that fails on a character's edge quotes the whole string it sliced).

use crate::args::Args;
use crate::dev::Gpu;
use crate::doctor::{no_home_paths, redact_with};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The record's form, in its first line.
pub const RECORD: &str = "glyd-crash/1";
/// How many records are kept: the newest.
pub const KEEP: usize = 5;
/// How many of the log's last lines go into a record.
const LOG_LINES: usize = 20;
/// The line of a record after which its log's lines follow (and before which a report's copy of it ends).
pub const LOG_MARK: &str = "the engine's log, its last lines:";
/// The most characters of a panic's message.
const MESSAGE_MAX: usize = 240;
/// The most characters of one line of the log.
const LINE_MAX: usize = 300;
/// What `GLYD_NO_CRASH_RECORD` may hold to say no (as `GLYD_NO_UPDATE_CHECK` does).
const NO: [&str; 5] = ["", "0", "false", "no", "off"];

/// How the process ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ended {
    /// A panic: the thread, where in the source, and the message as `message_words` leaves it.
    Panic { thread: String, at: String, message: String },
    /// An engine error nothing can go on after (the GPU's context is lost), in words.
    Error(String),
}

/// What a record says.
#[derive(Clone, Debug)]
pub struct Crash {
    /// Seconds since 1970.
    pub when: u64,
    pub command: String,
    pub model: Option<String>,
    /// The command's flags as `flag_words` says them.
    pub flags: String,
    /// One line for each GPU the driver showed; none where the engine had not asked yet.
    pub gpus: Vec<String>,
    pub ended: Ended,
    /// The last lines of the engine's log.
    pub log: Vec<String>,
}

fn put(s: &mut String, label: &str, value: &str) {
    s.push_str(&format!("  {label:<14}{value}\n"));
}

/// The record as text, with the home folder, tokens and keys, and every path under the home folder taken out (the report's own taking-out).
pub fn render(c: &Crash, home: &str, secrets: &[String]) -> String {
    let mut s = format!("glyd crash record ({RECORD}), written by glyd on this computer; nothing was sent anywhere\nglyd engine {VERSION}\n");
    put(&mut s, "when", &crate::server::rfc3339(c.when));
    put(&mut s, "system", &format!("{}, {}", std::env::consts::OS, std::env::consts::ARCH));
    put(&mut s, "command", &c.command);
    if let Some(m) = &c.model {
        put(&mut s, "model", &format!("{m} (named on the command line)"));
    }
    put(&mut s, "flags", if c.flags.is_empty() { "none" } else { c.flags.as_str() });
    if c.gpus.is_empty() {
        put(&mut s, "GPU", "not read (the driver had not been asked yet)");
    }
    for g in &c.gpus {
        s.push_str(&format!("  {g}\n"));
    }
    match &c.ended {
        Ended::Panic { thread, at, message } => {
            put(&mut s, "ended by", &format!("a panic in the thread {thread}"));
            put(&mut s, "where", at);
            put(&mut s, "message", message);
        }
        Ended::Error(what) => {
            put(&mut s, "ended by", "an engine error nothing can go on after");
            put(&mut s, "message", what);
        }
    }
    if !c.log.is_empty() {
        put(&mut s, "log", LOG_MARK);
        for l in &c.log {
            s.push_str(&format!("    {l}\n"));
        }
    }
    clean(&s, home, secrets)
}

fn clean(text: &str, home: &str, secrets: &[String]) -> String {
    no_home_paths(&redact_with(text, home, secrets))
}

/// A record's lines for a report to share: after its two header lines, and without the log, which a report leaves out (the file keeps it).
pub fn for_report(record: &str) -> String {
    record.lines().take_while(|l| !l.contains(LOG_MARK)).skip(2).map(|l| format!("{l}\n")).collect()
}

// ---- what is said of the command, the panic and the place --------------------------------------------------------------------------------------------------------

/// The flags of the command: each one's name, and its value only where the value is no text of the user's: a number, a time or a level's word the engine defines (`--context 4096`,
/// `--keep-alive 5m`, `--layout mma`). The others (`--prompt`, a path, a key, an address) are named and their value is `<set>`, as the doctor's bundle says of a variable
/// that holds a secret.
pub fn flag_words(flags: &[(String, Option<String>)]) -> String {
    use crate::cmdtable::Kind;
    // (the words a flag takes that the table does not call numbers)
    const WORDS: [&str; 5] = ["layout", "load-mode", "devices", "cpu-threads", "expert-cache"];
    let plain = |v: &str| !v.is_empty() && v.len() <= 24 && v.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | ',' | '-' | '_'));
    let keeps = |name: &str| {
        WORDS.contains(&name)
            || crate::cmdtable::FLAGS
                .iter()
                .any(|f| (f.name == name || f.also.contains(&name)) && matches!(f.kind(), Kind::Integer | Kind::Number | Kind::Time))
    };
    flags
        .iter()
        .map(|(name, value)| match value {
            None => format!("--{name}"),
            Some(v) if keeps(name) && plain(v) => format!("--{name} {v}"),
            Some(_) => format!("--{name} <set>"),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A panic's message, as far as it is the program's own words: the first line only (an assertion's two values come after it), and nothing from where it quotes text of the data it
/// was working on (a string in double quotes, which an error's debug form carries; a slice that fails quotes the string it sliced, between backticks), at most `MESSAGE_MAX` characters.
pub fn message_words(raw: &str) -> String {
    const QUOTING: [&str; 4] = [" of `", "slicing `", " inside '", "\""];
    let first = raw.lines().next().unwrap_or_default();
    let cut = QUOTING.iter().filter_map(|q| first.find(q)).min();
    let mut s = match cut {
        Some(at) => format!("{} <text left out>", first[..at].trim_end()),
        None => first.to_string(),
    };
    if s.chars().count() > MESSAGE_MAX {
        s = s.chars().take(MESSAGE_MAX).collect::<String>() + "...";
    }
    s
}

/// A source place as `file:line:column`, a dependency's or the standard library's file without the folder it was built in (`/rustc/HASH/library/core/src/x.rs` is `library/core/src/x.rs`,
/// a crate of the registry `NAME-VERSION/src/x.rs`), so that no folder of this computer is in it.
pub fn location_words(file: &str, line: u32, column: u32) -> String {
    let file = file.replace('\\', "/");
    let short = if let Some(rest) = file.strip_prefix("/rustc/") {
        rest.split_once('/').map_or(rest, |(_, r)| r)
    } else if let Some((_, rest)) = file.split_once("/registry/src/") {
        // (the registry's own folder, `index.crates.io-HASH`, comes first)
        rest.split_once('/').map_or(rest, |(_, r)| r)
    } else {
        file.as_str()
    };
    format!("{short}:{line}:{column}")
}

// ---- where records are kept ----------------------------------------------------------------------------------------------------------------------------------------------

/// The folder of the records: `crashes` in glyd's state folder, where the service's `logs` are (`$XDG_STATE_HOME/glyd`, else `~/.local/state/glyd`).
pub fn dir() -> PathBuf {
    crate::service::log_dir().parent().map_or_else(|| PathBuf::from("crashes"), |d| d.join("crashes"))
}

/// A record file's name: `glyd-crash-SECONDS-PID.txt`.
fn name(when: u64, pid: u32) -> String {
    format!("glyd-crash-{when}-{pid}.txt")
}

/// The seconds and the process id of a record file's name; None for a file that is not one.
fn parsed(file: &str) -> Option<(u64, u32)> {
    let rest = file.strip_prefix("glyd-crash-")?.strip_suffix(".txt")?;
    let (secs, pid) = rest.split_once('-')?;
    Some((secs.parse().ok()?, pid.parse().ok()?))
}

/// The records in `dir`, newest first.
fn records(dir: &Path) -> Vec<(PathBuf, (u64, u32))> {
    let mut v: Vec<(PathBuf, (u64, u32))> =
        std::fs::read_dir(dir).map(|d| d.flatten().filter_map(|e| Some((e.path(), parsed(e.file_name().to_str()?)?))).collect()).unwrap_or_default();
    v.sort_by_key(|r| std::cmp::Reverse(r.1));
    v
}

/// `text` written as a record in `dir` (made where there is none), and the records past the newest `keep` taken out. The file is for this account alone. Its path; None where it
/// could not be written (a record is never a reason to fail).
pub fn write_in(dir: &Path, when: u64, pid: u32, text: &str, keep: usize) -> Option<PathBuf> {
    std::fs::create_dir_all(dir).ok()?;
    let path = dir.join(name(when, pid));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    std::io::Write::write_all(&mut o.open(&path).ok()?, text.as_bytes()).ok()?;
    for (old, _) in records(dir).into_iter().skip(keep) {
        let _ = std::fs::remove_file(old);
    }
    Some(path)
}

/// The newest record in `dir`: its path and text (nothing where there is none, or it is no text of a size a record has).
pub fn latest_in(dir: &Path) -> Option<(PathBuf, String)> {
    let (path, _) = records(dir).into_iter().next()?;
    let len = std::fs::metadata(&path).ok()?.len();
    if len > 1 << 20 {
        return None;
    }
    Some((path.clone(), std::fs::read_to_string(&path).ok()?))
}

/// The newest record this account has.
pub fn latest() -> Option<(PathBuf, String)> {
    latest_in(&dir())
}

// ---- the process that may end ------------------------------------------------------------------------------------------------------------------------------------------

/// What the command that runs is, read when it starts.
struct Run {
    command: String,
    model: Option<String>,
    flags: String,
    /// The log of the engine's own, where it has one: the file a service's worker writes its output to.
    log: Option<PathBuf>,
}

static RUN: OnceLock<Run> = OnceLock::new();
static GPUS: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// One record a process: the first end.
static WRITTEN: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// A panic of this thread that is caught on purpose (`expected`) and is no crash.
    static EXPECTED: Cell<bool> = const { Cell::new(false) };
}

/// Whether the environment says no records (`GLYD_NO_CRASH_RECORD`): anything but empty, `0`, `false`, `no` or `off`.
pub fn off(env: &dyn Fn(&str) -> Option<String>) -> bool {
    env("GLYD_NO_CRASH_RECORD").is_some_and(|v| !NO.contains(&v.trim().to_ascii_lowercase().as_str()))
}

/// The line a GPU is said in: its name, compute capability, memory, and what the driver runs (CUDA, or on AMD ROCm).
pub fn gpu_line(g: &Gpu, several: bool) -> String {
    let label = if several { format!("GPU {}", g.ordinal) } else { "GPU".to_string() };
    format!(
        "{label:<14}{} (compute capability {}.{}), {}; the driver runs {}",
        g.name,
        g.cc.0,
        g.cc.1,
        crate::ui::gib(g.total),
        (crate::vendor::here().runs)(g.driver)
    )
}

/// The GPUs the driver showed, for a record: said where the engine first asks the driver (`Dev::probe_all`), so that a crash writes down what was read and asks the driver nothing.
pub fn note_gpus(gpus: &[Gpu]) {
    let lines: Vec<String> = gpus.iter().map(|g| gpu_line(g, gpus.len() > 1)).collect();
    *GPUS.lock().unwrap_or_else(|e| e.into_inner()) = lines;
}

/// Whether a panic of this thread now would be one that is caught on purpose (`expected`).
pub(crate) fn is_expected() -> bool {
    EXPECTED.with(Cell::get)
}

/// `f`, a panic of whose own (a tokenizer file that does not parse, which the caller turns into an error in words) is no crash: it is not recorded.
pub fn expected<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            EXPECTED.with(|e| e.set(self.0));
        }
    }
    let _reset = Reset(EXPECTED.with(|e| e.replace(true)));
    f()
}

/// A model's name as the command line gave it, where it is one: a word, no longer than a repository's name and a path.
fn named(v: Option<&String>) -> Option<String> {
    v.filter(|v| !v.is_empty() && v.len() <= 200 && !v.starts_with('-') && !v.contains(char::is_whitespace)).cloned()
}

/// Starts the record of the command `a` where it is `run`, `serve` or `service` and the environment does not say no: a panic of any thread, and `fatal`, leave one. The panic
/// still says what it said before. It is called once, before the command starts.
pub fn install(a: &Args) {
    let env = |k: &str| std::env::var(k).ok();
    // (the library's tests do not leave records in the state folder of whoever runs them, but for the one that tests this)
    if cfg!(test) && env("GLYD_CRASH_TEST").is_none() {
        return;
    }
    let command = a.pos.first().map_or("", String::as_str);
    if !matches!(command, "run" | "serve" | "service") || off(&env) {
        return;
    }
    let run = Run {
        command: command.to_string(),
        model: if command == "service" { None } else { named(a.pos.get(1)) },
        flags: flag_words(&a.flags),
        log: std::env::var_os("GLYD_WORKER_LOG").filter(|v| !v.is_empty()).map(PathBuf::from),
    };
    if RUN.set(run).is_err() {
        return;
    }
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let saved = if is_expected() { None } else { on_panic(info) };
        before(info);
        if let Some(p) = saved {
            said(&p);
        }
    }));
}

/// The program's name in the line `output_lost` says (`glyd`, or `glyd-engine` for the engine's own program).
static PROG: OnceLock<String> = OnceLock::new();

/// The reason in the standard library's words where `print!`, `println!` or `eprint!` could not write (`failed printing to stdout: No space left on device (os error
/// 28)`): the part after the stream's name. None for any other panic.
pub fn output_failure(message: &str) -> Option<&str> {
    message.strip_prefix("failed printing to stdout: ").or_else(|| message.strip_prefix("failed printing to stderr: "))
}

/// Whether a reason is a closed pipe's (`glyd ls | head -1`): its reader has what it wanted and has gone.
fn closed_pipe(why: &str) -> bool {
    why.contains("Broken pipe") || why.ends_with("(os error 32)") || why.ends_with("(os error 232)") || why.ends_with("(os error 109)")
}

/// The command's output could not be written (a full disk, a file that refuses writes, a closed pipe): one line that says so and why on the standard error (none for a
/// closed pipe), and the process ends with status 1. It is no crash: nothing is recorded.
pub fn output_lost(e: &std::io::Error) -> ! {
    lost(&e.to_string())
}

fn lost(why: &str) -> ! {
    if !closed_pipe(why) {
        use std::io::Write;
        let prog = PROG.get().map_or("glyd", String::as_str);
        let _ = writeln!(std::io::stderr(), "{prog}: the output could not be written: {why}");
    }
    std::process::exit(1)
}

/// From here on a `print!` that cannot write ends the process as `output_lost` does, in place of a panic (exit 101, and a crash record for `run` and `serve`).
/// Installed once, after `install`: its hook is the one asked first, and passes every other panic on.
pub fn on_lost_output(prog: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let _ = PROG.set(prog.to_string());
    ONCE.call_once(|| {
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let payload = info.payload();
            let message = payload.downcast_ref::<String>().map(String::as_str).or_else(|| payload.downcast_ref::<&str>().copied());
            if let Some(why) = message.and_then(output_failure) {
                lost(why);
            }
            before(info)
        }));
    });
}

/// The line the user is told after a crash: where the record is, and that it goes nowhere.
fn said(path: &Path) {
    eprintln!(
        "glyd: this crash is written down in {} (it is sent nowhere; glyd doctor --report includes it; GLYD_NO_CRASH_RECORD=1 turns it off)",
        path.display()
    );
}

fn on_panic(info: &std::panic::PanicHookInfo<'_>) -> Option<PathBuf> {
    let run = RUN.get()?;
    if WRITTEN.swap(true, Ordering::SeqCst) {
        return None;
    }
    let payload = info.payload();
    let raw =
        payload.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| payload.downcast_ref::<String>().cloned()).unwrap_or_else(|| "not text".to_string());
    let at = info.location().map_or("an unknown place".to_string(), |l| location_words(l.file(), l.line(), l.column()));
    let thread = std::thread::current().name().unwrap_or("without a name").to_string();
    save(run, Ended::Panic { thread, at, message: message_words(&raw) })
}

/// An engine error the process cannot go on after, written down as a crash (the GPU's context is lost: `server::device_lost`); said to the user as a panic's is. Nothing where no
/// record was started.
pub fn fatal(what: &str) -> Option<PathBuf> {
    let run = RUN.get()?;
    if WRITTEN.swap(true, Ordering::SeqCst) {
        return None;
    }
    let path = save(run, Ended::Error(message_words(what)))?;
    said(&path);
    Some(path)
}

fn save(run: &Run, ended: Ended) -> Option<PathBuf> {
    let when = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let crash = Crash {
        when,
        command: run.command.clone(),
        model: run.model.clone(),
        flags: run.flags.clone(),
        gpus: GPUS.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        ended,
        log: run.log.as_deref().map(|p| tail(p, LOG_LINES)).unwrap_or_default(),
    };
    let home = crate::os::home().to_string_lossy().into_owned();
    let text = render(&crash, &home, &crate::doctor::secrets());
    write_in(&dir(), when, std::process::id(), &text, KEEP)
}

/// The last `n` lines of a file that are not blank, each cut at `LINE_MAX` characters; only the end of the file is read.
pub fn tail(path: &Path, n: usize) -> Vec<String> {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else { return Vec::new() };
    let len = f.metadata().map_or(0, |m| m.len());
    let mut bytes = Vec::new();
    if f.seek(SeekFrom::Start(len.saturating_sub(64 << 10))).is_err() || f.take(64 << 10).read_to_end(&mut bytes).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].iter().map(|l| l.chars().take(LINE_MAX).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("glyd-crash-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn flags(words: &[&str]) -> Vec<(String, Option<String>)> {
        Args::from(words.iter().map(|w| w.to_string())).flags
    }

    #[test]
    fn a_flags_value_is_kept_only_where_it_is_no_text_of_the_users() {
        let f = flags(&[
            "serve",
            "org/model",
            "--context",
            "4096",
            "--keep-alive",
            "5m",
            "--layout",
            "mma",
            "--prompt",
            "my tax return for 2025",
            "--api-key",
            "live-key-0123456789",
            "--host",
            "10.0.0.7",
            "--chat-template",
            "/home/u/t.jinja",
            "--no-think",
            "--users",
            "4 and some words",
        ]);
        let w = flag_words(&f);
        assert_eq!(w, "--context 4096 --keep-alive 5m --layout mma --prompt <set> --api-key <set> --host <set> --chat-template <set> --no-think --users <set>");
    }

    #[test]
    fn a_panics_message_is_cut_where_it_quotes_text() {
        assert_eq!(message_words("called `Option::unwrap()` on a `None` value"), "called `Option::unwrap()` on a `None` value");
        // (a slice on a character's edge quotes the string it sliced; an error's debug form quotes its text; an assertion's values are on the lines after the first)
        let slice = "byte index 1 is not a char boundary; it is inside 'é' (bytes 0..2) of `é my tax return`";
        assert_eq!(message_words(slice), "byte index 1 is not a char boundary; it is <text left out>");
        assert_eq!(message_words("begin <= end (4 <= 2) when slicing `my private words`"), "begin <= end (4 <= 2) when <text left out>");
        assert_eq!(
            message_words("called `Result::unwrap()` on an `Err` value: Os { code: 2, kind: NotFound, message: \"No such file or directory\" }"),
            "called `Result::unwrap()` on an `Err` value: Os { code: 2, kind: NotFound, message: <text left out>"
        );
        assert_eq!(message_words("assertion `left == right` failed\n  left: \"my prompt\"\n right: 1"), "assertion `left == right` failed");
        assert_eq!(message_words(&"x".repeat(1000)).chars().count(), MESSAGE_MAX + 3);
        assert_eq!(location_words("glyd-engine/src/cli.rs", 12, 5), "glyd-engine/src/cli.rs:12:5");
        assert_eq!(location_words("/rustc/abc123/library/core/src/option.rs", 9, 1), "library/core/src/option.rs:9:1");
        assert_eq!(
            location_words("/home/u/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/tokenizers-0.21.0/src/lib.rs", 3, 4),
            "tokenizers-0.21.0/src/lib.rs:3:4"
        );
        assert_eq!(location_words("C:\\Users\\u\\.cargo\\registry\\src\\index.crates.io-1\\serde-1.0\\src\\x.rs", 1, 2), "serde-1.0/src/x.rs:1:2");
    }

    fn adversarial() -> Crash {
        Crash {
            when: 1_796_600_000,
            command: "serve".into(),
            model: Some("Qwen/Qwen3.5-0.8B".into()),
            flags: flag_words(&flags(&["serve", "x", "--context", "4096", "--api-key", "live-key-0123456789", "--prompt", "my tax return"])),
            gpus: vec!["GPU           NVIDIA GeForce RTX 4080 SUPER (compute capability 8.9), 16.0 GiB; the driver runs CUDA 13.0".into()],
            ended: Ended::Panic {
                thread: "scheduler".into(),
                at: "glyd-engine/src/sched.rs:10:5".into(),
                message: message_words("failed to open /home/u/models/mine: token hf_SECRETSECRETSECRET1234 key live-key-0123456789"),
            },
            log: vec![
                "loading /home/u/.cache/huggingface/hub/models--org--x".into(),
                "HF_TOKEN=hf_SECRETSECRETSECRET1234 at /home/u/x".into(),
                "Authorization: Bearer abcdefghijklmnop".into(),
            ],
        }
    }

    /// What a record may not hold: the report's own list of what it leaves out (a folder under the home folder, a token or a key, a prompt) and what it takes out of the
    /// text it is made of, so that the text is the same after the taking-out as before.
    fn assert_nothing_private(r: &str, home: &str, secrets: &[String]) {
        for out in ["/home/u", "~/", ".cache", "models/mine", "hf_SECRET", "live-key", "abcdefghijklmnop", "tax return"] {
            assert!(!r.contains(out), "the record holds `{out}`:\n{r}");
        }
        assert_eq!(redact_with(r, home, secrets), r, "something is left that the report's taking-out takes out:\n{r}");
        assert_eq!(no_home_paths(r), r);
    }

    #[test]
    fn the_record_holds_the_command_and_the_machine_and_nothing_private() {
        let (home, secrets) = ("/home/u", vec!["live-key-0123456789".to_string()]);
        let r = render(&adversarial(), home, &secrets);
        assert!(r.starts_with("glyd crash record (glyd-crash/1), written by glyd on this computer; nothing was sent anywhere\nglyd engine "), "{r}");
        for held in [
            "  when          2026-12-06T23:33:20Z\n",
            "  command       serve\n",
            "  model         Qwen/Qwen3.5-0.8B (named on the command line)\n",
            "--context 4096 --api-key <set> --prompt <set>",
            "  GPU           NVIDIA GeForce RTX 4080 SUPER (compute capability 8.9), 16.0 GiB; the driver runs CUDA 13.0\n",
            "  ended by      a panic in the thread scheduler\n",
            "  where         glyd-engine/src/sched.rs:10:5\n",
            "  message       failed to open <a path under the home folder>",
            "    HF_TOKEN=hf_<redacted> at <a path under the home folder>\n",
        ] {
            assert!(r.contains(held), "the record lacks `{held}`:\n{r}");
        }
        assert_nothing_private(&r, home, &secrets);
        // (the report's copy of it: the same without the log, whose lines the report leaves out)
        let shared = for_report(&r);
        assert!(
            shared.starts_with("  when          ") && shared.contains("  message       ") && !shared.contains("HF_TOKEN") && !shared.contains(LOG_MARK),
            "{shared}"
        );
        assert_nothing_private(&shared, home, &secrets);
        // (an engine error that ended the process, and a record before the driver was asked)
        let e = render(&Crash { ended: Ended::Error("the GPU's context was lost".into()), gpus: vec![], log: vec![], ..adversarial() }, home, &secrets);
        assert!(
            e.contains("  ended by      an engine error nothing can go on after\n")
                && e.contains("  GPU           not read (the driver had not been asked yet)\n"),
            "{e}"
        );
        assert!(!e.contains(LOG_MARK), "{e}");
    }

    #[test]
    fn the_last_five_records_are_kept_and_nothing_else_is_touched() {
        let dir = scratch("keep");
        std::fs::write(dir.join("notes.txt"), "mine").unwrap();
        std::fs::write(dir.join("glyd-crash-x-y.txt"), "not a record").unwrap();
        for i in 0..8u64 {
            write_in(&dir, 1000 + i, 7, &format!("record {i}\n"), KEEP).unwrap();
        }
        let mut kept: Vec<u64> = records(&dir).iter().map(|r| r.1 .0).collect();
        kept.sort();
        assert_eq!(kept, vec![1003, 1004, 1005, 1006, 1007]);
        assert!(dir.join("notes.txt").exists() && dir.join("glyd-crash-x-y.txt").exists());
        let (path, text) = latest_in(&dir).unwrap();
        assert_eq!((path.file_name().unwrap().to_str().unwrap(), text.as_str()), ("glyd-crash-1007-7.txt", "record 7\n"));
        assert!(latest_in(&dir.join("none")).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_logs_last_lines_are_read_from_its_end() {
        let dir = scratch("tail");
        let log = dir.join("worker.log");
        std::fs::write(&log, (0..100_000).map(|i| format!("line {i}\n\n")).collect::<String>()).unwrap();
        let t = tail(&log, 3);
        assert_eq!(t, vec!["line 99997", "line 99998", "line 99999"]);
        std::fs::write(&log, format!("{}\n", "y".repeat(1000))).unwrap();
        assert_eq!(tail(&log, 3)[0].len(), LINE_MAX);
        assert!(tail(&dir.join("none"), 3).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_environment_turns_the_record_off() {
        let env = |v: &'static str| move |k: &str| (k == "GLYD_NO_CRASH_RECORD").then(|| v.to_string());
        assert!(off(&env("1")) && off(&env("yes")) && off(&env("true")));
        assert!(!off(&env("")) && !off(&env("0")) && !off(&env("false")) && !off(&env("Off")));
        assert!(!off(&|_| None));
    }

    /// The program of a child process that ends by a panic, or by an engine error nothing can go on after: the test binary run again on the test below, with its state folder and
    /// home in a folder of the parent's. It does what `entry::run` does for a command (`install`), then ends.
    #[test]
    fn child_that_ends() {
        let Ok(how) = std::env::var("GLYD_CRASH_CHILD") else { return };
        let words = [
            "serve",
            "org/private-model",
            "--context",
            "4096",
            "--prompt",
            "my tax return for 2025",
            "--api-key",
            "live-key-0123456789",
            "--chat-template",
            "/home/u/t.jinja",
        ];
        install(&Args::from(words.iter().map(|w| w.to_string())));
        note_gpus(&[Gpu {
            name: "NVIDIA GeForce RTX 4080 SUPER".into(),
            cc: (8, 9),
            sms: 0,
            total: 16 << 30,
            free: 15 << 30,
            driver: 13000,
            count: 1,
            ordinal: 0,
            shares: None,
        }]);
        // (a panic that is caught on purpose leaves nothing)
        let _ = std::panic::catch_unwind(|| expected(|| panic!("a tokenizer that does not parse")));
        let home = std::env::var("HOME").unwrap();
        match how.as_str() {
            "error" => {
                assert!(fatal(&format!("the GPU's context was lost: illegal address in {home}/.cache/x (700)")).is_some());
            }
            // (a slice on a character's edge: its message quotes the string)
            "slice" => {
                let text = std::hint::black_box(format!("é my tax return for 2025 {home}"));
                let _ = &text[1..];
            }
            _ => panic!("this is the forced panic: {home}/models/mine, hf_SECRETSECRETSECRET1234"),
        }
    }

    fn run_child(how: &str, root: &Path, extra: &[(&str, &str)]) -> std::process::Output {
        let mut c = std::process::Command::new(std::env::current_exe().unwrap());
        c.args(["--exact", "crash::tests::child_that_ends", "--nocapture", "--test-threads", "1"])
            .env("GLYD_CRASH_CHILD", how)
            .env("GLYD_CRASH_TEST", "1")
            .env("HOME", root.join("u"))
            .env("USERPROFILE", root.join("u"))
            .env("XDG_STATE_HOME", root.join("state"))
            .env("HF_TOKEN", "hf_SECRETSECRETSECRET1234")
            .env_remove("GLYD_NO_CRASH_RECORD");
        for (k, v) in extra {
            c.env(k, v);
        }
        c.output().unwrap()
    }

    /// A forced panic in a child process writes a record, and the record passes the redaction the report's text does (the last test: no path under the home folder, no token or
    /// key, no prompt); and so does an engine error that ends a process, and the environment turns it off.
    #[test]
    fn a_forced_panic_in_a_child_process_writes_a_record_that_leaves_out_what_a_report_does() {
        let root = scratch("child");
        let home = root.join("u").to_string_lossy().into_owned();
        let secrets = vec!["hf_SECRETSECRETSECRET1234".to_string(), "live-key-0123456789".to_string()];
        let folder = root.join("state").join("glyd").join("crashes");

        let worker_log = root.join("worker.log");
        std::fs::write(&worker_log, format!("loading\nHF_TOKEN=hf_SECRETSECRETSECRET1234 in {home}/x\nthe last line\n")).unwrap();
        let out = run_child("panic", &root, &[("GLYD_WORKER_LOG", worker_log.to_str().unwrap())]);
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "the child panicked: {said}");
        assert!(said.contains("this crash is written down in") && said.contains("forced panic"), "{said}");
        let (path, r) = latest_in(&folder).unwrap_or_else(|| panic!("no record in {}: {said}", folder.display()));
        assert!(path.starts_with(&folder), "{path:?}");
        assert!(
            r.contains("  command       serve\n")
                && r.contains("  model         org/private-model (named on the command line)\n")
                && r.contains("--context 4096 --prompt <set> --api-key <set> --chat-template <set>")
                && r.contains("  GPU           NVIDIA GeForce RTX 4080 SUPER (compute capability 8.9), 16.0 GiB; the driver runs CUDA 13.0\n")
                && r.contains("  ended by      a panic in the thread ")
                && r.contains("this is the forced panic: <a path under the home folder>")
                && r.contains("src/crash.rs:")
                && r.contains("    the last line\n")
                && r.contains("    HF_TOKEN=<redacted> in <a path under the home folder>\n"),
            "{r}"
        );
        assert!(!r.contains("tokenizer") && !r.contains("char boundary"), "the caught panic and the sliced string are no crash:\n{r}");
        for out in ["my tax return", "t.jinja", "mine", "models", &home, "hf_SECRET", "live-key"] {
            assert!(!r.contains(out), "the record holds `{out}`:\n{r}");
        }
        assert_eq!(redact_with(&r, &home, &secrets), r);
        assert_eq!(no_home_paths(&r), r);
        assert_eq!(std::fs::metadata(&path).map(|m| m.len() > 0).ok(), Some(true));
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&path).unwrap().permissions()) & 0o777, 0o600);

        // (a slice that fails on a character's edge quotes the string it sliced, a prompt among them: the record has the words of the failure and not that)
        std::fs::remove_dir_all(&folder).unwrap();
        let out = run_child("slice", &root, &[]);
        assert!(!out.status.success());
        let (_, r) = latest_in(&folder).expect("the slice's record");
        assert!(r.contains("byte index 1 is not a char boundary; it is <text left out>\n"), "{r}");
        for out in ["tax return", "2025", &home, "inside"] {
            assert!(!r.contains(out), "the record holds `{out}`:\n{r}");
        }
        assert_eq!(no_home_paths(&redact_with(&r, &home, &secrets)), r);

        // (an engine error nothing can go on after, as the server ends for a lost GPU)
        std::fs::remove_dir_all(&folder).unwrap();
        let out = run_child("error", &root, &[]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let (_, r) = latest_in(&folder).expect("the error's record");
        assert!(
            r.contains("  ended by      an engine error nothing can go on after\n")
                && r.contains("  message       the GPU's context was lost: illegal address in <a path"),
            "{r}"
        );
        assert!(!r.contains("/home/") && !r.contains(&home), "{r}");

        // (off: nothing is written, and the panic says what it said)
        std::fs::remove_dir_all(&folder).unwrap();
        let out = run_child("panic", &root, &[("GLYD_NO_CRASH_RECORD", "1")]);
        assert!(!out.status.success() && !String::from_utf8_lossy(&out.stderr).contains("written down"));
        assert!(latest_in(&folder).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
