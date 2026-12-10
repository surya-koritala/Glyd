//! The command line: positional words and `--flag value` pairs (a flag with no value where it is one of the switches below).

use crate::ffi::{Error, Result};
use crate::weights::Layout;

/// Flags that take no value.
#[cfg(feature = "dev")]
const SWITCHES: &[&str] = &[
    "predict-only",
    "score",
    "no-graph",
    "no-draft",
    "compare",
    "quality",
    "bar",
    "cpu-ref",
    "cpu-backend",
    "sequence",
    "list-cases",
    "p2p",
    "ignore-eos",
    "no-think",
    "access-log",
    "help",
    "quiet",
    "chat",
    "version",
    "lossy",
    "speed",
    "no-check",
    "cpu-pin",
    "hb",
    "glm",
    "pin",
    "huge",
    "cb2",
    "copy",
    "no-side",
    "no-stream",
    "precise",
    "public",
    "prof",
    "plain",
    "sim",
    "encode",
    "gpu",
    "fp8",
    "real",
    "puzzle",
    "predict",
    "load",
    "no-gpu",
    "costs",
    "workers",
    "by-layers",
    "one",
    "decode",
    "json",
    "background",
    "all",
    "license",
    "insecure-no-auth",
    "return-tokens-as-token-ids",
    "enable-force-include-usage",
    "no-models-autoload",
    "media-allow-private-urls",
    "long-prefill-token-threshold-adaptive",
    "allow-pull",
    "allow-remote-manage",
    "allow-unsigned-local",
    "yes",
    "kv12",
    "kv-host",
    "card",
    "table",
    "device-plan",
    "stale-ok",
    "no-logs",
    "best",
    "last",
    "no-mla",
    "mla",
    "no-speed",
    "peaked",
    "random-tokens",
    "record",
    "rgb",
    "servable",
    "chain",
    "join",
    "held",
    "expect-apart",
    "tables",
    "decoded",
    "stacked",
    "no-weights",
    "ref",
    "sidecar",
    "ties",
    "same",
    "kernels",
    "verbose",
    "time",
    "patches",
    "offline",
    "exact",
    "refuse",
    "exact-replies",
];
#[cfg(not(feature = "dev"))]
const SWITCHES: &[&str] = &[
    "no-think",
    "access-log",
    "predict-only",
    "score",
    "help",
    "quiet",
    "chat",
    "version",
    "lossy",
    "precise",
    "predict",
    "load",
    "no-gpu",
    "costs",
    "json",
    "background",
    "all",
    "license",
    "compare",
    "bar",
    "quality",
    "no-draft",
    "insecure-no-auth",
    "return-tokens-as-token-ids",
    "enable-force-include-usage",
    "no-models-autoload",
    "media-allow-private-urls",
    "long-prefill-token-threshold-adaptive",
    "allow-pull",
    "allow-remote-manage",
    "allow-unsigned-local",
    "yes",
    "card",
    "table",
    "stale-ok",
    "no-logs",
    "best",
    "cpu-pin",
    "device-plan",
    "p2p",
    "no-side",
    "no-stream",
    "offline",
    "exact-replies",
];

/// A flag that one command reads the other way than its name is read elsewhere: (the command, the flag, whether it takes a value there).
/// `packcheck --engine` is a switch where `bench --engine NAME` names an engine; `ceiling --fp8 PCT` takes a percent where `glmrandom --fp8` is a switch.
const BY_COMMAND: &[(&str, &str, bool)] = &[
    ("packcheck", "engine", false),
    ("tiercheck", "report", false),
    ("doctor", "report", false),
    ("storebench", "plan", false),
    ("calibrate-experts", "synthetic", false),
    ("ceiling", "fp8", true),
    ("quality", "bar", true),
    ("dsv4gen", "score", true),
    ("stackcheck", "load", true),
    ("usercheck", "record", true),
    ("intake", "record", true),
    ("usercheck", "floor", false),
    ("storecheck", "floor", false),
    ("floortrace", "sequence", true),
    // (`kindcheck --lora` checks the adapters, where `serve --lora NAME=PATH` names one)
    ("kindcheck", "lora", false),
];

/// Every flag a command of the engine reads by name, the shared flags of the commands' table (src/cmdtable.rs) apart: a flag that is none of these, of that table's or of
/// the switches above is read by nothing, and the program refuses it (`Args::unknown`) where it once ran as if the flag were not there. The list is the sources' own
/// (`every_flag_the_sources_read_is_known`, which prints it), with the names `ALSO_READ` gives by hand.
pub const KNOWN: &[&str] = &[
    "a",
    "after",
    "against",
    "b",
    "background",
    "bandwidth-gbs",
    "bar",
    "best",
    "bf16-pct",
    "bits",
    "block",
    "blocks",
    "bound",
    "box",
    "buf",
    "bundle",
    "busy",
    "by-layers",
    "calibrate",
    "card",
    "case",
    "cb2",
    "cc",
    "chain",
    "chat",
    "check",
    "choice",
    "chunk",
    "chunks",
    "codes",
    "cold",
    "cols",
    "compare",
    "conns",
    "copy",
    "copytest",
    "costs",
    "cpu-backend",
    "cpu-dump",
    "cpu-pin",
    "cpu-ref",
    "cpu-threads",
    "cut",
    "cuts",
    "date",
    "decode",
    "decoded",
    "dense",
    "depth",
    "device-plan",
    "dir",
    "dirs",
    "draft",
    "draft-tokens",
    "dump",
    "eff",
    "encode",
    "engine",
    "engines",
    "eval",
    "evals",
    "evals-script",
    "exact",
    "exchange-us",
    "expect-apart",
    "expert",
    "expert-cache",
    "experts",
    "factor",
    "family",
    "file",
    "fills",
    "fixed-us",
    "fixtures",
    "floor",
    "fmt",
    "fmts",
    "fp8",
    "from",
    "gain",
    "gap-us",
    "gathers",
    "gib",
    "glm",
    "glyd",
    "gpu",
    "gpu-experts",
    "gpu-name",
    "gpus",
    "hb",
    "head-rows",
    "held",
    "help",
    "hf-token",
    "hi",
    "history",
    "hit",
    "home",
    "huge",
    "ids",
    "ignore-eos",
    "image-pixels",
    "join",
    "k",
    "kernel",
    "kernels",
    "kl",
    "kl-max",
    "kv",
    "kv-host",
    "kv12",
    "label",
    "last",
    "latent",
    "layer",
    "layers",
    "layers-every",
    "layout",
    "least",
    "lengths",
    "lens",
    "level",
    "levels",
    "list-cases",
    "load",
    "loads",
    "logprobs",
    "long",
    "lossy",
    "m",
    "max",
    "max-tokens",
    "maximum",
    "mb",
    "measured",
    "mib",
    "minimum",
    "mirostat",
    "misses",
    "mla",
    "mode",
    "model",
    "models",
    "modes",
    "moe",
    "n",
    "name",
    "new",
    "no-check",
    "no-draft",
    "no-gpu",
    "no-graph",
    "no-logs",
    "no-mla",
    "no-side",
    "no-speed",
    "no-weights",
    "noise",
    "none",
    "note",
    "offload-mode",
    "offload-promote",
    "offload-window",
    "one",
    "only",
    "ops",
    "out",
    "pack",
    "page",
    "pair-ms",
    "pairs",
    "params",
    "passes",
    "patches",
    "peaked",
    "pin",
    "pixels",
    "placement",
    "places",
    "plain",
    "plan",
    "pos",
    "positions",
    "precise",
    "predict",
    "predict-only",
    "prefill",
    "prefix",
    "prefixes",
    "probe",
    "prof",
    "prompt",
    "prompt-tokens",
    "prompts",
    "public",
    "puzzle",
    "quality",
    "quality-ref",
    "quiet",
    "ram-experts",
    "random-tokens",
    "rates",
    "read",
    "reads",
    "real",
    "record",
    "records",
    "ref",
    "ref-dir",
    "ref-from",
    "refuse",
    "refused",
    "released",
    "repo",
    "report",
    "reps",
    "resident",
    "reuse",
    "revision",
    "rgb",
    "rows",
    "runs",
    "same",
    "score",
    "scratch",
    "seed",
    "sequence",
    "servable",
    "serve-mode",
    "sessions",
    "shapes",
    "share",
    "side",
    "sidecar",
    "sim",
    "skew",
    "slots",
    "snap",
    "source",
    "speed",
    "split",
    "stacked",
    "stagger",
    "stale-ok",
    "stats",
    "steps",
    "suite",
    "synthetic",
    "t0-moe-us",
    "t0-us",
    "table",
    "tables",
    "tasks",
    "threads",
    "ties",
    "tiles",
    "time",
    "times",
    "title",
    "tokens",
    "top",
    "tp",
    "url",
    "usage",
    "value",
    "verbose",
    "version",
    "vocab",
    "wait",
    "warm",
    "warmup",
    "weights-gib",
    "widths",
    "with",
    "with-port",
    "worker-exe",
    "workers",
    "z",
];

/// Flags read where the test's reading of the sources does not see their names: `run --image FILE` is read from the flags themselves, each one given.
const ALSO_READ: &[&str] = &["image"];

/// The fewest single-letter changes (a letter put in, left out or changed) that make `a` into `b`.
fn changes(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut left_up = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (left_up + usize::from(x != y)).min(up + 1).min(row[j] + 1);
            left_up = up;
        }
    }
    row[b.len()]
}

/// A flag that is given and that nothing reads: its name, and the known flag nearest to it where one is near (`Args::unknown`).
#[derive(Debug, PartialEq, Eq)]
pub struct Unknown {
    pub flag: String,
    pub nearest: Option<&'static str>,
}

impl Unknown {
    /// The refusal, in words, as `prog` (glyd, glyd-engine) says it of `command`.
    pub fn refusal(&self, prog: &str, command: &str) -> String {
        let near = self.nearest.map(|n| format!(" Did you mean --{n}?")).unwrap_or_default();
        let lists = if crate::cmdtable::cmd(command).is_some() {
            format!("{prog} help {command} lists this command's flags")
        } else {
            format!("{prog} --help lists the commands")
        };
        format!("{command}: --{} is not a flag of {prog}'s, and nothing was started.{near} {lists}", self.flag)
    }
}

#[derive(Clone)]
pub struct Args {
    pub pos: Vec<String>,
    pub flags: Vec<(String, Option<String>)>,
}

impl Args {
    pub fn parse() -> Args {
        Args::from(std::env::args().skip(1))
    }

    pub fn from(args: impl IntoIterator<Item = String>) -> Args {
        let (mut pos, mut flags) = (Vec::new(), Vec::new());
        let mut it = args.into_iter();
        while let Some(a) = it.next() {
            if a == "-p" {
                // (glyd run's short form of --prompt)
                flags.push(("prompt".to_string(), it.next()));
            } else if let Some(f) = a.strip_prefix("--") {
                // `--flag=value` as well
                if let Some((k, v)) = f.split_once('=') {
                    flags.push((k.to_string(), Some(v.to_string())));
                    continue;
                }
                // (the command is the first word: its own reading of the flag where it has one, else the list's)
                let own = BY_COMMAND.iter().find(|(c, k, _)| *k == f && pos.first().map(String::as_str) == Some(*c));
                let v = if own.map_or(!SWITCHES.contains(&f), |x| x.2) { it.next() } else { None };
                flags.push((f.to_string(), v));
            } else {
                pos.push(a);
            }
        }
        Args { pos, flags }
    }

    pub fn flag(&self, name: &str) -> Option<&str> {
        self.flags.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_deref().unwrap_or(""))
    }

    /// These arguments with `--NAMES[0] VALUE` in place of any of the names given (a flag's other names too).
    pub fn with(&self, names: &[&str], value: String) -> Args {
        let mut a = self.clone();
        a.flags.retain(|(k, _)| !names.contains(&k.as_str()));
        a.flags.push((names[0].to_string(), Some(value)));
        a
    }

    /// The first flag given that no command reads (`KNOWN`, the switches, the commands' table), with the nearest flag that one does: of the flags the command takes by
    /// the table first, then of all. Near is a third of the name's letters changed, or two.
    pub fn unknown(&self) -> Option<Unknown> {
        let names = |f: &'static crate::cmdtable::Flag| std::iter::once(f.name).chain(f.also.iter().copied());
        let table = || crate::cmdtable::FLAGS.iter().chain(crate::cmdtable::CMDS.iter().flat_map(|c| c.own)).flat_map(names);
        let all = || KNOWN.iter().chain(ALSO_READ).chain(SWITCHES).copied().chain(BY_COMMAND.iter().map(|x| x.1)).chain(table());
        let (flag, _) = self.flags.iter().find(|(k, _)| !k.is_empty() && !all().any(|n| n == k))?;
        let own: Vec<&'static str> = self.pos.first().and_then(|c| crate::cmdtable::cmd(c)).map_or(Vec::new(), |c| c.all_flags().flat_map(names).collect());
        // (`--max_tokens` is `--max-tokens`: the one change a name written with the other mark needs)
        let near = |names: &mut dyn Iterator<Item = &'static str>| {
            names
                .map(|n| (changes(&flag.replace('_', "-"), n), n))
                .filter(|(d, n)| *d <= (flag.len().max(n.len()) / 3).max(2) && *d < n.len())
                .min_by_key(|(d, _)| *d)
        };
        let nearest = match (near(&mut own.into_iter()), near(&mut all())) {
            (Some(o), Some(a)) => Some(if o.0 <= a.0 { o.1 } else { a.1 }),
            (o, a) => o.or(a).map(|x| x.1),
        };
        Some(Unknown { flag: flag.clone(), nearest })
    }

    pub fn has(&self, name: &str) -> bool {
        self.flags.iter().any(|(k, _)| k == name)
    }

    pub fn num<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T> {
        match self.flag(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| Error(format!("--{name} {v}: not a number"))),
        }
    }

    /// The first of two names for one flag (`--context`, `--ctx`).
    pub fn either<T: std::str::FromStr>(&self, a: &str, b: &str, default: T) -> Result<T> {
        if self.has(a) {
            self.num(a, default)
        } else {
            self.num(b, default)
        }
    }

    pub fn need(&self, i: usize, what: &str) -> Result<&str> {
        self.pos.get(i).map(String::as_str).ok_or_else(|| Error(format!("missing {what} (glyd-engine --help)")))
    }

    pub fn layout(&self) -> Result<Option<Layout>> {
        match self.flag("layout") {
            None | Some("auto") => Ok(None),
            Some("mma") => Ok(Some(Layout::Tiered)),
            Some("mma12") => Ok(Some(Layout::Twelve)),
            Some("a") => Ok(Some(Layout::Compact)),
            Some("i6") => Ok(Some(Layout::Int6)),
            Some("i5") => Ok(Some(Layout::Int5)),
            Some("i4") => Ok(Some(Layout::Int4)),
            Some("i4x") => Ok(Some(Layout::Int4H)),
            Some("i3") => Ok(Some(Layout::Int3)),
            Some(other) => Err(Error(format!("--layout {other}: auto, mma, mma12, a, i6, i5, i4, i4x or i3"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_with_values_and_switches() {
        let a = Args::from(["run", "Qwen/Qwen3-8B", "--prompt", "Say hi", "--no-think", "--context=4096", "--port", "8001"].map(String::from));
        assert_eq!(a.pos, ["run", "Qwen/Qwen3-8B"]);
        assert_eq!((a.flag("prompt"), a.has("no-think"), a.flag("no-think")), (Some("Say hi"), true, Some("")));
        assert_eq!(a.either("context", "ctx", 8192usize).unwrap(), 4096);
        assert_eq!(a.num("port", 8000u16).unwrap(), 8001);
        assert_eq!(Args::from(["x", "--ctx", "2048"].map(String::from)).either("context", "ctx", 8192usize).unwrap(), 2048);
        // (a switch takes no value: `--yes` before `--prompt` took the prompt flag as its value, and the run read none)
        let y = Args::from(["run", "m:penguin", "--yes", "--prompt", "Hello", "--max-tokens", "4"].map(String::from));
        assert_eq!((y.pos.len(), y.has("yes"), y.flag("prompt"), y.flag("max-tokens")), (2, true, Some("Hello"), Some("4")));
        assert!(Args::from(["x", "--layout", "tiny"].map(String::from)).layout().is_err());
        // (the layouts by name: the block ones are the lossy levels')
        for (name, layout) in [
            ("mma", Layout::Tiered),
            ("mma12", Layout::Twelve),
            ("a", Layout::Compact),
            ("i6", Layout::Int6),
            ("i5", Layout::Int5),
            ("i4", Layout::Int4),
            ("i3", Layout::Int3),
        ] {
            assert_eq!(Args::from(["x", "--layout", name].map(String::from)).layout().unwrap(), Some(layout), "{name}");
            assert_eq!(layout.name(), if layout == Layout::Compact { "mma" } else { name }, "{name}");
        }
        assert!(Args::from(["x", "--port", "abc"].map(String::from)).num("port", 1u16).is_err());
    }

    /// A flag read as a switch takes no value: `bench --bar A B --stale-ok --noise 0.03` gave `--noise` to `--stale-ok` and read no noise.
    #[test]
    fn a_switch_leaves_the_next_word_alone() {
        let a = Args::from(["bench", "--bar", "a.json", "b.json", "--stale-ok", "--noise", "0.03"].map(String::from));
        assert_eq!((a.pos.len(), a.has("stale-ok"), a.flag("noise")), (3, true, Some("0.03")));
        // (the switches of the commands a release build has too: doctor, qwenget, run and serve's expert cache, qwenserve)
        let both = ["stale-ok", "no-logs", "best", "cpu-pin", "device-plan", "p2p", "no-side", "no-stream"];
        for s in both {
            let a = Args::from(["run", "m", &format!("--{s}"), "--context", "4096"].map(String::from));
            assert_eq!((a.pos.len(), a.flag(s), a.flag("context")), (2, Some(""), Some("4096")), "--{s}");
        }
        // (a switch of one command that names a value in another: `packcheck --engine --scratch DIR` beside `bench --engine NAME`)
        for (cmd, s) in [("packcheck", "engine"), ("tiercheck", "report"), ("doctor", "report"), ("storebench", "plan"), ("calibrate-experts", "synthetic")] {
            let a = Args::from([cmd, &format!("--{s}"), "--scratch", "d"].map(String::from));
            assert_eq!((a.flag(s), a.flag("scratch")), (Some(""), Some("d")), "{cmd} --{s}");
        }
        let b = Args::from(["bench", "--engine", "llama.cpp", "--report", "out"].map(String::from));
        assert_eq!((b.flag("engine"), b.flag("report")), (Some("llama.cpp"), Some("out")));
    }

    /// The names the sources give `call` (`a.has("`): a development build's, every command's.
    #[cfg(feature = "dev")]
    fn read_by(call: &str) -> std::collections::BTreeSet<String> {
        fn files(d: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    files(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("args.rs") {
                    out.push(p);
                }
            }
        }
        let mut all = Vec::new();
        files(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut all);
        let mut names = std::collections::BTreeSet::new();
        for f in all {
            // (a call the formatter broke after its bracket is one call: the white space there is dropped)
            let (mut t, mut open) = (String::new(), false);
            for c in std::fs::read_to_string(&f).unwrap().chars() {
                if !(open && c.is_whitespace()) {
                    open = c == '(';
                    t.push(c);
                }
            }
            for (at, _) in t.match_indices(call) {
                // (`a.has(`, the arguments' own name everywhere, and not `data.has(`)
                let whole = !call.starts_with('a') || !t[..at].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_');
                let name = t[at + call.len()..].split('"').next().unwrap_or("");
                if whole && !name.is_empty() && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
                    names.insert(name.to_string());
                }
            }
        }
        names
    }

    /// The calls the sources read a flag by (`read_anyhow`).
    #[cfg(feature = "dev")]
    const READERS: &[&str] =
        &[".has(\"", ".flag(\"", ".num(\"", ".either(\"", "num(\"", "list(\"", "size(\"", "secs(\"", "number(&[\"", "count(&[\"", "forfin[\""];

    /// The names the sources read a flag by, every way they do: the readers' own calls, the readers a command makes for itself (`num("steps", 4)`, `list("devices")`,
    /// `number(&["temperature", "temp"])`) and the names a loop passes on (`for f in ["ctx", "layout"]`), each name of a call that takes several.
    #[cfg(feature = "dev")]
    fn read_anyhow() -> std::collections::BTreeSet<String> {
        fn files(d: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    files(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("args.rs") {
                    out.push(p);
                }
            }
        }
        let mut all = Vec::new();
        files(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut all);
        let mut names = std::collections::BTreeSet::new();
        for f in all {
            // (no white space: a call the formatter broke over lines is one call, and a loop's words run together)
            let t: String = std::fs::read_to_string(&f).unwrap().chars().filter(|c| !c.is_whitespace()).collect();
            for call in READERS {
                for (at, _) in t.match_indices(call) {
                    // (a reader a command made is the whole word: `num("`, not `checksum("`)
                    if !call.starts_with('.') && t[..at].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
                        continue;
                    }
                    let mut rest = &t[at + call.len()..];
                    while let Some((name, after)) = rest.split_once('"') {
                        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
                            break;
                        }
                        names.insert(name.to_string());
                        match after.strip_prefix(",\"") {
                            Some(next) => rest = next,
                            None => break,
                        }
                    }
                }
            }
        }
        names
    }

    /// `KNOWN` is the flags the sources read, each and no other: a flag a command reads and the list lacks would be refused as one nothing reads. Where this fails
    /// the list to put in its place is printed.
    #[cfg(feature = "dev")]
    #[test]
    fn every_flag_the_sources_read_is_known() {
        let table: Vec<&str> = crate::cmdtable::FLAGS.iter().flat_map(|f| std::iter::once(f.name).chain(f.also.iter().copied())).collect();
        let read: Vec<String> = read_anyhow().into_iter().filter(|n| !table.contains(&n.as_str()) && !ALSO_READ.contains(&n.as_str())).collect();
        let lines: Vec<String> = read.iter().map(|n| format!("    \"{n}\",")).collect();
        assert!(read.iter().map(String::as_str).eq(KNOWN.iter().copied()), "KNOWN is not the flags the sources read; it is:\n{}", lines.join("\n"));
        // (the names given by hand are flags the reading does not see, and no flag of the table's is a development command's alone)
        assert!(ALSO_READ.iter().all(|n| !read_anyhow().contains(*n)), "{ALSO_READ:?}");
    }

    /// Every known flag (`KNOWN`, the switches, the table's), given to each command of the table that the engine runs: taken where the table lists it for the
    /// command, else refused naming exactly the commands that take it (a development command's where none does). `fit --port`, `run --users`, `pull --context`
    /// and `ls --lora` were taken and did nothing.
    #[test]
    fn every_command_refuses_every_flag_it_does_not_take() {
        use crate::cmdtable::{refuse_flag, CMDS};
        let table = CMDS.iter().flat_map(|c| c.all_flags()).flat_map(|f| std::iter::once(f.name).chain(f.also.iter().copied()));
        let known: std::collections::BTreeSet<&str> = KNOWN
            .iter()
            .chain(ALSO_READ)
            .chain(SWITCHES)
            .copied()
            .chain(BY_COMMAND.iter().map(|x| x.1))
            .chain(crate::cmdtable::FLAGS.iter().map(|f| f.name))
            .chain(table)
            .collect();
        let engine: Vec<&crate::cmdtable::Cmd> = CMDS.iter().filter(|c| crate::entry::COMMANDS.contains(&c.name)).collect();
        assert!(engine.len() >= 24, "{}", engine.len());
        let (mut taken, mut refused) = (0, 0);
        for c in engine {
            for f in &known {
                let takers: Vec<&str> = CMDS.iter().filter(|o| o.takes(f)).map(|o| o.name).collect();
                match refuse_flag("glyd", c.name, &[f]) {
                    None => {
                        assert!(c.takes(f), "glyd {} --{f}: taken, and the table does not list it", c.name);
                        taken += 1;
                    }
                    Some(e) => {
                        assert!(!c.takes(f) && e.starts_with(&format!("glyd {}: --{f} is not a flag of this command", c.name)), "glyd {} --{f}: {e}", c.name);
                        let named =
                            if takers.is_empty() { "a development command's".to_string() } else { format!("Those that take it: {}. ", takers.join(", ")) };
                        assert!(e.contains(&named) && !e.contains("glyd: glyd"), "glyd {} --{f}: {e}", c.name);
                        refused += 1;
                    }
                }
            }
            // (each flag the command takes is a flag the parser knows, read with a value or as a switch as the table says)
            for f in c.all_flags().filter(|f| !f.value.starts_with('[')) {
                for n in std::iter::once(f.name).chain(f.also.iter().copied()) {
                    let a = Args::from([c.name, "m", &format!("--{n}"), "word"].map(String::from));
                    assert_eq!(a.unknown(), None, "glyd {} --{n}", c.name);
                    assert_eq!(a.flag(n), Some(if f.value.is_empty() { "" } else { "word" }), "glyd {} --{n} {}: its value as the table says", c.name, f.value);
                }
            }
        }
        assert!(taken > 300 && refused > 5000, "{taken} {refused}");
    }

    /// The flags a command's own code reads are the flags the table says it takes: each file or function below is read for the commands named beside it, and
    /// every flag it reads is taken by each of them (where one is read for another command, it is named with the reason). A flag that a command reads and the
    /// table does not list would now be refused.
    #[cfg(feature = "dev")]
    #[test]
    fn the_flags_a_command_reads_are_the_flags_the_table_lists_for_it() {
        // (the file, its function or "" for all of it, the commands it is read for, the flags read there that are another command's)
        const READ_FOR: &[(&str, &str, &[&str], &[&str])] = &[
            ("doctor.rs", "", &["doctor"], &[]),
            ("connect.rs", "", &["connect"], &[]),
            ("costs.rs", "costs_json", &["costs", "preflight"], &[]),
            ("costs.rs", "tiers_cmd", &["rates"], &[]),
            ("bench.rs", "", &["bench"], &[]),
            ("plan.rs", "", &["fit"], &[]),
            ("load_mode.rs", "", &["run", "serve", "service", "fit"], &[]),
            ("kv_host.rs", "", &["serve", "service", "fit"], &[]),
            ("offload.rs", "offload_args", &["run", "serve"], &[]),
            ("models.rs", "ls_in", &["ls"], &[]),
            ("models.rs", "names_cmd", &["names"], &[]),
            ("variant.rs", "create_cmd", &["create"], &[]),
            ("service.rs", "run", &["service"], &[]),
            ("service.rs", "service_flags", &["service"], &[]),
            ("service.rs", "router_options", &["service"], &[]),
            ("service.rs", "queue_options", &["service"], &[]),
            ("service.rs", "wait_for_room_of", &["service"], &[]),
            ("service.rs", "port_of", &["run", "ps", "stop", "service"], &[]),
            ("service.rs", "ps", &["ps"], &[]),
            ("service.rs", "stop", &["stop"], &[]),
            ("service.rs", "attach", &["run"], &[]),
            ("cli.rs", "run", &["run"], &[]),
            ("cli.rs", "once_of", &["run"], &[]),
            ("cli.rs", "status_file", &["run", "serve"], &[]),
            ("cli.rs", "tagged", &["run", "serve", "prepare"], &[]),
            // (a machine named is `fit`'s: these plan for the computer they run on)
            ("cli.rs", "degrade_gate", &["run", "serve", "prepare"], &["machine"]),
            ("cli.rs", "load_lossy", &["run", "serve"], &[]),
            ("cli.rs", "open_lossy", &["run", "serve"], &[]),
            ("cli.rs", "load_cpu", &["run", "serve"], &[]),
            ("cli.rs", "draft_dir", &["run", "serve", "fit", "prepare", "preflight"], &[]),
            ("cli.rs", "sampling_defaults", &["run", "serve", "service"], &[]),
            ("cli.rs", "template_file", &["run", "serve", "service"], &[]),
            ("cli.rs", "users_of", &["serve", "service", "fit", "bench"], &[]),
            ("cli.rs", "serve", &["serve"], &[]),
            ("cli.rs", "serve_two", &["serve"], &[]),
            ("cli.rs", "serve_lossy", &["serve"], &[]),
            ("cli.rs", "access_check", &["serve", "service"], &[]),
            ("cli.rs", "access_notes", &["serve"], &[]),
            ("cli.rs", "listen_after", &["serve"], &[]),
            ("cli.rs", "also_on_ollamas_port", &["serve"], &[]),
            ("cli.rs", "operator_of", &["serve", "service"], &[]),
            ("cli.rs", "knobs_of", &["serve", "service"], &[]),
            ("cli.rs", "admission_of", &["serve", "service"], &[]),
            ("cli.rs", "responses_of", &["serve", "service"], &[]),
            ("cli.rs", "media_of", &["serve", "service"], &[]),
            ("cli.rs", "max_logprobs_of", &["serve", "service"], &[]),
            ("cli.rs", "supports", &["supports"], &[]),
            ("cli.rs", "preflight", &["preflight"], &[]),
            ("cli.rs", "check", &["preflight"], &[]),
        ];
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut missing = Vec::new();
        for (file, func, commands, others) in READ_FOR {
            let text = std::fs::read_to_string(src.join(file)).unwrap();
            let text = text.split("#[cfg(test)]\nmod tests").next().unwrap_or("");
            // (the function's lines: from its `fn NAME(` to the next function of the file)
            let lines: Vec<&str> = text.lines().collect();
            let is_fn = |l: &str| {
                l.trim_start().split("fn ").nth(1).is_some_and(|r| r.starts_with(|c: char| c.is_ascii_lowercase()) && !l.trim_start().starts_with("//"))
            };
            let named = |l: &str| is_fn(l) && l.split("fn ").nth(1).is_some_and(|r| r.starts_with(&format!("{func}(")) || r.starts_with(&format!("{func}<")));
            let body: String = if func.is_empty() {
                text.to_string()
            } else {
                // (the one that takes the arguments: a method of the same name is not it)
                let at = (0..lines.len())
                    .find(|&i| named(lines[i]) && lines[i..(i + 3).min(lines.len())].iter().any(|l| l.contains("Args")))
                    .unwrap_or_else(|| panic!("{file}: no fn {func} that takes the arguments"));
                let end = lines[at + 1..].iter().position(|l| is_fn(l)).map_or(lines.len(), |n| at + 1 + n);
                lines[at..end].join("\n")
            };
            let t: String = body.chars().filter(|c| !c.is_whitespace()).collect();
            let mut read = std::collections::BTreeSet::new();
            for call in READERS {
                for (at, _) in t.match_indices(call) {
                    if !call.starts_with('.') && t[..at].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
                        continue;
                    }
                    let mut rest = &t[at + call.len()..];
                    while let Some((name, after)) = rest.split_once('"') {
                        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
                            break;
                        }
                        read.insert(name.to_string());
                        match after.strip_prefix(",\"") {
                            Some(next) => rest = next,
                            None => break,
                        }
                    }
                }
            }
            assert!(!read.is_empty() || func.is_empty(), "{file} {func}: reads no flag (a function renamed?)");
            for f in read.iter().filter(|f| !others.contains(&f.as_str()) && !matches!(f.as_str(), "help" | "version")) {
                for c in *commands {
                    if !crate::cmdtable::cmd(c).is_some_and(|c| c.takes(f)) {
                        missing.push(format!("{c} --{f} ({file} {func})"));
                    }
                }
            }
        }
        assert!(missing.is_empty(), "read and not in the table, so refused:\n{}", missing.join("\n"));
    }

    /// A flag nothing reads is found, with the nearest that something does: of the command's own first.
    #[test]
    fn a_flag_nothing_reads_is_found_with_the_nearest_one() {
        let of = |w: &[&str]| Args::from(w.iter().map(|x| x.to_string())).unknown().map(|u| (u.flag, u.nearest));
        assert_eq!(of(&["run", "m", "--prompt", "Hi", "--no-think", "--context=4096", "--yes", "-p", "x", "--image", "a.png", "--temp", "0.2"]), None);
        assert_eq!(of(&["serve", "m", "--exact-reply"]), Some(("exact-reply".to_string(), Some("exact-replies"))));
        assert_eq!(of(&["serve", "m", "--no-such-flag"]), Some(("no-such-flag".to_string(), None)));
        assert_eq!(of(&["run", "m", "--max_tokens", "8"]), Some(("max_tokens".to_string(), Some("max-tokens"))));
        assert_eq!(of(&["fit", "m", "--contxt", "4096"]), Some(("contxt".to_string(), Some("context"))));
        assert_eq!(of(&["serve", "m", "--user", "2"]), Some(("user".to_string(), Some("users"))));
        // (the first one given, and every other flag of the line read as before)
        assert_eq!(of(&["serve", "m", "--port", "8001", "--nothink", "--zzz"]), Some(("nothink".to_string(), Some("no-think"))));
        // (a word that is nothing like a flag has no nearest: two letters are not near one)
        assert_eq!(of(&["serve", "m", "--qq"]), Some(("qq".to_string(), None)));
        assert_eq!((changes("context", "contxt"), changes("", "abc"), changes("exact-reply", "exact-replies"), changes("same", "same")), (1, 3, 3, 0));
        // (every switch and every flag a command reads its own way is known)
        assert!(SWITCHES.iter().chain(BY_COMMAND.iter().map(|x| &x.1)).all(|s| of(&["x", &format!("--{s}")]).is_none()));
    }

    /// Every flag the sources read with `has` alone is a switch of the parser's (fourteen were not: `--stale-ok`, `doctor --no-logs`, `packcheck --record`, ...).
    #[cfg(feature = "dev")]
    #[test]
    fn every_flag_read_with_has_alone_is_a_switch() {
        let valued: std::collections::BTreeSet<String> = [".flag(\"", ".num(\"", ".either(\""].iter().flat_map(|c| read_by(c)).collect();
        let lone: Vec<String> = read_by("a.has(\"").into_iter().filter(|n| !valued.contains(n) && !SWITCHES.contains(&n.as_str())).collect();
        assert!(lone.is_empty(), "read with has() alone and not in SWITCHES: {lone:?}");
    }
    /// Every switch is read by a command, or is passed by a script that the parser must keep it a switch for (the word after it is not its value): a switch nothing reads is
    /// removed (twenty-four were, with nothing in the tree naming them).
    #[cfg(feature = "dev")]
    #[test]
    fn every_switch_is_read_or_passed_by_a_script() {
        // (`tools/runpod/jobs/multigpu_job.sh` passes --p2p and --no-stream)
        const PASSED: &[&str] = &["p2p", "no-stream"];
        let read: std::collections::BTreeSet<String> = [".has(\"", ".flag(\"", ".num(\"", ".either(\""].iter().flat_map(|c| read_by(c)).collect();
        let dead: Vec<&str> = SWITCHES.iter().copied().filter(|s| !read.contains(*s) && !PASSED.contains(s)).collect();
        assert!(dead.is_empty(), "in SWITCHES and read by no command: {dead:?}");
    }

    /// A switch that one command reads for a value takes it there: `ceiling MODEL --fp8 80` read no percent (`--fp8` is `glmrandom`'s switch), and
    /// `quality --card REF CAND --bar wren` no level (`--bar` is `bench`'s).
    #[test]
    fn a_command_takes_the_value_of_a_flag_that_is_a_switch_elsewhere() {
        let c = Args::from(["ceiling", "m", "--fp8", "80", "--gpus", "8"].map(String::from));
        assert_eq!((c.pos.len(), c.num("fp8", 0u64).unwrap(), c.flag("gpus")), (2, 80, Some("8")));
        // (where it stays a switch: `glmrandom`'s, a development build's command and list)
        if cfg!(feature = "dev") {
            let g = Args::from(["glmrandom", "out", "--fp8", "--real", "--layers", "4"].map(String::from));
            assert_eq!((g.pos.len(), g.flag("fp8"), g.has("real"), g.flag("layers")), (2, Some(""), true, Some("4")));
        }
        let q = Args::from(["quality", "--card", "ref.json", "q4.json", "--level", "Q4_K_M", "--bar", "wren", "--out", "card.json"].map(String::from));
        assert_eq!((q.pos.len(), q.flag("bar"), q.flag("out")), (3, Some("wren"), Some("card.json")));
        let b = Args::from(["bench", "--bar", "a.json", "b.json"].map(String::from));
        assert_eq!((b.pos.len(), b.flag("bar")), (3, Some("")));
        assert_eq!(Args::from(["dsv4gen", "dir", "--score", "text.txt"].map(String::from)).flag("score"), Some("text.txt"));
    }

    /// Every switch the sources also read for a value names the command that does in `BY_COMMAND`.
    #[cfg(feature = "dev")]
    #[test]
    fn every_switch_read_for_a_value_names_its_command() {
        let valued: std::collections::BTreeSet<String> = [".flag(\"", ".num(\""].iter().flat_map(|c| read_by(c)).collect();
        let lone: Vec<&str> = SWITCHES.iter().copied().filter(|s| valued.contains(*s) && !BY_COMMAND.iter().any(|x| x.1 == *s && x.2)).collect();
        assert!(lone.is_empty(), "in SWITCHES and read for a value by a command BY_COMMAND does not name: {lone:?}");
    }
}
