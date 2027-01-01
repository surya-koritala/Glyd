//! The command line: positional words and `--flag value` pairs (a flag with no value where the command table says it is a switch: src/cmdtable.rs).

use crate::ffi::{Error, Result};
use crate::weights::Layout;

/// Retired, empty: whether a flag takes a value is the command table's (src/cmdtable.rs: a flag's value, or its line of `DEV_COMMAND_FLAGS`). A name here (a
/// branch's of before) is still read as a switch, and fails `the_old_lists_are_empty` with what to write in its place.
#[cfg(feature = "dev")]
const SWITCHES: &[&str] = &[];
#[cfg(not(feature = "dev"))]
const SWITCHES: &[&str] = &[];

/// Retired, empty: a command that reads a flag the other way is the command table's (a command's own flag there, or `DevFlag::but`). An entry here (a branch's
/// of before) is still read, and fails `the_old_lists_are_empty` with what to write in its place.
const BY_COMMAND: &[(&str, &str, bool)] = &[];

/// Retired, empty: every flag read is in the command table (src/cmdtable.rs: `FLAGS`, a command's own, or `DEV_COMMAND_FLAGS`), and a flag that is not is
/// refused (`Args::unknown`). A name here (a branch's of before) is still known, and fails `the_old_lists_are_empty` with what to write in its place.
pub const KNOWN: &[&str] = &[];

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
    /// The refusal, in words, as `prog` (glyd, glyd-engine) says it of `command`: in the words of the refusal of a flag that another command takes
    /// (`cmdtable::refuse_flag`: `glyd run: --port is not a flag of this command ...`), which this follows where no command takes the flag.
    pub fn refusal(&self, prog: &str, command: &str) -> String {
        let near = self.nearest.map(|n| format!(" Did you mean --{n}?")).unwrap_or_default();
        let lists = if crate::cmdtable::cmd(command).is_some() {
            format!("{prog} help {command} lists this command's flags")
        } else {
            format!("{prog} --help lists the commands")
        };
        format!("{prog} {command}: --{} is not a flag of this command, nor of any other, and nothing was started.{near} {lists}", self.flag)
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
            if a == "--" && pos.first().is_some_and(|c| c == "code") {
                // (`glyd code MODEL -- WORDS`: the rest is another program's, kept under no name as it is: `handed_on`)
                flags.extend(it.by_ref().map(|w| (String::new(), Some(w))));
            } else if a == "-p" {
                // (glyd run's short form of --prompt)
                flags.push(("prompt".to_string(), it.next()));
            } else if let Some(f) = a.strip_prefix("--") {
                // `--flag=value` as well
                if let Some((k, v)) = f.split_once('=') {
                    flags.push((k.to_string(), Some(v.to_string())));
                    continue;
                }
                // (the command is the first word: the table's reading of the flag for it, `cmdtable::takes_value`)
                let command = pos.first().map(String::as_str);
                let retired = BY_COMMAND.iter().find(|(c, k, _)| *k == f && command == Some(*c));
                let value = retired.map_or_else(|| crate::cmdtable::takes_value(command, f) && !SWITCHES.contains(&f), |x| x.2);
                let v = if value { it.next() } else { None };
                flags.push((f.to_string(), v));
            } else {
                pos.push(a);
            }
        }
        Args { pos, flags }
    }

    /// The words after `--` on the line of `glyd code`, which go to the program it opens; no other command has any.
    pub fn handed_on(&self) -> Vec<String> {
        let code = self.pos.first().is_some_and(|c| c == "code");
        self.flags.iter().filter(|(k, _)| code && k.is_empty()).filter_map(|(_, w)| w.clone()).collect()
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

    /// The first flag given that no command reads (the command table's, `cmdtable::every_name`), with the nearest flag that one does: of the flags the command takes
    /// by the table first, then of all. Near is a third of the name's letters changed, or two.
    pub fn unknown(&self) -> Option<Unknown> {
        let names = |f: &'static crate::cmdtable::Flag| std::iter::once(f.name).chain(f.also.iter().copied());
        let all = || crate::cmdtable::every_name().chain(KNOWN.iter().chain(SWITCHES).copied()).chain(BY_COMMAND.iter().map(|x| x.1));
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

    /// Flags a script passes that the parser must keep switches for (the word after one is not its value): `tools/runpod/jobs/multigpu_job.sh` passes --p2p and
    /// --no-stream.
    #[cfg(feature = "dev")]
    const PASSED: &[&str] = &["p2p", "no-stream"];

    /// Whether the table's commands read `name` with a value (`cmdtable::takes_value` with no line of `DEV_COMMAND_FLAGS`): None where none takes it.
    #[cfg(feature = "dev")]
    fn the_tables_way(name: &str) -> Option<bool> {
        let mut taken = crate::cmdtable::FLAGS.iter().chain(crate::cmdtable::CMDS.iter().flat_map(|c| c.own)).filter(|f| f.is(name)).peekable();
        taken.peek()?;
        Some(taken.any(|f| !f.value.is_empty()))
    }

    /// Every flag the sources read is in the command table (src/cmdtable.rs): a flag a command reads and the table lacks would be refused as one nothing reads.
    /// Every line of `DEV_COMMAND_FLAGS` is a flag the sources read (or a script passes), and one of a flag the table's commands take says what they do not (a
    /// development command reads it otherwise). Where this fails, the lines to add or to take out are said.
    #[cfg(feature = "dev")]
    #[test]
    fn every_flag_the_sources_read_is_known() {
        use crate::cmdtable::{every_name, DEV_COMMAND_FLAGS};
        let read = read_anyhow();
        let valued: std::collections::BTreeSet<String> = [".flag(\"", ".num(\"", ".either(\""].iter().flat_map(|c| read_by(c)).collect();
        let has = read_by("a.has(\"");
        let missing: Vec<String> = read
            .iter()
            .filter(|n| !every_name().any(|k| k == n.as_str()))
            .map(|n| format!("    DevFlag::{}(\"{n}\"),", if has.contains(n) && !valued.contains(n) { "switch" } else { "value" }))
            .collect();
        assert!(
            missing.is_empty(),
            "flags the sources read that the command table does not have: add each line to DEV_COMMAND_FLAGS (src/cmdtable.rs) at its place in the order, or, for \
             a command of the table, the flag to FLAGS (with .on) or to the command's own list:\n{}",
            missing.join("\n")
        );
        let idle: Vec<&str> = DEV_COMMAND_FLAGS.iter().map(|d| d.name).filter(|n| !read.contains(*n) && !PASSED.contains(n)).collect();
        assert!(idle.is_empty(), "lines of DEV_COMMAND_FLAGS that no source reads and no script passes: take them out: {idle:?}");
        let same: Vec<&str> = DEV_COMMAND_FLAGS.iter().filter(|d| d.but.is_empty() && the_tables_way(d.name) == Some(d.value)).map(|d| d.name).collect();
        assert!(same.is_empty(), "lines of DEV_COMMAND_FLAGS that say what the table's commands say: take them out: {same:?}");
    }

    /// SWITCHES, BY_COMMAND and KNOWN are retired: the command table says each flag once (src/cmdtable.rs). A line in one of them, a branch's of before, fails
    /// here with what to write in its place.
    #[test]
    fn the_old_lists_are_empty() {
        let mut old: Vec<String> = SWITCHES
            .iter()
            .map(|n| {
                format!(
                    "SWITCHES has \"{n}\": take it out; a flag of a command of the table is a switch where its value is \"\" there, and a development command's \
                     has the line DevFlag::switch(\"{n}\") in DEV_COMMAND_FLAGS (src/cmdtable.rs)"
                )
            })
            .collect();
        old.extend(KNOWN.iter().map(|n| {
            format!(
                "KNOWN has \"{n}\": take it out; a flag of a command of the table is its entry in FLAGS (.on) or in the command's own list, and a development \
                 command's the line DevFlag::value(\"{n}\") (or ::switch) in DEV_COMMAND_FLAGS (src/cmdtable.rs)"
            )
        }));
        old.extend(BY_COMMAND.iter().map(|(c, n, v)| {
            format!(
                "BY_COMMAND has (\"{c}\", \"{n}\", {v}): take it out; a command of the table reads its own flag as its entry says, and a development command \
                 that reads --{n} otherwise is named in .but(&[\"{c}\"]) on {n}'s line of DEV_COMMAND_FLAGS (src/cmdtable.rs)"
            )
        }));
        assert!(old.is_empty(), "{}", old.join("\n"));
    }

    /// Every known flag (the command table's, `cmdtable::every_name`), given to each command of the table that the engine runs: taken where the table lists it for the
    /// command, else refused naming exactly the commands that take it (a development command's where none does). `fit --port`, `run --users`, `pull --context`
    /// and `ls --lora` were taken and did nothing.
    #[test]
    fn every_command_refuses_every_flag_it_does_not_take() {
        use crate::cmdtable::{refuse_flag, CMDS};
        let known: std::collections::BTreeSet<&str> = crate::cmdtable::every_name().collect();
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
                        // (`run --host` is told what does it: the server that other computers reach)
                        let told = e.contains(&named) || (c.name, *f) == ("run", "host") && e.contains("glyd serve MODEL --host");
                        assert!(told && !e.contains("glyd: glyd"), "glyd {} --{f}: {e}", c.name);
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
            ("backend.rs", "", &["backend"], &[]),
            ("connect.rs", "", &["connect"], &[]),
            ("mcp/serve.rs", "", &["mcp"], &[]),
            ("code.rs", "", &["code"], &[]),
            ("costs.rs", "costs_json", &["costs", "preflight"], &[]),
            ("cli.rs", "pack_cmd", &["pack"], &[]),
            ("costs.rs", "tiers_cmd", &["rates"], &[]),
            // (the server a batch run starts is given the TLS flags empty: plain HTTP on 127.0.0.1, whatever the config file sets for serve)
            ("batch.rs", "", &["batch"], &["tls-cert", "tls-client-auth", "tls-client-ca", "tls-key"]),
            ("bench.rs", "", &["bench"], &[]),
            // (`--with` is `serve`'s: the plan of the first of two models that share the GPU is made there; `--draft-tokens` that of `run` and `serve`, for the places of a block draft model's guesses)
            ("plan.rs", "", &["fit"], &["with", "draft-tokens"]),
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
            ("service.rs", "port_of", &["run", "ps", "stop", "service", "mcp"], &[]),
            ("service.rs", "ps", &["ps"], &[]),
            ("service.rs", "stop", &["stop"], &[]),
            ("service.rs", "attach", &["run"], &[]),
            ("cli.rs", "run", &["run"], &[]),
            ("cli.rs", "once_of", &["run"], &[]),
            ("cli.rs", "status_file", &["run", "serve"], &[]),
            ("cli.rs", "tagged", &["run", "serve", "prepare"], &[]),
            // (a machine named is `fit`'s: these plan for the computer they run on)
            ("cli.rs", "gate_by", &["run", "serve", "prepare"], &["machine"]),
            ("cli.rs", "load_at", &["run", "serve"], &[]),
            ("cli.rs", "open_lossy", &["run", "serve"], &[]),
            // (`--share-weights` is `serve`'s, which loads here too and is refused with it)
            ("cli.rs", "load_cpu", &["run", "serve"], &["share-weights"]),
            ("cli.rs", "draft_dir", &["run", "serve", "fit", "prepare", "preflight"], &[]),
            ("cli.rs", "sampling_defaults", &["run", "serve", "service"], &[]),
            ("cli.rs", "template_file", &["run", "serve", "service"], &[]),
            ("cli.rs", "users_of", &["serve", "service", "fit", "bench"], &[]),
            ("cli.rs", "serve", &["serve"], &[]),
            ("cli.rs", "serve_two", &["serve"], &[]),
            ("cli.rs", "unix_check", &["serve"], &[]),
            ("cli.rs", "uds_of", &["serve"], &[]),
            ("cli.rs", "listener_setup", &["serve"], &[]),
            ("cli.rs", "serve_lossy", &["serve"], &[]),
            ("cli.rs", "access_check", &["serve", "service"], &[]),
            ("cli.rs", "access_notes", &["serve"], &[]),
            ("cli.rs", "listen_after", &["serve"], &[]),
            ("cli.rs", "platform_port", &["serve"], &[]),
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

    /// The words after `--` of `glyd code` are kept as they are, and none of them is a flag of Glyd's; every other command reads `--` as before.
    #[test]
    fn the_words_after_two_dashes_are_handed_on_by_code_alone() {
        let of = |w: &[&str]| Args::from(w.iter().map(|x| x.to_string()));
        let a = of(&["code", "m", "--dir", "x", "--", "--session", "s 1", "-p", "--web", "--", "--zzz"]);
        assert_eq!(a.handed_on(), ["--session", "s 1", "-p", "--web", "--", "--zzz"]);
        assert_eq!((a.pos.len(), a.flag("dir"), a.has("web"), a.has("prompt"), a.unknown()), (2, Some("x"), false, false, None));
        assert!(of(&["code", "m"]).handed_on().is_empty() && of(&["code", "--"]).handed_on().is_empty());
        assert!(of(&["run", "m", "--", "x", "--no-think"]).handed_on().is_empty() && of(&["run", "m", "--", "x", "--no-think"]).has("no-think"));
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
        // (every flag of the development commands is known)
        assert!(crate::cmdtable::DEV_COMMAND_FLAGS.iter().all(|d| of(&["x", &format!("--{}", d.name)]).is_none()));
    }

    /// Every flag the sources read with `has` alone is a switch of the parser's (fourteen were not: `--stale-ok`, `doctor --no-logs`, `packcheck --record`, ...).
    #[cfg(feature = "dev")]
    #[test]
    fn every_flag_read_with_has_alone_is_a_switch() {
        let valued: std::collections::BTreeSet<String> = [".flag(\"", ".num(\"", ".either(\""].iter().flat_map(|c| read_by(c)).collect();
        let lone: Vec<String> = read_by("a.has(\"").into_iter().filter(|n| !valued.contains(n) && crate::cmdtable::takes_value(None, n)).collect();
        assert!(
            lone.is_empty(),
            "read with has() alone and read with a value by the parser: a switch is DevFlag::switch in DEV_COMMAND_FLAGS, or a flag whose value is \"\" in the \
             command table (src/cmdtable.rs): {lone:?}"
        );
    }
    /// Every switch is read by a command, or is passed by a script that the parser must keep it a switch for (the word after it is not its value): a switch nothing reads is
    /// removed (twenty-four were, with nothing in the tree naming them).
    #[cfg(feature = "dev")]
    #[test]
    fn every_switch_is_read_or_passed_by_a_script() {
        let read: std::collections::BTreeSet<String> = [".has(\"", ".flag(\"", ".num(\"", ".either(\""].iter().flat_map(|c| read_by(c)).collect();
        let switches = crate::cmdtable::DEV_COMMAND_FLAGS.iter().filter(|d| !d.value).map(|d| d.name);
        let dead: Vec<&str> = switches.filter(|s| !read.contains(*s) && !PASSED.contains(s)).collect();
        assert!(dead.is_empty(), "switches of DEV_COMMAND_FLAGS read by no command: {dead:?}");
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
        let q = Args::from(
            ["quality", "--card", "ref.json", "q4.json", "--level", "Q4_K_M", "--bar", "wren", "--floor", "ref2.json", "--out", "card.json"].map(String::from),
        );
        assert_eq!((q.pos.len(), q.flag("bar"), q.flag("floor"), q.flag("out")), (3, Some("wren"), Some("ref2.json"), Some("card.json")));
        let b = Args::from(["bench", "--bar", "a.json", "b.json"].map(String::from));
        assert_eq!((b.pos.len(), b.flag("bar")), (3, Some("")));
        assert_eq!(Args::from(["dsv4gen", "dir", "--score", "text.txt"].map(String::from)).flag("score"), Some("text.txt"));
    }

    /// Every switch the sources also read for a value names the command that does: a command of the table that takes it with a value, or one its line of
    /// `DEV_COMMAND_FLAGS` names (`.but`).
    #[cfg(feature = "dev")]
    #[test]
    fn every_switch_read_for_a_value_names_its_command() {
        use crate::cmdtable::{dev_flag, takes_value, CMDS};
        let valued: std::collections::BTreeSet<String> = [".flag(\"", ".num(\""].iter().flat_map(|c| read_by(c)).collect();
        let named =
            |n: &str| dev_flag(n).is_some_and(|d| !d.value && !d.but.is_empty()) || CMDS.iter().any(|c| c.all_flags().any(|f| f.is(n) && !f.value.is_empty()));
        let lone: Vec<&String> = valued.iter().filter(|n| !takes_value(None, n) && !named(n)).collect();
        assert!(lone.is_empty(), "switches read for a value by a command DEV_COMMAND_FLAGS does not name (.but) and the table does not have: {lone:?}");
    }
}
