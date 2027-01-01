//! The guide's pages for people who come from another program (docs/guide/src/from-*.md): every command of Glyd's on them is read from the page itself, held to
//! be one that this glyd takes, and run on a small random model (run.rs). What is not run on the processor is in `ELSEWHERE`, with its reason. So a command that
//! is written on one of the pages is tested from then on, and one that this file does not know how to run fails it.

#[cfg(all(target_os = "linux", feature = "dev"))]
mod guide;
#[cfg(all(target_os = "linux", feature = "dev"))]
mod run;

use glyd_engine::args::Args;
use glyd_engine::cmdtable;

/// The pages, each with the fewest commands it is read to have (a reading that finds next to none is no test).
const PAGES: [(&str, usize); 4] = [("from-ollama.md", 25), ("from-llama-cpp.md", 25), ("from-lm-studio.md", 18), ("from-vllm.md", 25)];

/// Where a command that is not run on the processor is run.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Elsewhere {
    /// On the GPU job's card (run.rs, `what_the_moving_pages_say_for_a_gpu`).
    Gpu,
    /// Nowhere: held to the command line's own reading alone.
    Read,
}

/// The commands that are not run on the processor, by words they hold, and why.
const ELSEWHERE: &[(&str, Elsewhere, &str)] = &[
    ("--devices 0,1", Elsewhere::Read, "a model over two GPUs, and the machines of the checks have one"),
    ("--lora NAME=", Elsewhere::Gpu, "an adapter runs on a GPU: the CPU backend refuses it in words"),
    ("--max-loras N", Elsewhere::Gpu, "the adapters' places on a GPU"),
    ("--draft DIR", Elsewhere::Gpu, "a draft model guesses on a GPU: the CPU backend has none"),
    ("--kv-host-memory GIB", Elsewhere::Gpu, "the computer's memory behind a GPU's"),
    ("glyd code", Elsewhere::Read, "a terminal, and Glyd Code: code/walk.ts has them"),
];

/// Paths of other programs that the pages name as they name a route, `/...`.
const FOLDERS: &[&str] = &["/usr/share/ollama/.ollama/models"];

/// A command as a page has it: the variables set before it and its words after `glyd`.
#[derive(Clone, Debug, PartialEq)]
struct Command {
    vars: Vec<(String, String)>,
    words: Vec<String>,
}

impl Command {
    /// The command `text` is, where it is one of glyd's with a word after it.
    fn read(text: &str) -> Option<Command> {
        let (mut words, mut quoted) = (vec![String::new()], false);
        for c in text.chars() {
            match c {
                '"' => quoted = !quoted,
                ' ' if !quoted => words.push(String::new()),
                _ => words.last_mut().unwrap().push(c),
            }
        }
        words.retain(|w| !w.is_empty());
        let at = words.iter().position(|w| !matches!(w.split_once('='), Some((k, _)) if !k.is_empty() && !k.starts_with('-') && !k.contains(' ')))?;
        let vars = words.drain(..at).map(|w| w.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())).unwrap()).collect();
        (words.remove(0) == "glyd" && !words.is_empty()).then_some(Command { vars, words })
    }

    fn said(&self) -> String {
        self.vars.iter().map(|(k, v)| format!("{k}={v} ")).chain([format!("glyd {}", self.words.join(" "))]).collect()
    }

    fn elsewhere(&self) -> Option<Elsewhere> {
        ELSEWHERE.iter().find(|(words, ..)| self.said().contains(words)).map(|e| e.1)
    }
}

/// What a page has of Glyd's: its commands, each once, and the routes it names.
#[derive(Default)]
struct Page {
    commands: Vec<Command>,
    routes: Vec<String>,
}

impl Page {
    fn add(&mut self, c: Command) {
        if !self.commands.contains(&c) {
            self.commands.push(c);
        }
    }
}

/// A page's text, read: a line of a code block is a command; so is a piece of inline code that begins with `glyd `. In a table, whose first column is the other
/// program's, a flag alone (`--split CUTS`) or a variable of Glyd's alone (`GLYD_API_KEY`) goes with the command before it in its row, and a row of "the same
/// names" says that `glyd serve` has the first column's flags.
fn read(text: &str) -> Page {
    let (mut page, mut block) = (Page::default(), false);
    for line in text.lines() {
        if line.starts_with("```") {
            block = !block;
            continue;
        }
        if block {
            let code = line.split(" #").next().unwrap_or(line).trim();
            if !code.is_empty() {
                page.add(Command::read(code).unwrap_or_else(|| panic!("a line of a code block that is no command of Glyd's: {line}")));
            }
            continue;
        }
        let pieces = |s: &str| s.split('`').skip(1).step_by(2).map(str::to_string).collect::<Vec<_>>();
        let cells: Vec<&str> = line.strip_prefix('|').map_or(Vec::new(), |l| l.split('|').collect());
        if cells.get(1).is_some_and(|c| c.trim() == "the same names") {
            for flag in pieces(cells[0]) {
                let name = flag.trim_start_matches('-');
                let f = cmdtable::cmd("serve").unwrap().all_flags().find(|f| f.is(name)).unwrap_or_else(|| panic!("glyd serve has no {flag}: {line}"));
                page.add(Command::read(&format!("glyd serve MODEL {flag} {}", f.value)).unwrap());
            }
            continue;
        }
        let glyds = if cells.is_empty() { line.to_string() } else { cells[1..].join("|") };
        let mut last: Option<Command> = None;
        for p in pieces(&glyds) {
            let before = || last.clone().unwrap_or_else(|| panic!("`{p}` goes with no command: {line}"));
            if p.starts_with("glyd ") {
                last = Command::read(&p);
                page.add(last.clone().unwrap_or_else(|| panic!("`{p}` is not read: {line}")));
            } else if p.starts_with("--") && !cells.is_empty() {
                let mut c = before();
                c.words.extend(p.split(' ').map(str::to_string));
                page.add(c);
            } else if p.starts_with("GLYD_") {
                let mut c = before();
                // (in the place of the flag that says the same)
                let flag = |w: &String| w.strip_prefix("--").is_some_and(|n| cmdtable::FLAGS.iter().any(|f| f.is(n) && f.env() == p));
                if let Some(at) = c.words.iter().position(flag) {
                    c.words.drain(at..at + 2);
                }
                c.vars.push((p, "KEY".into()));
                page.add(c);
            } else if (p.starts_with('/') || p.starts_with("http://localhost")) && !FOLDERS.contains(&p.as_str()) && !page.routes.contains(&p) {
                page.routes.push(p);
            }
        }
    }
    page
}

fn page(name: &str) -> Page {
    let guide = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/guide/src");
    read(&std::fs::read_to_string(guide.join(name)).unwrap())
}

/// Why this glyd does not take the command, where it does not.
fn refusal(c: &Command) -> Option<String> {
    let a = Args::from(c.words.iter().cloned());
    let Some(name) = a.pos.first() else { return Some("no command".into()) };
    if cmdtable::cmd(name).is_none() {
        return Some(format!("{name} is no command"));
    }
    if let Some(u) = a.unknown() {
        return Some(u.refusal("glyd", name));
    }
    if let Some((k, _)) = c.vars.iter().find(|(k, _)| k.starts_with("GLYD_") && !cmdtable::FLAGS.iter().any(|f| f.env() == *k)) {
        return Some(format!("{k} is no variable of Glyd's"));
    }
    let flags: Vec<&str> = a.flags.iter().map(|(k, _)| k.as_str()).collect();
    let first = a.pos.get(1);
    let word = cmdtable::WORDS.iter().find(|(c, _)| c == name).filter(|_| first.is_some_and(|f| f.chars().all(|c| c.is_ascii_lowercase())));
    cmdtable::refuse_flag("glyd", name, &flags).or_else(|| word.filter(|(_, w)| !w.contains(&first.unwrap().as_str())).map(|_| format!("{name} {first:?}")))
}

/// Every command on the pages is one this glyd takes: a command, a flag of it, a word of it. And each entry of `ELSEWHERE` is of a command that is there.
#[test]
fn the_commands_of_the_moving_pages_are_taken() {
    let summary = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/guide/src/SUMMARY.md")).unwrap();
    let mut all = Vec::new();
    for (name, least) in PAGES {
        assert!(summary.contains(name), "{name} is not in the guide's list");
        let found = page(name).commands;
        assert!(found.len() >= least, "{name}: {} commands read", found.len());
        for c in &found {
            assert_eq!(refusal(c), None, "{name}: {}", c.said());
        }
        all.extend(found);
    }
    for (words, to, why) in ELSEWHERE {
        assert!(all.iter().any(|c| c.said().contains(words) && c.elsewhere() == Some(*to)), "no page has {words} ({why})");
    }
}

#[test]
fn a_page_is_read_whole() {
    let bad = |s: &str| refusal(&Command::read(s).unwrap()).is_some();
    assert!(bad("glyd serve MODEL --no-such-flag") && bad("A=b glyd run MODEL --users 4") && bad("glyd nothing") && bad("glyd service begin"));
    assert!(bad("GLYD_NO_SUCH=1 glyd ls") && !bad("GLYD_API_KEY=KEY glyd serve MODEL"));
    let p = read(
        "`glyd ls` and `/v1`\n```bash\nA=/b glyd run M \"a b\"   # said\n```\n| `other --x` | `glyd serve M --api-key K`, with `--split C`, or `GLYD_API_KEY` |\n\
         | `--max-logprobs` | the same names |\n",
    );
    let said: Vec<String> = p.commands.iter().map(Command::said).collect();
    assert_eq!(
        said,
        [
            "glyd ls",
            "A=/b glyd run M a b",
            "glyd serve M --api-key K",
            "glyd serve M --api-key K --split C",
            "GLYD_API_KEY=KEY glyd serve M",
            "glyd serve MODEL --max-logprobs N"
        ]
    );
    assert_eq!((p.routes, p.commands[1].words.len()), (vec!["/v1".to_string()], 3));
    for no_command in ["```\nollama ls\n```", "| `a` | `--split CUTS` |"] {
        assert!(std::panic::catch_unwind(|| read(no_command)).is_err(), "{no_command}");
    }
}
