//! The tables of the guide's page on tools (docs/guide/src/tools.md, What works), made from the lines that the checks of the tools wrote.
//!
//!     cargo xtask tool-tables             # the tables written again between their marks on the page
//!     cargo xtask tool-tables --check     # they are what the lines say (scripts/check_tree.sh)
//!
//! A line is a run: benchmarks/gpu/*/results.jsonl, each with its `tool`, `version`, `date`, `model` and `passed`. A run's task is `agent` (a small project mended), `chat`
//! (two turns), or `long` (the longer project of tests/clients/agents_check.sh; its lines of before `task` have `turns`). A row is a tool's newest run at a task, by its date and, of
//! one day, by its place: a tool that did not pass has a row that says so, whoever edits the page. Each date leads to its record.

use crate::json::{Json, Num};
use crate::{fail, py, usage, Res};
use std::path::Path;

const PAGE: &str = "docs/guide/src/tools.md";

/// How the page names a tool that a check calls by its command.
const NAMES: &[(&str, &str)] = &[
    ("opencode", "OpenCode"),
    ("cline", "Cline"),
    ("openhands", "OpenHands"),
    ("goose", "Goose"),
    ("codex", "Codex CLI"),
    ("claude", "Claude Code"),
    ("continue", "Continue (cn)"),
    ("hermes", "Hermes Agent"),
    ("qwen-code", "Qwen Code"),
    ("kilo", "Kilo Code"),
    ("pi", "Pi"),
];

/// One run, and the folder of its record.
#[derive(Clone, Debug)]
struct Run {
    line: Json,
    record: String,
}

impl Run {
    fn text(&self, key: &str) -> &str {
        self.line.get(key).and_then(Json::str).unwrap_or("")
    }

    fn tool(&self) -> String {
        let t = self.text("tool");
        NAMES.iter().find(|(n, _)| *n == t).map_or(t, |(_, name)| name).replace('|', "\\|")
    }

    fn task(&self) -> &str {
        match self.text("task") {
            "" if self.line.get("turns").is_some() => "long",
            t => t,
        }
    }

    fn passed(&self) -> bool {
        self.line.get("passed") == Some(&Json::Bool(true))
    }

    /// Whether the model is a mixture of experts, by what its name says of the parameters a token reads (30B-A3B).
    fn experts(&self) -> bool {
        self.text("model").split(['-', ':', '/']).any(|w| w.strip_prefix('A').and_then(|w| w.strip_suffix('B')).is_some_and(|n| n.parse::<f64>().is_ok()))
    }

    fn percent(&self, key: &str) -> String {
        match self.line.get(key).and_then(Json::num) {
            Some(Num::Float(f)) => format!("{:.0}%", f * 100.0),
            Some(Num::Int(i)) => format!("{}%", i * 100),
            None => "-".into(),
        }
    }

    fn day(&self) -> String {
        let d = self.text("date");
        format!("[{d}](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/{})", self.record)
    }
}

/// The runs of a file's text; `record` is its folder's name.
fn runs_of(text: &str, record: &str) -> Res<Vec<Run>> {
    let mut out = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let line = Json::parse(l)?;
        // (a record of something else than tools)
        if line.get("tool").is_none() {
            continue;
        }
        let run = Run { line, record: record.to_string() };
        for key in ["version", "date", "model"] {
            if run.line.get(key).and_then(Json::str).is_none() {
                return Err(fail(format!("benchmarks/gpu/{record}/results.jsonl: a run of {} has no {key}", run.text("tool"))));
            }
        }
        if !matches!(run.line.get("passed"), Some(Json::Bool(_))) {
            return Err(fail(format!("benchmarks/gpu/{record}/results.jsonl: a run of {} does not say whether it passed", run.text("tool"))));
        }
        out.push(run);
    }
    Ok(out)
}

fn all(repo: &Path) -> Res<Vec<Run>> {
    let dir = repo.join("benchmarks/gpu");
    let entries = std::fs::read_dir(&dir).map_err(|e| fail(format!("{}: {e}", dir.display())))?;
    let mut names: Vec<String> =
        entries.filter_map(|e| e.ok()?.file_name().into_string().ok()).filter(|n| dir.join(n).join("results.jsonl").is_file()).collect();
    names.sort();
    let mut out = Vec::new();
    for n in names {
        out.extend(runs_of(&py::read(&dir.join(&n).join("results.jsonl"))?, &n)?);
    }
    Ok(out)
}

/// The newest run of each tool among `runs`, in the order the tools are first met.
fn newest<'a>(runs: impl Iterator<Item = &'a Run>) -> Vec<&'a Run> {
    let mut out: Vec<&Run> = Vec::new();
    for r in runs {
        match out.iter_mut().find(|o| o.tool() == r.tool()) {
            Some(o) if r.text("date") >= o.text("date") => *o = r,
            Some(_) => {}
            None => out.push(r),
        }
    }
    out
}

/// The table of a short task: a row a tool.
fn short(runs: &[Run], task: &str) -> String {
    let mut s = String::from("| Tool | Version | Ran on | Set up with | Passed |\n| :--- | :--- | :--- | :--- | :--- |\n");
    for r in newest(runs.iter().filter(|r| r.task() == task)) {
        let set_up = match r.text("set_up") {
            "by hand" | "" => "its own settings, for an OpenAI base URL".to_string(),
            line => format!("`{line}`"),
        };
        s += &format!("| {} | {} | {} | {set_up} | {} |\n", r.tool(), r.text("version"), r.day(), if r.passed() { "yes" } else { "no" });
    }
    s
}

/// The table of the longer task: a row an agent, a cell for each kind of model.
fn long(runs: &[Run]) -> String {
    let runs: Vec<&Run> = runs.iter().filter(|r| r.task() == "long").collect();
    let of = |experts: bool| newest(runs.iter().copied().filter(move |r| r.experts() == experts));
    let (dense, mixed) = (of(false), of(true));
    let mut s = String::from(
        "| Agent | Version | Ran on | Dense | Mixture of experts | Taken up again (dense, experts) |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n",
    );
    for last in newest(runs.iter().copied()) {
        let find = |l: &[&Run]| l.iter().find(|r| r.tool() == last.tool()).map(|r| (*r).clone());
        let cell = |r: &Option<Run>| match r {
            None => "not run".to_string(),
            Some(r) => {
                // (a run of an earlier version than the row's says which)
                let at = if r.text("version") == last.text("version") { String::new() } else { format!(" ({})", r.text("version")) };
                match r.passed() {
                    true => format!("{}, {}{at}", r.line.get("turns").map_or("-".into(), Json::text), r.percent("cached")),
                    false => format!("failed{at}"),
                }
            }
        };
        let again = |r: &Option<Run>| r.as_ref().filter(|r| r.passed()).map_or("-".to_string(), |r| r.percent("cached_when_resumed"));
        let (d, m) = (find(&dense), find(&mixed));
        s += &format!("| {} | {} | {} | {} | {} | {}, {} |\n", last.tool(), last.text("version"), last.day(), cell(&d), cell(&m), again(&d), again(&m));
    }
    s
}

/// `page` with the three tables between their marks.
fn page(page: &str, runs: &[Run]) -> Res<String> {
    let mut out = page.to_string();
    for (name, table) in [("agent", short(runs, "agent")), ("chat", short(runs, "chat")), ("long", long(runs))] {
        let (open, close) = (format!("<!-- made by cargo xtask tool-tables: {name} -->\n"), "<!-- end -->");
        let from = out.find(&open).ok_or_else(|| fail(format!("{PAGE}: no {}", open.trim_end())))? + open.len();
        let to = from + out[from..].find(close).ok_or_else(|| fail(format!("{PAGE}: no {close} after {}", open.trim_end())))?;
        out.replace_range(from..to, &format!("\n{table}\n"));
    }
    Ok(out)
}

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    let check = match args {
        [] => false,
        [a] if a == "--check" => true,
        _ => return Err(usage("xtask: tool-tables [--check]")),
    };
    let at = repo.join(PAGE);
    let old = py::read(&at)?;
    let new = page(&old, &all(repo)?)?;
    if check && new != old {
        return Err(fail(format!("{PAGE}: its tables are not what the runs in benchmarks/gpu/*/results.jsonl say: cargo xtask tool-tables")));
    }
    if new != old {
        py::write(&at, &new)?;
    }
    out.push_str(&format!("{PAGE}: the tables are the runs'\n"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINES: &str = r#"
{"tool": "Codex CLI", "version": "1.0", "date": "2026-12-01", "model": "a/M-30B-A3B:wren", "task": "agent", "set_up": "glyd connect codex --write", "passed": true}
{"tool": "llm", "version": "0.3", "date": "2026-12-01", "model": "a/M-30B-A3B:wren", "task": "chat", "set_up": "by hand", "passed": true}
{"tool": "codex", "version": "1.0", "date": "2026-12-02", "model": "a/M-30B-A3B-BF16:wren", "turns": 36, "cached": 0.919, "cached_when_resumed": 0.924, "passed": true}
{"tool": "codex", "version": "0.9", "date": "2026-12-01", "model": "a/M-4B-BF16", "turns": 24, "cached": 0.972, "cached_when_resumed": null, "passed": true}
"#;

    #[test]
    fn a_row_is_a_tools_newest_run() {
        let mut runs = runs_of(LINES, "one").unwrap();
        let day = |d: &str, at: &str| format!("[{d}](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/{at})");
        let row = |t: &str| t.lines().skip(2).map(str::to_string).collect::<Vec<_>>();
        assert_eq!(row(&short(&runs, "agent")), [format!("| Codex CLI | 1.0 | {} | `glyd connect codex --write` | yes |", day("2026-12-01", "one"))]);
        assert_eq!(row(&short(&runs, "chat")), [format!("| llm | 0.3 | {} | its own settings, for an OpenAI base URL | yes |", day("2026-12-01", "one"))]);
        assert_eq!(row(&long(&runs)), [format!("| Codex CLI | 1.0 | {} | 24, 97% (0.9) | 36, 92% | -, 92% |", day("2026-12-02", "one"))]);
        // (a newer run that did not pass: its row says so, and an older one that did not is not looked at)
        let failed = r#"{"tool": "codex", "version": "2.0", "date": "2026-12-09", "model": "a/M-30B-A3B:wren", "task": "long", "passed": false}
{"tool": "Codex CLI", "version": "2.0", "date": "2026-12-09", "model": "a/M-30B-A3B:wren", "task": "agent", "set_up": "by hand", "passed": false}
{"tool": "llm", "version": "0.1", "date": "2026-11-01", "model": "a/M-30B-A3B:wren", "task": "chat", "passed": false}"#;
        runs.extend(runs_of(failed, "two").unwrap());
        assert!(row(&short(&runs, "agent"))[0].ends_with("| no |") && row(&short(&runs, "chat"))[0].ends_with("| yes |"));
        assert_eq!(row(&long(&runs)), [format!("| Codex CLI | 2.0 | {} | 24, 97% (0.9) | failed | -, - |", day("2026-12-09", "two"))]);
    }

    #[test]
    fn a_line_that_does_not_say_what_a_row_needs_is_refused() {
        for (bad, says) in [
            (r#"{"tool": "x", "version": "1", "date": "2026-12-01", "model": "m"}"#, "whether it passed"),
            (r#"{"tool": "x", "date": "2026-12-01", "model": "m", "passed": true}"#, "no version"),
        ] {
            assert!(runs_of(bad, "r").unwrap_err().msg.contains(says), "{bad}");
        }
        assert!(runs_of("{\"name\": \"no tool\"}\n", "r").unwrap().is_empty());
        assert!(page("no marks", &[]).is_err());
    }

    /// The guide's page has the tables that the tree's own runs make.
    #[test]
    fn the_page_is_what_the_runs_say() {
        let mut out = String::new();
        main(&crate::repo(), &["--check".to_string()], &mut out).unwrap_or_else(|e| panic!("{}", e.msg));
    }
}
