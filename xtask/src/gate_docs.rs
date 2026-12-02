//! Fail if a milestone gate script has a step that the guide's page for it does not name.
//!
//!     cargo xtask gate-docs
//!
//! The steps are read from the script (benchmarks/gates/m1-gate.sh, m2-gate.sh): every `step PASS|FAIL|SKIP|INFO NAME` (a name like `plan:$m` is the step
//! `plan`) and REQUIRED_EXT. The page is docs/guide/src/gate.md (M1) or gate-m2.md (M2), which names each step in backticks. A step that is plumbing, not a
//! gate step, is in the gate's PLUMBING with the reason. Both directions are checked: a step on the page that the script no longer has is stale.
//!
//! This is scripts/check_gate_docs.py in Rust (the script through v0.35.1): the same reading, the same lines.

use crate::{fail, py, usage, Res};
use std::collections::BTreeSet;
use std::path::Path;

const PLUMBING_EXT: &str = "the line for a required result file that is missing: the files are named on the page";

/// A step that is not a gate step, and why.
type Plumbing = &'static [(&'static str, &'static str)];

/// (script, page, PLUMBING)
const GATES: [(&str, &str, Plumbing); 2] = [
    (
        "m1-gate.sh",
        "gate.md",
        &[
            ("jq", "the gate needs jq to read JSON: a missing tool, not a gate step"),
            ("glyd-version", "`glyd --version` must start: a precondition of every step"),
            ("ext", PLUMBING_EXT),
        ],
    ),
    (
        "m2-gate.sh",
        "gate-m2.md",
        &[
            ("jq", "the gate needs jq to read JSON: a missing tool, not a gate step"),
            ("curl", "the gate sends its requests with curl: a missing tool, not a gate step"),
            ("glyd-version", "`glyd --version` must start: a precondition of every step"),
            ("row", "a line of the model list that does not have its ten fields: the list is broken, not a gate step"),
            ("ext", PLUMBING_EXT),
        ],
    ),
];

/// The length of a name of `[a-z0-9]` then `[a-z0-9<more>]*` at the start of `s` (0: none).
fn name_len(s: &str, more: &str) -> usize {
    let b = s.as_bytes();
    if !b.first().is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit()) {
        return 0;
    }
    1 + b[1..].iter().take_while(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || more.as_bytes().contains(c)).count()
}

/// Every match of `pat` in `text` from left to right, as Python's re.finditer scans: `pat` gives (the match's length, what it captured) where one starts.
fn find_all<'a>(text: &'a str, pat: impl Fn(&'a str) -> Option<(usize, &'a str)>) -> Vec<&'a str> {
    let (mut out, mut i) = (Vec::new(), 0);
    while i <= text.len() {
        if !text.is_char_boundary(i) {
            i += 1;
            continue;
        }
        match pat(&text[i..]) {
            Some((n, got)) => {
                out.push(got);
                i += n.max(1);
            }
            None => i += 1,
        }
    }
    out
}

/// `` `([a-z0-9][a-z0-9.-]*)(?::[^`]*)?` ``: a name in backticks, with what follows its first colon (`plan:MODEL`, `plan:MODEL:LEVEL@CONTEXT`)
fn named(text: &str) -> Vec<&str> {
    find_all(text, |s| {
        let rest = s.strip_prefix('`')?;
        let n = name_len(rest, ".-");
        if n == 0 {
            return None;
        }
        let after = &rest[n..];
        let end = if let Some(more) = after.strip_prefix(':') {
            1 + more.find('`')?
        } else if after.starts_with('`') {
            0
        } else {
            return None;
        };
        Some((1 + n + end + 1, &rest[..n]))
    })
}

/// The script's steps (but its plumbing) and its required results.
fn steps(root: &Path, script: &str, plumbing: &[(&str, &str)]) -> Res<(BTreeSet<String>, BTreeSet<String>)> {
    let text = py::read(&root.join("benchmarks").join("gates").join(script))?;
    // `step (?:PASS|FAIL|SKIP|INFO) "?([a-z0-9][a-z0-9-]*)`
    let found: BTreeSet<String> = find_all(&text, |s| {
        let rest = s.strip_prefix("step ")?;
        let rest = ["PASS ", "FAIL ", "SKIP ", "INFO "].iter().find_map(|w| rest.strip_prefix(w))?;
        let quote = usize::from(rest.starts_with('"'));
        let n = name_len(&rest[quote..], "-");
        (n > 0).then(|| (s.len() - rest.len() + quote + n, &rest[quote..quote + n]))
    })
    .into_iter()
    .map(String::from)
    .collect();
    // `^REQUIRED_EXT="([^"]+)"` (a line's start)
    let ext = text.match_indices("REQUIRED_EXT=\"").find_map(|(i, m)| {
        let line_start = i == 0 || text[..i].ends_with('\n');
        let v = &text[i + m.len()..];
        let end = v.find('"')?;
        (line_start && end > 0).then(|| &v[..end])
    });
    let Some(ext) = ext.filter(|_| !found.is_empty()) else {
        return Err(fail(format!("gate-docs: {script} no longer has the shape this reads (step lines, REQUIRED_EXT): fix the script")));
    };
    let inline = found.into_iter().filter(|s| !plumbing.iter().any(|(p, _)| p == s)).collect();
    Ok((inline, py::words(ext).map(String::from).collect()))
}

/// What is wrong between the script and its page, and the counts of its steps and required results.
fn check(root: &Path, script: &str, page_name: &str, plumbing: &[(&str, &str)]) -> Res<(Vec<String>, usize, usize)> {
    let page = py::read(&root.join("docs").join("guide").join("src").join(page_name))?;
    let on_page: BTreeSet<&str> = named(&page).into_iter().collect();
    let (inline, ext) = steps(root, script, plumbing)?;
    let mut bad = Vec::new();
    for s in inline.union(&ext) {
        if !on_page.contains(s.as_str()) {
            bad.push(format!("the gate step `{s}` is not on docs/guide/src/{page_name}"));
        }
    }
    // a step the page names in its tables that the script does not have
    let mut rows = BTreeSet::new();
    for line in py::lines(&page) {
        if line.starts_with("| `") {
            rows.extend(named(line.split('|').nth(1).unwrap_or("")));
        }
    }
    for s in rows {
        if !inline.contains(s) && !ext.contains(s) {
            bad.push(format!("docs/guide/src/{page_name} names `{s}`, which {script} no longer has"));
        }
    }
    Ok((bad, inline.len(), ext.len()))
}

fn run(root: &Path) -> Res<String> {
    let (mut bad, mut notes) = (Vec::new(), Vec::new());
    for (script, page, plumbing) in GATES {
        let (b, inline, ext) = check(root, script, page, plumbing)?;
        bad.extend(b);
        notes.push(format!("{script}: {inline} steps and {ext} required results are on the page"));
    }
    if !bad.is_empty() {
        return Err(fail(format!("gate-docs:\n  {}", bad.join("\n  "))));
    }
    Ok(format!("gate docs ok: {}\n", notes.join("; ")))
}

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    if !args.is_empty() {
        return Err(usage("usage: cargo xtask gate-docs"));
    }
    *out += &run(repo)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_names_as_the_script_did() {
        // (re.findall of the script's pattern gave these, run once on the same texts)
        assert_eq!(named("`plan:MODEL` `a b` `x`y` `.no` `ok-1.2` `c:` `d:e"), ["plan", "x", "ok-1.2", "c"]);
        assert_eq!(named("| `install` | `first-token:MODEL:LEVEL@CTX` |"), ["install", "first-token"]);
        assert_eq!(named("``a`"), ["a"]);
    }

    /// tests/gates: two small gate scripts and their pages, and what scripts/check_gate_docs.py said of them and of them changed a line here and there
    /// (recorded from the script once): the same lines, but for the name of the task where the script named itself.
    #[test]
    fn does_what_the_script_did() {
        let base = crate::record::read(&crate::record::folder("gates").join("base.txt"));
        let files: Vec<(&str, &str)> = base.0.iter().filter_map(|(h, t)| Some((h.strip_prefix("IN ")?, t.as_str()))).collect();
        let cases = crate::record::cases("gates", "");
        assert!(cases.len() >= 8, "{} cases", cases.len());
        for (name, c) in cases {
            let dir = std::env::temp_dir().join(format!("xtask-gate-docs-{}-{name}", std::process::id()));
            for (f, text) in &files {
                let text = if c.one("FILE").trim() == *f { text.replacen(c.one("FROM"), c.one("TO"), 1) } else { text.to_string() };
                std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
                std::fs::write(dir.join(f), text).unwrap();
            }
            let got = run(&dir);
            std::fs::remove_dir_all(&dir).unwrap();
            let said = match got {
                Ok(out) => (out, String::new(), 0),
                Err(e) => (String::new(), format!("{}\n", e.msg), 1),
            };
            let want = (c.one("STDOUT").to_string(), c.one("STDERR").replacen("check_gate_docs.py:", "gate-docs:", 1), c.exit());
            assert_eq!(said, want, "{name}");
        }
        assert!(run(&crate::repo()).unwrap().starts_with("gate docs ok: m1-gate.sh: "));
    }
}
