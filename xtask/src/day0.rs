//! The day-0 rate: of the releases of a quarter, how many ran on the night they appeared on the Hugging Face Hub, by their own builder or by the
//! generic reading, and how many were refused, gated or not read. The nightly check of new releases (scripts/new_releases.sh, ci.yml's job
//! `new-releases`) writes each night's releases to a file of its own (NIGHT.tsv: `ORG/NAME`, the day it was created, its outcome); `add` puts those the
//! record has not seen into the record (the branch `day0` of the repository, file day0.tsv) with the night they were first taken in, so a release keeps
//! its first night's outcome however it loads later; `page` writes the guide's table of the record (scripts/build_site.sh: docs/guide/src/day0-table.md,
//! included by the page day-0.md).
//!
//!     cargo xtask day0 add NIGHT.tsv RECORD.tsv --checked YYYY-MM-DD
//!     cargo xtask day0 page RECORD.tsv|- OUT.md
//!
//! An outcome is one of `builder` (recognised by its own builder), `generic` (recognised generically: no builder takes its type, its files are of the
//! class read from them), `refused`, `gated` (not read: the Hub asks for an accepted licence) and `unread` (not read for another reason). The day-0 rate
//! is the releases that ran over those that were read (builder, generic and refused); gated and unread ones are counted apart.

use crate::{fail, usage, Res};
use std::collections::BTreeMap;
use std::path::Path;

const USAGE: &str = "usage: cargo xtask day0 add NIGHT.tsv RECORD.tsv --checked YYYY-MM-DD | day0 page RECORD.tsv|- OUT.md";
const HEADER: &str = "repo\tcreated\tchecked\toutcome";
const OUTCOMES: [&str; 5] = ["builder", "generic", "refused", "gated", "unread"];
/// The releases listed one by one under the quarters' table: the newest.
const LISTED: usize = 20;

/// One release as the record holds it.
#[derive(Clone, Debug, PartialEq)]
struct Release {
    repo: String,
    created: String,
    checked: String,
    outcome: String,
}

pub fn main(args: &[String], out: &mut String) -> Res<()> {
    match args {
        [cmd, night, record, flag, checked] if cmd == "add" && flag == "--checked" => {
            let night_text = std::fs::read_to_string(night).map_err(|e| fail(format!("{night}: {e}")))?;
            let record_text = match std::fs::read_to_string(record) {
                Ok(t) => t,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(e) => return Err(fail(format!("{record}: {e}"))),
            };
            let (text, new, all) = add(&record_text, &night_text, checked)?;
            std::fs::write(record, text).map_err(|e| fail(format!("{record}: {e}")))?;
            *out += &format!("{record}: {new} new release(s) recorded, {all} in all\n");
            Ok(())
        }
        [cmd, record, page_file] if cmd == "page" => {
            let text = if record == "-" { None } else { Some(std::fs::read_to_string(record).map_err(|e| fail(format!("{record}: {e}")))?) };
            let releases = match &text {
                Some(t) => Some(parse_record(t)?),
                None => None,
            };
            if let Some(d) = Path::new(page_file).parent() {
                std::fs::create_dir_all(d).map_err(|e| fail(format!("{}: {e}", d.display())))?;
            }
            std::fs::write(page_file, page(releases.as_deref())).map_err(|e| fail(format!("{page_file}: {e}")))?;
            *out += &format!("{page_file}: {} release(s)\n", releases.map_or(0, |r| r.len()));
            Ok(())
        }
        _ => Err(usage(USAGE)),
    }
}

fn day(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10 && b[4] == b'-' && b[7] == b'-' && b.iter().enumerate().all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
}

fn outcome(s: &str, line: usize, file: &str) -> Res<String> {
    if OUTCOMES.contains(&s) {
        Ok(s.to_string())
    } else {
        Err(fail(format!("day0: {file} line {line}: outcome {s:?} is none of {}", OUTCOMES.join(", "))))
    }
}

/// The record's releases (its header line and lines starting `#` aside).
fn parse_record(text: &str) -> Res<Vec<Release>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') || line == HEADER {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let [repo, created, checked, o] = f[..] else {
            return Err(fail(format!("day0: the record, line {}: {} fields, not 4 ({HEADER})", i + 1, f.len())));
        };
        if !repo.contains('/') || !day(created) || !day(checked) {
            return Err(fail(format!("day0: the record, line {}: not ORG/NAME, YYYY-MM-DD, YYYY-MM-DD: {line:?}", i + 1)));
        }
        out.push(Release { repo: repo.into(), created: created.into(), checked: checked.into(), outcome: outcome(o, i + 1, "the record")? });
    }
    Ok(out)
}

/// The record with the night's releases it has not seen added (first night kept), sorted by the day each was created and its name; how many were new,
/// and how many it holds.
fn add(record: &str, night: &str, checked: &str) -> Res<(String, usize, usize)> {
    if !day(checked) {
        return Err(usage(format!("day0: --checked {checked:?}: a day, YYYY-MM-DD")));
    }
    let mut all: BTreeMap<String, Release> = parse_record(record)?.into_iter().map(|r| (r.repo.clone(), r)).collect();
    let mut new = 0;
    for (i, line) in night.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let [repo, created, o] = f[..] else {
            return Err(fail(format!("day0: the night's list, line {}: {} fields, not 3 (repo, created, outcome)", i + 1, f.len())));
        };
        if !repo.contains('/') || !day(created) {
            return Err(fail(format!("day0: the night's list, line {}: not ORG/NAME and YYYY-MM-DD: {line:?}", i + 1)));
        }
        let o = outcome(o, i + 1, "the night's list")?;
        if !all.contains_key(repo) {
            all.insert(repo.into(), Release { repo: repo.into(), created: created.into(), checked: checked.into(), outcome: o });
            new += 1;
        }
    }
    let mut rows: Vec<&Release> = all.values().collect();
    rows.sort_by(|a, b| (&a.created, &a.repo).cmp(&(&b.created, &b.repo)));
    let mut text = format!(
        "# The day-0 record: each release the nightly check of new releases took in (scripts/new_releases.sh), with the night it was first taken in and\n\
         # how it loaded then (builder, generic, refused, gated, unread). Written by ci.yml's job new-releases (cargo xtask day0 add); the guide's page\n\
         # \"Day-0 support\" is its table.\n{HEADER}\n"
    );
    for r in &rows {
        text += &format!("{}\t{}\t{}\t{}\n", r.repo, r.created, r.checked, r.outcome);
    }
    Ok((text, new, rows.len()))
}

/// A day's quarter, `2026 Q4`.
fn quarter(d: &str) -> String {
    let month: u32 = d[5..7].parse().unwrap_or(1);
    format!("{} Q{}", &d[..4], (month.max(1) - 1) / 3 + 1)
}

fn said(o: &str) -> &'static str {
    match o {
        "builder" => "ran, by its own builder",
        "generic" => "ran, read generically",
        "refused" => "refused",
        "gated" => "not read: gated",
        _ => "not read",
    }
}

/// The guide's table of the record: a row a quarter (by the day each release was created), the newest first, and the newest releases one by one.
/// `None`: the record could not be read when the page was built.
fn page(record: Option<&[Release]>) -> String {
    let Some(rs) = record else {
        return "The record could not be read when this page was built: it is the file `day0.tsv` of the repository's branch \
                [`day0`](https://github.com/surya-koritala/Glyd/blob/day0/day0.tsv).\n"
            .to_string();
    };
    if rs.is_empty() {
        return "No release is recorded yet.\n".to_string();
    }
    let mut q: BTreeMap<String, [usize; 5]> = BTreeMap::new();
    for r in rs {
        let k = OUTCOMES.iter().position(|o| *o == r.outcome).unwrap_or(4);
        q.entry(quarter(&r.created)).or_default()[k] += 1;
    }
    let first = rs.iter().map(|r| r.created.as_str()).min().unwrap_or_default();
    let last = rs.iter().map(|r| r.checked.as_str()).max().unwrap_or_default();
    let mut s = format!(
        "Releases recorded: {}, created from {first}; the last night recorded: {last}.\n\n\
         | Quarter | Releases | Ran, by their own builder | Ran, read generically | Refused | Gated | Not read | Day-0 rate |\n\
         | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        rs.len()
    );
    for (name, c) in q.iter().rev() {
        let (ran, read) = (c[0] + c[1], c[0] + c[1] + c[2]);
        let rate = match (ran * 100 + read / 2).checked_div(read) {
            Some(pct) => format!("{pct}% ({ran} of {read})"),
            None => "none read".to_string(),
        };
        s += &format!("| {name} | {} | {} | {} | {} | {} | {} | {rate} |\n", c.iter().sum::<usize>(), c[0], c[1], c[2], c[3], c[4]);
    }
    let mut newest: Vec<&Release> = rs.iter().collect();
    newest.sort_by(|a, b| (&b.created, &b.checked, &a.repo).cmp(&(&a.created, &a.checked, &b.repo)));
    s += &format!("\nThe newest releases ({}):\n\n| Release | Created | First taken in | Then |\n| :--- | :--- | :--- | :--- |\n", newest.len().min(LISTED));
    for r in newest.iter().take(LISTED) {
        s += &format!("| [{0}](https://huggingface.co/{0}) | {1} | {2} | {3} |\n", r.repo, r.created, r.checked, said(&r.outcome));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const NIGHT1: &str = "acme/Big-2\t2026-12-09\tbuilder\nacme/Odd-1\t2026-12-09\trefused\nlab/Gate-7\t2026-12-08\tgated\n";
    // (the next night: the check covers two days, so Big-2 is listed again and now refused; it keeps its first night's outcome)
    const NIGHT2: &str = "acme/Big-2\t2026-12-09\trefused\nlab/New-1\t2026-12-10\tgeneric\n";

    /// A release keeps the outcome of the first night that took it in; the next night adds only the releases the record has not seen; the record is
    /// sorted by the day each was created; adding the same night twice changes nothing.
    #[test]
    fn a_release_keeps_its_first_nights_outcome() {
        let (r1, new1, all1) = add("", NIGHT1, "2026-12-10").unwrap();
        assert_eq!((new1, all1), (3, 3));
        let (r2, new2, all2) = add(&r1, NIGHT2, "2026-12-11").unwrap();
        assert_eq!((new2, all2), (1, 4));
        let rows = parse_record(&r2).unwrap();
        let names: Vec<&str> = rows.iter().map(|r| r.repo.as_str()).collect();
        assert_eq!(names, ["lab/Gate-7", "acme/Big-2", "acme/Odd-1", "lab/New-1"]);
        let big = rows.iter().find(|r| r.repo == "acme/Big-2").unwrap();
        assert_eq!((big.outcome.as_str(), big.checked.as_str()), ("builder", "2026-12-10"));
        assert_eq!(rows.iter().find(|r| r.repo == "lab/New-1").unwrap().checked, "2026-12-11");
        let (r3, new3, _) = add(&r2, NIGHT2, "2026-12-12").unwrap();
        assert_eq!((new3, r3), (0, r2));
    }

    /// The page counts each quarter by the day its releases were created; the rate is the ones that ran over the ones read (gated and unread apart).
    #[test]
    fn the_page_says_each_quarters_rate() {
        let night = "a/One\t2026-09-30\tbuilder\nb/Two\t2026-10-01\tgeneric\nc/Three\t2026-11-02\trefused\nd/Four\t2026-12-05\tgated\n\
                     e/Five\t2026-12-06\tunread\nf/Six\t2026-12-07\tbuilder\n";
        let (rec, ..) = add("", night, "2026-12-08").unwrap();
        let p = page(Some(&parse_record(&rec).unwrap()));
        assert!(p.contains("| 2026 Q4 | 5 | 1 | 1 | 1 | 1 | 1 | 67% (2 of 3) |"), "{p}");
        assert!(p.contains("| 2026 Q3 | 1 | 1 | 0 | 0 | 0 | 0 | 100% (1 of 1) |"), "{p}");
        assert!(p.find("2026 Q4").unwrap() < p.find("2026 Q3").unwrap(), "the newest quarter first: {p}");
        assert!(p.contains("Releases recorded: 6, created from 2026-09-30; the last night recorded: 2026-12-08."), "{p}");
        assert!(p.contains("| [f/Six](https://huggingface.co/f/Six) | 2026-12-07 | 2026-12-08 | ran, by its own builder |"), "{p}");
        let only_gated = add("", "x/G\t2026-12-01\tgated\n", "2026-12-02").unwrap().0;
        assert!(page(Some(&parse_record(&only_gated).unwrap())).contains("| none read |"));
        assert!(page(None).contains("could not be read"));
        assert_eq!(page(Some(&[])), "No release is recorded yet.\n");
    }

    /// A line the task cannot read stops it, by the file and line: an outcome it does not know, a field too few, a day not written YYYY-MM-DD.
    #[test]
    fn a_line_it_cannot_read_stops_it() {
        assert!(add("", "a/B\t2026-12-01\tran\n", "2026-12-02").unwrap_err().msg.contains("outcome \"ran\""));
        assert!(add("", "a/B\t2026-12-01\n", "2026-12-02").unwrap_err().msg.contains("2 fields, not 3"));
        assert!(add("", "a/B\t1 Dec\tbuilder\n", "2026-12-02").is_err());
        assert_eq!(add("", "", "yesterday").unwrap_err().code, 2);
        assert!(parse_record("a/B\t2026-12-01\tbuilder\n").unwrap_err().msg.contains("3 fields, not 4"));
    }

    /// The task end to end on files: the record is made where there was none, and the page written from it.
    #[test]
    fn add_then_page_on_files() {
        let dir = std::env::temp_dir().join(format!("glyd-day0-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (night, rec, md) = (dir.join("night.tsv"), dir.join("day0.tsv"), dir.join("out/day0-table.md"));
        std::fs::write(&night, NIGHT1).unwrap();
        let s = |p: &std::path::Path| p.to_string_lossy().into_owned();
        let mut said = String::new();
        main(&["add".into(), s(&night), s(&rec), "--checked".into(), "2026-12-10".into()], &mut said).unwrap();
        main(&["page".into(), s(&rec), s(&md)], &mut said).unwrap();
        let p = std::fs::read_to_string(&md).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(said.contains("3 new release(s) recorded, 3 in all"), "{said}");
        assert!(p.contains("| 2026 Q4 | 3 | 1 | 0 | 1 | 1 | 0 | 50% (1 of 2) |"), "{p}");
        assert_eq!(main(&["page".into()], &mut said).unwrap_err().code, 2);
    }
}
