//! A family name with no size (`glyd run gemma4`) picks the size for this computer: the largest size whose plan reaches the speed and the context floors (P4b). The plan is `fit`'s own (src/plan.rs `planned`:
//! the level and placement `run` would load, the speed predicted from the memory's bandwidth), so the pick is the size `glyd fit gemma4:SIZE` shows reaching them; nothing here sizes a model itself. A size
//! given (`gemma4:31b`), with or without a level (`gemma4:31b:wren`), is taken as it is; a level alone (`gemma4:wren`) is the level asked of every size.
//!
//! The floors: 10 tokens a second (a reader's pace, with room), and 8,192 tokens of context (the plan's preferred floor: a chat that holds a conversation). Where no size reaches both, the fastest that fits is taken and
//! the line says so; where none fits, the refusal says why for each size.
//!
//! Where the plan has no speed (a Mac, a computer with no graphics card) the size is the one that `glyd run` with no name would take of them, by the same function (`crate::code::first_of`): the largest that
//! a Mac's memory keeps up with, at a lower level where that helps, else the smallest.

use crate::args::Args;
use crate::models::{Entry, Family};

/// The least speed a pick reaches, tokens a second as the plan predicts them for one user and a short prompt.
pub const MIN_TOK_S: f64 = 10.0;
/// The least context a pick has.
pub const MIN_CONTEXT: usize = crate::plan::PREFERRED_CTX;

/// What the plan says of one size.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub size: String,
    pub repo: String,
    /// Parameters, in billions.
    pub params_b: f64,
    /// The level the plan takes for it.
    pub level: &'static str,
    pub context: usize,
    /// 0: the plan has no speed (a Mac's, the CPU backend's).
    pub tok_s: f64,
    /// Whether the entry is the manifest's default (it wins a tie).
    pub default: bool,
}

impl Row {
    fn reaches(&self) -> bool {
        self.tok_s >= MIN_TOK_S && self.context >= MIN_CONTEXT
    }
}

/// The pick, and what the other sizes came to.
#[derive(Debug, PartialEq)]
pub struct Choice {
    pub picked: Row,
    /// Both floors are reached (else the fastest size that fits is taken).
    pub floors_met: bool,
    /// The other sizes, by size: what the plan gave them (`4 tokens/s`) or why they do not fit.
    pub others: Vec<(String, String)>,
    /// The level that the pick is taken at, where that is not the plan's own of it.
    pub tag: Option<String>,
}

fn short(r: &Row) -> String {
    match r.tok_s > 0.0 {
        true => format!("{:.0} tokens/s, {} context", r.tok_s, r.context),
        false => format!("{} context", r.context),
    }
}

/// The pick among each size's plan (`rows`: a size and its plan, or why it has none).
pub fn pick(rows: Vec<(String, Result<Row, String>)>) -> Result<Choice, String> {
    let fit: Vec<&Row> = rows.iter().filter_map(|(_, r)| r.as_ref().ok()).collect();
    let best_of = |from: Vec<&Row>, key: &dyn Fn(&Row) -> f64| -> Option<Row> {
        from.into_iter().max_by(|a, b| key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal).then(a.default.cmp(&b.default))).cloned()
    };
    let (picked, floors_met) = match best_of(fit.iter().copied().filter(|r| r.reaches()).collect(), &|r| r.params_b) {
        Some(r) => (r, true),
        None => match best_of(fit, &|r| r.tok_s) {
            Some(r) => (r, false),
            None => {
                let why: Vec<String> = rows.iter().map(|(s, r)| format!("{s}: {}", r.as_ref().err().map_or("", String::as_str))).collect();
                return Err(why.join("; "));
            }
        },
    };
    Ok(Choice { others: others(rows, &picked), picked, floors_met, tag: None })
}

fn others(rows: Vec<(String, Result<Row, String>)>, picked: &Row) -> Vec<(String, String)> {
    rows.into_iter()
        .filter(|(s, _)| *s != picked.size)
        .map(|(s, r)| {
            let said = match r {
                Ok(r) => short(&r),
                Err(why) => why,
            };
            (s, said)
        })
        .collect()
}

/// The pick among `rows` where the plan has a speed for none of them, by `first`: of the sizes' names (`REPO[:tag]`) the one to take (`crate::code::first_of`). None: a size
/// has a speed, or none fits.
fn unpaced(rows: &[(String, Result<Row, String>)], tag: Option<&str>, first: First) -> Option<Choice> {
    let fit: Vec<&Row> = rows.iter().filter_map(|(_, r)| r.as_ref().ok()).filter(|r| r.tok_s == 0.0).collect();
    if rows.iter().any(|(_, r)| r.as_ref().is_ok_and(|r| r.tok_s > 0.0)) {
        return None;
    }
    let names: Vec<String> = fit.iter().map(|r| tag.map_or_else(|| r.repo.clone(), |t| format!("{}:{t}", r.repo))).collect();
    let (i, name, context, well) = first(&names)?;
    let took = crate::levels::split_tag(&name).1;
    let level = took.as_deref().and_then(|t| crate::levels::LEVELS.iter().find(|l| l.name == t)).map_or("penguin", |l| l.name);
    let picked = Row { level, context, ..fit[i].clone() };
    Some(Choice { others: others(rows.to_vec(), &picked), picked, floors_met: well, tag: took })
}

type First<'a> = &'a mut dyn FnMut(&[String]) -> Option<(usize, String, usize, bool)>;

/// The one line that says what was chosen and how to choose otherwise.
pub fn explain(family: &str, c: &Choice, machine: &str) -> String {
    let p = &c.picked;
    let floors = format!("{MIN_TOK_S:.0} tokens/s and {MIN_CONTEXT} tokens of context");
    let others: Vec<String> = c.others.iter().map(|(s, w)| format!("{s}: {w}")).collect();
    let rest = if others.is_empty() { String::new() } else { format!("; the others: {}", others.join("; ")) };
    let got = if p.tok_s > 0.0 { format!("about {}", short(p)) } else { format!("{} tokens of context", p.context) };
    let why = match (c.floors_met, p.tok_s > 0.0) {
        (true, true) => format!("the largest size that gets {floors} on {machine}"),
        (false, true) => format!("no size gets {floors} on {machine}: the fastest that fits"),
        (true, false) => format!("the largest size that is quick enough on {machine}"),
        (false, false) => format!("every size is slow on {machine}: the smallest"),
    };
    format!("{family} is {family}:{} ({}) at {}: {why}, {got}{rest}. To choose another: {family}:SIZE[:LEVEL]", p.size, p.repo, p.level)
}

/// The plan of every size of `fam` (at `tag`, a level asked, where there is one) on the machine `a` names (`--machine`, else this computer) with its `--context` and `--users`, through `fit`'s own
/// planner; the machine's name for the line.
pub fn rows(fam: &Family, tag: Option<&str>, a: &Args) -> (Vec<(String, Result<Row, String>)>, String) {
    let mut machine = String::new();
    let rows = fam
        .models
        .iter()
        .map(|e| {
            let model = match tag {
                Some(t) => format!("{}:{t}", e.repo),
                None => e.repo.clone(),
            };
            (e.size.clone(), row_of(e, &words(&model, a), &mut machine))
        })
        .collect();
    (rows, machine)
}

/// The words of the plan of `model` with those flags of `a` that a plan reads.
fn words(model: &str, a: &Args) -> Vec<String> {
    let flags = ["machine", "context", "users", "device"].into_iter().filter_map(|f| Some([format!("--{f}"), a.flag(f)?.to_string()]));
    ["fit".to_string(), model.to_string()].into_iter().chain(flags.flatten()).collect()
}

fn row_of(e: &Entry, words: &[String], machine: &mut String) -> Result<Row, String> {
    let a = &Args::from(words.iter().cloned());
    let planned = crate::plan::planned(a).map_err(|r| r.what)?;
    if machine.is_empty() {
        *machine = planned.machine.devices.first().map_or_else(|| "this computer".to_string(), |d| d.name.clone());
    }
    // (the refusal `run` would give, the machine's first: a size `run` would refuse is no size here)
    if let Some(r) = planned.refusal {
        return Err(r.what);
    }
    // (and one that Windows has no memory for: src/room.rs refuses its load)
    if let Some((need, programs)) = planned.programs(a).filter(|(need, p)| *need > p.most()) {
        let level = planned.plan.chosen.as_ref().map_or("", |c| c.level);
        return Err(crate::room::refusal(level, need, need - programs.most()).what);
    }
    match planned.plan.chosen {
        Some(c) => Ok(Row {
            size: e.size.clone(),
            repo: e.repo.clone(),
            params_b: planned.shape.params() / 1e9,
            level: c.level,
            context: c.context,
            tok_s: c.tok_s,
            default: e.default,
        }),
        None => Err(planned.refusal.map_or_else(|| "does not fit".to_string(), |r| r.what)),
    }
}

/// The size of `fam` for this computer, or the refusal; with the line that says it.
pub fn choose(fam: &Family, tag: Option<&str>, a: &Args) -> Result<(Choice, String), String> {
    let (rows, machine) = rows(fam, tag, a);
    let mut plan = |name: &str, context: Option<usize>| {
        let a = context.map_or_else(|| a.clone(), |n| a.with(&["context"], n.to_string()));
        crate::plan::fit_report(&Args::from(words(name, &a))).ok().map(|r| r.json)
    };
    let context = a.flag("context").and_then(|c| c.parse().ok());
    let unpaced = unpaced(&rows, tag, &mut |names| crate::code::first_of(names, context, &mut plan));
    let c = unpaced
        .map_or_else(|| pick(rows), Ok)
        .map_err(|why| format!("{}: no size fits {}: {why}", fam.name, if machine.is_empty() { "this computer" } else { &machine }))?;
    let line = explain(&fam.name, &c, if machine.is_empty() { "this computer" } else { &machine });
    Ok((c, line))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(size: &str, params_b: f64, tok_s: f64, context: usize, default: bool) -> (String, Result<Row, String>) {
        (size.to_string(), Ok(Row { size: size.to_string(), repo: format!("o/{size}"), params_b, level: "kestrel", context, tok_s, default }))
    }

    fn no(size: &str, why: &str) -> (String, Result<Row, String>) {
        (size.to_string(), Err(why.to_string()))
    }

    /// The largest size that reaches both floors; the others are named with what they came to.
    #[test]
    fn the_largest_size_that_reaches_the_floors() {
        let c = pick(vec![row("4b", 4.0, 90.0, 32768, false), row("12b", 12.0, 38.0, 32768, true), row("31b", 31.0, 4.0, 8192, false)]).unwrap();
        assert_eq!((c.picked.size.as_str(), c.floors_met), ("12b", true));
        assert_eq!(c.others, [("4b".to_string(), "90 tokens/s, 32768 context".to_string()), ("31b".to_string(), "4 tokens/s, 8192 context".to_string())]);
        // a size too slow, one with too little context, one that does not fit at all: each is passed over
        let c =
            pick(vec![row("4b", 4.0, 90.0, 32768, false), row("12b", 12.0, 38.0, 4096, true), row("31b", 31.0, 9.9, 32768, false), no("70b", "does not fit")])
                .unwrap();
        assert_eq!(c.picked.size, "4b");
        // exactly on the floors is reached
        assert!(pick(vec![row("12b", 12.0, MIN_TOK_S, MIN_CONTEXT, true)]).unwrap().floors_met);
        // a tie in size: the manifest's default
        assert_eq!(pick(vec![row("a", 8.0, 50.0, 8192, false), row("b", 8.0, 50.0, 8192, true)]).unwrap().picked.size, "b");
    }

    /// A Mac's plan has no speed: the size is the one that a chat with no name takes of them, at the level it takes, and its line says no speed.
    #[test]
    fn a_mac_takes_the_size_that_it_would_be_offered() {
        // (each size's plan as a Mac makes it, slow at the levels above `quick`)
        let choice = |quick: &[(&str, &str)], tag: Option<&str>| {
            let levels = ["penguin", "kestrel", "linnet", "wren"];
            let mut plan = |name: &str, context: Option<usize>| {
                let (repo, level) = crate::levels::split_tag(name);
                let level = level.unwrap_or_else(|| "penguin".into());
                let at = |l: &str| levels.iter().position(|x| *x == l);
                let slow = !quick.iter().any(|(r, l)| *r == repo && at(l) <= at(&level));
                let billions = if repo == "o/27b" { 27e9 } else { 3e9 };
                Some(serde_json::json!({"level": level, "context": context.unwrap_or(8192), "parameters": billions, "tokens_per_second": null,
                                        "placement": {"kind": "metal", "slow": slow}, "degrade": {"loads": true, "steps": []}}))
            };
            let rows = [row("3b", 3.0, 0.0, 8192, false), row("27b", 27.0, 0.0, 8192, true), no("70b", "does not fit")];
            unpaced(&rows, tag, &mut |names| crate::code::first_of(names, None, &mut plan)).unwrap()
        };
        let took = |c: &Choice| (c.picked.size.clone(), c.picked.level, c.tag.clone(), c.floors_met);
        let c = choice(&[("o/3b", "penguin")], None);
        assert_eq!(took(&c), ("3b".into(), "penguin", None, true));
        assert_eq!(c.others, [("27b".to_string(), "8192 context".to_string()), ("70b".to_string(), "does not fit".to_string())]);
        let line = explain("fam", &c, "this computer");
        assert!(line.contains("the largest size that is quick enough on this computer, 8192 tokens of context") && !line.contains("tokens/s"), "{line}");
        // a lower level of the larger one, where that is quick; every one slow: the smallest, at the level that reads the least
        assert_eq!(took(&choice(&[("o/3b", "penguin"), ("o/27b", "wren")], None)), ("27b".into(), "wren", Some("wren".into()), true));
        let slow = choice(&[], None);
        assert_eq!(took(&slow), ("3b".into(), "wren", Some("wren".into()), false));
        assert!(explain("fam", &slow, "this computer").contains("every size is slow on this computer: the smallest"));
        // a level that is asked of every size stays
        assert_eq!(took(&choice(&[("o/3b", "penguin"), ("o/27b", "wren")], Some("kestrel"))), ("3b".into(), "kestrel", Some("kestrel".into()), true));
        // where a plan has a speed the floors are what counts
        assert!(unpaced(&[row("3b", 3.0, 90.0, 8192, true)], None, &mut |_| unreachable!()).is_none());
    }

    /// Where no size reaches the floors the fastest that fits is taken, and the line says so; where none fits it is a refusal that says why for each.
    #[test]
    fn short_of_the_floors_the_fastest_that_fits_and_else_a_refusal() {
        let c = pick(vec![row("12b", 12.0, 6.0, 4096, true), row("31b", 31.0, 2.0, 4096, false)]).unwrap();
        assert_eq!((c.picked.size.as_str(), c.floors_met), ("12b", false));
        assert!(explain("gemma4", &c, "an RTX 4060 Laptop")
            .contains("no size gets 10 tokens/s and 8192 tokens of context on an RTX 4060 Laptop: the fastest that fits"));
        let e = pick(vec![no("12b", "12b needs 14 GiB"), no("31b", "31b needs 30 GiB")]).unwrap_err();
        assert_eq!(e, "12b: 12b needs 14 GiB; 31b: 31b needs 30 GiB");
    }

    /// One line that says the name, the size, the repo, the level, why, the speed and context, and how to choose otherwise.
    #[test]
    fn the_line_says_what_was_chosen_and_how_to_choose_otherwise() {
        let c = pick(vec![row("12b", 12.0, 38.4, 32768, true), row("31b", 31.0, 4.0, 8192, false)]).unwrap();
        let line = explain("gemma4", &c, "NVIDIA GeForce RTX 4080 SUPER");
        assert_eq!(
            line,
            "gemma4 is gemma4:12b (o/12b) at kestrel: the largest size that gets 10 tokens/s and 8192 tokens of context on NVIDIA GeForce RTX 4080 SUPER, about 38 tokens/s, 32768 context; the others: 31b: 4 tokens/s, 8192 context. To choose another: gemma4:SIZE[:LEVEL]"
        );
        assert!(!line.contains('\n'));
    }
}
