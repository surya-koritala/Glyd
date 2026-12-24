//! Two rules of the kernels, held by tests: what every family runs (the fuse pass, the row steps, each file of kernels/ that is not a family's) names no family in its
//! code, and the families' own files gain no kernel. A speed step belongs in a shared kernel, chosen by the kind of layer, the shape, the layout, the rows and the GPU.

use std::path::Path;

/// The kernels of each family's own file of kernels/, those a macro makes counted one by one (`crate::kt::NAMES`). The record only goes down: a kernel that a family needs is a
/// shared file's, for its kind of layer, and a file that lost one has its number lowered here.
const FAMILY_KERNELS: [(&str, usize); 9] = [
    ("dsv4.cu", 16),
    ("gemma4.cu", 1),
    ("glm.cu", 5),
    ("glm_cb.cu", 7),
    ("kimi.cu", 2),
    ("muse.cu", 3),
    ("nemotron.cu", 10),
    ("qwen35.cu", 8),
    ("qwen4x.cu", 68),
];

/// The families that have no row of their own in the support table (src/support.rs), whose rows' names are looked for too.
const OTHERS: [&str; 20] = [
    "apertus",
    "aya",
    "cohere",
    "command",
    "dots",
    "ergo",
    "exaone",
    "falcon",
    "gptoss",
    "granite",
    "inkling",
    "internlm",
    "lfm",
    "llama",
    "longcat",
    "minimax",
    "ministral",
    "olmo",
    "phi",
    "solar",
];

/// The families' names, lower case: the first word of each row's name in the support table, without its version, and `OTHERS`.
fn families() -> Vec<String> {
    let rows = crate::support::TABLE.iter().filter(|r| !["plain dense", "described layers"].contains(&r.name));
    let first = |n: &str| n.chars().take_while(char::is_ascii_alphabetic).collect::<String>().to_ascii_lowercase();
    rows.map(|r| first(r.name)).chain(OTHERS.map(String::from)).collect()
}

/// The words of a line of code, lower case: its identifiers and the words of its strings, cut at each `_` and before a capital that follows a small letter or a digit
/// (`Qwen35Row` is `qwen35` and `row`).
fn words(line: &str) -> Vec<String> {
    let (mut out, mut last) = (vec![String::new()], ' ');
    for c in line.chars() {
        if !c.is_ascii_alphanumeric() || (c.is_ascii_uppercase() && !last.is_ascii_uppercase()) {
            out.push(String::new());
        }
        if c.is_ascii_alphanumeric() {
            out.last_mut().unwrap().push(c.to_ascii_lowercase());
        }
        last = c;
    }
    out.retain(|w| !w.is_empty());
    out
}

/// The lines of `text` whose code names one of `families`, with or without a version after it. Not read: comments, `#include` lines (the kernels are one unit, which takes
/// in the families' files) and a Rust file's tests.
fn named(text: &str, families: &[String]) -> Vec<String> {
    let code = text.split("\n#[cfg(test)]").next().unwrap();
    let is = |w: &String| families.iter().any(|f| w.strip_prefix(f.as_str()).is_some_and(|v| v.chars().all(|c| c.is_ascii_digit())));
    let lines = code.lines().enumerate().filter(|(_, l)| !l.trim_start().starts_with("#include"));
    lines.filter(|(_, l)| words(l.split("//").next().unwrap()).iter().any(is)).map(|(i, l)| format!("{}: {}", i + 1, l.trim())).collect()
}

#[test]
fn the_shared_kernels_and_the_fuse_pass_name_no_family() {
    let (families, dir) = (families(), Path::new(env!("CARGO_MANIFEST_DIR")));
    let mut files: Vec<_> = ["src/dynamic/fuse.rs", "src/kern/steps.rs", "src/skinny.rs"].iter().map(|f| dir.join(f)).collect();
    for f in std::fs::read_dir(dir.join("kernels")).unwrap() {
        let path = f.unwrap().path();
        if !FAMILY_KERNELS.iter().any(|(f, _)| path.ends_with(f)) {
            files.push(path);
        }
    }
    assert!(files.len() > 20, "{files:?}");
    let mut found = Vec::new();
    for path in files {
        let text = std::fs::read_to_string(&path).unwrap();
        let name = path.file_name().unwrap().to_string_lossy();
        found.extend(named(&text, &families).into_iter().map(|l| format!("{name}:{l}")));
        found.extend((!named(&name, &families).is_empty()).then(|| format!("{name}: a file of one family's kernels, by its name")));
    }
    assert!(
        found.is_empty(),
        "what every family runs names a family: choose by the kind of layer, the shape, the layout, the rows and the GPU\n{}",
        found.join("\n")
    );
    // (and the pass is given no description, whose family it could read)
    let pass = include_str!("../dynamic/fuse.rs").split("\n#[cfg(test)]").next().unwrap();
    let code: String = pass.lines().map(|l| l.split("//").next().unwrap()).collect();
    assert!(!["ModelDesc", "Family", "family", "Config", "support"].iter().any(|w| code.contains(w)), "the fuse pass can reach a family's name");
}

#[test]
fn a_family_is_found_by_its_name_in_code_alone() {
    let f = families();
    for line in ["if m == \"granite\" {", "Kind::Qwen35Row => 1,", "extern \"C\" void glm_prep(int n) {", "x.is_gemma4()", "int LFM2 = 1;"] {
        assert_eq!(named(line, &f).len(), 1, "{line}");
    }
    for line in ["// Granite's norm", "scaling(ceiling)", "v = x; // (Gemma's)", "#include \"qwen35.cu\"", "a\n#[cfg(test)]\nmod tests { glm }"] {
        assert!(named(line, &f).is_empty(), "{line}");
    }
}

#[test]
fn the_families_files_gain_no_kernel() {
    let mut wrong = Vec::new();
    for (file, record) in FAMILY_KERNELS {
        let has = crate::kt::NAMES.iter().filter(|(_, f)| *f == file).count();
        match has.cmp(&record) {
            std::cmp::Ordering::Greater => wrong.push(format!(
                "kernels/{file} has {has} kernels where the record is {record}: put the new one in the shared file of its kind of layer, chosen by what the layer is"
            )),
            std::cmp::Ordering::Less => wrong.push(format!("kernels/{file} has {has} kernels where the record is {record}: lower the record (FAMILY_KERNELS, src/kern/shared.rs)")),
            std::cmp::Ordering::Equal => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
