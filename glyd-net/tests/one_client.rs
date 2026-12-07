//! No crate of this repository but this one makes a `ureq` agent or asks by ureq's own functions: a request made past `glyd_net::Client` (or `direct`) would
//! read the proxy as ureq does, which takes one proxy for every address and sends this computer's own addresses through it, and would trust the built-in
//! certificate authorities alone. Every crate's sources are read for it: the engine's, the store's, the codec's and its program's, the repository's tasks, and
//! Starlings' crates with their examples and tests.

use std::path::{Path, PathBuf};

fn files(d: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn every_connection_is_made_by_this_crate() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut all = Vec::new();
    for dir in [
        "src",
        "tests",
        "examples",
        "xtask/src",
        "glyd-gpu/src",
        "glyd-engine/src",
        "glyd-engine/tests",
        "glyd-store/src",
        "glyd-store/tests",
        "starlings/crates",
        "fuzz",
        "starlings/fuzz",
    ] {
        files(&root.join(dir), &mut all);
    }
    assert!(all.len() > 200, "the sources were not found from {}", root.display());
    let banned = [
        "ureq::get(",
        "ureq::post(",
        "ureq::put(",
        "ureq::agent(",
        "Agent::new_with_config",
        "Agent::new_with_defaults",
        "config_builder(",
        "ureq::config::Config::builder(",
        "ureq::Config::builder(",
    ];
    let mut found = Vec::new();
    for f in all {
        // (the store's and the program's copies of this crate's rules, held equal to them below)
        if f.ends_with("glyd-store/src/net.rs") || f.ends_with("src/bin/glyd/net.rs") {
            continue;
        }
        let text = std::fs::read_to_string(&f).unwrap_or_default();
        for b in banned {
            if text.contains(b) {
                found.push(format!("{}: {b}", f.strip_prefix(root).unwrap_or(&f).display()));
            }
        }
    }
    assert!(found.is_empty(), "made past glyd-net: {found:#?}");
}

/// glyd-store and glyd (whose program's `glyd update` asks the network) are published and this crate is not, so each carries the rules in its own sources:
/// glyd-store/src/net.rs and src/bin/glyd/net.rs are src/net.rs after one line that says so, byte for byte (line ends apart, which a checkout on Windows may
/// change), and cannot drift from it.
#[test]
fn the_stores_copy_of_the_rules_is_this_crates() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap().replace("\r\n", "\n");
    let ours = read("glyd-net/src/net.rs");
    for p in ["glyd-store/src/net.rs", "src/bin/glyd/net.rs"] {
        let copy = read(p);
        let (header, rest) = copy.split_once('\n').unwrap();
        assert!(header.starts_with("// A copy of glyd-net/src/net.rs"), "{p}: {header}");
        assert!(rest == ours, "{p} is not glyd-net/src/net.rs: copy the file again, under its first line");
    }
}
