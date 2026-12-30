//! Put the API reference, the service reference and the config file's page into the guide, from the files in docs/.
//!
//!     cargo xtask gen-reference [OUT_DIR]        (default: docs/guide/src)
//!
//! docs/serve-api.md becomes docs/guide/src/api.md, docs/service.md becomes docs/guide/src/service.md and docs/config.md (itself
//! made from the table of flags by `glyd config page`) becomes docs/guide/src/config.md, docs/tray.md docs/guide/src/tray.md, docs/backends.md docs/guide/src/backends.md, and docs/stability.md (`cargo xtask surface`)
//! docs/guide/src/stability.md, so the site's reference is the
//! repository's file and cannot drift. Links are rewritten: one to the other of the two goes to its page on the site, any
//! other relative link goes to the file on GitHub (main). Nothing else is changed.
//!
//! This is scripts/gen_reference.py in Rust (the script through v0.35.1): the same pages, but for the note that names this task.

use crate::{fail, py, usage, Res};
use std::path::{Path, PathBuf};

const GH: &str = "https://github.com/surya-koritala/Glyd";
const PAGES: [(&str, &str); 6] = [
    ("docs/serve-api.md", "api.md"),
    ("docs/service.md", "service.md"),
    ("docs/tray.md", "tray.md"),
    ("docs/backends.md", "backends.md"),
    ("docs/config.md", "config.md"),
    ("docs/stability.md", "stability.md"),
];

/// posixpath.normpath: no empty, `.` or `..` parts where they can go; a leading `/` (or exactly two) kept.
pub fn normpath(p: &str) -> String {
    if p.is_empty() {
        return ".".into();
    }
    let lead = if p.starts_with("//") && !p.starts_with("///") {
        "//"
    } else if p.starts_with('/') {
        "/"
    } else {
        ""
    };
    let mut parts: Vec<&str> = Vec::new();
    for c in p.split('/') {
        if c.is_empty() || c == "." {
            continue;
        }
        if c != ".." || (lead.is_empty() && parts.is_empty()) || parts.last() == Some(&"..") {
            parts.push(c);
        } else if !parts.is_empty() {
            parts.pop();
        }
    }
    let out = lead.to_string() + &parts.join("/");
    if out.is_empty() {
        ".".into()
    } else {
        out
    }
}

/// posixpath.join(base, path)
fn join(base: &str, path: &str) -> String {
    if path.starts_with('/') {
        path.into()
    } else if base.is_empty() || base.ends_with('/') {
        format!("{base}{path}")
    } else {
        format!("{base}/{path}")
    }
}

/// `re.match(r"([a-z]+:|#|mailto:)", target)`: a scheme, or a fragment of this page.
fn absolute(target: &str) -> bool {
    let n = target.bytes().take_while(u8::is_ascii_lowercase).count();
    target.starts_with('#') || (n > 0 && target[n..].starts_with(':'))
}

/// The page's links rewritten: `re.sub(r"\[([^\]]*)\]\(([^)\s]+)\)", fix, text)`.
fn rewrite(root: &Path, text: &str, src: &str) -> Res<String> {
    let base = src.rfind('/').map_or("", |i| &src[..i]);
    let (mut out, mut at, mut i) = (String::new(), 0, 0);
    while let Some(open) = text[i..].find('[').map(|o| i + o) {
        let link = text[open + 1..].find(']').and_then(|n| {
            let label = &text[open + 1..open + 1 + n];
            let rest = text[open + 1 + n + 1..].strip_prefix('(')?;
            let t = rest.find(|c: char| c == ')' || py::space(c)).unwrap_or(rest.len());
            (t > 0 && rest[t..].starts_with(')')).then(|| (label, &rest[..t], open + 1 + n + 2 + t + 1))
        });
        let Some((label, target, end)) = link else {
            i = open + 1;
            continue;
        };
        out += &text[at..open];
        if absolute(target) {
            out += &text[open..end];
        } else {
            let (path, frag) = target.split_once('#').unwrap_or((target, ""));
            let frag = if frag.is_empty() { String::new() } else { format!("#{frag}") };
            let rel = normpath(&join(base, path));
            if let Some((_, page)) = PAGES.iter().find(|(s, _)| *s == rel) {
                out += &format!("[{label}]({page}{frag})");
            } else {
                let p = root.join(&rel);
                if !p.exists() {
                    return Err(fail(format!("gen-reference: {src} links to {target}, which is not in the repository")));
                }
                let kind = if p.is_dir() { "tree" } else { "blob" };
                out += &format!("[{label}]({GH}/{kind}/main/{rel}{frag})");
            }
        }
        at = end;
        i = end;
    }
    out += &text[at..];
    Ok(out)
}

pub fn run(root: &Path, out_dir: &Path, said: &mut String) -> Res<()> {
    std::fs::create_dir_all(out_dir).map_err(|e| fail(format!("{}: {e}", out_dir.display())))?;
    for (src, name) in PAGES {
        let text = py::read(&root.join(src))?;
        let note = format!("<!-- Generated from {src} by `cargo xtask gen-reference`: edit that file. -->\n\n");
        let to = out_dir.join(name);
        py::write(&to, &(note + &rewrite(root, &text, src)?))?;
        *said += &format!("wrote {}\n", to.display());
    }
    Ok(())
}

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    let dir = match args {
        [] => repo.join("docs").join("guide").join("src"),
        [d] if !d.starts_with('-') => PathBuf::from(d),
        _ => return Err(usage("usage: cargo xtask gen-reference [OUT_DIR]")),
    };
    run(repo, &dir, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_as_posixpath_has_them() {
        // (posixpath.normpath and join gave these, run once on the same strings)
        for (p, want) in [
            ("docs/../README.md", "README.md"),
            ("docs/./a//b/", "docs/a/b"),
            ("../x", "../x"),
            ("docs/../../x", "../x"),
            ("/a/../../b", "/b"),
            ("//a/b", "//a/b"),
            ("///a", "/a"),
            ("docs/..", "."),
            ("", "."),
        ] {
            assert_eq!(normpath(p), want, "{p}");
        }
        assert_eq!((join("docs", "a.md"), join("docs", "/etc"), join("", "a")), ("docs/a.md".into(), "/etc".into(), "a".into()));
        assert!(absolute("https://x") && absolute("#frag") && absolute("mailto:a@b") && !absolute("Http://x") && !absolute("a.md") && !absolute(":x"));
    }

    /// A page with every kind of link, and what scripts/gen_reference.py wrote of it (its rewrite, run once on the same text from docs/).
    #[test]
    fn does_what_the_script_did() {
        let root = crate::repo();
        let text = "[api](serve-api.md#chat) [svc](./service.md) [cfg](config.md)\n[ext](https://x.y/z) [frag](#here) [mail](mailto:a@b)\n\
                    [a [nested](../README.md) [dir](../glyd-engine) [file](../glyd-engine/Cargo.toml#L1)\n[sp](a b) [empty]() [no](x\n";
        assert_eq!(
            rewrite(&root, text, "docs/service.md").unwrap(),
            "[api](api.md#chat) [svc](service.md) [cfg](config.md)\n[ext](https://x.y/z) [frag](#here) [mail](mailto:a@b)\n\
             [a [nested](https://github.com/surya-koritala/Glyd/blob/main/README.md) [dir](https://github.com/surya-koritala/Glyd/tree/main/glyd-engine) \
             [file](https://github.com/surya-koritala/Glyd/blob/main/glyd-engine/Cargo.toml#L1)\n[sp](a b) [empty]() [no](x\n"
        );
        assert_eq!(
            rewrite(&root, "[gone](no-such-file.md)", "docs/serve-api.md").unwrap_err().msg,
            "gen-reference: docs/serve-api.md links to no-such-file.md, which is not in the repository"
        );
    }
}
