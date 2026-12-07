//! The release's check of the PyPI wheel: the wheel `cargo xtask wheel` made holds the program as its one script, executable, and the metadata, and nothing else.
//!
//!     cargo xtask wheel-check glyd-0.36.0-py3-none-PLATFORM.whl --version 0.36.0
//!
//! This is the inline Python of release.yml's "Test the wheel" step in Rust (`python -m zipfile -l` and a script on the standard input): it lists the wheel's files
//! with their sizes, and refuses it where the files are not `glyd-V.data/scripts/glyd` and `glyd-V.dist-info/` with METADATA, WHEEL, licenses/LICENSE and RECORD, in
//! that order, where the program is not executable in the wheel, or where METADATA names another package (`Requires-Dist`, `Provides-Extra`). It reads what the
//! zip's directory says and checks every file's CRC-32 (the entries `cargo xtask wheel` writes are stored; a compressed entry is refused, so a change of the
//! writer is seen here and not read wrongly). `--version` is taken in either spelling and read in Python's, as `wheel` writes it. The `twine` and `pip` steps that follow
//! it in the workflow are the package index's own tools, and stay.

use crate::{bump_version, fail, py, usage, Res};
use std::path::Path;

const USAGE: &str = "usage: cargo xtask wheel-check WHEEL --version V";

/// One file of the zip: its name, its mode (a Unix zip's external attributes), and its bytes.
#[derive(Debug)]
struct File {
    name: String,
    mode: u32,
    data: Vec<u8>,
}

pub fn main(args: &[String], out: &mut String) -> Res<()> {
    let (mut wheel, mut version) = (None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        match name {
            "--version" => match inline.or_else(|| it.next().cloned()) {
                Some(v) => version = Some(v),
                None => return Err(usage(format!("{USAGE}\nwheel-check: --version needs a value"))),
            },
            "-h" | "--help" => {
                *out += &format!("{USAGE}\n(xtask/src/wheel_check.rs says what it checks)\n");
                return Ok(());
            }
            n if n.starts_with("--") => return Err(usage(format!("{USAGE}\nwheel-check: no option {a}"))),
            _ if wheel.is_none() => wheel = Some(a.clone()),
            _ => return Err(usage(format!("{USAGE}\nwheel-check: one wheel at a time, not {a} too"))),
        }
    }
    let (Some(wheel), Some(version)) = (wheel, version) else { return Err(usage(format!("{USAGE}\nwheel-check: a wheel and --version are both needed"))) };
    let version = bump_version::spell(&bump_version::parse(&version).map_err(|e| usage(format!("wheel-check: --version: {}", e.msg)))?, true);
    let bytes = std::fs::read(Path::new(&wheel)).map_err(|e| fail(format!("wheel-check: {wheel}: {e}")))?;
    let files = read(&bytes).map_err(|e| fail(format!("wheel-check: {wheel}: {}", e.msg)))?;
    for f in &files {
        *out += &format!("{:>10}  {}\n", f.data.len(), f.name);
    }
    *out += &check(&files, &version).map_err(|e| fail(format!("wheel-check: {wheel}: {}", e.msg)))?;
    Ok(())
}

/// What the wheel holds, in the zip's order: the line the check ends with where all is well; else why not.
fn check(files: &[File], version: &str) -> Res<String> {
    let want: Vec<String> = std::iter::once(format!("glyd-{version}.data/scripts/glyd"))
        .chain(["METADATA", "WHEEL", "licenses/LICENSE", "RECORD"].iter().map(|n| format!("glyd-{version}.dist-info/{n}")))
        .collect();
    let names: Vec<&str> = files.iter().map(|f| f.name.as_str()).collect();
    let list = |v: &[&str]| format!("[{}]", v.iter().map(|n| py::repr(n)).collect::<Vec<_>>().join(", "));
    if names != want.iter().map(String::as_str).collect::<Vec<_>>() {
        return Err(fail(format!("the wheel holds {}, where it should hold {}", list(&names), list(&want.iter().map(String::as_str).collect::<Vec<_>>()))));
    }
    if files[0].mode & 0o111 == 0 {
        return Err(fail("the program is not executable in the wheel"));
    }
    let meta = std::str::from_utf8(&files[1].data).map_err(|e| fail(format!("{} is not UTF-8 text ({e})", files[1].name)))?;
    if meta.contains("Requires-Dist") || meta.contains("Provides-Extra") {
        return Err(fail("the wheel names other packages"));
    }
    Ok(format!("the wheel holds {}\n", list(&want.iter().map(String::as_str).collect::<Vec<_>>())))
}

fn u16_at(b: &[u8], i: usize) -> Option<usize> {
    Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?) as usize)
}

fn u32_at(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?))
}

/// The zip's files as its directory lists them. An entry that is compressed, in several parts, or whose bytes do not have the CRC-32 the directory says is refused.
fn read(b: &[u8]) -> Res<Vec<File>> {
    let bad = |what: &str| fail(format!("not a zip file the wheel task wrote: {what}"));
    // (the end record: 22 bytes and a comment of up to 65535, searched for from the end)
    let first = b.len().saturating_sub(22 + 65535);
    let end = (first..=b.len().saturating_sub(22)).rev().find(|&i| u32_at(b, i) == Some(0x0605_4b50)).ok_or_else(|| bad("no end record"))?;
    let (n, at) = (u16_at(b, end + 10).ok_or_else(|| bad("the end record is cut"))?, u32_at(b, end + 16).ok_or_else(|| bad("the end record is cut"))? as usize);
    let mut files = Vec::new();
    let mut p = at;
    for _ in 0..n {
        if u32_at(b, p) != Some(0x0201_4b50) {
            return Err(bad("the directory is cut"));
        }
        let field = |i: usize| u32_at(b, p + i).ok_or_else(|| bad("the directory is cut"));
        let (method, crc, size, name_len) = (u16_at(b, p + 10).unwrap_or(1), field(16)?, field(24)? as usize, u16_at(b, p + 28).unwrap_or(0));
        let (extra, comment, flags) = (u16_at(b, p + 30).unwrap_or(0), u16_at(b, p + 32).unwrap_or(0), u16_at(b, p + 8).unwrap_or(0));
        let (mode, offset) = (field(38)? >> 16, field(42)? as usize);
        let name = String::from_utf8(b.get(p + 46..p + 46 + name_len).ok_or_else(|| bad("the directory is cut"))?.to_vec())
            .map_err(|_| bad("a file name is not UTF-8"))?;
        if method != 0 || field(20)? as usize != size || flags & 1 != 0 {
            return Err(bad(&format!("{name} is compressed or encrypted (cargo xtask wheel stores its files)")));
        }
        if u32_at(b, offset) != Some(0x0403_4b50) {
            return Err(bad(&format!("{name}: no local header where the directory says")));
        }
        let start = offset + 30 + u16_at(b, offset + 26).unwrap_or(0) + u16_at(b, offset + 28).unwrap_or(0);
        let data = b.get(start..start + size).ok_or_else(|| bad(&format!("{name} is cut")))?.to_vec();
        if crate::wheel::crc32(&data) != crc {
            return Err(fail(format!("{name}: its bytes are not the CRC-32 the zip says")));
        }
        files.push(File { name, mode, data });
        p += 46 + name_len + extra + comment;
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wheel::{zip, Entry};

    /// The wheel `cargo xtask wheel` makes of a program, as its entries, and the pieces a case changes.
    fn entries(v: &str) -> Vec<Entry> {
        let info = format!("glyd-{v}.dist-info");
        let e = |name: String, data: &str, exec: bool| Entry { name, data: data.as_bytes().to_vec(), exec };
        vec![
            e(format!("glyd-{v}.data/scripts/glyd"), "\x7fELF a program", true),
            e(format!("{info}/METADATA"), "Metadata-Version: 2.4\nName: glyd\nVersion: 0.36.0\nDescription-Content-Type: text/markdown\n\n# glyd\n", false),
            e(format!("{info}/WHEEL"), "Wheel-Version: 1.0\n", false),
            e(format!("{info}/licenses/LICENSE"), "Apache License\n", false),
            e(format!("{info}/RECORD"), "", false),
        ]
    }

    fn verdict(entries: &[Entry], v: &str) -> Result<String, String> {
        let files = read(&zip(entries).unwrap()).map_err(|e| e.msg)?;
        check(&files, v).map_err(|e| e.msg)
    }

    /// Each case is a wheel and the verdict of release.yml's inline Python (the script it ran on the standard input, through v0.37.0: the names, the executable bit and
    /// METADATA), recorded from it once on the same bytes (Python 3.15.2): the case, whether that script passed it. Its one line for the wheel `cargo xtask wheel`
    /// makes of a real program, a 26 MB build of `glyd`, is this task's last line byte for byte.
    #[test]
    fn the_wheel_is_refused_where_the_inline_python_refused_it() {
        let v = "0.36.0";
        let mut cases: Vec<(&str, Vec<Entry>, bool)> = vec![("the wheel", entries(v), true)];
        let with = |f: &dyn Fn(&mut Vec<Entry>)| {
            let mut e = entries(v);
            f(&mut e);
            e
        };
        cases.push(("another version's names", entries("0.36.1"), false));
        cases.push(("an extra file", with(&|e| e.push(Entry { name: format!("glyd-{v}.data/scripts/extra"), data: b"x".to_vec(), exec: true })), false));
        cases.push(("a Python file", with(&|e| e.push(Entry { name: "glyd/__init__.py".into(), data: b"".to_vec(), exec: false })), false));
        cases.push(("no license", with(&|e| drop(e.remove(3))), false));
        cases.push(("the files in another order", with(&|e| e.swap(1, 2)), false));
        cases.push(("the program not executable", with(&|e| e[0].exec = false), false));
        cases.push(("another package required", with(&|e| e[1].data = b"Metadata-Version: 2.4\nRequires-Dist: numpy\n\nx".to_vec()), false));
        cases.push(("an extra provided", with(&|e| e[1].data = b"Metadata-Version: 2.4\nProvides-Extra: gpu\n\nx".to_vec()), false));
        cases.push(("METADATA that is not text", with(&|e| e[1].data = vec![0xff, 0xfe, b'M']), false));
        for (name, e, passes) in &cases {
            let got = verdict(e, v);
            assert_eq!(got.is_ok(), *passes, "{name}: {got:?}");
        }
        let line = verdict(&entries(v), v).unwrap();
        assert_eq!(
            line,
            "the wheel holds ['glyd-0.36.0.data/scripts/glyd', 'glyd-0.36.0.dist-info/METADATA', 'glyd-0.36.0.dist-info/WHEEL', 'glyd-0.36.0.dist-info/licenses/LICENSE', 'glyd-0.36.0.dist-info/RECORD']\n"
        );
        assert!(verdict(&cases[4].1, v).unwrap_err().contains("where it should hold"));
    }

    #[test]
    fn a_zip_that_is_not_the_wheel_tasks_is_refused_and_not_read_wrongly() {
        let good = zip(&entries("0.36.0")).unwrap();
        assert_eq!(read(&good).unwrap().len(), 5);
        // (a byte of a file changed: its CRC-32 says so)
        let mut flipped = good.clone();
        flipped[30 + "glyd-0.36.0.data/scripts/glyd".len()] ^= 1;
        assert!(read(&flipped).unwrap_err().msg.contains("CRC-32"), "{}", read(&flipped).unwrap_err().msg);
        // (a compressed entry: the method of the first one made 8)
        let mut deflated = good.clone();
        let dir = good.len() - 22 - u32_at(&good, good.len() - 10).unwrap() as usize;
        deflated[dir + 10] = 8;
        assert!(read(&deflated).unwrap_err().msg.contains("compressed"));
        for cut in [0, 10, good.len() - 30, good.len() - 1] {
            assert!(read(&good[..cut]).is_err(), "{cut}");
        }
        assert!(read(b"not a zip at all").is_err());
    }

    #[test]
    fn the_task_reads_a_file_and_says_what_it_holds() {
        let d = std::env::temp_dir().join(format!("xtask-wheel-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let path = d.join("glyd-0.36.0rc1-py3-none-any.whl");
        std::fs::write(&path, zip(&entries("0.36.0rc1")).unwrap()).unwrap();
        let args = |v: &str| vec![path.display().to_string(), "--version".to_string(), v.to_string()];
        // (the version in either spelling: the wheel's names are Python's)
        for v in ["0.36.0rc1", "0.36.0-rc.1"] {
            let mut out = String::new();
            main(&args(v), &mut out).unwrap();
            assert!(out.contains("glyd-0.36.0rc1.data/scripts/glyd") && out.ends_with("glyd-0.36.0rc1.dist-info/RECORD']\n"), "{out}");
            assert!(out.lines().next().unwrap().ends_with("glyd-0.36.0rc1.data/scripts/glyd"), "{out}");
        }
        let mut out = String::new();
        assert_eq!(main(&args("0.36.0"), &mut out).unwrap_err().code, 1);
        assert_eq!(main(&["--version".into(), "0.36.0".into()], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&[path.display().to_string()], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&[path.display().to_string(), "--version".into(), "x".into()], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&[path.display().to_string(), "--what".into()], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&["none.whl".into(), "--version".into(), "0.36.0".into()], &mut out).unwrap_err().code, 1);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
