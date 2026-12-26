//! The release's check of the PyPI wheel, with no Python: what the wheel `cargo xtask wheel` made holds, what the package index refuses at upload, and the
//! program against the wheel's platform tag. Then, with `--install PREFIX`, the program put where pip puts a wheel's script.
//!
//!     cargo xtask wheel-check glyd-0.36.0-py3-none-PLATFORM.whl --version 0.36.0 [--install PREFIX]
//!
//! It lists the wheel's files with their sizes, and refuses it:
//! - where the files are not `glyd-V.data/scripts/glyd` and `glyd-V.dist-info/` with METADATA, WHEEL, licenses/LICENSE, licenses/NOTICE (the credits of
//!   others' work in the program) and RECORD, in that order, where
//!   the program is not executable in the wheel, or where METADATA names another package (`Requires-Dist`, `Provides-Extra`): the inline Python of
//!   release.yml's "Test the wheel" step through v0.37.0, in Rust. It reads what the zip's directory says and checks every file's CRC-32 (the entries
//!   `cargo xtask wheel` writes are stored; a compressed entry is refused, so a change of the writer is seen here and not read wrongly);
//! - where the wheel is not what `twine check --strict` passes (through v0.39.0 the release ran it): a file name of the form
//!   NAME-VERSION-PY-ABI-PLATFORM.whl whose name and version are METADATA's; METADATA of a version twine reads (1.0 to 2.4) with its Name and Version, a
//!   description that is there and not UNKNOWN, and a description content type that twine renders (text/markdown with no variant or GFM or CommonMark,
//!   or text/plain; any charset UTF-8; twine's other renderer, reStructuredText's, is not this check's and is refused); and what PyPI itself refuses
//!   at upload of the metadata this wheel carries: a Summary of one line of at most 512 characters, a project URL's label of at most 32 characters
//!   and a URL of http or https, a license classifier beside License-Expression, a License-File that is not in the wheel's dist-info/licenses;
//! - where WHEEL is not Wheel-Version 1.x, not Root-Is-Purelib false (the program is a binary) or its Tag is not the file name's;
//! - where RECORD does not name each other file once with its sha256 (urlsafe base64, no padding) and size, and itself with neither (what pip uninstall
//!   removes by);
//! - where the program does not run where the platform tag says it does (what `auditwheel show` said of it): a `manylinux_X_Y_ARCH` tag (and
//!   manylinux1, 2010, 2014: glibc 2.5, 2.12, 2.17) needs an ELF program of ARCH that names only the libraries the manylinux policy allows and binds to
//!   no glibc symbol version past X.Y (nor libgcc_s's past GCC_7.0.0, libstdc++'s past GLIBCXX_3.4.25 and CXXABI_1.3.11); a `macosx_X_Y_ARCH` tag a
//!   Mach-O program of ARCH whose oldest macOS is X.Y or older. Any other tag is refused (no other is released).
//!
//! `--version` is taken in either spelling and read in Python's, as `wheel` writes it. `--install PREFIX` writes the wheel's script to PREFIX/bin as pip
//! does a binary script (as it is, executable): the release runs it from there. pip's own install and uninstall are the PyPI channel's test, in
//! release.yml's install job.

use crate::{binfmt, bump_version, fail, py, usage, Res};
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: cargo xtask wheel-check WHEEL --version V [--install PREFIX]";

/// One file of the zip: its name, its mode (a Unix zip's external attributes), and its bytes.
#[derive(Debug)]
struct File {
    name: String,
    mode: u32,
    data: Vec<u8>,
}

pub fn main(args: &[String], out: &mut String) -> Res<()> {
    let (mut wheel, mut version, mut prefix) = (None, None, None);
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
            "--install" => match inline.or_else(|| it.next().cloned()) {
                Some(v) if !v.is_empty() => prefix = Some(PathBuf::from(v)),
                _ => return Err(usage(format!("{USAGE}\nwheel-check: --install needs a folder"))),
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
    let name = Path::new(&wheel).file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
    let said = |e: crate::Exit| fail(format!("wheel-check: {wheel}: {}", e.msg));
    *out += &check(&files, &version).map_err(said)?;
    *out += &index(&files, &name, &version).map_err(said)?;
    *out += &platform(&files[0].data, &name).map_err(said)?;
    if let Some(prefix) = prefix {
        *out += &install(&files[0], &prefix).map_err(said)?;
    }
    Ok(())
}

/// The core metadata's fields, in order (a field's continuation lines joined to it), and its body (the description).
fn fields(text: &str) -> (Vec<(String, String)>, String) {
    let (head, body) = text.split_once("\n\n").unwrap_or((text, ""));
    let mut out: Vec<(String, String)> = Vec::new();
    for line in head.lines() {
        if line.starts_with([' ', '\t']) {
            if let Some(last) = out.last_mut() {
                last.1 = format!("{}\n{}", last.1, line.trim());
            }
        } else if let Some((k, v)) = line.split_once(':') {
            out.push((k.trim().to_string(), v.trim().to_string()));
        } else {
            out.push((line.to_string(), String::new()));
        }
    }
    (out, body.to_string())
}

/// A project name as the index compares it (PEP 503): lower case, each run of `-`, `_` and `.` one `-`.
fn normalized(name: &str) -> String {
    let mut o = String::new();
    for c in name.chars() {
        if matches!(c, '-' | '_' | '.') {
            if !o.ends_with('-') {
                o.push('-');
            }
        } else {
            o.extend(c.to_lowercase());
        }
    }
    o
}

/// What the index refuses of the wheel (`twine check --strict`, and PyPI's own checks of this metadata at upload): the line the check ends with where
/// all is well; else why not. `files` is the wheel as `check` passed it, `name` its file name.
fn index(files: &[File], name: &str, version: &str) -> Res<String> {
    let stem = name.strip_suffix(".whl").ok_or_else(|| fail(format!("{name}: a wheel's file name ends in .whl")))?;
    let parts: Vec<&str> = stem.split('-').collect();
    let [project, v, py, abi, plat] = parts[..] else {
        return Err(fail(format!("{name}: not NAME-VERSION-PYTHON-ABI-PLATFORM.whl (no build tag)")));
    };
    if [project, v, py, abi, plat].iter().any(|p| p.is_empty()) || !project.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
        return Err(fail(format!("{name}: a part of the file name is empty or not as the wheel format spells it")));
    }
    fn text(f: &File) -> Res<&str> {
        std::str::from_utf8(&f.data).map_err(|e| fail(format!("{} is not UTF-8 text ({e})", f.name)))
    }
    let (meta, description) = fields(text(&files[1])?);
    let get = |k: &str| meta.iter().filter(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str()).collect::<Vec<_>>();
    let one = |k: &str| -> Res<&str> {
        match get(k)[..] {
            [v] => Ok(v),
            [] => Err(fail(format!("METADATA has no {k}"))),
            _ => Err(fail(format!("METADATA has {k} more than once"))),
        }
    };
    let mv = one("Metadata-Version")?;
    if !["1.0", "1.1", "1.2", "2.1", "2.2", "2.3", "2.4"].contains(&mv) {
        return Err(fail(format!("Metadata-Version {mv}: twine reads 1.0 to 2.4")));
    }
    let (n, mver) = (one("Name")?, one("Version")?);
    let valid = |s: &str| {
        let b = s.as_bytes();
        !b.is_empty()
            && b.iter().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(c))
            && b[0].is_ascii_alphanumeric()
            && b[b.len() - 1].is_ascii_alphanumeric()
    };
    if !valid(n) {
        return Err(fail(format!("Name {n}: not a project name the index takes")));
    }
    if normalized(n) != normalized(project) || mver != v {
        return Err(fail(format!("the file name says {project} {v}, METADATA {n} {mver}")));
    }
    if mver != version {
        return Err(fail(format!("METADATA's Version is {mver}, not {version}")));
    }
    let description = if description.trim().is_empty() { get("Description").first().map_or(String::new(), |d| d.to_string()) } else { description };
    if description.trim().is_empty() || description.trim() == "UNKNOWN" {
        return Err(fail("METADATA has no description (twine: `long_description` missing)"));
    }
    let ctype = one("Description-Content-Type").map_err(|_| fail("METADATA has no Description-Content-Type (twine: defaulting to text/x-rst)"))?;
    let mut params = ctype.split(';').map(str::trim);
    let kind = params.next().unwrap_or_default().to_ascii_lowercase();
    if !["text/markdown", "text/plain"].contains(&kind.as_str()) {
        return Err(fail(format!(
            "Description-Content-Type {ctype}: this check renders text/markdown and text/plain (twine renders text/x-rst too, which this wheel does not use)"
        )));
    }
    for p in params.filter(|p| !p.is_empty()) {
        let (k, val) = p.split_once('=').ok_or_else(|| fail(format!("Description-Content-Type {ctype}: {p} is not KEY=VALUE")))?;
        let val = val.trim().trim_matches('"');
        match k.trim().to_ascii_lowercase().as_str() {
            "charset" if val.eq_ignore_ascii_case("utf-8") => {}
            "variant" if kind == "text/markdown" && ["GFM", "CommonMark"].contains(&val) => {}
            _ => return Err(fail(format!("Description-Content-Type {ctype}: {p} is not one twine's renderers take"))),
        }
    }
    if let Some(s) = get("Summary").first() {
        if s.contains('\n') || s.chars().count() > 512 {
            return Err(fail("Summary: one line of at most 512 characters"));
        }
    }
    for u in get("Project-URL") {
        let (label, url) = u.split_once(',').ok_or_else(|| fail(format!("Project-URL {u}: not LABEL, URL")))?;
        if label.trim().chars().count() > 32 || !(url.trim().starts_with("https://") || url.trim().starts_with("http://")) {
            return Err(fail(format!("Project-URL {u}: a label of at most 32 characters and an http or https URL")));
        }
    }
    let licenses: Vec<&str> = get("Classifier").into_iter().filter(|c| c.starts_with("License ::")).collect();
    if !get("License-Expression").is_empty() && !licenses.is_empty() {
        return Err(fail(format!("a License-Expression and license classifiers ({}): PyPI refuses both", licenses.join("; "))));
    }
    let info = files[1].name.trim_end_matches("METADATA").to_string();
    for lf in get("License-File") {
        if !files.iter().any(|f| f.name == format!("{info}licenses/{lf}")) {
            return Err(fail(format!("License-File {lf} is not {info}licenses/{lf} in the wheel")));
        }
    }
    let (wheel, _) = fields(text(&files[2])?);
    let w = |k: &str| wheel.iter().filter(|(n, _)| n == k).map(|(_, v)| v.as_str()).collect::<Vec<_>>();
    if !w("Wheel-Version").first().is_some_and(|v| v.starts_with("1.")) {
        return Err(fail("WHEEL: not Wheel-Version 1.x"));
    }
    if w("Root-Is-Purelib") != ["false"] {
        return Err(fail("WHEEL: Root-Is-Purelib is not false (the program is a binary)"));
    }
    let tag = format!("{py}-{abi}-{plat}");
    if w("Tag") != [tag.as_str()] {
        return Err(fail(format!("WHEEL's Tag is {:?}, the file name's {tag}", w("Tag"))));
    }
    let record = files.last().expect("check found six files");
    let mut seen = Vec::new();
    for line in text(record)?.lines().filter(|l| !l.is_empty()) {
        let mut cols = line.rsplitn(3, ',');
        let (size, hash, path) = (cols.next().unwrap_or_default(), cols.next().unwrap_or_default(), cols.next().unwrap_or_default());
        if path.contains('"') {
            return Err(fail(format!("RECORD: {line}: a quoted path (no file of this wheel needs one)")));
        }
        let f = files.iter().find(|f| f.name == path).ok_or_else(|| fail(format!("RECORD names {path}, which the wheel does not hold")))?;
        if seen.contains(&path) {
            return Err(fail(format!("RECORD names {path} twice")));
        }
        seen.push(path);
        if f.name == record.name {
            if !hash.is_empty() || !size.is_empty() {
                return Err(fail("RECORD gives itself a digest or a size"));
            }
            continue;
        }
        let want = format!("sha256={}", crate::wheel::base64url(&crate::sha256::digest(&f.data)));
        if hash != want || size != f.data.len().to_string() {
            return Err(fail(format!("RECORD: {path}: {hash},{size}, where its bytes are {want},{}", f.data.len())));
        }
    }
    if let Some(f) = files.iter().find(|f| !seen.contains(&f.name.as_str())) {
        return Err(fail(format!("RECORD does not name {}", f.name)));
    }
    Ok(format!("{name}: what PyPI takes (twine check --strict's checks, the index's of this metadata), RECORD's digests and sizes\n"))
}

/// The libraries a manylinux program may name (the policy's list, as auditwheel's), and the dynamic loader of each architecture.
const MANYLINUX_LIBS: [&str; 21] = [
    "libgcc_s.so.1",
    "libstdc++.so.6",
    "libm.so.6",
    "libdl.so.2",
    "librt.so.1",
    "libc.so.6",
    "libnsl.so.1",
    "libutil.so.1",
    "libpthread.so.0",
    "libresolv.so.2",
    "libX11.so.6",
    "libXext.so.6",
    "libXrender.so.1",
    "libICE.so.6",
    "libSM.so.6",
    "libGL.so.1",
    "libgobject-2.0.so.0",
    "libgthread-2.0.so.0",
    "libglib-2.0.so.0",
    "ld-linux-x86-64.so.2",
    "ld-linux-aarch64.so.1",
];

/// `2.28` (or `2_28`, `3.4.25`) as numbers, to compare.
fn numbers(v: &str) -> Vec<u32> {
    v.split(['.', '_']).map(|p| p.parse().unwrap_or(u32::MAX)).collect()
}

/// The program against the platform tag of the wheel's file name `name`: the line the check ends with where it runs where the tag says; else why not.
fn platform(program: &[u8], name: &str) -> Res<String> {
    let tag = name.trim_end_matches(".whl").rsplit('-').next().unwrap_or_default();
    let arch_of = |rest: &str| -> Option<String> { ["x86_64", "aarch64", "arm64", "universal2"].into_iter().find(|a| rest.ends_with(a)).map(str::to_string) };
    if let Some(rest) = tag.strip_prefix("manylinux") {
        let arch = arch_of(rest).ok_or_else(|| fail(format!("{tag}: an architecture this check does not know")))?;
        let glibc = match rest.trim_end_matches(arch.as_str()).trim_matches('_') {
            "1" => vec![2, 5],
            "2010" => vec![2, 12],
            "2014" => vec![2, 17],
            v => numbers(v),
        };
        if glibc.len() != 2 || glibc.contains(&u32::MAX) {
            return Err(fail(format!("{tag}: not a manylinux tag (manylinux_X_Y_ARCH)")));
        }
        let e = binfmt::elf(program).map_err(|e| fail(format!("the program for {tag}: {}", e.msg)))?;
        let machine = match arch.as_str() {
            "x86_64" => 62,
            "aarch64" => 183,
            a => return Err(fail(format!("{tag}: {a} is no Linux architecture"))),
        };
        if e.machine != machine {
            return Err(fail(format!("the program is of machine {}, not {arch}'s ({machine})", e.machine)));
        }
        if let Some(lib) = e.needed.iter().find(|l| !MANYLINUX_LIBS.contains(&l.as_str())) {
            return Err(fail(format!("the program needs {lib}, which no manylinux system is held to have (it would be bundled, or the tag is linux_{arch})")));
        }
        let mut most: Vec<(&str, Vec<u32>, String)> = Vec::new();
        for (v, lib) in &e.versions {
            let Some((ns, n)) = v.split_once('_') else { continue };
            let limit = match ns {
                "GLIBC" => glibc.clone(),
                "GCC" => vec![7, 0, 0],
                "GLIBCXX" => vec![3, 4, 25],
                "CXXABI" => vec![1, 3, 11],
                // (GLIBC_PRIVATE and the like: no manylinux system promises them)
                _ => return Err(fail(format!("the program binds to {v} of {lib}, which no manylinux policy allows"))),
            };
            if numbers(n) > limit {
                return Err(fail(format!(
                    "the program binds to {v} of {lib}, past {tag}'s {ns}_{}",
                    limit.iter().map(u32::to_string).collect::<Vec<_>>().join(".")
                )));
            }
            match most.iter_mut().find(|(s, ..)| *s == ns) {
                Some(m) if numbers(n) > m.1 => *m = (ns, numbers(n), v.clone()),
                Some(_) => {}
                None => most.push((ns, numbers(n), v.clone())),
            }
        }
        let most: Vec<String> = most.into_iter().map(|m| m.2).collect();
        return Ok(format!("the program runs where {tag} says: {arch}, needs {} and at most {}\n", e.needed.join(", "), most.join(", ")));
    }
    if let Some(rest) = tag.strip_prefix("macosx_") {
        let arch = arch_of(rest).ok_or_else(|| fail(format!("{tag}: an architecture this check does not know")))?;
        let os = numbers(rest.trim_end_matches(arch.as_str()).trim_end_matches('_'));
        if os.len() != 2 || os.contains(&u32::MAX) {
            return Err(fail(format!("{tag}: not a macOS tag (macosx_X_Y_ARCH)")));
        }
        let m = binfmt::macho(program).map_err(|e| fail(format!("the program for {tag}: {}", e.msg)))?;
        let cpu = match arch.as_str() {
            "arm64" => 0x0100_000c,
            "x86_64" => 0x0100_0007,
            a => return Err(fail(format!("{tag}: {a}: this check reads one architecture's program, not a universal one"))),
        };
        if m.cpu != cpu {
            return Err(fail(format!("the program is of CPU {:#x}, not {arch}'s ({cpu:#x})", m.cpu)));
        }
        if [m.min_os.0, m.min_os.1] > [os[0], os[1]] {
            return Err(fail(format!("the program needs macOS {}.{}, newer than {tag}'s {}.{}", m.min_os.0, m.min_os.1, os[0], os[1])));
        }
        return Ok(format!("the program runs where {tag} says: {arch}, macOS {}.{} or newer\n", m.min_os.0, m.min_os.1));
    }
    Err(fail(format!("{tag}: this check knows the manylinux and macosx tags (no other wheel is released)")))
}

/// The wheel's script put where pip puts a binary script of an environment at `prefix`: `prefix/bin/NAME`, its bytes as they are, executable.
fn install(script: &File, prefix: &Path) -> Res<String> {
    let name = script.name.rsplit('/').next().unwrap_or_default();
    let bin = prefix.join("bin");
    std::fs::create_dir_all(&bin).map_err(|e| fail(format!("{}: {e}", bin.display())))?;
    let path = bin.join(name);
    std::fs::write(&path, &script.data).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    }
    Ok(format!("installed {}\n", path.display()))
}

/// What the wheel holds, in the zip's order: the line the check ends with where all is well; else why not.
fn check(files: &[File], version: &str) -> Res<String> {
    let want: Vec<String> = std::iter::once(format!("glyd-{version}.data/scripts/glyd"))
        .chain(["METADATA", "WHEEL", "licenses/LICENSE", "licenses/NOTICE", "RECORD"].iter().map(|n| format!("glyd-{version}.dist-info/{n}")))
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
            e(format!("{info}/licenses/NOTICE"), "the credits\n", false),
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
        // (not one of that script's: a wheel had no NOTICE then)
        cases.push(("no credits", with(&|e| drop(e.remove(4))), false));
        for (name, e, passes) in &cases {
            let got = verdict(e, v);
            assert_eq!(got.is_ok(), *passes, "{name}: {got:?}");
        }
        let line = verdict(&entries(v), v).unwrap();
        assert_eq!(
            line,
            "the wheel holds ['glyd-0.36.0.data/scripts/glyd', 'glyd-0.36.0.dist-info/METADATA', 'glyd-0.36.0.dist-info/WHEEL', 'glyd-0.36.0.dist-info/licenses/LICENSE', 'glyd-0.36.0.dist-info/licenses/NOTICE', 'glyd-0.36.0.dist-info/RECORD']\n"
        );
        assert!(verdict(&cases[4].1, v).unwrap_err().contains("where it should hold"));
    }

    #[test]
    fn a_zip_that_is_not_the_wheel_tasks_is_refused_and_not_read_wrongly() {
        let good = zip(&entries("0.36.0")).unwrap();
        assert_eq!(read(&good).unwrap().len(), 6);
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

    /// The wheel `cargo xtask wheel` makes of a made-up program of `platform` (an ELF program needing glibc 2.17 and 2.28, or a Mach-O one of macOS 11.0), as
    /// the check reads it, with its file name.
    fn released(version: &str, platform: &str) -> (Vec<File>, String) {
        let program = if platform.starts_with("macosx") {
            crate::binfmt::tests::macho_file(0x0100_000c, (11, 0))
        } else {
            let machine = if platform.ends_with("aarch64") { 183 } else { 62 };
            crate::binfmt::tests::elf_file(
                machine,
                &["libgcc_s.so.1", "libc.so.6"],
                &[("libgcc_s.so.1", &["GCC_3.0"]), ("libc.so.6", &["GLIBC_2.17", "GLIBC_2.28"])],
            )
        };
        let bytes = crate::wheel::wheel(&program, "glyd", version, platform, b"Apache License\n", b"the credits\n").unwrap();
        (read(&bytes).unwrap(), format!("glyd-{version}-py3-none-{platform}.whl"))
    }

    /// The files with METADATA (or WHEEL, `which` 2) changed by `f`, and RECORD made anew for them, as a writer with that change would write it.
    fn changed(files: &[File], which: usize, f: &dyn Fn(&str) -> String) -> Vec<File> {
        let mut out: Vec<File> = files.iter().map(|x| File { name: x.name.clone(), mode: x.mode, data: x.data.clone() }).collect();
        out[which].data = f(std::str::from_utf8(&out[which].data).unwrap()).into_bytes();
        let n = out.len();
        let mut record: String =
            out[..n - 1].iter().map(|e| format!("{},sha256={},{}\n", e.name, crate::wheel::base64url(&crate::sha256::digest(&e.data)), e.data.len())).collect();
        record += &format!("{},,\n", out[n - 1].name);
        out[n - 1].data = record.into_bytes();
        out
    }

    /// Each case is a change of the released wheel and the words of the refusal: what `twine check --strict` and the index refuse, and RECORD's digests.
    #[test]
    fn what_the_index_refuses() {
        let v = "0.36.0rc1";
        let plat = "manylinux_2_28_x86_64";
        let (files, name) = released(v, plat);
        let ok = index(&files, &name, v).unwrap();
        assert!(ok.contains("what PyPI takes"), "{ok}");
        let meta = |f: &dyn Fn(&str) -> String| changed(&files, 1, f);
        let cases: Vec<(&str, Vec<File>, String, &str)> = vec![
            ("no content type", meta(&|m| m.replace("Description-Content-Type: text/markdown\n", "")), name.clone(), "no Description-Content-Type"),
            ("reStructuredText", meta(&|m| m.replace("text/markdown", "text/x-rst")), name.clone(), "text/markdown and text/plain"),
            ("an unknown variant", meta(&|m| m.replace("text/markdown", "text/markdown; variant=Foo")), name.clone(), "variant=Foo"),
            ("no description", meta(&|m| m.split("\n\n").next().unwrap().to_string() + "\n\n"), name.clone(), "no description"),
            ("UNKNOWN", meta(&|m| m.split("\n\n").next().unwrap().to_string() + "\n\nUNKNOWN\n"), name.clone(), "no description"),
            ("another name", meta(&|m| m.replace("Name: glyd\n", "Name: glide\n")), name.clone(), "METADATA glide"),
            ("no name", meta(&|m| m.replace("Name: glyd\n", "")), name.clone(), "has no Name"),
            ("two versions", meta(&|m| m.replace("Version: 0.36.0rc1\n", "Version: 0.36.0rc1\nVersion: 0.36.0\n")), name.clone(), "Version more than once"),
            ("a newer metadata", meta(&|m| m.replace("Metadata-Version: 2.4", "Metadata-Version: 3.0")), name.clone(), "1.0 to 2.4"),
            (
                "a license classifier",
                meta(&|m| m.replace("Classifier: Environment :: Console\n", "Classifier: License :: OSI Approved\n")),
                name.clone(),
                "PyPI refuses both",
            ),
            ("a license file not there", meta(&|m| m.replace("License-File: LICENSE", "License-File: COPYING")), name.clone(), "COPYING"),
            ("a long summary", meta(&|m| m.replace("Summary: ", &format!("Summary: {}", "x".repeat(600)))), name.clone(), "512"),
            (
                "a long URL label",
                meta(&|m| m.replace("Project-URL: Homepage,", "Project-URL: The homepage of the whole project and its pages,")),
                name.clone(),
                "32 characters",
            ),
            ("pure Python", changed(&files, 2, &|w| w.replace("Root-Is-Purelib: false", "Root-Is-Purelib: true")), name.clone(), "Root-Is-Purelib"),
            ("another tag", changed(&files, 2, &|w| w.replace("py3-none", "cp312-cp312")), name.clone(), "WHEEL's Tag"),
            ("a build tag", changed(&files, 1, &|m| m.to_string()), format!("glyd-{v}-1-py3-none-{plat}.whl"), "no build tag"),
            ("another version's file name", changed(&files, 1, &|m| m.to_string()), format!("glyd-0.36.0-py3-none-{plat}.whl"), "the file name says"),
            ("not a wheel's name", changed(&files, 1, &|m| m.to_string()), format!("glyd-{v}-py3-none-{plat}.zip"), "ends in .whl"),
        ];
        for (what, f, n, words) in &cases {
            let e = index(f, n, v).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(words), "{what}: {e}");
        }
        // RECORD: a digest that is not the file's, a file it does not name, a file it names twice, a size, and itself with a digest
        let record = |f: &dyn Fn(&str) -> String| {
            let mut x = changed(&files, 1, &|m| m.to_string());
            let n = x.len() - 1;
            x[n].data = f(std::str::from_utf8(&x[n].data).unwrap()).into_bytes();
            index(&x, &name, v).map(|_| ()).unwrap_err().msg
        };
        let first = std::str::from_utf8(&files[5].data).unwrap().lines().next().unwrap().to_string();
        let digest = first.split(',').nth(1).unwrap().to_string();
        assert!(record(&|r| r.replacen(&digest, "sha256=AAAA", 1)).contains("where its bytes are"));
        assert!(record(&|r| r.lines().skip(1).map(|l| format!("{l}\n")).collect()).contains("does not name"));
        assert!(record(&|r| format!("{first}\n{r}")).contains("twice"));
        assert!(record(&|r| r.replace("RECORD,,", "RECORD,sha256=x,1")).contains("digest or a size"));
        assert!(record(&|r| format!("{r}glyd-{v}.dist-info/extra,sha256=x,1\n")).contains("does not hold"));
        // (the wheel as made, each platform: every check passes)
        for p in ["manylinux_2_28_aarch64", "macosx_11_0_arm64"] {
            let (f, n) = released(v, p);
            index(&f, &n, v).unwrap();
            platform(&f[0].data, &n).unwrap();
        }
    }

    #[test]
    fn the_program_runs_where_the_tag_says() {
        use crate::binfmt::tests::{elf_file, macho_file};
        let name = |tag: &str| format!("glyd-0.36.0-py3-none-{tag}.whl");
        let libc = |vs: &[&str]| elf_file(62, &["libc.so.6", "libm.so.6"], &[("libc.so.6", vs)]);
        let ok = platform(&libc(&["GLIBC_2.2.5", "GLIBC_2.28", "GLIBC_2.17"]), &name("manylinux_2_28_x86_64")).unwrap();
        assert_eq!(ok, "the program runs where manylinux_2_28_x86_64 says: x86_64, needs libc.so.6, libm.so.6 and at most GLIBC_2.28\n");
        let refused = |program: Vec<u8>, tag: &str| platform(&program, &name(tag)).unwrap_err().msg;
        assert!(refused(libc(&["GLIBC_2.29"]), "manylinux_2_28_x86_64").contains("past manylinux_2_28_x86_64's GLIBC_2.28"));
        assert!(refused(libc(&["GLIBC_2.28"]), "manylinux2014_x86_64").contains("GLIBC_2.17"));
        platform(&libc(&["GLIBC_2.17"]), &name("manylinux2014_x86_64")).unwrap();
        assert!(refused(libc(&["GLIBC_ABI_DT_RELR"]), "manylinux_2_28_x86_64").contains("GLIBC_ABI_DT_RELR"));
        assert!(refused(libc(&["GLIBC_PRIVATE"]), "manylinux_2_28_x86_64").contains("GLIBC_PRIVATE"));
        assert!(refused(libc(&["GLIBC_2.17"]), "manylinux_2_28_aarch64").contains("not aarch64's"));
        assert!(refused(elf_file(62, &["libssl.so.3", "libc.so.6"], &[]), "manylinux_2_28_x86_64").contains("libssl.so.3"));
        let cxx = elf_file(62, &["libstdc++.so.6"], &[("libstdc++.so.6", &["GLIBCXX_3.4.30"])]);
        assert!(refused(cxx, "manylinux_2_28_x86_64").contains("GLIBCXX_3.4.30"));
        assert!(refused(macho_file(0x0100_000c, (11, 0)), "manylinux_2_28_x86_64").contains("not an ELF"));
        platform(&macho_file(0x0100_000c, (11, 0)), &name("macosx_11_0_arm64")).unwrap();
        platform(&macho_file(0x0100_000c, (10, 15)), &name("macosx_11_0_arm64")).unwrap();
        assert!(refused(macho_file(0x0100_000c, (12, 0)), "macosx_11_0_arm64").contains("needs macOS 12.0"));
        assert!(refused(macho_file(0x0100_0007, (11, 0)), "macosx_11_0_arm64").contains("not arm64's"));
        for tag in ["any", "win_amd64", "linux_x86_64", "manylinux_x_y_x86_64", "manylinux_2_28_riscv64"] {
            assert!(platform(&libc(&["GLIBC_2.17"]), &name(tag)).is_err(), "{tag}");
        }
    }

    #[test]
    fn the_task_reads_a_file_and_says_what_it_holds() {
        let d = std::env::temp_dir().join(format!("xtask-wheel-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let program = crate::binfmt::tests::elf_file(62, &["libc.so.6"], &[("libc.so.6", &["GLIBC_2.17"])]);
        let path = crate::wheel::write(
            &{
                std::fs::write(d.join("glyd"), &program).unwrap();
                d.join("glyd")
            },
            "0.36.0rc1",
            "manylinux_2_28_x86_64",
            &{
                std::fs::write(d.join("LICENSE"), "Apache License\n").unwrap();
                d.join("LICENSE")
            },
            &{
                std::fs::write(d.join("NOTICE"), "the credits\n").unwrap();
                d.join("NOTICE")
            },
            &d,
        )
        .unwrap();
        let args = |v: &str| vec![path.display().to_string(), "--version".to_string(), v.to_string()];
        // (the version in either spelling: the wheel's names are Python's)
        for v in ["0.36.0rc1", "0.36.0-rc.1"] {
            let mut out = String::new();
            main(&args(v), &mut out).unwrap();
            assert!(out.contains("glyd-0.36.0rc1.dist-info/RECORD']\n"), "{out}");
            assert!(out.contains("what PyPI takes") && out.ends_with("at most GLIBC_2.17\n"), "{out}");
            assert!(out.lines().next().unwrap().ends_with("glyd-0.36.0rc1.data/scripts/glyd"), "{out}");
        }
        // --install: the script where pip puts it, its bytes, executable
        let mut out = String::new();
        let env = d.join("env");
        main(&[args("0.36.0rc1"), vec!["--install".into(), env.display().to_string()]].concat(), &mut out).unwrap();
        let installed = env.join("bin").join("glyd");
        assert!(out.ends_with(&format!("installed {}\n", installed.display())), "{out}");
        assert_eq!(std::fs::read(&installed).unwrap(), program);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&installed).unwrap().permissions().mode() & 0o777, 0o755);
        }
        let mut out = String::new();
        assert_eq!(main(&args("0.36.0"), &mut out).unwrap_err().code, 1);
        assert_eq!(main(&["--version".into(), "0.36.0".into()], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&[path.display().to_string()], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&[path.display().to_string(), "--version".into(), "x".into()], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&[path.display().to_string(), "--what".into()], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&[args("0.36.0rc1"), vec!["--install".into()]].concat(), &mut out).unwrap_err().code, 2);
        assert_eq!(main(&["none.whl".into(), "--version".into(), "0.36.0".into()], &mut out).unwrap_err().code, 1);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
