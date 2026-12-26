//! The PyPI package `glyd`: a binary wheel of the Rust `glyd` program, with no Python code in it.
//!
//!     cargo xtask wheel --bin target/release/glyd --version 0.36.0 --platform manylinux_2_28_x86_64 --out wheels   # wheels/glyd-0.36.0-py3-none-manylinux_2_28_x86_64.whl
//!
//! The wheel (the binary distribution format, PEP 427) holds the program as a script of its `.data` directory, `glyd-VERSION.data/scripts/glyd`, which pip and uv
//! install into the environment's bin folder as it is, executable; and `glyd-VERSION.dist-info/` with METADATA (core metadata 2.4), WHEEL (not purelib, the tag
//! `py3-none-PLATFORM`), licenses/LICENSE, licenses/NOTICE and RECORD (each file's sha256 as urlsafe base64 without padding, and its size; RECORD's own line
//! empty). `--version` is taken in either spelling (0.36.0-rc.1 or 0.36.0rc1) and written in Python's; `--license FILE` and `--notice FILE` are the license it
//! holds and the credits of others' work (default: the repository's LICENSE and NOTICE).
//! The zip's entries are stored (the standard library has no deflate), in a fixed order with a fixed time, so one program and version make the same bytes. The
//! engine is not in it (PyPI takes at most 100 MB a file): `glyd run` of this program says how to get it.

use crate::{bump_version, fail, sha256, usage, Res};
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: cargo xtask wheel --bin PATH --version V --platform TAG --out DIR [--license FILE] [--notice FILE]";

/// The PyPI page's text (the wheel's description).
const DESCRIPTION: &str = "# glyd

The Rust `glyd` program as a wheel: `pip install glyd` (or `uv tool install glyd`) puts the `glyd` command on the PATH. The wheel holds the program
and nothing of Python.

- `glyd FILE -o FILE.glyd` and `glyd -d FILE.glyd -o FILE`: Glyd's file codec, compression for files and object storage (`glyd --help`).
- `glyd run MODEL` and `glyd serve MODEL`: Glyd's LLM engine. The engine is not in this wheel (PyPI takes at most 100 MB a file). On Linux with an
  NVIDIA GPU install it with `curl -LsSf https://getglyd.com/install.sh | sh`, on Windows with `irm https://getglyd.com/install.ps1 | iex`
  (PowerShell); without it `glyd run` says so.

Releases of this package before 0.36.0 were a Python package, with the `gpu` and `vllm` extras of the vLLM path; that path was removed in 0.36.0.

Documentation: https://getglyd.com/docs/. Source: https://github.com/surya-koritala/Glyd.
";

/// One file of the wheel: its name in the zip, its bytes, and whether it is a program (its mode then 755, else 644).
pub(crate) struct Entry {
    pub(crate) name: String,
    pub(crate) data: Vec<u8>,
    pub(crate) exec: bool,
}

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    let (mut bin, mut version, mut platform, mut dir, mut license, mut notice) = (None, None, None, None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        let mut value = || inline.clone().or_else(|| it.next().cloned()).ok_or_else(|| usage(format!("{USAGE}\nwheel: {name} needs a value")));
        match name {
            "--bin" => bin = Some(PathBuf::from(value()?)),
            "--version" => version = Some(value()?),
            "--platform" => platform = Some(value()?),
            "--out" => dir = Some(PathBuf::from(value()?)),
            "--license" => license = Some(PathBuf::from(value()?)),
            "--notice" => notice = Some(PathBuf::from(value()?)),
            "-h" | "--help" => {
                *out += &format!("{USAGE}\n(xtask/src/wheel.rs says what it makes)\n");
                return Ok(());
            }
            _ => return Err(usage(format!("{USAGE}\nwheel: no option {a}"))),
        }
    }
    let (Some(bin), Some(version), Some(platform), Some(dir)) = (bin, version, platform, dir) else {
        return Err(usage(format!("{USAGE}\nwheel: --bin, --version, --platform and --out are all needed")));
    };
    let license = license.unwrap_or_else(|| repo.join("LICENSE"));
    let notice = notice.unwrap_or_else(|| repo.join("NOTICE"));
    let path = write(&bin, &version, &platform, &license, &notice, &dir)?;
    *out += &format!("{}\n", path.display());
    Ok(())
}

/// The wheel of the program at `bin`, written into `dir` (made where it is not there); its path.
pub fn write(bin: &Path, version: &str, platform: &str, license: &Path, notice: &Path, dir: &Path) -> Res<PathBuf> {
    let version = bump_version::spell(&bump_version::parse(version).map_err(|e| usage(format!("wheel: --version: {}", e.msg)))?, true);
    if platform.is_empty() || !platform.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_') {
        return Err(usage(format!("wheel: --platform {platform:?} is not a platform tag (manylinux_2_28_x86_64, macosx_11_0_arm64, win_amd64)")));
    }
    let program = std::fs::read(bin).map_err(|e| fail(format!("wheel: {}: {e}", bin.display())))?;
    let script = bin
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && !n.contains(','))
        .ok_or_else(|| fail(format!("wheel: {}: no file name", bin.display())))?;
    let text = |p: &Path| std::fs::read(p).map_err(|e| fail(format!("wheel: {}: {e}", p.display())));
    let bytes = wheel(&program, script, &version, platform, &text(license)?, &text(notice)?)?;
    std::fs::create_dir_all(dir).map_err(|e| fail(format!("wheel: {}: {e}", dir.display())))?;
    let path = dir.join(format!("glyd-{version}-py3-none-{platform}.whl"));
    std::fs::write(&path, bytes).map_err(|e| fail(format!("wheel: {}: {e}", path.display())))?;
    Ok(path)
}

/// The wheel's bytes: `program` as the script named `script`, the metadata of `version` (Python's spelling) for `platform`, the license and the credits.
pub(crate) fn wheel(program: &[u8], script: &str, version: &str, platform: &str, license: &[u8], notice: &[u8]) -> Res<Vec<u8>> {
    let info = format!("glyd-{version}.dist-info");
    let mut entries = vec![
        Entry { name: format!("glyd-{version}.data/scripts/{script}"), data: program.to_vec(), exec: true },
        Entry { name: format!("{info}/METADATA"), data: metadata(version).into_bytes(), exec: false },
        Entry {
            name: format!("{info}/WHEEL"),
            data: format!("Wheel-Version: 1.0\nGenerator: glyd xtask\nRoot-Is-Purelib: false\nTag: py3-none-{platform}\n").into_bytes(),
            exec: false,
        },
        Entry { name: format!("{info}/licenses/LICENSE"), data: license.to_vec(), exec: false },
        Entry { name: format!("{info}/licenses/NOTICE"), data: notice.to_vec(), exec: false },
    ];
    let mut record: String = entries.iter().map(|e| format!("{},sha256={},{}\n", e.name, base64url(&sha256::digest(&e.data)), e.data.len())).collect();
    record += &format!("{info}/RECORD,,\n");
    entries.push(Entry { name: format!("{info}/RECORD"), data: record.into_bytes(), exec: false });
    zip(&entries)
}

/// METADATA: the core metadata (2.4) of the release, with the PyPI page's text.
fn metadata(version: &str) -> String {
    let mut m = format!("Metadata-Version: 2.4\nName: glyd\nVersion: {version}\n");
    m += "Summary: Glyd's command line: compression for files and object storage, and the front door of Glyd's LLM engine (the Rust program; no Python code)\n";
    m += "Keywords: compression,lossless,llm,gpu,inference,object-storage\n";
    for (label, url) in [
        ("Homepage", "https://getglyd.com"),
        ("Documentation", "https://getglyd.com/docs/"),
        ("Source", "https://github.com/surya-koritala/Glyd"),
        ("Changelog", "https://getglyd.com/changelog/"),
        ("Issues", "https://github.com/surya-koritala/Glyd/issues"),
    ] {
        m += &format!("Project-URL: {label}, {url}\n");
    }
    for c in [
        "Development Status :: 4 - Beta",
        "Environment :: Console",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Operating System :: MacOS",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Rust",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Archiving :: Compression",
    ] {
        m += &format!("Classifier: {c}\n");
    }
    m += "License-Expression: Apache-2.0\nLicense-File: LICENSE\nLicense-File: NOTICE\nDescription-Content-Type: text/markdown\n\n";
    m + DESCRIPTION
}

/// Base64 with the URL's alphabet and no padding, as RECORD holds a digest.
pub(crate) fn base64url(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut s = String::new();
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..=chunk.len() {
            s.push(A[((n >> (18 - 6 * i)) & 63) as usize] as char);
        }
    }
    s
}

/// CRC-32 (the zip format's: polynomial 0xEDB88320, reflected).
pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    !data.iter().fold(!0u32, |c, &b| table[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8))
}

/// The zip of `entries`, stored, each at 1980-01-01 00:00 (the format's first day), made on Unix (its modes kept).
pub(crate) fn zip(entries: &[Entry]) -> Res<Vec<u8>> {
    const DATE: u16 = 0x21; // (1980-01-01: the year from 1980, the month, the day)
    let mut out = Vec::new();
    let mut central = Vec::new();
    let small = |n: usize, what: &str| u32::try_from(n).map_err(|_| fail(format!("wheel: {what} is 4 GiB or more, which a zip without ZIP64 cannot hold")));
    for e in entries {
        let (crc, size, name) = (crc32(&e.data), small(e.data.len(), &e.name)?, e.name.as_bytes());
        let offset = small(out.len(), "the wheel")?;
        let mode: u32 = if e.exec { 0o100755 } else { 0o100644 };
        let mut head = Vec::new();
        for v in [20u16, 0, 0, 0, DATE] {
            head.extend(v.to_le_bytes()); // (version needed 2.0, no flags, stored, the time, the date)
        }
        head.extend(crc.to_le_bytes());
        head.extend(size.to_le_bytes());
        head.extend(size.to_le_bytes());
        head.extend((name.len() as u16).to_le_bytes());
        head.extend(0u16.to_le_bytes());
        out.extend(0x0403_4b50u32.to_le_bytes());
        out.extend(&head);
        out.extend(name);
        out.extend(&e.data);
        central.extend(0x0201_4b50u32.to_le_bytes());
        central.extend(((3u16 << 8) | 20).to_le_bytes()); // (made on Unix, 2.0: the external attributes are a mode)
        central.extend(&head);
        for v in [0u16, 0, 0] {
            central.extend(v.to_le_bytes()); // (no comment, disk 0, no internal attributes)
        }
        central.extend((mode << 16).to_le_bytes());
        central.extend(offset.to_le_bytes());
        central.extend(name);
    }
    let (at, len) = (small(out.len(), "the wheel")?, small(central.len(), "the wheel's directory")?);
    out.extend(&central);
    let n = u16::try_from(entries.len()).map_err(|_| fail("wheel: too many files"))?;
    out.extend(0x0605_4b50u32.to_le_bytes());
    for v in [0u16, 0, n, n] {
        out.extend(v.to_le_bytes());
    }
    out.extend(len.to_le_bytes());
    out.extend(at.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One file read back from the zip's central directory: its name, mode, and the bytes its local header points at (checked against the CRC and sizes both say).
    struct Read {
        name: String,
        mode: u32,
        data: Vec<u8>,
    }

    fn u16_at(b: &[u8], i: usize) -> usize {
        u16::from_le_bytes([b[i], b[i + 1]]) as usize
    }

    fn u32_at(b: &[u8], i: usize) -> u32 {
        u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
    }

    /// The zip as a reader that knows the format reads it: the end record, the directory, each local header and its data.
    fn unzip(b: &[u8]) -> Vec<Read> {
        let end = b.len() - 22;
        assert_eq!(u32_at(b, end), 0x0605_4b50, "the end record is last");
        let (n, len, at) = (u16_at(b, end + 10), u32_at(b, end + 12) as usize, u32_at(b, end + 16) as usize);
        assert_eq!(at + len, end, "the directory ends where the end record starts");
        let mut files = Vec::new();
        let mut p = at;
        for _ in 0..n {
            assert_eq!(u32_at(b, p), 0x0201_4b50);
            assert_eq!(u16_at(b, p + 4) >> 8, 3, "made on Unix");
            let (crc, size, name_len) = (u32_at(b, p + 16), u32_at(b, p + 24) as usize, u16_at(b, p + 28));
            assert_eq!((u16_at(b, p + 10), u32_at(b, p + 20) as usize), (0, size), "stored");
            let (mode, offset) = (u32_at(b, p + 38) >> 16, u32_at(b, p + 42) as usize);
            let name = String::from_utf8(b[p + 46..p + 46 + name_len].to_vec()).unwrap();
            assert_eq!(u32_at(b, offset), 0x0403_4b50);
            assert_eq!(&b[offset + 30..offset + 30 + name_len], name.as_bytes());
            assert_eq!((u32_at(b, offset + 14), u32_at(b, offset + 22) as usize), (crc, size), "{name}: the local header says what the directory says");
            let start = offset + 30 + name_len + u16_at(b, offset + 28);
            let data = b[start..start + size].to_vec();
            assert_eq!(crc32(&data), crc, "{name}");
            files.push(Read { name, mode, data });
            p += 46 + name_len;
        }
        assert_eq!(p, end);
        files
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("xtask-wheel-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn known_checksums_and_encodings() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        for (data, want) in [(&b""[..], ""), (b"f", "Zg"), (b"fo", "Zm8"), (b"foo", "Zm9v"), (b"foob", "Zm9vYg"), (b"\xfb\xff\xfe", "-__-")] {
            assert_eq!(base64url(data), want, "{data:?}");
        }
        // (pip's own example: the digest of an empty file as RECORD writes it)
        assert_eq!(base64url(&sha256::digest(b"")), "47DEQpj8HBSa-_TImW-5JCeuQeRkm5NMpJWZG3hSuFU");
    }

    /// The wheel is the program as its one script, executable, beside the metadata pip reads, and RECORD names every file with its digest and size.
    #[test]
    fn the_wheel_holds_the_program_and_its_metadata() {
        let d = tmp("holds");
        let program: Vec<u8> = b"\x7fELF a program, with a, comma\n".iter().cycle().take(100_000).copied().collect();
        std::fs::write(d.join("glyd"), &program).unwrap();
        std::fs::write(d.join("LICENSE"), "Apache License\n").unwrap();
        std::fs::write(d.join("NOTICE"), "the credits\n").unwrap();
        let mut out = String::new();
        let args: Vec<String> =
            ["--bin", "BIN", "--version", "0.36.0-rc.1", "--platform", "manylinux_2_28_x86_64", "--out", "OUT", "--license", "LIC", "--notice", "NOT"]
                .iter()
                .map(|a| match *a {
                    "BIN" => d.join("glyd").display().to_string(),
                    "OUT" => d.join("wheels").display().to_string(),
                    "LIC" => d.join("LICENSE").display().to_string(),
                    "NOT" => d.join("NOTICE").display().to_string(),
                    a => a.to_string(),
                })
                .collect();
        main(Path::new("/nonexistent"), &args, &mut out).unwrap();
        let path = d.join("wheels").join("glyd-0.36.0rc1-py3-none-manylinux_2_28_x86_64.whl");
        assert_eq!(out.trim(), path.display().to_string());
        let bytes = std::fs::read(&path).unwrap();
        let files = unzip(&bytes);
        let names: Vec<&str> = files.iter().map(|f| f.name.as_str()).collect();
        let info = "glyd-0.36.0rc1.dist-info";
        assert_eq!(
            names,
            [
                "glyd-0.36.0rc1.data/scripts/glyd".to_string(),
                format!("{info}/METADATA"),
                format!("{info}/WHEEL"),
                format!("{info}/licenses/LICENSE"),
                format!("{info}/licenses/NOTICE"),
                format!("{info}/RECORD")
            ]
        );
        assert!(!names.iter().any(|n| n.ends_with(".py") || n.ends_with(".pth")), "no Python in it: {names:?}");
        assert_eq!((files[0].data.as_slice(), files[0].mode), (program.as_slice(), 0o100755));
        assert!(files[1..].iter().all(|f| f.mode == 0o100644));
        let text = |i: usize| String::from_utf8(files[i].data.clone()).unwrap();
        let meta = text(1);
        for line in [
            "Metadata-Version: 2.4\n",
            "Name: glyd\n",
            "Version: 0.36.0rc1\n",
            "License-Expression: Apache-2.0\n",
            "License-File: LICENSE\nLicense-File: NOTICE\n",
        ] {
            assert!(meta.contains(line), "{line}: {meta}");
        }
        assert!(meta.contains("\n\n# glyd\n") && meta.contains("install.sh") && !meta.contains("Requires-Dist") && !meta.contains("Provides-Extra"), "{meta}");
        assert_eq!(text(2), "Wheel-Version: 1.0\nGenerator: glyd xtask\nRoot-Is-Purelib: false\nTag: py3-none-manylinux_2_28_x86_64\n");
        assert_eq!((text(3).as_str(), text(4).as_str()), ("Apache License\n", "the credits\n"));
        // RECORD: each file but itself with its digest and size, itself with neither
        let record = text(5);
        let lines: Vec<&str> = record.lines().collect();
        assert_eq!(lines.len(), files.len());
        for (f, line) in files[..5].iter().zip(&lines) {
            assert_eq!(*line, format!("{},sha256={},{}", f.name, base64url(&sha256::digest(&f.data)), f.data.len()));
        }
        assert_eq!(lines[5], format!("{info}/RECORD,,"));
        // the same program and version: the same bytes
        let again = wheel(&program, "glyd", "0.36.0rc1", "manylinux_2_28_x86_64", b"Apache License\n", b"the credits\n").unwrap();
        assert_eq!(again, bytes);
        // a zip reader of the system's, where there is one, takes it too
        if std::process::Command::new("unzip").arg("-v").output().is_ok_and(|o| o.status.success()) {
            let o = std::process::Command::new("unzip").arg("-tq").arg(&path).output().unwrap();
            assert!(o.status.success(), "unzip -t: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn what_is_refused() {
        let d = tmp("refused");
        std::fs::write(d.join("glyd"), b"x").unwrap();
        std::fs::write(d.join("LICENSE"), b"x").unwrap();
        std::fs::write(d.join("NOTICE"), b"x").unwrap();
        let (bin, lic, not, out) = (d.join("glyd"), d.join("LICENSE"), d.join("NOTICE"), d.join("w"));
        for (version, platform) in [("0.36", "manylinux_2_28_x86_64"), ("0.36.0", "Manylinux_2_28"), ("0.36.0", ""), ("0.36.0", "linux-x86_64")] {
            assert_eq!(write(&bin, version, platform, &lic, &not, &out).unwrap_err().code, 2, "{version} {platform}");
        }
        assert_eq!(write(&d.join("none"), "0.36.0", "macosx_11_0_arm64", &lic, &not, &out).unwrap_err().code, 1);
        assert_eq!(write(&bin, "0.36.0", "macosx_11_0_arm64", &d.join("none"), &not, &out).unwrap_err().code, 1);
        assert_eq!(write(&bin, "0.36.0", "macosx_11_0_arm64", &lic, &d.join("none"), &out).unwrap_err().code, 1);
        let mut s = String::new();
        assert_eq!(main(Path::new("/nonexistent"), &["--bin".to_string(), bin.display().to_string()], &mut s).unwrap_err().code, 2);
        assert_eq!(main(Path::new("/nonexistent"), &["--what".to_string()], &mut s).unwrap_err().code, 2);
        // and a release's version in Cargo's spelling is written in Python's
        assert!(write(&bin, "v0.36.0-beta.2", "macosx_11_0_arm64", &lic, &not, &out).unwrap().ends_with("glyd-0.36.0b2-py3-none-macosx_11_0_arm64.whl"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
