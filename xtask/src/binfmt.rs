//! What a program's file says it needs of the system it runs on, read from its headers alone: an ELF program's machine, the libraries it names
//! (DT_NEEDED) and the versions of their symbols it binds to (the GNU version needs: GLIBC_2.28, GCC_7.0.0, ...); a Mach-O program's CPU and the
//! oldest macOS it runs on (LC_BUILD_VERSION, or LC_VERSION_MIN_MACOSX). This is what `auditwheel show` read of the wheel's program for the
//! release's check of the manylinux tag, and what a macOS tag promises.

use crate::{fail, Res};

/// An ELF program's needs.
#[derive(Debug, PartialEq)]
pub struct Elf {
    /// e_machine: 62 x86_64, 183 aarch64.
    pub machine: u16,
    /// The libraries it names, in order.
    pub needed: Vec<String>,
    /// Each version it needs, as named (`GLIBC_2.17`), with the library that defines it.
    pub versions: Vec<(String, String)>,
}

/// A Mach-O program's needs.
#[derive(Debug, PartialEq)]
pub struct MachO {
    /// cputype: 0x0100000c arm64, 0x01000007 x86_64.
    pub cpu: u32,
    /// The oldest macOS it runs on: (major, minor, patch).
    pub min_os: (u32, u32, u32),
}

fn at<const N: usize>(b: &[u8], i: usize) -> Res<[u8; N]> {
    b.get(i..i + N).and_then(|s| s.try_into().ok()).ok_or_else(|| fail(format!("the program's headers are cut (at byte {i})")))
}

fn u16_at(b: &[u8], i: usize) -> Res<u16> {
    Ok(u16::from_le_bytes(at(b, i)?))
}

fn u32_at(b: &[u8], i: usize) -> Res<u32> {
    Ok(u32::from_le_bytes(at(b, i)?))
}

fn u64_at(b: &[u8], i: usize) -> Res<usize> {
    usize::try_from(u64::from_le_bytes(at(b, i)?)).map_err(|_| fail("an offset past what this computer addresses"))
}

/// The NUL-ended string at `i` of a string table.
fn cstr(table: &[u8], i: usize) -> Res<String> {
    let rest = table.get(i..).ok_or_else(|| fail("a name past its string table"))?;
    let end = rest.iter().position(|&c| c == 0).ok_or_else(|| fail("a name with no end in its string table"))?;
    String::from_utf8(rest[..end].to_vec()).map_err(|_| fail("a name that is not UTF-8"))
}

/// A 64-bit little-endian ELF file's machine, needed libraries and version needs, from its section headers (a stripped program keeps them).
pub fn elf(b: &[u8]) -> Res<Elf> {
    if b.get(..4) != Some(b"\x7fELF") {
        return Err(fail("not an ELF file"));
    }
    if b.get(4..6) != Some(&[2, 1]) {
        return Err(fail("not a 64-bit little-endian ELF file"));
    }
    let machine = u16_at(b, 18)?;
    let (shoff, shentsize, shnum) = (u64_at(b, 0x28)?, u16_at(b, 0x3a)? as usize, u16_at(b, 0x3c)? as usize);
    if shoff == 0 || shnum == 0 || shentsize < 64 {
        return Err(fail("an ELF file with no section headers"));
    }
    // (type, offset, size, link, info) of each section
    let sections: Vec<(u32, usize, usize, usize, usize)> = (0..shnum)
        .map(|s| {
            let h = shoff + s * shentsize;
            Ok((u32_at(b, h + 4)?, u64_at(b, h + 0x18)?, u64_at(b, h + 0x20)?, u32_at(b, h + 0x28)? as usize, u32_at(b, h + 0x2c)? as usize))
        })
        .collect::<Res<_>>()?;
    let bytes = |s: usize| -> Res<&[u8]> {
        let &(_, off, size, ..) = sections.get(s).ok_or_else(|| fail("a section's link names no section"))?;
        b.get(off..off.saturating_add(size)).ok_or_else(|| fail("a section past the end of the file"))
    };
    const DYNAMIC: u32 = 6;
    const VERNEED: u32 = 0x6fff_fffe;
    let mut needed = Vec::new();
    let mut versions = Vec::new();
    for (i, &(kind, _, size, link, info)) in sections.iter().enumerate() {
        if kind == DYNAMIC {
            let (d, strings) = (bytes(i)?, bytes(link)?);
            for e in 0..size / 16 {
                let tag = u64::from_le_bytes(at(d, e * 16)?);
                if tag == 0 {
                    break;
                }
                if tag == 1 {
                    needed.push(cstr(strings, u64_at(d, e * 16 + 8)?)?);
                }
            }
        } else if kind == VERNEED {
            let (v, strings) = (bytes(i)?, bytes(link)?);
            let mut p = 0usize;
            for _ in 0..info {
                let (count, file, mut aux, next) =
                    (u16_at(v, p + 2)?, cstr(strings, u32_at(v, p + 4)? as usize)?, p + u32_at(v, p + 8)? as usize, u32_at(v, p + 12)?);
                for _ in 0..count {
                    versions.push((cstr(strings, u32_at(v, aux + 8)? as usize)?, file.clone()));
                    match u32_at(v, aux + 12)? {
                        0 => break,
                        n => aux += n as usize,
                    }
                }
                if next == 0 {
                    break;
                }
                p += next as usize;
            }
        }
    }
    Ok(Elf { machine, needed, versions })
}

/// A 64-bit Mach-O file's CPU and the oldest macOS it runs on.
pub fn macho(b: &[u8]) -> Res<MachO> {
    if u32_at(b, 0).ok() != Some(0xfeed_facf) {
        return Err(fail("not a 64-bit Mach-O file (a universal one is not read)"));
    }
    let (cpu, ncmds) = (u32_at(b, 4)?, u32_at(b, 16)?);
    let mut p = 32usize;
    let mut min_os = None;
    for _ in 0..ncmds {
        let (cmd, size) = (u32_at(b, p)?, u32_at(b, p + 4)? as usize);
        // (LC_BUILD_VERSION: platform 1 is macOS, then minos; LC_VERSION_MIN_MACOSX: its version. Each xxxx.yy.zz in nibbles.)
        let v = match cmd {
            0x32 if u32_at(b, p + 8)? == 1 => Some(u32_at(b, p + 12)?),
            0x24 => Some(u32_at(b, p + 8)?),
            _ => None,
        };
        if let Some(v) = v {
            min_os = Some((v >> 16, (v >> 8) & 0xff, v & 0xff));
        }
        if size < 8 {
            return Err(fail("a load command of less than 8 bytes"));
        }
        p += size;
    }
    let min_os = min_os.ok_or_else(|| fail("a Mach-O file that names no oldest macOS (no LC_BUILD_VERSION for macOS, no LC_VERSION_MIN_MACOSX)"))?;
    Ok(MachO { cpu, min_os })
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A small ELF file of `machine` naming `needed` and needing `versions` (each a library and its version names), laid out as a linker lays one out:
    /// the ELF header, then .dynstr, .dynamic, .gnu.version_r and .shstrtab, then the section headers.
    pub fn elf_file(machine: u16, needed: &[&str], versions: &[(&str, &[&str])]) -> Vec<u8> {
        let mut dynstr = vec![0u8];
        let mut name = |s: &str| {
            let i = dynstr.len();
            dynstr.extend(s.as_bytes());
            dynstr.push(0);
            i as u64
        };
        let mut dynamic = Vec::new();
        for n in needed {
            dynamic.extend(1u64.to_le_bytes());
            dynamic.extend(name(n).to_le_bytes());
        }
        dynamic.extend([0u8; 16]);
        let mut verneed = Vec::new();
        for (i, (file, names)) in versions.iter().enumerate() {
            let next = if i + 1 == versions.len() { 0 } else { 16 + 16 * names.len() as u32 };
            verneed.extend(1u16.to_le_bytes());
            verneed.extend((names.len() as u16).to_le_bytes());
            verneed.extend((name(file) as u32).to_le_bytes());
            verneed.extend(16u32.to_le_bytes());
            verneed.extend(next.to_le_bytes());
            for (j, v) in names.iter().enumerate() {
                verneed.extend(0u32.to_le_bytes());
                verneed.extend(0u16.to_le_bytes());
                verneed.extend(0u16.to_le_bytes());
                verneed.extend((name(v) as u32).to_le_bytes());
                verneed.extend((if j + 1 == names.len() { 0u32 } else { 16 }).to_le_bytes());
            }
        }
        let shstr = b"\0.dynstr\0.dynamic\0.gnu.version_r\0.shstrtab\0".to_vec();
        let mut f = vec![0u8; 64];
        f[..6].copy_from_slice(b"\x7fELF\x02\x01");
        f[18..20].copy_from_slice(&machine.to_le_bytes());
        let mut place = |data: &[u8]| {
            let off = f.len();
            f.extend(data);
            off as u64
        };
        let offs = [place(&dynstr), place(&dynamic), place(&verneed), place(&shstr)];
        let shoff = f.len() as u64;
        // (the null section, then each: name, type, offset, size, link, info)
        let rows: [(u32, u32, u64, usize, u32, u32); 5] = [
            (0, 0, 0, 0, 0, 0),
            (1, 3, offs[0], dynstr.len(), 0, 0),
            (9, 6, offs[1], dynamic.len(), 1, 0),
            (18, 0x6fff_fffe, offs[2], verneed.len(), 1, versions.len() as u32),
            (33, 3, offs[3], shstr.len(), 0, 0),
        ];
        for (name, kind, off, size, link, info) in rows {
            let mut h = [0u8; 64];
            h[0..4].copy_from_slice(&name.to_le_bytes());
            h[4..8].copy_from_slice(&kind.to_le_bytes());
            h[0x18..0x20].copy_from_slice(&off.to_le_bytes());
            h[0x20..0x28].copy_from_slice(&(size as u64).to_le_bytes());
            h[0x28..0x2c].copy_from_slice(&link.to_le_bytes());
            h[0x2c..0x30].copy_from_slice(&info.to_le_bytes());
            f.extend(h);
        }
        f[0x28..0x30].copy_from_slice(&shoff.to_le_bytes());
        f[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        f[0x3c..0x3e].copy_from_slice(&5u16.to_le_bytes());
        f[0x3e..0x40].copy_from_slice(&4u16.to_le_bytes());
        f
    }

    /// A small Mach-O file of `cpu` whose LC_BUILD_VERSION says macOS `min` (major, minor), after a load command of another kind.
    pub fn macho_file(cpu: u32, min: (u32, u32)) -> Vec<u8> {
        let mut f = Vec::new();
        for v in [0xfeed_facfu32, cpu, 0, 2, 2, 16 + 24, 0, 0] {
            f.extend(v.to_le_bytes());
        }
        // (LC_UUID-like filler, then LC_BUILD_VERSION: platform macOS, minos, sdk, no tools)
        for v in [0x1bu32, 16, 0, 0] {
            f.extend(v.to_le_bytes());
        }
        for v in [0x32u32, 24, 1, (min.0 << 16) | (min.1 << 8), 15 << 16, 0] {
            f.extend(v.to_le_bytes());
        }
        f
    }

    #[test]
    fn an_elf_files_needs_are_read() {
        let f = elf_file(62, &["libgcc_s.so.1", "libc.so.6"], &[("libgcc_s.so.1", &["GCC_3.0"]), ("libc.so.6", &["GLIBC_2.2.5", "GLIBC_2.28", "GLIBC_2.17"])]);
        let e = elf(&f).unwrap();
        assert_eq!(e.machine, 62);
        assert_eq!(e.needed, ["libgcc_s.so.1", "libc.so.6"]);
        let v: Vec<(&str, &str)> = e.versions.iter().map(|(v, l)| (v.as_str(), l.as_str())).collect();
        assert_eq!(v, [("GCC_3.0", "libgcc_s.so.1"), ("GLIBC_2.2.5", "libc.so.6"), ("GLIBC_2.28", "libc.so.6"), ("GLIBC_2.17", "libc.so.6")]);
        // (cut in the header, before the section headers, and in a section header)
        let shoff = u64::from_le_bytes(f[0x28..0x30].try_into().unwrap()) as usize;
        for cut in [3, 20, 60, shoff + 70] {
            assert!(elf(&f[..cut]).is_err(), "{cut}");
        }
        assert!(elf(b"MZ not an ELF").is_err());
    }

    #[test]
    fn a_macho_files_needs_are_read() {
        let f = macho_file(0x0100_000c, (11, 0));
        assert_eq!(macho(&f).unwrap(), MachO { cpu: 0x0100_000c, min_os: (11, 0, 0) });
        assert_eq!(macho(&macho_file(0x0100_0007, (10, 12))).unwrap().min_os, (10, 12, 0));
        assert!(macho(&f[..40]).is_err());
        assert!(macho(b"\x7fELF").is_err());
    }

    /// The program this crate is built as, where this computer's programs are of one of the two forms: read with no error, and as the system's tools say
    /// where they are there (a Linux program's libraries; a Mac's oldest macOS).
    #[test]
    fn this_computers_own_program_is_read() {
        let me = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        if cfg!(target_os = "linux") && cfg!(target_endian = "little") && cfg!(target_pointer_width = "64") {
            let e = elf(&me).unwrap();
            assert!(e.needed.iter().any(|n| n.starts_with("libc.so")), "{e:?}");
            assert!(e.versions.iter().any(|(v, _)| v.starts_with("GLIBC_2.")), "{e:?}");
        } else if cfg!(target_os = "macos") && cfg!(target_pointer_width = "64") {
            let m = macho(&me).unwrap();
            assert!(m.min_os.0 >= 10, "{m:?}");
        }
    }
}
