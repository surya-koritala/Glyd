//! A kernel that uses more than 64 registers a thread names its block size (__launch_bounds__), or a launch of 1,024 threads fails.
//!
//!     cargo xtask kernel-regs PTXAS_OUTPUT KERNELS_DIR
//!
//! PTXAS_OUTPUT is nvcc's `-Xptxas -v` output for one architecture (ci.yml's kernels job compiles every architecture a build takes for it: consumer
//! Blackwell's compiler gives some kernels more registers than Ada's). A block of N threads needs N times the registers a thread uses, and an
//! SM's register file holds 65,536: a kernel with no __launch_bounds__ may be launched with 1,024 threads, so it keeps to 64. g4_add_norm used
//! 80 on sm_120 and could not be launched on an RTX 5060 Ti ("too many resources requested for launch", the M1 gate, 2026-11-21).
//! The bounds are read in KERNELS_DIR's .cu files and the files they include ("..."): kernels/fold.cu's include of the GPU library's
//! gpu/glyd_gpu_kernels.h puts the library's own kernels in the module, by their C++ names (_ZN4glib3kvc12write_kernelE...: write_kernel).
//!
//! This is scripts/check_kernel_regs.py in Rust (the script through v0.35.1): the same reading, the same lines and exit code. Since then it reads the names of a macro's kernels where the whole name is the macro's argument (`made`).

use crate::{fail, py, usage, Res};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The files of the module: KERNELS_DIR's .cu files and what they include ("..."), each once (the script's order: the last .cu first, then what it includes).
fn module(dir: &Path) -> Res<Vec<(PathBuf, String)>> {
    let mut todo: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| fail(format!("{}: {e}", dir.display())))?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".cu")))
        .collect();
    todo.sort();
    let mut files: Vec<(PathBuf, String)> = Vec::new();
    while let Some(p) = todo.pop() {
        let Ok(p) = std::fs::canonicalize(&p) else { continue };
        if files.iter().any(|(f, _)| *f == p) {
            continue;
        }
        let text = py::read(&p)?;
        // `#include\s+"([^"]+)"`
        for (i, _) in text.match_indices("#include") {
            let rest = &text[i + "#include".len()..];
            let ws = rest.len() - py::strip_start(rest).len();
            let Some(name) = rest[ws..].strip_prefix('"').filter(|_| ws > 0) else { continue };
            if let Some(end) = name.find('"').filter(|&e| e > 0) {
                todo.push(p.parent().unwrap_or(Path::new("/")).join(&name[..end]));
            }
        }
        files.push((p, text));
    }
    Ok(files)
}

/// `__launch_bounds__\((?:[^()]|\([^()]*\))*\)` at the start of `s`: its length (a bound's arguments may hold parentheses of their own:
/// `32 * (CW + PW)`, `(Tma12<NT, 2>::THREADS)`).
fn bound(s: &str) -> Option<usize> {
    let head = "__launch_bounds__(";
    let rest = s.strip_prefix(head)?;
    let mut chars = rest.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            ')' => return Some(head.len() + i + 1),
            '(' => loop {
                match chars.next()?.1 {
                    ')' => break,
                    '(' => return None,
                    _ => {}
                }
            },
            _ => {}
        }
    }
    None
}

fn spaces(s: &str) -> usize {
    s.len() - py::strip_start(s).len()
}

/// `\w+` at the start of `s`: its length.
fn ident(s: &str) -> usize {
    s.chars().take_while(|&c| word(c)).map(char::len_utf8).sum()
}

/// The kernels named with launch bounds: `__global__\s+void\s+BOUND\s+(\w+)\s*\(`, and a macro's (`BOUND\s+(\w+)##`: KERNEL_##N names, whose bounds
/// cover every kernel it makes).
fn bounded(src: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut at = 0;
    while let Some(i) = src[at..].find("__global__").map(|i| at + i) {
        // (each `\s+` at least one space)
        let gap = |j: usize| Some(j + spaces(&src[j..])).filter(|&k| k > j);
        let matched = (|| {
            let j = gap(i + "__global__".len())?;
            let j = gap(j + src[j..].strip_prefix("void").map(|_| 4)?)?;
            let j = gap(j + bound(&src[j..])?)?;
            let w = ident(&src[j..]);
            let k = j + w + spaces(&src[j + w..]);
            (w > 0 && src[k..].starts_with('(')).then(|| (src[j..j + w].to_string(), k + 1))
        })();
        match matched {
            Some((name, end)) => {
                out.insert(name);
                at = end;
            }
            None => at = i + 1,
        }
    }
    let mut at = 0;
    while let Some(i) = src[at..].find("__launch_bounds__(").map(|i| at + i) {
        let matched = bound(&src[i..]).and_then(|b| {
            let j = i + b;
            let n = spaces(&src[j..]);
            let w = ident(&src[j + n..]);
            (n > 0 && w > 0 && src[j + n + w..].starts_with("##")).then(|| (src[j + n..j + n + w].to_string(), j + n + w + 2))
        });
        match matched {
            Some((name, end)) => {
                out.insert(name);
                at = end;
            }
            None => at = i + 1,
        }
    }
    out
}

/// The arguments of a list that begins right behind its `(`, cut at its own commas; None where it is not closed.
fn arguments(s: &str) -> Option<Vec<&str>> {
    let (mut depth, mut from, mut out) = (0usize, 0, Vec::new());
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' if depth == 0 => {
                out.push(s[from..i].trim());
                return Some(out);
            }
            ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
    }
    None
}

/// The kernels of the macros that take a kernel's whole name as an argument, with launch bounds beside it: `#define MACRO(NAME, ..) .. __global__ void BOUND NAME(..`, then `MACRO(name, ..)` at the start of a line. Each by
/// its own name: `bounded` has the parameter's of these, which is no kernel's.
fn made(src: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut macros: BTreeMap<&str, usize> = BTreeMap::new();
    let mut lines = src.lines();
    while let Some(line) = lines.next() {
        let Some(def) = line.trim_start().strip_prefix("#define ").map(str::trim_start) else {
            let t = line.trim_start();
            let w = ident(t);
            if let Some(&at) = macros.get(&t[..w]) {
                let name = t[w..].strip_prefix('(').and_then(arguments).and_then(|a| a.get(at).copied());
                out.extend(name.filter(|n| !n.is_empty() && ident(n) == n.len()).map(str::to_string));
            }
            continue;
        };
        let mut body = def.to_string();
        while body.ends_with('\\') {
            body.pop();
            body.push('\n');
            body += lines.next().unwrap_or("");
        }
        let w = ident(def);
        // (a macro defined again, or for another architecture, is what it was defined as last)
        macros.remove(&def[..w]);
        let Some(params) = body[w..].strip_prefix('(').and_then(arguments) else { continue };
        let whole = bounded(&body);
        if let Some(at) = params.iter().position(|p| whole.contains(*p)) {
            macros.insert(&def[..w], at);
        }
    }
    out
}

/// A kernel's name as its source writes it: a C++ kernel's last name (_ZN4glib3kvc12write_kernelENS0_11WriteParamsE: write_kernel), an extern "C" one's own.
fn plain(k: &str) -> &str {
    if !k.starts_with("_Z") {
        return k;
    }
    let (mut i, mut name) = (if k.starts_with("_ZN") { 3 } else { 2 }, k);
    let b = k.as_bytes();
    while i < b.len() && b[i].is_ascii_digit() {
        let d = b[i..].iter().take_while(|c| c.is_ascii_digit()).count();
        let n: usize = k[i..i + d].parse().unwrap_or(usize::MAX);
        i += d;
        let end = i.saturating_add(n).min(k.len());
        name = k.get(i..end).unwrap_or("");
        i = i.saturating_add(n);
    }
    name
}

/// {kernel: registers a thread} of a ptxas `-v` output: each `Compiling entry function 'NAME'`, then its `Used N registers`.
fn registers(text: &str) -> BTreeMap<String, u64> {
    let (mut regs, mut cur): (BTreeMap<String, u64>, Option<String>) = (BTreeMap::new(), None);
    for line in text.split_inclusive('\n') {
        let entry = line.find("Compiling entry function '").and_then(|i| {
            let rest = &line[i + "Compiling entry function '".len()..];
            rest.find('\'').filter(|&e| e > 0).map(|e| rest[..e].to_string())
        });
        if entry.is_some() {
            cur = entry;
            continue;
        }
        let used = line.match_indices("Used ").find_map(|(i, m)| {
            let rest = &line[i + m.len()..];
            let d = rest.bytes().take_while(u8::is_ascii_digit).count();
            (d > 0 && rest[d..].starts_with(" registers")).then(|| rest[..d].parse::<u64>().unwrap_or(u64::MAX))
        });
        if let Some(n) = used {
            if let Some(k) = cur.take() {
                regs.insert(k, n);
            }
        }
    }
    regs
}

fn check(ptxas: &str, src: &str) -> (String, bool) {
    let regs = registers(ptxas);
    let (bounded, made) = (bounded(src), made(src));
    let named = |k: &str| made.contains(k) || bounded.iter().any(|b| k.starts_with(b.as_str()));
    let bad: Vec<(&String, &u64)> = regs.iter().filter(|(k, n)| **n > 64 && !named(plain(k))).collect();
    let mut out = String::new();
    for (k, n) in &bad {
        out += &format!("{k}: {n} registers a thread with no __launch_bounds__ (at most 64: a block of 1,024 threads needs 65,536)\n");
    }
    out += &format!("{} kernels, {} past 64 registers without __launch_bounds__\n", regs.len(), bad.len());
    (out, bad.is_empty())
}

pub fn main(args: &[String], out: &mut String) -> Res<()> {
    let [ptxas, dir] = args else { return Err(usage("usage: cargo xtask kernel-regs PTXAS_OUTPUT KERNELS_DIR")) };
    let src: String = module(Path::new(dir))?.into_iter().map(|(_, t)| t).collect();
    let (said, ok) = check(&py::read(Path::new(ptxas))?, &src);
    *out += &said;
    if ok {
        Ok(())
    } else {
        Err(fail(""))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_as_the_script_read_them() {
        // (the script's plain() and patterns gave these, run once on the same strings)
        assert_eq!(plain("_ZN4glib3kvc12write_kernelENS0_11WriteParamsE"), "write_kernel");
        assert_eq!(plain("_Z10g4_add_normPfi"), "g4_add_nor");
        assert_eq!(plain("_ZN4glib99xE"), "xE");
        assert_eq!(plain("rmsnorm1p"), "rmsnorm1p");
        let src = "__global__ void __launch_bounds__(256) a_kernel(int x)\n__global__  void\n__launch_bounds__(32 * (CW + PW), 2)  b_k (\n\
                   __global__ void __launch_bounds__(((1))) c_k(\n__global__ void d_k(\n#define K(N) __global__ void __launch_bounds__(128) e_##N(\n\
                   __launch_bounds__((Tma12<NT, 2>::THREADS)) f_kernel##x\n__global__ void __launch_bounds__(64)g_k(";
        assert_eq!(bounded(src).into_iter().collect::<Vec<_>>(), ["a_kernel", "b_k", "e_", "f_kernel"]);
    }

    /// A macro whose argument is a kernel's whole name: every use of it is a kernel with the macro's bound, by its own name alone, and one whose kernels have none, or whose argument is something else, names nothing.
    #[test]
    fn a_macros_kernels_are_read_by_the_names_it_is_given() {
        let src = "#define PICKS(NT, NAME) \\\n    extern \"C\" __global__ void __launch_bounds__(128) NAME(const int* a, \\\n        int b) { \\\n        body<NT>(a, b); \\\n    }\n\
                   PICKS(2, picks)\n  PICKS((1, 2), picks_8)  // its kernel of one tile\n#undef PICKS\n\
                   #define FREE(NAME) extern \"C\" __global__ void NAME(int b) {}\nFREE(free_one)\n\
                   #define TILE(NAME, N) __global__ void __launch_bounds__(N, 1) tile##NAME(int b) {}\nTILE(4, 128)\n";
        assert_eq!(made(src).into_iter().collect::<Vec<_>>(), ["picks", "picks_8"]);
        let ptxas = |k: &str| format!("info    : Compiling entry function '{k}' for 'sm_89'\ninfo    : Used 90 registers, used 0 barriers\n");
        for (k, fine) in [("picks", true), ("picks_8", true), ("tile4", true), ("picks_9", false), ("free_one", false), ("NT", false)] {
            assert_eq!(check(&ptxas(k), src).1, fine, "{k}");
        }
    }

    /// tests/kernels: a small folder of kernels (bounds with parentheses, a macro's, a C++ namespace's, includes in a cycle and one not there, a hidden
    /// file) with ptxas outputs, and what scripts/check_kernel_regs.py printed for them (recorded from the script once).
    #[test]
    fn does_what_the_script_did() {
        let cases = crate::record::cases("kernels", "");
        assert!(cases.len() >= 4, "{} cases", cases.len());
        for (name, c) in cases {
            let dir = std::env::temp_dir().join(format!("xtask-kernel-regs-{}-{name}", std::process::id()));
            for (h, text) in &c.0 {
                if let Some(f) = h.strip_prefix("IN ") {
                    std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
                    std::fs::write(dir.join(f), text).unwrap();
                }
            }
            let mut said = String::new();
            let ok = main(&[dir.join("ptxas.txt").to_string_lossy().into(), dir.join("k").to_string_lossy().into()], &mut said).is_ok();
            std::fs::remove_dir_all(&dir).unwrap();
            assert_eq!((said.as_str(), i32::from(!ok)), (c.one("STDOUT"), c.exit()), "{name}");
        }
    }
}
