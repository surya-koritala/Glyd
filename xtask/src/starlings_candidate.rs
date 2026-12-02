//! Check a private native Starlings candidate (starlings/scripts/build-candidate.sh's output) without extracting or executing its contents.
//!
//!     cargo xtask starlings-candidate DIR
//!
//! DIR holds the archive and its SHA256SUMS and nothing else, is the user's own and private (0700); the archive holds the build's files with their
//! modes and nothing else, their own SHA256SUMS agree, BUILD.json is the manifest of this checkout's revision, version and host, Cargo.lock and the
//! compiler are this checkout's, cargo's receipt names one finished build of the starlings program from this checkout, and the program is the one
//! this checkout's target directory holds. A refusal prints its code on stderr and exits 2; anything else that goes wrong prints
//! CANDIDATE_VERIFICATION_FAILED and exits 2.
//!
//! This is starlings/scripts/verify-candidate.py in Rust (the script through v0.35.1): the same checks in the same order, the same codes. Its
//! self-test is this module's tests.

use crate::gzip;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

const LIMIT: usize = 128 * 1024 * 1024;
/// The archive's files: (name, mode, most bytes), in the order SHA256SUMS lists them.
const FILES: [(&str, u32, usize); 6] = [
    ("starlings", 0o755, 96 * 1024 * 1024),
    ("BUILD.json", 0o644, 16384),
    ("Cargo.lock", 0o644, 1024 * 1024),
    ("RUSTC.txt", 0o644, 65536),
    ("CARGO-BUILD.jsonl", 0o644, 16 * 1024 * 1024),
    ("SHA256SUMS", 0o600, 4096),
];
const TARGETS: [&str; 4] = ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-apple-darwin", "aarch64-apple-darwin"];

/// A refusal's code, or a failure of another kind (the script's CANDIDATE_VERIFICATION_FAILED).
#[derive(Debug, PartialEq)]
pub enum Why {
    Refused(&'static str),
    Failed(String),
}

type Res<T> = Result<T, Why>;

fn require(ok: bool, code: &'static str) -> Res<()> {
    if ok {
        Ok(())
    } else {
        Err(Why::Refused(code))
    }
}

fn failed<E: std::fmt::Display>(e: E) -> Why {
    Why::Failed(e.to_string())
}

fn sha(data: &[u8]) -> String {
    crate::sha256::hex(data)
}

/// A regular file (not a link) of 1 to `limit` bytes.
fn bounded_file(path: &Path, limit: usize) -> Res<Vec<u8>> {
    let info = std::fs::symlink_metadata(path).map_err(failed)?;
    require(info.file_type().is_file(), "REGULAR_FILE_REQUIRED")?;
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(path).map_err(failed)?.take(limit as u64 + 1).read_to_end(&mut data).map_err(failed)?;
    require(!data.is_empty() && data.len() <= limit, "FILE_SIZE_LIMIT")?;
    Ok(data)
}

// ---- JSON as the script read it: json.loads with a refusal of a name twice in an object and of NaN, Infinity and -Infinity --------------------------

#[derive(Debug, Clone, PartialEq)]
enum V {
    Null,
    Bool(bool),
    /// An integer, as its digits (Python's are of any size).
    Int(String),
    Float(f64),
    Str(String),
    Arr(Vec<V>),
    Obj(Vec<(String, V)>),
}

impl V {
    fn get(&self, k: &str) -> Option<&V> {
        match self {
            V::Obj(o) => o.iter().find(|(n, _)| n == k).map(|(_, v)| v),
            _ => None,
        }
    }

    fn is_obj(&self) -> bool {
        matches!(self, V::Obj(_))
    }

    /// json.dumps(v, sort_keys=True): the script compared values so, which tells false from 0 and [] from {}.
    fn canon(&self) -> String {
        match self {
            V::Null => "null".into(),
            V::Bool(b) => b.to_string(),
            V::Int(i) => i.clone(),
            V::Float(f) => crate::json::Num::Float(*f).to_string().replace("inf", "Infinity").replace("nan", "NaN"),
            V::Str(s) => crate::json::Json::Str(s.clone()).dump(None, true),
            V::Arr(a) => format!("[{}]", a.iter().map(V::canon).collect::<Vec<_>>().join(", ")),
            V::Obj(o) => {
                let mut o: Vec<&(String, V)> = o.iter().collect();
                o.sort_by(|a, b| a.0.cmp(&b.0));
                format!(
                    "{{{}}}",
                    o.iter().map(|(k, v)| format!("{}: {}", crate::json::Json::Str(k.clone()).dump(None, true), v.canon())).collect::<Vec<_>>().join(", ")
                )
            }
        }
    }

    /// Python's == of what json.loads made: numbers by value (1 == 1.0, True == 1), objects whatever their order.
    fn same(&self, o: &V) -> bool {
        let num = |v: &V| match v {
            V::Bool(b) => Some(f64::from(u8::from(*b))),
            V::Int(i) => i.parse::<f64>().ok(),
            V::Float(f) => Some(*f),
            _ => None,
        };
        match (self, o) {
            (V::Null, V::Null) => true,
            (V::Str(a), V::Str(b)) => a == b,
            (V::Int(a), V::Int(b)) => a == b,
            (V::Arr(a), V::Arr(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y)),
            (V::Obj(a), V::Obj(b)) => a.len() == b.len() && a.iter().all(|(k, v)| o.get(k).is_some_and(|w| v.same(w))),
            _ => matches!((num(self), num(o)), (Some(x), Some(y)) if x == y),
        }
    }
}

struct P<'a> {
    s: &'a [char],
    at: usize,
    depth: usize,
}

impl P<'_> {
    fn bad(&self) -> Why {
        Why::Failed(format!("not JSON at character {}", self.at))
    }

    fn ws(&mut self) {
        while matches!(self.s.get(self.at), Some(' ' | '\t' | '\n' | '\r')) {
            self.at += 1;
        }
    }

    fn lit(&mut self, w: &str) -> bool {
        let n = w.chars().count();
        if self.s.get(self.at..self.at + n).is_some_and(|x| x.iter().copied().eq(w.chars())) {
            self.at += n;
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Res<V> {
        self.depth += 1;
        if self.depth > 900 {
            return Err(Why::Failed("too deep".into()));
        }
        let v = self.value_in();
        self.depth -= 1;
        v
    }

    fn value_in(&mut self) -> Res<V> {
        match self.s.get(self.at) {
            Some('"') => Ok(V::Str(self.string()?)),
            Some('{') => {
                self.at += 1;
                self.ws();
                let mut pairs: Vec<(String, V)> = Vec::new();
                if self.lit("}") {
                    return Ok(V::Obj(pairs));
                }
                loop {
                    if self.s.get(self.at) != Some(&'"') {
                        return Err(self.bad());
                    }
                    let k = self.string()?;
                    self.ws();
                    if !self.lit(":") {
                        return Err(self.bad());
                    }
                    self.ws();
                    let v = self.value()?;
                    pairs.push((k, v));
                    self.ws();
                    if self.lit("}") {
                        break;
                    }
                    if !self.lit(",") {
                        return Err(self.bad());
                    }
                    self.ws();
                }
                // (object_pairs_hook: a name twice is refused when its object closes)
                let names: BTreeSet<&str> = pairs.iter().map(|(k, _)| k.as_str()).collect();
                require(names.len() == pairs.len(), "DUPLICATE_JSON_KEY")?;
                Ok(V::Obj(pairs))
            }
            Some('[') => {
                self.at += 1;
                self.ws();
                let mut a = Vec::new();
                if self.lit("]") {
                    return Ok(V::Arr(a));
                }
                loop {
                    self.ws();
                    a.push(self.value()?);
                    self.ws();
                    if self.lit("]") {
                        return Ok(V::Arr(a));
                    }
                    if !self.lit(",") {
                        return Err(self.bad());
                    }
                }
            }
            Some('n') if self.lit("null") => Ok(V::Null),
            Some('t') if self.lit("true") => Ok(V::Bool(true)),
            Some('f') if self.lit("false") => Ok(V::Bool(false)),
            // (parse_constant)
            Some('N') if self.lit("NaN") => Err(Why::Refused("NONFINITE_JSON")),
            Some('I') if self.lit("Infinity") => Err(Why::Refused("NONFINITE_JSON")),
            Some('-') if self.lit("-Infinity") => Err(Why::Refused("NONFINITE_JSON")),
            Some('-' | '0'..='9') => self.number(),
            _ => Err(self.bad()),
        }
    }

    /// `(-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?`, as Python's scanner matches it (a part that does not follow the form is left for what comes next).
    fn number(&mut self) -> Res<V> {
        let start = self.at;
        let digit = |p: &Self, i: usize| p.s.get(i).is_some_and(char::is_ascii_digit);
        let mut i = self.at + usize::from(self.s[self.at] == '-');
        if !digit(self, i) {
            return Err(self.bad());
        }
        if self.s[i] == '0' {
            i += 1;
        } else {
            while digit(self, i) {
                i += 1;
            }
        }
        let mut float = false;
        if self.s.get(i) == Some(&'.') && digit(self, i + 1) {
            i += 1;
            while digit(self, i) {
                i += 1;
            }
            float = true;
        }
        if matches!(self.s.get(i), Some('e' | 'E')) {
            let mut j = i + 1;
            if matches!(self.s.get(j), Some('+' | '-')) {
                j += 1;
            }
            if digit(self, j) {
                while digit(self, j) {
                    j += 1;
                }
                i = j;
                float = true;
            }
        }
        self.at = i;
        let text: String = self.s[start..i].iter().collect();
        Ok(if float {
            V::Float(text.parse().map_err(failed)?)
        } else {
            V::Int(text.trim_start_matches('-').trim_start_matches('0').to_string()).negated(text.starts_with('-'))
        })
    }

    fn string(&mut self) -> Res<String> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let c = *self.s.get(self.at).ok_or_else(|| self.bad())?;
            self.at += 1;
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let e = *self.s.get(self.at).ok_or_else(|| self.bad())?;
                    self.at += 1;
                    out.push(match e {
                        '"' | '\\' | '/' => e,
                        'b' => '\u{8}',
                        'f' => '\u{c}',
                        'n' => '\n',
                        'r' => '\r',
                        't' => '\t',
                        'u' => {
                            let hex = |p: &mut Self| -> Res<u32> {
                                let h: String = p.s.get(p.at..p.at + 4).ok_or_else(|| p.bad())?.iter().collect();
                                if !h.chars().all(|c| c.is_ascii_hexdigit()) {
                                    return Err(p.bad());
                                }
                                p.at += 4;
                                u32::from_str_radix(&h, 16).map_err(failed)
                            };
                            let mut u = hex(self)?;
                            if (0xd800..0xdc00).contains(&u) && self.s.get(self.at) == Some(&'\\') && self.s.get(self.at + 1) == Some(&'u') {
                                let back = self.at;
                                self.at += 2;
                                let low = hex(self)?;
                                if (0xdc00..0xe000).contains(&low) {
                                    u = 0x10000 + ((u - 0xd800) << 10) + (low - 0xdc00);
                                } else {
                                    self.at = back;
                                }
                            }
                            // (a lone surrogate, which Python keeps in its text, is no character here: it reads as U+FFFD, equal to no expected text either way)
                            char::from_u32(u).unwrap_or('\u{fffd}')
                        }
                        _ => return Err(self.bad()),
                    });
                }
                c if (c as u32) < 0x20 => return Err(self.bad()),
                c => out.push(c),
            }
        }
    }
}

trait Negate {
    fn negated(self, neg: bool) -> V;
}

impl Negate for V {
    fn negated(self, neg: bool) -> V {
        match self {
            V::Int(d) => {
                let d = if d.is_empty() { "0".to_string() } else { d };
                V::Int(if neg && d != "0" { format!("-{d}") } else { d })
            }
            v => v,
        }
    }
}

/// The text of JSON bytes as json.loads decodes them (its detect_encoding: UTF-32 or UTF-16 by their marks or zero bytes, UTF-8 with or without a mark).
fn decode(b: &[u8]) -> Res<String> {
    let utf16 = |b: &[u8], be: bool| -> Res<String> {
        let units: Vec<u16> =
            b.chunks(2)
                .map(|c| {
                    if c.len() < 2 {
                        Err(failed("odd UTF-16"))
                    } else {
                        Ok(if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) })
                    }
                })
                .collect::<Res<_>>()?;
        String::from_utf16(&units).map_err(failed)
    };
    let utf32 = |b: &[u8], be: bool| -> Res<String> {
        b.chunks(4)
            .map(|c| {
                let c: [u8; 4] = c.try_into().map_err(|_| failed("UTF-32 cut short"))?;
                char::from_u32(if be { u32::from_be_bytes(c) } else { u32::from_le_bytes(c) }).ok_or_else(|| failed("not UTF-32"))
            })
            .collect()
    };
    if b.starts_with(&[0, 0, 0xfe, 0xff]) {
        return utf32(&b[4..], true);
    }
    if b.starts_with(&[0xff, 0xfe, 0, 0]) {
        return utf32(&b[4..], false);
    }
    if b.starts_with(&[0xfe, 0xff]) {
        return utf16(&b[2..], true);
    }
    if b.starts_with(&[0xff, 0xfe]) {
        return utf16(&b[2..], false);
    }
    if let Some(rest) = b.strip_prefix(&[0xef, 0xbb, 0xbf]) {
        return String::from_utf8(rest.to_vec()).map_err(failed);
    }
    if b.len() >= 4 {
        if b[0] == 0 {
            return if b[1] != 0 { utf16(b, true) } else { utf32(b, true) };
        }
        if b[1] == 0 {
            return if b[2] != 0 || b[3] != 0 { utf16(b, false) } else { utf32(b, false) };
        }
    } else if b.len() == 2 {
        if b[0] == 0 {
            return utf16(b, true);
        }
        if b[1] == 0 {
            return utf16(b, false);
        }
    }
    String::from_utf8(b.to_vec()).map_err(failed)
}

fn parse_json(data: &[u8]) -> Res<V> {
    let text: Vec<char> = decode(data)?.chars().collect();
    let mut p = P { s: &text, at: 0, depth: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.at != text.len() {
        return Err(p.bad());
    }
    Ok(v)
}

// ---- tar as Python's tarfile reads it ------------------------------------------------------------------------------------------------------

struct Member {
    name: String,
    kind: u8,
    mode: u64,
    size: u64,
    /// Where its data starts in the archive.
    data: usize,
    sparse: bool,
}

impl Member {
    fn is_file(&self) -> bool {
        matches!(self.kind, b'0' | 0 | b'7' | b'S')
    }

    fn is_dir(&self) -> bool {
        self.kind == b'5'
    }
}

/// A header's number field: octal (spaces and NULs around it) or base-256.
fn nti(f: &[u8]) -> Result<u64, ()> {
    if f[0] == 0o200 || f[0] == 0o377 {
        let mut n: u64 = 0;
        for &b in &f[1..] {
            n = n.checked_mul(256).ok_or(())? + u64::from(b);
        }
        return if f[0] == 0o377 { Err(()) } else { Ok(n) };
    }
    let s = &f[..f.iter().position(|&b| b == 0).unwrap_or(f.len())];
    let s = std::str::from_utf8(s).map_err(|_| ())?;
    let s = s.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\u{b}' || c == '\u{c}');
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|_| ())
}

fn nts(f: &[u8]) -> String {
    String::from_utf8_lossy(&f[..f.iter().position(|&b| b == 0).unwrap_or(f.len())]).into_owned()
}

/// One header block at `at`: Ok(None) where the archive ends there (a block of zeros, or the data's end); Err(()) where it is not a header.
fn header(raw: &[u8], at: usize) -> Result<Option<Member>, &'static str> {
    let Some(b) = raw.get(at..at + 512) else {
        return if raw.len() == at { Err("empty") } else { Err("truncated") };
    };
    if b.iter().all(|&c| c == 0) {
        return Ok(None);
    }
    let chk = nti(&b[148..156]).map_err(|_| "invalid")?;
    let unsigned: u64 = b.iter().enumerate().map(|(i, &c)| if (148..156).contains(&i) { 32 } else { u64::from(c) }).sum();
    let signed: i64 = b.iter().enumerate().map(|(i, &c)| if (148..156).contains(&i) { 32 } else { i64::from(c as i8) }).sum();
    if chk != unsigned && chk as i64 != signed {
        return Err("bad checksum");
    }
    let mode = nti(&b[100..108]).map_err(|_| "invalid")?;
    for f in [&b[108..116], &b[116..124], &b[136..148], &b[329..337], &b[337..345]] {
        nti(f).map_err(|_| "invalid")?;
    }
    let size = nti(&b[124..136]).map_err(|_| "invalid")?;
    let mut kind = b[156];
    let mut name = nts(&b[0..100]);
    if kind == 0 && name.ends_with('/') {
        kind = b'5';
    }
    if kind == b'5' {
        name = name.trim_end_matches('/').to_string();
    }
    let prefix = nts(&b[345..500]);
    if !prefix.is_empty() && !matches!(kind, b'L' | b'K' | b'S') {
        name = format!("{prefix}/{name}");
    }
    Ok(Some(Member { name, kind, mode, size, data: at + 512, sparse: kind == b'S' }))
}

fn blocks(n: u64) -> usize {
    (n as usize).div_ceil(512) * 512
}

/// The archive's members as `for member in tarfile.open(fileobj=..., mode="r:")` gives them: long names and pax headers applied to the member after them.
fn members(raw: &[u8]) -> Res<Vec<Member>> {
    let mut out = Vec::new();
    let mut at = 0usize;
    let mut global: Vec<(String, String)> = Vec::new();
    let first = |at: usize, e: &'static str| -> Res<Option<Member>> {
        if at == 0 {
            Err(Why::Failed(format!("tar: {e}")))
        } else {
            Ok(None)
        }
    };
    loop {
        let m = match header(raw, at) {
            Ok(m) => m,
            Err(e) => first(at, e)?,
        };
        let Some(mut m) = m else { break };
        // the headers that describe the member after them
        let mut pax = global.clone();
        let mut longname = None;
        while matches!(m.kind, b'L' | b'K' | b'x' | b'g' | b'X') {
            let body = raw.get(m.data..m.data + m.size as usize).ok_or_else(|| Why::Failed("tar: unexpected end of data".into()))?;
            match m.kind {
                b'L' => longname = Some(nts(body)),
                b'K' => {}
                kind => {
                    let mut recs = Vec::new();
                    let mut p = 0;
                    while p < body.len() {
                        let sp = body[p..].iter().position(|&c| c == b' ').ok_or_else(|| Why::Failed("tar: invalid header".into()))?;
                        let n: usize = std::str::from_utf8(&body[p..p + sp])
                            .ok()
                            .and_then(|n| n.parse().ok())
                            .filter(|&n| n > 0)
                            .ok_or_else(|| Why::Failed("tar: invalid header".into()))?;
                        let rec = body.get(p + sp + 1..p + n).ok_or_else(|| Why::Failed("tar: invalid header".into()))?;
                        let rec = String::from_utf8_lossy(rec.strip_suffix(b"\n").unwrap_or(rec)).into_owned();
                        if let Some((k, v)) = rec.split_once('=') {
                            recs.push((k.to_string(), v.to_string()));
                        }
                        p += n;
                    }
                    if kind == b'g' {
                        global.extend(recs.iter().cloned());
                    }
                    pax.extend(recs);
                }
            }
            let next = m.data + blocks(m.size);
            m = match header(raw, next) {
                Ok(Some(n)) => n,
                _ => return Err(Why::Failed("tar: missing or bad subsequent header".into())),
            };
        }
        if let Some(n) = longname {
            m.name = if m.is_dir() { n.trim_end_matches('/').to_string() } else { n };
        }
        for (k, v) in &pax {
            match k.as_str() {
                "path" => m.name = v.clone(),
                "size" => m.size = v.parse().map_err(|_| Why::Failed("tar: invalid header".into()))?,
                k if k.starts_with("GNU.sparse.") => m.sparse = true,
                _ => {}
            }
        }
        at = if m.is_file() || !matches!(m.kind, b'1' | b'2' | b'3' | b'4' | b'5' | b'6') { m.data + blocks(m.size) } else { m.data };
        out.push(m);
    }
    Ok(out)
}

// ---- the checks --------------------------------------------------------------------------------------------------------------------------

pub struct Context {
    root: PathBuf,
    version: String,
    revision: String,
    package: String,
    compiler: Vec<u8>,
    target: String,
    lock: Vec<u8>,
    executable: PathBuf,
}

fn manifest(c: &Context) -> V {
    let s = |t: &str| V::Str(t.to_string());
    V::Obj(vec![
        ("version".into(), s(&c.version)),
        ("target".into(), s(&c.target)),
        ("source_revision".into(), s(&c.revision)),
        ("toolchain".into(), s("1.97.1")),
        ("features".into(), V::Arr(vec![])),
        ("rustflags".into(), V::Arr(vec![s("-Dwarnings")])),
        ("fixture".into(), V::Bool(false)),
        ("qualification".into(), s("not_assessed")),
        ("license".into(), s("undecided")),
    ])
}

fn command(root: &Path, args: &[&str]) -> Res<Vec<u8>> {
    let mut child = Command::new(args[0])
        .args(&args[1..])
        .current_dir(root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(failed)?;
    // (a bound of 15 seconds, as the script's)
    let t = std::time::Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().map_err(failed)? {
            break s;
        }
        if t.elapsed() > std::time::Duration::from_secs(15) {
            let _ = child.kill();
            return Err(failed(format!("{} timed out", args.join(" "))));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    let mut out = Vec::new();
    use std::io::Read;
    child.stdout.take().map(|mut o| o.read_to_end(&mut out));
    if !status.success() {
        return Err(failed(format!("{}: {status}", args.join(" "))));
    }
    Ok(out)
}

fn context_for(root: &Path) -> Res<Context> {
    require(command(root, &["git", "status", "--porcelain"])?.is_empty(), "CLEAN_SOURCE_REQUIRED")?;
    let revision = String::from_utf8(command(root, &["git", "rev-parse", "--verify", "HEAD"])?).map_err(failed)?;
    let revision = crate::py::strip(&revision).to_string();
    require(revision.len() == 40 && revision.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)), "SOURCE_REVISION_REQUIRED")?;
    let package =
        String::from_utf8(command(root, &["rustup", "run", "1.97.1", "cargo", "pkgid", "-p", "starlings-cli", "--locked", "--offline"])?).map_err(failed)?;
    let package = crate::py::strip(&package).to_string();
    let version = package.rsplit('#').next().unwrap_or("").rsplit('@').next().unwrap_or("").to_string();
    // `[0-9]+\.[0-9]+\.[0-9]+[-A-Za-z0-9.+]*`
    let parts: Vec<&str> = version.splitn(3, '.').collect();
    let third_digits = parts.get(2).map_or(0, |p| p.bytes().take_while(u8::is_ascii_digit).count());
    let ok = parts.len() == 3
        && [parts[0], parts[1]].iter().all(|p| !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit()))
        && third_digits > 0
        && parts[2][third_digits..].bytes().all(|c| c.is_ascii_alphanumeric() || b"-.+".contains(&c));
    require(ok, "VERSION_REQUIRED")?;
    let compiler = command(root, &["rustup", "run", "1.97.1", "rustc", "-vV"])?;
    require(compiler.starts_with(b"rustc 1.97.1 "), "PINNED_COMPILER_REQUIRED")?;
    let text = String::from_utf8(compiler.clone()).map_err(failed)?;
    let hosts: Vec<&str> = crate::py::lines(&text).into_iter().filter_map(|l| l.strip_prefix("host: ")).collect();
    require(hosts.len() == 1 && TARGETS.contains(&hosts[0]), "NATIVE_TARGET_REQUIRED")?;
    let target = hosts[0].to_string();
    Ok(Context {
        lock: bounded_file(&root.join("Cargo.lock"), FILES[2].2)?,
        executable: root.join("target").join(&target).join("release/starlings"),
        root: root.to_path_buf(),
        version,
        revision,
        package,
        compiler,
        target,
    })
}

/// bytes.splitlines(): lines without their ends (\n, \r\n or \r).
fn byte_lines(b: &[u8]) -> Vec<&[u8]> {
    let (mut out, mut at, mut i) = (Vec::new(), 0, 0);
    while i < b.len() {
        if b[i] == b'\n' || b[i] == b'\r' {
            out.push(&b[at..i]);
            i += if b[i] == b'\r' && b.get(i + 1) == Some(&b'\n') { 2 } else { 1 };
            at = i;
        } else {
            i += 1;
        }
    }
    if at < b.len() {
        out.push(&b[at..]);
    }
    out
}

pub fn verify(output: &Path, c: &Context) -> Res<()> {
    let info = std::fs::symlink_metadata(output).map_err(failed)?;
    #[cfg(unix)]
    let private = {
        use std::os::unix::fs::MetadataExt;
        extern "C" {
            fn getuid() -> u32;
        }
        // SAFETY: getuid(2) cannot fail and reads nothing of this process's memory.
        info.is_dir() && info.mode() & 0o7777 == 0o700 && info.uid() == unsafe { getuid() }
    };
    #[cfg(not(unix))]
    let private = info.is_dir();
    require(private, "PRIVATE_DIRECTORY_REQUIRED")?;
    let base = format!("starlings-{}-{}", c.version, c.target);
    let archive_name = format!("{base}.tar.gz");
    let names: BTreeSet<String> = std::fs::read_dir(output)
        .map_err(failed)?
        .map(|e| e.map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_, _>>()
        .map_err(failed)?;
    require(names == BTreeSet::from([archive_name.clone(), "SHA256SUMS".to_string()]), "OUTPUT_MEMBERS")?;
    let compressed = bounded_file(&output.join(&archive_name), LIMIT)?;
    require(bounded_file(&output.join("SHA256SUMS"), 4096)? == format!("{}  {archive_name}\n", sha(&compressed)).into_bytes(), "OUTER_CHECKSUM")?;
    let raw = match gzip::read(&compressed, LIMIT) {
        Ok(r) => r,
        Err(gzip::Bad::Deflate(_)) => return Err(Why::Refused("ARCHIVE_COMPRESSION")),
        Err(gzip::Bad::Gzip(e)) => return Err(failed(e)),
    };
    require(raw.len() <= LIMIT, "ARCHIVE_SIZE_LIMIT")?;
    let mut payload: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let prefix = format!("{base}/");
    for m in members(&raw)? {
        require(seen.len() < 7 && !seen.contains(&m.name), "ARCHIVE_MEMBERS")?;
        seen.insert(m.name.clone());
        if m.name == base {
            require(m.is_dir() && m.mode == 0o700 && m.size == 0, "ARCHIVE_DIRECTORY")?;
            continue;
        }
        let name = m.name.strip_prefix(&prefix).unwrap_or(&m.name);
        let file = FILES.iter().find(|f| f.0 == name);
        require(m.name == format!("{prefix}{name}") && file.is_some(), "ARCHIVE_MEMBERS")?;
        let &(name, mode, limit) = file.expect("checked");
        require(m.is_file() && !m.sparse && m.mode == u64::from(mode) && 0 < m.size && m.size as usize <= limit, "ARCHIVE_FILE")?;
        let data = raw.get(m.data..m.data + m.size as usize).ok_or_else(|| failed("tar: unexpected end of data"))?;
        require(data.len() as u64 == m.size, "ARCHIVE_FILE_SIZE")?;
        payload.push((name, data.to_vec()));
    }
    let want: BTreeSet<String> = std::iter::once(base.clone()).chain(FILES.iter().map(|f| format!("{prefix}{}", f.0))).collect();
    require(seen == want, "ARCHIVE_MEMBERS")?;
    let file = |n: &str| payload.iter().find(|p| p.0 == n).map(|p| p.1.as_slice()).unwrap_or_default();
    let sums: String = FILES.iter().filter(|f| f.0 != "SHA256SUMS").map(|f| format!("{}  {}\n", sha(file(f.0)), f.0)).collect();
    require(file("SHA256SUMS") == sums.as_bytes(), "INNER_CHECKSUM")?;
    // (the serialized comparison tells false from 0 and [] from other JSON types)
    require(parse_json(file("BUILD.json"))?.canon() == manifest(c).canon(), "BUILD_IDENTITY")?;
    require(file("Cargo.lock") == c.lock.as_slice(), "LOCK_IDENTITY")?;
    require(file("RUSTC.txt") == c.compiler.as_slice(), "COMPILER_IDENTITY")?;
    let lines = byte_lines(file("CARGO-BUILD.jsonl"));
    require(!lines.is_empty() && lines.len() <= 8192 && lines.iter().all(|l| !l.is_empty() && l.len() <= 1024 * 1024), "RECEIPT_LIMIT")?;
    let records: Vec<V> = lines.iter().map(|l| parse_json(l)).collect::<Res<_>>()?;
    require(records.iter().all(V::is_obj), "RECEIPT_RECORD")?;
    let last = records.last().expect("one at least");
    let reason = |r: &V, w: &str| r.get("reason").is_some_and(|x| x.same(&V::Str(w.into())));
    let finished: Vec<&V> = records.iter().filter(|r| reason(r, "build-finished")).collect();
    require(finished.len() == 1 && finished[0].same(last) && last.get("success") == Some(&V::Bool(true)), "BUILD_NOT_FINISHED")?;
    // (`r.get("target", {}).get("name")`: a target that is not an object is the script's AttributeError)
    let mut artifacts = Vec::new();
    for r in &records {
        if reason(r, "compiler-artifact") {
            let name = match r.get("target") {
                None => None,
                Some(t @ V::Obj(_)) => t.get("name"),
                Some(_) => return Err(failed("a receipt's target is not an object")),
            };
            if name.is_some_and(|n| n.same(&V::Str("starlings".into()))) {
                artifacts.push(r);
            }
        }
    }
    require(artifacts.len() == 1, "CLI_ARTIFACT_REQUIRED")?;
    let a = artifacts[0];
    let s = |t: String| V::Str(t);
    let path = |p: PathBuf| s(p.to_string_lossy().into_owned());
    let is = |v: Option<&V>, w: &V| v.is_some_and(|x| x.same(w));
    let target = a.get("target").expect("an artifact has its target");
    let identity = is(a.get("package_id"), &s(c.package.clone()))
        && is(a.get("manifest_path"), &path(c.root.join("starlings/crates/starlings-cli/Cargo.toml")))
        && is(target.get("kind"), &V::Arr(vec![s("bin".into())]))
        && is(target.get("src_path"), &path(c.root.join("starlings/crates/starlings-cli/src/main.rs")))
        && is(a.get("executable"), &path(c.executable.clone()))
        && is(a.get("features"), &V::Arr(vec![]))
        && match a.get("profile") {
            None => false,
            Some(p @ V::Obj(_)) => is(p.get("opt_level"), &s("3".into())) && p.get("test") == Some(&V::Bool(false)),
            Some(_) => return Err(failed("a receipt's profile is not an object")),
        };
    require(identity, "CLI_BUILD_IDENTITY")?;
    // Never follow a path supplied by a receipt. This path comes from the checkout.
    require(file("starlings") == bounded_file(&c.executable, FILES[0].2)?.as_slice(), "EXECUTABLE_IDENTITY")?;
    let magic: &[u8] = if c.target.ends_with("linux-gnu") { b"\x7fELF" } else { b"\xcf\xfa\xed\xfe" };
    require(file("starlings").starts_with(magic), "NATIVE_FILE_REQUIRED")
}

fn run(args: &[String]) -> Res<String> {
    require(args.len() == 1 && !args[0].starts_with('-'), "CANDIDATE_DIRECTORY_REQUIRED")?;
    // (the repository root: the workspace, its Cargo.lock and target directory)
    let root = crate::repo();
    let c = context_for(&root)?;
    verify(Path::new(&args[0]), &c)?;
    let head = String::from_utf8(command(&root, &["git", "rev-parse", "HEAD"])?).map_err(failed)?;
    require(command(&root, &["git", "status", "--porcelain"])?.is_empty() && crate::py::strip(&head) == c.revision, "SOURCE_CHANGED_DURING_VERIFICATION")?;
    Ok("Candidate archive and native build receipt verified; qualification remains not_assessed.\n".into())
}

pub fn main(args: &[String], out: &mut String) -> crate::Res<()> {
    match run(args) {
        Ok(said) => {
            *out += &said;
            Ok(())
        }
        Err(Why::Refused(code)) => Err(crate::Exit { code: 2, msg: code.into() }),
        Err(Why::Failed(_)) => Err(crate::Exit { code: 2, msg: "CANDIDATE_VERIFICATION_FAILED".into() }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tar member to write: its name, mode, type and data (written for a regular file alone, as tarfile.addfile does with no file for the rest).
    struct Entry {
        name: String,
        mode: u32,
        kind: u8,
        data: Vec<u8>,
    }

    /// A ustar archive of the entries (tarfile's default format, every name short).
    fn tar(entries: &[Entry]) -> Vec<u8> {
        let mut out = Vec::new();
        for e in entries {
            let mut h = [0u8; 512];
            let name = if e.kind == b'5' { format!("{}/", e.name) } else { e.name.clone() };
            h[..name.len()].copy_from_slice(name.as_bytes());
            let oct = |h: &mut [u8; 512], at: usize, len: usize, v: u64| {
                let s = format!("{v:0w$o}\0", w = len - 1);
                h[at..at + len].copy_from_slice(s.as_bytes());
            };
            oct(&mut h, 100, 8, u64::from(e.mode));
            oct(&mut h, 108, 8, 0);
            oct(&mut h, 116, 8, 0);
            oct(&mut h, 124, 12, e.data.len() as u64);
            oct(&mut h, 136, 12, 0);
            h[156] = e.kind;
            h[257..265].copy_from_slice(b"ustar\x0000");
            h[148..156].fill(b' ');
            let sum: u64 = h.iter().map(|&b| u64::from(b)).sum();
            h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
            out.extend(h);
            if matches!(e.kind, b'0' | b'7') {
                out.extend(&e.data);
                out.resize(out.len().div_ceil(512) * 512, 0);
            }
        }
        out.extend([0u8; 1024]);
        out.resize(out.len().div_ceil(10240) * 10240, 0);
        out
    }

    struct Fixture {
        root: PathBuf,
        output: PathBuf,
        base: String,
        c: Context,
        original: Vec<(&'static str, Vec<u8>)>,
    }

    impl Fixture {
        fn new(tag: &str) -> Fixture {
            let root = std::env::temp_dir().join(format!("glyd candidate verifier {}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let executable = root.join("target/x86_64-unknown-linux-gnu/release/starlings");
            std::fs::create_dir_all(executable.parent().unwrap()).unwrap();
            std::fs::write(&executable, b"\x7fELFsynthetic bytes; never executed\n").unwrap();
            let c = Context {
                root: root.clone(),
                version: "0.1.0".into(),
                target: "x86_64-unknown-linux-gnu".into(),
                revision: "a".repeat(40),
                package: "synthetic-package".into(),
                compiler: b"synthetic compiler\n".to_vec(),
                lock: b"synthetic lock\n".to_vec(),
                executable: executable.clone(),
            };
            let p = |p: PathBuf| crate::json::Json::Str(p.to_string_lossy().into_owned()).dump(None, true);
            // (json.dumps of the script's artifact: ", " and ": " between)
            let artifact = format!(
                r#"{{"reason": "compiler-artifact", "package_id": "synthetic-package", "manifest_path": {}, "target": {{"name": "starlings", "kind": ["bin"], "src_path": {}}}, "executable": {}, "features": [], "profile": {{"opt_level": "3", "test": false}}}}"#,
                p(root.join("starlings/crates/starlings-cli/Cargo.toml")),
                p(root.join("starlings/crates/starlings-cli/src/main.rs")),
                p(executable.clone())
            );
            let build = r#"{"version": "0.1.0", "target": "x86_64-unknown-linux-gnu", "source_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "toolchain": "1.97.1", "features": [], "rustflags": ["-Dwarnings"], "fixture": false, "qualification": "not_assessed", "license": "undecided"}"#;
            let original = vec![
                ("starlings", std::fs::read(&executable).unwrap()),
                ("BUILD.json", build.as_bytes().to_vec()),
                ("Cargo.lock", c.lock.clone()),
                ("RUSTC.txt", c.compiler.clone()),
                ("CARGO-BUILD.jsonl", format!("{artifact}\n{{\"reason\":\"build-finished\",\"success\":true}}\n").into_bytes()),
            ];
            let output = root.join("output");
            std::fs::create_dir(&output).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&output, std::fs::Permissions::from_mode(0o700)).unwrap();
            }
            Fixture { root, output, base: "starlings-0.1.0-x86_64-unknown-linux-gnu".into(), c, original }
        }

        /// The archive of `payload` (its SHA256SUMS added, or a wrong one) and the outer SHA256SUMS; `change` alters the starlings program's member.
        fn write(&self, payload: &[(&'static str, Vec<u8>)], change: Option<&dyn Fn(&mut Entry)>, corrupt_sums: bool) {
            let mut payload = payload.to_vec();
            let sums: String =
                FILES.iter().filter(|f| f.0 != "SHA256SUMS").map(|f| format!("{}  {}\n", sha(&payload.iter().find(|p| p.0 == f.0).unwrap().1), f.0)).collect();
            payload.push(("SHA256SUMS", if corrupt_sums { b"wrong inner checksum\n".to_vec() } else { sums.into_bytes() }));
            let mut entries = vec![Entry { name: self.base.clone(), mode: 0o700, kind: b'5', data: vec![] }];
            for (name, data) in payload {
                let mut e = Entry { name: format!("{}/{name}", self.base), mode: FILES.iter().find(|f| f.0 == name).unwrap().1, kind: b'0', data };
                if name == "starlings" {
                    if let Some(f) = change {
                        f(&mut e);
                    }
                }
                entries.push(e);
            }
            let archive = gzip::write(&tar(&entries));
            self.put(&archive);
        }

        fn put(&self, archive: &[u8]) {
            let name = format!("{}.tar.gz", self.base);
            std::fs::write(self.output.join(&name), archive).unwrap();
            std::fs::write(self.output.join("SHA256SUMS"), format!("{}  {name}\n", sha(archive))).unwrap();
        }

        fn refused(&self, what: &str) {
            match verify(&self.output, &self.c) {
                Err(Why::Refused(_)) => {}
                other => panic!("{what}: a corrupt candidate was not refused: {other:?}"),
            }
        }
    }

    /// The script's self-test: a synthetic candidate verifies, and each corruption of it is refused (a refusal's code, not a failure of another kind).
    #[test]
    fn the_scripts_self_test() {
        let f = Fixture::new("self-test");
        f.write(&f.original, None, false);
        verify(&f.output, &f.c).unwrap();
        let build = String::from_utf8(f.original[1].1.clone()).unwrap();
        let receipt = String::from_utf8(f.original[4].1.clone()).unwrap();
        let exe = f.c.executable.to_string_lossy().into_owned();
        let changes: Vec<(&'static str, Vec<u8>)> = vec![
            ("BUILD.json", build.replace("\"fixture\": false", "\"fixture\": true").into_bytes()),
            ("BUILD.json", build.replace("\"fixture\": false", "\"fixture\": 0").into_bytes()),
            ("BUILD.json", build.replace(&"a".repeat(40), &"b".repeat(40)).into_bytes()),
            ("BUILD.json", (build[..build.len() - 1].to_string() + ",\"fixture\":false}").into_bytes()),
            ("Cargo.lock", b"wrong lock".to_vec()),
            ("RUSTC.txt", b"wrong compiler".to_vec()),
            ("starlings", b"\x7fELFchanged executable".to_vec()),
            ("CARGO-BUILD.jsonl", receipt.replace("\"success\":true", "\"success\":false").into_bytes()),
            ("CARGO-BUILD.jsonl", receipt.replace("\"features\": []", "\"features\": [\"test-backend\"]").into_bytes()),
            ("CARGO-BUILD.jsonl", receipt.replace("\"test\": false", "\"test\": true").into_bytes()),
            ("CARGO-BUILD.jsonl", receipt.replace(&exe, "/never/read/receipt/path").into_bytes()),
            ("CARGO-BUILD.jsonl", (receipt.clone() + "NaN\n").into_bytes()),
        ];
        for (name, data) in changes {
            let mut p = f.original.clone();
            p.iter_mut().find(|x| x.0 == name).unwrap().1 = data;
            f.write(&p, None, false);
            f.refused(name);
        }
        let base = f.base.clone();
        type Change = Box<dyn Fn(&mut Entry)>;
        let members: [(&str, Change); 6] = [
            ("a name not in the list", Box::new(move |e: &mut Entry| e.name = format!("{base}/identity.json"))),
            ("a name outside", Box::new(|e: &mut Entry| e.name = "../outside".into())),
            (
                "a name twice",
                Box::new({
                    let base = f.base.clone();
                    move |e: &mut Entry| e.name = format!("{base}/Cargo.lock")
                }),
            ),
            ("a mode", Box::new(|e: &mut Entry| e.mode = 0o777)),
            ("a symbolic link", Box::new(|e: &mut Entry| e.kind = b'2')),
            ("a hard link", Box::new(|e: &mut Entry| e.kind = b'1')),
        ];
        for (what, change) in &members {
            f.write(&f.original, Some(change.as_ref()), false);
            f.refused(what);
        }
        f.write(&f.original, None, false);
        verify(&f.output, &f.c).unwrap();
        f.write(&f.original, None, true);
        f.refused("the inner sums");
        f.write(&f.original, None, false);
        // Valid gzip header, reserved deflate block type; outer integrity still matches.
        f.put(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x07");
        assert_eq!(verify(&f.output, &f.c), Err(Why::Refused("ARCHIVE_COMPRESSION")));
        f.write(&f.original, None, false);
        std::fs::write(f.output.join("SHA256SUMS"), "wrong checksum\n").unwrap();
        f.refused("the outer sums");
        f.write(&f.original, None, false);
        std::fs::write(f.output.join("identity.json"), "must be refused").unwrap();
        f.refused("a file beside the archive");
        std::fs::remove_dir_all(&f.root).unwrap();
    }

    /// The codes the script gave for these corruptions (recorded from it once: each case's change and its stderr).
    #[test]
    fn the_scripts_codes() {
        let f = Fixture::new("codes");
        let build = String::from_utf8(f.original[1].1.clone()).unwrap();
        let receipt = String::from_utf8(f.original[4].1.clone()).unwrap();
        let exe = f.c.executable.to_string_lossy().into_owned();
        let cases: Vec<(&'static str, Vec<u8>, &str)> = vec![
            ("BUILD.json", build.replace("\"fixture\": false", "\"fixture\": true").into_bytes(), "BUILD_IDENTITY"),
            ("BUILD.json", build.replace("\"fixture\": false", "\"fixture\": 0").into_bytes(), "BUILD_IDENTITY"),
            ("BUILD.json", (build[..build.len() - 1].to_string() + ",\"fixture\":false}").into_bytes(), "DUPLICATE_JSON_KEY"),
            ("BUILD.json", b"{\"a\": NaN}".to_vec(), "NONFINITE_JSON"),
            ("BUILD.json", b"{\"a\": -Infinity, \"a\": 1}".to_vec(), "NONFINITE_JSON"),
            ("BUILD.json", b"{\"a\": 1, \"a\": 2".to_vec(), "CANDIDATE_VERIFICATION_FAILED"),
            ("Cargo.lock", b"wrong lock".to_vec(), "LOCK_IDENTITY"),
            ("RUSTC.txt", b"wrong compiler".to_vec(), "COMPILER_IDENTITY"),
            ("starlings", b"\x7fELFchanged executable".to_vec(), "EXECUTABLE_IDENTITY"),
            ("CARGO-BUILD.jsonl", receipt.replace("\"success\":true", "\"success\":false").into_bytes(), "BUILD_NOT_FINISHED"),
            ("CARGO-BUILD.jsonl", receipt.replace("\"features\": []", "\"features\": [\"test-backend\"]").into_bytes(), "CLI_BUILD_IDENTITY"),
            ("CARGO-BUILD.jsonl", receipt.replace("\"test\": false", "\"test\": true").into_bytes(), "CLI_BUILD_IDENTITY"),
            ("CARGO-BUILD.jsonl", receipt.replace(&exe, "/never/read/receipt/path").into_bytes(), "CLI_BUILD_IDENTITY"),
            ("CARGO-BUILD.jsonl", (receipt.clone() + "NaN\n").into_bytes(), "NONFINITE_JSON"),
            ("CARGO-BUILD.jsonl", (receipt.clone() + "\n{}\n").into_bytes(), "RECEIPT_LIMIT"),
            ("CARGO-BUILD.jsonl", (receipt.clone() + "[1]\n").into_bytes(), "RECEIPT_RECORD"),
            (
                "CARGO-BUILD.jsonl",
                ("{\"reason\": \"compiler-artifact\", \"target\": \"x\"}\n".to_string() + &receipt).into_bytes(),
                "CANDIDATE_VERIFICATION_FAILED",
            ),
            (
                "CARGO-BUILD.jsonl",
                receipt.replace("\"reason\": \"compiler-artifact\"", "\"reason\": \"compiler-artifact!\"").into_bytes(),
                "CLI_ARTIFACT_REQUIRED",
            ),
        ];
        for (name, data, want) in cases {
            let mut p = f.original.clone();
            p.iter_mut().find(|x| x.0 == name).unwrap().1 = data.clone();
            f.write(&p, None, false);
            let got = match verify(&f.output, &f.c) {
                Ok(()) => "verified".to_string(),
                Err(Why::Refused(c)) => c.to_string(),
                Err(Why::Failed(_)) => "CANDIDATE_VERIFICATION_FAILED".to_string(),
            };
            assert_eq!(got, want, "{name}: {}", String::from_utf8_lossy(&data));
        }
        std::fs::remove_dir_all(&f.root).unwrap();
    }

    #[test]
    fn json_as_python_reads_it() {
        let ok = |t: &str| parse_json(t.as_bytes()).unwrap().canon();
        assert_eq!(
            ok(" {\"b\": [1, 2.50, -0, 1e2, 1E-7], \"a\": \"\\u00e9\\ud83d\\ude00\"} "),
            concat!(r#"{"a": ""#, "\\u00e9\\ud83d\\ude00", r#"", "b": [1, 2.5, 0, 100.0, 1e-07]}"#)
        );
        assert_eq!(ok("false"), "false");
        assert_ne!(ok("false"), ok("0"));
        assert_eq!(parse_json(b"[1, 2]x"), Err(Why::Failed("not JSON at character 6".into())));
        assert_eq!(parse_json(b"{\"a\": 1, \"a\": 1}"), Err(Why::Refused("DUPLICATE_JSON_KEY")));
        assert!(matches!(parse_json(b"\"\x01\""), Err(Why::Failed(_))));
        assert_eq!(ok("\u{feff}{}"), "{}");
        assert_eq!(parse_json(&[b'{', 0, b'}', 0]).map(|v| v.canon()), Ok("{}".into()));
    }
}
