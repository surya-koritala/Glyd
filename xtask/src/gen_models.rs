//! Write the site's models page from the engine's capability table.
//!
//!     cargo xtask gen-models [OUT.md]        (default: docs/guide/src/models.md)
//!
//! Reads glyd-engine/src/support.rs (the table of families), levels.rs (the levels), machine.rs (the machine side), kvcal.rs and plan.rs
//! (two constants), runtime/config.rs (`family_by`: which config.json is which family) and runtime/describe.rs (`LLAMA`). No figure on the page is
//! typed by hand: the words are the columns', the notes' and the section on licenses (`LICENSES`). The Rust is read as a literal: comments are
//! dropped, a struct's fields are read by name (so any
//! order, any extra field, any line breaks), and the task stops with an error where a source no longer has the shape it reads, so a refactor
//! cannot leave a page that is quietly wrong: fix this task in the same change (scripts/check_tree.sh runs it on every pull request).
//!
//! This is scripts/gen_models.py in Rust (the script through v0.35.1): it reads the sources as the script did, text by character, and writes the
//! same page but for the sentence that names this task.

use crate::{fail, py, usage, Exit, Res};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn die(msg: impl std::fmt::Display) -> Exit {
    fail(format!("gen-models: {msg}"))
}

const OPEN: [char; 3] = ['(', '[', '{'];
const CLOSE: [char; 3] = [')', ']', '}'];

fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// One source file from a point on, as characters with its comments blanked (`text`) and, of that, a copy with the inside of every string blanked
/// too (`mask`): a span found by brackets and commas in `mask` is the span in `text`. (As the script lexed it: a character literal is `'_'` in the mask
/// whatever its length, so an escaped one shifts what follows it by one.)
struct Rust {
    text: Vec<char>,
    mask: Vec<char>,
}

impl Rust {
    fn new(source: &str) -> Rust {
        let src: Vec<char> = source.chars().collect();
        let n = src.len();
        let (mut text, mut mask, mut i) = (Vec::with_capacity(n), Vec::with_capacity(n), 0);
        let at = |i: usize, s: &str| s.chars().enumerate().all(|(k, c)| src.get(i + k) == Some(&c));
        while i < n {
            if at(i, "//") {
                let j = (i..n).find(|&j| src[j] == '\n').unwrap_or(n);
                text.extend(std::iter::repeat_n(' ', j - i));
                mask.extend(std::iter::repeat_n(' ', j - i));
                i = j;
            } else if at(i, "/*") {
                let j = (i + 2..n.saturating_sub(1)).find(|&j| at(j, "*/")).map_or(n, |j| j + 2);
                for &c in &src[i..j] {
                    let b = if c == '\n' { '\n' } else { ' ' };
                    text.push(b);
                    mask.push(b);
                }
                i = j;
            } else if src[i] == '"' {
                let mut j = i + 1;
                while j < n && src[j] != '"' {
                    j += if src[j] == '\\' { 2 } else { 1 };
                }
                let j = (j + 1).min(n);
                text.extend_from_slice(&src[i..j]);
                mask.push('"');
                mask.extend(std::iter::repeat_n('_', (j - i).saturating_sub(2)));
                mask.push('"');
                i = j;
            } else if let Some(len) = Self::char_literal(&src[i..(i + 4).min(n)]) {
                text.extend_from_slice(&src[i..i + len]);
                mask.extend(['\'', '_', '\'']);
                i += len;
            } else {
                text.push(src[i]);
                mask.push(src[i]);
                i += 1;
            }
        }
        Rust { text, mask }
    }

    /// `'(?:\\.|[^\\'])'` at the start of `s`: its length.
    fn char_literal(s: &[char]) -> Option<usize> {
        if s.first() != Some(&'\'') {
            return None;
        }
        match s.get(1)? {
            '\\' if s.get(2).is_some_and(|&c| c != '\n') && s.get(3) == Some(&'\'') => Some(4),
            '\\' | '\'' => None,
            _ => (s.get(2) == Some(&'\'')).then_some(3),
        }
    }

    /// The source from the first match of a header on (found by `find`: its start and end), lexed; and the end of the match in it.
    fn after(source: &str, found: Option<(usize, usize)>, what: &str) -> Res<(Rust, usize)> {
        let (start, end) = found.ok_or_else(|| die(format!("no {what} in the source")))?;
        Ok((Rust::new(&source[start..]), source[start..end].chars().count()))
    }

    fn str(&self, a: usize, b: usize) -> String {
        self.text[a.min(self.text.len())..b.min(self.text.len())].iter().collect()
    }

    fn mask_find(&self, pat: &str, lo: usize, hi: usize) -> Option<usize> {
        let p: Vec<char> = pat.chars().collect();
        (lo..hi.min(self.mask.len()).saturating_sub(p.len() - 1)).find(|&j| self.mask[j..j + p.len()] == p[..])
    }

    /// The index of the bracket that closes the one at `i`.
    fn close(&self, i: usize) -> Res<usize> {
        let mut depth = 0i64;
        for j in i..self.mask.len() {
            let c = self.mask[j];
            depth += i64::from(OPEN.contains(&c)) - i64::from(CLOSE.contains(&c));
            if depth == 0 {
                return Ok(j);
            }
        }
        Err(die("a bracket is never closed"))
    }

    /// The comma-separated items between `lo` and `hi`, as (start, end) spans at bracket depth 0, none empty.
    fn items(&self, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let (mut spans, mut depth, mut a) = (Vec::new(), 0i64, lo);
        for j in lo..=hi {
            let c = if j < hi { self.mask.get(j).copied().unwrap_or(',') } else { ',' };
            depth += i64::from(OPEN.contains(&c)) - i64::from(CLOSE.contains(&c));
            if c == ',' && depth == 0 {
                if !py::strip(&self.str(a, j)).is_empty() {
                    spans.push((a, j));
                }
                a = j + 1;
            }
        }
        spans
    }

    /// `name: value` items of a struct literal's body: {name: value text}; a `..base` item is left out.
    fn fields(&self, lo: usize, hi: usize) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for (a, b) in self.items(lo, hi) {
            let item = self.str(a, b);
            let item = py::strip(&item);
            if let Some((k, v)) = item.split_once(':').filter(|(k, _)| !k.starts_with("..")) {
                let (k, v) = (py::strip(k).to_string(), py::strip(v).to_string());
                match out.iter_mut().find(|(n, _)| *n == k) {
                    Some(f) => f.1 = v,
                    None => out.push((k, v)),
                }
            }
        }
        out
    }

    /// The fields of the struct literal `Name { ... }` in the span (a, b).
    fn r#struct(&self, a: usize, b: usize) -> Res<Vec<(String, String)>> {
        let Some(i) = self.mask_find("{", a, b) else {
            let t = self.str(a, b);
            return Err(die(format!("no struct literal in `{}`", py::strip(&t).chars().take(60).collect::<String>())));
        };
        Ok(self.fields(i + 1, self.close(i)?))
    }
}

fn get<'a>(f: &'a [(String, String)], key: &str) -> Option<&'a str> {
    f.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

/// `(?:pub )?(?:static|const) NAME: ([^=]+?) = ` at `i` of `s` (NAME: `name`, or `\w+` where None), then `&?\[` where `bracket`: (the type's span, the match's end).
fn header_at(s: &[char], i: usize, name: Option<&str>, bracket: bool) -> Option<((usize, usize), usize)> {
    let lit = |at: usize, w: &str| -> Option<usize> { w.chars().enumerate().all(|(k, c)| s.get(at + k) == Some(&c)).then(|| at + w.chars().count()) };
    let at = lit(i, "pub ").unwrap_or(i);
    let at = lit(at, "static ").or_else(|| lit(at, "const "))?;
    let at = match name {
        Some(n) => lit(at, n)?,
        None => {
            let n = s[at..].iter().take_while(|&&c| word(c)).count();
            (n > 0).then_some(at + n)?
        }
    };
    let ty = lit(at, ": ")?;
    let eq = (ty..s.len()).find(|&j| s[j] == '=')?;
    if eq < ty + 2 || s[eq - 1] != ' ' || s.get(eq + 1) != Some(&' ') {
        return None;
    }
    let end = eq + 2;
    if !bracket {
        return Some(((ty, eq - 1), end));
    }
    let end = lit(end, "&").unwrap_or(end);
    Some(((ty, eq - 1), lit(end, "[")?))
}

/// re.search of `(?:pub )?(?:static|const) NAME: ([^=]+?) = &?\[` in the source: (start, end) in bytes.
fn find_array(source: &str, name: &str) -> Option<(usize, usize)> {
    let chars: Vec<(usize, char)> = source.char_indices().collect();
    let s: Vec<char> = chars.iter().map(|c| c.1).collect();
    let byte = |i: usize| chars.get(i).map_or(source.len(), |c| c.0);
    (0..s.len()).find_map(|i| header_at(&s, i, Some(name), true).map(|(_, end)| (byte(i), byte(end))))
}

/// The type text of an array, the lexed source, and the spans of its items.
type Array = (String, Rust, Vec<(usize, usize)>);

/// (type text, the lexed source, spans of the items) of `static|const NAME: TYPE = [&][ ITEMS ];`.
fn array(source: &str, name: &str) -> Res<Array> {
    let (r, k) = Rust::after(source, find_array(source, name), &format!("`static|const {name}: [...] = [...]`"))?;
    let ((a, b), _) = header_at(&r.text, 0, None, false).ok_or_else(|| die(format!("the header of {name} is not read again")))?;
    let typ = r.str(a, b);
    let spans = r.items(k, r.close(k - 1)?);
    Ok((typ, r, spans))
}

fn int_of(text: &str, what: &str) -> Res<i128> {
    let t = py::strip(text).replace('_', "");
    if t.is_empty() || !t.bytes().all(|c| c.is_ascii_digit()) {
        return Err(die(format!("cannot read {what}: `{}`", py::strip(text))));
    }
    t.parse().map_err(|_| die(format!("cannot read {what}: `{}`", py::strip(text))))
}

/// `pub const NAME: \w+ = ([0-9_]+);`
fn const_int(source: &str, name: &str) -> Res<i128> {
    let head = format!("pub const {name}: ");
    let found = source.match_indices(&head).find_map(|(i, _)| {
        let rest = &source[i + head.len()..];
        let n = rest.chars().take_while(|&c| word(c)).map(char::len_utf8).sum::<usize>();
        let v = rest[n..].strip_prefix(" = ").filter(|_| n > 0)?;
        let d = v.bytes().take_while(|c| c.is_ascii_digit() || *c == b'_').count();
        (d > 0 && v[d..].starts_with(';')).then(|| &v[..d])
    });
    int_of(found.ok_or_else(|| die(format!("no `pub const {name}` of a number in the source")))?, name)
}

/// re.findall(r'"([^"]*)"', text)
fn strings(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut parts = text.split('"');
    parts.next();
    while let (Some(s), Some(_)) = (parts.next(), parts.clone().next()) {
        out.push(s.to_string());
        parts.next();
    }
    out
}

/// The `const NAME: &[&str] = &[...]` lists of a file: {name: [strings]}.
fn str_consts(source: &str) -> Res<BTreeMap<String, Vec<String>>> {
    let mut out = BTreeMap::new();
    // `^(?:pub )?const (\w+): &\[&str\] = &?\[`, a line's start
    let mut at = 0;
    while at <= source.len() {
        let line = &source[at..];
        let rest = line.strip_prefix("pub ").unwrap_or(line);
        let found = rest.strip_prefix("const ").and_then(|r| {
            let n = r.chars().take_while(|&c| word(c)).map(char::len_utf8).sum::<usize>();
            let t = r[n..].strip_prefix(": &[&str] = ").filter(|_| n > 0)?;
            let t = t.strip_prefix('&').unwrap_or(t);
            t.starts_with('[').then(|| &r[..n])
        });
        if let Some(name) = found {
            let (_, r, spans) = array(source, name)?;
            out.insert(name.to_string(), spans.iter().flat_map(|&(a, b)| strings(&r.str(a, b))).collect());
        }
        match line.find('\n') {
            Some(n) => at += n + 1,
            None => break,
        }
    }
    Ok(out)
}

/// `&["a", "b"]` or the name of a const list.
fn str_list(expr: &str, consts: &BTreeMap<String, Vec<String>>, what: &str) -> Res<Vec<String>> {
    let expr = py::strip(expr);
    if let Some(l) = consts.get(expr) {
        return Ok(l.clone());
    }
    if expr.len() >= 3 && expr.starts_with("&[") && expr.ends_with(']') && !expr[2..expr.len() - 1].contains(']') {
        return Ok(strings(expr));
    }
    Err(die(format!("cannot read the list `{expr}` ({what})")))
}

/// None -> None; `Some(x)` -> x.
fn option(expr: &str) -> Res<Option<&str>> {
    let expr = py::strip(expr);
    if expr == "None" {
        return Ok(None);
    }
    match expr.strip_prefix("Some(").and_then(|e| e.strip_suffix(')')) {
        Some(x) => Ok(Some(py::strip(x))),
        None => Err(die(format!("cannot read the option `{expr}`"))),
    }
}

struct Row {
    family: String,
    name: String,
    levels: Vec<String>,
    hb_packed: bool,
    split: Vec<String>,
    ram: Vec<String>,
    default_ctx: Option<i128>,
    max_ctx: Option<i128>,
}

fn parse_support(text: &str, plan_text: &str, max_ctx: i128) -> Res<(Vec<Row>, i128)> {
    let consts = str_consts(text)?;
    let default_ctx = const_int(text, "DEFAULT_CTX")?;
    // (the lossy paths' most context is the planner's constant, which support.rs re-exports)
    let lossy_ctx = const_int(plan_text, "LOSSY_CTX")?;
    let (typ, r, spans) = array(text, "TABLE")?;
    let count = typ.strip_prefix("[Support; ").and_then(|t| t.strip_suffix(']')).filter(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()));
    let count = count.ok_or_else(|| die("the table is no longer `pub static TABLE: [Support; N]` in support.rs"))?;
    let mut rows = Vec::new();
    for (a, b) in spans {
        let f = r.r#struct(a, b)?;
        let key = |k: &str| get(&f, k).ok_or_else(|| die(format!("a row of the table in support.rs has no `{k}`")));
        for k in ["family", "name", "levels", "hummingbird_packed_only", "default_ctx", "max_ctx", "split_levels", "experts_in_ram_levels"] {
            key(k)?;
        }
        let name = key("name")?.trim_matches('"').to_string();
        let ctx = |k: &str| -> Res<Option<i128>> {
            Ok(match option(key(k)?)? {
                None => None,
                Some(v) => match [("DEFAULT_CTX", default_ctx), ("MAX_CONTEXT", max_ctx), ("LOSSY_CTX", lossy_ctx)].iter().find(|(c, _)| *c == v) {
                    Some(&(_, n)) if n != 0 => Some(n),
                    _ => Some(int_of(v, &format!("{name}'s {k}"))?),
                },
            })
        };
        rows.push(Row {
            family: key("family")?.rsplit("::").next().unwrap_or("").to_string(),
            levels: str_list(key("levels")?, &consts, "levels")?,
            hb_packed: key("hummingbird_packed_only")? == "true",
            split: str_list(key("split_levels")?, &consts, "split_levels")?,
            ram: str_list(key("experts_in_ram_levels")?, &consts, "experts_in_ram_levels")?,
            default_ctx: ctx("default_ctx")?,
            max_ctx: ctx("max_ctx")?,
            name,
        });
    }
    if count.parse::<usize>().ok() != Some(rows.len()) {
        return Err(die(format!("the table says {count} rows, {} were read", rows.len())));
    }
    Ok((rows, lossy_ctx))
}

fn parse_levels(text: &str) -> Res<Vec<(String, String, bool)>> {
    let (typ, r, spans) = array(text, "LEVELS")?;
    let mut levels = Vec::new();
    for (a, b) in spans {
        let f = r.r#struct(a, b)?;
        let key = |k: &str| get(&f, k).ok_or_else(|| die(format!("a level in levels.rs has no `{k}`")));
        for k in ["name", "bits", "lossless"] {
            key(k)?;
        }
        levels.push((key("name")?.trim_matches('"').to_string(), key("bits")?.trim_matches('"').to_string(), key("lossless")? == "true"));
    }
    let n = typ.strip_prefix("[Level; ").and_then(|t| t.strip_suffix(']')).filter(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()));
    if n.and_then(|n| n.parse::<usize>().ok()) != Some(levels.len()) {
        return Err(die("LEVELS in levels.rs was not read in full"));
    }
    Ok(levels)
}

/// `\b([am])\b\s*==|matches!\(\s*([am])\s*,` in a guard: the letter, where it matches.
fn guard_letter(guard: &[char]) -> Option<char> {
    let ws = |i: usize| (i..guard.len()).find(|&j| !py::space(guard[j])).unwrap_or(guard.len());
    let lit = |at: usize, w: &str| w.chars().enumerate().all(|(k, c)| guard.get(at + k) == Some(&c));
    (0..guard.len()).find_map(|p| {
        let c = guard[p];
        if (c == 'a' || c == 'm') && (p == 0 || !word(guard[p - 1])) && !guard.get(p + 1).is_some_and(|&n| word(n)) && lit(ws(p + 1), "==") {
            return Some(c);
        }
        if lit(p, "matches!(") {
            let q = ws(p + 9);
            if let Some(&l @ ('a' | 'm')) = guard.get(q) {
                if lit(ws(q + 1), ",") {
                    return Some(l);
                }
            }
        }
        None
    })
}

/// {family variant: (kind, [names])} of runtime/config.rs `family_by`: the architectures (`a`) or model types (`m`) a config.json names.
fn parse_family_by(config_text: &str, llama: &[String]) -> Res<BTreeMap<String, (&'static str, Vec<String>)>> {
    let found = config_text.find("fn family_by(").map(|i| (i, i + "fn family_by(".len()));
    let (r, _) = Rust::after(config_text, found, "`fn family_by` (runtime/config.rs)")?;
    let body = r.mask_find("match () {", 0, r.mask.len()).ok_or_else(|| die("`family_by` in runtime/config.rs is no longer a `match () {` of guards"))?;
    let lo = body + "match () ".len();
    let hi = r.close(lo)?;
    let (mut out, mut a) = (BTreeMap::new(), lo + 1);
    while let Some(j) = r.mask_find("=>", a, hi) {
        let guard = &r.text[a..j];
        let mut i = j + 2;
        while matches!(r.mask.get(i), Some(' ' | '\n')) {
            i += 1;
        }
        let end = if r.mask.get(i) == Some(&'{') { r.close(i)? + 1 } else { r.items(i, hi).first().map_or(hi, |s| s.1) };
        let arm = r.str(i, end);
        // `Family::(\w+)`
        let fam = arm.match_indices("Family::").find_map(|(k, m)| {
            let rest = &arm[k + m.len()..];
            let n = rest.chars().take_while(|&c| word(c)).map(char::len_utf8).sum::<usize>();
            (n > 0).then(|| rest[..n].to_string())
        });
        if let Some(fam) = fam {
            let g: String = guard.iter().collect();
            if g.contains("LLAMA") {
                out.insert(fam, ("model type", llama.to_vec()));
            } else if let Some(l) = guard_letter(guard) {
                out.insert(fam, (if l == 'a' { "architecture" } else { "model type" }, strings(&g)));
            }
        }
        a = end;
        while a < hi && matches!(r.mask.get(a), Some(',' | ' ' | '\n')) {
            a += 1;
        }
    }
    Ok(out)
}

/// `f"{x:,}"`
fn n(x: i128) -> String {
    let d = x.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if x < 0 {
        format!("-{out}")
    } else {
        out
    }
}

fn ctx_words(r: &Row, lossy_ctx: i128) -> String {
    match r.default_ctx {
        Some(d) => format!("{} tokens", n(d)),
        None if r.levels.is_empty() => "-".into(),
        None => format!("what fits, up to {}", n(lossy_ctx)),
    }
}

fn levels_words(r: &Row) -> String {
    let out: Vec<String> = r.levels.iter().map(|l| if l == "hummingbird" && r.hb_packed { "hummingbird (pre-packed)".into() } else { l.clone() }).collect();
    if out.is_empty() {
        "none".into()
    } else {
        out.join(", ")
    }
}

fn place(ls: &[String]) -> String {
    if ls.is_empty() {
        "no".into()
    } else {
        ls.join(", ")
    }
}

/// `the penguin and hummingbird levels`: how a refusal (support.rs `Support::refusal`) names the levels a family runs.
fn levels_phrase(ls: &[String]) -> Res<String> {
    match ls {
        [one] => Ok(format!("the {one} level")),
        [first @ .., last] => Ok(format!("the {} and {last} levels", first.join(", "))),
        [] => Err(die("a family lists no level")),
    }
}

/// The text from `head` to the first "\n}" after it (`head.*?\n\}`, re.S).
fn function<'a>(src: &'a str, head: &str) -> Option<&'a str> {
    let i = src.find(head)?;
    let e = src[i..].find("\n}")?;
    Some(&src[i..i + e + 2])
}

/// re.findall(r"(\d+)\.\.\s*=>\s*(\d+)", text)
fn arms(text: &str) -> Vec<(&str, &str)> {
    let b = text.as_bytes();
    let digits = |i: usize| b[i..].iter().take_while(|c| c.is_ascii_digit()).count();
    let ws = |i: usize| i + text[i..].chars().take_while(|&c| py::space(c)).map(char::len_utf8).sum::<usize>();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        let d = digits(i);
        let m = (d > 0 && text[i + d..].starts_with("..")).then(|| ws(i + d + 2)).filter(|&j| text[j..].starts_with("=>")).map(|j| ws(j + 2));
        match m.filter(|&k| digits(k) > 0) {
            Some(k) => {
                out.push((&text[i..i + d], &text[k..k + digits(k)]));
                i = k + digits(k);
            }
            None => i += 1,
        }
    }
    out
}

/// re.findall(r"\{\s*(\d{5})\s*\}", text)
fn braced_fives(text: &str) -> Vec<&str> {
    let ws = |i: usize| i + text[i..].chars().take_while(|&c| py::space(c)).map(char::len_utf8).sum::<usize>();
    let mut out = Vec::new();
    for (i, _) in text.match_indices('{') {
        let s = ws(i + 1);
        let d = text.as_bytes()[s..].iter().take_while(|c| c.is_ascii_digit()).count();
        if d == 5 && text[ws(s + 5)..].starts_with('}') {
            out.push(&text[s..s + 5]);
        }
    }
    out
}

type Cuda = (i128, i128);

/// (CUDA of the kernels of CUDA 13 alone, [(CUDA of a build with CUDA 12's too, its driver series)]) of machine.rs `driver_min_for`, `driver_series`.
fn drivers(mach: &str) -> Res<(Cuda, Vec<Cuda>)> {
    let series_fn = function(mach, "fn driver_series(").ok_or_else(|| die("no `fn driver_series` in machine.rs"))?;
    let series: Vec<Cuda> = arms(series_fn).iter().map(|(a, b)| Ok((int_of(a, "driver_series")?, int_of(b, "driver_series")?))).collect::<Res<_>>()?;
    let of = |cuda: i128| series.iter().find(|(c, _)| cuda >= *c).map(|s| s.1).ok_or_else(|| die(format!("driver_series has no arm for CUDA {cuda}")));
    let versions: Vec<i128> = match function(mach, "fn driver_min_for(") {
        Some(body) => braced_fives(body).iter().map(|v| int_of(v, "driver_min_for")).collect::<Res<_>>()?,
        None => Vec::new(),
    };
    if versions.len() != 2 {
        return Err(die("`driver_min_for` in machine.rs does not give two CUDA 12 versions (Blackwell's, the others') any more"));
    }
    let v13 = const_int(mach, "DRIVER_MIN")?;
    Ok(((v13, of(v13)?), versions.iter().map(|&v| Ok((v, of(v)?))).collect::<Res<_>>()?))
}

fn commit(root: &Path) -> String {
    std::process::Command::new("git")
        .args(["-C", &root.to_string_lossy(), "rev-parse", "--short=8", "HEAD"])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or("unknown".into(), |o| py::strip(&String::from_utf8_lossy(&o.stdout)).to_string())
}

/// `^version = "([^"]+)"` (a line's start) in glyd-engine/Cargo.toml.
fn version(root: &Path) -> Res<String> {
    let text = py::read(&root.join("glyd-engine").join("Cargo.toml"))?;
    let found = text.match_indices("version = \"").find_map(|(i, m)| {
        let v = &text[i + m.len()..];
        let e = v.find('"')?;
        ((i == 0 || text[..i].ends_with('\n')) && e > 0).then(|| v[..e].to_string())
    });
    Ok(found.unwrap_or("unknown".into()))
}

/// The page, and the line the task prints.
fn page(root: &Path, commit: &str) -> Res<(String, String)> {
    let src = root.join("glyd-engine").join("src");
    let read = |name: &str| py::read(&src.join(name));
    let kv = read("kvcal.rs")?;
    // `pub const TIERS: \[usize; \d+\] = \[([0-9_, ]+)\]`
    let tiers = kv.match_indices("pub const TIERS: [usize; ").find_map(|(i, m)| {
        let rest = &kv[i + m.len()..];
        let d = rest.bytes().take_while(u8::is_ascii_digit).count();
        let rest = rest[d..].strip_prefix("] = [").filter(|_| d > 0)?;
        let t = rest.bytes().take_while(|c| c.is_ascii_digit() || b"_, ".contains(c)).count();
        (t > 0 && rest[t..].starts_with(']')).then(|| &rest[..t])
    });
    let tiers = tiers.ok_or_else(|| die("TIERS not found in kvcal.rs"))?;
    let max_ctx = int_of(py::strip(tiers).trim_end_matches(',').rsplit(',').next().unwrap_or(""), "the last of TIERS")?;
    let (rows, lossy_ctx) = parse_support(&read("support.rs")?, &read("plan.rs")?, max_ctx)?;
    let levels = parse_levels(&read("levels.rs")?)?;
    let mut names: BTreeMap<&str, &str> = BTreeMap::new();
    for r in &rows {
        names.insert(&r.family, &r.name);
    }

    let mach = read("machine.rs")?;
    let (_, archs, spans) = array(&mach, "ARCHS")?;
    let arch_list: Vec<String> = spans.iter().flat_map(|&(a, b)| strings(&archs.str(a, b))).collect();
    let ((v13, s13), cuda12) = drivers(&mach)?;

    let llama = str_consts(&read("runtime/describe.rs")?)?.remove("LLAMA").unwrap_or_default();
    let told = parse_family_by(&read("runtime/config.rs")?, &llama)?;
    for fam in ["Qwen3", "Qwen35"] {
        if told.get(fam).is_none_or(|t| t.1.is_empty()) || !names.contains_key(fam) {
            return Err(die(format!(
                "the architecture or model type names of Family::{fam} were not found in runtime/config.rs `family_by` (and the table's rows)"
            )));
        }
    }
    let what = |fam: &str| told[fam].1.iter().map(|x| format!("`{x}`")).collect::<Vec<_>>().join(", ");

    let flash = rows.iter().find(|r| r.name == "GLM-5.3-Flash");
    let unlisted: Vec<&str> = levels.iter().map(|l| l.0.as_str()).filter(|l| flash.is_some_and(|f| !f.levels.iter().any(|x| x == l))).collect();
    let refused = if unlisted.contains(&"linnet") { Some("linnet") } else { unlisted.first().copied() };
    let (Some(flash), Some(refused)) = (flash, refused) else {
        return Err(die("no row GLM-5.3-Flash, or it runs every level: the example refusal of the page has no case"));
    };
    let capped: Vec<&Row> = rows.iter().filter(|r| r.max_ctx.is_some()).collect();

    let mut o: Vec<String> = Vec::new();
    o.push("# Models\n".into());
    o.push(format!(
        "This page is generated from `glyd-engine/src/support.rs`, `levels.rs` and `machine.rs` by `cargo xtask gen-models` at commit `{commit}`. It is the table \
         `glyd fit`, `run` and `serve` read, so it says what they do. Version `{}`.\n",
        version(root)?
    ));
    o.push("## Families the engine runs\n".into());
    o.push("| Family | Levels | Context where none is asked | Weights split over GPUs at | Experts in RAM at |".into());
    o.push("| :--- | :--- | :--- | :--- | :--- |".into());
    for r in &rows {
        o.push(format!("| {} | {} | {} | {} | {} |", r.name, levels_words(r), ctx_words(r, lossy_ctx), place(&r.split), place(&r.ram)));
    }
    o.push(String::new());
    o.push(format!(
        "- The engine tells a family apart by its `config.json`, not by its name. The {} kind is every model whose {} is {} (Qwen3 dense among them), whatever \
         the release calls its architecture; the {} layout (3.5, 3.6 and 3.8, dense or with experts) is the {}s {}. Any other kind is refused with exit 3 and the reason.",
        names["Qwen3"],
        told["Qwen3"].0,
        what("Qwen3"),
        names["Qwen35"],
        told["Qwen35"].0,
        what("Qwen35")
    ));
    o.push(
        "- Every build runs every level a family lists, wren included (since v0.34.0). On a quantization-aware checkpoint (Google's `-qat-` releases) wren is exact: \
         the release's own four-bit weights."
            .into(),
    );
    o.push(format!(
        "- A level a family does not list is refused: `glyd run zai-org/GLM-5.3-Flash:{refused}` stops and says GLM-5.3-Flash runs at {}.",
        levels_phrase(&flash.levels)?
    ));
    let limit = if capped.is_empty() {
        ", and no family has a limit of its own.".to_string()
    } else {
        let each: Vec<String> = capped
            .iter()
            .map(|r| {
                let m = r.max_ctx.unwrap_or(0);
                format!("{} takes at most {} tokens{}", r.name, n(m), if m == max_ctx { " (the KV tables' largest tier)" } else { "" })
            })
            .collect();
        format!("; {}, and no other family has a limit of its own.", each.join(", "))
    };
    o.push(format!("- The context is never more than the model's own limit{limit}"));
    o.push("- `glyd supports MODEL` answers for one model: exit 0 where the engine runs its kind, 3 where it does not.".into());
    o.push(String::new());
    o.push("## Levels\n".into());
    o.push("| Level | Bits a weight | Lossless |".into());
    o.push("| :--- | :--- | :--- |".into());
    for (name, bits, lossless) in &levels {
        o.push(format!("| {name} | {bits} | {} |", if *lossless { "yes" } else { "no" }));
    }
    o.push(String::new());
    o.push("What each level costs in quality and memory: [Choosing a level](levels.md).\n".into());
    o.push("## The machine\n".into());
    let mut sorted = cuda12.clone();
    sorted.sort();
    let (blackwell, other) = (sorted[sorted.len() - 1], sorted[0]);
    o.push(format!(
        "- NVIDIA, compute capability 8.0 or newer (Ampere and later), a driver for CUDA {} (driver {s13} or newer); a build that carries CUDA 12's kernels too runs on \
         CUDA {}.{} (driver {} or newer) and, on Blackwell, CUDA {}.{} (driver {}).",
        v13.div_euclid(1000),
        other.0.div_euclid(1000),
        other.0.rem_euclid(1000).div_euclid(10),
        other.1,
        blackwell.0.div_euclid(1000),
        blackwell.0.rem_euclid(1000).div_euclid(10),
        blackwell.1
    ));
    o.push(format!("- Computer architecture: {}.", arch_list.join(", ")));
    o.push("- Every GPU that meets the first rule runs the engine, whether or not it was measured on; a slice of a GPU (MIG) is refused.".into());
    o.push(
        "- AMD GPUs run in development builds only (`GLYD_HIP=1`). Apple GPUs and a machine with no GPU are refused with the reason. Windows x86_64 is a preview \
         ([Install](install.md))."
            .into(),
    );
    o.push(String::new());
    o.extend(LICENSES.iter().map(|l| l.to_string()));
    o.push(String::new());
    Ok((o.join("\n") + "\n", format!("({} families, {} levels)", rows.len(), levels.len())))
}

/// The page's section on licenses and gated models (#243): the Hub's rules, which glyd follows, and what glyd adds. Words, not read from a source.
const LICENSES: &[&str] = &[
    "## Licenses and gated models\n",
    "- Glyd follows the Hugging Face Hub: a model your token may download is a model Glyd runs. There is no step of Glyd's own to accept and no license it \
     refuses.",
    "- `glyd pull`, and the `run` or `serve` that first downloads a model, say its license in one line as the Hub states it, with the model card's link: \
     `License: apache-2.0. Model card: https://huggingface.co/ORG/NAME`. Where the Hub states none, the line says `no license stated on the Hub`. \
     `glyd ls --license` lists each downloaded model's, read from its model card; `glyd service` gives it in its pulls and its listings.",
    "- A gated model your token cannot reach is refused before anything is downloaded, saying it is gated and how to get access: accept its terms on its page \
     on the Hub, then run `glyd login` with a read token of that account.",
    "- A model's LICENSE, use policy and NOTICE files are downloaded with it and kept beside everything Glyd makes of it (a packed copy, a copy decoded from a \
     GGUF file or quantized weights, its saved experts, its hummingbird directory); `glyd rm` takes them out with it.",
];

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    let to = match args {
        [] => repo.join("docs").join("guide").join("src").join("models.md"),
        [p] if !p.starts_with('-') => PathBuf::from(p),
        _ => return Err(usage("usage: cargo xtask gen-models [OUT.md]")),
    };
    let (text, counts) = page(repo, &commit(repo))?;
    if let Some(d) = to.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).map_err(|e| fail(format!("{}: {e}", d.display())))?;
    }
    py::write(&to, &text)?;
    *out += &format!("wrote {} {counts}\n", to.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_as_the_script_did() {
        let r = Rust::new("a \"x[\\\"]\" // c[\n/* (\n */ '[' '\\n' b");
        let (t, m): (String, String) = (r.text.iter().collect(), r.mask.iter().collect());
        // (the script's Rust class gave these, run once on the same source: an escaped character literal is three characters in the mask)
        assert_eq!(t, "a \"x[\\\"]\"      \n    \n    '[' '\\n' b");
        assert_eq!(m, "a \"_____\"      \n    \n    '_' '_' b");
        assert_eq!(strings("\"a\", \"b\" \"c"), ["a", "b"]);
        assert_eq!(arms("13000.. => 580,\n 12090..=>575, 1..=2, x7.. =>"), [("13000", "580"), ("12090", "575")]);
        assert_eq!(braced_fives("{ 12080 } {123456} {12020}"), ["12080", "12020"]);
        assert_eq!((n(8192), n(1_000_000), n(999), n(0)), ("8,192".into(), "1,000,000".into(), "999".into(), "0".into()));
        let g: Vec<char> = "_ if nested.unwrap_or(m) == \"x\" || a == \"y\"".chars().collect();
        assert_eq!(guard_letter(&g), Some('a'));
        let g: Vec<char> = "_ if matches!( m , \"x\" | \"y\")".chars().collect();
        assert_eq!(guard_letter(&g), Some('m'));
    }

    /// tests/models: a small tree of the sources' shapes, and what scripts/gen_models.py wrote of it and of it changed a line here and there (its page, or
    /// its error and exit code; recorded from the script once). The task's page is the script's but for the sentence that names it, and the section on
    /// licenses (#243) added to the pages recorded since.
    #[test]
    fn does_what_the_script_did() {
        let base = crate::record::read(&crate::record::folder("models").join("base.txt"));
        let files: Vec<(&str, &str)> = base.0.iter().filter_map(|(h, t)| Some((h.strip_prefix("IN ")?, t.as_str()))).collect();
        let cases = crate::record::cases("models", "");
        assert!(cases.len() >= 10, "{} cases", cases.len());
        for (name, c) in cases {
            let dir = std::env::temp_dir().join(format!("xtask-gen-models-{}-{name}", std::process::id()));
            for (f, text) in &files {
                let text = if c.one("FILE").trim() == *f { text.replacen(c.one("FROM"), c.one("TO"), 1) } else { text.to_string() };
                std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
                std::fs::write(dir.join(f), text).unwrap();
            }
            let got = page(&dir, &commit(&dir));
            std::fs::remove_dir_all(&dir).unwrap();
            match got {
                Ok((text, _)) => {
                    assert_eq!((text, 0), (c.one("OUT models.md").replace("`scripts/gen_models.py`", "`cargo xtask gen-models`"), c.exit()), "{name}")
                }
                Err(e) => assert_eq!((format!("{}\n", e.msg), 1), (c.one("STDERR").replacen("gen_models.py:", "gen-models:", 1), c.exit()), "{name}"),
            }
        }
    }
}
