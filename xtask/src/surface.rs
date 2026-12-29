//! What a user of a release can rely on, read from the program's own definitions: the page docs/stability.md, the list docs/surface.txt (one name a line, for
//! programs), and the check of that list against the last release's, docs/surface-released.txt.
//!
//!     cargo xtask surface            # writes docs/stability.md and docs/surface.txt
//!     cargo xtask surface --check    # both are what the program gives, and nothing stable of the last release is gone or changed against the rule
//!
//! Where each part is read: the commands, flags, config keys, variables and exit codes from the table of commands (src/cmdtable.rs, compiled in); the file
//! codec's options from its help (src/bin/glyd.rs); the routes from the arms of the two dispatchers (glyd-engine/src/server.rs and service.rs); the C
//! interface from the headers (include/); the Rust interface from the declarations of glyd_engine::library and of the crate glyd's root; the formats from the
//! constants their readers compare with. A name is stable unless `MARKS` says otherwise. The rule itself is in CONTRIBUTING.md ("What a release may change").
//!
//! docs/surface-released.txt is a release's own docs/surface.txt under a first line `# vX.Y.Z`: `scripts/release.sh files` copies it from the tag.

use crate::cmdtable::{self, Flag, Scope};
use crate::{fail, py, usage, Res};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const PAGE: &str = "docs/stability.md";
const LIST: &str = "docs/surface.txt";
const RELEASED: &str = "docs/surface-released.txt";

/// What a user may expect of a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // (New and Deprecated are written here when a change needs them)
enum Mark {
    Stable,
    /// Shipped a short while ago: it may still change in a minor release.
    New,
    Experimental,
    /// Stable, and on its way out: the release that first says so.
    Deprecated(&'static str),
}

/// Every name that is not stable, by its line in docs/surface.txt (a flag by `flag --NAME`, for every command that takes it). A command's mark is its own
/// flags' too. A deprecated flag's text in src/cmdtable.rs begins `deprecated since X.Y.Z` and says what to use, so that the help and the man page say it.
const MARKS: &[(&str, Mark)] =
    &[("command cluster", Mark::Experimental), ("flag --cluster", Mark::Experimental), ("route serve GET /v1/cluster", Mark::Experimental)];

/// The routes of a managed platform, which `--platform-routes` turns on (glyd-engine/src/server/platforms.rs, `route`): the method, the path, and the literal
/// that the source compares with.
const PLATFORM: &[(&str, &str, &str)] = &[
    ("POST", "/vertex", "\"/vertex\""),
    ("POST", "/vertex_generate", "\"/vertex_generate\""),
    ("GET", "/v2/models/NAME", "\"/v2/models/\""),
    ("GET", "/v2/models/NAME/ready", "\"/ready\""),
    ("POST", "/v2/models/NAME/infer", "\"/infer\""),
];

/// Paths that are the program's own talk with itself, no user's: the chat page's files, and the window `glyd code` holds open on the service it started.
const INTERNAL: [&str; 3] = ["/fonts/", "/web/", "/v1/glyd/window"];

impl Mark {
    fn said(self) -> String {
        match self {
            Mark::Stable => "stable".into(),
            Mark::New => "new".into(),
            Mark::Experimental => "experimental".into(),
            Mark::Deprecated(since) => format!("deprecated {since}"),
        }
    }
}

/// A name's shape (what changing it would break: a value's kind, a signature) and its marking, by the name.
type Surface = BTreeMap<String, (String, String)>;

fn mark(key: &str) -> Mark {
    let at = |k: &str| MARKS.iter().find(|(n, _)| *n == k).map(|x| x.1);
    let of_flag = key.strip_prefix("flag ").and_then(|r| r.split_once(' ')).and_then(|(c, f)| at(&format!("flag {f}")).or_else(|| at(&format!("command {c}"))));
    at(key).or(of_flag).unwrap_or(Mark::Stable)
}

fn add(s: &mut Surface, key: String, shape: &str) {
    let m = mark(&key).said();
    s.insert(key, (shape.to_string(), m));
}

/// Runs of white space as one space.
fn flat(t: &str) -> String {
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The string literals of `t`, without their quotes.
fn literals(t: &str) -> impl Iterator<Item = &str> {
    t.split('"').skip(1).step_by(2)
}

fn paths(t: &str) -> Vec<String> {
    literals(t).filter(|l| l.starts_with('/')).map(str::to_string).collect()
}

/// `text` from `start` on up to `end` after it.
fn between<'a>(text: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let from = &text[text.find(start)?..];
    Some(&from[..start.len() + from[start.len()..].find(end)?])
}

/// A source without its comment lines.
fn code(text: &str) -> String {
    text.lines().filter(|l| !l.trim_start().starts_with("//")).map(|l| format!("{l}\n")).collect()
}

// ---- the commands ----

/// Whether the environment and, where its scope says so, the config file set the flag (docs/config.md lists the same ones).
fn set_elsewhere(f: &Flag) -> bool {
    f.scope != Scope::None || (f.name != "json" && ["serve", "service"].iter().any(|c| f.on.contains(c)))
}

fn kind(f: &Flag) -> String {
    format!("{:?}", f.kind()).to_lowercase()
}

/// The variables of the man page's ENVIRONMENT that are no flag's.
fn variables() -> Vec<String> {
    let man = cmdtable::man();
    let env = between(&man, ".SH ENVIRONMENT", ".SH FILES").unwrap_or("");
    env.lines()
        .filter_map(|l| l.strip_prefix(".B "))
        .filter(|n| *n != "GLYD_FLAG_NAME" && !cmdtable::FLAGS.iter().any(|f| f.env() == *n))
        .map(str::to_string)
        .collect()
}

/// The file codec's options, each with every spelling and whether it takes a value: the lines `    -B, --base <FILE>  ...` of its help.
fn codec(root: &Path) -> Res<Vec<(Vec<String>, bool)>> {
    let src = py::read(&root.join("src/bin/glyd.rs"))?;
    let help = between(&src, "const CODEC_OPTIONS", "\nExamples:").ok_or_else(|| fail("surface: src/bin/glyd.rs has no CODEC_OPTIONS"))?;
    let row = |l: &str| {
        let words: Vec<&str> = l.split("  ").next()?.split([' ', ',']).filter(|w| !w.is_empty()).collect();
        let names: Vec<String> = words.iter().filter(|w| w.starts_with('-')).map(|w| w.to_string()).collect();
        (!names.is_empty()).then(|| (names, words.iter().any(|w| w.starts_with('<'))))
    };
    Ok(help.lines().filter(|l| (4..=8).contains(&(l.len() - l.trim_start().len()))).filter_map(|l| row(l.trim_start())).collect())
}

fn commands(root: &Path, s: &mut Surface) -> Res<()> {
    for c in cmdtable::CMDS {
        add(s, format!("command {}", c.name), "");
        for f in c.all_flags().filter(|f| !f.dev) {
            for n in std::iter::once(&f.name).chain(f.also) {
                add(s, format!("flag {} --{n}", c.name), &kind(f));
            }
        }
    }
    for (names, value) in codec(root)? {
        for n in names {
            add(s, format!("flag FILE {n}"), if value { "text" } else { "switch" });
        }
    }
    for f in cmdtable::FLAGS.iter().filter(|f| !f.dev && set_elsewhere(f)) {
        add(s, format!("variable {}", f.env()), &kind(f));
    }
    for v in variables() {
        add(s, format!("variable {v}"), "text");
    }
    for (section, model) in [("global", false), ("model", true)] {
        for f in cmdtable::file_flags(model) {
            add(s, format!("config {section} {}", f.key()), &kind(f));
        }
        for k in if model { cmdtable::MODEL_KEYS } else { cmdtable::GLOBAL_KEYS } {
            add(s, format!("config {section} {}", k.name), &format!("{:?}", k.kind).to_lowercase());
        }
    }
    for (n, _) in cmdtable::EXIT {
        add(s, format!("exit {n}"), "");
    }
    Ok(())
}

// ---- the routes ----

/// The arms of the match that follows `after` in `text`, each as (its head, its body), those that start at `pad` spaces.
fn arms<'a>(text: &'a str, after: &str, pad: usize) -> Option<Vec<(String, &'a str)>> {
    let from = &text[text.find(after)?..];
    let close = format!("\n{}}}\n", " ".repeat(pad - 4));
    let region = &from[..from.find(&close)?];
    let open = format!("\n{}(", " ".repeat(pad));
    let starts: Vec<usize> = region.match_indices(&open).map(|(i, _)| i + 1).chain([region.len()]).collect();
    Some(starts.windows(2).filter_map(|w| region[w[0]..w[1]].split_once("=>")).map(|(h, b)| (flat(h), b)).collect())
}

/// The names the dispatchers give to lists of paths (`const INFO_PATHS: ... = [...]`) and to tests of a path (`fn counts(path: &str) -> bool`), with the paths
/// each stands for.
struct Names {
    sources: Vec<String>,
}

impl Names {
    fn paths_of(&self, name: &str) -> Vec<String> {
        for src in &self.sources {
            // (`use rerank::{..., PATHS as RANK_PATHS}`: the list under its own name, in the file it is imported from)
            if let Some(line) = src.lines().find(|l| l.contains(&format!("PATHS as {name}"))) {
                let module = line.split("::PATHS").next().and_then(|l| l.split([' ', ':', '{']).next_back()).unwrap_or("");
                let of = self.sources.iter().find(|s| s.starts_with(&format!("<{module}>")));
                if let Some(v) = of.and_then(|s| between(s, "const PATHS:", "];")) {
                    return paths(v);
                }
            }
            if let Some(v) = between(src, &format!("const {name}:"), ";\n") {
                return paths(v);
            }
            if let Some(body) = between(src, &format!("fn {name}("), "\n}\n") {
                return self.all(body);
            }
        }
        Vec::new()
    }

    /// Every path of `t`: its literals, those of the lists it names, and those of the tests it calls on the path.
    fn all(&self, t: &str) -> Vec<String> {
        let mut v = paths(t);
        for w in t.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|w| w.len() > 2 && w.bytes().all(|b| b.is_ascii_uppercase() || b == b'_')) {
            v.extend(self.paths_of(w));
        }
        for (i, _) in t.match_indices("(p)") {
            let name = t[..i].rsplit(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("");
            v.extend(self.paths_of(name));
        }
        v
    }

    /// The (method, path) pairs an arm's head takes: none for one that takes any method (a refusal, or a route handed on). `guards`: a path that the pattern
    /// leaves to the arm's `if` is read there.
    fn of(&self, head: &str, guards: bool) -> Res<Vec<(String, String)>> {
        const METHODS: [&str; 5] = ["GET", "HEAD", "POST", "DELETE", "PUT"];
        let (pattern, guard) = head.split_once(") if ").unwrap_or((head, ""));
        let mut v = Vec::new();
        for p in pattern.split(") | (") {
            let methods: Vec<&str> = literals(p).filter(|l| METHODS.contains(l)).collect();
            // (the methods' own capitals name no list)
            let mut found = self.all(p);
            if found.is_empty() && guards && !methods.is_empty() {
                found = self.all(guard);
                if found.is_empty() {
                    return Err(fail(format!("surface: no path is read in this arm of a dispatcher (xtask/src/surface.rs): {head}")));
                }
            }
            v.extend(methods.iter().flat_map(|m| found.iter().map(move |f| (m.to_string(), f.clone()))));
        }
        Ok(v)
    }
}

/// The routes of `glyd serve` and of `glyd service`, each `serve GET /health`.
fn routes(root: &Path) -> Res<BTreeSet<String>> {
    let read = |f: &str| Ok::<_, crate::Exit>(code(&py::read(&root.join("glyd-engine/src").join(f))?));
    let lost = |what: &str| fail(format!("surface: {what} is not where xtask/src/surface.rs reads it"));
    let (server, service) = (read("server.rs")?, read("service.rs")?);
    let mut sources = vec![server.clone(), service.clone()];
    for m in ["sleep", "rerank", "generate", "afar"] {
        sources.push(format!("<{m}>{}", read(&format!("server/{m}.rs"))?));
    }
    let names = Names { sources };
    let mut out = BTreeSet::new();
    let mut put = |who: &str, m: &str, p: &str| {
        if !INTERNAL.iter().any(|i| p.starts_with(i)) {
            out.insert(format!("{who} {m} {p}"));
        }
    };

    let dispatch = &server[server.find("fn dispatch(").ok_or_else(|| lost("fn dispatch"))?..];
    let early = &dispatch[..dispatch.find("match (req.method.as_str(), path.as_str()) {").ok_or_else(|| lost("the match of fn dispatch"))?];
    // (`if req.method == "POST" && path == "/invocations"`, before the match)
    for (i, _) in early.match_indices("req.method == \"") {
        let l: Vec<&str> = literals(early[i..].lines().next().unwrap_or("")).collect();
        if let [m, p, ..] = l[..] {
            if p.starts_with('/') {
                put("serve", m, p);
            }
        }
    }
    for (head, body) in arms(dispatch, "match (req.method.as_str(), path.as_str()) {", 8).ok_or_else(|| lost("the match of fn dispatch"))? {
        // (a development build's own)
        if head.contains("prof::on()") {
            continue;
        }
        for (m, p) in names.of(&head, true)? {
            if !p.ends_with('/') || p == "/" {
                put("serve", &m, &p);
                continue;
            }
            // (a path under a prefix: an id after it, or what the arm's body compares the rest with)
            let ends: Vec<&str> = body.split("strip_suffix(\"").skip(1).filter_map(|r| r.split('"').next()).collect();
            match (m.as_str(), ends.is_empty()) {
                ("POST", false) => {
                    ends.iter().for_each(|e| put("serve", &m, &format!("{p}ID{e}")));
                    paths(body).iter().filter(|l| l.starts_with(&p) && l.len() > p.len()).for_each(|l| put("serve", &m, l));
                }
                _ => put("serve", &m, &format!("{p}ID")),
            }
        }
    }
    // (handed on by the dispatcher: Ollama's API, and a kept response by its id)
    let ollama = read("server/ollama.rs")?;
    let api = arms(&ollama, "match (req.method.as_str(), ", 8).ok_or_else(|| lost("the match of server/ollama.rs"))?;
    for (head, body) in api {
        if !body.trim_start().starts_with("fail(") {
            names.of(&head, false)?.iter().for_each(|(m, p)| put("serve", m, p));
        }
    }
    let responses = read("server/responses.rs")?;
    let by_id = &responses[responses.find("fn by_id(").ok_or_else(|| lost("fn by_id"))?..];
    for (head, _) in arms(by_id, "match (method, sub) {", 8).ok_or_else(|| lost("the match of fn by_id"))? {
        if let [m, sub] = literals(&head).collect::<Vec<_>>()[..] {
            if m.bytes().all(|b| b.is_ascii_uppercase()) && !m.is_empty() {
                put("serve", m, format!("/v1/responses/ID/{sub}").trim_end_matches('/'));
            }
        }
    }
    let share = read("server/share.rs")?;
    for p in between(&share, "const PATH:", ";\n").map(paths).ok_or_else(|| lost("the weights' route"))? {
        put("serve", "GET", &p);
        put("serve", "GET", &format!("{p}/FILE"));
    }
    let platforms = read("server/platforms.rs")?;
    for (m, p, literal) in PLATFORM {
        if !platforms.contains(literal) {
            return Err(lost(&format!("the platform route {p}")));
        }
        put("serve", m, p);
    }

    let own = service.find("(\"GET\", \"/v1/glyd/service\")").and_then(|i| service[..i].rfind("match (")).ok_or_else(|| lost("the service's match"))?;
    for (head, _) in arms(&service[own..], "match (", 12).ok_or_else(|| lost("the service's match"))? {
        names.of(&head, false)?.iter().for_each(|(m, p)| put("service", m, p));
    }
    Ok(out)
}

/// The paths docs/serve-api.md's table of endpoints names that no route read from the dispatchers has.
fn undocumented(root: &Path, routes: &BTreeSet<String>) -> Res<Vec<String>> {
    let doc = py::read(&root.join("docs/serve-api.md"))?;
    let table = between(&doc, "\n## Endpoints", "\n\nA method").ok_or_else(|| fail("surface: docs/serve-api.md has no table of endpoints"))?;
    let known: BTreeSet<&str> = routes.iter().filter_map(|r| r.rsplit(' ').next()).collect();
    let cells = table.lines().filter_map(|l| l.strip_prefix("| ")?.split(" | ").next());
    let named = cells.flat_map(|c| c.split('`').skip(1).step_by(2)).filter_map(|t| t.split_whitespace().next_back()).filter(|p| p.starts_with('/'));
    Ok(named.filter(|p| !known.contains(p)).map(str::to_string).collect())
}

// ---- the C and Rust interfaces, the formats ----

/// A header's functions, types and constants, each with its declaration.
fn header(text: &str) -> Vec<(String, String)> {
    let mut t = String::new();
    let mut rest = text;
    while let Some(i) = rest.find("/*") {
        t.push_str(&rest[..i]);
        rest = rest[i..].find("*/").map_or("", |j| &rest[i + j + 2..]);
    }
    t.push_str(rest);
    let mut v = Vec::new();
    for l in t.lines().filter_map(|l| l.trim().strip_prefix("#define ")) {
        if let Some((name, value)) = l.split_once(' ') {
            v.push((name.to_string(), value.trim().to_string()));
        }
    }
    let body: String = t.lines().filter(|l| !l.trim_start().starts_with('#') && !l.starts_with("extern \"C\"")).map(|l| format!("{l}\n")).collect();
    let (mut depth, mut from) = (0i32, 0);
    for (i, c) in body.char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth > 0 => depth -= 1,
            // (the end of `extern "C"`)
            '}' => from = i + 1,
            ';' if depth == 0 => {
                let d = flat(&body[from..i]).replace("* ", "*").replace(" *", "*").replace("( ", "(").replace(" )", ")");
                let last = |t: &str| t.rsplit(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("").to_string();
                let name = match (d.split_once("(*"), d.starts_with("typedef")) {
                    (Some((_, r)), true) => r.split(')').next().unwrap_or("").to_string(),
                    (None, true) => last(&d),
                    _ => last(d.split('(').next().unwrap_or("")),
                };
                v.push((name, d));
                from = i + 1;
            }
            _ => {}
        }
    }
    v
}

/// The public declarations of a Rust source, each named under `path`: its functions and methods, constants, types, a struct's public fields and an enum's
/// variants. Its tests are left out.
fn rust(text: &str, path: &str) -> Vec<(String, String)> {
    let text = code(text);
    let text = text.split("#[cfg(test)]\nmod ").next().unwrap_or("");
    let (mut v, mut lines, mut inside, mut of_enum) = (Vec::new(), text.lines(), String::new(), false);
    let name = |t: &str| t.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("").to_string();
    while let Some(l) = lines.next() {
        let t = l.trim_start();
        let depth = l.len() - t.len();
        if depth == 0 {
            if let Some(r) = t.strip_prefix("impl ").filter(|r| !r.contains(" for ")) {
                (inside, of_enum) = (name(r), false);
            } else if !t.is_empty() && !t.starts_with("pub ") {
                inside.clear();
            }
        }
        if depth == 4 && of_enum && t.starts_with(|c: char| c.is_uppercase()) {
            v.push((format!("{path}::{inside}::{}", name(t)), t.trim_end_matches(',').to_string()));
        }
        let Some(item) = t.strip_prefix("pub ") else { continue };
        if depth > 4 || (depth == 4 && inside.is_empty()) {
            continue;
        }
        let word = item.split(' ').next().unwrap_or("");
        let at = if depth == 4 { format!("{path}::{inside}") } else { path.to_string() };
        match word {
            "fn" => {
                let mut d = t.to_string();
                while !d.trim_end().ends_with(['{', '}', ';']) {
                    let Some(more) = lines.next() else { break };
                    d = format!("{d} {}", more.trim());
                }
                let d = flat(d.split(" {").next().unwrap_or("")).replace("( ", "(").replace(", )", ")").replace("mut on_", "on_").replace("mut sink", "sink");
                v.push((format!("{at}::{}", name(&item[3..])), d));
            }
            "const" => v.push((format!("{at}::{}", name(&item[6..])), t.trim_end_matches(';').to_string())),
            "struct" | "enum" => {
                inside = name(&item[word.len() + 1..]);
                of_enum = word == "enum";
                v.push((format!("{path}::{inside}"), word.to_string()));
            }
            "use" => item[4..].trim_end_matches(';').split(['{', ',', '}', ':']).map(str::trim).skip(2).filter(|n| !n.is_empty()).for_each(|n| {
                v.push((format!("{path}::{n}"), "re-exported".into()));
            }),
            // (a module's own items are not listed)
            "mod" => {}
            _ if depth == 4 && item.contains(": ") => v.push((format!("{at}.{}", name(item)), item.trim_end_matches(',').to_string())),
            _ => {}
        }
    }
    v
}

/// The formats the program reads, each `KIND NAME`: the constants its readers compare with.
fn formats(root: &Path) -> Res<Vec<String>> {
    let read = |f: &str| py::read(&root.join(f)).map(|t| code(&t));
    let lost = |what: &str| fail(format!("surface: {what} is not where xtask/src/surface.rs reads it"));
    let mut v = Vec::new();
    for l in read("src/format.rs")?.lines().filter(|l| l.starts_with("pub const") && l.contains("VERSION") && l.contains(": u16 = ")) {
        v.push(format!("file v{}", l.rsplit(' ').next().unwrap_or("").trim_end_matches(';')));
    }
    for f in ["src/lib.rs", "src/dict.rs", "src/deflate.rs", "src/jpeg.rs", "src/record.rs", "src/shape.rs"] {
        for l in read(f)?.lines().filter(|l| l.contains("const ") && l.contains(": &[u8; 8] = b\"GLYD")) {
            v.extend(literals(l).map(|m| format!("file {m}")));
        }
    }
    let save = read("glyd-gpu/src/save.rs")?;
    v.extend(literals(between(&save, "const FORMATS:", "];").ok_or_else(|| lost("the packs' FORMATS"))?).map(|f| format!("pack {f}")));
    let hb = read("glyd-engine/src/hb_pack.rs")?;
    v.extend(literals(between(&hb, "pub const FORMAT:", ";").ok_or_else(|| lost("the hummingbird pack's FORMAT"))?).map(|f| format!("pack {f}")));
    let codes = read("glyd-engine/src/cb_pack.rs")?;
    v.push(format!("pack {}", literals(&codes).find(|l| l.starts_with("glyd-x/") && l.len() == 8).ok_or_else(|| lost("the codes pack's format"))?));
    let kv = read("glyd-engine/src/server/kvfile.rs")?;
    let version = between(&kv, "pub const VERSION: u32 = ", ";").and_then(|l| l.rsplit(' ').next()).ok_or_else(|| lost("the KV file's VERSION"))?;
    v.push(format!("KV GLYDKV version {version}"));
    if v.iter().filter(|f| f.starts_with("file ")).count() < 5 {
        return Err(lost("the file codec's formats"));
    }
    Ok(v)
}

/// The whole surface of the tree at `root`.
fn surface(root: &Path) -> Res<Surface> {
    let mut s = Surface::new();
    commands(root, &mut s)?;
    let r = routes(root)?;
    let gone = undocumented(root, &r)?;
    if !gone.is_empty() {
        return Err(fail(format!("surface: docs/serve-api.md's table of endpoints names what no dispatcher takes: {}", gone.join(", "))));
    }
    r.into_iter().for_each(|r| add(&mut s, format!("route {r}"), ""));
    for h in ["glyd.h", "glyd_engine.h"] {
        header(&py::read(&root.join("include").join(h))?).into_iter().for_each(|(n, d)| add(&mut s, format!("c {h} {n}"), &d));
    }
    for (f, path) in [("glyd-engine/src/library.rs", "glyd_engine::library"), ("src/lib.rs", "glyd")] {
        rust(&py::read(&root.join(f))?, path).into_iter().for_each(|(n, d)| add(&mut s, format!("rust {n}"), &d));
    }
    formats(root)?.into_iter().for_each(|f| add(&mut s, format!("format {f}"), ""));
    for (k, _) in MARKS {
        let flag = k.strip_prefix("flag ");
        if !s.keys().any(|n| n == k || flag.is_some_and(|f| n.starts_with("flag ") && n.ends_with(&format!(" {f}")))) {
            return Err(fail(format!("surface: MARKS names {k:?}, which the program does not have")));
        }
    }
    for f in cmdtable::FLAGS.iter().chain(cmdtable::CMDS.iter().flat_map(|c| c.own)) {
        if let Mark::Deprecated(since) = mark(&format!("flag --{}", f.name)) {
            if !f.text.starts_with(&format!("deprecated since {since}")) {
                return Err(fail(format!("surface: --{}'s text in src/cmdtable.rs does not begin \"deprecated since {since}\"", f.name)));
            }
        }
    }
    Ok(s)
}

fn list(s: &Surface) -> String {
    s.iter().map(|(k, (shape, mark))| format!("{k}\t{shape}\t{mark}\n")).collect()
}

fn parse(text: &str) -> Surface {
    let row = |l: &str| {
        let mut p = l.split('\t');
        Some((p.next()?.to_string(), (p.next()?.to_string(), p.next()?.to_string())))
    };
    text.lines().filter(|l| !l.starts_with('#')).filter_map(row).collect()
}

// ---- the check against the last release ----

type Version = [u32; 3];

/// `0.46.0`, `v0.46.0`, `0.46.0-rc.1`: its three numbers.
fn version(s: &str) -> Option<Version> {
    let mut n = s.trim().trim_start_matches('v').split(['.', '-']).map(|p| p.parse().ok());
    Some([n.next()??, n.next()??, n.next()??])
}

/// Whether a value of the kind `new` takes everything that one of the kind `old` did.
fn widened(old: &str, new: &str) -> bool {
    old == new || matches!((old, new), ("integer", "number" | "time" | "text" | "list") | ("number" | "time" | "file" | "list", "text") | ("text", "list"))
}

/// What of the last release's surface `was` (of `released`) the tree's own `now` breaks. `ours`: the version the tree says: where it is still the last
/// release's, the tree is the next minor release at the earliest.
fn broken(was: &Surface, released: Version, now: &Surface, ours: Version) -> Vec<String> {
    let next = if ours > released { ours } else { [released[0], released[1] + 1, 0] };
    let mut v = Vec::new();
    for (k, (shape, m)) in was {
        let since = m.strip_prefix("deprecated ").and_then(version);
        if since.is_none() && m != "stable" {
            continue;
        }
        let here = now.get(k);
        let what = match here {
            None => "is gone",
            Some((s, _)) if !widened(shape, s) => "is changed",
            Some((_, m)) if m == "new" || m == "experimental" => "is no longer marked stable",
            Some((_, m)) => {
                // (said for the first time: by a release still to come)
                if since.is_none() && m.strip_prefix("deprecated ").and_then(version).is_some_and(|s| s <= released) {
                    v.push(format!("{k}: deprecated since a release that is out already, which did not say so"));
                }
                continue;
            }
        };
        // (two minor releases have said it, and this is another minor one; a format is read for good)
        let due = since.is_some_and(|s| next[2] == 0 && (next[0] > s[0] || (next[0] == s[0] && next[1] >= s[1] + 2)));
        if !due || k.starts_with("format ") {
            v.push(format!("{k}: {what}"));
        }
    }
    v
}

// ---- the page ----

const INTRO: &str = r#"<!-- Generated from the program's own definitions by `cargo xtask surface`: edit those (xtask/src/surface.rs says where each part is read, and holds the markings). -->

# What you can rely on

Glyd's releases are numbered 0.x. This page lists what a program, a script or a config file may build on, and how long it stays:

- **stable**: a patch release does not change it. A minor release does not take it away or change what it takes until two minor releases have called it
  deprecated.
- **new**: added a short while ago. It may still change in a minor release, whose notes say so.
- **experimental**: it may change or go in any release.
- **deprecated**: stable, and on its way out. The help and this page say since which release, and what to use.

[CONTRIBUTING.md](../CONTRIBUTING.md#what-a-release-may-change) has the whole rule. Every change is checked against the last release's list.

What is not listed may change in any release: the commands and flags of development builds, other variables, the words of messages, and the programs
`glyd-store`, `glyd-gpu` and `starlings`. A platform that the [README](../README.md) calls a preview stays one whatever is marked here.
"#;

fn page(root: &Path, s: &Surface) -> Res<String> {
    let marking = |k: &str| s.get(k).map_or("stable", |x| x.1.as_str()).to_string();
    let named = |prefix: &str| -> Vec<(String, String)> {
        s.iter().filter_map(|(k, (_, m))| Some((k.strip_prefix(prefix)?.to_string(), m.clone()))).collect::<Vec<_>>()
    };
    let mut p = String::from(INTRO);
    p += "\n## Commands\n\n`glyd help COMMAND` says what each does.\n\n| Command | Marking |\n| :--- | :--- |\n";
    for c in cmdtable::CMDS {
        p += &format!("| `glyd {}` | {} |\n", c.name, marking(&format!("command {}", c.name)));
    }
    p += "\nExit codes, all stable: ";
    p += &cmdtable::EXIT.iter().map(|(n, t)| format!("`{n}` {t}")).collect::<Vec<_>>().join("; ");
    p += ".\n\n## Flags, config keys and variables\n\nA flag's key in the [config file](config.md) and its variable are stable as the flag is. `model` in the Key column: a model's section takes the key too.\n\n";
    p += "| Flag | Commands | Key | Variable | Marking |\n| :--- | :--- | :--- | :--- | :--- |\n";
    let spelled = |f: &Flag| {
        let value = if f.value.is_empty() { String::new() } else { format!(" {}", f.value) };
        std::iter::once(&f.name).chain(f.also).map(|n| format!("`--{n}{value}`")).collect::<Vec<_>>().join(", ")
    };
    for f in cmdtable::FLAGS.iter().filter(|f| !f.dev) {
        let key = match f.scope {
            Scope::None => String::new(),
            Scope::Global => format!("`{}`", f.key()),
            Scope::Model => format!("`{}` (model)", f.key()),
        };
        let var = if set_elsewhere(f) { format!("`{}`", f.env()) } else { String::new() };
        p += &format!("| {} | {} | {key} | {var} | {} |\n", spelled(f), f.on.join(", "), marking(&format!("flag {} --{}", f.on[0], f.name)));
    }
    for c in cmdtable::CMDS {
        for f in c.own.iter().filter(|f| !f.dev) {
            p += &format!("| {} | {} | | | {} |\n", spelled(f), c.name, marking(&format!("flag {} --{}", c.name, f.name)));
        }
    }
    p += "\nKeys of the config file that are no flag:\n\n| Key | Section | Marking |\n| :--- | :--- | :--- |\n";
    for (section, keys) in [("global", cmdtable::GLOBAL_KEYS), ("model", cmdtable::MODEL_KEYS)] {
        for k in keys {
            p += &format!("| `{}` | {section} | {} |\n", k.name, marking(&format!("config {section} {}", k.name)));
        }
    }
    p += "\nVariables that are no flag's:\n\n| Variable | Marking |\n| :--- | :--- |\n";
    for v in variables() {
        p += &format!("| `{v}` | {} |\n", marking(&format!("variable {v}")));
    }
    p += "\nOptions of the file codec (`glyd [OPTIONS] FILE`):\n\n| Option | Marking |\n| :--- | :--- |\n";
    for (names, _) in codec(root)? {
        let said = names.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
        p += &format!("| {said} | {} |\n", marking(&format!("flag FILE {}", names[0])));
    }
    p += "\n## HTTP routes\n\n[The API reference](serve-api.md) has what each takes and answers. Within one contract, the `api` that `/version` says, a field may be added to an answer and none is taken away.\nThe gRPC services of `--grpc-port` are other projects' own, with their versions.\n";
    for (who, title) in [("serve", "`glyd serve`"), ("service", "`glyd service`, which passes a model's requests on to its server")] {
        p += &format!("\n{title}:\n\n| Route | Marking |\n| :--- | :--- |\n");
        let mut rows: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
        for (r, m) in named(&format!("route {who} ")) {
            let (method, path) = r.split_once(' ').unwrap_or(("", &r));
            rows.entry((path.to_string(), m)).or_default().push(method.to_string());
        }
        for ((path, m), methods) in rows {
            p += &format!("| `{} {path}` | {m} |\n", methods.join(", "));
        }
    }
    p += "\nThe routes of a managed platform (`/vertex`, `/v2/models/...`) are there where `--platform-routes` turns them on.\n";
    p += "\n## The C interface\n";
    for h in ["glyd.h", "glyd_engine.h"] {
        p += &format!("\n[`include/{h}`](../include/{h}):\n\n| Name | Marking |\n| :--- | :--- |\n");
        named(&format!("c {h} ")).iter().for_each(|(n, m)| p += &format!("| `{n}` | {m} |\n"));
    }
    p += "\n## The Rust interface\n\nThe module `glyd_engine::library` ([the page](library.md)), and what the root of the crate `glyd` has. The other public modules of both crates are the program's own.\n\n| Name | Marking |\n| :--- | :--- |\n";
    named("rust ").iter().for_each(|(n, m)| p += &format!("| `{n}` | {m} |\n"));
    p += "\n## Formats\n\n";
    p += FORMATS;
    p += "\n| Read by this release | Marking |\n| :--- | :--- |\n";
    named("format ").iter().for_each(|(n, m)| p += &format!("| {} | {m} |\n", n.split_once(' ').map_or(String::new(), |(k, n)| format!("{k}: `{n}`"))));
    Ok(p)
}

const FORMATS: &str = r#"- **Files** (`glyd FILE`): every release decodes what every earlier one wrote ([the formats](codec/spec.md)).
- **Packs** (a model saved at a level): `glyd-v1` to `glyd-v7` are read, and CI holds the tensors of one of each to the SHA-256 recorded with it
  (`tests/data/packs`). The engine runs a model from `glyd-v7`, `glyd-hbg/1` and `glyd-x/1`. It does not run a folder in `glyd-v1` to `glyd-v6`: pack the
  model again from its release. The copies in Glyd's own cache are made again by themselves.
- **KV files** (`glyd kv save`): `GLYDKV`, a version, a header and a SHA-256 ([the layout](serve-api.md#a-conversations-kv-blocks-in-a-file)). One version so far.
- An older release need not read what a newer one writes.
"#;

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    let check = match args {
        [] => false,
        [a] if a == "--check" => true,
        _ => return Err(usage("usage: cargo xtask surface [--check]")),
    };
    let s = surface(repo)?;
    let files = [(PAGE, page(repo, &s)?), (LIST, list(&s))];
    if !check {
        for (f, text) in &files {
            py::write(&repo.join(f), text)?;
            *out += &format!("wrote {f}\n");
        }
        return Ok(());
    }
    for (f, text) in &files {
        if py::read(&repo.join(f)).ok().as_ref() != Some(text) {
            return Err(fail(format!("{f} is not what the program gives: cargo xtask surface writes it")));
        }
    }
    let last = py::read(&repo.join(RELEASED))?;
    let released = last.lines().next().and_then(|l| version(l.strip_prefix("# ")?)).ok_or_else(|| fail(format!("{RELEASED}: no first line `# vX.Y.Z`")))?;
    let cargo = py::read(&repo.join("Cargo.toml"))?;
    let ours = cargo.lines().find_map(|l| version(l.strip_prefix("version = \"")?.trim_end_matches('"')));
    let bad = broken(&parse(&last), released, &s, ours.ok_or_else(|| fail("Cargo.toml: no version"))?);
    if !bad.is_empty() {
        return Err(fail(format!(
            "Stable in v{}.{}.{}, and broken here:\n  {}\nKeep it, and mark it deprecated first (MARKS in xtask/src/surface.rs; CONTRIBUTING.md, \"What a release may change\").",
            released[0],
            released[1],
            released[2],
            bad.join("\n  ")
        )));
    }
    *out += &format!("surface ok: {} names, nothing stable of v{}.{}.{} gone or changed\n", s.len(), released[0], released[1], released[2]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(rows: &[(&str, &str, &str)]) -> Surface {
        rows.iter().map(|(k, s, m)| (k.to_string(), (s.to_string(), m.to_string()))).collect()
    }

    /// A stable name that is gone or changed fails, but where two minor releases have called it deprecated and this is a minor one.
    #[test]
    fn a_stable_name_goes_by_the_rule_alone() {
        let r = [0, 45, 0];
        let was = of(&[("flag run --a", "integer", "stable"), ("flag run --b", "", "experimental"), ("route serve GET /n", "", "new")]);
        let says = |now: &[(&str, &str, &str)], ours| broken(&was, r, &of(now), ours);
        assert_eq!(says(&[], r), ["flag run --a: is gone"], "what was never stable may go");
        assert_eq!(says(&[("flag run --a", "switch", "stable")], r), ["flag run --a: is changed"]);
        assert_eq!(says(&[("flag run --a", "integer", "experimental")], r), ["flag run --a: is no longer marked stable"]);
        assert!(says(&[("flag run --a", "number", "stable"), ("flag run --c", "", "stable")], r).is_empty(), "wider, and one more");
        assert!(says(&[("flag run --a", "integer", "deprecated 0.46.0")], r).is_empty());
        assert_eq!(says(&[("flag run --a", "integer", "deprecated 0.45.0")], r).len(), 1, "v0.45.0 did not say it");

        let was = of(&[("c glyd.h f", "int f(void)", "deprecated 0.46.0"), ("format pack glyd-v1", "", "deprecated 0.46.0")]);
        let gone = |released, ours| broken(&was, released, &of(&[("format pack glyd-v1", "", "deprecated 0.46.0")]), ours).len();
        assert_eq!(gone([0, 46, 0], [0, 46, 0]), 1, "the next is 0.47.0: one release has said it");
        assert_eq!(gone([0, 47, 1], [0, 47, 1]), 0, "the next is 0.48.0");
        assert_eq!(gone([0, 48, 0], [0, 48, 1]), 1, "never in a patch");
        assert_eq!(broken(&was, [0, 60, 0], &of(&[]), [0, 60, 0]), ["format pack glyd-v1: is gone"], "a format is read for good");
    }

    #[test]
    fn a_header_is_read_whole() {
        let h = "/* c; */\n#ifndef X_H\n#define X_H\n#define X_OK 0 /* fine */\nextern \"C\" {\n#endif\ntypedef struct x x;\ntypedef struct y {\n  int a; /* b */\n} y;\n\
                 typedef int (*x_cb)(const y *p, void *u);\nint x_open(const char* m,\n    x **out);\n#ifdef __cplusplus\n}\n#endif\nvoid x_z(void);\n";
        let v = header(h);
        let names: Vec<&str> = v.iter().map(|x| x.0.as_str()).collect();
        assert_eq!(names, ["X_OK", "x", "y", "x_cb", "x_open", "x_z"]);
        assert_eq!((v[0].1.as_str(), v[4].1.as_str()), ("0", "int x_open(const char*m, x**out)"));
    }

    #[test]
    fn rust_declarations_are_read_with_their_owners() {
        let v = rust(
            "pub mod c;\npub use a::{B, C};\npub struct S {\n    pub x: u32,\n    y: u8,\n}\npub enum E {\n    One(u8),\n    Two,\n}\nimpl S {\n    pub fn go(\n        &self,\n        \
             n: u32,\n    ) -> u32 {\n        1\n    }\n    fn no(&self) {}\n}\nimpl Drop for S {\n    fn drop(&mut self) {}\n}\npub fn f() {}\n#[cfg(test)]\nmod tests {\npub fn t() {}\n}\n",
            "k",
        );
        let names: Vec<&str> = v.iter().map(|x| x.0.as_str()).collect();
        assert_eq!(names, ["k::B", "k::C", "k::S", "k::S.x", "k::E", "k::E::One", "k::E::Two", "k::S::go", "k::f"]);
        assert_eq!(v[7].1, "pub fn go(&self, n: u32) -> u32");
    }

    /// The parts of the surface are all read from this tree: one known name of each kind, and none of what is not a user's.
    #[test]
    fn every_part_is_read_from_the_tree() {
        let s = surface(&crate::repo()).unwrap();
        for k in [
            "command serve",
            "flag serve --ctx",
            "flag FILE --ultra",
            "variable GLYD_CONTEXT",
            "variable GLYD_CACHE",
            "config global context",
            "config model level",
            "exit 3",
            "route serve POST /invocations",
            "route serve GET /server_info",
            "route serve POST /v1/rerank",
            "route serve POST /inference/v1/generate",
            "route serve POST /v1/responses/ID/cancel",
            "route serve POST /v1/glyd/requests/ID/cancel",
            "route serve POST /api/chat",
            "route service DELETE /api/delete",
            "route service POST /v1/glyd/load",
            "c glyd.h glyd_compress",
            "c glyd_engine.h glyd_engine_open",
            "rust glyd_engine::library::Model::open",
            "rust glyd::compress",
            "format file v9",
            "format pack glyd-v1",
            "format pack glyd-hbg/1",
            "format KV GLYDKV version 1",
        ] {
            assert!(s.contains_key(k), "{k}");
        }
        assert!(!s.contains_key("route serve GET /v1/glyd/prof") && !s.contains_key("route service GET /api/delete"));
        assert_eq!((s["command cluster"].1.as_str(), s["flag fit --cluster"].1.as_str()), ("experimental", "experimental"));
        assert_eq!(parse(&list(&s)), s);
    }
}
