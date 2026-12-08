//! Model names, and `glyd pull`, `ls` and `rm` over the Hub cache.
//!
//! A model is a Hub id (`google/gemma-4-12B-it`), a directory, a GGUF file, or a short name from the manifest (models.json: versioned, in the repository and in the
//! program; `$GLYD_MODELS` or `<cache>/models.json` names another). The grammar of a short name is `NAME[:SIZE][:LEVEL]` (`gemma4`, `qwen3.8:27b`,
//! `gemma4:12b:wren`); a tag of letters only is a level (levels.rs), so `:27b` and `:35b-a3b` are sizes. NAME and SIZE are matched without case, and NAME without
//! its `-` and `_`. Where SIZE is left out, `run`, `serve`, `fit` and `pull` choose it by the plan for this computer (src/choose.rs); the manifest's default is the size where a command does not plan (`names`, `ls`, `rm`).
//!
//! The copies of a model are in the Hub's cache (hub.rs; `$HF_HUB_CACHE`) as huggingface_hub keeps them, so what another program (transformers, vLLM) downloaded is here too,
//! and in the engine's cache of packed copies (store.rs, `$GLYD_CACHE`): `glyd rm` takes a model out of both.

use crate::args::Args;
use crate::levels;
use crate::store;
use crate::ui;
use std::path::{Path, PathBuf};

/// The manifest's version this program reads.
pub const MANIFEST_VERSION: u64 = 1;

/// Models we test and show were released within the last six months (the owner's rule, 2026-11-20): the cutoff as of `today` (YYYY-MM-DD) is the same day six
/// months before (the month's last day where that month is shorter: 2026-08-31 gives 2026-02-28). It moves with the date: a family whose default was released
/// before it is `legacy` from that day (`Manifest::aged`), whatever the manifest says. An older model still resolves by name; no listing offers it first.
pub fn recent_cutoff(today: &str) -> String {
    let num = |r: std::ops::Range<usize>| today.get(r).and_then(|t| t.parse::<i64>().ok()).unwrap_or(1);
    let (y, m, d) = (num(0..4), num(5..7), num(8..10));
    let (y, m) = if m > 6 { (y, m - 6) } else { (y - 1, m + 6) };
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let last = match m {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    format!("{y:04}-{m:02}-{:02}", d.clamp(1, last))
}

/// The manifest as the repository holds it.
const EMBEDDED: &str = include_str!("../models.json");

#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub size: String,
    pub repo: String,
    pub default: bool,
    /// The Hub repo's creation date (YYYY-MM-DD), where the manifest says it.
    pub released: Option<String>,
    /// The published packs the model runs from where no level is asked (`"packs"`), where the manifest names them.
    pub packs: Option<Packs>,
}

/// The published packs of a model (`"packs": {"repo": "glyd/NAME-hummingbird", "level": "hummingbird", "modes": ["precise", "best", "fast"]}`): the Hub repo that
/// holds them, the level they are, and their modes, each a pack of its own in that repo; the first is the one a name with no mode takes. A mode is a tag on the
/// name as a level is (`qwen3.8-flash-next:fast`).
#[derive(Debug, Clone, PartialEq)]
pub struct Packs {
    pub repo: String,
    pub level: String,
    pub modes: Vec<String>,
}

impl Packs {
    fn parse(v: &serde_json::Value, of: &str) -> Result<Packs, String> {
        let repo =
            v.get("repo").and_then(|x| x.as_str()).filter(|r| store::looks_like_repo(r)).ok_or_else(|| format!("{of}: \"packs\" has no Hub id (\"repo\")"))?;
        let level =
            v.get("level").and_then(|x| x.as_str()).filter(|l| levels::by_name(l).is_some()).ok_or_else(|| format!("{of}: \"packs\" names no level"))?;
        let modes: Vec<String> =
            v.get("modes").and_then(|x| x.as_array()).map_or(Vec::new(), |a| a.iter().filter_map(|x| x.as_str()).map(str::to_string).collect());
        // (a mode is a tag: letters only, lowercase, and no level's name)
        if modes.is_empty() || modes.iter().any(|m| m.is_empty() || !m.bytes().all(|b| b.is_ascii_lowercase()) || levels::by_name(m).is_some()) {
            return Err(format!("{of}: the \"modes\" of \"packs\" are words of lowercase letters, none a level's name"));
        }
        Ok(Packs { repo: repo.to_string(), level: levels::current(level), modes })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Family {
    pub name: String,
    pub aliases: Vec<String>,
    /// An older family: it resolves by name, but names and listings do not offer it first.
    pub legacy: bool,
    pub models: Vec<Entry>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    /// The date the manifest was made (YYYY-MM-DD; empty where it says none): of two, the later one is the program's.
    pub updated: String,
    pub families: Vec<Family>,
}

fn is_date(d: &str) -> bool {
    d.len() == 10 && d.bytes().enumerate().all(|(i, b)| if i == 4 || i == 7 { b == b'-' } else { b.is_ascii_digit() })
}

/// Where a newer manifest is had from: the latest release of the repository carries models.json and its sha256 (release.yml).
pub const RELEASE_URL: &str = "https://github.com/surya-koritala/Glyd/releases/latest/download/models.json";

/// A name without case and without `-`, `_`, `.` and spaces: `Qwen-3.5`, `qwen3.5` and `qwen35` are one.
fn norm(s: &str) -> String {
    s.chars().filter(|c| !matches!(c, '-' | '_' | '.' | ' ')).flat_map(char::to_lowercase).collect()
}

impl Manifest {
    /// A manifest from its text: the version it must have, every family named once, every model of it with a size and a Hub id (ORG/NAME), one default and no size twice.
    pub fn parse(text: &str) -> Result<Manifest, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
        let version = v.get("version").and_then(|x| x.as_u64()).ok_or("no \"version\"")?;
        if version != MANIFEST_VERSION {
            return Err(format!("version {version}, and this program reads version {MANIFEST_VERSION}: update glyd"));
        }
        let mut families: Vec<Family> = Vec::new();
        for f in v.get("families").and_then(|x| x.as_array()).ok_or("no \"families\"")? {
            let name = f.get("name").and_then(|x| x.as_str()).filter(|n| !n.is_empty()).ok_or("a family has no \"name\"")?.to_string();
            let aliases: Vec<String> =
                f.get("aliases").and_then(|x| x.as_array()).map_or(Vec::new(), |a| a.iter().filter_map(|x| x.as_str()).map(str::to_string).collect());
            let mut models: Vec<Entry> = Vec::new();
            for m in f.get("models").and_then(|x| x.as_array()).ok_or_else(|| format!("{name}: no \"models\""))? {
                let size = m
                    .get("size")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.is_empty() && !s.contains(':'))
                    .ok_or_else(|| format!("{name}: a model has no \"size\""))?
                    .to_ascii_lowercase();
                let repo = m
                    .get("repo")
                    .and_then(|x| x.as_str())
                    .filter(|r| store::looks_like_repo(r))
                    .ok_or_else(|| format!("{name}:{size}: \"repo\" is not a Hub id (ORG/NAME)"))?
                    .to_string();
                if models.iter().any(|e| e.size == size) {
                    return Err(format!("{name}:{size} is there twice"));
                }
                let released = match m.get("released").and_then(|x| x.as_str()) {
                    None => None,
                    Some(d) if d.len() == 10 && d.bytes().enumerate().all(|(i, b)| if i == 4 || i == 7 { b == b'-' } else { b.is_ascii_digit() }) => {
                        Some(d.to_string())
                    }
                    Some(d) => return Err(format!("{name}:{size}: \"released\" {d} is not YYYY-MM-DD")),
                };
                // license, gated and measured: what the catalog says of an entry (docs/guide/src/catalog.md). A manifest from before them still parses; the repository's own is
                // checked to have them all (the test below). Where they are there they must be what they say.
                if m.get("license").is_some_and(|l| !l.as_str().is_some_and(|l| !l.is_empty())) {
                    return Err(format!("{name}:{size}: \"license\" is not a license name"));
                }
                match m.get("gated") {
                    None | Some(serde_json::Value::Bool(_)) => {}
                    Some(serde_json::Value::String(g)) if g == "auto" || g == "manual" => {}
                    Some(_) => return Err(format!("{name}:{size}: \"gated\" is true, false, \"auto\" or \"manual\"")),
                }
                match m.get("measured") {
                    None | Some(serde_json::Value::Null) => {}
                    Some(serde_json::Value::String(r)) if !r.is_empty() && !r.starts_with('/') && !r.contains("..") => {}
                    Some(_) => return Err(format!("{name}:{size}: \"measured\" is null or a path in the repository")),
                }
                let packs = m.get("packs").map(|p| Packs::parse(p, &format!("{name}:{size}"))).transpose()?;
                models.push(Entry { size, repo, default: m.get("default").and_then(|x| x.as_bool()).unwrap_or(false), released, packs });
            }
            if models.is_empty() || models.iter().filter(|e| e.default).count() != 1 {
                return Err(format!("{name}: it needs models, and exactly one of them \"default\""));
            }
            let fam = Family { name, aliases, legacy: f.get("legacy").and_then(|x| x.as_bool()).unwrap_or(false), models };
            for key in std::iter::once(&fam.name).chain(fam.aliases.iter()).map(|s| norm(s)) {
                if families.iter().any(|o| std::iter::once(&o.name).chain(o.aliases.iter()).any(|s| norm(s) == key)) || key.is_empty() {
                    return Err(format!("the name {key} is taken twice"));
                }
            }
            families.push(fam);
        }
        let updated = match v.get("updated").and_then(|x| x.as_str()) {
            None => String::new(),
            Some(d) if is_date(d) => d.to_string(),
            Some(d) => return Err(format!("\"updated\" {d} is not YYYY-MM-DD")),
        };
        Ok(Manifest { updated, families })
    }

    /// The manifest this program has: the file `$GLYD_MODELS` names; else the later of the program's own and the one `glyd names update` fetched (`<cache>/models.json`), so a new release's
    /// manifest is not hidden by an old fetched one. A file that is not a manifest is said and left.
    pub fn load() -> Manifest {
        Manifest::read().aged(&today())
    }

    /// The manifest as of `today`: each family whose default was released before `recent_cutoff(today)` is `legacy`, as are those the manifest marks so.
    /// A default with no release date is left as the manifest has it.
    pub fn aged(mut self, today: &str) -> Manifest {
        let cut = recent_cutoff(today);
        for f in &mut self.families {
            let released = f.models.iter().find(|e| e.default).and_then(|e| e.released.as_deref());
            f.legacy |= released.is_some_and(|r| r < cut.as_str());
        }
        self
    }

    /// `load` before the date is applied: the manifest's own marks.
    fn read() -> Manifest {
        if let Some(p) = std::env::var_os("GLYD_MODELS").filter(|v| !v.is_empty()).map(PathBuf::from) {
            match std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| Manifest::parse(&t)) {
                Ok(m) => return m,
                Err(e) => eprintln!("glyd: {} is not a model manifest ({e}): the one in this program is used", p.display()),
            }
        }
        let cached = store::cache_root().join("models.json");
        let text = cached.is_file().then(|| std::fs::read_to_string(&cached).map_err(|e| e.to_string())).transpose();
        match text {
            Ok(t) => Manifest::newest(EMBEDDED, t.as_deref(), &cached),
            Err(e) => {
                eprintln!("glyd: {}: {e}: the manifest in this program is used", cached.display());
                Manifest::newest(EMBEDDED, None, &cached)
            }
        }
    }

    /// The later of the program's manifest and a fetched one's text (the program's where they are of one date, or the fetched one is not a manifest, which is said).
    fn newest(embedded: &str, fetched: Option<&str>, from: &Path) -> Manifest {
        let own = Manifest::parse(embedded).expect("the manifest in the repository (glyd-engine/models.json) parses");
        match fetched.map(Manifest::parse) {
            Some(Ok(m)) if m.updated > own.updated => m,
            Some(Err(e)) => {
                eprintln!("glyd: {} is not a model manifest ({e}): the one in this program is used", from.display());
                own
            }
            _ => own,
        }
    }

    fn family(&self, name: &str) -> Option<&Family> {
        let key = norm(name);
        self.families.iter().find(|f| norm(&f.name) == key || f.aliases.iter().any(|a| norm(a) == key))
    }

    /// A family and one of its sizes written as one word (`qwen3.8-flash-next` for `qwen3.8:flash-next`), where exactly one model is named so.
    fn joined(&self, name: &str) -> Option<(&Family, &Entry)> {
        let key = norm(name);
        let mut found = self.families.iter().flat_map(|f| {
            let key = &key;
            f.models
                .iter()
                .filter(move |m| std::iter::once(&f.name).chain(f.aliases.iter()).any(|n| format!("{}{}", norm(n), norm(&m.size)) == *key))
                .map(move |m| (f, m))
        });
        let first = found.next()?;
        found.next().is_none().then_some(first)
    }

    /// The names a refusal offers: the families, each with its sizes.
    pub fn names(&self) -> String {
        let one = |f: &Family| format!("{} ({})", f.name, f.models.iter().map(|m| m.size.as_str()).collect::<Vec<_>>().join(", "));
        let recent: Vec<String> = self.families.iter().filter(|f| !f.legacy).map(one).collect();
        let older: Vec<&str> = self.families.iter().filter(|f| f.legacy).map(|f| f.name.as_str()).collect();
        if older.is_empty() {
            recent.join("; ")
        } else {
            format!("{}; older ones also resolve: {}", recent.join("; "), older.join(", "))
        }
    }

    /// The family that is the nearest to `name` where it is a slip of one letter (`gemma`, `qwem3`), for "did you mean".
    fn nearest(&self, name: &str) -> Option<&str> {
        let key = norm(name);
        if key.is_empty() {
            return None;
        }
        self.families.iter().map(|f| (edits(&norm(&f.name), &key), f)).filter(|(d, _)| *d <= 1).min_by_key(|(d, _)| *d).map(|(_, f)| f.name.as_str())
    }

    /// The short name of a Hub repo, where the manifest has it (`qwen3.5:9b`).
    pub fn name_of(&self, repo: &str) -> Option<String> {
        self.families.iter().find_map(|f| f.models.iter().find(|m| m.repo == repo).map(|m| format!("{}:{}", f.name, m.size)))
    }
}

/// The edit distance of two short words, capped at 2.
fn edits(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a.len().abs_diff(b.len()) > 1 {
        return 2;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i];
        for j in 1..=b.len() {
            cur.push((prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1])));
        }
        prev = cur;
    }
    prev[b.len()].min(2)
}

/// What a short name came to.
#[derive(Debug, PartialEq)]
pub struct Resolved {
    /// The model as the family and size name it (`qwen3.5:9b`).
    pub name: String,
    /// Its Hub repo (`Qwen/Qwen3.5-9B`).
    pub repo: String,
    /// The level the user tagged, lowercase.
    pub level: Option<String>,
    /// The family as the manifest names it (`qwen3.5`), and whether the size was given (`qwen3.5:9b`) or left to the family's default.
    pub family: String,
    pub size_given: bool,
    /// The mode of the model's published packs it runs from (`Packs`): the one tagged, else the first, where no other level is asked.
    pub mode: Option<String>,
}

impl Resolved {
    /// The model as the rest of the engine takes it: `Qwen/Qwen3.5-9B` or `Qwen/Qwen3.5-9B:linnet`.
    pub fn model(&self) -> String {
        match &self.level {
            Some(l) => format!("{}:{l}", self.repo),
            None => self.repo.clone(),
        }
    }
}

/// Whether `arg` is something other than a short name: a Hub id (it has a `/`), a path, a GGUF file, a Windows drive, or a file or directory here (`exists`).
fn is_location(arg: &str, exists: &dyn Fn(&str) -> bool) -> bool {
    arg.contains('/') || arg.contains('\\') || arg.starts_with(['.', '~']) || arg.to_ascii_lowercase().ends_with(".gguf") || exists(arg)
}

/// `arg` as a short name of the manifest: Ok(None) where it is not one (a Hub id, a path: the rest of the engine takes it as it is), Err where it looks like a name and is not in the
/// manifest, or its size or level is not.
pub fn resolve(arg: &str, m: &Manifest) -> Result<Option<Resolved>, String> {
    resolve_with(arg, m, &|p| Path::new(p).exists())
}

/// `resolve`, with what is a file or directory here given (a test's).
fn resolve_with(arg: &str, m: &Manifest, exists: &dyn Fn(&str) -> bool) -> Result<Option<Resolved>, String> {
    if is_location(arg, exists) {
        return Ok(None);
    }
    let (rest, tag) = levels::split_tag(arg);
    let mut parts = rest.splitn(2, ':');
    let (name, size) = (parts.next().unwrap_or(""), parts.next());
    // (a family and a size as one word, `qwen3.8-flash-next`: that model)
    let joined = if size.is_none() { m.joined(name).filter(|_| m.family(name).is_none()) } else { None };
    let Some(fam) = joined.map(|j| j.0).or_else(|| m.family(name)) else {
        // (a name that is no family: a word with no digit may be a directory that is not there, which the old answer said; one the manifest nearly has says so)
        let near = m.nearest(name).map(|n| format!(" Did you mean {n}?")).unwrap_or_default();
        return Err(format!(
            "{arg}: no such directory, no such model name, and not a Hub id (ORG/NAME).{near} The names: {}. A Hub id is ORG/NAME, as in google/gemma-4-12B-it.",
            m.names()
        ));
    };
    let entry = match size {
        None if joined.is_some() => joined.map(|j| j.1),
        None => fam.models.iter().find(|e| e.default),
        Some(s) => {
            let s = s.to_ascii_lowercase();
            let exact = fam.models.iter().find(|e| e.size == s);
            // (`35b` for `35b-a3b`, where only one size starts so)
            let by_prefix: Vec<&Entry> = fam.models.iter().filter(|e| e.size.starts_with(&format!("{s}-"))).collect();
            exact.or(if by_prefix.len() == 1 { Some(by_prefix[0]) } else { None })
        }
    };
    let Some(entry) = entry else {
        let sizes: Vec<&str> = fam.models.iter().map(|e| e.size.as_str()).collect();
        return Err(format!("{arg}: {} has no size {}. Its sizes: {}.", fam.name, size.unwrap_or(""), sizes.join(", ")));
    };
    // (a model with published packs: a mode of them is a tag as a level is; with no tag, or its packs' level, it runs from the first mode's)
    let packs = entry.packs.as_ref();
    let (level, mode) = match (&tag, packs) {
        (Some(t), Some(p)) if p.modes.contains(t) => (Some(p.level.clone()), Some(t.clone())),
        (Some(t), _) if levels::by_name(t).is_none() => {
            let modes = packs.map(|p| format!(" Its modes: {}.", p.modes.join(", "))).unwrap_or_default();
            return Err(format!("{arg}: :{t} is not a level. The levels: {}.{modes}", levels::names_now().join(", ")));
        }
        (Some(t), Some(p)) if levels::current(t) == p.level => (tag.clone(), p.modes.first().cloned()),
        (None, Some(p)) => (Some(p.level.clone()), p.modes.first().cloned()),
        _ => (tag.clone(), None),
    };
    Ok(Some(Resolved {
        name: format!("{}:{}", fam.name, entry.size),
        repo: entry.repo.clone(),
        level,
        family: fam.name.clone(),
        size_given: size.is_some() || joined.is_some(),
        mode,
    }))
}

/// The model word of a command's arguments made a Hub id where it is a short name (one line says which). Err: the refusal, for the caller to print; exit 1.
pub fn resolve_args(a: &mut Args) -> Result<(), String> {
    const TAKES_MODEL: [&str; 11] = ["run", "serve", "fetch", "pull", "prepare", "preflight", "supports", "costs", "fit", "verify", "rm"];
    if !a.pos.first().is_some_and(|c| TAKES_MODEL.contains(&c.as_str())) {
        return Ok(());
    }
    let Some(arg) = a.pos.get(1).cloned() else { return Ok(()) };
    // (`verify PATH` and `rm`'s Hub ids are taken as they are: only a name the manifest has changes)
    match resolve_refreshing(&arg) {
        Ok(Some(mut r)) => {
            // (`rm` and `supports` of a name with no tag are of the model, every level of it: its packs' level is what a command that loads it takes)
            if matches!(a.pos[0].as_str(), "rm" | "supports" | "verify") && levels::split_tag(&arg).1.is_none() {
                (r.level, r.mode) = (None, None);
            }
            // a family named with no size, for a command that plans: the size this computer takes (the largest that reaches the floors: src/choose.rs), said in a line
            if !r.size_given && matches!(a.pos[0].as_str(), "run" | "serve" | "fit" | "pull") {
                let m = Manifest::load();
                if let Some(fam) = m.family(&r.family).filter(|f| f.models.len() > 1) {
                    let (c, line) = crate::choose::choose(fam, r.level.as_deref(), a)?;
                    eprintln!("glyd: {line}");
                    let level = r.level.clone();
                    a.pos[1] = Resolved {
                        name: format!("{}:{}", fam.name, c.picked.size),
                        repo: c.picked.repo,
                        level,
                        family: r.family,
                        size_given: true,
                        mode: None,
                    }
                    .model();
                    return Ok(());
                }
            }
            // (a mode of its published packs is `--pack MODE` from here on, where the command line names no pack itself: src/plan.rs `codes_pack`)
            let mode = r.mode.as_deref().filter(|_| !a.has("pack"));
            eprintln!(
                "glyd: {arg} is {}{}{}",
                r.repo,
                r.level.as_deref().map(|l| format!(" at level {l}")).unwrap_or_default(),
                mode.map(|m| format!(", its {m} pack")).unwrap_or_default()
            );
            if let Some(m) = mode {
                a.flags.push(("pack".to_string(), Some(m.to_string())));
            }
            a.pos[1] = r.model();
            Ok(())
        }
        Ok(None) => Ok(()),
        // `verify` takes any file name and `rm` any Hub id: a word that is no name is left to them
        Err(_) if matches!(a.pos[0].as_str(), "verify") => Ok(()),
        Err(e) => Err(e),
    }
}

// ---- a manifest from the release ------------------------------------------------------------------------------------------------------------------------------

/// What `glyd names update` found.
#[derive(Debug, PartialEq)]
pub enum Refreshed {
    /// A newer manifest was fetched and kept: the date it replaced and its own.
    Updated {
        from: String,
        to: String,
    },
    UpToDate,
}

/// The newest manifest of the release, checked against the sha256 the release lists, kept in `dest` where it is later than `have` (the one in use). `fetch` gets a URL's bytes (a test's is a table).
pub fn refresh_with(fetch: &dyn Fn(&str) -> Result<Vec<u8>, String>, url: &str, dest: &Path, have: &str) -> Result<Refreshed, String> {
    refresh_on(fetch, url, dest, have, &today())
}

/// The date today (UTC) as YYYY-MM-DD.
pub fn today() -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86_400) as i64;
    // (civil date from days since 1970-01-01: Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}-{:02}-{:02}", yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// `refresh_with` as of `today`: a manifest dated after tomorrow is not kept (a date far ahead would keep every later manifest out).
fn refresh_on(fetch: &dyn Fn(&str) -> Result<Vec<u8>, String>, url: &str, dest: &Path, have: &str, today: &str) -> Result<Refreshed, String> {
    let body = fetch(url).map_err(|e| format!("{url}: {e}"))?;
    let sums = fetch(&format!("{url}.sha256")).map_err(|e| format!("{url}.sha256: {e}"))?;
    let want = String::from_utf8_lossy(&sums).split_whitespace().next().unwrap_or("").to_ascii_lowercase();
    let got = {
        use sha2::{Digest, Sha256};
        Sha256::digest(&body).iter().map(|b| format!("{b:02x}")).collect::<String>()
    };
    if want != got {
        return Err(format!("the manifest's sha256 is {got}, and the release lists {}: not kept", if want.is_empty() { "none" } else { &want }));
    }
    let text = String::from_utf8(body).map_err(|_| "the manifest is not text".to_string())?;
    let m = Manifest::parse(&text)?;
    if m.updated.as_str() > next_day(today).as_str() {
        return Err(format!("the manifest is dated {}, which is after {today}: not kept", m.updated));
    }
    if m.updated.as_str() <= have {
        return Ok(Refreshed::UpToDate);
    }
    if let Some(d) = dest.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let tmp = dest.with_extension("json.part");
    std::fs::write(&tmp, &text).and_then(|_| std::fs::rename(&tmp, dest)).map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(Refreshed::Updated { from: have.to_string(), to: m.updated })
}

/// The day after `d` (YYYY-MM-DD), to the day count of a month's longest (a day past the end of a month is the 1st of the next: the comparison is by text).
fn next_day(d: &str) -> String {
    let parts: Vec<u32> = d.split('-').filter_map(|p| p.parse().ok()).collect();
    let [y, m, day] = parts[..] else { return d.to_string() };
    let dim = match m {
        2 if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if day < dim {
        format!("{y:04}-{m:02}-{:02}", day + 1)
    } else if m < 12 {
        format!("{y:04}-{:02}-01", m + 1)
    } else {
        format!("{:04}-01-01", y + 1)
    }
}

/// One GET over HTTPS (redirects followed: a release's download is one), the body to a megabyte; through the proxy and with the certificate authorities of src/net.rs.
fn http_get(url: &str) -> Result<Vec<u8>, String> {
    let client =
        crate::net::Client::new(|b| b.timeout_connect(Some(std::time::Duration::from_secs(10))).timeout_global(Some(std::time::Duration::from_secs(30))));
    let via = crate::net::route(url)?;
    let resp = client.agent(via.as_ref()).get(url).call().map_err(|e| match e {
        ureq::Error::StatusCode(404) => "not found (the latest release carries no manifest yet)".to_string(),
        e => crate::net::why(&e, url, via.as_ref()),
    })?;
    resp.into_body().with_config().limit(1 << 20).read_to_vec().map_err(|e| e.to_string())
}

/// The manifest of the latest release fetched into the cache (`glyd names update`).
pub fn refresh() -> Result<Refreshed, String> {
    if let Some(by) = crate::net::offline() {
        return Err(format!("offline ({by}): nothing is fetched"));
    }
    refresh_with(&http_get, RELEASE_URL, &store::cache_root().join("models.json"), &Manifest::load().updated)
}

/// Whether a refresh may be tried now for a name that is not in the manifest: not offline, not switched off (GLYD_NO_REFRESH), and not tried in the last day (`stamp`: the text of the
/// file that holds the seconds of the last try).
pub fn refresh_due(stamp: Option<&str>, now: u64, off: bool) -> bool {
    !off && stamp.and_then(|s| s.trim().parse::<u64>().ok()).is_none_or(|t| now.saturating_sub(t) >= 86_400)
}

/// `resolve`, and where the name is not known, once a day the release's newer manifest is fetched and the name tried again (a model released after this program was built).
fn resolve_refreshing(arg: &str) -> Result<Option<Resolved>, String> {
    match resolve(arg, &Manifest::load()) {
        Err(first) => {
            let stamp_path = store::cache_root().join("models.refreshed");
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let off = std::env::var_os("GLYD_NO_REFRESH").is_some_and(|v| !v.is_empty()) || crate::hub::offline();
            if !refresh_due(std::fs::read_to_string(&stamp_path).ok().as_deref(), now, off) {
                return Err(first);
            }
            if let Some(d) = stamp_path.parent() {
                let _ = std::fs::create_dir_all(d);
            }
            let _ = std::fs::write(&stamp_path, now.to_string()); // (tried, hit or miss: not again for a day)
            match refresh() {
                Ok(Refreshed::Updated { to, .. }) => {
                    eprintln!("glyd: the name is not known here: fetched the release's newer model names ({to})");
                    resolve(arg, &Manifest::load())
                }
                _ => Err(first),
            }
        }
        ok => ok,
    }
}

/// `glyd names [update] [--json]`: the names the manifest has, with their repos and release dates and where the manifest is from; `update` fetches the latest release's.
pub fn names_cmd(a: &Args) -> i32 {
    if a.pos.get(1).map(String::as_str) == Some("update") {
        return match refresh() {
            Ok(Refreshed::Updated { from, to }) => {
                println!(
                    "Model names updated: {} -> {to} ({})",
                    if from.is_empty() { "built in".to_string() } else { from },
                    store::cache_root().join("models.json").display()
                );
                0
            }
            Ok(Refreshed::UpToDate) => {
                println!("The model names are up to date ({})", Manifest::load().updated);
                0
            }
            Err(e) => {
                eprintln!("glyd names update: {e}");
                1
            }
        };
    }
    if let Some(w) = a.pos.get(1) {
        eprintln!("glyd names: {w}: no such word (update fetches the latest release's names)");
        return 1;
    }
    let m = Manifest::load();
    if a.has("json") {
        let fams: Vec<serde_json::Value> = m
            .families
            .iter()
            .map(|f| {
                let models: Vec<serde_json::Value> =
                    f.models.iter().map(|e| serde_json::json!({"size": e.size, "repo": e.repo, "default": e.default, "released": e.released})).collect();
                serde_json::json!({"name": f.name, "aliases": f.aliases, "legacy": f.legacy, "models": models})
            })
            .collect();
        println!("{}", serde_json::json!({"version": MANIFEST_VERSION, "updated": m.updated, "families": fams}));
        return 0;
    }
    println!("{:<26} {:<12} REPO", "NAME", "RELEASED");
    for f in m.families.iter().filter(|f| !f.legacy).chain(m.families.iter().filter(|f| f.legacy)) {
        for e in &f.models {
            let n = format!("{}:{}{}", f.name, e.size, if e.default { " *" } else { "" });
            println!("{n:<26} {:<12} {}{}", e.released.as_deref().unwrap_or("-"), e.repo, if f.legacy { "  (older)" } else { "" });
        }
    }
    println!(
        "\n* is the default of a name with no size. Manifest of {} (glyd names update fetches the latest release's).",
        if m.updated.is_empty() { "no date" } else { &m.updated }
    );
    0
}

// ---- what is in the cache ------------------------------------------------------------------------------------------------------------------------------------

/// A model's copy in the Hub's cache.
#[derive(Debug, PartialEq)]
pub struct Local {
    pub repo: String,
    /// The bytes its files take.
    pub bytes: u64,
    /// The level its repo is (`glyd/Qwen3.5-9B-linnet`: linnet); penguin for a release's own weights (lossless: what the first run packs).
    pub level: String,
    /// The short name of the manifest, where the repo is one of its.
    pub name: Option<String>,
}

/// The size of a directory's files, symlinks not followed (the Hub's cache links its snapshots to its blobs: the blobs are counted once, in blobs/).
fn dir_bytes(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    rd.flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_bytes(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map_or(0, |m| m.len()),
            _ => 0,
        })
        .sum()
}

/// The repo a Hub cache directory is of (`models--Qwen--Qwen3.5-9B`: Qwen/Qwen3.5-9B); None for a dataset's or a stray.
fn repo_of_dir(name: &str) -> Option<String> {
    let rest = name.strip_prefix("models--")?;
    let (org, model) = rest.split_once("--")?;
    (!org.is_empty() && !model.is_empty()).then(|| format!("{org}/{model}"))
}

fn dir_of_repo(repo: &str) -> String {
    format!("models--{}", repo.replace('/', "--"))
}

/// A repo's level, and the manifest name of the model it is a copy of (a pre-packed repo is its model's, at its level).
fn describe(repo: &str, m: &Manifest) -> (String, Option<String>) {
    if let Some(l) = levels::repo_level(repo) {
        let level = levels::name_of(l).to_string();
        for f in &m.families {
            for e in &f.models {
                if levels::packed_repo(&e.repo, &level) == repo {
                    return (level, Some(format!("{}:{}", f.name, e.size)));
                }
            }
        }
        return (level, None);
    }
    ("penguin".to_string(), m.name_of(repo))
}

/// The models in the Hub's cache `cache`, the least repo first.
pub fn scan(cache: &Path, m: &Manifest) -> Vec<Local> {
    let Ok(rd) = std::fs::read_dir(cache) else { return Vec::new() };
    let mut out: Vec<Local> = rd
        .flatten()
        .filter_map(|e| {
            let repo = repo_of_dir(&e.file_name().to_string_lossy())?;
            // (a snapshot with nothing in it: a download that stopped before its first file; the files of the cache's shared blob store its links name, counted
            // as its own)
            let bytes = dir_bytes(&e.path().join("blobs")) + shared_blobs(&e.path(), cache).iter().map(|(_, n)| n).sum::<u64>();
            let (level, name) = describe(&repo, m);
            let level = gguf_level(&e.path()).unwrap_or(level);
            Some(Local { repo, bytes, level, name })
        })
        .collect();
    out.sort_by(|a, b| a.repo.to_ascii_lowercase().cmp(&b.repo.to_ascii_lowercase()));
    out
}

/// What `ls` says in place of a level of a Hub cache directory `dir` that holds GGUF files and no config.json: `gguf` and the files' quantizations as
/// their names say them (`gguf q4_k_m,q8_0`: a quantized file's weights are the file's, not the release's). None for another repo.
fn gguf_level(dir: &Path) -> Option<String> {
    let mut quants: Vec<String> = Vec::new();
    let mut any = false;
    for snap in std::fs::read_dir(dir.join("snapshots")).ok()?.flatten() {
        if snap.path().join("config.json").exists() {
            return None;
        }
        for f in std::fs::read_dir(snap.path()).into_iter().flatten().flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            if name.ends_with(".gguf") && !name.starts_with("mmproj") {
                any = true;
                quants.extend(crate::gguf::quant_of(&name).filter(|q| !quants.contains(q)));
            }
        }
    }
    quants.sort();
    any.then(|| if quants.is_empty() { "gguf".to_string() } else { format!("gguf {}", quants.join(",")) })
}

/// Whether `dir` (a name in the cache of packed copies) is the packed copy of `repo`: `ORG--NAME`, the revision's first eight characters where it has one, and the layout
/// (store::packed_name).
pub fn is_packed_of(dir: &str, repo: &str) -> bool {
    let Some(rest) = dir.strip_prefix(&format!("{}-", repo.replace('/', "--"))) else { return false };
    let layout = |w: &str| w == "a" || levels::layout_of(w).is_some();
    match rest.split_once('-') {
        Some((rev, lay)) if rev.len() == 8 && rev.bytes().all(|b| b.is_ascii_hexdigit()) => layout(lay),
        _ => layout(rest),
    }
}

/// The packed copies in `root` of `repo`, with their sizes.
pub fn packed_of(root: &Path, repo: &str) -> Vec<(PathBuf, u64)> {
    let Ok(rd) = std::fs::read_dir(root) else { return Vec::new() };
    rd.flatten().filter(|e| is_packed_of(&e.file_name().to_string_lossy(), repo)).map(|e| (e.path(), dir_bytes(&e.path()))).collect()
}

/// The files of the Hub cache `cache`'s shared blob store (`cache/blobs/XX/HASH`: a recent `huggingface_hub` keeps a file's bytes there once, and a
/// repo's own `blobs/` links to them) that the links in the repo directory `dir` name, each once, with their sizes. None for a repo whose blobs are
/// its own files.
fn shared_blobs(dir: &Path, cache: &Path) -> Vec<(PathBuf, u64)> {
    let Ok(store) = std::fs::canonicalize(cache.join("blobs")) else { return Vec::new() };
    let mut out: Vec<(PathBuf, u64)> = Vec::new();
    links_into(dir, &store, &mut out);
    out
}

/// The targets in `store` of the links under `dir` (its directories walked, a link to a directory not followed), each once, with their sizes.
fn links_into(dir: &Path, store: &Path, out: &mut Vec<(PathBuf, u64)>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        match e.file_type() {
            Ok(t) if t.is_dir() => links_into(&e.path(), store, out),
            Ok(t) if t.is_symlink() => {
                let Ok(target) = std::fs::canonicalize(e.path()) else { continue };
                if target.starts_with(store) && !out.iter().any(|(p, _)| p == &target) {
                    if let Some(m) = std::fs::metadata(&target).ok().filter(|m| m.is_file()) {
                        out.push((target, m.len()));
                    }
                }
            }
            _ => {}
        }
    }
}

/// The files of the shared blob store in `blobs` that a removed repo named, taken out where no other directory of the Hub's cache `cache` has a link to
/// them (a directory of the store left empty goes too). The bytes taken out, and the count and bytes of those left because another repo names them.
fn drop_shared(cache: &Path, blobs: &[(PathBuf, u64)]) -> (u64, (usize, u64)) {
    let Ok(store) = std::fs::canonicalize(cache.join("blobs")) else { return (0, (0, 0)) };
    let mut named: Vec<(PathBuf, u64)> = Vec::new();
    for e in std::fs::read_dir(cache).into_iter().flatten().flatten() {
        if e.file_name() != "blobs" && e.file_type().is_ok_and(|t| t.is_dir()) {
            links_into(&e.path(), &store, &mut named);
        }
    }
    let (mut freed, mut left) = (0u64, (0usize, 0u64));
    for (p, n) in blobs {
        if !p.starts_with(&store) {
            continue;
        }
        if named.iter().any(|(q, _)| q == p) {
            left = (left.0 + 1, left.1 + n);
        } else if std::fs::remove_file(p).is_ok() {
            freed += n;
            // (its directory of the store, `blobs/34/`, where it is empty now)
            if let Some(d) = p.parent().filter(|d| *d != store) {
                let _ = std::fs::remove_dir(d);
            }
        }
    }
    (freed, left)
}

/// The GGUF files of a Hub cache's repo directory `dir` (its snapshots, their folders too): each file's name and size, and a split's as `gguf::materialize`
/// records it (`PREFIX.gguf (N parts)`, the parts' sizes added up) where all its parts are there.
fn gguf_files(dir: &Path) -> Vec<(String, u64)> {
    fn walk(d: &Path, out: &mut Vec<(PathBuf, u64)>) {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) {
                // (a link to the blob: its size is the blob's)
                if let Some(m) = std::fs::metadata(&p).ok().filter(|m| m.is_file()) {
                    out.push((p, m.len()));
                }
            }
        }
    }
    let mut found = Vec::new();
    walk(&dir.join("snapshots"), &mut found);
    let mut out: Vec<(String, u64)> = Vec::new();
    for (p, n) in &found {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let one = match crate::gguf::split_of(&name) {
            Some((prefix, _, m)) => {
                let parts: Option<u64> = (1..=m)
                    .map(|k| {
                        found
                            .iter()
                            .find(|(q, _)| {
                                q.parent() == p.parent() && q.file_name().is_some_and(|f| f.to_string_lossy() == crate::gguf::split_name(prefix, k, m))
                            })
                            .map(|(_, n)| *n)
                    })
                    .sum();
                parts.map(|total| (format!("{prefix}.gguf ({m} parts)"), total))
            }
            None => Some((name, *n)),
        };
        if let Some(one) = one.filter(|o| !out.contains(o)) {
            out.push(one);
        }
    }
    out
}

/// The copies `gguf::materialize` decoded under `root` (`store::cache_root`: `gguf/STEM-KEY`) whose `gguf-source.json` names one of `files` (a file's
/// name and size, as `gguf_files` gives them), with their sizes.
fn gguf_copies(root: &Path, files: &[(String, u64)]) -> Vec<(PathBuf, u64)> {
    if files.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for e in std::fs::read_dir(root.join("gguf")).into_iter().flatten().flatten() {
        if e.file_name().to_string_lossy().starts_with('.') || !e.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let Some(v) = std::fs::read_to_string(e.path().join("gguf-source.json")).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) else {
            continue;
        };
        let (file, size) = (v["file"].as_str().unwrap_or_default(), v["size"].as_u64().unwrap_or(u64::MAX));
        if files.iter().any(|(f, n)| f == file && *n == size) {
            out.push((e.path(), dir_bytes(&e.path())));
        }
    }
    out
}

/// The copies decoded from repo `repo`'s files (`dir`: its directory in the Hub's cache, read while it is there) under the engine's cache `root`
/// (`store::cache_root`), with their sizes: a quantized checkpoint's 16-bit copies (`quantized/models--ORG--NAME/KEY`: `quantized::materialize`), and
/// the copies of its GGUF files (`gguf/STEM-KEY`: `gguf::materialize`), each found by the name and size of the file its `gguf-source.json` names.
pub fn decoded_copies(dir: &Path, repo: &str, root: &Path) -> Vec<(PathBuf, u64)> {
    let mut out: Vec<(PathBuf, u64)> = std::fs::read_dir(root.join("quantized").join(dir_of_repo(repo)))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.') && e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| (e.path(), dir_bytes(&e.path())))
        .collect();
    out.extend(gguf_copies(root, &gguf_files(dir)));
    out.sort();
    out
}

/// The packed copies made of a decoded copy `copy` (`store::packed_name` of a directory: its folder's name and its own, `gguf--STEM-KEY-mma`,
/// `models--ORG--NAME--KEY-mma`).
fn packs_of_copy(packed_root: &Path, copy: &Path) -> Vec<(PathBuf, u64)> {
    let name = |p: Option<&Path>| p.and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    packed_of(packed_root, &format!("{}/{}", name(copy.parent()), name(Some(copy))))
}

/// A decoded copy's place in the engine's cache `root`, as `ls` and `rm` name it (`gguf/STEM-KEY`).
fn copy_name(root: &Path, copy: &Path) -> String {
    copy.strip_prefix(root).unwrap_or(copy).to_string_lossy().replace('\\', "/")
}

/// Every copy decoded under `root` (`gguf/*`, `quantized/*/*`), with its size: what `ls` totals where no repo of the Hub's cache claims it.
fn all_copies(root: &Path) -> Vec<(PathBuf, u64)> {
    let dirs = |d: &Path| -> Vec<PathBuf> {
        std::fs::read_dir(d)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| !e.file_name().to_string_lossy().starts_with('.') && e.file_type().is_ok_and(|t| t.is_dir()))
            .map(|e| e.path())
            .collect()
    };
    let mut out: Vec<PathBuf> = dirs(&root.join("gguf"));
    // (a repo's copies are in a folder of its own, `models--ORG--NAME/KEY`; a directory's, `NAME-KEY`, are not)
    for q in dirs(&root.join("quantized")) {
        if q.file_name().is_some_and(|n| n.to_string_lossy().starts_with("models--")) {
            out.extend(dirs(&q));
        } else {
            out.push(q);
        }
    }
    out.into_iter().map(|p| (p.clone(), dir_bytes(&p))).collect()
}

// ---- the commands --------------------------------------------------------------------------------------------------------------------------------------------

/// Bytes as a person reads a size on disk: GiB from one GiB, else MiB.
fn size(n: u64) -> String {
    if n >= 1 << 30 {
        ui::gib(n)
    } else {
        format!("{:.1} MiB", n as f64 / (1u64 << 20) as f64)
    }
}

fn json_str(s: &str) -> String {
    serde_json::Value::String(s.to_string()).to_string()
}

/// `glyd ls [--all] [--json]`: the models downloaded (name, level, size on disk, repo), and the packed copies made for this GPU; `--all` adds the names the manifest has that are not downloaded.
pub fn ls(a: &Args) -> i32 {
    ls_in(a, &Manifest::load(), &crate::hub::hub_cache(), &store::packed_root())
}

/// `ls` over the Hub's cache `cache` and the packed copies in `packed` (the copies decoded from GGUF files and quantized checkpoints are beside them, in
/// the engine's cache: `store::cache_root`).
fn ls_in(a: &Args, m: &Manifest, cache: &Path, packed: &Path) -> i32 {
    let (m, cache, packed) = (m, cache.to_path_buf(), packed.to_path_buf());
    let local = scan(&cache, m);
    // (each model's decoded copies, under it; those no model here claims, totalled)
    let root = packed.parent().unwrap_or(&packed).to_path_buf();
    let copies: Vec<Vec<(PathBuf, u64)>> = local.iter().map(|l| decoded_copies(&cache.join(dir_of_repo(&l.repo)), &l.repo, &root)).collect();
    let unclaimed: u64 = all_copies(&root).iter().filter(|(p, _)| !copies.iter().flatten().any(|(q, _)| q == p)).map(|(_, n)| n).sum();
    let variants = crate::variant::list_in(&crate::variant::dir(), m);
    let packed_bytes: u64 = std::fs::read_dir(&packed)
        .map_or(0, |rd| rd.flatten().filter(|e| !e.file_name().to_string_lossy().starts_with('.')).map(|e| dir_bytes(&e.path())).sum());
    let missing: Vec<(String, String)> = if a.has("all") {
        m.families
            .iter()
            .filter(|f| !f.legacy)
            .flat_map(|f| f.models.iter().map(move |e| (format!("{}:{}", f.name, e.size), e.repo.clone())))
            .filter(|(_, r)| !local.iter().any(|l| &l.repo == r))
            .collect()
    } else {
        Vec::new()
    };
    if a.has("json") {
        let mut items: Vec<String> = local
            .iter()
            .zip(&copies)
            .map(|(l, c)| {
                let c: Vec<String> = c.iter().map(|(p, n)| format!("{{\"dir\":{},\"bytes\":{n}}}", json_str(&p.to_string_lossy()))).collect();
                format!(
                    "{{\"name\":{},\"repo\":{},\"level\":{},\"bytes\":{},\"downloaded\":true,\"decoded_copies\":[{}]}}",
                    l.name.as_deref().map_or("null".into(), json_str),
                    json_str(&l.repo),
                    json_str(&l.level),
                    l.bytes,
                    c.join(",")
                )
            })
            .collect();
        items.extend(
            missing
                .iter()
                .map(|(n, r)| format!("{{\"name\":{},\"repo\":{},\"level\":\"penguin\",\"bytes\":0,\"downloaded\":false}}", json_str(n), json_str(r))),
        );
        // (a variant: a name over a model, with no weights of its own)
        items.extend(variants.iter().map(|v| format!("{{\"name\":{},\"variant\":true,\"from\":{},\"bytes\":0}}", json_str(&v.name), json_str(&v.from))));
        println!(
            "{{\"models\":[{}],\"packed_bytes\":{packed_bytes},\"unclaimed_decoded_bytes\":{unclaimed},\"cache\":{},\"packed\":{}}}",
            items.join(","),
            json_str(&cache.to_string_lossy()),
            json_str(&packed.to_string_lossy())
        );
        return 0;
    }
    if !variants.is_empty() {
        let w = variants.iter().map(|v| v.name.len()).max().unwrap_or(4).max(4);
        println!("{:<w$}  VARIANT OF", "VARIANT");
        for v in &variants {
            println!("{:<w$}  {}", v.name, v.from);
        }
        println!();
    }
    // (what the engine's cache holds besides: the packed copies, and decoded copies no model here claims)
    let rest = || {
        if packed_bytes > 0 {
            println!("\nPacked for this GPU: {} in {}", size(packed_bytes), packed.display());
        }
        if unclaimed > 0 {
            println!("Decoded copies of models not in the Hub's cache: {} in {} (its gguf and quantized folders)", size(unclaimed), root.display());
        }
    };
    if local.is_empty() && missing.is_empty() {
        println!("No models downloaded ({}). glyd pull NAME downloads one (glyd ls --all: the names).", cache.display());
        rest();
        return 0;
    }
    let w = local.iter().map(|l| l.name.as_deref().unwrap_or("-").len()).chain(missing.iter().map(|(n, _)| n.len())).max().unwrap_or(4).max(4);
    println!("{:<w$}  {:<11}  {:>10}  REPO", "NAME", "LEVEL", "SIZE");
    for (l, c) in local.iter().zip(&copies) {
        println!("{:<w$}  {:<11}  {:>10}  {}", l.name.as_deref().unwrap_or("-"), l.level, size(l.bytes), l.repo);
        // (a 16-bit copy decoded from its GGUF file or its quantized weights, which a run reads: by its place in the engine's cache)
        for (p, n) in c {
            println!("{:<w$}  {:<11}  {:>10}    {}", "", "decoded", size(*n), copy_name(&root, p));
        }
    }
    for (n, r) in &missing {
        println!("{:<w$}  {:<11}  {:>10}  {r}", n, "-", "not pulled");
    }
    rest();
    0
}

/// `glyd pull NAME[:LEVEL]`: the model downloaded into the Hub's cache (the level's pre-packed repo where there is one; where there is none the release's own weights, which the first run packs).
pub fn pull(a: &Args) -> i32 {
    let Ok(arg) = a.need(1, "MODEL") else { return 1 };
    // (a short name was made a Hub id by resolve_args; a tag on it is the level)
    let (repo, tag) = levels::split_tag(arg);
    let level = tag.as_deref().and_then(levels::by_name).filter(|l| l.layout.is_some());
    let mut b = a.clone();
    // (a mode of the model's published packs, `glyd pull qwen3.8-flash-next:fast`: the weights outside the experts and that mode's pack, nothing else)
    if let Some(mode) = crate::plan::sizing::mode_asked(a).filter(|_| level.is_some_and(|l| l.name == "hummingbird")) {
        let ui = std::cell::RefCell::new(ui::Ui::new());
        return match crate::cli::fetch_published(repo, mode, &ui) {
            Ok(()) if crate::plan::sizing::published_pack(repo, mode).is_some() => 0,
            Ok(()) => {
                eprintln!("glyd: {} has no {} pack to download", levels::packed_repo(repo, "hummingbird"), mode.name());
                1
            }
            Err(r) => {
                eprintln!("glyd: {}{}", r.what, if r.fix.is_empty() { String::new() } else { format!(". {}", r.fix) });
                1
            }
        };
    }
    if let Some(l) = level {
        let packed = levels::packed_repo(repo, l.name);
        let ui = std::cell::RefCell::new(ui::Ui::new());
        let has = matches!(store::hub_plan_packed(&packed, l.name, &ui), Ok(Some(_)));
        if !has {
            eprintln!("glyd: no pre-packed {} download of {repo}: downloading its own weights, which the first run packs at that level.", l.name);
            b.pos[1] = repo.to_string();
        }
    }
    crate::cli::fetch(&b)
}

/// `glyd rm NAME[:LEVEL] | ORG/NAME`: the model's copies out of the Hub's cache and the packed copies made from them. A name with no level takes every level of the model.
pub fn rm(a: &Args) -> i32 {
    rm_in(a, &Manifest::load(), &crate::hub::hub_cache(), &store::packed_root())
}

/// `rm` over the Hub's cache `cache` and the packed copies in `packed_root`.
fn rm_in(a: &Args, m: &Manifest, cache: &Path, packed_root: &Path) -> i32 {
    let Ok(arg) = a.need(1, "MODEL") else { return 1 };
    match remove_in(arg, m, cache, packed_root) {
        Ok(gone) => {
            for g in &gone {
                match (&g.packed, &g.decoded) {
                    (Some(dir), _) => println!("Removed the packed copy {dir} ({})", size(g.bytes)),
                    (None, Some(dir)) => println!("Removed the decoded copy {dir} ({})", size(g.bytes)),
                    (None, None) => println!("Removed {} ({})", g.repo, size(g.bytes)),
                }
                if g.shared_left.0 > 0 {
                    println!(
                        "Left {} file{} of the Hub cache's shared blob store ({}): another repo links to {} too",
                        g.shared_left.0,
                        if g.shared_left.0 == 1 { "" } else { "s" },
                        size(g.shared_left.1),
                        if g.shared_left.0 == 1 { "it" } else { "them" }
                    );
                }
            }
            println!("{} freed", size(gone.iter().map(|g| g.bytes).sum()));
            0
        }
        Err(e) => {
            eprintln!("glyd rm: {e}");
            1
        }
    }
}

/// What `remove_in` took out: a repo's directory in the Hub's cache, a packed copy made from it (`packed`: its directory's name), or a copy decoded from
/// its GGUF files or quantized weights (`decoded`: its place in the engine's cache, `gguf/STEM-KEY`), and the bytes it held.
#[derive(Debug, PartialEq)]
pub struct Removed {
    pub repo: String,
    pub packed: Option<String>,
    pub decoded: Option<String>,
    pub bytes: u64,
    /// Of a repo's directory: the files of the Hub cache's shared blob store it linked to that another repo links to too, left there (their count and bytes).
    pub shared_left: (usize, u64),
}

/// The repos `remove_in` takes out for `repo` at `tag` (a level, or none): the one named at its level (penguin: the release's own; another: its pre-packed repo),
/// or without a level all of them. Err: a tag that is not a level, a name that is not a Hub id.
pub fn repos_of(repo: &str, tag: Option<&str>) -> Result<Vec<String>, String> {
    let level = tag.and_then(levels::by_name);
    if let (Some(t), None) = (tag, level) {
        return Err(format!(":{t} is not a level. The levels: {}.", levels::names_now().join(", ")));
    }
    if !store::looks_like_repo(repo) {
        return Err(format!("{repo}: a model name or a Hub id (ORG/NAME); glyd ls shows what is downloaded"));
    }
    Ok(match level {
        Some(l) if l.layout.is_some() => vec![levels::packed_repo(repo, l.name)],
        Some(_) => vec![repo.to_string()],
        None => {
            std::iter::once(repo.to_string()).chain(levels::LEVELS.iter().filter(|l| l.layout.is_some()).map(|l| levels::packed_repo(repo, l.name))).collect()
        }
    })
}

/// A model's copies taken out of the Hub's cache `cache` and the packed copies in `packed_root` (`arg`: a Hub id, with `:LEVEL` for one level of it): only the
/// directories of the cache that `scan` finds for the repos `repos_of` names, and the packed copies of them, each by its name in its root (never a path made of
/// `arg`). Err: why nothing was taken out, in words.
pub fn remove_in(arg: &str, m: &Manifest, cache: &Path, packed_root: &Path) -> Result<Vec<Removed>, String> {
    // (the copies decoded from GGUF files and quantized checkpoints are beside the packed copies, in the engine's cache: `store::cache_root`)
    let root = packed_root.parent().unwrap_or(packed_root);
    // a GGUF file of this computer's: its decoded copies and their packs (the file is the user's, and stays)
    if arg.to_ascii_lowercase().ends_with(".gguf") && Path::new(arg).is_file() {
        let mut gone = Vec::new();
        remove_copies(arg, gguf_copies(root, &file_named(Path::new(arg))), root, packed_root, &mut gone);
        if gone.is_empty() {
            return Err(format!("{arg}: no copy decoded from it is kept (glyd ls shows what is)"));
        }
        return Ok(gone);
    }
    let (repo, tag) = levels::split_tag(arg);
    let repos = repos_of(repo, tag.as_deref())?;
    let local = scan(cache, m);
    let mut gone = Vec::new();
    for r in &repos {
        let dir = cache.join(dir_of_repo(r));
        // (what was decoded from its files, found while they are there, `decoded_copies`; and the shared blob store's files its links name)
        let (copies, shared) = (decoded_copies(&dir, r, root), shared_blobs(&dir, cache));
        // (only a directory of the Hub's cache for this very repo: never a path made of the argument)
        if let Some(l) = local.iter().find(|l| &l.repo == r).filter(|_| dir.parent() == Some(cache)) {
            std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            // (a file of the shared store another repo still links to stays: its bytes are not freed)
            let (freed, left) = drop_shared(cache, &shared);
            let own = l.bytes.saturating_sub(shared.iter().map(|(_, n)| n).sum::<u64>());
            gone.push(Removed { repo: r.clone(), packed: None, decoded: None, bytes: own + freed, shared_left: left });
        }
        for (p, bytes) in packed_of(packed_root, r) {
            if p.parent() == Some(packed_root) && std::fs::remove_dir_all(&p).is_ok() {
                gone.push(Removed {
                    repo: r.clone(),
                    packed: Some(p.file_name().unwrap_or_default().to_string_lossy().into_owned()),
                    decoded: None,
                    bytes,
                    shared_left: (0, 0),
                });
            }
        }
        remove_copies(r, copies, root, packed_root, &mut gone);
        // (a quantized checkpoint's folder of copies, empty now)
        let _ = std::fs::remove_dir(root.join("quantized").join(dir_of_repo(r)));
    }
    if gone.is_empty() {
        return Err(format!("{arg} is not downloaded (glyd ls shows what is)"));
    }
    Ok(gone)
}

/// The decoded copies `copies` (in the engine's cache `root`) taken out, and the packed copies made of each, as `of`'s.
fn remove_copies(of: &str, copies: Vec<(PathBuf, u64)>, root: &Path, packed_root: &Path, gone: &mut Vec<Removed>) {
    for (c, bytes) in copies {
        if !c.starts_with(root) {
            continue;
        }
        for (p, bytes) in packs_of_copy(packed_root, &c) {
            if p.parent() == Some(packed_root) && std::fs::remove_dir_all(&p).is_ok() {
                gone.push(Removed {
                    repo: of.to_string(),
                    packed: Some(p.file_name().unwrap_or_default().to_string_lossy().into_owned()),
                    decoded: None,
                    bytes,
                    shared_left: (0, 0),
                });
            }
        }
        if std::fs::remove_dir_all(&c).is_ok() {
            gone.push(Removed { repo: of.to_string(), packed: None, decoded: Some(copy_name(root, &c)), bytes, shared_left: (0, 0) });
        }
    }
}

/// A GGUF file given by its path, as `gguf::materialize` records it (`gguf_files`): its name and size, or a split's (all of whose parts are beside it).
fn file_named(path: &Path) -> Vec<(String, u64)> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let dir = path.parent().unwrap_or(Path::new("."));
    let len = |p: &Path| std::fs::metadata(p).ok().filter(|m| m.is_file()).map(|m| m.len());
    match crate::gguf::split_of(&name) {
        Some((prefix, _, m)) => {
            let total: Option<u64> = (1..=m).map(|k| len(&dir.join(crate::gguf::split_name(prefix, k, m)))).sum();
            total.map(|t| vec![(format!("{prefix}.gguf ({m} parts)"), t)]).unwrap_or_default()
        }
        None => len(path).map(|n| vec![(name, n)]).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest() -> Manifest {
        Manifest::parse(EMBEDDED).unwrap()
    }

    #[test]
    fn the_manifest_in_the_repository_is_well_formed() {
        let m = manifest();
        assert!(m.families.len() >= 6);
        // every family has its default, every repo is a Hub id, no name is another's
        for f in &m.families {
            assert_eq!(f.models.iter().filter(|e| e.default).count(), 1, "{}", f.name);
            for e in &f.models {
                assert!(store::looks_like_repo(&e.repo), "{}", e.repo);
                // a size is never a level (letters only would be read as one)
                assert!(!e.size.bytes().all(|b| b.is_ascii_alphabetic()) || e.size.len() < 3 || levels::by_name(&e.size).is_none(), "{}:{}", f.name, e.size);
                assert!(levels::split_tag(&format!("{}:{}", f.name, e.size)).1.is_none(), "{}:{} would be read as a level", f.name, e.size);
            }
        }
    }

    /// The catalog's rule (docs/guide/src/catalog.md, P15): every entry of the repository's manifest names its license, says whether the Hub gates it, and says where the engine
    /// was measured on it (a record in the repository that exists) or that it was not (null).
    #[test]
    fn every_entry_says_its_license_whether_it_is_gated_and_where_it_was_measured() {
        let v: serde_json::Value = serde_json::from_str(EMBEDDED).unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut n = 0;
        for f in v["families"].as_array().unwrap() {
            for e in f["models"].as_array().unwrap() {
                let who = format!("{}:{}", f["name"].as_str().unwrap(), e["size"].as_str().unwrap());
                assert!(e["license"].as_str().is_some_and(|l| !l.is_empty()), "{who}: no \"license\"");
                assert!(
                    e["gated"].is_boolean() || matches!(e["gated"].as_str(), Some("auto" | "manual")),
                    "{who}: no \"gated\" (true, false, \"auto\" or \"manual\")"
                );
                let measured = e.get("measured").unwrap_or_else(|| panic!("{who}: no \"measured\" (a record in the repository, or null where there is none)"));
                if let Some(path) = measured.as_str() {
                    assert!(root.join(path).exists(), "{who}: \"measured\" {path} is not in the repository");
                } else {
                    assert!(measured.is_null(), "{who}: \"measured\" is a path or null");
                }
                n += 1;
            }
        }
        assert!(n >= 19, "{n} entries");
        // a manifest with a wrong field is refused with the reason
        let bad = |field: &str| {
            Manifest::parse(&format!(
                "{{\"version\":1,\"families\":[{{\"name\":\"x\",\"models\":[{{\"size\":\"1b\",\"repo\":\"a/b\",\"default\":true,{field}}}]}}]}}"
            ))
            .unwrap_err()
        };
        assert!(bad("\"license\":\"\"").contains("license"));
        assert!(bad("\"gated\":\"yes\"").contains("gated"));
        assert!(bad("\"measured\":\"../x\"").contains("measured"));
        assert!(Manifest::parse("{\"version\":1,\"families\":[{\"name\":\"x\",\"models\":[{\"size\":\"1b\",\"repo\":\"a/b\",\"default\":true,\"license\":\"mit\",\"gated\":\"manual\",\"measured\":null}]}]}").is_ok());
    }

    /// The cutoff is the same day six months before (the month's last day where that month is shorter), and a family is legacy from the day its default's
    /// release passes it: as of 2026-12-08 Gemma 4 12B (2026-05-23) is before the cutoff (2026-06-08). Before, the cutoff was a constant, 2026-05-20.
    #[test]
    fn the_cutoff_moves_with_the_date() {
        assert_eq!(recent_cutoff("2026-12-08"), "2026-06-08");
        assert_eq!(recent_cutoff("2026-08-31"), "2026-02-28");
        assert_eq!(recent_cutoff("2028-08-31"), "2028-02-29");
        assert_eq!(recent_cutoff("2027-03-31"), "2026-09-30");
        assert_eq!(recent_cutoff("2027-01-15"), "2026-07-15");
        for day in [manifest().updated, "2026-12-08".to_string(), "2027-03-01".to_string(), "2027-12-31".to_string()] {
            let cut = recent_cutoff(&day);
            for f in manifest().aged(&day).families {
                let released = f.models.iter().find(|e| e.default).and_then(|e| e.released.clone()).unwrap();
                assert_eq!(f.legacy, released < cut, "{} as of {day}: released {released}, the cutoff {cut}", f.name);
            }
        }
        let legacy = |day: &str, name: &str| manifest().aged(day).families.iter().any(|f| f.name == name && f.legacy);
        assert!(legacy("2026-12-08", "gemma4") && !legacy("2026-12-08", "granite4.2") && legacy("2027-02-08", "granite4.2"));
        // (an older family's name still resolves)
        assert_eq!(resolve("gemma4", &manifest().aged("2026-12-08")).unwrap().unwrap().repo, "google/gemma-4-12B-it");
    }

    /// The model a new install is sent to (the install scripts' next step, the first-run page's first commands, doctor's sample plan) is a release of the catalog
    /// inside the window as of the catalog's date. Before, each was Gemma 4 12B (released 2026-05-23), older than six months from 2026-06-08 on.
    #[test]
    fn the_model_a_new_install_is_sent_to_is_a_recent_one() {
        let m = manifest();
        let cut = recent_cutoff(&m.updated);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut named: Vec<(String, String)> = vec![("doctor's sample plan".into(), crate::doctor::SAMPLE_MODEL.to_string())];
        for file in ["scripts/install.sh", "scripts/install.ps1"] {
            let text = std::fs::read_to_string(root.join(file)).unwrap();
            let next = text.lines().find_map(|l| Some(l.split_once("Next: glyd run ")?.1.split_whitespace().next()?.to_string()));
            named.push((file.into(), next.unwrap_or_else(|| panic!("{file}: no next step"))));
        }
        let first = std::fs::read_to_string(root.join("docs/guide/src/first-run.md")).unwrap();
        for l in first.split("```").nth(1).unwrap().lines().filter_map(|l| l.strip_prefix("glyd run ").or_else(|| l.strip_prefix("glyd fit "))) {
            named.push(("docs/guide/src/first-run.md".into(), l.split_whitespace().next().unwrap().to_string()));
        }
        assert!(named.len() >= 5, "{named:?}");
        for (place, model) in named {
            let base = levels::split_tag(&model).0;
            let repo = match resolve(base, &m) {
                Ok(Some(r)) => r.repo,
                _ => base.to_string(),
            };
            let released = m.families.iter().flat_map(|f| &f.models).find(|e| e.repo.eq_ignore_ascii_case(&repo)).and_then(|e| e.released.clone());
            let released = released.unwrap_or_else(|| panic!("{place}: {model} is not a release of the catalog (glyd-engine/models.json)"));
            assert!(released >= cut, "{place}: {model} was released {released}, before {cut}");
        }
    }

    #[test]
    fn every_default_is_a_recent_model_and_the_older_ones_are_legacy() {
        // the owner's rule (2026-11-20): what we test and show was released within the last six months; the manifest's own marks are the rule as of its date
        let m = manifest();
        let cut = recent_cutoff(&m.updated);
        for f in &m.families {
            let d = f.models.iter().find(|e| e.default).unwrap();
            let released = d.released.as_deref().unwrap_or_else(|| panic!("{}:{} has no \"released\"", f.name, d.size));
            assert_eq!(
                f.legacy,
                released < cut.as_str(),
                "{}:{} released {released}: legacy iff before {cut} (the manifest's date {})",
                f.name,
                d.size,
                m.updated
            );
        }
        let recent: Vec<&str> = m.families.iter().filter(|f| !f.legacy).map(|f| f.name.as_str()).collect();
        for want in ["granite4.2", "qwen3.8", "glm", "kimi", "muse"] {
            assert!(recent.contains(&want), "{want}");
        }
        // the unversioned names point at the recent ones
        assert_eq!(resolve("qwen", &m).unwrap().unwrap().name, "qwen3.8:27b");
        assert_eq!(resolve("gemma", &m).unwrap().unwrap().name, "gemma4:12b");
        assert_eq!(resolve("muse-spark-open", &m).unwrap().unwrap().repo, "meta-models/Muse-Spark-Open-816B-A42B");
        assert_eq!(resolve("qwen3.8:flash-next", &m).unwrap().unwrap().repo, "Qwen/Qwen3.8-Flash-Next");
        // the older ones still resolve, by their own names
        assert_eq!(resolve("qwen3", &m).unwrap().unwrap().repo, "Qwen/Qwen3-8B");
        // a malformed date is refused
        let bad = "{\"version\":1,\"families\":[{\"name\":\"x\",\"models\":[{\"size\":\"1b\",\"repo\":\"a/b\",\"default\":true,\"released\":\"May 2026\"}]}]}";
        assert!(Manifest::parse(bad).unwrap_err().contains("YYYY-MM-DD"));
    }

    #[test]
    fn manifests_that_are_wrong_are_refused_with_the_reason() {
        let bad = |s: &str| Manifest::parse(s).unwrap_err();
        assert!(bad("{").contains("not JSON"));
        assert!(bad("{\"families\":[]}").contains("version"));
        assert!(bad("{\"version\":2,\"families\":[]}").contains("update glyd"));
        let fam = |models: &str| format!("{{\"version\":1,\"families\":[{{\"name\":\"x\",\"models\":{models}}}]}}");
        assert!(bad(&fam("[]")).contains("exactly one"));
        assert!(bad(&fam("[{\"size\":\"1b\",\"repo\":\"a/b\"}]")).contains("exactly one"));
        assert!(bad(&fam("[{\"size\":\"1b\",\"repo\":\"ab\",\"default\":true}]")).contains("not a Hub id"));
        assert!(bad(&fam("[{\"size\":\"1b\",\"repo\":\"a/b\",\"default\":true},{\"size\":\"1B\",\"repo\":\"a/c\"}]")).contains("twice"));
        assert!(bad("{\"version\":1,\"families\":[{\"name\":\"X\",\"models\":[{\"size\":\"1b\",\"repo\":\"a/b\",\"default\":true}]},{\"name\":\"x\",\"models\":[{\"size\":\"1b\",\"repo\":\"a/b\",\"default\":true}]}]}").contains("taken twice"));
    }

    #[test]
    fn a_name_without_a_size_is_the_familys_default() {
        let m = manifest();
        let r = resolve("qwen3.5", &m).unwrap().unwrap();
        assert_eq!((r.name.as_str(), r.repo.as_str(), r.level.as_deref()), ("qwen3.5:9b", "Qwen/Qwen3.5-9B", None));
        assert_eq!(resolve("qwen3", &m).unwrap().unwrap().repo, "Qwen/Qwen3-8B");
        assert_eq!(resolve("gemma4", &m).unwrap().unwrap().repo, "google/gemma-4-12B-it");
    }

    #[test]
    fn sizes_and_levels_are_told_apart() {
        let m = manifest();
        let r = resolve("qwen3.5:27b", &m).unwrap().unwrap();
        assert_eq!((r.repo.as_str(), r.level.as_deref()), ("Qwen/Qwen3.5-27B", None));
        let r = resolve("qwen3.5:27b:linnet", &m).unwrap().unwrap();
        assert_eq!((r.repo.as_str(), r.level.as_deref(), r.model().as_str()), ("Qwen/Qwen3.5-27B", Some("linnet"), "Qwen/Qwen3.5-27B:linnet"));
        // letters only after the name is a level; a size has a digit
        let r = resolve("qwen3.5:linnet", &m).unwrap().unwrap();
        assert_eq!((r.name.as_str(), r.level.as_deref()), ("qwen3.5:9b", Some("linnet")));
        // a size with a dash is one size, and the part before the dash finds it where only one starts so
        assert_eq!(resolve("qwen3.5:35b-a3b", &m).unwrap().unwrap().repo, "Qwen/Qwen3.5-35B-A3B");
        assert_eq!(resolve("qwen3.5:35b", &m).unwrap().unwrap().repo, "Qwen/Qwen3.5-35B-A3B");
        assert_eq!(resolve("qwen3.5:35b-a3b:kestrel", &m).unwrap().unwrap().level.as_deref(), Some("kestrel"));
        // case, dashes and aliases
        for name in ["Qwen3.5", "qwen-3.5", "QWEN_3.5:9B", "qwen35"] {
            assert_eq!(resolve(name, &m).unwrap().unwrap().name, "qwen3.5:9b", "{name}");
        }
        assert_eq!(resolve("nemotron", &m).unwrap().unwrap().repo, "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16");
    }

    /// A model with published packs: its name as one word, its modes as tags, the first mode where none is tagged, and `--pack MODE` on the commands that load it.
    #[test]
    fn a_model_with_published_packs_runs_from_them_and_its_modes_are_tags() {
        let m = manifest();
        let of = |arg: &str| {
            let r = resolve(arg, &m).unwrap().unwrap();
            (r.name.clone(), r.model(), r.mode)
        };
        let flash = |mode: &str| ("qwen3.8:flash-next".to_string(), "Qwen/Qwen3.8-Flash-Next:hummingbird".to_string(), Some(mode.to_string()));
        for name in ["qwen3.8-flash-next", "Qwen3.8-Flash-Next", "qwen3.8:flash-next", "qwen-flash-next", "qwen3.8-flash-next:hummingbird"] {
            assert_eq!(of(name), flash("precise"), "{name}");
        }
        assert_eq!(of("qwen3.8-flash-next:fast"), flash("fast"));
        assert_eq!(of("qwen3.8:flash-next:best"), flash("best"));
        // (another level is that level of the release, with no pack)
        assert_eq!(of("qwen3.8-flash-next:penguin"), ("qwen3.8:flash-next".to_string(), "Qwen/Qwen3.8-Flash-Next:penguin".to_string(), None));
        let e = resolve("qwen3.8-flash-next:quick", &m).unwrap_err();
        assert!(e.contains(":quick is not a level") && e.contains("Its modes: precise, best, fast."), "{e}");
        // (a family's name alone is still its default size, and a size with no packs has no modes)
        assert_eq!(of("qwen3.8"), ("qwen3.8:27b".to_string(), "Qwen/Qwen3.8-27B".to_string(), None));
        assert!(resolve("qwen3.8:27b:fast", &m).is_err());
        let words = |v: &[&str]| Args::from(v.iter().map(|s| s.to_string()));
        let mut a = words(&["serve", "qwen3.8-flash-next:fast", "--port", "8080"]);
        resolve_args(&mut a).unwrap();
        assert_eq!((a.pos[1].as_str(), a.flag("pack")), ("Qwen/Qwen3.8-Flash-Next:hummingbird", Some("fast")));
        // (a pack the command line names is the one)
        let mut a = words(&["run", "qwen3.8-flash-next", "--pack", "/packs/best-v2"]);
        resolve_args(&mut a).unwrap();
        assert_eq!((a.pos[1].as_str(), a.flag("pack")), ("Qwen/Qwen3.8-Flash-Next:hummingbird", Some("/packs/best-v2")));
        // (`rm` of the name with no tag is every level of the model)
        let mut a = words(&["rm", "qwen3.8-flash-next"]);
        resolve_args(&mut a).unwrap();
        assert_eq!((a.pos[1].as_str(), a.flag("pack")), ("Qwen/Qwen3.8-Flash-Next", None));
        // (packs that name no repo, no level, or a level's name as a mode are refused)
        let with = |packs: &str| {
            Manifest::parse(&format!(
                "{{\"version\":1,\"families\":[{{\"name\":\"x\",\"models\":[{{\"size\":\"1b\",\"repo\":\"a/b\",\"default\":true,\"packs\":{packs}}}]}}]}}"
            ))
        };
        assert!(with("{\"repo\":\"glyd/b-hummingbird\",\"level\":\"hummingbird\",\"modes\":[\"precise\"]}").is_ok());
        assert!(with("{\"level\":\"hummingbird\",\"modes\":[\"precise\"]}").unwrap_err().contains("Hub id"));
        assert!(with("{\"repo\":\"glyd/b\",\"level\":\"quick\",\"modes\":[\"precise\"]}").unwrap_err().contains("no level"));
        assert!(with("{\"repo\":\"glyd/b\",\"level\":\"hummingbird\",\"modes\":[\"wren\"]}").unwrap_err().contains("modes"));
    }

    #[test]
    fn hub_ids_paths_and_ggufs_are_not_names() {
        let m = manifest();
        for arg in [
            "Qwen/Qwen3.5-9B",
            "Qwen/Qwen3.5-9B:linnet",
            "glyd/Qwen3.5-9B-linnet",
            "./qwen3.5",
            "/models/qwen3.5",
            "~/m",
            "model.gguf",
            "C:\\models\\m",
            "dir/",
        ] {
            assert_eq!(resolve(arg, &m), Ok(None), "{arg}");
        }
        // an existing directory is a directory even where its name is a family's
        assert_eq!(resolve_with("qwen3", &m, &|p| p == "qwen3"), Ok(None));
        assert!(resolve_with("qwen3", &m, &|_| false).unwrap().is_some());
    }

    #[test]
    fn what_is_wrong_is_said_with_the_choices() {
        let m = manifest();
        let e = resolve("qwen3.5:99b", &m).unwrap_err();
        assert!(e.contains("no size 99b") && e.contains("9b") && e.contains("27b"), "{e}");
        let e = resolve("qwen3.5:9b:fast", &m).unwrap_err();
        assert!(e.contains(":fast is not a level") && e.contains("penguin"), "{e}");
        let e = resolve("qwem3.5", &m).unwrap_err();
        assert!(
            e.contains("Did you mean qwen3.5?")
                && e.contains("granite4.2 (3b, 8b, 30b)")
                && e.contains("older ones also resolve: gemma4, qwen3.6, qwen3.5, qwen3"),
            "{e}"
        );
        let e = resolve("llama", &m).unwrap_err();
        assert!(e.contains("no such model name") && e.contains("ORG/NAME") && !e.contains("Did you mean"), "{e}");
    }

    #[test]
    fn resolve_args_changes_the_model_word_of_the_commands_that_take_one() {
        let words = |v: &[&str]| Args::from(v.iter().map(|s| s.to_string()));
        let mut a = words(&["pull", "qwen3.5:27b:linnet", "--hf-token", "x"]);
        resolve_args(&mut a).unwrap();
        assert_eq!(a.pos, ["pull", "Qwen/Qwen3.5-27B:linnet"]);
        assert_eq!(a.flag("hf-token"), Some("x"));
        let mut a = words(&["run", "Qwen/Qwen3-8B"]);
        resolve_args(&mut a).unwrap();
        assert_eq!(a.pos[1], "Qwen/Qwen3-8B");
        let mut a = words(&["doctor", "qwen3"]); // (a command with no model)
        resolve_args(&mut a).unwrap();
        assert_eq!(a.pos[1], "qwen3");
        assert!(resolve_args(&mut words(&["run", "nothing-here"])).is_err());
        // verify takes a file
        resolve_args(&mut words(&["verify", "nothing-here"])).unwrap();
    }

    /// A Hub cache with the given repos in it: each a `models--ORG--NAME` directory with a blob of `bytes` bytes and a snapshot that links to it.
    fn fake_cache(name: &str, repos: &[(&str, usize)]) -> PathBuf {
        let d = std::env::temp_dir().join(format!("glyd-models-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for (repo, bytes) in repos {
            let r = d.join(dir_of_repo(repo));
            std::fs::create_dir_all(r.join("blobs")).unwrap();
            std::fs::create_dir_all(r.join("snapshots/abc")).unwrap();
            std::fs::write(r.join("blobs/aa11"), vec![0u8; *bytes]).unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink("../../blobs/aa11", r.join("snapshots/abc/model.safetensors")).unwrap();
        }
        std::fs::create_dir_all(d.join("datasets--a--b")).unwrap();
        d
    }

    #[test]
    fn the_cache_is_read_as_huggingface_hub_keeps_it() {
        let m = manifest();
        let d = fake_cache("scan", &[("Qwen/Qwen3.5-9B", 3000), ("glyd/Qwen3.5-9B-linnet", 1000), ("someone/else", 10), ("glyd/Qwen3.5-27B-wren", 5)]);
        let got = scan(&d, &m);
        let row = |r: &str| got.iter().find(|l| l.repo == r).unwrap();
        // a blob is counted once, though the snapshot links to it
        assert_eq!(
            (row("Qwen/Qwen3.5-9B").bytes, row("Qwen/Qwen3.5-9B").level.as_str(), row("Qwen/Qwen3.5-9B").name.as_deref()),
            (3000, "penguin", Some("qwen3.5:9b"))
        );
        let s = row("glyd/Qwen3.5-9B-linnet");
        assert_eq!((s.bytes, s.level.as_str(), s.name.as_deref()), (1000, "linnet", Some("qwen3.5:9b")));
        assert_eq!(row("someone/else").name, None);
        assert_eq!(row("glyd/Qwen3.5-27B-wren").name.as_deref(), Some("qwen3.5:27b"));
        assert_eq!(got.len(), 4, "a dataset is not a model");
        // a repo of GGUF files is listed as one, with the quantizations its files' names say (a quantized file's weights are the file's, not the release's)
        let snap = d.join("models--someone--else/snapshots/abc");
        for f in ["m-Q4_K_M.gguf", "m-Q8_0.gguf", "mmproj-F16.gguf"] {
            std::fs::write(snap.join(f), b"x").unwrap();
        }
        let got = scan(&d, &m);
        assert_eq!(got.iter().find(|l| l.repo == "someone/else").unwrap().level, "gguf q4_k_m,q8_0");
        assert_eq!(got.iter().find(|l| l.repo == "Qwen/Qwen3.5-9B").unwrap().level, "penguin");
        std::fs::remove_dir_all(d).ok();
    }

    #[test]
    fn a_packed_copy_belongs_to_exactly_its_repo() {
        // store::packed_name: ORG--NAME, the revision's first eight characters where it has one, the layout
        assert!(is_packed_of("Qwen--Qwen3-8B-0123abcd-mma", "Qwen/Qwen3-8B"));
        assert!(is_packed_of("Qwen--Qwen3-8B-0123abcd-i5", "Qwen/Qwen3-8B"));
        assert!(is_packed_of("Qwen--Qwen3-8B-a", "Qwen/Qwen3-8B"));
        assert!(is_packed_of("glyd--Qwen3.5-9B-linnet-deadbeef-i5", "glyd/Qwen3.5-9B-linnet"));
        // another model whose name starts with this one's
        assert!(!is_packed_of("Qwen--Qwen3-8B-FP8-0123abcd-mma", "Qwen/Qwen3-8B"));
        assert!(!is_packed_of("Qwen--Qwen3-80B-0123abcd-mma", "Qwen/Qwen3-8B"));
        assert!(!is_packed_of("Qwen--Qwen3-8B", "Qwen/Qwen3-8B"));
        assert!(!is_packed_of(".packing-123", "Qwen/Qwen3-8B"));
    }

    #[test]
    fn rm_takes_out_the_model_its_levels_and_its_packed_copies_and_nothing_else() {
        let m = manifest();
        let cache = fake_cache("rm", &[("Qwen/Qwen3-8B", 100), ("glyd/Qwen3-8B-linnet", 50), ("Qwen/Qwen3-32B", 7)]);
        let packed = std::env::temp_dir().join(format!("glyd-models-{}-rm-packed", std::process::id()));
        let _ = std::fs::remove_dir_all(&packed);
        for d in ["Qwen--Qwen3-8B-0123abcd-mma", "Qwen--Qwen3-8B-FP8-0123abcd-mma", "Qwen--Qwen3-32B-0123abcd-mma"] {
            std::fs::create_dir_all(packed.join(d)).unwrap();
            std::fs::write(packed.join(d).join("engine.safetensors"), [0u8; 4]).unwrap();
        }
        let rm = |v: &[&str]| rm_in(&Args::from(v.iter().map(|s| s.to_string())), &m, &cache, &packed);
        assert_eq!(rm(&["rm", "Qwen/Qwen3-8B:linnet"]), 0);
        assert!(!cache.join("models--glyd--Qwen3-8B-linnet").exists() && cache.join("models--Qwen--Qwen3-8B").exists());
        assert_eq!(rm(&["rm", "Qwen/Qwen3-8B"]), 0);
        assert!(!cache.join("models--Qwen--Qwen3-8B").exists());
        assert!(cache.join("models--Qwen--Qwen3-32B").exists(), "another model's files stay");
        assert!(!packed.join("Qwen--Qwen3-8B-0123abcd-mma").exists());
        assert!(
            packed.join("Qwen--Qwen3-8B-FP8-0123abcd-mma").exists() && packed.join("Qwen--Qwen3-32B-0123abcd-mma").exists(),
            "the packed copies of other models stay"
        );
        // what is not there, and what is no model
        assert_eq!(rm(&["rm", "Qwen/Qwen3-8B"]), 1);
        assert_eq!(rm(&["rm", "../etc"]), 1);
        assert_eq!(rm(&["rm", "Qwen/Qwen3-8B:fast"]), 1);
        assert_eq!(rm(&["rm"]), 1);
        std::fs::remove_dir_all(cache).ok();
        std::fs::remove_dir_all(packed).ok();
    }

    /// #866: a recent `huggingface_hub` keeps a file's bytes once in the cache's shared blob store (`hub/blobs/XX/HASH`), and a repo's own `blobs/` links
    /// to it. `ls` counts a repo's linked files of the store as its own (before: only the links and small files, 0.1 MiB of a 2.2 GB model), and `rm`
    /// takes out a file of the store no other repo links to, leaving, and saying, one another repo still names.
    #[cfg(unix)]
    #[test]
    fn ls_and_rm_read_the_hub_caches_shared_blob_store() {
        use std::os::unix::fs::symlink;
        let m = manifest();
        let cache = fake_cache("shared", &[]);
        let packed = cache.join("glyd").join("engine");
        let blob = |h: &str, n: usize| {
            std::fs::create_dir_all(cache.join("blobs").join(&h[..2])).unwrap();
            std::fs::write(cache.join("blobs").join(&h[..2]).join(h), vec![1u8; n]).unwrap();
        };
        // (one 5,000-byte file both repos link to, one of 3,000 only the first does)
        blob("34d1aa", 5000);
        blob("77eebb", 3000);
        let repo = |r: &str, links: &[(&str, &str)]| {
            let d = cache.join(dir_of_repo(r));
            std::fs::create_dir_all(d.join("blobs")).unwrap();
            std::fs::create_dir_all(d.join("snapshots/abc")).unwrap();
            std::fs::write(d.join("blobs/cfg0"), [0u8; 10]).unwrap();
            for (own, shared) in links {
                symlink(format!("../../blobs/{}/{shared}", &shared[..2]), d.join("blobs").join(own)).unwrap();
                symlink(format!("../../blobs/{own}"), d.join("snapshots/abc").join(format!("{own}.safetensors"))).unwrap();
            }
        };
        repo("nvidia/Embed-1B", &[("f959", "34d1aa"), ("e1e1", "77eebb")]);
        repo("acme/Other-1B", &[("c0c0", "34d1aa")]);
        let got = scan(&cache, &m);
        let bytes = |r: &str| got.iter().find(|l| l.repo == r).unwrap().bytes;
        assert_eq!((bytes("nvidia/Embed-1B"), bytes("acme/Other-1B")), (10 + 5000 + 3000, 10 + 5000));
        let gone = remove_in("nvidia/Embed-1B", &m, &cache, &packed).unwrap();
        assert_eq!(gone, vec![Removed { repo: "nvidia/Embed-1B".into(), packed: None, decoded: None, bytes: 10 + 3000, shared_left: (1, 5000) }]);
        assert!(!cache.join("blobs/77/77eebb").exists() && !cache.join("blobs/77").exists(), "the file no other repo names, and its folder, went");
        assert!(cache.join("blobs/34/34d1aa").exists(), "the file the other repo names stays");
        let gone = remove_in("acme/Other-1B", &m, &cache, &packed).unwrap();
        assert_eq!((gone[0].bytes, gone[0].shared_left), (10 + 5000, (0, 0)));
        assert!(!cache.join("blobs/34/34d1aa").exists());
        std::fs::remove_dir_all(cache).ok();
    }

    /// #867: a GGUF repo's files and a quantized checkpoint are run from 16-bit copies decoded into the engine's cache (`gguf/STEM-KEY`, its
    /// `gguf-source.json` naming the file; `quantized/models--ORG--NAME/KEY`), each packed again (`engine/gguf--STEM-KEY-mma`,
    /// `engine/models--ORG--NAME--KEY-mma`). `ls` shows them under their repo with their size, `rm REPO` takes them out with their packs, and
    /// `rm FILE.gguf` the copies of that file (the file stays). Before, `rm` left them all: 19.7 GB in the audit.
    #[test]
    fn rm_takes_out_the_copies_decoded_from_a_repo_and_their_packs_and_ls_shows_them() {
        let m = manifest();
        let cache = fake_cache("decoded", &[("org/q-GPTQ", 50), ("org/q-GPTQ-v2", 50)]);
        let root = cache.join("glyd");
        let packed = root.join("engine");
        let write = |p: PathBuf, n: usize| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, vec![2u8; n]).unwrap();
        };
        // a repo of GGUF files: one file, and a split of two parts in a folder of its own
        let snap = cache.join(dir_of_repo("org/m-GGUF")).join("snapshots/abc");
        write(cache.join(dir_of_repo("org/m-GGUF")).join("blobs/x"), 1);
        write(snap.join("m-Q4_K_M.gguf"), 100);
        write(snap.join("Q8_0/m-Q8_0-00001-of-00002.gguf"), 10);
        write(snap.join("Q8_0/m-Q8_0-00002-of-00002.gguf"), 20);
        let copy = |name: &str, file: &str, size: u64, bytes: usize| {
            let d = root.join("gguf").join(name);
            write(d.join("model.safetensors"), bytes);
            std::fs::write(d.join("gguf-source.json"), format!("{{\n  \"file\": \"{file}\",\n  \"size\": {size},\n  \"files\": \"{size}:1\"\n}}")).unwrap();
            d
        };
        let q4 = copy("m-Q4_K_M-0123456789ab", "m-Q4_K_M.gguf", 100, 400);
        let q8 = copy("m-Q8_0-111111111111", "m-Q8_0.gguf (2 parts)", 30, 300);
        // (another file of that name, another size: another repo's, or a file of this computer's)
        let other = copy("m-Q4_K_M-ffffffffffff", "m-Q4_K_M.gguf", 999, 200);
        // a quantized checkpoint's copy, and another checkpoint's whose name begins with its
        let qc = root.join("quantized/models--org--q-GPTQ/bf258ae18e83");
        write(qc.join("model.safetensors"), 700);
        write(root.join("quantized/models--org--q-GPTQ-v2/aaaaaaaaaaaa/model.safetensors"), 70);
        for p in [
            "gguf--m-Q4_K_M-0123456789ab-mma",
            "gguf--m-Q8_0-111111111111-i5",
            "gguf--m-Q4_K_M-ffffffffffff-mma",
            "models--org--q-GPTQ--bf258ae18e83-mma",
            "models--org--q-GPTQ-v2--aaaaaaaaaaaa-mma",
        ] {
            write(packed.join(p).join("engine.safetensors"), 8);
        }
        // ls: each copy under its repo, with its size; the copy no repo here claims is totalled
        let dir = |r: &str| cache.join(dir_of_repo(r));
        let sized = |p: &PathBuf| (p.clone(), dir_bytes(p));
        assert!(sized(&q4).1 > 400 && sized(&q8).1 > 300);
        assert_eq!(decoded_copies(&dir("org/m-GGUF"), "org/m-GGUF", &root), vec![sized(&q4), sized(&q8)]);
        assert_eq!(decoded_copies(&dir("org/q-GPTQ"), "org/q-GPTQ", &root), vec![(qc.clone(), 700)]);
        assert_eq!(all_copies(&root).len(), 5);
        assert_eq!(ls_in(&Args::from(["ls".to_string(), "--json".to_string()]), &m, &cache, &packed), 0);
        // rm REPO: the repo, its copies and their packs; nothing of another's
        let gone = remove_in("org/m-GGUF", &m, &cache, &packed).unwrap();
        let decoded: Vec<&str> = gone.iter().filter_map(|g| g.decoded.as_deref()).collect();
        assert_eq!(decoded, ["gguf/m-Q4_K_M-0123456789ab", "gguf/m-Q8_0-111111111111"]);
        assert_eq!(gone.iter().filter(|g| g.packed.is_some()).count(), 2, "{gone:?}");
        assert!(!dir("org/m-GGUF").exists() && !q4.exists() && !q8.exists());
        assert!(!packed.join("gguf--m-Q4_K_M-0123456789ab-mma").exists() && !packed.join("gguf--m-Q8_0-111111111111-i5").exists());
        assert!(other.exists() && packed.join("gguf--m-Q4_K_M-ffffffffffff-mma").exists(), "another file's copy stays");
        let gone = remove_in("org/q-GPTQ", &m, &cache, &packed).unwrap();
        assert!(gone.iter().any(|g| g.decoded.as_deref() == Some("quantized/models--org--q-GPTQ/bf258ae18e83") && g.bytes == 700), "{gone:?}");
        assert!(!root.join("quantized/models--org--q-GPTQ").exists() && !packed.join("models--org--q-GPTQ--bf258ae18e83-mma").exists());
        assert!(root.join("quantized/models--org--q-GPTQ-v2/aaaaaaaaaaaa").exists() && packed.join("models--org--q-GPTQ-v2--aaaaaaaaaaaa-mma").exists());
        // rm FILE.gguf: that file's copies and their packs; the file stays
        let file = cache.join("files/m-Q4_K_M.gguf");
        write(file.clone(), 999);
        let f = file.to_string_lossy().into_owned();
        let gone = remove_in(&f, &m, &cache, &packed).unwrap();
        assert_eq!(gone.iter().map(|g| (g.decoded.is_some(), g.packed.is_some())).collect::<Vec<_>>(), [(false, true), (true, false)]);
        assert!(file.exists() && !other.exists() && !packed.join("gguf--m-Q4_K_M-ffffffffffff-mma").exists());
        assert!(remove_in(&f, &m, &cache, &packed).unwrap_err().contains("no copy decoded from it"));
        std::fs::remove_dir_all(cache).ok();
    }

    #[test]
    fn the_later_manifest_is_the_programs() {
        let make = |d: &str, size: &str| {
            format!("{{\"version\":1,\"updated\":\"{d}\",\"families\":[{{\"name\":\"x\",\"models\":[{{\"size\":\"{size}\",\"repo\":\"a/b\",\"default\":true}}]}}]}}")
        };
        let from = Path::new("models.json");
        // fetched later: it is used; earlier, the same day or none: the program's
        assert_eq!(Manifest::newest(&make("2026-11-20", "own"), Some(&make("2026-12-01", "new")), from).families[0].models[0].size, "new");
        assert_eq!(Manifest::newest(&make("2026-11-20", "own"), Some(&make("2026-10-01", "old")), from).families[0].models[0].size, "own");
        assert_eq!(Manifest::newest(&make("2026-11-20", "own"), Some(&make("2026-11-20", "same")), from).families[0].models[0].size, "own");
        assert_eq!(Manifest::newest(&make("2026-11-20", "own"), Some("not a manifest"), from).families[0].models[0].size, "own");
        assert_eq!(Manifest::newest(&make("2026-11-20", "own"), None, from).families[0].models[0].size, "own");
        // the one in the repository has its date
        assert!(manifest().updated.as_str() >= "2026-11-20");
        assert!(Manifest::parse("{\"version\":1,\"updated\":\"yesterday\",\"families\":[]}").unwrap_err().contains("YYYY-MM-DD"));
    }

    fn sha(b: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn a_manifest_from_the_release_is_kept_only_when_its_sha256_is_the_listed_one_and_it_is_later() {
        let dir = std::env::temp_dir().join(format!("glyd-names-refresh-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dest = dir.join("models.json");
        let body = EMBEDDED.replace("\"updated\": \"2026-12-08\"", "\"updated\": \"2026-12-24\"");
        assert_ne!(body, EMBEDDED);
        let url = "https://example.test/models.json";
        let served = |body: String, sum: String| {
            move |u: &str| -> Result<Vec<u8>, String> {
                if u == url {
                    Ok(body.clone().into_bytes())
                } else if u == format!("{url}.sha256") {
                    Ok(format!("{sum}  models.json\n").into_bytes())
                } else {
                    Err(format!("unexpected {u}"))
                }
            }
        };
        // a wrong sha256: nothing is kept
        let e = refresh_with(&served(body.clone(), "0".repeat(64)), url, &dest, "2026-11-20").unwrap_err();
        assert!(e.contains("not kept") && !dest.exists(), "{e}");
        // not a manifest, though its sha256 is right
        let junk = "{\"version\":9}".to_string();
        assert!(refresh_with(&served(junk.clone(), sha(junk.as_bytes())), url, &dest, "").unwrap_err().contains("update glyd") && !dest.exists());
        // the same date as the one in use: up to date, nothing written
        assert_eq!(refresh_with(&served(EMBEDDED.to_string(), sha(EMBEDDED.as_bytes())), url, &dest, "2026-12-08"), Ok(Refreshed::UpToDate));
        assert!(!dest.exists());
        // later, and listed: kept
        assert_eq!(
            refresh_on(&served(body.clone(), sha(body.as_bytes())), url, &dest, "2026-11-20", "2027-01-01"),
            Ok(Refreshed::Updated { from: "2026-11-20".into(), to: "2026-12-24".into() })
        );
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), body);
        assert!(!dest.with_extension("json.part").exists());
        // a release with no manifest says so
        let none = |_: &str| -> Result<Vec<u8>, String> { Err("not found (the latest release carries no manifest yet)".into()) };
        assert!(refresh_with(&none, url, &dest, "").unwrap_err().contains("carries no manifest yet"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_manifest_dated_in_the_future_is_not_kept() {
        let dir = std::env::temp_dir().join(format!("glyd-names-future-{}", std::process::id()));
        let dest = dir.join("models.json");
        let body = EMBEDDED.replace("\"updated\": \"2026-12-08\"", "\"updated\": \"2099-01-01\"");
        let sum = sha(body.as_bytes());
        let fetch = |u: &str| -> Result<Vec<u8>, String> {
            Ok(if u.ends_with(".sha256") { format!("{sum}  models.json").into_bytes() } else { body.clone().into_bytes() })
        };
        let e = refresh_on(&fetch, "https://x.test/models.json", &dest, "2026-11-20", "2026-12-01").unwrap_err();
        assert!(e.contains("which is after 2026-12-01") && !dest.exists(), "{e}");
        // tomorrow is allowed (a release made in another time zone)
        let near = EMBEDDED.replace("\"updated\": \"2026-12-08\"", "\"updated\": \"2026-12-02\"");
        let sum2 = sha(near.as_bytes());
        let fetch2 = |u: &str| -> Result<Vec<u8>, String> { Ok(if u.ends_with(".sha256") { sum2.clone().into_bytes() } else { near.clone().into_bytes() }) };
        assert!(matches!(refresh_on(&fetch2, "https://x.test/models.json", &dest, "2026-11-20", "2026-12-01"), Ok(Refreshed::Updated { .. })));
        assert_eq!(
            (next_day("2026-12-31"), next_day("2024-02-28"), next_day("2026-02-28"), next_day("2026-04-30")),
            ("2027-01-01".into(), "2024-02-29".into(), "2026-03-01".into(), "2026-05-01".into())
        );
        // today is a date, and it is not before this program was written
        assert!(is_date(&today()) && today().as_str() >= "2026-11-20", "{}", today());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_name_is_looked_up_again_in_the_release_at_most_once_a_day() {
        assert!(refresh_due(None, 1_000_000, false));
        assert!(refresh_due(Some("garbage"), 1_000_000, false));
        assert!(!refresh_due(Some("999000"), 1_000_000, false), "tried a thousand seconds ago");
        assert!(refresh_due(Some("900000"), 1_000_000, false), "tried more than a day ago");
        assert!(!refresh_due(None, 1_000_000, true), "switched off or offline");
    }

    #[test]
    fn deepseek_is_the_v4_flash_the_engine_runs_and_not_a_family_it_does_not() {
        let m = manifest();
        // DeepseekV4ForCausalLM (dynamic/deepseek_v4.rs): V4-Flash-0731; the V4.1 repos are another architecture (DeepseekV41ForCausalLM), which the engine does not run
        assert_eq!(resolve("deepseek", &m).unwrap().unwrap().repo, "deepseek-ai/DeepSeek-V4-Flash-0731");
        assert!(m.families.iter().flat_map(|f| &f.models).all(|e| !e.repo.contains("V4.1")));
    }
}
