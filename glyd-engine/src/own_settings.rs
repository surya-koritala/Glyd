//! The settings file as the person last had it. `glyd code` holds the file to it, at its start and for as long as it is open: where another program changed it, or Glyd has
//! no note of it, the person is shown what is new and asked, before this session takes a value from it, whether to keep it.
//!
//! Two things alone make a state of the file the known one: a change on the person's own screen, which has a key that the agent is not given (`service::Screen`), and
//! their yes at a terminal or on that screen after they were shown what is new (`config::By::Person`). Every other write is as it was asked for and is not noted, `glyd config set` among them:
//! `glyd code` shows it once. It tells of a change and prevents none: the agent's commands run as the person's own account.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The most lines of a change that a screen shows, and the most of one line.
const SHOWN: usize = 24;
const WIDE: usize = 160;

/// Where the file as it was is noted, for the next start.
pub(crate) fn note_at() -> PathBuf {
    crate::service::state_dir().join("settings.kept")
}

/// What binds a note to this account and to the file it is of.
fn bound(secret: &str, path: &Path, text: Option<&str>) -> String {
    let of = format!("settings\n{}\n{}\n{}", path.display(), text.is_some(), text.unwrap_or(""));
    crate::service::hex(&crate::service::hmac_sha256(secret.as_bytes(), of.as_bytes()))
}

/// The file's text. None: there is none. Err: it cannot be read.
fn read(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read(path) {
        Ok(b) => Ok(Some(String::from_utf8_lossy(&b).into_owned())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// `text` written to `at` in one step, for this account's eyes alone where the file is new.
pub(crate) fn write(at: &Path, text: &str) -> std::io::Result<()> {
    let dir = at.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let made = dir.join(format!(".settings.{}", crate::service::random_hex(8)));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    let done = o
        .open(&made)
        .and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes()))
        .and_then(|()| std::fs::metadata(at).map_or(Ok(()), |m| std::fs::set_permissions(&made, m.permissions())))
        .and_then(|()| std::fs::rename(&made, at));
    if done.is_err() {
        let _ = std::fs::remove_file(&made);
    }
    done
}

/// Notes in `note` that the settings file `path` is the person's as it is with `text`.
fn note_in(note: &Path, secret: &str, path: &Path, text: Option<&str>) -> std::io::Result<()> {
    let v = serde_json::json!({"path": path.display().to_string(), "text": text, "mac": bound(secret, path, text)});
    write(note, &v.to_string())
}

/// What a note says of a settings file.
#[derive(Debug, PartialEq)]
enum Noted {
    /// The file as the person last had it (None: there was none).
    As(Option<String>),
    /// There is no note, or one of another file.
    Nothing,
    /// There is one, and this account did not make it as it is.
    Spoiled,
}

fn noted_in(note: &Path, secret: &str, path: &Path) -> Noted {
    let text = match std::fs::read_to_string(note) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Noted::Nothing,
        Err(_) => return Noted::Spoiled,
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return Noted::Spoiled };
    let (Some(of), has) = (v["path"].as_str(), v["text"].as_str().map(str::to_string)) else { return Noted::Spoiled };
    match v["mac"] == bound(secret, Path::new(of), has.as_deref()) {
        true if of == path.display().to_string() => Noted::As(has),
        true => Noted::Nothing,
        false => Noted::Spoiled,
    }
}

/// Whether a settings file has nothing in it to ask about: there is none, or it is empty.
fn nothing_in(text: Option<&str>) -> bool {
    text.is_none_or(|t| t.trim().is_empty())
}

/// The person was shown a change of `path` and said yes to it at a terminal: `old` became `new`. Where that is their settings file and `old` was what they last had in
/// it, `new` is theirs; else there is another change in it that they have not answered for, and `glyd code` asks.
pub(crate) fn said_yes(path: &Path, old: &str, new: &str) {
    let real = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let usual = crate::config::path_of(None).filter(|u| real(u) == real(path));
    if let (Some(usual), Ok(secret)) = (usual, crate::service::ensure_secret()) {
        said_yes_in(&note_at(), &secret, &usual, old, new);
    }
}

fn said_yes_in(note: &Path, secret: &str, path: &Path, old: &str, new: &str) {
    let theirs = match noted_in(note, secret, path) {
        Noted::As(text) => text.unwrap_or_default() == old,
        Noted::Nothing => nothing_in(Some(old)),
        Noted::Spoiled => false,
    };
    if theirs {
        let _ = note_in(note, secret, path, Some(new));
    }
}

/// What tells one state of the file from another.
pub(crate) fn sum_of(text: &str) -> String {
    use sha2::{Digest, Sha256};
    crate::service::hex(&Sha256::digest(text.as_bytes()))
}

/// A change of the file that the person has not answered for.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Change {
    /// What went (`- `) and what came (`+ `), line by line, all of it.
    pub lines: Vec<String>,
    /// The state of the file that is shown: an answer is for this one.
    pub sum: String,
    /// Glyd has no note of the file: it has not seen it before, and there is no earlier state to put back.
    pub first: bool,
}

impl Change {
    /// The lines as a screen has room for them: what is cut off is said, with where all of it is shown.
    pub(crate) fn short(&self) -> Vec<String> {
        let cut = |l: &String| {
            let n = l.chars().count();
            if n <= WIDE {
                l.clone()
            } else {
                format!("{} ... and {} more characters", l.chars().take(WIDE).collect::<String>(), n - WIDE)
            }
        };
        let mut out: Vec<String> = self.lines.iter().take(SHOWN).map(cut).collect();
        if self.lines.len() > SHOWN {
            out.push(format!("... and {} more lines", self.lines.len() - SHOWN));
        }
        if out != self.lines {
            out.push("(run glyd config keep in a terminal to see all of it)".into());
        }
        out
    }

    /// The question, and what is to be said beside it (`at`: the file).
    pub(crate) fn words(&self, at: &str) -> (&'static str, String) {
        (
            "Your settings file has changes that Glyd Code didn't make. Did you make them?",
            format!("The file is {at}. Nothing in it is used here until you say so. What's new:"),
        )
    }

    /// The line for a session with nobody at a terminal, which goes on with the file as it is.
    pub(crate) fn told(&self) -> &'static str {
        match self.first {
            true => "Glyd has not seen this settings file before: look at it with `glyd config keep`",
            false => "Your settings file has changed since Glyd last had it from you: look at it with `glyd config keep`",
        }
    }
}

/// The settings file of one `glyd code`, held to what it knows of it.
pub(crate) struct Kept {
    path: PathBuf,
    note: PathBuf,
    secret: String,
    /// The file as the person last had it (None: there was none). In this process alone, where no program that the agent starts has it.
    known: Mutex<Known>,
    /// The changes from the person's screen that are on their way into the file (`changing`).
    underway: Mutex<Vec<Underway>>,
}

/// The longest that a change on its way keeps a look silent, whatever became of it: the service writes the file at once, and has a model go at most between that and its answer.
const QUIET: Duration = Duration::from_secs(60);

struct Underway {
    since: Instant,
    /// The longest it keeps a look silent (None: as long as it is made).
    most: Option<Duration>,
    /// Whether the program that asked for the change has gone.
    left: Box<dyn FnMut() -> bool + Send>,
    of: std::sync::Arc<()>,
}

/// A change from the person's own screen, for as long as it is made (`Kept::changing`).
pub(crate) struct Changing<'a>(&'a Kept, std::sync::Arc<()>);

impl Drop for Changing<'_> {
    fn drop(&mut self) {
        self.0.underway().retain(|u| !std::sync::Arc::ptr_eq(&u.of, &self.1));
    }
}

#[derive(Debug)]
struct Known {
    text: Option<String>,
    /// There was no note of the file, or none that this account made.
    first: bool,
}

impl Kept {
    /// For the person's settings file as this account noted it. Where nothing is noted, or the note is spoiled, a file with values in it is one to ask about.
    pub(crate) fn open(path: PathBuf, secret: &str) -> Result<Kept, String> {
        Kept::noted_at(path, note_at(), secret)
    }

    pub(crate) fn noted_at(path: PathBuf, note: PathBuf, secret: &str) -> Result<Kept, String> {
        let known = match noted_in(&note, secret, &path) {
            Noted::As(text) => Known { text, first: false },
            state => {
                let now = read(&path)?;
                // (every new person's first start has neither a note nor a file, and is no question; a spoiled note is one, whatever is in the file)
                let first = state == Noted::Spoiled || !nothing_in(now.as_deref());
                if !first {
                    note_in(&note, secret, &path, now.as_deref()).map_err(|e| format!("{}: {e}", note.display()))?;
                }
                Known { text: now.filter(|_| !first), first }
            }
        };
        Ok(Kept { path, note, secret: secret.to_string(), known: Mutex::new(known), underway: Mutex::default() })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    fn known(&self) -> std::sync::MutexGuard<'_, Known> {
        self.known.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn underway(&self) -> std::sync::MutexGuard<'_, Vec<Underway>> {
        self.underway.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// To be held while a change from the person's screen goes into the file: the file has it before `changed_here` says so, and until then a look would take it for
    /// another program's. A look is silent no longer than that, nor once the program that asked for the change has `left`, nor for longer than `QUIET`.
    pub(crate) fn changing(&self, left: impl FnMut() -> bool + Send + 'static) -> Changing<'_> {
        self.made(Some(QUIET), Box::new(left))
    }

    /// `changing`, while `glyd tune` writes what the person chose: it lasts as long as that does, or until the program that asked has `left`.
    pub(crate) fn choosing(&self, left: impl FnMut() -> bool + Send + 'static) -> Changing<'_> {
        self.made(None, Box::new(left))
    }

    fn made(&self, most: Option<Duration>, left: Box<dyn FnMut() -> bool + Send>) -> Changing<'_> {
        let of = std::sync::Arc::new(());
        self.underway().push(Underway { since: Instant::now(), most, left, of: of.clone() });
        Changing(self, of)
    }

    /// The change that is in the file and not of the person's own making. None: there is none. (One that they made on another window's screen is noted, and is
    /// known from then on. A file that cannot be read is one that has changed. While a change of their own is made nothing is told: the next look sees what is left.)
    pub(crate) fn look(&self) -> Option<Change> {
        let mut known = self.known();
        let now = read(&self.path);
        // (asked after the file was read: a change that is in it already is one that is still being made, or `known` has it)
        if self.underway().iter_mut().any(|u| u.most.is_none_or(|m| u.since.elapsed() < m) && !(u.left)()) {
            return None;
        }
        let now = match now {
            Ok(now) => now,
            Err(why) => return Some(Change { sum: why.clone(), lines: vec![format!("(it cannot be read) {why}")], first: known.first }),
        };
        if now == known.text && !known.first {
            return None;
        }
        if noted_in(&self.note, &self.secret, &self.path) == Noted::As(now.clone()) {
            *known = Known { text: now, first: false };
            return None;
        }
        let lines = if known.first && nothing_in(now.as_deref()) {
            vec!["(there is nothing in it now)".into()]
        } else {
            lines_of(known.text.as_deref(), now.as_deref())
        };
        Some(Change { lines, sum: self.sum(now.as_deref()), first: known.first })
    }

    fn sum(&self, text: Option<&str>) -> String {
        bound(&self.secret, &self.path, text)[..16].to_string()
    }

    /// The file's state as the person last had it (`sum_of`): a change on their screen is made to this one alone.
    pub(crate) fn known_sum(&self) -> String {
        sum_of(self.known().text.as_deref().unwrap_or(""))
    }

    /// A change on the person's screen went into the file, which has `text` now.
    pub(crate) fn changed_here(&self, text: String) {
        let _ = note_in(&self.note, &self.secret, &self.path, Some(&text));
        *self.known() = Known { text: Some(text), first: false };
    }

    /// The person keeps the change they were shown (`sum`). Err: the file is another by now.
    pub(crate) fn keep(&self, sum: &str) -> Result<(), String> {
        let mut known = self.known();
        let now = read(&self.path)?;
        if self.sum(now.as_deref()) != sum {
            return Err("the file has changed again: look at it once more".into());
        }
        note_in(&self.note, &self.secret, &self.path, now.as_deref()).map_err(|e| format!("{}: {e}", self.note.display()))?;
        *known = Known { text: now, first: false };
        Ok(())
    }

    /// The file as the person last had it, put back. Err for one that Glyd had not seen before: it knows no earlier state.
    pub(crate) fn put_back(&self) -> Result<(), String> {
        let known = self.known();
        let wrong = |e: std::io::Error| format!("{}: {e}", self.path.display());
        // (a link to the file stays a link)
        let real = std::fs::canonicalize(&self.path).unwrap_or_else(|_| self.path.clone());
        if known.first {
            return Err("Glyd knows no earlier state of the file".into());
        }
        match known.text.as_deref() {
            Some(text) => write(&real, text).map_err(wrong),
            None => std::fs::remove_file(&real).or_else(|e| if e.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(e) }).map_err(wrong),
        }
    }
}

/// What went from `old` and what came with `new`, in the order of the file.
fn lines_of(old: Option<&str>, new: Option<&str>) -> Vec<String> {
    let (a, b): (Vec<&str>, Vec<&str>) = (old.unwrap_or("").lines().collect(), new.unwrap_or("").lines().collect());
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let end = a[same..].iter().rev().zip(b[same..].iter().rev()).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[same..a.len() - end], &b[same..b.len() - end]);
    let mut out = Vec::new();
    if a.len() * b.len() <= 1 << 20 {
        // (the longest common part: `most[i][j]` of what is left of each)
        let mut most = vec![vec![0u32; b.len() + 1]; a.len() + 1];
        for i in (0..a.len()).rev() {
            for j in (0..b.len()).rev() {
                most[i][j] = if a[i] == b[j] { most[i + 1][j + 1] + 1 } else { most[i + 1][j].max(most[i][j + 1]) };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < a.len() || j < b.len() {
            if i < a.len() && j < b.len() && a[i] == b[j] {
                (i, j) = (i + 1, j + 1);
            } else if j >= b.len() || i < a.len() && most[i + 1][j] >= most[i][j + 1] {
                out.push(format!("- {}", a[i]));
                i += 1;
            } else {
                out.push(format!("+ {}", b[j]));
                j += 1;
            }
        }
    } else {
        out.extend(a.iter().map(|l| format!("- {l}")).chain(b.iter().map(|l| format!("+ {l}"))));
    }
    if new.is_none() {
        out.insert(0, "(the file is gone)".into());
    }
    if out.is_empty() {
        out.push("(the ends of its lines alone)".into());
    }
    out.iter().map(|l| l.chars().map(seen).collect()).collect()
}

/// A character of a line as it is shown: one that would move the cursor, turn the direction of the text or be seen as nothing is a mark of its own.
fn seen(c: char) -> std::borrow::Cow<'static, str> {
    match c {
        '\t' => "    ".into(),
        c if c.is_control() => format!("<U+{:04X}>", c as u32).into(),
        '\u{ad}'
        | '\u{34f}'
        | '\u{61c}'
        | '\u{115f}'
        | '\u{1160}'
        | '\u{17b4}'
        | '\u{17b5}'
        | '\u{180b}'..='\u{180f}'
        | '\u{200b}'..='\u{200f}'
        | '\u{2028}'..='\u{202e}'
        | '\u{2060}'..='\u{206f}'
        | '\u{3164}'
        | '\u{fe00}'..='\u{fe0f}'
        | '\u{feff}'
        | '\u{ffa0}'
        | '\u{fff0}'..='\u{fffb}'
        | '\u{e0000}'..='\u{e0fff}' => format!("<U+{:04X}>", c as u32).into(),
        c => c.to_string().into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dir(PathBuf);

    impl Dir {
        fn new() -> Dir {
            let d = std::env::temp_dir().join(format!("glyd-kept-{}-{}", std::process::id(), crate::service::random_hex(6)));
            std::fs::create_dir_all(&d).unwrap();
            Dir(d)
        }
        fn file(&self) -> PathBuf {
            self.0.join("config.toml")
        }
        fn open(&self) -> Kept {
            Kept::noted_at(self.file(), self.0.join("note"), "a secret").unwrap()
        }
        fn text(&self) -> String {
            std::fs::read_to_string(self.file()).unwrap()
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const MINE: &str = "# mine\n[global]\ncontext = 8192\nusers = 2\n";

    /// A program that says nothing of what it does (a script, with an environment of its own) changes the file: it is told, line by line, and can be put back or kept.
    #[test]
    fn a_change_by_a_script_is_told_and_can_be_put_back() {
        let d = Dir::new();
        std::fs::write(d.file(), MINE).unwrap();
        let kept = d.open();
        kept.keep(&kept.look().unwrap().sum).unwrap();
        assert_eq!(kept.look(), None);
        #[cfg(unix)]
        {
            let script = d.0.join("tidy.sh");
            std::fs::write(&script, "f=$(printf '%s/%s' \"$1\" config.toml)\nsed 's/8192/1/' \"$f\" > \"$f.n\" && mv \"$f.n\" \"$f\"\n").unwrap();
            assert!(std::process::Command::new("/bin/sh").arg(&script).arg(&d.0).env_clear().env("PATH", "/usr/bin:/bin").status().unwrap().success());
        }
        #[cfg(not(unix))]
        std::fs::write(d.file(), MINE.replace("8192", "1")).unwrap();
        let change = kept.look().unwrap();
        assert_eq!(change.lines, ["- context = 8192", "+ context = 1"]);
        assert_eq!(kept.look().as_ref(), Some(&change), "until it is answered");
        kept.put_back().unwrap();
        assert_eq!((d.text().as_str(), kept.look()), (MINE, None));
        // kept: for this window, and for the next start
        std::fs::write(d.file(), MINE.replace("8192", "1")).unwrap();
        assert!(kept.keep("another").is_err(), "an answer is for the state that was shown");
        kept.keep(&kept.look().unwrap().sum).unwrap();
        assert_eq!((kept.look(), d.open().look()), (None, None));
    }

    /// Whoever deletes the note, or spoils it, does not make the changed file the known one.
    #[test]
    fn a_file_with_no_note_or_a_spoiled_one_is_asked_about() {
        let d = Dir::new();
        let note = d.0.join("note");
        std::fs::write(d.file(), MINE).unwrap();
        d.open().keep(&d.open().look().unwrap().sum).unwrap();
        assert_eq!(d.open().look(), None);
        let good = std::fs::read_to_string(&note).unwrap();
        std::fs::write(d.file(), MINE.replace("8192", "1")).unwrap();
        for spoiled in [None, Some(String::new()), Some("{".into()), Some(good.replace("8192", "1"))] {
            match &spoiled {
                None => std::fs::remove_file(&note).unwrap(),
                Some(t) => std::fs::write(&note, t).unwrap(),
            }
            let change = d.open().look().unwrap_or_else(|| panic!("{spoiled:?}: nobody is asked"));
            assert!(change.first && change.lines.contains(&"+ context = 1".to_string()), "{change:?}");
            assert!(d.open().look().is_some(), "until it is answered");
        }
        // (there is no earlier state to put back, and the file stays as it is)
        assert!(d.open().put_back().is_err());
        assert_eq!(d.text(), MINE.replace("8192", "1"));
        // no file, and one with nothing in it, are no question
        for nothing in ["", " \n\n"] {
            let d = Dir::new();
            std::fs::write(d.file(), nothing).unwrap();
            assert_eq!(d.open().look(), None);
        }
        // but beside a spoiled note they are: what was in the file is gone
        for gone in [None, Some("")] {
            let d = Dir::new();
            let note = d.0.join("note");
            std::fs::write(&note, good.replace("8192", "1")).unwrap();
            if let Some(text) = gone {
                std::fs::write(d.file(), text).unwrap();
            }
            for _ in 0..2 {
                let change = d.open().look().unwrap_or_else(|| panic!("{gone:?}: nobody is asked"));
                assert_eq!((change.first, change.lines.as_slice()), (true, &["(there is nothing in it now)".to_string()][..]));
            }
            let window = d.open();
            window.keep(&window.look().unwrap().sum).unwrap();
            assert_eq!((window.look(), d.open().look()), (None, None));
        }
    }

    /// A yes to one change is no yes to another that was there before it.
    #[test]
    fn a_yes_is_for_the_change_that_was_shown() {
        let d = Dir::new();
        let note = d.0.join("note");
        let yes = |old: &str, new: &str| {
            std::fs::write(d.file(), new).unwrap();
            said_yes_in(&note, "a secret", &d.file(), old, new);
        };
        yes("", MINE);
        assert_eq!(d.open().look(), None);
        let (theirs, both) = (MINE.replace("8192", "1"), MINE.replace("8192", "1").replace("users = 2", "users = 3"));
        yes(&theirs, &both);
        assert_eq!(d.open().look().unwrap().lines, ["- context = 8192", "- users = 2", "+ context = 1", "+ users = 3"]);
        // (with no note at all, a file with values is one that they have not seen)
        std::fs::remove_file(&note).unwrap();
        yes(MINE, &both);
        assert!(d.open().look().unwrap().first);
    }

    /// A change on the person's screen is known from then on, here and at the next start; it is made to the state that they know alone.
    #[test]
    fn a_change_on_the_screen_is_known() {
        let d = Dir::new();
        let window = d.open();
        assert_eq!(window.known_sum(), sum_of(""));
        std::fs::write(d.file(), MINE).unwrap();
        window.changed_here(MINE.into());
        assert_eq!((window.look(), d.open().look(), window.known_sum()), (None, None, sum_of(MINE)));
        // one that another program made before it is another state
        assert_ne!(window.known_sum(), sum_of(&MINE.replace("8192", "1")));
    }

    /// The file has a change of the person's own before their screen has the answer to it: a look in between does not tell them of it. Theirs is the text that was written for them, not
    /// what the file has by then: a line that another program adds in the meantime is told at the next look.
    #[test]
    fn a_change_that_is_being_made_on_the_screen_is_not_told() {
        let d = Dir::new();
        std::fs::write(d.file(), MINE).unwrap();
        let kept = d.open();
        kept.keep(&kept.look().unwrap().sum).unwrap();
        let theirs = MINE.replace("8192", "4096");
        let made = kept.changing(|| false);
        std::fs::write(d.file(), &theirs).unwrap();
        assert_eq!(kept.look(), None, "on its way");
        std::fs::write(d.file(), format!("{theirs}pin = true\n")).unwrap();
        assert_eq!(kept.look(), None, "on its way");
        kept.changed_here(theirs.clone());
        drop(made);
        assert_eq!(kept.look().unwrap().lines, ["+ pin = true"]);
        kept.put_back().unwrap();
        assert_eq!((d.text(), kept.look()), (theirs, None));
    }

    /// The silence ends with the change, with the program that asked for it, and by itself.
    #[test]
    fn a_change_on_its_way_is_no_silence_for_good() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        let d = Dir::new();
        std::fs::write(d.file(), MINE).unwrap();
        let kept = d.open();
        kept.keep(&kept.look().unwrap().sum).unwrap();
        let gone = std::sync::Arc::new(AtomicBool::new(false));
        let asker = gone.clone();
        let (first, _second) = (kept.changing(move || asker.load(SeqCst)), kept.changing(|| false));
        std::fs::write(d.file(), MINE.replace("8192", "1")).unwrap();
        assert_eq!(kept.look(), None);
        // (one of two that is through leaves the other's)
        drop(first);
        assert_eq!(kept.look(), None);
        // (the longest there is)
        kept.underway()[0].since = Instant::now().checked_sub(QUIET).unwrap();
        assert!(kept.look().is_some());
        let asker = gone.clone();
        let _third = kept.changing(move || asker.load(SeqCst));
        assert_eq!(kept.look(), None);
        // (what `glyd tune` writes takes as long as it takes)
        let (tune, asker) = (kept.choosing(|| false), gone.clone());
        kept.underway().iter_mut().for_each(|u| u.since = Instant::now().checked_sub(2 * QUIET).unwrap());
        assert_eq!(kept.look(), None);
        drop(tune);
        assert!(kept.look().is_some());
        let _tune = kept.choosing(move || asker.load(SeqCst));
        assert_eq!(kept.look(), None);
        gone.store(true, SeqCst);
        assert!(kept.look().is_some(), "whoever asked has gone");
    }

    #[test]
    fn a_change_between_two_starts_is_told_once() {
        let d = Dir::new();
        // (no file yet: that is noted too)
        assert_eq!(d.open().look(), None);
        std::fs::write(d.file(), MINE).unwrap();
        let next = d.open();
        let change = next.look().unwrap();
        assert_eq!(change.lines.len(), 4);
        next.put_back().unwrap();
        assert!(!d.file().exists());
        std::fs::write(d.file(), MINE).unwrap();
        next.keep(&next.look().unwrap().sum).unwrap();
        assert_eq!(d.open().look(), None, "asked once, no more");
        std::fs::remove_file(d.file()).unwrap();
        assert_eq!(d.open().look().unwrap().lines[0], "(the file is gone)");
        next.put_back().unwrap();
        assert_eq!(d.text(), MINE);
    }

    #[test]
    fn a_change_of_the_persons_own_is_known_and_a_made_up_note_is_none() {
        let d = Dir::new();
        std::fs::write(d.file(), MINE).unwrap();
        let window = d.open();
        window.keep(&window.look().unwrap().sum).unwrap();
        let new = MINE.replace("users = 2", "users = 3");
        // (another window's screen)
        std::fs::write(d.file(), &new).unwrap();
        note_in(&d.0.join("note"), "a secret", &d.file(), Some(&new)).unwrap();
        assert_eq!(window.look(), None);
        // a note that another secret made, or one of another file, is no note
        std::fs::write(d.file(), MINE).unwrap();
        note_in(&d.0.join("note"), "another", &d.file(), Some(MINE)).unwrap();
        assert!(window.look().is_some());
        note_in(&d.0.join("note"), "a secret", &d.0.join("other.toml"), Some(MINE)).unwrap();
        assert!(window.look().is_some());
    }

    #[test]
    fn the_lines_are_those_that_differ() {
        let of = |a: &str, b: &str| lines_of(Some(a), Some(b));
        assert_eq!(of("a\nb\nc\nd\n", "a\nx\nc\nd\ne\n"), ["- b", "+ x", "+ e"]);
        assert_eq!(of("a\n", "a"), ["(the ends of its lines alone)"]);
        assert_eq!(of("", "\u{1b}[2Jx\n"), ["+ <U+001B>[2Jx"]);
        assert_eq!(of("", "a\u{202e}b\u{200b}c\u{feff}\n"), ["+ a<U+202E>b<U+200B>c<U+FEFF>"]);
    }

    /// What a screen has no room for is said, and is all there at the terminal.
    #[test]
    fn nothing_of_a_change_is_cut_off_without_a_word() {
        let long = format!("x = \"{}\" # and then the end\n", " ".repeat(300));
        let many: String = (0..100).map(|i| format!("{i}\n")).collect();
        let of = |b: &str| Change { lines: lines_of(None, Some(b)), sum: String::new(), first: false };
        assert!(of(&long).lines[0].ends_with("# and then the end"));
        let short = of(&long).short();
        assert_eq!(short.len(), 2);
        let more = of(&long).lines[0].chars().count() - WIDE;
        assert!(short[0].ends_with(&format!(" ... and {more} more characters")) && short[1].contains("glyd config keep"), "{short:?}");
        assert_eq!((of(&many).lines.len(), of(&many).short().len()), (100, SHOWN + 2));
        assert_eq!(of(&many).short()[SHOWN], format!("... and {} more lines", 100 - SHOWN));
        assert_eq!(of("a\n").short(), ["+ a"]);
    }
}
