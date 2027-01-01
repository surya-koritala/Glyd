//! What the terminal shows while things start (stderr: stdout is the answer's): lines, a status line that is replaced by the next, one download or work bar, and the plain-words refusal.
//! Text goes out cleaned of control characters (a model's text or a server's error must not move the cursor or set the title).

use std::io::{IsTerminal, Write};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The exit status of a refusal that says this engine cannot run this model on this computer, before it is up (a model of another kind, a GPU or a driver it has not run on, a model that
/// does not fit, a KV cache that refuses the model): not supported here (`glyd supports MODEL` says it before anything is downloaded). Every other refusal is 1.
pub const CANNOT: i32 = 3;

/// The exit status of a server whose GPU's context was lost while it ran (a sticky device error, `ffi::Error::sticky`: an illegal address in a kernel, a launch that failed, the GPU gone):
/// nothing more runs on that context, so the server ends. The service sees the program gone and starts the model again at the next request for it (src/service.rs `Pool::acquire`).
pub const DEVICE_LOST: i32 = 4;

/// The exit status of a server whose step watchdog fired: a round of its scheduler ran past the bound (`--watchdog-timeout`; src/server/watchdog.rs), so the
/// engine is stuck. The service starts the model again at the next request for it, as after `DEVICE_LOST`.
pub const STEP_HUNG: i32 = 5;

/// Why a command stops, in words, and what to do about it.
#[derive(Debug)]
pub struct Refusal {
    pub what: String,
    pub fix: String,
    /// The exit status: 1, or `CANNOT`.
    pub code: i32,
}

impl Refusal {
    pub fn new(what: impl Into<String>, fix: impl Into<String>) -> Refusal {
        Refusal { what: what.into(), fix: fix.into(), code: 1 }
    }

    /// A refusal of status `CANNOT`.
    pub fn unsupported(what: impl Into<String>, fix: impl Into<String>) -> Refusal {
        Refusal { code: CANNOT, ..Refusal::new(what, fix) }
    }
}

impl From<crate::ffi::Error> for Refusal {
    fn from(e: crate::ffi::Error) -> Refusal {
        Refusal::new(e.msg, "")
    }
}

impl From<crate::hub::HubError> for Refusal {
    fn from(e: crate::hub::HubError) -> Refusal {
        Refusal::new(e.to_string(), "")
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.what)?;
        if !self.fix.is_empty() {
            write!(f, ": {}", self.fix)?;
        }
        Ok(())
    }
}

pub type Done<T> = std::result::Result<T, Refusal>;

/// `text` without its control characters (the newline and the tab stay; ESC and the C1 range go, so no escape sequence survives).
pub fn clean(text: &str) -> String {
    text.chars().filter(|&c| c == '\n' || c == '\t' || !(c.is_control())).collect()
}

/// Bytes as GB, one decimal ("16.4 GB"), 1 GB = 10^9 bytes (what a disk and the Hub say).
pub fn gb(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1} GB", n as f64 / 1e9)
    } else {
        format!("{:.0} MB", n as f64 / 1e6)
    }
}

/// "6.9 of 16.4 GB": two sizes in the unit of the second, as short as a progress line wants.
pub fn of(done: u64, total: u64) -> String {
    if total >= 1_000_000_000 {
        format!("{:.1} of {:.1} GB", done as f64 / 1e9, total as f64 / 1e9)
    } else {
        format!("{:.0} of {:.0} MB", done as f64 / 1e6, total as f64 / 1e6)
    }
}

/// "6.9/16.4 GB" (the same as `of`, shorter).
pub fn of_short(done: u64, total: u64) -> String {
    if total >= 1_000_000_000 {
        format!("{:.1}/{:.1} GB", done as f64 / 1e9, total as f64 / 1e9)
    } else {
        format!("{:.0}/{:.0} MB", done as f64 / 1e6, total as f64 / 1e6)
    }
}

/// Bytes as GiB, one decimal, for what a GPU says ("22.5 GiB").
pub fn gib(n: u64) -> String {
    format!("{:.1} GiB", n as f64 / (1u64 << 30) as f64)
}

pub fn fmt_time(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// How many columns the terminal of the standard error has: 80 where it does not say.
fn columns() -> usize {
    crate::os::columns().or_else(|| std::env::var("COLUMNS").ok()?.parse().ok()).filter(|n| *n > 0).unwrap_or(80)
}

/// `text` for the terminal of the standard error, each of its lines broken between words where it is longer than the terminal is wide: a terminal breaks it anywhere, in the middle of
/// a path. Where the standard error is no terminal it is `text`.
pub fn wrapped(text: &str) -> String {
    if std::io::stderr().is_terminal() {
        folded(text, columns())
    } else {
        text.to_string()
    }
}

/// `text` with no line longer than `width`, but for a word that is; what goes on begins as far in as its line does.
fn folded(text: &str, width: usize) -> String {
    let long = |s: &str| s.chars().count();
    let mut out: Vec<String> = Vec::new();
    for line in text.split('\n') {
        let words = line.trim_start();
        let inner = &line[..line.len() - words.len()];
        if long(line) <= width {
            out.push(line.to_string());
            continue;
        }
        let mut now = inner.to_string();
        for word in words.split(' ') {
            if long(&now) > long(inner) && long(&now) + 1 + long(word) > width {
                out.push(std::mem::replace(&mut now, inner.to_string()));
            }
            if long(&now) > long(inner) {
                now.push(' ');
            }
            now.push_str(word);
        }
        out.push(now);
    }
    out.join("\n")
}

/// Whether the lines of a load are kept back (`be_brief`).
static BRIEF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// From here on this program says of a load what a person waits for, and keeps the lines about its plan for a refusal or a question (`Ui::line`, `Ui::tell`): a chat for which no
/// model was named. `glyd run MODEL` and `glyd fit` say all of it.
pub fn be_brief() {
    BRIEF.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn brief() -> bool {
    BRIEF.load(std::sync::atomic::Ordering::Relaxed)
}

pub struct Ui {
    tty: bool,
    live: bool,
    moving: Option<Moving>,
    quiet: bool,
    /// The lines that were not printed, where this program is brief, or a person is asked for something (`at_the_prompt`).
    kept: Option<Vec<String>>,
    /// The lines said so far, where a test listens (`Ui::listening`); nothing is printed then.
    #[cfg(test)]
    heard: Option<Vec<String>>,
}

impl Default for Ui {
    fn default() -> Ui {
        Ui::new()
    }
}

impl Ui {
    pub fn new() -> Ui {
        Ui {
            tty: std::io::stderr().is_terminal() && std::env::var("TERM").map_or(true, |t| t != "dumb"),
            live: false,
            moving: None,
            quiet: false,
            kept: brief().then(Vec::new),
            #[cfg(test)]
            heard: None,
        }
    }

    /// A Ui that prints nothing (a one-shot answer's progress where the caller wants only the answer).
    pub fn silent() -> Ui {
        Ui {
            tty: false,
            live: false,
            moving: None,
            quiet: true,
            kept: None,
            #[cfg(test)]
            heard: None,
        }
    }

    /// A Ui that prints nothing and keeps its lines (`heard`): a test's, of what a path says.
    #[cfg(test)]
    pub(crate) fn listening() -> Ui {
        Ui { heard: Some(Vec::new()), ..Ui::silent() }
    }

    /// The lines said to a listening Ui, in order (a status line is not one).
    #[cfg(test)]
    pub(crate) fn heard(&self) -> &[String] {
        self.heard.as_deref().unwrap_or(&[])
    }

    pub fn tty(&self) -> bool {
        self.tty
    }

    fn write(&self, text: &str) {
        if self.quiet {
            return;
        }
        let mut e = std::io::stderr();
        let _ = e.write_all(text.as_bytes());
        let _ = e.flush();
    }

    fn clear(&mut self) {
        self.moving = None;
        if self.live {
            self.write("\r\x1b[K");
            self.live = false;
        }
    }

    /// A line about what is loaded and how. Where this program is brief, and under a prompt, it is kept for a refusal.
    pub fn line(&mut self, text: &str) {
        match &mut self.kept {
            Some(kept) => {
                crate::status::STATUS.beat();
                kept.push(text.to_string());
            }
            None => self.tell(text),
        }
    }

    /// A line for the person, brief or not. A line that moves goes on under it.
    pub fn tell(&mut self, text: &str) {
        crate::status::STATUS.beat();
        #[cfg(test)]
        if let Some(h) = self.heard.as_mut() {
            h.push(clean(text));
        }
        let text = format!("{}\n", clean(text));
        match &self.moving {
            Some(m) => m.above(|| self.write(&text)),
            None => {
                self.clear();
                self.write(&text);
            }
        }
    }

    /// The person is asked for a line from here on: `line` prints nothing under what they are asked with.
    pub fn at_the_prompt(&mut self) {
        self.clear();
        self.kept.get_or_insert_default();
    }

    pub fn note(&mut self, text: &str) {
        self.tell(&format!("Note: {text}"));
    }

    /// A line the next one replaces (a terminal only; elsewhere nothing is printed until `line`).
    pub fn status(&mut self, text: &str) {
        crate::status::STATUS.beat(); // (a sign of life to the program that started the engine, on a terminal or not)
        self.moving = None;
        if self.tty {
            let t: String = clean(text).chars().take(columns().saturating_sub(1)).collect();
            self.write(&format!("\r\x1b[K{t}"));
            self.live = true;
        }
    }

    /// A line that moves until the next one of its kind, or `clear_live`, for work that takes a while and says nothing of how far it is (`Moving`).
    pub fn moving(&mut self, text: &str) {
        self.moving_of(text, None);
    }

    /// `moving` for work of which `so_far` says how much is done: that, and how long it still takes, stand behind the text.
    pub fn moving_of(&mut self, text: &str, so_far: Option<SoFar>) {
        crate::status::STATUS.beat();
        self.clear();
        if self.tty && !self.quiet {
            self.moving = Some(Moving::on_the_terminal(text, so_far));
        }
    }

    /// The status line (a progress bar, a line that moves) taken off the terminal: what it waited for is there, or a refusal is said some other way.
    pub fn clear_live(&mut self) {
        self.clear();
    }

    /// The lines kept so far: a refusal or a question is about them.
    pub fn say_kept(&mut self) {
        for l in self.kept.as_mut().map(std::mem::take).unwrap_or_default() {
            self.tell(&l);
        }
    }

    pub fn refuse(&mut self, r: &Refusal) {
        self.clear();
        self.say_kept();
        self.tell(&format!("glyd: {}.", r.what.trim_end_matches('.')));
        for l in r.fix.lines() {
            self.tell(&format!("  {l}"));
        }
    }
}

/// The last line of the terminal while something is waited for: a mark that turns, what is done now, and the seconds of the wait, so that it is seen to go on. It is
/// taken away when this is dropped. A wait that is over in its first moments shows none.
pub struct Moving {
    shared: Arc<(Mutex<Line>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// It is one of `WAITING`.
    counted: bool,
}

/// How many moving lines there are for a person at the terminal, those kept back behind a question among them.
static WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a person at the terminal is told by a moving line what is done now, or is reading a question: what the work itself would say of its steps is then in the way.
pub fn waiting() -> bool {
    WAITING.load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// How much is done of something, and of how much: bytes. None: that cannot be said (yet). It is asked at each turn of the line, and answers at once.
pub type SoFar = Box<dyn FnMut() -> Option<(u64, u64)> + Send>;

struct Line {
    text: String,
    over: bool,
    shown: bool,
    out: Box<dyn FnMut(&str) + Send>,
}

impl Line {
    fn erase(&mut self) {
        if std::mem::take(&mut self.shown) {
            (self.out)("\r\x1b[K");
        }
    }
}

/// `text` as it stands before the seconds.
fn said(text: &str) -> String {
    clean(text).trim_end_matches('.').to_string()
}

impl Moving {
    /// The time between two turns of the mark, and how many of them a wait has before it is shown.
    const TURN: Duration = Duration::from_millis(120);
    const FIRST: usize = 3;

    /// On the terminal of the standard error, where it is one; else nothing is printed.
    pub fn start(text: &str) -> Moving {
        Moving::start_of(text, None)
    }

    /// `start` for work of which `so_far` says how much is done.
    pub fn start_of(text: &str, so_far: Option<SoFar>) -> Moving {
        match Ui::new().tty {
            true => Moving::on_the_terminal(text, so_far).counted(),
            false => Moving::unseen(),
        }
    }

    /// Nothing is printed: of work behind a question.
    pub fn silent() -> Moving {
        Moving::unseen().counted()
    }

    fn unseen() -> Moving {
        let line = Line { text: String::new(), over: true, shown: false, out: Box::new(|_| {}) };
        Moving { shared: Arc::new((Mutex::new(line), Condvar::new())), thread: None, counted: false }
    }

    fn counted(mut self) -> Moving {
        WAITING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.counted = true;
        self
    }

    fn on_the_terminal(text: &str, so_far: Option<SoFar>) -> Moving {
        Moving::to(
            text,
            so_far,
            Box::new(|s| {
                let mut e = std::io::stderr();
                let _ = e.write_all(s.as_bytes());
                let _ = e.flush();
            }),
        )
    }

    fn to(text: &str, mut so_far: Option<SoFar>, out: Box<dyn FnMut(&str) + Send>) -> Moving {
        let shared = Arc::new((Mutex::new(Line { text: said(text), over: false, shown: false, out }), Condvar::new()));
        let theirs = shared.clone();
        let since = Instant::now();
        let mut to_go = ToGo::default();
        let turns = move || {
            let (line, told) = &*theirs;
            let mut l = line.lock().unwrap_or_else(|p| p.into_inner());
            for turn in 0usize.. {
                l = told.wait_timeout_while(l, Moving::TURN, |l| !l.over).unwrap_or_else(|p| p.into_inner()).0;
                if l.over {
                    return;
                }
                let now = since.elapsed().as_secs_f64();
                let behind = so_far.as_mut().and_then(|f| f()).map_or(String::new(), |(done, all)| done_and_left(&mut to_go, now, done, all));
                if turn >= Moving::FIRST {
                    let t = format!("{} {}{behind}, {}", ['|', '/', '-', '\\'][turn % 4], l.text, fmt_time(now));
                    let t: String = t.chars().take(columns().saturating_sub(1)).collect();
                    (l.out)(&format!("\r\x1b[K{t}"));
                    l.shown = true;
                }
            }
        };
        Moving { shared, thread: std::thread::Builder::new().name("moving-line".into()).spawn(turns).ok(), counted: false }
    }

    fn line(&self) -> std::sync::MutexGuard<'_, Line> {
        self.shared.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// What is done now.
    pub fn say(&self, text: &str) {
        self.line().text = said(text);
    }

    /// `print` with the line out of its way: what it prints stays above.
    pub fn above(&self, print: impl FnOnce()) {
        let mut l = self.line();
        l.erase();
        print();
    }
}

impl Drop for Moving {
    fn drop(&mut self) {
        if self.counted {
            WAITING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.line().over = true;
        self.shared.1.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.line().erase();
    }
}

/// How far something is, `done` of `all` bytes `now` seconds after its start, and how long it still takes where that is known: ` (9.1/17 GB, 8s left)`.
fn done_and_left(to_go: &mut ToGo, now: f64, done: u64, all: u64) -> String {
    let left = to_go.at(now, done, all.saturating_sub(done)).map(|s| format!(", {} left", fmt_time(s))).unwrap_or_default();
    format!(" ({}{left})", of_short(done, all))
}

/// The seconds at the start of a line that say nothing of its pace: a connection gets faster by the second.
const WARM: f64 = 2.0;
/// The seconds that a pace is watched for before a time is said by it.
const SURE: f64 = 8.0;
/// The last seconds of the line that the time goes by.
const LAST: f64 = 30.0;
/// Where nothing came for so many seconds the line stands: no time is said, and the rest of the wait is not held against the pace.
const STANDS: f64 = 4.0;

/// How long what is still to come takes. `clock` counts the seconds in which something came, `ticks` has what had come at each.
#[derive(Default)]
struct ToGo {
    clock: f64,
    came: f64,
    ticks: Vec<(f64, u64)>,
}

impl ToGo {
    /// The seconds to go for `left` more bytes, `came` of them being in `now` seconds after the start: none where that cannot be said yet, or not now.
    fn at(&mut self, now: f64, came: u64, left: u64) -> Option<f64> {
        match self.ticks.last() {
            Some(&(_, was)) if came <= was => {}
            was => {
                if was.is_some() {
                    self.clock += (now - self.came).min(STANDS);
                }
                self.came = now;
                self.ticks.push((self.clock, came));
            }
        }
        let from = (self.clock - LAST).max(WARM);
        if self.clock < SURE || now - self.came > STANDS || left == 0 {
            return None;
        }
        let gone = self.ticks.iter().take_while(|t| t.0 < from).count();
        self.ticks.drain(..gone);
        let (since, had) = self.ticks[0];
        let rate = came.saturating_sub(had) as f64 / (self.clock - since);
        (rate > 1e5).then(|| left as f64 / rate)
    }
}

/// One bar: what is done of the total, at what rate, how long to go (a line at each 10% where there is no terminal).
pub struct Bar {
    title: String,
    total: u64,
    done: u64,
    tenth: u64,
    begun: Instant,
    ticks: Vec<(f64, u64)>,
    to_go: ToGo,
    /// How much of what is done was here before, and is no part of the rate (`Hub::here`).
    pub here: u64,
    /// The seconds to go where the work itself tells them (`left_of`; none yet within it), in place of the bytes' pace.
    pub left: Option<Option<f64>>,
}

/// The seconds to go where `done` parts of `of`, all of about one size, took `took` seconds, the last of them `since` seconds ago: none before two are done, and none after the last.
pub fn left_of(done: usize, of: usize, took: f64, since: f64) -> Option<f64> {
    (done >= 2 && done < of).then(|| (took / done as f64 * (of - done) as f64 - since).max(0.0))
}

impl Bar {
    pub fn new(title: &str, total: u64) -> Bar {
        Bar {
            title: title.to_string(),
            total: total.max(1),
            done: 0,
            tenth: 0,
            begun: Instant::now(),
            ticks: Vec::new(),
            to_go: ToGo::default(),
            here: 0,
            left: None,
        }
    }

    pub fn update(&mut self, ui: &mut Ui, done: u64, final_: bool) {
        self.done = done.min(self.total).max(self.done);
        // (a load a program watches is told the bytes: src/load_watch.rs)
        crate::load_watch::files(self.done, self.total);
        let tenth = (self.done as f64 / self.total as f64 * 10.0) as u64;
        if ui.tty() {
            let rest = self.rest(self.begun.elapsed().as_secs_f64(), final_);
            // the title gives way where the line would be wider than the terminal
            let room = columns().saturating_sub(1).saturating_sub(rest.chars().count());
            let title: String =
                if self.title.chars().count() > room { self.title.chars().take(room.saturating_sub(1)).collect::<String>() + "~" } else { self.title.clone() };
            ui.status(&format!("{title}{rest}"));
        } else {
            let paced = self.to_go.at(self.begun.elapsed().as_secs_f64(), self.done.saturating_sub(self.here), self.total - self.done);
            let to_go = self.left.unwrap_or(paced);
            if tenth > self.tenth {
                self.tenth = tenth;
                ui.line(&self.tenths(to_go));
            }
        }
    }

    /// The line at each tenth where there is no terminal: how far it is, and the time to go where it is known.
    fn tenths(&self, to_go: Option<f64>) -> String {
        let left = to_go.map(|s| format!(", {} left", fmt_time(s))).unwrap_or_default();
        format!("{}: {}% ({} of {}{left})", self.title, self.tenth * 10, gb(self.done), gb(self.total))
    }

    /// What stands behind the title `now` seconds after the start: how far it is, and the rate and the time to go where they are known.
    fn rest(&mut self, now: f64, final_: bool) -> String {
        let came = self.done.saturating_sub(self.here);
        self.ticks.retain(|t| now - t.0 < 8.0);
        self.ticks.push((now, came));
        let (since, had) = self.ticks[0];
        let rate = if now > since { came.saturating_sub(had) as f64 / (now - since) } else { 0.0 };
        let paced = self.to_go.at(now, came, self.total - self.done);
        let to_go = self.left.unwrap_or(paced);
        let tail = if self.done >= self.total && !final_ {
            " finishing...".to_string()
        } else {
            let speed = if rate > 1e5 { format!(" {:.0} MB/s", rate / 1e6) } else { String::new() };
            speed + &to_go.map(|s| format!(" {} left", fmt_time(s))).unwrap_or_default()
        };
        let (width, frac) = (16usize, self.done as f64 / self.total as f64);
        let hashes = ((frac * width as f64) as usize).min(width);
        format!(" [{}{}] {:3.0}% {}{tail}", "#".repeat(hashes), " ".repeat(width - hashes), frac * 100.0, of_short(self.done, self.total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path is never broken, whatever the terminal's width, nor any other word; a line that is short enough is as it was, and what goes on is as far in as its line.
    #[test]
    fn a_line_is_broken_between_its_words() {
        let said = "It is not on this computer yet: a download of 55 MB, checked as Glyd's other files are, into ~/.cache/glyd/programs. glyd code --remove takes it away again.\n   a list's\n";
        for width in 24..200 {
            let got = folded(said, width);
            assert!(got.lines().all(|l| l.chars().count() <= width), "{width}: {got}");
            assert!(got.contains("~/.cache/glyd/programs."), "{width}: {got}");
            assert_eq!(got.split_whitespace().collect::<Vec<_>>(), said.split_whitespace().collect::<Vec<_>>(), "{width}");
            assert!(got.ends_with("\n   a list's\n"), "{width}: {got}");
        }
        assert_eq!(folded("  1  one two three", 12), "  1  one two\n  three");
        assert_eq!(folded("a /one/long/path/of/its/own b", 10), "a\n/one/long/path/of/its/own\nb");
    }

    #[test]
    fn a_tenth_says_how_far_it_is_and_the_time_to_go() {
        let b = Bar { done: 6_000_000_000, tenth: 3, ..Bar::new("Packing M's experts", 20_000_000_000) };
        assert_eq!(b.tenths(None), format!("Packing M's experts: 30% ({} of {})", gb(6_000_000_000), gb(20_000_000_000)));
        assert!(b.tenths(Some(130.0)).ends_with(&format!("of {}, 2m10s left)", gb(20_000_000_000))));
    }

    /// Parts that take eight seconds each: the time to go is theirs, and runs down within a part.
    #[test]
    fn the_time_to_go_of_slow_parts_is_the_parts_own() {
        assert_eq!((left_of(0, 62, 0.0, 3.0), left_of(1, 62, 8.0, 0.0), left_of(62, 62, 496.0, 0.0)), (None, None, None));
        assert_eq!((left_of(12, 62, 96.0, 0.0), left_of(12, 62, 96.0, 5.0), left_of(61, 62, 488.0, 20.0)), (Some(400.0), Some(395.0), Some(0.0)));
        let mut b = Bar { done: 4, left: Some(Some(395.0)), ..Bar::new("Packing", 10) };
        assert!(b.rest(1.0, false).ends_with(" 6m35s left"));
    }

    /// A wait that nothing else tells of is seen to go on: the mark turns and the seconds are counted beside what is done now, a line printed meanwhile stands above
    /// it, and nothing of it is left at the end. A short wait shows nothing.
    #[test]
    fn a_wait_has_a_line_that_moves_and_goes() {
        let seen = Arc::new(Mutex::new(String::new()));
        let to = |text: &str| {
            let s = seen.clone();
            Moving::to(text, None, Box::new(move |t| s.lock().unwrap().push_str(t)))
        };
        let until = |what: &dyn Fn(&str) -> bool| {
            let end = Instant::now() + Duration::from_secs(20);
            while !what(&seen.lock().unwrap()) {
                assert!(Instant::now() < end, "{:?}", seen.lock().unwrap());
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let m = to("looking at a\x1b[31m:8b (1 of 2)...");
        for mark in ["|", "/", "-", "\\"] {
            until(&|s| s.contains(&format!("\r\x1b[K{mark} looking at a[31m:8b (1 of 2), ")));
        }
        until(&|s| (1..20).any(|n| s.contains(&format!("(1 of 2), {n}s"))));
        m.say("looking at b:30b (2 of 2)");
        until(&|s| s.contains(" looking at b:30b (2 of 2), "));
        m.above(|| assert!(seen.lock().unwrap().ends_with("\r\x1b[K")));
        until(&|s| s.contains("\r\x1b[K\r\x1b[K"));
        drop(m);
        assert!(seen.lock().unwrap().ends_with("\r\x1b[K"));
        seen.lock().unwrap().clear();
        drop(to("a moment"));
        assert_eq!(*seen.lock().unwrap(), "");
        // a line that is said while a model loads does not end it
        let mut ui = Ui { moving: Some(to("reading a:8b")), ..Ui::listening() };
        ui.line("Plan: linnet.");
        until(&|s| s.contains(" reading a:8b, "));
        ui.clear_live();
        assert!(ui.moving.is_none() && seen.lock().unwrap().ends_with("\r\x1b[K"));
    }

    /// A wait whose work can be counted says how far it is at once, and how long it still takes once its pace is known.
    #[test]
    fn a_load_says_how_far_it_is_and_how_long_still() {
        let mut to_go = ToGo::default();
        let said: Vec<String> = (0..20).map(|s| done_and_left(&mut to_go, s as f64, s * 850_000_000, 17_000_000_000)).collect();
        assert_eq!((said[0].as_str(), said[4].as_str()), (" (0.0/17.0 GB)", " (3.4/17.0 GB)"));
        assert_eq!(said[12], " (10.2/17.0 GB, 8s left)");
        let (at, seen) = (Arc::new(Mutex::new(None)), Arc::new(Mutex::new(String::new())));
        let (asked, s) = (at.clone(), seen.clone());
        let m = Moving::to("Reading a:8b", Some(Box::new(move || *asked.lock().unwrap())), Box::new(move |t| s.lock().unwrap().push_str(t)));
        let until = |what: &str| {
            let end = Instant::now() + Duration::from_secs(20);
            while !seen.lock().unwrap().contains(what) {
                assert!(Instant::now() < end, "{what}: {:?}", seen.lock().unwrap());
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        until(" Reading a:8b, ");
        *at.lock().unwrap() = Some((4_500_000_000, 9_000_000_000));
        until(" Reading a:8b (4.5/9.0 GB), ");
        drop(m);
    }

    /// Where no model was named the lines about the plan are not said, but with a refusal; what a person waits for is.
    #[test]
    fn a_brief_load_keeps_the_lines_about_its_plan_for_a_refusal() {
        let mut ui = Ui { kept: Some(Vec::new()), ..Ui::listening() };
        ui.line("Plan: linnet.");
        ui.tell("Downloaded a:8b (5.0 GB).");
        ui.note("an old driver.");
        assert_eq!(ui.heard(), ["Downloaded a:8b (5.0 GB).", "Note: an old driver."]);
        ui.refuse(&Refusal::new("no room", "Close the other program"));
        assert_eq!(ui.heard()[2..], ["Plan: linnet.", "glyd: no room.", "  Close the other program"]);
        // (and with a question, after which what follows is kept again)
        ui.line("1. experts in the computer's memory");
        ui.say_kept();
        ui.line("Drafting.");
        assert_eq!(ui.heard()[5..], ["1. experts in the computer's memory"]);
    }

    /// What a download's line says every 200 ms (as `hub::ramped` has it said) for 200 seconds: `came` the MB that are in at a second, of `total`. `here` MB of it were on
    /// the computer before, which the download sees when it begins with the file, after the line's first word.
    fn a_download(total: f64, here: f64, came: &dyn Fn(f64) -> f64) -> Vec<(f64, String)> {
        let mut bar = Bar::new("Downloading a", (total * 1e6) as u64);
        let mut line = |t: f64| {
            let here = if t > 0.0 { here } else { 0.0 };
            (bar.here, bar.done) = ((here * 1e6) as u64, ((here + came(t)).min(total) * 1e6) as u64);
            (t, bar.rest(t, false))
        };
        (0..1000).map(|i| line(i as f64 / 5.0)).collect()
    }

    fn said_at(said: &[(f64, String)], t: f64) -> &str {
        &said.iter().find(|s| s.0 >= t).unwrap().1
    }

    /// The seconds to go that a line says.
    fn left(said: &str) -> Option<f64> {
        let t = said.strip_suffix("s left")?.rsplit(' ').next()?;
        let (m, s) = t.split_once('m').unwrap_or(("0", t));
        Some(m.parse::<f64>().unwrap() * 60.0 + s.parse::<f64>().unwrap())
    }

    fn is_right(said: &str, s: f64) {
        assert!(left(said).is_some_and(|x| (x / s - 1.0).abs() < 0.03), "{said}, and it takes {s} s");
    }

    /// The time to go is said once the pace can be known, how much is there from the start, and a line that stands for a while does not say hours.
    #[test]
    fn a_download_says_how_long_it_takes_when_that_is_known() {
        // 80 MB a second, and 1 MB in the first
        let slow_start = |t: f64| if t < 1.0 { t } else { 1.0 + 80.0 * (t - 1.0) };
        let said = a_download(16_000.0, 0.0, &slow_start);
        assert_eq!(said[0].1, " [                ]   0% 0.0/16.0 GB");
        assert_eq!(said_at(&said, 1.0), " [                ]   0% 0.0/16.0 GB 1 MB/s");
        assert!(said.iter().filter(|s| s.0 < 7.9).all(|s| left(&s.1).is_none()), "{said:?}");
        for t in [8.2, 20.0, 60.0, 150.0] {
            is_right(said_at(&said, t), 201.0 - t);
        }
        // a line that is eighty times slower is sure after the same seconds
        is_right(said_at(&a_download(1_600.0, 0.0, &|t| slow_start(t) / 80.0), 8.2), 1_601.0 - 8.2);
        // nothing comes for 60 seconds: no time is said then, no hours when it goes on, and soon the right one
        let said = a_download(16_000.0, 0.0, &|t| slow_start(t.min(20.0)) + 80.0 * (t - 80.0).max(0.0));
        assert!(said.iter().filter(|s| (24.1..80.0).contains(&s.0)).all(|s| left(&s.1).is_none()), "{said:?}");
        assert!(said.iter().filter_map(|s| left(&s.1)).all(|s| s < 240.0), "{said:?}");
        is_right(said_at(&said, 115.0), 261.0 - 115.0);
        // all is there
        assert_eq!(said_at(&a_download(400.0, 0.0, &slow_start), 10.0), " [################] 100% 400/400 MB finishing...");
    }

    /// A download that goes on where one stopped: what was here is done, and it did not come now.
    #[test]
    fn a_download_that_goes_on_does_not_take_what_was_here_for_its_speed() {
        let said = a_download(16_000.0, 12_000.0, &|t| 20.0 * t);
        assert_eq!(said_at(&said, 1.0), " [############    ]  75% 12.0/16.0 GB 20 MB/s");
        for t in [9.0, 60.0, 150.0] {
            is_right(said_at(&said, t), 200.0 - t);
        }
    }

    #[test]
    fn text_is_cleaned_and_sizes_are_said() {
        assert_eq!(clean("a\x1b[31mred\x1b[0m\tb\nc\u{9b}d\x07"), "a[31mred[0m\tb\ncd");
        assert_eq!(gb(16_381_470_720), "16.4 GB");
        assert_eq!(gb(15_000_000), "15 MB");
        assert_eq!(gib(24 << 30), "24.0 GiB");
        assert_eq!(of(6_900_000_000, 16_381_470_720), "6.9 of 16.4 GB");
        assert_eq!(of_short(6_900_000_000, 16_381_470_720), "6.9/16.4 GB");
        assert_eq!(of(120_000_000, 805_000_000), "120 of 805 MB");
        assert_eq!(fmt_time(75.0), "1m15s");
        assert_eq!(fmt_time(9.4), "9s");
    }

    #[test]
    fn a_refusal_reads_in_words() {
        let r = Refusal::new("the disk is full", "free 12 GB");
        assert_eq!(r.to_string(), "the disk is full: free 12 GB");
        let mut ui = Ui::silent();
        ui.refuse(&r);
    }
}
