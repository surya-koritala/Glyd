//! What the operator types, a line at a time. One thread reads it from the first question on, so
//! that a command can wait for a line and for something else at once, and knows when each line was
//! typed: one that was typed before a question was on the screen is no answer to it.
use std::{
    io::{BufRead, Write},
    sync::{Mutex, OnceLock, mpsc},
    thread,
    time::{Duration, Instant},
};

/// The most lines held that nothing has asked for yet.
const HELD: usize = 256;

pub struct Typed {
    pub at: Instant,
    pub line: String,
}
pub enum Heard {
    Line(Typed),
    /// Nothing within the time given.
    Nothing,
    /// The input is at its end: nothing comes any more.
    End,
}

fn lines() -> &'static Mutex<mpsc::Receiver<Typed>> {
    static LINES: OnceLock<Mutex<mpsc::Receiver<Typed>>> = OnceLock::new();
    LINES.get_or_init(|| {
        let (typed, lines) = mpsc::sync_channel(HELD);
        let read = move || {
            loop {
                let mut line = String::new();
                match std::io::stdin().lock().read_line(&mut line) {
                    Ok(0) | Err(_) => return,
                    Ok(_) => (),
                }
                let line = line.trim().to_owned();
                let at = Instant::now();
                if typed.send(Typed { at, line }).is_err() {
                    return;
                }
            }
        };
        // (a thread that cannot be had: the channel ends, as an input at its end does)
        let _ = thread::Builder::new().name("console".into()).spawn(read);
        Mutex::new(lines)
    })
}

/// The next line typed, waited for at most `wait`.
pub fn next(wait: Duration) -> Heard {
    let lines = match lines().lock() {
        Ok(lines) => lines,
        Err(poisoned) => poisoned.into_inner(),
    };
    match lines.recv_timeout(wait) {
        Ok(typed) => Heard::Line(typed),
        Err(mpsc::RecvTimeoutError::Timeout) => Heard::Nothing,
        Err(mpsc::RecvTimeoutError::Disconnected) => Heard::End,
    }
}
/// The next line typed, empty at the input's end.
pub fn line() -> String {
    loop {
        match next(Duration::from_secs(3600)) {
            Heard::Line(typed) => return typed.line,
            Heard::Nothing => (),
            Heard::End => return String::new(),
        }
    }
}
/// `text` and nothing after it, on the screen now.
pub fn prompt(text: &str) -> Result<(), String> {
    print!("{text}");
    std::io::stdout().flush().map_err(|e| e.to_string())
}
/// Whether `line` says yes.
pub fn yes(line: &str) -> bool {
    matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

/// The screen while a question waits on it: what is said meanwhile goes on lines of its own, and
/// the question is put again after it.
#[derive(Default)]
pub struct Screen {
    /// The question on the screen's last line.
    asked: Option<String>,
}
impl Screen {
    pub fn say(&mut self, text: &str) {
        if self.asked.take().is_some() {
            println!();
        }
        println!("{text}");
    }
    /// Puts `question` where it is not the one on the last line; whether it was put now.
    pub fn ask(&mut self, question: &str) -> Result<bool, String> {
        if self.asked.as_deref() == Some(question) {
            return Ok(false);
        }
        if self.asked.take().is_some() {
            println!();
        }
        prompt(question)?;
        self.asked = Some(question.to_owned());
        Ok(true)
    }
    /// A line was typed: the question's own line is over.
    pub fn typed(&mut self) {
        self.asked = None;
    }
}
