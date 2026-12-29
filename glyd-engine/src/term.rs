//! The terminal chat's own words, apart from where a reply comes from (the engine in this process: src/cli.rs `chat_loop`; the background service over HTTP:
//! src/service.rs `attach`): what a line typed at the prompt is (/bye, /clear, /think, /?, a message of several lines between `"""`), and how a reply's pieces
//! are shown (the thinking dimmed between "Thinking..." and "...done thinking.", every piece cleaned of control characters), with the notices of a conversation
//! that nears or reaches the model's window.

use crate::conv::Part;
use crate::ui::clean;
use std::io::Write;

/// What /? prints.
pub const HELP: &str = "  /bye           leave (or Ctrl-D)\n  /clear         start a new chat\n  /think         turn the model's thinking on or off\n  /speed         show or hide the speed under each answer\n  \"\"\"            start and end a message of several lines";

/// The marks of a message of several lines.
const FENCE: &str = "\"\"\"";

/// A line typed at the prompt.
#[derive(Debug, PartialEq, Eq)]
pub enum Line {
    Empty,
    /// /bye, /exit, /quit
    Leave,
    Clear,
    Think,
    /// /speed: the speed under each answer, shown or not
    Speed,
    /// /?, /help, /h
    Help,
    /// A word after a slash that is no command (a slash with a space after its word is a message: "/usr/bin is a folder?").
    Unknown(String),
    /// `"""`: the start of a message of several lines, with what follows the marks on the line.
    Open(String),
    Say(String),
}

pub fn line(text: &str) -> Line {
    let t = text.trim();
    if let Some(rest) = t.strip_prefix(FENCE) {
        return Line::Open(rest.to_string());
    }
    match t {
        "" => Line::Empty,
        "/bye" | "/exit" | "/quit" => Line::Leave,
        "/clear" => Line::Clear,
        "/think" => Line::Think,
        "/speed" => Line::Speed,
        "/?" | "/help" | "/h" => Line::Help,
        _ if t.starts_with('/') && !t.contains(char::is_whitespace) => Line::Unknown(t.to_string()),
        _ => Line::Say(t.to_string()),
    }
}

/// A message of several lines: `first` is what followed the opening marks, `more` reads the next line (None at the end of input). The message ends at the line
/// that ends in the marks (the opening line's own, where it has them: `"""one line"""`). None where the input ended first.
pub fn several(first: &str, more: &mut dyn FnMut() -> Option<String>) -> Option<String> {
    let mut lines = vec![first.trim_end_matches(['\r', '\n']).to_string()];
    while !lines.last().is_some_and(|l| l.trim_end().ends_with(FENCE)) {
        lines.push(more()?.trim_end_matches(['\r', '\n']).to_string());
    }
    let text = lines.join("\n");
    let text = text.trim_end();
    Some(text[..text.len() - FENCE.len()].trim().to_string())
}

/// Whether text is styled on a stream that is a terminal or not (`tty`): never where NO_COLOR is set (no-color.org: set to anything but nothing).
pub fn styled(tty: bool) -> bool {
    tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}

/// The line under an answer where the speed is asked for: the tokens written and the time the answer took. None for an answer of no tokens.
pub fn speed(tokens: usize, secs: f64, stopped: bool) -> Option<String> {
    (tokens > 0 && secs > 0.0).then(|| format!("({tokens} tokens, {:.1} tokens/s{})", tokens as f64 / secs, if stopped { ", stopped" } else { "" }))
}

fn dim(s: &str, on: bool) -> String {
    if on {
        format!("\x1b[2m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

/// A reply shown as it comes: the thinking dimmed under "Thinking...", then "...done thinking." and the answer. The newlines a template puts after `<think>` and
/// before the answer are not text, and no control character of the model's reaches the terminal.
pub struct Show<W: Write> {
    out: W,
    styled: bool,
    /// The thinking has been shown and not ended yet.
    thinking: bool,
    thought: bool,
    /// The answer as shown: what the conversation keeps.
    pub answer: String,
}

impl<W: Write> Show<W> {
    pub fn new(out: W, styled: bool) -> Show<W> {
        Show { out, styled, thinking: false, thought: false, answer: String::new() }
    }

    /// Where the text cannot be written (a full disk, a file that refuses writes, a closed pipe) the command ends, said in a line (`crash::output_lost`).
    fn put(&mut self, s: &str) {
        if let Err(e) = self.out.write_all(s.as_bytes()).and_then(|()| self.out.flush()) {
            crate::crash::output_lost(&e);
        }
    }

    pub fn part(&mut self, part: Part, text: &str) {
        let mut t = clean(text);
        match part {
            Part::Reasoning => {
                if !self.thinking {
                    t = t.trim_start_matches('\n').to_string();
                    if t.is_empty() {
                        return;
                    }
                    (self.thought, self.thinking) = (true, true);
                    // (a model may think again after a part of its answer: below that part, as the thinking before the answer is above it)
                    let apart = match self.answer.as_str() {
                        "" => "",
                        a if a.ends_with('\n') => "\n",
                        _ => "\n\n",
                    };
                    self.put(&format!("{apart}{}\n", dim("Thinking...", self.styled)));
                }
                self.put(&dim(&t, self.styled));
            }
            Part::Content => {
                if self.answer.is_empty() {
                    t = t.trim_start_matches('\n').to_string();
                    if t.is_empty() {
                        return;
                    }
                }
                if self.thinking {
                    self.thinking = false;
                    self.put(&format!("\n{}\n\n", dim("...done thinking.", self.styled)));
                }
                self.put(&t);
                self.answer.push_str(&t);
            }
        }
    }

    /// Thinking that is not ended is: where it reached no answer here (the reply ended, or its answer goes to another stream).
    pub fn close(&mut self) {
        if self.thinking {
            self.thinking = false;
            self.put(&format!("\n{}\n", dim("...done thinking.", self.styled)));
        }
    }

    /// The reply's end: its line is ended (and its thinking, where no answer came). Whether the model thought.
    pub fn end(&mut self) -> bool {
        self.close();
        self.put("\n");
        self.thought
    }
}

/// 12345 as "12,345".
pub fn grouped(n: usize) -> String {
    let d = n.to_string();
    let mut s = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i).is_multiple_of(3) {
            s.push(',');
        }
        s.push(c);
    }
    s
}

fn of_window(window: usize) -> String {
    if window > 0 {
        format!(" ({} tokens)", grouped(window))
    } else {
        String::new()
    }
}

/// A conversation that no longer fits the model's window (`window`: 0 where it is not known).
pub fn full(window: usize) -> String {
    format!("This conversation is longer than the model's window{}. Start a new chat with /clear.", of_window(window))
}

/// A reply that ended at its length with no answer: the model was still thinking.
pub fn still_thinking(window: usize) -> String {
    format!("(The model was still thinking when it ran out of room{}: turn thinking off with /think, or start a new chat with /clear.)", of_window(window))
}

/// What to say after an answer of a conversation that has `used` tokens of the model's `window` (0: not known): that it was cut off (`length`: the reply ended at its
/// length, the window's where the conversation fills it, else a reply's own limit), or that the window is four fifths used.
pub fn after(used: usize, window: usize, length: bool) -> Option<String> {
    if length && window > 0 && used >= window {
        return Some(format!("(The answer was cut off: the conversation reached the model's window{}. Start a new chat with /clear.)", of_window(window)));
    }
    if length {
        return Some("(The answer was cut off at the most tokens a reply has here. Ask the model to go on.)".to_string());
    }
    (window > 0 && used * 5 >= window * 4)
        .then(|| format!("({} of {} tokens of this conversation used; /clear starts a new chat)", grouped(used), grouped(window)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_a_command_or_a_message() {
        for leave in ["/bye", "/exit", "/quit", "  /bye \n"] {
            assert_eq!(line(leave), Line::Leave, "{leave}");
        }
        for help in ["/?", "/help", "/h"] {
            assert_eq!(line(help), Line::Help, "{help}");
        }
        assert_eq!((line("/clear"), line("/think"), line(" \n")), (Line::Clear, Line::Think, Line::Empty));
        assert!(line("/speed") == Line::Speed && HELP.contains("/speed"));
        assert_eq!(speed(120, 4.0, false).as_deref(), Some("(120 tokens, 30.0 tokens/s)"));
        assert_eq!((speed(10, 1.0, true).as_deref(), speed(0, 1.0, false)), (Some("(10 tokens, 10.0 tokens/s, stopped)"), None));
        assert_eq!(line("/thnk"), Line::Unknown("/thnk".into()));
        // (a path at the start of a question is a message, and so is a slash inside one)
        assert_eq!(line("/usr/bin holds what?"), Line::Say("/usr/bin holds what?".into()));
        assert_eq!(line("what is 1/2?\n"), Line::Say("what is 1/2?".into()));
        assert_eq!(line("\"\"\"first"), Line::Open("first".into()));
        assert_eq!(line("\"\"\""), Line::Open(String::new()));
    }

    #[test]
    fn a_message_of_several_lines_ends_at_the_marks() {
        let read = |first: &str, rest: &[&str]| {
            let mut rest = rest.iter().map(|l| format!("{l}\n"));
            several(first, &mut || rest.next())
        };
        assert_eq!(read("", &["one", "  two", "\"\"\""]).as_deref(), Some("one\n  two"));
        assert_eq!(read("one", &["two\"\"\"", "not read"]).as_deref(), Some("one\ntwo"));
        assert_eq!(read("one line\"\"\"", &[]).as_deref(), Some("one line"));
        assert_eq!(read("", &["\"\"\""]).as_deref(), Some(""));
        assert_eq!(read("", &["the input ends"]), None);
    }

    fn shown(parts: &[(Part, &str)], styled: bool) -> (String, String, bool) {
        let mut buf = Vec::new();
        let mut s = Show::new(&mut buf, styled);
        for (p, t) in parts {
            s.part(*p, t);
        }
        let thought = s.end();
        let answer = s.answer.clone();
        (String::from_utf8(buf).unwrap(), answer, thought)
    }

    #[test]
    fn the_thinking_is_shown_apart_from_the_answer() {
        let (text, answer, thought) = shown(
            &[(Part::Reasoning, "\n"), (Part::Reasoning, "two and"), (Part::Reasoning, " two"), (Part::Content, "\n\nFour"), (Part::Content, ".\n")],
            false,
        );
        assert_eq!(text, "Thinking...\ntwo and two\n...done thinking.\n\nFour.\n\n");
        assert_eq!((answer.as_str(), thought), ("Four.\n", true));
        let (text, answer, thought) = shown(&[(Part::Content, "\nFour.")], true);
        assert_eq!((text.as_str(), answer.as_str(), thought), ("Four.\n", "Four.", false));
        // (thinking that never reached an answer is closed; styled, each piece is dimmed)
        let (text, answer, thought) = shown(&[(Part::Reasoning, "hm")], true);
        assert_eq!(text, "\x1b[2mThinking...\x1b[0m\n\x1b[2mhm\x1b[0m\n\x1b[2m...done thinking.\x1b[0m\n\n");
        assert!(answer.is_empty() && thought);
        // (a thought after a part of the answer, twice: each apart from the answer, which keeps none of them)
        let again = [(Part::Content, "One."), (Part::Reasoning, "hm"), (Part::Content, "\nTwo.\n"), (Part::Reasoning, "\nso"), (Part::Content, "Three.")];
        let (text, answer, thought) = shown(&again, false);
        let (think, done) = ("Thinking...\n", "\n...done thinking.\n\n");
        assert_eq!(text, format!("One.\n\n{think}hm{done}\nTwo.\n\n{think}so{done}Three.\n"));
        assert_eq!((answer.as_str(), thought), ("One.\nTwo.\nThree.", true));
    }

    #[test]
    fn no_control_character_of_the_model_reaches_the_terminal() {
        let (text, answer, _) = shown(&[(Part::Reasoning, "a\x1b]0;title\x07b"), (Part::Content, "red\x1b[31m\tand\u{9b}2J\r\nmore")], false);
        assert!(!text.contains(['\x1b', '\x07', '\u{9b}', '\r']), "{text:?}");
        assert_eq!(answer, "red[31m\tand2J\nmore");
    }

    #[test]
    fn the_notices_of_a_window() {
        assert_eq!(grouped(0), "0");
        assert_eq!((grouped(999).as_str(), grouped(1000).as_str(), grouped(1234567).as_str()), ("999", "1,000", "1,234,567"));
        assert_eq!(after(100, 8192, false), None);
        assert_eq!(after(6553, 8192, false), None);
        assert_eq!(after(6554, 8192, false).as_deref(), Some("(6,554 of 8,192 tokens of this conversation used; /clear starts a new chat)"));
        assert!(after(8192, 8192, true).unwrap().contains("reached the model's window (8,192 tokens)"));
        assert!(after(3000, 8192, true).unwrap().contains("Ask the model to go on"));
        assert_eq!(after(900, 0, false), None);
        assert_eq!(full(0), "This conversation is longer than the model's window. Start a new chat with /clear.");
        assert!(full(4096).contains("(4,096 tokens)") && still_thinking(4096).contains("(4,096 tokens)"));
    }

    #[test]
    fn no_color_is_no_style() {
        // (the variable is read, not set: another test's thread may read the environment)
        let set = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        assert_eq!(styled(true), !set);
        assert!(!styled(false));
    }
}
