//! Families whose replies are turns of a markup of their own, read as the engine's other replies are. A reader sits between a reply's text and the reasoning split and the tool parser behind them
//! (`conv::Stream`): it turns the family's markup into the shape those two read, the thinking between two marks of its own (`THINK`, `THOUGHT`) and each call in the shape of the family's row of the table of parsers
//! (`tools::Row::call`: a hermes `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, its arguments written as JSON as they come, or Muse's ATEM block as it is), and drops the rest of the markup.
//! A family's markup is a row of the turn markups (`tools::Turns`: Gemma 4's channels, Muse's messages, Inkling's blocks), read by the one turn reader (`Turned`); Kimi-K3's tag language is read by
//! code of its own (`xtml::Xtml`, `tools::Turn::markup` says why). All are behind `Reader`.

use crate::tools::{Between, Body, Part, Turns};

/// What opens and closes the thinking in a reader's text, wherever in the reply it stands: two of Unicode's noncharacters, which are a process's own, so that a
/// `<think>` the model wrote as text is told from them. The reply's text has neither: one the model writes is U+FFFD there (`conv::Stream`).
pub const THINK: &str = "\u{1FFFE}";
pub const THOUGHT: &str = "\u{1FFFF}";

/// A reader's text with the thinking's marks by their usual names, for one who is given the reply as one text (a plain completion).
pub fn named(text: &str) -> String {
    text.replace(THINK, "<think>").replace(THOUGHT, "</think>")
}

/// Stop strings as a reader's text has them: one that names a mark of the thinking is found where the reader put the mark, too.
pub fn stops(given: &[String]) -> Vec<String> {
    let marked = given.iter().map(|s| s.replace("<think>", THINK).replace("</think>", THOUGHT)).filter(|s| s.contains(is_mark));
    given.iter().cloned().chain(marked).collect()
}

/// Whether `c` is one of the thinking's marks.
pub fn is_mark(c: char) -> bool {
    [THINK, THOUGHT].iter().any(|m| m.starts_with(c))
}

/// A reply's text, read as it comes.
pub trait Reader: Send {
    /// A piece of the reply's text, and what it reads as (text the markup might still be beginning is held back).
    fn feed(&mut self, text: &str) -> String;
    /// The reply's end: what was held, and what is left open, closed.
    fn finish(&mut self) -> String;
    /// The prompt's end where it opened a forced call (its text, as the model would have written it): the reader goes on from there, and returns what the opening reads as (what the tool parser then starts from).
    fn prime(&mut self, opening: &str) -> String;
}

impl Reader for crate::xtml::Xtml {
    fn feed(&mut self, text: &str) -> String {
        crate::xtml::Xtml::feed(self, text)
    }

    fn finish(&mut self) -> String {
        crate::xtml::Xtml::finish(self)
    }

    fn prime(&mut self, opening: &str) -> String {
        // (Kimi-K3's reader writes a call when it closes: what the opening reads as is nothing yet)
        crate::xtml::Xtml::feed(self, opening);
        String::new()
    }
}

/// Which reader a reply goes through, and where the prompt left it (`in_think`: the prompt ended inside the think channel; Muse's, inside a message to itself, or,
/// `in_answer`, inside one to the user).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderKind {
    Kimi {
        in_think: bool,
    },
    Gemma {
        in_think: bool,
    },
    Muse {
        in_think: bool,
        in_answer: bool,
    },
    /// Inkling's blocks; `in_answer`: the prompt ended inside a text block (`inkling_answer`).
    Inkling {
        in_answer: bool,
    },
    /// Beam's channels; `in_think`: the prompt ended inside its analysis channel.
    Beam {
        in_think: bool,
    },
    /// AliceAI's thinking and calls; `in_think`: the prompt ended inside its thinking.
    Alice {
        in_think: bool,
    },
}

impl ReaderKind {
    /// The reader the row of the model's chat template names, by where the prompt's text left it: None for a family whose replies the parsers read as they are.
    pub fn of(row: &crate::tools::Row, prompt: &str) -> Option<ReaderKind> {
        use crate::tools::Turn;
        Some(match row.turn? {
            Turn::Kimi => ReaderKind::Kimi { in_think: prompt.ends_with(crate::conv::XTML_THINK) },
            Turn::Gemma => ReaderKind::Gemma { in_think: prompt.ends_with(GEMMA_THINK) },
            Turn::Muse => ReaderKind::Muse { in_think: prompt.ends_with(MUSE_THINK.trim_start()), in_answer: prompt.ends_with(MUSE_ANSWER.trim_start()) },
            // (inside a text block: the last text mark of the prompt is of a block it did not close, `inkling_answer`)
            Turn::Inkling => ReaderKind::Inkling { in_answer: prompt.rsplit_once(INK_TEXT).is_some_and(|(_, after)| !after.contains(INK_END)) },
            Turn::Beam => ReaderKind::Beam { in_think: prompt.ends_with(BEAM_THINK) },
            Turn::Alice => ReaderKind::Alice { in_think: prompt.ends_with("[COT_START]") },
        })
    }

    /// The reader: the one turn reader of the family's row of the turn markups, or Kimi-K3's tag parser.
    pub fn build(self) -> Box<dyn Reader> {
        match self {
            ReaderKind::Kimi { in_think } => Box::new(crate::xtml::Xtml::new(in_think)),
            ReaderKind::Gemma { in_think } => Box::new(Turned::new(Turns::gemma(), in_think, false)),
            ReaderKind::Muse { in_think, in_answer } => Box::new(Turned::new(Turns::muse(), in_think, in_answer)),
            ReaderKind::Inkling { in_answer } => Box::new(Turned::new(Turns::inkling(), false, in_answer)),
            ReaderKind::Beam { in_think } => Box::new(Turned::new(Turns::beam(), in_think, false)),
            ReaderKind::Alice { in_think } => Box::new(Turned::new(Turns::alice(), in_think, false)),
        }
    }
}

/// Where Gemma 4's generation prompt ends inside the thought channel (after a tool's answer, with thinking on).
pub const GEMMA_THINK: &str = "<|channel>thought\n";
/// What a Muse reply begins its thinking with, after the generation prompt (`<|start|>assistant`): the head of a message to itself. A prompt that ends with it leaves
/// the reply inside its thinking.
pub const MUSE_THINK: &str = " to=self<|message|>";
/// What a Muse reply begins its answer with, after the generation prompt: the head of a message to the user. A prompt that ends with it leaves the reply inside
/// its answer (one held to a grammar from its first token: the grammar would not let the model write the head).
pub const MUSE_ANSWER: &str = " to=user<|message|>";

/// What a Beam reply begins its thinking with, after the generation prompt (`<|start|>assistant`): its analysis channel opened. A prompt that ends with it
/// leaves the reply inside its thinking.
pub const BEAM_THINK: &str = "<|channel|>analysis<|message|>";

/// What heads every block of an Inkling reply: the model's turn.
pub const INK_HEADER: &str = "<|message_model|>";
/// The marks of an Inkling block's content: the thinking, the answer's text, a call.
pub const INK_THINK: &str = "<|content_thinking|>";
pub const INK_TEXT: &str = "<|content_text|>";
pub const INK_CALL: &str = "<|content_invoke_tool_json|>";
/// What closes every block.
pub const INK_END: &str = "<|end_message|>";
/// The family's end of a turn (its end-of-sequence token, where a reply's text holds it).
pub const INK_STOP: &str = "<|content_model_end_sampling|>";

/// The head of a text block after the prompt `prompt`, as the model would write it: the turn's header where the prompt does not end with it (Inkling's
/// generation prompt does, Inkling 2's template writes none), and the text's mark. A reply held to a grammar from its first token is given it, since
/// the grammar would not let the model write it.
pub fn inkling_answer(prompt: &str) -> String {
    format!("{}{INK_TEXT}", if prompt.ends_with(INK_HEADER) { "" } else { INK_HEADER })
}

/// The longest end of `s` that is the start of one of `marks` (held back until it is known whether it is one).
fn held<S: AsRef<str>>(s: &str, marks: &[S]) -> usize {
    marks
        .iter()
        .map(|m| {
            let m = m.as_ref();
            (1..m.len()).rev().find(|&k| m.is_char_boundary(k) && s.ends_with(&m[..k])).unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

/// A character of a JSON string.
fn escape(c: char, out: &mut String) {
    match c {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
        c => out.push(c),
    }
}

/// What a function's arguments are expecting (`Body::Func`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Expect {
    Key,
    Colon,
    Value,
    Next,
}

/// A call in a function syntax being read (`Body::Func`): its name, up to the `{` of its arguments, then its arguments.
#[derive(Clone, Debug)]
struct Func {
    in_args: bool,
    stack: Vec<char>,
    expect: Expect,
    in_str: bool,
    /// Inside a string, after its escape character (`Body::Args`: the arguments are JSON).
    esc: bool,
    str_is_key: bool,
    /// A bare key or value is being written (a key's quote is open until its colon).
    bare: Option<Expect>,
}

impl Func {
    fn new() -> Func {
        Func { in_args: false, stack: Vec::new(), expect: Expect::Key, in_str: false, esc: false, str_is_key: false, bare: None }
    }

    /// A bare value (a number, `true`) ends where the next mark begins; a bare key's quote is closed by its colon.
    fn close_bare(&mut self, out: &mut String) {
        if self.bare == Some(Expect::Key) {
            out.push('"');
        }
        if self.bare.take().is_some() {
            self.expect = Expect::Next;
        }
    }

    /// A call left open at the reply's end, closed where it can be, so that what was read is not lost.
    fn close(&mut self, out: &mut String) {
        if self.in_str {
            out.push('"');
        } else if self.bare == Some(Expect::Key) {
            out.push_str("\":null");
        } else if self.expect == Expect::Value && self.bare.is_none() {
            out.push_str("null");
        }
        while let Some(open) = self.stack.pop() {
            out.push(if open == '{' { '}' } else { ']' });
        }
        out.push_str("}\n</tool_call>");
    }
}

/// The one turn reader: a reply in the markup of a row of the turn markups (`tools::Turns`), its parts set apart by the row's marks. The thinking is put
/// between `THINK` and `THOUGHT`, the answer is text, and a call goes on as the row's `Body` says; the rest of the markup is dropped.
///
/// Where text stands between the parts (`Between::Text`, Gemma 4's), the reply is the answer's text, and a part's mark opens the thinking or a call; the thinking
/// is closed by a closing mark, or by a call's mark; a mark of `dropped` is dropped where it stands. Where a header does (`Between::Header`, Muse's and Inkling's), a
/// part is a header (held, not shown) up to its mark, which with the header (`Turns::named`) says what the part holds, then its body up to a closing mark; the
/// thinking is closed when a part that is not thinking opens.
pub struct Turned {
    t: Turns,
    buf: String,
    /// The part being read; None between parts.
    part: Option<Part>,
    /// A call in a function syntax being read (`Body::Func`).
    func: Option<Func>,
    /// The `THINK` of a reply that starts inside its thinking, sent with its first text.
    lead: bool,
    /// Just inside the thinking: its first word (`Turns::think_word`) and the new line after it are the format's.
    skip_word: bool,
    /// The thinking is open (where a header stands between parts: it is closed when another part opens).
    think_open: bool,
    /// The name a call's header gave it (what its JSON names it wins).
    name: String,
}

impl Turned {
    /// The reader of `t`'s markup. `in_think`: the prompt ended inside the thinking, which the reply goes on with; `in_answer`: inside the answer's part.
    pub fn new(t: Turns, in_think: bool, in_answer: bool) -> Turned {
        let part = if in_think {
            Some(Part::Think)
        } else if in_answer && t.between == Between::Header {
            Some(Part::Text)
        } else {
            None
        };
        Turned { t, buf: String::new(), part, func: None, lead: in_think, skip_word: false, think_open: in_think, name: String::new() }
    }

    /// The part a header and its mark open: the mark's, or, where the header names it, the header's (`Turns::named`).
    fn part_of(&self, header: &str, part: Part) -> Part {
        let (Part::Named, Some((key, think, text))) = (part, &self.t.named) else { return part };
        let to = header.split(key.as_str()).nth(1).map(|t| t.split_whitespace().next().unwrap_or(""));
        match to {
            // (no recipient: the part the header's channel names, else the answer)
            None => self.t.channels.iter().find(|(m, _)| header.contains(m.as_str())).map_or(Part::Text, |(_, p)| *p),
            Some(n) if n == think => Part::Think,
            Some(n) if text.iter().any(|t| t == n) => Part::Text,
            Some(_) => Part::Call,
        }
    }

    // ---- text between the parts (`Between::Text`) ----

    /// The answer's text and the thinking: up to a mark, which is acted on.
    fn text(&mut self, out: &mut String) -> bool {
        if self.skip_word {
            // (the thinking's word and its new line)
            let word = self.t.think_word.as_str();
            if word.starts_with(self.buf.as_str()) && self.buf.len() < word.len() {
                return false;
            }
            if let Some(rest) = self.buf.strip_prefix(word) {
                if rest.is_empty() {
                    return false;
                }
                let n = word.len() + rest.starts_with('\n') as usize;
                self.buf.drain(..n);
            }
            self.skip_word = false;
        }
        let t = &self.t;
        let marks: Vec<&str> =
            t.opens.iter().map(|(m, _)| m.as_str()).chain(t.closes.iter().map(String::as_str)).chain(t.dropped.iter().map(String::as_str)).collect();
        let found = marks.iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min_by_key(|&(i, m)| (i, std::cmp::Reverse(m.len())));
        let Some((at, mark)) = found else {
            let n = self.buf.len() - held(&self.buf, &marks);
            let t: String = self.buf.drain(..n).collect();
            out.push_str(&t);
            return false;
        };
        let mark = mark.to_string();
        let t: String = self.buf.drain(..at + mark.len()).collect();
        out.push_str(&t[..at]);
        let thinking = self.part == Some(Part::Think);
        match self.t.opens.iter().find(|(m, _)| *m == mark).map(|(_, p)| *p) {
            Some(Part::Think) if !thinking => {
                out.push_str(THINK);
                self.part = Some(Part::Think);
                self.skip_word = !self.t.think_word.is_empty();
            }
            Some(Part::Think) => {}
            Some(Part::Call | Part::Named) => {
                if thinking {
                    out.push_str(THOUGHT);
                }
                if matches!(self.t.body, Body::Func { .. } | Body::Args { .. }) {
                    self.part = Some(Part::Call);
                    self.func = Some(Func::new());
                } else {
                    // (a call's mark in a markup of the table's: passed on, for the tool parser)
                    self.part = None;
                    out.push_str(&mark);
                }
            }
            Some(Part::Text) => {
                if thinking {
                    out.push_str(THOUGHT);
                }
                self.part = None;
            }
            None if thinking && self.t.closes.contains(&mark) => {
                out.push_str(THOUGHT);
                self.part = None;
            }
            None => {}
        }
        true
    }

    /// `LEAD NAME{`: a call's opening, as a hermes one up to its arguments (`Body::Args`: `NAME` and its end, the arguments' JSON then written as it is).
    fn func_name(&mut self, out: &mut String) -> bool {
        if let Body::Args { name_end } = &self.t.body {
            let Some(i) = self.buf.find(name_end.as_str()) else { return false };
            let header: String = self.buf.drain(..i + name_end.len()).collect();
            out.push_str(&format!("<tool_call>\n{{\"name\": {}, \"arguments\": ", crate::server::jstr(header[..i].trim())));
            self.func = Some(Func { in_args: true, expect: Expect::Next, ..Func::new() });
            return true;
        }
        let Body::Func { lead, .. } = &self.t.body else { return false };
        let Some(i) = self.buf.find('{') else { return false };
        let header: String = self.buf.drain(..=i).collect();
        let name = header[..i].trim().trim_start_matches(lead.as_str()).trim().to_string();
        out.push_str(&format!("<tool_call>\n{{\"name\": {}, \"arguments\": {{", crate::server::jstr(&name)));
        self.func = Some(Func { in_args: true, stack: vec!['{'], ..Func::new() });
        true
    }

    /// A call's arguments as JSON (`Body::Args`), a character at a time as they come, up to the brace that closes the object; space before it dropped.
    fn json_args(&mut self, out: &mut String) -> bool {
        let Some(f) = self.func.as_mut() else { return false };
        let mut pos = 0;
        for c in self.buf.chars() {
            pos += c.len_utf8();
            if f.in_str {
                out.push(c);
                if f.esc {
                    f.esc = false;
                } else if c == '\\' {
                    f.esc = true;
                } else if c == '"' {
                    f.in_str = false;
                }
                continue;
            }
            match c {
                c if c.is_whitespace() && f.stack.is_empty() => {}
                '"' => {
                    f.in_str = true;
                    out.push(c);
                }
                '{' | '[' => {
                    f.stack.push(c);
                    out.push(c);
                }
                '}' | ']' => {
                    f.stack.pop();
                    out.push(c);
                    if f.stack.is_empty() {
                        // (the arguments are closed: the call's object, and its block)
                        out.push_str("}\n</tool_call>");
                        self.buf.drain(..pos);
                        self.func = None;
                        self.part = None;
                        return true;
                    }
                }
                c => out.push(c),
            }
        }
        self.buf.drain(..pos);
        false
    }

    /// A call's arguments, a character at a time: written as JSON until the `}` that closes them.
    fn func_args(&mut self, out: &mut String) -> bool {
        if matches!(self.t.body, Body::Args { .. }) {
            return self.json_args(out);
        }
        let (Body::Func { quote, .. }, Some(f)) = (&self.t.body, self.func.as_mut()) else { return false };
        let quote = quote.as_str();
        let mut pos = 0;
        while pos < self.buf.len() {
            let rest = &self.buf[pos..];
            if rest.starts_with(quote) {
                pos += quote.len();
                if f.in_str {
                    out.push('"');
                    f.in_str = false;
                    f.expect = if f.str_is_key { Expect::Colon } else { Expect::Next };
                } else {
                    f.close_bare(out);
                    f.str_is_key = f.expect == Expect::Key;
                    f.in_str = true;
                    out.push('"');
                }
                continue;
            }
            if quote.starts_with(rest) {
                break; // (it may be the mark: wait)
            }
            let c = rest.chars().next().unwrap_or(' ');
            pos += c.len_utf8();
            if f.in_str {
                escape(c, out);
                continue;
            }
            match c {
                ':' if f.bare == Some(Expect::Key) => {
                    out.push_str("\":");
                    f.bare = None;
                    f.expect = Expect::Value;
                }
                ':' => {
                    out.push(':');
                    f.expect = Expect::Value;
                }
                c if c.is_whitespace() => {}
                '{' | '[' => {
                    f.close_bare(out);
                    out.push(c);
                    f.stack.push(c);
                    f.expect = if c == '{' { Expect::Key } else { Expect::Value };
                }
                '}' | ']' => {
                    f.close_bare(out);
                    f.stack.pop();
                    if f.stack.is_empty() {
                        // the arguments are closed: the call's object, and its block
                        out.push_str("}}\n</tool_call>");
                        self.buf.drain(..pos);
                        self.func = None;
                        self.part = None;
                        return true;
                    }
                    out.push(c);
                    f.expect = Expect::Next;
                }
                ',' => {
                    f.close_bare(out);
                    out.push(',');
                    f.expect = if f.stack.last() == Some(&'{') { Expect::Key } else { Expect::Value };
                }
                c => {
                    if f.bare.is_none() {
                        f.bare = Some(f.expect);
                        if f.expect == Expect::Key {
                            out.push('"');
                        }
                    }
                    if f.bare == Some(Expect::Key) {
                        escape(c, out);
                    } else {
                        out.push(c);
                    }
                }
            }
        }
        self.buf.drain(..pos);
        false
    }

    // ---- a header between the parts (`Between::Header`) ----

    /// The text of the value of `key` among the members of the JSON object `body`, as it is written; None where `body` is no object with it.
    fn member<'a>(body: &'a str, key: &str) -> Option<&'a str> {
        let b = body.as_bytes();
        let ws = |mut i: usize| {
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            i
        };
        // (the end of the string that opens at `i`)
        let string = |mut i: usize| {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            (i < b.len()).then_some(i + 1)
        };
        // (the end of the value that begins at `i`: a string, or up to the comma or the brace that ends it at its own depth)
        let value = |mut i: usize| {
            let mut depth = 0usize;
            while i < b.len() {
                match b[i] {
                    b'"' => {
                        i = string(i)?;
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' if depth == 0 => return Some(i),
                    b'}' | b']' => depth -= 1,
                    b',' if depth == 0 => return Some(i),
                    _ => {}
                }
                i += 1;
            }
            None
        };
        let mut i = ws(0);
        if b.get(i) != Some(&b'{') {
            return None;
        }
        i = ws(i + 1);
        while b.get(i) == Some(&b'"') {
            let end = string(i)?;
            let name = &body[i + 1..end - 1];
            i = ws(end);
            if b.get(i) != Some(&b':') {
                return None;
            }
            let from = ws(i + 1);
            let to = value(from)?;
            if name == key {
                return Some(body[from..to].trim_end());
            }
            i = ws(to);
            if b.get(i) == Some(&b',') {
                i = ws(i + 1);
            }
        }
        None
    }

    /// A call's part as it is passed on: as it is (`Body::AsIs`), or a JSON object as a hermes call (`Body::Json`), its name the JSON's (else the header's), its
    /// arguments the text of the arguments' key as written; a body that is no such object goes on as it is between the marks, for the tool parser to refuse.
    fn call(&self, body: &str, out: &mut String) {
        let Body::Json { name: name_key, args: args_key } = &self.t.body else {
            out.push_str(body);
            return;
        };
        let valid = serde_json::from_str::<serde_json::Value>(body).is_ok_and(|v| v.get(args_key).is_some_and(serde_json::Value::is_object));
        let args = Turned::member(body, args_key).filter(|_| valid);
        out.push_str("<tool_call>\n");
        match args {
            Some(args) => {
                let named: Option<String> = Turned::member(body, name_key).and_then(|n| serde_json::from_str(n).ok());
                let name = named.unwrap_or_else(|| self.name.clone());
                out.push_str("{\"name\": \"");
                name.chars().for_each(|c| escape(c, out));
                out.push_str("\", \"arguments\": ");
                out.push_str(args);
                out.push('}');
            }
            None => out.push_str(body),
        }
        out.push_str("\n</tool_call>");
    }

    /// What follows a call's body where it is passed on as the model wrote it (`Body::Header`): the mark its row closes it with, whichever mark ended it.
    fn call_close(&self, out: &mut String) {
        if let Body::Header { close, .. } = &self.t.body {
            out.push_str(close);
        }
    }

    /// Whether a call's part is held until it closes (a JSON object written whole), not passed on as it comes.
    fn held_whole(&self, part: Part) -> bool {
        part == Part::Call && matches!(self.t.body, Body::Json { .. })
    }

    fn step(&mut self, out: &mut String) -> bool {
        match self.part {
            None => {
                let open = self.t.opens.iter().filter_map(|(m, p)| self.buf.find(m.as_str()).map(|i| (i, m.len(), *p))).min_by_key(|x| x.0);
                let stop = self.t.stop.as_deref().and_then(|s| self.buf.find(s).map(|i| (i, s.len())));
                let Some((i, len, part)) = open.filter(|o| stop.is_none_or(|s| o.0 < s.0)) else {
                    // (the turn's end: dropped with what came before it of a header)
                    let Some((s, n)) = stop else { return false };
                    self.buf.drain(..s + n);
                    return true;
                };
                let whole: String = self.buf.drain(..i + len).collect();
                let header = &whole[..i];
                let part = self.part_of(header, part);
                self.name = match &self.t.header {
                    Some(h) => header.rsplit(h.as_str()).next().unwrap_or(""),
                    None => header,
                }
                .trim()
                .to_string();
                if part != Part::Think && std::mem::take(&mut self.think_open) {
                    out.push_str(THOUGHT);
                }
                if part == Part::Think && !self.think_open {
                    out.push_str(THINK);
                    self.think_open = true;
                }
                // (a call passed on as the model wrote it: its header first, with the lead it was read without)
                if let (Part::Call, Body::Header { lead, .. }) = (part, &self.t.body) {
                    out.push_str(lead);
                    out.push_str(self.t.header_leads.iter().find_map(|l| whole.strip_prefix(l.as_str())).unwrap_or(&whole));
                }
                self.part = Some(part);
                true
            }
            Some(part) => {
                let found = self.t.closes.iter().filter_map(|m| self.buf.find(m.as_str()).map(|i| (i, m.len()))).min_by_key(|&(i, _)| i);
                let Some((at, len)) = found else {
                    // (a call held whole is written when its part closes; the others' text as it comes, but what may begin a closing mark)
                    if !self.held_whole(part) {
                        let n = self.buf.len() - held(&self.buf, &self.t.closes);
                        let t: String = self.buf.drain(..n).collect();
                        out.push_str(&t);
                    }
                    return false;
                };
                let t: String = self.buf.drain(..at + len).collect();
                match part {
                    Part::Call => {
                        self.call(&t[..at], out);
                        self.call_close(out);
                    }
                    _ => out.push_str(&t[..at]),
                }
                self.part = None;
                // (a closing mark's word: the next part's own start, dropped; a header may follow without it)
                if let Some((mark, word)) = &self.t.close_word {
                    if t[at..] == *mark {
                        self.buf = self.buf.trim_start_matches(word.as_str()).to_string();
                    }
                }
                true
            }
        }
    }
}

impl Reader for Turned {
    fn feed(&mut self, text: &str) -> String {
        self.buf.push_str(text);
        let mut out = String::new();
        if std::mem::take(&mut self.lead) {
            out.push_str(THINK);
        }
        match self.t.between {
            Between::Text => loop {
                let again = match self.func.as_ref().map(|f| f.in_args) {
                    None => self.text(&mut out),
                    Some(false) => self.func_name(&mut out),
                    Some(true) => self.func_args(&mut out),
                };
                if !again {
                    break;
                }
            },
            // (a header's lead is dropped as it comes, a lead that may still be a longer one once it is whole)
            Between::Header => {
                while self.step(&mut out) {
                    let more = self.t.header_leads.iter().any(|l| l.len() > self.buf.len() && l.starts_with(self.buf.as_str()));
                    if self.part.is_none() && !more {
                        if let Some(rest) = self.t.header_leads.iter().find_map(|l| self.buf.strip_prefix(l.as_str())) {
                            self.buf = rest.to_string();
                        }
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        let mut out = String::new();
        if std::mem::take(&mut self.lead) {
            out.push_str(THINK);
        }
        let rest = std::mem::take(&mut self.buf);
        match (self.t.between, self.part) {
            (Between::Text, _) => match self.func.take() {
                None => out.push_str(&rest),
                // (a call's name not yet complete: nothing of it)
                Some(f) if !f.in_args => {}
                Some(mut f) => {
                    f.close(&mut out);
                    self.part = None;
                }
            },
            // (a call the reply ended inside: what there is of it, for the tool parser)
            (Between::Header, Some(Part::Call)) => {
                self.call(&rest, &mut out);
                self.call_close(&mut out);
            }
            (Between::Header, Some(_)) => out.push_str(&rest),
            // (text no part holds: the answer's, a header's own mark dropped, where the row says so)
            (Between::Header, None) => {
                if let Some(h) = &self.t.header {
                    let text = rest.replace(h.as_str(), "");
                    if !text.trim().is_empty() {
                        if std::mem::take(&mut self.think_open) {
                            out.push_str(THOUGHT);
                        }
                        out.push_str(&text);
                    }
                }
            }
        }
        if self.t.between == Between::Header {
            self.part = None;
        }
        out
    }

    fn prime(&mut self, opening: &str) -> String {
        self.feed(opening)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reply read in pieces of `n` characters: what it reads as, the thinking's marks by their names.
    fn read(reply: &str, n: usize, in_think: bool) -> String {
        let mut g = Turned::new(Turns::gemma(), in_think, false);
        let chars: Vec<char> = reply.chars().collect();
        let mut out = String::new();
        for c in chars.chunks(n.max(1)) {
            out.push_str(&g.feed(&c.iter().collect::<String>()));
        }
        named(&(out + &g.finish()))
    }

    /// The same whatever the pieces: a marker split across tokens reads as one.
    fn same(reply: &str, want: &str, in_think: bool) {
        for n in [1, 2, 3, 5, 7, 1000] {
            assert_eq!(read(reply, n, in_think), want, "pieces of {n}: {reply:?}");
        }
    }

    #[test]
    fn the_thought_channel_is_the_think_block() {
        same("<|channel>thought\nLet me see.\n<channel|>It is 4.", "<think>Let me see.\n</think>It is 4.", false);
        // a reply that starts inside the channel (the prompt ended with `<|channel>thought\n`)
        same("Hmm.\n<channel|>Yes.<turn|>", "<think>Hmm.\n</think>Yes.", true);
        // no thinking: the text as it is, the turn's end dropped
        same("Hello there.<turn|>", "Hello there.", false);
        // an empty channel
        same("<|channel>thought\n<channel|>Fine.", "<think></think>Fine.", false);
        // a thought that never ends
        same("<|channel>thought\nStill thinking", "<think>Still thinking", false);
        // text that is only like a marker
        same("a < b and c <| d", "a < b and c <| d", false);
    }

    #[test]
    fn a_call_is_a_hermes_one() {
        let call = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3,metric:true,tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],opts:{units:<|\"|>c<|\"|>,deep:{x:1.5}}}<tool_call|>";
        let want = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\",\"days\":3,\"metric\":true,\"tags\":[\"a\",\"b\"],\"opts\":{\"units\":\"c\",\"deep\":{\"x\":1.5}}}}\n</tool_call>";
        same(call, want, false);
        // keys between the marks too, a string with what JSON escapes, no arguments
        same(
            "<|tool_call>call:f{<|\"|>k<|\"|>:<|\"|>say \"hi\"\nnow<|\"|>}<tool_call|>",
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"k\":\"say \\\"hi\\\"\\nnow\"}}\n</tool_call>",
            false,
        );
        same("<|tool_call>call:ping{}<tool_call|>", "<tool_call>\n{\"name\": \"ping\", \"arguments\": {}}\n</tool_call>", false);
        // text before, two calls, the tool answer's mark after
        same(
            "Looking.<|tool_call>call:a{x:1}<tool_call|><|tool_call>call:b{y:null}<tool_call|><|tool_response>",
            "Looking.<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\":1}}\n</tool_call><tool_call>\n{\"name\": \"b\", \"arguments\": {\"y\":null}}\n</tool_call>",
            false,
        );
        // thinking then a call
        same(
            "<|channel>thought\nNeed the weather.\n<channel|><|tool_call>call:w{c:<|\"|>P<|\"|>}<tool_call|>",
            "<think>Need the weather.\n</think><tool_call>\n{\"name\": \"w\", \"arguments\": {\"c\":\"P\"}}\n</tool_call>",
            false,
        );
    }

    /// A call is written as its arguments come: the opening when the name is complete, then each piece of the arguments.
    #[test]
    fn a_call_streams_its_arguments() {
        let mut g = Turned::new(Turns::gemma(), false, false);
        let pieces = ["<|tool_call>call:get_wea", "ther{ci", "ty:<|\"|>Par", "is<|\"|>,n:", "12}", "<tool_call|>"];
        let outs: Vec<String> = pieces.iter().map(|p| g.feed(p)).collect();
        assert_eq!(outs[0], "");
        assert_eq!(outs[1], "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"ci");
        assert_eq!(outs[2], "ty\":\"Par");
        assert_eq!(outs[3], "is\",\"n\":");
        assert_eq!(outs[4], "12}}\n</tool_call>");
        assert_eq!(outs[5], "");
    }

    /// A call that is cut is closed where it can be.
    #[test]
    fn a_call_cut_short_is_closed() {
        let cut = |s: &str| read(s, 4, false);
        assert_eq!(cut("<|tool_call>call:f{a:<|\"|>unfinished"), "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\":\"unfinished\"}}\n</tool_call>");
        assert_eq!(cut("<|tool_call>call:f{a:1,b:{c:2"), "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\":1,\"b\":{\"c\":2}}}\n</tool_call>");
        assert_eq!(cut("<|tool_call>call:f{a:"), "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\":null}}\n</tool_call>");
        assert_eq!(cut("<|tool_call>call:f"), "");
    }

    /// A forced call: the prompt ends with the opening, which reads as the hermes opening where the name is given.
    #[test]
    fn a_forced_call_is_primed() {
        let mut g = Turned::new(Turns::gemma(), false, false);
        assert_eq!(g.prime("<|tool_call>call:get_weather{"), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {");
        assert_eq!(g.feed("city:<|\"|>P<|\"|>}<tool_call|>"), "\"city\":\"P\"}}\n</tool_call>");
        let mut g = Turned::new(Turns::gemma(), false, false);
        assert_eq!(g.prime("<|tool_call>call:"), "");
        assert_eq!(g.feed("get_weather{x:1}"), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"x\":1}}\n</tool_call>");
    }
}
