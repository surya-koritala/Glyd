//! Families whose replies are turns of a markup of their own, read as the engine's other replies are. A reader sits between a reply's text and the reasoning split and the tool parser behind them
//! (`conv::Stream`): it turns the family's markup into the shape those two read, the thinking as `<think>` ... `</think>` and each call in the shape of the family's row of the table of parsers
//! (`tools::Row::call`: a hermes `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, its arguments written as JSON as they come, or Muse's ATEM block as it is), and drops the rest of the markup.
//! A family's row names its reader (`tools::Row::turn`): Kimi-K3's tags (`xtml::Xtml`), Gemma 4's channels (`Gemma`), Muse's messages (`Muse`) and Inkling's blocks (`Inkling`), all behind `Reader`.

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
        })
    }

    pub fn build(self) -> Box<dyn Reader> {
        match self {
            ReaderKind::Kimi { in_think } => Box::new(crate::xtml::Xtml::new(in_think)),
            ReaderKind::Gemma { in_think } => Box::new(Gemma::new(in_think)),
            ReaderKind::Muse { in_think, in_answer } => Box::new(Muse::inside(in_think, in_answer)),
            ReaderKind::Inkling { in_answer } => Box::new(Inkling::inside(in_answer)),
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
const CH_OPEN: &str = "<|channel>";
const CH_CLOSE: &str = "<channel|>";
const CALL_OPEN: &str = "<|tool_call>";
const CALL_CLOSE: &str = "<tool_call|>";
const QUOTE: &str = "<|\"|>";
/// Markers that carry nothing here: the turn's ends and the tool answer's.
const DROPPED: [&str; 5] = ["<|tool_response>", "<tool_response|>", "<turn|>", "<|turn>", CALL_CLOSE];

/// What a call's arguments are expecting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Expect {
    Key,
    Colon,
    Value,
    Next,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Text,
    Thought,
    /// After `<|tool_call>`: `call:NAME` up to the `{` of its arguments.
    Name,
    Args,
}

/// Gemma 4's markup: the thought channel `<|channel>thought\n` ... `<channel|>`, and a call `<|tool_call>call:NAME{key:<|"|>text<|"|>,count:3,more:{...},list:[...]}<tool_call|>` (a string between `<|"|>` marks, a
/// key bare or between them, a number, `true`, `false` and `null` bare, objects and lists in braces and brackets). The thought becomes `<think>` ... `</think>`, a call a hermes one whose arguments are JSON, written as they come.
pub struct Gemma {
    buf: String,
    mode: Mode,
    /// The `<think>` of a reply that starts inside the thought channel, sent with its first text.
    lead: bool,
    /// Just inside the channel: its first word, `thought`, and the new line after it, are the format's.
    skip_word: bool,
    stack: Vec<char>,
    expect: Expect,
    in_str: bool,
    str_is_key: bool,
    /// A bare key or value is being written (a key's quote is open until its colon).
    bare: Option<Expect>,
}

impl Gemma {
    /// `in_think`: the prompt ended inside the thought channel.
    pub fn new(in_think: bool) -> Gemma {
        Gemma {
            buf: String::new(),
            mode: if in_think { Mode::Thought } else { Mode::Text },
            lead: in_think,
            skip_word: false,
            stack: Vec::new(),
            expect: Expect::Key,
            in_str: false,
            str_is_key: false,
            bare: None,
        }
    }

    /// The longest end of `s` that is the start of one of `marks` (held back until it is known whether it is one).
    fn held(s: &str, marks: &[&str]) -> usize {
        marks.iter().map(|m| (1..m.len()).rev().find(|&k| m.is_char_boundary(k) && s.ends_with(&m[..k])).unwrap_or(0)).max().unwrap_or(0)
    }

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

    /// Text and thought: up to a marker, which is acted on.
    fn text(&mut self, out: &mut String) -> bool {
        if std::mem::take(&mut self.lead) {
            out.push_str("<think>");
        }
        if self.skip_word {
            // (`thought` and its new line)
            let word = "thought";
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
        let marks: Vec<&str> = [CH_OPEN, CH_CLOSE, CALL_OPEN].into_iter().chain(DROPPED).collect();
        let found = marks.iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min_by_key(|&(i, m)| (i, std::cmp::Reverse(m.len())));
        let Some((at, mark)) = found else {
            let n = self.buf.len() - Self::held(&self.buf, &marks);
            let t: String = self.buf.drain(..n).collect();
            out.push_str(&t);
            return false;
        };
        let t: String = self.buf.drain(..at + mark.len()).collect();
        out.push_str(&t[..at]);
        match (mark, self.mode) {
            (CH_OPEN, Mode::Text) => {
                out.push_str("<think>");
                self.mode = Mode::Thought;
                self.skip_word = true;
            }
            (CH_CLOSE, Mode::Thought) => {
                out.push_str("</think>");
                self.mode = Mode::Text;
            }
            (CALL_OPEN, _) => {
                if self.mode == Mode::Thought {
                    out.push_str("</think>");
                }
                self.mode = Mode::Name;
            }
            _ => {}
        }
        true
    }

    /// `call:NAME{`: the call's opening, as a hermes one up to its arguments.
    fn name(&mut self, out: &mut String) -> bool {
        let Some(i) = self.buf.find('{') else { return false };
        let header: String = self.buf.drain(..=i).collect();
        let name = header[..i].trim().trim_start_matches("call:").trim().to_string();
        out.push_str(&format!("<tool_call>\n{{\"name\": {}, \"arguments\": {{", crate::server::jstr(&name)));
        self.stack = vec!['{'];
        (self.expect, self.in_str, self.str_is_key, self.bare) = (Expect::Key, false, false, None);
        self.mode = Mode::Args;
        true
    }

    /// The arguments, a character at a time: written as JSON until the `}` that closes them.
    fn args(&mut self, out: &mut String) -> bool {
        let mut pos = 0;
        while pos < self.buf.len() {
            let rest = &self.buf[pos..];
            if rest.starts_with(QUOTE) {
                pos += QUOTE.len();
                if self.in_str {
                    out.push('"');
                    self.in_str = false;
                    self.expect = if self.str_is_key { Expect::Colon } else { Expect::Next };
                } else {
                    self.close_bare(out);
                    self.str_is_key = self.expect == Expect::Key;
                    self.in_str = true;
                    out.push('"');
                }
                continue;
            }
            if QUOTE.starts_with(rest) {
                break; // (it may be the mark: wait)
            }
            let c = rest.chars().next().unwrap_or(' ');
            pos += c.len_utf8();
            if self.in_str {
                Self::escape(c, out);
                continue;
            }
            match c {
                ':' if self.bare == Some(Expect::Key) => {
                    out.push_str("\":");
                    self.bare = None;
                    self.expect = Expect::Value;
                }
                ':' => {
                    out.push(':');
                    self.expect = Expect::Value;
                }
                c if c.is_whitespace() => {}
                '{' | '[' => {
                    self.close_bare(out);
                    out.push(c);
                    self.stack.push(c);
                    self.expect = if c == '{' { Expect::Key } else { Expect::Value };
                }
                '}' | ']' => {
                    self.close_bare(out);
                    self.stack.pop();
                    if self.stack.is_empty() {
                        // the arguments are closed: the call's object, and its block
                        out.push_str("}}\n</tool_call>");
                        self.buf.drain(..pos);
                        self.mode = Mode::Text;
                        return true;
                    }
                    out.push(c);
                    self.expect = Expect::Next;
                }
                ',' => {
                    self.close_bare(out);
                    out.push(',');
                    self.expect = if self.stack.last() == Some(&'{') { Expect::Key } else { Expect::Value };
                }
                c => {
                    if self.bare.is_none() {
                        self.bare = Some(self.expect);
                        if self.expect == Expect::Key {
                            out.push('"');
                        }
                    }
                    if self.bare == Some(Expect::Key) {
                        Self::escape(c, out);
                    } else {
                        out.push(c);
                    }
                }
            }
        }
        self.buf.drain(..pos);
        false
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
}

impl Reader for Gemma {
    fn feed(&mut self, text: &str) -> String {
        self.buf.push_str(text);
        let mut out = String::new();
        loop {
            let again = match self.mode {
                Mode::Text | Mode::Thought => self.text(&mut out),
                Mode::Name => self.name(&mut out),
                Mode::Args => self.args(&mut out),
            };
            if !again {
                break;
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        let mut out = String::new();
        match self.mode {
            Mode::Text | Mode::Thought => {
                if std::mem::take(&mut self.lead) {
                    out.push_str("<think>");
                }
                out.push_str(&std::mem::take(&mut self.buf));
            }
            Mode::Name => {}
            Mode::Args => {
                // (a call left open: closed where it can be, so that what was read is not lost)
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
                self.mode = Mode::Text;
            }
        }
        out
    }

    fn prime(&mut self, opening: &str) -> String {
        self.feed(opening)
    }
}

/// Muse's ATEM replies: a reply is messages, each `[<|start|>assistant] to=RECIPIENT<|message|>BODY<|eom|>` (more follows) or `...<|eot|>` (the turn ends): the recipient `self` is the thinking, `user` the answer, any other a tool,
/// whose body is its `<atem:function_calls>` block. The thinking becomes `<think>` ... `</think>`, the answer is text and a tool's block goes on as it is, for the tool parser (its row, `tools::Row::atem`); the markup is dropped.
pub struct Muse {
    buf: String,
    /// Reading a message's header (up to `<|message|>`), else its body for this recipient.
    body: Option<Recipient>,
    think_open: bool,
    /// The `<think>` of a reply that starts inside a message to itself, sent with its first text.
    lead: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Recipient {
    Myself,
    User,
    Tool,
}

const M_MSG: &str = "<|message|>";
const M_ENDS: [&str; 3] = ["<|eom|>", "<|eot|>", "<|start|>"];

impl Muse {
    pub fn new() -> Muse {
        Muse::inside(false, false)
    }

    /// `in_think`: the prompt ended inside a message to itself (`MUSE_THINK`), which the reply goes on with; `in_answer`: inside one to the user (`MUSE_ANSWER`).
    pub fn inside(in_think: bool, in_answer: bool) -> Muse {
        let body = if in_think { Some(Recipient::Myself) } else { in_answer.then_some(Recipient::User) };
        Muse { buf: String::new(), body, think_open: in_think, lead: in_think }
    }

    fn step(&mut self, out: &mut String) -> bool {
        match self.body {
            None => {
                let Some(i) = self.buf.find(M_MSG) else { return false };
                let header: String = self.buf.drain(..i + M_MSG.len()).collect();
                let header = &header[..i];
                let to = header.split("to=").nth(1).map(|t| t.split_whitespace().next().unwrap_or("")).unwrap_or("user");
                let r = match to {
                    "self" => Recipient::Myself,
                    "" | "user" => Recipient::User,
                    _ => Recipient::Tool,
                };
                if r != Recipient::Myself && std::mem::take(&mut self.think_open) {
                    out.push_str("</think>");
                }
                if r == Recipient::Myself && !self.think_open {
                    out.push_str("<think>");
                    self.think_open = true;
                }
                self.body = Some(r);
                true
            }
            Some(_) => {
                let found = M_ENDS.iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min_by_key(|&(i, _)| i);
                let Some((at, mark)) = found else {
                    let n = self.buf.len() - Gemma::held(&self.buf, &M_ENDS);
                    let t: String = self.buf.drain(..n).collect();
                    out.push_str(&t);
                    return false;
                };
                let t: String = self.buf.drain(..at + mark.len()).collect();
                out.push_str(&t[..at]);
                self.body = None;
                // (`<|start|>assistant`: the next message's own start, dropped; a header may follow without it)
                if mark == "<|start|>" {
                    self.buf = self.buf.trim_start_matches("assistant").to_string();
                }
                true
            }
        }
    }
}

impl Default for Muse {
    fn default() -> Muse {
        Muse::new()
    }
}

impl Reader for Muse {
    fn feed(&mut self, text: &str) -> String {
        self.buf.push_str(text);
        let mut out = String::new();
        if std::mem::take(&mut self.lead) {
            out.push_str("<think>");
        }
        // (`<|start|>assistant` at the head of a header is dropped as it comes)
        while self.step(&mut out) {
            if self.body.is_none() {
                for lead in ["<|start|>assistant", "<|start|>"] {
                    if let Some(rest) = self.buf.strip_prefix(lead) {
                        self.buf = rest.to_string();
                        break;
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        let mut out = String::new();
        if std::mem::take(&mut self.lead) {
            out.push_str("<think>");
        }
        if self.body.is_some() {
            out.push_str(&std::mem::take(&mut self.buf));
        }
        out
    }

    fn prime(&mut self, opening: &str) -> String {
        self.feed(opening)
    }
}

/// What heads every block of an Inkling reply: the model's turn.
pub const INK_HEADER: &str = "<|message_model|>";
/// The marks of an Inkling block's content: the thinking, the answer's text, a call.
pub const INK_THINK: &str = "<|content_thinking|>";
pub const INK_TEXT: &str = "<|content_text|>";
pub const INK_CALL: &str = "<|content_invoke_tool_json|>";
/// What closes every block.
pub const INK_END: &str = "<|end_message|>";
/// The family's end of a turn (its end-of-sequence token, where a reply's text holds it).
const INK_STOP: &str = "<|content_model_end_sampling|>";
/// The content marks a block opens with: the three above, and the two the release's own response template reads as text.
const INK_OPENS: [(&str, Block); 5] = [
    (INK_THINK, Block::Thinking),
    (INK_TEXT, Block::Text),
    (INK_CALL, Block::Call),
    ("<|content_tool_error|>", Block::Text),
    ("<|content_invoke_tool_text|>", Block::Text),
];

/// The head of a text block after the prompt `prompt`, as the model would write it: the turn's header where the prompt does not end with it (Inkling's
/// generation prompt does, Inkling 2's template writes none), and the text's mark. A reply held to a grammar from its first token is given it, since
/// the grammar would not let the model write it.
pub fn inkling_answer(prompt: &str) -> String {
    format!("{}{INK_TEXT}", if prompt.ends_with(INK_HEADER) { "" } else { INK_HEADER })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Block {
    Thinking,
    Text,
    Call,
}

/// Inkling's and Inkling 2's replies: a turn is blocks, each `<|message_model|>` and a content mark, its body, `<|end_message|>`:
/// `<|content_thinking|>` the thinking, `<|content_text|>` the answer, and `NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}` a call, its
/// function's name before the mark too (the release's template and its response template; llama.cpp's reader of the family). The thinking becomes
/// `<think>` ... `</think>`, the answer is text, and a call is written when its block closes as a hermes one, its arguments the text the model wrote;
/// the markup is dropped. Text that no block holds (a reply that began with no mark) is the answer's.
pub struct Inkling {
    buf: String,
    /// None: between blocks, reading a header up to its content mark; else the block whose body is read.
    block: Option<Block>,
    /// The name a call's header gave it (what the JSON names it wins).
    name: String,
    think_open: bool,
}

impl Inkling {
    pub fn new() -> Inkling {
        Inkling::inside(false)
    }

    /// `in_answer`: the prompt ended inside a text block (`inkling_answer`), which the reply goes on with.
    pub fn inside(in_answer: bool) -> Inkling {
        Inkling { buf: String::new(), block: in_answer.then_some(Block::Text), name: String::new(), think_open: false }
    }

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

    /// A call's block as a hermes call: its name the JSON's (else the header's), its arguments the text of `args` as written. A body that is no such
    /// object goes on as it is between the marks, for the tool parser to refuse.
    fn call(&self, body: &str, out: &mut String) {
        let valid = serde_json::from_str::<serde_json::Value>(body).is_ok_and(|v| v.get("args").is_some_and(serde_json::Value::is_object));
        let args = Inkling::member(body, "args").filter(|_| valid);
        out.push_str("<tool_call>\n");
        match args {
            Some(args) => {
                let named: Option<String> = Inkling::member(body, "name").and_then(|n| serde_json::from_str(n).ok());
                let name = named.unwrap_or_else(|| self.name.clone());
                out.push_str("{\"name\": \"");
                name.chars().for_each(|c| Gemma::escape(c, out));
                out.push_str("\", \"arguments\": ");
                out.push_str(args);
                out.push('}');
            }
            None => out.push_str(body),
        }
        out.push_str("\n</tool_call>");
    }

    fn step(&mut self, out: &mut String) -> bool {
        match self.block {
            None => {
                let open = INK_OPENS.iter().filter_map(|(m, b)| self.buf.find(m).map(|i| (i, *m, *b))).min_by_key(|x| x.0);
                let stop = self.buf.find(INK_STOP);
                let Some((i, mark, block)) = open.filter(|o| stop.is_none_or(|s| o.0 < s)) else {
                    // (the turn's end: dropped with what came before it of a header)
                    let Some(s) = stop else { return false };
                    self.buf.drain(..s + INK_STOP.len());
                    return true;
                };
                let header: String = self.buf.drain(..i + mark.len()).collect();
                let header = &header[..i];
                self.name = header.rsplit(INK_HEADER).next().unwrap_or("").trim().to_string();
                if block != Block::Thinking && std::mem::take(&mut self.think_open) {
                    out.push_str("</think>");
                }
                if block == Block::Thinking && !self.think_open {
                    out.push_str("<think>");
                    self.think_open = true;
                }
                self.block = Some(block);
                true
            }
            Some(block) => {
                let ends = [INK_END, INK_STOP];
                let found = ends.iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min_by_key(|&(i, _)| i);
                let Some((at, mark)) = found else {
                    // (a call is written when its block closes; the others' text as it comes, but what may begin the closing mark)
                    if block != Block::Call {
                        let n = self.buf.len() - Gemma::held(&self.buf, &ends);
                        let t: String = self.buf.drain(..n).collect();
                        out.push_str(&t);
                    }
                    return false;
                };
                let t: String = self.buf.drain(..at + mark.len()).collect();
                match block {
                    Block::Call => self.call(&t[..at], out),
                    _ => out.push_str(&t[..at]),
                }
                self.block = None;
                true
            }
        }
    }
}

impl Default for Inkling {
    fn default() -> Inkling {
        Inkling::new()
    }
}

impl Reader for Inkling {
    fn feed(&mut self, text: &str) -> String {
        self.buf.push_str(text);
        let mut out = String::new();
        while self.step(&mut out) {}
        out
    }

    fn finish(&mut self) -> String {
        let mut out = String::new();
        let rest = std::mem::take(&mut self.buf);
        match self.block {
            // (a call the reply ended inside: what there is of it, for the tool parser)
            Some(Block::Call) => self.call(&rest, &mut out),
            Some(_) => out.push_str(&rest),
            // (text no block holds: the answer's, a header's own mark dropped)
            None => {
                let text = rest.replace(INK_HEADER, "");
                if !text.trim().is_empty() {
                    if std::mem::take(&mut self.think_open) {
                        out.push_str("</think>");
                    }
                    out.push_str(&text);
                }
            }
        }
        self.block = None;
        out
    }

    fn prime(&mut self, opening: &str) -> String {
        self.feed(opening)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reply read in pieces of `n` characters: what it reads as.
    fn read(reply: &str, n: usize, in_think: bool) -> String {
        let mut g = Gemma::new(in_think);
        let chars: Vec<char> = reply.chars().collect();
        let mut out = String::new();
        for c in chars.chunks(n.max(1)) {
            out.push_str(&g.feed(&c.iter().collect::<String>()));
        }
        out + &g.finish()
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
        let mut g = Gemma::new(false);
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
        let mut g = Gemma::new(false);
        assert_eq!(g.prime("<|tool_call>call:get_weather{"), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {");
        assert_eq!(g.feed("city:<|\"|>P<|\"|>}<tool_call|>"), "\"city\":\"P\"}}\n</tool_call>");
        let mut g = Gemma::new(false);
        assert_eq!(g.prime("<|tool_call>call:"), "");
        assert_eq!(g.feed("get_weather{x:1}"), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"x\":1}}\n</tool_call>");
    }
}
