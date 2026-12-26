//! A conversation with the model: the messages through the chat template to token ids, a reply streamed as text (decoded a few tokens at a time, never half a character), cut at a stop string.

use crate::chat::{Chat, Message, Options};
use crate::ffi::{err, Result};
use crate::sampler::Params;
use crate::sched::{Finish, Reply};
use crate::tok::Tok;

/// What a request asks for besides its messages.
#[derive(Clone, Debug)]
pub struct Request {
    pub params: Params,
    pub max_new: usize,
    pub stop: Vec<String>,
    /// Some(false) closes the thinking of a template that has it (Qwen3's `enable_thinking`).
    pub thinking: Option<bool>,
    /// The other variables the request gives the chat template (`chat_template_kwargs`: `reasoning_effort`, `date_string` ...), as they were given.
    pub template_kwargs: Vec<(String, glyd_gpu::json::Value)>,
    /// The most tokens the reply's thinking may be (vLLM's `thinking_token_budget`, else the server's `--reasoning-budget`); None: no bound.
    pub thinking_budget: Option<usize>,
    /// Go on past the end-of-sequence token (vLLM's `ignore_eos`, for a run of a set length).
    pub ignore_eos: bool,
    /// Tokens besides the end tokens that end the reply (vLLM's `stop_token_ids`), kept in the text or not (`include_stop_str_in_output`), and whether the text leaves out the special tokens (`skip_special_tokens`: yes).
    pub stop_ids: Vec<u32>,
    pub include_stop: bool,
    pub skip_special: bool,
}

impl Request {
    /// What the chat template is given besides the messages: the generation prompt, `enable_thinking` where asked, the request's other variables.
    pub fn template_options(&self) -> Options {
        let mut o = Options::new(true).thinking(self.thinking);
        o.kwargs.extend(self.template_kwargs.iter().cloned());
        o
    }
}

impl Default for Request {
    fn default() -> Request {
        Request {
            params: Params::default(),
            max_new: 2048,
            stop: Vec::new(),
            thinking: None,
            template_kwargs: Vec::new(),
            thinking_budget: None,
            ignore_eos: false,
            stop_ids: Vec::new(),
            include_stop: false,
            skip_special: true,
        }
    }
}

/// How a reply went: its text, why it ended, and the tokens it took and made.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub text: String,
    pub finish: Finish,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// The reply's thinking was closed by its budget, not by the model (`Talk::reply_bounded`).
    pub thinking_cut: bool,
}

/// Where Kimi-K3's generation prompt ends inside the think channel (`xtml::Xtml` then starts the reply with the thinking's mark).
pub const XTML_THINK: &str = "<|open|>think<|sep|>";

/// Text from tokens as they come: the part of the decoding that is complete (it does not end in half a character) and new since the last.
pub struct Stream {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
    /// The text leaves out the special tokens (vLLM's `skip_special_tokens`).
    skip: bool,
    /// A family's markup read as the other models' replies are (`reader::Reader`: Kimi-K3's tags, Gemma 4's), and what a forced call's opening read as.
    reader: Option<Box<dyn crate::reader::Reader>>,
    primed: String,
    /// The marks read by their ids (`tools::Marks`): each token and the character it is written as, whether or not the text leaves out the special tokens.
    marks: Vec<(u32, char)>,
}

impl Default for Stream {
    fn default() -> Stream {
        Stream::new()
    }
}

impl Stream {
    pub fn new() -> Stream {
        Stream { ids: Vec::new(), prefix: 0, read: 0, skip: false, reader: None, primed: String::new(), marks: Vec::new() }
    }

    /// The marks read by their ids: a token of `marks` is written as its character (`tools::Marks::hide`), and a character of theirs that the text itself holds as U+FFFD,
    /// so that the reader finds a mark where the model wrote its token and nowhere else.
    pub fn with_marks(mut self, marks: Vec<(u32, char)>) -> Stream {
        self.marks = marks;
        self
    }

    /// The reply read through the reader `k` names, where one is.
    pub fn with_reader(mut self, k: Option<crate::reader::ReaderKind>) -> Stream {
        self.reader = k.map(crate::reader::ReaderKind::build);
        self
    }

    /// The reader told what the prompt ends with (a forced call's opening): the reply is read on from there; what the opening reads as is `primed`.
    pub fn prime(&mut self, opening: &str) {
        if let Some(r) = &mut self.reader {
            self.primed = r.prime(opening);
        }
    }

    /// What a forced call's opening read as (the tool parser starts from it).
    pub fn primed(&self) -> &str {
        &self.primed
    }

    /// A stream whose text leaves out the special tokens.
    pub fn skipping() -> Stream {
        Stream { skip: true, ..Stream::new() }
    }

    /// The text `token` completes, if any (empty where it ends in the middle of a character).
    pub fn push(&mut self, tok: &Tok, token: u32) -> Result<String> {
        if let Some(&(_, c)) = self.marks.iter().find(|m| m.0 == token) {
            // (a mark read by its id: what the tokens before it left (half a character as it decodes), then its character; the text after it is decoded with the
            // mark first, as the tokens around a special token are)
            let before = tok.decode_with(&self.ids[self.prefix..self.read], self.skip)?;
            let now = tok.decode_with(&self.ids[self.prefix..], self.skip)?;
            let mut out = self.plain(now.get(before.len()..).unwrap_or(""));
            out.push(c);
            self.ids.push(token);
            self.prefix = self.ids.len() - 1;
            self.read = self.ids.len();
            return Ok(match &mut self.reader {
                Some(r) => r.feed(&out),
                None => out,
            });
        }
        self.ids.push(token);
        let before = tok.decode_with(&self.ids[self.prefix..self.read], self.skip)?;
        let now = tok.decode_with(&self.ids[self.prefix..], self.skip)?;
        if now.len() > before.len() && !now.ends_with('\u{FFFD}') {
            let out = self.plain(now.get(before.len()..).unwrap_or(""));
            self.prefix = self.read;
            self.read = self.ids.len();
            Ok(match &mut self.reader {
                Some(r) => r.feed(&out),
                None => out,
            })
        } else {
            Ok(String::new())
        }
    }

    /// Text the model wrote as text: where marks are read by their ids, a character of theirs in it is U+FFFD (the reader finds no mark that is not its token), and
    /// so is one of a reader's own marks of the thinking (the split finds none that the reader did not put there).
    fn plain(&self, text: &str) -> String {
        let read = self.reader.is_some();
        if self.marks.is_empty() && !read {
            return text.to_string();
        }
        text.chars().map(|c| if self.marks.iter().any(|m| m.1 == c) || (read && crate::reader::is_mark(c)) { '\u{FFFD}' } else { c }).collect()
    }

    /// What is left where the reply ended (a character that never finished comes out as it decodes).
    pub fn finish(&mut self, tok: &Tok) -> Result<String> {
        let before = tok.decode_with(&self.ids[self.prefix..self.read], self.skip)?;
        let now = tok.decode_with(&self.ids[self.prefix..], self.skip)?;
        let tail = self.plain(now.get(before.len()..).unwrap_or(""));
        Ok(match &mut self.reader {
            Some(r) => r.feed(&tail) + &r.finish(),
            None => tail,
        })
    }
}

/// Text held back where it might begin a stop string, and cut where one is found.
pub struct Stops {
    stops: Vec<String>,
    held: String,
    pub hit: bool,
    /// The stop string that was found (Anthropic's `stop_sequence`).
    pub matched: Option<String>,
    /// The stop string that was found is part of the text (vLLM's `include_stop_str_in_output`).
    include: bool,
}

impl Stops {
    pub fn new(stops: &[String]) -> Stops {
        Stops { stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(), held: String::new(), hit: false, matched: None, include: false }
    }

    /// Keeps the stop string that ends the text in it.
    pub fn including(mut self, yes: bool) -> Stops {
        self.include = yes;
        self
    }

    /// `text` in, the text that is safe to show out (and `hit` set where a stop string is complete: what came before it is shown, the string and the rest are not).
    pub fn feed(&mut self, text: &str) -> String {
        if self.hit {
            return String::new();
        }
        self.held.push_str(text);
        let cut = self.stops.iter().filter_map(|s| self.held.find(s.as_str()).map(|i| (i, s.len(), s))).min_by_key(|&(i, ..)| i);
        if let Some((i, len, which)) = cut {
            self.hit = true;
            self.matched = Some(which.clone());
            let out = self.held[..if self.include { i + len } else { i }].to_string();
            self.held.clear();
            return out;
        }
        // keep the end that could still become a stop string
        let mut keep = 0;
        for s in &self.stops {
            for k in (1..s.len()).rev() {
                if s.is_char_boundary(k) && self.held.ends_with(&s[..k]) {
                    keep = keep.max(k);
                    break;
                }
            }
        }
        let at = self.held.len() - keep;
        let at = (0..=at).rev().find(|&i| self.held.is_char_boundary(i)).unwrap_or(0);
        let out = self.held[..at].to_string();
        self.held.drain(..at);
        out
    }

    /// What is held when the reply ends without a stop string.
    pub fn flush(&mut self) -> String {
        if self.hit {
            return String::new();
        }
        std::mem::take(&mut self.held)
    }
}

/// Where a piece of a reply belongs: the model's thinking, or its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Reasoning,
    Content,
}

enum Phase {
    /// The reply has not shown yet whether it starts with `<think>`.
    Start,
    Thinking,
    /// Just after `</think>`: the template's newlines before the answer are not text.
    After,
    Answer,
}

/// A reply's text split into thinking and answer where the model writes `<think>` ... `</think>` first (Qwen3's way): what a reasoning parser does on a server. Text that may still be the
/// start of a tag is held back until it is not. A reader's text (`Splitter::read`) has marks that no text has, so its thinking is found wherever it stands.
pub struct Splitter {
    phase: Phase,
    buf: String,
    fresh: bool,
    /// Thinking may come again after the answer has begun (a reader's text).
    again: bool,
    /// What has come: text of the answer, and of a thought.
    answered: bool,
    thought: bool,
    /// The marks of the thinking (`<think>`, `</think>`; a row derived from a template may have others: `tools::Row::split_marks`).
    open: String,
    close: String,
}

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

impl Splitter {
    /// `in_thinking`: the prompt ended inside the thinking (a template that opens `<think>` itself).
    pub fn new(in_thinking: bool) -> Splitter {
        Splitter::with_marks(in_thinking, OPEN, CLOSE)
    }

    /// The splitter of a text that a family's reader read (`reader::THINK`).
    pub fn read() -> Splitter {
        Splitter { again: true, ..Splitter::with_marks(false, crate::reader::THINK, crate::reader::THOUGHT) }
    }

    /// A splitter of a thinking between `open` and `close`.
    pub fn with_marks(in_thinking: bool, open: &str, close: &str) -> Splitter {
        Splitter {
            phase: if in_thinking { Phase::Thinking } else { Phase::Start },
            buf: String::new(),
            fresh: in_thinking,
            again: false,
            answered: false,
            thought: false,
            open: open.to_string(),
            close: close.to_string(),
        }
    }

    /// Whether the reply is inside its thinking now.
    pub fn thinking(&self) -> bool {
        matches!(self.phase, Phase::Thinking)
    }

    fn held_tag(buf: &str, tag: &str) -> usize {
        (1..tag.len()).rev().find(|&k| tag.is_char_boundary(k) && buf.ends_with(&tag[..k])).unwrap_or(0)
    }

    pub fn feed(&mut self, text: &str) -> Vec<(Part, String)> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            match self.phase {
                Phase::Start => {
                    let t = self.buf.trim_start();
                    if t.is_empty() {
                        break;
                    }
                    if let Some(rest) = t.strip_prefix(self.open.as_str()) {
                        self.buf = rest.to_string();
                        self.phase = Phase::Thinking;
                        self.fresh = true;
                    } else if self.open.starts_with(t) {
                        break;
                    } else {
                        self.phase = Phase::Answer;
                    }
                }
                Phase::Thinking => {
                    if self.fresh {
                        let t = self.buf.trim_start().to_string();
                        self.buf = t;
                        if self.buf.is_empty() {
                            break;
                        }
                        self.fresh = false;
                        // (another thought than the one before: a line of its own)
                        if self.thought && !self.buf.starts_with(self.close.as_str()) {
                            out.push((Part::Reasoning, "\n".to_string()));
                        }
                    }
                    if let Some(i) = self.buf.find(self.close.as_str()) {
                        let r = self.buf[..i].trim_end_matches(['\n', ' ']).to_string();
                        if !r.is_empty() {
                            self.thought = true;
                            out.push((Part::Reasoning, r));
                        }
                        self.buf = self.buf[i + self.close.len()..].to_string();
                        self.phase = Phase::After;
                        continue;
                    }
                    // what may still be the closing tag, and the whitespace before it (which is not text if it is), is held
                    let body = self.buf.trim_end_matches(['\n', ' ', '\t']);
                    let tag_at = body.len() - Self::held_tag(body, &self.close);
                    let cut = body[..tag_at].trim_end_matches(['\n', ' ', '\t']).len();
                    if cut > 0 {
                        self.thought = true;
                        out.push((Part::Reasoning, self.buf[..cut].to_string()));
                        self.buf.drain(..cut);
                    }
                    break;
                }
                // (between two pieces of the answer what the model wrote stands as it is)
                Phase::After if self.answered => self.phase = Phase::Answer,
                Phase::After => {
                    let t = self.buf.trim_start().to_string();
                    if t.is_empty() {
                        self.buf.clear();
                        break;
                    }
                    self.buf = t;
                    self.phase = Phase::Answer;
                }
                Phase::Answer => {
                    let next = if self.again { self.buf.find(self.open.as_str()) } else { None };
                    let rest = next.map(|i| self.buf.split_off(i));
                    if !self.buf.is_empty() {
                        self.answered = true;
                        out.push((Part::Content, std::mem::take(&mut self.buf)));
                    }
                    let Some(rest) = rest else { break };
                    self.buf = rest[self.open.len()..].to_string();
                    self.phase = Phase::Thinking;
                    self.fresh = true;
                }
            }
        }
        out
    }

    /// What is held where the reply ends.
    pub fn finish(&mut self) -> Vec<(Part, String)> {
        let rest = std::mem::take(&mut self.buf);
        match self.phase {
            Phase::Start if !rest.is_empty() => vec![(Part::Content, rest)],
            Phase::Thinking if !rest.is_empty() => vec![(Part::Reasoning, rest.trim_end().to_string())],
            _ => Vec::new(),
        }
    }

    /// A whole reply split at once: (thinking, answer).
    pub fn split(text: &str, in_thinking: bool) -> (String, String) {
        Splitter::new(in_thinking).whole(text)
    }

    /// `text`, all there is, split at once: (thinking, answer).
    pub fn whole(mut self, text: &str) -> (String, String) {
        let (mut think, mut answer) = (String::new(), String::new());
        for (part, t) in self.feed(text).into_iter().chain(self.finish()) {
            match part {
                Part::Reasoning => think.push_str(&t),
                Part::Content => answer.push_str(&t),
            }
        }
        (think, answer)
    }
}

/// What a conversation takes its replies from: the engine itself (one reply at a time) or the scheduler's sequences (`server::Remote`).
pub trait Gen {
    /// The tokens a prompt and its reply can take together.
    fn capacity(&self) -> usize;
    /// A reply to `prompt`: its tokens as they are chosen (`each` says whether to go on), with how it ended.
    fn reply(&mut self, prompt: &[u32], o: &Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, Finish)>;
    /// What the model holds on the GPU by what it is for (None: this engine does not say).
    fn held(&self) -> Option<crate::dev::Held> {
        None
    }
    /// The engine as a scheduler's step for up to `users` sequences at once, with the sequences it made room for (a model that runs one sequence at a time: one); None where
    /// the engine is not one (`serve` refuses it: every model it serves is a step).
    fn as_step(&mut self, _users: usize) -> Result<Option<(usize, &mut dyn crate::sched::ModelStep)>> {
        Ok(None)
    }
    /// Which replies are guessed ahead, as the start says it: of a server's engine once `as_step` has made its room, on which it can depend. None: nothing guesses, or the loader said it.
    fn drafting(&self) -> Option<String> {
        None
    }
    /// The part (0 to 1) of the GPU's free memory `as_step` makes its keys and values and its sequences' states of (1: all of it; `serve --with` gives the first model half).
    fn share_memory(&mut self, _part: f64) {}
    /// The plan the loader took: `as_step` holds at most its `users` sequences, their keys, values and states in its `kv` bytes (src/plan.rs `LoadPlan`); an engine no
    /// plan sized takes what the GPU's free memory leaves.
    fn take_plan(&mut self, _users: usize, _kv: u64) {}
    /// The route of the page `img` picked by the model's router (`dynamic::Dyn::look`), before its place in the prompt is made: an engine with none does nothing.
    fn look(&mut self, _img: &crate::vision::Image) -> Result<()> {
        Ok(())
    }
    /// The images of the next `reply`'s prompt, in order (each one's place in the prompt as many image tokens as its rows): an engine whose model has a vision
    /// tower reads them; any other refuses them.
    fn see(&mut self, images: Vec<std::sync::Arc<crate::vision::Image>>) -> Result<()> {
        if images.is_empty() {
            Ok(())
        } else {
            err("this model reads no images")
        }
    }
    /// A reply's speed is this engine's own, for the planner to keep (`plan::observe`): not where the replies are a scheduler's sequences (`server::Remote`), which
    /// are timed where they run.
    fn own_speed(&self) -> bool {
        true
    }
    /// LoRA adapters served on the model (src/lora.rs), which it loaded from `dir` (config `m`): placed on its products before it is served, `pool` of them
    /// on the GPU and in host memory. An engine that cannot serve them refuses in words.
    fn adapt(
        &mut self,
        _dir: &std::path::Path,
        _m: &crate::runtime::config::ModelConfig,
        set: &[crate::lora::Adapter],
        _pool: crate::lora::Pool,
    ) -> Result<()> {
        if set.is_empty() {
            Ok(())
        } else {
            err("--lora: adapters are served on a model whole on one GPU, not one whose layers are cut over GPUs or split across a group of them")
        }
    }
}

/// A chat prompt's ids: of its segments where the tokenizer makes them so (Qwen4's: `qwen4_chat::ids`), else of its text whole; the turns read before are not read again (`Tok::encode_turns`).
fn ids_of(tok: &Tok, text: &str, messages: &[Message], o: &crate::chat::Options) -> Result<Vec<u32>> {
    match crate::qwen4_chat::ids(tok, text, &crate::chat::messages_json(messages), o, 0) {
        Some(ids) => Ok(ids),
        None => tok.encode_turns(text, 0),
    }
}

/// The ids a chat reply starts from, and whether the prompt ends inside the thinking (a template that opens `<think>` itself): the template's text read as ids, or, where the model has no template, `role: text` lines.
pub fn chat_prompt(chat: Option<&Chat>, tok: &Tok, messages: &[Message], r: &Request) -> Result<(Vec<u32>, bool)> {
    match chat {
        Some(c) => {
            let o = r.template_options();
            let text = c.render_with(messages, &o)?;
            let in_thinking = text.trim_end().ends_with(OPEN);
            Ok((ids_of(tok, &text, messages, &o)?, in_thinking))
        }
        None => {
            let mut t = messages.iter().map(|m| format!("{}: {}", m.role, m.content)).collect::<Vec<_>>().join("\n");
            t.push_str("\nassistant:");
            Ok((tok.encode(&t)?, false))
        }
    }
}

/// The tokens of the marks that open and close a model's thinking (`tools::Row::reasoning`): None for a row with no thinking, and for one whose closing mark
/// does not begin and end with a token of its own (an added token), since a mark written in the vocabulary's ordinary pieces is split otherwise by what stands
/// beside it and cannot be told by its tokens (the server's rule and the terminal's: `server::thinking_marks`, `Talk::thinking_within`).
pub(crate) fn thinking_ids(row: &crate::tools::Row, tok: &Tok) -> Option<(Vec<u32>, Vec<u32>)> {
    let (open, close) = row.reasoning.clone()?;
    let ids = |t: &str| tok.encode_with(t, false).ok().filter(|i| !i.is_empty());
    let (open, close, own) = (ids(&open)?, ids(&close)?, tok.added_ids());
    (own.contains(close.first()?) && own.contains(close.last()?) && own.contains(open.last()?)).then_some((open, close))
}

pub struct Talk<'a> {
    pub e: &'a mut dyn Gen,
    pub tok: &'a Tok,
    pub chat: Option<&'a Chat>,
}

impl Talk<'_> {
    /// Whether the generation prompt of `messages` opens the thinking itself (a template that ends its prompt with `<think>`): the reply starts inside it.
    pub fn opens_thinking(&self, messages: &[Message], r: &Request) -> bool {
        self.chat.and_then(|c| c.render_with(messages, &r.template_options()).ok()).is_some_and(|t| t.trim_end().ends_with(OPEN))
    }

    /// The messages as the token ids a reply starts from (the template's, with its generation prompt).
    pub fn prompt_ids(&self, messages: &[Message], r: &Request) -> Result<Vec<u32>> {
        match self.chat {
            Some(c) => {
                let o = r.template_options();
                ids_of(self.tok, &c.render_with(messages, &o)?, messages, &o)
            }
            None => {
                let mut t = messages.iter().map(|m| format!("{}: {}", m.role, m.content)).collect::<Vec<_>>().join("\n");
                t.push_str("\nassistant:");
                self.tok.encode(&t)
            }
        }
    }

    /// A reply to `messages`, its text given to `on_text` as it comes (which says whether to go on), the thinking's marks in it (`splitter` reads them).
    pub fn reply(&mut self, messages: &[Message], r: &Request, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Outcome> {
        let prompt = self.prompt_ids(messages, r)?;
        self.reply_to(&prompt, r, on_text)
    }

    /// What splits the text of a reply to `messages` into thinking and answer: a family's reader has marks of its own for it, and a prompt may have opened the
    /// thinking (`opens_thinking`: the model's own text then has the closing mark alone).
    pub fn splitter(&self, messages: &[Message], r: &Request) -> Splitter {
        match self.chat {
            Some(c) if c.row().turn.is_some() => Splitter::read(),
            _ => Splitter::new(self.opens_thinking(messages, r)),
        }
    }

    /// `reply`, as the terminal's chat is given it: its thinking and its answer as they come (`on_part` says whether to go on).
    pub fn reply_parts(&mut self, messages: &[Message], r: &Request, on_part: &mut dyn FnMut(Part, &str) -> bool) -> Result<Outcome> {
        let mut split = self.splitter(messages, r);
        let done = self.reply(messages, r, &mut |t| split.feed(t).into_iter().all(|(part, t)| on_part(part, &t)))?;
        split.finish().into_iter().all(|(part, t)| on_part(part, &t));
        Ok(done)
    }

    /// The thinking of a reply to `messages` held to `budget` tokens (`reply_bounded`): the marks' tokens and whether the prompt ends inside the thinking, as
    /// the server follows them (`server::thinking_of`). None for a model with no chat template, no thinking, or marks that cannot be told by their tokens
    /// (`thinking_ids`): its thinking is not bounded.
    pub fn thinking_within(&self, messages: &[Message], r: &Request, budget: usize) -> Option<crate::sched::Thinking> {
        use crate::reader::ReaderKind;
        let chat = self.chat?;
        let (open, close) = thinking_ids(chat.row(), self.tok)?;
        let text = chat.render_with(messages, &r.template_options()).ok()?;
        let left_open = matches!(
            ReaderKind::of(chat.row(), &text),
            Some(ReaderKind::Kimi { in_think: true } | ReaderKind::Gemma { in_think: true } | ReaderKind::Muse { in_think: true, .. })
        );
        let inside = text.trim_end().ends_with(OPEN) || left_open;
        Some(crate::sched::Thinking { open, close, inside, budget: Some(budget), ..Default::default() })
    }

    /// A reply to a prompt already in tokens (a plain completion).
    pub fn reply_to(&mut self, prompt: &[u32], r: &Request, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Outcome> {
        self.reply_bounded(prompt, r, None, on_text)
    }

    /// `reply_to`, the reply's thinking held to a budget where `think` gives one (`thinking_within`): once the thinking has taken that many tokens the reply is
    /// stopped, the closing mark is put after what it wrote, and the reply goes on from there to its answer, in the room that is left (the tokens asked for,
    /// less the thinking's and the mark's). It is the scheduler's budget (`sched::Thinking`, llama.cpp's `--reasoning-budget`) on an engine that makes one
    /// reply at a time and takes no token from its caller: the prompt, the thinking and the mark are read again as a prompt, which costs what reading that
    /// many tokens costs. Without it a model that thinks by default could spend all its room thinking, and a prompt given once got no answer.
    pub fn reply_bounded(
        &mut self,
        prompt: &[u32],
        r: &Request,
        think: Option<crate::sched::Thinking>,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Outcome> {
        if prompt.len() + 1 > self.e.capacity() {
            return err(format!(
                "This prompt has {} tokens, longer than the model's context of {} tokens: maximum context length (a longer one: --context N)",
                prompt.len(),
                self.e.capacity()
            ));
        }
        let budget = self.e.capacity().saturating_sub(prompt.len());
        let opts = Reply {
            params: r.params.clone(),
            max_new: r.max_new.min(budget).max(1),
            ignore_eos: r.ignore_eos,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        let tok = self.tok;
        let think = std::cell::RefCell::new(think.as_ref().map(crate::sched::Think::new));
        // (the reply was stopped here, not by its caller: the thinking's budget is spent)
        let cut = std::cell::Cell::new(false);
        // (a family's markup, Kimi-K3's tags or Gemma 4's, through its reader, from inside the think channel where the prompt ends in it)
        let reader = self.chat.and_then(|c| crate::reader::ReaderKind::of(c.row(), &tok.decode(&prompt[prompt.len().saturating_sub(6)..]).unwrap_or_default()));
        let (mut stream, mut stops) =
            (Stream::new().with_reader(reader), Stops::new(&if reader.is_some() { crate::reader::stops(&r.stop) } else { r.stop.clone() }));
        let mut text = String::new();
        let mut failure: Option<crate::ffi::Error> = None;
        let mut each = |t: u32| -> bool {
            let piece = match stream.push(tok, t) {
                Ok(p) => p,
                Err(e) => {
                    failure = Some(e);
                    return false;
                }
            };
            let shown = stops.feed(&piece);
            if !shown.is_empty() {
                text.push_str(&shown);
                if !on_text(&shown) {
                    return false;
                }
            }
            if stops.hit {
                return false;
            }
            if let Some(th) = think.borrow_mut().as_mut() {
                th.saw(t);
                if th.spent() {
                    cut.set(true);
                    return false;
                }
            }
            true
        };
        // (the prompt of the part of the reply being made: the caller's, then with the thinking and its closing mark after it)
        let (mut read, mut made) = (prompt.to_vec(), 0usize);
        let mut finish = loop {
            // (the budget spent, at once where it is none: the closing mark is the reply's next tokens, and the answer is asked for after them)
            if think.borrow().as_ref().is_some_and(|th| th.spent()) {
                let closing: Vec<u32> = std::iter::from_fn(|| think.borrow_mut().as_mut().and_then(|th| th.force())).collect();
                for &c in &closing {
                    each(c);
                }
                cut.set(false);
                read.extend(&closing);
                made += closing.len();
                if made >= opts.max_new || read.len() + 1 > self.e.capacity() {
                    break Finish::Length;
                }
            }
            let part = Reply { max_new: opts.max_new - made, ..opts.clone() };
            let (t0, first) = (std::time::Instant::now(), std::cell::Cell::new(None));
            let (out, finish) = self.e.reply(&read, &part, &mut |t| {
                if first.get().is_none() {
                    first.set(Some(std::time::Instant::now()));
                }
                each(t)
            })?;
            if let Some(f) = first.get().filter(|_| self.e.own_speed()) {
                crate::plan::observe(read.len(), (f - t0).as_secs_f64(), out.len(), f.elapsed().as_secs_f64());
            }
            made += out.len();
            if !cut.get() {
                break finish;
            }
            read.extend(&out);
        };
        if let Some(f) = failure {
            return Err(f);
        }
        if stops.hit {
            finish = Finish::Stop;
        } else {
            let tail = stream.finish(tok)?;
            let tail = stops.feed(&tail);
            let tail = tail + &stops.flush();
            if !tail.is_empty() {
                text.push_str(&tail);
                on_text(&tail);
            }
        }
        if reader.is_some() {
            text = crate::reader::named(&text);
        }
        let thinking_cut = think.borrow().as_ref().is_some_and(|th| th.cut());
        Ok(Outcome { text, finish, prompt_tokens: prompt.len(), completion_tokens: made, thinking_cut })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_is_split_from_the_answer() {
        assert_eq!(Splitter::split("<think>\nLet me see.\n</think>\n\nIt is 4.", false), ("Let me see.".to_string(), "It is 4.".to_string()));
        // no thinking (the template closed it in the prompt): all answer
        assert_eq!(Splitter::split("It is 4.", false), (String::new(), "It is 4.".to_string()));
        assert_eq!(Splitter::split("  Hello <think> not a tag here", false), (String::new(), "  Hello <think> not a tag here".to_string()));
        // a template that opened the thinking in the prompt
        assert_eq!(Splitter::split("Hmm.\n</think>\n\nYes.", true), ("Hmm.".to_string(), "Yes.".to_string()));
        // the thinking never ends: all of it is thinking
        assert_eq!(Splitter::split("<think>\nstill going", false), ("still going".to_string(), String::new()));
        // fed a few characters at a time, the same split, and no tag leaks into the text
        let text = "<think>\nA < B, so <b>.\n</think>\n\nDone <think>.";
        let mut s = Splitter::new(false);
        let (mut think, mut answer) = (String::new(), String::new());
        for c in text.chars() {
            for (p, t) in s.feed(&c.to_string()) {
                match p {
                    Part::Reasoning => think.push_str(&t),
                    Part::Content => answer.push_str(&t),
                }
            }
        }
        for (p, t) in s.finish() {
            match p {
                Part::Reasoning => think.push_str(&t),
                Part::Content => answer.push_str(&t),
            }
        }
        assert_eq!((think.as_str(), answer.as_str()), ("A < B, so <b>.", "Done <think>."));
        // a cut tag at the very end is text
        assert_eq!(Splitter::split("ab<th", false), (String::new(), "ab<th".to_string()));
        assert_eq!(Splitter::split("<th", false), (String::new(), "<th".to_string()));
    }

    #[test]
    fn stop_strings_cut_and_hold_back() {
        let mut s = Stops::new(&["END".to_string(), "\n\nUser:".to_string()]);
        assert_eq!(s.feed("The answer is 4. E"), "The answer is 4. ");
        assert_eq!(s.feed("N"), "");
        assert_eq!(s.feed("X"), "ENX");
        assert!(!s.hit);
        assert_eq!(s.feed(" fine\n\nUs"), " fine");
        assert_eq!(s.feed("er: hi"), "");
        assert!(s.hit);
        assert_eq!(s.flush(), "");
        let mut t = Stops::new(&["</s>".to_string()]);
        assert_eq!(t.feed("a</"), "a");
        assert_eq!(t.flush(), "</");
        // a multi-byte character is never split
        let mut u = Stops::new(&["xyz".to_string()]);
        assert_eq!(u.feed("é\u{4f60}x"), "é\u{4f60}");
        assert_eq!(u.feed("yz!"), "");
        assert!(u.hit);
        // the stop string kept in the text (vLLM's include_stop_str_in_output): the text up to the end of the string, the rest cut
        let mut k = Stops::new(&["END".to_string()]).including(true);
        assert_eq!(k.feed("a EN"), "a ");
        assert_eq!(k.feed("D and more"), "END");
        assert!(k.hit);
    }
}
