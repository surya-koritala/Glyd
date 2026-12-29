//! The tokenizer of the model's directory (tokenizer.json) through the `tokenizers` crate; a tiktoken model's (tiktoken.model: Kimi-K3's) made into one.

use crate::ffi::{Error, Result};
use crate::runtime::config::ModelConfig;
use std::path::Path;
use tokenizers::Tokenizer;

pub mod turns;

/// The bytes of a piece a long text's tokens are counted in (`Tok::within_most`).
const PIECE: usize = 64 << 10;

/// The tokens beyond those kept that a slice of a long text is tokenized with and left out (`Tok::encode_kept`): what a slice's cut changes is within it.
const MARGIN: usize = 256;

/// The most bytes of a text past the bound `most` that are tokenized when it is truncated (`Tok::encode_kept`): four a token of the bound, so that an
/// ordinary text keeps the tokens a context holds, and what is tokenized stays within the bound's worth whatever the text.
pub fn slice_cap(most: usize) -> usize {
    most.saturating_mul(4)
}

/// The longest slice `Tok::encode_kept` has tokenized (the tests read it).
#[cfg(test)]
pub(crate) static LONGEST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// One text of a pair, tokenized (`Tok::pair_side`).
pub struct Side(tokenizers::Encoding);

pub struct Tok {
    t: Tokenizer,
    /// The most tokens one text is tokenized to whole (`set_most`; 0: no bound): a longer text is refused after a count in pieces (`within_most`), so that
    /// what tokenizing it holds (some hundreds of bytes a token) is bounded by this, not by the text (#1156).
    most: std::sync::atomic::AtomicUsize,
    /// The end-of-sequence ids of the model's generation_config.json and config.json, and the tokenizer's own end token (`own_end`).
    ends: Vec<u32>,
    /// The tokenizer's own end token, as tokenizer_config.json names it (`eos_token`), where it has one in the vocabulary: a reply ends at it whatever
    /// the config's end tokens are, as vLLM ends one (a release whose config names `<|endoftext|>` alone and whose tokenizer's end is the chat
    /// template's turn end, `<|im_end|>`: Qwen3.5-0.8B's, with no generation_config.json).
    own_end: Option<u32>,
    /// What constrained decoding needs of the tokenizer, made at the first request that asks (see `grammars`).
    grammars: std::sync::OnceLock<std::result::Result<std::sync::Arc<crate::constrain::Grammars>, String>>,
    /// DRY's breakers as tokens, by the list of breakers they were found for (`breakers`): the last few lists.
    breakers: std::sync::Mutex<Vec<(Vec<String>, std::sync::Arc<Vec<u32>>)>>,
    /// The special tokens (`special_tokens`), made at the first ask.
    specials: std::sync::OnceLock<Vec<(String, u32)>>,
    /// Whether a chat prompt's segments are tokenized each on its own, its data with no special token read in it (`segmented`): Qwen4's tokenizer's.
    segmented: bool,
    /// The tokenizer with no added tokens (`encode_text`), made at the first ask.
    plain: std::sync::OnceLock<Option<Tokenizer>>,
    /// The pieces of the chats' prompts read before (`encode_turns`).
    turns: turns::Turns,
    /// The digest of the tokens' bytes (`digest`), made at the first ask, with the width it was made for.
    digest: std::sync::OnceLock<(usize, std::result::Result<String, String>)>,
}

impl Tok {
    pub fn load(dir: &Path) -> Result<Tok> {
        Tok::of(Tok::read(dir)?, dir)
    }

    /// `load` of a config.json parsed once (`m`: `dir`'s): its end tokens are read from it.
    pub fn load_with(dir: &Path, m: &ModelConfig) -> Result<Tok> {
        Tok::with_config(Tok::read(dir)?, dir, Some(m))
    }

    /// The directory's tokenizer.
    fn read(dir: &Path) -> Result<Tokenizer> {
        let p = dir.join("tokenizer.json");
        if !p.exists() && dir.join("tiktoken.model").exists() {
            let json = tiktoken_json(dir)?;
            return parse(json.as_bytes()).map_err(|e| Error(format!("{}: {e}", dir.join("tiktoken.model").display())));
        }
        let bytes = std::fs::read(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        parse(&bytes).map_err(|e| Error(format!("{}: {e}", p.display())))
    }

    fn of(t: Tokenizer, dir: &Path) -> Result<Tok> {
        Tok::with_config(t, dir, ModelConfig::load(dir).ok().as_ref())
    }

    /// The tokenizer `t` of `dir`, its end tokens read from the directory's config.json `config` (None where it has none that reads), with the tokens a
    /// family's readers add to the repository's tokenizer in code (`alpamayo2_super_tokens`).
    fn with_config(mut t: Tokenizer, dir: &Path, config: Option<&ModelConfig>) -> Result<Tok> {
        if let Some(c) = config.filter(|c| c.model_type == "alpamayo2_super") {
            alpamayo2_super_tokens(&mut t, c)?;
        }
        let mut ends = ends_of(dir, config);
        // (the tokenizer's own end token, as tokenizer_config.json names it: an end beside the config's, and the one end where the config has none;
        // looked up after a family's tokens are added, so one of those is found by its id where the config names it)
        let name = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok().and_then(|t| glyd_gpu::json::parse(&t).ok()).and_then(|c| {
            match c.get("eos_token") {
                Some(glyd_gpu::json::Value::String(s)) => Some(s.clone()),
                Some(o) => o.get("content").and_then(glyd_gpu::json::Value::as_str).map(str::to_string),
                None => None,
            }
        });
        let own_end = name.and_then(|n| t.token_to_id(&n));
        ends.extend(own_end.filter(|e| !ends.contains(e)));
        // (a tokenizer whose release tokenizes a chat by its segments: Qwen4's, by its class's name, `qwen4_chat`)
        let class = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|t| glyd_gpu::json::parse(&t).ok())
            .and_then(|c| c.get("tokenizer_class").and_then(glyd_gpu::json::Value::as_str).map(str::to_string));
        let segmented = class.as_deref() == Some(SEGMENTED_CLASS);
        Ok(Tok {
            t,
            most: std::sync::atomic::AtomicUsize::new(0),
            ends,
            own_end,
            grammars: std::sync::OnceLock::new(),
            breakers: Default::default(),
            specials: std::sync::OnceLock::new(),
            segmented,
            plain: std::sync::OnceLock::new(),
            turns: Default::default(),
            digest: std::sync::OnceLock::new(),
        })
    }

    /// Whether this tokenizer's release tokenizes a chat prompt by its segments, each on its own, the protocol's with their special tokens and the data
    /// with none (Qwen4's: src/qwen4_chat.rs).
    pub fn segmented(&self) -> bool {
        self.segmented
    }

    /// `text`'s ids as text alone: a special token's name in it is its characters, not the token (Qwen4's data segments: tiktoken's encoding of a text
    /// that allows no special token).
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        self.within_most(text)?;
        let plain = self.plain.get_or_init(|| {
            let mut v: serde_json::Value = serde_json::from_str(&self.t.to_string(false).ok()?).ok()?;
            v["added_tokens"] = serde_json::Value::Array(Vec::new());
            parse(v.to_string().as_bytes()).ok()
        });
        let t = plain.as_ref().ok_or_else(|| Error("the tokenizer with no added tokens could not be made".into()))?;
        Ok(t.encode(text, false).map_err(|e| Error(e.to_string()))?.get_ids().to_vec())
    }

    /// The tokens a reply ends at besides the engine's own end tokens (its config's): the tokenizer's own end token (`own_end`), and the token the
    /// chat template ends an assistant's turn with (`Chat::turn_end`'s first token, where it is a special token the template writes nowhere inside a
    /// turn: `<|im_end|>`, `<turn|>`; not Kimi-K3's `<|close|>`, `Chat::writes_within_turn`). The
    /// reference engines end a reply at these: vLLM at the tokenizer's end token as well as generation_config.json's, llama.cpp at every
    /// end-of-turn token of the vocabulary. Without them a chat of a release whose config names another end ran past its turn's end.
    pub fn turn_ends(&self, chat: Option<&crate::chat::Chat>) -> Vec<u32> {
        let mut out: Vec<u32> = self.own_end.into_iter().collect();
        let turn = chat.and_then(|c| {
            let end = c.turn_end()?;
            let first = *self.encode_with(&end, false).ok()?.first()?;
            // (a special token the turn's end begins with, and one the template writes nowhere inside a turn: a mark that closes a part of one is not it)
            let (name, _) = self.special_tokens().iter().find(|(_, id)| *id == first)?;
            (end.starts_with(name.as_str()) && !c.writes_within_turn(name)).then_some(first)
        });
        out.extend(turn.filter(|t| !out.contains(t)));
        out
    }

    /// Every token a reply ends at: the model's own (its config's and its tokenizer's) and the chat template's end of a turn (`turn_ends`), each once.
    pub fn ends(&self, chat: Option<&crate::chat::Chat>) -> Vec<u32> {
        let mut out = self.ends.clone();
        out.extend(self.turn_ends(chat));
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The token grammars are compiled against: the byte strings of the tokenizer's tokens, as wide as the model's rows of logits (`vocab`: the padding after the tokenizer's tokens is never chosen), and the end
    /// tokens. Made once.
    pub fn grammars(&self, vocab: usize) -> std::result::Result<std::sync::Arc<crate::constrain::Grammars>, String> {
        self.grammars
            .get_or_init(|| {
                let bytes = self.token_bytes(vocab)?;
                let t = plain(&self.t);
                let tokenize: crate::constrain::Tokenize = Box::new(move |text| t.encode(text, false).ok().map(|e| e.get_ids().to_vec()));
                crate::constrain::Grammars::with_tokenizer(bytes, &self.ends, vocab, tokenize).map(std::sync::Arc::new)
            })
            .clone()
    }

    /// What tells whether two processes mean the same tokens by the same ids: the SHA-256 of every token's bytes (`token_bytes`) in the order of the ids, as
    /// wide as the model's rows (`vocab`), each with its length before it. Of the tokenizer as it was read, so that two copies of a model's files give one.
    pub fn digest(&self, vocab: usize) -> std::result::Result<String, String> {
        use sha2::{Digest, Sha256};
        let make = || {
            let mut h = Sha256::new();
            for b in self.token_bytes(vocab)? {
                h.update((b.len() as u64).to_le_bytes());
                h.update(&b);
            }
            Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
        };
        let (width, kept) = self.digest.get_or_init(|| (vocab, make()));
        if *width == vocab {
            kept.clone()
        } else {
            make()
        }
    }

    /// Each token's bytes (as the text a model that chose it writes has them), the special tokens (the ones marked so, `<|im_end|>`) with the marker toktrie puts before their names: they are not text, and no grammar
    /// but one that names them allows them. Tokens the tokenizer has no name for (the rows are wider than its vocabulary) have the marker and a name of their own.
    fn token_bytes(&self, vocab: usize) -> std::result::Result<Vec<Vec<u8>>, String> {
        use tokenizers::DecoderWrapper;
        fn kinds(d: &DecoderWrapper, byte_level: &mut bool, space: &mut char) {
            match d {
                DecoderWrapper::ByteLevel(_) => *byte_level = true,
                DecoderWrapper::Metaspace(m) => {
                    *space = m.get_replacement();
                }
                DecoderWrapper::Replace(r) if r.content == " " => {
                    if let Some(c) = serde_json::to_value(r).ok().and_then(|v| v["pattern"]["String"].as_str().and_then(|p| p.chars().next())) {
                        *space = c;
                    }
                }
                DecoderWrapper::Sequence(l) => l.get_decoders().iter().for_each(|d| kinds(d, byte_level, space)),
                _ => {}
            }
        }
        let (mut byte_level, mut space) = (false, '\u{2581}');
        if let Some(d) = self.t.get_decoder() {
            kinds(d, &mut byte_level, &mut space);
        }
        let added = self.t.get_added_tokens_decoder();
        // (a tokenizer whose decoder says nothing of bytes: by the letters its tokens are written in, GPT-2's `\u{0120}` for a space or SentencePiece's `\u{2581}`)
        if !byte_level && !matches!(self.t.get_decoder(), Some(DecoderWrapper::Sequence(_) | DecoderWrapper::Metaspace(_) | DecoderWrapper::ByteFallback(_))) {
            byte_level = ["\u{0120}", "\u{010a}"].iter().any(|c| self.t.token_to_id(c).is_some());
        }
        let mut map = std::collections::HashMap::new();
        let mut k = 0x100u32;
        for b in 0..=255u8 {
            let c = b as char;
            if matches!(c, '!'..='~' | '\u{A1}'..='\u{AC}' | '\u{AE}'..='\u{FF}') {
                map.insert(c, b);
            } else {
                map.insert(char::from_u32(k).unwrap_or('\u{FFFD}'), b);
                k += 1;
            }
        }
        let n = self.t.get_vocab_size(true).max(added.keys().map(|&i| i as usize + 1).max().unwrap_or(0));
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(vocab.max(n));
        for id in 0..vocab.max(n) as u32 {
            let special = |name: &str| {
                let mut b = name.as_bytes().to_vec();
                b.insert(0, toktrie::TokTrie::SPECIAL_TOKEN_MARKER);
                b
            };
            let a = added.get(&id);
            let name = self.t.id_to_token(id);
            let bytes = match (a, name) {
                (Some(a), _) if a.special => special(&a.content),
                (Some(a), _) => a.content.as_bytes().to_vec(),
                (None, None) => special(&format!(".<[{id}]>")),
                (None, Some(name)) if byte_level => {
                    let b: Option<Vec<u8>> = name.chars().map(|c| map.get(&c).copied()).collect();
                    match b {
                        Some(b) => b,
                        None => special(&name),
                    }
                }
                (None, Some(name)) => {
                    let hex = name.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).filter(|h| h.len() == 2).and_then(|h| u8::from_str_radix(h, 16).ok());
                    match hex {
                        Some(b) => vec![b],
                        None => name.replace(space, " ").into_bytes(),
                    }
                }
            };
            out.push(bytes);
        }
        out.truncate(vocab.max(n));
        Ok(out)
    }

    /// The tokens the tokenizer names, the added ones with them.
    pub fn vocab_size(&self) -> usize {
        self.t.get_vocab_size(true)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with(text, true)
    }

    /// The most tokens one text is tokenized to whole from now on (the server's: twice its context, at least 131,072; 0: no bound).
    pub fn set_most(&self, tokens: usize) {
        self.most.store(tokens, std::sync::atomic::Ordering::Relaxed);
    }

    /// Ok where `text` may be tokenized whole: it is no longer in bytes than the bound in tokens (a token is a byte of the text at least), or a count of
    /// its tokens in pieces of `PIECE` bytes (each cut before a space where there is one near, so that a piece ends where a word does) stays within the bound
    /// and an eighth. Else the refusal, in words, once the count has passed it: what the count holds at once is a piece's, not the text's.
    fn within_most(&self, text: &str) -> Result<()> {
        let most = self.most.load(std::sync::atomic::Ordering::Relaxed);
        if most == 0 || text.len() <= most.saturating_sub(8) {
            return Ok(());
        }
        // (past the bytes a truncation tokenizes at most: refused before anything is counted, so that a text of few tokens a byte is never tokenized whole)
        if text.len() > slice_cap(most) {
            return Err(Error(format!(
                "the text is {} bytes, more than the {} this server tokenizes of one text (four a token of twice its context, at least 131072 tokens): send a \
                 shorter one, or ask for it to be truncated: maximum context length",
                text.len(),
                slice_cap(most)
            )));
        }
        match self.count_in_pieces(text, Some(most + most / 8 + 64))? {
            Some(_) => Ok(()),
            None => Err(Error(format!(
                "the text has more than {most} tokens, the most this server tokenizes of one text (twice its context, at least 131072): send a shorter one, \
                 or ask for it to be truncated: maximum context length"
            ))),
        }
    }

    /// Where `text` is cut into pieces of about `PIECE` bytes, each ending before a space within its last 256 bytes where there is one (so that a piece
    /// ends where a word does), else at a character's boundary: each piece's (start, end).
    fn pieces(text: &str) -> Vec<(usize, usize)> {
        let (mut at, mut out) = (0, Vec::new());
        while at < text.len() {
            let mut end = (at + PIECE).min(text.len());
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            if end < text.len() {
                if let Some(sp) = text.as_bytes()[at..end].iter().rev().take(256).position(|b| b.is_ascii_whitespace()) {
                    end -= sp + 1;
                }
                if end <= at {
                    end = (at + PIECE).min(text.len());
                    while !text.is_char_boundary(end) {
                        end -= 1;
                    }
                }
            }
            out.push((at, end));
            at = end;
        }
        out
    }

    /// `text`'s tokens counted a piece at a time (`pieces`; the tokenizer's special tokens not added), what the count holds at once a piece's. None where
    /// it passes `stop` (the count ends there).
    fn count_in_pieces(&self, text: &str, stop: Option<usize>) -> Result<Option<usize>> {
        let mut counted = 0;
        for (a, b) in Self::pieces(text) {
            counted += self.t.encode(&text[a..b], false).map_err(|e| Error(e.to_string()))?.len();
            if stop.is_some_and(|s| counted > s) {
                return Ok(None);
            }
        }
        Ok(Some(counted))
    }

    /// Whether `text` is past the bound (`set_most`) in bytes: it is then counted before it is tokenized whole, or tokenized only as far as it is kept.
    pub fn over_most(&self, text: &str) -> bool {
        let most = self.most.load(std::sync::atomic::Ordering::Relaxed);
        most > 0 && text.len() > most.saturating_sub(8)
    }

    /// `text`'s ids as `encode_with(text, special)` makes them, cut to the first `keep` (or the last, `from_end`), and how many it has in all: what a
    /// request that asks for its text to be truncated is given (#1156). A text past the bound (`set_most`) is never tokenized whole, and nothing of it past
    /// `slice_cap` bytes is: the side kept is tokenized from a slice that holds the kept tokens and `MARGIN` more (cut before a space, so that a word is
    /// whole; grown by halves up to the cap), and the kept ids are the whole's, what a slice's cut changes (a word cut, a prefix space added) being within
    /// the margin left out. A text whose slice of `slice_cap` bytes holds fewer tokens than that (long runs a token covers) is cut by bytes first: its
    /// slice's tokens are what is kept. For a text past the bound the count in all is estimated from the slice (its tokens a byte, over the whole text).
    pub fn encode_kept(&self, text: &str, special: bool, keep: usize, from_end: bool) -> Result<(Vec<u32>, usize)> {
        let most = self.most.load(std::sync::atomic::Ordering::Relaxed);
        let cut = |mut ids: Vec<u32>| {
            let total = ids.len();
            if total > keep {
                if from_end {
                    ids.drain(..total - keep);
                } else {
                    ids.truncate(keep);
                }
            }
            (ids, total)
        };
        if most == 0 || text.len() <= most.saturating_sub(8) {
            return Ok(cut(self.encode_raw(text, special)?));
        }
        let cap = slice_cap(most);
        let mut bytes = (keep + MARGIN).saturating_mul(8).max(PIECE).min(cap);
        loop {
            let slice = if from_end {
                // (from a space at or after the cut, so that the slice begins with a word whole, else from a character's boundary)
                let mut at = text.len() - bytes.min(text.len());
                while !text.is_char_boundary(at) {
                    at += 1;
                }
                let space = text.as_bytes()[at..].iter().take(256).position(|b| b.is_ascii_whitespace());
                &text[at + space.unwrap_or(0)..]
            } else {
                let mut end = bytes.min(text.len());
                while !text.is_char_boundary(end) {
                    end -= 1;
                }
                let space = text.as_bytes()[..end].iter().rev().take(256).position(|b| b.is_ascii_whitespace());
                &text[..end - space.map_or(0, |s| s + 1)]
            };
            #[cfg(test)]
            LONGEST.fetch_max(slice.len(), std::sync::atomic::Ordering::Relaxed);
            let ids = self.encode_raw(slice, special)?;
            if ids.len() >= keep + MARGIN || bytes >= cap {
                // (the count in all: the slice's tokens a byte, over the whole text)
                let total = ((ids.len() as f64) * text.len() as f64 / slice.len().max(1) as f64).ceil() as usize;
                let least = keep.min(ids.len());
                return Ok((cut(ids).0, total.max(least)));
            }
            bytes = bytes.saturating_mul(2).min(cap);
        }
    }

    /// `text`'s ids as the tokenizer makes them, with no bound.
    fn encode_raw(&self, text: &str, special: bool) -> Result<Vec<u32>> {
        Ok(self.t.encode(text, special).map_err(|e| Error(e.to_string()))?.get_ids().to_vec())
    }

    /// The ids of the pair `a`, `b` as the tokenizer's own template puts two texts together (its special tokens added; two texts with nothing between them
    /// where it has no template). `keep`: cut to that many, the longer of the two losing its last tokens first, as transformers' `longest_first`
    /// truncation cuts a pair (a text past the bound is first cut to the bytes tokenized at most, `slice_cap`); None: a text past the bound is refused.
    pub fn encode_pair(&self, a: &str, b: &str, keep: Option<usize>) -> Result<Vec<u32>> {
        self.join_pair(&self.pair_side(a, keep)?, b, keep)
    }

    /// One text of a pair, tokenized alone with no special token: a query's, which `join_pair` puts before each of its documents without reading it again.
    pub fn pair_side(&self, text: &str, keep: Option<usize>) -> Result<Side> {
        let said = |e: tokenizers::Error| Error(e.to_string());
        let Some(keep) = keep else {
            self.within_most(text)?;
            return Ok(Side(self.t.encode(text, false).map_err(said)?));
        };
        // (no more of a text tokenized than holds the kept tokens and a margin, as `encode_kept` slices one)
        let most = self.most.load(std::sync::atomic::Ordering::Relaxed);
        let cap = if most == 0 { usize::MAX } else { slice_cap(most) };
        let mut bytes = keep.saturating_add(MARGIN).saturating_mul(8).max(PIECE).min(cap);
        loop {
            let mut end = bytes.min(text.len());
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            let e = self.t.encode(&text[..end], false).map_err(said)?;
            if end == text.len() || e.len() >= keep + MARGIN || bytes >= cap {
                return Ok(Side(e));
            }
            bytes = bytes.saturating_mul(2).min(cap);
        }
    }

    /// `encode_pair` with its first text tokenized before (`pair_side`, of the same `keep`).
    pub fn join_pair(&self, a: &Side, b: &str, keep: Option<usize>) -> Result<Vec<u32>> {
        use tokenizers::utils::truncation::{truncate_encodings, TruncationDirection, TruncationParams, TruncationStrategy};
        let said = |e: tokenizers::Error| Error(e.to_string());
        let (mut a, mut b) = (a.0.clone(), Some(self.pair_side(b, keep)?.0));
        if let Some(keep) = keep {
            let room = keep.saturating_sub(self.t.get_post_processor().map_or(0, |p| tokenizers::PostProcessor::added_tokens(p, true)));
            let cut = TruncationParams { max_length: room, strategy: TruncationStrategy::LongestFirst, stride: 0, direction: TruncationDirection::Right };
            (a, b) = truncate_encodings(a, b, &cut).map_err(said)?;
            // (what was cut off, which the crate keeps in pieces and the template would pair, each of one text's with each of the other's)
            a.take_overflowing();
            if let Some(b) = b.as_mut() {
                b.take_overflowing();
            }
        }
        Ok(self.t.post_process(a, b, true).map_err(said)?.get_ids().to_vec())
    }

    /// `text`'s ids, with the tokenizer's special tokens added (a chat template's text takes none: its own are in it). A text past the bound is refused
    /// (`within_most`).
    pub fn encode_with(&self, text: &str, special: bool) -> Result<Vec<u32>> {
        self.within_most(text)?;
        let e = self.t.encode(text, special).map_err(|e| Error(e.to_string()))?;
        Ok(e.get_ids().to_vec())
    }

    /// `text`'s ids as `encode_with(text, false)` has them, each with the bytes of `text` it stands for (start, end): None where the tokenizer gives no range for
    /// every id.
    pub fn encode_offsets(&self, text: &str) -> Option<Vec<(u32, usize, usize)>> {
        self.within_most(text).ok()?;
        let e = self.t.encode(text, false).ok()?;
        let (ids, offsets) = (e.get_ids(), e.get_offsets());
        (ids.len() == offsets.len()).then(|| ids.iter().zip(offsets).map(|(&id, &(a, b))| (id, a, b)).collect())
    }

    /// The tokens added to the vocabulary: each one's id, its text and whether it is special, in the order of the ids.
    pub fn added_tokens(&self) -> Vec<(u32, String, bool)> {
        let mut out: Vec<(u32, String, bool)> = self.t.get_added_tokens_decoder().into_iter().map(|(i, a)| (i, a.content, a.special)).collect();
        out.sort_by_key(|x| x.0);
        out
    }

    /// The ids of the tokens added to the vocabulary (the special ones among them).
    pub fn added_ids(&self) -> std::collections::HashSet<u32> {
        self.t.get_added_tokens_decoder().keys().copied().collect()
    }

    /// The special tokens (the added tokens marked special: `<|im_end|>`, and the marks of a family whose tokenizer has them so), each with its id, in the order of the
    /// ids: what a reply's text leaves out where it skips the special tokens, and what a mark of a call or a thinking is matched by its id for (`tools::Marks`).
    pub fn special_tokens(&self) -> &[(String, u32)] {
        self.specials.get_or_init(|| {
            let mut out: Vec<(String, u32)> = self.t.get_added_tokens_decoder().into_iter().filter(|(_, a)| a.special).map(|(i, a)| (a.content, i)).collect();
            out.sort_by_key(|x| x.1);
            out
        })
    }

    /// The token `id` as the vocabulary names it (`Ġthe`, `<|im_end|>`): its own string, not its text in a reply. None where the vocabulary has no such id.
    pub fn piece(&self, id: u32) -> Option<String> {
        self.t.id_to_token(id)
    }

    /// The tokens DRY's run does not go across for the breakers `words` (llama.cpp's `dry_sequence_breakers`): those whose text holds one of them (a special token
    /// holds none), ascending. Kept for the last few lists asked for.
    pub fn breakers(&self, words: &[String]) -> std::sync::Arc<Vec<u32>> {
        let mut kept = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, b)) = kept.iter().find(|(w, _)| w == words) {
            return b.clone();
        }
        let key = words.to_vec();
        let words: Vec<&[u8]> = words.iter().map(|w| w.as_bytes()).filter(|w| !w.is_empty()).collect();
        let bytes = self.token_bytes(self.vocab_size()).unwrap_or_default();
        let found: Vec<u32> = bytes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.first() != Some(&toktrie::TokTrie::SPECIAL_TOKEN_MARKER) && words.iter().any(|w| b.windows(w.len()).any(|x| x == *w)))
            .map(|(i, _)| i as u32)
            .collect();
        let found = std::sync::Arc::new(found);
        if kept.len() >= 8 {
            kept.remove(0);
        }
        kept.push((key, found.clone()));
        found
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.decode_with(ids, false)
    }

    /// `ids` as text, with or without the special tokens (`<|im_end|>` ...) in it.
    pub fn decode_with(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.t.decode(ids, skip_special).map_err(|e| Error(e.to_string()))
    }
}

/// Alpamayo 2 Super's special tokens after its trajectory tokens, in the order of their ids (`alpamayo2_super_tokens`).
pub const ALPAMAYO2_SUPER_SPECIALS: [&str; 29] = [
    "prompt_start",
    "prompt_end",
    "image_start",
    "image_pre_tkn",
    "image_end",
    "traj_history_start",
    "traj_history_pre_tkn",
    "traj_history_end",
    "cot_start",
    "cot_end",
    "meta_action_start",
    "meta_action_end",
    "traj_future_start",
    "traj_future_pre_tkn",
    "traj_future_end",
    "traj_history",
    "traj_future",
    // (Qwen3-VL's own: it keeps its id)
    "image_pad",
    "vectorized_wm",
    "vectorized_wm_start",
    "vectorized_wm_end",
    "vectorized_wm_pre_tkn",
    "route_start",
    "route_pad",
    "route_end",
    "question_start",
    "question_end",
    "answer_start",
    "answer_end",
];

/// Alpamayo 2 Super's tokens (`alpamayo2_super`): its repository holds Qwen3-VL's tokenizer, and the model's readers (vLLM's
/// `tokenizers/alpamayo2_super.py`, after the model's own code) add the rest in code, which the embedding's rows and the config's `traj_ids` assume:
/// the trajectory tokens `<i0>` ... `<i{traj_vocab_size - 1}>` as plain added tokens, then `ALPAMAYO2_SUPER_SPECIALS` as `<|name|>` special tokens, each
/// the next id after the tokenizer's last (a token the tokenizer already has keeps its id and takes none). So a prompt that writes one is read as the
/// model was trained on it, and a reply's `<|traj_future_start|>` is a token with a name. The ids are then held to the config's: `traj_ids`'s
/// `history_id0` is `<i0>`'s, `future_id0` `<i{history_vocab_size}>`'s, and its starts, ends and pads the special tokens of those names; a tokenizer
/// on which they come out otherwise is refused. Alpamayo 2 Edge's are not added: no reader of it says their names.
fn alpamayo2_super_tokens(t: &mut Tokenizer, c: &ModelConfig) -> Result<()> {
    use tokenizers::AddedToken;
    let count = |key: &str| c.top.get(key).and_then(serde_json::Value::as_u64).ok_or_else(|| Error(format!("{}: no {key}", c.model_type)));
    let (traj, history) = (count("traj_vocab_size")?, count("history_vocab_size")?);
    if traj > 1 << 20 {
        return Err(Error(format!("{}: traj_vocab_size = {traj}", c.model_type)));
    }
    let words: Vec<AddedToken> = (0..traj).map(|i| AddedToken::from(format!("<i{i}>"), false)).collect();
    t.add_tokens(&words);
    let specials: Vec<AddedToken> = ALPAMAYO2_SUPER_SPECIALS.iter().map(|n| AddedToken::from(format!("<|{n}|>"), true)).collect();
    t.add_special_tokens(&specials);
    let expected = [
        ("history_id0", "<i0>".to_string()),
        ("future_id0", format!("<i{history}>")),
        ("history_start", "<|traj_history_start|>".into()),
        ("history_end", "<|traj_history_end|>".into()),
        ("history_pad", "<|traj_history|>".into()),
        ("future_start", "<|traj_future_start|>".into()),
        ("future_end", "<|traj_future_end|>".into()),
        ("future_pad", "<|traj_future|>".into()),
    ];
    let ids = c.top.get("traj_ids").and_then(serde_json::Value::as_object);
    for (key, token) in expected {
        let Some(want) = ids.and_then(|m| m.get(key)).and_then(serde_json::Value::as_u64) else { continue };
        let got = t.token_to_id(&token).map(u64::from);
        if got != Some(want) {
            return Err(Error(format!(
                "{}: its tokenizer with the model's tokens added has {token} at {}, where the config's traj_ids has {key} = {want}",
                c.model_type,
                got.map_or("no id".to_string(), |g| g.to_string())
            )));
        }
    }
    Ok(())
}

/// A tokenizer.json read: its error in words, where the `tokenizers` crate gives one, and where it panics instead (its decoders' deserializer `expect`s the JSON to be well formed, so a syntax error inside a
/// `decoder` is a panic) the same: a repository's file must not stop the process that loads it.
fn parse(bytes: &[u8]) -> std::result::Result<Tokenizer, String> {
    // (a panic here is an error in words, not a crash of the program: it is not written down)
    match std::panic::catch_unwind(|| crate::crash::expected(|| Tokenizer::from_bytes(bytes))) {
        // (a truncation and a padding saved in the file are left out, as transformers leaves them out unless a call asks: left in, a text past the length
        // someone once saved, 512 tokens of a model that reads 8,192, would be cut with nothing said)
        Ok(Ok(mut t)) => {
            t.with_truncation(None).map_err(|e| e.to_string())?;
            t.with_padding(None);
            digits_in_threes(&mut t).map_err(|e| e.to_string())?;
            Ok(t)
        }
        Ok(Err(e)) => Err(e.to_string()),
        Err(p) => Err(format!(
            "not a tokenizer.json ({})",
            p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied()).unwrap_or("the reader panicked")
        )),
    }
}

/// A split that cuts a run of digits into threes from its right looks, at every three, to the run's end: a text that is one long number took time that grows with
/// the square of its length. Such a split (`threes`) is put here as splits that take the same pieces in time that grows with the length.
fn digits_in_threes(t: &mut Tokenizer) -> tokenizers::Result<()> {
    use tokenizers::pre_tokenizers::{sequence::Sequence, split::Split};
    use tokenizers::{PreTokenizerWrapper, SplitDelimiterBehavior};
    let list: &[PreTokenizerWrapper] = match t.get_pre_tokenizer() {
        Some(PreTokenizerWrapper::Sequence(l)) => l.as_ref(),
        Some(one) => std::slice::from_ref(one),
        None => return Ok(()),
    };
    if !list.iter().any(|p| threes(p).is_some()) {
        return Ok(());
    }
    let mut out = Vec::new();
    for p in list {
        match threes(p) {
            Some(regexes) => {
                for r in regexes {
                    out.push(Split::new(tokenizers::pre_tokenizers::split::SplitPattern::Regex(r), SplitDelimiterBehavior::Isolated, false)?.into());
                }
            }
            None => out.push(p.clone()),
        }
    }
    t.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(out))));
    Ok(())
}

/// The splits `digits_in_threes` puts for `p`, in order; None for any other. Of a run that is a piece of its own: the one or two digits before a whole number of
/// threes, looked for once (`head`), then threes.
fn threes(p: &tokenizers::PreTokenizerWrapper) -> Option<Vec<String>> {
    use tokenizers::{pre_tokenizers::split::SplitPattern, PreTokenizerWrapper, SplitDelimiterBehavior};
    // (Mistral Large 4's, its release's and its GGUF's: the digits are one of the pattern's alternatives, and the others take none, so that the splits after
    // it find digits in the runs alone; a pattern with other words is left as it is)
    const WORDS: [&str; 2] = [
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
        r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*",
    ];
    const REST: &str = r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let PreTokenizerWrapper::Split(s) = p else { return None };
    let SplitPattern::Regex(r) = &s.pattern else { return None };
    if s.invert || s.behavior != SplitDelimiterBehavior::Isolated {
        return None;
    }
    let head = |d: &str| format!(r"\A{d}{{1,2}}(?=(?:{d}{{3}})+\z)");
    Some(match r.as_str() {
        // (ERNIE 5.5's GGUF's: every run of decimal digits)
        r"\p{Nd}{1,3}(?=(?:\p{Nd}{3})*(?!\p{Nd}))" => vec![r"\p{Nd}+".into(), head(r"\p{Nd}"), r"\p{Nd}{1,3}".into()],
        // (Cohere's: a run that ends where a word does; one a letter follows is left in its piece, and so is every piece that is not digits alone)
        r"\d{1,3}(?=(?:\d{3})*\b)" => vec![r"(?<!\d)\d+\b".into(), head(r"\d"), r"\A\d*\D[\s\S]*|\d{1,3}".into()],
        // (SuperBPE's, of no width: a cut before each three, none at a run's start or end, where another kind of number may stand. The run's threes but the
        // last are a piece, cut; what is left has runs of five digits at most, and the rule itself cuts them)
        r"(?=(\d{3})+(?!\d))" => {
            vec![r"(?<!\d)\d{0,2}\K(?:\d{3})+(?=\d{3}(?!\d))".into(), r"\A(?:\d{0,5}|\d*\D[\s\S]*)\z|\d{3}".into(), r.clone()]
        }
        r => {
            let (words, rest) = r.split_once(r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|")?;
            if !WORDS.contains(&words) || rest != REST {
                return None;
            }
            vec![format!(r"{words}|\p{{N}}+|{rest}"), head(r"\p{N}"), r"\p{N}{1,3}".into()]
        }
    })
}

/// The tokenizer as it tokenizes a piece of text that is not the start of one: no space put before it (SentencePiece's `Prepend` normalizer and `Metaspace` prefix), as toktrie_hf_tokenizers has it.
fn plain(t: &Tokenizer) -> Tokenizer {
    use tokenizers::{normalizers, pre_tokenizers, NormalizerWrapper, PreTokenizerWrapper};
    fn no_prepend(n: NormalizerWrapper) -> Option<NormalizerWrapper> {
        match n {
            NormalizerWrapper::Prepend(_) => None,
            NormalizerWrapper::Sequence(l) => {
                let kept: Vec<_> = l.as_ref().iter().filter_map(|n| no_prepend(n.clone())).collect();
                (!kept.is_empty()).then(|| NormalizerWrapper::Sequence(normalizers::Sequence::new(kept)))
            }
            n => Some(n),
        }
    }
    fn no_prefix(p: PreTokenizerWrapper) -> PreTokenizerWrapper {
        match p {
            PreTokenizerWrapper::Metaspace(mut m) => {
                m.prepend_scheme = pre_tokenizers::metaspace::PrependScheme::Never;
                PreTokenizerWrapper::Metaspace(m)
            }
            PreTokenizerWrapper::Sequence(l) => {
                PreTokenizerWrapper::Sequence(pre_tokenizers::sequence::Sequence::new(l.as_ref().iter().map(|p| no_prefix(p.clone())).collect()))
            }
            p => p,
        }
    }
    let mut t = t.clone();
    let n = t.get_normalizer().cloned();
    if let Some(n) = n {
        t.with_normalizer(no_prepend(n));
    }
    let p = t.get_pre_tokenizer().cloned();
    if let Some(p) = p {
        t.with_pre_tokenizer(Some(no_prefix(p)));
    }
    t
}

/// The compressed vocabulary of a tokenizer (Engram's, `kinds::NgramForm::Engram`: DeepSeek-V4.1 hashes its n-grams over it): each of its tokens (the added ones
/// with them, `get_vocab_size(true)`) an id there, numbered in the order of the first token of each key. A token's key is its text decoded alone (the raw
/// tokenizer's decode, special tokens kept) normalised: NFKC, NFD, accents stripped, lowercased, each run of spaces, tabs and line ends one space, then stripped
/// (a token that is one space after that kept as it), so that " The", "the" and "THE" share an id; a text that normalises to nothing is its own key, and a token
/// whose text alone is not whole UTF-8 (a byte of a character: U+FFFD in its decode) is keyed by its name. The ids and their count. The release's inference
/// code builds it so, with this library's normalizers.
pub fn compressed_vocab(t: &Tokenizer) -> Result<(Vec<u32>, usize)> {
    use tokenizers::normalizers::{replace::ReplacePattern, Lowercase, Replace, Sequence, Strip, StripAccents, NFD, NFKC};
    use tokenizers::{NormalizedString, Normalizer, NormalizerWrapper as N};
    let e = |x: tokenizers::Error| Error(format!("the compressed vocabulary's normalizer: {x}"));
    // (a private-use character keeps a token that is one space from the strip after it)
    let one = "\u{e000}";
    let norm = Sequence::new(vec![
        N::NFKC(NFKC),
        N::NFD(NFD),
        N::StripAccents(StripAccents),
        N::Lowercase(Lowercase),
        N::Replace(Replace::new(ReplacePattern::Regex("[ \t\r\n]+".into()), " ").map_err(e)?),
        N::Replace(Replace::new(ReplacePattern::Regex("^ $".into()), one).map_err(e)?),
        N::StripNormalizer(Strip::new(true, true)),
        N::Replace(Replace::new(ReplacePattern::String(one.into()), " ").map_err(e)?),
    ]);
    let (n, mut keys) = (t.get_vocab_size(true), std::collections::HashMap::<String, u32>::new());
    let mut map = Vec::with_capacity(n);
    for id in 0..n as u32 {
        let text = t.decode(&[id], false).map_err(|x| Error(format!("token {id}: {x}")))?;
        let key = if text.contains('\u{fffd}') {
            t.id_to_token(id).unwrap_or(text)
        } else {
            let mut s = NormalizedString::from(text.as_str());
            norm.normalize(&mut s).map_err(e)?;
            if s.get().is_empty() {
                text
            } else {
                s.get().to_string()
            }
        };
        let next = keys.len() as u32;
        map.push(*keys.entry(key).or_insert(next));
    }
    Ok((map, keys.len()))
}

/// The compressed vocabulary of the model in `dir` for its Engram blocks, as wide as its vocabulary (`vocab`): the directory's `engram_token_map.json` where it
/// has one (a list, each token's id: a random model's own), else its tokenizer's (`compressed_vocab` of tokenizer.json), which must number `size` ids (the
/// config's `engram_compressed_vocab_size`: the hash's multipliers are made from it, so another count would hash every n-gram elsewhere); the ids past the
/// tokenizer's tokens (rows of the model's no text holds) are the pad token's (`pad`). None where the directory has neither file.
pub fn engram_map(dir: &Path, vocab: usize, size: usize, pad: u32) -> Result<Option<Vec<u32>>> {
    let file = dir.join("engram_token_map.json");
    let map = match std::fs::read_to_string(&file) {
        Ok(text) => serde_json::from_str::<Vec<u32>>(&text).map_err(|e| Error(format!("{}: {e}", file.display())))?,
        Err(_) if dir.join("tokenizer.json").exists() => {
            let p = dir.join("tokenizer.json");
            let bytes = std::fs::read(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
            let t = parse(&bytes).map_err(|e| Error(format!("{}: {e}", p.display())))?;
            let (mut map, n) = compressed_vocab(&t)?;
            if n != size {
                return Err(Error(format!(
                    "{}: its tokens make a compressed vocabulary of {n} ids, where the config's engram_compressed_vocab_size is {size}",
                    p.display()
                )));
            }
            if map.len() > vocab {
                return Err(Error(format!("{}: {} tokens for a model of {vocab}", p.display(), map.len())));
            }
            let pad = map.get(pad as usize).copied().ok_or_else(|| Error(format!("{}: no token {pad}, Engram's pad", p.display())))?;
            map.resize(vocab, pad);
            map
        }
        Err(_) => return Ok(None),
    };
    if map.len() != vocab || map.iter().any(|&x| x as usize >= size) {
        return Err(Error(format!("{}: {} ids for a vocabulary of {vocab}, each below {size}", file.display(), map.len())));
    }
    Ok(Some(map))
}

/// The end-of-sequence ids of the model's directory: generation_config.json's where it gives any, else config.json's (or its text_config's).
fn ends_of(dir: &Path, config: Option<&ModelConfig>) -> Vec<u32> {
    let Some(config) = config else {
        return Vec::new();
    };
    let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok();
    // (the config's own end tokens, a number or a list; or its text model's)
    let mut ends = crate::weights::eos_ids(&config.top, generation.as_deref());
    if ends.is_empty() {
        ends = crate::weights::eos_ids(&config.text, None);
    }
    ends.into_iter().filter_map(|e| u32::try_from(e).ok()).collect()
}

/// The tokenizer class whose release tokenizes a chat prompt by its segments (`Tok::segmented`): Qwen4's (its tokenizer_config.json's `tokenizer_class`).
const SEGMENTED_CLASS: &str = "Qwen4Tokenizer";

/// Kimi-K3's split of a text before its byte pairs are merged (tokenization_kimi.py's `pat_str`: runs of Han; words, their case and a contraction; up to three digits;
/// punctuation with its new lines; whitespace).
const KIMI_PATTERN: &str = concat!(
    r"[\p{Han}]+|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|",
    r"\s+(?!\S)|",
    r"\s+",
);

/// The 256 bytes as the byte-level pre-tokenizer writes them (each printable byte itself, the others the code points from 256 on, in order).
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap_or('?')
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap_or('?')
        };
    }
    out
}

fn base64(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let (mut out, mut acc, mut bits) = (Vec::new(), 0u32, 0);
    for &c in s.trim_end_matches('=').as_bytes() {
        acc = (acc << 6) | val(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// A tiktoken model (tiktoken.model: each line a token's bytes in base64 and its rank) as a tokenizers definition: a byte-level BPE whose vocabulary is the ranks and
/// whose merges are, for each token, its splits into two tokens that make it, in the order of the tokens' ranks (a word that is a token taken whole, as tiktoken does);
/// the split before it the one tokenizer_config.json gives (`pretokenize_regex`: Qwen4's), else Kimi-K3's; the special tokens tokenizer_config.json's
/// `added_tokens_decoder`, the ids after the ranks up to the model's vocabulary (config.json's `vocab_size`: Qwen4's 276), at least 256 (Kimi-K3's), the rest
/// reserved.
fn tiktoken_json(dir: &Path) -> Result<String> {
    let p = dir.join("tiktoken.model");
    let text = std::fs::read_to_string(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
    let mut ranks: Vec<Vec<u8>> = Vec::new();
    for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let mut it = line.split_whitespace();
        let (Some(b), Some(r)) = (it.next().and_then(base64), it.next().and_then(|r| r.parse::<usize>().ok())) else {
            return Err(Error(format!("{} line {}: not a token and its rank", p.display(), n + 1)));
        };
        if r != ranks.len() {
            return Err(Error(format!("{} line {}: rank {r}, where {} comes next", p.display(), n + 1, ranks.len())));
        }
        ranks.push(b);
    }
    let bc = byte_chars();
    let word = |b: &[u8]| -> String { b.iter().map(|&x| bc[x as usize]).collect() };
    let rank: std::collections::HashMap<&[u8], usize> = ranks.iter().enumerate().map(|(i, b)| (b.as_slice(), i)).collect();
    let mut merges: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (r, b) in ranks.iter().enumerate().filter(|(_, b)| b.len() > 1) {
        for i in 1..b.len() {
            if let (Some(&a), Some(&c)) = (rank.get(&b[..i]), rank.get(&b[i..])) {
                merges.push((r, a, c, i));
            }
        }
    }
    merges.sort_unstable();
    let vocab: Vec<String> = ranks.iter().enumerate().map(|(i, b)| format!("{}:{i}", crate::server::jstr(&word(b)))).collect();
    let merges: Vec<String> = merges.iter().map(|&(r, _, _, i)| crate::server::jstr(&format!("{} {}", word(&ranks[r][..i]), word(&ranks[r][i..])))).collect();
    let cfg = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok().and_then(|t| glyd_gpu::json::parse(&t).ok());
    // (the split its tokenizer's config gives, where it gives one: Qwen4's; else Kimi-K3's, whose config gives none)
    let pattern = cfg.as_ref().and_then(|v| v.get("pretokenize_regex")).and_then(glyd_gpu::json::Value::as_str).unwrap_or(KIMI_PATTERN).to_string();
    // (the ids after the ranks: to the model's vocabulary where its config says it, at least 256)
    let rows = ModelConfig::load(dir).ok().and_then(|c| c.num("vocab_size"));
    let after = rows.map_or(256, |v| v.saturating_sub(ranks.len())).max(256);
    // (each one's name and whether it is special as the config has them: Kimi-K3's <|open|>, <|close|> and <|sep|> are not, so they stay in a reply's text)
    let named: std::collections::HashMap<usize, (String, bool)> = cfg
        .as_ref()
        .and_then(|v| {
            v.get("added_tokens_decoder").and_then(|d| {
                d.as_object().map(|o| {
                    o.iter()
                        .filter_map(|(k, x)| {
                            Some((k.parse().ok()?, (x.get("content")?.as_str()?.to_string(), x.get("special").and_then(|s| s.as_bool()).unwrap_or(true))))
                        })
                        .collect()
                })
            })
        })
        .unwrap_or_default();
    let added: Vec<String> = (ranks.len()..ranks.len() + after)
        .map(|i| {
            let (name, special) = named.get(&i).cloned().unwrap_or_else(|| (format!("<|reserved_token_{i}|>"), true));
            format!(
                r#"{{"id":{i},"content":{},"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":{special}}}"#,
                crate::server::jstr(&name)
            )
        })
        .collect();
    Ok(format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":{{"type":"Sequence","pretokenizers":[{{"type":"Split","pattern":{{"Regex":{}}},"behavior":"Isolated","invert":false}},{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}}]}},"post_processor":null,"decoder":{{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{{{}}},"merges":[{}]}}}}"#,
        added.join(","),
        crate::server::jstr(&pattern),
        vocab.join(","),
        merges.join(",")
    ))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A tokenizer of a few words with Llama 3's way of making a BOS: `<begin>` an added special token that the post-processor puts first.
    const BOS_TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,
        "added_tokens":[{"id":0,"content":"<begin>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":3,"content":"<unk>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
        "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
        "post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<begin>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}}],"special_tokens":{"<begin>":{"id":"<begin>","ids":[0],"tokens":["<begin>"]}}},
        "decoder":null,"model":{"type":"WordLevel","vocab":{"<begin>":0,"hello":1,"world":2,"<unk>":3},"unk_token":"<unk>"}}"#;

    /// A truncation and a padding saved in tokenizer.json are left out (hs-embed-1's file cuts at 512 tokens a model that reads 8,192), and a pair of texts is
    /// the tokenizer's own template's; cut, the longer text loses its last tokens first and the template's own stay (transformers' `longest_first`).
    #[test]
    fn a_pair_is_the_tokenizers_and_no_saved_truncation_cuts_a_text() {
        let json = r#"{"version":"1.0","truncation":{"direction":"Right","max_length":3,"strategy":"LongestFirst","stride":0},
            "padding":{"strategy":{"Fixed":9},"direction":"Right","pad_to_multiple_of":null,"pad_id":0,"pad_type_id":0,"pad_token":"<b>"},
            "added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
            "post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<b>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},
                {"SpecialToken":{"id":"<e>","type_id":0}}],"pair":[{"SpecialToken":{"id":"<b>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},
                {"SpecialToken":{"id":"<e>","type_id":0}},{"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"<e>","type_id":0}}],
                "special_tokens":{"<b>":{"id":"<b>","ids":[0],"tokens":["<b>"]},"<e>":{"id":"<e>","ids":[1],"tokens":["<e>"]}}},
            "decoder":null,"model":{"type":"WordLevel","vocab":{"<b>":0,"<e>":1,"a":2,"b":3,"c":4,"d":5},"unk_token":"<b>"}}"#;
        let dir = std::env::temp_dir().join(format!("glyd-tok-pair-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), json).unwrap();
        let t = Tok::load(&dir).unwrap();
        assert_eq!(t.encode("a b c d a b c d").unwrap(), [0, 2, 3, 4, 5, 2, 3, 4, 5, 1]);
        assert_eq!(t.encode_pair("a b", "c d a b", None).unwrap(), [0, 2, 3, 1, 4, 5, 2, 3, 1]);
        assert_eq!(t.encode_pair("a b", "c d a b", Some(20)).unwrap(), [0, 2, 3, 1, 4, 5, 2, 3, 1]);
        assert_eq!(t.encode_pair("a b", "c d a b", Some(7)).unwrap(), [0, 2, 3, 1, 4, 5, 1]);
        // (a query read once, before each of its documents)
        let q = t.pair_side("a b", Some(7)).unwrap();
        for d in ["c", "c d a b", "d d d d d d d d"] {
            assert_eq!(t.join_pair(&q, d, Some(7)).unwrap(), t.encode_pair("a b", d, Some(7)).unwrap(), "{d}");
        }
        // (a text past what is tokenized whole: refused, or cut)
        t.set_most(16);
        let long = "c ".repeat(400);
        assert!(t.encode_pair("a b", &long, None).unwrap_err().msg.contains("maximum context length"));
        assert_eq!(t.encode_pair("a b", &long, Some(8)).unwrap(), [0, 2, 3, 1, 4, 4, 4, 1]);
        // (two long texts cut to a few tokens: what is cut off is not paired up, which took a second and gigabytes at these lengths)
        t.set_most(0);
        let (a, b) = ("a ".repeat(60_000), "b ".repeat(60_000));
        let began = std::time::Instant::now();
        assert_eq!(t.encode_pair(&a, &b, Some(7)).unwrap(), [0, 2, 2, 1, 3, 3, 1]);
        assert!(began.elapsed().as_secs() < 20, "{:?}", began.elapsed());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The splits put for a rule that cuts a run of digits into threes from its right take the pieces the rule takes (Mistral Large 4's release's and GGUF's,
    /// ERNIE 5.5's, Cohere's and SuperBPE's), and a number as long as the longest text the server tokenizes is cut in time that grows with its length: by the rule itself it is
    /// a hundred thousand looks to the run's end.
    #[test]
    fn digits_are_cut_in_threes_in_linear_time() {
        use tokenizers::{pre_tokenizers::split::Split, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, SplitDelimiterBehavior::Isolated};
        let release = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let of = |name: &str| -> Vec<String> {
            crate::gguf_pre::PRE.iter().find(|(names, _, _, _)| names.contains(&name)).unwrap().1.iter().map(|r| r.to_string()).collect()
        };
        for rules in [vec![release.to_string()], of("tekken-num3"), of("ernie5"), of("tiny_aya"), of("superbpe")] {
            let splits: Vec<serde_json::Value> =
                rules.iter().map(|r| serde_json::json!({"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": false})).collect();
            let json = serde_json::json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
                "pre_tokenizer": {"type": "Sequence", "pretokenizers": splits}, "post_processor": null, "decoder": null,
                "model": {"type": "WordLevel", "vocab": {"u": 0}, "unk_token": "u"}});
            let t = parse(json.to_string().as_bytes()).unwrap();
            let pieces = |s: &PreTokenizedString| -> Vec<(usize, usize)> {
                s.get_splits(OffsetReferential::Original, OffsetType::Byte).into_iter().map(|(_, at, _)| at).collect()
            };
            let ours = |text: &str| {
                let mut s = PreTokenizedString::from(text);
                t.get_pre_tokenizer().unwrap().pre_tokenize(&mut s).unwrap();
                s
            };
            let theirs = |text: &str| {
                let mut s = PreTokenizedString::from(text);
                for r in &rules {
                    let r = tokenizers::pre_tokenizers::split::SplitPattern::Regex(r.clone());
                    Split::new(r, Isolated, false).unwrap().pre_tokenize(&mut s).unwrap();
                }
                s
            };
            for (text, want) in [("1234567", &["1", "234", "567"][..]), ("12345", &["12", "345"]), ("123456789", &["123", "456", "789"]), ("7", &["7"])] {
                let got = ours(text);
                let got: Vec<&str> = got.get_splits(OffsetReferential::Original, OffsetType::Byte).into_iter().map(|(p, _, _)| p).collect();
                assert_eq!(got, want);
            }
            // (texts of digits, other numbers, letters, marks and spaces drawn by a fixed rule)
            let (letters, mut x) = (['1', '2', '3', '4', '5', '6', '7', '٣', '½', 'a', 'B', 'é', '漢', ' ', ' ', '\n', '.', '/', '-', '\u{301}'], 7u64);
            for n in 0..400 {
                let digits = if n % 2 == 0 { 7 } else { letters.len() as u64 };
                let text: String = (0..1 + n % 40)
                    .map(|i| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        letters[((x >> 33) % if i % 9 == 8 { letters.len() as u64 } else { digits }) as usize]
                    })
                    .collect();
                assert_eq!(pieces(&ours(&text)), pieces(&theirs(&text)), "{text:?} by {rules:?}");
            }
            // (a letter after the run, too: Cohere's rule leaves such a run to its next split)
            let (n, at) = (slice_cap(131_072), std::time::Instant::now());
            assert_eq!(pieces(&ours(&"7".repeat(n))).len(), n.div_ceil(3));
            assert_eq!(pieces(&ours(&format!("{}a", "7".repeat(n)))).len(), n.div_ceil(3) + 1);
            assert!(at.elapsed() < std::time::Duration::from_secs(20), "{:?}", at.elapsed());
        }
    }

    /// Engram's compressed vocabulary: tokens that normalise alike share an id, numbered by their first token (case, a leading space, accents, NFKC's
    /// compatibility forms, runs of whitespace; a token of one space or of whitespace alone keeps a key of one space); a token whose decode alone is not
    /// whole UTF-8 (a byte-level piece of a character) is keyed by its name. A directory's map is its `engram_token_map.json` where it has one, else its
    /// tokenizer's padded to the model's vocabulary with the pad token's id; a tokenizer that makes another count than the config's is refused in words.
    #[test]
    fn engrams_compressed_vocabulary_is_the_tokenizers_normalised() {
        let words = ["<unk>", "the", " The", "THE", " ", "\t", "\u{e9}", "e", "\u{fb01}", "fi", "\u{ff34}\u{ff48}\u{ff45}", "  x\n", "\n\n"];
        let vocab: serde_json::Map<String, serde_json::Value> = words.iter().enumerate().map(|(i, w)| (w.to_string(), serde_json::json!(i))).collect();
        let tok = |vocab: &serde_json::Map<String, serde_json::Value>, decoder: serde_json::Value| {
            serde_json::json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null, "pre_tokenizer": null,
                "post_processor": null, "decoder": decoder, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}})
            .to_string()
        };
        let plain = tok(&vocab, serde_json::Value::Null);
        let (map, n) = compressed_vocab(&parse(plain.as_bytes()).unwrap()).unwrap();
        assert_eq!((map, n), (vec![0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 1, 5, 2], 6));
        // (byte-level pieces: a lone lead byte of a two-byte character decodes to U+FFFD and is keyed by its name; the whole character as its normalised text)
        let bytes: serde_json::Map<String, serde_json::Value> =
            [("<unk>", 0), ("\u{c3}", 1), ("\u{c3}\u{a9}", 2), ("e", 3), ("\u{c4}", 4)].iter().map(|(w, i)| (w.to_string(), serde_json::json!(i))).collect();
        let bl = tok(&bytes, serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}));
        let (map, n) = compressed_vocab(&parse(bl.as_bytes()).unwrap()).unwrap();
        assert_eq!((map, n), (vec![0, 1, 2, 2, 3], 4));
        // (a directory: built from its tokenizer, padded with the pad's id to the model's 16; its own map file where it has one; a count not the config's refused)
        let dir = std::env::temp_dir().join(format!("glyd-engram-map-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(engram_map(&dir, 16, 6, 4).unwrap(), None);
        std::fs::write(dir.join("tokenizer.json"), &plain).unwrap();
        let built = engram_map(&dir, 16, 6, 4).unwrap().unwrap();
        assert_eq!(built, [0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 1, 5, 2, 2, 2, 2]);
        let e = engram_map(&dir, 16, 7, 4).unwrap_err().msg;
        assert!(e.contains("compressed vocabulary of 6 ids") && e.contains("engram_compressed_vocab_size is 7"), "{e}");
        std::fs::write(dir.join("engram_token_map.json"), serde_json::to_string(&(0..16).map(|t| t % 5).collect::<Vec<u32>>()).unwrap()).unwrap();
        assert_eq!(engram_map(&dir, 16, 6, 4).unwrap().unwrap(), (0..16).map(|t| t % 5).collect::<Vec<u32>>());
        assert!(engram_map(&dir, 17, 6, 4).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The release's own tokenizer (DeepSeek-V4.1-Flash-1017's tokenizer.json, public; not in the tree: GLYD_V41_TOKENIZER=its path) makes the compressed
    /// vocabulary its config names: engram_compressed_vocab_size 99,092 ids for its 129,280 tokens, the pad (id 2) one of them.
    #[test]
    #[ignore = "needs the release's tokenizer.json: GLYD_V41_TOKENIZER=PATH"]
    fn the_releases_tokenizer_makes_its_compressed_vocabulary() {
        let Some(p) = std::env::var_os("GLYD_V41_TOKENIZER") else { return };
        let t = parse(&std::fs::read(&p).unwrap()).unwrap();
        let (map, n) = compressed_vocab(&t).unwrap();
        assert_eq!((map.len(), n), (129_280, 99_092));
        assert!(map.iter().all(|&x| (x as usize) < n));
    }

    /// A syntax error inside a tokenizer.json's `decoder` was a panic of the `tokenizers` crate (it `expect`s), and a bad file is an error.
    #[test]
    fn a_tokenizer_json_with_a_broken_decoder_is_an_error() {
        let broken = BOS_TOKENIZER.replace("\"decoder\":null", "\"decoder\":{\"type\" \"Fuse\"}");
        assert_ne!(broken, BOS_TOKENIZER);
        let Err(e) = parse(broken.as_bytes()) else { panic!("an error") };
        assert!(e.contains("tokenizer.json") || e.contains("expected"), "{e}");
        assert!(parse(BOS_TOKENIZER.as_bytes()).is_ok());
        assert!(parse(b"").is_err());
    }

    fn tok() -> Tok {
        Tok::of(Tokenizer::from_bytes(BOS_TOKENIZER.as_bytes()).unwrap(), Path::new(".")).unwrap()
    }

    /// A tokenizer for the tests of what is made of a model's tokens: `words` are the ids 1, 2, ... (0 is `<unk>`; a word of the form `<|name|>` is a special token), a text is read by its whitespace, and ids decode to
    /// their words fused as they are (no space between).
    pub(crate) fn toy(words: &[&str]) -> Tok {
        toy_with(words, &[])
    }

    /// `toy` whose words in `specials` are special tokens too (a family whose tokenizer has its marks as special tokens).
    pub(crate) fn toy_with(words: &[&str], specials: &[&str]) -> Tok {
        toy_added(words, specials, &[])
    }

    /// Truncation within the bound (#1156): a text a request asks to be truncated is tokenized only as far as it is kept, and the ids kept are the ones the
    /// whole text's tokenization keeps (what main gave), with its count of tokens, for texts of a thousand, 140,000 and two million tokens, kept from the
    /// start and from the end, with and without the special tokens; a text of multi-byte words with no space in its last stretch, and one of no space at
    /// all, the same.
    #[test]
    fn a_long_text_asked_to_be_truncated_keeps_what_the_whole_text_keeps() {
        let tok = toy(&["a", "b", "ab", "é", "aé"]);
        let whole = |t: &str, special: bool, keep: usize, from_end: bool| {
            let ids = tok.encode_raw(t, special).unwrap();
            let n = ids.len();
            let kept = if n <= keep {
                ids
            } else if from_end {
                ids[n - keep..].to_vec()
            } else {
                ids[..keep].to_vec()
            };
            (kept, n)
        };
        let text = |n: usize| (0..n).map(|i| ["a", "b", "ab", "é", "aé", "zz"][i * 7 % 6]).collect::<Vec<_>>().join(if n % 2 == 0 { " " } else { "  " });
        tok.set_most(131_072);
        for n in [1_000, 140_000, 2_000_000] {
            let t = text(n);
            for (keep, from_end, special) in [(500, false, true), (500, true, false), (4096, true, true), (131_071, false, false), (131_071, true, true)] {
                let (got, want) = (tok.encode_kept(&t, special, keep, from_end).unwrap(), whole(&t, special, keep, from_end));
                assert_eq!(got.0, want.0, "{n} tokens, keep {keep}, end {from_end}");
                // (the count in all: exact for a text within the bound, estimated within a hundredth past it)
                if tok.over_most(&t) {
                    assert!(got.1.abs_diff(want.1) * 100 <= want.1, "{n} tokens: counted {} for {}", got.1, want.1);
                } else {
                    assert_eq!(got.1, want.1);
                }
            }
        }
        // (a short text keeps every token, as many as are asked for or not)
        let t = text(1_000);
        assert_eq!(tok.encode_kept(&t, true, 3_000_000, true).unwrap(), whole(&t, true, 3_000_000, true));
        // (multi-byte words, no space near the cut, and none at all)
        let t = format!("{}{}", text(140_000), "é".repeat(100_000));
        for from_end in [false, true] {
            assert_eq!(tok.encode_kept(&t, true, 1000, from_end).unwrap().0, whole(&t, true, 1000, from_end).0);
        }
        let t = "aé".repeat(200_000);
        assert_eq!(tok.encode_kept(&t, true, 10, true).unwrap().0, whole(&t, true, 10, true).0);
    }

    /// A hostile text asked to be truncated (#1156): 50 MB of one character (one token covers it all, a word with no space) and 50 MB of one short word
    /// repeated, each kept from the start and from the end. No call tokenizes more than `slice_cap` bytes, each ends within seconds, and a text past the
    /// cap that is not asked to be truncated is refused at once, unread.
    #[test]
    fn a_hostile_long_text_asked_to_be_truncated_is_tokenized_no_further_than_the_cap() {
        let tok = toy(&["a", "b"]);
        tok.set_most(131_072);
        for t in ["a".repeat(50 << 20), "a ".repeat(25 << 20)] {
            for from_end in [false, true] {
                let at = std::time::Instant::now();
                let (ids, total) = tok.encode_kept(&t, true, 4096, from_end).unwrap();
                assert!(at.elapsed() < std::time::Duration::from_secs(20), "{:?}", at.elapsed());
                assert!(!ids.is_empty() && ids.len() <= 4096 && total >= ids.len());
                assert!(LONGEST.load(std::sync::atomic::Ordering::Relaxed) <= slice_cap(131_072));
            }
            let at = std::time::Instant::now();
            assert!(tok.encode_with(&t, true).unwrap_err().msg.contains("bytes, more than the"));
            assert!(at.elapsed() < std::time::Duration::from_secs(1));
        }
    }

    /// What tokenizing a long text asked to be truncated holds is the kept tokens' (#1156): in a process of its own (this test binary again, so that no
    /// other test's memory moves the figures), keeping 4,096 of two million tokens raises the process's peak by far less than tokenizing them whole does.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_long_text_asked_to_be_truncated_holds_what_is_kept() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tok::tests::child_keeps_a_long_text", "--nocapture", "--test-threads", "1"])
            .env("GLYD_TOK_CHILD", "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && said.contains("peak:"), "{said}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn child_keeps_a_long_text() {
        if std::env::var_os("GLYD_TOK_CHILD").is_none() {
            return;
        }
        let hwm = || -> u64 {
            let s = std::fs::read_to_string("/proc/self/status").unwrap();
            s.lines().find_map(|l| l.strip_prefix("VmHWM:")).unwrap().trim().trim_end_matches(" kB").trim().parse::<u64>().unwrap() << 10
        };
        let tok = toy(&["a", "b"]);
        let t = vec!["a b"; 1_000_000].join(" ");
        let hostile = "a ".repeat(25 << 20);
        tok.set_most(131_072);
        let before = hwm();
        let (kept, total) = tok.encode_kept(&t, true, 4096, true).unwrap();
        // (and a hostile one: 50 MB of one short word, kept from either side)
        let (h1, h2) = (tok.encode_kept(&hostile, true, 131_071, true).unwrap(), tok.encode_kept(&hostile, true, 131_071, false).unwrap());
        let kept_peak = hwm() - before;
        assert!(kept.len() == 4096 && total.abs_diff(2_000_000) < 20_000, "{total}");
        assert!(h1.0.len() == 131_071 && h2.0.len() == 131_071);
        let before = hwm();
        let all = tok.encode_raw(&t, true).unwrap();
        let whole_peak = hwm().saturating_sub(before);
        assert_eq!(all.len(), 2_000_000);
        println!("peak: kept {kept_peak}, whole {whole_peak}");
        assert!(kept_peak < 256 << 20, "kept {kept_peak}");
        assert!(whole_peak > 4 * kept_peak.max(1 << 20), "kept {kept_peak}, whole {whole_peak}");
    }

    /// A text past the bound is refused after a count in pieces, not tokenized whole (#1156): within the bound (and an eighth) it is tokenized as it was,
    /// past it refused in words; a text of two million words is refused at once, its count holding a piece at a time.
    #[test]
    fn a_text_past_the_bound_is_refused_before_it_is_tokenized_whole() {
        let tok = toy(&["a", "b"]);
        let words = |n: usize| vec!["a"; n].join(" ");
        assert_eq!(tok.encode_with(&words(500), false).unwrap().len(), 500, "no bound");
        tok.set_most(100);
        assert_eq!(tok.encode_with(&words(99), false).unwrap().len(), 99);
        assert_eq!(tok.encode_with(&words(110), false).unwrap().len(), 110, "within the bound and an eighth: as it was");
        // (200 words, 399 bytes: within the cap of bytes, past the bound in tokens, refused after the count)
        let e = tok.encode_with(&words(200), false).unwrap_err();
        assert!(e.msg.contains("more than 100 tokens"), "{e}");
        // (500 words, 999 bytes: past the cap of bytes, 400, refused unread)
        let e = tok.encode_with(&words(500), false).unwrap_err();
        assert!(e.msg.contains("999 bytes, more than the 400"), "{e}");
        assert!(tok.encode_text(&words(500)).is_err() && tok.encode_offsets(&words(500)).is_none());
        tok.set_most(131_072);
        let t = std::time::Instant::now();
        assert!(tok.encode_with(&words(2_000_000), false).is_err());
        assert!(t.elapsed() < std::time::Duration::from_secs(60), "{:?}", t.elapsed());
        // (pieces cut where words end: a long text within the bound counts as it tokenizes)
        assert_eq!(tok.encode_with(&words(120_000), false).unwrap().len(), 120_000);
    }

    /// `toy_with` whose words in `plain` are added tokens that are not special (MiniCPM5's `<think>` and `</think>`).
    pub(crate) fn toy_added(words: &[&str], specials: &[&str], plain: &[&str]) -> Tok {
        let mut vocab = String::from("\"<unk>\":0");
        let mut added = Vec::new();
        for (i, w) in words.iter().enumerate() {
            vocab.push_str(&format!(",{}:{}", crate::server::jstr(w), i + 1));
            let special = (w.starts_with("<|") && w.ends_with("|>")) || specials.contains(w);
            if special || plain.contains(w) {
                added.push(format!(
                    "{{\"id\":{},\"content\":{},\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":{special}}}",
                    i + 1,
                    crate::server::jstr(w)
                ));
            }
        }
        let added = added.join(",");
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{added}],"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":{{"type":"Fuse"}},"model":{{"type":"WordLevel","vocab":{{{vocab}}},"unk_token":"<unk>"}}}}"#
        );
        Tok::of(Tokenizer::from_bytes(json.as_bytes()).unwrap(), Path::new(".")).unwrap()
    }

    /// Alpamayo 2 Super's tokens, on a tokenizer of four tokens standing for Qwen3-VL's (its own `<|image_pad|>` among them) and a config of six trajectory
    /// tokens, two of them the history's: each `<iN>` takes the next id after the tokenizer's last in order, a plain added token; the 29 special tokens
    /// follow in the reader's order, `<|image_pad|>` keeping the id it had and taking none; every id reads back as its text; a text that uses them is the
    /// ids it was and decodes to itself; the ids are the config's `traj_ids`, and a config whose ids are others is refused in words.
    #[test]
    fn alpamayo_2_supers_tokens_are_added_as_its_reader_adds_them() {
        let base = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":3,"content":"<|image_pad|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":{"type":"Fuse"},"model":{"type":"WordLevel","vocab":{"<unk>":0,"go":1,"left":2,"<|image_pad|>":3},"unk_token":"<unk>"}}"#;
        let config = |history_start: u32| {
            ModelConfig::parse(&format!(
                r#"{{"model_type":"alpamayo2_super","traj_vocab_size":6,"history_vocab_size":2,"future_vocab_size":4,
                "traj_ids":{{"history_id0":4,"future_id0":6,"history_start":{history_start},"history_end":17,"future_start":22,"future_end":24,"history_pad":25,"future_pad":26}},
                "vlm_config":{{"model_type":"qwen3_vl","text_config":{{"model_type":"qwen3_vl_text","vocab_size":64}}}}}}"#
            ))
            .unwrap()
        };
        let made = |c: &ModelConfig| Tok::with_config(Tokenizer::from_bytes(base.as_bytes()).unwrap(), Path::new("."), Some(c));
        let t = made(&config(15)).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(t.vocab_size(), 4 + 6 + 28);
        let added = t.added_tokens();
        for i in 0..6u32 {
            assert_eq!(added.iter().find(|a| a.0 == 4 + i), Some(&(4 + i, format!("<i{i}>"), false)));
            assert_eq!(t.encode_with(&format!("<i{i}>"), false).unwrap(), [4 + i]);
        }
        let mut next = 10;
        for name in ALPAMAYO2_SUPER_SPECIALS {
            let (text, id) = (format!("<|{name}|>"), if name == "image_pad" { 3 } else { next });
            next += u32::from(name != "image_pad");
            assert_eq!(added.iter().find(|a| a.0 == id), Some(&(id, text.clone(), true)), "{name}");
            assert_eq!(t.encode_with(&text, false).unwrap(), [id], "{name}");
            assert_eq!(t.decode_with(&[id], false).unwrap(), text, "{name}");
        }
        assert_eq!(next, 38);
        // (a text that uses them: the ids it was written from, and the same text again; a reply's text without its special tokens keeps the trajectory tokens)
        let ids = t.encode_with("go <i3> <|traj_future_start|> left <i0> <|answer_end|>", false).unwrap();
        assert_eq!(ids, [1, 7, 22, 2, 4, 37]);
        assert_eq!(t.decode_with(&ids, false).unwrap(), "go<i3><|traj_future_start|>left<i0><|answer_end|>");
        assert_eq!(t.decode_with(&ids, true).unwrap(), "go<i3>left<i0>");
        // (none of the special tokens added is a turn's end: a reply ends at the token the template ends a turn with, where the tokenizer has it as a
        // special token, and at no other; a template that ended a turn with an added one would end a reply there, as it should)
        assert_eq!(t.turn_ends(None), [] as [u32; 0]);
        let chatml = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
        assert_eq!(t.turn_ends(Some(&crate::chat::Chat::from_template(chatml).unwrap())), [] as [u32; 0], "no <|im_end|> in this vocabulary");
        let ends_with_added = "{% for m in messages %}{{ m.role }} {{ m.content }}<|answer_end|>{% endfor %}";
        assert_eq!(t.turn_ends(Some(&crate::chat::Chat::from_template(ends_with_added).unwrap())), [37]);
        // (the config's ids are held: one that names another id is refused)
        let e = made(&config(16)).err().expect("refused");
        assert!(e.msg.contains("<|traj_history_start|> at 15") && e.msg.contains("history_start = 16"), "{}", e.msg);
        // (another family's tokenizer is its repository's alone)
        let plain = Tok::of(Tokenizer::from_bytes(base.as_bytes()).unwrap(), Path::new(".")).unwrap();
        assert_eq!(plain.vocab_size(), 4);
    }

    #[test]
    fn the_toy_tokenizer_fuses_its_words() {
        let t = toy(&["Hello", " there", "<tool_call>", "é"]);
        assert_eq!(t.decode(&[1, 2, 4, 3]).unwrap(), "Hello thereé<tool_call>");
        assert_eq!(t.decode(&[2]).unwrap(), " there");
        assert_eq!(t.encode_with("Hello nothing", false).unwrap(), vec![1, 0]);
        // a special token is in the text unless it is skipped
        let t = toy(&["Hi", "<|im_end|>", "there"]);
        assert_eq!((t.decode(&[1, 2, 3]).unwrap().as_str(), t.decode_with(&[1, 2, 3], true).unwrap().as_str()), ("Hi<|im_end|>there", "Hithere"));
    }

    fn b64(b: &[u8]) -> String {
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for c in b.chunks(3) {
            let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            for k in 0..4 {
                out.push(if k <= c.len() { A[(n >> (18 - 6 * k) & 63) as usize] as char } else { '=' });
            }
        }
        out
    }

    /// tiktoken's encoding of one piece, as its own algorithm makes it: the piece whole where it is a token, else its bytes merged, the pair of the lowest rank first.
    fn rank_merge(piece: &[u8], rank: &std::collections::HashMap<Vec<u8>, u32>) -> Vec<u32> {
        if let Some(&r) = rank.get(piece) {
            return vec![r];
        }
        let mut parts: Vec<Vec<u8>> = piece.iter().map(|&b| vec![b]).collect();
        loop {
            let best = (0..parts.len().saturating_sub(1)).filter_map(|i| rank.get(&[parts[i].clone(), parts[i + 1].clone()].concat()).map(|&r| (r, i))).min();
            let Some((_, i)) = best else { break };
            let joined = [parts[i].clone(), parts[i + 1].clone()].concat();
            parts.splice(i..i + 2, [joined]);
        }
        parts.iter().map(|p| rank[p]).collect()
    }

    /// A tiny tiktoken model: its ranks the vocabulary, a word that is a token taken whole, the others merged by rank; the special tokens after the ranks.
    #[test]
    fn a_tiktoken_model_is_its_ranks() {
        let dir = std::env::temp_dir().join(format!("glyd-tiktoken-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let toks: [&[u8]; 7] = [b"a", b"b", b"c", b" ", b"ab", b" a", b"abc"];
        let lines: Vec<String> = toks.iter().enumerate().map(|(i, t)| format!("{} {i}", b64(t))).collect();
        std::fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"added_tokens_decoder": {"7": {"content": "<|open|>", "special": false}, "8": {"content": "<|end|>", "special": true}}}"#,
        )
        .unwrap();
        let t = Tok::load(&dir).unwrap();
        // ("abc" whole; " ab": ab (rank 4) before " a" (5), then no " ab")
        assert_eq!(t.encode_with("abc ab", false).unwrap(), vec![6, 3, 4]);
        assert_eq!(t.encode_with("<|open|>a", false).unwrap(), vec![7, 0]);
        assert_eq!(t.decode(&[6, 3, 4]).unwrap(), "abc ab");
        assert_eq!(t.encode_with("<|reserved_token_9|>", false).unwrap(), vec![9]);
        // (a token that is not special stays in the text a reply is decoded to; a special one is skipped where asked)
        assert_eq!(t.decode_with(&[7, 0, 8], true).unwrap(), "<|open|>a");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The real Kimi-K3 tokenizer (KIMI_DIR: a directory with its tiktoken.model and tokenizer_config.json) against tiktoken's own algorithm on its pieces, for texts of
    /// Latin, Chinese, digits, punctuation, emoji and whitespace runs.
    #[test]
    #[ignore]
    fn kimi_tokens_are_tiktokens() {
        let dir = std::path::PathBuf::from(std::env::var("KIMI_DIR").expect("KIMI_DIR"));
        let t = Tok::load(&dir).unwrap();
        let text = std::fs::read_to_string(dir.join("tiktoken.model")).unwrap();
        let rank: std::collections::HashMap<Vec<u8>, u32> = text
            .lines()
            .filter_map(|l| {
                let mut i = l.split_whitespace();
                Some((super::base64(i.next()?)?, i.next()?.parse().ok()?))
            })
            .collect();
        let samples = [
            "Hello, world! It's 2026; we're testing 1234567 tokens.",
            "北京是中国的首都。东京也是。",
            "  spaces\n\n\ttabs\r\n  end ",
            "emoji 😀👍🏽 and café naïve",
            "fn main() { let x = vec![1, 2, 3]; }",
            "MixedCASE wordsWithCaps HTTPServer",
        ];
        for s in samples {
            let got = t.encode_with(s, false).unwrap();
            let pre = t.t.get_pre_tokenizer().unwrap();
            let mut ps = tokenizers::PreTokenizedString::from(s);
            tokenizers::PreTokenizer::pre_tokenize(pre, &mut ps).unwrap();
            let bc = super::byte_chars();
            let want: Vec<u32> = ps
                .get_splits(tokenizers::OffsetReferential::Original, tokenizers::OffsetType::Byte)
                .iter()
                .flat_map(|(piece, _, _)| {
                    let bytes: Vec<u8> = piece.chars().map(|c| bc.iter().position(|&x| x == c).unwrap() as u8).collect();
                    rank_merge(&bytes, &rank)
                })
                .collect();
            assert_eq!(got, want, "{s:?}");
            assert_eq!(t.decode(&got).unwrap(), s);
        }
    }

    /// The engine's two ways of making ids from text: a plain prompt (`encode`: the tokenizer's special tokens added, so a Llama prompt begins with its BOS) and a chat template's text
    /// (`encode_with(.., false)`: nothing added, the template's own `<begin>` read as the one special token it is, so the BOS is there once).
    #[test]
    fn the_bos_is_there_once() {
        let t = tok();
        assert_eq!(t.encode("hello world").unwrap(), vec![0, 1, 2], "a plain prompt gets the BOS from the tokenizer");
        assert_eq!(t.encode_with("hello world", false).unwrap(), vec![1, 2], "a chat template's text gets none from the tokenizer");
        assert_eq!(t.encode_with("<begin>hello world", false).unwrap(), vec![0, 1, 2], "the template's own BOS is one id");
        assert_eq!(
            t.encode_with("<begin>hello world", true).unwrap(),
            vec![0, 0, 1, 2],
            "(what the engine did with a template that has a bos_token: two BOS, had it passed the token)"
        );
    }

    /// The bytes of each token, as the families' tokenizers write them: SentencePiece's (`\u{2581}` for a space, `<0xNN>` for a byte, Gemma's), byte-level BPE's (GPT-2's letters for bytes, Qwen's and DeepSeek's), and a
    /// token that is added and not special (`<tool_call>`) as the text it is; a special one is marked, and one the tokenizer has no name for is.
    #[test]
    fn the_bytes_of_the_tokens_of_each_kind_of_tokenizer() {
        let marker = toktrie::TokTrie::SPECIAL_TOKEN_MARKER;
        let spm = r#"{"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[{"id":0,"content":"<pad>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":5,"content":"<tool_call>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}],
            "normalizer":null,"pre_tokenizer":null,"post_processor":null,
            "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]},
            "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":true,
              "vocab":{"<pad>":0,"\u2581hello":1,"<0x0A>":2,"\u2581":3,"\u00e9":4,"<tool_call>":5},"merges":[]}}"#;
        let t = Tok::of(Tokenizer::from_bytes(spm.as_bytes()).unwrap(), Path::new(".")).unwrap();
        let b = t.token_bytes(8).unwrap();
        assert_eq!(b[1], b" hello");
        assert_eq!(b[2], vec![10]);
        assert_eq!(b[3], b" ");
        assert_eq!(b[4], "é".as_bytes());
        assert_eq!(b[5], b"<tool_call>");
        assert_eq!(b[0], [&[marker][..], b"<pad>"].concat());
        // (the rows are wider than the tokenizer: the extra tokens are named, special)
        assert_eq!(b[6][0], marker);
        assert_eq!(b.len(), 8);
        // byte-level BPE: the letter for a space is \u0120, for a new line \u010a, and two bytes of a letter are two letters
        let bl = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
            "post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
            "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,
              "vocab":{"a":0,"\u0120a":1,"\u010a":2,"\u00c3\u00a9":3},"merges":[]}}"#;
        let t = Tok::of(Tokenizer::from_bytes(bl.as_bytes()).unwrap(), Path::new(".")).unwrap();
        let b = t.token_bytes(4).unwrap();
        assert_eq!((b[0].as_slice(), b[1].as_slice(), b[2].as_slice(), b[3].as_slice()), (&b"a"[..], &b" a"[..], &b"\n"[..], "é".as_bytes()));
    }
}
