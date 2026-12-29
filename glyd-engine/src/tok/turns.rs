//! A conversation's text made into tokens once and not at every turn: a chat's prompt is the last one's with a turn more, so its text is cut into pieces and each piece's ids are kept (`Turns`), to be
//! looked up by the piece's own text the next time.
//!
//! The ids are the whole text's. The tokenizer takes its added tokens out of a text before anything else and reads what is between two of them by itself, so behind one of them a text can be cut without a
//! token on either side changing: where the token is found wherever its text stands (none that begins before it or is longer can take a part of it: `cuts_after`), takes in no space beside it, and the
//! tokenizer reads a piece as it reads a text's beginning (`starts_alike`: not one that puts a mark of a space at the first alone). A tokenizer with no such token has its texts read whole.

use super::*;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, RandomState};
use std::sync::{Mutex, OnceLock};

/// The bytes the kept pieces take at most, the text, the ids and `ENTRY` more of each; the oldest used go first.
const MOST: usize = 64 << 20;
/// What a piece takes beside its text and its ids: its entry and its two places in the maps.
const ENTRY: usize = 200;
/// A shorter piece is not kept (a mark, a role, a line end): it is read with those beside it.
const LEAST: usize = 256;

/// What a prompt's pieces are kept in.
#[derive(Default)]
pub(super) struct Turns {
    cuts: OnceLock<Option<Cuts>>,
    kept: Mutex<Kept>,
}

/// The tokens a text is cut after, by their first two bytes.
struct Cuts {
    first: [bool; 256],
    by: HashMap<[u8; 2], Vec<String>>,
}

impl Cuts {
    fn of(tokens: Vec<String>) -> Option<Cuts> {
        let mut c = Cuts { first: [false; 256], by: HashMap::new() };
        for t in tokens {
            let &[a, b, ..] = t.as_bytes() else { continue };
            c.first[a as usize] = true;
            c.by.entry([a, b]).or_default().push(t);
        }
        (!c.by.is_empty()).then_some(c)
    }

    /// The ends of `text`'s pieces: behind each of the tokens, and its own end.
    fn ends(&self, text: &str) -> Vec<usize> {
        let (b, mut at, mut out) = (text.as_bytes(), 0, Vec::new());
        while at + 1 < b.len() {
            let found = self.first[b[at] as usize]
                .then(|| self.by.get(&[b[at], b[at + 1]]))
                .flatten()
                .and_then(|l| l.iter().find(|t| b[at..].starts_with(t.as_bytes())));
            match found {
                Some(t) => {
                    at += t.len();
                    out.push(at);
                }
                None => at += 1,
            }
        }
        if out.last() != Some(&b.len()) {
            out.push(b.len());
        }
        out
    }
}

/// Those of a tokenizer's added tokens that a text can be cut after: found in the text as it is written, wherever they stand in it, and with no space beside them taken in.
fn cuts_after(added: &[tokenizers::AddedToken]) -> Vec<String> {
    // (what is looked for in the text as written, all at once, the longest of those that begin first: `AddedVocabulary::find_matches`; the others are looked for between them)
    let written: Vec<&str> = added.iter().filter(|t| !t.normalized).map(|t| t.content.as_str()).collect();
    // (whether some occurrence of `t` can have a part taken by `u`: one that holds it, or whose end is its beginning)
    let taken = |t: &str, u: &str| (u != t && u.contains(t)) || (1..u.len()).any(|i| u.is_char_boundary(i) && t.len() > u.len() - i && t.starts_with(&u[i..]));
    added
        .iter()
        .filter(|t| !t.normalized && !t.lstrip && !t.rstrip && !t.single_word && t.content.len() > 1)
        .filter(|t| !t.content.starts_with(char::is_whitespace))
        // (a token that stands only where no word is beside it looks at what is before it)
        .filter(|t| !t.content.ends_with(|c: char| c.is_alphanumeric() || c == '_') || !added.iter().any(|u| u.single_word))
        .filter(|t| !written.iter().any(|u| taken(&t.content, u)))
        .map(|t| t.content.clone())
        .collect()
}

/// Whether a tokenizer reads a piece of a text as it reads one that begins a text: not one that marks the first of them alone with the space before it (`PrependScheme::First`).
fn starts_alike(p: Option<&tokenizers::PreTokenizerWrapper>) -> bool {
    use tokenizers::{pre_tokenizers::metaspace::PrependScheme, PreTokenizerWrapper};
    match p {
        Some(PreTokenizerWrapper::Metaspace(m)) => m.prepend_scheme != PrependScheme::First,
        Some(PreTokenizerWrapper::Sequence(l)) => l.as_ref().iter().all(|p| starts_alike(Some(p))),
        _ => true,
    }
}

/// The pieces kept: each by its scope, its reading and its text (`key`: a digest of the three with a key of this process, the entry then compared whole).
#[derive(Default)]
struct Kept {
    keys: RandomState,
    by: HashMap<u64, Entry>,
    used: BTreeMap<u64, u64>,
    clock: u64,
    bytes: usize,
}

struct Entry {
    of: (u64, bool),
    text: Box<str>,
    ids: Box<[u32]>,
    used: u64,
}

impl Kept {
    fn get(&mut self, of: (u64, bool), text: &str) -> Option<Box<[u32]>> {
        let key = self.keys.hash_one((of, text));
        let e = self.by.get_mut(&key).filter(|e| e.of == of && *e.text == *text)?;
        self.clock += 1;
        self.used.remove(&std::mem::replace(&mut e.used, self.clock));
        self.used.insert(self.clock, key);
        Some(e.ids.clone())
    }

    fn put(&mut self, of: (u64, bool), text: &str, ids: &[u32], most: usize) {
        let takes = |text: &str, ids: &[u32]| text.len() + 4 * ids.len() + ENTRY;
        // (a piece that would send away most of the others is not kept)
        if takes(text, ids) > most / 4 {
            return;
        }
        let key = self.keys.hash_one((of, text));
        self.clock += 1;
        self.bytes += takes(text, ids);
        self.used.insert(self.clock, key);
        if let Some(old) = self.by.insert(key, Entry { of, text: text.into(), ids: ids.into(), used: self.clock }) {
            self.used.remove(&old.used);
            self.bytes -= takes(&old.text, &old.ids);
        }
        while self.bytes > most {
            let Some((_, key)) = self.used.pop_first() else { break };
            if let Some(old) = self.by.remove(&key) {
                self.bytes -= takes(&old.text, &old.ids);
            }
        }
    }
}

impl Tok {
    /// `encode_with(text, false)`, a chat's prompt as its template writes it, with the pieces kept of the texts read before in the cache scope `scope` (`server::salt_of`: one scope's texts are never
    /// looked up for another, whose request would show by its time that they were read).
    pub fn encode_turns(&self, text: &str, scope: u64) -> Result<Vec<u32>> {
        // (a text past the bound is counted in parts before it is read, or refused: `within_most`)
        let cuts = self.turns.cuts.get_or_init(|| {
            let added: Vec<_> = self.t.get_added_tokens_decoder().into_values().collect();
            starts_alike(self.t.get_pre_tokenizer()).then(|| Cuts::of(cuts_after(&added))).flatten()
        });
        match cuts {
            Some(c) if keeps() && !self.over_most(text) => self.encode_pieces(text, &c.ends(text), scope),
            _ => self.encode_with(text, false),
        }
    }

    /// `encode_text`, a part of a chat's prompt that is tokenized by itself, kept as `encode_turns` keeps a piece.
    pub fn encode_text_kept(&self, text: &str, scope: u64) -> Result<Vec<u32>> {
        if text.len() < LEAST || !keeps() || self.over_most(text) {
            return self.encode_text(text);
        }
        self.piece_kept((scope, true), text, || self.encode_text(text)).map(Vec::from)
    }

    /// The ids of `text` cut at `ends`: each piece of `LEAST` bytes and more looked up or kept, the shorter ones read with those beside them.
    fn encode_pieces(&self, text: &str, ends: &[usize], scope: u64) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        // (from `short` on: pieces not read yet; from `at` on: this one)
        let (mut short, mut at) = (0, 0);
        for &end in ends {
            if end - at >= LEAST {
                if short < at {
                    ids.extend(self.encode_raw(&text[short..at], false)?);
                }
                let piece = &text[at..end];
                ids.extend_from_slice(&self.piece_kept((scope, false), piece, || self.encode_raw(piece, false))?);
                short = end;
            }
            at = end;
        }
        if short < text.len() {
            ids.extend(self.encode_raw(&text[short..], false)?);
        }
        Ok(ids)
    }

    fn piece_kept(&self, of: (u64, bool), piece: &str, read: impl FnOnce() -> Result<Vec<u32>>) -> Result<Box<[u32]>> {
        let kept = || self.turns.kept.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ids) = kept().get(of, piece) {
            return Ok(ids);
        }
        // (read with the pieces free for the other requests)
        let ids = read()?;
        kept().put(of, piece, &ids, MOST);
        Ok(ids.into())
    }
}

/// Whether pieces are kept: a development build's GLYD_ENGINE_TURNS_ONCE=0 reads every prompt whole, to compare.
fn keeps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::tune!("GLYD_ENGINE_TURNS_ONCE").as_deref() != Some("0"))
}

/// `turnscheck MODEL [--plant word|space]`: conversations of the tokenizer in MODEL, a turn longer each time, made into ids with the pieces of the turns before and whole: the same ids at every turn, each
/// long turn after the first read from what was kept. With --plant the texts are also cut behind any word, or behind the space after a token, and the ids have to come out others.
#[cfg(feature = "dev")]
pub fn check(a: &crate::args::Args) -> Result<()> {
    let tok = Tok::load(Path::new(a.need(1, "MODEL")?))?;
    let plant = a.flag("plant");
    if let Some(other) = plant.filter(|p| !["word", "space"].contains(p)) {
        return Err(Error(format!("turnscheck --plant {other}: word or space")));
    }
    let added: Vec<_> = tok.t.get_added_tokens_decoder().into_values().collect();
    let after = cuts_after(&added);
    let alike = starts_alike(tok.t.get_pre_tokenizer());
    println!("{} added tokens, {} a text can be cut after; a piece is read as a text's beginning is: {alike}", added.len(), after.len());
    if after.is_empty() || !alike {
        return Err(Error("turnscheck: this tokenizer's texts are read whole".into()));
    }
    let (mut fails, mut turns) = (0, 0);
    // (every token a text can be cut after, a few of them a conversation, as marks before and after the turns)
    for (k, marks) in after.chunks(4).enumerate() {
        let mut text = String::new();
        for turn in 0..12usize {
            let mark = |i: usize| marks[(turn + i) % marks.len()].as_str();
            let body: String = (0..40).map(|i| TEXTS[(k + turn * 7 + i) % TEXTS.len()]).collect();
            // (after the second mark a text of its own, whose spaces before its first word belong to it: a cut past them is the fault `--plant space` makes)
            let next = TEXTS[(turn + k) % TEXTS.len()];
            text += &format!("{}user{}{body}{}{}{next}", mark(0), ["\n", " ", "", "\n\n"][turn % 4], mark(1), ["\n", "", " ", "  "][(turn + k) % 4]);
            let whole = tok.encode_with(&text, false)?;
            let ends = match (plant, &tok.turns.cuts.get()) {
                (Some("word"), _) => text.match_indices(' ').map(|(i, _)| i + 1).filter(|i| i % 7 == 0).chain([text.len()]).collect(),
                (Some(_), Some(Some(c))) => c.ends(&text).into_iter().map(|e| e + text[e..].len() - text[e..].trim_start().len()).collect(),
                _ => Vec::new(),
            };
            let got = if ends.is_empty() { tok.encode_turns(&text, 0)? } else { tok.encode_pieces_all(&text, &ends)? };
            turns += 1;
            if got != whole {
                fails += 1;
                let at = got.iter().zip(&whole).position(|(a, b)| a != b).unwrap_or(got.len().min(whole.len()));
                if fails <= 5 {
                    println!("  conversation {k}, turn {turn}: {} ids and {} of the whole text, the first that differs {at}", got.len(), whole.len());
                }
            }
        }
        if k == 0 && plant.is_none() {
            let kept = tok.turns.kept.lock().unwrap_or_else(|e| e.into_inner());
            println!("  the first conversation: {} pieces kept, {} bytes, looked up or kept {} times", kept.by.len(), kept.bytes, kept.clock);
            if kept.by.is_empty() || kept.clock as usize <= kept.by.len() {
                fails += 1;
                println!("  no piece of it was read from what was kept");
            }
        }
    }
    println!(
        "{} {turns} prompts of {} conversations: {fails} differ from the ids of the whole text",
        if fails == 0 { "PASS" } else { "FAIL" },
        after.chunks(4).count()
    );
    if fails == 0 {
        Ok(())
    } else {
        Err(Error(format!("turnscheck: {fails} of {turns} prompts")))
    }
}

/// Texts whose tokens lean on what is beside them: spaces before and after, runs of them, line ends, digits, letters of other scripts and with marks, and marks cut short.
#[cfg(any(test, feature = "dev"))]
const TEXTS: [&str; 16] = [
    "The quick brown fox jumps over the lazy dog. ",
    "  two spaces before",
    "\n\n    fn main() {\n        println!(\"{}\", 3 + 4);\n    }\n",
    "1234567890123",
    " 42",
    "déjà vu, e\u{301}t\u{e9}",
    "日本語の文章です。",
    " привет, мир ",
    "<|im_start",
    "|>",
    "</s",
    "\t\ttabs\t",
    "🙂🙃 👩‍👩‍👧",
    "...!!??",
    " a",
    "\r\n",
];

#[cfg(any(test, feature = "dev"))]
impl Tok {
    /// A check's: each piece of `text` cut at `ends` by itself, whatever its length.
    fn encode_pieces_all(&self, text: &str, ends: &[usize]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut at = 0;
        for &end in ends {
            ids.extend(self.encode_raw(&text[at..end], false)?);
            at = end;
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::AddedToken;

    /// A tokenizer of bytes with a few of them joined, spaces and digits among them, read by `pre`, its added tokens `added`.
    fn bytes(pre: &str, added: &[(&str, &str)]) -> Tok {
        let mut names: Vec<String> = super::super::byte_chars().iter().map(|c| c.to_string()).collect();
        names.push("▁".to_string());
        let merges = [("Ġ", "Ġ"), ("Ġ", "a"), ("▁", "a"), ("1", "2"), ("12", "3"), ("|", ">"), ("e", "r"), ("ĊĊ", "Ċ"), ("Ċ", "Ċ")];
        let merges: Vec<_> = merges.into_iter().filter(|(a, b)| names.iter().any(|n| n == a) && names.iter().any(|n| n == b) || *a == "12").collect();
        names.extend(merges.iter().map(|(a, b)| format!("{a}{b}")));
        let vocab: serde_json::Map<String, serde_json::Value> = names.iter().enumerate().map(|(i, n)| (n.clone(), i.into())).collect();
        let first = vocab.len();
        let added: Vec<serde_json::Value> = added
            .iter()
            .enumerate()
            .map(|(i, (t, flags))| {
                let has = |f: &str| flags.split(' ').any(|x| x == f);
                serde_json::json!({"id": first + i, "content": t, "single_word": has("word"), "lstrip": has("lstrip"), "rstrip": has("rstrip"), "normalized": has("normalized"), "special": true})
            })
            .collect();
        let v = serde_json::json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null,
            "pre_tokenizer": serde_json::from_str::<serde_json::Value>(pre).unwrap(), "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
                "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges.iter().map(|(a, b)| format!("{a} {b}")).collect::<Vec<_>>()}});
        Tok::of(Tokenizer::from_bytes(v.to_string().as_bytes()).unwrap(), Path::new(".")).unwrap()
    }

    const LEVEL: &str = r#"{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}"#;
    const MARKS: [(&str, &str); 4] = [("<|start|>", ""), ("<|end|>", ""), ("<|cut|>", "rstrip"), ("|>x", "")];

    fn conversation(turns: usize) -> String {
        (0..turns)
            .map(|t| {
                format!(
                    "<|start|>user{}{}<|end|>{}",
                    ["\n", " ", ""][t % 3],
                    (0..60).map(|i| TEXTS[(t * 5 + i) % TEXTS.len()]).collect::<String>(),
                    ["\n", "", "  "][t % 3]
                )
            })
            .collect()
    }

    /// A conversation's prompt at every turn has the ids of its whole text, the turns before the last read from what was kept; cut anywhere else it has others.
    #[test]
    fn a_prompt_read_in_pieces_has_the_ids_of_its_whole_text() {
        let tok = bytes(LEVEL, &MARKS);
        for turns in 1..10 {
            let text = conversation(turns);
            assert_eq!(tok.encode_turns(&text, 0).unwrap(), tok.encode_with(&text, false).unwrap(), "{turns} turns");
            // (each turn's body once, and once more at every turn after it)
            let kept = tok.turns.kept.lock().unwrap();
            assert_eq!((kept.by.len(), kept.clock as usize), (turns, turns * (turns + 1) / 2));
        }
        let text = conversation(3);
        let words: Vec<usize> = text.match_indices(' ').map(|(i, _)| i + 1).chain([text.len()]).collect();
        assert_ne!(tok.encode_pieces_all(&text, &words).unwrap(), tok.encode_with(&text, false).unwrap());
    }

    /// A text is cut only after a token that nothing else can take a part of and that takes in no space.
    #[test]
    fn a_text_is_cut_only_after_a_token_found_wherever_it_stands() {
        let t = |s: &str| AddedToken::from(s, true).normalized(false);
        let after = |l: &[AddedToken]| cuts_after(l);
        assert_eq!(after(&[t("<|a|>"), t("<|b|>").rstrip(true), t("<|c|>").lstrip(true), t("<|d|>").normalized(true), t(" <e>"), t("f")]), ["<|a|>"]);
        // (one that a longer one holds, one whose beginning is another's end, and one that follows itself by its own end; not one whose end begins another)
        assert_eq!(after(&[t("<a>"), t("<a><b>")]), ["<a><b>"]);
        assert_eq!(after(&[t("|>x"), t("<|a|>")]), ["<|a|>"]);
        assert!(after(&[t("aba")]).is_empty());
        // (a neighbour that stands only by itself looks at the letter before it)
        assert_eq!(after(&[t("[end]"), t("end"), t("[w]").single_word(true)]), ["[end]"]);
        assert_eq!(after(&[t("[INST]"), t("stop"), t("[w]").single_word(true)]), ["[INST]"]);
        assert_eq!(after(&[t("[INST]"), t("stop")]), ["[INST]", "stop"]);
    }

    /// A tokenizer that marks a text's beginning alone has its texts read whole, and one that marks every piece has not.
    #[test]
    fn a_tokenizer_that_marks_a_texts_beginning_alone_reads_it_whole() {
        let metaspace = |scheme: &str| {
            format!(r#"{{"type":"Sequence","pretokenizers":[{{"type":"Metaspace","replacement":"▁","prepend_scheme":"{scheme}","split":true}}]}}"#)
        };
        // (letters and digits, which this model of bytes has as they are)
        let text = "<|start|>a1 a12 a123<|end|>".repeat(40).replace("a1 ", &"a1 b2 ".repeat(60));
        for (scheme, kept) in [("first", 0), ("always", 1), ("never", 1)] {
            let tok = bytes(&metaspace(scheme), &MARKS);
            assert_eq!(tok.encode_turns(&text, 0).unwrap(), tok.encode_with(&text, false).unwrap(), "{scheme}");
            assert_eq!(tok.turns.kept.lock().unwrap().by.len(), kept, "{scheme}");
        }
    }

    /// What one scope's requests left is not looked up for another's, and what is kept stays within its bound, the oldest used let go first.
    #[test]
    fn a_piece_is_kept_within_its_scope_and_the_bound() {
        let mut k = Kept::default();
        let most = 8 * (400 + ENTRY);
        let text = |i: usize| format!("{i:0200}");
        k.put((1, false), &text(0), &[7; 50], most);
        assert!(k.get((2, false), &text(0)).is_none() && k.get((1, true), &text(0)).is_none());
        for i in 1..20 {
            k.put((1, false), &text(i), &[i as u32; 50], most);
            assert_eq!(k.get((1, false), &text(0)).as_deref(), Some(&[7; 50][..]), "the first is looked up at each");
            assert!(k.bytes <= most && k.by.len() == k.used.len(), "{} bytes of {} pieces", k.bytes, k.by.len());
        }
        assert_eq!((k.by.len(), k.bytes), (8, most));
        assert!(k.get((1, false), &text(12)).is_none() && k.get((1, false), &text(13)).is_some());
        // (kept again as it is: no byte more; and a piece of more than a quarter of the bound not at all)
        k.put((1, false), &text(19), &[19; 50], most);
        k.put((1, false), &"x".repeat(most / 4), &[], most);
        assert_eq!((k.by.len(), k.bytes), (8, most));
    }
}
