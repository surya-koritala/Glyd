//! Constrained decoding: a grammar (a JSON schema, a regular expression, a Lark grammar, a choice among strings) that the reply must follow, enforced at sampling time by llguidance's token masks.
//!
//! One hook serves every family: `Params::constraint` names the grammar, `Sampler::new` takes a matcher of it, and the sampler takes the tokens the matcher does not allow out of each row of logits
//! before anything else looks at it (sampler.rs). The tokens are the tokenizer's, as bytes (`Tok::grammars`); the rows may be wider than the vocabulary (the padding is never allowed).

mod func;
pub use func::{write_call, write_value, FUNC_MAX_RULES};

use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use std::sync::{Arc, Mutex};
use toktrie::{SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenizerEnv};

/// What a reply must be.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Spec {
    /// Any JSON object (`response_format: json_object`).
    JsonObject,
    /// JSON that matches this schema, written as compact JSON text (`response_format: json_schema`, `guided_json`).
    JsonSchema(String),
    /// Text that matches this regular expression, whole (`guided_regex`).
    Regex(String),
    /// A Lark grammar, or llguidance's own grammar list in JSON (`guided_grammar`).
    Grammar(String),
    /// A GBNF grammar, llama.cpp's text form (`grammar`): compiled as the Lark grammar `gbnf_to_lark` makes of it, kept in the cache by its own text.
    Gbnf(String),
    /// One of these strings (`guided_choice`).
    Choice(Vec<String>),
}

/// The JSON a reply's schema holds made stricter, as vLLM's grammar options ask (`structured_outputs`): `compact`, no white space between the JSON's tokens
/// (`disable_any_whitespace`: llguidance's `whitespace_flexible` off, in the schema's `x-guidance`); `closed`, an object schema that lists its properties and says
/// nothing of others takes none (`disable_additional_properties`: `additionalProperties: false` put on each such schema, the nested ones too). The schema's text
/// back as compact JSON; an error in words where it is not JSON.
pub fn json_options(schema: &str, compact: bool, closed: bool) -> Result<String, String> {
    use serde_json::Value as J;
    /// The keywords whose value is an object of schemas, and those whose value is a schema or a list of schemas (where a nested schema can be).
    const MAPS: [&str; 6] = ["properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"];
    const SUBS: [&str; 16] = [
        "additionalProperties",
        "unevaluatedProperties",
        "propertyNames",
        "contains",
        "additionalItems",
        "unevaluatedItems",
        "not",
        "if",
        "then",
        "else",
        "contentSchema",
        "items",
        "prefixItems",
        "allOf",
        "anyOf",
        "oneOf",
    ];
    fn close(s: &mut J) {
        match s {
            J::Array(l) => l.iter_mut().for_each(close),
            J::Object(o) => {
                for k in MAPS {
                    if let Some(J::Object(m)) = o.get_mut(k) {
                        m.values_mut().for_each(close);
                    }
                }
                for k in SUBS {
                    if let Some(x) = o.get_mut(k) {
                        close(x);
                    }
                }
                let lists = ["properties", "patternProperties"].iter().any(|k| o.get(*k).is_some_and(J::is_object));
                if lists && !o.contains_key("additionalProperties") {
                    o.insert("additionalProperties".to_string(), J::Bool(false));
                }
            }
            _ => {}
        }
    }
    let mut s: J = serde_json::from_str(schema).map_err(|e| format!("the JSON schema: {e}"))?;
    if closed {
        close(&mut s);
    }
    if let (true, Some(o)) = (compact, s.as_object_mut()) {
        let x = o.entry("x-guidance").or_insert_with(|| J::Object(Default::default()));
        if let Some(x) = x.as_object_mut() {
            x.insert("whitespace_flexible".to_string(), J::Bool(false));
        }
    }
    Ok(s.to_string())
}

/// How the model's tokenizer tokenizes a text (no special tokens, no token added at the start): where the grammar forces some bytes, llguidance allows the tokens that tokenize them as the model does.
pub type Tokenize = Box<dyn Fn(&str) -> Option<Vec<u32>> + Send + Sync>;

/// The tokenizer as llguidance wants it: the trie of the tokens' bytes, and the tokenizer's own tokenization.
struct Env(TokTrie, Tokenize);

impl TokenizerEnv for Env {
    fn tok_trie(&self) -> &TokTrie {
        &self.0
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<u32> {
        // (bytes that are not text, or that the tokenizer cannot take: the longest tokens that fit)
        std::str::from_utf8(s).ok().and_then(|t| (self.1)(t)).unwrap_or_else(|| self.0.greedy_tokenize(s))
    }
}

/// The names the end token goes by, where the model's directory does not say which it is.
const END_NAMES: &[&str] =
    &["<|im_end|>", "<|end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "</s>", "<eos>", "<｜end▁of▁sentence｜>"];

/// What compiling a grammar needs of the model: its tokens and its end tokens. Made once, by `Tok::grammars`.
pub struct Grammars {
    factory: ParserFactory,
    ends: Vec<u32>,
    vocab: usize,
    /// Grammars compiled, by what asked for them (a client sends one schema again and again): the last `KEPT`, a grammar that could not be compiled with the
    /// reason, so that it is refused again without a compile.
    kept: Mutex<Vec<(Spec, Result<Arc<Constraint>, String>)>>,
    /// Grammars compiled here, those that failed among them (`compiled`).
    compiles: std::sync::atomic::AtomicU64,
}

/// The grammars compiled in this process, those of them that failed, and those found in a cache (compiled or failed) and not compiled again (`counts`).
static COMPILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FOUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// (compiled, failed, found): the grammars compiled in this process, the failures among them, and those found in a cache and not compiled again (/metrics).
pub fn counts() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (COMPILED.load(Relaxed), FAILED.load(Relaxed), FOUND.load(Relaxed))
}

/// How many compiled grammars are kept.
const KEPT: usize = 32;

impl Grammars {
    /// `bytes`: every token's bytes, special tokens marked (tok.rs); `ends`: the model's end tokens, or none (a token named like one is then taken); `vocab`: the width of a row of logits.
    pub fn new(bytes: Vec<Vec<u8>>, ends: &[u32], vocab: usize) -> Result<Grammars, String> {
        Grammars::with_tokenizer(bytes, ends, vocab, Box::new(|_| None))
    }

    /// `new`, with the model's own tokenization of a text (`Tokenize`).
    pub fn with_tokenizer(mut bytes: Vec<Vec<u8>>, ends: &[u32], vocab: usize, tokenize: Tokenize) -> Result<Grammars, String> {
        bytes.resize(vocab.max(bytes.len()), Vec::new());
        let mut ends: Vec<u32> = ends.iter().copied().filter(|&e| (e as usize) < bytes.len()).collect();
        if ends.is_empty() {
            let name = |b: &Vec<u8>| b.first() == Some(&TokTrie::SPECIAL_TOKEN_MARKER) && END_NAMES.iter().any(|n| b[1..] == *n.as_bytes());
            ends.extend(END_NAMES.iter().filter_map(|n| bytes.iter().position(|b| name(b) && b[1..] == *n.as_bytes()).map(|i| i as u32)).take(1));
        }
        let Some(&first) = ends.first() else { return Err("constrained decoding needs the model's end token, and its directory names none".to_string()) };
        let info = TokRxInfo::new(bytes.len() as u32, first);
        let trie = TokTrie::from(&info, &bytes).with_eos_tokens(&ends);
        let env: TokEnv = Arc::new(Env(trie, tokenize));
        let factory = ParserFactory::new_simple(&env).map_err(|e| e.to_string())?;
        Ok(Grammars { factory, ends, vocab: bytes.len(), kept: Mutex::new(Vec::new()), compiles: Default::default() })
    }

    /// The grammar of a reply's tool calls in auto mode (`Calls`): `lark`, one call's block after its opening mark (`auto_grammar`), held from `open` to `close`; the
    /// special tokens the marks name (`ids`, `tools::Marks`) are found by their ids.
    pub fn calls(&self, lark: &str, open: &str, close: &str, ids: &[(String, u32)]) -> Result<Calls, String> {
        let mut c = self.calls_with(self.compile(&Spec::Grammar(lark.to_string()))?, Vec::new(), Vec::new(), ids.to_vec());
        (c.open, c.close) = (c.mark(open), c.mark(close));
        Ok(c)
    }

    /// `calls` of a grammar that is compiled and marks that are bytes already (`Calls::mark`), as a front that renders for this engine sends them.
    pub fn calls_with(&self, grammar: Arc<Constraint>, open: Vec<u8>, close: Vec<u8>, ids: Vec<(String, u32)>) -> Calls {
        Calls { grammar, open, close, env: self.factory.tok_env().clone(), think: None, started: false, first: None, ids }
    }

    /// The grammar `spec` compiled; an error in words where it cannot be (a schema with a feature llguidance does not do, a regular expression that does not parse).
    /// A grammar asked for again is found in the cache, compiled or failed, and is not compiled again.
    pub fn compile(&self, spec: &Spec) -> Result<Arc<Constraint>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some((_, c)) = self.kept.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(s, _)| s == spec) {
            FOUND.fetch_add(1, Relaxed);
            return c.clone();
        }
        let c = self.compile_new(spec);
        COMPILED.fetch_add(1, Relaxed);
        self.compiles.fetch_add(1, Relaxed);
        if c.is_err() {
            FAILED.fetch_add(1, Relaxed);
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() >= KEPT {
            drop(kept.remove(0));
        }
        kept.push((spec.clone(), c.clone()));
        c
    }

    /// How many grammars this has compiled (a grammar found in its cache, compiled or failed, is not compiled again).
    pub fn compiled(&self) -> u64 {
        self.compiles.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn compile_new(&self, spec: &Spec) -> Result<Arc<Constraint>, String> {
        let top = match spec {
            Spec::JsonObject => TopLevelGrammar::from_json_schema(serde_json::json!({"type": "object"})),
            Spec::JsonSchema(s) => TopLevelGrammar::from_json_schema(serde_json::from_str(s).map_err(|e| format!("the JSON schema: {e}"))?),
            Spec::Regex(r) => TopLevelGrammar::from_regex(r),
            Spec::Grammar(g) => TopLevelGrammar::from_lark_or_grammar_list(g).map_err(|e| e.to_string())?,
            Spec::Gbnf(g) => TopLevelGrammar::from_lark(gbnf_to_lark(g)?),
            Spec::Choice(c) => {
                if c.is_empty() {
                    return Err("guided_choice: no choices".to_string());
                }
                TopLevelGrammar::from_lark(format!("start: {}", c.iter().map(|s| lark_str(s)).collect::<Vec<_>>().join(" | ")))
            }
        };
        let mut m = Matcher::new(self.factory.create_parser(top));
        if let Some(e) = m.get_error() {
            return Err(e);
        }
        // (the grammar's first mask is made here: a grammar that has no token to begin with is no grammar for this model)
        if let Err(e) = m.compute_mask() {
            return Err(e.to_string());
        }
        m.reset().map_err(|e| e.to_string())?;
        Ok(Arc::new(Constraint { matcher: Mutex::new(m), ends: self.ends.clone(), vocab: self.vocab, spec: spec.clone() }))
    }
}

/// A compiled grammar: what a request holds, and what each of its sequences takes a matcher of.
pub struct Constraint {
    matcher: Mutex<Matcher>,
    ends: Vec<u32>,
    vocab: usize,
    /// What it was compiled from: what an engine that runs the reply elsewhere compiles again (src/server/tokens.rs).
    spec: Spec,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Constraint(vocab {})", self.vocab)
    }
}

impl Constraint {
    /// What it was compiled from.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// A matcher at the start of the grammar, independent of the others; a worker makes it, and the first mask, at once (the prompt's prefill runs meanwhile).
    pub fn start(self: &Arc<Self>) -> Gram {
        self.start_with(Vec::new())
    }

    /// `start`, the grammar having taken `toks` first (the text after a call's opening mark in the token that wrote the mark: `Calls`).
    pub fn start_with(self: &Arc<Self>, toks: Vec<u32>) -> Gram {
        let mut g = Gram {
            m: None,
            cell: None,
            lent: None,
            current: None,
            ends: self.ends.clone(),
            vocab: self.vocab,
            masks: 0,
            of: self.clone(),
            taken: toks.clone(),
        };
        g.hand_over(Src::Start(self.clone()), toks);
        g
    }
}

/// A reply's tool calls held to their grammar and nothing else of it (auto mode, #560; vLLM's structural tags, llama.cpp's lazy grammar): its free text is not masked; the
/// grammar starts after a call's opening mark (`open`, the bytes the model writes: `mark`) and is let go after its closing mark (`close`), and starts again at the next opening
/// (parallel calls). Masks are made for the rows inside a call alone, on the mask threads. A thinking (`think`: its marks) is not looked at for calls. A mark that is a special
/// token of the model's (`ids`) is found by its id: as the token's own bytes, which no text has.
#[derive(Clone)]
pub struct Calls {
    pub grammar: Arc<Constraint>,
    pub open: Vec<u8>,
    pub close: Vec<u8>,
    /// The model's tokens as bytes, and its tokenization (the text after an opening mark in the token that ended it is given to the grammar as tokens).
    env: TokEnv,
    /// The marks of the thinking, and whether the reply begins inside it (`with_thinking`).
    pub think: Option<(Vec<u8>, Vec<u8>, bool)>,
    /// The reply begins inside a call (a forced call whose opening the prompt holds): its grammar is held from the first token, and let go after its close.
    pub started: bool,
    /// The grammar of that first call, where it is not `grammar` (it goes on from the opening the prompt holds; a call the model opens after it is held by `grammar`,
    /// from its opening mark as any).
    pub first: Option<Arc<Constraint>>,
    /// The special tokens the marks name, each name with its id (`tools::Marks`).
    ids: Vec<(String, u32)>,
}

impl std::fmt::Debug for Calls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Calls({:?} .. {:?})", String::from_utf8_lossy(&self.open), String::from_utf8_lossy(&self.close))
    }
}

/// The bytes a special token read by its id stands for in the bytes the sampler looks for marks in (`Calls::bytes`): toktrie's marker, which begins no text, and the id.
fn by_id(id: u32) -> Vec<u8> {
    let mut b = vec![TokTrie::SPECIAL_TOKEN_MARKER];
    b.extend_from_slice(format!("[{id}]").as_bytes());
    b
}

impl Calls {
    /// The special tokens the marks name, each name with its id.
    pub fn ids(&self) -> &[(String, u32)] {
        &self.ids
    }

    /// A token's text, a special token's too; a mark's special token (`ids`) as its id (`by_id`).
    pub fn bytes(&self, tok: u32) -> Vec<u8> {
        match self.ids.iter().find(|x| x.1 == tok) {
            Some(_) => by_id(tok),
            None => self.env.tok_trie().decode_ext(&[tok], true),
        }
    }

    /// A mark as the bytes the sampler finds it by (`bytes`): its text, each special token of `ids` it names as that token's id.
    pub fn mark(&self, text: &str) -> Vec<u8> {
        let (mut out, mut rest) = (Vec::new(), text);
        'next: while let Some(c) = rest.chars().next() {
            for (n, id) in &self.ids {
                if let Some(r) = rest.strip_prefix(n.as_str()) {
                    out.extend(by_id(*id));
                    rest = r;
                    continue 'next;
                }
            }
            out.extend_from_slice(&rest.as_bytes()[..c.len_utf8()]);
            rest = &rest[c.len_utf8()..];
        }
        out
    }

    /// Text as the model's tokens.
    pub fn tokens(&self, text: &[u8]) -> Vec<u32> {
        self.env.tokenize_bytes(text)
    }
}

/// Where a worker's matcher comes from: a sequence's, or a new one of a grammar.
enum Src {
    Matcher(Matcher),
    Start(Arc<Constraint>),
}

/// A matcher with the token it is to take, where its next mask goes, and what the mask is made of.
struct Job {
    m: Src,
    toks: Vec<u32>,
    out: Arc<MaskCell>,
    ends: Vec<u32>,
    vocab: usize,
}

/// The masks behind tokens that may follow, a draft head's guesses (`Gram::ahead`): the matcher (or the job before this one, which leaves it), the tokens, where the mask behind each of them goes, and where
/// the matcher goes back to, as it was.
struct Ahead {
    m: Result<Matcher, Arc<MaskCell>>,
    toks: Vec<u32>,
    outs: Vec<Arc<MaskCell>>,
    back: Arc<MaskCell>,
    ends: Vec<u32>,
    vocab: usize,
}

impl Ahead {
    /// The masks made one after another, up to a token that the grammar bars, or that ends the reply: nothing behind that one is taken, and the cells left are finished empty. A matcher that did not
    /// outlive it is not given back (`Gram::settle` makes it anew).
    fn run(self) {
        let Ahead { m, toks, outs, back, ends, vocab } = self;
        let mut back = Leave(back, false);
        let mut outs = outs.into_iter().map(|o| Leave(o, false)).collect::<Vec<_>>().into_iter();
        // (the job before this one was sent before it: another worker has it in hand, or is done with it)
        let m = match m {
            Ok(m) => Some(m),
            Err(cell) => {
                let mut st = cell.wait();
                st.m.take()
            }
        };
        let Some(mut m) = m else { return };
        let known = m.tok_env().map_or(0, |e| e.tok_trie().vocab_size());
        let mut took = 0;
        for (&t, mut out) in toks.iter().zip(&mut outs) {
            if ends.contains(&t) || t as usize >= known || m.try_consume_tokens(&[t]).ok() != Some(1) {
                break;
            }
            took += 1;
            let made = if m.is_stopped() { None } else { m.compute_mask().ok() };
            out.1 = true;
            out.0.finish(None, Some(Arc::new(finish_mask(made, &ends, vocab))));
        }
        // (whoever waits for one of the others is let go before the matcher is ready again)
        drop(outs);
        if m.rollback(took).is_ok() && !m.is_error() {
            back.1 = true;
            back.0.finish(Some(m), None);
        }
    }
}

/// What a worker is given.
enum Work {
    Next(Job),
    Ahead(Ahead),
}

/// What a worker leaves for a sequence: the matcher back and the mask of the tokens that may follow it. `mask` is None, and `m` too, where the worker died.
struct CellState {
    done: bool,
    m: Option<Matcher>,
    mask: Option<Arc<SimpleVob>>,
}

/// Where a worker leaves what it made, for the sequence (its matcher, `Gram::settle`) and for the engine, which may put the mask on the GPU before the step's top-k (`MaskHandle::words`) while the matcher stays.
pub struct MaskCell {
    st: Mutex<CellState>,
    cv: std::sync::Condvar,
}

impl MaskCell {
    fn new() -> Arc<MaskCell> {
        Arc::new(MaskCell { st: Mutex::new(CellState { done: false, m: None, mask: None }), cv: std::sync::Condvar::new() })
    }

    fn finish(&self, m: Option<Matcher>, mask: Option<Arc<SimpleVob>>) {
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        st.m = m;
        st.mask = mask;
        st.done = true;
        self.cv.notify_all();
    }

    fn wait(&self) -> std::sync::MutexGuard<'_, CellState> {
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        while !st.done {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st
    }
}

/// A job's cell, finished empty if the worker dies with the job in hand (a waiting engine or sequence is then let go).
struct Leave(Arc<MaskCell>, bool);

impl Drop for Leave {
    fn drop(&mut self) {
        if !self.1 {
            self.0.finish(None, None);
        }
    }
}

/// The mask of the next step as an engine takes it: the tokens a sequence's grammar allows, for the GPU to put on the row before its top-k (`words`: a word of 32 tokens' bits, as the kernel reads them).
#[derive(Clone)]
pub enum MaskHandle {
    Pending(Arc<MaskCell>),
    Ready(Arc<SimpleVob>),
}

impl MaskHandle {
    /// The mask, waiting for the worker that makes it (it works beside the step: the wait is for what the GPU has not done yet); None where the worker died.
    pub fn words(&self) -> Option<Arc<SimpleVob>> {
        match self {
            MaskHandle::Ready(m) => Some(m.clone()),
            MaskHandle::Pending(c) => c.wait().mask.clone(),
        }
    }
}

/// The mask a grammar gives to a row, with the end tokens where the grammar is whole (and they alone where nothing more can follow, or where the matcher cannot say: the reply then ends and does not go on past the grammar).
fn finish_mask(made: Option<SimpleVob>, ends: &[u32], vocab: usize) -> SimpleVob {
    let mut mask = made.clone().unwrap_or_else(|| SimpleVob::alloc(vocab));
    if made.is_none() || ends.iter().any(|&e| mask.is_allowed(e)) {
        for &e in ends {
            if (e as usize) < mask.len() {
                mask.allow_token(e);
            }
        }
    }
    mask
}

/// How many threads make masks. A mask costs some 50 us and now and then a millisecond or more: they are made beside the GPU's step, not after it, so that a slow one does not hold the others up.
const WORKERS: usize = 4;

fn workers() -> &'static std::sync::mpsc::Sender<Work> {
    static POOL: std::sync::OnceLock<std::sync::mpsc::Sender<Work>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Work>();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..WORKERS {
            let rx = rx.clone();
            let _ = std::thread::Builder::new().name(format!("glyd-mask-{i}")).spawn(move || loop {
                let job = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                let Job { m, toks, out, ends, vocab } = match job {
                    Ok(Work::Next(j)) => j,
                    Ok(Work::Ahead(a)) => {
                        a.run();
                        continue;
                    }
                    Err(_) => return,
                };
                let mut leave = Leave(out, false);
                let mut m = match m {
                    Src::Matcher(m) => m,
                    Src::Start(c) => c.matcher.lock().unwrap_or_else(|e| e.into_inner()).deep_clone(),
                };
                for t in toks {
                    let _ = m.consume_token(t);
                }
                let made = if m.is_stopped() { None } else { m.compute_mask().ok() };
                leave.1 = true;
                leave.0.finish(Some(m), Some(Arc::new(finish_mask(made, &ends, vocab))));
            });
        }
        tx
    })
}

/// A sequence's place in its grammar: its matcher, which is with a worker (taking the token chosen and making the next mask) between a token and the next step's draw.
pub struct Gram {
    m: Option<Matcher>,
    /// What the worker is making (or has made) for the step to come.
    cell: Option<Arc<MaskCell>>,
    /// Where the matcher comes back from a worker that makes the masks behind guesses (`ahead`).
    lent: Option<Arc<MaskCell>>,
    /// The mask of the step in hand (a draw from the GPU's candidates may find it too narrow and ask again with the whole row's).
    current: Option<Arc<SimpleVob>>,
    ends: Vec<u32>,
    vocab: usize,
    /// Masks made so far.
    masks: u64,
    /// The grammar, and the tokens it has taken.
    of: Arc<Constraint>,
    taken: Vec<u32>,
}

impl Gram {
    /// Sends the matcher to a worker with the token it takes (if any); the mask it makes is then in the cell, when `settle` has the matcher back. Where no worker can be had the matcher stays and the mask is made at the draw.
    fn hand_over(&mut self, m: Src, toks: Vec<u32>) {
        let out = MaskCell::new();
        if workers().send(Work::Next(Job { m, toks, out: out.clone(), ends: self.ends.clone(), vocab: self.vocab })).is_ok() {
            self.cell = Some(out);
        }
    }

    /// The matcher and the mask back from the worker, if they are out (a worker that died took the matcher: the grammar is then lost, and the reply ends).
    fn settle(&mut self) {
        let lent = self.lent.take();
        if let Some(cell) = self.cell.take() {
            let mut st = cell.wait();
            // (a matcher lent since then is that worker's to take from here, and comes back from there)
            if lent.is_none() {
                self.m = st.m.take();
            }
            if self.current.is_none() {
                self.current = st.mask.clone();
            }
        }
        if let Some(back) = lent {
            self.m = back.wait().m.take().or_else(|| Some(self.anew()));
        }
    }

    /// The matcher as the tokens taken leave it, made from the grammar's own.
    fn anew(&self) -> Matcher {
        let mut m = self.of.matcher.lock().unwrap_or_else(|e| e.into_inner()).deep_clone();
        for &t in &self.taken {
            let _ = m.consume_token(t);
        }
        m
    }

    /// The mask of the next step for an engine to put on the GPU's row (None: the grammar has none to give, as where it has just taken a token and no worker is making the next).
    pub fn handle(&self) -> Option<MaskHandle> {
        match (&self.current, &self.cell) {
            (Some(m), _) => Some(MaskHandle::Ready(m.clone())),
            (None, Some(c)) => Some(MaskHandle::Pending(c.clone())),
            _ => None,
        }
    }

    /// The masks of the steps behind each of `toks`, tokens that may follow the ones so far (a draft head's guesses, not chosen yet), made by a worker one after another; the matcher then stands where it
    /// stood. Behind a token that the grammar bars, and behind an end token, there is nothing to choose: a mask of the end tokens alone. None at all where no worker can be had.
    pub fn ahead(&mut self, toks: &[u32]) -> Vec<MaskHandle> {
        if toks.is_empty() {
            return Vec::new();
        }
        if self.lent.is_some() {
            self.settle();
        }
        // (a matcher still at the next step's mask is not waited for here: the worker that takes this job has it from there)
        let m = match (self.m.take(), &self.cell) {
            (Some(m), _) => Ok(m),
            (None, Some(cell)) => Err(cell.clone()),
            (None, None) => return Vec::new(),
        };
        let (outs, back): (Vec<_>, _) = (toks.iter().map(|_| MaskCell::new()).collect(), MaskCell::new());
        let job = Ahead { m, toks: toks.to_vec(), outs: outs.clone(), back: back.clone(), ends: self.ends.clone(), vocab: self.vocab };
        if let Err(e) = workers().send(Work::Ahead(job)) {
            if let Work::Ahead(Ahead { m: Ok(m), .. }) = e.0 {
                self.m = Some(m);
            }
            return Vec::new();
        }
        self.masks += toks.len() as u64;
        self.lent = Some(back);
        outs.into_iter().map(MaskHandle::Pending).collect()
    }

    /// The tokens that may be chosen next. Where the grammar is complete the end tokens may be chosen (and where nothing more can follow, they alone); where it has gone wrong (the matcher cannot say)
    /// they alone, so that the reply ends and does not go on past the grammar.
    pub fn mask(&mut self) -> SimpleVob {
        if let Some(m) = &self.current {
            return (**m).clone();
        }
        self.masks += 1;
        self.settle();
        let mask = match self.current.clone() {
            Some(m) => m,
            None => {
                let made = self.m.as_mut().and_then(|m| if m.is_stopped() { None } else { m.compute_mask().ok() });
                let m = Arc::new(finish_mask(made, &self.ends, self.vocab));
                self.current = Some(m.clone());
                m
            }
        };
        (*mask).clone()
    }

    /// The tokens that may be chosen next, a flag for each of the row's `vocab`.
    pub fn allowed(&mut self) -> Vec<bool> {
        let mask = self.mask();
        (0..self.vocab).map(|i| mask.is_allowed(i as u32)).collect()
    }

    /// Takes the logits of the tokens the grammar does not allow out of `logits` (negative infinity).
    pub fn apply(&mut self, logits: &mut [f32]) {
        let mask = self.mask();
        let words = mask.as_slice();
        for (i, chunk) in logits.chunks_mut(32).enumerate() {
            let w = words.get(i).copied().unwrap_or(0);
            if w == u32::MAX {
                continue;
            }
            if w == 0 || i * 32 >= mask.len() {
                chunk.fill(f32::NEG_INFINITY);
                continue;
            }
            for (b, x) in chunk.iter_mut().enumerate() {
                if (w >> b) & 1 == 0 || i * 32 + b >= mask.len() {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// The token chosen, which the grammar then holds (an end token is not part of it); the next mask is made while the step that follows runs.
    pub fn consume(&mut self, tok: u32) {
        if self.ends.contains(&tok) {
            return;
        }
        self.settle();
        self.current = None;
        self.taken.push(tok);
        if let Some(m) = self.m.take() {
            self.hand_over(Src::Matcher(m), vec![tok]);
        }
    }

    /// Whether the text so far is a whole of the grammar.
    pub fn accepting(&mut self) -> bool {
        self.settle();
        self.m.as_mut().is_some_and(|m| m.is_accepting().unwrap_or(false))
    }

    /// The end tokens.
    pub fn ends(&self) -> &[u32] {
        &self.ends
    }

    /// The tokens a mask has (its length: the tokenizer's, or the row's where that is wider).
    pub fn width(&self) -> usize {
        self.vocab
    }

    /// Masks made.
    pub fn masks(&self) -> u64 {
        self.masks
    }
}

/// A string as a Lark literal.
pub fn lark_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// `text` as a Lark regex matches it, between the regex's slashes: the characters that mean something there escaped (not `<` and `>`, whose escapes are the
/// word boundaries of the regex syntax).
fn rx_lit(text: &str) -> String {
    let mut o = String::with_capacity(text.len() + 4);
    for c in text.chars() {
        match c {
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$' | '/' => {
                o.push('\\');
                o.push(c);
            }
            '\n' => o.push_str("\\n"),
            c => o.push(c),
        }
    }
    o
}

/// The JSON schema of a tool's parameters (an object with any properties where the tool names none).
fn parameters_of(tool: &glyd_gpu::json::Value) -> String {
    tool.get("function")
        .and_then(|f| f.get("parameters"))
        .filter(|p| matches!(p, glyd_gpu::json::Value::Object(_)))
        .map_or_else(|| "{\"type\":\"object\"}".to_string(), glyd_gpu::json::to_compact)
}

fn name_of(tool: &glyd_gpu::json::Value) -> Option<&str> {
    tool.get("function").and_then(|f| f.get("name")).and_then(glyd_gpu::json::Value::as_str)
}

/// JSON's word for the type of a value of `schema` (a schema's compact text): an integer is a `number`; a schema with no type of its own an `object`.
fn json_type(schema: &str) -> &'static str {
    let ty = glyd_gpu::json::parse(schema).ok().and_then(|v| v.get("type").and_then(glyd_gpu::json::Value::as_str).map(str::to_string)).unwrap_or_default();
    match ty.as_str() {
        "integer" | "number" => "number",
        "boolean" => "boolean",
        "array" => "array",
        "null" => "null",
        "string" => "string",
        _ => "object",
    }
}

/// A piece of a call as its grammar writes it (`call_grammar`): text, white space (any, none among it), or a rule.
#[derive(Clone, Debug)]
enum Piece {
    Text(String),
    Ws,
    Rule(String),
}

/// A parameter of a tool as a call's grammar writes it in a markup of parameters (`table_grammar`): its key, whether its value is text (`tools::is_text`), its schema's
/// compact text, the values a text value is limited to (an `enum`'s, a `const`), and whether the schema's `required` names it.
struct Param {
    key: String,
    text: bool,
    schema: String,
    values: Option<Vec<String>>,
    required: bool,
}

/// A call's parameters, each a Lark sequence with whether it is required, as the arguments' rule: in the order the schema lists them, each required one there and each
/// other there or not, none twice, as the JSON grammar holds an object of the schema (`""` where there are none).
fn in_order(params: &[(String, bool)]) -> String {
    if params.is_empty() {
        return "\"\"".to_string();
    }
    params.iter().map(|(p, required)| format!("({p}){}", if *required { "" } else { "?" })).collect::<Vec<_>>().join(" ")
}

/// A call's pieces less the text `written` (what the prompt already holds of it): the text it begins with taken off, white space where it has some; None where the call does not
/// begin with it (it runs into a rule, or the text differs).
fn less(pieces: &[Piece], written: &str) -> Option<Vec<Piece>> {
    let (mut rest, mut i) = (written, 0);
    let mut out = Vec::new();
    while !rest.is_empty() {
        match pieces.get(i)? {
            Piece::Text(t) if rest.starts_with(t.as_str()) => rest = &rest[t.len()..],
            Piece::Text(t) if t.starts_with(rest) => {
                out.push(Piece::Text(t[rest.len()..].to_string()));
                rest = "";
            }
            Piece::Ws => {
                rest = rest.trim_start_matches(['\n', ' ']);
                if rest.is_empty() {
                    out.push(Piece::Ws);
                }
            }
            _ => return None,
        }
        i += 1;
    }
    out.extend(pieces[i..].iter().cloned());
    Some(out)
}

/// How a call's grammar holds the call beside its markup and its function: the special tokens the marks name (`ids`: each name with its id, the longest name first,
/// `tools::Marks`) as their tokens (`<[id]>`), not as text; and whether the arguments are free (`free`: any keys and values the markup can hold, the call's envelope alone,
/// but a tool's that says `"strict": true`, which follow its schema: `--tool-strict function`), else every tool's follow its schema.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hold<'a> {
    pub ids: &'a [(String, u32)],
    pub free: bool,
}

/// `text` as a Lark sequence: its text as literals, each special token of `ids` it names as that token by its id (llguidance's `<[ID]>`), which no text matches.
fn lark_lit(text: &str, ids: &[(String, u32)]) -> String {
    if ids.is_empty() {
        return lark_str(text);
    }
    let (mut out, mut plain, mut rest) = (Vec::new(), String::new(), text);
    'next: while let Some(c) = rest.chars().next() {
        for (n, id) in ids {
            if let Some(r) = rest.strip_prefix(n.as_str()) {
                if !plain.is_empty() {
                    out.push(lark_str(&std::mem::take(&mut plain)));
                }
                out.push(format!("<[{id}]>"));
                rest = r;
                continue 'next;
            }
        }
        plain.push(c);
        rest = &rest[c.len_utf8()..];
    }
    if !plain.is_empty() || out.is_empty() {
        out.push(lark_str(&plain));
    }
    out.join(" ")
}

/// Where the first special token of `ids` is in `text` (None: it names none).
fn first_special(text: &str, ids: &[(String, u32)]) -> Option<usize> {
    ids.iter().filter_map(|(n, _)| text.find(n.as_str())).min()
}

/// Pieces as a Lark sequence (the texts next to each other as one literal, its special tokens as tokens: `lark_lit`; `""` where there are none).
fn lark_of(pieces: &[Piece], ids: &[(String, u32)]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut text = String::new();
    for p in pieces {
        if let Piece::Text(t) = p {
            text.push_str(t);
            continue;
        }
        if !text.is_empty() {
            out.push(lark_lit(&std::mem::take(&mut text), ids));
        }
        out.push(match p {
            Piece::Ws => "ws".to_string(),
            Piece::Rule(r) => r.clone(),
            Piece::Text(_) => unreachable!(),
        });
    }
    if !text.is_empty() {
        out.push(lark_lit(&text, ids));
    }
    if out.is_empty() {
        "\"\"".to_string()
    } else {
        out.join(" ")
    }
}

/// The Lark grammar of a call in the markup of `row`, from where `written` leaves it inside the call's block (`written`: the text after the block's opening mark that the prompt
/// already holds: a forced call's opening, `Row::forced`, less the mark; none for a call the model opens itself). Each shape: a JSON object whose arguments are JSON of the tool's
/// schema; functions of parameters and keys and values, each parameter written with the row's marks, its value text where the reader takes it as text (`tools::is_text`: up to its
/// closing mark, a lazy rule, since a lexeme of any characters would take the rest of the call too; one of its values where an `enum` or a `const` limits it) and JSON of the
/// property's schema else, the tool's parameters in the order its schema lists them, each that its `required` names there and none twice (`in_order`: what the JSON
/// grammar holds of an object); a block of the reply's calls together has one or more. `named`: the function, where the call is of one
/// (else the reply names it, among `tools`). None where the tool is not among them, or `written` is not how the row's call begins. A function with its arguments in a syntax
/// of the family's own (`Shape::Func`, Gemma 4's) has its grammar written from the tool's schema in that syntax (constrain/func.rs): None too where the schema cannot be
/// written there (`try_auto_grammar` and `try_forced_grammar` say why).
pub fn call_grammar(tools: &[glyd_gpu::json::Value], named: Option<&str>, row: &crate::tools::Row, written: &str) -> Option<String> {
    grammar_of(tools, named, row, written, false, Hold::default()).ok().flatten()
}

/// The grammar of a call the model opens itself, from its block's opening mark on (auto mode, `Calls`): `call_grammar` with any white space first, in the place of what the
/// template writes there (the token that ends the mark may hold some of it).
pub fn auto_grammar(tools: &[glyd_gpu::json::Value], row: &crate::tools::Row) -> Option<String> {
    auto_grammar_with(tools, row, Hold::default())
}

/// `auto_grammar`, the marks that are special tokens written as `hold` says.
pub fn auto_grammar_with(tools: &[glyd_gpu::json::Value], row: &crate::tools::Row, hold: Hold) -> Option<String> {
    try_auto_grammar(tools, row, hold).ok().flatten()
}

/// `auto_grammar_with`, and why there is none where a tool's schema cannot be written in the row's markup (a family whose calls are not JSON, `Shape::Func`): an error in
/// words, for the request to be refused with, since its calls would else be held to less than their schema.
pub fn try_auto_grammar(tools: &[glyd_gpu::json::Value], row: &crate::tools::Row, hold: Hold) -> Result<Option<String>, String> {
    grammar_of(tools, None, row, "", true, hold)
}

/// `forced_grammar_with`, and why there is none where a tool's schema cannot be written in the row's markup (`try_auto_grammar`).
pub fn try_forced_grammar(
    tools: &[glyd_gpu::json::Value],
    named: Option<&str>,
    row: &crate::tools::Row,
    opening: &str,
    hold: Hold,
) -> Result<Option<String>, String> {
    match opening.strip_prefix(&format!("{}{}", row.gap, row.call.start())) {
        Some(written) => grammar_of(tools, named, row, written, false, hold),
        None => Ok(None),
    }
}

fn grammar_of(
    tools: &[glyd_gpu::json::Value],
    named: Option<&str>,
    row: &crate::tools::Row,
    written: &str,
    auto: bool,
    hold: Hold,
) -> Result<Option<String>, String> {
    use glyd_gpu::json::Value;
    let crate::tools::Shape::Func { close, lead, quote, .. } = &row.call else { return Ok(table_grammar(tools, named, row, written, auto, hold)) };
    let pick: Vec<&Value> = match named {
        Some(n) => tools.iter().filter(|t| name_of(t) == Some(n)).take(1).collect(),
        None => tools.iter().collect(),
    };
    if pick.is_empty() {
        return Ok(None);
    }
    // (a tool whose arguments follow its schema: all of them, else those that say `"strict": true`)
    let pinned = |t: &Value| !hold.free || t.get("function").and_then(|f| f.get("strict")).and_then(Value::as_bool) == Some(true);
    func::grammar(&pick, (close, lead, quote), written, auto, hold, &pinned)
}

/// `grammar_of` for the rows of the table whose calls are JSON, functions of parameters, or keys and values.
fn table_grammar(tools: &[glyd_gpu::json::Value], named: Option<&str>, row: &crate::tools::Row, written: &str, auto: bool, hold: Hold) -> Option<String> {
    use crate::chat::py_dumps;
    use crate::tools::{Shape, Typing};
    use glyd_gpu::json::Value;
    use Piece::{Rule, Text, Ws};
    let ids = hold.ids;
    let lit = |t: &str| lark_lit(t, ids);
    let pick: Vec<&Value> = match named {
        Some(n) => vec![tools.iter().find(|t| name_of(t) == Some(n))?],
        None => tools.iter().collect(),
    };
    if pick.is_empty() {
        return None;
    }
    // (a tool's parameters in the order its schema lists them, none twice: each name, whether its value is text (the reader's rule: `tools::is_text`), its schema, the
    // values a text parameter is limited to by an `enum` or a `const`, as the text the reader takes (a string's characters, any other value's JSON), and whether the
    // schema's `required` names it; then each key `required` names that the schema does not list, of any value: text, as the reader reads a key it has no schema of)
    let props = |t: &Value| -> Vec<Param> {
        let params = t.get("function").and_then(|f| f.get("parameters"));
        let required: Vec<&str> = match params.and_then(|p| p.get("required")) {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        let mut out: Vec<Param> = Vec::new();
        if let Some(Value::Object(o)) = params.and_then(|p| p.get("properties")) {
            for (k, p) in o.iter() {
                if out.iter().any(|q| q.key == *k) {
                    continue;
                }
                let as_text = |v: &Value| v.as_str().map_or_else(|| glyd_gpu::json::to_compact(v), str::to_string);
                let values = match (p.get("enum"), p.get("const")) {
                    (Some(Value::Array(vs)), _) if !vs.is_empty() => Some(vs.iter().map(as_text).collect()),
                    (_, Some(c)) => Some(vec![as_text(c)]),
                    _ => None,
                };
                let required = required.contains(&k.as_str());
                out.push(Param { key: k.clone(), text: crate::tools::is_text(p), schema: glyd_gpu::json::to_compact(p), values, required });
            }
        }
        for k in required {
            if !out.iter().any(|q| q.key == k) {
                out.push(Param { key: k.to_string(), text: true, schema: "{}".to_string(), values: None, required: true });
            }
        }
        out
    };
    // (a text value limited to its values, each one a literal)
    let one_of = |values: &[String]| format!("({})", values.iter().map(|v| lark_str(v)).collect::<Vec<_>>().join(" | "));
    // (the lazy rules of text values, one for each text that ends them and what the text may hold: the end of the value and what the template writes after it (the row's
    // `sep`, a new line or nothing), which a token may run past; where that end has a special token, the value is any text and the special token ends it, since no text has
    // the token: the text before the token is the value's too, and the special token and the rest are written as they are)
    let sep = row.sep.as_str();
    let stops: std::cell::RefCell<Vec<(String, String)>> = Default::default();
    let any_text = std::cell::Cell::new(false);
    let text_rule = |stop: String, body: &str| -> String {
        if let Some(i) = first_special(&stop, ids) {
            any_text.set(true);
            return format!("anytext {}", lark_lit(&stop[i..], ids));
        }
        let mut stops = stops.borrow_mut();
        let i = stops.iter().position(|(s, b)| *s == stop && b == body).unwrap_or_else(|| {
            stops.push((stop, body.to_string()));
            stops.len() - 1
        });
        format!("text{i}")
    };
    // (what a text value may hold, #1010: none of the marks the reader of calls ends a value, a function or a block at (`tools::extract`: a value ends at the first of
    // them), so that the grammar and the reader read the same call, where a value the grammar let run on past its closing mark was read as a value cut there and a call
    // after it; and where the reader takes one new line off each end of a value (`Typing::Schema`'s `trim`), the new line before the closing mark is the value's, which
    // the reader takes off, so that the value may end at the mark with or without it)
    let (trim, value_marks): (bool, Vec<&str>) = match &row.call {
        Shape::Tagged(tg) => (matches!(tg.typing, Typing::Schema { trim: true, .. }), vec![&tg.param, &tg.param_end, &tg.func_end, &tg.close]),
        Shape::Pairs { key, value_end, close, .. } => (false, vec![key, value_end, close]),
        _ => (false, Vec::new()),
    };
    let value_marks: Vec<String> = value_marks.into_iter().filter(|m| !m.is_empty() && first_special(m, ids).is_none()).map(rx_lit).collect();
    let value_body = match value_marks.is_empty() {
        true => "/(?s:.*)/".to_string(),
        false => format!("/(?s:.*)/ & ~/(?s:.*({}).*)/", value_marks.join("|")),
    };
    let value_rule = |end: &str| text_rule(format!("{}{sep}", if trim { end.strip_prefix('\n').unwrap_or(end) } else { end }), &value_body);
    // (a parameter: its head, and its value up to and with its end)
    let param = |head: String, end: &str, string: bool, schema: &str, values: Option<Vec<String>>| match (string, values) {
        (true, Some(vs)) => format!("{} {} {} ws", lit(&head), one_of(&vs), lit(end)),
        (true, None) => format!("{} {} ws", lit(&head), value_rule(end)),
        (false, _) => format!("{} %json{schema} {} ws", lit(&head), lit(end)),
    };
    // (a tool whose arguments follow its schema: all of them, else those that say `"strict": true`)
    let pinned = |t: &Value| !hold.free || t.get("function").and_then(|f| f.get("strict")).and_then(Value::as_bool) == Some(true);
    let mut rules = Vec::new();
    let mut alts: Vec<Vec<Piece>> = Vec::new();
    let text = |t: &str| Text(t.to_string());
    match &row.call {
        Shape::Json { open, close, name, args, compact, head } => {
            let (colon, comma) = if *compact { (":", ",") } else { (": ", ", ") };
            for t in &pick {
                let f = name_of(t)?;
                let mut a = Vec::new();
                // (a call whose name is written before its block, from its head on (a forced call): the name, and the block's mark)
                if !head.is_empty() && !auto {
                    a.push(Text(format!("{f}{open}")));
                }
                a.extend([
                    text(sep),
                    Text(format!(
                        "{{{}{colon}{}{comma}{}{colon}",
                        py_dumps(&Value::from(name.as_str())),
                        py_dumps(&Value::from(f)),
                        py_dumps(&Value::from(args.as_str()))
                    )),
                    Rule(format!("%json{}", if pinned(t) { parameters_of(t) } else { "{\"type\":\"object\"}".to_string() })),
                    Text(format!("}}{sep}{close}")),
                ]);
                alts.push(a);
            }
        }
        Shape::Tagged(tg) => {
            let mut invokes = Vec::new();
            for (i, t) in pick.iter().enumerate() {
                let mut params = Vec::new();
                if !pinned(t) {
                    // (free arguments: a key is text up to its end; a value text up to its closing mark, or, where the parameter's flag says JSON, any JSON)
                    match &tg.typing {
                        Typing::Schema { key_end, trim } => {
                            let nl = if *trim { "\n" } else { "" };
                            let key = text_rule(key_end.clone(), "/(?s:.*)/");
                            params.push(format!("{} {key} {}", lit(&tg.param), param(nl.to_string(), &format!("{nl}{}", tg.param_end), true, "", None)));
                        }
                        Typing::Flag { attr, end, json, text } => {
                            let key = text_rule(attr.clone(), "/(?s:.*)/");
                            let mut values = vec![param(format!("{text}{end}"), &tg.param_end, true, "", None)];
                            let flags: Vec<(&str, &str)> = if json == "{json-type}" {
                                ["number", "boolean", "object", "array", "null"].iter().map(|f| (*f, *f)).collect()
                            } else {
                                vec![(json.as_str(), "")]
                            };
                            for (f, ty) in flags {
                                let any = if ty.is_empty() { "{}".to_string() } else { format!("{{\"type\":\"{ty}\"}}") };
                                values.push(param(format!("{f}{end}"), &tg.param_end, false, &any, None));
                            }
                            params.push(format!("{} {key} ({})", lit(&tg.param), values.join(" | ")));
                        }
                    }
                }
                let mut held = Vec::new();
                for p in props(t).into_iter().filter(|_| pinned(t)) {
                    let k = &p.key;
                    let (head, nl) = match &tg.typing {
                        Typing::Schema { key_end, trim } => (format!("{}{k}{key_end}", tg.param), if *trim { "\n" } else { "" }),
                        Typing::Flag { attr, end, json, text } => {
                            let flag = match (p.text, json.as_str()) {
                                (true, _) => text.as_str(),
                                (false, "{json-type}") => json_type(&p.schema),
                                (false, j) => j,
                            };
                            (format!("{}{k}{attr}{flag}{end}", tg.param), "")
                        }
                    };
                    held.push((param(format!("{head}{nl}"), &format!("{nl}{}", tg.param_end), p.text, &p.schema, p.values), p.required));
                }
                let rule = format!("params{i}");
                rules.push(format!("{rule}: {}", if pinned(t) { in_order(&held) } else { format!("({})*", params.join(" | ")) }));
                // (a function with no block around it: its mark is the block's opening, which the prompt or the model has written)
                if tg.bare {
                    alts.push(vec![Text(format!("{}{}", name_of(t)?, tg.name_end)), text(sep), Rule(rule), text(&tg.func_end)]);
                    continue;
                }
                let head = Text(format!("{}{}{}", tg.func, name_of(t)?, tg.name_end));
                if tg.one_per_block {
                    alts.push(vec![text(sep), head, text(sep), Rule(rule), Text(format!("{}{sep}{}", tg.func_end, tg.close))]);
                } else {
                    invokes.push(lark_of(&[head.clone(), Ws, Rule(rule.clone()), text(&tg.func_end), Ws], ids));
                    alts.push(vec![text(sep), head, Ws, Rule(rule), text(&tg.func_end), Ws]);
                }
            }
            if !tg.one_per_block {
                // (a named call is the one function the prompt opened; else one or more)
                let more = named.is_none().then(|| {
                    rules.push(format!("invokes: ({})*", invokes.join(" | ")));
                    Rule("invokes".to_string())
                });
                for a in &mut alts {
                    a.extend(more.clone());
                    a.push(text(&tg.close));
                }
            }
        }
        // (a function with arguments in a syntax of its own: `grammar_of` writes it)
        Shape::Func { .. } => return None,
        Shape::Pairs { close, key, key_end, value, value_end, .. } => {
            for (i, t) in pick.iter().enumerate() {
                let mut params = Vec::new();
                if !pinned(t) {
                    // (free arguments: a key is text up to its end, a value text up to its closing mark)
                    let k = text_rule(key_end.clone(), "/(?s:.*)/");
                    params.push(format!("ws {} {k} ws {}", lit(key), param(value.clone(), value_end, true, "", None)));
                }
                let mut held = Vec::new();
                for p in props(t).into_iter().filter(|_| pinned(t)) {
                    let head = lit(&format!("{key}{}{key_end}", p.key));
                    held.push((format!("ws {head} ws {}", param(value.clone(), value_end, p.text, &p.schema, p.values)), p.required));
                }
                let rule = format!("params{i}");
                rules.push(format!("{rule}: {}", if pinned(t) { in_order(&held) } else { format!("({})*", params.join(" | ")) }));
                alts.push(vec![text(sep), text(name_of(t)?), Rule(rule), Ws, text(close)]);
            }
        }
    }
    // (any white space where the template writes the block's separator; none where a function's name follows its mark at once)
    let bare = matches!(&row.call, Shape::Tagged(t) if t.bare);
    if auto && !bare {
        for a in &mut alts {
            match a.first() {
                Some(Text(t)) if t == sep => a[0] = Ws,
                _ => a.insert(0, Ws),
            }
        }
    }
    let alts: Vec<String> = alts.iter().filter_map(|a| less(a, written)).map(|a| lark_of(&a, ids)).collect();
    if alts.is_empty() {
        return None;
    }
    rules.insert(0, format!("start: {}", alts.join(" | ")));
    // (white space as literals: a lexeme of it after a `text` that ends at its stop is not read as one)
    rules.push("ws: (\"\\n\" | \" \")*".to_string());
    // (a text value ends with its closing text as a suffix, which stays in the lexeme: as a stop it would be hidden, and llguidance would ask for the tokens that
    // wrote it to be taken back, which the engine does not do, and warn on the standard error at each call)
    for (i, (stop, body)) in stops.borrow().iter().enumerate() {
        rules.push(format!("text{i}[suffix={}]: {body}", lark_str(stop)));
    }
    if any_text.get() {
        rules.push("anytext: /(?s:.*)/".to_string());
    }
    Some(rules.join("\n"))
}

/// The grammar of a forced call (`call_grammar`) that goes on from `opening`, the opening the prompt ends with (`Row::forced`): None where it does not begin with the row's block.
pub fn forced_grammar(tools: &[glyd_gpu::json::Value], named: Option<&str>, row: &crate::tools::Row, opening: &str) -> Option<String> {
    forced_grammar_with(tools, named, row, opening, Hold::default())
}

/// `forced_grammar`, the marks that are special tokens written as `hold` says.
pub fn forced_grammar_with(tools: &[glyd_gpu::json::Value], named: Option<&str>, row: &crate::tools::Row, opening: &str, hold: Hold) -> Option<String> {
    try_forced_grammar(tools, named, row, opening, hold).ok().flatten()
}

/// What a GBNF sequence holds: a string, a character class (negated or not, of ranges), any character, a rule by name (and where it is named), or a group of
/// alternatives.
#[derive(Clone, Debug)]
enum Atom {
    Text(Vec<char>),
    Class(bool, Vec<(char, char)>),
    Any,
    Rule(String, usize),
    Group(Vec<Vec<Term>>),
}

/// An atom and how many times it comes: at least `min`, at most `max` (None: any number).
#[derive(Clone, Debug)]
struct Term {
    atom: Atom,
    min: u32,
    max: Option<u32>,
}

/// The reader of a GBNF text, a character at a time (`gbnf_to_lark`).
struct Gbnf {
    c: Vec<char>,
    at: usize,
}

/// A GBNF rule's name: letters, digits, `-` and `_`.
fn word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '-' || c == '_'
}

impl Gbnf {
    fn peek(&self) -> Option<char> {
        self.c.get(self.at).copied()
    }

    fn eat(&mut self, s: &str) -> bool {
        let n = s.chars().count();
        if self.c.len() >= self.at + n && self.c[self.at..self.at + n].iter().copied().eq(s.chars()) {
            self.at += n;
            return true;
        }
        false
    }

    /// The error at `at`, with its line.
    fn err<T>(&self, at: usize, what: impl std::fmt::Display) -> Result<T, String> {
        let line = self.c[..at.min(self.c.len())].iter().filter(|&&c| c == '\n').count() + 1;
        Err(format!("GBNF line {line}: {what}"))
    }

    /// Where the spaces, tabs and comments (`#` to the line's end) from `at` end, the lines' ends among them where `lines`.
    fn past(&self, mut at: usize, lines: bool) -> usize {
        while let Some(&c) = self.c.get(at) {
            match c {
                ' ' | '\t' => at += 1,
                '\r' | '\n' if lines => at += 1,
                '#' => {
                    while self.c.get(at).is_some_and(|&c| c != '\n') {
                        at += 1;
                    }
                }
                _ => break,
            }
        }
        at
    }

    fn skip(&mut self, lines: bool) {
        self.at = self.past(self.at, lines);
    }

    /// Whether a rule begins at `from`: a name, then `::=`.
    fn rule_at(&self, from: usize) -> bool {
        let start = self.past(from, false);
        let mut at = start;
        while self.c.get(at).is_some_and(|&c| word_char(c)) {
            at += 1;
        }
        let at = self.past(at, false);
        at > start && self.c.get(at..at + 3).is_some_and(|s| s == [':', ':', '='])
    }

    /// At a line's end within a rule: whether the rule ends there (the lines after it, past blank ones and comments, end the text or begin a rule). A line that
    /// does neither goes on with the rule (llama.cpp's reader would refuse it; a grammar that reads with it reads the same here).
    fn rule_ends(&self) -> bool {
        let at = self.past(self.at, true);
        at >= self.c.len() || self.rule_at(at)
    }

    /// The white space within a rule: at its top level a line's end is the rule's end unless the rule goes on (`rule_ends`); in a group any.
    fn gap(&mut self, depth: usize) {
        self.skip(depth > 0);
        if depth == 0 && matches!(self.peek(), Some('\r' | '\n')) && !self.rule_ends() {
            self.skip(true);
        }
    }

    fn word(&mut self) -> String {
        let start = self.at;
        while self.peek().is_some_and(word_char) {
            self.at += 1;
        }
        self.c[start..self.at].iter().collect()
    }

    fn rules(&mut self) -> Result<Vec<(String, Vec<Vec<Term>>)>, String> {
        let mut out: Vec<(String, Vec<Vec<Term>>)> = Vec::new();
        loop {
            self.skip(true);
            let Some(c) = self.peek() else { break };
            let start = self.at;
            let name = self.word();
            if name.is_empty() {
                return self.err(start, format!("a rule's name was expected, not {c:?}"));
            }
            self.skip(false);
            if !self.eat("::=") {
                return self.err(self.at, format!("::= was expected after the rule's name {name}"));
            }
            self.skip(true);
            let alts = self.alts(0)?;
            self.skip(false);
            match self.peek() {
                None | Some('\r' | '\n') => {}
                Some(c) => return self.err(self.at, format!("{c:?} was not expected in the rule {name}")),
            }
            // (a rule written twice: the later, as llama.cpp's reader takes it)
            out.retain(|r| r.0 != name);
            out.push((name, alts));
        }
        Ok(out)
    }

    fn alts(&mut self, depth: usize) -> Result<Vec<Vec<Term>>, String> {
        let mut alts = vec![self.seq(depth)?];
        loop {
            self.gap(depth);
            if !self.eat("|") {
                return Ok(alts);
            }
            self.skip(true);
            alts.push(self.seq(depth)?);
        }
    }

    fn seq(&mut self, depth: usize) -> Result<Vec<Term>, String> {
        let mut seq = Vec::new();
        loop {
            self.gap(depth);
            let at = self.at;
            let atom = match self.peek() {
                Some('"') => Atom::Text(self.text()?),
                Some('[') => self.class()?,
                Some('.') => {
                    self.at += 1;
                    Atom::Any
                }
                Some('(') => {
                    // (each group is a call of this reader inside the last, and of every walk of the rules after it: a bound, or a line of
                    // some thousands of "(" ends the process's stack)
                    if depth >= GBNF_MAX_DEPTH {
                        return self.err(at, format!("groups are nested more than the {GBNF_MAX_DEPTH} deep a grammar may ask"));
                    }
                    self.at += 1;
                    self.skip(true);
                    let alts = self.alts(depth + 1)?;
                    self.skip(true);
                    if !self.eat(")") {
                        return self.err(at, "the group opened here is not closed with )");
                    }
                    Atom::Group(alts)
                }
                Some('<') => return self.err(at, "token references (<...>) are not supported: a grammar of text, its characters and rules, is"),
                Some(c @ ('*' | '+' | '?' | '{')) => return self.err(at, format!("{c:?} repeats nothing")),
                Some(c) if word_char(c) => Atom::Rule(self.word(), at),
                _ => return Ok(seq),
            };
            let (min, max) = self.repeat()?;
            seq.push(Term { atom, min, max });
        }
    }

    /// A string's characters, its escapes read (`escape`); a line's end in it is one of them, as llama.cpp reads it.
    fn text(&mut self) -> Result<Vec<char>, String> {
        let open = self.at;
        self.at += 1;
        let mut out = Vec::new();
        loop {
            match self.peek() {
                None => return self.err(open, "the string opened here is not closed"),
                Some('"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some('\\') => out.push(self.escape()?),
                Some(c) => {
                    self.at += 1;
                    out.push(c);
                }
            }
        }
    }

    /// An escape: `\xHH`, `\uHHHH`, `\UHHHHHHHH`, `\t`, `\r`, `\n`, or a backslash before a sign that is the sign (`\\`, `\"`, `\]`, `\-` ...).
    fn escape(&mut self) -> Result<char, String> {
        let at = self.at;
        self.at += 1;
        let Some(c) = self.peek() else { return self.err(at, "an escape at the end of the text") };
        self.at += 1;
        let n = match c {
            'x' => 2,
            'u' => 4,
            'U' => 8,
            't' => return Ok('\t'),
            'r' => return Ok('\r'),
            'n' => return Ok('\n'),
            c if c.is_ascii_punctuation() => return Ok(c),
            c => return self.err(at, format!("\\{c} is not an escape")),
        };
        let digits: String = self.c.get(self.at..self.at + n).map(|d| d.iter().collect()).unwrap_or_default();
        self.at += n;
        match u32::from_str_radix(&digits, 16).ok().filter(|_| digits.len() == n && digits.chars().all(|d| d.is_ascii_hexdigit())).and_then(char::from_u32) {
            Some(x) => Ok(x),
            None => self.err(at, format!("\\{c}{digits} is not a character")),
        }
    }

    fn class(&mut self) -> Result<Atom, String> {
        let open = self.at;
        self.at += 1;
        let not = self.eat("^");
        let mut ranges = Vec::new();
        loop {
            let one = |r: &mut Gbnf| -> Result<Option<char>, String> {
                match r.peek() {
                    None => r.err(open, "the character class opened here is not closed with ]"),
                    Some(']') => Ok(None),
                    Some('\\') => r.escape().map(Some),
                    Some(c) => {
                        r.at += 1;
                        Ok(Some(c))
                    }
                }
            };
            let at = self.at;
            let Some(a) = one(self)? else {
                self.at += 1;
                break;
            };
            // (a `-` between two characters is a range; at the class's end it is itself)
            if self.peek() == Some('-') && self.c.get(self.at + 1).is_some_and(|&d| d != ']') {
                self.at += 1;
                let Some(b) = one(self)? else { return self.err(at, "a range with no end") };
                if b < a {
                    return self.err(at, format!("the range {a:?}-{b:?} runs backwards"));
                }
                ranges.push((a, b));
            } else {
                ranges.push((a, a));
            }
        }
        if ranges.is_empty() {
            return self.err(open, "an empty character class []");
        }
        Ok(Atom::Class(not, ranges))
    }

    /// The repetition after an atom: `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, `{,n}`, or once.
    fn repeat(&mut self) -> Result<(u32, Option<u32>), String> {
        let at = self.at;
        let simple = match self.peek() {
            Some('*') => Some((0, None)),
            Some('+') => Some((1, None)),
            Some('?') => Some((0, Some(1))),
            Some('{') => None,
            _ => return Ok((1, Some(1))),
        };
        self.at += 1;
        if let Some(r) = simple {
            return Ok(r);
        }
        self.skip(false);
        let m = self.number(at)?;
        self.skip(false);
        let (min, max) = if self.eat(",") {
            self.skip(false);
            (m.unwrap_or(0), self.number(at)?)
        } else {
            match m {
                Some(m) => (m, Some(m)),
                None => return self.err(at, "a repetition {m,n} needs a number"),
            }
        };
        self.skip(false);
        if !self.eat("}") {
            return self.err(at, "the repetition opened here is not closed with }");
        }
        if let Some(n) = max.filter(|&n| n < min) {
            return self.err(at, format!("the repetition {{{min},{n}}} has its most below its least"));
        }
        Ok((min, max))
    }

    fn number(&mut self, at: usize) -> Result<Option<u32>, String> {
        let digits = {
            let start = self.at;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.at += 1;
            }
            self.c[start..self.at].iter().collect::<String>()
        };
        if digits.is_empty() {
            return Ok(None);
        }
        match digits.parse::<u32>() {
            Ok(n) if n <= GBNF_MAX_REPEAT => Ok(Some(n)),
            _ => self.err(at, format!("a repetition of {digits} is more than the {GBNF_MAX_REPEAT} a grammar may ask")),
        }
    }
}

/// The most times a GBNF repetition `{m,n}` may name: a larger one is refused, as llguidance would spend its limits on it.
pub const GBNF_MAX_REPEAT: u32 = 10_000;

/// The deepest groups may sit inside each other in a GBNF grammar (the grammars llama.cpp's clients send nest a few deep).
pub const GBNF_MAX_DEPTH: usize = 64;

/// A character as a Lark string of it.
fn lark_char(c: char) -> String {
    lark_str(&c.to_string())
}

/// A character in a regular expression's class (llguidance's, the `regex-syntax` crate's): a letter or a digit as it is, any other by its code.
fn class_char(c: char) -> String {
    if c.is_ascii_alphanumeric() {
        c.to_string()
    } else {
        format!("\\x{{{:x}}}", c as u32)
    }
}

/// A GBNF text (llama.cpp's form of a grammar: `name ::= ...` rules, comments from `#`, `root` the whole) as the Lark grammar llguidance compiles: each rule a rule of
/// its own (`r<N>_<name>`, named so whatever the GBNF name), each character of a string and each character class a lexeme of one character (GBNF reads text a
/// character at a time: a lexeme of several would take text a shorter one could, where both are allowed), `.` any character, and the repetitions as they are.
/// Err: where it does not parse, the line and what is wrong there; a rule used and not written, by its name; and token references (`<...>`), which are refused by
/// name. A rule may go on over several lines: a line that begins no new rule is the rule's.
pub fn gbnf_to_lark(text: &str) -> Result<String, String> {
    let mut r = Gbnf { c: text.chars().collect(), at: 0 };
    let rules = r.rules()?;
    let index = |name: &str| rules.iter().position(|x| x.0 == name);
    let Some(root) = index("root") else { return Err("GBNF: the grammar has no rule named root, where it begins".to_string()) };
    let name =
        |i: usize| format!("r{i}_{}", rules[i].0.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect::<String>());
    fn alts(a: &[Vec<Term>], name: &dyn Fn(&str) -> Result<String, (String, usize)>) -> Result<String, (String, usize)> {
        let mut full = Vec::new();
        let mut empty = false;
        for s in a {
            let terms: Vec<String> = s.iter().map(|t| term(t, name)).collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect();
            if terms.is_empty() {
                empty = true;
            } else {
                full.push(terms.join(" "));
            }
        }
        Ok(match (full.is_empty(), empty) {
            (true, _) => String::new(),
            (false, false) => full.join(" | "),
            (false, true) => format!("({})?", full.join(" | ")),
        })
    }
    fn term(t: &Term, name: &dyn Fn(&str) -> Result<String, (String, usize)>) -> Result<Option<String>, (String, usize)> {
        if t.max == Some(0) {
            return Ok(None);
        }
        let once = (t.min, t.max) == (1, Some(1));
        let a = match &t.atom {
            Atom::Text(cs) if cs.is_empty() => return Ok(None),
            Atom::Text(cs) => {
                let s = cs.iter().map(|&c| lark_char(c)).collect::<Vec<_>>().join(" ");
                if cs.len() > 1 && !once {
                    format!("({s})")
                } else {
                    s
                }
            }
            Atom::Class(not, ranges) => {
                let body: String = ranges.iter().map(|&(a, b)| if a == b { class_char(a) } else { format!("{}-{}", class_char(a), class_char(b)) }).collect();
                format!("/[{}{body}]/", if *not { "^" } else { "" })
            }
            Atom::Any => "/(?s:.)/".to_string(),
            Atom::Rule(n, _) => name(n)?,
            Atom::Group(g) => match alts(g, name)? {
                s if s.is_empty() => return Ok(None),
                s => format!("({s})"),
            },
        };
        let op = match (t.min, t.max) {
            (1, Some(1)) => String::new(),
            (0, None) => "*".to_string(),
            (1, None) => "+".to_string(),
            (0, Some(1)) => "?".to_string(),
            (m, None) => format!("{{{m},}}"),
            (m, Some(n)) if m == n => format!("{{{m}}}"),
            (m, Some(n)) => format!("{{{m},{n}}}"),
        };
        Ok(Some(format!("{a}{op}")))
    }
    // (a rule used and not written: said with the line of its first use)
    let named = |n: &str| index(n).map(name).ok_or_else(|| (n.to_string(), 0));
    let mut out = vec![format!("start: {}", name(root))];
    for (i, (_, body)) in rules.iter().enumerate() {
        match alts(body, &named) {
            Ok(b) if b.is_empty() => return Err(format!("GBNF: the rule {} matches nothing but the empty text, which a grammar here cannot hold", rules[i].0)),
            Ok(b) => out.push(format!("{}: {b}", name(i))),
            Err((missing, _)) => {
                let at = uses(&rules, &missing).unwrap_or(0);
                return r.err(at, format!("the rule {missing} is used but not written"));
            }
        }
    }
    Ok(out.join("\n"))
}

/// Where the rule `n` is first used among `rules`.
fn uses(rules: &[(String, Vec<Vec<Term>>)], n: &str) -> Option<usize> {
    fn in_alts(a: &[Vec<Term>], n: &str) -> Option<usize> {
        a.iter().flatten().find_map(|t| match &t.atom {
            Atom::Rule(x, at) if x == n => Some(*at),
            Atom::Group(g) => in_alts(g, n),
            _ => None,
        })
    }
    rules.iter().find_map(|r| in_alts(&r.1, n))
}

/// Whether a grammar's text is GBNF: its first rule, past blank lines and comments, is written `name ::=` (Lark writes `name:`, llguidance's list is JSON).
pub fn is_gbnf(text: &str) -> bool {
    let r = Gbnf { c: text.chars().collect(), at: 0 };
    r.rule_at(r.past(0, true))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A forced call's grammar as the server makes it: from the opening the prompt ends with (`Row::forced`).
    fn grammar_of(tools: &[glyd_gpu::json::Value], named: Option<&str>, row: &crate::tools::Row) -> Option<String> {
        let choice = named.map_or(crate::tools::ToolChoice::Required, |n| crate::tools::ToolChoice::Named(n.into()));
        forced_grammar(tools, named, row, &row.forced(&choice)?)
    }

    /// The marks of a row of functions of parameters.
    fn tags_of(row: crate::tools::Row) -> crate::tools::Tagged {
        let crate::tools::Shape::Tagged(t) = row.call else { unreachable!() };
        t
    }

    /// A vocabulary of the 256 bytes, some words and punctuation, a space-led word, and `<|end|>` (the end token): every grammar is checked against it on the CPU.
    fn vocab() -> Vec<Vec<u8>> {
        let mut v: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for w in ["{\"", "\":", "\"}", "true", "false", "null", "name", "age", " the", "ab", "abc", "yes", "no", ", \"", "\n", "</tool_call>", "{}"] {
            v.push(w.as_bytes().to_vec());
        }
        v.push([&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat());
        v
    }

    fn end() -> u32 {
        vocab().len() as u32 - 1
    }

    fn grammars() -> Grammars {
        Grammars::new(vocab(), &[end()], vocab().len() + 5).unwrap()
    }

    /// #568: a grammar that cannot be compiled is kept in the cache with its reason: the same one asked for again is refused, in the same words, without a
    /// compile; one that compiles is compiled once too.
    #[test]
    fn a_grammar_that_fails_to_compile_is_refused_again_without_a_compile() {
        let g = grammars();
        let bad = Spec::Regex("(".to_string());
        let first = g.compile(&bad).unwrap_err();
        assert_eq!((g.compile(&bad).unwrap_err(), g.compiled()), (first, 1));
        let good = Spec::Regex("a+".to_string());
        assert!(g.compile(&good).is_ok() && g.compile(&good).is_ok() && g.compiled() == 2);
    }

    fn id(s: &str) -> u32 {
        vocab().iter().position(|b| b == s.as_bytes()).unwrap() as u32
    }

    /// Greedy decoding from logits that prefer `want`'s tokens in order and, where the grammar does not allow one, the first token it allows: the text of what the mask lets through.
    fn walk(c: &Arc<Constraint>, want: &[u32], steps: usize) -> (String, bool) {
        let mut g = c.start();
        let mut out = Vec::new();
        for i in 0..steps {
            // (a model with no mind of its own: a fixed liking for each token, none for white space, and a wish to end where it may)
            let mut logits: Vec<f32> = (0..vocab().len() + 5)
                .map(|t| {
                    let b = vocab().get(t).cloned().unwrap_or_default();
                    if !b.is_empty() && b.iter().all(|c| c.is_ascii_whitespace()) {
                        -5.0
                    } else if b == b"\"" {
                        4.0
                    } else if b == b"}" {
                        3.5
                    } else if b == b"," {
                        3.0
                    } else {
                        ((t * 2654435761usize + i * 40503) % 1000) as f32 / 1000.0
                    }
                })
                .collect();
            logits[end() as usize] = 5.0;
            if let Some(&w) = want.get(i) {
                logits[w as usize] = 10.0;
            }
            // (a token past the vocabulary is the model's biggest wish at each step: the padding is never allowed)
            logits[vocab().len() + 2] = 100.0;
            g.apply(&mut logits);
            let (best, _) = logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a });
            assert!(best < vocab().len(), "the padding was chosen");
            if best as u32 == end() {
                return (String::from_utf8_lossy(&out).into_owned(), true);
            }
            g.consume(best as u32);
            out.extend_from_slice(&vocab()[best]);
        }
        (String::from_utf8_lossy(&out).into_owned(), false)
    }

    #[test]
    fn a_schema_gives_json_that_matches_it() {
        let g = grammars();
        let c = g
            .compile(&Spec::JsonSchema(
                r#"{"type":"object","properties":{"age":{"type":"integer"},"ok":{"type":"boolean"}},"required":["age","ok"],"additionalProperties":false}"#
                    .into(),
            ))
            .unwrap();
        // the model wants `yes` and `no`; the mask makes it write the schema's JSON, and then end
        let (text, ended) = walk(&c, &[id("yes"), id("no"), id("yes")], 200);
        assert!(ended, "{text}");
        let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
        assert!(v["age"].is_i64() && v["ok"].is_boolean(), "{text}");
        assert_eq!(v.as_object().unwrap().len(), 2, "{text}");
    }

    #[test]
    fn json_object_is_an_object() {
        let c = grammars().compile(&Spec::JsonObject).unwrap();
        let (text, ended) = walk(&c, &[id("abc"), id("no")], 200);
        assert!(ended, "{text}");
        assert!(serde_json::from_str::<serde_json::Value>(&text).unwrap().is_object(), "{text}");
    }

    #[test]
    fn a_regex_a_choice_and_a_grammar_are_followed() {
        let g = grammars();
        let (text, ended) = walk(&g.compile(&Spec::Regex("[a-c]{3}-[0-9]{2}".into())).unwrap(), &[id("yes")], 50);
        assert!(ended && regex_like(&text), "{text}");
        let (text, ended) = walk(&g.compile(&Spec::Choice(vec!["yes".into(), "maybe \"so\"".into()])).unwrap(), &[id("no"), id("abc")], 50);
        assert!(ended && (text == "yes" || text == "maybe \"so\""), "{text}");
        let (text, ended) = walk(&g.compile(&Spec::Grammar("start: \"a\" (\"b\" | \"c\")+".into())).unwrap(), &[id("yes")], 50);
        assert!(ended && text.starts_with('a') && text.len() >= 2, "{text}");
    }

    fn regex_like(t: &str) -> bool {
        let b = t.as_bytes();
        b.len() == 6 && b[..3].iter().all(|c| (b'a'..=b'c').contains(c)) && b[3] == b'-' && b[4..].iter().all(u8::is_ascii_digit)
    }

    /// The sampler as the engines use it: a request's params with a grammar, and the rows of a model that likes the padding best, at every temperature.
    #[test]
    fn the_sampler_holds_an_answer_to_its_grammar() {
        use crate::sampler::{Params, Sampler};
        let c = grammars().compile(&Spec::Regex("[a-c]{3}-[0-9]{2}".into())).unwrap();
        let width = vocab().len() + 5;
        for (temperature, top_k, top_p) in [(0.0, 0, 1.0), (1.0, 0, 1.0), (0.8, 40, 0.9), (1.5, 5, 1.0)] {
            for seed in 0..8 {
                let p = Params { temperature, top_k, top_p, seed, constraint: Some(c.clone()), ..Params::default() };
                // (a grammar is no greedy step: the GPU's largest logit is not the choice, nor are its largest logits the draw's whole)
                assert!(!p.greedy());
                let mut s = Sampler::new(p, &[]);
                // (a GPU's candidates of a draw under a grammar are of the row with the grammar's mask on it, never the model's own)
                assert!(s.changes(), "the model's own candidates do not serve a draw under a grammar");
                let mut out = Vec::new();
                for step in 0..20 {
                    let logits: Vec<f32> =
                        (0..width).map(|t| if t == width - 3 { 50.0 } else { ((t * 7919 + step * 31 + seed as usize) % 97) as f32 / 10.0 }).collect();
                    let t = s.sample(&logits);
                    assert!((t as usize) < vocab().len(), "the padding was chosen");
                    if t == end() {
                        break;
                    }
                    out.extend_from_slice(&vocab()[t as usize]);
                }
                let text = String::from_utf8(out).unwrap();
                assert!(regex_like(&text), "temperature {temperature} seed {seed}: {text:?}");
            }
        }
        // a request with no grammar is as it was
        assert!(Params::default().greedy() && Sampler::new(Params::default(), &[]).proc().is_none());
    }

    /// The draw under a grammar is the draw from the row with the grammar's tokens taken out, as the sampler makes it with no grammar: a top-k, a top-p, whole or not.
    #[test]
    fn a_draw_under_a_grammar_is_a_draw_from_the_masked_row() {
        use crate::sampler::{Params, Sampler};
        let c = grammars().compile(&Spec::Regex("[a-c]{3}-[0-9]{2}".into())).unwrap();
        let width = vocab().len() + 5;
        let mut masked = vec![0.0f32; width];
        c.start().apply(&mut masked);
        assert!(masked.iter().any(|&x| x == f32::NEG_INFINITY) && masked.iter().any(|&x| x == 0.0));
        for (top_k, top_p, min_p) in [(5, 1.0, 0.0), (0, 0.9, 0.0), (3, 0.8, 0.0), (0, 1.0, 0.1), (100, 1.0, 0.0), (usize::MAX, 1.0, 0.0), (1 << 62, 0.9, 0.0)]
        {
            for seed in 0..20u64 {
                let row: Vec<f32> = (0..width).map(|t| ((t * 7919 + seed as usize * 13) % 101) as f32 / 10.0).collect();
                let p = Params { temperature: 0.9, top_k, top_p, min_p, seed, ..Params::default() };
                let mut by_grammar = Sampler::new(Params { constraint: Some(c.clone()), ..p.clone() }, &[]);
                let mut by_hand = Sampler::new(p, &[]);
                let mut m = row.clone();
                for (x, &ok) in m.iter_mut().zip(&masked) {
                    if ok == f32::NEG_INFINITY {
                        *x = f32::NEG_INFINITY;
                    }
                }
                assert_eq!(by_grammar.sample(&row), by_hand.sample(&m), "top_k {top_k} top_p {top_p} min_p {min_p} seed {seed}");
            }
        }
    }

    /// Forced calls in every format: the grammar takes the call a model writes after the prompt's opening (`tools::Row::forced`), each byte allowed and the call whole at its end, and the reader of calls (`tools::extract`)
    /// reads from prefix and reply the one call asked for. The tools: one with a string, an integer and an object parameter, and one with none.
    #[test]
    fn forced_calls_of_every_format_are_the_calls_the_reader_reads() {
        use crate::tools::{extract, Row, ToolChoice};
        let tools = glyd_gpu::json::parse(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object","properties":{"hourly":{"type":"boolean"}}}},"required":["city"]}}},
                {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]"#,
        )
        .unwrap();
        let tools = tools.as_array().unwrap();
        let g =
            Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300).unwrap();
        let (dsml, atem) = (tags_of(Row::dsml()), tags_of(Row::atem()));
        let weather = |city: &str| format!("{{\"city\": \"{city}\", \"days\": 3, \"opts\": {{\"hourly\": true}}}}");
        // (what the model writes after the prefix: for get_weather, named and then required, and for ping, named)
        let mut cases: Vec<(Row, String, String, String)> = vec![
            (
                Row::hermes(),
                format!("{}}}\n</tool_call>", weather("Zürich")),
                "get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>".into(),
                "{}}\n</tool_call>".into(),
            ),
            (
                Row::xml(),
                "<parameter=city>\nSão Paulo, \"Brazil\"\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"hourly\": true}\n</parameter>\n</function>\n</tool_call>".into(),
                "get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>".into(),
                "</function>\n</tool_call>".into(),
            ),
            (
                Row::glm(),
                "\n<arg_key>city</arg_key>\n<arg_value>São Paulo</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n<arg_key>opts</arg_key>\n<arg_value>{\"hourly\": true}</arg_value>\n</tool_call>".into(),
                "get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>".into(),
                "</tool_call>".into(),
            ),
            (
                Row::dsml(),
                format!("<｜DSML｜parameter name=\"city\" string=\"true\">São Paulo</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>\n</｜DSML｜invoke>\n{}", dsml.close),
                format!("{}get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n{}", dsml.func, dsml.close),
                format!("\n</｜DSML｜invoke>\n{}", dsml.close),
            ),
            (
                Row::atem(),
                format!("<atem:parameter name=\"city\">São Paulo</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n{}", atem.close),
                format!("{}get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n{}", atem.func, atem.close),
                format!("</atem:invoke>\n{}", atem.close),
            ),
        ];
        // (Ergo's: a compact JSON object between its control tokens, nothing between the marks and the object)
        cases.push((
            Row::ergo(),
            format!("{}}}<ctrl4>", weather("Zürich")),
            "get_weather\",\"arguments\":{\"city\": \"Paris\"}}<ctrl4>".into(),
            "{}}<ctrl4>".into(),
        ));
        // (MiniCPM5's, derived from its template: a function with no block around it, a text with a new line and a `&` between its wrapping marks)
        cases.push((
            crate::chat::Chat::from_template(include_str!("../tests/fixtures/chat_minicpm5.jinja")).unwrap().derive_row().unwrap(),
            "<param name=\"city\"><![CDATA[São Paulo\n& Rio]]></param><param name=\"days\">3</param><param name=\"opts\">{\"hourly\": true}</param></function>"
                .into(),
            "get_weather\"><param name=\"city\">Paris</param></function>".into(),
            "</function>".into(),
        ));
        // (a markup no family writes, as a row with no code of its own: its grammar too)
        cases.push((
            crate::tools::tests::made_up(),
            "<<arg city as=text>>São Paulo<</arg>>\n<<arg days as=json>>3<</arg>>\n<</fn>>\n<</calls>>".into(),
            "<<fn get_weather>>\n<<arg city as=text>>Paris<</arg>>\n<</fn>>\n<</calls>>".into(),
            "<</fn>>\n<</calls>>".into(),
        ));
        for (format, named_text, required_text, ping_text) in cases {
            let walk_text = |named: Option<&str>, text: &str| {
                let lark = grammar_of(tools, named, &format).unwrap_or_else(|| panic!("{}: no grammar", format.name));
                let c = g.compile(&Spec::Grammar(lark.clone())).unwrap_or_else(|e| panic!("{} {named:?}: {e}\n{lark}", format.name));
                let mut gram = c.start();
                for (i, &b) in text.as_bytes().iter().enumerate() {
                    assert!(gram.allowed()[b as usize], "{} {named:?}: byte {i} of {text:?} ({:?}) is not allowed", format.name, &text[..i]);
                    gram.consume(b as u32);
                }
                assert!(gram.accepting(), "{} {named:?}: {text:?} is not whole", format.name);
            };
            walk_text(Some("get_weather"), &named_text);
            walk_text(None, &required_text);
            walk_text(Some("ping"), &ping_text);
            // (the reader: the prompt's opening and the reply make the call)
            let read = |choice: &ToolChoice, text: &str| extract(&format!("{}{text}", format.forced(choice).unwrap()), &format, tools);
            let named = ToolChoice::Named("get_weather".into());
            let e = read(&named, &named_text);
            assert!(e.called && e.calls.len() == 1 && e.calls[0].name == "get_weather", "{}: {e:?}", format.name);
            assert!(e.calls[0].arguments.contains("São Paulo") || e.calls[0].arguments.contains("Zürich"), "{}: {e:?}", format.name);
            let e = read(&ToolChoice::Required, &required_text);
            assert!(e.called && e.calls[0].name == "get_weather" && e.calls[0].arguments.contains("Paris"), "{}: {e:?}", format.name);
        }
    }

    /// #1010: a forced call's text value is what the reader of calls reads. Cosmos3-Edge's required call, recorded on an L4 (v0.40.0, temperature 0), wrote
    /// `<parameter=city>\n\nParis</parameter>` and on past it (`<description>...`, another `<parameter=city>`) to a `\n</parameter>\n`, all one value to the
    /// grammar and a value cut at the first `</parameter>` to the reader, which then read what followed as more of the call (a second call, in the issue's run).
    /// Now the value holds none of the marks the reader ends a value, a function or a block at, and ends at its closing mark with or without the new line before
    /// it (the reader takes that new line off): the grammar ends the value where the reader does. The model's blank line before the value stays the value's, as
    /// the release's parser (vLLM's `qwen3_coder`, one new line off each end) reads it: a grammar that refused it had the model end the value at once (`""`).
    #[test]
    fn a_forced_value_is_what_the_reader_reads() {
        use crate::tools::{extract, ToolChoice};
        let row = crate::chat::Chat::from_template(include_str!("../tests/fixtures/chat_cosmos3.jinja")).unwrap().row().clone();
        let tools = glyd_gpu::json::parse(
            r#"[{"type":"function","function":{"name":"get_weather","description":"Get the current weather in a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city"}},"required":["city"]}}}]"#,
        )
        .unwrap();
        let tools = tools.as_array().unwrap();
        let g =
            Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300).unwrap();
        let opening = row.forced(&ToolChoice::Required).unwrap();
        assert_eq!(opening, "\n<tool_call>\n<function=");
        let lark = grammar_of(tools, None, &row).unwrap();
        let c = g.compile(&Spec::Grammar(lark.clone())).unwrap_or_else(|e| panic!("{e}\n{lark}"));
        // (how far the grammar takes a text: the bytes it allows in turn, and whether it is whole there)
        let walk = |text: &str| -> (usize, bool) {
            let mut gram = c.start();
            for (i, &b) in text.as_bytes().iter().enumerate() {
                if !gram.allowed()[b as usize] {
                    return (i, false);
                }
                gram.consume(b as u32);
            }
            (text.len(), gram.accepting())
        };
        // the recorded reply, its tokens joined: the value ends at its closing mark, and what follows it is the call's, not more of the value
        let recorded =
            ["get", "_", "weather", ">\n", "<", "parameter", "=", "city", ">", "\n\n", "Paris", "</", "parameter", ">\n", "<", "description", ">"].concat();
        assert_eq!(walk(&recorded), ("get_weather>\n<parameter=city>\n\nParis</parameter>\n<".len(), false), "{lark}");
        // a value holds none of the reader's marks
        for mark in ["<parameter=", "</function>", "</tool_call>"] {
            let text = format!("get_weather>\n<parameter=city>\nPa{mark}");
            assert!(!walk(&text).1 && walk(&text).0 < text.len(), "{mark}");
        }
        // what it takes, with and without the new line before the closing mark, and a value of several lines: the reader reads the value the grammar held
        for (reply, city) in [
            ("get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", "Paris"),
            ("get_weather>\n<parameter=city>\n\nParis</parameter>\n</function>\n</tool_call>", "\\nParis"),
            ("get_weather>\n<parameter=city>\nParis</parameter>\n</function>\n</tool_call>", "Paris"),
            ("get_weather>\n<parameter=city>\nSão\nPaulo <b>\n</parameter>\n</function>\n</tool_call>", "São\\nPaulo <b>"),
        ] {
            assert_eq!(walk(reply), (reply.len(), true), "{reply:?}");
            let e = extract(&format!("{opening}{reply}"), &row, tools);
            assert_eq!(
                e.calls.iter().map(|c| (c.name.as_str(), c.arguments.clone())).collect::<Vec<_>>(),
                [("get_weather", format!("{{\"city\": \"{city}\"}}"))]
            );
        }
    }

    /// #560: a reply's calls alone held to their grammar (auto mode). Before a call's opening mark the sampler makes no mask and draws what it draws without the grammar, seed
    /// for seed; the mark starts the grammar, which takes a call of the tool's schema and refuses what is not (a function the request has not, a value of another type); after the
    /// call's close the reply is free again, and the next call is held again.
    #[test]
    fn calls_alone_are_held_to_their_grammar() {
        use crate::sampler::{Params, Sampler};
        let tools = glyd_gpu::json::parse(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]"#,
        )
        .unwrap();
        let tools = tools.as_array().unwrap();
        let g =
            Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300).unwrap();
        let row = crate::tools::Row::xml();
        let calls = Arc::new(g.calls(&auto_grammar(tools, &row).unwrap(), "<tool_call>", "</tool_call>", &[]).unwrap());
        // (free text: no mask, and the same draws as with no grammar)
        for seed in 0..4u64 {
            let p = Params { temperature: 0.9, seed, ..Params::default() };
            let (mut with, mut without) = (Sampler::new(Params { calls: Some(calls.clone()), ..p.clone() }, &[]), Sampler::new(p, &[]));
            for step in 0..64usize {
                let l: Vec<f32> = (0..300usize).map(|t| ((t * 7919 + step * 31 + seed as usize) % 97) as f32 / 10.0).collect();
                assert!(with.proc().is_none(), "seed {seed} step {step}: a mask outside a call");
                assert_eq!(with.sample(&l), without.sample(&l), "seed {seed} step {step}");
            }
        }
        // (the model's wish, a byte at a time: whether the grammar lets it, and what is written)
        let lets = |s: &mut Sampler, b: u8| {
            let mut l = vec![0.0f32; 300];
            l[b as usize] = 10.0;
            s.processed(&l)[b as usize] > f32::NEG_INFINITY
        };
        let write = |s: &mut Sampler, text: &str| {
            let mut out = Vec::new();
            for &b in text.as_bytes() {
                let mut l = vec![0.0f32; 300];
                l[b as usize] = 10.0;
                out.push(s.sample(&l) as u8);
            }
            String::from_utf8(out).unwrap()
        };
        let mut s = Sampler::new(Params { calls: Some(calls.clone()), ..Params::default() }, &[]);
        assert_eq!(write(&mut s, "Sure. <tool_call>"), "Sure. <tool_call>");
        assert!(s.proc().is_some() && !lets(&mut s, b'x'), "the call's grammar holds from its opening mark");
        assert_eq!(write(&mut s, "\n<function="), "\n<function=");
        assert!(!lets(&mut s, b'p'), "a function the request has not");
        assert_eq!(
            write(&mut s, "get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n"),
            "get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n"
        );
        assert!(!lets(&mut s, b't'), "an integer's value is not text");
        assert_eq!(write(&mut s, "3\n</parameter>\n</function>\n</tool_call>"), "3\n</parameter>\n</function>\n</tool_call>");
        // (free again after the call, and the next call held again)
        assert!(s.proc().is_none() && lets(&mut s, b'x'));
        assert_eq!(write(&mut s, "x\n<tool_call>\n<function="), "x\n<tool_call>\n<function=");
        assert!(!lets(&mut s, b'p') && lets(&mut s, b'g'));
        // (a thinking is not read for calls: the mark in it starts no grammar)
        let think = Arc::new(Calls { think: Some((b"<think>".to_vec(), b"</think>".to_vec(), true)), ..(*calls).clone() });
        let mut s = Sampler::new(Params { calls: Some(think), ..Params::default() }, &[]);
        assert_eq!(write(&mut s, "I could write <tool_call> here.</think><tool_call>"), "I could write <tool_call> here.</think><tool_call>");
        assert!(!lets(&mut s, b'x'), "the call after the thinking is held");
    }

    /// #568: a grammar held back while the reply thinks. No mask while the model thinks; the grammar holds from the token after the thinking's closing mark, or,
    /// for a family whose answer does not follow that mark at once (Kimi-K3's response channel, Muse's message to the user), from the token after what the family
    /// writes between the two (`sched::Thinking::after`), which the scheduler puts there: until those tokens are in the reply the grammar waits still.
    #[test]
    fn a_grammar_held_back_starts_after_the_mark_and_what_follows_it() {
        use crate::sampler::{Params, Sampler};
        let g =
            Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300).unwrap();
        let c = g.compile(&Spec::Regex("[0-9]+".to_string())).unwrap();
        let toks = |t: &str| -> Vec<u32> { t.bytes().map(u32::from).collect() };
        let thinking = |after: &str| crate::sched::Thinking { close: toks("/>"), inside: true, after: toks(after), ..Default::default() };
        let lets = |s: &mut Sampler, b: u8| {
            let mut l = vec![0.0f32; 300];
            l[b as usize] = 10.0;
            s.processed(&l)[b as usize] > f32::NEG_INFINITY
        };
        let write = |s: &mut Sampler, text: &str| {
            for b in text.bytes() {
                let mut l = vec![0.0f32; 300];
                l[b as usize] = 10.0;
                assert_eq!(s.sample(&l), u32::from(b), "{text:?}");
            }
        };
        let mut s = Sampler::new(Params { constraint: Some(c.clone()), thinking: Some(thinking("")), ..Params::default() }, &[]);
        write(&mut s, "any words, a / and a > too");
        assert!(s.proc().is_none() && lets(&mut s, b'x'), "no mask while the model thinks");
        write(&mut s, "/>");
        assert!(!lets(&mut s, b'x') && lets(&mut s, b'7'), "the grammar holds from the token after the mark");
        // (a family whose answer has an opening of its own after the mark: the grammar waits for it too)
        let mut s = Sampler::new(Params { constraint: Some(c), thinking: Some(thinking("<answer>")), ..Params::default() }, &[]);
        write(&mut s, "words/>");
        assert!(s.proc().is_none() && lets(&mut s, b'x'), "the mark alone does not start it");
        for t in toks("<answer>") {
            assert!(lets(&mut s, b'x'));
            s.forced(t);
        }
        assert!(!lets(&mut s, b'x') && lets(&mut s, b'7'), "it holds from the token after the family's opening");
    }

    /// Marks that are special tokens of the model's (GLM's, where its tokenizer has them so) are held by their ids: the grammar writes each as its token (`<[id]>`), which
    /// the same characters written as text are not; the sampler starts the calls' grammar at the opening mark's token and lets go of it at the closing mark's, and a text
    /// that spells the opening mark starts nothing. A text value runs to the special token that ends it. A forced call's grammar goes on from the opening the prompt ends with.
    #[test]
    fn marks_that_are_special_tokens_are_held_by_their_ids() {
        use crate::sampler::{Params, Sampler};
        let tools = glyd_gpu::json::parse(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]"#,
        )
        .unwrap();
        let tools = tools.as_array().unwrap();
        let marks = ["<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<|end|>"];
        let special = |n: &str| [&[TokTrie::SPECIAL_TOKEN_MARKER][..], n.as_bytes()].concat();
        let g = Grammars::new((0..=255u8).map(|b| vec![b]).chain(marks.iter().map(|m| special(m))).collect(), &[262], 300).unwrap();
        let id = |m: &str| 256 + marks.iter().position(|x| *x == m).unwrap() as u32;
        let row = crate::tools::Row::glm();
        let ids: Vec<(String, u32)> = marks[..6].iter().map(|m| (m.to_string(), id(m))).collect();
        let mut ids_longest = ids.clone();
        ids_longest.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let hold = Hold { ids: &ids_longest, free: false };
        let lark = auto_grammar_with(tools, &row, hold).unwrap();
        assert!(lark.contains(&format!("<[{}]>", id("</tool_call>"))) && !lark.contains("\"</tool_call>\""), "{lark}");
        // (a token of the text, or a mark's token)
        enum T<'a> {
            Text(&'a str),
            Mark(&'a str),
        }
        let toks = |items: &[T]| -> Vec<u32> {
            items
                .iter()
                .flat_map(|t| match t {
                    T::Text(s) => s.bytes().map(u32::from).collect::<Vec<_>>(),
                    T::Mark(m) => vec![id(m)],
                })
                .collect()
        };
        let call = [
            T::Text("get_weather"),
            T::Mark("<arg_key>"),
            T::Text("city"),
            T::Mark("</arg_key>"),
            T::Mark("<arg_value>"),
            T::Text("Paris </arg_value> <b>"),
            T::Mark("</arg_value>"),
            T::Mark("<arg_key>"),
            T::Text("days"),
            T::Mark("</arg_key>"),
            T::Mark("<arg_value>"),
            T::Text("3"),
            T::Mark("</arg_value>"),
            T::Mark("</tool_call>"),
        ];
        // (the grammar alone: the call, its marks by their tokens, whole at its end; a mark's characters as text are not the mark)
        let c = g.compile(&Spec::Grammar(lark.clone())).unwrap_or_else(|e| panic!("{e}\n{lark}"));
        let mut gram = c.start();
        for (i, t) in toks(&call).into_iter().enumerate() {
            assert!(gram.allowed()[t as usize], "token {i} ({t}) is not allowed\n{lark}");
            gram.consume(t);
        }
        assert!(gram.accepting());
        let mut gram = c.start();
        for t in toks(&[T::Text("get_weather")]) {
            gram.consume(t);
        }
        assert!(!gram.allowed()[b'<' as usize] && gram.allowed()[id("<arg_key>") as usize], "after the name, a key's mark is its token");
        // (the sampler: the opening mark's token starts the grammar, its characters do not; the closing mark's token lets it go)
        let calls = Arc::new(g.calls(&lark, "<tool_call>", "</tool_call>", &ids_longest).unwrap());
        let lets = |s: &mut Sampler, t: u32| {
            let mut l = vec![0.0f32; 300];
            l[t as usize] = 10.0;
            s.processed(&l)[t as usize] > f32::NEG_INFINITY
        };
        let write = |s: &mut Sampler, items: &[T]| {
            for t in toks(items) {
                let mut l = vec![0.0f32; 300];
                l[t as usize] = 10.0;
                assert_eq!(s.sample(&l), t);
            }
        };
        let mut s = Sampler::new(Params { calls: Some(calls.clone()), ..Params::default() }, &[]);
        write(&mut s, &[T::Text("Write <tool_call> to call. ")]);
        assert!(s.proc().is_none() && lets(&mut s, u32::from(b'x')), "the mark's characters start no grammar");
        write(&mut s, &[T::Mark("<tool_call>")]);
        assert!(s.proc().is_some() && !lets(&mut s, u32::from(b'x')) && lets(&mut s, u32::from(b'g')), "the mark's token starts it");
        write(&mut s, &call);
        assert!(s.proc().is_none() && lets(&mut s, u32::from(b'x')), "free again after the closing mark's token");
        // (a forced call: the prompt ends with the opening and the name)
        let opening = row.forced(&crate::tools::ToolChoice::Named("get_weather".into())).unwrap();
        let forced = forced_grammar_with(tools, Some("get_weather"), &row, &opening, hold).unwrap();
        let c = g.compile(&Spec::Grammar(forced.clone())).unwrap_or_else(|e| panic!("{e}\n{forced}"));
        let mut gram = c.start();
        for t in toks(&call[1..]) {
            assert!(gram.allowed()[t as usize], "{t}\n{forced}");
            gram.consume(t);
        }
        assert!(gram.accepting());
    }

    /// The envelope alone (`--tool-strict function`, `Hold::free`): in every family's markup the grammar holds the call's marks and a function of the request (a function it
    /// has not is refused where its name goes wrong), and takes arguments its schema would not (a key the schema has not, an integer written as text), which the reader
    /// reads; a tool that says `"strict": true` has its arguments held to its schema still.
    #[test]
    fn the_envelope_alone_holds_the_markup_and_the_function() {
        use crate::tools::{extract, Row};
        let tools = |strict: &str| {
            glyd_gpu::json::parse(&format!(
                r#"[{{"type":"function","function":{{"name":"get_weather"{strict},"parameters":{{"type":"object","properties":{{"city":{{"type":"string"}},"days":{{"type":"integer"}}}},"required":["city"]}}}}}}]"#
            ))
            .unwrap()
            .as_array()
            .unwrap()
            .to_vec()
        };
        let (free, pinned) = (tools(""), tools(r#","strict":true"#));
        let g =
            Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300).unwrap();
        let (dsml, atem, made_up) = (tags_of(Row::dsml()), tags_of(Row::atem()), tags_of(crate::tools::tests::made_up()));
        let kimi = Row::kimi_tags();
        // (each family's call after its opening mark, with a key the schema has not and an integer as text; where the call goes wrong for a function it has not)
        let cases: Vec<(Row, String, String)> = vec![
            (Row::hermes(), "\n{\"name\": \"get_weather\", \"arguments\": {\"town\": \"Paris\", \"days\": \"three\"}}\n</tool_call>".into(), "\n{\"name\": \"get_t".into()),
            (
                Row::xml(),
                "\n<function=get_weather>\n<parameter=town>\nParis\n</parameter>\n<parameter=days>\nthree\n</parameter>\n</function>\n</tool_call>".into(),
                "\n<function=get_t".into(),
            ),
            (
                Row::glm(),
                "get_weather\n<arg_key>town</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>three</arg_value>\n</tool_call>".into(),
                "get_t".into(),
            ),
            (
                Row::dsml(),
                format!("\n{}get_weather\">\n<｜DSML｜parameter name=\"town\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"true\">three</｜DSML｜parameter>\n</｜DSML｜invoke>\n{}", dsml.func, dsml.close),
                format!("\n{}get_t", dsml.func),
            ),
            (
                Row::atem(),
                format!("\n{}get_weather\">\n<atem:parameter name=\"town\">Paris</atem:parameter>\n<atem:parameter name=\"days\">three</atem:parameter>\n</atem:invoke>\n{}", atem.func, atem.close),
                format!("\n{}get_t", atem.func),
            ),
            (
                kimi.clone(),
                "<|open|>call tool=\"get_weather\" index=\"1\"<|sep|><|open|>argument key=\"town\" type=\"string\"<|sep|>Paris<|close|>argument<|sep|><|open|>argument key=\"days\" type=\"string\"<|sep|>three<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>".into(),
                "<|open|>call tool=\"get_t".into(),
            ),
            (
                crate::tools::tests::made_up(),
                format!("\n{}get_weather>>\n<<arg town as=text>>Paris<</arg>>\n<<arg days as=json>>\"three\"<</arg>>\n<</fn>>\n{}", made_up.func, made_up.close),
                format!("\n{}get_t", made_up.func),
            ),
        ];
        let takes = |lark: &str, text: &str| {
            let mut gram = g.compile(&Spec::Grammar(lark.to_string())).unwrap_or_else(|e| panic!("{e}\n{lark}")).start();
            for (i, &b) in text.as_bytes().iter().enumerate() {
                if !gram.allowed()[b as usize] {
                    return (i, false);
                }
                gram.consume(b as u32);
            }
            (text.len(), gram.accepting())
        };
        for (row, call, wrong) in cases {
            let envelope = auto_grammar_with(&free, &row, Hold { ids: &[], free: true }).unwrap();
            assert_eq!(takes(&envelope, &call), (call.len(), true), "{}: {call:?}\n{envelope}", row.name);
            assert_eq!(takes(&envelope, &wrong).0, wrong.len() - 1, "{}: a function the request has not\n{envelope}", row.name);
            // (the schema's grammar refuses the same call, and so does the envelope's of a tool that says strict)
            for (tools, hold) in [(&free, Hold::default()), (&pinned, Hold { ids: &[], free: true })] {
                let lark = auto_grammar_with(tools, &row, hold).unwrap();
                assert!(takes(&lark, &call).0 < call.len(), "{}: {call:?} is not the schema's\n{lark}", row.name);
            }
            // (the reader reads what the envelope let through, the call's own key among its arguments)
            if row.raw.is_none() && row.name != "xtml" {
                let e = extract(&format!("{}{call}", row.call.open()), &row, &free);
                assert!(e.called && e.calls[0].name == "get_weather" && e.calls[0].arguments.contains("\"town\": \"Paris\""), "{}: {e:?}", row.name);
            }
        }
    }

    /// A parameter limited by an `enum` and given no `type` (as clients write them) is text to the readers of the XML, GLM, DSML and Atem calls: the grammar lets a model write one
    /// of its values as text and nothing else (not the value in JSON quotes, which the reader would keep as part of the text), and the reader reads that value. The client
    /// matrix's `get_time` found it on a GPU: a random model wrote `"CET"` and the call's zone was the five characters.
    #[test]
    fn an_enum_parameter_is_one_of_its_values_as_text() {
        use crate::tools::{extract, Row, ToolChoice};
        let tools = glyd_gpu::json::parse(
            r#"[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"zone":{"enum":["UTC","CET"]},"n":{"type":"integer","enum":[1,2]}},"required":["zone"]}}}]"#,
        )
        .unwrap();
        let tools = tools.as_array().unwrap();
        let g =
            Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300).unwrap();
        let (dsml, atem) = (tags_of(Row::dsml()), tags_of(Row::atem()));
        let cases: Vec<(Row, String, String)> = vec![
            (
                Row::xml(),
                "<parameter=zone>\nCET\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>".into(),
                "<parameter=zone>\n\"".into(),
            ),
            (
                Row::glm(),
                "\n<arg_key>zone</arg_key>\n<arg_value>CET</arg_value>\n<arg_key>n</arg_key>\n<arg_value>2</arg_value>\n</tool_call>".into(),
                "\n<arg_key>zone</arg_key>\n<arg_value>\"".into(),
            ),
            (
                Row::dsml(),
                format!("<｜DSML｜parameter name=\"zone\" string=\"true\">CET</｜DSML｜parameter>\n<｜DSML｜parameter name=\"n\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜invoke>\n{}", dsml.close),
                "<｜DSML｜parameter name=\"zone\" string=\"true\">\"".into(),
            ),
            (
                Row::atem(),
                format!("<atem:parameter name=\"zone\">CET</atem:parameter>\n<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n{}", atem.close),
                "<atem:parameter name=\"zone\">\"".into(),
            ),
        ];
        for (format, good, quoted) in cases {
            let lark = grammar_of(tools, Some("get_time"), &format).unwrap();
            let c = g.compile(&Spec::Grammar(lark.clone())).unwrap_or_else(|e| panic!("{}: {e}\n{lark}", format.name));
            // (the bytes of `text` the grammar takes from its start, and whether it is whole there)
            let takes = |text: &str| {
                let mut gram = c.start();
                for (i, &b) in text.as_bytes().iter().enumerate() {
                    if !gram.allowed()[b as usize] {
                        return (i, false);
                    }
                    gram.consume(b as u32);
                }
                (text.len(), gram.accepting())
            };
            assert_eq!(takes(&good), (good.len(), true), "{}: {good:?}\n{lark}", format.name);
            assert_eq!(takes(&quoted).0, quoted.len() - 1, "{}: a quote opens the value\n{lark}", format.name);
            let e = extract(&format!("{}{good}", format.forced(&ToolChoice::Named("get_time".into())).unwrap()), &format, tools);
            assert!(e.called && e.calls.len() == 1, "{}: {e:?}", format.name);
            let args = glyd_gpu::json::parse(&e.calls[0].arguments).unwrap();
            assert_eq!(args.get("zone").and_then(glyd_gpu::json::Value::as_str), Some("CET"), "{}: {e:?}", format.name);
            assert_eq!(args.get("n").map(glyd_gpu::json::to_compact).as_deref(), Some("2"), "{}: {e:?}", format.name);
        }
    }

    /// The mask an engine is handed for the next step is the one the sequence's draw then takes, before and after the draw has it, and the sampler offers it only where its draw looks at the candidates.
    #[test]
    fn the_mask_an_engine_puts_on_the_gpu_is_the_draws() {
        use crate::sampler::{Params, Sampler};
        let c = grammars().compile(&Spec::Choice(vec!["abc".into(), "yes".into()])).unwrap();
        let mut g = c.start();
        let bits = |m: &SimpleVob| (0..m.len()).map(|i| m.is_allowed(i as u32)).collect::<Vec<_>>();
        // (at the start: the worker's, waited for)
        let first = bits(&g.handle().expect("a handle at the start").words().unwrap());
        assert_eq!(first, g.allowed());
        // (after the draw has the mask it is the same one, ready)
        assert_eq!(bits(&g.handle().unwrap().words().unwrap()), first);
        g.consume(id("abc"));
        assert!(matches!(g.handle(), Some(MaskHandle::Pending(_))));
        let after = bits(&g.handle().unwrap().words().unwrap());
        assert_eq!(after, g.allowed());
        assert!(after[end() as usize] && after.iter().filter(|&&x| x).count() == 1);
        // the sampler: whatever the draw, what the GPU puts on the row holds the grammar's mask (the row's width wider than the grammar's: the rest taken out); none with no grammar
        let width = vocab().len() + 5;
        for (temperature, top_k) in [(0.0, 0), (0.8, 40), (0.8, 0), (0.8, 65)] {
            let mut s = Sampler::new(Params { temperature, top_k, constraint: Some(c.clone()), ..Params::default() }, &[]);
            let r = s.proc().expect("a grammar's mask").resolve(width);
            assert_eq!(
                (0..width).map(|t| r.allows(t)).collect::<Vec<_>>(),
                (0..width).map(|t| t < first.len() && first[t]).collect::<Vec<_>>(),
                "temperature {temperature} top_k {top_k}"
            );
        }
        assert!(Sampler::new(Params { temperature: 0.8, top_k: 40, ..Params::default() }, &[]).proc().is_none());
    }

    /// A GPU's view of the row with the grammar's mask put on it (and the penalties, a bias, the tokens held back: `Proc`) gives the token the whole row gives, at every place of a
    /// grammar and whatever the draw: temperature 0, a top-k, a top-p, a min-p, a draw over the whole row, never reading the row; the row the GPU makes is the host's bit for bit at
    /// every step (`emu::draw`).
    #[test]
    fn a_draw_from_the_candidates_is_the_draw_from_the_row() {
        use crate::sampler::{emu, Params, Sampler};
        let c = grammars()
            .compile(&Spec::JsonSchema(
                r#"{"type":"object","properties":{"ab":{"type":"integer"},"yes":{"type":"boolean"}},"required":["ab"],"additionalProperties":false}"#.into(),
            ))
            .unwrap();
        let width = vocab().len() + 5;
        let (mut some, mut none) = (0, 0);
        for (temperature, top_k, top_p, min_p) in [
            (0.0, 0, 1.0, 0.0),
            (0.9, 1, 1.0, 0.0),
            (0.9, 5, 1.0, 0.0),
            (1.2, 40, 0.9, 0.0),
            (0.9, 64, 1.0, 0.1),
            (1.0, 0, 0.9, 0.0),
            (1.0, 0, 1.0, 0.05),
            (0.8, 0, 1.0, 0.0),
            (1.0, 100, 1.0, 0.0),
        ] {
            for (seed, (rep, pres, bias)) in [(1.0, 0.0, vec![]), (1.3, 0.0, vec![]), (1.0, 0.7, vec![(id("ab"), 2.0f32)]), (0.9, -0.4, vec![(end(), -5.0)])]
                .into_iter()
                .cycle()
                .take(12)
                .enumerate()
            {
                let p = Params {
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    seed: seed as u64,
                    repetition_penalty: rep,
                    presence_penalty: pres,
                    logit_bias: bias,
                    constraint: Some(c.clone()),
                    ..Params::default()
                };
                let (mut by_top, mut by_row) = (Sampler::new(p.clone(), &[id("ab"), 3]), Sampler::new(p, &[id("ab"), 3]));
                // (the grammar is walked as far as it goes, the same tokens in both)
                for step in 0..40 {
                    let row: Vec<f32> = (0..width).map(|t| (((t * 7919 + step * 31 + seed * 13) % 211) as f32 / 8.0).floor() / 4.0 - 3.0).collect();
                    let (got, read) = emu::draw(&mut by_top, &row);
                    let want = by_row.sample(&row);
                    assert_eq!(got, want, "temperature {temperature} top_k {top_k} top_p {top_p} min_p {min_p} seed {seed} step {step}");
                    if read {
                        none += 1;
                    } else {
                        some += 1;
                    }
                    if got == end() {
                        break;
                    }
                }
            }
        }
        assert!(some > 500 && none == 0, "{some} draws from the GPU's view, {none} from the row");
    }

    /// The masks behind guesses (`Gram::ahead`) are those the grammar has once it has taken them, one after another; behind a guess it bars, and behind an end token, there is nothing but the end tokens;
    /// and the sequence's own matcher stands where it stood, whatever was guessed and however often.
    #[test]
    fn the_masks_behind_guesses_are_those_behind_the_same_tokens() {
        let c = grammars().compile(&Spec::Regex("(ab|ba|c[0-9])+x".into())).unwrap();
        let id = |s: &str| vocab().iter().position(|b| b == s.as_bytes()).unwrap() as u32;
        let words = |m: &MaskHandle| m.words().map(|m| m.as_slice().to_vec());
        let ends_alone = |m: &MaskHandle| m.words().is_none_or(|m| (0..m.len() as u32).all(|t| m.is_allowed(t) == (t == end())));
        let (mut own, mut other) = (c.start(), c.start());
        for (said, guesses) in [("a", ["b", "c", "5"]), ("b", ["b", "a", "x"]), ("c", ["9", "x", "a"]), ("7", ["a", "a", "b"]), ("x", ["a", "b", "a"])] {
            assert_eq!(own.mask().as_slice(), other.mask().as_slice(), "before {said}");
            own.consume(id(said));
            other.consume(id(said));
            for _ in 0..2 {
                let toks: Vec<u32> = guesses.iter().map(|g| id(g)).collect();
                let ahead = own.ahead(&toks);
                assert_eq!(ahead.len(), 3);
                // (the same by a matcher of its own that takes them)
                let mut by = c.start_with(other.taken.clone());
                let mut barred = false;
                for (&t, m) in toks.iter().zip(&ahead) {
                    barred |= !by.mask().is_allowed(t);
                    if barred {
                        assert!(ends_alone(m), "behind {said} and {guesses:?}: a mask behind a token the grammar bars");
                        continue;
                    }
                    by.consume(t);
                    assert_eq!(words(m), Some(by.mask().as_slice().to_vec()), "behind {said} and {guesses:?}, up to {t}");
                }
            }
            assert!(ends_alone(&own.ahead(&[end(), id("a")])[1]));
        }
    }

    /// A least length does not hold a reply that the grammar has ended past its end: the end token is chosen where nothing else may be.
    #[test]
    fn a_least_length_does_not_outlast_the_grammar() {
        use crate::sampler::{Params, Sampler};
        let c = grammars().compile(&Spec::Choice(vec!["ab".into()])).unwrap();
        let width = vocab().len() + 5;
        let mut s = Sampler::new(Params { temperature: 0.0, min_tokens: 10, constraint: Some(c), ..Params::default() }, &[]);
        s.set_suppress(vec![end()]);
        let logits = vec![0.0f32; width];
        let said: Vec<u32> = (0..4).map(|_| s.sample(&logits)).collect();
        let at = said.iter().position(|&t| t == end()).expect("the reply ended");
        let text: Vec<u8> = said[..at].iter().flat_map(|&t| vocab()[t as usize].clone()).collect();
        assert_eq!(text, b"ab");
        assert!(said[at..].iter().all(|&t| t == end()));
        // (the same where the GPU puts the grammar and the held-back end on the row: the end put back at 0, the penalties after, as the host does)
        let c = grammars().compile(&Spec::Choice(vec!["ab".into()])).unwrap();
        for (temperature, rep) in [(0.0, 1.0), (0.0, 1.5), (0.7, 1.2)] {
            let p = Params { temperature, repetition_penalty: rep, min_tokens: 10, constraint: Some(c.clone()), seed: 4, ..Params::default() };
            let (mut a, mut b) = (Sampler::new(p.clone(), &[end()]), Sampler::new(p, &[end()]));
            a.set_suppress(vec![end()]);
            b.set_suppress(vec![end()]);
            for step in 0..4 {
                let (got, read) = crate::sampler::emu::draw(&mut a, &logits);
                assert_eq!((got, read), (b.sample(&logits), false), "temperature {temperature} repetition {rep} step {step}");
            }
        }
    }

    /// A token the grammar does not allow is never drawn, so a draft of it is never kept.
    #[test]
    fn a_token_is_drawn_only_where_the_grammar_allows_it() {
        use crate::sampler::{Params, Sampler};
        let c = grammars().compile(&Spec::Choice(vec!["abc".into()])).unwrap();
        let width = vocab().len() + 5;
        let mut s = Sampler::new(Params { temperature: 1.0, constraint: Some(c), seed: 3, ..Params::default() }, &[]);
        let logits = vec![0.0f32; width];
        let t = s.sample(&logits);
        assert!(t != id("yes"));
        assert_eq!(vocab()[t as usize][0], b'a');
    }

    #[test]
    fn a_bad_grammar_is_said() {
        let g = grammars();
        assert!(g.compile(&Spec::JsonSchema("{".into())).is_err());
        assert!(g.compile(&Spec::Regex("(".into())).is_err());
        assert!(g.compile(&Spec::Grammar("start: nothing".into())).is_err());
        assert!(g.compile(&Spec::Choice(Vec::new())).is_err());
        assert!(g.compile(&Spec::JsonSchema(r##"{"type":"object","properties":{"a":{"$ref":"#/nowhere"}}}"##.into())).is_err());
    }

    #[test]
    fn the_end_tokens_are_allowed_where_the_grammar_is_whole_and_not_before() {
        let c = grammars().compile(&Spec::Choice(vec!["ab".into()])).unwrap();
        let mut g = c.start();
        let before = g.allowed();
        assert!(!before[end() as usize]);
        assert!(!g.accepting());
        g.consume(id("ab"));
        let after = g.allowed();
        assert!(g.accepting());
        assert_eq!(after.iter().filter(|&&x| x).count(), 1);
        assert!(after[end() as usize]);
    }

    #[test]
    fn matchers_of_one_grammar_are_apart() {
        let c = grammars().compile(&Spec::Choice(vec!["ab".into(), "no".into()])).unwrap();
        let (mut a, mut b) = (c.start(), c.start());
        a.consume(id("ab"));
        assert!(a.accepting() && !b.accepting());
        b.consume(id("no"));
        assert!(b.accepting());
    }

    #[test]
    fn forced_calls_have_grammars_of_their_tools() {
        let tools = glyd_gpu::json::parse(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},
                {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]"#,
        )
        .unwrap();
        let tools = tools.as_array().unwrap();
        let g = grammars();
        for (format, named) in [
            (crate::tools::Row::hermes(), Some("get_weather")),
            (crate::tools::Row::hermes(), None),
            (crate::tools::Row::xml(), Some("get_weather")),
            (crate::tools::Row::xml(), None),
        ] {
            let lark = grammar_of(tools, named, &format).unwrap();
            g.compile(&Spec::Grammar(lark.clone())).unwrap_or_else(|e| panic!("{} {named:?}: {e}\n{lark}", format.name));
        }
        assert!(grammar_of(tools, Some("nope"), &crate::tools::Row::hermes()).is_none());
        // a named hermes call, after its opening: the arguments, as the schema says, and the close
        let lark = grammar_of(tools, Some("get_weather"), &crate::tools::Row::hermes()).unwrap();
        let c = g.compile(&Spec::Grammar(lark)).unwrap();
        let (text, ended) = walk(&c, &[id("yes")], 300);
        assert!(ended, "{text}");
        let body = text.strip_suffix("}\n</tool_call>").unwrap_or_else(|| panic!("{text}"));
        let v: serde_json::Value = serde_json::from_str(body).unwrap();
        assert!(v["city"].is_string(), "{text}");
    }

    /// A forced call whose text value ends in tokens that each hold part of its closing mark (`\n`, `</`, `parameter`, `>`, `\n`, as a model writes it) is taken whole,
    /// with no word on the standard error: the value's end is a suffix of its lexeme, not a hidden stop that the engine would have to take back. Before, llguidance
    /// said "can't backtrack over ...; this may confuse the model" at every such call (the reply's text was the model's own either way). The call runs in a child
    /// process, whose standard error is read here.
    #[test]
    fn a_value_whose_closing_mark_is_in_several_tokens_is_taken_without_a_word() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "constrain::tests::child_takes_a_value_whose_closing_mark_is_in_several_tokens", "--nocapture", "--test-threads", "1"])
            .env("GLYD_CONSTRAIN_CHILD", "1")
            .output()
            .unwrap();
        let (said, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains("1 passed"), "{said}{err}");
        assert!(!err.contains("backtrack") && !err.contains("Warning"), "{err}");
    }

    /// The child of `a_value_whose_closing_mark_is_in_several_tokens_is_taken_without_a_word` (nothing where it is not one).
    #[test]
    fn child_takes_a_value_whose_closing_mark_is_in_several_tokens() {
        use crate::tools::{extract, Row, ToolChoice};
        if std::env::var_os("GLYD_CONSTRAIN_CHILD").is_none() {
            return;
        }
        let tools = glyd_gpu::json::parse(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#,
        )
        .unwrap();
        let tools = tools.as_array().unwrap();
        let mut bytes: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let words = ["</", "parameter", "Paris"];
        bytes.extend(words.iter().map(|w| w.as_bytes().to_vec()));
        bytes.push([&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat());
        let end = bytes.len() as u32 - 1;
        let word = |w: &str| 256 + words.iter().position(|x| *x == w).unwrap() as u32;
        let g = Grammars::new(bytes, &[end], 300).unwrap();
        let row = Row::xml();
        let opening = row.forced(&ToolChoice::Named("get_weather".into())).unwrap();
        let c = g.compile(&Spec::Grammar(forced_grammar(tools, Some("get_weather"), &row, &opening).unwrap())).unwrap();
        // (the model's tokens, the longest word first as a tokenizer takes them: the value's closing mark is `\n`, `</`, `parameter`, `>`, `\n`)
        let call = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let mut toks = Vec::new();
        let mut rest = call;
        while let Some(b) = rest.bytes().next() {
            let w = words.iter().filter(|w| rest.starts_with(**w)).max_by_key(|w| w.len());
            toks.push(w.map_or(u32::from(b), |w| word(w)));
            rest = &rest[w.map_or(1, |w| w.len())..];
        }
        assert_eq!(toks[toks.len() - 27..toks.len() - 22], [u32::from(b'\n'), word("</"), word("parameter"), u32::from(b'>'), u32::from(b'\n')], "{toks:?}");
        let mut gram = c.start();
        let mut text = String::new();
        for t in toks {
            assert!(gram.allowed()[t as usize], "token {t} is not allowed after {text:?}");
            gram.consume(t);
            text.push_str(&match t {
                0..=255 => (t as u8 as char).to_string(),
                _ => words[(t - 256) as usize].to_string(),
            });
        }
        assert!(gram.accepting(), "{text:?}");
        // (the arguments are the model's text, read back as written)
        let e = extract(&format!("{opening}{text}"), &row, tools);
        assert!(e.called && e.calls[0].arguments.contains("\"city\": \"Paris\""), "{e:?}");
    }

    /// A call is held to its schema's `required` in every call format, as the JSON grammar holds an object of the schema: a call that closes with a required key left
    /// out is not taken, forced or made by the model itself, and a model that would close the call at once (it likes the call's closing marks best, then the end, then
    /// a `}`) writes every required key, a nested object's too, and may leave the optional one out. Each format's call is read back by its reader. A random model of
    /// the Qwen3.8 layout wrote `{}` for such a tool at 17 of 20 seeds when the XML grammar took the parameters in any number.
    #[test]
    fn a_call_holds_the_required_keys_in_every_format() {
        use crate::tools::{extract, Row, Shape, ToolChoice};
        let tools = glyd_gpu::json::parse(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"units":{"enum":["C","F"]},"city":{"type":"string","enum":["Paris","Rome"]},"days":{"type":"integer","minimum":1,"maximum":9},"opts":{"type":"object","properties":{"hourly":{"type":"boolean"}},"required":["hourly"]}},"required":["city","days","opts"]}}}]"#,
        )
        .unwrap();
        let tools = tools.as_array().unwrap();
        let g =
            Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300).unwrap();
        // (what closes a call from where its arguments begin: an object's brace and the block's close for JSON, the function's close and the block's else)
        let closing = |row: &Row| match &row.call {
            Shape::Json { close, .. } => format!("}}}}{}{close}", row.sep),
            Shape::Tagged(t) if t.bare => t.func_end.clone(),
            Shape::Tagged(t) if t.one_per_block => format!("{}{}{}", t.func_end, row.sep, t.close),
            Shape::Tagged(t) => format!("{}{}", t.func_end, t.close),
            Shape::Pairs { close, .. } => close.clone(),
            Shape::Func { close, .. } => format!("}}{close}"),
        };
        let rows = [
            Row::hermes(),
            Row::ergo(),
            Row::xml(),
            Row::glm(),
            Row::dsml(),
            Row::dsml_v41(),
            Row::atem(),
            Row::kimi_tags(),
            Row::gemma_calls(),
            crate::tools::tests::made_up(),
            crate::chat::Chat::from_template(include_str!("../tests/fixtures/chat_minicpm5.jinja")).unwrap().derive_row().unwrap(),
        ];
        // (the bytes of `text` a grammar takes from its start, and whether it is whole there)
        let takes = |c: &Arc<Constraint>, text: &str| {
            let mut gram = c.start();
            for (i, &b) in text.as_bytes().iter().enumerate() {
                if !gram.allowed()[b as usize] {
                    return (i, false);
                }
                gram.consume(b as u32);
            }
            (text.len(), gram.accepting())
        };
        // (a model that would close the call at once: the next byte of the closing marks (after what it has written of them), else the end, else a `}`; no white
        // space; any other byte by a fixed liking. What the grammar lets it write, from `start`)
        let close_early = |c: &Arc<Constraint>, start: &str, close: &str| -> String {
            let mut gram = c.start();
            for &b in start.as_bytes() {
                gram.consume(u32::from(b));
            }
            let mut out: Vec<u8> = Vec::new();
            for step in 0..600usize {
                let next = (0..close.len()).rev().find(|&k| out.ends_with(&close.as_bytes()[..k])).map_or(close.as_bytes()[0], |k| close.as_bytes()[k]);
                let mut logits: Vec<f32> = (0..300usize)
                    .map(|t| match t {
                        256 => 9.0,
                        t if t == usize::from(b'}') => 8.0,
                        t if t < 256 && (t as u8).is_ascii_whitespace() => -5.0,
                        t => ((t * 2654435761 + step * 40503) % 1000) as f32 / 1000.0,
                    })
                    .collect();
                logits[usize::from(next)] = 10.0;
                gram.apply(&mut logits);
                let (best, _) = logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a });
                if best == 256 {
                    return String::from_utf8(out).unwrap();
                }
                gram.consume(best as u32);
                out.push(best as u8);
            }
            panic!("the call did not end: {:?}", String::from_utf8_lossy(&out));
        };
        for row in rows {
            let name = row.name.clone();
            let opening = row.forced(&ToolChoice::Named("get_weather".into())).unwrap();
            let close = closing(&row);
            // (the call with no argument: a JSON object's `{}`, the function's close at once in the others)
            let empty = format!("{}{close}", if matches!(row.call, Shape::Json { .. }) { "{" } else { "" });
            let forced = forced_grammar(tools, Some("get_weather"), &row, &opening).unwrap_or_else(|| panic!("{name}: no grammar"));
            let forced = g.compile(&Spec::Grammar(forced.clone())).unwrap_or_else(|e| panic!("{name}: {e}\n{forced}"));
            // (a call the model makes itself: its grammar from the block's opening mark, the same function opened)
            let after_mark = opening.strip_prefix(&format!("{}{}", row.gap, row.call.open())).unwrap().to_string();
            let auto = auto_grammar(tools, &row).unwrap_or_else(|| panic!("{name}: no grammar of its own calls"));
            let auto = g.compile(&Spec::Grammar(auto.clone())).unwrap_or_else(|e| panic!("{name}: {e}\n{auto}"));
            for (how, c, start) in [("forced", &forced, String::new()), ("its own", &auto, after_mark.clone())] {
                let (n, whole) = takes(c, &format!("{start}{empty}"));
                assert!(!whole, "{name} {how}: a call with no argument was taken");
                assert!(n >= start.len(), "{name} {how}: the call's opening was not taken ({n} bytes of {:?})", format!("{start}{empty}"));
                let walked = close_early(c, &start, &close);
                assert!(walked.ends_with(&close), "{name} {how}: {walked:?}");
                let text = format!("{opening}{walked}");
                let words: Vec<String> = match &row.call {
                    // (Kimi-K3's tags and Gemma 4's calls are read by their families' readers: the keys as they write them)
                    Shape::Tagged(t) if row.name == "xtml" => ["city", "days", "opts"].map(|k| format!("{}{k}\"", t.param)).to_vec(),
                    Shape::Func { .. } => ["city:", "days:", "opts:{hourly:"].map(str::to_string).to_vec(),
                    _ => {
                        let e = extract(&text, &row, tools);
                        assert!(e.called && e.calls.len() == 1 && e.calls[0].name == "get_weather", "{name} {how}: {text:?}: {e:?}");
                        let args = glyd_gpu::json::parse(&e.calls[0].arguments).unwrap();
                        let city = args.get("city").and_then(glyd_gpu::json::Value::as_str);
                        let days = args.get("days").and_then(glyd_gpu::json::Value::as_u64);
                        let hourly = args.get("opts").and_then(|o| o.get("hourly")).and_then(glyd_gpu::json::Value::as_bool);
                        assert!(matches!(city, Some("Paris" | "Rome")), "{name} {how}: {text:?}: {}", e.calls[0].arguments);
                        assert!(days.is_some_and(|d| (1..=9).contains(&d)) && hourly.is_some(), "{name} {how}: {text:?}: {}", e.calls[0].arguments);
                        Vec::new()
                    }
                };
                for w in words {
                    assert!(walked.contains(&w), "{name} {how}: {w:?} is not in {walked:?}");
                }
            }
        }
    }

    /// The tokenizers of the model families, from the directories `GLYD_TEST_TOKENIZERS` names (separated by `:`; a model's directory with its tokenizer.json or tiktoken.model, and its config.json): each writes a JSON
    /// document, as it tokenizes it, and the grammar of the document's schema allows every token and ends accepting. Skipped where the variable is not set.
    #[test]
    fn every_tokenizer_writes_json_the_grammar_allows() {
        let Some(dirs) = std::env::var_os("GLYD_TEST_TOKENIZERS") else { return };
        let schema = r#"{"type":"object","properties":{"name":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}},"n":{"type":"integer"},"x":{"type":"number"},"ok":{"type":"boolean"},"kind":{"enum":["a","b"]},"nested":{"type":"object","properties":{"k":{"type":"null"}}}},"required":["name"]}"#;
        let doc = r#"{"name": "Zoë \"quoted\" 日本語 😀\n", "tags": ["x", "yz", ""], "n": -12, "x": 3.5e2, "ok": true, "kind": "b", "nested": {"k": null}}"#;
        let compact = doc.replace(": ", ":").replace(", ", ",");
        for dir in std::env::split_paths(&dirs) {
            let tok = crate::tok::Tok::load(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            let g = tok.grammars(tok.vocab_size() + 64).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            let c = g.compile(&Spec::JsonSchema(schema.into())).unwrap();
            for text in [doc, compact.as_str()] {
                let ids = tok.encode_with(text, false).unwrap();
                let mut gram = c.start();
                let (mut total, mut worst) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
                for (i, &t) in ids.iter().enumerate() {
                    let began = std::time::Instant::now();
                    let ok = gram.allowed();
                    total += began.elapsed();
                    worst = worst.max(began.elapsed());
                    assert!(
                        ok[t as usize],
                        "{}: token {i} ({:?}, after {:?}) is not allowed",
                        dir.display(),
                        tok.decode(&[t]).unwrap(),
                        tok.decode(&ids[..i]).unwrap()
                    );
                    gram.consume(t);
                }
                // (what the draw waits for, the allowed tokens as a list included, in a build with no optimization: more than the masks)
                eprintln!("{}: {} tokens, a step waits {:?} on average, {:?} at most", dir.display(), ids.len(), total / ids.len() as u32, worst);
                assert!(gram.accepting(), "{}: the document is not whole", dir.display());
                assert!(gram.allowed().iter().filter(|&&x| x).count() <= 8, "{}: after the document only the end (and white space) may follow", dir.display());
            }
            // the calls a forced tool has, as the formats write them (what follows the call's opening in the prompt)
            let tools = glyd_gpu::json::parse(r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object","properties":{"hourly":{"type":"boolean"}}}},"required":["city"]}}}]"#).unwrap();
            let tools = tools.as_array().unwrap();
            for (format, named, text) in [
                (crate::tools::Row::hermes(), Some("get_weather"), "{\"city\": \"Zürich\", \"days\": 3}}\n</tool_call>"),
                (crate::tools::Row::hermes(), None, "get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"),
                (
                    crate::tools::Row::xml(),
                    Some("get_weather"),
                    "<parameter=city>\nSão Paulo, \"Brazil\"\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"hourly\": true}\n</parameter>\n</function>\n</tool_call>",
                ),
                (crate::tools::Row::xml(), None, "get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"),
                (
                    crate::tools::Row::glm(),
                    Some("get_weather"),
                    "\n<arg_key>city</arg_key>\n<arg_value>Zürich</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>",
                ),
                (crate::tools::Row::glm(), None, "get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>"),
                (
                    crate::tools::Row::dsml(),
                    Some("get_weather"),
                    "<｜DSML｜parameter name=\"city\" string=\"true\">Zürich</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
                ),
                (
                    crate::tools::Row::atem(),
                    None,
                    "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
                ),
            ] {
                let lark = grammar_of(tools, named, &format).unwrap();
                let c = g.compile(&Spec::Grammar(lark)).unwrap_or_else(|e| panic!("{}: {}: {e}", dir.display(), format.name));
                let ids = tok.encode_with(text, false).unwrap();
                let mut gram = c.start();
                for (i, &t) in ids.iter().enumerate() {
                    assert!(gram.allowed()[t as usize], "{}: {} {named:?}: token {i} ({:?}, after {:?}) is not allowed", dir.display(), format.name, tok.decode(&[t]).unwrap(), tok.decode(&ids[..i]).unwrap());
                    gram.consume(t);
                }
                assert!(gram.accepting(), "{}: {} {named:?}: the call is not whole", dir.display(), format.name);
            }
        }
    }
}

#[cfg(test)]
mod gbnf_tests {
    use super::*;

    /// The test vocabulary of the grammar tests: the 256 bytes as tokens 0 to 255, and the end token after them.
    fn grammars() -> Grammars {
        let mut v: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        v.push([&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat());
        Grammars::new(v, &[256], 260).unwrap()
    }

    /// Whether the grammar takes `s` whole: each of its bytes allowed in turn, then the end token.
    fn takes(c: &Arc<Constraint>, s: &str) -> bool {
        let mut g = c.start();
        for &b in s.as_bytes() {
            if !g.mask().is_allowed(b as u32) {
                return false;
            }
            g.consume(b as u32);
        }
        g.mask().is_allowed(256)
    }

    /// vLLM's grammar options on a schema (`json_options`): `disable_any_whitespace` takes the white space out between the JSON's tokens; `disable_additional_properties`
    /// closes each object that lists its properties and says nothing of others, the nested ones too, and leaves one that says alone.
    #[test]
    fn the_grammar_options_hold_json_compact_and_closed() {
        let g = grammars();
        let schema = r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"object","properties":{"c":{"type":"string"}}}},"required":["a"]}"#;
        let with = |compact: bool, closed: bool| g.compile(&Spec::JsonSchema(json_options(schema, compact, closed).unwrap())).unwrap();
        let (free, compact, closed) = (with(false, false), with(true, false), with(false, true));
        assert!(takes(&free, r#"{"a": 1}"#) && takes(&free, r#"{"a":1,"z":2}"#));
        assert!(!takes(&compact, r#"{"a": 1}"#) && takes(&compact, r#"{"a":1,"b":{"c":"x"}}"#));
        assert!(!takes(&closed, r#"{"a":1,"z":2}"#) && !takes(&closed, r#"{"a":1,"b":{"c":"x","z":2}}"#) && takes(&closed, r#"{"a": 1, "b": {"c": "x"}}"#));
        let open = json_options(r#"{"type":"object","properties":{"a":{}},"additionalProperties":true}"#, false, true).unwrap();
        assert!(open.contains(r#""additionalProperties":true"#), "{open}");
        assert!(json_options("{", true, true).unwrap_err().contains("the JSON schema"));
    }

    /// GBNF grammars written for these tests: JSON, a list, arithmetic, chess moves, and the form's other parts (a repetition's bounds, any character, an empty
    /// alternative, comments, a rule over several lines, names with dashes), each with texts its GBNF takes and texts it does not.
    const SET: [(&str, &str, &[&str], &[&str]); 5] = [
        (
            "json",
            r#"# JSON, a character at a time
root    ::= ws value ws
value   ::= object | array | string | number | "true" | "false" | "null"
object  ::= "{" ws ( member ( ws "," ws member )* )? ws "}"
member  ::= string ws ":" ws value
array   ::= "[" ws ( value ( ws "," ws value )* )? ws "]"
string  ::= "\"" ( [^"\\\x00-\x1f] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""
number  ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?
ws      ::= [ \t\n\r]*
"#,
            &[r#"{"a": [1, 2.5e3, true, null], "b": {"c": "d\n\u00e9"}}"#, "[]", " -0.5 ", r#""x""#, "{}", "[{\"k\":\"é\"}]"],
            &["{a: 1}", "[1,]", "01", r#""open"#, r#"{"a" 1}"#, "tru", r#""\x""#, "[1 2]"],
        ),
        (
            "list",
            "root ::= item+\nitem ::= \"- \" word ( \" \" word )* \"\\n\"\nword ::= [a-zA-Z0-9]+\n",
            &["- apples\n", "- green pears\n- 2 figs\n"],
            &["- \n", "apples\n", "- a  b\n", "- x", ""],
        ),
        (
            "arithmetic",
            "root   ::= expr\nexpr   ::= term ( [-+] term )*\nterm   ::= factor ( [*/] factor )*\nfactor ::= number | \"(\" expr \")\" | \"-\" factor\nnumber ::= [0-9]+ ( \".\" [0-9]+ )?",
            &["1+2*3", "(4-1)/-2.5", "((7))", "-(-3)"],
            &["1+", "()", "2**3", "1 + 2", "3."],
        ),
        (
            "chess",
            r#"# moves in algebraic notation, a space between
root       ::= move ( " " move )*
move       ::= ( castle | piece-move | pawn-move ) check?
castle     ::= "O-O" ( "-O" )?
piece-move ::= [KQRBN] [a-h]? [1-8]? "x"? square
pawn-move  ::= ( [a-h] "x" )? square promotion?
promotion  ::= "=" [QRBN]
square     ::= [a-h] [1-8]
check      ::= [+#]
"#,
            &["e4 e5 Nf3 Nc6 Bb5 a6 O-O", "exd8=Q+", "Qh4#", "O-O-O", "Rae1", "Nbxd7"],
            &["e9", "Ki4", "O-O-O-O", "e4  e5", "Px4", "e4 "],
        ),
        (
            "the form's parts",
            "# the form's other parts\nroot ::= greeting   # a comment after a rule\n  | \"x\"{2,3} .\n  | count\ngreeting ::= ( \"hi\" | ) \"!\"\ncount ::=\n  [0-9]{1,} \"-\"\n  [a]{,2} \";\"\n",
            &["hi!", "!", "xx?", "xxxé", "12-;", "7-aa;"],
            &["x!", "xxxxxx", "h!", "-a;", "1-aaa;"],
        ),
    ];

    /// #572: each grammar of the set, read as GBNF and compiled through llguidance, takes the texts its GBNF defines and refuses the others; the same text asked
    /// for again is found in the cache, keyed by its GBNF text as the other forms are by theirs.
    #[test]
    fn gbnf_grammars_take_what_they_define() {
        let g = grammars();
        for (name, text, yes, no) in SET {
            let c = g.compile(&Spec::Gbnf(text.to_string())).unwrap_or_else(|e| panic!("{name}: {e}\n{}", gbnf_to_lark(text).unwrap_or_default()));
            for s in yes {
                assert!(takes(&c, s), "{name} refused {s:?}");
            }
            for s in no {
                assert!(!takes(&c, s), "{name} took {s:?}");
            }
        }
        let n = g.compiled();
        assert!(g.compile(&Spec::Gbnf(SET[0].1.to_string())).is_ok() && g.compiled() == n, "the same GBNF text is found in the cache");
    }

    /// Groups nested past the bound are refused in words, at any depth a request can send (the reader calls itself a group: a hundred thousand "(" was
    /// the end of the stack, found by the fuzzer), and groups at the bound are read.
    #[test]
    fn a_gbnf_of_groups_nested_without_end_is_refused() {
        let nested = |n: usize| format!("root ::= {}\"a\"{}", "(".repeat(n), ")".repeat(n));
        assert!(gbnf_to_lark(&nested(GBNF_MAX_DEPTH)).is_ok());
        for n in [GBNF_MAX_DEPTH + 1, 100_000] {
            assert!(gbnf_to_lark(&nested(n)).unwrap_err().contains("nested more than"), "{n}");
        }
        assert!(gbnf_to_lark(&format!("root ::= {}", "(".repeat(100_000))).is_err());
    }

    /// #572: a GBNF text that does not read is refused with its line, a token reference by name; the reason is kept in the cache with the text.
    #[test]
    fn a_gbnf_that_does_not_read_is_refused_with_its_line() {
        for (text, said) in [
            ("root ::= \"a\"\nnext ::= missing", "GBNF line 2: the rule missing is used but not written"),
            ("root ::= \"a\n", "GBNF line 1: the string opened here is not closed"),
            ("root := \"a\"", "GBNF line 1: ::= was expected after the rule's name root"),
            ("\n\nroot ::= <think> \"a\"", "GBNF line 3: token references (<...>) are not supported"),
            ("top ::= \"a\"", "no rule named root"),
            ("root ::= \"a\" )", "GBNF line 1: ')' was not expected in the rule root"),
            ("root ::= [a-", "GBNF line 1: the character class opened here is not closed"),
            ("root ::= \"a\"{3,1}", "GBNF line 1: the repetition {3,1} has its most below its least"),
            ("root ::= ( \"a\"", "GBNF line 1: the group opened here is not closed"),
            ("root ::= \"\\q\"", "GBNF line 1: \\q is not an escape"),
            ("root ::= \"a\"\n  *", "GBNF line 2: '*' repeats nothing"),
        ] {
            let e = gbnf_to_lark(text).unwrap_err();
            assert!(e.contains(said), "{text:?}: {e}");
        }
        let g = grammars();
        let bad = Spec::Gbnf("root := x".into());
        let first = g.compile(&bad).unwrap_err();
        assert_eq!((g.compile(&bad).unwrap_err(), g.compiled()), (first, 1));
        // (the Lark it is: a rule each, a lexeme a character)
        assert_eq!(
            gbnf_to_lark("root ::= \"ab\"{2} [^a-c/] | sub*\nsub ::= .").unwrap(),
            "start: r0_root\nr0_root: (\"a\" \"b\"){2} /[^a-c\\x{2f}]/ | r1_sub*\nr1_sub: /(?s:.)/"
        );
        assert!(is_gbnf("# a comment\n\nroot ::= \"a\"") && !is_gbnf("start: \"a\"") && !is_gbnf("{\"grammars\": []}"));
    }
}
