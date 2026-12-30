//! Sampling a next token from a step's logits: repetition, presence and frequency penalties over the tokens so far, a bias, allowed tokens, a grammar's mask, temperature, top-k, top-p and
//! min-p, then a draw from the generator the seed starts. Temperature 0 is the largest logit (the first of equals, as torch.argmax chooses).
//!
//! A draw weighs each token by `weight`, exp((logit - largest) / temperature) as a whole number of 2^-40 (WBITS), so that every sum a draw takes (the row's, a cut's, the walk's) is a
//! sum of whole numbers: the same in any order, on the host or on a GPU. Where the logits are made on a GPU, the row is not read: the GPU makes the row's largest logits (and, where
//! the request changes the row, of the row the draw sees: the changes put on it first as `processed` puts them, `Proc`, `Resolved`), and where a cut or the draw's point lies past
//! them, the weights and the tokens of ranges of the row in the draw's order (`View`, `select`); the host draws from those the token it draws from the whole row, seed for seed.
//!
//! The samplers of the draw's list run in an order (`Stage`, `DEFAULT_ORDER`, llama.cpp's chain): top-n-sigma, top-k, the temperature, locally typical, top-p, min-p and
//! XTC, or Mirostat in the place of all of them; DRY joins the penalties on the row. A request that names none of the later samplers and keeps the default order is drawn
//! as before, on a GPU's view where there is one; one that names them, or another order, is drawn on the host from the row read (`chain`, `Params::host_reason`).

/// A sampler of the draw's list, in the order a request's `samplers` (or the server's `--samplers`) gives: the penalties, the bias, an allowed list, a grammar and DRY act
/// on the row before every one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The tokens whose logit is within `top_n_sigma` standard deviations of the largest (the deviation of the list's logits): the same cut at any temperature.
    TopNSigma,
    TopK,
    /// The list's probabilities from here on are at the request's temperature (before it, at 1); the draw is at the temperature where the order names it, else at 1.
    Temperature,
    /// Locally typical sampling: the tokens whose surprise is nearest the list's entropy, the fewest whose probabilities add to `typical_p`.
    Typical,
    TopP,
    MinP,
    /// Exclude the top choices: with the chance `xtc_probability`, every token of at least `xtc_threshold`'s probability but the least likely of them is taken out.
    Xtc,
    /// Adaptive-p (llama.cpp's): the list weighed again by how near each token's probability is to a target that moves to keep what is drawn near
    /// `adaptive_target` on average. It chooses the token, so it runs after the others wherever the order names it (as llama.cpp puts it last).
    AdaptiveP,
}

/// The order of a request that names none: today's (top-k, the temperature, then top-p and min-p, each a first part of the same list, so that the two give one cut in
/// either order), with top-n-sigma first (it cuts the logits, whatever the temperature), locally typical after the temperature and XTC last.
pub const DEFAULT_ORDER: [Stage; 7] = [Stage::TopNSigma, Stage::TopK, Stage::Temperature, Stage::Typical, Stage::TopP, Stage::MinP, Stage::Xtc];

/// llama.cpp's default order (its `--samplers` `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature`, letters `edskypmxt`): the cuts on the probabilities
/// at 1, the temperature last. The preset `llama.cpp` names it.
pub const LLAMA_CPP_ORDER: [Stage; 7] = [Stage::TopNSigma, Stage::TopK, Stage::Typical, Stage::TopP, Stage::MinP, Stage::Xtc, Stage::Temperature];

/// The orders that go by a name of their own (a request's `samplers`, `--samplers`): Glyd's default, and llama.cpp's.
pub const PRESETS: [(&str, &[Stage]); 2] = [("glyd", &DEFAULT_ORDER), ("llama.cpp", &LLAMA_CPP_ORDER)];

/// The order a preset's name (`PRESETS`; `llamacpp` too) stands for.
fn preset(name: &str) -> Option<Vec<Stage>> {
    let n = name.trim().to_ascii_lowercase();
    let n = if n == "llamacpp" { "llama.cpp".to_string() } else { n };
    PRESETS.iter().find(|p| p.0 == n).map(|p| p.1.to_vec())
}

/// The names the samplers go by: a stage's (None for `penalties` and `dry`, which act on the row first wherever a list names them), its name and the others llama.cpp's
/// lists use, and its letter in llama.cpp's word of letters (`--sampling-seq`).
const NAMES: &[(Option<Stage>, &[&str], char)] = &[
    (None, &["penalties"], 'e'),
    (None, &["dry"], 'd'),
    (Some(Stage::TopNSigma), &["top_n_sigma", "top-n-sigma"], 's'),
    (Some(Stage::TopK), &["top_k", "top-k"], 'k'),
    (Some(Stage::Temperature), &["temperature", "temp"], 't'),
    (Some(Stage::Typical), &["typical_p", "typ_p", "typical", "typ-p", "typical-p"], 'y'),
    (Some(Stage::TopP), &["top_p", "top-p", "nucleus"], 'p'),
    (Some(Stage::MinP), &["min_p", "min-p"], 'm'),
    (Some(Stage::Xtc), &["xtc"], 'x'),
    (Some(Stage::AdaptiveP), &["adaptive_p", "adaptive-p"], 'a'),
];

impl Stage {
    /// The name a list gives it, as `/v1/glyd/info` and the docs say it.
    pub fn name(self) -> &'static str {
        NAMES.iter().find(|n| n.0 == Some(self)).map_or("", |n| n.1[0])
    }

    /// The names of `order`, as a list says them.
    pub fn names(order: &[Stage]) -> Vec<&'static str> {
        order.iter().map(|s| s.name()).collect()
    }
}

/// An order of the samplers: names separated by commas, semicolons or white space, a word of llama.cpp's letters (`edskypmxt`, `a` adaptive-p), or a preset's name
/// (`PRESETS`: `glyd`, `llama.cpp`). A name may come more than once (the sampler runs again); `penalties` and `dry` are taken and run on the row first. Err: the first
/// name it does not know, in words.
pub fn order_of(text: &str) -> Result<Vec<Stage>, String> {
    if let Some(o) = preset(text) {
        return Ok(o);
    }
    let words: Vec<&str> = text.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|w| !w.is_empty()).collect();
    let named = |w: &str| NAMES.iter().find(|n| n.1.iter().any(|x| x.eq_ignore_ascii_case(w))).map(|n| n.0);
    if let [w] = words[..] {
        if named(w).is_none() && w.chars().all(|c| NAMES.iter().any(|n| n.2 == c)) {
            return Ok(w.chars().filter_map(|c| NAMES.iter().find(|n| n.2 == c).and_then(|n| n.0)).collect());
        }
    }
    order_of_names(&words)
}

/// `order_of` for a list of names (a request's `samplers` array; a list of one preset's name is that preset).
pub fn order_of_names(names: &[&str]) -> Result<Vec<Stage>, String> {
    if let [n] = names {
        if let Some(o) = preset(n) {
            return Ok(o);
        }
    }
    let mut out = Vec::new();
    for w in names {
        match NAMES.iter().find(|n| n.1.iter().any(|x| x.eq_ignore_ascii_case(w))) {
            Some(n) => out.extend(n.0),
            None => {
                return Err(format!(
                    "samplers: {w:?} is not a sampler; the names are {}, adaptive_p (penalties and dry act on the row first), or an order's: glyd, llama.cpp",
                    Stage::names(&DEFAULT_ORDER).join(", ")
                ))
            }
        }
    }
    Ok(out)
}

/// DRY ("don't repeat yourself"): a token that would go on a run of tokens that the text so far already has, followed by that token, is held back by
/// `multiplier` times `base` to the power of the run's length past `allowed_length` (a run as long as `allowed_length` or longer). The run ends at a breaker.
#[derive(Clone, Debug, PartialEq)]
pub struct Dry {
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: usize,
    /// The tokens it looks back over, the prompt's among them (None: all of them).
    pub last_n: Option<usize>,
    /// The tokens a run does not go across, ascending (those whose text holds one of the request's `dry_sequence_breakers`).
    pub breakers: std::sync::Arc<Vec<u32>>,
}

/// The longest run DRY counts: a longer one is held back as one of this length (its penalty, at the default base of 1.75, is past any logit long before).
pub const DRY_MAX_RUN: usize = 256;

impl Dry {
    /// What each token's logit loses after the tokens `h` (the last of them the one just said): for each place before that the last token is also at, the run
    /// of tokens that ends there and at the end alike (at most `DRY_MAX_RUN`, across no breaker), its length the penalty of the token that came after it there.
    pub fn penalties(&self, h: &[u32]) -> Vec<(u32, f32)> {
        let h = match self.last_n {
            Some(n) => &h[h.len().saturating_sub(n)..],
            None => h,
        };
        let breaks = |t: u32| self.breakers.binary_search(&t).is_ok();
        let Some((&last, before)) = h.split_last() else { return Vec::new() };
        if before.is_empty() || breaks(last) {
            return Vec::new();
        }
        let n = h.len();
        let mut runs: Vec<(u32, usize)> = Vec::new();
        for i in (0..n - 1).filter(|&i| h[i] == last) {
            let next = h[i + 1];
            if breaks(next) {
                continue;
            }
            // (the run's length: the tokens ending at i that are the tokens ending at the last)
            let mut len = 1;
            while len < DRY_MAX_RUN && len <= i && h[i - len] == h[n - 1 - len] && !breaks(h[n - 1 - len]) {
                len += 1;
            }
            match runs.iter_mut().find(|r| r.0 == next) {
                Some(r) => r.1 = r.1.max(len),
                None => runs.push((next, len)),
            }
        }
        runs.into_iter()
            .filter(|&(_, len)| len >= self.allowed_length)
            .map(|(t, len)| {
                let p = self.multiplier as f64 * libm::pow(self.base as f64, (len - self.allowed_length) as f64);
                (t, p.min(f32::MAX as f64) as f32)
            })
            .collect()
    }
}

/// What a request asks of the sampler.
#[derive(Clone, Debug)]
pub struct Params {
    pub temperature: f32,
    /// The most probable tokens kept (0: all).
    pub top_k: usize,
    /// The smallest set of tokens whose probabilities add to this (1.0: all).
    pub top_p: f32,
    /// Tokens kept whose probability is at least this share of the largest's (0: all).
    pub min_p: f32,
    /// Divides a positive logit, multiplies a negative one, of every token in the prompt or the answer so far (1.0: none).
    pub repetition_penalty: f32,
    /// Subtracted once from the logit of a token that has been generated, and `frequency_penalty` times the count of it.
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Added to the logit of each token it names (the token and its bias; a token named twice, its last, as the server's JSON object keeps its last key), before the penalties and the
    /// temperature, as vLLM orders them: it can move a greedy choice, and a token the model's largest logits do not hold can become the choice, so a GPU's candidates of a request with a
    /// bias are of the row with it put on (`Proc`).
    pub logit_bias: Vec<(u32, f32)>,
    /// The only tokens that may be chosen (vLLM's `allowed_token_ids`; empty: any): the row's other logits are taken out before anything else.
    pub allowed: Vec<u32>,
    /// The end tokens (and the request's stop tokens) may not be chosen until this many tokens have been (vLLM's `min_tokens`).
    pub min_tokens: usize,
    /// A grammar the answer must follow (a JSON schema, a regular expression ...): the tokens it does not allow are taken out of each row, as `allowed` does (constrain.rs).
    pub constraint: Option<std::sync::Arc<crate::constrain::Constraint>>,
    /// A grammar that holds the reply's tool calls alone (`constrain::Calls`): its free text is not masked, each call is (#560).
    pub calls: Option<std::sync::Arc<crate::constrain::Calls>>,
    /// The reply's thinking as the scheduler follows it (`sched::Thinking`: its marks, its budget, its count); None for a reply with no thinking to follow.
    pub thinking: Option<crate::sched::Thinking>,
    /// The prompt ends with a person's message, and not with a tool's answer: a place that the conversation's next question goes on from (`sched::question_end`).
    pub question: bool,
    pub seed: u64,
    /// The tokens the repetition, presence and frequency penalties look back over (llama.cpp's `repeat_last_n`; None: all of them, the prompt's too for the repetition
    /// penalty; 0: none, the penalties do nothing).
    pub repeat_last_n: Option<usize>,
    /// DRY (`Dry`); None: off.
    pub dry: Option<Dry>,
    /// Locally typical sampling's share (1.0: off).
    pub typical_p: f32,
    /// Top-n-sigma's number of deviations (0 or less: off).
    pub top_n_sigma: f32,
    /// XTC's chance a step and its threshold (a chance of 0, or a threshold above 0.5: off).
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    /// Mirostat (1 or 2, the two versions; 0: off) and its target surprise and learning rate: in the place of the list's other samplers.
    pub mirostat: u8,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    /// The order the list's samplers run in (`DEFAULT_ORDER`); a sampler it does not name does not run.
    pub order: Vec<Stage>,
    /// Dynamic temperature (llama.cpp's `dynatemp_range`, `dynatemp_exponent`; a range of 0: off): the temperature stage draws at a temperature in
    /// [temperature - range, temperature + range] by the list's entropy (`Sampler::temperature_of`).
    pub dynatemp_range: f32,
    pub dynatemp_exponent: f32,
    /// Adaptive-p's target probability (below 0: off) and the decay of its average a token (`Stage::AdaptiveP`), where the order names it.
    pub adaptive_target: f32,
    pub adaptive_decay: f32,
    /// The log-probabilities of the prompt's own tokens, with this many likeliest at each place (vLLM's `prompt_logprobs`): made in the
    /// prompt's own passes (`sched::Seq::scored`), or, where the step cannot, the prompt read a token a step after its first (`sched::Seq::scoring`); the scheduler
    /// sends an `Lp` of each of its tokens after the first before the reply's own (#576). Not a sampling
    /// parameter: what the reply is asked to say, kept with them.
    pub prompt_logprobs: Option<usize>,
    /// Token sequences the reply may not write (vLLM's `bad_words`, each word as its tokens): a sequence's last token is taken out of the row where the reply's
    /// tokens so far end with the rest of it (a sequence of one token: always), as vLLM's processor takes it out.
    pub bad_words: Vec<Vec<u32>>,
    /// Where the request asks for its reply's token ids (vLLM's `return_token_ids`): set by the scheduler to the end-of-sequence or stop token that ended the
    /// reply (a token of the reply that is no token of its text). Not a sampling parameter: what the reply is asked to say, kept with them.
    pub end_token: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    /// Where the reply's answer is counted against a budget as it is made (`server::Meter`): the reply's tokens the request has counted so far. The scheduler
    /// makes no token of the sequence while `sched::AHEAD` of its tokens are not counted yet, so that a stop the count sets is seen within that many tokens
    /// however late the request's thread runs. Not a sampling parameter either.
    pub counted: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    /// The tokens the reply already holds, where the request goes on with a reply another server began (`glyd_resume_token_ids`, #583): they follow the
    /// prompt as the reply's own tokens, counted in it and not sent again, and the answer's state is as after them (the grammar, the calls, the
    /// thinking, the penalties' counts, a draw of the generator each). Not a sampling parameter either.
    pub resume: Vec<u32>,
    /// The tokens a reply's log-probabilities list at each place in place of the likeliest (vLLM's `logprob_token_ids`), after the chosen token's; empty: the
    /// likeliest. Not a sampling parameter either.
    pub logprob_ids: Vec<u32>,
    /// The request's own steps are plain ones, a token each: no drafted tokens checked in a round (src/draft.rs). Not a sampling parameter: how the reply is made,
    /// whose tokens are the same either way, greedy or drawn.
    pub no_draft: bool,
    /// Neither the request nor the server named a seed: `seed` is a fresh one (`Params::seeded`). Such a reply's guesses are checked by the rule that keeps the most of them (`Sampler::by_ratio`), by
    /// which its tokens are drawn from the model's rows as ever, but not by its seed's numbers alone.
    pub any_seed: bool,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            question: false,
            no_draft: false,
            any_seed: false,
            prompt_logprobs: None,
            bad_words: Vec::new(),
            end_token: None,
            counted: None,
            resume: Vec::new(),
            logprob_ids: Vec::new(),
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            allowed: Vec::new(),
            min_tokens: 0,
            constraint: None,
            calls: None,
            thinking: None,
            seed: 0,
            repeat_last_n: None,
            dry: None,
            typical_p: 1.0,
            top_n_sigma: -1.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            order: DEFAULT_ORDER.to_vec(),
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
        }
    }
}

impl Params {
    /// Whether a step needs no more than the largest logit.
    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0 && self.plain()
    }

    /// Whether a draw is all its step needs beside the model's row: a temperature, and what a step makes of the row itself (`Draw`: top-k, min-p and top-p, in that order).
    pub fn drawn_by_the_step(&self) -> bool {
        self.temperature > 0.0 && self.plain() && self.host_reason().is_none()
    }

    /// Whether a token of the reply may turn on more than its own row of the model (a check's: `plain`, and a temperature or none).
    #[cfg(feature = "dev")]
    pub(crate) fn changes_rows(&self) -> bool {
        !self.plain()
    }

    /// Whether the token chosen turns on the model's row alone, not on the tokens before it, and stands as it was chosen.
    fn plain(&self) -> bool {
        self.repetition_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.logit_bias.is_empty()
            && self.allowed.is_empty()
            && self.min_tokens == 0
            && self.constraint.is_none()
            && self.calls.is_none()
            && self.dry.is_none()
            && self.bad_words.is_empty()
            // (a thinking with a budget: the token that closes it may stand for a step's sample, which the next step must not have read on the GPU)
            && self.thinking.as_ref().is_none_or(|t| t.budget.is_none())
    }

    /// Whether sampler `s` changes the list (its field is set to more than nothing).
    pub fn runs(&self, s: Stage) -> bool {
        match s {
            Stage::TopNSigma => self.top_n_sigma > 0.0,
            Stage::TopK => self.top_k > 0,
            Stage::Temperature => true,
            Stage::Typical => self.typical_p < 1.0,
            Stage::TopP => self.top_p < 1.0,
            Stage::MinP => self.min_p > 0.0,
            Stage::Xtc => self.xtc_probability > 0.0 && self.xtc_threshold <= 0.5,
            Stage::AdaptiveP => self.adaptive_target >= 0.0 && self.mirostat == 0,
        }
    }

    /// Whether the temperature stage draws at a dynamic temperature (a range above 0, the stage in the order, Mirostat off).
    fn dynamic(&self) -> bool {
        self.dynatemp_range > 0.0 && self.mirostat == 0 && self.order.contains(&Stage::Temperature)
    }

    /// The samplers that change the list, in the request's order.
    fn running(&self, order: &[Stage]) -> Vec<Stage> {
        order.iter().copied().filter(|&s| self.runs(s)).collect()
    }

    /// Why a draw of these params is made on the host from the row read, not from what a GPU makes of the row (its candidates and their ranges, `View`): the sampler that
    /// needs the whole row or the tokens so far, by name. None: the GPU's view serves it (#138 keeps the others on the host). Greedy needs no more than the largest logit.
    pub fn host_reason(&self) -> Option<&'static str> {
        if self.dry.is_some() {
            return Some("dry reads the tokens so far");
        }
        if self.temperature <= 0.0 {
            return None;
        }
        if self.mirostat != 0 {
            return Some("mirostat reads the whole row (and its surprise so far)");
        }
        if self.dynamic() {
            return Some("dynatemp_range reads the list's entropy");
        }
        for (s, why) in [
            (Stage::TopNSigma, "top_n_sigma reads the whole row (its deviation)"),
            (Stage::Typical, "typical_p reads the whole row (its entropy)"),
            (Stage::Xtc, "xtc reads the probabilities of the list"),
            (Stage::AdaptiveP, "adaptive_p reads the probabilities of the list (and its average so far)"),
        ] {
            if self.runs(s) && self.order.contains(&s) {
                return Some(why);
            }
        }
        (self.running(&self.order) != self.running(&DEFAULT_ORDER)).then_some("samplers: an order other than the default is drawn from the whole row")
    }
}

/// A token whose logit a request's draw changes (`Proc`): a bias added; the repetition penalty (the token is in the prompt or the answer so far); the presence and frequency penalties
/// (the times the answer has said it, 0: none); and `rescue`, an end token set to 0 first where a grammar and the least length leave no token (`Sampler::processed`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub token: u32,
    pub bias: Option<f32>,
    pub seen: bool,
    pub said: u32,
    pub rescue: bool,
}

/// What a GPU puts on a row of logits for a request's draw before it makes the row's largest logits (`Sampler::proc`, made before the step): the tokens taken out (an allowed list, the
/// grammar's mask of the step, the tokens a least length holds back) and the tokens whose logits change (`Entry`). `resolve` makes it the row's, the grammar's mask waited for.
#[derive(Clone)]
pub struct Proc {
    /// The grammar's mask of the step (a worker makes it beside the step), its end tokens and its width.
    gram: Option<(crate::constrain::MaskHandle, Vec<u32>, usize)>,
    /// The allowed list, where the request has one.
    allowed: Option<std::sync::Arc<Vec<u32>>>,
    /// The tokens held back until the least length (none where it is reached).
    suppress: Vec<u32>,
    entries: Vec<Entry>,
    repetition: f32,
    presence: f32,
    frequency: f32,
}

/// A `Proc` for a row of a vocabulary: the tokens that may be chosen as 32 tokens' bits a word (token t's in word t / 32, bit t % 32; None: every token), and the tokens whose logits
/// change, each once (those in the vocabulary, the grammar's end tokens put back at 0 where nothing else is left), with the penalties.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    pub words: Option<Vec<u32>>,
    pub entries: Vec<Entry>,
    pub repetition: f32,
    pub presence: f32,
    pub frequency: f32,
}

impl Proc {
    /// What leaves `tok` alone on a row, whatever the model gives it: a token that is put in the reply in the place of a choice (`Sampler::forced`).
    pub fn only(tok: u32) -> Proc {
        Proc {
            gram: None,
            allowed: Some(std::sync::Arc::new(vec![tok])),
            suppress: Vec::new(),
            entries: vec![Entry { token: tok, bias: None, seen: false, said: 0, rescue: true }],
            repetition: 1.0,
            presence: 0.0,
            frequency: 0.0,
        }
    }

    /// The request's changes for a row of `v` logits, as `Sampler::processed` makes them: the allowed list, the grammar's mask (waited for; where its worker died, the end tokens alone,
    /// as the grammar then gives) and the tokens held back taken out together; where that leaves no token under a grammar, its end tokens put back.
    pub fn resolve(&self, v: usize) -> Resolved {
        let n = v.div_ceil(32);
        let mut words: Option<Vec<u32>> = None;
        let mut and = |w: Vec<u32>| match words.as_mut() {
            Some(x) => x.iter_mut().zip(&w).for_each(|(a, b)| *a &= b),
            None => words = Some(w),
        };
        if let Some(a) = &self.allowed {
            let mut w = vec![0u32; n];
            for &t in a.iter().filter(|&&t| (t as usize) < v) {
                w[t as usize / 32] |= 1 << (t % 32);
            }
            and(w);
        }
        if let Some((h, ends, width)) = &self.gram {
            // (the bits `Gram::apply` keeps: a word all set as it is; past the mask's length, none)
            let (bits, len) = match h.words() {
                Some(m) => (m.as_slice().to_vec(), m.len()),
                None => {
                    let mut b = vec![0u32; width.div_ceil(32)];
                    for &e in ends.iter().filter(|&&e| (e as usize) < *width) {
                        b[e as usize / 32] |= 1 << (e % 32);
                    }
                    (b, *width)
                }
            };
            let w = (0..n)
                .map(|i| match bits.get(i).copied().unwrap_or(0) {
                    u32::MAX => u32::MAX,
                    x if x == 0 || i * 32 >= len => 0,
                    x if len - i * 32 < 32 => x & ((1u32 << (len - i * 32)) - 1),
                    x => x,
                })
                .collect();
            and(w);
        }
        if !self.suppress.is_empty() {
            let mut w = vec![u32::MAX; n];
            for &t in self.suppress.iter().filter(|&&t| (t as usize) < v) {
                w[t as usize / 32] &= !(1 << (t % 32));
            }
            and(w);
        }
        let mut entries: Vec<Entry> = self.entries.iter().filter(|e| (e.token as usize) < v).copied().collect();
        // (a grammar and a least length that leave no token: the grammar's end tokens at 0, the reply ends as it cannot go on)
        if let (Some((_, ends, _)), Some(w), false) = (&self.gram, &words, self.suppress.is_empty()) {
            if !(0..v).any(|t| (w[t / 32] >> (t % 32)) & 1 == 1) {
                for &e in ends.iter().filter(|&&e| (e as usize) < v) {
                    match entries.iter_mut().find(|x| x.token == e) {
                        Some(x) => x.rescue = true,
                        None => entries.push(Entry { token: e, bias: None, seen: false, said: 0, rescue: true }),
                    }
                }
            }
        }
        Resolved { words, entries, repetition: self.repetition, presence: self.presence, frequency: self.frequency }
    }
}

impl Resolved {
    /// Whether token `t` may be chosen.
    pub fn allows(&self, t: usize) -> bool {
        self.words.as_ref().is_none_or(|w| (w[t / 32] >> (t % 32)) & 1 == 1)
    }

    /// A changed token's logit from the model's `x`, in `Sampler::processed`'s order, each operation rounded alone: the bias, -inf where the token is taken out, 0 where it is put
    /// back, the repetition penalty, then the presence and frequency penalties.
    pub fn changed(&self, e: &Entry, mut x: f32) -> f32 {
        if let Some(b) = e.bias {
            x += b;
        }
        if !self.allows(e.token as usize) {
            x = f32::NEG_INFINITY;
        }
        if e.rescue {
            x = 0.0;
        }
        if e.seen {
            x = if x > 0.0 { x / self.repetition } else { x * self.repetition };
        }
        if e.said > 0 {
            x -= self.presence + self.frequency * e.said as f32;
        }
        x
    }

    /// The row the draw sees, from the model's row `raw` as the GPU makes it (kernels/engine.cu `proc_fill`, `proc_entries`): each token's logit where it may be chosen, else -inf;
    /// then each changed token's (`changed`). `Sampler::processed`'s row, bit for bit.
    pub fn apply(&self, raw: &[f32]) -> Vec<f32> {
        let mut l: Vec<f32> = raw.iter().enumerate().map(|(t, &x)| if self.allows(t) { x } else { f32::NEG_INFINITY }).collect();
        for e in &self.entries {
            l[e.token as usize] = self.changed(e, raw[e.token as usize]);
        }
        l
    }
}

/// A token's weight in a draw is a whole number of 2^-WBITS: the largest logit's is 2^WBITS (`weight`). A row of up to 2^23 tokens sums to less than 2^64.
pub const WBITS: u32 = 40;

/// `weight`'s float constants, as bits (kernels/engine.cu `draw_weight` has the same): log2(e); ln 2 in two parts (the first's few bits make k ln 2's first part exact); exp's
/// Taylor coefficients 1/2! .. 1/7!.
const LOG2E: u32 = 0x3FB8_AA3B;
const LN2_HI: u32 = 0x3F31_8000;
const LN2_LO: u32 = 0xB95E_8083;
const EXP_C: [u32; 6] = [0x3F00_0000, 0x3E2A_AAAB, 0x3D2A_AAAB, 0x3C08_8889, 0x3AB6_0B61, 0x3950_0D01];

/// A token's weight in a draw: exp(q) for q = (logit - largest) / temperature (in f32, as `cut` forms it), in units of 2^-WBITS, rounded down; 0 for q below -32 (exp(-32) is less
/// than 2^-46) or not a number (a row of -inf). Every float operation rounded alone, in this order (kernels/engine.cu `draw_weight` makes it bit for bit): k = q log2(e) to the
/// nearest whole number (ties to even), r = (q - k LN2_HI) - k LN2_LO, exp(r) by Taylor's terms to the 7th in Horner's order, its 24 bits shifted by k. Within 4e-7 of exp(q) and
/// 2^-40; not always falling with q at its last bit (2,861 of the 1.1 billion floats from -32 to 0 weigh a unit of their 24 bits more than the next larger), so no cut is a floor on
/// weights: min-p is one on the quotient q itself (`min_floor`), which falls along the draw's order.
pub fn weight(q: f32) -> u64 {
    if !(q > -32.0) {
        return 0;
    }
    if q >= 0.0 {
        return 1 << WBITS;
    }
    let f = f32::from_bits;
    let k = (q * f(LOG2E)).round_ties_even();
    let r = (q - k * f(LN2_HI)) - k * f(LN2_LO);
    let mut p = f(EXP_C[5]);
    for &c in EXP_C[..5].iter().rev() {
        p = p * r + f(c);
    }
    p = p * r + 1.0;
    p = p * r + 1.0;
    let b = p.to_bits();
    let m = ((b & 0x7F_FFFF) | 0x80_0000) as u64;
    let s = ((b >> 23) & 0xFF) as i32 - 127 - 23 + k as i32 + WBITS as i32;
    match s {
        0.. => m << s,
        -63..=-1 => m >> -s,
        _ => 0,
    }
}

/// The least whole number at or above p w, exactly (p a float, w a weight): the weight a cumulative sum must reach for a top-p of p over a list of weight w. 0 for p of 0 or below
/// (or not a number); u64::MAX where it is past that.
pub fn share(p: f32, w: u64) -> u64 {
    let (m, s) = parts(p);
    let x = m as u128 * w as u128;
    if x == 0 {
        return 0;
    }
    let n = match s {
        ..=0 => x.checked_shl((-s) as u32).filter(|y| y >> (-s) as u32 == x).unwrap_or(u128::MAX),
        1..=127 => (x + (1u128 << s) - 1) >> s,
        _ => (x > 0) as u128,
    };
    n.min(u64::MAX as u128) as u64
}

/// A float as a whole number times 2^-s, exactly: (the number, s); 0 for one of 0 or below (or not a number).
fn parts(p: f32) -> (u32, i32) {
    let b = p.to_bits();
    match ((b >> 23) & 0xFF) as i32 {
        _ if !(p > 0.0) => (0, 149),
        0 => (b & 0x7F_FFFF, 149),
        e => ((b & 0x7F_FFFF) | 0x80_0000, 150 - e),
    }
}

/// A min-p's floor on a token's quotient q = (logit - largest) / temperature: ln(min_p) as a float (exp(q) >= min_p, the largest's exp being 1). The quotient falls along the draw's
/// order (a subtraction and a division by a positive number, each rounded, never turn two values about), so the tokens at or above it are a first part of it.
pub fn min_floor(min_p: f32) -> f32 {
    (min_p as f64).ln() as f32
}

/// The point a draw's number `u` (the generator's next) lands on in a list of weight `total`: floor(u' total / 2^53), u' the number's top 53 bits (u' / 2^53 a uniform number in
/// [0, 1)): a whole number below `total` (0 where it is 0).
fn pick(u: u64, total: u64) -> u64 {
    (((u >> 11) as u128 * total as u128) >> 53) as u64
}

/// A float's bits as the number that grows with the value (-0 and +0 the same), as kernels/engine.cu's `f32_key` orders them.
pub fn key32(x: f32) -> u32 {
    let b = x.to_bits();
    let b = if b == 0x8000_0000 { 0 } else { b };
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// A token's place in a draw's order as a number that falls along it: the larger logit first, and of equal ones the smaller token (`dist`'s order). kernels/engine.cu `draw_key`.
pub fn key(x: f32, token: u32) -> u64 {
    ((key32(x) as u64) << 32) | (u32::MAX - token) as u64
}

/// A draw a step makes itself, on the GPU, of the model's own row (`Params::drawn_by_the_step`; kernels/engine.cu `draw_rows`, whose `RowDraw` it is), so that the step after
/// it can read the token there and be launched before this one lands. The token is `Sampler::sample`'s, seed for seed (`emu::draw_of` says what the kernel computes):
/// the row's values in the draw's order, equal ones by the smaller token, are the list; the top-k, the min-p's floor and the top-p's share each keep a first part of
/// it, so what all three keep is the lightest of the three, and the token is where the draw's point falls in its weight.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    pub temperature: f32,
    /// The min-p's floor on a token's quotient (`min_floor`; -inf: none).
    pub floor: f32,
    /// The top-k (0: none).
    pub top_k: i32,
    /// The top-p as `share` takes it: a whole number times 2^-shift (shift -1: none).
    pub share: u32,
    pub shift: i32,
    /// The head row it draws from (the step's to set).
    pub row: i32,
    /// The generator's number for it: its top 53 bits (`pick`).
    pub point: u64,
}

// SAFETY: numbers alone, 32 bytes of them with none between (the last is at 24, a multiple of its 8): any bits are a value.
unsafe impl crate::dev::Plain for Draw {}

/// What the guesses at a drawn reply's next tokens are drawn with, by a draft head or a draft model (`Sampler::guess_draws`): the temperature and the cuts of the reply's own draws, and the numbers those
/// take. A guess is a draw from the drafter's own row, with the number that the model's draw of the same token takes; both go through their rows from the likeliest token on, so where the two rows are near
/// one another the two draws are mostly one token, more often than the drafter's likeliest token is the model's draw. The reply is the model's draws alone: no guess changes it.
#[derive(Clone, Debug, PartialEq)]
pub struct GuessDraws {
    /// The temperature and the cuts; of no row, and its number unused.
    pub draw: Draw,
    /// What each guess is drawn from is kept, for a reply whose guesses are checked by it (`Sampler::by_ratio`).
    pub ratio: bool,
    /// The position of the token that the first of `points` is for: those of the tokens after it follow.
    pub from: usize,
    pub points: Vec<u64>,
}

/// `GuessDraws` as the kernels read it, a sequence's (kernels/guesses.cu): its numbers are in a list beside.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GuessAsk {
    /// 0: the sequence's guesses are not drawn.
    pub temperature: f32,
    pub floor: f32,
    pub top_k: i32,
    pub share: u32,
    pub shift: i32,
    pub from: i32,
    /// Its numbers: `n` of the list's from `at` on.
    pub at: i32,
    pub n: i32,
    /// Where what its guesses are drawn from is kept (`GuessList`), the first one's: -1, nowhere.
    pub list: i32,
    pub pad: i32,
}

// SAFETY: ten numbers of four bytes each: any bits are a value.
unsafe impl crate::dev::Plain for GuessAsk {}

/// What a guess was drawn from, as the kernels keep it on the GPU: the first `n` tokens of `id` with their weights, `sum` in all, and the one drawn.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GuessList {
    pub n: i32,
    pub tok: i32,
    pub sum: u64,
    pub w: [u64; crate::kern::TOPK],
    pub id: [i32; crate::kern::TOPK],
}

// SAFETY: numbers alone with none of their bytes between them unused (two of 4 bytes, then 65 of 8, then 64 of 4): any bits are a value.
unsafe impl crate::dev::Plain for GuessList {}

/// A guess for the step to check by what it was drawn from, as the kernel reads it (kernels/guesses.cu): the step's draw of the token at its place, by its number among the step's draws; its `GuessList`'s
/// place; the guess; the number that decides whether it is kept, and the one that a token in its place is drawn with.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuessCheck {
    pub draw: i32,
    pub list: i32,
    pub guess: i32,
    /// 0; the kernel makes it 1 where the rule decided over the guess, and not the step's own draw.
    pub seen: i32,
    pub coin: u64,
    pub point: u64,
}

// SAFETY: four numbers of 4 bytes and two of 8, at multiples of their 8: any bits are a value.
unsafe impl crate::dev::Plain for GuessCheck {}

/// A guess in a row of the step to come that is to be checked by what it was drawn from (`ModelStep::check_guesses`): the slot of its sequence, which of the sequence's guesses it is (from 0 on), the
/// token, the number that decides, and the one that a token in its place is drawn with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Checked {
    pub slot: i32,
    pub place: usize,
    pub guess: u32,
    pub coin: u64,
    pub point: u64,
}

impl GuessDraws {
    /// Its ask, the numbers at `at` of the list; the guesses' temperature `heat` times the reply's own (a dial for measures: a guess drawn at a lower one is nearer the drafter's likeliest token).
    pub fn ask(&self, at: usize, heat: f32) -> GuessAsk {
        let d = &self.draw;
        GuessAsk {
            temperature: d.temperature * heat,
            floor: d.floor,
            top_k: d.top_k,
            share: d.share,
            shift: d.shift,
            from: self.from as i32,
            at: at as i32,
            n: self.points.len() as i32,
            list: -1,
            pad: 0,
        }
    }
}

/// Draws made from rows read on the host and from what a GPU made of them (src/sched.rs `draw_row`).
pub static DRAWS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What a GPU is asked of a row (the row a draw sees) beside its candidates (`View`): the tokens whose logit is not -inf, whose keys (`key`) lie in [lo, hi] and whose quotients
/// (x - max) / temperature are `floor` or more (a min-p's: `min_floor`; -inf: any), in 256 bins by the bits `shift` .. `shift` + 8 of their keys; their weights about `max`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Query {
    pub max: f32,
    pub temperature: f32,
    pub lo: u64,
    pub hi: u64,
    pub floor: f32,
    pub shift: u32,
}

impl Query {
    /// Every token of the row (not -inf), binned by its keys' first 8 bits.
    pub fn all(max: f32, temperature: f32) -> Query {
        Query { max, temperature, lo: 0, hi: u64::MAX, floor: f32::NEG_INFINITY, shift: 56 }
    }

    /// Token `t` of logit `x`'s key and weight, where it is the query's.
    pub fn holds(&self, x: f32, t: u32) -> Option<(u64, u64)> {
        if !(x > f32::NEG_INFINITY) {
            return None;
        }
        let (k, q) = (key(x, t), (x - self.max) / self.temperature);
        (k >= self.lo && k <= self.hi && q >= self.floor).then(|| (k, weight(q)))
    }
}

/// A query's tokens in its 256 bins: each bin's count, weight (the sum of its tokens'), and least and greatest key (u64::MAX and 0 where it has none).
#[derive(Clone, Debug, PartialEq)]
pub struct Bins {
    pub count: Vec<u32>,
    pub weight: Vec<u64>,
    pub least: Vec<u64>,
    pub most: Vec<u64>,
}

impl Bins {
    pub fn empty() -> Bins {
        Bins { count: vec![0; 256], weight: vec![0; 256], least: vec![u64::MAX; 256], most: vec![0; 256] }
    }

    /// A token of the query (its key and weight) put in its bin.
    pub fn add(&mut self, k: u64, w: u64, shift: u32) {
        let b = ((k >> shift) & 0xFF) as usize;
        self.count[b] += 1;
        self.weight[b] += w;
        self.least[b] = self.least[b].min(k);
        self.most[b] = self.most[b].max(k);
    }
}

/// What a GPU gives of a step's row (the row a request's draw sees: the model's, or the one its changes are put on) in place of the row: its candidates, and the weights and
/// tokens of ranges of it (`Query`). None from any of them: it has none (the row is then read).
pub trait View {
    /// The row's `kern::TOPK` largest logits (token and logit, largest first, equal ones by the smaller token).
    fn cands(&mut self) -> Option<Vec<(u32, f32)>>;
    /// The sum of every token's weight about `max` at `temperature` (made with the step where it was asked for).
    fn total(&mut self, max: f32, temperature: f32) -> Option<u64> {
        self.bins(&Query::all(max, temperature)).map(|b| b.weight.iter().sum())
    }
    fn bins(&mut self, q: &Query) -> Option<Bins>;
    /// The query's tokens (token and logit, in any order), where they are `cap` or fewer.
    fn tokens(&mut self, q: &Query, cap: usize) -> Option<Vec<(u32, f32)>>;
}

/// The most tokens a draw asks a view for at once (`select`): a range of more is split by its keys' bits again.
pub const SELECT_CAP: usize = 4096;

/// What `select` finds: the first place of a query's tokens in the draw's order where they hold so many tokens (`Count`) or so much weight (`Weight`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Count(u64),
    Weight(u64),
}

/// The token `select` finds: its key, logit and weight, and the count and weight of the query's tokens before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct At {
    pub key: u64,
    pub token: u32,
    pub x: f32,
    pub w: u64,
    pub before_n: u64,
    pub before_w: u64,
}

/// The token of `q`'s at which its tokens, in the draw's order (the larger key first), first hold `target`, found range by range (the bin that holds it, then that bin's range
/// binned by the bits its keys differ in, until a range of SELECT_CAP tokens or fewer, whose tokens are read and ordered).
/// Some(None) where all of them hold less; None where the view gives none, or gives tokens that are not its bins'.
pub fn select(v: &mut dyn View, q: &Query, target: Target) -> Option<Option<At>> {
    let reached = |n: u64, w: u64| match target {
        Target::Count(k) => n >= k,
        Target::Weight(x) => w >= x,
    };
    let mut q = Query { shift: 56, ..*q };
    let (mut n, mut w) = (0u64, 0u64);
    loop {
        let b = v.bins(&q)?;
        let mut found = None;
        for i in (0..256).rev() {
            let (cn, cw) = (n + b.count[i] as u64, w + b.weight[i]);
            if b.count[i] > 0 && reached(cn, cw) {
                found = Some(i);
                break;
            }
            (n, w) = (cn, cw);
        }
        let Some(i) = found else { return Some(None) };
        let (least, most) = (b.least[i], b.most[i]);
        if b.count[i] as usize <= SELECT_CAP || least == most {
            let toks = v.tokens(&Query { lo: least, hi: most, ..q }, SELECT_CAP + 1)?;
            let mut ks: Vec<(u64, u32, f32, u64)> =
                toks.iter().filter_map(|&(t, x)| q.holds(x, t).map(|(k, wt)| (k, t, x, wt))).filter(|&(k, ..)| k >= least && k <= most).collect();
            if ks.len() != b.count[i] as usize {
                return None;
            }
            ks.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for (k, t, x, wt) in ks {
                let (cn, cw) = (n + 1, w + wt);
                if reached(cn, cw) {
                    return Some(Some(At { key: k, token: t, x, w: wt, before_n: n, before_w: w }));
                }
                (n, w) = (cn, cw);
            }
            return None;
        }
        let h = 63 - (least ^ most).leading_zeros();
        q = Query { lo: least, hi: most, shift: h.saturating_sub(7), ..q };
    }
}

/// The model's own sampling defaults, from its generation_config.json (temperature, top_k, top_p, min_p, repetition_penalty), as vLLM takes them; the API's
/// (temperature 1) where it has none, and temperature 0 for a text diffusion model. A directory made of a GGUF file has the file's `general.sampling.*` there (`gguf::sampling`): those five under the same
/// names, and under the request's names what a release's file has no key for: `repeat_last_n` (the tokens the penalties look back over; below 0: all of
/// them), `xtc_probability` and `xtc_threshold`, `mirostat` with `mirostat_tau` and `mirostat_eta`, and `samplers` (the order, as `order_of` reads it).
pub fn generation_defaults(dir: &std::path::Path) -> Params {
    let p = Params { temperature: if writes_blocks(dir) { 0.0 } else { 1.0 }, ..Params::default() };
    match std::fs::read_to_string(dir.join("generation_config.json")) {
        Ok(text) => generation_defaults_of(&text, p),
        Err(_) => p,
    }
}

/// Whether the model of `dir` is a text diffusion model, by its config's architecture. One settles many positions in a pass, and drawn each by itself they
/// do not make a sentence: the likeliest tokens are its default, as its release's card has them.
fn writes_blocks(dir: &std::path::Path) -> bool {
    let config = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|t| glyd_gpu::json::parse(&t).ok());
    config.is_some_and(|c| {
        c.get("architectures").and_then(glyd_gpu::json::Value::as_array).is_some_and(|a| a.iter().any(|x| x.as_str() == Some(crate::runtime::describe::LLADA2)))
    })
}

/// `generation_defaults` of the file's text, over `p`.
pub fn generation_defaults_of(text: &str, mut p: Params) -> Params {
    let Ok(v) = glyd_gpu::json::parse(text) else { return p };
    let num = |k: &str| match v.get(k) {
        Some(glyd_gpu::json::Value::Number(n)) => n.parse::<f64>().ok(),
        _ => None,
    };
    if v.get("do_sample").and_then(glyd_gpu::json::Value::as_bool) == Some(false) {
        return p;
    }
    if let Some(x) = num("temperature") {
        p.temperature = x as f32;
    }
    if let Some(x) = num("top_k") {
        p.top_k = x.max(0.0) as usize;
    }
    if let Some(x) = num("top_p") {
        p.top_p = x as f32;
    }
    if let Some(x) = num("min_p") {
        p.min_p = x as f32;
    }
    if let Some(x) = num("repetition_penalty") {
        p.repetition_penalty = x as f32;
    }
    if let Some(x) = num("repeat_last_n") {
        p.repeat_last_n = (x >= 0.0).then_some(x as usize);
    }
    if let Some(x) = num("xtc_probability") {
        p.xtc_probability = x as f32;
    }
    if let Some(x) = num("xtc_threshold") {
        p.xtc_threshold = x as f32;
    }
    if let Some(x) = num("mirostat") {
        p.mirostat = x.clamp(0.0, 2.0) as u8;
    }
    if let Some(x) = num("mirostat_tau") {
        p.mirostat_tau = x as f32;
    }
    if let Some(x) = num("mirostat_eta") {
        p.mirostat_eta = x as f32;
    }
    if let Some(o) = v.get("samplers").and_then(glyd_gpu::json::Value::as_str).and_then(|t| order_of(t).ok()) {
        p.order = o;
    }
    p
}

impl Params {
    /// The seed the request names, or with none a fresh one that nobody is held to (`any_seed`).
    pub fn seeded(&mut self, named: Option<u64>) {
        (self.seed, self.any_seed) = (named.unwrap_or_else(fresh_seed), named.is_none());
    }
}

/// A seed for a request that gives none (so that a draw is not the same twice, as vLLM's are not): the clock, the process and a counter, mixed.
pub fn fresh_seed() -> u64 {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut z = t ^ ((std::process::id() as u64) << 32) ^ COUNT.fetch_add(0x9E37_79B9_7F4A_7C15, std::sync::atomic::Ordering::Relaxed);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// xoshiro256++ from a splitmix64 seed: a generator of its own, the same on every platform.
struct Rng([u64; 4]);

impl Rng {
    fn new(seed: u64) -> Rng {
        let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut next = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Rng([next(), next(), next(), next()])
    }

    fn u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
}

/// A grammar held back while the reply thinks (vLLM's reasoning gate): the grammar, the tokens of the thinking's closing mark and of what the family writes
/// between it and its answer (`sched::Thinking::close` and `after`), and the reply's last tokens, as many as those are.
struct Gate {
    constraint: std::sync::Arc<crate::constrain::Constraint>,
    close: Vec<u32>,
    tail: Vec<u32>,
}

/// Where a reply is among its tool calls (`Params::calls`): the reply's last bytes (as many as a mark needs), whether it is inside its thinking, and whether inside a call
/// (whose grammar is then `Sampler::gram`).
struct CallState {
    calls: std::sync::Arc<crate::constrain::Calls>,
    tail: Vec<u8>,
    thinking: bool,
    inside: bool,
}

/// Where `mark` first is in `hay`.
fn find(hay: &[u8], mark: &[u8]) -> Option<usize> {
    (!mark.is_empty()).then(|| hay.windows(mark.len()).position(|w| w == mark)).flatten()
}

pub struct Sampler {
    p: Params,
    rng: Rng,
    /// How many times each token is in the prompt or the answer (the repetition penalty's) and in the answer (the others').
    seen: std::collections::HashMap<u32, u32>,
    said: std::collections::HashMap<u32, u32>,
    /// Tokens chosen so far, and the tokens that may not be chosen until `min_tokens` of them (set by the scheduler: the end tokens and the request's stop tokens).
    n_said: usize,
    suppress: Vec<u32>,
    /// Whether each token of the row is allowed (made at the first row, from `allowed`).
    mask: Vec<bool>,
    /// Where the answer is in the request's grammar, if it has one.
    gram: Option<crate::constrain::Gram>,
    /// A grammar that waits for the reply's thinking to close: none of its masks while the model thinks (`gram` is None), and it starts at the token after the
    /// closing mark (#568).
    gate: Option<Gate>,
    /// The reply's tool calls, where they alone are held to a grammar.
    calls: Option<CallState>,
    /// The allowed list for a GPU (`Proc`), ascending, each once.
    allowed: Option<std::sync::Arc<Vec<u32>>>,
    /// The tokens whose logits the penalties and the bias change (a token the bias names twice: its last bias), kept as the answer grows (`note`), and where each is.
    entries: Vec<Entry>,
    entry_at: std::collections::HashMap<u32, usize>,
    /// The penalties' last `repeat_last_n` tokens, where it bounds them (true: a token of the answer), the oldest first: `seen` and `said` count these alone.
    window: std::collections::VecDeque<(u32, bool)>,
    /// The tokens so far, the prompt's first, where DRY reads them.
    history: Vec<u32>,
    /// The list is made by the chain of the request's samplers (`chain`), not by `dist`'s fixed order: the order is not the default, or a later sampler is on.
    chain: bool,
    /// `Params::host_reason` has a reason: the draw reads the row on the host.
    host: bool,
    /// `Params::drawn_by_the_step`.
    step_draws: bool,
    /// The generator of what a drafter's guesses for the reply are checked with (`by_ratio`): none of its numbers is a draw's.
    guesses: Rng,
    /// XTC's own generator (its chance, each step it is on), so that the draw's takes one number a token as it always has.
    xtc: Rng,
    /// Mirostat's largest surprise kept (2 tau at the start), moved after each draw toward the target.
    mu: f64,
    /// Adaptive-p's average of the drawn tokens' probabilities, as its weighted sum and its total weight (each decays by `adaptive_decay` a token), and the
    /// probabilities of the last list it weighed (`adapted`), whose drawn token's goes into the average.
    ema: (f64, f64),
    probs: Vec<f64>,
    /// The reply's last tokens, as many as the longest of the request's bad words less one (`Params::bad_words`), and that many.
    bad_tail: Vec<u32>,
    bad_keep: usize,
}

/// The list a draw from a view walks (`Sampler::kept`): all of it among the candidates (its tokens and weights, as `cut` gives them), or the candidates and the tokens of a query
/// past them (the candidates are its first) and its weight.
enum Kept {
    List(Vec<u32>, Vec<u64>),
    Past(Query, u64),
}

/// Top-n-sigma (Tang et al., 2024) on the list `c`: the tokens whose logit is at least the largest less `n` standard deviations of the list's logits (their mean and
/// deviation over the list, in f64, in its order). The cut is the same at any temperature, which divides the logits and the deviation alike.
fn top_n_sigma(c: &mut Vec<(u32, f32)>, n: f32) {
    if c.len() < 2 {
        return;
    }
    let len = c.len() as f64;
    let max = c.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max) as f64;
    let mean = c.iter().map(|x| x.1 as f64).sum::<f64>() / len;
    let var = c.iter().map(|x| (x.1 as f64 - mean) * (x.1 as f64 - mean)).sum::<f64>() / len;
    let floor = max - n as f64 * var.sqrt();
    c.retain(|x| x.1 as f64 >= floor);
}

/// Locally typical sampling (Meister et al., 2023) on the list `c` (in the draw's order, its weights `w`): each token's probability its share of the list's weight, the
/// list's entropy H, and the tokens taken by how near their surprise (-ln p) is to H, the nearest first (of equal ones the earlier), until their probabilities add to
/// `p`; those kept in the draw's order. The logarithms are libm's, the same on every computer.
fn typical(c: &mut Vec<(u32, f32)>, w: &[u64], p: f32) {
    let total = w.iter().sum::<u64>() as f64;
    if c.len() < 2 || total <= 0.0 {
        return;
    }
    let lp: Vec<f64> = w.iter().map(|&x| if x > 0 { libm::log(x as f64 / total) } else { f64::NEG_INFINITY }).collect();
    let h = -w.iter().zip(&lp).filter(|(&x, _)| x > 0).map(|(&x, l)| x as f64 / total * l).sum::<f64>();
    let far = |i: usize| (-lp[i] - h).abs();
    let mut by: Vec<usize> = (0..c.len()).collect();
    by.sort_by(|&a, &b| far(a).partial_cmp(&far(b)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let mut acc = 0.0;
    let mut keep: Vec<usize> = Vec::new();
    for i in by {
        keep.push(i);
        acc += w[i] as f64 / total;
        if acc >= p as f64 {
            break;
        }
    }
    keep.sort_unstable();
    *c = keep.iter().map(|&i| c[i]).collect();
}

/// The likeliest tokens Mirostat 1 estimates the exponent of the list's Zipf law from (the paper's m).
pub const MIROSTAT_M: usize = 100;

/// How many of the list's first tokens Mirostat keeps (Basu et al., 2021), its weights `w` in the draw's order and `mu` its largest surprise kept, in bits. Version 2:
/// the tokens whose surprise, -log2 of their share of the list, is `mu` or less. Version 1: the Zipf exponent s estimated from the likeliest `MIROSTAT_M` tokens' ratios,
/// and the top-k of k = (e 2^mu / (1 - N^-e))^(1/s), e = s - 1, N the vocabulary. At least one, in f64 with libm's functions.
fn mirostat_keep(w: &[u64], version: u8, mu: f64, vocab: usize) -> usize {
    let total = w.iter().sum::<u64>() as f64;
    if version == 1 {
        let (mut tb, mut tt) = (0.0f64, 0.0f64);
        for i in 0..w.len().min(MIROSTAT_M).saturating_sub(1) {
            if w[i] == 0 || w[i + 1] == 0 {
                break;
            }
            let t = libm::log((i + 2) as f64 / (i + 1) as f64);
            tb += t * libm::log(w[i] as f64 / w[i + 1] as f64);
            tt += t * t;
        }
        if tt <= 0.0 {
            return 1;
        }
        let (s, n) = (tb / tt, vocab.max(2) as f64);
        let e = s - 1.0;
        // (e near 0: the limit, 2^mu / ln N)
        let base = if e.abs() < 1e-9 { libm::exp2(mu) / libm::log(n) } else { e * libm::exp2(mu) / (1.0 - libm::pow(n, -e)) };
        let k = libm::pow(base, 1.0 / s);
        return if k >= 1.0 { (k as usize).clamp(1, w.len()) } else { 1 };
    }
    w.iter().take_while(|&&x| x > 0 && total > 0.0 && -libm::log2(x as f64 / total) <= mu).count().max(1)
}

/// The token of the list `idx` (weights `w`, in the draw's order) that point `r` lands on: the first whose cumulative weight passes it; the first where none does (a list of weight 0).
fn land(idx: &[u32], w: &[u64], r: u64) -> u32 {
    let mut acc = 0u64;
    for (i, &x) in w.iter().enumerate() {
        acc += x;
        if acc > r {
            return idx[i];
        }
    }
    idx[0]
}

impl Sampler {
    /// A sampler for a request whose prompt is `prompt`.
    pub fn new(p: Params, prompt: &[u32]) -> Sampler {
        let mut seen = std::collections::HashMap::new();
        // (the prompt's tokens the penalties look back over: its last `repeat_last_n`, where that bounds them)
        let looked = &prompt[prompt.len() - p.repeat_last_n.map_or(prompt.len(), |n| n.min(prompt.len()))..];
        if p.repetition_penalty != 1.0 {
            for &t in looked {
                *seen.entry(t).or_insert(0) += 1;
            }
        }
        let window = match p.repeat_last_n {
            Some(_) => looked.iter().map(|&t| (t, false)).collect(),
            None => std::collections::VecDeque::new(),
        };
        let history = if p.dry.is_some() { prompt.to_vec() } else { Vec::new() };
        let running = p.running(&p.order);
        let chain = p.temperature > 0.0
            && (p.mirostat != 0
                || p.dynamic()
                || running.iter().any(|s| matches!(s, Stage::TopNSigma | Stage::Typical | Stage::Xtc | Stage::AdaptiveP))
                || running != p.running(&DEFAULT_ORDER));
        // (adaptive-p's average starts at its target, as if a long history had drawn it)
        let decay = (p.adaptive_decay as f64).clamp(0.0, 0.99);
        let ema = (p.adaptive_target as f64 / (1.0 - decay), 1.0 / (1.0 - decay));
        let (xtc, mu, host) = (Rng::new(p.seed ^ 0x5854_435F_5854_435F), 2.0 * p.mirostat_tau as f64, p.host_reason().is_some());
        let (rng, step_draws) = (Rng::new(p.seed), p.drawn_by_the_step());
        let guesses = Rng::new(p.seed ^ 0x4755_4553_5345_535F);
        // (a reply whose thinking is followed and begins inside it has its grammar wait for the thinking to close: `server::thinking_of` gives a grammar's reply the
        // thinking to follow only so)
        let gate = match (&p.constraint, &p.thinking) {
            (Some(c), Some(t)) if t.inside && !t.close.is_empty() => {
                Some(Gate { constraint: c.clone(), close: t.close.iter().chain(&t.after).copied().collect(), tail: Vec::new() })
            }
            _ => None,
        };
        let calls =
            p.calls.as_ref().map(|c| CallState { calls: c.clone(), tail: Vec::new(), thinking: c.think.as_ref().is_some_and(|t| t.2), inside: c.started });
        let gram = match &calls {
            Some(c) if c.inside => Some(c.calls.first.as_ref().unwrap_or(&c.calls.grammar).start()),
            _ if gate.is_some() => None,
            _ => p.constraint.as_ref().map(|c| c.start()),
        };
        let allowed = (!p.allowed.is_empty()).then(|| {
            let mut a = p.allowed.clone();
            a.sort_unstable();
            a.dedup();
            std::sync::Arc::new(a)
        });
        let bad_keep = p.bad_words.iter().map(Vec::len).max().unwrap_or(1).saturating_sub(1);
        let mut s = Sampler {
            p,
            rng,
            seen,
            said: std::collections::HashMap::new(),
            n_said: 0,
            suppress: Vec::new(),
            mask: Vec::new(),
            gram,
            gate,
            calls,
            allowed,
            entries: Vec::new(),
            entry_at: std::collections::HashMap::new(),
            window,
            history,
            chain,
            host,
            step_draws,
            guesses,
            xtc,
            mu,
            ema,
            probs: Vec::new(),
            bad_tail: Vec::new(),
            bad_keep,
        };
        for &(t, b) in &s.p.logit_bias.clone() {
            s.entry(t).bias = Some(b);
        }
        for t in s.seen.keys().copied().collect::<Vec<_>>() {
            s.entry(t).seen = true;
        }
        s
    }

    /// Token `t`'s entry, made where it has none.
    fn entry(&mut self, t: u32) -> &mut Entry {
        let at = *self.entry_at.entry(t).or_insert_with(|| {
            self.entries.push(Entry { token: t, bias: None, seen: false, said: 0, rescue: false });
            self.entries.len() - 1
        });
        &mut self.entries[at]
    }

    pub fn params(&self) -> &Params {
        &self.p
    }

    /// The generator moved on `draws` draws: where it is in a request whose answer holds that many sampled tokens (each took one draw, `walk`'s), so that
    /// a caller that knows only the seed and the step draws the step's token as `sample` would have (range.rs). The penalties' counts are not replayed.
    pub fn skip(&mut self, draws: u64) {
        for _ in 0..draws {
            self.rng.u64();
        }
    }

    /// The tokens that may not be chosen until `min_tokens` tokens have been.
    pub fn set_suppress(&mut self, tokens: Vec<u32>) {
        self.suppress = tokens;
    }

    fn suppressing(&self) -> bool {
        self.p.min_tokens > self.n_said && !self.suppress.is_empty()
    }

    /// The tokens the next row may not have: those held back until the least length, and each bad word's last token where the reply's tokens so far end with the
    /// rest of it (`Params::bad_words`).
    fn held(&self) -> Vec<u32> {
        let mut held = if self.suppressing() { self.suppress.clone() } else { Vec::new() };
        for w in self.p.bad_words.iter().filter(|w| !w.is_empty()) {
            let (rest, last) = w.split_at(w.len() - 1);
            if self.bad_tail.ends_with(rest) {
                held.push(last[0]);
            }
        }
        held
    }

    /// The next token from `logits` (one per token of the vocabulary), which the answer then holds.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let mut l = self.processed(logits);
        let tok = if self.p.temperature <= 0.0 { argmax(&l) } else { self.draw(&mut l) };
        self.note(tok);
        tok
    }

    /// A token put in the answer in the place of a draw (the mark that closes a thinking past its budget): held by the answer as a drawn one is.
    pub fn forced(&mut self, tok: u32) {
        self.note(tok);
    }

    /// The token chosen, held by the answer (the penalties' counts).
    fn note(&mut self, tok: u32) {
        if self.calls.is_some() {
            self.note_call(tok);
        } else if let Some(g) = &mut self.gram {
            g.consume(tok);
        } else if let Some(gate) = &mut self.gate {
            // (the thinking's closing mark, and what the family writes after it, the last of the reply's tokens: the grammar holds from the next token on)
            gate.tail.push(tok);
            if gate.tail.len() > gate.close.len() {
                gate.tail.remove(0);
            }
            if gate.tail == gate.close {
                self.gram = self.gate.take().map(|g| g.constraint.start());
            }
        }
        self.n_said += 1;
        if self.bad_keep > 0 {
            self.bad_tail.push(tok);
            if self.bad_tail.len() > self.bad_keep {
                self.bad_tail.remove(0);
            }
        }
        *self.said.entry(tok).or_insert(0) += 1;
        let (rep, said) = (self.p.repetition_penalty != 1.0, self.p.presence_penalty != 0.0 || self.p.frequency_penalty != 0.0);
        if rep {
            *self.seen.entry(tok).or_insert(0) += 1;
        }
        // (a bound on the tokens the penalties look back over: the oldest leaves the counts as the new one comes)
        let mut gone = None;
        if let Some(n) = self.p.repeat_last_n {
            self.window.push_back((tok, true));
            while self.window.len() > n {
                let Some((t, answer)) = self.window.pop_front() else { break };
                for (m, on) in [(&mut self.seen, rep), (&mut self.said, answer)] {
                    if let (true, Some(c)) = (on, m.get_mut(&t)) {
                        *c = c.saturating_sub(1);
                        if *c == 0 {
                            m.remove(&t);
                        }
                    }
                }
                gone = Some(t);
            }
        }
        if rep || said {
            for t in std::iter::once(tok).chain(gone.filter(|&t| t != tok)) {
                let (s, n) = (self.seen.contains_key(&t), self.said.get(&t).copied().unwrap_or(0));
                let e = self.entry(t);
                e.seen = rep && s;
                if said {
                    e.said = n;
                }
            }
        }
        if let Some(d) = &self.p.dry {
            self.history.push(tok);
            if let Some(n) = d.last_n.filter(|&n| self.history.len() > n.max(1).saturating_mul(2)) {
                self.history.drain(..self.history.len().saturating_sub(n));
            }
        }
    }

    /// The token chosen, where the reply's calls alone are held to a grammar: inside a call the grammar takes it, and is let go where it ends the call's closing mark; outside
    /// one (and outside the thinking) a token that ends a call's opening mark starts the grammar, given the white space after the mark in the same token (other text there:
    /// the call goes without the grammar).
    fn note_call(&mut self, tok: u32) {
        let Some(cs) = &mut self.calls else { return };
        let bytes = cs.calls.bytes(tok);
        cs.tail.extend_from_slice(&bytes);
        if cs.inside {
            if cs.tail.ends_with(&cs.calls.close) {
                self.gram = None;
                cs.inside = false;
                cs.tail.clear();
            } else if let Some(g) = &mut self.gram {
                g.consume(tok);
            }
        } else {
            loop {
                let think = cs.calls.think.as_ref();
                if cs.thinking {
                    match think.and_then(|t| find(&cs.tail, &t.1).map(|i| i + t.1.len())) {
                        Some(end) => {
                            cs.tail.drain(..end);
                            cs.thinking = false;
                            continue;
                        }
                        None => break,
                    }
                }
                let call = find(&cs.tail, &cs.calls.open);
                let opens = think.and_then(|t| find(&cs.tail, &t.0));
                match (call, opens) {
                    (Some(c), o) if o.is_none_or(|o| c < o) => {
                        let rest = cs.tail[c + cs.calls.open.len()..].to_vec();
                        if rest.iter().all(u8::is_ascii_whitespace) {
                            self.gram = Some(cs.calls.grammar.start_with(if rest.is_empty() { Vec::new() } else { cs.calls.tokens(&rest) }));
                            cs.inside = true;
                            cs.tail.clear();
                            break;
                        }
                        cs.tail = rest;
                    }
                    (_, Some(o)) => {
                        cs.tail.drain(..o + think.map_or(0, |t| t.0.len()));
                        cs.thinking = true;
                    }
                    _ => break,
                }
            }
        }
        // (the bytes a mark that ends in a later token may begin with)
        let keep = [cs.calls.open.len(), cs.calls.close.len()].into_iter().chain(cs.calls.think.iter().flat_map(|t| [t.0.len(), t.1.len()])).max().unwrap_or(0);
        if cs.tail.len() > keep {
            cs.tail.drain(..cs.tail.len() - keep);
        }
    }

    /// `logits` after the bias, the allowed tokens, the suppressed ones and the penalties: what the temperature and the cuts then see (what a GPU makes of the row, `Proc`).
    pub fn processed(&mut self, logits: &[f32]) -> Vec<f32> {
        let mut l: Vec<f32> = logits.to_vec();
        for e in &self.entries {
            if let (Some(b), Some(x)) = (e.bias, l.get_mut(e.token as usize)) {
                *x += b;
            }
        }
        if !self.p.allowed.is_empty() {
            if self.mask.len() != l.len() {
                self.mask = vec![false; l.len()];
                for &t in &self.p.allowed {
                    if let Some(m) = self.mask.get_mut(t as usize) {
                        *m = true;
                    }
                }
            }
            for (x, &ok) in l.iter_mut().zip(&self.mask) {
                if !ok {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        if let Some(g) = &mut self.gram {
            g.apply(&mut l);
        }
        let held = self.held();
        if !held.is_empty() {
            for &t in &held {
                if let Some(x) = l.get_mut(t as usize) {
                    *x = f32::NEG_INFINITY;
                }
            }
            // (a grammar that is whole and allows the end tokens alone, before the least length or the bad words: the reply ends, as it cannot go on)
            if let Some(g) = self.gram.as_ref().filter(|_| !l.iter().any(|&x| x > f32::NEG_INFINITY)) {
                for &e in g.ends() {
                    if let Some(x) = l.get_mut(e as usize) {
                        *x = 0.0;
                    }
                }
            }
        }
        if self.p.repetition_penalty != 1.0 {
            for &t in self.seen.keys() {
                if let Some(x) = l.get_mut(t as usize) {
                    *x = if *x > 0.0 { *x / self.p.repetition_penalty } else { *x * self.p.repetition_penalty };
                }
            }
        }
        if self.p.presence_penalty != 0.0 || self.p.frequency_penalty != 0.0 {
            for (&t, &n) in self.said.iter() {
                if let Some(x) = l.get_mut(t as usize) {
                    *x -= self.p.presence_penalty + self.p.frequency_penalty * n as f32;
                }
            }
        }
        if let Some(d) = &self.p.dry {
            for (t, pen) in d.penalties(&self.history) {
                if let Some(x) = l.get_mut(t as usize) {
                    *x -= pen;
                }
            }
        }
        l
    }

    /// Whether the request changes the row before its draw: penalties, a bias, allowed tokens, a grammar, or tokens held back until the least length. The candidates a draw takes
    /// are then of the row it sees (`Proc` put on it), not the model's.
    pub fn changes(&self) -> bool {
        let p = &self.p;
        p.repetition_penalty != 1.0
            || p.presence_penalty != 0.0
            || p.frequency_penalty != 0.0
            || !p.logit_bias.is_empty()
            || !p.allowed.is_empty()
            || self.gram.is_some()
            || !self.held().is_empty()
            || p.dry.is_some()
    }

    /// Whether a step can make this request's draws itself (`Draw`).
    pub fn drawn_by_the_step(&self) -> bool {
        self.step_draws
    }

    /// Whether a step can choose this request's next token itself as the request stands now: from the model's row as it is, and by that row alone. So can it for a request with tools while no call is open,
    /// for one whose grammar holds from the end of the thinking on, or with words it may not say, until the tokens so far begin one. Each of its tokens may change that: who takes several of a step's looks
    /// again behind each (`changes`), and a step is launched ahead of one only where none can (`drawn_by_the_step`). Not for one whose thinking is closed for it, or has tokens put behind it
    /// (`sched::Thinking::budget`, `after`): those stand in the place of what a row gives.
    pub fn chosen_by_the_step(&self) -> bool {
        !self.host && !self.changes() && self.p.thinking.as_ref().is_none_or(|t| t.budget.is_none() && t.after.is_empty())
    }

    /// Whether a step can choose this request's tokens itself, whatever the tokens so far have changed on the row, where it puts that on the row first (`proc`, `sched::ModelStep::lay`). Each row's changes
    /// are known once the token before it is read. Not where the draw reads the row on the host (`host_only`).
    pub fn laid_by_the_step(&self) -> bool {
        !self.host
    }

    /// Whether the request's next token is held to a grammar: its reply's, or that of a call that is open.
    pub fn in_a_grammar(&self) -> bool {
        self.gram.is_some()
    }

    /// Whether what the request changes on the rows of guesses follows from the guesses alone (`procs_ahead`): the masks of a grammar or of an open call, and a bias or an allowed list, which are the same
    /// on every row. Not penalties, a least length or words it may not say, which count the tokens so far, nor a thinking that is closed for it or has tokens put behind it.
    pub fn guided(&self) -> bool {
        let p = &self.p;
        !self.host
            && p.repetition_penalty == 1.0
            && p.presence_penalty == 0.0
            && p.frequency_penalty == 0.0
            && p.min_tokens == 0
            && p.bad_words.is_empty()
            && p.thinking.as_ref().is_none_or(|t| t.budget.is_none() && t.after.is_empty())
    }

    /// Whether penalties on the tokens so far are all that the request changes on its rows (with a bias or an allowed list, which are the same on every row): what they change on the row
    /// behind a guess then follows from the guesses before it (`counted_ahead`). Not with a bound on how far they look back, whose oldest token leaves as a new one comes.
    pub fn counted(&self) -> bool {
        let p = &self.p;
        let penalties = p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0;
        penalties
            && !self.host
            && p.repeat_last_n.is_none()
            && self.gram.is_none()
            && self.gate.is_none()
            && self.calls.is_none()
            && p.min_tokens == 0
            && p.dry.is_none()
            && p.bad_words.is_empty()
            && p.thinking.as_ref().is_none_or(|t| t.budget.is_none() && t.after.is_empty())
    }

    /// What the request's penalties change on the row behind each of the guesses `toks` (`counted`): what `proc` would make of it with those up to there in the reply.
    pub fn counted_ahead(&mut self, toks: &[u32]) -> Vec<Option<Proc>> {
        let Some(mut proc) = self.proc().filter(|_| self.counted()) else { return Vec::new() };
        let (rep, said) = (self.p.repetition_penalty != 1.0, self.p.presence_penalty != 0.0 || self.p.frequency_penalty != 0.0);
        let own = proc.entries.len();
        let behind = |&t: &u32| {
            let new = proc.entries[own..].iter().position(|e| e.token == t).map(|i| own + i);
            let i = self.entry_at.get(&t).copied().or(new).unwrap_or_else(|| {
                proc.entries.push(Entry { token: t, bias: None, seen: false, said: 0, rescue: false });
                proc.entries.len() - 1
            });
            let e = &mut proc.entries[i];
            e.seen |= rep;
            e.said += said as u32;
            Some(proc.clone())
        };
        toks.iter().map(behind).collect()
    }

    /// What the request changes on the rows of a step behind the guesses `toks` (`guided`), one for each: the row's request as it stands once those up to there are its reply, and whether a grammar holds that
    /// row. Behind a guess that the grammar bars nothing is worth taking, and no row chooses that guess. Behind the one that ends a call the rows are without a grammar again; where another call opens among
    /// the guesses `in_a_grammar` says otherwise than what is told here, and the row behind is not the request's. Fewer than `toks`, or none: the rows behind those are not to be had.
    pub fn procs_ahead(&mut self, toks: &[u32]) -> Vec<(Option<Proc>, bool)> {
        let Some(base) = self.proc().filter(|_| self.guided()) else { return Vec::new() };
        // (the guesses that are within the call: up to the one that ends it, which the grammar does not take)
        let within = match self.calls.as_ref().filter(|c| c.inside) {
            Some(c) => {
                let mut tail = c.tail.clone();
                let ends = |&t: &u32| {
                    tail.extend_from_slice(&c.calls.bytes(t));
                    tail.ends_with(&c.calls.close)
                };
                toks.iter().position(ends).unwrap_or(toks.len())
            }
            None => toks.len(),
        };
        let mut out = Vec::with_capacity(toks.len());
        if let Some(g) = self.gram.as_mut().filter(|_| within > 0) {
            let (ends, width) = (g.ends().to_vec(), g.width());
            out.extend(g.ahead(&toks[..within]).into_iter().map(|m| (Some(Proc { gram: Some((m, ends.clone(), width)), ..base.clone() }), true)));
            if out.len() < within {
                return Vec::new();
            }
        }
        let free = Proc { gram: None, ..base };
        let free = (free.allowed.is_some() || !free.entries.is_empty()).then_some(free);
        out.resize(toks.len(), (free, false));
        out
    }

    /// The draw for a step to make, `ahead` draws after the next one (a step in flight has those): the generator is left where it is, and goes on as each token is taken
    /// (`took`), so that a draw whose token is not taken is made again as it was.
    pub fn step_draw(&self, ahead: usize) -> Draw {
        let mut rng = Rng(self.rng.0);
        for _ in 0..ahead {
            rng.u64();
        }
        let p = &self.p;
        let (share, shift) = if p.top_p < 1.0 { parts(p.top_p) } else { (0, -1) };
        Draw {
            temperature: p.temperature,
            floor: if p.min_p > 0.0 { min_floor(p.min_p) } else { f32::NEG_INFINITY },
            top_k: p.top_k.min(i32::MAX as usize) as i32,
            share,
            shift,
            row: 0,
            point: rng.u64() >> 11,
        }
    }

    /// Whether the reply's guesses are checked by the rule that keeps the most of them (kernels/guesses.cu `check_guesses`): a guess drawn from the drafter's row is kept with the chance that the
    /// model's row gives it over the drafter's, and a token drawn from what the model's row has over the drafter's stands in the place of one that is not. Each token is then as likely as in a reply with
    /// no guesses, but the numbers of the seed no longer say which it is: so for a reply whose request names no seed (`Params::any_seed`). One that names it has the draw of its seed with guesses and
    /// without. Where a step cannot check a guess so, it is kept where it is the token the row's own draw gives, which the guess was drawn to meet (`guess_draws`), for the one reply as for the other.
    /// GLYD_ENGINE_GUESS_RATIO=0 in a development build: that for every reply.
    pub fn by_ratio(&self) -> bool {
        self.p.any_seed
            && self.p.temperature > 0.0
            && self.chosen_by_the_step()
            && crate::dynamic::guesses_drawn()
            && crate::tune!("GLYD_ENGINE_GUESS_RATIO").as_deref() != Some("0")
    }

    /// A number (53 bits) that no draw of the reply takes, each time another: what decides over a guess, and draws the token in its place (`Checked`).
    pub fn coin(&mut self) -> u64 {
        self.guesses.u64() >> 11
    }

    /// What a drafter's guesses at `n` of this request's next tokens are drawn with (`GuessDraws`), the first of them the token at `from`, which the draw `ahead` draws after the next one chooses. None
    /// for a request whose next token no step draws by itself (`chosen_by_the_step`, nor behind a grammar's mask, `guided`): its guesses are the drafter's likeliest tokens.
    pub fn guess_draws(&self, from: usize, ahead: usize, n: usize) -> Option<GuessDraws> {
        let draw = Draw { point: 0, ..self.step_draw(0) };
        let mut rng = Rng(self.rng.0);
        (0..ahead).for_each(|_| _ = rng.u64());
        (self.p.temperature > 0.0 && (self.chosen_by_the_step() || self.guided())).then(|| GuessDraws {
            draw,
            ratio: self.by_ratio(),
            from,
            points: (0..n).map(|_| rng.u64() >> 11).collect(),
        })
    }

    /// The token a step drew for this request (`step_draw`), held by the answer as one drawn here is.
    pub fn took(&mut self, tok: u32) {
        self.rng.u64();
        self.note(tok);
    }

    /// Whether the draw is made on the host from the row read (`Params::host_reason`): a GPU's view of the row does not serve it, and is not asked.
    pub fn host_only(&self) -> bool {
        self.host
    }

    /// What a GPU puts on the row before the next draw's candidates (`Proc`): None where the request changes nothing on it (`changes`), or its draw reads the row on the
    /// host (`host_only`). A grammar's mask is the one its worker makes beside the step (made here where no worker has it).
    pub fn proc(&mut self) -> Option<Proc> {
        if !self.changes() || self.host_only() {
            return None;
        }
        let gram = self.gram.as_mut().map(|g| {
            let h = g.handle().unwrap_or_else(|| crate::constrain::MaskHandle::Ready(std::sync::Arc::new(g.mask())));
            (h, g.ends().to_vec(), g.width())
        });
        let p = &self.p;
        Some(Proc {
            gram,
            allowed: self.allowed.clone(),
            suppress: self.held(),
            entries: self.entries.clone(),
            repetition: p.repetition_penalty,
            presence: p.presence_penalty,
            frequency: p.frequency_penalty,
        })
    }

    /// The temperature at which the next draw takes the total of the row's weights (`View::total`; a step can make it with its candidates): a draw with no top-k, but a min-p alone
    /// (whose walk is of the tokens it keeps). None for the largest logit or a top-k.
    pub fn total_need(&self) -> Option<f32> {
        let p = &self.p;
        (p.temperature > 0.0 && p.top_k == 0 && (p.top_p < 1.0 || p.min_p <= 0.0) && !self.host_only()).then_some(p.temperature)
    }

    /// What the next draw asks of a GPU before the step: the total's temperature (`total_need`), and what it puts on the row first (`proc`).
    pub fn gpu_ask(&mut self) -> (Option<f32>, Option<Proc>) {
        (self.total_need(), self.proc())
    }

    /// The next token from a GPU's view of the row the draw sees (`View`: its candidates, and past them its weights and tokens by range), never the row: the token `sample` gives
    /// from the row, seed for seed. The view is of the row the request's changes are put on where it `changes` it. None where the view has none (the generator untouched).
    pub fn sample_view(&mut self, v: &mut dyn View) -> Option<u32> {
        if self.host_only() {
            return None;
        }
        let c = v.cands().filter(|c| !c.is_empty())?;
        let tok = self.draw_view(v, &c)?;
        self.note(tok);
        Some(tok)
    }

    /// A draw at a temperature from the candidates `c` of the row the draw sees (the largest first) and the view past them.
    fn draw_view(&mut self, v: &mut dyn View, c: &[(u32, f32)]) -> Option<u32> {
        if self.p.temperature <= 0.0 {
            return Some(c[0].0);
        }
        let saved = Rng(self.rng.0);
        let tok = match self.kept(v, c) {
            Some(Kept::List(idx, w)) => Some(self.walk(&idx, &w)),
            Some(Kept::Past(q, wk)) => {
                let r = pick(self.rng.u64(), wk);
                // (the point among the candidates, the list's first tokens, else past them)
                let wc: Vec<u64> = c.iter().map(|x| weight((x.1 - q.max) / q.temperature)).collect();
                let mut acc = 0u64;
                match wc.iter().position(|&x| {
                    acc += x;
                    acc > r
                }) {
                    Some(i) => Some(c[i].0),
                    None => select(v, &q, Target::Weight(r + 1)).flatten().map(|a| a.token),
                }
            }
            None => None,
        };
        if tok.is_none() {
            self.rng = saved;
        }
        tok
    }

    /// The list a draw walks (`dist`, then `cut`) from the candidates `c` of the row it sees (the largest first; their largest not -inf) and the view past them: of the candidates
    /// alone where the top-k is within them, or the row's tokens are all among them, or the min-p or the top-p cut falls among them; else the query of its tokens past them (the
    /// top-k's k-th token found by count, the min-p a floor on the quotient, the top-p's token found by weight). None where the view gives none.
    fn kept(&self, v: &mut dyn View, c: &[(u32, f32)]) -> Option<Kept> {
        let p = &self.p;
        let (max, t, k) = (c[0].1, p.temperature, p.top_k);
        let gram = self.gram.is_some();
        // (a row of -inf: the list's first alone has a place, its weight 0; under a grammar the first of the row, as `dist` takes it)
        if !(max > f32::NEG_INFINITY) {
            let n = if gram || k == 1 { 1 } else { 2.min(c.len()) };
            return Some(Kept::List(c[..n].iter().map(|x| x.0).collect(), vec![0; n]));
        }
        let fin = c.iter().take_while(|x| x.1 > f32::NEG_INFINITY).count();
        let list = |n: usize| {
            // (as `dist` gives it: under a grammar the tokens taken out are not in it)
            let l: Vec<&(u32, f32)> = c[..n].iter().filter(|x| !gram || x.1 > f32::NEG_INFINITY).collect();
            self.cut(l.iter().map(|x| x.0).collect(), l.iter().map(|x| x.1).collect())
        };
        if (1..=c.len()).contains(&k) {
            let (idx, w) = list(k);
            return Some(Kept::List(idx, w));
        }
        if fin < c.len() {
            // (every token of the row that is not -inf is a candidate: the row's -inf ones weigh 0, and under a grammar are not in it)
            let (idx, w) = list(fin);
            return Some(Kept::List(idx, w));
        }
        let mut q = Query::all(max, t);
        if k > 0 {
            if let Some(at) = select(v, &q, Target::Count(k as u64))? {
                q.lo = at.key;
            }
        }
        let f = if p.min_p > 0.0 { min_floor(p.min_p) } else { f32::NEG_INFINITY };
        if f > 0.0 {
            // (a floor above the largest's quotient: `cut` keeps the largest alone)
            return Some(Kept::List(vec![c[0].0], vec![weight(0.0)]));
        }
        let qc: Vec<f32> = c.iter().map(|x| (x.1 - max) / t).collect();
        let wc: Vec<u64> = qc.iter().map(|&x| weight(x)).collect();
        let m = qc.iter().take_while(|&&x| x >= f).count();
        let (top_p, min_p) = (p.top_p < 1.0, p.min_p > 0.0);
        let total = match (top_p || !min_p, q.lo) {
            (false, _) => 0,
            (true, 0) => v.total(max, t)?,
            (true, _) => v.bins(&q)?.weight.iter().sum(),
        };
        let cut = top_p.then(|| share(p.top_p, total));
        if let Some(cut) = cut {
            let mut acc = 0u64;
            if let Some(i) = wc[..m].iter().position(|&w| {
                acc += w;
                acc >= cut
            }) {
                return Some(Kept::List(c[..=i].iter().map(|x| x.0).collect(), wc[..=i].to_vec()));
            }
        }
        if m < c.len() {
            return Some(Kept::List(c[..m].iter().map(|x| x.0).collect(), wc[..m].to_vec()));
        }
        let q = Query { floor: f, ..q };
        let whole = |v: &mut dyn View| v.bins(&q).map(|b| b.weight.iter().sum::<u64>());
        Some(match cut {
            Some(cut) => match select(v, &q, Target::Weight(cut))? {
                Some(at) => Kept::Past(Query { lo: at.key, ..q }, at.before_w + at.w),
                None => Kept::Past(q, whole(v)?),
            },
            None if !min_p => Kept::Past(q, total),
            None => Kept::Past(q, whole(v)?),
        })
    }

    fn draw(&mut self, l: &mut [f32]) -> u32 {
        let (idx, w) = self.dist(l);
        let tok = self.walk(&idx, &w);
        self.surprised(&idx, &w, tok);
        tok
    }

    /// Mirostat's step after a draw from the list `idx` (weights `w`): its largest surprise kept moves by eta times how far the token's surprise (in bits, of its share of
    /// the list) was from the target tau.
    fn surprised(&mut self, idx: &[u32], w: &[u64], tok: u32) {
        if self.adaptive() {
            // (adaptive-p's average takes the drawn token's probability before it weighed the list again)
            let decay = (self.p.adaptive_decay as f64).clamp(0.0, 0.99);
            if let Some(&p) = idx.iter().position(|&t| t == tok).and_then(|i| self.probs.get(i)) {
                self.ema = (p + decay * self.ema.0, 1.0 + decay * self.ema.1);
            }
        }
        if self.p.mirostat == 0 {
            return;
        }
        let total: u64 = w.iter().sum();
        if let Some(&x) = idx.iter().position(|&t| t == tok).map(|i| &w[i]).filter(|&&x| x > 0 && total > 0) {
            let s = -libm::log2(x as f64 / total as f64);
            self.mu -= self.p.mirostat_eta as f64 * (s - self.p.mirostat_tau as f64);
        }
    }

    /// The draw's list and its tokens' weights (in the draw's order: the larger logit first, the smaller token of equal ones): `chained` where the request's samplers are
    /// not today's in today's order, else `fixed`.
    fn dist(&mut self, l: &mut [f32]) -> (Vec<u32>, Vec<u64>) {
        if !self.chain {
            return self.fixed(l);
        }
        let (idx, w) = self.chained(l);
        if self.adaptive() {
            return self.adapted(idx, w);
        }
        (idx, w)
    }

    /// Whether adaptive-p chooses the token: the order names it, its target is 0 or more, Mirostat is off.
    fn adaptive(&self) -> bool {
        self.chain && self.p.runs(Stage::AdaptiveP) && self.p.order.contains(&Stage::AdaptiveP)
    }

    /// Adaptive-p (llama.cpp's, its PR 17927) on the list `idx` of weights `w`: each token's probability p its share of the list; the target this step is the
    /// request's (`adaptive_target`, held to 0..1) less how far the average of the drawn tokens' probabilities is from it (held to 0..1), so that what is drawn stays
    /// near the target on average; each token weighed again by the logit 5 - 10 d^2 / (1 + d), d = |p - target| / 0.3: the nearest the target the likeliest, the
    /// far ones held back. The probabilities are kept for the average (`surprised`). In f64, the weights as every draw's (`weight`).
    fn adapted(&mut self, idx: Vec<u32>, w: Vec<u64>) -> (Vec<u32>, Vec<u64>) {
        let total = w.iter().sum::<u64>() as f64;
        let probs: Vec<f64> = w.iter().map(|&x| if total > 0.0 { x as f64 / total } else { 0.0 }).collect();
        let target = (self.p.adaptive_target as f64).clamp(0.0, 1.0);
        let (sum, n) = self.ema;
        let now = if n == 0.0 { target } else { (2.0 * target - sum / n).clamp(0.0, 1.0) };
        let logits: Vec<f64> = probs
            .iter()
            .map(|&p| {
                let d = (p - now).abs() / 0.3;
                5.0 - 10.0 * d * d / (1.0 + d)
            })
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w = logits.iter().map(|&x| weight((x - max) as f32)).collect();
        self.probs = probs;
        (idx, w)
    }

    /// The temperature the list is drawn at from the temperature stage on: the request's, or a dynamic one (llama.cpp's `dynatemp_range`; Hu et al., 2023): in
    /// [temperature - range (0 at least), temperature + range] by the list's entropy at 1 over the most a list of its length has (ln N), to the power
    /// `dynatemp_exponent`: a list the model is sure of is drawn colder. A temperature of 0 keeps the likeliest token alone. `c` in the draw's order; in f64 with
    /// libm's logarithm and power, the same on every computer.
    fn temperature_of(&self, c: &mut Vec<(u32, f32)>) -> f32 {
        let (t, r) = (self.p.temperature, self.p.dynatemp_range);
        if !self.p.dynamic() || c.len() < 2 {
            return t;
        }
        let w: Vec<u64> = c.iter().map(|x| weight(x.1 - c[0].1)).collect();
        let total = w.iter().sum::<u64>() as f64;
        let h = -w.iter().filter(|&&x| x > 0).map(|&x| x as f64 / total).map(|p| p * libm::log(p)).sum::<f64>();
        let (lo, hi) = (((t - r) as f64).max(0.0), (t + r) as f64);
        let at = lo + (hi - lo) * libm::pow((h / libm::log(c.len() as f64)).clamp(0.0, 1.0), self.p.dynatemp_exponent as f64);
        if at <= 0.0 {
            c.truncate(1);
            return 1.0;
        }
        at as f32
    }

    /// The draw's list by the chain of the request's samplers (`Params::order`; Mirostat after the temperature, in the place of all of them): the row's tokens that are not
    /// -inf (none: token 0, as `fixed` gives it), in the draw's order, cut by each sampler in turn (each keeps one token at least), with their weights at the temperature
    /// where the order names it, else at 1. Today's samplers in today's order make `fixed`'s list and weights, token for token.
    fn chained(&mut self, l: &[f32]) -> (Vec<u32>, Vec<u64>) {
        let by = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0));
        let mut c: Vec<(u32, f32)> = l.iter().enumerate().filter(|(_, &x)| x > f32::NEG_INFINITY).map(|(t, &x)| (t as u32, x)).collect();
        if c.is_empty() {
            return (vec![0], vec![0]);
        }
        let weights = |c: &[(u32, f32)], t: f32| -> Vec<u64> { c.iter().map(|x| weight((x.1 - c[0].1) / t)).collect() };
        let (mut sorted, mut t) = (false, 1.0f32);
        let order = if self.p.mirostat != 0 { vec![Stage::Temperature] } else { self.p.order.clone() };
        for s in order.into_iter().filter(|&s| self.p.runs(s)) {
            if s == Stage::TopNSigma {
                top_n_sigma(&mut c, self.p.top_n_sigma);
                continue;
            }
            if s == Stage::TopK && !sorted && self.p.top_k < c.len() {
                c.select_nth_unstable_by(self.p.top_k - 1, by);
                c.truncate(self.p.top_k);
            }
            if !sorted {
                c.sort_by(by);
                sorted = true;
            }
            match s {
                Stage::TopK => c.truncate(self.p.top_k),
                Stage::Temperature => t = if self.p.mirostat == 0 { self.temperature_of(&mut c) } else { self.p.temperature },
                Stage::Typical => {
                    let w = weights(&c, t);
                    typical(&mut c, &w, self.p.typical_p);
                }
                Stage::TopP => {
                    let w = weights(&c, t);
                    let cut = share(self.p.top_p, w.iter().sum());
                    let mut acc = 0u64;
                    let keep = w
                        .iter()
                        .position(|&x| {
                            acc += x;
                            acc >= cut
                        })
                        .map_or(w.len(), |i| i + 1);
                    c.truncate(keep.max(1));
                }
                Stage::MinP => {
                    let (floor, max) = (min_floor(self.p.min_p), c[0].1);
                    let keep = c.iter().take_while(|x| (x.1 - max) / t >= floor).count();
                    c.truncate(keep.max(1));
                }
                Stage::Xtc => {
                    // (its chance first, each step it is on, from its own generator)
                    let u = (self.xtc.u64() >> 11) as f64 / (1u64 << 53) as f64;
                    if u < self.p.xtc_probability as f64 {
                        let w = weights(&c, t);
                        let total = w.iter().sum::<u64>() as f64;
                        let above = w.iter().take_while(|&&x| x as f64 >= self.p.xtc_threshold as f64 * total).count();
                        if above >= 2 {
                            c.drain(..above - 1);
                        }
                    }
                }
                Stage::TopNSigma | Stage::AdaptiveP => {}
            }
        }
        if !sorted {
            c.sort_by(by);
        }
        if self.p.mirostat != 0 {
            let keep = mirostat_keep(&weights(&c, t), self.p.mirostat, self.mu, l.len());
            c.truncate(keep);
        }
        (c.iter().map(|x| x.0).collect(), weights(&c, t))
    }

    /// The draw's list in today's fixed order: top-k, temperature, min-p and top-p over the processed row.
    fn fixed(&self, l: &mut [f32]) -> (Vec<u32>, Vec<u64>) {
        // the candidates by probability, largest first, cut by top-k, then min-p, then top-p
        if self.gram.is_some() && self.p.top_k > 0 {
            // (a grammar leaves a share of the row, often most of it: the top-k is taken in one pass, the logits with their tokens beside them, a buffer of twice k cut to k each time it fills, and the k-th
            // largest logit so far a floor that the rest must pass; the order is the one below's, the larger logit first and, of equal ones, the smaller token)
            // (a request's top_k is any number: no more than the row has)
            let (k, by) =
                (self.p.top_k.min(l.len()), |a: &(f32, u32), b: &(f32, u32)| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            let mut c: Vec<(f32, u32)> = Vec::with_capacity(2 * k + 1);
            let mut floor = f32::NEG_INFINITY;
            for (i, &x) in l.iter().enumerate() {
                if x > floor {
                    c.push((x, i as u32));
                    if c.len() >= 2 * k {
                        c.select_nth_unstable_by(k - 1, by);
                        c.truncate(k);
                        floor = c[k - 1].0;
                    }
                }
            }
            if !c.is_empty() {
                if c.len() > k {
                    c.select_nth_unstable_by(k - 1, by);
                    c.truncate(k);
                }
                c.sort_by(by);
                return self.cut(c.iter().map(|x| x.1).collect(), c.iter().map(|x| x.0).collect());
            }
        }
        let mut idx: Vec<u32> = (0..l.len() as u32).collect();
        if self.gram.is_some() {
            // (a grammar leaves a few tokens of the row: the rest are not sorted)
            idx.retain(|&i| l[i as usize] > f32::NEG_INFINITY);
            if idx.is_empty() {
                idx.push(0);
            }
        }
        let by_logit = |a: &u32, b: &u32| l[*b as usize].partial_cmp(&l[*a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b));
        if self.p.top_k > 0 && self.p.top_k < idx.len() {
            idx.select_nth_unstable_by(self.p.top_k - 1, by_logit);
            idx.truncate(self.p.top_k);
        }
        idx.sort_by(by_logit);
        let vals: Vec<f32> = idx.iter().map(|&i| l[i as usize]).collect();
        self.cut(idx, vals)
    }

    /// The candidates `idx` (their logits `vals`, largest first) after the min-p and top-p cuts, with their weights (`weight` of their quotients at the temperature, about the first): the
    /// tokens whose quotient is at least min-p's floor (`min_floor`; the first at least), then up to the first whose cumulative weight reaches top-p of the whole list's (all of those
    /// where none does).
    fn cut(&self, mut idx: Vec<u32>, vals: Vec<f32>) -> (Vec<u32>, Vec<u64>) {
        let max = vals[0];
        let qs: Vec<f32> = vals.iter().map(|&v| (v - max) / self.p.temperature).collect();
        let mut w: Vec<u64> = qs.iter().map(|&q| weight(q)).collect();
        let total: u64 = w.iter().sum();
        if self.p.min_p > 0.0 {
            let floor = min_floor(self.p.min_p);
            let keep = qs.iter().take_while(|&&q| q >= floor).count().max(1);
            w.truncate(keep);
            idx.truncate(keep);
        }
        if self.p.top_p < 1.0 {
            let cut = share(self.p.top_p, total);
            let mut acc = 0u64;
            let keep = w
                .iter()
                .position(|&x| {
                    acc += x;
                    acc >= cut
                })
                .map_or(w.len(), |i| i + 1);
            w.truncate(keep.max(1));
            idx.truncate(keep.max(1));
        }
        (idx, w)
    }

    /// The generator's draw among the tokens `idx` of weights `w` (in the draw's order): one number, landed on their sum (`pick`, `land`).
    fn walk(&mut self, idx: &[u32], w: &[u64]) -> u32 {
        let r = pick(self.rng.u64(), w.iter().sum());
        land(idx, w, r)
    }
}

/// What a step says of a token: its log-probability and the likeliest tokens', all of the row's raw logits as the model made them (the log-softmax before the bias, the penalties, the temperature and
/// top-k or top-p: what vLLM's default `raw_logprobs` mode gives, whatever the draw looked at).
#[derive(Clone, Debug, PartialEq)]
pub struct Lp {
    pub token: u32,
    pub logprob: f64,
    /// The `k` likeliest tokens and their log-probabilities, the likeliest first (equal ones by the smaller token).
    pub top: Vec<(u32, f64)>,
    /// The token's place among all of the row's, 1 the likeliest: where the row was not read whole and the token is past the candidates the GPU gave of it, the
    /// least it can be (one past them).
    pub rank: u32,
}

/// `token`'s place among the likeliest of a row, largest first (`Lp::rank`): one past them where it is not there.
pub fn rank_among(cands: &[(u32, f32)], token: u32) -> u32 {
    cands.iter().position(|c| c.0 == token).unwrap_or(cands.len()) as u32 + 1
}

/// `token`'s place in the whole row (`Lp::rank`), equal logits by the smaller token.
pub fn rank_in(row: &[f32], token: u32) -> u32 {
    let Some(&x) = row.get(token as usize) else { return row.len() as u32 + 1 };
    row.iter().enumerate().filter(|&(i, &y)| y > x || (y == x && (i as u32) < token)).count() as u32 + 1
}

/// The log-sum-exp of a row of logits about its largest, in f64: what a log-probability is a logit less.
pub fn log_sum_exp(row: &[f32]) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().map(|&x| x as f64 - max).filter(|&d| d > -745.0).map(f64::exp).sum();
    max + sum.ln()
}

/// `token`'s log-probability under `row` (one logit per token) and the `k` likeliest tokens'. `cands`: the GPU's largest logits of the row, largest first (a list of at least `k` gives the `k` likeliest without
/// a search of the row; the row's own log-sum-exp is still read from it).
pub fn logprobs_of(row: &[f32], token: u32, k: usize, cands: Option<&[(u32, f32)]>) -> Lp {
    let lse = log_sum_exp(row);
    let logprob = row.get(token as usize).map_or(f64::NEG_INFINITY, |&x| x as f64 - lse);
    let top = match cands {
        Some(c) if k <= c.len() => c[..k].iter().map(|&(t, x)| (t, x as f64 - lse)).collect(),
        _ => {
            let mut idx: Vec<u32> = (0..row.len() as u32).collect();
            let by_logit = |a: &u32, b: &u32| row[*b as usize].partial_cmp(&row[*a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b));
            if k < idx.len() && k > 0 {
                idx.select_nth_unstable_by(k - 1, by_logit);
            }
            idx.truncate(k);
            idx.sort_by(by_logit);
            idx.into_iter().map(|t| (t, row[t as usize] as f64 - lse)).collect()
        }
    };
    Lp { token, logprob, top, rank: rank_in(row, token) }
}

/// The first largest of `l` (torch.argmax's choice among equals).
pub fn argmax(l: &[f32]) -> u32 {
    let (mut best, mut at) = (f32::NEG_INFINITY, 0usize);
    for (i, &x) in l.iter().enumerate() {
        if x > best {
            best = x;
            at = i;
        }
    }
    at as u32
}

/// What a GPU's kernels make of a row of logits, made on the host (the tests, and the kernels' checks: kcheck.rs): its candidates (`topk64_f32`), its total, bins and tokens of a
/// query (`draw_total`, `draw_bins`, `draw_tokens`), a row as their view, and the draw an engine makes from them.
#[cfg(any(test, feature = "dev"))]
pub mod emu {
    use super::*;

    /// The `kern::TOPK` largest of a row, largest first, equal ones by the smaller token (`topk64_f32`).
    pub fn top(w: &[f32]) -> Vec<(u32, f32)> {
        let mut i: Vec<u32> = (0..w.len() as u32).collect();
        i.sort_by(|&a, &b| key32(w[b as usize]).cmp(&key32(w[a as usize])).then(a.cmp(&b)));
        i[..crate::kern::TOPK.min(w.len())].iter().map(|&t| (t, w[t as usize])).collect()
    }

    /// The sum of the weights of the row's tokens (not -inf) about `max` at temperature `t`.
    pub fn total(w: &[f32], max: f32, t: f32) -> u64 {
        bins(w, &Query::all(max, t)).weight.iter().sum()
    }

    /// The query's tokens of the row in its bins.
    pub fn bins(w: &[f32], q: &Query) -> Bins {
        let mut b = Bins::empty();
        for (t, &x) in w.iter().enumerate() {
            if let Some((k, wt)) = q.holds(x, t as u32) {
                b.add(k, wt, q.shift);
            }
        }
        b
    }

    /// The query's tokens of the row (token and logit), in the row's order.
    pub fn tokens(w: &[f32], q: &Query) -> Vec<(u32, f32)> {
        w.iter().enumerate().filter(|(t, &x)| q.holds(x, *t as u32).is_some()).map(|(t, &x)| (t as u32, x)).collect()
    }

    /// The samplings a draw meets: greedy; top-k within the candidates and past them (200, 5,000, more than the row); top-p and min-p alone and together, near 1 and far; temperatures.
    pub fn samplings() -> Vec<Params> {
        let d = Params::default();
        let mut out = vec![Params { temperature: 0.0, ..d.clone() }];
        for (temperature, top_k, top_p, min_p) in [
            (1.0, 0, 1.0, 0.0),
            (0.7, 0, 0.95, 0.0),
            (1.0, 0, 0.999, 0.0),
            (1.3, 0, 0.5, 0.0),
            (1.0, 0, 1.0, 0.05),
            (0.9, 0, 1.0, 0.5),
            (1.1, 0, 0.8, 0.02),
            (1.0, 20, 0.9, 0.0),
            (1.0, 64, 1.0, 0.1),
            (1.0, 65, 1.0, 0.0),
            (0.8, 200, 0.95, 0.0),
            (1.0, 200, 1.0, 0.01),
            (1.0, 5000, 0.9, 0.05),
            (2.0, 1 << 40, 0.99, 0.0),
            (0.3, 0, 0.9, 0.0),
            (1.0, 1, 1.0, 0.0),
            (1.0, 0, 1.0, 1.5),
            (1.0, 0, 0.0, 0.0),
        ] {
            out.push(Params { temperature, top_k, top_p, min_p, ..d.clone() });
        }
        out
    }

    /// The token the step's kernel draws from a row (kernels/engine.cu `draw_rows`): what it computes, in the draw's order (the largest first, equal values by the smaller token).
    /// A value's tokens weigh the same; a place in the list is then a value and how many of its tokens come before.
    pub fn draw_of(row: &[f32], d: &Draw) -> u32 {
        draw_and_cut(row, d).0
    }

    /// What a draw leaves of its row (kernels/engine.cu `DrawCut`): the tokens at the floor or above whose keys are `low` or more, which weigh `kept` together.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Cut {
        pub kept: u64,
        pub low: u64,
    }

    /// `draw_of`, and what the draw left of the row.
    pub fn draw_and_cut(row: &[f32], d: &Draw) -> (u32, Cut) {
        let first = top(row)[0];
        let q = |x: f32| (x - first.1) / d.temperature;
        // (each value the row has, not -inf, in the draw's order: the value and its tokens, ascending)
        let mut values: std::collections::BTreeMap<std::cmp::Reverse<u32>, (f32, Vec<u32>)> = Default::default();
        for (t, &x) in row.iter().enumerate().filter(|(_, x)| **x > f32::NEG_INFINITY) {
            values.entry(std::cmp::Reverse(key32(x))).or_insert((x, Vec::new())).1.push(t as u32);
        }
        // the first token at which the list holds `want` of the count or of the weight: the weight up to and with it, and the token
        let find = |by_count: bool, want: u64| -> Option<(u64, u64, u32)> {
            let (mut n, mut w) = (0u64, 0u64);
            for (x, toks) in values.values() {
                let (c, each) = (toks.len() as u64, weight(q(*x)));
                if (if by_count { n + c } else { w + c * each }) >= want {
                    let j = if by_count { want - n } else { (want - w).div_ceil(each) };
                    let t = toks[j as usize - 1];
                    return Some((w + j * each, key(*x, t), t));
                }
                (n, w) = (n + c, w + c * each);
            }
            None
        };
        let sum = |keep: &dyn Fn(f32) -> bool| values.values().filter(|v| keep(v.0)).map(|v| v.1.len() as u64 * weight(q(v.0))).sum::<u64>();
        let (mut list, mut low) = (sum(&|_| true), 0);
        if d.top_k > 0 {
            (list, low) = find(true, d.top_k as u64).map_or((list, low), |x| (x.0, x.1));
        }
        let mut kept = list.min(sum(&|x| q(x) >= d.floor));
        if d.shift >= 0 && list > 0 {
            let x = d.share as u128 * list as u128;
            let cut = if d.shift < 128 { (x + (1u128 << d.shift) - 1) >> d.shift } else { (x > 0) as u128 };
            let end = find(false, (cut as u64).max(1));
            kept = kept.min(end.map_or(list, |x| x.0));
            low = low.max(end.map_or(0, |x| x.1));
        }
        if kept == 0 {
            return (first.0, Cut::default());
        }
        (find(false, ((d.point as u128 * kept as u128) >> 53) as u64 + 1).map_or(first.0, |x| x.2), Cut { kept, low })
    }

    /// The parts of a guess's check in whole numbers (kernels/guesses.cu `check_guesses`), of the model's row as its draw cuts it and of what the guess was drawn from.
    pub struct Parts {
        /// Of each token that the guess was drawn among: the token, its weight there, its weight in the model's cut row, and how much of that is covered.
        pub of: Vec<(u32, u64, u64, u64)>,
        /// What those of the first weights weigh together, and the model's cut row.
        pub sum: u64,
        pub kept: u64,
    }

    impl Parts {
        /// What the token `t` of `row` weighs as the draw `d` cuts it.
        pub fn weight(row: &[f32], d: &Draw, cut: &Cut, max: f32, t: u32) -> u64 {
            let x = row.get(t as usize).copied().unwrap_or(f32::NEG_INFINITY);
            let q = (x - max) / d.temperature;
            if x > f32::NEG_INFINITY && key(x, t) >= cut.low && q >= d.floor {
                weight(q)
            } else {
                0
            }
        }

        pub fn new(row: &[f32], d: &Draw, cut: &Cut, list: &[(u32, u64)]) -> Parts {
            let (sum, max) = (list.iter().map(|x| x.1).sum::<u64>(), top(row)[0].1);
            let of = list.iter().map(|&(t, v)| {
                let w = Parts::weight(row, d, cut, max, t);
                (t, v, w, w.min((v as f64 * (cut.kept as f64 / sum as f64)) as u64))
            });
            Parts { of: of.collect(), sum, kept: cut.kept }
        }

        /// Of the 2^53 numbers that decide over the `i`th token as the guess, those below this one keep it.
        pub fn keeps(&self, i: usize) -> f64 {
            let (_, v, _, m) = self.of[i];
            if v == 0 {
                return 0.0;
            }
            (m as f64 * self.sum as f64) / (v as f64 * self.kept as f64) * 9007199254740992.0
        }

        /// What is not covered of the model's cut row: the weight that a token is drawn from in the place of a guess that is not kept.
        pub fn left(&self) -> u64 {
            self.kept - self.of.iter().map(|x| x.3).sum::<u64>()
        }

        /// That weight as the kernel goes through it, each token with its own: those the guess was drawn among, then the others, by what is left of their numbers by 1,024 and then by the numbers.
        pub fn rest(&self, row: &[f32], d: &Draw, cut: &Cut) -> Vec<(u32, u64)> {
            let max = top(row)[0].1;
            let mut others: Vec<u32> = (0..row.len() as u32).filter(|t| self.of.iter().all(|x| x.0 != *t)).collect();
            others.sort_by_key(|t| (t % 1024, *t));
            let own = self.of.iter().map(|x| (x.0, x.2 - x.3));
            own.chain(others.into_iter().map(|t| (t, Parts::weight(row, d, cut, max, t)))).collect()
        }
    }

    /// The token at the place of the guess `guess`, drawn as the `at`th of `list`, as the kernel makes it: `d` the step's draw there, `coin` the number that decides, `point` the one
    /// that a token in the guess's place is drawn with.
    pub fn check_of(row: &[f32], d: &Draw, list: &[(u32, u64)], at: usize, (coin, point): (u64, u64)) -> u32 {
        let (tok, cut) = draw_and_cut(row, d);
        if list.iter().all(|x| x.1 == 0) || cut.kept == 0 {
            return tok;
        }
        let p = Parts::new(row, d, &cut, list);
        if (coin as f64) < p.keeps(at) {
            return list[at].0;
        }
        let left = p.left();
        if left == 0 {
            return tok;
        }
        let r = ((point as u128 * left as u128) >> 53) as u64;
        let mut acc = 0u64;
        let hit = p.rest(row, d, &cut).into_iter().find(|x| {
            acc += x.1;
            acc > r
        });
        hit.map_or(tok, |x| x.0)
    }

    /// The guess the kernels draw from a drafter's row (kernels/guesses.cu): its `TOPK` largest logits cut as the ask says and `point` landed on what is left; with the tokens left, their weights, and the
    /// place of the guess among them.
    pub fn guess_of(row: &[f32], a: &GuessAsk, point: u64) -> (Vec<(u32, u64)>, usize) {
        let c = top(row);
        let q = |x: f32| (x - c[0].1) / a.temperature;
        let mut list: Vec<(u32, u64)> = c.iter().map(|x| (x.0, weight(q(x.1)))).collect();
        list.truncate(if a.top_k > 0 { a.top_k as usize } else { c.len() });
        let all: u64 = list.iter().map(|x| x.1).sum();
        list.truncate(c.iter().skip(1).take_while(|x| q(x.1) >= a.floor).count() + 1);
        if a.shift >= 0 {
            let x = a.share as u128 * all as u128;
            let want = if a.shift < 128 { (x + (1u128 << a.shift) - 1) >> a.shift } else { (x > 0) as u128 }.max(1);
            let mut acc = 0u128;
            let end = list.iter().position(|x| {
                acc += x.1 as u128;
                acc >= want
            });
            list.truncate(end.map_or(list.len(), |i| i + 1));
        }
        let kept: u64 = list.iter().map(|x| x.1).sum();
        if kept == 0 {
            return (list, 0);
        }
        let r = ((point as u128 * kept as u128) >> 53) as u64;
        let mut acc = 0u64;
        let at = list.iter().position(|x| {
            acc += x.1;
            acc > r
        });
        (list, at.unwrap_or(0))
    }

    /// A row on the host as a GPU's view of it, counting the queries past the candidates it answers (its total is made with the step's candidates, as a GPU's is: not counted).
    pub struct Row<'a> {
        pub row: &'a [f32],
        pub asks: usize,
    }

    impl View for Row<'_> {
        fn cands(&mut self) -> Option<Vec<(u32, f32)>> {
            Some(top(self.row))
        }
        fn total(&mut self, max: f32, t: f32) -> Option<u64> {
            Some(total(self.row, max, t))
        }
        fn bins(&mut self, q: &Query) -> Option<Bins> {
            self.asks += 1;
            Some(bins(self.row, q))
        }
        fn tokens(&mut self, q: &Query, cap: usize) -> Option<Vec<(u32, f32)>> {
            self.asks += 1;
            Some(tokens(self.row, q)).filter(|v| v.len() <= cap)
        }
    }

    /// The token an engine draws for `s` from `row` (the model's logits) by a GPU's view of the row it sees, and whether it read the row. Where the request changes the row, that
    /// row as the GPU makes it is held to `processed`'s bit for bit first.
    pub fn draw(s: &mut Sampler, row: &[f32]) -> (u32, bool) {
        let w = match s.proc() {
            Some(p) => {
                let w = p.resolve(row.len()).apply(row);
                let host = s.processed(row);
                assert!(w.iter().zip(&host).all(|(a, b)| a.to_bits() == b.to_bits()), "the row the GPU makes is not the host's");
                w
            }
            None => row.to_vec(),
        };
        match s.sample_view(&mut Row { row: &w, asks: 0 }) {
            Some(t) => (t, false),
            None => (s.sample(row), true),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(mut x: u64) -> impl FnMut() -> u64 {
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    /// What a penalty changes on the rows behind guesses is what it changes once they are the reply's: a token said before, one said twice among them and a new one; and a request that
    /// changes its rows by more than counts has none made ahead.
    #[test]
    fn penalties_are_counted_ahead_as_they_are_counted() {
        let sampler = |p: Params| Sampler::new(p, &[5, 9, 5, 2]);
        for (rep, pres, freq) in [(1.1, 0.0, 0.0), (1.0, 0.5, 0.0), (1.3, 0.2, 0.4)] {
            let p = Params { repetition_penalty: rep, presence_penalty: pres, frequency_penalty: freq, logit_bias: vec![(9, 1.5)], ..Params::default() };
            let (mut ahead, mut one) = (sampler(p.clone()), sampler(p));
            let guesses = [9, 7, 7, 5, 11, 9];
            let made = ahead.counted_ahead(&guesses);
            assert!(ahead.counted() && made.len() == guesses.len());
            let sorted = |p: &Proc| {
                let mut r = p.resolve(16);
                r.entries.sort_by_key(|e| e.token);
                r
            };
            for (t, m) in guesses.iter().zip(&made) {
                one.note(*t);
                assert_eq!(sorted(m.as_ref().unwrap()), sorted(&one.proc().unwrap()), "after {t} at {rep}, {pres}, {freq}");
            }
            // (and nothing of them is counted yet)
            assert_eq!(
                sorted(&ahead.proc().unwrap()),
                sorted(
                    &sampler(Params {
                        logit_bias: vec![(9, 1.5)],
                        repetition_penalty: rep,
                        presence_penalty: pres,
                        frequency_penalty: freq,
                        ..Params::default()
                    })
                    .proc()
                    .unwrap()
                )
            );
        }
        for p in [
            Params::default(),
            Params { min_tokens: 3, repetition_penalty: 1.1, ..Params::default() },
            Params { repeat_last_n: Some(8), repetition_penalty: 1.1, ..Params::default() },
        ] {
            let mut s = sampler(p);
            assert!(!s.counted() && s.counted_ahead(&[1, 2]).is_empty());
        }
    }

    /// A guess checked by what it was drawn from leaves every token its own chance: over small rows, however the model's row is cut and whatever the guess was drawn from, all the ways that a token can come
    /// out are added up, the guesses each with their chance, kept and not, and each token's sum is its share of the model's cut row, to rounding. A guess that the model's cut leaves out is never kept.
    /// Fault: with the token that takes the place of a guess drawn from the model's row itself, and not from what it has over the other, the sums are others, by far.
    #[test]
    fn a_checked_guess_leaves_each_token_its_chance() {
        let mut next = xorshift(0x2026_1225_0000_0007);
        let mut noise = |n: usize, by: f32| (0..n).map(|_| ((next() >> 40) as f32 / 16_777_216.0 - 0.5) * by).collect::<Vec<f32>>();
        let (mut cases, mut barred, mut seen) = (0, 0, 0);
        for (vocab, near) in [(16, 0.3), (72, 1.0), (72, 8.0), (2056, 3.0)] {
            let row = noise(vocab, 9.0);
            // (the drafter's row: the model's with other noise on it, from nearly the same to nothing of it)
            let its: Vec<f32> = row.iter().zip(noise(vocab, near)).map(|(x, y)| if near > 4.0 { y } else { x + y }).collect();
            for (temperature, top_k, top_p, min_p) in
                [(1.0, 0, 1.0, 0.0), (0.7, 5, 1.0, 0.0), (1.3, 0, 0.8, 0.0), (1.0, 12, 0.9, 0.05), (2.5, 0, 1.0, 0.0), (0.05, 0, 0.99, 0.0)]
            {
                let s = Sampler::new(Params { temperature, top_k, top_p, min_p, ..Params::default() }, &[]);
                let d = s.step_draw(0);
                let ask = GuessDraws { draw: d, ratio: true, from: 0, points: vec![0] }.ask(0, 1.0);
                let (list, _) = emu::guess_of(&its, &ask, 0);
                let (_, cut) = emu::draw_and_cut(&row, &d);
                let p = emu::Parts::new(&row, &d, &cut, &list);
                let (rest, left) = (p.rest(&row, &d, &cut), p.left());
                assert_eq!(rest.iter().map(|x| x.1).sum::<u64>(), left, "what is drawn from in a guess's place weighs what is not covered");
                let two53 = 9007199254740992.0;
                let (mut out, mut wrong, mut lost) = (vec![0f64; vocab], vec![0f64; vocab], 0.0);
                for (i, &(t, v, w, _)) in p.of.iter().enumerate() {
                    let (drawn, kept) = (v as f64 / p.sum as f64, (p.keeps(i) / two53).min(1.0));
                    assert!(w > 0 || kept == 0.0, "a guess the model's row has no weight for is kept");
                    barred += (w == 0) as usize;
                    out[t as usize] += drawn * kept;
                    lost += drawn * (1.0 - kept);
                }
                wrong.copy_from_slice(&out);
                let max = emu::top(&row)[0].1;
                let own = |t: usize| emu::Parts::weight(&row, &d, &cut, max, t as u32) as f64 / cut.kept as f64;
                rest.iter().filter(|_| left > 0).for_each(|x| out[x.0 as usize] += lost * x.1 as f64 / left as f64);
                (0..vocab).for_each(|t| wrong[t] += lost * own(t));
                let apart = |x: &[f64]| (0..vocab).map(|t| (x[t] - own(t)).abs()).fold(0.0, f64::max);
                assert!(apart(&out) < 1e-9, "{vocab} tokens, {near} apart, {temperature} {top_k} {top_p} {min_p}: a chance {} off", apart(&out));
                seen += (apart(&wrong) > 1e-3) as usize;
                cases += 1;
                // (and the token by the numbers themselves: at both ends of what keeps a guess, and at both ends of each token's part of the rest)
                for (i, x) in p.of.iter().enumerate().step_by(if vocab > 100 { 13 } else { 3 }) {
                    let edge = p.keeps(i).ceil() as u64;
                    if edge > 0 {
                        assert_eq!(emu::check_of(&row, &d, &list, i, (edge - 1, 0)), x.0);
                    }
                    if edge < 1 << 53 && left > 0 {
                        let mut acc = 0u64;
                        for &(t, w) in rest.iter().filter(|x| x.1 > left >> 40) {
                            // (the least number whose place in the rest is this token's first)
                            let before: u64 = rest.iter().take_while(|y| y.0 != t).map(|y| y.1).sum();
                            let point = (((before as u128) << 53).div_ceil(left as u128)) as u64;
                            assert_eq!(emu::check_of(&row, &d, &list, i, (edge, point)), t, "{w} of {left}");
                            acc += 1;
                            if acc > 5 {
                                break;
                            }
                        }
                    }
                }
            }
        }
        assert!(cases == 24 && barred > 20 && seen > 8, "{cases} cases, {barred} guesses the model's cut leaves out, the fault seen in {seen}");
    }

    /// A reply's guesses are checked by the ratio only where its request names no seed and its draws turn on the rows alone. They are drawn with the numbers of its draws, whichever rule checks them; the
    /// numbers they are checked with are none of those, and others each time.
    #[test]
    fn a_seed_named_keeps_its_draws() {
        let of = |named: Option<u64>, penalty: f32| {
            let mut p = Params { temperature: 1.0, presence_penalty: penalty, ..Params::default() };
            p.seeded(named);
            Sampler::new(p, &[])
        };
        let (named, mut any, changed) = (of(Some(7), 0.0), of(None, 0.0), of(None, 0.5));
        assert_eq!((named.by_ratio(), any.by_ratio(), changed.by_ratio()), (false, true, false));
        let draws = |s: &Sampler| (0..4).map(|k| s.step_draw(k).point).collect::<Vec<_>>();
        let own = draws(&named);
        assert_eq!(named.guess_draws(9, 1, 3).map(|g| (g.ratio, g.from, g.points)), Some((false, 9, own[1..].to_vec())));
        let own = draws(&any);
        let coins: Vec<u64> = (0..64).map(|_| any.coin()).collect();
        assert!(coins.iter().enumerate().all(|(i, x)| !own.contains(x) && !coins[..i].contains(x)));
        assert_eq!(any.guess_draws(9, 0, 4).map(|g| (g.ratio, g.points)), Some((true, own)));
        assert_eq!(changed.guess_draws(9, 0, 4), None);
    }

    /// A step chooses the tokens of a request with words it may not say until its tokens begin one of them, and again after; its guesses are drawn for just as long. One whose rows are always changed has none
    /// of that, nor has one drawn on the host.
    #[test]
    fn a_step_chooses_until_a_token_changes_the_rows_after_it() {
        let of = |p: Params| Sampler::new(Params { temperature: 1.0, any_seed: true, ..p }, &[]);
        let mut s = of(Params { bad_words: vec![vec![5, 6], vec![8, 9, 10]], ..Params::default() });
        assert!(!s.drawn_by_the_step());
        for (tok, stands) in [(1, true), (5, false), (5, false), (7, true), (8, true), (9, false), (6, true), (10, true)] {
            s.took(tok);
            assert_eq!((s.chosen_by_the_step(), s.by_ratio(), s.guess_draws(0, 0, 1).is_some()), (stands, stands, stands), "after {tok}");
        }
        for p in [Params { repetition_penalty: 1.1, ..Params::default() }, Params { typical_p: 0.5, ..Params::default() }] {
            let s = of(p);
            assert!(!s.chosen_by_the_step() && !s.by_ratio() && s.guess_draws(0, 0, 1).is_none());
        }
        assert!(of(Params::default()).chosen_by_the_step());
        for (budget, after, stands) in [(None, vec![], true), (Some(5), vec![], false), (None, vec![20, 21], false)] {
            let t = crate::sched::Thinking { open: vec![7], close: vec![8], inside: true, budget, count: Default::default(), message: Vec::new(), after };
            assert_eq!(of(Params { thinking: Some(t), ..Params::default() }).chosen_by_the_step(), stands);
        }
    }

    /// A weight is exp(q) to within its float's rounding (4e-7 of it) and a unit of 2^-40 of the largest's, at the floats from -32 to 0 (every 61st, each k's boundaries on the
    /// way); 0 at and below -32, for -inf and for not a number.
    #[test]
    fn a_weight_is_exp_to_its_rounding() {
        assert_eq!(
            (weight(0.0), weight(-0.0), weight(f32::NEG_INFINITY), weight(f32::NAN), weight(-32.0), weight(-40.0)),
            (1 << WBITS, 1 << WBITS, 0, 0, 0, 0)
        );
        for b in (0x8000_0001u32..0xC200_0000).step_by(61) {
            let q = f32::from_bits(b);
            let (w, e) = (weight(q), (q as f64).exp() * (1u64 << WBITS) as f64);
            assert!((w as f64 - e).abs() <= e * 4e-7 + 1.0, "q {q}: weight {w}, exp {e}");
        }
    }

    /// `share` is the ceiling of p w, exactly: against the product in whole numbers of p's own fraction, for floats of every size and weights up to a row's.
    #[test]
    fn a_share_is_the_ceiling_of_the_product() {
        let mut next = xorshift(0x2545_F491_4F6C_DD1D);
        for i in 0..20_000 {
            let p = match i % 4 {
                0 => (next() % 1_000_000) as f32 / 1_000_000.0,
                1 => f32::from_bits(0x3000_0000 + (next() % 0x0F80_0000) as u32),
                2 => [0.95, 0.9, 0.5, 0.05, 0.1, 1.0, 0.999, 1e-30, 1.5][i / 4 % 9],
                _ => f32::from_bits((next() % 0x0080_0000) as u32),
            };
            let w = next() >> (next() % 64);
            // (p = m / 2^s: the ceiling of m w / 2^s)
            let (m, s) = {
                let b = p.to_bits();
                let e = (b >> 23) & 0xFF;
                if e == 0 {
                    ((b & 0x7F_FFFF) as u128, 149)
                } else {
                    (((b & 0x7F_FFFF) | 0x80_0000) as u128, 150 - e as i32)
                }
            };
            let x = m * w as u128;
            let want = if s >= 128 { (x > 0) as u128 } else { x.div_ceil(1u128 << s) };
            assert_eq!(share(p, w) as u128, want.min(u64::MAX as u128), "p {p} w {w}");
        }
        assert_eq!((share(0.0, 9), share(-1.0, 9), share(f32::NAN, 9), share(0.5, 0), share(0.5, 9), share(1.0, 9)), (0, 0, 0, 0, 5, 9));
        assert_eq!(share(1e30, u64::MAX), u64::MAX);
    }

    /// Rows of every kind a draw meets, of `v` tokens: a sure token, a few alike, a hundred alike, a flat row (its 95% nucleus thousands of tokens), all equal, ramps, a tail of -inf,
    /// fewer finite tokens than the candidates, and bf16 values with many equal ones.
    fn kinds_of_rows(v: usize, seed: u64) -> Vec<(String, Vec<f32>)> {
        let mut next = xorshift(seed);
        let bf = |x: f32| f32::from_bits(x.to_bits() & 0xFFFF_0000);
        let mut rows = Vec::new();
        let floor = |next: &mut dyn FnMut() -> u64| -> Vec<f32> { (0..v).map(|_| bf(-12.0 + (next() % 400) as f32 / 100.0)).collect() };
        for (name, hot, level) in [("a sure token", 4, 8.0f32), ("thirty alike", 30, 4.0), ("a hundred alike", 100, 3.0)] {
            let mut r = floor(&mut next);
            for _ in 0..hot {
                r[(next() % v as u64) as usize] = bf(level + (next() % 300) as f32 / 100.0);
            }
            rows.push((name.to_string(), r));
        }
        rows.push(("flat".into(), (0..v).map(|_| bf((next() % 1000) as f32 / 4000.0)).collect()));
        rows.push(("flat, f32".into(), (0..v).map(|_| (next() % 1_000_000) as f32 / 3e6).collect()));
        rows.push(("all equal".into(), vec![1.5; v]));
        rows.push(("a ramp".into(), (0..v).map(|t| -(t as f32) / v as f32 * 6.0).collect()));
        rows.push(("a falling ramp of ties".into(), (0..v).map(|t| bf(-((t / 37) as f32) * 0.125)).collect()));
        let mut r = floor(&mut next);
        for x in r.iter_mut().skip(v / 3) {
            *x = f32::NEG_INFINITY;
        }
        rows.push(("a third, the rest -inf".into(), r));
        let mut r = vec![f32::NEG_INFINITY; v];
        for _ in 0..40 {
            r[(next() % v as u64) as usize] = bf((next() % 100) as f32 / 10.0);
        }
        rows.push(("40 finite".into(), r));
        rows.push(("both zeros and far ones".into(), (0..v).map(|t| [0.0, -0.0, -40.0, -25.0][(next() % 4) as usize] + (t % 3) as f32 * 0.0).collect()));
        rows
    }

    /// A draw from a GPU's view of the row (its candidates, and past them the weights and tokens of ranges: `View`, `select`) is the draw from the row, seed for seed, for every kind
    /// of row and every sampling, and never reads the row: a flat row's 95% nucleus of thousands of tokens, a top-k of 200 or 5,000, a min-p past the candidates. The queries past
    /// the candidates are asked where the cut or the point lies past them, and none where it does not.
    #[test]
    fn a_draw_from_a_view_is_the_draw_from_the_row() {
        let (mut draws, mut past) = (0usize, 0usize);
        for v in [3000usize, 30_000] {
            for (name, row) in kinds_of_rows(v, 0x9E37_79B9_7F4A_7C15 ^ v as u64) {
                for (i, base) in emu::samplings().into_iter().enumerate() {
                    let p = Params { seed: (i * 7 + v) as u64, ..base };
                    let (mut whole, mut gpu) = (Sampler::new(p.clone(), &[]), Sampler::new(p.clone(), &[]));
                    let mut asks = 0;
                    for step in 0..6 {
                        let mut view = emu::Row { row: &row, asks: 0 };
                        let got = gpu.sample_view(&mut view);
                        let want = whole.sample(&row);
                        assert_eq!(got, Some(want), "{name}, {v} tokens, {p:?}, step {step}");
                        asks += view.asks;
                        draws += 1;
                    }
                    past += (asks > 0) as usize;
                    // (a draw the candidates hold asks nothing past them: greedy, a top-k within them, a sure row's top-p)
                    if p.temperature <= 0.0 || (1..=64).contains(&p.top_k) || (name == "a sure token" && p.top_k == 0 && p.top_p == 0.95) {
                        assert_eq!(asks, 0, "{name}, {p:?}");
                    }
                }
            }
        }
        assert!(past > 100, "{past} samplings of {draws} draws asked past the candidates");
    }

    /// The draw a step makes itself (`Draw`, the kernel's way: `emu::draw_of`) is the draw from the row, seed for seed, for every kind of row of bf16 values and every sampling;
    /// drawn one ahead of a token not taken yet it is the same, and the generator goes on only as tokens are taken.
    #[test]
    fn a_draw_the_step_makes_is_the_draw_from_the_row() {
        let mut draws = 0usize;
        for v in [3000usize, 30_000] {
            for (name, row) in kinds_of_rows(v, 0x2545_F491_4F6C_DD1D ^ v as u64) {
                if row.iter().any(|x| x.to_bits() & 0xFFFF != 0) {
                    continue;
                }
                for (i, base) in emu::samplings().into_iter().enumerate().filter(|(_, p)| p.temperature > 0.0) {
                    let p = Params { seed: (i * 13 + v) as u64, ..base };
                    let (mut whole, mut step) = (Sampler::new(p.clone(), &[]), Sampler::new(p.clone(), &[]));
                    assert!(step.drawn_by_the_step());
                    for k in 0..6 {
                        let (now, next) = (step.step_draw(0), step.step_draw(1));
                        let want = whole.sample(&row);
                        assert_eq!(emu::draw_of(&row, &now), want, "{name}, {v} tokens, {p:?}, draw {k}");
                        assert_eq!(step.step_draw(0), now);
                        step.took(want);
                        assert_eq!(step.step_draw(0), next);
                        draws += 1;
                    }
                }
            }
        }
        assert!(draws > 1000, "{draws} draws");
        // (what turns on the tokens before, or on more than the row's largest and its weights, is not the step's to draw)
        let not = [
            Params { repetition_penalty: 1.1, ..Params::default() },
            Params { frequency_penalty: 0.5, ..Params::default() },
            Params { logit_bias: vec![(3, 1.0)], ..Params::default() },
            Params { min_tokens: 2, ..Params::default() },
            Params { bad_words: vec![vec![3, 4]], ..Params::default() },
            Params { typical_p: 0.9, ..Params::default() },
            Params { mirostat: 2, ..Params::default() },
            Params { temperature: 0.0, ..Params::default() },
        ];
        assert!(Params { temperature: 1.0, ..Params::default() }.drawn_by_the_step());
        for p in not {
            let p = Params { temperature: if p.temperature == 0.0 { 0.0 } else { 1.0 }, ..p };
            assert!(!p.drawn_by_the_step(), "{p:?}");
        }
    }

    /// A flat row's nucleus: thousands of tokens hold 95% of its weight, and the draw lands among them as the row's does, from what a GPU gives of a few ranges, not the row.
    #[test]
    fn a_flat_rows_nucleus_of_thousands_is_drawn_without_the_row() {
        let v = 262_144usize;
        let mut next = xorshift(0x51ED_270B_27C3_B1A5);
        let row: Vec<f32> = (0..v).map(|_| f32::from_bits((((next() % 2000) as f32 / 1000.0).to_bits()) & 0xFFFF_0000)).collect();
        for (temperature, top_p, min_p, top_k) in
            [(1.0f32, 0.95f32, 0.0f32, 0usize), (0.7, 0.9, 0.0, 0), (1.0, 1.0, 0.3, 0), (1.0, 0.95, 0.0, 20_000), (1.0, 1.0, 0.0, 0)]
        {
            let p = Params { temperature, top_p, min_p, top_k, seed: 11, ..Params::default() };
            let (mut whole, mut gpu) = (Sampler::new(p.clone(), &[]), Sampler::new(p.clone(), &[]));
            // (the nucleus: the tokens the row's own cut keeps)
            let (kept, _) = whole.dist(&mut row.clone());
            assert!(kept.len() > 1000, "{p:?}: a nucleus of {}", kept.len());
            for step in 0..8 {
                let mut view = emu::Row { row: &row, asks: 0 };
                assert_eq!(gpu.sample_view(&mut view), Some(whole.sample(&row)), "{p:?}, step {step}");
                assert!(view.asks <= 24, "{p:?}: {} queries", view.asks);
            }
        }
    }

    /// The draw an engine makes from the GPU's view of the row the draw sees (the penalties, a bias, allowed tokens and the tokens held back put on the row first, `Proc`) is the
    /// draw from the model's whole row (`sample`), seed for seed and step by step as the penalties' counts grow, whatever the sampling; the row the GPU makes is `processed`'s bit for
    /// bit at every step, and the row is never read.
    #[test]
    fn a_draw_from_the_row_the_gpu_makes_is_the_rows() {
        let v = 3000usize;
        let mut seed = 0x51ed_270b_27c3_b1a5u64;
        let mut unit = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        let draws = [
            Params { temperature: 0.0, ..Params::default() },
            Params { temperature: 0.8, top_k: 20, top_p: 0.9, ..Params::default() },
            Params { temperature: 1.0, top_k: 64, min_p: 0.05, ..Params::default() },
            Params { temperature: 0.7, top_k: 1, ..Params::default() },
            Params { temperature: 1.0, top_p: 0.95, ..Params::default() },
            Params { temperature: 0.9, min_p: 0.1, ..Params::default() },
            Params { temperature: 1.1, top_p: 0.8, min_p: 0.02, ..Params::default() },
            Params { temperature: 1.0, ..Params::default() },
            Params { temperature: 0.6, top_k: 100, ..Params::default() },
            Params { temperature: 1.0, top_k: 200, top_p: 0.9, ..Params::default() },
        ];
        let changes = [
            Params { repetition_penalty: 1.3, ..Params::default() },
            Params { repetition_penalty: 0.8, ..Params::default() },
            Params { presence_penalty: 0.6, frequency_penalty: 0.4, ..Params::default() },
            Params { logit_bias: vec![(5, 3.0), (2999, -2.0), (17, 9.0), (1234, 100.0)], ..Params::default() },
            Params {
                logit_bias: vec![(7, -100.0), (9, 1.0), (9, 2.5)],
                repetition_penalty: 1.2,
                frequency_penalty: -0.5,
                presence_penalty: 0.25,
                ..Params::default()
            },
            Params { allowed: (0..v as u32).step_by(7).chain([4, 4, 9999]).collect(), presence_penalty: 1.0, ..Params::default() },
            Params { min_tokens: 30, repetition_penalty: 1.1, ..Params::default() },
            // (the penalties' last 7 tokens alone: a token that leaves them is no longer changed)
            Params { repeat_last_n: Some(7), repetition_penalty: 1.4, presence_penalty: 0.5, frequency_penalty: 0.3, ..Params::default() },
        ];
        for (i, d) in draws.iter().enumerate() {
            for (j, c) in changes.iter().enumerate() {
                let p = Params { temperature: d.temperature, top_k: d.top_k, top_p: d.top_p, min_p: d.min_p, seed: (i * 31 + j) as u64, ..c.clone() };
                let prompt: Vec<u32> = (0..40).map(|i| (i * 37 % v) as u32).collect();
                let (mut whole, mut gpu) = (Sampler::new(p.clone(), &prompt), Sampler::new(p.clone(), &prompt));
                for s in [&mut whole, &mut gpu] {
                    s.set_suppress(vec![0, 1, 7]);
                }
                for step in 0..60 {
                    // a row of bf16 values (as the GPU's logits are): a low floor, a few tied, both zeros, a few tokens far above it and the tokens said so far among them;
                    // every fifth step flat
                    let bf = |x: f32| f32::from_bits(x.to_bits() & 0xffff_0000);
                    let spread = if step % 5 == 4 { 0.5 } else { 8.0 };
                    let mut row: Vec<f32> = (0..v).map(|_| bf(unit() * spread - 12.0)).collect();
                    for t in (0..v).step_by(97) {
                        row[t] = row[(t + 1) % v];
                    }
                    row[11] = -0.0;
                    row[12] = 0.0;
                    if step % 5 != 4 {
                        for _ in 0..5 {
                            row[(unit() * v as f32) as usize % v] = bf(unit() * 5.0 + 3.0);
                        }
                        for (&t, _) in whole.said.iter().take(6) {
                            row[t as usize] = 7.5;
                        }
                    }
                    let (got, read) = emu::draw(&mut gpu, &row);
                    let want = whole.sample(&row);
                    assert_eq!(got, want, "{p:?}, step {step}");
                    assert!(!read, "{p:?}, step {step}: the row was read");
                }
            }
        }
    }

    /// A view that cannot answer (a query it has no bins for) leaves the generator where it was: the draw is then made from the row, as if the view had not been asked.
    #[test]
    fn a_view_that_fails_leaves_the_draw_to_the_row() {
        struct Cands<'a>(&'a [f32]);
        impl View for Cands<'_> {
            fn cands(&mut self) -> Option<Vec<(u32, f32)>> {
                Some(emu::top(self.0))
            }
            fn bins(&mut self, _: &Query) -> Option<Bins> {
                None
            }
            fn tokens(&mut self, _: &Query, _: usize) -> Option<Vec<(u32, f32)>> {
                None
            }
        }
        let row: Vec<f32> = (0..3000).map(|t| ((t * 7919) % 1000) as f32 / 5000.0).collect();
        let p = Params { temperature: 1.0, top_p: 0.95, seed: 5, ..Params::default() };
        let (mut a, mut b) = (Sampler::new(p.clone(), &[]), Sampler::new(p, &[]));
        for _ in 0..5 {
            assert_eq!(a.sample_view(&mut Cands(&row)), None);
            assert_eq!(a.sample(&row), b.sample(&row));
        }
    }

    /// What a GPU is asked to put on the row: nothing where the request changes nothing; the bias, the penalties' tokens as the answer grows (the prompt's for the repetition penalty), the allowed
    /// list and the tokens held back until the least length (and not after); a bias that names a token twice: its last (as the server's JSON object keeps its last key).
    #[test]
    fn the_changes_a_gpu_puts_on_the_row() {
        assert!(Sampler::new(Params { temperature: 0.7, top_k: 5, ..Params::default() }, &[3]).proc().is_none());
        let mut s = Sampler::new(Params { repetition_penalty: 1.5, presence_penalty: 0.5, logit_bias: vec![(9, 2.0)], ..Params::default() }, &[3, 4, 3]);
        let r = s.proc().unwrap().resolve(16);
        assert_eq!(r.words, None);
        let mut e = r.entries.clone();
        e.sort_by_key(|e| e.token);
        assert_eq!(
            e,
            vec![
                Entry { token: 3, bias: None, seen: true, said: 0, rescue: false },
                Entry { token: 4, bias: None, seen: true, said: 0, rescue: false },
                Entry { token: 9, bias: Some(2.0), seen: false, said: 0, rescue: false },
            ]
        );
        let row = vec![1.0f32; 16];
        s.sample(&row);
        s.sample(&row);
        // (greedy: token 0 twice, said twice; token 9 is the bias's)
        let r = s.proc().unwrap().resolve(16);
        assert!(r.entries.contains(&Entry { token: 9, bias: Some(2.0), seen: true, said: 2, rescue: false }), "{:?}", r.entries);
        // the allowed list and the tokens held back (past the vocabulary: none)
        let mut s = Sampler::new(Params { allowed: vec![2, 40, 5, 2, 100], min_tokens: 1, ..Params::default() }, &[]);
        s.set_suppress(vec![5, 70]);
        let r = s.proc().unwrap().resolve(64);
        assert_eq!(r.words, Some(vec![1 << 2, 1 << 8]));
        s.sample(&[0.0; 64]);
        assert_eq!(s.proc().unwrap().resolve(64).words, Some(vec![(1 << 2) | (1 << 5), 1 << 8]), "the least length reached: nothing held back");
        let mut twice = Sampler::new(Params { logit_bias: vec![(1, 1.0), (1, 2.0)], ..Params::default() }, &[]);
        assert_eq!(twice.proc().unwrap().resolve(4).entries, vec![Entry { token: 1, bias: Some(2.0), seen: false, said: 0, rescue: false }]);
        assert_eq!(twice.processed(&[0.0; 4]), vec![0.0, 2.0, 0.0, 0.0]);
    }

    /// vLLM's bad words: a word's last token is taken out where the reply's tokens so far end with the rest of it (a word of one token: always), on the host's
    /// row and in what a GPU puts on its row alike; a request with bad words is not greedy's largest logit alone.
    #[test]
    fn bad_words_take_a_words_last_token_out() {
        let row = |top: usize| {
            let mut r = vec![0.0f32; 64];
            (r[top], r[top + 1]) = (9.0, 8.0);
            r
        };
        let p = Params { bad_words: vec![vec![7], vec![3, 5]], ..Params::default() };
        assert!(!p.greedy());
        let mut s = Sampler::new(p, &[]);
        assert_eq!(s.sample(&row(7)), 8, "a word of one token");
        assert_eq!((s.sample(&row(5)), s.sample(&row(3))), (5, 3), "the word's start not said: its last token is not taken out");
        let r = s.proc().unwrap().resolve(64);
        assert_eq!(r.words.as_ref().map(|w| w[0]), Some(!((1 << 5) | (1 << 7))));
        assert_eq!(r.apply(&row(5)), s.processed(&row(5)));
        assert_eq!(s.sample(&row(5)), 6, "after the word's start");
        assert_eq!(s.sample(&row(5)), 5);
    }

    fn logits() -> Vec<f32> {
        // token 3 the largest, then 1, then 7, the rest low
        let mut l = vec![-5.0f32; 10];
        l[3] = 4.0;
        l[1] = 3.0;
        l[7] = 2.0;
        l
    }

    #[test]
    fn a_models_defaults() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-gen-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(generation_defaults(&dir).temperature, 1.0);
        // (a text diffusion model's is 0 where its release says none; what the release says holds)
        std::fs::write(dir.join("config.json"), r#"{"architectures": ["LLaDA2MoeModelLM"]}"#).unwrap();
        assert_eq!(generation_defaults(&dir).temperature, 0.0);
        std::fs::write(dir.join("generation_config.json"), r#"{"do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95}"#).unwrap();
        let p = generation_defaults(&dir);
        assert_eq!((p.temperature, p.top_k, p.top_p, p.repetition_penalty), (0.6, 20, 0.95, 1.0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn temperature_zero_is_the_first_largest() {
        let mut s = Sampler::new(Params::default(), &[]);
        assert_eq!(s.sample(&logits()), 3);
        let mut tie = logits();
        tie[5] = 4.0;
        assert_eq!(s.sample(&tie), 3);
    }

    #[test]
    fn a_request_with_no_seed_gets_its_own() {
        let seeds: std::collections::HashSet<u64> = (0..1000).map(|_| fresh_seed()).collect();
        assert_eq!(seeds.len(), 1000);
    }

    #[test]
    fn the_same_seed_draws_the_same_tokens() {
        let p = Params { temperature: 1.0, seed: 42, ..Params::default() };
        let (mut a, mut b) = (Sampler::new(p.clone(), &[]), Sampler::new(p, &[]));
        let (x, y): (Vec<u32>, Vec<u32>) = ((0..50).map(|_| a.sample(&logits())).collect(), (0..50).map(|_| b.sample(&logits())).collect());
        assert_eq!(x, y);
        let mut c = Sampler::new(Params { temperature: 1.0, seed: 43, ..Params::default() }, &[]);
        assert_ne!(x, (0..50).map(|_| c.sample(&logits())).collect::<Vec<_>>());
    }

    #[test]
    fn top_k_top_p_and_min_p_cut_the_candidates() {
        let draws = |p: Params| -> std::collections::HashSet<u32> {
            let mut s = Sampler::new(p, &[]);
            (0..400).map(|_| s.sample(&logits())).collect()
        };
        let base = Params { temperature: 2.0, seed: 1, ..Params::default() };
        assert!(draws(base.clone()).len() > 3);
        assert_eq!(draws(Params { top_k: 1, ..base.clone() }), [3].into());
        assert!(draws(Params { top_k: 2, ..base.clone() }).is_subset(&[3, 1].into()));
        assert!(draws(Params { top_p: 0.5, ..base.clone() }).len() <= 3);
        assert!(draws(Params { min_p: 0.5, ..base }).is_subset(&[3, 1].into()));
    }

    /// The draws keep the distribution the weights say: a token's share of many draws is its weight's share of the list's, for a top-p, a min-p and a whole row.
    #[test]
    fn the_draws_are_distributed_as_the_weights() {
        let row = vec![2.0f32, 1.5, 0.3, -1.0, 0.9, 1.4, -2.0, 0.0];
        for p in [
            Params { temperature: 0.8, seed: 7, ..Params::default() },
            Params { temperature: 1.0, top_p: 0.9, seed: 8, ..Params::default() },
            Params { temperature: 1.2, min_p: 0.2, seed: 9, ..Params::default() },
        ] {
            let mut s = Sampler::new(p.clone(), &[]);
            let (idx, w) = s.dist(&mut row.clone());
            let total: u64 = w.iter().sum();
            let n = 200_000;
            let mut c = vec![0f64; row.len()];
            for _ in 0..n {
                c[s.sample(&row) as usize] += 1.0;
            }
            for (t, x) in idx.iter().zip(&w) {
                let (got, want) = (c[*t as usize] / n as f64, *x as f64 / total as f64);
                assert!((got - want).abs() < 0.005, "{p:?}: token {t} drawn {got:.4} of the time, its weight {want:.4}");
            }
        }
    }

    #[test]
    fn what_a_draw_asks_of_the_gpu() {
        let ask = |p: Params| Sampler::new(p, &[]).total_need();
        let d = Params { temperature: 0.7, ..Params::default() };
        for (p, want) in [
            (Params { top_k: 20, ..d.clone() }, None),
            (Params { top_k: 200, top_p: 0.9, ..d.clone() }, None),
            (Params { top_p: 0.95, ..d.clone() }, Some(0.7)),
            (d.clone(), Some(0.7)),
            (Params { top_p: 0.95, min_p: 0.05, ..d.clone() }, Some(0.7)),
            (Params { min_p: 0.05, ..d.clone() }, None),
            (Params { temperature: 0.0, ..d.clone() }, None),
        ] {
            assert_eq!(ask(p.clone()), want, "{p:?}");
        }
        // (a least length with tokens to take out: the row the draw sees, until it is reached)
        let mut s = Sampler::new(Params { temperature: 1.0, top_k: 20, min_tokens: 1, ..Params::default() }, &[]);
        s.set_suppress(vec![3]);
        assert!(s.changes() && s.gpu_ask().1.is_some());
        s.sample(&logits());
        assert!(!s.changes() && s.gpu_ask().1.is_none());
    }

    #[test]
    fn penalties_move_what_was_said() {
        // the largest, said once, is overtaken by the second under a presence penalty greater than the gap
        let mut s = Sampler::new(Params { temperature: 0.0, presence_penalty: 1.5, ..Params::default() }, &[]);
        assert_eq!(s.sample(&logits()), 3);
        assert_eq!(s.sample(&logits()), 1);
        // the repetition penalty acts on the prompt's tokens too
        let mut r = Sampler::new(Params { temperature: 0.0, repetition_penalty: 2.0, ..Params::default() }, &[3]);
        assert_eq!(r.sample(&logits()), 1, "token 3's 4.0 is halved to 2.0, so token 1's 3.0 is the largest");
    }

    /// vLLM's logit_bias: the bias is added to the logits of the row before the penalties and the temperature, so it moves greedy choices too, and a token outside the largest 64 can
    /// be made the choice (a request with a bias is drawn from the row with the bias put on it: `Proc`).
    #[test]
    fn a_logit_bias_is_added_to_the_row_before_anything_else() {
        let mut row = logits();
        row.extend(std::iter::repeat_n(-5.0f32, 300)); // 310 tokens, the first three of them the likely ones
        let biased = |bias: Vec<(u32, f32)>, t: f32, seed: u64| Sampler::new(Params { temperature: t, seed, logit_bias: bias, ..Params::default() }, &[]);
        // greedy: a bias of 100 on a token that is last of the row makes it the choice; one of -100 on the largest takes it out
        assert_eq!(biased(vec![(309, 100.0)], 0.0, 0).sample(&row), 309);
        assert_eq!(biased(vec![(3, -100.0)], 0.0, 0).sample(&row), 1);
        assert_eq!(biased(vec![], 0.0, 0).sample(&row), 3);
        // a bias too small to overtake does not change the greedy choice; the gap 4.0 - 3.0 is closed by 1.5 on the second
        assert_eq!(biased(vec![(1, 0.5)], 0.0, 0).sample(&row), 3);
        assert_eq!(biased(vec![(1, 1.5)], 0.0, 0).sample(&row), 1);
        // drawn: +100 on one token is every draw, -100 on the likeliest never one of them
        let mut s = biased(vec![(250, 100.0)], 1.0, 5);
        assert!((0..50).all(|_| s.sample(&row) == 250));
        let mut s = biased(vec![(3, -100.0)], 3.0, 6);
        assert!((0..300).all(|_| s.sample(&row) != 3));
        // the same bias gives the same draws as no bias on a row that holds the bias in it (bias added by hand): the order of the steps is bias, then temperature
        let mut hand = row.clone();
        hand[7] += 2.0;
        let (mut a, mut b) = (biased(vec![(7, 2.0)], 1.3, 11), biased(vec![], 1.3, 11));
        assert!((0..100).all(|_| a.sample(&row) == b.sample(&hand)));
        // a token the row has no place for is ignored (the server refuses it before)
        assert_eq!(biased(vec![(100_000, 50.0)], 0.0, 0).sample(&row), 3);
        // the penalties come after the bias: a presence penalty acts on what the bias made the choice
        let mut p = Sampler::new(Params { temperature: 0.0, presence_penalty: 1.5, logit_bias: vec![(250, 100.0)], ..Params::default() }, &[]);
        assert_eq!(p.sample(&row), 250);
        assert_eq!(p.sample(&row), 250, "100 is more than a penalty of 1.5");
        // the GPU's candidates are of the row with the bias on it
        assert!(biased(vec![(250, 100.0)], 1.0, 1).proc().is_some() && biased(vec![], 1.0, 1).proc().is_none());
        let mut s = biased(vec![(250, 100.0)], 1.0, 1);
        let w = s.proc().unwrap().resolve(row.len()).apply(&row);
        assert_eq!(s.sample_view(&mut emu::Row { row: &w, asks: 0 }), Some(250));
        assert!(!Params { logit_bias: vec![(1, 1.0)], ..Params::default() }.greedy());
        assert!(Params::default().greedy());
    }

    /// The log-probabilities of a step as vLLM's default (`raw_logprobs`) gives them: the log-softmax of the row's raw logits (before the bias, the penalties, the temperature, top-k and top-p),
    /// for the token chosen and for the `k` likeliest, against a plain softmax; the GPU's candidates give the same list as the row.
    #[test]
    fn logprobs_are_the_log_softmax_of_the_raw_row() {
        let mut next = xorshift(0x9E37_79B9_7F4A_7C15);
        // a row of bf16 values with many equal ones (as the model's are), 5,000 tokens
        let row: Vec<f32> = (0..5000).map(|_| f32::from_bits((((next() % 6000) as f32 / 300.0 - 8.0).to_bits()) & 0xFFFF_0000)).collect();
        // the reference: the plain softmax in f64, tokens by probability (equal ones by the smaller token)
        let m = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
        let z: f64 = row.iter().map(|&v| (v as f64 - m).exp()).sum();
        let want = |t: u32| row[t as usize] as f64 - m - z.ln();
        let mut by: Vec<u32> = (0..row.len() as u32).collect();
        by.sort_by(|&a, &b| row[b as usize].partial_cmp(&row[a as usize]).unwrap().then(a.cmp(&b)));
        let cands: Vec<(u32, f32)> = by[..64].iter().map(|&i| (i, row[i as usize])).collect();
        for (token, k) in [(by[0], 0usize), (by[3], 5), (4999, 20), (17, 1), (by[0], 20)] {
            let lp = logprobs_of(&row, token, k, None);
            assert_eq!(lp.token, token);
            assert!((lp.logprob - want(token)).abs() < 1e-9, "token {token}: {} against {}", lp.logprob, want(token));
            assert_eq!(lp.top.iter().map(|t| t.0).collect::<Vec<_>>(), by[..k].to_vec(), "the {k} likeliest");
            for &(t, l) in &lp.top {
                assert!((l - want(t)).abs() < 1e-9);
            }
            assert!(lp.top.windows(2).all(|w| w[0].1 >= w[1].1));
            // the candidates of the GPU: the same list and the same numbers, for every k they cover
            assert_eq!(logprobs_of(&row, token, k, Some(&cands)), lp);
        }
        // more than the candidates cover: read from the row
        assert_eq!(logprobs_of(&row, by[1], 70, Some(&cands)).top.iter().map(|t| t.0).collect::<Vec<_>>(), by[..70].to_vec());
        // the probabilities of all tokens add to one
        assert!((by.iter().map(|&t| want(t).exp()).sum::<f64>() - 1.0).abs() < 1e-9);
        // a one-hot row: the chosen token is certain, the others are far below (and a token the row has no place for has no log-probability)
        let mut hot = vec![-30.0f32; 8];
        hot[2] = 30.0;
        let lp = logprobs_of(&hot, 2, 2, None);
        assert!(lp.logprob.abs() < 1e-12 && lp.top[1].1 < -59.0);
        assert_eq!(logprobs_of(&hot, 8, 0, None).logprob, f64::NEG_INFINITY);
    }

    /// vLLM's allowed_token_ids and min_tokens: the row is cut to the allowed tokens (greedy and drawn, a bias cannot bring one back), and the end tokens are out until the tokens asked for
    /// have been chosen; both are put on the row a GPU's candidates are made of (`Proc`), until the least length is reached.
    #[test]
    fn allowed_tokens_and_a_least_length() {
        let mut row = logits();
        row.extend(std::iter::repeat_n(-5.0f32, 20));
        // allowed: only those; the largest of them, whatever the row says; drawn, nothing else
        let mut s = Sampler::new(Params { temperature: 0.0, allowed: vec![7, 1], ..Params::default() }, &[]);
        assert_eq!(s.sample(&row), 1);
        let mut s = Sampler::new(Params { temperature: 2.0, allowed: vec![7, 12], seed: 3, ..Params::default() }, &[]);
        assert!((0..200).all(|_| matches!(s.sample(&row), 7 | 12)));
        let mut s = Sampler::new(Params { temperature: 0.0, allowed: vec![7], logit_bias: vec![(3, 100.0)], ..Params::default() }, &[]);
        assert_eq!(s.sample(&row), 7, "a bias does not bring back a token that is not allowed");
        assert!(!Params { allowed: vec![1], ..Params::default() }.greedy() && !Params { min_tokens: 1, ..Params::default() }.greedy());
        assert!(Sampler::new(Params { temperature: 1.0, top_k: 3, allowed: vec![1], ..Params::default() }, &[]).proc().is_some());
        // min_tokens: the end token (3, the largest) is out for the first two choices and back after
        let mut s = Sampler::new(Params { temperature: 0.0, min_tokens: 2, ..Params::default() }, &[]);
        s.set_suppress(vec![3]);
        assert_eq!((s.sample(&row), s.sample(&row), s.sample(&row)), (1, 1, 3));
        let mut s = Sampler::new(Params { temperature: 1.0, top_k: 3, min_tokens: 1, seed: 2, ..Params::default() }, &[]);
        s.set_suppress(vec![3]);
        assert!(s.proc().is_some(), "a token taken out: the candidates of the row with it out");
        assert_ne!(s.sample(&row), 3);
        assert!(s.proc().is_none(), "and after the least length, the model's own");
    }

    /// #571: the chain of samplers in the default order with today's samplers alone makes `fixed`'s list: drawn from, it gives the same tokens, seed for seed, on
    /// every kind of row and sampling. A request that names none of the new fields is not drawn by the chain at all, and its draw is a GPU's view's as before.
    #[test]
    fn the_chain_in_the_default_order_draws_as_before() {
        let v = 3000;
        for (name, row) in kinds_of_rows(v, 0x2545_F491_4F6C_DD1D) {
            for (i, base) in emu::samplings().into_iter().enumerate() {
                let p = Params { seed: i as u64 * 13 + 1, ..base };
                let (mut fixed, mut chain) = (Sampler::new(p.clone(), &[]), Sampler::new(p.clone(), &[]));
                assert!(!fixed.chain && !fixed.host_only() && p.host_reason().is_none(), "{p:?}");
                chain.chain = true;
                for step in 0..6 {
                    assert_eq!(chain.sample(&row), fixed.sample(&row), "{name}, {p:?}, step {step}");
                }
            }
        }
    }

    /// A fixed row of logits, the likeliest first in no order of their tokens.
    fn eight() -> Vec<f32> {
        vec![1.5, 4.6, -3.0, 5.0, 2.0, 0.5, 4.1, -1.0]
    }

    /// The probabilities of `row` at temperature `t`, in f64 (libm's exp: the same on every computer).
    fn softmax(row: &[f32], t: f64) -> Vec<f64> {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let e: Vec<f64> = row.iter().map(|&x| libm::exp((x as f64 - m) / t)).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|x| x / s).collect()
    }

    /// The tokens of a list, in token order.
    fn set(idx: &[u32]) -> Vec<u32> {
        let mut s = idx.to_vec();
        s.sort_unstable();
        s
    }

    /// #571: each new sampler keeps the tokens its published definition keeps, on a fixed row, against a computation of the definition from the logits (not the draw's
    /// weights): top-n-sigma (the same set at any temperature), locally typical, XTC, Mirostat 2's cut at its first surprise (2 tau) and Mirostat 1's top-k from the
    /// Zipf estimate.
    #[test]
    fn each_sampler_keeps_what_its_definition_keeps() {
        let row = eight();
        let kept = |p: Params| {
            let mut s = Sampler::new(Params { seed: 3, ..p }, &[]);
            assert!(s.chain && s.host_only(), "{:?}", s.p);
            set(&s.dist(&mut row.clone()).0)
        };
        let by_p = |t: f64| -> Vec<(u32, f64)> {
            let p = softmax(&row, t);
            let mut v: Vec<(u32, f64)> = p.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
            v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            v
        };
        // top-n-sigma: logit >= max - n sd
        let mean = row.iter().map(|&x| x as f64).sum::<f64>() / 8.0;
        let sd = (row.iter().map(|&x| (x as f64 - mean) * (x as f64 - mean)).sum::<f64>() / 8.0).sqrt();
        for n in [0.5f32, 1.0, 1.5] {
            let want = set(&(0..8).filter(|&i| row[i as usize] as f64 >= 5.0 - n as f64 * sd).collect::<Vec<u32>>());
            for t in [0.5, 1.0, 2.0] {
                assert_eq!(kept(Params { temperature: t, top_n_sigma: n, ..Params::default() }), want, "top_n_sigma {n} at {t}");
            }
        }
        // locally typical: nearest the entropy first, until the probabilities add to typical_p
        for (t, tp) in [(1.0, 0.5f32), (1.0, 0.9), (0.7, 0.3), (1.5, 0.95)] {
            let p = softmax(&row, t);
            let h = -p.iter().map(|&x| x * libm::log(x)).sum::<f64>();
            let mut by: Vec<usize> = (0..8).collect();
            by.sort_by(|&a, &b| (-libm::log(p[a]) - h).abs().partial_cmp(&(-libm::log(p[b]) - h).abs()).unwrap());
            let (mut acc, mut want) = (0.0, Vec::new());
            for i in by {
                want.push(i as u32);
                acc += p[i];
                if acc >= tp as f64 {
                    break;
                }
            }
            assert_eq!(kept(Params { temperature: t as f32, typical_p: tp, ..Params::default() }), set(&want), "typical_p {tp} at {t}");
        }
        // XTC, at a chance of 1: all of those at the threshold or above but the least likely of them go (none where only one is)
        for (t, th) in [(1.0, 0.1f32), (1.0, 0.3), (2.0, 0.1), (1.0, 0.5)] {
            let s = by_p(t);
            let above = s.iter().take_while(|x| x.1 >= th as f64).count();
            let want: Vec<u32> = s.iter().skip(if above >= 2 { above - 1 } else { 0 }).map(|x| x.0).collect();
            assert_eq!(kept(Params { temperature: t as f32, xtc_probability: 1.0, xtc_threshold: th, ..Params::default() }), set(&want), "xtc {th} at {t}");
        }
        // Mirostat 2's first step: the tokens of surprise -log2 p at most 2 tau
        for tau in [0.5f32, 1.0, 2.0] {
            let want: Vec<u32> = by_p(1.0).iter().take_while(|x| -libm::log2(x.1) <= 2.0 * tau as f64).map(|x| x.0).collect();
            let want = if want.is_empty() { vec![3] } else { want };
            assert_eq!(kept(Params { temperature: 1.0, mirostat: 2, mirostat_tau: tau, ..Params::default() }), set(&want), "mirostat 2, tau {tau}");
        }
        // Mirostat 1's first step: s from the ratios of the likeliest, then k = (e 2^mu / (1 - N^-e))^(1/s)
        let s = by_p(1.0);
        let (mut tb, mut tt) = (0.0, 0.0);
        for i in 0..7 {
            let ti = libm::log((i + 2) as f64 / (i + 1) as f64);
            tb += ti * libm::log(s[i].1 / s[i + 1].1);
            tt += ti * ti;
        }
        let sh = tb / tt;
        for tau in [1.0f32, 2.0, 3.0] {
            let e = sh - 1.0;
            let k = libm::pow(e * libm::exp2(2.0 * tau as f64) / (1.0 - libm::pow(8.0, -e)), 1.0 / sh);
            let want: Vec<u32> = s.iter().take((k as usize).clamp(1, 8)).map(|x| x.0).collect();
            assert_eq!(kept(Params { temperature: 1.0, mirostat: 1, mirostat_tau: tau, ..Params::default() }), set(&want), "mirostat 1, tau {tau}, k {k}");
        }
        // off at their neutral values: no chain, the draw a GPU's view's
        let off = Params { temperature: 1.0, typical_p: 1.0, top_n_sigma: -1.0, xtc_probability: 0.0, mirostat: 0, ..Params::default() };
        assert!(off.host_reason().is_none() && !Sampler::new(off, &[]).chain);
        assert!(
            Params { temperature: 1.0, xtc_probability: 1.0, xtc_threshold: 0.6, ..Params::default() }.host_reason().is_none(),
            "a threshold above 0.5 is off"
        );
    }

    /// #571: DRY holds back the token that would go on a run the text already has (the penalty multiplier * base^(run - allowed_length)), not across a breaker; and
    /// `repeat_last_n` bounds what the penalties look back over.
    #[test]
    fn dry_and_a_bound_on_the_penalties_look_back() {
        let dry =
            |breakers: Vec<u32>, last_n: Option<usize>| Dry { multiplier: 0.8, base: 1.75, allowed_length: 2, last_n, breakers: std::sync::Arc::new(breakers) };
        // 1 2 3 4 9 1 2 3: a run of three (1 2 3) that went on with 4; 3 went on with nothing else
        let h = [1, 2, 3, 4, 9, 1, 2, 3];
        assert_eq!(dry(vec![], None).penalties(&h), vec![(4, 0.8 * 1.75)]);
        assert_eq!(dry(vec![], None).penalties(&h[..7]), vec![(3, 0.8)], "1 2 then 3: a run of two, allowed_length's");
        assert_eq!(dry(vec![2], None).penalties(&h), vec![], "the run stops at the breaker 2: one token, under allowed_length");
        assert_eq!(dry(vec![4], None).penalties(&h), vec![], "a breaker is never held back");
        assert_eq!(dry(vec![], Some(4)).penalties(&h), vec![], "the last four tokens hold no run");
        // through the sampler, greedy: 4 is the largest by less than the penalty, and DRY reads the prompt too
        let mut row = vec![0.0f32; 12];
        row[4] = 1.0;
        row[5] = 0.5;
        let p = Params { dry: Some(dry(vec![], None)), ..Params::default() };
        assert!(!p.greedy() && p.host_reason() == Some("dry reads the tokens so far"));
        assert_eq!(Sampler::new(p.clone(), &h).sample(&row), 5);
        assert_eq!(Sampler::new(p, &[7, 8, 3]).sample(&row), 4);
        // repeat_last_n: the repetition penalty on the prompt's last two tokens alone, and on the answer's as they come and go
        let p = Params { repetition_penalty: 2.0, repeat_last_n: Some(2), ..Params::default() };
        let mut s = Sampler::new(p, &[4, 6, 7]);
        let row = vec![1.0f32; 12];
        let halved = |s: &mut Sampler| -> Vec<u32> { (0..12).filter(|&t| s.processed(&row)[t as usize] < 1.0).collect() };
        assert_eq!(halved(&mut s), [6, 7]);
        s.forced(9);
        assert_eq!(halved(&mut s), [7, 9]);
        s.forced(9);
        assert_eq!(halved(&mut s), [9]);
        let r = s.proc().unwrap().resolve(12);
        assert_eq!(r.entries.iter().filter(|e| e.seen).map(|e| e.token).collect::<Vec<_>>(), [9], "the GPU's changes are the window's too");

        // (bounds as wide as a number holds: all of the tokens, in both)
        let dry = Dry { multiplier: 0.8, base: 1.75, allowed_length: usize::MAX, last_n: Some(usize::MAX), breakers: Default::default() };
        let mut s = Sampler::new(Params { repetition_penalty: 2.0, repeat_last_n: Some(usize::MAX), dry: Some(dry), ..Params::default() }, &[4, 6, 7]);
        s.forced(9);
        assert_eq!(halved(&mut s), [4, 6, 7, 9]);
    }

    /// #571: a request's order runs the samplers in that order: min-p before the temperature cuts on the probabilities at 1, after it at the temperature; top-p before
    /// min-p and after it differ; a sampler the order leaves out does not run; and the order is read from names or llama.cpp's letters. Greedy is the largest logit
    /// whatever the order and the samplers.
    #[test]
    fn an_order_changes_what_runs_and_when() {
        let row = eight();
        let kept = |p: Params| set(&Sampler::new(Params { seed: 9, ..p }, &[]).dist(&mut row.clone()).0);
        let base = Params { temperature: 3.0, min_p: 0.3, ..Params::default() };
        let after = kept(base.clone());
        let before = kept(Params { order: order_of("min_p,temperature").unwrap(), ..base.clone() });
        assert_eq!((after, before), (vec![0, 1, 3, 4, 6], vec![1, 3, 6]), "min-p at 3.0, and at 1");
        let tp = Params { temperature: 1.0, top_p: 0.8, min_p: 0.2, ..Params::default() };
        assert_ne!(kept(tp.clone()), kept(Params { order: order_of("temperature;min_p;top_p").unwrap(), ..tp.clone() }));
        assert_eq!(
            kept(Params { order: order_of("temperature min_p").unwrap(), ..tp.clone() }),
            kept(Params { top_p: 1.0, ..tp.clone() }),
            "top_p not named: not run"
        );
        assert_eq!(order_of("kypmxt").unwrap(), [Stage::TopK, Stage::Typical, Stage::TopP, Stage::MinP, Stage::Xtc, Stage::Temperature]);
        assert_eq!(order_of("penalties;dry;top_k;temp").unwrap(), [Stage::TopK, Stage::Temperature]);
        assert!(order_of("top_k,infill").unwrap_err().contains("\"infill\" is not a sampler"));
        assert_eq!(Stage::names(&DEFAULT_ORDER), ["top_n_sigma", "top_k", "temperature", "typical_p", "top_p", "min_p", "xtc"]);
        // another order is drawn on the host from the row read
        let p = Params { order: order_of("min_p,temperature").unwrap(), ..base };
        assert!(p.host_reason().is_some());
        let mut s = Sampler::new(p, &[]);
        assert_eq!((s.sample_view(&mut emu::Row { row: &row, asks: 0 }), s.gpu_ask().0.is_none()), (None, true));
        // greedy: the largest logit, whatever the order and the samplers
        let all = Params { typical_p: 0.2, top_n_sigma: 0.1, xtc_probability: 1.0, mirostat: 2, order: order_of("xtc,min_p").unwrap(), ..Params::default() };
        assert!(all.greedy() && all.host_reason().is_none());
        assert_eq!(Sampler::new(all, &[]).sample(&row), 3);
    }

    /// llama.cpp's default order by its preset's name and by its letters (`edskypmxt`: the penalties and DRY on the row first, the temperature last; `a` adaptive-p),
    /// from a string or a list of one name; Glyd's own default by the name `glyd`. The preset draws as that order does, and the default is unchanged.
    #[test]
    fn llama_cpps_order_is_a_preset_and_its_letters() {
        assert_eq!(order_of("llama.cpp").unwrap(), LLAMA_CPP_ORDER);
        assert_eq!(order_of("edskypmxt").unwrap(), LLAMA_CPP_ORDER);
        assert_eq!(order_of("penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature").unwrap(), LLAMA_CPP_ORDER);
        assert_eq!(
            (order_of_names(&["llama.cpp"]).unwrap(), order_of("LlamaCpp").unwrap(), order_of("glyd").unwrap()),
            (LLAMA_CPP_ORDER.to_vec(), LLAMA_CPP_ORDER.to_vec(), DEFAULT_ORDER.to_vec())
        );
        assert_eq!(order_of("kta").unwrap(), [Stage::TopK, Stage::Temperature, Stage::AdaptiveP]);
        assert_eq!(Stage::names(&LLAMA_CPP_ORDER), ["top_n_sigma", "top_k", "typical_p", "top_p", "min_p", "xtc", "temperature"]);
        // (a cut before the temperature: min-p on the probabilities at 1 under llama.cpp's order, at the temperature under Glyd's)
        let row = eight();
        let kept = |order: &[Stage]| {
            set(&Sampler::new(Params { temperature: 3.0, min_p: 0.3, seed: 9, order: order.to_vec(), ..Params::default() }, &[]).dist(&mut row.clone()).0)
        };
        assert_eq!((kept(&DEFAULT_ORDER), kept(&LLAMA_CPP_ORDER)), (vec![0, 1, 3, 4, 6], vec![1, 3, 6]));
        assert!(Params { temperature: 1.0, ..Params::default() }.host_reason().is_none(), "the default order draws as before");
    }

    /// Dynamic temperature (llama.cpp's `dynatemp_range`, `dynatemp_exponent`): the list is drawn at a temperature in [t - range, t + range] by its entropy at 1 over
    /// ln N, to the power of the exponent, computed here from the definition in f64; a list the model is sure of is drawn at the low end, an even one at the high end;
    /// a low end of 0 keeps the likeliest token alone. Off at a range of 0, and at temperature 0 the reply is the largest logit.
    #[test]
    fn a_dynamic_temperature_follows_the_lists_entropy() {
        let at = |row: &[f32], t: f32, r: f32, e: f32| -> (f32, usize) {
            let s = Sampler::new(Params { temperature: t, dynatemp_range: r, dynatemp_exponent: e, seed: 1, ..Params::default() }, &[]);
            assert!(s.chain && s.host_only(), "a dynamic temperature reads the list's entropy");
            let mut c: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
            c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            let t = s.temperature_of(&mut c);
            (t, c.len())
        };
        let row = eight();
        for (t, r, e) in [(1.0f32, 0.5f32, 1.0f32), (0.8, 0.3, 2.0), (1.2, 1.0, 0.5)] {
            let p = softmax(&row, 1.0);
            let h = -p.iter().map(|&x| x * libm::log(x)).sum::<f64>() / libm::log(8.0);
            let want = ((t - r).max(0.0) as f64 + 2.0 * r as f64 * libm::pow(h, e as f64)) as f32;
            let (got, n) = at(&row, t, r, e);
            assert!((got - want).abs() < 1e-5 && n == 8, "t {t} range {r} exponent {e}: {got} for {want}");
        }
        assert_eq!(at(&[2.0; 6], 1.0, 0.5, 1.0).0, 1.5, "an even list: the high end");
        assert_eq!(at(&[50.0, 0.0, 0.0, 0.0], 0.4, 0.5, 1.0), (1.0, 1), "a sure list at a low end of 0: the likeliest alone");
        // (the draw: seed for seed the same, and the default untouched)
        let draws = |p: &Params| (0..20).map(|i| Sampler::new(Params { seed: i, ..p.clone() }, &[]).sample(&row)).collect::<Vec<u32>>();
        let p = Params { temperature: 1.0, dynatemp_range: 0.9, ..Params::default() };
        assert_eq!(draws(&p), draws(&p));
        assert_eq!(p.host_reason(), Some("dynatemp_range reads the list's entropy"));
        assert!(Params { temperature: 1.0, dynatemp_range: 0.0, ..Params::default() }.host_reason().is_none());
        assert_eq!(Sampler::new(Params { temperature: 0.0, dynatemp_range: 1.0, ..Params::default() }, &[]).sample(&row), 3);
    }

    /// Adaptive-p (llama.cpp's PR 17927) where the order names it: the first draw's list is weighed by how near each probability is to the target (the nearest the
    /// heaviest, 5 - 10 d^2 / (1 + d) with d its distance in units of 0.3), and over many draws the probabilities drawn average near the target, where a plain draw's
    /// do not. Seed for seed the same tokens; off at a target below 0, or where the order does not name it.
    #[test]
    fn adaptive_p_draws_near_its_target() {
        let row = eight();
        let p = |target: f32| Params {
            temperature: 1.0,
            adaptive_target: target,
            order: order_of("temperature,adaptive_p").unwrap(),
            seed: 7,
            ..Params::default()
        };
        let s0 = Sampler::new(p(0.2), &[]);
        assert!(s0.chain && s0.host_only());
        let mut s = Sampler::new(p(0.2), &[]);
        let (idx, w) = s.dist(&mut row.clone());
        let probs = softmax(&row, 1.0);
        let nearest = (0..8).min_by(|&a, &b| (probs[a] - 0.2).abs().partial_cmp(&(probs[b] - 0.2).abs()).unwrap()).unwrap() as u32;
        let heaviest = idx[w.iter().enumerate().max_by_key(|x| x.1).unwrap().0];
        assert_eq!(heaviest, nearest, "{idx:?} {w:?}");
        // (the average of what is drawn: near the target, a plain draw's far from it)
        let mean = |q: Params| {
            let mut s = Sampler::new(q, &[]);
            (0..2000).map(|_| probs[s.sample(&row) as usize]).sum::<f64>() / 2000.0
        };
        for target in [0.1f32, 0.3] {
            let m = mean(p(target));
            assert!((m - target as f64).abs() < 0.05, "target {target}: drawn {m}");
        }
        assert!((mean(Params { temperature: 1.0, seed: 7, ..Params::default() }) - 0.1).abs() > 0.15);
        let draws = |q: &Params| (0..30).map(|i| Sampler::new(Params { seed: i, ..q.clone() }, &[]).sample(&row)).collect::<Vec<u32>>();
        assert_eq!(draws(&p(0.25)), draws(&p(0.25)));
        // (off: a target below 0 draws as the order without it; the default order with a target set does not run it)
        assert_eq!(draws(&p(-1.0)), draws(&Params { temperature: 1.0, ..Params::default() }));
        assert!(Params { temperature: 1.0, adaptive_target: 0.3, ..Params::default() }.host_reason().is_none());
    }
}
