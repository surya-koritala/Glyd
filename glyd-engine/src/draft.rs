//! Speculative decoding's drafters (#145): what proposes the tokens a drafting round checks. A round takes the sequence's last token and up to `k` drafted
//! tokens through the model in one verify pass, keeps the drafts up to the first that is not the token the model chooses there (its likeliest, or the
//! request's own draw from that row, by its seed: the tokens are those of a reply with no drafts), adds the model's own token after the last one kept, and
//! goes back in the cache to the kept tokens (`dynamic::Dyn::rewind`: the
//! attention's rows past them are written over, the recurrent states made again over the kept rows). A round of a sequence that decodes alone is checked by
//! `dynamic::accept`. Where every cache is an attention's, several sequences are drafted in one pass: each one's drafts ride in the scheduler's step as rows of
//! their own (`sched::Row::drafts`), and each row's token is chosen as a plain step's is, for as long as the row before it chose the token it was run with. What
//! differs is where the drafts come from:
//!
//! - `PromptLookup` (here): the tokens that followed the longest earlier occurrence of the context's last tokens. No weights, no GPU work: a model that
//!   repeats what it was given (code edited, a document quoted, a list continued) has its repeats drafted. The places are kept in an index as the tokens arrive
//!   (`Index`), so a long context is looked up in the time of a short one.
//! - `dynamic::DraftModel`: a smaller model of any family the executor loads, with the served model's tokenizer (`same_vocabulary`), drafting greedily on
//!   the GPU from its own cache of the sequence (`--draft DIR`).
//! - Gemma 4's "-assistant" draft model and the model's own multi-token-prediction head where its description has one (src/dynamic/mod.rs `spec_round`):
//!   drafted on the GPU, reading the big model's hidden state.
//!
//! Drafts are not free: each is a row of the pass. So the scheduler runs those that are likely to be kept (`Trust`, what the sequence's own guesses were worth so
//! far, by the length of the match each came from and by what the match's other places say) for as long as the step makes more tokens in its time with them than
//! without (`Pace`, the steps' times by their rows; `spread`). A sequence whose guesses miss is looked up still, and its guesses held against the tokens the model
//! chose, at no row's cost.
//!
//! A model whose state a verify pass cannot go back in (`dynamic::unverifiable_op`) is not drafted, and the start says so.

/// Tokens proposed to follow a sequence.
pub trait Drafter {
    /// Up to `k` tokens proposed to follow `ctx` (the sequence's tokens: its prompt and its reply so far, the last the one the round starts from). Empty:
    /// nothing to propose this round (the round is then a plain step). An error is the GPU's (a draft model's pass).
    fn propose(&mut self, ctx: &[u32], k: usize) -> crate::ffi::Result<Vec<u32>>;
    /// The drafter's name, as the start's line says it.
    fn name(&self) -> &'static str;
    /// How it looks its drafts up, where they are the sequence's own tokens: the scheduler then looks them up itself for every sequence of a step and has them ride in
    /// its rows (`sched::Row::drafts`). None: the drafts are made on the GPU, a sequence at a time.
    fn looks_up(&self) -> Option<PromptLookup> {
        None
    }
}

/// Which of an engine's replies are guessed ahead (`Dyn::drafted`), for the line a start says it in.
#[derive(Clone, Debug, PartialEq)]
pub enum Drafted {
    Every,
    /// Those that run at once with others: one alone is not.
    Several,
    /// One while it runs alone.
    Alone,
    /// None, and why in words.
    Never(String),
}

impl Drafted {
    /// Of an engine that runs `most` replies at once: `alone`, whether it guesses for one that runs alone; `several`, for those that run at once. `why`: what keeps it from guessing at all.
    pub fn of(most: usize, alone: bool, several: bool, why: impl FnOnce() -> String) -> Drafted {
        match (alone, several && most > 1) {
            (true, true) => Drafted::Every,
            (true, false) if most <= 1 => Drafted::Every,
            (true, false) => Drafted::Alone,
            (false, true) => Drafted::Several,
            (false, false) => Drafted::Never(why()),
        }
    }

    /// The start's line: `by`, the drafter in words; `k`, the most tokens it guesses a round.
    pub fn line(&self, by: &str, k: usize) -> String {
        let when = match self {
            Drafted::Every => "for every reply",
            Drafted::Several => "while several replies run at once, not for one alone",
            Drafted::Alone => "while one reply runs alone",
            Drafted::Never(why) => return format!("Not drafted: {why}."),
        };
        format!("Drafting {by} {when} (up to {k} tokens a round, each checked by the model; --no-draft runs without it).")
    }
}

/// How prompt lookup (n-gram drafting) looks: the context's last tokens are found earlier in it, the longest match of `min` to `max` tokens (the latest of equal
/// ones), and the draft is the tokens that followed it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptLookup {
    pub min: usize,
    pub max: usize,
}

impl Default for PromptLookup {
    /// Matches of 2 tokens and more: one token alone matches too often to be worth a pass's rows. Past 32 a longer match says nothing more. Counted on 56 replies
    /// each of Gemma 4 12B and Granite 4.2 3B: a copy of a file kept 5.3 of 7 drafts a round with matches cut at 4 tokens, 6.7 with 32, since a short match's
    /// latest place is often not the one being copied.
    fn default() -> PromptLookup {
        PromptLookup { min: 2, max: 32 }
    }
}

/// Prompt lookup for the one sequence that decodes alone: its tokens and their index, kept from round to round, begun again where the sequence is another.
#[derive(Default)]
pub struct Lookup {
    how: PromptLookup,
    toks: Vec<u32>,
    index: Index,
}

impl Lookup {
    pub fn new(how: PromptLookup) -> Lookup {
        Lookup { how, ..Default::default() }
    }
}

impl Drafter for Lookup {
    fn propose(&mut self, ctx: &[u32], k: usize) -> crate::ffi::Result<Vec<u32>> {
        if !ctx.starts_with(&self.toks) {
            (self.toks, self.index) = Default::default();
        }
        self.toks.extend_from_slice(&ctx[self.toks.len()..]);
        Ok(self.index.guess(ctx, self.how, k).toks)
    }
    fn name(&self) -> &'static str {
        "prompt lookup"
    }
    fn looks_up(&self) -> Option<PromptLookup> {
        Some(self.how)
    }
}

/// What the other places a match as long was found at say of its next token: there is no other, all say the same one, or some say another.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Others {
    #[default]
    None,
    Same,
    Another,
}

/// A guess at the tokens that follow a sequence: the tokens, how many of the sequence's last tokens matched where they were found, and what the other such places say.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Guess {
    pub toks: Vec<u32>,
    pub len: usize,
    pub others: Others,
}

/// A check's guess at what follows `ctx`: the next `k` tokens of the text of `texts` that begins with it (a prompt and the reply known to follow), every fifth of them another
/// token, so that rounds keep all of their drafts, some and none, whatever the model writes. None where no text goes on from it.
pub fn known(texts: &[Vec<u32>], ctx: &[u32], k: usize) -> Option<Guess> {
    let text = texts.iter().find(|t| t.len() > ctx.len() && t.starts_with(ctx))?;
    let toks = text.iter().enumerate().skip(ctx.len()).take(k).map(|(at, &t)| if at % 5 == 4 { t ^ 1 } else { t }).collect();
    Some(Guess { toks, len: 32, others: Others::Same })
}

/// Where the runs of `PromptLookup::min` tokens of one sequence are, by their hash, kept as its tokens arrive (`guess` takes in those it has not seen): a lookup
/// reads the latest few places of the run its context ends in, not the context.
#[derive(Clone, Debug, Default)]
pub struct Index {
    /// By a run's hash: the latest place a run of that hash ends at, as the count of the tokens up to its last (0: none).
    heads: Vec<u32>,
    /// By the place: the one before it of the same hash. Its length is the places taken in so far.
    before: Vec<u32>,
    /// The last guess's place, and the context's length then: a copy is most likely going on there.
    last: (usize, usize),
}

/// The places of a run that a lookup reads, the latest first, beside the one the last guess came from: a run as common as a line's indentation has a place a line.
/// With 64, or all of them, the 112 replies `PromptLookup::default` was counted on kept no more.
const PLACES: usize = 16;

impl Index {
    fn hash(&self, run: &[u32]) -> usize {
        let h = run.iter().fold(0u64, |h, &t| (h.rotate_left(5) ^ t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        (h >> (64 - self.heads.len().ilog2())) as usize
    }

    /// The runs of `min` tokens of `ctx` that some token follows, those not taken in yet.
    fn take_in(&mut self, ctx: &[u32], min: usize) {
        if self.heads.len() < ctx.len() || self.before.len() > ctx.len() {
            // (made again at twice the size, so that a hash has few runs however long the sequence grows; or for a sequence cut back)
            self.heads = vec![0; ctx.len().next_power_of_two().max(1024) * 2];
            self.before.clear();
        }
        for p in self.before.len()..ctx.len() {
            let mut earlier = 0;
            if p >= min {
                let h = self.hash(&ctx[p - min..p]);
                earlier = std::mem::replace(&mut self.heads[h], p as u32);
            }
            self.before.push(earlier);
        }
    }

    /// `k` tokens guessed to follow `ctx`, the tokens this index took in so far and those after them: what followed the longest match of its last tokens, or
    /// nothing where its last `how.min` stand nowhere before. A copy that reaches the context's end goes on with what it copied: a text that repeats itself is
    /// guessed to repeat with the same period.
    pub fn guess(&mut self, ctx: &[u32], how: PromptLookup, k: usize) -> Guess {
        let len = ctx.len();
        if k == 0 || how.min == 0 || len <= how.min {
            return Guess::default();
        }
        self.take_in(ctx, how.min);
        let matched = |p: usize| ctx[..p].iter().rev().zip(ctx.iter().rev()).take(how.max).take_while(|(a, b)| a == b).count();
        let (mut from, mut best, mut others) = (0, 0, Others::None);
        // (whether the place is one of the run's: fewer than `min` tokens match at another run's of the same hash)
        let mut look = |p: usize| {
            if p == from {
                return true;
            }
            let n = matched(p);
            if n >= how.min && n > best {
                (from, best, others) = (p, n, Others::None);
            } else if n >= how.min && n == best && others != Others::Another {
                others = if ctx[p] == ctx[from] { Others::Same } else { Others::Another };
            }
            n >= how.min
        };
        let on = self.last.0 + len.saturating_sub(self.last.1);
        if self.last.0 > 0 && on < len {
            look(on);
        }
        let mut p = self.heads[self.hash(&ctx[len - how.min..])] as usize;
        let mut read = 0;
        for _ in 0..4 * PLACES {
            if p == 0 || read == PLACES {
                break;
            }
            read += look(p) as usize;
            p = self.before[p] as usize;
        }
        if best == 0 {
            return Guess::default();
        }
        self.last = (from, len);
        let mut toks = Vec::with_capacity(k);
        for at in from..from + k {
            toks.push(if at < len { ctx[at] } else { toks[at - len] });
        }
        Guess { toks, len: best, others }
    }
}

/// The kinds of match a guess's worth is counted by, by the tokens that matched: fewer than 4, than 8, than 16, than 32, and more.
const KINDS: usize = 5;

fn kind(len: usize) -> usize {
    (len.max(2).ilog2() as usize - 1).min(KINDS - 1)
}

/// How often the token a sequence's lookup found was the model's own, by what the match's other places say and the kind of the match: each token the model chose
/// where the lookup had a guess at it is counted, run as a draft or not, the older ones for less.
#[derive(Clone, Debug, Default)]
pub struct Trust([[(f32, f32); KINDS]; 3]);

impl Trust {
    /// What a guess is worth before the sequence has shown it. Counted on 32 answers to questions and 24 files written out again with one change, by Gemma 4 12B and
    /// Granite 4.2 3B each: of the tokens found after 2 or 3, 0.30 were the model's where no other place matched, 0.80 where all others agreed, 0.16 where one did not.
    const FIRST: [[f32; KINDS]; 3] = [[0.3, 0.5, 0.65, 0.85, 0.95], [0.8, 0.9, 0.95, 0.97, 0.98], [0.15, 0.15, 0.3, 0.5, 0.8]];
    /// The guesses `FIRST` stands for against those counted.
    const WEIGHT: f32 = 8.0;
    /// What a count keeps at each later one of its kind: some 16 guesses are remembered, so a sequence that turns from its own words to a copy is drafted within a line.
    const KEEP: f32 = 1.0 - 1.0 / 16.0;

    /// The chance that the token found after a match of `len` tokens is the model's.
    pub fn chance(&self, len: usize, others: Others) -> f32 {
        let (kept, seen) = self.0[others as usize][kind(len)];
        (kept + Self::FIRST[others as usize][kind(len)] * Self::WEIGHT) / (seen + Self::WEIGHT)
    }

    /// The model chose a token where a match of `len` tokens guessed one: the same (`kept`) or another.
    pub fn saw(&mut self, len: usize, others: Others, kept: bool) {
        let (k, n) = &mut self.0[others as usize][kind(len)];
        (*k, *n) = (*k * Self::KEEP + kept as u8 as f32, *n * Self::KEEP + 1.0);
    }

    /// What each of a guess's first `k` tokens is expected to add to the reply: the chance that it and every one before it are kept, each kept one making the match
    /// longer by one.
    pub fn gains(&self, g: &Guess, k: usize) -> Vec<f32> {
        let mut all = 1.0;
        (0..k.min(g.toks.len()))
            .map(|j| {
                all *= self.chance(g.len + j, g.others);
                all
            })
            .collect()
    }
}

/// The time of a step by its rows that decode, as the last steps took: by powers of two, as the executor's graphs of such steps are.
#[derive(Clone, Debug, Default)]
pub struct Pace {
    /// By the power of two: the steps it stands for (the older ones for less), and their mean time.
    seen: [(f32, f32); 8],
    /// A test's own times, which no step changes.
    #[cfg(test)]
    still: bool,
}

impl Pace {
    /// What a row adds to a step's time where no step has shown it, as a share of a step of one row's. Low on purpose: a size is tried where it might pay, and its
    /// own time is known from then on. Measured on an RTX 4080 SUPER, Gemma 4 12B at four bits: 0.02 to 0.05.
    const ROW: f32 = 0.03;
    /// What a step's weight keeps at each later step: a size not run for some hundred steps is known no better than by `ROW` from the others.
    const KEEP: f32 = 1.0 - 1.0 / 32.0;
    /// The steps the estimate from the other sizes stands for against a size's own.
    const WEIGHT: f32 = 0.5;

    /// Every step in the same time: each guess that may be kept pays. For a check, whose guesses are to run whatever this machine was doing beside it.
    pub fn even() -> Pace {
        Pace {
            seen: [(1e6, 1.0); 8],
            #[cfg(test)]
            still: false,
        }
    }

    fn size(rows: usize) -> usize {
        (rows.max(1).next_power_of_two().ilog2() as usize).min(7)
    }

    /// The time of a step of `rows` rows, in the unit of those seen (1 a step of one row where none was).
    pub fn of(&self, rows: usize) -> f32 {
        let i = Self::size(rows);
        let near = |s: usize| 1.0 + Self::ROW * (1usize << s) as f32;
        // (from the size seen most lately and most often)
        let (from, &(w, t)) = self.seen.iter().enumerate().max_by(|a, b| a.1 .0.total_cmp(&b.1 .0)).expect("sizes");
        let guess = if w > 0.0 { t * near(i) / near(from) } else { near(i) };
        let (w, t) = self.seen[i];
        (w * t + Self::WEIGHT * guess) / (w + Self::WEIGHT)
    }

    /// A step of `rows` rows and nothing else took `ns`.
    pub fn saw(&mut self, rows: usize, ns: u64) {
        #[cfg(test)]
        if self.still {
            return;
        }
        // (a step that met something else on the machine is not a size's time)
        let known = self.seen[Self::size(rows)].0 > 4.0;
        let ns = if known { (ns as f32).min(2.0 * self.of(rows)) } else { ns as f32 };
        self.seen.iter_mut().for_each(|s| s.0 *= Self::KEEP);
        let (w, t) = &mut self.seen[Self::size(rows)];
        *t += (ns - *t) / (*w + 1.0);
        *w += 1.0;
    }

    /// Times that stay as given, by the power of two.
    #[cfg(test)]
    pub fn still(times: [f32; 8]) -> Pace {
        Pace { seen: times.map(|t| (1e6, t)), still: true }
    }
}

/// How much more a step with drafts must make in its time than the one without: less than this is the noise of the times.
const WORTH: f32 = 1.02;

/// How many of its guess's tokens each row runs as drafts (`gains`: what each token is expected to add, `Trust::gains`), of at most `room` in all: taken by what they
/// add, the largest first, as many as make the most tokens in the step's time (`pace`), or none.
pub fn spread(gains: &[Vec<f32>], room: usize, pace: &Pace) -> Vec<usize> {
    let n = gains.len();
    let mut order: Vec<(usize, usize)> = gains.iter().enumerate().flat_map(|(r, g)| (0..g.len()).map(move |j| (j, r))).collect();
    // (between equal ones the nearer token first, so that one row's long guess does not take the rows of another's first token)
    order.sort_by(|a, b| gains[b.1][b.0].total_cmp(&gains[a.1][a.0]).then(a.cmp(b)));
    order.truncate(room);
    let (mut most, mut take, mut made) = (WORTH * n as f32 / pace.of(n), 0, n as f32);
    for (m, &(j, r)) in order.iter().enumerate() {
        made += gains[r][j];
        let rate = made / pace.of(n + m + 1);
        if rate > most {
            (most, take) = (rate, m + 1);
        }
    }
    let mut out = vec![0; n];
    order[..take].iter().for_each(|&(_, r)| out[r] += 1);
    out
}

/// Whether a draft model's tokenizer is the served model's (`draft`, `served`: their tokenizers' pieces by id): the same number of tokens, each id the same
/// piece. Where it is not, why in words: a draft model's tokens are checked as the served model's ids, so another vocabulary drafts nothing it would keep.
pub fn same_vocabulary(draft: &crate::tok::Tok, served: &crate::tok::Tok) -> std::result::Result<(), String> {
    let (d, s) = (draft.vocab_size(), served.vocab_size());
    if d != s {
        return Err(format!("its tokenizer has {d} tokens, the served model's {s}: a draft model must have the served model's tokenizer"));
    }
    match (0..d as u32).find(|&i| draft.piece(i) != served.piece(i)) {
        Some(i) => Err(format!(
            "its tokenizer's token {i} is {:?}, the served model's {:?}: a draft model must have the served model's tokenizer",
            draft.piece(i).unwrap_or_default(),
            served.piece(i).unwrap_or_default()
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{Params, Sampler};

    /// The start's line says which replies are guessed ahead, by what the engine can do: every one, those that run at once alone, one alone, or none and why.
    #[test]
    fn the_start_says_which_replies_are_guessed_ahead() {
        let line = |most, alone, several| Drafted::of(most, alone, several, || "no room".into()).line("by prompt lookup", 7);
        let said = |when: &str| format!("Drafting by prompt lookup {when} (up to 7 tokens a round, each checked by the model; --no-draft runs without it).");
        assert_eq!(line(4, true, true), said("for every reply"));
        assert_eq!(line(4, false, true), said("while several replies run at once, not for one alone"));
        assert_eq!(line(4, true, false), said("while one reply runs alone"));
        assert_eq!(line(4, false, false), "Not drafted: no room.");
        // (an engine of one reply at a time: that one is every reply, and guesses for several at once are none of its)
        assert_eq!(line(1, true, false), said("for every reply"));
        assert_eq!(line(1, true, true), said("for every reply"));
        assert_eq!(line(1, false, true), "Not drafted: no room.");
    }

    fn guess(ctx: &[u32], min: usize, k: usize) -> Vec<u32> {
        Index::default().guess(ctx, PromptLookup { min, max: 32 }, k).toks
    }

    /// The longest suffix that occurs before wins, at its latest place; the draft is what followed, and past the context's end what it copied, with its period.
    #[test]
    fn a_known_text_is_guessed_with_every_fifth_token_another() {
        let texts = vec![vec![9, 9, 9], (10..22).collect::<Vec<u32>>()];
        let guess = |ctx: &[u32], k| known(&texts, ctx, k).map(|g| g.toks);
        assert_eq!(guess(&[10, 11, 12], 4), Some(vec![13, 14 ^ 1, 15, 16]));
        assert_eq!(guess(&(10..20).collect::<Vec<_>>(), 7), Some(vec![20, 21]), "no more than the text has");
        assert_eq!((guess(&(10..22).collect::<Vec<_>>(), 7), guess(&[10, 12], 7)), (None, None), "past its end, and where the reply is another");
    }

    #[test]
    fn prompt_lookup_drafts_what_followed_the_latest_longest_match() {
        // (the suffix [7 8] occurs at 1 and at 5: the latest, 5, gives [9 4])
        assert_eq!(guess(&[1, 7, 8, 2, 3, 7, 8, 9, 4, 7, 8], 2, 2), [9, 4]);
        assert_eq!(guess(&[1, 7, 8, 9, 4, 7, 8], 2, 1), [9]);
        // (a longer match is taken before a shorter, later one: [3 7 8] at 2 over [7 8] at 6)
        assert_eq!(guess(&[0, 1, 3, 7, 8, 1, 7, 8, 2, 9, 3, 7, 8], 2, 3), [1, 7, 8]);
        // (a text that repeats: on past the end with its period; a repeated token: the same again)
        assert_eq!(guess(&[5, 6, 5, 6], 2, 7), [5, 6, 5, 6, 5, 6, 5]);
        assert_eq!(guess(&[1, 9, 8, 7, 9, 8, 7, 9, 8], 2, 5), [7, 9, 8, 7, 9]);
        assert_eq!(guess(&[4, 4, 4, 4], 2, 3), [4, 4, 4]);
        // (no match of min tokens: nothing; nor with k 0, nor a context of min tokens)
        assert!(guess(&[1, 2, 3, 4, 5], 2, 4).is_empty());
        assert!(guess(&[1, 2, 1, 2], 2, 0).is_empty());
        assert!(guess(&[1], 1, 4).is_empty() && guess(&[1, 1], 2, 4).is_empty());
        // (min 1: a single token matches)
        assert_eq!(guess(&[1, 2, 3, 1], 1, 2), [2, 3]);
    }

    /// What the match's other places say: nothing where there is none as long, the same token, or another; a shorter match's place has no say.
    #[test]
    fn a_guess_says_whether_the_other_places_agree() {
        let others = |ctx: &[u32]| Index::default().guess(ctx, PromptLookup::default(), 1).others;
        assert_eq!(others(&[1, 7, 8, 9, 7, 8]), Others::None);
        assert_eq!(others(&[1, 7, 8, 9, 2, 7, 8, 9, 3, 7, 8]), Others::Same);
        assert_eq!(others(&[1, 7, 8, 5, 2, 7, 8, 9, 3, 7, 8]), Others::Another);
        assert_eq!(others(&[1, 7, 8, 5, 2, 7, 8, 9, 3, 7, 8, 9, 4, 7, 8]), Others::Another);
        assert_eq!(others(&[3, 7, 8, 5, 2, 7, 8, 9, 3, 7, 8]), Others::None);
    }

    /// The index gives what a scan of the whole context gives: a text of few kinds of token (so that every run has many places), its tokens arriving by one and by
    /// more at a time, past the sizes at which the index is made again; the scan takes the latest 16 places of the last two tokens and the place the last guess
    /// came from, as the index does. And a drafter handed another sequence begins again.
    #[test]
    fn the_index_finds_what_a_scan_finds() {
        let how = PromptLookup::default();
        let text: Vec<u32> = (0..5000u32).map(|i| if i % 700 < 500 { (i * i / 7 + i / 3) % 11 } else { 20 + i % 700 }).collect();
        let (mut index, mut last, mut len, mut found) = (Index::default(), None::<(usize, usize)>, 1, [0; 3]);
        while len < text.len() {
            let ctx = &text[..len];
            let matched = |p: usize| (0..how.max.min(p)).take_while(|&i| ctx[p - 1 - i] == ctx[len - 1 - i]).count();
            let mut places: Vec<usize> = (how.min..len).rev().filter(|&p| matched(p) >= how.min).take(PLACES).collect();
            if let Some((from, then)) = last.filter(|&(from, then)| from + len - then < len && matched(from + len - then) >= how.min) {
                places.retain(|&p| p != from + len - then);
                places.insert(0, from + len - then);
            }
            let best = places.iter().map(|&p| matched(p)).max().unwrap_or(0);
            let same: Vec<usize> = places.into_iter().filter(|&p| matched(p) == best).collect();
            let got = index.guess(ctx, how, 7);
            match same.first() {
                None => assert_eq!(got, Guess::default()),
                Some(&from) => {
                    let others = match &same[1..] {
                        [] => Others::None,
                        o if o.iter().all(|&p| ctx[p] == ctx[from]) => Others::Same,
                        _ => Others::Another,
                    };
                    let toks: Vec<u32> = (0..7).map(|j| ctx[from + j % (len - from)]).collect();
                    assert_eq!(got, Guess { toks, len: best, others }, "at {len}");
                    last = Some((from, len));
                    found[others as usize] += 1;
                }
            }
            len += 1 + (len % 5) * (len % 3);
        }
        assert!(found.iter().all(|&n| n > 20), "{found:?}");
        let mut d = Lookup::default();
        assert_eq!((d.name(), d.propose(&[1, 7, 8, 9, 7, 8], 4).expect("a lookup")), ("prompt lookup", vec![9, 7, 8, 9]));
        assert_eq!(d.propose(&[1, 7, 8, 9, 7, 8, 9, 7], 2).expect("a lookup"), [8, 9]);
        assert_eq!(d.propose(&[2, 7, 8, 5, 7, 8], 1).expect("a lookup"), [5]);
    }

    /// A guess is worth what the sequence's own guesses were: a kind of match that keeps missing falls to nothing within a few tens of tokens, one that is kept rises,
    /// the other kinds as they were; and each token of a guess is worth less than the one before it.
    #[test]
    fn a_guess_is_worth_what_those_before_it_were() {
        let mut t = Trust::default();
        let g = Guess { toks: vec![1, 2, 3, 4], len: 2, others: Others::None };
        let first = t.gains(&g, 7);
        assert_eq!(first.len(), 4);
        assert!(first.windows(2).all(|w| w[1] < w[0]) && first[0] == 0.3, "{first:?}");
        assert_eq!(t.gains(&g, 2), first[..2]);
        for _ in 0..40 {
            t.saw(2, Others::None, false);
            t.saw(5, Others::None, true);
        }
        assert!(t.chance(3, Others::None) < 0.12 && t.chance(4, Others::None) > 0.8, "{t:?}");
        assert_eq!((t.chance(40, Others::None), t.chance(2, Others::Same), t.chance(2, Others::Another)), (0.95, 0.8, 0.15));
        for _ in 0..20 {
            t.saw(3, Others::None, true);
        }
        assert!(t.chance(2, Others::None) > 0.5, "{t:?}");
        assert_eq!([0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 900].map(kind), [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
    }

    /// Drafts are run where the step makes more tokens in its time with them: the likeliest first, none where a row costs more than it is expected to add, up to
    /// the rows that cost nothing more (a step's rows are run in powers of two), and never past the room.
    #[test]
    fn drafts_are_run_where_they_pay() {
        // (a row for nearly nothing: every draft worth more than the noise; and one for as much as the step it joins: none)
        let (cheap, dear) = (Pace::still([1.0; 8]), Pace::still([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]));
        let gains = [vec![0.9, 0.8, 0.7], vec![], vec![0.5, 0.1], vec![0.3]];
        assert_eq!(spread(&gains, 60, &cheap), [3, 0, 2, 1]);
        assert_eq!(spread(&gains, 4, &cheap), [3, 0, 1, 0]);
        assert_eq!(spread(&gains, 0, &cheap), [0, 0, 0, 0]);
        assert_eq!(spread(&gains, 60, &dear), [0, 0, 0, 0]);
        // (three rows in a graph of four: the likeliest draft fills it, though eight rows would not pay)
        assert_eq!(spread(&[vec![0.4], vec![0.3], vec![]], 60, &dear), [1, 0, 0]);
        // (a fifth more for the next size: worth it where enough drafts are likely, not for one that is not)
        let some = Pace::still([1.0, 1.05, 1.1, 1.3, 1.7, 2.5, 4.0, 8.0]);
        assert_eq!(spread(&[vec![0.05], vec![0.05], vec![0.05], vec![0.05]], 60, &some), [0; 4]);
        assert_eq!(spread(&[vec![0.9], vec![0.9], vec![0.05], vec![0.05]], 60, &some), [1, 1, 1, 1]);
        // (equal gains go round the rows)
        assert_eq!(spread(&[vec![1.0; 7], vec![1.0; 7], vec![1.0; 7]], 5, &cheap), [2, 2, 1]);
        assert_eq!(spread(&[], 5, &cheap), [0; 0]);
    }

    /// The steps' times by their rows: a size not seen is a little more than the one below it, one seen is its own, one step held up by something else does not
    /// change what is known, and what was seen long ago gives way to what the others say now.
    #[test]
    fn a_steps_time_is_known_from_the_last_steps() {
        let mut p = Pace::default();
        assert!(p.of(8) > p.of(4) && p.of(8) < 1.3 * p.of(4));
        assert_eq!(p.of(5), p.of(8));
        for _ in 0..50 {
            p.saw(4, 1000);
        }
        assert!((p.of(3) - 1000.0).abs() < 1.0 && p.of(8) > 1000.0 && p.of(8) < 1200.0, "{p:?}");
        for _ in 0..20 {
            p.saw(8, 1500);
        }
        assert!((p.of(8) - 1500.0).abs() < 20.0, "{p:?}");
        p.saw(8, 90_000);
        assert!(p.of(8) < 1650.0, "{p:?}");
        for _ in 0..600 {
            p.saw(4, 500);
        }
        assert!((p.of(4) - 500.0).abs() < 1.0 && p.of(8) < 600.0, "{p:?}");
    }

    /// A draft model's tokenizer must be the served model's: the same pieces at the same ids; another count of tokens, or a piece at another id, is refused
    /// in words.
    #[test]
    fn a_draft_model_must_have_the_served_models_tokenizer() {
        let tok = |name: &str, vocab: &str| {
            let dir = std::env::temp_dir().join(format!("glyd-draftvocab-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let json = format!(
                r#"{{"version":"1.0","model":{{"type":"WordLevel","vocab":{{{vocab}}},"unk_token":"<unk>"}},"pre_tokenizer":{{"type":"Whitespace"}}}}"#
            );
            std::fs::write(dir.join("tokenizer.json"), json).unwrap();
            let t = crate::tok::Tok::load(&dir).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            t
        };
        let served = tok("served", r#""<unk>":0,"a":1,"b":2"#);
        assert_eq!(same_vocabulary(&tok("same", r#""<unk>":0,"a":1,"b":2"#), &served), Ok(()));
        let more = same_vocabulary(&tok("more", r#""<unk>":0,"a":1,"b":2,"c":3"#), &served).unwrap_err();
        assert!(more.contains("4 tokens, the served model's 3"), "{more}");
        let moved = same_vocabulary(&tok("moved", r#""<unk>":0,"b":1,"a":2"#), &served).unwrap_err();
        assert!(moved.contains("token 1 is \"b\", the served model's \"a\""), "{moved}");
    }

    /// A verify pass's rows as a draw reads them: row i's logits (the model's after the round's tokens up to i), and nothing made on a GPU.
    struct Rows(Vec<Vec<f32>>);

    impl crate::sched::Rows for Rows {
        fn top(&mut self, _row: usize) -> Option<Vec<(u32, f32)>> {
            None
        }
        fn processed(&mut self, _row: usize) -> bool {
            false
        }
        fn remake(&mut self, _row: usize, _proc: Option<crate::sampler::Proc>) -> bool {
            false
        }
        fn total(&mut self, _row: usize, _max: f32, _temperature: f32) -> Option<u64> {
            None
        }
        fn bins(&mut self, _row: usize, _q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
            None
        }
        fn tokens(&mut self, _row: usize, _q: &crate::sampler::Query, _cap: usize) -> Option<Vec<(u32, f32)>> {
            None
        }
        fn logits(&mut self, row: usize) -> crate::ffi::Result<Vec<f32>> {
            Ok(self.0[row].clone())
        }
    }

    /// A model of four tokens whose next token turns on the last alone (row `t` its logits after token t).
    const MODEL: [[f32; 4]; 4] = [[1.0, 0.2, -0.5, 0.3], [0.1, -1.0, 1.2, 0.4], [0.6, 0.6, -0.2, -1.5], [-0.3, 1.1, 0.0, 0.5]];

    /// The draw's probabilities of row `l` at `temperature`, its `top_k` largest kept (0: all).
    fn probs(l: &[f32; 4], temperature: f32, top_k: usize) -> [f64; 4] {
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        let kept = if top_k == 0 { 4 } else { top_k };
        let mut p = [0f64; 4];
        for &i in &order[..kept] {
            p[i] = ((l[i] - l[order[0]]) as f64 / temperature as f64).exp();
        }
        let sum: f64 = p.iter().sum();
        p.map(|x| x / sum)
    }

    /// A sampled round keeps the model's distribution: a round from token 0 drafts [1 2] (a draft the draw seldom gives, then one it favours), the model's
    /// rows checked by `dynamic::accept` as a GPU's round checks them; the round's first two tokens (the second drawn by a plain step where the round gave one)
    /// over 120,000 rounds, each its own seed, against the exact chance of each pair, at two temperatures with and without a top-k. A chi-square of 16 cells
    /// (15 degrees of freedom) under 45 (a chance below 1 in 10,000 of a correct sampler failing); a draft kept every time, or never, fails it by thousands.
    #[test]
    fn a_sampled_round_keeps_the_models_distribution() {
        let rounds = 120_000u64;
        for (temperature, top_k) in [(1.0f32, 0usize), (0.7, 0), (0.9, 3)] {
            let mut count = [[0u64; 4]; 4];
            let mut kept = 0u64;
            for seed in 0..rounds {
                let mut s = Sampler::new(Params { temperature, top_k, seed, ..Params::default() }, &[]);
                let seq = [0u32, 1, 2];
                let mut rows = Rows(seq.iter().map(|&t| MODEL[t as usize].to_vec()).collect());
                let (mut out, k) = crate::dynamic::accept(&seq, &[0, 0, 0], &mut rows, Some(&mut s)).expect("a round");
                kept += k as u64;
                assert_eq!(out.len(), k + 1);
                if out.len() < 2 {
                    out.push(s.sample(&MODEL[out[0] as usize]));
                }
                count[out[0] as usize][out[1] as usize] += 1;
            }
            let mut chi = 0f64;
            let p0 = probs(&MODEL[0], temperature, top_k);
            for (a, row) in count.iter().enumerate() {
                let p1 = probs(&MODEL[a], temperature, top_k);
                for (b, &c) in row.iter().enumerate() {
                    let want = rounds as f64 * p0[a] * p1[b];
                    if want > 0.0 {
                        chi += (c as f64 - want).powi(2) / want;
                    } else {
                        assert_eq!(c, 0, "a pair the draw never gives: ({a}, {b}) at temperature {temperature}, top-k {top_k}");
                    }
                }
            }
            assert!(chi < 45.0, "temperature {temperature}, top-k {top_k}: chi-square {chi:.1} over 15 degrees of freedom; counts {count:?}");
            // (the drafts were kept some of the time, not always: the check is not one that keeps or drops every draft)
            assert!(kept > rounds / 10 && kept < 2 * rounds, "drafts kept {kept} of {}", 2 * rounds);
        }
    }

    /// A sampled round's tokens are the request's own draws: those its seed gives a plain step each, whatever was drafted, so that a reply is the same alone, where its rounds are checked so, and beside
    /// others, where each row is drawn as a step's. The drafts are the tokens to come, one in three another, with a top-k, and with a top-p and the penalties, which turn on the tokens before.
    #[test]
    fn a_sampled_rounds_tokens_are_those_of_plain_steps() {
        let (mut kept, mut not) = (0, 0);
        for seed in 0..500u64 {
            for p in [
                Params { temperature: 1.0, ..Params::default() },
                Params { temperature: 0.7, top_k: 3, ..Params::default() },
                Params { temperature: 1.0, top_p: 0.8, repetition_penalty: 1.3, presence_penalty: 0.4, ..Params::default() },
            ] {
                let p = Params { seed, ..p };
                let (mut steps, mut rounds) = (Sampler::new(p.clone(), &[]), Sampler::new(p.clone(), &[]));
                let mut want = vec![0u32];
                for _ in 0..24 {
                    want.push(steps.sample(&MODEL[want[want.len() - 1] as usize]));
                }
                let mut got = vec![0u32];
                while got.len() < 20 {
                    let at = got.len();
                    let drafts = (at..at + 3).map(|i| if i % 3 == 1 { want[i] ^ 1 } else { want[i] });
                    let seq: Vec<u32> = std::iter::once(got[at - 1]).chain(drafts).collect();
                    let mut rows = Rows(seq.iter().map(|&t| MODEL[t as usize].to_vec()).collect());
                    let (out, k) = crate::dynamic::accept(&seq, &[0; 4], &mut rows, Some(&mut rounds)).expect("a round");
                    (kept, not) = (kept + k, not + 3 - k);
                    got.extend(out);
                }
                assert_eq!(got, want[..got.len()], "{p:?}");
            }
        }
        assert!(kept > 1000 && not > 1000, "{kept} drafts kept, {not} not");
    }

    /// Greedy rounds are the model's own greedy tokens: the drafts kept up to the first that is not the model's choice, then the model's choice there.
    #[test]
    fn a_greedy_round_is_the_models_greedy_tokens() {
        let seq = [0u32, 0, 2, 0];
        // (the model's greedy token after each row: 0, 2, 0, 1)
        let big = [0u32, 2, 1, 1];
        let mut rows = Rows(Vec::new());
        assert_eq!(crate::dynamic::accept(&seq, &big, &mut rows, None).expect("a round"), (vec![0, 2, 1], 2));
        // (every draft kept: the model's token after the last too)
        assert_eq!(crate::dynamic::accept(&[0, 0, 2, 1], &big, &mut rows, None).expect("a round"), (vec![0, 2, 1, 1], 3));
        // (the first draft not the model's: one token, the model's)
        assert_eq!(crate::dynamic::accept(&[0, 3], &big, &mut rows, None).expect("a round"), (vec![0], 0));
    }
}
