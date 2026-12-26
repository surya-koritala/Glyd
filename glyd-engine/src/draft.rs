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
    /// Of a draft head's guesses, the chance it gives each (`ModelStep::follow_sure`); none where it does not say.
    pub sure: Vec<f32>,
    /// Of guesses made in a block whose length is chosen (`Lengths`), how many such a block has; else 0.
    pub block: usize,
}

/// A check's guess at what follows `ctx`: the next `k` tokens of the text of `texts` that begins with it (a prompt and the reply known to follow), every fifth of them another
/// token, so that rounds keep all of their drafts, some and none, whatever the model writes. With `wrong` not 0 every one of them is another token, the text's with those bits turned over, so that none is
/// kept while the text holds. None where no text goes on from it.
pub fn known(texts: &[Vec<u32>], ctx: &[u32], k: usize, wrong: u32) -> Option<Guess> {
    let text = texts.iter().find(|t| t.len() > ctx.len() && t.starts_with(ctx))?;
    let toks = text.iter().enumerate().skip(ctx.len()).take(k).map(|(at, &t)| if wrong == 0 { t ^ (at % 5 == 4) as u32 } else { t ^ wrong }).collect();
    Some(Guess { toks, len: 32, others: Others::Same, ..Default::default() })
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
        Guess { toks, len: best, others, ..Default::default() }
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

/// The rows of a step whose times are kept apart: a step of rows that decode is padded to the next of them, as the executor's graphs of such steps are (`rows::bucket`), so those between two take one
/// time. Past the last, one time for all.
pub(crate) const LADDER: [usize; 18] = [1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 256];
/// Those of the sizes that not every GPU has steps of: elsewhere such a step is padded to the next one past them (`Pace::between_to`).
pub(crate) const BETWEEN: [usize; 6] = [80, 96, 112, 144, 160, 176];

/// The time of a step by its rows that decode, as the last steps took: by the sizes of `LADDER`.
#[derive(Clone, Debug)]
pub struct Pace {
    /// By the size: the steps it stands for (the older ones for less), and their mean time.
    seen: [(f32, f32); LADDER.len()],
    /// What a step's weight keeps at each later step, and what a row adds to a step's time in the guess at a size smaller than the one seen (`Pace::ROW` for a larger one).
    keep: f32,
    down: f32,
    /// How long a step takes at present against `seen`'s times, where that is kept apart (`of_heads`; else always 1): a GPU's clock falls by itself under load, by up to half within a tenth of a
    /// second, and rises again in a pause, all sizes' times with it. A size's own time taken in one of the two states and another's in the other would say which state each was seen in, not which is
    /// the better.
    now: f32,
    clocked: bool,
    /// Whether a size past 64 rows, and larger than those that ran of late, is taken for what these say of a row (`Pace::ONWARD`): so with a draft head's guesses.
    onward: bool,
    /// The rows up to which a step has the sizes of `BETWEEN` (`between_to`); 0: none of them.
    between: usize,
    /// A check's own times, which no step changes.
    #[cfg(any(test, feature = "dev"))]
    still: bool,
}

impl Default for Pace {
    fn default() -> Pace {
        Pace {
            seen: Default::default(),
            keep: Pace::KEEP,
            down: Pace::ROW,
            now: 1.0,
            clocked: false,
            onward: false,
            between: usize::MAX,
            #[cfg(any(test, feature = "dev"))]
            still: false,
        }
    }
}

impl Pace {
    /// The times of steps that carry a draft head's guesses. Every sequence has some at almost every step, so the sizes to choose between are the one that runs and its neighbours, the smaller ones as
    /// much as the larger: a smaller one too is taken for cheap until a step has shown its time (else a size a little too large, once run, is never left), and what a step showed is remembered for some
    /// two hundred steps, so that the sizes that do not pay are tried seldom. A development build's GLYD_ENGINE_STEP_ONWARD=0: one past 64 rows that has not run is taken for what `Pace::ROW` says, whatever the others took, to compare.
    pub fn of_heads() -> Pace {
        let onward = crate::tune!("GLYD_ENGINE_STEP_ONWARD").as_deref() != Some("0");
        if !onward {
            eprintln!("glyd: a step past 64 rows that has not run is held for dear whatever the others took (GLYD_ENGINE_STEP_ONWARD=0)");
        }
        Pace { keep: 1.0 - 1.0 / 256.0, down: 0.25, clocked: true, onward, ..Pace::default() }
    }

    /// What a row adds to a step's time where no step has shown it, as a share of a step of one row's. Low on purpose: a size is tried where it might pay, and its
    /// own time is known from then on. Measured on an RTX 4080 SUPER, Gemma 4 12B at four bits: 0.02 to 0.05.
    const ROW: f32 = 0.03;
    /// The same of a size past 64 rows up to 176 where those between them are run (`BETWEEN`), less than any GPU that runs them takes; and of any size past 64 with a draft head's guesses where one size alone has run. With `ROW` the
    /// next size up would be held for dearer than it is, and a server that runs 64 or 80 rows would never see that 96, 112 or 128 make more tokens in their time.
    const ROW_BETWEEN: f32 = 0.005;
    /// What a row past the largest size that ran of late adds to a step of more than 64 with a draft head's guesses, as a share of what one added between the two largest that did. A GPU's own steps say what its rows cost: one number for all of
    /// them is too dear for a fast one, whose server then stays at 64 rows and never sees that 128 make more tokens in their time, and too cheap for a slow one, which tries them again and again. Less than all of it, so that a size
    /// that may pay is run once; from then on its own time stands. Up to 64 rows `ROW` stays, which was measured there: a cheaper price has a head whose guesses are of no use try more of them.
    const ONWARD: f32 = 0.5;
    /// What a step's weight keeps at each later step: a size not run for some hundred steps is known no better than by `ROW` from the others.
    const KEEP: f32 = 1.0 - 1.0 / 32.0;
    /// The steps the estimate from the other sizes stands for against a size's own.
    const WEIGHT: f32 = 0.5;
    /// The steps a size's time must stand for to be known (`knows`).
    const KNOWN: f32 = 0.5;

    /// Every step in the same time: each guess that may be kept pays. For a check, whose guesses are to run whatever this machine was doing beside it.
    pub fn even() -> Pace {
        Pace { seen: [(1e6, 1.0); LADDER.len()], ..Pace::default() }
    }

    /// The size, of those that every GPU has, that holds so many rows, or so many sequences.
    fn size(rows: usize) -> usize {
        LADDER.iter().position(|n| rows <= *n && !BETWEEN.contains(n)).unwrap_or(LADDER.len() - 1)
    }

    /// The times of steps that have the sizes of `BETWEEN` up to `most` rows and are padded to the next one every GPU has past it, as an engine's steps are (`ModelStep::steps_between`). Told apart, sizes that are none of their
    /// own would be tried again and again for cheaper ones.
    pub fn between_to(self, most: usize) -> Pace {
        Pace { between: most, ..self }
    }

    /// The size whose time a step of `rows` rows has here.
    fn run_in(&self, rows: usize) -> usize {
        LADDER.iter().position(|n| rows <= *n && (*n <= self.between || !BETWEEN.contains(n))).unwrap_or(LADDER.len() - 1)
    }

    /// The time of a step of `rows` rows, in the unit of those seen (1 a step of one row where none was).
    pub fn of(&self, rows: usize) -> f32 {
        let i = self.run_in(rows);
        let (w, t) = self.seen[i];
        self.now * (w * t + Self::WEIGHT * self.guess(i)) / (w + Self::WEIGHT)
    }

    /// What a step of the size `i` is taken for by the times of the others.
    fn guess(&self, i: usize) -> f32 {
        // (one of `BETWEEN` whose neighbours' times are both known: on the line between them. The tiles that make those sizes run nearly along it, so that nothing has to be tried to learn it, and a cheap guess would have
        // each of them tried again whenever its time is forgotten. Past 128 rows they lie well under it: the size at its end, 192 rows, has the products of a tile of 256)
        let ran = |s: &usize| self.seen[*s].0 > Self::KNOWN;
        if LADDER[i] < 128 && BETWEEN.contains(&LADDER[i]) {
            if let (Some(a), Some(b)) = ((0..i).rev().find(ran), (i + 1..LADDER.len()).find(ran)) {
                let along = (LADDER[i] - LADDER[a]) as f32 / (LADDER[b] - LADDER[a]) as f32;
                return self.seen[a].1 + along * (self.seen[b].1 - self.seen[a].1);
            }
        }
        // (from the size seen most lately and most often)
        let (from, &(w, t)) = self.seen.iter().enumerate().max_by(|a, b| a.1 .0.total_cmp(&b.1 .0)).expect("sizes");
        // (a larger step past 64 rows with a draft head's guesses: by what a row added between the two sizes below it that ran; for cheap where only one did)
        let onward = self.onward && LADDER[i] > 64 && i > from && w > 0.0;
        let mut below = (0..i).rev().filter(ran);
        if let (true, Some(b), Some(a)) = (onward, below.next(), below.next()) {
            let row = (self.seen[b].1 - self.seen[a].1).max(0.0) / (LADDER[b] - LADDER[a]) as f32;
            return self.seen[b].1 + Self::ONWARD * row * (LADDER[i] - LADDER[b]) as f32;
        }
        let row = match i < from && w > 0.0 {
            true => self.down,
            false if onward || (65..=self.between.min(176)).contains(&LADDER[i]) => Self::ROW_BETWEEN,
            false => Self::ROW,
        };
        let near = |s: usize| 1.0 + row * LADDER[s] as f32;
        if w > 0.0 {
            t * near(i) / near(from)
        } else {
            near(i)
        }
    }

    /// A step took `ratio` times what its like take in the times kept: the present ones follow it in some four steps.
    fn at(&mut self, ratio: f32) {
        self.now += (ratio.clamp(self.now / 2.0, 2.0 * self.now) - self.now) / 4.0;
    }

    /// Whether steps of as many rows ran of late, so that `of` is their own time and no guess by the other sizes'.
    pub fn knows(&self, rows: usize) -> bool {
        self.seen[self.run_in(rows)].0 > Self::KNOWN
    }

    /// The time of the steps of `rows` rows that ran of late; None: none did.
    #[cfg(feature = "dev")]
    pub fn seen(&self, rows: usize) -> Option<f32> {
        self.knows(rows).then(|| self.now * self.seen[self.run_in(rows)].1)
    }

    /// A step of `rows` rows and nothing else took `ns`.
    pub fn saw(&mut self, rows: usize, ns: u64) {
        #[cfg(any(test, feature = "dev"))]
        if self.still {
            return;
        }
        // (a step that met something else on the machine is not a size's time)
        let i = self.run_in(rows);
        let known = self.seen[i].0 > 4.0;
        let ns = if known { (ns as f32).min(2.0 * self.of(rows)) } else { ns as f32 };
        if self.clocked && known {
            self.at(ns / self.seen[i].1);
        }
        let ns = ns / self.now;
        self.seen.iter_mut().for_each(|s| s.0 *= self.keep);
        let (w, t) = &mut self.seen[i];
        *t += (ns - *t) / (*w + 1.0);
        *w += 1.0;
    }

    /// Times that stay as given, by the rows of a size.
    #[cfg(any(test, feature = "dev"))]
    pub fn still(time: impl Fn(usize) -> f32) -> Pace {
        Pace { seen: LADDER.map(|rows| (1e6, time(rows))), still: true, ..Pace::default() }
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

/// The most guesses a draft head makes for a sequence after a step: a block of 16 rows' (`runtime::drafter`).
pub const DEPTHS: usize = 16;

/// How often a draft head's guesses are the model's own tokens, by their place after the row's token: of the steps in which every guess before it was kept, those that kept it too, the older ones
/// for less.
#[derive(Clone, Debug, Default)]
pub struct Kept([(f32, f32); DEPTHS]);

impl Kept {
    /// What a guess is worth before any was seen: high enough that a head is tried.
    const FIRST: f32 = 0.7;
    /// The guesses that `FIRST` stands for against those of every sequence, and those of every sequence against a sequence's own: a few of its own that went another way are chance, and a sequence
    /// given fewer guesses, or more, for chance makes fewer tokens.
    const WEIGHT: f32 = 8.0;
    const OTHERS: f32 = 24.0;
    /// What a sequence's count keeps at each later one, and that of all sequences: some 128 guesses are remembered, and some 512.
    pub const OWN: f32 = 1.0 - 1.0 / 128.0;
    pub const ALL: f32 = 1.0 - 1.0 / 512.0;

    /// A step ran `run` guesses of a sequence and kept the first `kept`; the counts before it keep `keep` of their weight.
    pub fn saw(&mut self, run: usize, kept: usize, keep: f32) {
        for (j, (k, n)) in self.0.iter_mut().enumerate().take(run.min(kept + 1)) {
            (*k, *n) = (*k * keep + (j < kept) as u8 as f32, *n * keep + 1.0);
        }
    }

    /// `saw` of a step that was given `each`, the chance of every guess the head made (`Sure::each`), of which it checked the first `run`. Which it checked was chosen by those chances, so that the kept ones among
    /// them alone would speak for guesses that are surer than most: each other one counts for as much as it would have been reached, and is kept as often as its chance says.
    pub fn saw_some(&mut self, run: usize, kept: usize, each: &[f32], keep: f32) {
        self.saw(run, kept, keep);
        let mut reached = if kept < run { 0.0 } else { 1.0 };
        for ((k, n), &p) in self.0.iter_mut().zip(each).skip(run).take_while(|_| kept >= run) {
            let left = 1.0 - (1.0 - keep) * reached;
            (*k, *n) = (*k * left + reached * p, *n * left + reached);
            reached *= p;
        }
    }

    /// The chance that each of a sequence's next `k` guesses is kept where all before it are, as `gains` counts them.
    pub fn chances(&self, all: &Kept, k: usize) -> Vec<f32> {
        let gains = self.gains(all, k);
        (0..gains.len()).map(|j| if j == 0 { gains[0] } else { gains[j] / gains[j - 1].max(f32::MIN_POSITIVE) }).collect()
    }

    /// What each of a sequence's next `k` guesses is expected to add to its reply: the chance that it and every one before it are kept, by its own guesses so far and by every sequence's (`all`).
    pub fn gains(&self, all: &Kept, k: usize) -> Vec<f32> {
        let of = |(kept, seen): (f32, f32), first: f32, weight: f32| (kept + first * weight) / (seen + weight);
        let mut chance = 1.0;
        (0..k.min(DEPTHS))
            .map(|j| {
                chance *= of(self.0[j], of(all.0[j], Self::FIRST, Self::WEIGHT), Self::OTHERS);
                chance
            })
            .collect()
    }
}

/// How far the chances a draft head gives its guesses lie from how often those are kept, by a guess's place: of the guesses that ran after others that were all kept, how many were kept, how many the
/// chances said, and how many there were, the older ones for less. A softmax's share says it well by itself (on one block draft model, of guesses of a share of 0.95 kept 97 in 100, of 0.5 58, of 0.2 40 at every place); what another
/// draft model says too high or too low is mended here as its guesses are checked.
#[derive(Clone, Debug, Default)]
pub struct Sure([[f32; 3]; DEPTHS]);

impl Sure {
    /// The guesses that speak for the chances as they are given.
    const WEIGHT: f32 = 16.0;
    /// The most a guess is sure.
    const MOST: f32 = 0.99;

    /// The chance of each guess that it is kept where every one before it is, of `said`, those the head gave.
    pub fn each(&self, said: &[f32]) -> Vec<f32> {
        let of = |(&p, &[kept, sum, n]): (&f32, &[f32; 3])| {
            // (as many more as `WEIGHT`, kept as often as those seen were said to be)
            let more = if n > 0.0 { Self::WEIGHT * sum / n } else { 0.0 };
            let by = if more > 0.0 { (kept + more) / (sum + more) } else { 1.0 };
            // (a chance that is no number is none: `min` alone would make it the most a guess is sure)
            if p > 0.0 {
                (p * by).min(Self::MOST)
            } else {
                0.0
            }
        };
        said.iter().zip(&self.0).map(of).collect()
    }

    /// Whether a draft head whose passes ran one after another for a sequence, and gave its guesses so far the chances `said`, is to run the next one (`Halt`).
    fn goes_on(&self, halt: &Halt, said: &[f32]) -> bool {
        halt.pays(&self.each(said))
    }

    /// Of guesses of the chances `said` the first `run` were checked, and the first `kept` were the model's own tokens.
    pub fn saw(&mut self, said: &[f32], run: usize, kept: usize) {
        for (j, (seen, &p)) in self.0.iter_mut().zip(said).enumerate().take(run.min(kept + 1)) {
            // (`p.max(0.0)`: 0 for one that is no number, which would stay in the sum for good)
            for (s, x) in seen.iter_mut().zip([(j < kept) as u8 as f32, p.max(0.0), 1.0]) {
                *s = *s * Kept::ALL + x;
            }
        }
    }

    /// What each guess is expected to add, of the chances `each` of a sequence's: that it and every one before it are kept.
    pub fn gains(each: &[f32]) -> Vec<f32> {
        each.iter()
            .scan(1.0, |all, &p| {
                *all *= p;
                Some(*all)
            })
            .collect()
    }
}

/// The time of a draft head's passes after a step, by how many sequences they had (the sizes of `LADDER`) and how many guesses the one with the most of them (0: the head only read the step's rows), as the
/// last ones took. The passes of many sequences take longer than those of one, so a time is its own size's; and a time not seen for long is known no longer, so that a number of guesses that was slow once is
/// tried again.
#[derive(Clone, Debug, Default)]
pub struct HeadPace {
    /// By the size and the guesses: the passes it stands for (the older ones for less), and their mean time.
    seen: [[(f32, f32); DEPTHS + 1]; LADDER.len()],
    /// The host's part of a round whose rows the head reads: the steps it stands for, and its mean time.
    host: (f32, f32),
    /// All of a sequence's guesses come of one pass, as long for any number of them (`HeadPace::by_passes`): in blocks of these lengths, by their guesses (none: of one length).
    one: bool,
    lengths: Vec<usize>,
    /// How many passes a time not known takes to be known (0 or 1: the first; `HeadPace::after`), and those it has so far, the fastest of which it is until then.
    tries: u8,
    tried: [[u8; DEPTHS + 1]; LADDER.len()],
    /// A check's own times, which no step changes.
    #[cfg(any(test, feature = "dev"))]
    still: bool,
}

impl HeadPace {
    /// What a time's weight keeps at each later pass, as the steps' does (`Pace::of_heads`): one seen once is known for some two hundred.
    const KEEP: f32 = 1.0 - 1.0 / 256.0;
    /// The weight above which a time is known (`Pace::knows`).
    const KNOWN: f32 = 0.5;

    /// Of a head whose guesses for a sequence come of one pass that takes as long however many, or of one more each or a longer one (`one`: `ModelStep::head_pass_fixed`).
    /// `lengths`: the guesses of the blocks among which such a pass's is chosen (`Lengths`).
    pub fn by_passes(one: bool, lengths: &[usize]) -> HeadPace {
        HeadPace { one, lengths: lengths.to_vec(), ..Default::default() }
    }

    /// The same, whose times are known after `tries` passes and not after the first. One pass may have met something else on the machine, and a number of guesses that is dear by it is not made again until its time is
    /// forgotten: a few hundred rounds for the chance of one.
    pub fn after(self, tries: u8) -> HeadPace {
        HeadPace { tries, ..self }
    }

    /// Where `depth` guesses are kept: one pass for all of them takes the time of any that guessed in blocks as long.
    fn place(&self, depth: usize) -> usize {
        match self.one && depth > 0 {
            true => 1 + self.lengths.iter().position(|&l| depth <= l).unwrap_or(self.lengths.len().saturating_sub(1)),
            false => depth.min(DEPTHS),
        }
    }

    /// The time for `depth` guesses each of `n` sequences: as such passes took of late. Where none ran it is taken for the least it can be, what fewer guesses of no more sequences took (nothing, where none did),
    /// so that a number of guesses that may pay is tried, and is known by its own time from then on. (The first pass is queued behind the step and may take no time that is seen, so what two guesses take says
    /// little of three, and what three take little of two.)
    pub fn of(&self, depth: usize, n: usize) -> f32 {
        let (size, d) = (Pace::size(n), self.place(depth));
        let own = self.seen[size][d];
        let known = |s: usize, d: usize| self.seen[s][d].0 > Self::KNOWN && self.tried[s][d] >= self.tries;
        if known(size, d) {
            return own.1;
        }
        // (a block's time never stands for a longer one's)
        let least = if self.one && !self.lengths.is_empty() { d } else { 0 };
        (0..=size).flat_map(|s| (least..=d).map(move |d| (s, d))).filter(|&(s, d)| known(s, d)).map(|(s, d)| self.seen[s][d].1).fold(0.0, f32::max)
    }

    /// The passes for `depth` guesses of `n` sequences took `ns`.
    pub fn saw(&mut self, depth: usize, n: usize, ns: u64) {
        #[cfg(any(test, feature = "dev"))]
        if self.still {
            return;
        }
        self.seen.iter_mut().flatten().for_each(|x| x.0 *= Self::KEEP);
        let (size, d) = (Pace::size(n), self.place(depth));
        let (seen, tried) = (&mut self.seen[size][d], &mut self.tried[size][d]);
        if seen.0 <= Self::KNOWN {
            *tried = 0;
        }
        *tried = tried.saturating_add(1);
        match *tried > 1 && *tried <= self.tries {
            true => *seen = (1.0, seen.1.min(ns as f32)),
            false => Self::mean(seen, ns),
        }
    }

    /// The host's part of a round took `ns`: what is in the round besides its step and the head's pass.
    pub fn waited(&mut self, ns: u64) {
        #[cfg(test)]
        if self.still {
            return;
        }
        // (one far off the others is a round that met something else on the machine)
        let most = if self.host.0 > 0.0 { 4.0 * self.host.1 } else { f32::MAX };
        Self::mean(&mut self.host, (ns as f32).min(most) as u64);
    }

    /// The host's part of a round (0: none was seen).
    pub fn host(&self) -> f32 {
        self.host.1
    }

    fn mean((w, t): &mut (f32, f32), ns: u64) {
        *w = (*w + 1.0).min(32.0);
        *t += (ns as f32 - *t) / *w;
    }

    /// A time a pass that stays as given.
    #[cfg(any(test, feature = "dev"))]
    pub fn still(pass: f32) -> HeadPace {
        HeadPace { seen: [std::array::from_fn(|d| (1.0, pass * d.max(1) as f32)); LADDER.len()], still: true, ..Default::default() }
    }
}

/// The most lengths of a block among which a draft model's is chosen (`Lengths`).
pub const LENGTHS: usize = 4;

/// How long the blocks are in which a draft model guesses, by what the rounds with each length made in their time. A shorter block is a shorter pass, and leaves room for more of them in one; of a drafter whose
/// rows read each other in both directions it is another input too, whose guesses are kept more or less often. So neither the time nor what is kept of one length says anything of another's: each length runs some
/// rounds of its own at each number of users (the sizes of `LADDER`), and the one that made the most tokens in their time is kept. The others are tried again now and then, for texts change.
///
/// A try goes on until its rounds say clearly whether the length is the better one, which takes few where they differ much, and few are lost by a try where they do not.
///
/// How much is kept of a guess goes with the text, and texts stay alike for hundreds of rounds: some rounds of one length and then some of another say more of the two texts than of the two lengths. So a try goes by
/// turns with the length that is kept, a few rounds of one and a few of the other, and each turn is held to the one beside it.
///
/// What a shorter length would have made can be counted from the rounds of the one kept, but for how its own guesses differ: of a drafter whose rows read each other in both directions, as many of the first three were kept
/// of blocks of 7 as of blocks of 3, to within 4% of the tokens (1.30 to 1.22 a round of one user, and 1.24 to 1.22 of the rounds beside each other alone). So the count does not choose between two lengths that are near to each other. A length that
/// it puts further behind than that has no try, or one that ends as soon as the time of its rounds is known, which no count says.
#[derive(Clone, Debug, Default)]
pub struct Lengths {
    /// The guesses of a block of each length, the shortest first. Fewer than two: there is nothing to choose, and nothing here changes anything.
    guesses: Vec<usize>,
    sizes: [OfSize; LADDER.len()],
    /// The one of `guesses` that every block has, whatever the rounds say (a development build's GLYD_ENGINE_BLOCK_LENGTH, `Lengths::asked`); None: the length is chosen.
    held: Option<usize>,
    /// Whether a try has all its rounds one after the other (a development build's GLYD_ENGINE_BLOCK_TURNS=0, to be read beside tries by turns).
    on_end: bool,
}

/// The lengths at a number of users: the one kept (by its place in `Lengths::guesses`), whether any ran there, what is known of each, the try that goes on, and the rounds in a row for which no block was asked.
#[derive(Clone, Copy, Debug, Default)]
struct OfSize {
    at: usize,
    ran: bool,
    of: [OfLength; LENGTHS],
    trying: Option<Try>,
    idle: f32,
}

/// The rounds of the length that is kept: the tokens each made a sequence that is drafted and its time (`Pace::seen`'s unit), their means, and the rounds they stand for. Of the others the rounds since their last
/// try, and those the next one waits for (0: there was none yet); and whether it had one, or was the length kept, since the head was tried last (`Lengths::anew`). `time`: that of its rounds when it ran last (0.0: it never
/// did).
#[derive(Clone, Copy, Debug, Default)]
struct OfLength {
    rounds: f32,
    made: f32,
    took: f32,
    since: u32,
    wait: u32,
    known: bool,
    time: f32,
    count: Count,
}

/// What the rounds of the length kept would have made a sequence with a shorter one, as counted from the guesses they kept, beside what they made: the two means, how far the rounds are from them (their squares and their
/// product), and the rounds they stand for.
#[derive(Clone, Copy, Debug, Default)]
struct Count {
    rounds: f32,
    short: f32,
    made: f32,
    off: [f32; 3],
}

impl Count {
    fn add(&mut self, short: f32, made: f32) {
        self.rounds = (self.rounds + 1.0).min(Lengths::LATE);
        let (s, m) = (short - self.short, made - self.made);
        (self.short, self.made) = (self.short + s / self.rounds, self.made + m / self.rounds);
        let (s2, m2) = (short - self.short, made - self.made);
        for (off, x) in self.off.iter_mut().zip([s * s2, m * m2, s * m2]) {
            *off += (x - *off) / self.rounds;
        }
    }

    /// Whether the shorter length, a round of which takes `time` of one of the length kept, is behind it by more than the two may differ from the count (`Lengths::NEAR`) and the count's own doubt. `least`: `Sum::doubt`'s.
    fn behind(&self, time: f32, least: f32) -> bool {
        // (a shorter block takes no longer)
        let time = time.min(1.0);
        let each = self.off[0] + time * time * self.off[1] - 2.0 * time * self.off[2];
        let doubt = (each.max(least * least) / self.rounds.max(1.0)).sqrt();
        time > 0.0 && self.rounds >= Lengths::LEAST && self.short - time * self.made + doubt < -Lengths::NEAR * self.made
    }
}

/// The rounds of a length that is tried, how many they are, their tokens a sequence and their times: by how many tokens they were ahead of what the length kept makes in their time (each turn against the one beside it, or
/// each round by itself where there are no turns), and by how many steps each was behind plain ones.
#[derive(Clone, Copy, Debug, Default)]
struct Try {
    at: usize,
    rounds: f32,
    made: f32,
    took: f32,
    /// A round's time by the quickest of its turns: a round that met something else on the machine does not make the length slow.
    quick: Option<f32>,
    /// What its own rounds would have made with the lengths shorter than this one: known from the first round on if it is the one kept.
    counts: [Count; LENGTHS],
    ahead: Sum,
    behind: Sum,
    /// It began because the head is on its way to be left, or that came while it went on: it is over as soon as it is clear that this length would not keep it.
    slips: bool,
    /// None: it has every round until it is over. So it is beside a head on its way to be left, for the rounds of the length kept lose as well.
    turn: Option<Turn>,
}

impl Try {
    /// Whether the next round is one of the length that is kept.
    fn rests(&self) -> bool {
        self.turn.is_some_and(|t| t.kept)
    }
}

/// The turn that goes on in a try: whether it is the one of the length kept, which comes first, the rounds of it so far, and by how many tokens the turn before it, taken off, and this one are ahead of what the length
/// kept makes in their time by its mean. So the mean is only what the difference of two times is reckoned in tokens by, and a text of which more is kept, or a GPU that runs faster for a while, is in both of them.
#[derive(Clone, Copy, Debug)]
struct Turn {
    kept: bool,
    rounds: u32,
    ahead: f32,
    took: f32,
}

impl Turn {
    /// The turn of the length that is kept, or of the one that is tried.
    fn of(kept: bool) -> Turn {
        Turn { kept, rounds: 0, ahead: 0.0, took: 0.0 }
    }
}

/// A sum of what some rounds said, one at a time, and of its squares.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    n: f32,
    all: f32,
    squares: f32,
}

impl Sum {
    fn add(&mut self, x: f32) {
        (self.n, self.all, self.squares) = (self.n + 1.0, self.all + x, self.squares + x * x);
    }

    /// How far off the sum may be, by how much its parts differ from each other: each of them by `least` at the least, for a few that are alike by chance do not make their sum sure.
    fn doubt(&self, least: f32) -> f32 {
        let mean = self.all / self.n.max(1.0);
        let each = (self.squares - self.n * mean * mean) / (self.n - 1.0).max(1.0);
        (self.n * each.max(least * least)).sqrt()
    }
}

/// What a round was to `Lengths::saw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// Of the length that is kept, or of a head whose length is not chosen.
    Kept,
    /// Of the length that is kept, between two turns of one that is tried.
    Between,
    /// Of a length that is tried.
    Tried,
    /// The last of a try whose length is the one kept from now on.
    Changed,
}

impl Lengths {
    /// The rounds that the means of the length kept stand for at the most, and the least of a try.
    const LATE: f32 = 256.0;
    const LEAST: f32 = 8.0;
    /// The least of a try beside a head that is on its way to be left; and the part of a token by which a sequence's rounds are held to differ from each other at the least.
    const FEW: f32 = 4.0;
    const DIFFER: f32 = 0.5;
    /// The rounds of a turn. (One length held to itself on a server's texts with sixteen users came out 4.2% apart, by the mean of many, in two stretches of 64 rounds one after the other, and 3.1% in two of 256; by turns
    /// of eight rounds 3.2 and 1.5%, by turns of two 2.1 and 0.9%.)
    const TURN: u32 = 2;
    /// How many times the doubt of its sum a try is to be ahead or behind to end, for each of its rounds is looked at; and the part of a token by which one that never was so clear is the better one.
    const SURE: f32 = 3.0;
    const MORE: f32 = 0.01;
    /// How many times its doubt a later try by turns is to be ahead for its length to be kept: the one it is held to has won before.
    const LATER: f32 = 0.5;
    /// The part of its tokens by which a shorter length is to be behind the one kept by the count alone (`Count`): more than what is counted of a length was from what its own rounds kept.
    const NEAR: f32 = 0.05;
    /// The rounds to the next try of a length that lost, twice as many each time up to the last.
    const WAIT: u32 = 2048;
    const LONGEST: u32 = 8192;

    /// Of a drafter whose blocks may have so many `guesses`, the shortest first.
    pub fn new(mut guesses: Vec<usize>) -> Lengths {
        guesses.truncate(LENGTHS);
        Lengths { guesses, ..Default::default() }
    }

    /// The same with the length held that a development build's GLYD_ENGINE_BLOCK_LENGTH names, by its guesses: two runs of one engine may settle on two lengths, and what is compared between them is to
    /// have the same one in both. Says at the start what it holds, or that no block has so many guesses.
    pub fn asked(mut self) -> Lengths {
        self.on_end = crate::tune!("GLYD_ENGINE_BLOCK_TURNS").as_deref() == Some("0");
        if self.on_end && self.chosen() {
            eprintln!("glyd: the draft model's other lengths of blocks are tried in one stretch each (GLYD_ENGINE_BLOCK_TURNS=0)");
        }
        let Some(word) = crate::tune!("GLYD_ENGINE_BLOCK_LENGTH") else { return self };
        let of = self.hold(word.parse().unwrap_or(0));
        match of.held {
            Some(l) => eprintln!("glyd: the draft model's blocks are held at {} guesses (GLYD_ENGINE_BLOCK_LENGTH)", of.guesses[l]),
            None => eprintln!("glyd: GLYD_ENGINE_BLOCK_LENGTH={word} holds nothing: the lengths to choose from are {:?}", of.guesses),
        }
        of
    }

    pub(crate) fn hold(self, guesses: usize) -> Lengths {
        let held = self.guesses.iter().position(|&g| g == guesses).filter(|_| self.guesses.len() > 1);
        Lengths { held, ..self }
    }

    /// The guesses of the blocks whose length is held.
    pub(crate) fn held(&self) -> Option<usize> {
        self.held.map(|at| self.guesses[at])
    }

    /// Whether there is a length to choose.
    pub fn chosen(&self) -> bool {
        self.guesses.len() > 1
    }

    /// The rounds of the length kept before another one is held to them, and those after which a try ends whatever they say: a round of few sequences says little. A length's `first` try at a number of users is the longest,
    /// for what comes of it is kept for the longest wait beside what it cost: with sixteen users two lengths of which one makes a fiftieth more are told apart by then. The later ones find what has changed since, and take
    /// little of a steady server's time.
    fn rounds(users: usize, first: bool) -> (f32, f32) {
        let most = if first { (4096 / users).clamp(128, 256) } else { (1024 / users).clamp(32, 256) };
        ((256 / users).clamp(16, 64) as f32, most as f32)
    }

    /// The guesses of the blocks after a step of `users` sequences, `followed` of them drafted; `usize::MAX`: whole ones, whose length is not chosen. `slips`: the rounds fall behind plain steps
    /// (`HeadWorth::slips`), and before the head is left for them another length is tried, the shortest first, whose rounds can lose the least.
    pub fn pick(&mut self, users: usize, followed: usize, slips: bool) -> usize {
        let (n, size) = (self.guesses.len(), Pace::size(users));
        if n < 2 {
            return usize::MAX;
        }
        if let Some(at) = self.held {
            (self.sizes[size].at, self.sizes[size].ran) = (at, true);
            return self.guesses[at];
        }
        if !self.sizes[size].ran {
            // (the length kept at the nearest number of users that ran, or at first the block the drafter was made with)
            let near = (0..LADDER.len()).filter(|&s| self.sizes[s].ran).min_by_key(|&s| s.abs_diff(size)).map(|s| self.sizes[s].at);
            self.sizes[size] = OfSize { at: near.unwrap_or(n - 1), ran: true, ..Default::default() };
        }
        let z = &mut self.sizes[size];
        // (no try's rounds while few of them are drafted: they would not be counted, `saw`)
        if 2 * followed <= users {
            return self.guesses[z.at];
        }
        if slips {
            // (a try that began while the head gained is held to plain steps from now on too, and has no more turns)
            z.trying.iter_mut().for_each(|t| (t.slips, t.turn) = (true, None));
        }
        let (kept, least) = (z.at, Self::DIFFER / (followed as f32).sqrt());
        if z.trying.is_none() && !slips && !self.on_end {
            // (the shorter lengths whose next try is due, and which are behind by the count: it is looked at again when as many rounds have gone by)
            let took = z.of[kept].took;
            for o in z.of[..kept].iter_mut().filter(|o| o.since >= o.wait && o.count.behind(o.time / took, least)) {
                (o.since, o.wait, o.known) = (0, Self::WAIT, true);
            }
        }
        if z.trying.is_none() && (z.of[z.at].rounds >= if slips { Self::LEAST } else { Self::rounds(users, true).0 } || slips && z.idle >= Self::LEAST) {
            // (those never tried first, of these the nearest to the one kept)
            let near = |l: usize| if slips { l } else { l.abs_diff(z.at) };
            let due = |l: usize| z.of[l].since >= z.of[l].wait || slips && !z.of[l].known;
            let next = (0..n).filter(|&l| l != z.at && due(l)).min_by_key(|&l| (z.of[l].wait, near(l)));
            let turn = (!slips && !self.on_end).then(|| Turn::of(true));
            (z.trying, z.idle) = (next.map(|at| Try { at, slips, turn, ..Default::default() }), 0.0);
        }
        self.guesses[z.trying.filter(|t| !t.rests()).map_or(z.at, |t| t.at)]
    }

    /// A sequence made `made` tokens in a round: what it would have made with blocks of each length, added to `counted`. `own`: its guesses came from its own text and not of a block.
    pub fn count(&self, counted: &mut [usize; LENGTHS], made: usize, own: bool) {
        for (c, &g) in counted.iter_mut().zip(&self.guesses) {
            *c += if own { made } else { made.min(g + 1) };
        }
    }

    /// A round of `users` sequences, `followed` of them drafted, whose guesses came of blocks of `block`, took `ns` with its pass and made `made` tokens, of which `counted` (`Lengths::count`) had been made with
    /// blocks of each length up to this one; `plain`: what a plain step of as many takes (`HeadWorth::plain`).
    #[allow(clippy::too_many_arguments)]
    pub fn saw(
        &mut self,
        users: usize,
        followed: usize,
        block: usize,
        ns: u64,
        (made, counted): (usize, [usize; LENGTHS]),
        pace: &Pace,
        plain: Option<f32>,
    ) -> Round {
        let (n, z) = (self.guesses.len(), &mut self.sizes[Pace::size(users)]);
        // (with few of them drafted a round says little of its pass, and which of them are changes from round to round)
        if n < 2 || !z.ran || 2 * followed <= users {
            return Round::Kept;
        }
        let Some(l) = self.guesses.iter().position(|&g| g == block) else {
            // (no guess was worth its row: a length for which that goes on has had its try, or the head would wait for one that never comes)
            z.idle += 1.0;
            if let Some(t) = z.trying.take_if(|_| z.idle >= Self::LEAST) {
                let o = &mut z.of[t.at];
                (o.since, o.wait, o.known, z.idle) = (0, (2 * o.wait).clamp(Self::WAIT, Self::LONGEST), true, 0.0);
            }
            return Round::Kept;
        };
        z.idle = 0.0;
        z.of.iter_mut().for_each(|o| o.since = o.since.saturating_add(1));
        let each = |made: usize| 1.0 + (made as f32 - users as f32) / followed as f32;
        let (per, took, kept) = (each(made), ns as f32 / pace.now, z.of[z.at]);
        // (a round that met something else on the machine is not a length's time)
        let took = if kept.rounds >= Self::LEAST { took.min(4.0 * kept.took) } else { took };
        if l == z.at {
            let o = &mut z.of[l];
            o.rounds = (o.rounds + 1.0).min(Self::LATE);
            o.made += (per - o.made) / o.rounds;
            o.took += (took - o.took) / o.rounds;
            o.time = o.took;
            z.of[..l].iter_mut().zip(counted).for_each(|(o, c)| o.count.add(each(c), per));
            let Some(t) = z.trying.as_mut() else { return Round::Kept };
            if let Some(turn) = t.turn.as_mut().filter(|t| t.kept) {
                (turn.ahead, turn.rounds) = (turn.ahead - (per - took * kept.made / kept.took), turn.rounds + 1);
                if turn.rounds == Self::TURN {
                    (turn.kept, turn.rounds) = (false, 0);
                }
            }
            // (a try that had no round yet is none that this one comes between)
            return if t.turn.is_some() && t.rounds > 0.0 { Round::Between } else { Round::Kept };
        }
        // (the round after a change has the guesses of the blocks before it)
        let Some(t) = z.trying.as_mut().filter(|t| t.at == l && !t.rests()) else { return Round::Tried };
        (t.rounds, t.made, t.took) = (t.rounds + 1.0, t.made + per, t.took + took);
        t.counts[..l].iter_mut().zip(counted).for_each(|(o, c)| o.add(each(c), per));
        // (what plain steps make in that time; it stands for the length kept too where that had no round yet)
        let steps = plain.map_or(per, |p| took * pace.now / p);
        let ahead = per - if kept.rounds > 0.0 { took * kept.made / kept.took } else { steps };
        t.behind.add(steps - per);
        let (rounds, least) = (t.rounds, Self::DIFFER / (followed as f32).sqrt());
        // (a sum by turns has the rounds of both lengths in it; without them the means it is held to are of some rounds as well)
        let doubt = if let Some(turn) = &mut t.turn {
            (turn.ahead, turn.rounds, turn.took) = (turn.ahead + ahead, turn.rounds + 1, turn.took + took);
            if turn.rounds < Self::TURN {
                return Round::Tried;
            }
            let took = turn.took / Self::TURN as f32;
            t.quick = Some(t.quick.map_or(took, |q| q.min(took)));
            t.ahead.add(turn.ahead);
            *turn = Turn::of(true);
            t.ahead.doubt(least * (2.0 * Self::TURN as f32).sqrt())
        } else {
            t.ahead.add(ahead);
            t.ahead.doubt(least) * (1.0 + rounds / kept.rounds).sqrt()
        };
        // (by as many parts of the sum as a try has rounds at the least: how far fewer differ from each other says little)
        let sure = t.ahead.n >= Self::LEAST && t.ahead.all.abs() > Self::SURE * doubt;
        let hopeless = t.slips && rounds >= Self::FEW && t.behind.all > Self::SURE * t.behind.doubt(least);
        // (and one of which nothing is kept needs no clock to lose)
        let vain = rounds >= Self::LEAST && t.made <= rounds;
        // (nor does a shorter one that is behind by the count, now that its time is known)
        let behind = l < z.at && rounds >= Self::LEAST && t.quick.is_some_and(|q| t.turn.is_some() && z.of[l].count.behind(q / kept.took, least));
        let first = z.of[l].wait == 0;
        if !(sure || hopeless || vain || behind || rounds >= Self::rounds(users, first && !self.on_end).1) {
            return Round::Tried;
        }
        let t = z.trying.take().expect("the try that goes on");
        let least = if t.turn.is_some() && !first { Self::LATER * doubt } else { 0.0 };
        let time = t.quick.unwrap_or(t.took / rounds);
        z.of[l].time = time;
        let (better, wait) =
            (!vain && !behind && t.ahead.all > least.max(Self::MORE * kept.made * rounds), (2 * z.of[l].wait).clamp(Self::WAIT, Self::LONGEST));
        let lost = &mut z.of[if better { z.at } else { l }];
        (lost.since, lost.wait, lost.known) = (0, wait, true);
        if !better {
            return Round::Tried;
        }
        z.at = l;
        // (what was counted for the length before was of its rounds)
        z.of.iter_mut().zip(t.counts).for_each(|(o, c)| o.count = c);
        z.of[l] = OfLength { rounds: rounds.min(Self::LATE), made: t.made / rounds, took: t.took / rounds, time, ..Default::default() };
        Round::Changed
    }

    /// A prompt rode in the step that landed: that no block was asked beside it says nothing of what a guess is worth, and the rounds in a row for which none was begin anew.
    pub fn with_prompts(&mut self) {
        self.sizes.iter_mut().for_each(|z| z.idle = 0.0);
    }

    /// Whether a length is left that had no try at a number of users since the head was tried last: it is not known then whether the head pays with it.
    pub fn open(&self, users: usize) -> bool {
        let (n, z) = (self.guesses.len(), &self.sizes[Pace::size(users)]);
        n > 1 && self.held.is_none() && (0..n).any(|l| (l != z.at || !z.ran) && !z.of[l].known)
    }

    /// The head is tried again after it was left: each length is to have its try before it is left once more, for the texts may be others.
    pub fn anew(&mut self) {
        self.sizes.iter_mut().flat_map(|z| &mut z.of).for_each(|o| o.known = false);
    }

    /// Where what is known of guesses made in blocks of `block` is kept (0: of a head whose length is not chosen).
    pub fn place(&self, block: usize) -> usize {
        self.guesses.iter().position(|&g| g == block).unwrap_or(0)
    }

    /// The guesses of the blocks kept at a number of users; None: none ran there, or there is no choice.
    #[cfg(any(test, feature = "dev"))]
    pub fn kept(&self, users: usize) -> Option<usize> {
        let z = &self.sizes[Pace::size(users)];
        (z.ran && self.guesses.len() > 1).then(|| self.guesses[z.at])
    }

    /// Blocks of `guesses` from the first round of `users` sequences on, for a test that begins with any length.
    #[cfg(test)]
    pub fn begin(&mut self, users: usize, guesses: usize) {
        self.sizes[Pace::size(users)] = OfSize { at: self.place(guesses), ran: true, ..Default::default() };
    }
}

/// Whether a draft head is worth following at all: what the rounds with it made, against what plain steps make in the same time. A plain step is launched before the one before it is read and runs no
/// pass of the head's, so it is not the head's step without guesses, and no choice of guesses says what it would have made: its time is measured, by a few plain steps now and then among the head's
/// rounds (`HeadWorth::trial`), whose rows the head reads later, and kept as the steps' times are, apart from how fast the GPU runs at present (`Pace::now`). Where the head falls behind by `MOST` steps,
/// by the mean of its rounds of late (`LATE`) too and still by a plain step's time taken just then, whose rounds agree (`HeadWorth::doubted`), it is left, and the sequences that run are drafted no more; requests that come later try it again after a while, twice as long after each
/// try that failed. It is left at that number of users and at more of them. Requests that come while fewer run have it still: a step of few rows gains the most by a
/// guess, so what the head lost with many says nothing of it with few, and a server that was busy for a while does not keep it from the request that then runs alone.
///
/// Nor does what it lost with sixteen users or fewer say what it gains with many more: a step of more rows than that is made by other products, whose rows cost another share of the
/// step's time, so that a guess may pay there again. So each size above `ALIKE` users is tried once by itself after the head was left at a smaller one, and the head is kept there or left there by that size's own rounds.
#[derive(Clone, Debug)]
pub struct HeadWorth {
    /// Kept at every number of users; else left at those of the size `at` (of `LADDER`) and above, and kept below it.
    on: bool,
    /// The size it was left at last (0 before the first time).
    at: usize,
    /// The plain rounds by their rows, by the sizes of `LADDER`.
    plain: [Plain; LADDER.len()],
    /// The steps' worth of tokens by which the head's rounds are behind the plain ones, what they gained taken off again (never under 0: what it made long ago is no reason to keep it now).
    behind: f32,
    /// The rounds of a length of blocks that is tried (`Lengths`), and by how many steps they are behind: the head's own from when that length is kept.
    trying: Late,
    behind_trying: f32,
    /// Whether it was left before and is tried again, at `at` and above.
    again: bool,
    /// The steps lost since the head began to fall behind, those of the tries among them.
    spent: f32,
    /// The rounds in a row of which no guess was kept, and whether that says nothing: a check's times are given, and it may have a head cost nothing (`HeadWorth::given`).
    vain: u32,
    given: bool,
    /// The rounds in which a trial was asked for because the head is behind (0: it is not).
    asked: u32,
    /// The head's rounds since it was tried last, of the sizes that try is of (`at` and above); the plain rounds of those sizes left to the next try, and those the try after that waits.
    tried: u32,
    left: u32,
    wait: u32,
    /// How far a plain round's time was from the one kept for its size, at most, as a share of it: half as much at each later trial.
    varied: f32,
    /// What a plain round takes of a step of as many rows that was waited for (`Plain::waited`), by the trials so far; 0: none told.
    share: f32,
    /// What the head is by itself at each size above the one it was left at (`Own`), and the plain steps' worth of time that a size's own try has lost while few of the sequences were the head's.
    own: [Own; LADDER.len()],
    filled: f32,
    /// Whether sizes are tried by themselves (a development build's GLYD_ENGINE_WORTH_ABOVE=0: none is, and what the head was left at speaks for every larger one).
    above: bool,
}

/// What is known of the head at a size above the one it was left at, by the size's own rounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Own {
    /// Not tried there since it was left.
    #[default]
    Not,
    /// Requests that come at that size are drafted: it is being tried there, or was and is kept.
    Kept,
    /// It lost there too.
    Left,
}

/// A size's plain rounds: their time (`Pace::seen`'s unit; 0: none was measured), the head's rounds of that size since, and the trials that measured it.
#[derive(Clone, Copy, Debug, Default)]
struct Plain {
    time: f32,
    since: u32,
    trials: u32,
    /// The rounds `time` is the mean of, the time before the last trial as one.
    of: u32,
    /// The steps that ran no guess and were not launched ahead, a trial's first among them: their mean time and how many they are. No less than a plain round's: the GPU waited for the host before them.
    waited: (f32, u32),
    /// The last such step before a trial's timed rounds, and the sum of those and how many they are; by what share of it the time they gave may be wrong (`HeadWorth::doubted`), and how often it was taken
    /// again for that.
    first: f32,
    timed: (f32, u32),
    apart: f32,
    again: u32,
    /// The head's rounds of late.
    late: Late,
    /// The plain rounds of the size since the head was left at a smaller one, up to those its own try waits for.
    passed: u32,
}

/// Rounds of the head's: the tokens each made a sequence and its time (`Pace::seen`'s unit), their means, and the rounds they stand for.
#[derive(Clone, Copy, Debug, Default)]
struct Late {
    made: f32,
    took: f32,
    rounds: u32,
}

impl Late {
    fn add(&mut self, made: f32, took: f32) {
        self.rounds = (self.rounds + 1).min(HeadWorth::LATE);
        self.made += (made - self.made) / self.rounds as f32;
        self.took += (took - self.took) / self.rounds as f32;
    }
}

impl Plain {
    /// The size's time is taken anew once the head has run a few rounds there, whose tokens and times are counted from now on.
    fn anew(&mut self) {
        if self.time > 0.0 {
            (self.since, self.trials, self.of, self.late.rounds) = (HeadWorth::SECOND - HeadWorth::FIRST, 1, 0, 0);
        }
    }
}

impl Default for HeadWorth {
    fn default() -> HeadWorth {
        HeadWorth {
            on: true,
            at: 0,
            plain: Default::default(),
            behind: 0.0,
            trying: Default::default(),
            behind_trying: 0.0,
            again: false,
            spent: 0.0,
            vain: 0,
            given: false,
            asked: 0,
            tried: 0,
            left: 0,
            wait: Self::WAIT,
            varied: 0.0,
            share: 0.0,
            own: Default::default(),
            filled: 0.0,
            above: crate::tune!("GLYD_ENGINE_WORTH_ABOVE").as_deref() != Some("0"),
        }
    }
}

impl HeadWorth {
    /// The plain steps of a trial: the first is not launched ahead, and pays for what the round before it left, so the times of the `TIMED` others count.
    pub const TRIAL: usize = Self::TIMED as usize + 1;
    const TIMED: u32 = 3;
    /// How many times what plain rounds' times have varied by the head's gain is to be for no trial to be made: a gain that no plain round's time so far would turn into a loss needs no new one.
    const CLEAR: f32 = 3.0;
    /// The rounds of late whose tokens and times say what the head gains: so many that the luck of a few does not, for one sequence's round makes from one token to all its guesses and one more.
    const LATE: u32 = 64;
    /// The head's rounds of a size before the first trial (there is nothing to hold a plain round's time against before them), and to the second; each later one waits four times as long, up to the last:
    /// texts grow, and a step's time with them.
    const FIRST: u32 = 8;
    const SECOND: u32 = 64;
    const AGAIN: u32 = 2048;
    /// The steps the head may fall behind before it is left, by a plain round measured at most `FRESH` rounds before (a trial is asked for, and waited for `PATIENT` rounds: none is made while prompts
    /// are read); and the plain rounds to the first try after that, and to the last: each try may lose some twenty steps, while the sequences that take part are still few.
    const MOST: f32 = 6.0;
    const FRESH: u32 = 16;
    const PATIENT: u32 = 64;
    const WAIT: u32 = 2048;
    const LONGEST: u32 = 8192;
    /// The least part of a round's loss that counts where the head follows few of its sequences: a sequence it does not follow gains nothing by it, and new ones are followed as they come.
    const PART: f32 = 0.25;
    /// The most users for whom what the head lost with fewer is an answer too: as many as a step has rows whose products are those of one row.
    const ALIKE: usize = 16;
    /// The plain rounds of a larger size before its own try: so many that a burst of requests which passes through the size begins none.
    const OWN: u32 = 64;
    /// The steps' worth of time a size's own try may lose while fewer than half of its sequences are the head's. Only requests that come are drafted, one by one as others end, and the head's part of a round is
    /// paid from the first of them on: a head that gains with all of them loses until some have come. This much is lost once a size, and only by a head whose few sequences gain more than all of a round's time.
    const FILL: f32 = 64.0;
    /// The steps that may be lost before a head is left whose blocks have a length left that had no try: it may be the one that pays.
    const TRIES: f32 = 100.0;
    /// The share by which a trial's rounds may differ, and how often a time by rounds that differ by more is taken again at once.
    const APART: f32 = 0.1;
    const AGAINS: u32 = 3;

    /// Whether a request that comes now is drafted, where `users` run with it.
    pub fn on(&self, users: usize) -> bool {
        let size = Pace::size(users);
        self.on || size < self.at || self.own[size] == Own::Kept
    }

    /// Whether the head's rounds of the size are its own try, or what came of it: it was left at a smaller size, whose answer is not this one's.
    fn alone(&self, size: usize) -> bool {
        self.above && !self.on && size > self.at && LADDER[size] > Self::ALIKE
    }

    /// The size is tried by itself from now on.
    fn try_alone(&mut self, size: usize) {
        self.own[size] = Own::Kept;
        self.plain[size].anew();
        (self.behind, self.spent, self.filled, self.asked) = (0.0, 0.0, 0.0, 0);
    }

    /// Whether the head's rounds of late gained at a size, by enough of them.
    fn gains(&self, size: usize) -> bool {
        let p = &self.plain[size];
        p.late.rounds >= Self::LATE && self.figure(p).is_some_and(|(time, _)| p.late.made * time > p.late.took)
    }

    /// The head is left: at a size that was tried by itself there alone, else at the size and every larger one that has not shown by its own rounds that it gains there.
    fn leave(&mut self, size: usize) {
        if self.alone(size) {
            self.own[size] = Own::Left;
        } else {
            for s in 0..LADDER.len() {
                self.own[s] = match self.own[s] {
                    _ if s <= size || !self.above || LADDER[s] <= Self::ALIKE => Own::Not,
                    // (left at a smaller size than before: that one is answered already, and so are those above it)
                    own if !self.on => {
                        if s == self.at {
                            Own::Left
                        } else {
                            own
                        }
                    }
                    Own::Kept => Own::Kept,
                    _ if self.gains(s) => Own::Kept,
                    _ => Own::Not,
                };
                self.plain[s].passed = 0;
            }
            (self.on, self.at, self.left) = (false, size, self.wait);
            self.tried = 0;
            self.wait = (2 * self.wait).min(Self::LONGEST);
        }
        (self.behind, self.spent, self.filled, self.asked) = (0.0, 0.0, 0.0, 0);
    }

    /// The time of a plain round of `users` sequences at present; None: not known.
    pub fn plain(&self, users: usize, pace: &Pace) -> Option<f32> {
        self.figure(&self.plain[Pace::size(users)]).map(|x| x.0 * pace.now)
    }

    /// The time of a size's plain round and by what share of it that may be wrong: as a trial measured it, else by the steps of the size that ran no guess and were waited for, where a trial of another
    /// size told what a plain round takes of such a step. The whole difference between the two kinds of step counts as doubt then.
    fn figure(&self, p: &Plain) -> Option<(f32, f32)> {
        match p.time > 0.0 {
            true => Some((p.time, self.varied)),
            false => (self.share > 0.0 && p.waited.1 >= Self::TIMED).then(|| (p.waited.0 * self.share, self.varied.max((1.0 - self.share).abs()))),
        }
    }

    /// Whether the head gains so much on a size's plain rounds that measuring them again would not change what is chosen: more than `CLEAR` times what their time has varied by.
    fn clear(&self, p: &Plain) -> bool {
        let counted = p.time == 0.0 || p.of >= Self::TIMED;
        // (a round of the head's holds a plain step and more: a plain step said to take longer than one was timed in another clock, and says nothing until it is timed again)
        counted
            && p.late.rounds >= Self::FIRST
            && self.figure(p).is_some_and(|(time, doubt)| time <= p.late.took && p.late.made * time / p.late.took - 1.0 > Self::CLEAR * doubt)
    }

    /// Whether a plain round of `users` sequences is to be measured now.
    pub fn trial(&self, users: usize) -> bool {
        let p = &self.plain[Pace::size(users)];
        let after = match p.trials {
            0 => Self::FIRST,
            n => Self::AGAIN.min(Self::SECOND << (2 * (n - 1)).min(5)),
        };
        self.on(users) && (self.asked > 0 || p.since >= after && !self.clear(p))
    }

    /// A step of `users` sequences that ran no guess and was launched once the one before it had landed took `ns` until its own: a trial's first, or one in which no sequence had a guess.
    pub fn saw_waited(&mut self, users: usize, ns: u64, pace: &Pace) {
        let p = &mut self.plain[Pace::size(users)];
        let ((t, n), ns) = (&mut p.waited, ns as f32 / pace.now);
        if p.since > 0 || p.time == 0.0 {
            p.first = ns;
        }
        *n = (*n + 1).min(Self::TIMED + 1);
        *t += (if *n > 1 { ns.min(2.0 * *t) } else { ns } - *t) / *n as f32;
    }

    /// A plain round of `users` sequences took `ns`, from the landing of the one before it to its own; `pace`: the head's rounds'. Whether the head is to be tried again from now on.
    pub fn saw_plain(&mut self, users: usize, ns: u64, pace: &mut Pace) -> bool {
        let (on, ns, p) = (self.on(users), ns as f32, &mut self.plain[Pace::size(users)]);
        // (a try of a head that was left: the plain rounds before the head's first, of sequences it does not follow, are no trial of it: they show what the clock does, as those do that run while it is left)
        if on && (p.late.rounds > 0 || p.of > 0) || p.time == 0.0 {
            if p.since > 0 || p.time == 0.0 {
                // (a time that may have been far off is replaced, and what was held against the head by it is taken back)
                let doubted = p.apart > Self::APART;
                (p.trials, p.of, p.timed, p.apart, p.again) =
                    (p.trials + 1, if doubted { 0 } else { p.of.min(1) }, (0.0, 0), 0.0, if doubted { p.again + 1 } else { 0 });
                self.varied /= 2.0;
                if doubted {
                    (self.behind, self.spent) = (0.0, 0.0);
                }
            }
            p.since = 0;
            // (a round that met something else on the machine is not a size's time)
            let t = if p.time > 0.0 { (ns / pace.now).min(2.0 * p.time) } else { ns / pace.now };
            if p.of > 0 {
                let apart = (t / p.time - 1.0).abs();
                (self.varied, p.apart) = (self.varied.max(apart), p.apart.max(apart));
            }
            p.of = (p.of + 1).min(Self::TIMED + 1);
            p.time += (t - p.time) / p.of as f32;
            p.timed = (p.timed.0 + t, p.timed.1 + 1);
            // (where the host was late to see the trial's first steps land, the rounds behind them look short, and the first by itself long: all of them together say by how much at the most)
            if p.timed.1 == Self::TIMED && p.first > 0.0 {
                let (each, all) = (p.timed.0 / Self::TIMED as f32, (p.first + p.timed.0) / (Self::TIMED + 1) as f32);
                p.apart = p.apart.max(all / each - 1.0);
            }
            if p.of >= Self::TIMED && p.waited.1 > 0 {
                self.share = p.time / p.waited.0;
            }
        } else {
            pace.at(ns / p.time);
        }
        self.asked = 0;
        self.passed(users)
    }

    /// A round of `users` sequences without the head has passed. Where guesses from the replies' own texts rode in it, this is all it says (`saw_plain` takes its time too): it had more rows than a plain
    /// round, and its time would make those out to be slower, or the clock lower, than they are. Whether the head is to be tried again from now on.
    pub fn passed(&mut self, users: usize) -> bool {
        if self.on(users) {
            return false;
        }
        self.left = self.left.saturating_sub(1);
        if self.left == 0 {
            (self.on, self.again, self.behind, self.spent, self.vain, self.filled, self.tried) = (true, true, 0.0, 0.0, 0, 0.0, 0);
            // (the time of every size it was left at is taken anew, after the first rounds)
            self.plain[self.at..].iter_mut().zip(&self.own[self.at..]).filter(|p| *p.1 != Own::Kept).for_each(|p| p.0.anew());
            return true;
        }
        let size = Pace::size(users);
        if !self.alone(size) || self.own[size] != Own::Not {
            return false;
        }
        self.plain[size].passed += 1;
        let tried = self.plain[size].passed >= Self::OWN;
        if tried {
            self.try_alone(size);
        }
        tried
    }

    /// A round of `users` sequences, `followed` of them the head's, took `ns` and made `made` tokens. Whether the head is to be left now.
    pub fn saw(&mut self, users: usize, followed: usize, ns: u64, made: usize, pace: &Pace) -> bool {
        self.saw_blocks(users, followed, ns, made, pace, Round::Kept, false)
    }

    /// `saw` of a round whose blocks were of the length that is kept or of one that is tried (`Lengths::saw`), with one left that had no try or none (`Lengths::open`). The head is weighed by the
    /// rounds of the length it keeps, and what a try loses is not held against that one. It is not left while a length may pay that had no try yet: where it falls behind these are tried first, one after the other, and
    /// for that up to `TRIES` steps may be lost in all.
    #[allow(clippy::too_many_arguments)]
    pub fn saw_blocks(&mut self, users: usize, followed: usize, ns: u64, made: usize, pace: &Pace, round: Round, open: bool) -> bool {
        let size = Pace::size(users);
        if !self.on(users) {
            // (sequences that came while fewer ran, now in a step of a size it was left at: they have it no longer, and what it loses there is not found out anew by every burst of requests)
            if !self.alone(size) || self.own[size] != Own::Not || !self.own[size..].contains(&Own::Kept) {
                return true;
            }
            // (nor do those of a larger size, where it is kept, lose it because some of them have ended: the size between is tried by itself with them)
            self.try_alone(size);
        }
        // (a head of which nothing is kept can only cost, whatever the clock says: its lengths have their tries, then it is left)
        self.vain = if made > users || self.given { 0 } else { self.vain + 1 };
        if self.vain >= if open { 2 * Self::LATE } else { Self::LATE } {
            self.leave_after(size);
            return true;
        }
        let (each, plain) = (made as f32 / users as f32, self.plain(users, pace));
        let took_steps = plain.map_or(0.0, |p| (ns as f32).min(4.0 * p) / p);
        let lost = if plain.is_some() { took_steps - each } else { 0.0 };
        let part = if lost > 0.0 { (followed as f32 / users as f32).max(Self::PART) } else { 1.0 };
        if round == Round::Kept {
            (self.trying, self.behind_trying) = (Late::default(), 0.0);
        } else if round != Round::Between {
            let gaining = self.gaining(users);
            self.plain[size].since += 1;
            self.tried += (self.on && size >= self.at) as u32;
            self.trying.add(each, ns as f32 / pace.now);
            self.behind_trying = (self.behind_trying + lost * part).max(0.0);
            self.spent += if gaining { 0.0 } else { lost };
            if round == Round::Changed {
                // (from here on the head is what that length made of it)
                (self.plain[size].late, self.behind, self.asked) = (self.trying, self.behind_trying.min(Self::MOST), 0);
            }
            if self.spent > Self::TRIES {
                self.leave(size);
                return true;
            }
            return false;
        }
        let p = &mut self.plain[size];
        p.since += 1;
        p.late.add(each, ns as f32 / pace.now);
        let (since, late, took) = (p.since, p.late.made, p.late.took * pace.now);
        let Some(plain) = plain else { return false };
        // (a size's own try, or a later one, with few of the head's sequences yet: the round is held to what it would make in the same time if every sequence gained what those few do, and what it loses for want of the others
        // is counted apart. A head whose guesses are of no use loses by either)
        let few = (self.alone(size) || self.again && size >= self.at) && (1..users).contains(&(2 * followed));
        self.behind = match few {
            true => {
                self.filled += lost;
                self.behind + took_steps - 1.0 - (made as f32 - users as f32) / followed as f32
            }
            false => self.behind + lost * part,
        }
        .max(0.0);
        self.spent = if self.behind > 0.0 { (self.spent + lost).max(0.0) } else { 0.0 };
        self.filled = self.filled.max(0.0);
        self.tried += (self.on && size >= self.at) as u32;
        if self.filled > Self::FILL {
            self.leave(size);
            return true;
        }
        if self.behind > Self::MOST / 3.0 && self.doubted(size) {
            // (at once, and where that was of no help a few times, after as many rounds as any other trial: until its rounds agree the head stays)
            let soon = self.plain[size].again < Self::AGAINS && self.asked < Self::PATIENT;
            (self.behind, self.asked) = (Self::MOST / 3.0, if soon { self.asked + 1 } else { 0 });
            return false;
        }
        if self.behind <= Self::MOST {
            self.asked = 0;
            return false;
        }
        // (the sum is behind and the rounds of late are not: that is the luck of a few rounds, which a head that gains has too)
        if late * plain > took {
            (self.behind, self.asked) = (Self::MOST, 0);
            return false;
        }
        if open && 2 * followed > users && self.spent <= Self::TRIES {
            (self.behind, self.asked) = (Self::MOST, 0);
            return false;
        }
        if since > Self::FRESH && self.asked < Self::PATIENT {
            (self.behind, self.asked) = (Self::MOST, self.asked + 1);
            return false;
        }
        self.leave_after(size);
        true
    }

    /// `leave` by the rounds of the head itself. A try that held for longer than the first wait was a good one, whatever came after it; a head whose rounds lose little each is not left for some hundreds of them,
    /// which is no such try.
    fn leave_after(&mut self, size: usize) {
        if self.tried > Self::WAIT {
            self.wait = Self::WAIT;
        }
        self.leave(size);
    }

    /// Whether the size's plain rounds are to be timed again before the head is weighed down by them: those of the last trial differed by so much that it may gain after all, for something is kept of its guesses.
    fn doubted(&self, size: usize) -> bool {
        let p = &self.plain[size];
        self.vain < Self::FRESH && p.apart > Self::APART && p.late.made * p.time * (1.0 + p.apart) > p.late.took
    }

    /// Whether the head's rounds of late at a size make more tokens than plain steps in their time.
    fn gaining(&self, users: usize) -> bool {
        let p = &self.plain[Pace::size(users)];
        self.on(users) && p.late.rounds >= Self::FIRST && self.figure(p).is_some_and(|(time, _)| p.late.made * time > p.late.took)
    }

    /// Whether the head is on its way to be left: a third of the steps it may fall behind are lost, and its rounds of late lose; or nothing was kept in some rounds in a row.
    pub fn slips(&self, users: usize) -> bool {
        self.behind > Self::MOST / 3.0 && !self.gaining(users) || self.vain >= Self::FRESH
    }

    /// The rounds' times are given by a check, which may have a head cost nothing: it is held to them alone.
    #[cfg(any(test, feature = "dev"))]
    pub fn given(&mut self) {
        self.given = true;
    }

    /// Every plain round's time as given: the head behind by it, or never.
    #[cfg(test)]
    pub fn known(ns: f32) -> HeadWorth {
        HeadWorth { plain: [Plain { time: ns, trials: 9, ..Plain::default() }; LADDER.len()], ..HeadWorth::default() }
    }
}

/// When a draft head whose guesses for a sequence each take a pass of their own makes no further one: once the next is expected to add fewer tokens in its time than the round makes without it, by the chances
/// that the head gave the guesses it has made. How many it makes is then a matter of the text at hand, not of how many were kept on average.
#[derive(Clone, Debug, Default)]
pub struct Halt {
    /// The time of a round with so many guesses, from none on.
    pub times: Vec<f32>,
    /// The chance that a guess at each place is kept where all before it are, before the head has said it.
    pub next: Vec<f32>,
    /// How far the head's chances lie from what is kept.
    pub sure: Sure,
}

impl Halt {
    /// Whether another pass is to run after the guesses of the chances `said`, those the head gave.
    pub fn goes_on(&self, said: &[f32]) -> bool {
        self.sure.goes_on(self, said)
    }

    /// The same by the chances as they are mended (`Sure::each`).
    fn pays(&self, each: &[f32]) -> bool {
        let j = each.len();
        let (Some(&now), Some(&then), Some(&next)) = (self.times.get(j), self.times.get(j + 1), self.next.get(j)) else { return false };
        let gains = Sure::gains(each);
        let made = 1.0 + gains.iter().sum::<f32>();
        let more = gains.last().unwrap_or(&1.0) * next;
        (made + more) * now > made * then
    }
}

/// How many guesses each sequence of a step has a draft head make and run in the next one, by what each is expected to add (`Kept::gains`): those that make the most tokens in the time of the step
/// and of the head's passes (`time`: by the step's rows and the most guesses of a sequence), or none where no number of them makes more than the step without. Where `room` holds fewer than that, every
/// sequence's first guess comes before any one's second, the likeliest first, and as many as still make the most.
pub fn ahead(gains: &[Vec<f32>], room: usize, time: impl Fn(usize, usize) -> f32) -> Vec<usize> {
    let n = gains.len();
    let best = |order: &[(usize, usize)]| {
        let (mut most, mut take, mut made, mut depth) = (WORTH * n as f32 / time(n, 0), 0, n as f32, 0);
        for (m, &(j, r)) in order.iter().enumerate() {
            (made, depth) = (made + gains[r][j], depth.max(j + 1));
            let rate = made / time(n + m + 1, depth);
            if rate > most {
                (most, take) = (rate, m + 1);
            }
        }
        take
    };
    let mut order: Vec<(usize, usize)> = gains.iter().enumerate().flat_map(|(r, g)| (0..g.len()).map(move |j| (j, r))).collect();
    order.sort_by(|a, b| gains[b.1][b.0].total_cmp(&gains[a.1][a.0]).then(a.cmp(b)));
    order.truncate(best(&order));
    if order.len() > room {
        order.sort_by(|a, b| a.0.cmp(&b.0).then(gains[b.1][b.0].total_cmp(&gains[a.1][a.0])).then(a.cmp(b)));
        order.truncate(room);
        order.truncate(best(&order));
    }
    let mut out = vec![0; n];
    order.iter().for_each(|&(_, r)| out[r] += 1);
    out
}

/// How much more tokens fewer guesses must make in their time than all of them for a step to have fewer (`each_all`): what a guess is worth and what its row costs are known no better than that. (By the
/// times of the steps and what is kept of each guess, one guess a sequence and three were nearer to each other than this at 16 sequences on an H100 PCIe.)
const CLEARLY: f32 = 1.1;

/// How many guesses each sequence of a step has where its GPU takes them all (`ModelStep::every_guess`): as many as the head makes for each, of at most `room` in all, but where fewer make clearly more
/// tokens (`CLEARLY`). `gains` and `time` as `ahead`'s; `known`: whether steps of so many rows ran of late (`Pace::knows`). All of them run until their time is known, and again when it no longer is. A
/// smaller step whose own time is not known counts with what `time` takes it for, which is little (`Pace::of_heads`): so it runs once now and then, and shows whether it is the better one. First how many
/// each sequence is worth, whatever the room (0: its guesses do not pay), then how many it has.
pub fn each_all(gains: &[Vec<f32>], room: usize, known: impl Fn(usize) -> bool, time: impl Fn(usize, usize) -> f32) -> (Vec<usize>, Vec<usize>) {
    let n = gains.len();
    let most: Vec<usize> = gains.iter().map(Vec::len).collect();
    let all = even(&most, room);
    let size = |runs: &[usize]| (n + runs.iter().sum::<usize>(), runs.iter().copied().max().unwrap_or(0));
    let rate = |runs: &[usize]| {
        let (rows, depth) = size(runs);
        (n as f32 + gains.iter().zip(runs).map(|(g, &k)| g[..k].iter().sum::<f32>()).sum::<f32>()) / time(rows, depth)
    };
    let fewer = ahead(gains, room, &time);
    if known(size(&all).0) && rate(&fewer) > CLEARLY * rate(&all) {
        (ahead(gains, usize::MAX, &time), fewer)
    } else {
        (most, all)
    }
}

/// The guesses each row runs of those it has (`most`), of at most `room` in all: every row's first, then every row's second, and on.
pub fn even(most: &[usize], room: usize) -> Vec<usize> {
    let mut out = vec![0; most.len()];
    let mut left = room.min(most.iter().sum());
    while left > 0 {
        for (o, _) in out.iter_mut().zip(most).filter(|(o, m)| **o < **m).take(left).collect::<Vec<_>>() {
            *o += 1;
            left -= 1;
        }
    }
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
    use crate::plan::{head_places, HEAD_GUESSES};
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

    /// A number of guesses whose first pass met something else on the machine is made again at once, and is known by the fastest of its first passes; with one pass to be known by, by that one.
    #[test]
    fn one_slow_pass_does_not_say_what_a_number_of_guesses_takes() {
        let mut p = HeadPace::default().after(3);
        (0..3).for_each(|_| p.saw(1, 1, 1500));
        p.saw(3, 1, 9000);
        assert_eq!((p.of(1, 1), p.of(3, 1)), (1500.0, 1500.0), "not known yet: no more than what fewer took");
        p.saw(3, 1, 2400);
        p.saw(3, 1, 2600);
        assert_eq!(p.of(3, 1), 2400.0);
        (0..40).for_each(|_| p.saw(3, 1, 3000));
        assert!((2900.0..3000.0).contains(&p.of(3, 1)), "and by the mean from then on");
        // (forgotten, it takes as many again)
        (0..2000).for_each(|_| p.saw(1, 1, 1500));
        p.saw(3, 1, 9000);
        assert_eq!(p.of(3, 1), 1500.0);
        let mut p = HeadPace::default();
        p.saw(3, 1, 9000);
        assert_eq!(p.of(3, 1), 9000.0);
    }

    /// The passes for a sequence go on while the next guess pays by the chances of those made, and no further than the times say: a sure first guess has a second, an unsure one none, and where a pass takes no
    /// time every one runs. A head whose chances are too high is mended by what was kept of its guesses.
    #[test]
    fn a_further_guess_is_made_where_the_ones_before_it_are_sure() {
        let halt = |pass: f32| Halt { times: (0..4).map(|k| 6.0 + pass * k as f32).collect(), next: vec![0.8, 0.7, 0.6], sure: Sure::default() };
        let h = halt(1.0);
        assert!(h.goes_on(&[]) && h.goes_on(&[0.9]) && !h.goes_on(&[0.1]));
        assert!(h.goes_on(&[0.95, 0.95]) && !h.goes_on(&[0.95, 0.2]) && !h.goes_on(&[0.99; 3]), "no more than the times are given for");
        assert!(halt(0.0).goes_on(&[0.01]) && !halt(6.0).goes_on(&[0.9]) && !halt(1.0).goes_on(&[f32::NAN]));
        let mut h = halt(1.0);
        (0..400).for_each(|_| h.sure.saw(&[0.9], 1, 0));
        assert!(!h.goes_on(&[0.9]), "none of the guesses it was as sure of was kept");
        assert!(!Halt::default().goes_on(&[]));
        let (mut own, all) = (Kept::default(), Kept::default());
        (0..50).for_each(|_| own.saw(3, 1, Kept::OWN));
        let (g, c) = (own.gains(&all, 3), own.chances(&all, 3));
        assert!((c[0] * c[1] * c[2] - g[2]).abs() < 1e-6 && c[1] < c[0], "{c:?}, {g:?}");
    }

    /// The longest suffix that occurs before wins, at its latest place; the draft is what followed, and past the context's end what it copied, with its period.
    #[test]
    fn a_known_text_is_guessed_with_every_fifth_token_another() {
        let texts = vec![vec![9, 9, 9], (10..22).collect::<Vec<u32>>()];
        let guess = |ctx: &[u32], k| known(&texts, ctx, k, 0).map(|g| g.toks);
        assert_eq!(known(&texts, &[10, 11, 12], 4, 2).map(|g| g.toks), Some(vec![13 ^ 2, 14 ^ 2, 15 ^ 2, 16 ^ 2]), "each of them wrong, where asked");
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
                    assert_eq!(got, Guess { toks, len: best, others, ..Default::default() }, "at {len}");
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
        let g = Guess { toks: vec![1, 2, 3, 4], len: 2, others: Others::None, ..Default::default() };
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
    /// the rows that cost nothing more (a step's rows are run in the sizes of `LADDER`), and never past the room.
    #[test]
    fn drafts_are_run_where_they_pay() {
        // (a row for nearly nothing: every draft worth more than the noise; and one for as much as the step it joins: none)
        let (cheap, dear) = (Pace::still(|_| 1.0), Pace::still(|rows| rows as f32));
        let gains = [vec![0.9, 0.8, 0.7], vec![], vec![0.5, 0.1], vec![0.3]];
        assert_eq!(spread(&gains, 60, &cheap), [3, 0, 2, 1]);
        assert_eq!(spread(&gains, 4, &cheap), [3, 0, 1, 0]);
        assert_eq!(spread(&gains, 0, &cheap), [0, 0, 0, 0]);
        assert_eq!(spread(&gains, 60, &dear), [0, 0, 0, 0]);
        // (three rows in a graph of four: the likeliest draft fills it, though eight rows would not pay)
        assert_eq!(spread(&[vec![0.4], vec![0.3], vec![]], 60, &dear), [1, 0, 0]);
        // (a fifth more for the next size: worth it where enough drafts are likely, not for one that is not)
        let some = Pace::still(|rows| match rows {
            1 | 2 => 1.0,
            4 => 1.1,
            _ => 1.3,
        });
        assert_eq!(spread(&[vec![0.05], vec![0.05], vec![0.05], vec![0.05]], 60, &some), [0; 4]);
        assert_eq!(spread(&[vec![0.9], vec![0.9], vec![0.05], vec![0.05]], 60, &some), [1, 1, 1, 1]);
        // (sixteen rows and room for as many drafts: eight fill a step of 24, which pays, and the other eight would need one of 32, which does not)
        let steep = Pace::still(|rows| if rows <= 16 { 1.0 } else { 1.0 + 0.05 * (rows - 22) as f32 });
        assert_eq!(spread(&vec![vec![0.3]; 16], 60, &steep).iter().sum::<usize>(), 8);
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
        // (17 to 24 rows are one size and 25 to 32 the next, as 33 to 48 and 49 to 64)
        assert_eq!((p.of(17), p.of(25), p.of(33), p.of(49)), (p.of(24), p.of(32), p.of(48), p.of(64)));
        assert!(p.of(24) < p.of(25) && p.of(48) < p.of(49));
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

    /// A step of 65 to 112 rows has a time of its own where there are graphs of such steps, and that of 128 where there are none: there no such size is ever taken for the cheaper one, whichever of them was seen.
    #[test]
    fn the_sizes_between_64_and_128_rows_have_their_own_times_only_where_they_are_run() {
        let run = |none: bool| {
            let mut p = Pace::of_heads().between_to(if none { 0 } else { 176 });
            for i in 0..100 {
                p.saw(128, 1500);
                let (rows, ns) = if i % 10 == 0 { (90, 1200) } else { (64, 1000) };
                p.saw(rows, if rows == 90 && none { 1500 } else { ns });
            }
            [64, 81, 96, 128, 129].map(|rows| p.of(rows))
        };
        let (own, padded) = (run(false), run(true));
        assert!(own[1] == own[2] && own[2] < 0.9 * own[3] && own[1] > 1.1 * own[0], "{own:?}");
        assert!(padded[1] == padded[3] && padded[2] == padded[3] && padded[3] < padded[4], "{padded:?}");
        // (a number of sequences has the sizes it had, whatever the steps have)
        assert_eq!([64, 65, 80, 96, 112, 128, 129].map(|n| LADDER[Pace::size(n)]), [64, 128, 128, 128, 128, 128, 192]);
    }

    /// One of those sizes that has not run is taken for what the line between its neighbours says, where both of them ran; for cheap, as any size is, where one of them did not; and by its own time once it ran.
    #[test]
    fn a_size_between_two_that_ran_is_taken_for_the_line_between_them() {
        let mut p = Pace::of_heads();
        (0..50).for_each(|_| p.saw(128, 1600));
        assert!(p.of(96) < 0.8 * 1600.0 && !p.knows(96), "{p:?}");
        (0..50).for_each(|_| p.saw(64, 1000));
        let near = |a: f32, b: f32| (a / b - 1.0).abs() < 0.01;
        assert!([(65, 1150.0), (80, 1150.0), (96, 1300.0), (112, 1450.0)].iter().all(|&(rows, ns)| near(p.of(rows), ns)), "{p:?}");
        // (a nearer one that ran is the neighbour from then on)
        (0..50).for_each(|_| p.saw(96, 1100));
        assert!(near(p.of(96), 1100.0) && near(p.of(80), 1050.0) && near(p.of(112), 1350.0), "{p:?}");
        // (no other size is: 48 rows are taken for what they were, by the size seen the most)
        (0..50).for_each(|_| p.saw(32, 900));
        assert!(!near(p.of(48), 950.0), "{p:?}");
    }

    /// Thirty-two sequences whose guesses are worth less and less settle on a size that makes as many tokens in its time as the best one, from a start that knows no time: all 128 rows where a step's time hardly goes with its
    /// rows, one of the sizes between where it does and the GPU has them, and none past 64 where a row is dear or a step past 64 takes twice the time. The sizes that do not pay are run seldom.
    #[test]
    fn many_sequences_settle_on_the_size_that_makes_the_most_tokens() {
        let gains: Vec<Vec<f32>> = (0..32).map(|r| [0.95, 0.75, 0.5].map(|g| g * (1.0 - 0.02 * (r % 16) as f32)).to_vec()).collect();
        let mut sorted: Vec<f32> = gains.iter().flatten().copied().collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let made = |n: usize| 32.0 + sorted[..n - 32].iter().sum::<f32>();
        // (what a row takes, and how many times as long a step past 64 rows is)
        let costs = [(0.002, 1.0), (0.008, 1.0), (0.012, 1.0), (0.016, 1.0), (0.02, 1.0), (0.03, 1.0), (0.05, 1.0), (0.002, 1.25), (0.004, 2.0)];
        for none in [false, true] {
            let mut settled = Vec::new();
            for (row, past) in costs {
                let time = |size: usize| (1.0 + row * size as f32) * if size > 64 { past } else { 1.0 };
                let (mut pace, mut ran, mut tokens, mut spent) = (Pace::of_heads().between_to(if none { 0 } else { 176 }), [0usize; LADDER.len()], 0.0, 0.0);
                for i in 0..1500 {
                    let rows = 32 + ahead(&gains, 96, |rows, _| pace.of(rows)).iter().sum::<usize>();
                    let size = pace.run_in(rows);
                    if i >= 200 {
                        (ran[size], tokens, spent) = (ran[size] + 1, tokens + made(rows), spent + time(LADDER[size]));
                    }
                    pace.saw(rows, (time(LADDER[size]) * 6e6) as u64);
                }
                let sizes = [32, 48, 64, 80, 96, 112, 128].into_iter().filter(|n| !(none && BETWEEN.contains(n)));
                let best = sizes.map(|n| made(n) / time(n)).fold(0.0, f32::max);
                assert!(tokens / spent > 0.99 * best, "{row} a row, {past} past 64, padded {none}: {} of {best}, {ran:?}", tokens / spent);
                settled.push(LADDER[(0..LADDER.len()).max_by_key(|&s| ran[s]).expect("sizes")]);
            }
            assert!(settled[0] == 128 && settled[6] <= 64 && settled[7] > 64 && settled[8] <= 64, "padded {none}: {settled:?}");
            assert!(none || settled[2..5].iter().all(|n| BETWEEN.contains(n)), "{settled:?}");
        }
    }

    /// Thirty-two sequences with up to six guesses each, on a GPU whose steps take 1 and 0.006 more a row up to 176 rows, and past them half as much again: they settle on one of the sizes from 144 to 176 where the GPU has
    /// graphs of them, and make as many tokens in the time as the best size does; where a step of 129 rows and more is padded to 192, they stay at 128 or below.
    #[test]
    fn more_than_128_rows_pay_where_they_are_not_padded_to_192() {
        let gains: Vec<Vec<f32>> = (0..32).map(|r| [0.95, 0.9, 0.85, 0.75, 0.6, 0.4].map(|g| g * (1.0 - 0.01 * (r % 16) as f32)).to_vec()).collect();
        let mut sorted: Vec<f32> = gains.iter().flatten().copied().collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let made = |n: usize| 32.0 + sorted[..n - 32].iter().sum::<f32>();
        let time = |size: usize| (1.0 + 0.006 * size as f32) * if size > 176 { 1.5 } else { 1.0 };
        for (between, past) in [(176, true), (128, false), (0, false)] {
            let (mut pace, mut ran, mut tokens, mut spent) = (Pace::of_heads().between_to(between), [0usize; LADDER.len()], 0.0, 0.0);
            for i in 0..2000 {
                let rows = 32 + ahead(&gains, 192, |rows, _| pace.of(rows)).iter().sum::<usize>();
                let size = pace.run_in(rows);
                if i >= 200 {
                    (ran[size], tokens, spent) = (ran[size] + 1, tokens + made(rows), spent + time(LADDER[size]));
                }
                pace.saw(rows, (time(LADDER[size]) * 6e6) as u64);
            }
            let best = (32..=192).map(|n| made(n) / time(LADDER[pace.run_in(n)])).fold(0.0, f32::max);
            assert!(tokens / spent > 0.98 * best, "to {between}: {} of {best}, {ran:?}", tokens / spent);
            let settled = LADDER[(0..LADDER.len()).max_by_key(|&s| ran[s]).expect("sizes")];
            assert_eq!((settled > 128, settled > 176), (past, false), "to {between}: {settled}, {ran:?}");
        }
    }

    /// With a draft head's guesses a size past 64 rows that has not run is taken for half of what a row added between the two sizes below it that did, for cheap where only one did, and for its own time once it ran. The guesses from the
    /// replies' own texts go by times that are kept for fewer steps, and take it for what they did.
    #[test]
    fn a_larger_size_is_taken_for_what_the_gpus_own_rows_cost() {
        let near = |a: f32, b: f32| (a / b - 1.0).abs() < 0.01;
        for (more, want) in [(1200, 1400.0), (2000, 3000.0), (900, 900.0)] {
            let mut p = Pace::of_heads().between_to(0);
            (0..50).for_each(|_| p.saw(32, 1000));
            let one = p.of(128);
            assert!(one > 1000.0 && one < 1.5 * 1000.0, "{one}");
            (0..50).for_each(|_| p.saw(64, more));
            assert!(near(p.of(128) / p.now, want), "{more}: {} of {want}, {p:?}", p.of(128));
            (0..50).for_each(|_| p.saw(128, 2500));
            assert!(near(p.of(128) / p.now, 2500.0) && p.knows(128), "{p:?}");
        }
        // (one of no more than 64 rows for what it was, with a head too)
        let mut p = Pace::of_heads();
        [16, 32].into_iter().for_each(|rows| (0..50).for_each(|_| p.saw(rows, 1000)));
        assert!(near(p.of(64) / p.now, 1000.0 * (1.0 + Pace::ROW * 64.0) / (1.0 + Pace::ROW * 32.0)), "{p:?}");
        let mut p = Pace::default().between_to(0);
        (0..50).for_each(|_| p.saw(64, 1000));
        assert!(near(p.of(128), 1000.0 * (1.0 + Pace::ROW * 128.0) / (1.0 + Pace::ROW * 64.0)), "{p:?}");
    }

    /// A draft head's guesses are made where the step and the head's passes make more tokens in their time: none where rows are dear or the head's time is more than they add; as deep as the later
    /// ones are still likely; and where the room is short, every sequence's first before a second, whatever the second is worth.
    #[test]
    fn a_heads_guesses_are_as_many_as_pay() {
        let gains = vec![vec![0.9, 0.8, 0.7], vec![0.8, 0.6, 0.4], vec![0.3, 0.1, 0.05], vec![0.02, 0.0, 0.0]];
        let cheap = |rows: usize, depth: usize| 1.0 + 0.02 * rows as f32 + 0.04 * depth as f32;
        assert_eq!(ahead(&gains, 60, cheap), [3, 3, 1, 0]);
        assert_eq!(ahead(&gains, 60, |rows, _| rows as f32), [0; 4]);
        // (the same guesses beside a head whose pass is most of a step)
        assert_eq!(ahead(&gains, 60, |rows, depth| 1.0 + 0.02 * rows as f32 + 0.8 * depth as f32), [0; 4]);
        assert_eq!(ahead(&gains, 3, cheap), [1, 1, 1, 0]);
        assert_eq!(ahead(&gains, 4, cheap), [2, 1, 1, 0]);
        assert_eq!((ahead(&gains, 0, cheap), ahead(&[], 9, cheap)), (vec![0; 4], vec![]));
        // (sixteen sequences whose steps are padded to 24, 32 and 48 rows: a first guess each fills 32, and a second each would need 48, which costs more than it adds)
        let ladder = |rows: usize, _: usize| match rows {
            0..=16 => 1.0,
            17..=24 => 1.15,
            25..=32 => 1.25,
            _ => 2.0,
        };
        assert_eq!(ahead(&vec![vec![0.8, 0.5]; 16], 48, ladder), [1; 16]);
    }

    /// Where a GPU takes every guess, each sequence has all its head makes, as many of them as there is room for and as evenly; fewer only where the time of all is known and fewer make clearly more
    /// tokens. A sequence that has none for want of room is not said to be worth none.
    #[test]
    fn every_sequence_has_all_its_guesses_unless_fewer_make_clearly_more() {
        let gains = vec![vec![0.7, 0.45, 0.3]; 16];
        // (each further 16 rows as long as the first: a step without guesses makes the most, once a step of all was timed)
        let dear = |rows: usize, _: usize| rows as f32;
        assert_eq!(ahead(&gains, 48, dear), [0; 16]);
        assert_eq!(each_all(&gains, 48, |rows| rows < 64, dear), (vec![3; 16], vec![3; 16]));
        assert_eq!(each_all(&gains, 48, |rows| rows == 64, dear), (vec![0; 16], vec![0; 16]));
        // (one each in half the time of all)
        let half = |rows: usize, _: usize| if rows <= 32 { 1.0 } else { 2.0 };
        assert_eq!(each_all(&gains, 48, |_| true, half), (vec![1; 16], vec![1; 16]));
        // (a twentieth more is not clearly more: 1.7 tokens in 1.0, and 2.45 in 1.5)
        let near = |rows: usize, _: usize| if rows <= 32 { 1.0 } else { 1.5 };
        assert_eq!((ahead(&gains, 48, near), each_all(&gains, 48, |_| true, near).1), (vec![1; 16], vec![3; 16]));
        // (128 rows of 32 sequences; and room for 20 guesses: every one's first, then four seconds)
        let many = vec![vec![0.7, 0.45, 0.3]; 32];
        assert_eq!(each_all(&many, 96, |_| true, near).1, [3; 32]);
        let few = each_all(&gains, 20, |_| false, near);
        assert_eq!((few.0, few.1.iter().sum::<usize>(), few.1[0], few.1[15]), (vec![3; 16], 20, 2, 1));
        assert_eq!(each_all(&gains, 0, |_| true, near), (vec![3; 16], vec![0; 16]));
        // (a reply that is nearly at its end has fewer, or none)
        assert_eq!(each_all(&[vec![0.7, 0.45, 0.3], vec![0.7], vec![]], 9, |_| false, near).1, [3, 1, 0]);
    }

    /// The choice settles by the steps it runs, from a start that knows no time: 32 sequences have all three guesses where one each takes three quarters of that time, and one each where it takes half, as
    /// where a GPU's products of 65 rows and more are slow. Neither is held for good: a time of long ago is no longer known, and the steps of that size run again.
    #[test]
    fn the_choice_of_all_guesses_or_fewer_settles_by_the_steps_that_run() {
        let gains = vec![vec![0.7, 0.45, 0.3]; 32];
        let mut pace = Pace::of_heads();
        let mut run = |steps: usize, one: f32| {
            let mut full = 0;
            for _ in 0..steps {
                let asks = each_all(&gains, 96, |rows| pace.knows(rows), |rows, _| pace.of(rows)).1;
                let rows = 32 + asks.iter().sum::<usize>();
                full += (rows == 128) as usize;
                // (a step of no guesses in nearly the time of one each)
                let time = if rows > 64 { 1.0 } else { one * (0.8 + 0.2 * (rows - 32) as f32 / 32.0) };
                pace.saw(rows, (time * 20e6) as u64);
            }
            full as f32 / steps as f32
        };
        let (first, _, slow, _, again) = (run(600, 0.75), run(600, 0.5), run(600, 0.5), run(2500, 0.75), run(600, 0.75));
        assert!(first > 0.9 && slow < 0.1 && again > 0.9, "{first} {slow} {again}");
    }

    /// What a head's guesses are worth: the start's word until some were seen, then every sequence's, then the sequence's own; a guess after one not kept says nothing.
    #[test]
    fn a_heads_guesses_are_worth_what_was_kept() {
        let (mut own, mut all) = (Kept::default(), Kept::default());
        assert_eq!(own.gains(&all, 2), [0.7, 0.7 * 0.7]);
        for _ in 0..400 {
            all.saw(2, 1, Kept::ALL);
        }
        let g = own.gains(&all, 3);
        assert!(g[0] > 0.98 && g[1] < 0.03 && g[2] < 0.03, "{g:?}");
        for _ in 0..200 {
            own.saw(2, 0, Kept::OWN);
        }
        assert!(own.gains(&all, 1)[0] < 0.25, "{own:?}");
        let mut p = HeadPace::default();
        assert_eq!((p.of(0, 1), p.of(3, 1)), (0.0, 0.0));
        // (what guesses take that did not run is what fewer took, until they ran)
        (0..50).for_each(|_| p.saw(1, 1, 40));
        assert_eq!([0, 1, 2, 3].map(|d| p.of(d, 1).round()), [0.0, 40.0, 40.0, 40.0]);
        p.saw(3, 1, 90);
        assert_eq!([1, 2, 3].map(|d| p.of(d, 1).round()), [40.0, 40.0, 90.0]);
        // (more sequences take no less, and say nothing of fewer)
        p.saw(3, 32, 300);
        assert_eq!([1, 16, 32].map(|n| p.of(3, n).round()), [90.0, 90.0, 300.0]);
        // (a time of long ago is known no longer)
        (0..300).for_each(|_| p.saw(1, 1, 40));
        assert_eq!([1, 32].map(|n| p.of(3, n).round()), [40.0, 40.0]);
        // (one pass for all the guesses of a sequence takes the time of any that guessed)
        let mut one = HeadPace::by_passes(true, &[]);
        one.saw(9, 4, 70);
        assert_eq!([15, 3, 0].map(|d| one.of(d, 4)), [70.0, 70.0, 0.0]);
    }

    /// The chances a head gives its guesses are taken as they are until some were checked, and mended by what is kept of them; and what a head's guesses are worth by their places is not what the ones
    /// that ran were worth, where those were chosen for being sure.
    #[test]
    fn a_heads_chances_are_held_to_what_is_kept() {
        let mut s = Sure::default();
        assert_eq!(s.each(&[0.9, 0.5, f32::NAN]), [0.9, 0.5, 0.0]);
        (0..2000).for_each(|i| s.saw(&[0.9, 0.9], 2, i % 2));
        let each = s.each(&[0.9, 0.9, 0.9]);
        assert!((each[0] - 0.5).abs() < 0.05 && each[1] < 0.1 && each[2] == 0.9, "{each:?}");
        assert_eq!(Sure::gains(&[0.5, 0.5, 1.0]), [0.5, 0.25, 0.25]);
        // (and one that was no number stays in no sum)
        let mut odd = Sure::default();
        odd.saw(&[f32::NAN], 1, 1);
        assert_eq!(odd.each(&[0.5]), [0.5]);
        // (a head whose every chance is far too low is believed once enough of its guesses were seen kept)
        let mut low = Sure::default();
        (0..400).for_each(|i| low.saw(&[0.002], 1, i % 2));
        let p = low.each(&[0.002])[0];
        assert!((p - 0.5).abs() < 0.05, "{p}");
        // (every second guess is kept nine times in ten and the others one time in ten, and the sure ones alone run)
        let (mut ran, mut all) = (Kept::default(), Kept::default());
        for i in 0..4000 {
            let p = [0.9, 0.1][i % 2];
            let run = (p > 0.5) as usize;
            let kept = run * ((i / 2) % 10 != 0) as usize;
            ran.saw(run, kept, Kept::ALL);
            all.saw_some(run, kept, &[p], Kept::ALL);
        }
        let [ran, all] = [ran, all].map(|k| k.gains(&k, 1)[0]);
        assert!((ran - 0.9).abs() < 0.03 && (all - 0.5).abs() < 0.03, "{ran} {all}");
    }

    /// Two models' recorded runs: the time in ms of a step by its rows (the head's first pass queued behind it), of a step without the head, of a pass of the head after its first, and how often a guess was
    /// kept of the steps that kept those before it; `read`: a round whose rows the head reads and guesses nothing from, in the time of one without the head.
    /// Steps of 64 rows were not recorded: they are given as much more than 48 as those take more than 32.
    struct Recorded {
        guessed: [(usize, f32); 8],
        plain: [(usize, f32); 4],
        read: f32,
        second: f32,
        kept: [f32; 3],
        /// The most rows of a step with guesses.
        rows: usize,
    }

    const RECORDED: [Recorded; 2] = [
        // (a dense model of 27B at four bits)
        Recorded {
            guessed: [(2, 24.35), (4, 24.8), (8, 26.3), (16, 29.0), (24, 33.2), (32, 38.5), (48, 44.6), (64, 50.7)],
            plain: [(1, 22.1), (4, 24.0), (8, 25.7), (16, 30.0)],
            read: 1.02,
            second: 1.5,
            kept: [0.791, 0.712, 0.72],
            rows: 48,
        },
        // (a mixture of experts of 30B at four bits)
        Recorded {
            guessed: [(2, 5.61), (4, 6.89), (8, 9.24), (16, 11.8), (24, 14.2), (32, 15.2), (48, 20.2), (64, 25.2)],
            plain: [(1, 4.25), (4, 6.54), (8, 8.24), (16, 10.19)],
            read: 1.18,
            second: 0.8,
            kept: [0.753, 0.716, 0.70],
            rows: 64,
        },
    ];

    /// The guesses a step of `users` sequences takes: `head_places`, in steps of up to the model's `rows`.
    fn places(m: &Recorded, users: usize) -> usize {
        head_places(users, m.rows, HEAD_GUESSES)
    }

    /// The tokens a ms of `rounds` rounds of `users` users as `m` was recorded, the first guess of a sequence kept `kept` as often as recorded: with `fixed` guesses each or, with none, as the scheduler
    /// runs a draft head (at most `HEAD_GUESSES` guesses, no more in all than `places`), from what it has seen so far as `Sched::heads_ask` and `Sched::weigh` do. A user's reply is of 256 tokens and the next one's follows it; the first ones end
    /// at different times.
    /// `host`: the ms the host takes between a step's landing and the next one's launch, which a plain step launched ahead hides where that pays (`Ahead::pays`) and a round of the head's does not.
    /// `clock`: the GPU's clock falls under load as recorded of the second model: every 3 seconds a pause, after which a step takes two thirds of its time, and all of it 0.3 seconds later.
    fn rate(m: &Recorded, users: usize, fixed: Option<usize>, kept: f32, tokens: usize, (clock, host): (bool, f32), seed: u64) -> f32 {
        struct User {
            own: Kept,
            left: usize,
            followed: bool,
        }
        let mut state = seed;
        // (splitmix64)
        let mut chance = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
        };
        let took = |t: &[(usize, f32)], rows: usize| t.iter().find(|x| rows <= x.0).expect("a recorded size").1;
        let (mut pace, mut heads, mut all, mut worth) = (Pace::of_heads(), HeadPace::default(), Kept::default(), HeadWorth::default());
        let mut of: Vec<User> = (0..users).map(|k| User { own: Kept::default(), left: 256 - 200 * k / users, followed: true }).collect();
        let (mut made, mut spent, mut trial) = (0, 0.0, 0);
        while made < tokens * users {
            let since: f32 = spent % 3000.0;
            let noise = (0.98 + 0.04 * chance()) * if clock { (0.66 + (since - 130.0).max(0.0) / 500.0).min(1.0) } else { 1.0 };
            let plain = took(&m.plain, users);
            // (plain steps, launched ahead: no head at all, one that follows no one, or a trial of it)
            if fixed == Some(0) || fixed.is_none() && (trial > 0 || of.iter().all(|u| !u.followed)) {
                // (a trial's first step was not launched ahead)
                let waited = fixed.is_none() && trial == HeadWorth::TRIAL;
                let ns = plain * noise * if waited { m.read } else { 1.0 };
                spent += if waited || 32.0 * host < plain { ns + host } else { ns.max(host) };
                made += users;
                of.iter_mut().for_each(|u| u.left = u.left.saturating_sub(1));
                if waited {
                    worth.saw_waited(users, (ns * 1e6) as u64, &pace);
                } else if fixed.is_none() && worth.saw_plain(users, (if 32.0 * host < plain { ns + host } else { ns.max(host) } * 1e6) as u64, &mut pace) {
                    all = Kept::default();
                }
                trial = trial.saturating_sub(1);
            } else {
                let asks = match fixed {
                    Some(k) => vec![k; users],
                    None => {
                        let gains: Vec<Vec<f32>> = of.iter().map(|u| u.own.gains(&all, if u.followed { HEAD_GUESSES } else { 0 })).collect();
                        ahead(&gains, places(m, users), |rows, depth| heads.host() + pace.of(rows) + heads.of(depth, users))
                    }
                };
                let (rows, depth) = (users + asks.iter().sum::<usize>(), asks.iter().copied().max().unwrap_or(0));
                // (a step whose rows the head only reads waits for the host and the head as one with guesses does)
                let step = took(&m.guessed, rows).max(plain * m.read) * noise;
                let pass = (0.04 + m.second * depth.saturating_sub(1) as f32) * noise;
                let mut round = 0;
                for (u, &k) in of.iter_mut().zip(&asks) {
                    let n = (0..k).take_while(|&j| chance() < if j == 0 { kept } else { m.kept[j] }).count();
                    round += 1 + n;
                    u.left = u.left.saturating_sub(1 + n);
                    if k > 0 {
                        u.own.saw(k, n, Kept::OWN);
                        all.saw(k, n, Kept::ALL);
                    }
                }
                pace.saw(rows, (step * 1e6) as u64);
                heads.saw(depth, users, (pass * 1e6) as u64);
                heads.waited((host * 1e6) as u64);
                spent += step + pass + host;
                made += round;
                if fixed.is_none() {
                    if rows == users {
                        worth.saw_waited(users, (step * 1e6) as u64, &pace);
                    }
                    let followed = of.iter().filter(|u| u.followed).count();
                    if worth.saw(users, followed, ((step + pass + host) * 1e6) as u64, round, &pace) {
                        of.iter_mut().for_each(|u| u.followed = false);
                    } else if worth.trial(users) {
                        trial = HeadWorth::TRIAL;
                    }
                }
            }
            of.iter_mut().filter(|u| u.left == 0).for_each(|u| *u = User { own: Kept::default(), left: 256, followed: worth.on(users) });
        }
        made as f32 / spent
    }

    /// The mean of `rate` over `runs` runs of `tokens` tokens a user.
    fn mean_rate(m: &Recorded, users: usize, fixed: Option<usize>, kept: f32, (tokens, runs): (usize, u64), meets: (bool, f32)) -> f32 {
        (0..runs).map(|s| rate(m, users, fixed, kept, tokens, meets, 1 + 977 * s)).sum::<f32>() / runs as f32
    }

    /// As many guesses as pay are never more than two parts in a hundred behind the best number of guesses for every sequence that the places hold (`places`), chosen beforehand: on the recorded
    /// keep rates and times of two models at 1, 4, 8 and 16 sequences, the steps in which the choice is learnt, and those that time a plain step, among them, with the GPU's clock steady and with one that falls under load.
    #[test]
    fn as_many_guesses_as_pay_are_as_good_as_the_best_number_known_beforehand() {
        let mut bad = Vec::new();
        for (i, m) in RECORDED.iter().enumerate() {
            for (users, clock) in [1, 4, 8, 16].into_iter().flat_map(|u| [(u, false), (u, true)]) {
                let mean = |fixed: Option<usize>| mean_rate(m, users, fixed, m.kept[0], (1200, 192 / users as u64), (clock, 0.0));
                let known: Vec<f32> = (0..=HEAD_GUESSES).filter(|k| k * users <= places(m, users)).map(|k| mean(Some(k))).collect();
                let (best, own) = (known.iter().copied().fold(0.0, f32::max), mean(None));
                println!("model {i}, {users} users, a falling clock {clock}: {:.3} of the best of {known:?}", own / best);
                if own < 0.98 * best {
                    bad.push((i, users, clock, own / best));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// The first replies after a start, in which the choice is learnt and a plain step timed: no more than five parts in a hundred behind the best number of guesses known beforehand in their first 128 tokens,
    /// and two in their first 512.
    #[test]
    fn the_first_replies_lose_little_to_the_steps_that_time_plain_ones() {
        let mut bad = Vec::new();
        for (i, m) in RECORDED.iter().enumerate() {
            for (users, (tokens, least)) in [1, 4, 8, 16].into_iter().flat_map(|u| [(u, (128, 0.95)), (u, (512, 0.98))]) {
                let mean = |fixed: Option<usize>| mean_rate(m, users, fixed, m.kept[0], (tokens, 400), (false, 0.0));
                let best = (0..=HEAD_GUESSES).filter(|k| k * users <= places(m, users)).map(|k| mean(Some(k))).fold(0.0, f32::max);
                let own = mean(None) / best;
                println!("model {i}, {users} users, the first {tokens} tokens: {own:.3} of the best");
                if own < least {
                    bad.push((i, users, tokens, own));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// Plain steps are timed among the head's rounds only while their time could change what is chosen: not where the head gains more than three times what that time has varied by, again once it gains no
    /// more than that, and not for a size whose steps without a guess said what a plain one takes there.
    #[test]
    fn plain_steps_are_timed_again_only_where_the_gain_is_not_clear() {
        let (mut w, mut p) = (HeadWorth::default(), Pace::of_heads());
        // (`n` rounds of eight sequences, `made` tokens in each, with the trials asked for: a plain round takes 1000, four parts in a hundred more or less at every other one, and 1100 where it is waited for)
        let run = |w: &mut HeadWorth, p: &mut Pace, users: usize, n: usize, made: usize| {
            (0..n)
                .filter(|_| {
                    p.saw(2 * users, 1200);
                    assert!(!w.saw(users, users, 1200, made, p));
                    let trial = w.trial(users);
                    if trial {
                        w.saw_waited(users, 1100, p);
                        [1000, 1040, 960].into_iter().for_each(|ns| assert!(!w.saw_plain(users, ns, p)));
                    }
                    trial
                })
                .count()
        };
        // (15 tokens in the time of 9.6: the one trial at the start is enough)
        assert_eq!(run(&mut w, &mut p, 8, 10_000, 15), 1);
        // (10 in that time are four parts in a hundred more: the trials come again, each after a longer while)
        let narrow = run(&mut w, &mut p, 8, 10_000, 10);
        assert!((4..=10).contains(&narrow), "{narrow} trials");
        assert_eq!(run(&mut w, &mut p, 8, 10_000, 15), 0);
        // (another size: its own trial where nothing is known of it, none where three steps ran no guess)
        assert_eq!(run(&mut w, &mut p, 4, 1000, 8), 1);
        (0..3).for_each(|_| w.saw_waited(16, 1100, &p));
        assert_eq!(run(&mut w, &mut p, 16, 1000, 32), 0);
        assert!(w.plain(16, &p).is_some_and(|t| (t / w.plain(8, &p).unwrap() - 1.0).abs() < 0.02), "{:?} against {:?}", w.plain(16, &p), w.plain(8, &p));
    }

    /// Room for more guesses than pay costs next to nothing: 16 users of the model with experts make the most tokens with one guess each, and with rows for three each, whose numbers have to be tried to
    /// know it, the tokens a ms are within one part in two hundred of those with rows for one each.
    #[test]
    fn room_for_more_guesses_than_pay_costs_next_to_nothing() {
        let (all, users) = (&RECORDED[1], 16);
        // (the rows of a step that give so many users one guess each)
        let rows = (1..=64).find(|&r| head_places(users, r, HEAD_GUESSES) == users).unwrap();
        let one = &Recorded { rows, ..RECORDED[1] };
        assert_eq!((places(all, users), places(one, users)), (3 * users, users));
        for (clock, host) in [(false, 0.0), (true, 0.0), (false, 1.0)] {
            let mean = |m: &Recorded, fixed: Option<usize>| mean_rate(m, users, fixed, m.kept[0], (3000, 48), (clock, host));
            let known: Vec<f32> = (0..=HEAD_GUESSES).map(|k| mean(all, Some(k))).collect();
            let (more, few) = (mean(all, None), mean(one, None));
            println!("a falling clock {clock}, {host} ms of the host: {known:?} with none to three each; as many as pay: {more} with rows for three each, {few} for one: {:.4}", more / few);
            assert!(known.iter().all(|&x| x <= known[1]), "one guess each is the best number: {known:?}");
            assert!(more >= 0.995 * few, "{more} with rows for three guesses each, {few} for one");
        }
    }

    /// A draft head costs next to nothing where its guesses are of no use: with a first guess kept 0, 20, 40 or 60 times in a hundred, replies of 10,000 tokens in all come no more than one part in a
    /// hundred slower, and the first 2,400 of them, in which the head is tried twice, no more than one and a half, than with plain steps launched ahead of each other, as recorded of the same two models with no head, for 1, 4, 8 and 16 users, with the GPU's clock steady and with one that falls under load.
    #[test]
    fn a_draft_head_that_guesses_badly_costs_no_more_than_one_part_in_a_hundred() {
        let mut bad = Vec::new();
        for (i, m) in RECORDED.iter().enumerate() {
            for (users, clock) in [1, 4, 8, 16].into_iter().flat_map(|u| [(u, false), (u, true)]) {
                for (kept, (tokens, least)) in [0.0, 0.2, 0.4, 0.6].into_iter().flat_map(|k| [(k, (2400, 0.985)), (k, (10_000, 0.99))]) {
                    let mean = |fixed: Option<usize>| mean_rate(m, users, fixed, kept, (tokens, 96 / users as u64), (clock, 0.0));
                    let (plain, own) = (mean(Some(0)), mean(None));
                    println!(
                        "model {i}, {users} users, {kept} kept, {tokens} tokens, a falling clock {clock}: {:.3} of the plain steps' tokens a ms",
                        own / plain
                    );
                    if own < least * plain {
                        bad.push((i, users, kept, tokens, clock, own / plain));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// A host that takes long between two steps takes no draft head away that gains, nor its guesses: where it takes 0, 0.3 and 1 ms, as many guesses as pay are no more than two parts in a hundred
    /// behind the best number known beforehand, on the recorded times and keep rates, and for one user of the dense model with a first guess kept one time in four, whose rounds make now one token and now four.
    #[test]
    fn a_slow_host_takes_no_draft_head_away_that_gains() {
        let mut bad = Vec::new();
        let cases = RECORDED.iter().enumerate().flat_map(|(i, m)| [1, 4, 8, 16].map(|u| (i, u, m.kept[0]))).chain([(0, 1, 0.25)]);
        for (i, users, kept) in cases {
            for host in [0.0, 0.3, 1.0] {
                let m = &RECORDED[i];
                let mean = |fixed: Option<usize>| mean_rate(m, users, fixed, kept, (1200, 480 / users as u64), (false, host));
                let best = (0..=HEAD_GUESSES).filter(|k| k * users <= places(m, users)).map(|k| mean(Some(k))).fold(0.0, f32::max);
                let own = mean(None) / best;
                println!("model {i}, {users} users, {kept} kept, the host {host} ms: {own:.3} of the best");
                if own < 0.98 {
                    bad.push((i, users, kept, host, own));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// A plain step's time that was taken in another clock of the GPU is taken again: one said to be longer than a round of the head's, which holds a plain step and more, however clear the gain by it is.
    #[test]
    fn a_plain_step_longer_than_a_round_that_holds_one_is_timed_again() {
        let (mut w, mut p) = (HeadWorth::default(), Pace::of_heads());
        (0..HeadWorth::TIMED).for_each(|_| assert!(!w.saw_plain(1, 1000, &mut p)));
        // (a guess is kept now and then: a head of which nothing is kept is left whatever its rounds take)
        let asked = (0..HeadWorth::AGAIN).find(|n| w.saw(1, 1, 800, 1 + (n % 48 == 47) as usize, &p) || w.trial(1));
        assert!(asked.is_some_and(|n| n <= HeadWorth::SECOND) && w.on(1), "{asked:?}");
        // (a round of two tokens in a time that holds a plain step: that gain is clear, and nothing is timed)
        let mut w = HeadWorth::default();
        (0..HeadWorth::TIMED).for_each(|_| assert!(!w.saw_plain(1, 1000, &mut p)));
        assert!((0..HeadWorth::AGAIN).all(|_| !w.saw(1, 1, 1100, 2, &p) && !w.trial(1)));
    }

    /// A try of a head that was left has its first trial after its first rounds, however many plain rounds ran before them for sequences that it does not follow.
    #[test]
    fn plain_rounds_before_a_try_are_no_trial_of_it() {
        let (mut w, mut p) = (HeadWorth::default(), Pace::of_heads());
        (0..HeadWorth::TIMED).for_each(|_| assert!(!w.saw_plain(4, 1000, &mut p)));
        assert!((0..1000).any(|_| w.trial(4) && w.saw_plain(4, 1000, &mut p) || w.saw(4, 4, 2000, 4, &p)) && !w.on(4));
        assert!((0..HeadWorth::WAIT).any(|_| w.saw_plain(4, 1000, &mut p)) && w.on(4));
        (0..200).for_each(|_| assert!(!w.saw_plain(4, 1500, &mut p)));
        assert!(w.plain(4, &p).is_some_and(|t| (t - 1500.0).abs() < 1.0), "they show what the clock does: {:?}", w.plain(4, &p));
        let first = (1..100).find(|_| !w.saw(4, 4, 1600, 7, &p) && w.trial(4));
        assert_eq!(first, Some(HeadWorth::FIRST));
    }

    /// A round without the head in which guesses from the replies' own texts rode counts among those after which the head is tried again, as a plain one does, and says nothing of a plain round's time.
    #[test]
    fn a_round_with_copies_counts_and_is_not_timed() {
        let after = |copies: bool| {
            let (mut w, mut p) = (HeadWorth::default(), Pace::of_heads());
            (0..HeadWorth::TIMED).for_each(|_| assert!(!w.saw_plain(4, 1000, &mut p)));
            assert!((0..1000).any(|_| w.trial(4) && w.saw_plain(4, 1000, &mut p) || w.saw(4, 4, 2000, 4, &p)) && !w.on(4));
            // (three in four of them with copies, in half as much time again)
            let again = (1..100_000).find(|n| if copies && n % 4 > 0 { w.passed(4) } else { w.saw_plain(4, 1000, &mut p) });
            assert!(w.on(4) && !w.passed(4));
            (again, w.plain(4, &p), p.now)
        };
        assert_eq!(after(true), after(false));
        assert!(after(true).0.is_some());
    }

    /// Rounds of `users` sequences with blocks of each of three lengths, chosen by what they make (`Lengths`), as `Sched::heads_ask` and `Sched::land` go by it: the blocks of each round, and whether they were of a
    /// length that is tried. A round with blocks of `g` guesses takes `time(g)` steps, by some hundredths more or less, and a guess behind others that were kept is kept with the chance `kept(g)`.
    fn blocks(l: &mut Lengths, users: usize, rounds: usize, seed: u64, time: impl Fn(usize) -> f32, kept: impl Fn(usize) -> f32) -> Vec<(usize, bool)> {
        blocks_by(l, users, rounds, seed, time, |g, _| kept(g), true)
    }

    /// `blocks` with the chance `kept(g, j)` for the guess behind `j` that were kept. `counting`: whether the rounds say what shorter blocks would have made; else they say as much as was made, as the control, and none is
    /// ruled out by it.
    fn blocks_by(
        l: &mut Lengths,
        users: usize,
        rounds: usize,
        seed: u64,
        time: impl Fn(usize) -> f32,
        kept: impl Fn(usize, usize) -> f32,
        counting: bool,
    ) -> Vec<(usize, bool)> {
        let (pace, mut state) = (Pace::still(|_| 1e6), seed);
        // (splitmix64)
        let mut chance = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut ran = Vec::new();
        for _ in 0..rounds {
            let g = l.pick(users, users, false);
            let tried = l.sizes[Pace::size(users)].trying.is_some_and(|t| !t.rests());
            let mut counted = [0; LENGTHS];
            let made: usize = (0..users)
                .map(|_| {
                    let made = 1 + (0..g).take_while(|&j| chance() < kept(g, j)).count();
                    l.count(&mut counted, made, false);
                    made
                })
                .sum();
            let counted = if counting { counted } else { [made; LENGTHS] };
            l.saw(users, users, g, (time(g) * (0.97 + 0.06 * chance()) * 1e6) as u64, (made, counted), &pace, None);
            ran.push((g, tried));
        }
        ran
    }

    /// The length of a drafter's blocks that makes the most tokens in its time is found at every number of users, from whichever it begins with, and again after the texts have changed; and what the tries of the
    /// others lose is little.
    #[test]
    fn the_length_of_blocks_that_makes_the_most_is_found() {
        // (the times are of the shape timed for blocks of 4, 8 and 16 rows, in steps; the chances those at which the first, the second and the third length make the most)
        let rate = |g: usize, time: f32, p: f32| (0..=g).map(|j| p.powi(j as i32)).sum::<f32>() / time;
        let time = |g: usize| [1.3, 1.6, 2.2][[3, 7, 15].iter().position(|&x| x == g).unwrap()];
        for (p, want) in [(0.55, 3), (0.84, 7), (0.97, 15)] {
            let best = rate(want, time(want), p);
            assert!([3, 7, 15].iter().all(|&g| g == want || rate(g, time(g), p) < 0.93 * best), "{p}: {:?}", [3, 7, 15].map(|g| rate(g, time(g), p)));
            for users in [1, 4, 8, 16, 32] {
                let (mut wrong, mut made) = (0, 0.0);
                for (seed, first) in (0..120).zip([3, 7, 15].into_iter().cycle()) {
                    let mut l = Lengths::new(vec![3, 7, 15]);
                    l.begin(users, first);
                    let ran = blocks(&mut l, users, 3000, 977 * seed + users as u64, time, |_| p);
                    wrong += (l.kept(users) != Some(want)) as usize;
                    made += ran.iter().map(|x| rate(x.0, time(x.0), p) * time(x.0)).sum::<f32>() / ran.iter().map(|x| time(x.0)).sum::<f32>() / best / 120.0;
                }
                println!("{users} users, {p}: {wrong} of 120 ended with another length, {made:.3} of the most tokens");
                // (one user's rounds say so little that a length a tenth behind is now and then taken for the best one: in one run of twenty)
                assert!(
                    wrong <= if users == 1 { 8 } else { 4 } && made > 0.93,
                    "{users} users, {p}: {wrong} of 120 ended with another length, {made} of the most tokens"
                );
            }
        }
        // (texts of another kind: the short block's from now on, then the long one's again)
        for users in [1, 16] {
            let mut l = Lengths::new(vec![3, 7, 15]);
            for (k, (p, want)) in [(0.97, 15), (0.55, 3), (0.97, 15)].into_iter().enumerate() {
                blocks(&mut l, users, 12_000, 31 + k as u64, time, |_| p);
                assert_eq!(l.kept(users), Some(want), "{users} users, texts {k}");
            }
        }
    }

    /// One user's rounds as a server had them: how often so many guesses were kept of blocks of 3, 7 and 15, and what a round took. The blocks of 3 are an eighth behind those of 7, which the rounds of those say as well: they
    /// have the few rounds that say what their time is and hardly more, where a try had some two hundred and fifty. The length that is kept is as often the best one, and the longer one has its tries.
    #[test]
    fn a_shorter_length_that_is_counted_far_behind_has_few_rounds() {
        let had: [(f32, &[u32]); 3] = [
            (14.52, &[156, 126, 71, 92]),
            (14.87, &[821, 652, 377, 223, 119, 72, 54, 113]),
            (15.13, &[306, 237, 142, 89, 42, 28, 18, 15, 6, 6, 5, 4, 4, 6, 3, 5]),
        ];
        let at = |g: usize| [3, 7, 15].iter().position(|&x| x == g).unwrap();
        // (the chance that one more is kept behind so many)
        let on = |g: usize, j: usize| had[at(g)].1[j + 1..].iter().sum::<u32>() as f32 / had[at(g)].1[j..].iter().sum::<u32>() as f32;
        let of = |counting: bool| {
            let (mut short, mut kept, mut made, mut took) = (0, 0, 0.0, 0.0);
            for seed in 0..40 {
                let mut l = Lengths::new(vec![3, 7, 15]);
                for (g, _) in blocks_by(&mut l, 1, 3300, 977 * seed + 3, |g| had[at(g)].0 / 14.87, on, counting) {
                    short += (g == 3) as usize;
                    let all = had[at(g)].1;
                    made += 1.0 + all.iter().enumerate().map(|(k, &n)| (k as u32 * n) as f32).sum::<f32>() / all.iter().sum::<u32>() as f32;
                    took += had[at(g)].0;
                }
                kept += (l.kept(1) != Some(3)) as usize;
            }
            (short / 40, kept, made / took)
        };
        let ((short, kept, rate), (alone, _, before)) = (of(true), of(false));
        println!("of 3300 rounds {short} with blocks of 3, and {alone} without the count; {:.2}% more tokens in the same time", 100.0 * (rate / before - 1.0));
        assert!(short < 30 && alone > 150 && kept >= 39 && rate > 1.01 * before, "{short} {alone} {kept} {rate} {before}");
    }

    /// The count keeps no length from being chosen that is the better one: one a twentieth ahead of the others is kept in as many runs with the count as without it, and as soon. Nor is a length that is ruled out kept from its
    /// tries for good: once the texts are others, by which it is far ahead, its next look comes by the clock of the tries.
    #[test]
    fn a_shorter_length_that_is_better_wins_beside_the_count() {
        let at = |g: usize| [3, 7, 15].iter().position(|&x| x == g).unwrap();
        let time = |g: usize| [1.0, 1.15, 1.4][at(g)];
        for users in [1, 4, 16] {
            // (the rounds until the blocks of 3 are kept, in turns of 64; as many as `most` where they never are)
            let until = |l: &mut Lengths, seed: u64, most: u64, on: &dyn Fn(usize, usize) -> f32, counting: bool| {
                (1..most).find(|&k| {
                    blocks_by(l, users, 64, seed + 7 * k, time, on, counting);
                    l.kept(users) == Some(3)
                })
            };
            // (its own guesses are kept a little more often than the first of the longer blocks, as a drafter's may be that reads its rows in both directions)
            let near = |counting: bool| {
                let on = |g: usize, _: usize| [0.62, 0.60, 0.60][at(g)];
                let mut after: Vec<u64> = (0..40).filter_map(|seed| until(&mut Lengths::new(vec![3, 7, 15]), 977 * seed + 5, 80, &on, counting)).collect();
                after.sort_unstable();
                (after.len(), 64 * after[after.len() / 2])
            };
            let (with, without) = (near(true), near(false));
            // (texts of which much is kept: the short blocks are far behind by the count and have no try; then texts of which little is)
            let turned = |counting: bool| {
                let (mut out, mut later) = (0, Vec::new());
                for seed in 0..20 {
                    let mut l = Lengths::new(vec![3, 7, 15]);
                    blocks_by(&mut l, users, 3000, 31 * seed + 9, time, |_, _| 0.85, counting);
                    let tried = blocks_by(&mut l, users, 3000, 31 * seed + 10, time, |_, _| 0.85, counting).iter().any(|x| x.0 == 3);
                    out += (!tried && l.kept(users) != Some(3)) as usize;
                    later.push(64 * until(&mut l, 977 * seed + 6, 400, &|_, _| 0.45, counting).unwrap_or(400));
                }
                later.sort_unstable();
                (out, later[10], later[19])
            };
            let (others, before) = (turned(true), turned(false));
            println!(
                "{users} users: a shorter one that is better is kept in {} of 40 runs, after {} rounds in the middle, and without the count in {} after {}; ruled out in {} of 20, and kept once the texts are others after {} \
                 rounds in the middle and {} at the most, without the count after {} and {}",
                with.0, with.1, without.0, without.1, others.0, others.1, others.2, before.1, before.2
            );
            assert!(with.0 + 2 >= without.0 && with.1 <= without.1 + 256 && with.0 >= if users == 1 { 30 } else { 38 }, "{users} users: {with:?} {without:?}");
            // (at its first look, or at the second where the first try met rounds that said otherwise; a try by turns takes 512 rounds at the most)
            let looks = [Lengths::WAIT as u64 + 512, 3 * Lengths::WAIT as u64 + 1024];
            assert!(others.0 >= 18 && others.1 <= looks[0] && others.2 <= looks[1], "{users} users: {others:?} {before:?}");
        }
    }

    /// How much is kept goes up and down with the texts by more than the lengths differ, and does not choose among them: three lengths as near to each other as a server's were, the one between a fiftieth ahead of the short
    /// one and a twelfth ahead of the long one, over texts of eighty rounds each. By turns that one is kept in nearly every run; in one stretch each, as the control, in six to eight of ten.
    #[test]
    fn the_length_is_not_chosen_by_the_texts_its_try_met() {
        let at = |g: usize| [3, 7, 15].iter().position(|&x| x == g).unwrap();
        for users in [16, 32] {
            let right = |on_end: bool| {
                (0..100)
                    .filter(|&seed| {
                        let mut l = Lengths { on_end, ..Lengths::new(vec![3, 7, 15]) };
                        for text in 0..20 {
                            let seed: u64 = 977 * seed + 31 * text;
                            let more = if (seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) % 2 == 0 { 0.02 } else { -0.02 };
                            blocks(&mut l, users, 80, seed, |g| [2.54, 2.73, 3.13][at(g)], |g| [0.635, 0.611, 0.623][at(g)] + more);
                        }
                        l.kept(users) == Some(7)
                    })
                    .count()
            };
            let (turns, stretches) = (right(false), right(true));
            assert!(
                turns >= 88 && turns >= stretches + 5,
                "{users} users: the best length is kept in {turns} of 100 runs, and in {stretches} with tries in one stretch"
            );
        }
    }

    /// A try goes by turns with the length that is kept, which has the first, until the head falls behind: from then on it has every round.
    #[test]
    fn a_try_goes_by_turns_with_the_length_that_is_kept() {
        let mut l = Lengths::new(vec![3, 7, 15]);
        l.begin(16, 7);
        let ran = |l: &mut Lengths, rounds: usize| blocks(l, 16, rounds, 9, |_| 1.0, |_| 0.6).iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!((ran(&mut l, 16), ran(&mut l, 10)), (vec![7; 16], vec![7, 7, 3, 3, 7, 7, 3, 3, 7, 7]));
        assert_eq!(
            (0..4).map(|_| (l.pick(16, 16, true), l.saw(16, 16, 3, 1_000_000, (32, [32; LENGTHS]), &Pace::still(|_| 1e6), Some(1e6)))).collect::<Vec<_>>(),
            [(3, Round::Tried); 4]
        );
        // (a round of the length kept says between which rounds it is, for what a try made is counted by itself until it is over)
        let mut l = Lengths::new(vec![3, 7, 15]);
        l.begin(16, 7);
        let mut kinds = Vec::new();
        for _ in 0..24 {
            let g = l.pick(16, 16, false);
            kinds.push(l.saw(16, 16, g, 1_000_000, (40, [40; LENGTHS]), &Pace::still(|_| 1e6), None));
        }
        assert!(kinds[..18].iter().all(|&k| k == Round::Kept), "{kinds:?}");
        assert_eq!(kinds[18..], [Round::Tried, Round::Tried, Round::Between, Round::Between, Round::Tried, Round::Tried]);
    }

    /// A server that runs steadily is hardly slowed by the tries. Once a length is found, those of the others are at most a tenth of the time with one user, whose rounds say the least each, a fifteenth with four
    /// and a fiftieth with sixteen and more, however near to each other the lengths are; and what they lose is at most one token in eighty with one user and one in a hundred with more, for a try that goes on is
    /// of a length nearly as good.
    #[test]
    fn the_tries_of_other_lengths_take_little_of_a_steady_servers_time() {
        let rate = |g: usize, time: f32, p: f32| (0..=g).map(|j| p.powi(j as i32)).sum::<f32>() / time;
        let time = |g: usize| [1.3, 1.6, 2.2][[3, 7, 15].iter().position(|&x| x == g).unwrap()];
        for p in [0.4, 0.55, 0.7, 0.76, 0.84, 0.9, 0.97] {
            let of = |g: usize| rate(g, time(g), p);
            let best = [3, 7, 15].map(of).into_iter().fold(0.0, f32::max);
            for (users, most, seeds) in [(1, 1.0 / 10.0, 24), (4, 1.0 / 15.0, 6), (16, 1.0 / 50.0, 2), (32, 1.0 / 50.0, 2)] {
                let (mut tried, mut lost) = (0.0, 0.0);
                for seed in 0..seeds {
                    let mut l = Lengths::new(vec![3, 7, 15]);
                    blocks(&mut l, users, 2000, 977 * seed + 1, time, |_| p);
                    let (mut all, mut tries, mut made) = (0.0, 0.0, 0.0);
                    for (g, t) in blocks(&mut l, users, 12_000, 31 * seed + 5, time, |_| p) {
                        all += time(g);
                        tries += if t { time(g) } else { 0.0 };
                        made += of(g) * time(g);
                    }
                    tried += tries / all / seeds as f32;
                    lost += (1.0 - made / all / best) / seeds as f32;
                }
                let tokens = if users == 1 { 1.0 / 80.0 } else { 1.0 / 100.0 };
                assert!(tried <= most && lost <= tokens, "{users} users, {p}: tries take {tried} of the time, and {lost} of the tokens are lost");
            }
        }
    }

    /// The rounds of a head that guesses in blocks of one of `lengths`, first the longest, as `Sched` runs and weighs them: so many of each number of users in turn, a plain step taking 1 and a round with blocks
    /// of `g` guesses `time(g)`, a guess behind others that were kept being kept with the chance `p(g)`. Of each part: the guesses that ran in vain, the steps' worth of tokens lost, and how often the head was left.
    /// Requests come at the begin of a part, and once the head is tried again.
    fn worth_of(lengths: &[usize], parts: &[(usize, usize)], seed: u64, time: impl Fn(usize) -> f32, p: impl Fn(usize) -> f32) -> Vec<(usize, f32, usize)> {
        worth_by(Lengths::new(lengths.to_vec()), parts, seed, time, p)
    }

    /// `worth_of` with the lengths as given: tried by turns, or in one stretch each.
    fn worth_by(mut l: Lengths, parts: &[(usize, usize)], seed: u64, time: impl Fn(usize) -> f32, p: impl Fn(usize) -> f32) -> Vec<(usize, f32, usize)> {
        let (whole, mut w, mut pace) = (*l.guesses.last().expect("a length"), HeadWorth::default(), Pace::still(|_| 1e6));
        let mut state = seed;
        // (splitmix64)
        let mut chance = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
        };
        parts
            .iter()
            .map(|&(users, rounds)| {
                let (mut vain, mut lost, mut followed, mut left) = (0, 0.0, w.on(users), 0);
                for _ in 0..rounds {
                    if !followed {
                        // (requests come all the time: they have the head again as soon as it is tried again)
                        followed = w.saw_plain(users, 1_000_000, &mut pace);
                        if followed {
                            l.anew();
                        }
                        continue;
                    }
                    if w.trial(users) {
                        w.saw_waited(users, 1_000_000, &pace);
                        (1..HeadWorth::TRIAL).for_each(|_| _ = w.saw_plain(users, 1_000_000, &mut pace));
                        continue;
                    }
                    let g = l.pick(users, users, w.slips(users)).min(whole);
                    let mut counted = [0; LENGTHS];
                    let kept: usize = (0..users)
                        .map(|_| {
                            let kept = (0..g).take_while(|_| chance() < p(g)).count();
                            l.count(&mut counted, 1 + kept, false);
                            kept
                        })
                        .sum();
                    let (ns, made) = ((time(g) * (0.97 + 0.06 * chance()) * 1e6) as u64, users + kept);
                    let round = l.saw(users, users, g, ns, (made, counted), &pace, w.plain(users, &pace));
                    followed = !w.saw_blocks(users, users, ns, made, &pace, round, l.open(users));
                    left += !followed as usize;
                    vain += users * g - kept;
                    lost += time(g) - made as f32 / users as f32;
                }
                (vain, lost, left)
            })
            .collect()
    }

    /// A head whose guesses pay with blocks of no length is left before it has cost much, with one user, with four, with sixteen, and with four that come after sixteen for whom it was left, whose rounds are
    /// weighed anew. It has lost at most forty steps' worth of tokens by then (by the mean of forty runs), some twelve of them by the tries of the two lengths that a head with one does not have. Far behind plain steps
    /// a quarter more of its guesses ran in vain; a little behind them more, for the rounds of short blocks that lose next to nothing are many. One that gains with some length is never left for what the others
    /// lose. And the tries of a head that was left, for as long as the server runs, are few.
    #[test]
    fn a_head_that_never_pays_is_left_as_soon_whatever_its_blocks() {
        // (what a round takes by the guesses of its blocks and the chance of a guess: far behind plain steps with any, twice, and near to them with the short ones)
        type Case = (fn(usize) -> f32, f32, bool);
        let cases: [Case; 3] = [(|g| 2.0 + 0.1 * g as f32, 0.3, true), (|g| 1.3 + 0.05 * g as f32, 0.1, true), (|g| 1.2 + 0.03 * g as f32, 0.2, false)];
        for (k, (time, p, far)) in cases.into_iter().enumerate() {
            for parts in [&[(1, 1500)][..], &[(4, 1500)], &[(16, 1500)], &[(16, 1500), (4, 1500)]] {
                let of = |lengths: &[usize]| {
                    let mut all = vec![(0.0, 0.0); parts.len()];
                    for seed in 0..40 {
                        for (sum, x) in all.iter_mut().zip(worth_of(lengths, parts, 977 * seed + 3, time, |_| p)) {
                            assert_eq!(x.2, 1, "case {k}, {parts:?}, blocks of {lengths:?}, seed {seed}: how often it was left, {} steps behind", x.1);
                            *sum = (sum.0 + x.0 as f32 / 40.0, sum.1 + x.1 / 40.0);
                        }
                    }
                    all
                };
                for (one, some) in of(&[15]).into_iter().zip(of(&[3, 7, 15])) {
                    assert!(
                        if far { some.0 <= 1.25 * one.0 && some.1 <= 40.0 } else { some.0 <= 4.0 * one.0 && some.1 <= 40.0 },
                        "case {k}, {parts:?}: {some:?} guesses in vain and steps lost with lengths to choose, {one:?} with one"
                    );
                }
            }
            let lost = (0..4).map(|seed| worth_of(&[3, 7, 15], &[(4, 60_000)], 977 * seed + 3, time, |_| p)[0].1).fold(0.0, f32::max);
            assert!(lost <= 60_000.0 / 300.0, "case {k}: {lost} steps lost in 60,000 by a head that is tried again and again");
        }
        // (and one that gains with blocks of one length alone, the shortest or the longest: found from whole blocks, and followed on)
        for (time, p, want) in [((|g| 1.1 + 0.02 * (g * g) as f32) as fn(usize) -> f32, 0.5, 3), (|g| if g > 7 { 1.5 } else { 2.2 }, 0.75, 15)] {
            for users in [1, 4, 16, 32] {
                let left = (0..40).filter(|&seed| worth_of(&[3, 7, 15], &[(users, 3000)], 977 * seed + 3, time, |_| p)[0].2 > 0).count();
                assert!(left == 0, "{users} users, a head that gains with blocks of {want} guesses alone is left in {left} of 40 runs");
            }
        }
    }

    /// Tries by turns find out no later that a head never pays than tries in one stretch each, the control: by the steps lost until it is left, the mean of two hundred runs, far behind plain steps and near to them.
    #[test]
    fn a_head_that_never_pays_is_left_as_soon_with_tries_by_turns() {
        let cases: [(fn(usize) -> f32, f32); 3] = [(|g| 2.0 + 0.1 * g as f32, 0.3), (|g| 1.3 + 0.05 * g as f32, 0.1), (|g| 1.2 + 0.03 * g as f32, 0.2)];
        for (k, (time, p)) in cases.into_iter().enumerate() {
            for parts in [&[(1, 1500)][..], &[(4, 1500)], &[(16, 1500)], &[(32, 1500)], &[(16, 1500), (4, 1500)]] {
                let lost = |on_end: bool| {
                    let run = |seed: u64| {
                        worth_by(Lengths { on_end, ..Lengths::new(vec![3, 7, 15]) }, parts, 977 * seed + 3, time, |_| p).iter().map(|x| x.1).sum::<f32>()
                    };
                    (0..200).map(run).sum::<f32>() / 200.0
                };
                let (turns, stretches) = (lost(false), lost(true));
                assert!(turns <= 1.05 * stretches + 0.5, "case {k}, {parts:?}: {turns} steps lost by turns, {stretches} in one stretch each");
            }
        }
    }

    /// A drafter that gains a little with blocks of one length and loses with the others is not left for those, with thirty-two users as with sixteen: by what the rounds with 3, 7
    /// and 15 guesses took of a plain step on a server that left such a one, and by what was kept of their guesses. At two hundred runs of three hundred rounds, from whole blocks and from the short ones that sixteen
    /// users keep.
    #[test]
    fn a_length_that_pays_is_found_before_the_head_is_left() {
        let at = |g: usize| [3, 7, 15].iter().position(|&x| x == g).unwrap();
        let (time, p) = (|g: usize| [1.763, 2.116, 2.942][at(g)], |g: usize| [0.473, 0.438, 0.435][at(g)]);
        for (parts, at_all) in [(&[(32, 300)][..], 4), (&[(16, 300), (32, 300)], 8)] {
            let left = (0..200).filter(|&seed| worth_of(&[3, 7, 15], parts, 977 * seed + 3, time, p).iter().any(|x| x.2 > 0)).count();
            assert!(left <= at_all, "{parts:?}: left in {left} of 200 runs");
        }
    }

    /// The first plain steps after rounds with a head may land late, for the host has their launches to make for the first time: the times between their landings are the host's then, and the last one is short.
    /// Such a trial does not weigh the head down: it is made again until its rounds agree, as often with a head of one length or of a pass a guess. The times are a server's, in
    /// plain steps, beside rounds that made two tokens a user. The same trial beside a head that loses by any of its times leaves it as soon as ever, and where no trial's rounds agree the head that may gain stays.
    #[test]
    fn plain_steps_that_were_seen_to_land_late_do_not_weigh_a_head_down() {
        let late = [1.73, 0.84, 0.82, 0.44];
        for (round, made, stays, agree) in [(1.9, 64, true, true), (1.9, 32, false, true), (1.9, 64, true, false), (1.9, 32, false, false)] {
            let (mut w, mut pace) = (HeadWorth::default(), Pace::still(|_| 1e6));
            let ns = |steps: f32| (steps * 1.7e7) as u64;
            let (mut rounds, mut left, mut all) = (0, false, 0);
            let mut trials = [late, [1.62, 0.81, 0.815, 0.83]].into_iter();
            while rounds < 2000 && !left {
                if w.trial(32) {
                    let steps = trials.next().unwrap_or(if agree { [1.03, 1.0, 1.005, 1.0] } else { late });
                    all += 1;
                    w.saw_waited(32, ns(steps[0]), &pace);
                    steps[1..].iter().for_each(|&t| _ = w.saw_plain(32, ns(t), &mut pace));
                    continue;
                }
                left = w.saw(32, 32, ns(round), made, &pace);
                rounds += 1;
            }
            let plain = w.plain(32, &pace).unwrap() / 1.7e7;
            assert_eq!(
                !left, stays,
                "a round of {round} steps that makes {made} tokens, after {rounds} rounds and {all} trials: a plain step is taken for {plain}"
            );
            assert!(if stays { (plain - 1.0).abs() < 0.02 || !agree } else { rounds <= 14 } && all <= 12, "{rounds} rounds, {all} trials, {plain}");
        }
    }

    /// A head of which nothing is kept is left whatever the clock says: where no trial's rounds agree, and where a plain step is even taken for longer than a round with the head. One whose blocks have lengths to
    /// choose has a try of each before, and one whose guesses are never worth their rows is left without waiting for tries that never come.
    #[test]
    fn a_head_of_which_nothing_is_kept_is_left_whatever_the_clock_says() {
        for (steps, round, guesses, asked) in [
            ([2.0, 0.6, 1.0, 1.5], 1.1f32, &[][..], true),
            ([1.2; 4], 1.1, &[], true),
            ([2.0, 0.6, 1.0, 1.5], 1.1, &[3, 7, 15], true),
            ([1.0; 4], 1.2, &[3, 7, 15], false),
        ] {
            let (mut w, mut l, mut pace) = (HeadWorth::default(), Lengths::new(guesses.to_vec()), Pace::still(|_| 1e6));
            let (mut rounds, mut left, mut ran) = (0, false, Vec::new());
            while rounds < 1000 && !left {
                if w.trial(16) {
                    w.saw_waited(16, (steps[0] * 1e6) as u64, &pace);
                    steps[1..].iter().for_each(|&t| _ = w.saw_plain(16, (t * 1e6) as u64, &mut pace));
                    continue;
                }
                let block = l.pick(16, 16, w.slips(16));
                ran.push(block);
                let kind = l.saw(16, 16, if asked { block } else { 0 }, (round * 1e6) as u64, (16, [16; LENGTHS]), &pace, w.plain(16, &pace));
                left = w.saw_blocks(16, 16, (round * 1e6) as u64, 16, &pace, kind, l.open(16));
                rounds += 1;
            }
            assert!(left && rounds <= 70, "steps of {steps:?} beside rounds of {round}, lengths {guesses:?}, asked {asked}: left {left} after {rounds} rounds");
            assert!(guesses.iter().all(|g| ran.contains(g)), "{ran:?}");
        }
    }

    /// A length does not lose its try because prompts fill the passes: the rounds in which no block is asked are counted anew after each step with one, so that it is not known by them.
    #[test]
    fn a_length_keeps_its_try_while_prompts_fill_the_passes() {
        for (every, tried) in [(4, false), (usize::MAX, true)] {
            let (mut l, pace) = (Lengths::new(vec![3, 7, 15]), Pace::still(|_| 1e6));
            for round in 1..=60 {
                l.pick(32, 32, true);
                l.saw(32, 32, 0, 1_200_000, (32, [32; LENGTHS]), &pace, Some(1e6));
                if round % every == 0 {
                    l.with_prompts();
                }
            }
            assert_eq!(!l.open(32), tried, "a prompt after every {every} rounds");
        }
    }

    /// A head that was left is tried again while all the sequences of a full server run on without it: only those that come are drafted, one by one. What the round pays for a few is not held against them, so that
    /// one which gains with all of them is kept once enough have come; one whose guesses are of no use is left again after a few rounds.
    #[test]
    fn a_later_try_with_few_of_the_sequences_drafted_says_what_those_gain() {
        for (kept, stays) in [(1.3, true), (0.0, false)] {
            let (mut w, mut pace) = (HeadWorth::default(), Pace::still(|_| 1e6));
            // (left at first, then as many plain rounds as the first wait)
            while !w.saw(32, 32, 3_000_000, 32, &pace) {
                if w.trial(32) {
                    w.saw_waited(32, 1_000_000, &pace);
                    (1..HeadWorth::TRIAL).for_each(|_| _ = w.saw_plain(32, 1_000_000, &mut pace));
                }
            }
            while !w.saw_plain(32, 1_000_000, &mut pace) {}
            // (a sequence comes every 28 rounds; the round takes a pass more, and a share of its time by the rows of the guesses)
            let (mut rounds, mut left) = (0, false);
            while rounds < 1200 && !left {
                if w.trial(32) {
                    w.saw_waited(32, 1_000_000, &pace);
                    (1..HeadWorth::TRIAL).for_each(|_| _ = w.saw_plain(32, 1_000_000, &mut pace));
                }
                let few = (1 + rounds / 28).min(32);
                let (took, made) = (1.16 + 0.8 * few as f32 / 32.0, 32.0 + (kept * few as f32).round());
                left = w.saw(32, few, (took * 1e6) as u64, made as usize, &pace);
                rounds += 1;
            }
            assert!(left != stays && (stays || rounds <= 40), "{kept} guesses kept a round: left {left} after {rounds} rounds");
        }
    }

    /// What is chosen at one number of users is where another begins, and is not its answer: each finds its own. Blocks of one length, and a head that makes none, leave nothing to choose.
    #[test]
    fn each_number_of_users_has_its_own_length_of_blocks() {
        let mut l = Lengths::new(vec![3, 7, 15]);
        assert_eq!((l.pick(1, 1, false), l.kept(16)), (15, None), "whole blocks at first");
        let (one, many) = (|g: usize| 1.0 + 0.01 * g as f32, |g: usize| 1.0 + 0.3 * g as f32);
        blocks(&mut l, 1, 2000, 5, one, |_| 0.95);
        assert_eq!((l.kept(1), l.pick(16, 16, false)), (Some(15), 15));
        blocks(&mut l, 16, 2000, 6, many, |_| 0.7);
        assert_eq!([1, 16].map(|u| l.kept(u)), [Some(15), Some(3)]);
        assert_eq!((l.pick(24, 24, false), l.pick(2, 2, false)), (3, 15), "begun with what the nearest one keeps");
        // (where few of the sequences are drafted no length is tried: its rounds would not be counted, and it would run on)
        let mut l = Lengths::new(vec![3, 7, 15]);
        l.begin(16, 7);
        blocks(&mut l, 16, 16 + Lengths::TURN as usize, 9, many, |_| 0.7);
        assert_eq!([4, 16, 8].map(|followed| l.pick(16, followed, false)), [7, 3, 7]);
        assert_eq!(l.saw(16, 8, 7, 1_000_000, (20, [20; LENGTHS]), &Pace::even(), None), Round::Kept);
        for lengths in [vec![], vec![15]] {
            let mut l = Lengths::new(lengths);
            assert_eq!(
                (l.pick(4, 4, false), l.kept(4), l.saw(4, 4, 15, 1000, (9, [9; LENGTHS]), &Pace::even(), None), l.open(4)),
                (usize::MAX, None, Round::Kept, false)
            );
        }
    }

    /// A length that is held is every block's at every number of users, however much better another one's rounds are, and no other has a try; one that no block has holds nothing.
    #[test]
    fn a_length_that_is_held_is_never_left() {
        let (many, took) = (|g: usize| 1.0 + 0.3 * g as f32, |_| 0.7);
        for held in [3, 7, 15] {
            let mut l = Lengths::new(vec![3, 7, 15]).hold(held);
            for users in [1, 16, 32] {
                for round in 0..3000 {
                    assert_eq!(l.pick(users, users, round % 7 == 0), held, "{users} users, round {round}");
                    let ns = (many(held) * 1e6) as u64;
                    assert_eq!(l.saw(users, users, held, ns, (users + users / 2, [users; LENGTHS]), &Pace::even(), Some(1e6)), Round::Kept);
                }
                assert_eq!((l.kept(users), l.open(users)), (Some(held), false));
            }
        }
        // (the same rounds settle on another one where nothing is held, as they do where the word names no length)
        for mut l in [Lengths::new(vec![3, 7, 15]), Lengths::new(vec![3, 7, 15]).hold(5)] {
            blocks(&mut l, 16, 2000, 6, many, took);
            assert_eq!(l.kept(16), Some(3));
        }
    }

    /// The time of a pass of short blocks is never taken for one of longer ones, nor the other way round; where blocks have one length, a pass takes as long for any number of guesses.
    #[test]
    fn each_length_of_blocks_has_a_time_of_its_own() {
        let mut h = HeadPace::by_passes(true, &[3, 7, 15]);
        (0..9).for_each(|_| h.saw(3, 16, 5_000_000));
        assert_eq!([0, 3, 7, 15].map(|g| h.of(g, 16)), [0.0, 5e6, 0.0, 0.0]);
        (0..9).for_each(|_| h.saw(15, 16, 16_000_000));
        assert_eq!([3, 7, 15].map(|g| h.of(g, 16)), [5e6, 0.0, 16e6]);
        let mut h = HeadPace::by_passes(true, &[]);
        h.saw(15, 16, 16_000_000);
        assert_eq!([1, 3, 15].map(|g| h.of(g, 16)), [16e6; 3]);
    }

    /// A few rounds of bad luck are no reason to leave a head that gains: it is left once its rounds of late lose too.
    #[test]
    fn a_draft_head_is_left_only_when_the_last_rounds_agree() {
        let (mut w, mut p) = (HeadWorth::default(), Pace::of_heads());
        p.saw(4, 1500);
        // (a plain round takes 1000, one of the head's 1500: two and a half tokens on the mean are a gain, one is a loss of half a step)
        (0..HeadWorth::TIMED).for_each(|_| assert!(!w.saw_plain(1, 1000, &mut p)));
        (0..200).for_each(|k| assert!(!w.saw(1, 1, 1500, 1 + 3 * (k % 2), &p)));
        let luck = (0..20).filter(|_| w.saw(1, 1, 1500, 1, &p)).count();
        assert_eq!((luck, w.on(1)), (0, true), "left by twenty rounds of one token");
        let left = (0..1000).find(|_| {
            if w.trial(1) {
                (0..HeadWorth::TIMED).for_each(|_| assert!(!w.saw_plain(1, 1000, &mut p)));
            }
            w.saw(1, 1, 1500, 1, &p)
        });
        assert!(left.is_some_and(|n| n < 100) && !w.on(1), "{left:?}");
    }

    /// The host's part of a round is in the choice of how many guesses it has: the same guesses that are not worth their rows beside a quick host are beside a slow one.
    #[test]
    fn more_guesses_pay_beside_a_slow_host() {
        let mut heads = HeadPace::still(0.1);
        let gains = vec![vec![0.4, 0.2]; 2];
        let asks = |heads: &HeadPace| ahead(&gains, 8, |rows, depth| heads.host() + rows as f32 * 0.5 + heads.of(depth, 2));
        assert_eq!(asks(&heads), [0, 0]);
        heads.host = (1.0, 8.0);
        assert_eq!(asks(&heads), [2, 2]);
        let mut h = HeadPace::default();
        (0..50).for_each(|k| h.waited(if k == 40 { 900_000 } else { 1000 }));
        assert!(h.host() < 1200.0, "{h:?}");
    }

    /// The guesses each of `users` sequences had on the mean while they made `tokens` tokens each, chosen as `Sched::heads_ask` chooses them from what the rounds before have shown (the steps' times, the head's
    /// passes' and what was kept). `pass`: the ms of the head's passes by the most guesses and the sequences. A reply is of 400 tokens and the next one's follows it.
    fn chosen((pace, heads, all): &mut (Pace, HeadPace, Kept), users: usize, tokens: usize, seed: u64, pass: impl Fn(usize, usize) -> f32) -> f32 {
        let mut state = seed;
        // (splitmix64)
        let mut chance = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut of = vec![(Kept::default(), 400usize); users];
        let (mut made, mut guesses, mut rounds) = (0, 0, 0);
        while made < tokens * users {
            let gains: Vec<Vec<f32>> = of.iter().map(|u| u.0.gains(all, u.1.saturating_sub(1).min(HEAD_GUESSES))).collect();
            let time = |rows: usize, depth: usize| heads.host() + pace.of(rows) + heads.of(depth, users);
            let asks = if users > 8 { each_all(&gains, 96, |rows| pace.knows(rows), time).1 } else { ahead(&gains, 96, time) };
            let (rows, depth) = (users + asks.iter().sum::<usize>(), asks.iter().copied().max().unwrap_or(0));
            let noise = 0.98 + 0.04 * chance();
            pace.saw(rows, ((5.6 + 0.085 * LADDER[pace.run_in(rows)] as f32) * noise * 1e6) as u64);
            heads.saw(depth, users, (pass(depth, users) * noise * 1e6) as u64);
            heads.waited(400_000);
            for (u, &g) in of.iter_mut().zip(&asks) {
                let kept = (0..g).take_while(|&j| chance() < [0.76, 0.855, 0.74][j]).count();
                u.0.saw(g, kept, Kept::OWN);
                all.saw(g, kept, Kept::ALL);
                made += 1 + kept;
                u.1 = u.1.saturating_sub(1 + kept);
                if u.1 == 0 {
                    *u = (Kept::default(), 400);
                }
            }
            (guesses, rounds) = (guesses + rows - users, rounds + 1);
        }
        guesses as f32 / (rounds * users) as f32
    }

    /// What the head's passes took for many sequences says nothing of what they take for one: when 32 users have gone, the one that is left has all the guesses that pay, as it had before they came, and one that
    /// does not pay is left out before and after. The times are of the shape timed on an H100 (the first pass hidden behind the step, each one more a quarter of a ms for one sequence and four times that for 32).
    #[test]
    fn a_busy_server_leaves_no_wrong_choice_behind() {
        let cheap = |depth: usize, n: usize| 0.1 + depth.saturating_sub(1) as f32 * (0.24 + 0.86 * (n - 1) as f32 / 31.0);
        // (the third guess takes as much as half a step more)
        let dear = |depth: usize, n: usize| cheap(depth, n) + if depth > 2 { 2.7 } else { 0.0 };
        let mut bad = Vec::new();
        for (name, pass, want) in [("cheap", &cheap as &dyn Fn(usize, usize) -> f32, 3.0), ("dear", &dear, 2.0)] {
            for seed in 1..11 {
                let mut known = (Pace::of_heads(), HeadPace::default(), Kept::default());
                for (k, users) in [1, 32, 1, 32, 4, 1, 4].into_iter().enumerate() {
                    let had = chosen(&mut known, users, if users == 32 { 1600 } else { 6400 }, 977 * seed + k as u64, pass);
                    if users < 32 && (had - want).abs() > 0.1 {
                        bad.push((name, seed, k, users, had));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{} of 100: {bad:?}", bad.len());
    }

    /// A draft head that was left because its guesses were of no use is found again by the requests that come later, once they are of use: a texts' change is no more than some thousand rounds' loss.
    #[test]
    fn a_draft_head_that_was_left_is_tried_again() {
        // (the head's rounds of `of` tokens in `ns` until it is left, with every trial it asks for; None: never)
        let lost = |w: &mut HeadWorth, p: &mut Pace, ns: u64, of: usize| {
            (1..100_000).find(|_| {
                p.saw(8, ns);
                if w.trial(4) {
                    (0..5).for_each(|_| assert!(!w.saw_plain(4, 1000, p)));
                }
                w.saw(4, 4, ns, of, p)
            })
        };
        let (mut w, mut p) = (HeadWorth::default(), Pace::of_heads());
        assert!(w.on(4) && !w.trial(4));
        // (four tokens in the time of eight: a step lost a round, after the eight before the first trial)
        assert!(lost(&mut w, &mut p, 2000, 4).is_some_and(|n| n < 20) && !w.on(4));
        let to = |w: &mut HeadWorth, p: &mut Pace| (1..100_000).find(|_| w.saw_plain(4, 1000, p)).expect("tried again");
        assert_eq!(to(&mut w, &mut p) as u32, HeadWorth::WAIT);
        assert!(lost(&mut w, &mut p, 2000, 4).is_some_and(|n| n < 40));
        assert_eq!(to(&mut w, &mut p) as u32, 2 * HeadWorth::WAIT, "a second try that failed soon");
        assert!(lost(&mut w, &mut p, 2000, 4).is_some_and(|n| n < 40));
        assert_eq!(to(&mut w, &mut p) as u32, 4 * HeadWorth::WAIT, "a third");
        // (one that gains for longer than the first wait and then loses is tried again as soon as the first time)
        (0..=HeadWorth::WAIT).for_each(|_| assert!(!w.saw(4, 4, 1400, 7, &p)));
        assert!(lost(&mut w, &mut p, 2000, 4).is_some_and(|n| n < 200));
        assert_eq!(to(&mut w, &mut p) as u32, HeadWorth::WAIT, "after a try that held");
        // (however often it fails, no longer than the longest wait)
        for _ in 0..8 {
            assert!(lost(&mut w, &mut p, 2000, 4).is_some());
            assert!(to(&mut w, &mut p) as u32 <= HeadWorth::LONGEST);
        }
        // (one that makes more than plain steps do is kept)
        assert!(lost(&mut w, &mut p, 1400, 7).is_none() && w.on(4));
    }

    /// A draft head that was left while many ran is there for the request that then runs alone, at once. With many it is tried again after its wait: users that go up and down begin no try and no trial,
    /// and the rounds with few neither shorten the wait nor begin it anew. Where it is of no use to the one either, it is left for all.
    #[test]
    fn a_draft_head_that_was_left_with_many_users_is_there_for_one() {
        // (a round of the head's in twice a plain one's time, a token each: until it is left)
        let leave = |w: &mut HeadWorth, p: &mut Pace, users: usize| {
            (1..1000).find(|_| {
                if w.trial(users) {
                    (0..HeadWorth::TRIAL).for_each(|_| assert!(!w.saw_plain(users, 1000, p)));
                }
                w.saw(users, users, 2000, users, p)
            })
        };
        let (mut w, mut p) = (HeadWorth::default(), Pace::of_heads());
        assert!(leave(&mut w, &mut p, 16).is_some());
        assert_eq!([1, 4, 8, 9, 16, 32].map(|u| w.on(u)), [true, true, true, false, false, false]);
        // (one user's rounds, which gain: longer than the wait with many, plain steps timed among them)
        for _ in 0..2 * HeadWorth::WAIT {
            assert!(!w.saw(1, 1, 1500, 3, &p));
            if w.trial(1) {
                (0..HeadWorth::TRIAL).for_each(|_| assert!(!w.saw_plain(1, 1000, &mut p)));
            }
        }
        assert!(w.on(1) && !w.on(16));
        // (up and down: a reply that began alone still runs as many come, and has the head no longer from the first round with them)
        for _ in 0..20 {
            assert!(w.saw(16, 1, 1500, 18, &p) && !w.trial(16) && w.on(1) && !w.on(16));
            (0..50).for_each(|_| assert!(!w.saw_plain(16, 1000, &mut p)));
            (0..50).for_each(|_| assert!(!w.saw(1, 1, 1500, 3, &p)));
        }
        let to = |w: &mut HeadWorth, p: &mut Pace| (1..100_000).find(|_| w.saw_plain(16, 1000, p)).expect("tried again");
        assert_eq!(to(&mut w, &mut p) as u32, HeadWorth::WAIT - 20 * 50);
        assert!(w.on(16) && leave(&mut w, &mut p, 16).is_some() && !w.on(16));
        assert_eq!(to(&mut w, &mut p) as u32, 2 * HeadWorth::WAIT, "a second try that failed, however long one user had it");
        // (of no use to one either)
        assert!(leave(&mut w, &mut p, 16).is_some() && w.on(1) && leave(&mut w, &mut p, 1).is_some());
        assert_eq!([1, 4, 16].map(|u| w.on(u)), [false; 3]);
    }

    /// A draft head that was left with sixteen users is tried once by itself with thirty-two, after a while of plain steps there: where it gains it is kept for them, and left for sixteen all the same; where it loses
    /// it is left for them too, until it is tried again at every size. Steps of a size between the two, that some replies' end leaves, are that size's own try.
    #[test]
    fn a_draft_head_that_was_left_is_tried_by_itself_with_many_more_users() {
        // (a round of the head's, every sequence its own: `ns` against a plain one's 1000, `of` tokens made for each ten sequences; the trials it asks for made)
        let round = |w: &mut HeadWorth, p: &mut Pace, users: usize, ns: u64, of: usize| {
            if w.trial(users) {
                (0..HeadWorth::TRIAL).for_each(|_| assert!(!w.saw_plain(users, 1000, p)));
            }
            w.saw(users, users, ns, users * of / 10, p)
        };
        let left = |above: bool| {
            let (mut w, mut p) = (HeadWorth { above, ..HeadWorth::default() }, Pace::of_heads());
            assert!((0..1000).any(|_| round(&mut w, &mut p, 16, 2000, 10)) && !w.on(16) && !w.on(32));
            (w, p)
        };
        let plain = |w: &mut HeadWorth, p: &mut Pace, users: usize, n: u32| (1..=n).find(|_| w.saw_plain(users, 1000, p));
        // (without the rule sixteen's answer is every larger number's)
        let (mut w, mut p) = left(false);
        assert_eq!(plain(&mut w, &mut p, 32, HeadWorth::WAIT), Some(HeadWorth::WAIT));
        // (a few steps in passing begin no try, nor do any number of steps of up to sixteen users)
        let (mut w, mut p) = left(true);
        assert_eq!((plain(&mut w, &mut p, 32, HeadWorth::OWN - 1), plain(&mut w, &mut p, 12, 200)), (None, None));
        assert!(!w.on(32) && plain(&mut w, &mut p, 32, 1) == Some(1));
        assert_eq!([4, 16, 24, 32, 48].map(|u| w.on(u)), [true, false, false, true, false]);
        // (it gains there: kept, however long; sixteen's answer stands, and its sequences in a step of sixteen are the head's no longer)
        assert!((0..4 * HeadWorth::WAIT).all(|_| !round(&mut w, &mut p, 32, 1500, 20)) && w.on(32) && !w.on(16));
        assert!(!round(&mut w, &mut p, 24, 1500, 20) && w.on(24), "a size between the two takes its sequences from them");
        assert!(w.saw(16, 16, 1500, 32, &p) && !w.on(16) && w.on(32));
        // (then its guesses are of no use there: left, and not tried by itself a second time)
        assert!((0..1000).any(|_| round(&mut w, &mut p, 32, 2000, 10)) && !w.on(32) && w.on(24));
        let again = plain(&mut w, &mut p, 32, HeadWorth::WAIT).expect("tried again at every size");
        assert!(again > HeadWorth::WAIT / 2 && w.on(16) && w.on(32), "after {again} plain rounds");
        // (left at sixteen once more: what thirty-two showed meanwhile by its own rounds stands)
        assert!((0..500).all(|_| !round(&mut w, &mut p, 32, 1500, 20)));
        assert!((0..1000).any(|_| round(&mut w, &mut p, 16, 2000, 10)) && !w.on(16) && w.on(32) && !w.on(48));
    }

    /// The same where requests come one by one as others end, so that the head follows one more of the thirty-two sequences every so many rounds: one that gains with all of them is kept through the rounds in which
    /// it follows too few to pay for its passes; one whose guesses are of no use is left before it follows a fourth, at the cost of some steps.
    #[test]
    fn a_size_tried_by_itself_is_judged_by_what_its_few_followed_sequences_gain() {
        const USERS: usize = 32;
        // (rounds until it is left, None: kept with all of them its own; and the plain steps' worth of time lost by then)
        let come = |kept: f32| -> (Option<usize>, f32) {
            let (mut w, mut p) = (HeadWorth { on: false, at: 4, left: 1_000_000, ..HeadWorth::default() }, Pace::of_heads());
            assert!((0..HeadWorth::OWN).any(|_| w.saw_plain(USERS, 100_000, &mut p)) && w.on(USERS));
            let (mut lost, mut made) = (0f32, 0f32);
            for n in 0..30 * USERS * 2 {
                let followed = (1 + n / 30).min(USERS);
                if w.trial(USERS) {
                    (0..HeadWorth::TRIAL).for_each(|_| assert!(!w.saw_plain(USERS, 100_000, &mut p)));
                }
                // (a part of its time however few it follows, and the rest by their number; the tokens' fractions carried on to the next round)
                let share = followed as f32 / USERS as f32;
                let took = 1.15 + 0.85 * share;
                made += USERS as f32 + kept * followed as f32;
                let whole = made as usize;
                made -= whole as f32;
                lost += took - whole as f32 / USERS as f32;
                if w.saw(USERS, followed, (took * 100_000.0) as u64, whole, &p) {
                    return (Some(n), lost);
                }
            }
            (None, lost)
        };
        // (all followed, 2.6 and 2.2 tokens in the time of two plain steps)
        for kept in [1.6, 1.2] {
            let (left, lost) = come(kept);
            assert!(left.is_none() && lost < 0.0, "{kept} guesses kept a round: left after {left:?} rounds, {lost} steps lost");
        }
        for kept in [0.0, 0.1] {
            let (left, lost) = come(kept);
            assert!(left.is_some_and(|n| n < 30 * USERS / 3) && lost < 40.0, "{kept} guesses kept a round: left after {left:?} rounds, {lost} steps lost");
        }
        // (one that loses a little with all of them too, which few of them do not show: the try ends by what it may cost, or by its rounds with more than half of them)
        let (left, lost) = come(0.9);
        assert!(left.is_some() && lost < 1.25 * HeadWorth::FILL, "left after {left:?} rounds, {lost} steps lost");
    }

    /// A draft head that pays is kept when the GPU slows down: plain steps timed at a high clock, right after a pause, are no measure of rounds at a low one.
    #[test]
    fn a_draft_head_that_pays_is_kept_when_the_clock_falls() {
        let (mut w, mut p) = (HeadWorth::default(), Pace::of_heads());
        for round in 0..4000 {
            let clock = if round % 500 < 40 { 0.66 } else { 1.0 };
            // (1.35 times the tokens a plain step makes in the time)
            let ns = (16.0e6 * clock) as u64;
            p.saw(32, ns);
            assert!(!w.saw(16, 16, ns, 29, &p), "left at round {round}");
            if w.trial(16) {
                (0..5).for_each(|_| assert!(!w.saw_plain(16, (12.0e6 * clock) as u64, &mut p)));
            }
        }
    }

    /// Guesses made already: each row's first before any row's second, none past what a row has or the step holds.
    #[test]
    fn every_row_has_its_first_guess_before_any_has_its_second() {
        assert_eq!(even(&[3, 3, 0, 1], 100), [3, 3, 0, 1]);
        assert_eq!((even(&[3, 3, 0, 1], 5), even(&[3, 3, 0, 1], 2), even(&[2, 2], 0)), (vec![2, 2, 0, 1], vec![1, 1, 0, 0], vec![0, 0]));
        assert!(even(&[], 4).is_empty());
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
