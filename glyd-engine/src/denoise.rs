//! How a text diffusion model's block goes from masks to text: what the next pass is fed, made of the logits of the last (`kinds::BlockSteps`).
//!
//! The model gives logits for every position of the block it is fed; which of them become tokens, and when the block is settled, is a rule beside the model. Three
//! rules are here, each a step of `Canvas`:
//!  - `Rule::Confidence`: every masked position whose token is surer than a threshold is filled, else the surest one; settled when none is masked.
//!  - `Rule::Edit`: the same, and a position already filled takes the model's likeliest token where that is another; settled when a pass changes nothing, or
//!    after so many passes with nothing masked.
//!  - `Rule::Indel`: as `Edit`, for a model that also says two tokens that change the block's length (`kinds::BlockEdits`): one takes its position out, the
//!    other puts a masked position before it.
//!
//! Ported from SGLang (python/sglang/srt/dllm/algorithm: low_confidence.py, joint_threshold.py, joint_threshold_indel.py; Apache License 2.0, Copyright
//! 2023-2026 SGLang Team), with its thresholds. What differs: `Confidence` and `Edit` never write the mask token, so each pass with a position masked fills one.
//! A draw at a temperature is vLLM's (vllm/utils/diffusion.py; Apache License 2.0): the token drawn from the tempered row, its confidence its probability at a
//! temperature of one. The two rules that edit are the likeliest token's alone, so a request with a temperature takes `Confidence`.

use crate::ffi::{Error, Kind, Result};
use crate::runtime::kinds::{BlockEdits, BlockSteps};
use crate::sampler::Sampler;
use crate::sched::{Finish, ModelStep, Reply};
use std::collections::{BTreeSet, HashSet};

/// What the next pass of a block is fed (the module's note).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    Confidence { threshold: f64 },
    Edit { threshold: f64, edit: f64, most: usize },
    Indel { threshold: f64, edit: f64, most: usize, tokens: BlockEdits },
}

/// Why a text diffusion model is at no level below 16 bits.
pub const PENGUIN_ONLY: &str = "a text diffusion model, which runs lossless alone (penguin)";

/// The setting that names a rule: `confidence`, `edit` or `indel`; unset, the model's own (`Rule::of`).
pub const SETTING: &str = "GLYD_DENOISE";

impl Rule {
    pub const CONFIDENCE: Rule = Rule::Confidence { threshold: 0.95 };
    pub const EDIT: Rule = Rule::Edit { threshold: 0.5, edit: 0.0, most: 16 };

    fn indel(tokens: BlockEdits) -> Rule {
        Rule::Indel { threshold: 0.5, edit: 0.0, most: 16, tokens }
    }

    /// The rule of a model's blocks: the one `asked` names, else `Indel` for a model that says the two edit tokens and `Confidence` for any other.
    pub fn of(b: &BlockSteps, asked: Option<&str>) -> Result<Rule> {
        match (asked.map(str::trim).filter(|a| !a.is_empty()), b.edits) {
            (None, Some(t)) | (Some("indel"), Some(t)) => Ok(Rule::indel(t)),
            (None, None) | (Some("confidence"), _) => Ok(Rule::CONFIDENCE),
            (Some("edit"), None) => Ok(Rule::EDIT),
            (Some("edit"), Some(_)) => crate::ffi::err(format!("{SETTING}=edit: this model says tokens that change a block's length, which `indel` reads")),
            (Some("indel"), None) => crate::ffi::err(format!("{SETTING}=indel: this model's config names no delete_token_id and split_token_id")),
            (Some(a), _) => crate::ffi::err(format!("{SETTING}={a}: confidence, edit or indel")),
        }
    }

    /// The rule a request's blocks take: this one, or `Confidence` where its tokens are drawn (the module's note).
    pub fn drawn(self, drawn: bool) -> Rule {
        if drawn {
            Rule::CONFIDENCE
        } else {
            self
        }
    }

    /// The most passes that are read before a block of `size` is settled.
    pub fn passes(&self, size: usize) -> usize {
        match *self {
            Rule::Confidence { .. } => size,
            Rule::Edit { most, .. } => size + most + 1,
            Rule::Indel { most, .. } => size + most + 1,
        }
    }

    /// What this rule reads of each row: the likeliest tokens, or the row whole where they are drawn, or where a position's tokens left out could be as many as
    /// the likeliest ones are (`Indel`'s history: one a pass, and the three it never ends on).
    pub fn reads(&self, size: usize, drawn: bool) -> Read {
        match self {
            _ if drawn => Read::Whole,
            Rule::Indel { .. } if self.passes(size) + 3 >= LIKELIEST => Read::Whole,
            _ => Read::Likeliest,
        }
    }
}

/// The tokens of a row's list (`Read::Likeliest`).
pub const LIKELIEST: usize = crate::kern::TOPK;

/// What a pass over a block gives back of its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    /// Nothing: a pass that writes keys and values.
    Nothing,
    /// Each row's likeliest tokens with their log-probabilities, the likeliest first.
    Likeliest,
    /// Each row's logits.
    Whole,
}

/// The rows of a pass, a position of the block each, as they were read.
#[derive(Clone, Debug, PartialEq)]
pub enum Rows {
    Nothing,
    Likeliest(Vec<Vec<(u32, f64)>>),
    Whole(Vec<Vec<f32>>),
}

impl Rows {
    pub fn len(&self) -> usize {
        match self {
            Rows::Nothing => 0,
            Rows::Likeliest(r) => r.len(),
            Rows::Whole(r) => r.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Position `i`'s token, the likeliest beside `not` or drawn by `sampler`, and its probability in the row as the model gave it (at a temperature of one, the
    /// tokens left out counted).
    fn pick(&self, i: usize, not: &[u32], sampler: Option<&mut Sampler>) -> Result<(u32, f64)> {
        match self {
            Rows::Likeliest(r) if sampler.is_none() => match r[i].iter().find(|x| !not.contains(&x.0)) {
                Some(&(t, lp)) => Ok((t, lp.exp())),
                None => crate::ffi::err(format!("a block's position {i}: none of its {} likeliest tokens may be written", r[i].len())),
            },
            Rows::Whole(r) => {
                let mut row = r[i].clone();
                for &t in not {
                    if let Some(x) = row.get_mut(t as usize) {
                        *x = f32::NEG_INFINITY;
                    }
                }
                let t = match sampler {
                    Some(s) => s.sample(&row),
                    None => crate::sampler::argmax(&row),
                };
                Ok((t, (r[i][t as usize] as f64 - crate::sampler::log_sum_exp(&r[i])).exp()))
            }
            _ => crate::ffi::err("a block's pass whose rows were not read as its rule reads them"),
        }
    }
}

/// Whether a block goes on after a step of its rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Another pass, of the block as the step left it.
    Again,
    /// The block is settled. `stands`: the pass just read was fed the block as it is, so the keys and values it wrote are the block's; else the block runs once more.
    Settled { stands: bool },
}

/// A block as it is written: its tokens, the first `fixed` of them given (the end of the prompt), and what its rule remembers from pass to pass.
#[derive(Clone, Debug)]
pub struct Canvas {
    pub ids: Vec<u32>,
    pub fixed: usize,
    mask: u32,
    /// The passes with nothing masked (`Edit`), or with none of the block's first masks left (`Indel`), so far.
    edits: usize,
    /// The steps so far.
    steps: usize,
    /// `Indel`'s: which positions hold a mask the block began with, or the token that took its place; it moves with the position.
    first: Vec<bool>,
    /// `Indel`'s: the blocks it was fed, and what each position was given, by which a block that comes back is led elsewhere.
    seen: HashSet<Vec<u32>>,
    given: Vec<BTreeSet<u32>>,
}

impl Canvas {
    /// A new block of `b`: `given` tokens (fewer than a block's), then masks.
    pub fn new(b: &BlockSteps, given: &[u32]) -> Canvas {
        let mut ids = given.to_vec();
        ids.resize(b.size, b.mask);
        Canvas::over(ids, given.len(), b.mask)
    }

    fn over(ids: Vec<u32>, fixed: usize, mask: u32) -> Canvas {
        let first = ids.iter().enumerate().map(|(i, &t)| i >= fixed && t == mask).collect();
        let given = vec![BTreeSet::new(); ids.len()];
        Canvas { ids, fixed, mask, edits: 0, steps: 0, first, seen: HashSet::new(), given }
    }

    /// The steps the block has had.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Whether position `i` is masked: a mask among the given tokens is a token of the prompt.
    fn masked(&self, i: usize) -> bool {
        i >= self.fixed && self.ids[i] == self.mask
    }

    /// One step of `rule` over the rows of the pass that was fed `ids`. `never`: tokens `Confidence` does not write beside the mask (a model's edit tokens, which
    /// only `Indel` reads); `sampler`: the request's, where its tokens are drawn (`Confidence` alone).
    pub fn step(&mut self, rule: &Rule, rows: &Rows, never: Option<BlockEdits>, sampler: Option<&mut Sampler>) -> Result<Step> {
        if rows.len() != self.ids.len() {
            return crate::ffi::err(format!("{} rows of a block of {}", rows.len(), self.ids.len()));
        }
        self.steps += 1;
        match *rule {
            Rule::Confidence { threshold } => self.confidence(threshold, rows, never, sampler),
            Rule::Edit { threshold, edit, most } => self.edit((threshold, edit, most), rows),
            Rule::Indel { threshold, edit, most, tokens } => self.indel((threshold, edit, most), tokens, rows),
        }
    }

    /// The masked positions of `picks` to fill: those surer than `threshold`, or the surest (the first of equals) where none is.
    fn sure(picks: &[(usize, u32, f64)], threshold: f64) -> Vec<(usize, u32)> {
        let over: Vec<(usize, u32)> = picks.iter().filter(|p| p.2 > threshold).map(|p| (p.0, p.1)).collect();
        match over.is_empty() {
            true => surest(picks, 1),
            false => over,
        }
    }

    fn confidence(&mut self, threshold: f64, rows: &Rows, never: Option<BlockEdits>, mut sampler: Option<&mut Sampler>) -> Result<Step> {
        let mut not = vec![self.mask];
        not.extend(never.iter().flat_map(|e| [e.delete, e.split]));
        let mut picks = Vec::new();
        for i in (0..self.ids.len()).filter(|&i| self.masked(i)) {
            let (t, p) = rows.pick(i, &not, sampler.as_deref_mut())?;
            picks.push((i, t, p));
        }
        if picks.is_empty() {
            return Ok(Step::Settled { stands: true });
        }
        for (i, t) in Canvas::sure(&picks, threshold) {
            self.ids[i] = t;
        }
        Ok(match (0..self.ids.len()).any(|i| self.masked(i)) {
            true => Step::Again,
            false => Step::Settled { stands: false },
        })
    }

    fn edit(&mut self, (threshold, edit, most): (f64, f64, usize), rows: &Rows) -> Result<Step> {
        let (mut fill, mut write) = (Vec::new(), Vec::new());
        for i in self.fixed..self.ids.len() {
            let (t, p) = rows.pick(i, &[self.mask], None)?;
            match self.masked(i) {
                true => fill.push((i, t, p)),
                false if p > edit && t != self.ids[i] => write.push((i, t)),
                false => {}
            }
        }
        if fill.is_empty() {
            self.edits += 1;
            if self.edits > most {
                return Ok(Step::Settled { stands: true });
            }
        } else {
            write.extend(Canvas::sure(&fill, threshold));
        }
        if write.is_empty() {
            return Ok(Step::Settled { stands: true });
        }
        for (i, t) in write {
            self.ids[i] = t;
        }
        Ok(Step::Again)
    }

    fn indel(&mut self, (threshold, edit, most): (f64, f64, usize), tokens: BlockEdits, rows: &Rows) -> Result<Step> {
        let n = self.ids.len();
        let mut picks: Vec<(u32, f64)> = (0..n).map(|i| rows.pick(i, &[], None)).collect::<Result<_>>()?;
        let masked: Vec<bool> = (0..n).map(|i| self.masked(i)).collect();
        // (the block's first masks still masked, and the masks put in since)
        let first: Vec<bool> = (0..n).map(|i| masked[i] && self.first[i]).collect();
        let left = first.iter().filter(|&&x| x).count();
        let put_in = masked.iter().filter(|&&x| x).count() - left;
        if left == 0 {
            self.edits += 1;
        }
        let mut last = (most > 0 && self.edits >= most) || (most == 0 && left == 0) || self.steps > n + most;
        // (a first mask is not given the mask again, which would leave it as it was)
        if !last {
            for i in 0..n {
                if first[i] && picks[i].0 == self.mask {
                    picks[i] = rows.pick(i, &[self.mask], None)?;
                }
            }
        }
        let all: Vec<usize> = (0..n).filter(|&i| masked[i]).collect();
        let mut fill: Vec<usize> = match () {
            _ if last || left == 0 => all.clone(),
            // (one more than the masks put in, so that one of the first is among them)
            _ => {
                let over: Vec<usize> = all.iter().copied().filter(|&i| picks[i].1 > threshold).collect();
                match over.len() > put_in {
                    true => over,
                    false => {
                        let of: Vec<(usize, u32, f64)> = all.iter().map(|&i| (i, picks[i].0, picks[i].1)).collect();
                        surest(&of, put_in + 1).into_iter().map(|x| x.0).collect()
                    }
                }
            }
        };
        // (no pass for edits alone: the step that fills the last of the first masks is the last)
        if most == 0 && left > 0 && (0..n).all(|i| !first[i] || fill.contains(&i)) {
            (last, fill) = (true, all);
        }
        let mut write: Vec<usize> = (self.fixed..n).filter(|&i| !masked[i] && picks[i].1 > edit && picks[i].0 != self.ids[i]).collect();
        write.extend(fill);
        write.sort_unstable();
        if write.is_empty() {
            return Ok(Step::Settled { stands: true });
        }
        if last {
            let not = [self.mask, tokens.delete, tokens.split];
            for &i in &write {
                if not.contains(&picks[i].0) {
                    picks[i].0 = rows.pick(i, &not, None)?.0;
                }
            }
        } else if self.seen.contains(&self.ids) {
            // (the block was fed before: its least sure change is given a token it was not given yet)
            let changes: Vec<usize> = write.iter().copied().filter(|&i| picks[i].0 != self.ids[i]).collect();
            if let Some(i) = changes.into_iter().reduce(|a, b| if picks[b].1 < picks[a].1 { b } else { a }) {
                let mut not: Vec<u32> = self.given[i].iter().copied().collect();
                not.extend(first[i].then_some(self.mask));
                picks[i].0 = rows.pick(i, &not, None)?.0;
            }
        }
        self.seen.insert(self.ids.clone());
        let old = self.ids.clone();
        for &i in &write {
            self.given[i].insert(picks[i].0);
            self.ids[i] = picks[i].0;
        }
        let changed = self.ids != old;
        if write.iter().any(|&i| [tokens.delete, tokens.split].contains(&picks[i].0)) {
            self.relaid(&old, tokens);
        }
        Ok(match last {
            true => Step::Settled { stands: !changed },
            false => Step::Again,
        })
    }

    /// The block after a step that wrote an edit token: each position after the given ones that says `delete` taken out, each that says `split` a new mask and then
    /// the token it held before (`old`), and the block cut or filled with masks to its size.
    fn relaid(&mut self, old: &[u32], tokens: BlockEdits) {
        let n = self.ids.len();
        let mut out: Vec<(u32, bool)> = (0..self.fixed).map(|i| (old[i], self.first[i])).collect();
        for i in self.fixed..n {
            match self.ids[i] {
                t if t == tokens.delete => {}
                t if t == tokens.split => out.extend([(self.mask, false), (old[i], self.first[i])]),
                t => out.push((t, self.first[i])),
            }
        }
        out.resize(n, (self.mask, false));
        (self.ids, self.first) = out.into_iter().unzip();
    }
}

/// The `k` surest of `picks` (position, token, probability), the first of equals first.
fn surest(picks: &[(usize, u32, f64)], k: usize) -> Vec<(usize, u32)> {
    let mut by: Vec<&(usize, u32, f64)> = picks.iter().collect();
    by.sort_by(|a, b| b.2.total_cmp(&a.2));
    by.into_iter().take(k).map(|p| (p.0, p.1)).collect()
}

/// Why a request is not written in blocks: what it asks for turns on the tokens before each token, or on a step a token, and a block's tokens are chosen together.
/// None: nothing it asks is so.
pub fn refusal(o: &crate::sched::Reply, images: bool) -> Option<String> {
    use crate::sampler::Stage;
    let p = &o.params;
    let dynamic = p.runs(Stage::AdaptiveP) && p.order.contains(&Stage::AdaptiveP);
    let what = [
        (p.constraint.is_some() || p.calls.is_some(), "output held to a grammar (a JSON schema, a regular expression, a tool call held to its schema)"),
        (o.logprobs.is_some() || p.prompt_logprobs.is_some(), "log-probabilities"),
        (p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 || p.dry.is_some(), "penalties of repeated tokens"),
        (!p.logit_bias.is_empty() || !p.allowed.is_empty() || !p.bad_words.is_empty(), "a bias, an allowed list or forbidden words"),
        (p.min_tokens > 0, "a least length (min_tokens)"),
        (p.mirostat != 0 || dynamic, "mirostat or adaptive-p"),
        (p.thinking.as_ref().is_some_and(|t| t.budget.is_some()), "a thinking budget"),
        (!p.resume.is_empty(), "a reply another server began"),
        (o.adapter != 0, "a LoRA adapter"),
        (images, "images"),
    ];
    what.into_iter()
        .find(|w| w.0)
        .map(|w| format!("{} is not available with this model: it is a text diffusion model, which writes a block of tokens at a time", w.1))
}

/// What a sequence's next pass did.
#[derive(Clone, Debug, PartialEq)]
pub enum Turn {
    /// So many of its tokens ran whose keys and values were not in the cache: whole blocks of a prompt, or a block settled by a pass that was not fed it.
    Known(usize),
    /// A pass over the block being written, which goes on.
    Again,
    /// The block is settled: its tokens after the given ones. `stands`: the last pass's keys and values are the block's, to be kept once its tokens are the sequence's.
    Wrote { tokens: Vec<u32>, stands: bool },
}

/// A sequence as it is written in blocks, a pass a turn: its whole blocks run into the cache first, then a block of what is left of the prompt and masks, pass by pass.
pub struct Writer {
    b: BlockSteps,
    rule: Rule,
    canvas: Option<Canvas>,
}

impl Writer {
    /// Of a model that writes in the blocks `b`, by the rule `Rule::of` names (GLYD_DENOISE's where it is set), for a request whose tokens are drawn or not.
    pub fn new(b: BlockSteps, drawn: bool) -> Result<Writer> {
        Ok(Writer { b, rule: Rule::of(&b, std::env::var(SETTING).ok().as_deref())?.drawn(drawn), canvas: None })
    }

    /// The tokens from `done` on that the sequence's next pass runs, of a sequence of `len` tokens, where a pass takes `most`: whole known blocks, or the block to write.
    /// None: that block would end past the `window`, so the sequence ends here.
    pub fn next(&self, len: usize, done: usize, most: usize, window: usize) -> Option<usize> {
        let size = self.b.size;
        match (len / size * size).saturating_sub(done) {
            0 => (done + size <= window).then_some(size),
            known => Some(known.min((most / size * size).max(size))),
        }
    }

    /// The next pass of the sequence of `tokens` in `slot`, the first `done` of them in the cache, which has room for it (`next`).
    pub fn turn<B: ModelStep + ?Sized>(&mut self, be: &mut B, slot: i32, tokens: &[u32], done: usize, n: usize, sampler: Option<&mut Sampler>) -> Result<Turn> {
        let size = self.b.size;
        if done + size <= tokens.len() {
            be.block_pass(slot, done, &tokens[done..done + n], Read::Nothing)?;
            be.block_keep(slot, done, n)?;
            return Ok(Turn::Known(n));
        }
        let c = self.canvas.get_or_insert_with(|| Canvas::new(&self.b, &tokens[done..]));
        let rows = be.block_pass(slot, done, &c.ids, self.rule.reads(size, sampler.is_some()))?;
        let step = c.step(&self.rule, &rows, self.b.edits, sampler)?;
        match step {
            // (each rule settles a block within its passes: a block that goes on past them would go on for ever)
            Step::Again if c.steps() > self.rule.passes(size) => crate::ffi::err(format!("a block of {size} not settled in {} passes", c.steps())),
            Step::Again => Ok(Turn::Again),
            Step::Settled { stands } => {
                let c = self.canvas.take().expect("the block just stepped");
                Ok(Turn::Wrote { tokens: c.ids[c.fixed..].to_vec(), stands })
            }
        }
    }

    /// A block's tokens.
    pub fn size(&self) -> usize {
        self.b.size
    }
}

/// A reply of one sequence alone, in the empty slot `slot` (`glyd run`'s): `each` told every token as its block is settled, until it says to stop.
pub fn reply(be: &mut dyn ModelStep, slot: i32, prompt: &[u32], o: &Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, Finish)> {
    if let Some(why) = refusal(o, false) {
        return Err(Error::of(Kind::Request, why));
    }
    let Some(b) = be.blocks() else { return crate::ffi::err("this model does not write in blocks") };
    let drawn = !o.params.greedy();
    let (mut w, mut sampler) = (Writer::new(b, drawn)?, drawn.then(|| Sampler::new(o.params.clone(), prompt)));
    let (eos, window, most) = (be.eos(), be.window(), be.part());
    let (mut tokens, mut done) = (prompt.to_vec(), 0);
    loop {
        let Some(n) = w.next(tokens.len(), done, most, window) else { return Ok((tokens.split_off(prompt.len()), Finish::Length)) };
        if !be.grow(slot, done + n)? {
            return crate::ffi::err(format!("the cache has no room for {} tokens", done + n));
        }
        match w.turn(be, slot, &tokens, done, n, sampler.as_mut())? {
            Turn::Known(n) => done += n,
            Turn::Again => {}
            Turn::Wrote { tokens: new, stands } => {
                for tok in new {
                    if !o.ignore_eos && eos.contains(&(tok as i64)) || o.stop_ids.contains(&tok) {
                        return Ok((tokens.split_off(prompt.len()), Finish::Stop));
                    }
                    tokens.push(tok);
                    if !each(tok) {
                        return Ok((tokens.split_off(prompt.len()), Finish::Stopped));
                    }
                    if tokens.len() - prompt.len() >= o.max_new {
                        return Ok((tokens.split_off(prompt.len()), Finish::Length));
                    }
                }
                if stands {
                    be.block_keep(slot, done, b.size)?;
                    done += b.size;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: u32 = 0;
    const D: u32 = 1;
    const S: u32 = 2;
    const EDITS: BlockEdits = BlockEdits { delete: D, split: S };

    /// The source's own table (its test's `make_logits`): a row's tokens from the likeliest on, at logits of 10, 9, ..., the other tokens of 12 at -20.
    fn rows(of: &[&[u32]]) -> Rows {
        Rows::Whole(
            of.iter()
                .map(|r| {
                    let mut v = vec![-20f32; 12];
                    r.iter().enumerate().for_each(|(k, &t)| v[t as usize] = 10.0 - k as f32);
                    v
                })
                .collect(),
        )
    }

    /// Rows of zeros but for the entries named: (position, token, logit).
    fn zeros(n: usize, of: &[(usize, u32, f32)]) -> Rows {
        let mut r = vec![vec![0f32; 12]; n];
        of.iter().for_each(|&(i, t, x)| r[i][t as usize] = x);
        Rows::Whole(r)
    }

    fn indel(threshold: f64, edit: f64, most: usize) -> Rule {
        Rule::Indel { threshold, edit, most, tokens: EDITS }
    }

    /// A block of these tokens, the given ones up to the first mask, as the source finds a prompt's end.
    fn block(ids: &[u32]) -> Canvas {
        Canvas::over(ids.to_vec(), ids.iter().take_while(|&&t| t != M).count(), M)
    }

    fn step(c: &mut Canvas, rule: Rule, r: &Rows) -> Step {
        c.step(&rule, r, None, None).unwrap()
    }

    /// The confidence rule: every position over the threshold, else the surest alone; the given tokens stay; the mask is never written; and a block of n masks is
    /// settled within n passes.
    #[test]
    fn the_confident_positions_are_filled_or_the_surest_one() {
        // (a logit of 6 among twelve is a probability of 0.973, of 5 of 0.931, of 4 of 0.832)
        let mut c = block(&[3, M, M, M]);
        let r = zeros(4, &[(0, 9, 9.0), (1, 5, 6.0), (2, 6, 4.0), (3, 7, 6.0)]);
        assert_eq!((step(&mut c, Rule::CONFIDENCE, &r), &c.ids[..]), (Step::Again, &[3, 5, M, 7][..]));
        assert_eq!((step(&mut c, Rule::CONFIDENCE, &r), &c.ids[..]), (Step::Settled { stands: false }, &[3, 5, 6, 7][..]));
        assert_eq!(step(&mut c, Rule::CONFIDENCE, &r), Step::Settled { stands: true });
        let mut c = block(&[3, M, M, M]);
        let r = zeros(4, &[(1, 5, 4.0), (2, 6, 5.0), (3, 7, 5.0)]);
        step(&mut c, Rule::CONFIDENCE, &r);
        assert_eq!(c.ids, [3, M, 6, M]);
        // (the mask the likeliest everywhere, and an edit token next: neither is written)
        let (mut c, r, mut n) = (block(&[M; 4]), rows(&[&[M, D, 5][..]; 4]), 0);
        while let Step::Again = c.step(&Rule::CONFIDENCE, &r, Some(EDITS), None).unwrap() {
            n += 1;
            assert!(n < Rule::CONFIDENCE.passes(4));
        }
        assert_eq!(c.ids, [5; 4]);
    }

    /// The list of the likeliest tokens gives what the whole rows give.
    #[test]
    fn the_likeliest_tokens_stand_for_the_rows() {
        let whole = zeros(3, &[(0, 5, 6.0), (0, M, 7.0), (1, 6, 4.0), (2, 7, 6.0)]);
        let Rows::Whole(w) = &whole else { unreachable!() };
        let list = Rows::Likeliest(
            w.iter()
                .map(|r| {
                    let lse = crate::sampler::log_sum_exp(r);
                    let mut v: Vec<(u32, f64)> = r.iter().enumerate().map(|(t, &x)| (t as u32, x as f64 - lse)).collect();
                    v.sort_by(|a, b| b.1.total_cmp(&a.1));
                    v
                })
                .collect(),
        );
        for rule in [Rule::CONFIDENCE, Rule::EDIT, indel(0.5, 0.0, 2)] {
            let (mut a, mut b) = (block(&[M; 3]), block(&[M; 3]));
            for _ in 0..3 {
                assert_eq!((step(&mut a, rule, &whole), a.ids.clone()), (step(&mut b, rule, &list), b.ids.clone()), "{rule:?}");
            }
        }
        assert_eq!((Rule::EDIT.reads(32, false), Rule::EDIT.reads(32, true)), (Read::Likeliest, Read::Whole));
        assert_eq!((indel(0.5, 0.0, 16).reads(32, false), indel(0.5, 0.0, 16).reads(64, false)), (Read::Likeliest, Read::Whole));
    }

    /// The editing rule: a filled position takes another likeliest token over the edit threshold, a pass that changes nothing settles the block with its keys and
    /// values standing, and so does the pass after the most edits.
    #[test]
    fn the_edit_rule_changes_filled_positions_until_nothing_moves() {
        let mut c = block(&[3, M, M]);
        assert_eq!((step(&mut c, Rule::EDIT, &rows(&[&[9], &[5], &[6]])), &c.ids[..]), (Step::Again, &[3, 5, 6][..]));
        assert_eq!((step(&mut c, Rule::EDIT, &rows(&[&[9], &[7], &[6]])), &c.ids[..]), (Step::Again, &[3, 7, 6][..]));
        assert_eq!(step(&mut c, Rule::EDIT, &rows(&[&[9], &[7], &[6]])), Step::Settled { stands: true });
        let rule = Rule::Edit { threshold: 0.5, edit: 0.0, most: 2 };
        let mut c = block(&[3, M]);
        step(&mut c, rule, &rows(&[&[3], &[5]]));
        for t in [6, 7] {
            assert_eq!(step(&mut c, rule, &rows(&[&[3], &[t]])), Step::Again);
        }
        assert_eq!((step(&mut c, rule, &rows(&[&[3], &[8]])), &c.ids[..]), (Step::Settled { stands: true }, &[3, 7][..]));
    }

    /// The source's structural edits, by its numbers.
    #[test]
    fn deleted_and_split_positions_move_the_rest_of_the_block() {
        let (t, f) = (true, false);
        let laid = |old: [u32; 6], new: [u32; 6], first: [bool; 6]| {
            let mut c = Canvas { first: first.to_vec(), ids: new.to_vec(), ..Canvas::over(old.to_vec(), 2, M) };
            c.relaid(&old, EDITS);
            (c.ids, c.first)
        };
        assert_eq!(laid([D, S, 3, 4, 5, 6], [D, S, D, D, D, D], [f; 6]), (vec![D, S, M, M, M, M], vec![f; 6]));
        assert_eq!(laid([D, S, 3, 4, 5, 6], [D, S, S, S, S, S], [f, f, t, f, t, f]), (vec![D, S, M, 3, M, 4], vec![f, f, f, t, f, f]));
        let old = [D, S, 3, 4, 5, 6, M, M];
        let mut c = Canvas { first: vec![f, f, t, f, t, f, f, f], ids: vec![D, S, 3, D, S, 6, M, M], ..Canvas::over(old.to_vec(), 2, M) };
        c.relaid(&old, EDITS);
        assert_eq!((c.ids, c.first), (vec![D, S, 3, M, 5, 6, M, M], vec![f, f, t, f, t, f, f, f]));
        // (in a step: the split and the deleted position's flags move with them)
        let mut c = block(&[3, M, M, M, M]);
        step(&mut c, indel(0.5, 0.0, 2), &rows(&[&[3], &[S, 5], &[D, 6], &[7], &[8]]));
        assert_eq!((c.ids, c.first), (vec![3, M, M, 7, 8], vec![f, f, t, t, t]));
    }

    /// The source's selection tables: a first mask is not given the mask, its fallback's own probability counts, one of the first masks is among those filled, and
    /// an edit is held to its threshold.
    #[test]
    fn the_indel_rule_selects_as_its_source() {
        let mut c = block(&[3, M, 4]);
        assert_eq!((step(&mut c, indel(1.1, 0.0, 2), &rows(&[&[3], &[M, 5], &[4]])), c.ids), (Step::Again, vec![3, 5, 4]));
        let mut c = block(&[3, M, M, 4]);
        step(&mut c, indel(0.6, 0.0, 2), &zeros(4, &[(0, 3, 10.0), (1, M, 10.0), (2, 6, 4.0), (3, 4, 10.0)]));
        assert_eq!(c.ids, [3, M, 6, 4]);
        let mut c = Canvas { first: vec![false, true, true, false, false], ..block(&[3, M, M, M, M]) };
        step(&mut c, indel(1.1, 0.0, 2), &zeros(5, &[(0, 3, 10.0), (3, 7, 9.0), (4, 8, 8.0), (1, 5, 7.0), (2, 6, 6.0)]));
        assert_eq!(c.ids, [3, 5, M, 7, 8]);
        let mut c = block(&[3, M, 4, 4]);
        assert_eq!(step(&mut c, indel(1.1, 0.0, 2), &rows(&[&[3], &[S, 5], &[4], &[4]])), Step::Again);
        assert_eq!((c.ids, c.first), (vec![3, M, M, 4], vec![false, false, true, false]));
        let mut c = Canvas { first: vec![false; 4], ..block(&[3, M, M, M]) };
        step(&mut c, indel(0.5, 0.0, 2), &rows(&[&[3], &[M, 5], &[M, 6], &[M, 7]]));
        assert_eq!((c.ids, c.edits), (vec![3, M, M, M], 1));
        let mut c = block(&[3, M, 4, M]);
        step(&mut c, indel(0.5, 0.9, 2), &zeros(4, &[(0, 5, 10.0), (1, 7, 10.0), (2, 6, 0.1), (3, 8, 10.0)]));
        assert_eq!(c.ids, [3, 7, 4, 8]);
        let mut c = block(&[3, M, 4, M]);
        step(&mut c, indel(0.5, 0.9, 2), &rows(&[&[5], &[7], &[6], &[8]]));
        assert_eq!(c.ids, [3, 7, 6, 8]);
    }

    /// The source's endings: the last step writes none of the three tokens, whether the edits or the steps ran out, and is followed by a pass of the block as it is;
    /// a block nothing changes is settled at once; and a block that comes back is given a token it was not given.
    #[test]
    fn the_indel_rule_ends_as_its_source() {
        let mut c = Canvas { first: vec![false; 4], ..block(&[3, M, M, 4]) };
        let done = step(&mut c, indel(0.5, 0.0, 1), &rows(&[&[D, 8], &[M, 5], &[D, 6], &[S, 7]]));
        assert_eq!((done, c.ids), (Step::Settled { stands: false }, vec![3, 5, 6, 7]));
        let mut c = Canvas { steps: 5, ..block(&[3, M, M]) };
        let low = zeros(3, &[(0, 3, 1.0), (1, M, 0.3), (1, S, 0.2), (1, 5, 0.1), (2, M, 0.4), (2, D, 0.3), (2, 6, 0.2)]);
        assert_eq!((step(&mut c, indel(0.5, 0.0, 2), &low), c.ids), (Step::Settled { stands: false }, vec![3, 5, 6]));
        let mut c = block(&[3, 4, 5]);
        assert_eq!(step(&mut c, indel(0.5, 0.0, 2), &rows(&[&[3], &[4], &[5]])), Step::Settled { stands: true });
        // (no passes for edits alone: the step that fills the last first mask ends the block)
        let mut c = block(&[3, M, 4]);
        let done = step(&mut c, indel(0.5, 0.0, 0), &rows(&[&[3], &[S, 6], &[D, 7]]));
        assert_eq!((done, c.ids, c.edits), (Step::Settled { stands: false }, vec![3, 6, 7], 0));
        let mut c = block(&[3, M, 4]);
        c.seen.insert(vec![3, M, 4]);
        c.given[1].insert(5);
        step(&mut c, indel(1.1, 0.0, 2), &rows(&[&[3], &[5, M, 6], &[4]]));
        assert_eq!((c.ids, c.given[1].iter().copied().collect::<Vec<_>>()), (vec![3, 6, 4], vec![5, 6]));
    }

    /// A mask among the given tokens is the prompt's: it stays, and only the masks after them are filled.
    #[test]
    fn a_mask_the_prompt_holds_is_a_token_of_it() {
        let b = BlockSteps { size: 4, mask: M, edits: Some(EDITS) };
        for rule in [Rule::CONFIDENCE, Rule::EDIT, Rule::of(&b, None).unwrap()] {
            let (mut c, mut n) = (Canvas::new(&b, &[M, 3]), 0);
            while let Step::Again = step(&mut c, rule, &rows(&[&[7][..]; 4])) {
                n += 1;
                assert!(n <= rule.passes(4), "{rule:?}");
            }
            assert_eq!(c.ids, [M, 3, 7, 7], "{rule:?}");
        }
    }

    /// A draw: the token is the sampler's own of the row without the mask, and its probability is the row's at a temperature of one.
    #[test]
    fn a_drawn_token_is_as_sure_as_the_model_was() {
        let r = zeros(1, &[(0, M, 9.0), (0, 5, 3.0), (0, 6, 2.0)]);
        let p = crate::sampler::Params { temperature: 0.7, seed: 7, ..Default::default() };
        let (mut a, mut b) = (Sampler::new(p.clone(), &[]), Sampler::new(p, &[]));
        let Rows::Whole(w) = &r else { unreachable!() };
        let mut bare = w[0].clone();
        bare[M as usize] = f32::NEG_INFINITY;
        let sum: f64 = w[0].iter().map(|&x| (x as f64).exp()).sum();
        for _ in 0..20 {
            let (t, q) = r.pick(0, &[M], Some(&mut a)).unwrap();
            assert_eq!(t, b.sample(&bare));
            assert!(t != M && (q - (w[0][t as usize] as f64).exp() / sum).abs() < 1e-6);
        }
    }

    #[test]
    fn a_rule_is_the_models_or_the_one_named() {
        let (plain, edits) = (BlockSteps { size: 32, mask: M, edits: None }, BlockSteps { size: 32, mask: M, edits: Some(EDITS) });
        assert_eq!((Rule::of(&plain, None).unwrap(), Rule::of(&edits, None).unwrap()), (Rule::CONFIDENCE, Rule::indel(EDITS)));
        assert_eq!((Rule::of(&plain, Some("edit")).unwrap(), Rule::of(&edits, Some("confidence")).unwrap()), (Rule::EDIT, Rule::CONFIDENCE));
        assert_eq!(Rule::indel(EDITS).drawn(true), Rule::CONFIDENCE);
        for (b, a) in [(&plain, "indel"), (&edits, "edit"), (&plain, "other")] {
            assert!(Rule::of(b, Some(a)).unwrap_err().msg.contains(a));
        }
    }

    /// A made-up model that writes in blocks of 4 (the mask 0): the token of position p is `4 + p % 7`, or `END` at `end`. A pass over a block is sure of the first two masked
    /// positions alone, so a block takes two passes. It holds what each slot kept, and stops a test whose pass does not go on from it.
    struct Blocks {
        kept: Vec<Vec<u32>>,
        last: Vec<(usize, Vec<u32>)>,
        room: usize,
        end: usize,
        edits: Option<BlockEdits>,
        passes: usize,
        read: Vec<Read>,
    }

    const END: u32 = 3;

    impl Blocks {
        fn new(slots: usize) -> Blocks {
            Blocks {
                kept: vec![Vec::new(); slots],
                last: vec![(0, Vec::new()); slots],
                room: usize::MAX,
                end: usize::MAX,
                edits: None,
                passes: 0,
                read: Vec::new(),
            }
        }
        fn said(&self, p: usize) -> u32 {
            if p == self.end {
                END
            } else {
                4 + (p % 7) as u32
            }
        }
    }

    impl ModelStep for Blocks {
        fn window(&self) -> usize {
            64
        }
        fn chunk(&self) -> usize {
            10
        }
        fn pages(&self) -> usize {
            0
        }
        fn slots(&self) -> Option<usize> {
            Some(self.kept.len())
        }
        fn grow(&mut self, slot: i32, upto: usize) -> Result<bool> {
            let others: usize = self.kept.iter().enumerate().filter(|k| k.0 != slot as usize).map(|k| k.1.len()).sum();
            Ok(others + upto <= self.room)
        }
        fn eos(&self) -> Vec<i64> {
            vec![END as i64]
        }
        fn blocks(&self) -> Option<BlockSteps> {
            Some(BlockSteps { size: 4, mask: M, edits: self.edits })
        }
        fn block_pass(&mut self, slot: i32, start: usize, tokens: &[u32], read: Read) -> Result<Rows> {
            assert_eq!(self.kept[slot as usize].len(), start, "a pass goes on from what is kept");
            assert!(!tokens.is_empty() && tokens.len() % 4 == 0 && tokens.len() <= 10, "whole blocks within a pass");
            assert!(read != Read::Nothing || !tokens.contains(&M), "a pass that is not read is of known tokens");
            (self.passes, self.last[slot as usize]) = (self.passes + 1, (start, tokens.to_vec()));
            self.read.push(read);
            let first = tokens.iter().position(|&t| t == M).unwrap_or(tokens.len());
            let row = |i: usize| (self.said(start + i), if i < first + 2 { 0.0 } else { (0.5f64).ln() });
            Ok(match read {
                Read::Nothing => Rows::Nothing,
                Read::Likeliest => Rows::Likeliest((0..tokens.len()).map(|i| vec![row(i)]).collect()),
                Read::Whole => Rows::Whole(
                    (0..tokens.len())
                        .map(|i| {
                            let mut v = vec![-40f32; 12];
                            v[row(i).0 as usize] = 0.0;
                            v
                        })
                        .collect(),
                ),
            })
        }
        fn block_keep(&mut self, slot: i32, start: usize, n: usize) -> Result<()> {
            let (at, tokens) = &self.last[slot as usize];
            assert!(*at == start && n <= tokens.len() && !tokens[..n].contains(&M), "what is kept is what ran, with nothing masked");
            self.kept[slot as usize].extend_from_slice(&tokens[..n]);
            Ok(())
        }
        fn prefill(&mut self, _: &[i32], _: usize, _: &[u32], _: bool) -> Result<Option<crate::sched::Sample>> {
            panic!("a prompt pass of a model that writes in blocks")
        }
        fn decode(&mut self, _: &[crate::sched::Row]) -> Result<Vec<crate::sched::Sample>> {
            panic!("a decode step of a model that writes in blocks")
        }
        fn logits(&mut self, _: usize) -> Result<Vec<f32>> {
            panic!("a step's row of a model that writes in blocks")
        }
        fn release(&mut self, slots: &[i32]) -> Result<()> {
            slots.iter().for_each(|&s| self.kept[s as usize].clear());
            Ok(())
        }
    }

    fn asked(max_new: usize) -> Reply {
        let params = crate::sampler::Params { temperature: 0.0, ..Default::default() };
        Reply { params, max_new, ignore_eos: false, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 }
    }

    fn send(s: &mut crate::sched::Sched<Blocks>, prompt: Vec<u32>, reply: Reply) -> std::sync::mpsc::Receiver<crate::sched::Ev> {
        let (out, rx) = std::sync::mpsc::channel();
        s.submit(crate::sched::Submit {
            prompt,
            reply,
            out,
            abort: Default::default(),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        rx
    }

    use crate::sched::tests::{collect, run};
    use crate::sched::{Ev, Sched};

    /// Requests on the scheduler, more than it has slots: each reply is the model's tokens from the prompt's end on, cut where its most tokens or an end token comes inside
    /// a block, whatever of the prompt's last block was given; and the reply of one sequence alone is the same.
    #[test]
    fn replies_end_inside_a_block() {
        let want = |from: usize, n: usize| (from..from + n).map(|p| 4 + (p % 7) as u32).collect::<Vec<_>>();
        let prompt = |n: usize| vec![9u32; n];
        for end in [usize::MAX, 18] {
            let mut b = Blocks::new(2);
            b.end = end;
            let mut s = Sched::new(b, 2);
            let asks = [(1usize, 5usize), (4, 4), (6, 9), (11, 1), (13, 30)];
            let rx: Vec<_> = asks.iter().map(|&(p, n)| send(&mut s, prompt(p), asked(n))).collect();
            run(&mut s);
            for (&(p, n), rx) in asks.iter().zip(&rx) {
                let (n, fin) = if p + n > end { (end - p, Finish::Stop) } else { (n, Finish::Length) };
                assert_eq!(collect(rx), (want(p, n), fin), "{p} given, {n} asked, the end at {end}");
                let (mut alone, mut told) = (Blocks::new(1), Vec::new());
                alone.end = end;
                let got = reply(&mut alone, 0, &prompt(p), &asked(asks.iter().find(|a| a.0 == p).unwrap().1), &mut |t| {
                    told.push(t);
                    true
                });
                assert_eq!(got.unwrap(), (want(p, n), fin));
                assert_eq!(told, want(p, n));
            }
        }
    }

    /// A block's tokens are sent together, once it is settled: none after its first pass, all after its second. And the sequence ends where a whole block has no room left in the context.
    #[test]
    #[cfg(feature = "dev")]
    fn a_block_is_sent_whole_and_the_context_ends_on_one() {
        let mut s = Sched::new(Blocks::new(1), 1);
        let rx = send(&mut s, vec![9; 4], asked(100));
        let mut sent = Vec::new();
        while !s.idle() {
            s.tick().unwrap();
            s.delivered();
            sent.push(rx.try_iter().filter(|e| matches!(e, Ev::Token(_))).count());
        }
        // (the prompt's block, then for each block two passes and, the last having been fed masks, the settled block's own)
        assert_eq!(sent[..7], [0, 0, 4, 0, 0, 4, 0]);
        assert_eq!(sent.iter().sum::<usize>(), 60, "64 positions, 4 of them the prompt's");
        // (a prompt whose last block has no room: ended with what fits)
        let mut s = Sched::new(Blocks::new(1), 1);
        let rx = send(&mut s, vec![9; 62], asked(100));
        run(&mut s);
        assert_eq!(collect(&rx).0.len(), 2);
    }

    /// Two sequences whose room does not hold both: one is sent back and runs again from its tokens, and both say what they say alone.
    #[test]
    fn a_sequence_sent_back_goes_on_with_its_block() {
        let mut b = Blocks::new(2);
        b.room = 32;
        let mut s = Sched::new(b, 2);
        let rx = [send(&mut s, vec![9; 5], asked(20)), send(&mut s, vec![9; 6], asked(18))];
        run(&mut s);
        assert_eq!(collect(&rx[0]).0, (5..25).map(|p| 4 + p % 7).collect::<Vec<u32>>());
        assert_eq!(collect(&rx[1]).0, (6..24).map(|p| 4 + p % 7).collect::<Vec<u32>>());
    }

    /// A temperature reads whole rows and draws from them; a request without one reads the likeliest.
    #[test]
    fn a_temperature_draws_from_the_whole_row() {
        for t in [0.0, 0.7] {
            let mut b = Blocks::new(1);
            let mut o = asked(6);
            o.params.temperature = t;
            let got = reply(&mut b, 0, &[9; 4], &o, &mut |_| true).unwrap().0;
            assert_eq!(got, (4..10).map(|p| 4 + p % 7).collect::<Vec<u32>>());
            let read = if t > 0.0 { Read::Whole } else { Read::Likeliest };
            assert!(b.read.contains(&read) && b.read.iter().all(|r| [read, Read::Nothing].contains(r)), "{:?}", b.read);
        }
    }

    /// What does not go with blocks is refused by name before it runs, and leaves the scheduler as it was.
    #[test]
    fn what_blocks_do_not_take_is_refused_by_name() {
        let mut s = Sched::new(Blocks::new(1), 1);
        let cases: [(&str, fn(&mut Reply)); 6] = [
            ("log-probabilities", |o| o.logprobs = Some(0)),
            ("penalties", |o| o.params.repetition_penalty = 1.1),
            ("a bias", |o| o.params.logit_bias = vec![(5, 1.0)]),
            ("min_tokens", |o| o.params.min_tokens = 2),
            ("mirostat", |o| o.params.mirostat = 2),
            ("LoRA", |o| o.adapter = 1),
        ];
        for (word, set) in cases {
            let mut o = asked(4);
            set(&mut o);
            let e = reply(&mut Blocks::new(1), 0, &[9], &o, &mut |_| true).unwrap_err();
            assert!(e.msg.contains(word) && e.msg.contains("text diffusion"), "{}", e.msg);
            let rx = send(&mut s, vec![9], o);
            assert!(s.idle(), "{word}");
            match rx.recv().unwrap() {
                Ev::End(Err(e)) => assert!(e.msg.contains(word) && e.kind == Kind::Request, "{}", e.msg),
                _ => panic!("{word}: not refused"),
            }
        }
        let rx = send(&mut s, vec![9], asked(4));
        run(&mut s);
        assert_eq!(collect(&rx).0.len(), 4);
    }
}
