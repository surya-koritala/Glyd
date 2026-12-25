//! A draft model of any family the executor loads (#145, src/draft.rs `Drafter`): a smaller model with the served model's tokenizer, loaded on the same GPU as
//! an engine of its own with one sequence, proposes a round's tokens greedily, a decode step each, from its own cache of the sequence. The served model checks
//! them in one verify pass as it checks prompt lookup's (`Dyn::lookup_round`), so the reply's tokens are the served model's whatever the draft model says.
//!
//! Its cache holds the tokens the served model holds (the round's last token excepted), and no draft: before a round it reads what the served model kept
//! since its last round (a prompt's chunk), then its per-sequence states (recurrent states, convolution windows) are copied aside, its drafts made a step
//! each, and the states put back and its length set back, so that the keys and values its drafts wrote are written over by the next round's tokens before any
//! step reads them. A sequence that is not the one it holds (another request) starts it again from its first token.

use super::Dyn;
use crate::dev::{copy_d2d_async, Buf};
use crate::ffi::Result;

pub struct DraftModel {
    e: Box<Dyn>,
    /// The tokens its cache holds, in order (a prefix of the drafted sequence's).
    held: Vec<u32>,
    /// Its per-sequence states as they were before a round's drafts (`Dyn::states`, the same sizes).
    snap: Vec<Buf>,
    /// The served model's vocabulary: a draft past it (a draft model's padded head) ends the draft there.
    vocab: usize,
    /// The most tokens it drafts a round (`--draft-tokens`; a verify pass's rows bound it too).
    most: usize,
    name: String,
    /// Its prompts' tokens read (catching up with the served model) and its decode steps (drafts), for the start's and a check's counts.
    pub read: u64,
    pub steps: u64,
}

impl DraftModel {
    /// `e` (a loaded engine of one sequence, `name` as the start says it) drafting at most `most` tokens a round for a served model of `vocab` tokens.
    /// Refused in words where it cannot draft: an engine in stages, or one that drafts itself.
    pub fn new(e: Dyn, name: &str, vocab: usize, most: usize) -> std::result::Result<DraftModel, String> {
        if !e.stage.first || !e.stage.last {
            return Err(format!("the draft model {name} is not drafted with in stages"));
        }
        if e.draft.is_some() {
            return Err(format!("the draft model {name} has a draft model of its own"));
        }
        let snap = Buf::zeroed_parts(&e.states.iter().map(|b| b.bytes).collect::<Vec<_>>()).map_err(|x| format!("the draft model {name}: {}", x.msg))?;
        Ok(DraftModel { e: Box::new(e), held: Vec::new(), snap, vocab, most: most.max(1), name: name.to_string(), read: 0, steps: 0 })
    }

    /// The GPU bytes its weights take.
    pub fn weights_bytes(&self) -> usize {
        self.e.weights_bytes()
    }

    /// The tokens it holds of a sequence.
    pub fn capacity(&self) -> usize {
        self.e.ctx
    }
}

impl crate::draft::Drafter for DraftModel {
    /// Up to `k` greedy tokens of the draft model after `ctx`: its cache brought to `ctx` less its last token (from its first token where it held another
    /// sequence), then a step from the last token and one from each draft. Nothing where `ctx` has a token past its vocabulary or its cache has no room.
    fn propose(&mut self, ctx: &[u32], k: usize) -> Result<Vec<u32>> {
        let Some((&last, before)) = ctx.split_last() else { return Ok(Vec::new()) };
        let k = k.min(self.most);
        let e = &mut *self.e;
        let dv = e.desc().vocab;
        if k == 0 || before.len() + 1 + k > e.ctx || ctx.iter().any(|&t| t as usize >= dv) {
            return Ok(Vec::new());
        }
        let same = self.held.iter().zip(before).take_while(|(a, b)| a == b).count();
        if same < self.held.len() {
            e.reset()?;
            self.held.clear();
        }
        if self.held.len() < before.len() {
            e.prefill(&before[self.held.len()..])?;
            self.read += (before.len() - self.held.len()) as u64;
            self.held.extend_from_slice(&before[self.held.len()..]);
        }
        e.dev.make_current()?;
        // (its states before the drafts, put back after them: the draft model's cache then holds the served model's tokens alone)
        for (o, b) in self.snap.iter().zip(&e.states) {
            // SAFETY: two live buffers of b's size; the stream orders the copy before the steps.
            unsafe { copy_d2d_async(o.ptr, b.ptr, b.bytes, e.dev.stream)? };
        }
        let n0 = e.n;
        let mut out = Vec::with_capacity(k);
        let mut t = last;
        let r = (|| {
            for _ in 0..k {
                t = e.step(t)?.token;
                self.steps += 1;
                if t as usize >= self.vocab {
                    break;
                }
                out.push(t);
            }
            Ok(())
        })();
        for (b, o) in e.states.iter().zip(&self.snap) {
            // SAFETY: as above.
            unsafe { copy_d2d_async(b.ptr, o.ptr, b.bytes, e.dev.stream)? };
        }
        e.dev.sync()?;
        e.set_seq_n(e.seq, n0);
        r.map(|()| out)
    }

    fn name(&self) -> &'static str {
        "a draft model"
    }
}

impl DraftModel {
    /// Its name as the start says it (the directory or repo it was loaded from).
    pub fn said(&self) -> &str {
        &self.name
    }
}
