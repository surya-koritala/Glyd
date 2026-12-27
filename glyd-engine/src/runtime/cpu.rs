//! The CPU backend (ROADMAP V4, #189): a model of a described family run whole on the computer's CPU, by the reference of the layer kinds
//! (`runtime::reference`). Its weights are held as the release stores them (a bf16 matrix as bf16, a quantized checkpoint's matrices decoded as the
//! reference decodes them), every product is summed in f64 in a fixed order, and the logits are the reference's own, the same bits on every computer:
//! `logitscheck --cpu-backend` holds every case's random model to its reference fixture through this step, row by row to the bit. Correct and slow:
//! nothing here is tuned. A product of 2^19 weights or more has its rows over the computer's cores, as the reference does; there is no SIMD of its own.
//! A sequence's keys, values and recurrent states stay between steps (the reference's caches by slot), so a decode step runs the one new token and
//! reads the positions before it from them, never running them again.
//!
//! It is a scheduler's step of a sequence a slot (`ModelStep` in slot mode; `serve --users N`: N slots, each row of a step run alone, one after another)
//! and the `Gen` of `run`'s one answer and chat. `glyd run` and `glyd serve` load it with `--device cpu`, and where no GPU is found (src/cli.rs
//! `load_cpu`). What it refuses, in words: a model whose description the reference does not run (its loader's refusal, named), a prompt with images, a
//! prompt longer than its context.
//!
//! At a lossy level (kestrel, linnet, wren) and from a saved directory it runs the save's packs decoded on the CPU (`load_saved`): the level's own values,
//! the reference's arithmetic. Hummingbird is the GPU's (`plan::CPU_NO_HUMMINGBIRD`).

use crate::ffi::{err, Error, Result};
use crate::runtime::config::{eos_ids, ModelConfig};
use crate::runtime::reference::model::{described_source, RefModel};
use crate::sched::{Finish, ModelStep, Reply, Row, Sample};
use std::path::Path;

/// The most prompt tokens a pass of the CPU backend takes (the scheduler cuts a longer prompt into chunks of it): the reference runs a pass's tokens one
/// after another in each block, so a chunk's size changes no bit of what it computes, and this only bounds the memory of a pass's rows.
pub const CHUNK: usize = 512;

/// The context the CPU backend takes where none is asked: every decode step reads all the positions before it, in f64, and a long conversation on a CPU
/// is slow before it is large. `--context N` asks for more, up to the model's own.
pub const CPU_CTX: usize = 8192;

/// What `run` and `serve` say of the CPU backend once, before it loads.
pub const SLOW_WORDS: &str = "the CPU backend: the engine's reference arithmetic, correct and slow (a few tokens a second for a model of 1B parameters, \
     fewer for a larger one; nothing on it is tuned yet)";

/// What the CPU backend says of a prompt with images: its model's vision tower is not run on the CPU yet.
pub const NO_IMAGES: &str = "the CPU backend reads text alone: a model's vision tower does not run on the CPU yet";

/// A model on the CPU backend, its sequences' places (a slot each), and the last step's logits.
pub struct CpuModel {
    m: RefModel,
    eos: Vec<i64>,
    vocab: usize,
    ctx: usize,
    /// The most prompt tokens a pass takes (`CHUNK`, at most the context).
    chunk: usize,
    /// Each slot's sequence (`set_users`: one where none is asked).
    seqs: Vec<Seq>,
    /// The last pass's logits, a row each (a decode step's rows in order; a prompt chunk's last token).
    rows: Vec<Vec<f32>>,
}

/// A slot's sequence: its next position, and its prompt's end.
#[derive(Clone, Copy, Debug, Default)]
struct Seq {
    /// The tokens the sequence holds (its next position).
    held: usize,
    /// The sequence's prompt's length (`ModelStep::prompt_len`), which an attention whose window keeps the prompt reads: told to the model before the first
    /// token after the prompt, as the reference's own runs tell it (`RefModel::prompt_is`).
    prompt: Option<usize>,
    told: bool,
}

/// Engram's compressed vocabulary (the directory's map, else its tokenizer's: src/tok.rs `engram_map`) into the reference's Engram blocks (role
/// `ngram_map`), where the model in `dir` has them.
pub fn put_token_map(m: &mut RefModel, dir: &Path) -> Result<()> {
    use crate::runtime::kinds::{Body, NgramForm};
    let Some(g) = m.layers.iter().find_map(|l| match l.block.body {
        Body::Ngram(g) if g.form == NgramForm::Engram => Some(g),
        _ => None,
    }) else {
        return Ok(());
    };
    let vocab = ModelConfig::load(dir)?.num("vocab_size").ok_or_else(|| Error(format!("{}: no vocab_size", dir.display())))?;
    if let Some(map) = crate::tok::engram_map(dir, vocab, g.vocab, g.eos)? {
        let map: Vec<f32> = map.into_iter().map(|x| x as f32).collect();
        for l in m.layers.iter_mut().filter(|l| matches!(l.block.body, Body::Ngram(g) if g.form == NgramForm::Engram)) {
            l.p.put("ngram_map", &[map.len()], map.clone());
        }
    }
    Ok(())
}

/// The sample of a row of logits: its largest (the first of equals, the smaller token, as a draw's candidates order them).
pub(crate) fn largest(l: &[f32]) -> Sample {
    let (token, logit) = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b });
    Sample { token: token as u32, logit, logprob: None }
}

impl CpuModel {
    /// The model in `dir` (config.json parsed once: `c`) on the CPU, for sequences of up to `ctx` tokens: its description held to the checkpoint's own
    /// tensors (`describe_dir_of`), each tensor read and decoded by the reference's loader. A description the reference does not run is refused in its
    /// loader's words, with the model's name.
    pub fn load(dir: &Path, c: &ModelConfig, ctx: usize) -> Result<CpuModel> {
        let (d, label) = crate::runtime::describe::describe_dir_of(dir, c)?;
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
        let m = RefModel::load(&d, &described_source(&ck, &d)).map_err(|e| e.context(&format!("{label}: the CPU backend")))?;
        Self::held(m, dir, c, ctx)
    }

    /// The saved directory `dir` (a glyd-v7 save: a lossy level's packs, kestrel's, linnet's or wren's, or penguin's lossless ones) on the CPU, for sequences
    /// of up to `ctx` tokens: every pack decoded on the CPU by glyd-gpu's reader (`save::decoded_each`, after `verify` has held each to its digest) into the
    /// values the level's kernels multiply by, each a bf16, and run by the reference as a release's bf16 weights are. So a level's replies are its weights'
    /// with the reference's arithmetic; its memory is not the level's: the weights are held decoded, as bf16, and while they load the decoded tensors and the
    /// reference's copy are both held (`plan::HostWeights::Decoded`).
    pub fn load_saved(dir: &Path, c: &ModelConfig, ctx: usize, threads: usize) -> Result<CpuModel> {
        let (d, label) = crate::runtime::describe::describe_dir_of(dir, c)?;
        let mut held = Decoded::new();
        glyd_gpu::save::decoded_each(dir, threads.max(1), &glyd_gpu::save::Decoder::Cpu, &mut |n, s, v| {
            held.insert(n, (s.iter().map(|&x| x as usize).collect(), v));
        })
        .map_err(|e| Error(format!("{}: {e}", dir.display())))?;
        let m = RefModel::load(&d, &|n| saved_tensor(&held, n)).map_err(|e| e.context(&format!("{label}: the CPU backend")))?;
        drop(held);
        Self::held(m, dir, c, ctx)
    }

    /// The model `m` the reference loaded from `dir` (its config.json parsed once: `c`), with its token map, its end tokens and an empty sequence.
    fn held(mut m: RefModel, dir: &Path, c: &ModelConfig, ctx: usize) -> Result<CpuModel> {
        put_token_map(&mut m, dir)?;
        let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok();
        let mut eos = eos_ids(&c.text, generation.as_deref());
        if eos.is_empty() {
            eos = eos_ids(&c.top, generation.as_deref());
        }
        let vocab = m.desc.vocab;
        Ok(CpuModel { m, eos, vocab, ctx, chunk: CHUNK.min(ctx), seqs: vec![Seq::default()], rows: Vec::new() })
    }

    /// The bytes the weights hold in the computer's memory (`RefModel::bytes`).
    pub fn weights_bytes(&self) -> usize {
        self.m.bytes()
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// The tokens slot 0's sequence holds: its next position.
    #[cfg(any(test, feature = "dev"))]
    pub fn held_tokens(&self) -> usize {
        self.seqs[0].held
    }

    /// Room for `n` sequences at once (at least one), a slot each, every one empty: a server's users (`serve --users N`). Each sequence's keys, values and
    /// states are its own (`RefModel::use_slot`); a step runs its rows one after another, so a reply is the bits it is alone.
    pub fn set_users(&mut self, n: usize) {
        self.reset();
        self.seqs = vec![Seq::default(); n.max(1)];
    }

    pub fn users(&self) -> usize {
        self.seqs.len()
    }

    /// Prompts in passes of at most `n` tokens (a check's: the scheduler's chunks of a long prompt, which change no bit of what the passes compute).
    #[cfg(any(test, feature = "dev"))]
    pub fn set_chunk(&mut self, n: usize) {
        self.chunk = n.clamp(1, self.ctx);
    }

    /// Every sequence emptied: every cache and state let go, each next position 0, slot 0 the one in use.
    fn reset(&mut self) {
        self.m.clear();
        self.m.use_slot(0);
        self.m.prompt_is(None);
        self.seqs.iter_mut().for_each(|s| *s = Seq::default());
        self.rows.clear();
    }

    /// The one slot of a step's `pages`, or the refusal of another.
    fn slot(&self, pages: &[i32]) -> Result<usize> {
        match pages {
            [s] if *s >= 0 && (*s as usize) < self.seqs.len() => Ok(*s as usize),
            _ => err(format!("the CPU backend has {} slots, a sequence in one of them, not {pages:?}", self.seqs.len())),
        }
    }

    /// The bytes the sequence's keys, values and states hold now (f32, as the reference keeps them).
    fn cache_bytes(&self) -> u64 {
        use crate::runtime::reference::SeqState;
        let rows = |v: &[Vec<f32>]| v.iter().map(Vec::len).sum::<usize>();
        let one = |s: &SeqState| match s {
            SeqState::Attention(c) => rows(&c.k) + rows(&c.v) + rows(&c.ikey),
            _ => 0,
        };
        (4 * self.m.layers.iter().flat_map(|l| l.seqs.values()).map(one).sum::<usize>()) as u64
    }
}

/// The slot an embedding model's input runs in on the CPU backend (`ModelStep::hidden`): none a sequence of the server's has, emptied after each input.
const EMBED_SLOT: u32 = u32::MAX;

impl ModelStep for CpuModel {
    fn window(&self) -> usize {
        self.ctx
    }
    // (an embedding model's input: run whole in a slot of its own, read both ways where the model reads so, every block of it the reference's)
    fn embeds(&self, _both_ways: bool) -> Result<()> {
        Ok(())
    }
    // (the reference runs an input read both ways whole, whatever its length: the context bounds it)
    fn both_most(&self) -> usize {
        self.ctx
    }
    fn hidden(&mut self, tokens: &[u32], both_ways: bool) -> Result<Vec<f32>> {
        if tokens.is_empty() || tokens.len() > self.ctx {
            return err(format!("an input of {} tokens, where the context holds {}", tokens.len(), self.ctx));
        }
        self.m.use_slot(EMBED_SLOT);
        let rows = self.m.hidden_rows(tokens, both_ways);
        self.m.use_slot(0);
        Ok(rows?.concat())
    }
    fn chunk(&self) -> usize {
        self.chunk
    }
    fn pages(&self) -> usize {
        0
    }
    fn slots(&self) -> Option<usize> {
        Some(self.seqs.len())
    }
    fn eos(&self) -> Vec<i64> {
        self.eos.clone()
    }
    fn prompt_len(&mut self, slot: i32, n: usize) -> Result<()> {
        let s = self.slot(&[slot])?;
        self.seqs[s].prompt = Some(n);
        Ok(())
    }
    fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
        let s = self.slot(pages)?;
        if start != self.seqs[s].held {
            return err(format!("a prompt chunk at position {start}, where the sequence holds {} tokens", self.seqs[s].held));
        }
        if tokens.is_empty() || start + tokens.len() > self.ctx {
            return err(format!("{} prompt tokens after {start}, where the context holds {}", tokens.len(), self.ctx));
        }
        self.m.use_slot(s as u32);
        let row = self.m.forward_last(tokens, start as u32)?;
        self.seqs[s].held += tokens.len();
        let s = largest(&row);
        self.rows = vec![row];
        Ok(last.then_some(s))
    }
    fn decode(&mut self, rows: &[Row]) -> Result<Vec<Sample>> {
        self.rows.clear();
        let mut out = Vec::with_capacity(rows.len());
        // (each row a sequence of its own slot, run one after another: a reply is the bits it is alone)
        for r in rows {
            let s = self.slot(r.pages)?;
            if r.after.is_some() {
                return err("the CPU backend's steps run to their end: a row's token is the host's");
            }
            let q = self.seqs[s];
            if r.pos != q.held || r.pos >= self.ctx {
                return err(format!("a decode row at position {}, where the sequence holds {} tokens of a context of {}", r.pos, q.held, self.ctx));
            }
            self.m.use_slot(s as u32);
            // (the prompt's end, told before the first token after it)
            if !q.told {
                self.m.prompt_is(Some(q.prompt.unwrap_or(q.held) as u32));
                self.seqs[s].told = true;
            }
            let l = self.m.forward_last(&[r.token], r.pos as u32)?;
            self.seqs[s].held += 1;
            out.push(largest(&l));
            self.rows.push(l);
        }
        Ok(out)
    }
    fn images(&mut self, _slot: i32, _prompt: &[u32], images: &[std::sync::Arc<crate::vision::Image>]) -> Result<()> {
        match images.is_empty() {
            true => Ok(()),
            false => Err(Error::of(crate::ffi::Kind::Request, NO_IMAGES.to_string())),
        }
    }
    fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        self.rows.get(row).cloned().ok_or_else(|| Error(format!("no row {row} in the last step's {}", self.rows.len())))
    }
    fn release(&mut self, pages: &[i32]) -> Result<()> {
        for &p in pages {
            let s = self.slot(&[p])?;
            self.m.release_slot(s as u32);
            self.seqs[s] = Seq::default();
        }
        Ok(())
    }
}

impl crate::conv::Gen for CpuModel {
    fn capacity(&self) -> usize {
        self.ctx
    }

    fn held(&self) -> Option<crate::dev::Held> {
        Some(crate::dev::Held { weights: self.m.bytes() as u64, kv: self.cache_bytes(), state: 0, kv_type: "f32", state_type: "f32" })
    }

    fn as_step(&mut self, users: usize) -> Result<Option<(usize, &mut dyn ModelStep)>> {
        Ok(Some((users.clamp(1, self.seqs.len()), self as &mut dyn ModelStep)))
    }

    fn see(&mut self, images: Vec<std::sync::Arc<crate::vision::Image>>) -> Result<()> {
        match images.is_empty() {
            true => Ok(()),
            false => err(NO_IMAGES),
        }
    }

    /// The CPU's times are not a GPU's: the planner's figures keep none of them.
    fn own_speed(&self) -> bool {
        false
    }

    fn reply(&mut self, prompt: &[u32], o: &Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, Finish)> {
        if prompt.is_empty() || prompt.len() + 1 > self.ctx {
            return err(format!("{} prompt tokens, where the context holds {}", prompt.len(), self.ctx));
        }
        self.reset();
        self.seqs[0].prompt = Some(prompt.len());
        let greedy = o.params.greedy();
        let mut sampler = crate::sampler::Sampler::new(o.params.clone(), prompt);
        let mut s = None;
        for (i, part) in prompt.chunks(self.chunk()).enumerate() {
            let at = i * self.chunk();
            s = self.prefill(&[0], at, part, at + part.len() == prompt.len())?;
        }
        let mut s = s.ok_or_else(|| Error("the prompt's last pass gave no sample".into()))?;
        let mut out = Vec::new();
        loop {
            let tok = if greedy { s.token } else { crate::sched::draw_row(&mut crate::sched::Step(self), 0, &mut sampler)?.0 };
            if !o.ignore_eos && (self.eos.contains(&(tok as i64)) || o.stop_ids.contains(&tok)) {
                return Ok((out, Finish::Stop));
            }
            out.push(tok);
            if !each(tok) {
                return Ok((out, Finish::Stopped));
            }
            if out.len() >= o.max_new || self.seqs[0].held + 1 > self.ctx {
                return Ok((out, Finish::Length));
            }
            s = self.decode(&[Row::new(tok, self.seqs[0].held, &[0])])?[0];
        }
    }
}

/// A save's tensors by name, each its shape and the values its pack decodes to (`glyd_gpu::save::decoded_each`).
pub(crate) type Decoded = std::collections::HashMap<String, (Vec<usize>, glyd_gpu::save::Values)>;

/// The tensor `n` of a description, of what the save `held` holds. A pack's is the weight of a module, `n.weight`, where the description names a matrix alone (a
/// stack's rows a pack an expert, `STACK[r0..r1]`). One that the release stores turned, or with its rows two halves interleaved, its pack holds as the product
/// reads it (`weights::turned_member`, `weights::halves_member`): put back as the release stores it, which is how the description's reader takes it.
pub(crate) fn saved_tensor(held: &Decoded, n: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let of = |n: &str| held.get(n).or_else(|| held.get(&format!("{n}.weight"))).map(|(s, v)| (s.clone(), v.f32s()));
    let matrix = |s: &[usize]| <[usize; 2]>::try_from(s).ok();
    if let Some(t) = of(n) {
        return Some(t);
    }
    if let Some((s, v)) = of(&crate::weights::turned_member(n)) {
        let [r, c] = matrix(&s)?;
        return Some((vec![c, r], (0..c).flat_map(|j| (0..r).map(move |i| i * c + j)).map(|at| v[at]).collect()));
    }
    let (s, v) = of(&crate::weights::halves_member(n))?;
    let [r, c] = matrix(&s)?;
    (r % 2 == 0).then(|| (s, (0..r).flat_map(|i| (i / 2 + i % 2 * (r / 2)) * c..(i / 2 + i % 2 * (r / 2) + 1) * c).map(|at| v[at]).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A matrix that a save holds as the product reads it, the release's stored turned or its rows two halves interleaved, is read by the description's source to
    /// that matrix, and a module's weight by its module's name; a tensor that no pack holds is none.
    #[test]
    fn a_saves_turned_and_halved_matrices_are_read_as_the_release_stores_them() {
        use crate::runtime::describe::Source;
        let (r, c) = (4usize, 3usize);
        let bits: Vec<u16> = (0..r * c).map(|i| ((i as f32 + 1.0).to_bits() >> 16) as u16).collect();
        let want: Vec<f32> = (0..r * c).map(|i| i as f32 + 1.0).collect();
        for (saved, source) in [
            ("up[T].weight", Source::Transposed("up".into())),
            ("up.weight[T].weight", Source::Transposed("up.weight".into())),
            ("up[~].weight", Source::Deinterleaved("up".into())),
            ("up.weight", Source::Tensor("up".into())),
            ("up[0..4].weight", Source::Tensor("up[0..4]".into())),
        ] {
            let held = Decoded::from([(saved.to_string(), (vec![r, c], glyd_gpu::save::Values::Bf16(bits.clone())))]);
            let got = crate::runtime::reference::model::load(&|n| saved_tensor(&held, n), "up", &source).unwrap_or_else(|e| panic!("{saved}: {}", e.msg));
            assert_eq!(got, (vec![r, c], want.clone()), "{saved}");
            assert!(saved_tensor(&held, "down").is_none());
        }
    }

    /// A step's sample is its row's largest logit, the smaller token of equals (as a draw's candidates are ordered), with no log-probability.
    #[test]
    fn a_sample_is_the_largest_logit_the_smaller_token_of_equals() {
        let s = largest(&[0.5, 2.0, -1.0, 2.0, f32::NEG_INFINITY]);
        assert_eq!((s.token, s.logit, s.logprob), (1, 2.0, None));
        assert_eq!(largest(&[f32::NEG_INFINITY, -3.0]).token, 1);
    }
}
