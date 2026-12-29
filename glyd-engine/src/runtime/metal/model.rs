//! A model run whole on the Apple GPU (#186): the residual stream stays on the GPU from the embedding to the head, each step one pass of the engine's Metal
//! kernels. Each block of the description is the launches `program::lower` makes of it (`takes::lacks` names the layer kinds that have none yet, in words);
//! the embedding takes its factor, and the head its own scale, cap and correction (applied on the CPU to the head's products). Weights are held as the
//! release stores them, bf16 (else f32); activations, recurrent states and every sum are f32, keys and values bf16.
//!
//! Like the CPU backend it is a scheduler's step of a sequence a slot (`ModelStep` in slot mode) and the `Gen` of `run`'s one answer: each slot has its own
//! keys and values for the whole context, made the first time the slot is used, and where the model has recurrent layers their states (`States`).
use super::gpu::{cache_rows, Buf, Gpu, HeadRule};
use super::launch::Stretch;
use super::memory::Memory;
use super::program::{every_expert, lower, Around, Batch, Block, Many, NormW, Place, Roles, Scratch, Seen, ENTRY, X};
use super::quant::AfMat;
use super::saved::Lin;
use super::seam::Mat;
use super::sight::{Pictures, Sight};
use super::STATE_SETS;
use crate::ffi::{err, Error, Result};
use crate::runtime::config::{eos_ids, ModelConfig};
use crate::runtime::describe::Described;
use crate::runtime::describe::Source;
use crate::runtime::kinds::{Between, Body, Collapse, Ffn, Mixer, ModelDesc, Norm, Rounding};
use crate::runtime::reference::model::{Logits, Tensors};
use crate::runtime::reference::Params;
use crate::sched::{Finish, Launched, ModelStep, PrefillJob, Reply, Row, Sample, Samples};
use std::path::Path;
use std::sync::Arc;

/// The products of a block that penguin packs as it loads, by role, and those of a mixture of experts beside its experts, which it leaves in 16 bits.
const PACKED: [&str; 11] = ["q", "k", "v", "o", "g", "gate", "up", "down", "gate_up", "qkv", "in"];
const BESIDE_EXPERTS: [&str; 6] = ["router", "shared_gate", "shared_up", "shared_down", "latent_down", "latent_up"];

/// The most prompt tokens a pass takes (the scheduler cuts a longer prompt into chunks of it).
pub const CHUNK: usize = 512;

/// The most tokens of a pass the last stage gives logits of (`MetalModel::stage`'s `head_rows`).
pub const HEAD_ROWS: usize = 8;

/// Where a model's matrices come from: the release's tensors as stored (bf16, else f32), a save's packs (a glyd-v7 directory: `saved::packs`), or
/// penguin packed as the release loads (`MetalModel::load_penguin`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weights {
    Release,
    Saved,
    Penguin,
}

/// The tensors a stage `cut` of `d` reads, by name: its own layers' (`sizes::layer_of`), the embedding where it embeds or its head is tied, the final norm
/// and the head where it is the last; a tensor of no layer otherwise not (`keeps` filters a save's and penguin's packs, which are made as they load).
fn keeps(d: &Described, cut: &Cut) -> Result<impl Fn(&str) -> bool> {
    let cut = *cut;
    let (embed, head, last) = (d.embed.clone(), d.head.clone(), cut.last);
    let embeds = cut.first || (cut.last && d.head.is_none());
    Ok(move |n: &str| {
        if cut.whole() {
            return true;
        }
        match crate::sizes::layer_of(n) {
            Some(l) => cut.holds(l),
            None => (embeds && n == embed) || (last && head.as_deref() == Some(n)),
        }
    })
}

/// Where a save's packs of an expert's matrix go (`saved::packs_of`): the stack of every expert's (`every_expert`), and the expert's place in it, by the
/// name of the first tensor the pack holds.
fn places(d: &Described) -> super::saved::Places {
    let experts = d.blocks.iter().flatten().filter_map(|(_, s)| match s {
        crate::runtime::describe::Source::Experts(v) => Some(v),
        _ => None,
    });
    let mut out = super::saved::Places::new();
    for v in experts {
        let Some(stack) = v.first().and_then(|e| e.first()).map(|n| every_expert(n)) else { continue };
        out.extend(v.iter().enumerate().filter_map(|(e, of)| Some((of.first()?.clone(), (stack.clone(), e)))));
    }
    out
}

/// A run of a pass's batch: `len` tokens of the sequence in `slot`, the first at its position `start` (a decode row is a run of one token, a prompt's chunk
/// one of its tokens). A pass's runs are of different slots.
#[derive(Clone, Copy, Debug)]
struct Run {
    slot: usize,
    start: usize,
    len: usize,
}

/// What the host writes for a pass and reads after it. There are two (`FLIGHTS`), so that the host makes the next pass ready while the GPU runs one.
struct Flight {
    /// Each token of the batch, its position, and the head row of the pass before that chose it (`NOT_AFTER`: the host wrote it).
    token: Buf,
    pos: Buf,
    after: Buf,
    /// The tokens' rows of each of the model's n-gram memories (`Memory::rows`).
    memo: Vec<Buf>,
    /// The head's products of the rows asked, and the largest logit of each as the GPU found it (`Pass::largest`): the token, the logit.
    logits: Buf,
    chosen: Buf,
    largest: Buf,
    /// The rows asked of the head.
    heads: usize,
    /// The pass while it is not waited for, and how long it is waited for at most.
    pass: Option<(super::gpu::Flying, std::time::Duration)>,
    /// What `finish` gives of a scheduler's step: its decode rows, and whether each of its prompt chunks is its prompt's last.
    asked: (usize, Vec<bool>),
}

/// The most prompt tokens of a pass that also writes.
const BESIDE: usize = 128;
/// The passes in flight at once: one runs while the next is made ready.
const FLIGHTS: usize = 2;
/// `Flight::after` of a token the host wrote.
const NOT_AFTER: u32 = u32::MAX;

impl Flight {
    /// Of passes of up to `rows` tokens, `heads` of them asked for logits of `width` entries; `memo`: the values a token's rows of each n-gram memory take.
    fn new(gpu: &Gpu, rows: usize, heads: usize, width: usize, memo: &[usize]) -> Result<Flight> {
        let f = |n: usize| gpu.buffer(4 * n.max(1));
        Ok(Flight {
            token: f(rows)?,
            pos: f(rows)?,
            after: f(rows)?,
            memo: memo.iter().map(|n| f(rows * n)).collect::<Result<_>>()?,
            logits: f(heads * width)?,
            chosen: f(heads)?,
            largest: f(heads)?,
            heads: 0,
            pass: None,
            asked: (0, Vec::new()),
        })
    }
}

/// A slot's sequence: its keys and values (one pair of buffers an attention block a time it runs, the whole context's rows), what its sparse attentions choose
/// by (`Block::index`), its recurrent layers' states, its tokens where the model has an n-gram memory (those past `held` of a text it no longer has), its
/// next position, and the tokens of its prompt, which a window that keeps the prompt reads (`ModelStep::prompt_len`; None: not told, every token the prompt's).
#[derive(Default)]
struct Seq {
    held: usize,
    prompt: Option<usize>,
    kv: Vec<(Buf, Buf)>,
    index: Vec<Buf>,
    text: Vec<u32>,
    states: States,
    /// Its prompt's pictures (`ModelStep::images`).
    pictures: Pictures,
}

/// The states of a sequence's recurrent layers, each block's one after another, at three of its positions: a pass reads the states of the sequence's end (`now`)
/// and writes those after its tokens into the set that is neither `now` nor the mark, the older of the two. So the states before the last pass stay whole while
/// it runs and after it (a pass launched ahead of its reply's end is taken back so), and those of the marked position (`ModelStep::mark`: the prompt's end) until
/// another is marked. None where the model has no recurrent layer.
#[derive(Default)]
struct States {
    /// Each set's buffers, and the tokens its states are after (None: of no position of the sequence).
    sets: Vec<(Option<usize>, Vec<Buf>)>,
    now: usize,
    mark: Option<usize>,
}

impl States {
    /// The sets a pass from position `start` on reads and writes; None where no set holds the states after `start` tokens (a pass from 0 on reads none of them).
    fn of_pass(&self, start: usize) -> Option<(usize, usize)> {
        let from = if start == 0 { self.now } else { self.at(start)? };
        let to = (0..self.sets.len()).filter(|&i| i != from && Some(i) != self.mark).min_by_key(|&i| self.sets[i].0)?;
        Some((from, to))
    }

    /// Set `to` holds the states after a pass of the positions `start..end`: those of positions past `start` were of a text that the pass wrote over.
    fn wrote(&mut self, to: usize, start: usize, end: usize) {
        self.sets.iter_mut().filter(|s| s.0 > Some(start)).for_each(|s| s.0 = None);
        self.mark = self.mark.filter(|&m| self.sets[m].0.is_some());
        (self.sets[to].0, self.now) = (Some(end), to);
    }

    /// The set of the states after exactly `n` tokens.
    fn at(&self, n: usize) -> Option<usize> {
        self.sets.iter().position(|s| s.0 == Some(n))
    }

    /// The set of the states after the most tokens up to `upto`, at least one.
    fn nearest(&self, upto: usize) -> Option<usize> {
        (0..self.sets.len()).filter(|&i| self.sets[i].0.is_some_and(|n| n > 0 && n <= upto)).max_by_key(|&i| self.sets[i].0)
    }

    /// The sequence cut back to the states of set `i` (None: emptied): those of later positions are of a text it no longer has.
    fn back_to(&mut self, i: Option<usize>) {
        let end = i.and_then(|i| self.sets[i].0).unwrap_or(0);
        self.sets.iter_mut().filter(|s| i.is_none() || s.0 > Some(end)).for_each(|s| s.0 = None);
        self.now = i.unwrap_or(0);
        self.mark = self.mark.filter(|&m| self.sets[m].0.is_some());
    }
}

/// The layers a `MetalModel` holds: the whole model, or a range of its layers (a stage of a pipeline: `glyd-engine rangeworker`, `glyd cluster`). The
/// first stage embeds the tokens; a later one takes the residual of the stage before as bf16 rows [tokens, hidden] (the boundary); the last runs the final
/// norm and the head. A stage holds the weights, keys and values of its own layers alone (and the embedding where it embeds or its head is tied to it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    /// Layers `a..b` of the model (its decoder layers, as the config counts them and the planner cuts them).
    pub layers: (usize, usize),
    pub first: bool,
    pub last: bool,
}

impl Cut {
    /// Every layer: the whole model.
    pub const WHOLE: Cut = Cut { layers: (0, usize::MAX), first: true, last: true };

    /// Layers `a..b` of a model of `nl` layers.
    pub fn of(a: usize, b: usize, nl: usize) -> Result<Cut> {
        if a >= b || b > nl {
            return err(format!("layers {a}..{b} of a model of {nl}: 0 <= a < b <= {nl}"));
        }
        Ok(Cut { layers: (a, b), first: a == 0, last: b == nl })
    }

    pub fn whole(&self) -> bool {
        self.first && self.last
    }

    fn holds(&self, layer: usize) -> bool {
        (self.layers.0..self.layers.1).contains(&layer)
    }
}

/// The layer each block of `d` is of, by its tensors' names (`model.layers.N....`): a dense layer is two blocks (its attention, its MLP), both of layer N.
/// Refused where a block names no layer's tensor or the layers do not rise from 0 one at a time.
pub fn block_layers(d: &Described) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::with_capacity(d.blocks.len());
    for (i, roles) in d.blocks.iter().enumerate() {
        let l = roles
            .iter()
            .flat_map(|(_, s)| s.names())
            .find_map(|n| crate::sizes::layer_of(&n))
            .ok_or_else(|| Error(format!("block {i}: no tensor of a layer (model.layers.N...), so its layer is not known")))?;
        match out.last() {
            None if l != 0 => return err(format!("block {i}: of layer {l}, where the first block is of layer 0")),
            Some(&p) if l != p && l != p + 1 => return err(format!("block {i}: of layer {l} after a block of layer {p}")),
            _ => {}
        }
        out.push(l);
    }
    Ok(out)
}

/// What a stage is given: the tokens (the first stage embeds them), or the stage before's boundary, bf16 rows [tokens, hidden] (the bits, row after row).
pub enum StageIn<'a> {
    Tokens(&'a [u32]),
    Rows(&'a [u16]),
}

/// What a stage gives: the boundary for the stage after (bf16 rows [tokens, hidden], each the f32 residual rounded to the nearest bf16, ties to even),
/// or, on the last stage, the logits of its last `head_rows` tokens, row after row.
pub enum StageOut {
    Rows(Vec<u16>),
    Logits(Vec<Vec<f32>>),
}

pub struct MetalModel {
    gpu: Arc<Gpu>,
    pub desc: ModelDesc,
    /// The layers held (`Cut::WHOLE` where the model is whole).
    pub cut: Cut,
    /// What a pass runs before the first block and after the last.
    around: Around,
    /// How the model reads pictures; None: text alone. Those the next reply's prompt has (`Gen::see`).
    sight: Option<Sight>,
    next_images: Vec<Arc<crate::vision::Image>>,
    blocks: Vec<Block>,
    /// The n-gram memories, each block's and the embedding's.
    memories: Vec<Memory>,
    /// The blocks in the order a pass runs them: `blocks` in order, a looped run's as often as it runs (each time with keys and values of its own).
    run: Vec<Step>,
    /// The model's layer of each block held (a whole model's: the block's own number).
    layer_of: Vec<usize>,
    /// The embedding: the first stage's, or the last's where the head is tied to it; None on another stage.
    embed: Option<Lin>,
    /// The final norm and the head's own scale, cap and correction: the last stage's.
    final_norm: Option<NormW>,
    head: Option<Lin>,
    logits: Option<Logits>,
    eos: Vec<i64>,
    ctx: usize,
    chunk: usize,
    /// Exact replies (`--exact-replies`): every pass's tokens computed as a reply's rows are (`Pass::exact`).
    exact: bool,
    seqs: Vec<Seq>,
    scratch: Scratch,
    /// The passes' own buffers (`Flight`), the one the next pass takes, and the last one waited for (`ModelStep::logits` reads its rows).
    flights: Vec<Flight>,
    next: usize,
    landed: usize,
    /// A pass that failed or did not end by its deadline: its kernels may still write the scratch and the caches, which no later pass may then use.
    broken: Option<String>,
    /// What a pass costs: the chunk was sized from it, and each pass is waited for its deadline (`PassCost`).
    cost: super::PassCost,
}

/// A block a pass of the GPU runs, in order: which of the blocks held, what the residual goes through before it (the first block of a looped
/// run's pass), which of a sequence's keys and values it reads (`Seq::kv`), and where its states and its index caches begin
/// among the sequence's.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    block: usize,
    before: Before,
    kv: usize,
    states: usize,
    index: usize,
    /// The first of the index caches of the block whose it reads, and how many.
    other: (usize, usize),
}

/// What the residual goes through before the first block of a looped run's pass: nothing; the final norm (`Between::FinalNorm`, a later pass's); or the final
/// norm and the run's normed entry added, which the first pass's start takes (`Between::FinalNormPlusEntry`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Before {
    Nothing,
    Norm,
    Enter,
    Again,
}

/// The steps of `order` (each a block and what the residual goes through before it): each pass of a block has keys and values, and states, of its own; an attention
/// that shares an earlier block's reads those of the block's last pass before it.
fn steps(order: impl Iterator<Item = (usize, Before)>, blocks: &[Block]) -> Result<Vec<Step>> {
    let (mut kv, mut states, mut index) = (0, 0, 0);
    let (mut last, mut pools) = (std::collections::HashMap::new(), std::collections::HashMap::new());
    order
        .map(|(block, before)| {
            let b = &blocks[block];
            let at = match b.kv_from {
                Some(j) => *last.get(&j).ok_or_else(|| Error(format!("block {block}: no keys and values in block {j}, which it shares")))?,
                None => kv,
            };
            let other = match b.index_from {
                Some(j) => {
                    let at = *pools.get(&j).ok_or_else(|| Error(format!("block {block}: no closed pools in block {j}, which it reads")))?;
                    (at, blocks[j].index.len())
                }
                None => (0, 0),
            };
            let step = Step { block, before, kv: at, states, index, other };
            last.insert(block, at);
            pools.insert(block, index);
            kv += b.kv.is_some() as usize;
            states += b.states.len();
            index += b.index.len();
            Ok(step)
        })
        .collect()
}

impl MetalModel {
    /// The model in `dir` (config.json parsed once: `c`) on the Apple GPU, for sequences of up to `ctx` tokens, its description held to the checkpoint's
    /// own tensors. A description the Metal backend does not run is refused in words, with the model's name.
    pub fn load(gpu: Arc<Gpu>, dir: &Path, c: &ModelConfig, ctx: usize) -> Result<MetalModel> {
        Ok(Self::load_cut(gpu, dir, c, ctx, Weights::Release, None)?.0)
    }

    /// The model in `dir` as `held` says (the release's tensors, a save's packs, or penguin packed as it loads), whole or the layers `layers` (a..b) of
    /// it alone (`Cut`): a stage reads and holds its own layers' tensors and packs, no other's. Returns the model and the layouts of its packs.
    pub fn load_cut(
        gpu: Arc<Gpu>,
        dir: &Path,
        c: &ModelConfig,
        ctx: usize,
        held: Weights,
        layers: Option<(usize, usize)>,
    ) -> Result<(MetalModel, Vec<(String, usize)>)> {
        let (mut d, label) = crate::runtime::describe::describe_dir_of(dir, c)?;
        let what = |e: Error| e.context(&format!("{label}: the Metal backend"));
        let map = super::memory::token_map(&mut d, dir).map_err(what)?;
        let cut = match layers {
            Some((a, b)) => Cut::of(a, b, block_layers(&d).map_err(what)?.last().map_or(0, |l| l + 1)).map_err(what)?,
            None => Cut::WHOLE,
        };
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
        let stored = crate::runtime::reference::model::described_source(&ck, &d);
        let src = |n: &str| if n == super::memory::TOKEN_MAP { map.as_ref().map(|m| (vec![m.len()], m.clone())) } else { stored(n) };
        let keep = keeps(&d, &cut).map_err(what)?;
        let (packed, layouts) = match held {
            Weights::Release => (std::collections::HashMap::new(), Vec::new()),
            Weights::Saved => super::saved::packs_of(&gpu, dir, &ck, &places(&d), &|n| keep(n)).map_err(what)?,
            Weights::Penguin => Self::penguin_packs(&gpu, &d, &src, &|n| keep(n)).map_err(|e| e.context(&label))?,
        };
        let mut m = Self::from_parts_cut(gpu, &d, (&src, Some(&ck)), packed, ctx, cut).map_err(what)?;
        m.eos_of(dir, c);
        if cut.whole() {
            m.open_sight(dir, &d, &src);
        }
        Ok((m, layouts))
    }

    /// The vision tower of the model `d` in `dir` opened, where it has one, and how its images are read told to the requests' threads (`vision::PREP`). One the
    /// backend does not run leaves the model served for text, the reason said and added to the refusal of an image.
    fn open_sight(&mut self, dir: &Path, d: &Described, src: Tensors) {
        if let Some(why) = &d.blind {
            return images_off(why);
        }
        match Sight::open(&self.gpu, dir, d, &|n, _| src(n)) {
            Ok(None) => {}
            Ok(Some(_)) if self.exact => {
                eprintln!(
                    "images: off with --exact-replies (a prompt's image rows are not held to the bit): text is served, a request with an image is refused"
                );
                crate::dynamic::set_media_off(crate::dynamic::MEDIA_OFF_EXACT.to_string());
            }
            Ok(Some(s)) => {
                eprintln!("images: {}", s.prep.said());
                let _ = crate::vision::PREP.set(s.prep.clone());
                self.sight = Some(s);
            }
            Err(e) => images_off(&e.msg),
        }
    }

    /// The eyes it reads pictures with, where it has them.
    #[cfg(test)]
    pub fn eyes(&self) -> Option<&Sight> {
        self.sight.as_ref()
    }

    /// The sequence in `slot` begins with `prompt`, whose images are `images`, in order; none: a text.
    fn pictures(&mut self, slot: usize, prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<()> {
        self.seqs[slot].pictures = match &self.sight {
            Some(s) => s.sequence(&self.gpu, prompt, images, self.ctx)?,
            None if images.is_empty() => Pictures::default(),
            None => return Err(Error::of(crate::ffi::Kind::Request, NO_IMAGES.to_string())),
        };
        Ok(())
    }

    /// The save in `dir` (a glyd-v7 directory: a lossy level's, kestrel's, linnet's or wren's, or penguin's) on the Apple GPU, its packs kept as they are
    /// saved and multiplied by the kernels of Glyd's formats (`quant`); the tensors saved as they are (norms) read as a release's. Returns the model and
    /// the layouts of its packs, with how many of each.
    pub fn load_saved(gpu: Arc<Gpu>, dir: &Path, c: &ModelConfig, ctx: usize) -> Result<(MetalModel, Vec<(String, usize)>)> {
        Self::load_cut(gpu, dir, c, ctx, Weights::Saved, None)
    }

    /// The release in `dir` at the lossless level, penguin, on the Apple GPU: each matrix of a block and the head (where it is its own) packed as it loads
    /// (`pack::pack_smallest_checked`: the tiered layout, or the 12-bit one where that is smaller; each step decoded back and held to its weights before it
    /// is kept), then multiplied by the kernels of its layout; the embedding is held as the release's bf16 rows (its rows are read, not multiplied, but
    /// for a tied head). A matrix whose values are not all bf16, or whose shape the layouts do not take, stays as it is stored. Returns the model and the
    /// layouts of its packs, with how many of each.
    pub fn load_penguin(gpu: Arc<Gpu>, dir: &Path, c: &ModelConfig, ctx: usize) -> Result<(MetalModel, Vec<(String, usize)>)> {
        Self::load_cut(gpu, dir, c, ctx, Weights::Penguin, None)
    }

    /// Penguin's packs of the described model `d` (`load_penguin`), of the matrices `keep` keeps; the layouts and how many of each.
    fn penguin_packs(
        gpu: &Gpu,
        d: &Described,
        src: Tensors,
        keep: &dyn Fn(&str) -> bool,
    ) -> Result<(std::collections::HashMap<String, Lin>, Vec<(String, usize)>)> {
        let mut names: Vec<&String> = d.head.iter().collect();
        for (role, s) in d.blocks.iter().flatten() {
            if let (true, crate::runtime::describe::Source::Tensor(n)) = (PACKED.contains(&role.as_str()), s) {
                names.push(n);
            }
        }
        let (mut packed, mut layouts) = (std::collections::HashMap::new(), vec![("mma".to_string(), 0), ("mma12".to_string(), 0)]);
        for n in names.into_iter().filter(|n| keep(n)) {
            let Some((shape, v)) = src(n) else { continue };
            let ([rows, cols], true) = (shape[..].try_into().unwrap_or([0, 0]), v.iter().all(|x| x.to_bits() & 0xFFFF == 0)) else { continue };
            if rows == 0 || rows % 64 != 0 || cols == 0 || cols % 16 != 0 {
                continue;
            }
            let w: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
            drop(v);
            let q = match glyd_gpu::pack::pack_smallest_checked(&w, rows, cols) {
                Some(glyd_gpu::pack::Packed::Tiered(t)) => (0, super::quant::QMat::of_tiered(gpu, &t)?),
                Some(glyd_gpu::pack::Packed::Twelve(t)) => (1, super::quant::QMat::of_twelve(gpu, &t)?),
                None => return err(format!("{n}: its pack does not decode to its weights")),
            };
            layouts[q.0].1 += 1;
            packed.insert(n.clone(), Lin::Packed { m: Arc::new(q.1), row0: 0, rows });
        }
        Ok((packed, layouts))
    }

    /// The MLX checkpoint `n` on the Apple GPU as its files store it: every matrix of a block, the embedding and the head in MLX's own codes, scales and
    /// biases (`AfMat`), a layer's experts a stack a matrix, each multiplied without being decoded to 16 bits first; the rest (norms, a matrix the kernels do
    /// not read, `quantized::Native::affine`) as a 16-bit copy of it holds them. `dir` holds its config and small files (`quantized::stand_in`). Returns the
    /// model and how many matrices are held at each width of a code.
    pub fn load_native(gpu: Arc<Gpu>, dir: &Path, n: &crate::quantized::Native, c: &ModelConfig, ctx: usize) -> Result<(MetalModel, Vec<(String, usize)>)> {
        let names = n.names();
        let what = |e: Error| e.context(&format!("{}: the Metal backend", n.label()));
        let d = crate::runtime::describe::describe_config_in(c, Some(&names)).map_err(what)?;
        d.check(&names, false).map_err(what)?;
        let (packed, widths) = Self::affine_packs(&gpu, &d, n).map_err(what)?;
        let src = |name: &str| n.tensor(name);
        let mut m = Self::from_parts_cut(gpu, &d, (&src, None), packed, ctx, Cut::WHOLE).map_err(|e| what(n.failure().map_or(e, Error)))?;
        // (its tower's convolution is stored with its axes in another order than a release's, which nothing here turns back)
        if d.tower.is_some() || d.desc.vision.is_some() {
            images_off("the vision tower of an MLX checkpoint is not read on a Mac's GPU; the model's release or a level of it reads images there");
        }
        m.eos_of(dir, c);
        Ok((m, widths))
    }

    /// The matrices of the described model `d` the checkpoint `n` holds in MLX's layout, on the GPU by name, a layer's experts as stacks (`every_expert`);
    /// how many of each width of a code (`4-bit`).
    #[allow(clippy::type_complexity)]
    fn affine_packs(gpu: &Gpu, d: &Described, n: &crate::quantized::Native) -> Result<(std::collections::HashMap<String, Lin>, Vec<(String, usize)>)> {
        use crate::runtime::describe::Source;
        let (mut out, mut widths) = (std::collections::HashMap::new(), std::collections::BTreeMap::<u32, usize>::new());
        let mut put = |name: String, a: crate::quantized::Affine, matrices: usize| -> Result<()> {
            *widths.entry(a.bits).or_default() += matrices;
            out.insert(name.clone(), Lin::Affine(AfMat::of(gpu, &a).map_err(|e| e.context(&name))?));
            Ok(())
        };
        for name in d.head.iter().chain([&d.embed]) {
            if let Some(a) = n.affine(name)? {
                put(name.clone(), a, 1)?;
            }
        }
        for (role, s) in d.blocks.iter().flatten() {
            match s {
                Source::Tensor(name) if PACKED.contains(&role.as_str()) || BESIDE_EXPERTS.contains(&role.as_str()) => {
                    if let Some(a) = n.affine(name)? {
                        put(name.clone(), a, 1)?;
                    }
                }
                Source::Experts(v) => {
                    for (at, first) in v.first().into_iter().flatten().enumerate() {
                        let of: Vec<&String> = v.iter().filter_map(|e| e.get(at)).collect();
                        let parts: Option<Vec<_>> = of.iter().map(|x| n.affine(x)).collect::<Result<_>>()?;
                        let stack = parts.filter(|_| of.len() == v.len()).and_then(crate::quantized::Affine::stacked);
                        if let Some(a) = stack {
                            put(every_expert(first), a, of.len())?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok((out, widths.into_iter().map(|(b, n)| (format!("{b}-bit"), n)).collect()))
    }

    /// The end tokens of the model in `dir`.
    fn eos_of(&mut self, dir: &Path, c: &ModelConfig) {
        let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok();
        self.eos = eos_ids(&c.text, generation.as_deref());
        if self.eos.is_empty() {
            self.eos = eos_ids(&c.top, generation.as_deref());
        }
    }

    /// The described model `d` whose tensors `src` gives, each read once and put on the GPU as it is read.
    pub fn from_described(gpu: Arc<Gpu>, d: &Described, src: Tensors, ctx: usize) -> Result<MetalModel> {
        Self::from_parts(gpu, d, src, std::collections::HashMap::new(), ctx)
    }

    /// `from_described`, the matrices `packed` names (by tensor) taken as they are on the GPU and not read from `src`.
    fn from_parts(gpu: Arc<Gpu>, d: &Described, src: Tensors, packed: std::collections::HashMap<String, Lin>, ctx: usize) -> Result<MetalModel> {
        Self::from_parts_cut(gpu, d, (src, None), packed, ctx, Cut::WHOLE)
    }

    /// `from_parts` of the layers `cut` holds: their blocks' tensors read, the embedding where the stage embeds or its head is tied to it, the final
    /// norm and the head where it is the last. An n-gram memory's tables stay in the files of the checkpoint where there is one.
    pub fn from_parts_cut(
        gpu: Arc<Gpu>,
        d: &Described,
        (src, ck): (Tensors, Option<&glyd_gpu::safetensors::Checkpoint>),
        mut packed: std::collections::HashMap<String, Lin>,
        ctx: usize,
        cut: Cut,
    ) -> Result<MetalModel> {
        let desc = d.desc.clone();
        super::takes::runs_all(d)?;
        // (an indexer whose key norm's epsilon the family's readers differ on is one model as far as it keeps every key)
        if let Some(most) = crate::dynamic::lower::whole_within(d).filter(|&most| ctx > most) {
            return err(crate::dynamic::lower::past_whole(ctx, most, crate::dynamic::lower::whole_why(d)));
        }
        if d.looped.is_some() && !cut.whole() {
            return err(crate::runtime::kinds::Looped::SPLIT_NOT_RUN);
        }
        let dm = desc.hidden;
        let of_layer: Vec<usize> = match cut.whole() {
            true => (0..d.blocks.len()).collect(),
            false => block_layers(d)?,
        };
        if !cut.whole() && of_layer.last().is_none_or(|&l| cut.layers.1 > l + 1) {
            return err(format!("layers {}..{} of a model of {}", cut.layers.0, cut.layers.1, of_layer.last().map_or(0, |l| l + 1)));
        }
        let held = |b: usize| cut.whole() || cut.holds(of_layer[b]);
        let get = |name: &str| src(name).ok_or_else(|| Error(format!("the checkpoint has no tensor {name}")));
        // (a packed weight of `name`, held to [rows, cols] and to whole row blocks of its pack)
        let take = |packed: &mut std::collections::HashMap<String, Lin>, name: &str, rows: Option<usize>, cols: usize| -> Result<Option<Lin>> {
            let Some(l) = packed.remove(name) else { return Ok(None) };
            if rows.is_some_and(|r| r != l.rows()) || l.cols() != cols {
                return err(format!("{name}: a pack of [{}, {}], not [{}, {cols}]", l.rows(), l.cols(), rows.map_or("?".into(), |r| r.to_string())));
            }
            if let Lin::Packed { row0, rows, .. } = &l {
                if row0 % 64 != 0 || rows % 64 != 0 {
                    return err(format!("{name}: rows {row0} to {} of its pack, not whole row blocks of 64", row0 + rows));
                }
            }
            Ok(Some(l))
        };
        // (the embedding where the stage embeds, or where it is the last and its head is tied to the embedding)
        let embed = match cut.first || (cut.last && d.head.is_none()) {
            false => None,
            true => Some(match take(&mut packed, &d.embed, None, dm)? {
                Some(l) if l.rows() < desc.vocab => return err(format!("{}: a pack of {} rows for a vocabulary of {}", d.embed, l.rows(), desc.vocab)),
                Some(l) => l.as_embedding(&gpu).map_err(|e| e.context(&d.embed))?,
                None => {
                    let (es, ev) = get(&d.embed)?;
                    if es.len() != 2 || es[1] != dm || es[0] < desc.vocab {
                        return err(format!("{}: {es:?}, not [{}, {dm}]", d.embed, desc.vocab));
                    }
                    Lin::Dense(Mat::new(&gpu, es[0], dm, &ev)?)
                }
            }),
        };
        let head = match (&d.head, cut.last) {
            (_, false) | (None, true) => None,
            (Some(h), true) => match take(&mut packed, h, None, dm)? {
                Some(l) if l.rows() >= desc.vocab => Some(l),
                Some(l) => return err(format!("{h}: a pack of {} rows for a vocabulary of {}", l.rows(), desc.vocab)),
                None => {
                    let (s, v) = get(h)?;
                    if s.len() != 2 || s[1] != dm || s[0] < desc.vocab {
                        return err(format!("{h}: {s:?}, not [{}, {dm}]", desc.vocab));
                    }
                    // (the vocabulary's rows alone: a head of more rows than the vocabulary writes no logit past it)
                    Some(Lin::Dense(Mat::new(&gpu, desc.vocab, dm, &v[..desc.vocab * dm])?))
                }
            },
        };
        let logits = match cut.last {
            true => {
                let mut extra = Params::new();
                for (role, s) in d.extra.iter().filter(|(role, _)| role.starts_with("logit_")) {
                    let (shape, v) = crate::runtime::reference::model::load(src, role, s)?;
                    extra.put(role, &shape, v);
                }
                Some(Logits::of(&desc.head, &extra)?)
            }
            false => None,
        };
        // (the gated mix norms each stream before it, by the final norm's weight, and nothing after it)
        let mixed = desc.head.collapse == Collapse::GatedMix;
        let final_norm = match cut.last {
            true if mixed => Some(NormW::new(&gpu, &Norm::identity(), None, None, dm, 1, dm)?),
            true => {
                let w = if d.final_norm.is_empty() { None } else { Some(get(&d.final_norm)?.1) };
                Some(NormW::new(&gpu, &desc.final_norm, w, None, dm, 1, dm).map_err(|e| e.context("the final norm"))?)
            }
            false => None,
        };
        if !cut.whole() && Around::beside(&desc) {
            return err("a model whose layers read what is made at its embedding, in stages");
        }
        let mut own: Vec<_> = d.extra.iter().filter(|(role, _)| !role.starts_with("logit_") && role != "ngram").cloned().collect();
        if mixed && cut.last {
            own.push(("final_norm".into(), Source::Tensor(d.final_norm.clone())));
        }
        let mut memories = Vec::new();
        if let (Some(g), true) = (&desc.embed.ngram, cut.first) {
            memories.push(Memory::of_embedding(g, dm, &d.extra, src, ck)?);
        }
        let mut around = Around::of(&desc, Roles::new(&gpu, &own, &mut packed, src)?, cut.first, cut.last)?;
        around.enters = d.looped.is_some_and(|l| l.between == Between::FinalNormPlusEntry);
        // (each block's launches, its tensors read as they are made; a block of another block's keys names it by its place among those held)
        let first = (0..d.blocks.len()).position(held).unwrap_or(0);
        let mut blocks = Vec::with_capacity(desc.blocks.len());
        let layer_of: Vec<usize> = (0..d.blocks.len()).filter(|&i| held(i)).map(|i| of_layer[i]).collect();
        // (the block that reads block `j`'s normed input: one register holds it until then, so no other block leaves its own between them)
        let input_of = |i: usize| if let Body::Ffn(Ffn::Moe(m)) = &desc.blocks[i].body { m.input_of } else { None };
        let reads_input = |j: usize| (j + 1..desc.blocks.len()).rev().find(|&i| input_of(i) == Some(j));
        for (i, j) in (0..desc.blocks.len()).filter_map(|i| input_of(i).map(|j| (i, j))) {
            if j >= i || held(i) != held(j) || (j + 1..i).any(|k| reads_input(k).is_some()) {
                return err(format!("block {i}: it reads the normed input of block {j}, and another block's is held between them"));
            }
        }
        // (the choice a latent attention leaves for one after it that shares it: a list for every head, by blocks of so many positions)
        let (mut lent, mut made_by) = (None, None);
        let mut runs: Option<(usize, (usize, usize))> = None;
        for (i, (b, roles)) in desc.blocks.iter().zip(&d.blocks).enumerate().filter(|(i, _)| held(*i)) {
            let what = |e: Error| e.context(&format!("block {i}"));
            // (a compressed attention's parts that are another block's: its closed pools, the last choice made, the runs left to choose in)
            let comp = if let Body::Mixer(Mixer::Compressed(c)) = &b.body { Some(c) } else { None };
            let share = comp.and_then(|c| c.share.as_ref());
            let pools = match share.and_then(|s| s.entries) {
                Some(j) if !held(j) || j >= i => return err(format!("block {i}: it reads the closed pools of block {j}, which it does not hold")),
                j => j.and_then(|j| blocks.get(j - first).and_then(|b: &Block| b.pools)),
            };
            let at = Place {
                after_parallel: i > 0 && desc.blocks[i - 1].residual == crate::runtime::kinds::Residual::Parallel,
                layered: desc.embed.per_layer.map_or((0, 0), |l| (l.layers, l.dim)),
                rows: Many::of(&desc, i),
                ctx,
                lent,
                lends: reads_input(i).is_some(),
                pools,
                chosen: share.is_some_and(|s| s.picks.is_some() && s.picks == made_by),
                runs: runs.filter(|r| share.and_then(|s| s.candidates) == Some(r.0)).map(|r| r.1),
            };
            let chooses = match &b.body {
                Body::Mixer(Mixer::Attention(a)) => a.indexer.is_some(),
                Body::Mixer(Mixer::Mla(a)) => a.indexer.as_ref().is_some_and(|x| !x.shared),
                Body::Mixer(Mixer::Compressed(c)) => c.ratio > 0 && c.indexer.is_some() && share.is_none_or(|s| s.picks.is_none()),
                _ => false,
            };
            if chooses {
                made_by = Some(i);
            }
            if let (Some(c), Some((each, _))) = (comp, share.and_then(|s| s.publish)) {
                runs = Some((i, (c.ratio, each)));
            }
            // (what an n-gram memory's tables hold is the host's)
            let on_gpu: Vec<_> = roles.iter().filter(|(r, _)| r != "ngram" && r != "ngram_map").cloned().collect();
            if let Body::Ngram(n) = &b.body {
                memories.push(Memory::of_block(blocks.len(), n, roles, src, ck).map_err(what)?);
            }
            if let Body::Mixer(Mixer::Mla(a)) = &b.body {
                lent = a.indexer.as_ref().and_then(|x| if x.shared { lent } else { Some((1, x.block.max(1))) });
            }
            // (the router and the experts of an earlier block's that this one reads)
            let bank = match &b.body {
                Body::Ffn(Ffn::Moe(m)) => m.experts_from,
                _ => None,
            };
            let bank = match bank {
                Some(j) if !held(j) || j >= i => return err(format!("block {i}: it reads the experts of block {j}, which it does not hold")),
                j => j.and_then(|j| blocks.get(j - first).and_then(|b: &Block| b.shared.as_ref())),
            };
            let mut made = lower(dm, b, at, Roles::new(&gpu, &on_gpu, &mut packed, src).map_err(what)?, bank).map_err(what)?;
            made.index_from = made.index_from.map(|j| j - first);
            made.kv_from = match made.kv_from {
                Some(j) if !held(j) => return err(format!("block {i}: it reads the keys of block {j}, which another stage holds")),
                j => j.map(|j| j - first),
            };
            blocks.push(made);
        }
        // (a pass bounded by construction: the chunk whose pass at the context's end is expected well within its deadline, or the refusal of a model and
        // context whose one-token pass is too long)
        // (the head's weights where the stage is the last: its own, or the tied embedding's)
        let head_w = match (cut.last, &head, &embed) {
            (false, _, _) => 0.0,
            (true, Some(h), _) => h.work(),
            (true, None, e) => e.as_ref().map_or(0.0, Lin::work),
        };
        let run = match &d.looped {
            None => steps((0..blocks.len()).map(|b| (b, Before::Nothing)), &blocks)?,
            Some(l) => {
                let before = |b: usize, pass: usize| match l.between {
                    _ if b != l.blocks.0 => Before::Nothing,
                    Between::FinalNorm if pass > 0 => Before::Norm,
                    Between::FinalNormPlusEntry if pass > 0 => Before::Again,
                    Between::FinalNormPlusEntry => Before::Enter,
                    _ => Before::Nothing,
                };
                steps(d.order().into_iter().map(|(b, pass)| (b, before(b, pass))), &blocks)?
            }
        };
        let mut cost = super::PassCost { params: head_w, attn: Vec::new() };
        run.iter().for_each(|s| blocks[s.block].cost(&mut cost));
        around.cost(&mut cost);
        let chunk = cost.chunk(ctx.max(1), CHUNK.min(ctx.max(1)))?;
        let scratch = Scratch::new(&gpu, desc.hidden, &blocks, &around, chunk, HEAD_ROWS)?;
        let mut m = MetalModel {
            gpu,
            desc,
            cut,
            around,
            sight: None,
            next_images: Vec::new(),
            blocks,
            memories,
            run,
            layer_of,
            embed,
            final_norm,
            head,
            logits,
            eos: Vec::new(),
            ctx,
            chunk,
            seqs: vec![Seq::default()],
            scratch,
            flights: Vec::new(),
            next: 0,
            landed: 0,
            broken: None,
            cost,
            exact: crate::dynamic::exact(),
        };
        m.flights = m.flights_of(chunk, HEAD_ROWS)?;
        Ok(m)
    }

    /// The entries of a row of the head's product: an own dense head is cut to the vocabulary's rows; a packed head writes its pack's rows and a tied one the
    /// embedding's, of which only the vocabulary's are read. A stage that is not the last has no head.
    fn head_width(&self) -> usize {
        match self.cut.last {
            true => self.head.as_ref().or(self.embed.as_ref()).map_or(0, Lin::rows),
            false => 0,
        }
    }

    fn flights_of(&self, rows: usize, heads: usize) -> Result<Vec<Flight>> {
        let memo: Vec<usize> = self.memories.iter().map(Memory::width).collect();
        (0..FLIGHTS).map(|_| Flight::new(&self.gpu, rows, heads, self.head_width(), &memo)).collect()
    }

    /// Exact replies held on this GPU before anything is served with them: a sequence's logits after a prompt, and after a token of its reply, are to the bit
    /// the same read whole, read in three parts and, where there is room for another sequence, beside its rows. The mode is refused in words where one is not.
    pub fn take_exact(&mut self) -> Result<()> {
        let refused = |what: &str| Error(crate::dynamic::exact_refused(&format!("on this Apple GPU {what}")));
        let n = 150.min(self.ctx.saturating_sub(2)).min(self.chunk.saturating_sub(1));
        if n < 4 {
            return Err(refused("the context holds no prompt to compare"));
        }
        let ids = |n: usize, by: usize| (0..n).map(|i| ((i * by + 5) % self.desc.vocab.max(1)) as u32).collect::<Vec<u32>>();
        let (prompt, other) = (ids(n, 37), ids(3, 11));
        let bits = |l: Vec<f32>| l.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        let want = (bits(self.forward_last(0, &prompt, 0)?), bits(self.forward_last(0, &prompt[..1], n)?));
        self.empty(0);
        let (a, b) = (n / 3, n - 1);
        self.forward_last(0, &prompt[..a], 0)?;
        self.forward_last(0, &prompt[a..b], a)?;
        let parts = (bits(self.forward_last(0, &prompt[b..], b)?), bits(self.forward_last(0, &prompt[..1], n)?));
        self.empty(0);
        if parts != want {
            return Err(refused("a prompt read in parts gives other last bits than the prompt read whole"));
        }
        if self.seqs.len() > 1 {
            self.forward_last(1, &other, 0)?;
            let beside = Row::new(other[0], other.len(), &[1]);
            self.round(&[beside], &[PrefillJob { pages: &[0], start: 0, tokens: &prompt, last: true }])?;
            let first = bits(ModelStep::logits(self, 1)?);
            self.round(&[Row::new(other[1], other.len() + 1, &[1]), Row::new(prompt[0], n, &[0])], &[])?;
            let then = bits(ModelStep::logits(self, 1)?);
            (0..2).for_each(|s| self.empty(s));
            if (first, then) != want {
                return Err(refused("a reply beside another has other last bits than alone"));
            }
        }
        crate::dynamic::exact_way_is(crate::dynamic::ExactWay::Batched);
        Ok(())
    }

    /// The prompt chunk the model was sized to (`PassCost::chunk`).
    pub fn chunk_tokens(&self) -> usize {
        self.chunk
    }

    /// A check's: passes of at most `n` tokens (at most the scratch's).
    #[cfg(test)]
    pub(crate) fn set_chunk(&mut self, n: usize) {
        self.chunk = n.min(self.chunk).max(1);
    }

    /// A check's: every pass computed as a reply's rows are, or each its own way.
    #[cfg(all(test, feature = "dev"))]
    pub(crate) fn set_exact(&mut self, on: bool) {
        self.exact = on;
    }

    /// The bytes the weights hold on the GPU.
    pub fn weights_bytes(&self) -> usize {
        self.blocks.iter().map(Block::bytes).sum::<usize>()
            + self.around.bytes()
            + self.embed.as_ref().map_or(0, Lin::bytes)
            + self.head.as_ref().map_or(0, Lin::bytes)
            + self.sight.as_ref().map_or(0, |s| s.tower.bytes())
    }

    /// Each layer's weights' bytes, its keys' and values' bytes a token (f32; every pass's of a looped run) and its recurrent states' (one set of them), by the
    /// model's layer up to the last held (zero for a layer before the stage's); the embedding's and the head's bytes (a tied head's: none of its own).
    pub fn layer_costs(&self) -> (Vec<(usize, usize, usize)>, usize, usize) {
        let mut out = vec![(0, 0, 0); self.layer_of.last().map_or(0, |l| l + 1)];
        for (i, (b, &at)) in self.blocks.iter().zip(&self.layer_of).enumerate() {
            let passes = self.run.iter().filter(|s| s.block == i).count();
            out[at].0 += b.bytes();
            out[at].1 += (4 * b.kv_values() + b.index.iter().map(|&(per, w)| (4 * w).div_ceil(per.max(1))).sum::<usize>()) * passes;
            out[at].2 += b.state_bytes() * passes;
        }
        (out, self.embed.as_ref().map_or(0, Lin::bytes), self.head.as_ref().map_or(0, Lin::bytes))
    }

    /// The bytes every slot's keys and values hold, and those of their recurrent states.
    pub fn cache_bytes(&self) -> (u64, u64) {
        let bytes = |b: &Buf| b.bytes() as u64;
        let kv: u64 = self.seqs.iter().flat_map(|s| &s.kv).map(|(k, v)| bytes(k) + bytes(v)).sum();
        let index: u64 = self.seqs.iter().flat_map(|s| &s.index).map(bytes).sum();
        (kv + index, self.seqs.iter().flat_map(|s| &s.states.sets).flat_map(|s| &s.1).map(bytes).sum())
    }

    /// The bytes a sequence's index caches take (`Block::index`).
    #[cfg(test)]
    pub fn index_bytes(&self) -> usize {
        self.in_order().map(|b| b.index_bytes(cache_rows(self.ctx)).sum::<usize>()).sum()
    }

    pub fn vocab(&self) -> usize {
        self.desc.vocab
    }

    /// The tokens slot 0's sequence holds.
    pub fn held_tokens(&self) -> usize {
        self.seqs[0].held
    }

    /// Room for `n` sequences at once (at least one), a slot each, every one empty; and for a step of a token of each.
    pub fn set_users(&mut self, n: usize) -> Result<()> {
        self.seqs = (0..n.max(1)).map(|_| Seq::default()).collect();
        if n > HEAD_ROWS || n > self.scratch.rows {
            let (rows, heads) = (self.scratch.rows.max(n), HEAD_ROWS.max(n));
            self.scratch = Scratch::new(&self.gpu, self.desc.hidden, &self.blocks, &self.around, rows, heads)?;
            self.flights = self.flights_of(rows, heads)?;
        }
        Ok(())
    }

    /// The tokens of the sequence in `slot` from position `start` (where it holds `start` tokens) run through every block, their keys and values kept; the
    /// logits of the last. The whole model's alone (a stage's is `stage`).
    pub fn forward_last(&mut self, slot: usize, tokens: &[u32], start: usize) -> Result<Vec<f32>> {
        if !self.cut.whole() {
            return err(format!("layers {}..{} of the model: a stage runs its pass through `stage`", self.cut.layers.0, self.cut.layers.1));
        }
        match self.pass(slot, StageIn::Tokens(tokens), start, 1)? {
            StageOut::Logits(mut l) => l.pop().ok_or_else(|| Error("a pass gave no logits".into())),
            StageOut::Rows(_) => err("the whole model gave no logits"),
        }
    }

    /// A stage's pass (`Cut`): `input` (the tokens on the first stage, the stage before's boundary on a later one) of the sequence in `slot` from position
    /// `start` (where it holds `start` tokens) through the stage's layers, their keys and values kept; the boundary for the stage after, or on the last
    /// stage the logits of the last `head_rows` tokens (1 to `HEAD_ROWS`). The boundary is the residual rounded to bf16 (the whole model keeps it f32: a
    /// model cut in stages is not bit for bit the whole one).
    pub fn stage(&mut self, slot: usize, input: StageIn, start: usize, head_rows: usize) -> Result<StageOut> {
        if slot >= self.seqs.len() {
            return err(format!("slot {slot} of {}", self.seqs.len()));
        }
        if start != self.seqs[slot].held {
            return err(format!("a pass at position {start}, where the sequence holds {} tokens", self.seqs[slot].held));
        }
        self.pass(slot, input, start, head_rows)
    }

    /// Forget the sequence in `slot` (its next pass starts at position 0; its keys, values and states are written over).
    pub fn reset(&mut self, slot: usize) -> Result<()> {
        if slot >= self.seqs.len() {
            return err(format!("no slot {slot}"));
        }
        self.empty(slot);
        self.seqs[slot].pictures = Pictures::default();
        Ok(())
    }

    fn empty(&mut self, slot: usize) {
        let s = &mut self.seqs[slot];
        (s.held, s.prompt) = (0, None);
        s.states.back_to(None);
    }

    /// How many of the first `upto` tokens of the sequence in slot `s` are what they would be in a later request's prompt: all of them, but where a window keeps the
    /// prompt (`kinds::Attn::prompt_kept`) those of its prompt alone. A token of a prompt reads every token before it, as it does in any longer prompt; one the
    /// model wrote read the prompt and its last positions.
    fn lasting(&self, s: usize, upto: usize) -> usize {
        match self.seqs[s].prompt {
            Some(p) if self.keeps_prompt() => upto.min(p),
            _ => upto,
        }
    }

    /// Whether an attention's window keeps the prompt (`kinds::Attn::prompt_kept`).
    fn keeps_prompt(&self) -> bool {
        self.desc.blocks.iter().any(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.prompt_kept))
    }

    /// Whether a sequence has states a later token is made of (`States`): it is cut back only to a position whose states are held.
    fn recurs(&self) -> bool {
        self.blocks.iter().any(|b| !b.states.is_empty())
    }

    /// The sequence in `slot` put back to its first `n` tokens (its later positions are written over by the next pass): a chunk refused after some of its
    /// passes ran leaves the slot where the chunk began (#1311; a model with recurrent layers has its states there where it was marked, `ModelStep::mark`).
    /// Nothing where it holds `n` or fewer.
    pub fn back_to(&mut self, slot: usize, n: usize) -> Result<()> {
        if slot >= self.seqs.len() {
            return err(format!("no slot {slot}"));
        }
        if n == 0 {
            self.empty(slot);
        }
        let recurs = self.recurs();
        let s = &mut self.seqs[slot];
        if s.held <= n {
            return Ok(());
        }
        if recurs {
            let i = s.states.at(n).ok_or_else(|| Error(format!("the sequence's states after {n} tokens are not held")))?;
            s.states.back_to(Some(i));
        }
        s.held = n;
        Ok(())
    }

    /// The sequences it has room for (`set_users`), a slot each.
    pub fn users(&self) -> usize {
        self.seqs.len()
    }

    /// The blocks held, in the order a pass runs them (`run`).
    fn in_order(&self) -> impl Iterator<Item = &Block> {
        self.run.iter().map(|s| &self.blocks[s.block])
    }

    /// The keys and values of the sequence in `slot` (every attention the model runs, the whole context) and its recurrent layers' states, made where they
    /// are not yet: at its first pass, or before it (`make_all_caches`).
    fn make_caches(&mut self, slot: usize) -> Result<()> {
        if self.seqs[slot].kv.is_empty() {
            let rows = cache_rows(self.ctx);
            // (an attention that keeps its latents alone has no values: a buffer cannot be empty)
            let two = |(n, hd, vd): (usize, usize, usize)| Ok((self.gpu.buffer(2 * rows * n * hd)?, self.gpu.buffer((2 * rows * n * vd).max(2))?));
            self.seqs[slot].kv = self.in_order().filter_map(|b| b.kv).map(two).collect::<Result<_>>()?;
            self.seqs[slot].index = self.in_order().flat_map(|b| b.index_bytes(rows)).map(|n| self.gpu.buffer(n)).collect::<Result<_>>()?;
        }
        if self.recurs() && self.seqs[slot].states.sets.is_empty() {
            let set = || self.in_order().flat_map(|b| &b.states).map(|&n| self.gpu.buffer(4 * n)).collect::<Result<Vec<Buf>>>();
            let sets = (0..STATE_SETS).map(|_| Ok((None, set()?))).collect::<Result<_>>()?;
            self.seqs[slot].states = States { sets, now: 0, mark: None };
        }
        Ok(())
    }

    /// Every slot's keys and values made now, not at its first pass (a range worker's `prepare` makes its sessions' room, which it then reports).
    pub fn make_all_caches(&mut self) -> Result<()> {
        (0..self.seqs.len()).try_for_each(|s| self.make_caches(s))
    }

    /// The tokens the sequence in `slot` holds.
    pub fn held_at(&self, slot: usize) -> usize {
        self.seqs.get(slot).map_or(0, |s| s.held)
    }

    /// The context the model was sized for.
    pub fn context(&self) -> usize {
        self.ctx
    }

    /// The bytes one slot's keys and values take (made at its first pass: every attention the stage runs, the whole context, bf16), and its recurrent states'.
    pub fn slot_bytes(&self) -> (u64, u64) {
        let rows = cache_rows(self.ctx);
        let kv = self.in_order().map(|b| (2 * rows * b.kv_values() + b.index_bytes(rows).sum::<usize>()) as u64).sum();
        (kv, (STATE_SETS * self.in_order().map(Block::state_bytes).sum::<usize>()) as u64)
    }

    /// One sequence's pass, run to its end: `input` in `slot` from position `start`; the boundary, or the last stage's logits of the last `head_rows` tokens.
    fn pass(&mut self, slot: usize, input: StageIn, start: usize, head_rows: usize) -> Result<StageOut> {
        let len = match &input {
            StageIn::Tokens(v) => v.len(),
            StageIn::Rows(v) => v.len() / self.desc.hidden.max(1),
        };
        if self.cut.last && (head_rows == 0 || head_rows > HEAD_ROWS.min(len.max(1))) {
            return err(format!("the logits of {head_rows} tokens: 1 to {} (the pass's, and {HEAD_ROWS})", HEAD_ROWS.min(len.max(1))));
        }
        let heads: Vec<usize> = if self.cut.last { (len - head_rows.min(len)..len).collect() } else { Vec::new() };
        self.run_stage(input, &[Run { slot, start, len }], 0, &heads)
    }

    /// A step of a stage (`stage`) of a token of each of several sequences, in one pass: `rows` each sequence's slot and the tokens it holds, `input` their
    /// tokens or their rows of the boundary; the boundary of each, or on the last stage the logits of each, bit for bit what the sequence's own pass
    /// of its token gives (`Pass::written`).
    pub fn stage_step(&mut self, rows: &[(usize, usize)], input: StageIn) -> Result<StageOut> {
        if let Some(&(slot, start)) = rows.iter().find(|r| self.seqs.get(r.0).is_none_or(|s| s.held != r.1)) {
            return err(format!("a row at position {start} of slot {slot} of {}, which holds {} tokens", self.seqs.len(), self.held_at(slot)));
        }
        let runs: Vec<Run> = rows.iter().map(|&(slot, start)| Run { slot, start, len: 1 }).collect();
        let heads: Vec<usize> = if self.cut.last { (0..rows.len()).collect() } else { Vec::new() };
        self.run_stage(input, &runs, rows.len(), &heads)
    }

    /// `launch_pass` run to its end: the boundary of the pass's rows, or on the last stage the logits of its rows `heads`.
    fn run_stage(&mut self, input: StageIn, runs: &[Run], written: usize, heads: &[usize]) -> Result<StageOut> {
        let f = self.launch_pass(input, runs, written, heads, &[])?;
        self.land_pass(f)?;
        if !self.cut.last {
            // (the boundary: each value rounded to the nearest bf16, ties to even, as the reference rounds)
            let len: usize = runs.iter().map(|r| r.len).sum();
            let x = &self.scratch.regs[X].read::<f32>()[..len * self.desc.hidden];
            return Ok(StageOut::Rows(x.iter().map(|&v| (crate::runtime::reference::bf16(v).to_bits() >> 16) as u16).collect()));
        }
        Ok(StageOut::Logits((0..heads.len()).map(|r| self.logits_of(f, r)).collect::<Result<_>>()?))
    }

    /// Head row `r` of the pass in flight buffers `f`, once it is waited for: each product through the head's rule.
    fn logits_of(&self, f: usize, r: usize) -> Result<Vec<f32>> {
        let (l, w) = (self.logits.as_ref().ok_or_else(|| Error("the last stage has no head".into()))?, self.head_width());
        if r >= self.flights[f].heads {
            return err(format!("no row {r} in the last step's {}", self.flights[f].heads));
        }
        let z = &self.flights[f].logits.read::<f32>()[r * w..][..self.desc.vocab];
        Ok(z.iter().enumerate().map(|(i, &z)| l.one_at(i, z)).collect())
    }

    /// The head's rule where the GPU applies it (`Pass::largest`); None where a logit also takes a soft cap, a correction or a factor of its entry's own: the
    /// host then finds each row's largest.
    fn head_rule(&self) -> Option<HeadRule> {
        let l = self.logits.as_ref()?;
        let h = &l.head;
        let rounds = match h.rounding {
            Rounding::F32 => 0,
            Rounding::Once => 1,
            Rounding::Twice => 2,
        };
        (h.softcap.is_none() && l.fix.is_none() && l.chan.is_none()).then_some(HeadRule { rounds, scale: h.scale, masked: h.masked.unwrap_or((0, 0)) })
    }

    /// The largest logit of each head row of the pass in flight buffers `f`, once it is waited for.
    fn samples(&self, f: usize) -> Result<Vec<Sample>> {
        let t = &self.flights[f];
        match self.head_rule() {
            Some(_) => {
                let (chosen, largest) = (&t.chosen.read::<u32>()[..t.heads], &t.largest.read::<f32>()[..t.heads]);
                Ok(chosen.iter().zip(largest).map(|(&token, &logit)| Sample { token, logit, logprob: None }).collect())
            }
            None => (0..t.heads).map(|r| Ok(crate::runtime::cpu::largest(&self.logits_of(f, r)?))).collect(),
        }
    }

    /// The pass in flight buffers `f` waited for (nothing where it was). One that failed, or did not end by its deadline, may still write the scratch and the
    /// caches: the model refuses every later pass.
    fn land_pass(&mut self, f: usize) -> Result<()> {
        if let Some((pass, within)) = self.flights[f].pass.take() {
            if let Err(e) = pass.wait(within) {
                self.broken = Some(e.msg.clone());
                return Err(e);
            }
        }
        self.landed = f;
        Ok(())
    }

    /// Every pass in flight waited for, its samples still to be asked: before the host reads or writes what a pass does.
    fn settle(&mut self) -> Result<()> {
        let last = self.landed;
        (0..self.flights.len()).try_for_each(|f| self.land_pass(f))?;
        self.landed = last;
        Ok(())
    }

    /// A pass given to the GPU: the batch `input` (the tokens on the first stage, the boundary of the stage before on a later one), its rows those of `runs`
    /// one after another, each run's keys and values stored in, and its attention reading, its own slot's caches; the products, the norms and the MLPs over
    /// the whole batch, whose first `written` rows are replies' (`Pass::written`). On the last stage the logits of the batch's rows `heads`. `after` are the
    /// batch's tokens the pass before this one chooses, each with its head row there. Returns the flight buffers it uses (`land_pass`, then `logits_of` and `samples`); each run's sequence holds its tokens from here
    /// on, and a pass that was refused changed nothing.
    fn launch_pass(&mut self, input: StageIn, runs: &[Run], written: usize, heads: &[usize], after: &[(usize, usize)]) -> Result<usize> {
        let (d, ctx) = (self.desc.hidden, self.ctx);
        let t: usize = runs.iter().map(|r| r.len).sum();
        if let Some(why) = &self.broken {
            return Err(super::gpu::lost(format!("the model is unusable after a pass that failed ({why}): load it again")));
        }
        if t == 0 || t > self.scratch.rows {
            return err(format!("{t} tokens in a pass of at most {}", self.scratch.rows));
        }
        for (i, r) in runs.iter().enumerate() {
            if r.slot >= self.seqs.len() || runs[..i].iter().any(|o| o.slot == r.slot) {
                let slots: Vec<usize> = runs.iter().map(|r| r.slot).collect();
                return err(format!("a pass of the slots {slots:?}: each a slot of its own of the {}", self.seqs.len()));
            }
            if r.start.checked_add(r.len).is_none_or(|e| e > ctx) {
                return err(format!("{} tokens after {}, where the context holds {ctx}", r.len, r.start));
            }
        }
        let room = self.scratch.last.bytes() / (4 * d.max(1));
        if heads.len() > room || heads.iter().any(|&h| h >= t) {
            return err(format!("the logits of the rows {heads:?} of a pass of {t} tokens, where the head holds {room}"));
        }
        let (now, before) = (self.next, (self.next + FLIGHTS - 1) % FLIGHTS);
        if self.flights[now].pass.is_some() {
            return err(format!("a pass launched over {FLIGHTS} that are not finished"));
        }
        if let Some(a) = after.iter().find(|a| a.0 >= t || a.1 >= self.flights[before].heads || self.head_rule().is_none()) {
            return err(format!("token {} of a pass after row {} of a pass of {} rows", a.0, a.1, self.flights[before].heads));
        }
        // (each slot's keys and values, made the first time it runs)
        runs.iter().try_for_each(|r| self.make_caches(r.slot))?;
        // (the pictures whose rows it is the first to reach)
        if let Some(sight) = &self.sight {
            runs.iter().try_for_each(|r| sight.read(&self.gpu, &mut self.seqs[r.slot].pictures, r.start, r.start + r.len))?;
        }
        let pos: Vec<u32> = runs.iter().flat_map(|r| r.start..r.start + r.len).map(|p| p as u32).collect();
        let most = pos.iter().map(|&p| p as usize + 1).max().unwrap_or(1);
        // (and the states each run reads and writes, where the model has recurrent layers)
        let sets = match self.recurs() {
            true => runs
                .iter()
                .map(|r| {
                    let of = self.seqs[r.slot].states.of_pass(r.start);
                    of.ok_or_else(|| Error(format!("a pass from position {} on, where the states after {} tokens are not held", r.start, r.start)))
                })
                .collect::<Result<Vec<_>>>()?,
            false => vec![(0, 0); runs.len()],
        };
        // (the tokens of an n-gram memory: those the sequences hold, and the pass's, which the host has to know)
        let mut memo = vec![Vec::new(); self.memories.len()];
        if !self.memories.is_empty() {
            let StageIn::Tokens(tokens) = &input else { return err("a model with an n-gram memory runs whole: it reads the tokens") };
            if tokens.len() != t || !after.is_empty() {
                return err("a pass of a model with an n-gram memory whose tokens the pass before it still chooses");
            }
            let mut at = 0;
            for r in runs {
                let held = self.seqs[r.slot].text.get(..r.start);
                let held = held.ok_or_else(|| Error(format!("a pass from position {} on, where the tokens before it are not held", r.start)))?;
                let text = [held, &tokens[at..at + r.len]].concat();
                self.memories.iter().zip(&mut memo).try_for_each(|(m, out)| m.rows(&text, r.start, out))?;
                at += r.len;
            }
        }
        let texts: Vec<Vec<u32>> = match (&input, self.memories.is_empty()) {
            (StageIn::Tokens(tokens), false) => runs
                .iter()
                .scan(0, |at, r| {
                    *at += r.len;
                    Some(tokens[*at - r.len..*at].to_vec())
                })
                .collect(),
            _ => Vec::new(),
        };
        let s = &mut self.scratch;
        // (what the first launch embeds: None on a later stage, whose residual is the boundary it is given)
        let embed = match (input, self.cut.first, &self.embed) {
            (StageIn::Tokens(tokens), true, Some(e)) => {
                if tokens.len() != t {
                    return err(format!("{} tokens for a batch of {t}", tokens.len()));
                }
                if let Some(tok) = tokens.iter().find(|&&tok| tok as usize >= self.desc.vocab) {
                    return err(format!("token {tok} past the vocabulary of {}", self.desc.vocab));
                }
                self.flights[now].token.write(0, tokens);
                Some(e)
            }
            (StageIn::Rows(rows), false, _) => {
                if rows.len() != t * d {
                    return err(format!("a boundary of {} values, not whole rows of {d}", rows.len()));
                }
                s.regs[X].write(0, &rows.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<f32>>());
                None
            }
            (StageIn::Tokens(_), _, _) => {
                return err(format!("layers {}..{}: a later stage takes the boundary of the stage before, not tokens", self.cut.layers.0, self.cut.layers.1))
            }
            (StageIn::Rows(_), _, _) => return err("the first stage takes tokens, not a boundary"),
        };
        self.flights[now].pos.write(0, &pos);
        self.flights[now].memo.iter_mut().zip(&memo).for_each(|(b, rows)| b.write(0, rows));
        if !after.is_empty() {
            let mut from = vec![NOT_AFTER; t];
            after.iter().for_each(|&(i, row)| from[i] = row as u32);
            self.flights[now].after.write(0, &from);
        }
        let (f, s) = (&self.flights[now], &self.scratch);
        let g = self.gpu.clone();
        // (each run's rows of the batch)
        let rows: Vec<std::ops::Range<usize>> = runs
            .iter()
            .scan(0, |at, r| {
                *at += r.len;
                Some(*at - r.len..*at)
            })
            .collect();
        // (set `set` of the pictures' rows to their tokens' rows of the residual, in their place or, `plus`, added)
        let laid = |p: &mut super::gpu::Pass, set: usize, plus: bool| -> Result<()> {
            let Some(sight) = &self.sight else { return Ok(()) };
            for (r, rows) in runs.iter().zip(&rows) {
                let of = sight.laid(&self.seqs[r.slot].pictures, set, r.start, r.len, rows.start)?;
                of.iter().try_for_each(|l| l.launch(p, &s.regs[X], t * d, plus))?;
            }
            Ok(())
        };
        let mut p = g.pass()?;
        p.written(written);
        p.exact(self.exact);
        if let Some(e) = embed {
            if !after.is_empty() {
                p.take_chosen(&f.token, &f.after, t, &self.flights[before].chosen, self.flights[before].heads)?;
            }
            // (times the embedding's factor in bf16, as the reference)
            e.embed(&mut p, &f.token, &s.regs[X], t, crate::runtime::reference::bf16(self.desc.embed.scale))?;
        }
        // (block `at`'s rows of its n-gram memory, or the embedding's)
        let memo = |at: Option<usize>| self.memories.iter().position(|m| m.block == at).and_then(|i| f.memo.get(i));
        let batch = |runs, memo| Batch { tokens: t, token: &f.token, pos: &f.pos, ctx, runs, memo };
        if embed.is_some() {
            let over = self.sight.as_ref().is_none_or(Sight::over_embeddings);
            if over {
                laid(&mut p, 0, false)?;
            }
            self.around.first.iter().try_for_each(|o| o.launch(&mut p, s, &batch(Vec::new(), memo(None))))?;
            if !over {
                laid(&mut p, 0, false)?;
            }
        }
        for step in &self.run {
            // (a looped run's pass: the residual through the final norm, in place, and the run's entry, normed so, added)
            if let (true, Some(fw)) = (step.before != Before::Nothing, &self.final_norm) {
                let (x, entry) = (&s.regs[X], &s.regs[ENTRY]);
                fw.launch(&mut p, x, 0, x, 0, t)?;
                if step.before == Before::Enter {
                    p.part(x, (d, 0), entry, (d, 0), t, d, false)?;
                }
                if step.before != Before::Norm {
                    p.add_scaled(x, entry, t * d, 1.0)?;
                }
            }
            if let Some(sight) = &self.sight {
                sight.before(step.block).try_for_each(|set| laid(&mut p, set, true))?;
            }
            let block = &self.blocks[step.block];
            let mut seen = Vec::with_capacity(runs.len());
            for ((r, rows), &(from, to)) in runs.iter().zip(&rows).zip(&sets) {
                let q = &self.seqs[r.slot];
                let states = (0..block.states.len()).map(|i| {
                    let at = |set: usize| q.states.sets.get(set).and_then(|s| s.1.get(step.states + i));
                    let two = at(from).zip(at(to)).ok_or_else(|| Error("a slot's states for fewer blocks than the model's".into()))?;
                    Ok(Stretch { at: rows.start, tokens: r.len, from: two.0, to: two.1, fresh: r.start == 0 })
                });
                let index = q.index.get(step.index..step.index + block.index.len()).unwrap_or(&[]);
                let other = q.index.get(step.other.0..step.other.0 + step.other.1).unwrap_or(&[]);
                let (prompt, states) = (q.prompt.unwrap_or(ctx), states.collect::<Result<_>>()?);
                let turns = q.pictures.turns.as_ref();
                seen.push(Seen { rows: rows.clone(), start: r.start, prompt, kv: q.kv.get(step.kv), states, index, turns, other });
            }
            let batch = batch(seen, memo(Some(step.block)));
            block.ops.iter().try_for_each(|o| o.launch(&mut p, s, &batch))?;
        }
        if self.cut.last {
            self.around.last.iter().try_for_each(|o| o.launch(&mut p, s, &batch(Vec::new(), None)))?;
        }
        // (the last stage: the rows asked, the final norm, the head's product, and each row's largest where the GPU applies the head's rule)
        if let (true, false, Some(fw)) = (self.cut.last, heads.is_empty(), &self.final_norm) {
            let k = heads.len();
            p.beside(|p| heads.iter().enumerate().try_for_each(|(i, &row)| fw.launch(p, &s.regs[self.around.end], 4 * row * d, &s.last, 4 * i * d, 1)))?;
            let head = self.head.as_ref().or(self.embed.as_ref()).ok_or_else(|| Error("the last stage has no head".into()))?;
            head.product(&mut p, &s.last, &f.logits, k)?;
            if let Some(rule) = self.head_rule() {
                p.largest(&f.logits, &f.chosen, &f.largest, k, self.head_width(), self.desc.vocab, rule)?;
            }
        }
        // (a pass waits for those before it too: its deadline begins with what is left of theirs)
        let waits = self.flights.iter().filter_map(|f| f.pass.as_ref()).map(|w| w.1).sum::<std::time::Duration>();
        let pass = (p.commit(), waits + self.cost.deadline(t, most));
        let f = &mut self.flights[now];
        (f.pass, f.heads) = (Some(pass), heads.len());
        self.next = (now + 1) % FLIGHTS;
        for (r, text) in runs.iter().zip(texts) {
            let q = &mut self.seqs[r.slot];
            q.text.truncate(r.start);
            q.text.extend(text);
        }
        for (r, (_, to)) in runs.iter().zip(sets) {
            let q = &mut self.seqs[r.slot];
            q.held = r.start + r.len;
            if !q.states.sets.is_empty() {
                q.states.wrote(to, r.start, q.held);
            }
        }
        Ok(now)
    }

    /// The one slot of a step's `pages`, or the refusal of another.
    fn slot(&self, pages: &[i32]) -> Result<usize> {
        match pages {
            [s] if *s >= 0 && (*s as usize) < self.seqs.len() => Ok(*s as usize),
            _ => err(format!("the Metal backend has {} slots, a sequence in one of them, not {pages:?}", self.seqs.len())),
        }
    }
}

impl ModelStep for MetalModel {
    fn window(&self) -> usize {
        self.ctx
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
    fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
        let step = self.launch(&[], &[PrefillJob { pages, start, tokens, last }])?;
        Ok(self.finish(step)?.1.pop().flatten())
    }
    fn prefill_rows(&self) -> usize {
        self.seqs.len()
    }
    /// A few prompt tokens beside rows that are decoding, so that a reply being written does not stop for a long prompt: as many as a group of the
    /// products' kernel for the most tokens takes, which costs a token no more than a longer chunk's.
    fn prompt_budget(&self, rows: usize) -> usize {
        self.chunk.saturating_sub(rows).min(BESIDE)
    }
    fn decode(&mut self, rows: &[Row]) -> Result<Vec<Sample>> {
        let step = self.launch(rows, &[])?;
        Ok(self.finish(step)?.0)
    }
    /// The whole model's rounds are one pass: the rows that are decoding and the prompts' chunks beside them.
    fn one_step(&self) -> bool {
        self.cut.whole()
    }
    fn round(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Samples> {
        let step = self.launch(rows, jobs)?;
        self.finish(step)
    }
    /// The next pass is launched while one runs, where the GPU itself finds each row's largest logit (`head_rule`) for the next pass to read; not where the
    /// host reads the tokens too (an n-gram memory's rows).
    fn overlaps(&self) -> bool {
        self.cut.whole() && self.head_rule().is_some() && self.memories.is_empty()
    }
    fn launch(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Launched> {
        let (mut tokens, mut runs, mut heads, mut after) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in rows {
            after.extend(r.after.map(|row| (tokens.len(), row)));
            heads.push(tokens.len());
            runs.push(Run { slot: self.slot(r.pages)?, start: r.pos, len: 1 });
            tokens.push(if r.after.is_some() { 0 } else { r.token });
        }
        for j in jobs {
            runs.push(Run { slot: self.slot(j.pages)?, start: j.start, len: j.tokens.len() });
            tokens.extend_from_slice(j.tokens);
            heads.extend(j.last.then(|| tokens.len() - 1));
        }
        if let Some(r) = runs.iter().find(|r| r.start != self.seqs[r.slot].held) {
            return err(format!("a row at position {}, where the sequence holds {} tokens", r.start, self.seqs[r.slot].held));
        }
        if !self.cut.whole() {
            return err(format!("layers {}..{} of the model: a stage runs its pass through `stage`", self.cut.layers.0, self.cut.layers.1));
        }
        let tag = self.launch_pass(StageIn::Tokens(&tokens), &runs, rows.len(), &heads, &after)?;
        self.flights[tag].asked = (rows.len(), jobs.iter().map(|j| j.last).collect());
        Ok(Launched { done: None, tag })
    }
    fn finish(&mut self, l: Launched) -> Result<Samples> {
        self.land_pass(l.tag)?;
        let (rows, last) = std::mem::take(&mut self.flights[l.tag].asked);
        let mut samples = self.samples(l.tag)?.into_iter();
        let decoded = samples.by_ref().take(rows).collect();
        Ok((decoded, last.into_iter().map(|l| if l { samples.next() } else { None }).collect()))
    }
    /// (what a pass given up writes is waited for, so that its buffers are free; one that fails leaves the model unusable, which the next pass says)
    fn abandon(&mut self) {
        let _ = self.settle();
    }
    /// A finished sequence stays in its slot for a request that begins with its tokens (the whole model's; a stage's sequences are its coordinator's):
    /// its keys and values are the slot's own buffers, in the memory the GPU and the computer share, which a kept sequence holds and an empty slot
    /// holds too. The prompt cache on unified memory: nothing is copied out to keep it.
    fn keeps(&self) -> bool {
        self.cut.whole()
    }
    /// Cut back anywhere among the tokens that last (`lasting`): a position's keys and values are its own row of the caches, and the rows past `upto` are written
    /// again as the sequence goes on. A model with recurrent layers goes on from the last position up to `upto` whose states are held (`States`): its end, or its
    /// mark.
    fn resume(&mut self, slot: i32, upto: usize) -> Result<usize> {
        let s = self.slot(&[slot])?;
        let upto = self.lasting(s, upto);
        if self.recurs() {
            let q = &mut self.seqs[s];
            let Some(i) = q.states.nearest(upto) else { return Ok(0) };
            q.states.back_to(Some(i));
            q.held = q.states.sets[i].0.unwrap_or(0);
            return Ok(q.held);
        }
        if upto == 0 || upto > self.seqs[s].held {
            return Ok(0);
        }
        self.seqs[s].held = upto;
        Ok(upto)
    }
    fn prompt_len(&mut self, slot: i32, n: usize) -> Result<()> {
        // (a model that runs one sequence is asked of the slot -1, its only one)
        let s = if slot < 0 { 0 } else { self.slot(&[slot])? };
        self.seqs[s].prompt = Some(n);
        Ok(())
    }
    /// A recurrent model's states after the `n` tokens the sequence in `slot` holds (or held before a pass launched ahead) stay until another mark.
    fn mark(&mut self, slot: i32, n: usize) -> Result<()> {
        let s = self.slot(&[slot])?;
        let states = &mut self.seqs[s].states;
        states.mark = states.at(n).or(states.mark);
        Ok(())
    }
    /// The first `upto` positions' rows of each block's caches copied from `from`'s buffers into `to`'s (the two in the shared memory: no pass of the GPU); of a
    /// recurrent model those up to the last position whose states are held, with the states.
    fn share(&mut self, from: i32, to: i32, upto: usize) -> Result<usize> {
        let (f, t) = (self.slot(&[from])?, self.slot(&[to])?);
        let upto = self.lasting(f, upto);
        let set = self.seqs[f].states.nearest(upto);
        let n = match (self.recurs(), set) {
            (false, _) => upto.min(self.seqs[f].held),
            (true, Some(i)) => self.seqs[f].states.sets[i].0.unwrap_or(0),
            (true, None) => 0,
        };
        if f == t || n == 0 || self.seqs[t].held != 0 || self.broken.is_some() {
            return Ok(0);
        }
        self.settle()?;
        self.make_caches(t)?;
        let ctx = cache_rows(self.ctx).max(1);
        let mut dst = std::mem::take(&mut self.seqs[t]);
        for ((sk, sv), (dk, dv)) in self.seqs[f].kv.iter().zip(dst.kv.iter_mut()) {
            for (src, d) in [(sk, dk), (sv, dv)] {
                let width = src.bytes() / 2 / ctx;
                d.write(0, &src.read::<u16>()[..n * width]);
            }
        }
        // (what a sparse attention chooses by: a row a position, or a pool's whose positions are all shared)
        let kept: Vec<(usize, usize)> = self.in_order().flat_map(|b| b.index.clone()).collect();
        for ((src, d), (per, w)) in self.seqs[f].index.iter().zip(dst.index.iter_mut()).zip(kept) {
            d.write(0, &src.read::<f32>()[..n / per.max(1) * w]);
        }
        dst.text = self.seqs[f].text.get(..n).map(<[u32]>::to_vec).unwrap_or_default();
        if let Some(i) = set {
            for (src, d) in self.seqs[f].states.sets[i].1.iter().zip(dst.states.sets[0].1.iter_mut()) {
                d.write(0, src.read::<f32>());
            }
            dst.states.sets[0].0 = Some(n);
            (dst.states.now, dst.states.mark) = (0, Some(0));
        }
        dst.held = n;
        self.seqs[t] = dst;
        Ok(n)
    }
    fn images(&mut self, slot: i32, prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<()> {
        // (a model that runs one sequence is asked of the slot -1, its only one)
        let s = if slot < 0 { 0 } else { self.slot(&[slot])? };
        self.pictures(s, prompt, images)
    }
    fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        self.logits_of(self.landed, row)
    }
    fn release(&mut self, pages: &[i32]) -> Result<()> {
        for &p in pages {
            let s = self.slot(&[p])?;
            self.empty(s);
            self.seqs[s].pictures = Pictures::default();
        }
        Ok(())
    }
}

/// Images are off, and `why`: said as the model loads, and kept for the refusal of a request with an image.
fn images_off(why: &str) {
    eprintln!("images: off ({why}): text is served, a request with an image is refused");
    crate::dynamic::set_media_off(format!(" ({why})"));
}

/// What a prompt with images is refused with where the model has no eyes here (`MetalModel::open_sight` said why as it loaded).
pub const NO_IMAGES: &str = "this model reads text alone on this Mac's GPU";

impl crate::conv::Gen for MetalModel {
    fn capacity(&self) -> usize {
        self.ctx
    }

    fn held(&self) -> Option<crate::dev::Held> {
        let (kv, state) = self.cache_bytes();
        Some(crate::dev::Held { weights: self.weights_bytes() as u64, kv, state, kv_type: "bf16", state_type: "f32" })
    }

    fn as_step(&mut self, users: usize) -> Result<Option<(usize, &mut dyn ModelStep)>> {
        Ok(Some((users.clamp(1, self.seqs.len()), self as &mut dyn ModelStep)))
    }

    fn see(&mut self, images: Vec<std::sync::Arc<crate::vision::Image>>) -> Result<()> {
        if self.sight.is_none() && !images.is_empty() {
            return Err(Error::of(crate::ffi::Kind::Request, NO_IMAGES.to_string()));
        }
        self.next_images = images;
        Ok(())
    }

    fn own_speed(&self) -> bool {
        false
    }

    fn reply(&mut self, prompt: &[u32], o: &Reply, each: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, Finish)> {
        if prompt.is_empty() || prompt.len() + 1 > self.ctx {
            return err(format!("{} prompt tokens, where the context holds {}", prompt.len(), self.ctx));
        }
        self.empty(0);
        self.seqs[0].prompt = Some(prompt.len());
        let images = std::mem::take(&mut self.next_images);
        self.pictures(0, prompt, &images)?;
        // (a greedy reply's next step is launched before the one it goes on from is waited for: it reads that one's token on the GPU)
        let greedy = o.params.greedy();
        let ahead = greedy && self.overlaps();
        let mut next: Option<Launched> = None;
        let mut sampler = crate::sampler::Sampler::new(o.params.clone(), prompt);
        let mut s = None;
        for (i, part) in prompt.chunks(self.chunk).enumerate() {
            let at = i * self.chunk;
            s = self.prefill(&[0], at, part, at + part.len() == prompt.len())?;
        }
        let mut s = s.ok_or_else(|| Error("the prompt's last pass gave no sample".into()))?;
        let mut out = Vec::new();
        loop {
            let tok = if greedy { s.token } else { crate::sched::draw_row(&mut crate::sched::Step(self), 0, &mut sampler)?.0 };
            let ended = if !o.ignore_eos && (self.eos.contains(&(tok as i64)) || o.stop_ids.contains(&tok)) {
                Some(Finish::Stop)
            } else {
                out.push(tok);
                match each(tok) {
                    false => Some(Finish::Stopped),
                    true => (out.len() >= o.max_new || prompt.len() + out.len() > self.ctx).then_some(Finish::Length),
                }
            };
            if let Some(why) = ended {
                self.settle()?;
                return Ok((out, why));
            }
            let at = prompt.len() + out.len() - 1;
            let step = match next.take() {
                Some(step) => step,
                None => self.launch(&[Row::new(tok, at, &[0])], &[])?,
            };
            if ahead && out.len() + 1 < o.max_new && at + 2 <= self.ctx {
                next = Some(self.launch(&[Row::after(0, at + 1, &[0])], &[])?);
            }
            s = self.finish(step)?.0[0];
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::runtime::describe::Source;
    use crate::runtime::kinds::{Body, Ffn, Mixer};
    use crate::runtime::reference::model::RefModel;
    use crate::runtime::reference::testing::fill;
    use std::collections::HashMap;

    /// A small Granite (the family's own description: attention of grouped keys with the release's multipliers, the scaled residual, the SwiGLU MLP, an
    /// own head with its logits' factor), or with queries' and keys' norms and a tied head (as Qwen's dense layout reads them: `qk`).
    pub(crate) fn config(qk: bool) -> serde_json::Value {
        let mut c = serde_json::json!({
            "architectures": ["GraniteForCausalLM"], "model_type": "granite", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 3,
            "num_attention_heads": 8, "num_key_value_heads": 2, "vocab_size": 512, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "max_position_embeddings": 4096, "attention_multiplier": 0.125, "embedding_multiplier": 4.0, "residual_multiplier": 0.5, "logits_scaling": 2.0,
            "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false, "hidden_act": "silu"
        });
        if qk {
            c = serde_json::json!({
                "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 3,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
                "max_position_embeddings": 4096, "tie_word_embeddings": true, "hidden_act": "silu"
            });
        }
        c
    }

    /// Every tensor of `d` at its role's shape, drawn from its name (bf16 values, as a release's): norms in [0.5, 1.5], matrices in +-sqrt(3 / columns).
    pub(crate) fn tensors(d: &Described, inter: usize) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        let desc = &d.desc;
        let (h, v) = (desc.hidden, desc.vocab);
        let mut t = HashMap::new();
        let bf = |x: Vec<f32>| x.into_iter().map(crate::runtime::reference::bf16).collect::<Vec<f32>>();
        let mut put = |name: &str, shape: Vec<usize>| {
            let n = shape.iter().product();
            let (lo, hi) = if shape.len() == 1 { (0.5, 1.5) } else { (-(3.0 / shape[1] as f32).sqrt(), (3.0 / shape[1] as f32).sqrt()) };
            t.insert(name.to_string(), (shape, bf(fill(name, n, lo, hi))));
        };
        put(&d.embed, vec![v, h]);
        put(&d.final_norm, vec![h]);
        if let Some(n) = &d.head {
            put(n, vec![v, h]);
        }
        for (b, roles) in desc.blocks.iter().zip(&d.blocks) {
            for (role, s) in roles {
                let Source::Tensor(name) = s else { panic!("{role}: a source of several tensors") };
                let shape = match (&b.body, role.as_str()) {
                    (_, "norm_in") => vec![h],
                    (Body::Mixer(Mixer::Attention(a)), r) => match r {
                        "q" => vec![a.heads * a.head_dim, h],
                        "k" => vec![a.kv_heads * a.head_dim, h],
                        "v" => vec![a.kv_heads * a.v_head_dim, h],
                        "o" => vec![h, a.heads * a.v_head_dim],
                        "q_norm" | "k_norm" => vec![a.head_dim],
                        r => panic!("an attention role {r}"),
                    },
                    (_, "gate" | "up") => vec![inter, h],
                    (_, "down") => vec![h, inter],
                    (_, r) => panic!("a role {r}"),
                };
                put(name, shape);
            }
        }
        t
    }

    /// The largest difference of `got` from `want` over `want`'s largest magnitude. The entries a head never writes (`Head::masked`) are held to be the same
    /// ones on both sides and are left out: their fill, some 1e38, would be the magnitude every other difference is nothing beside.
    fn rel(got: &[f32], want: &[f32]) -> f32 {
        let fill = |x: &&f32| **x == crate::runtime::kinds::Head::MASKED;
        assert!(got.iter().map(|x| fill(&x)).eq(want.iter().map(|x| fill(&x))), "the entries the head never writes");
        let written = |v: &[f32]| v.iter().filter(|x| !fill(x)).copied().collect::<Vec<f32>>();
        crate::runtime::reference::testing::rel(&written(got), &written(want))
    }

    /// Where the values of the layer of place `at` (from 0, among all layers: attention, linear attention, Mamba-2 and convolutions alike) may lie in f32 on
    /// Metal beside the reference's: five products a layer before it, and its own.
    fn near(at: usize, hidden: usize, row: &[f32]) -> f32 {
        crate::runtime::reference::testing::f32_sums_apart(5 * at + 1, hidden, row.iter().fold(0f32, |a, x| a.max(x.abs())))
    }

    /// A dense model's limits (`near`) are the numbers they were when a layer's place was counted among the attention layers alone: all its layers are attention
    /// layers. A mixed model's are of its layers before it, whatever they are.
    #[test]
    fn a_dense_models_limits_are_what_they_were() {
        for qk in [false, true] {
            let d = crate::runtime::describe::describe(&config(qk)).unwrap();
            let t = tensors(&d, 704);
            let mut want = RefModel::load(&d, &|n: &str| t.get(n).cloned()).unwrap();
            let limits: Vec<f32> = caches(&mut want).map(|(at, _)| near(at, 256, &[-2.0, 1.0])).collect();
            // (one, six and eleven products of 256 terms, of a row whose largest is 2)
            assert_eq!(limits, [1.9073486e-6, 1.1444092e-5, 2.0980835e-5], "queries and keys normed {qk}");
        }
    }

    /// What one of the reference's layers keeps of a sequence's tokens in bf16: an attention's keys and values, or a latent attention's latents (its cache then
    /// stands where another's keys do, and it has no values).
    enum Kept<'a> {
        Keys(&'a mut crate::runtime::reference::attention::KvCache, [usize; 2]),
        Latents(&'a mut crate::runtime::reference::mla::LatentCache, usize),
        Window(&'a mut crate::runtime::reference::comp::CompState, usize),
    }

    impl Kept<'_> {
        /// The two rows' widths.
        fn widths(&self) -> [usize; 2] {
            match self {
                Kept::Keys(_, w) => *w,
                Kept::Latents(_, w) | Kept::Window(_, w) => [*w, 0],
            }
        }

        /// The tokens to come go on from `rows`, each token's in turn, and what the reference makes of them is written down.
        fn go_on_from(&mut self, rows: impl Iterator<Item = [Vec<f32>; 2]>) {
            match self {
                Kept::Keys(c, _) => (c.kept, c.made) = (rows.map(|[k, v]| (k, v)).collect(), Some(Vec::new())),
                Kept::Latents(c, _) => (c.kept, c.made_f32) = (rows.map(|[k, _]| k).collect(), Some(Vec::new())),
                Kept::Window(c, _) => (c.kept, c.made_f32) = (rows.map(|[k, _]| k).collect(), Some(Vec::new())),
            }
        }

        /// What the reference made of the tokens since `go_on_from`, and how many given rows it did not come to.
        fn made(&mut self) -> (Vec<[Vec<f32>; 2]>, usize) {
            match self {
                Kept::Keys(c, _) => (c.made.take().unwrap().into_iter().map(|(k, v)| [k, v]).collect(), c.kept.len()),
                Kept::Latents(c, _) => (c.made_f32.take().unwrap().into_iter().map(|k| [k, Vec::new()]).collect(), c.kept.len()),
                Kept::Window(c, _) => (c.made_f32.take().unwrap().into_iter().map(|k| [k, Vec::new()]).collect(), c.kept.len()),
            }
        }

        /// The keys (a latent attention's latents) the reference has made of the tokens since `go_on_from`, before any rounding.
        #[cfg(feature = "dev")]
        fn keys_made(&self) -> Vec<Vec<f32>> {
            match self {
                Kept::Keys(c, _) => c.made.iter().flatten().map(|x| x.0.clone()).collect(),
                Kept::Latents(c, _) => c.made_f32.iter().flatten().cloned().collect(),
                Kept::Window(c, _) => c.made_f32.iter().flatten().cloned().collect(),
            }
        }

        /// The rows it holds, each token's.
        fn rows(&self) -> Vec<[&[f32]; 2]> {
            match self {
                Kept::Keys(c, _) => c.k.iter().zip(&c.v).map(|(k, v)| [&k[..], &v[..]]).collect(),
                Kept::Latents(c, _) => c.lat.iter().map(|k| [&k[..], &[][..]]).collect(),
                Kept::Window(c, _) => c.win.iter().map(|(_, k)| [&k[..], &[][..]]).collect(),
            }
        }
    }

    /// What the reference's layers keep of the sequence it runs, in order, each with its layer's place among all layers.
    fn caches(want: &mut RefModel) -> impl Iterator<Item = (usize, Kept<'_>)> {
        use crate::runtime::reference::SeqState;
        let (slot, mut layers) = (want.slot.at, 0);
        want.layers.iter_mut().filter_map(move |l| {
            let at = layers;
            layers += matches!(l.block.body, Body::Mixer(_)) as usize;
            // (an attention that reads another block's keys has none of its own)
            match &l.block.body {
                Body::Mixer(Mixer::Attention(a)) if a.kv_from.is_none() => {
                    match l.seqs.entry(slot).or_insert_with(|| SeqState::Attention(Default::default())) {
                        SeqState::Attention(c) => Some((at, Kept::Keys(c, [a.kv_heads * a.head_dim, a.kv_heads * a.v_head_dim]))),
                        _ => None,
                    }
                }
                Body::Mixer(Mixer::Mla(a)) if a.kv_from.is_none() => match l.seqs.entry(slot).or_insert_with(|| SeqState::Mla(Default::default())) {
                    SeqState::Mla(c) => Some((at, Kept::Latents(c, a.kv_lora + a.rope_dim))),
                    _ => None,
                },
                Body::Mixer(Mixer::Compressed(a)) => match l.seqs.entry(slot).or_insert_with(|| SeqState::Comp(Default::default())) {
                    SeqState::Comp(c) => Some((at, Kept::Window(c, a.head_dim))),
                    _ => None,
                },
                _ => None,
            }
        })
    }

    /// The regions indexers of the reference (`IndexForm::Regions`), in order: each's block, its layer's place among all layers and its keys' width.
    fn region_indexers(want: &RefModel) -> Vec<(usize, usize, usize)> {
        use crate::runtime::kinds::IndexForm;
        let mixers = want.layers.iter().enumerate().filter(|(_, l)| matches!(l.block.body, Body::Mixer(_)));
        mixers
            .enumerate()
            .filter_map(|(at, (i, l))| match &l.block.body {
                Body::Mixer(Mixer::Attention(a)) => a.indexer.as_ref().filter(|x| matches!(x.form, IndexForm::Regions { .. })).map(|x| (i, at, x.head_dim)),
                _ => None,
            })
            .collect()
    }

    /// What Metal holds of the sequence in slot `slot` for each indexer of three caches, in order: its keys and its gates, a row a token, and its pools' keys. In
    /// a model with an indexer of regions these are its (`region_indexers`).
    fn region_rows(ms: &[MetalModel], slot: usize) -> impl Iterator<Item = [&[f32]; 3]> {
        ms.iter().flat_map(move |m| {
            let of = m.run.iter().filter(|s| m.blocks[s.block].index.len() == 3);
            of.map(move |step| [0, 1, 2].map(|j| m.seqs[slot].index[step.index + j].read::<f32>()))
        })
    }

    /// The reference's cache of the sequence it runs, in block `i`, an attention.
    fn cache_of(want: &mut RefModel, i: usize) -> &mut crate::runtime::reference::attention::KvCache {
        use crate::runtime::reference::SeqState;
        let slot = want.slot.at;
        match want.layers[i].seqs.entry(slot).or_insert_with(|| SeqState::Attention(Default::default())) {
            SeqState::Attention(c) => c,
            _ => panic!("block {i}: no attention's cache"),
        }
    }

    /// Of each regions indexer, in words: which of the regions' keys that Metal holds are not what the reference makes of Metal's own keys and gates, and the
    /// reference's scores and choice of the last token, on those keys and gates.
    fn regions_held(want: &mut RefModel, ms: &[MetalModel], slot: usize) -> String {
        use crate::runtime::reference::attention::region_summary;
        let mut words = String::new();
        for ((i, _, d), rows) in region_indexers(want).into_iter().zip(region_rows(ms, slot)) {
            let block = match &want.layers[i].block.body {
                Body::Mixer(Mixer::Attention(a)) => a.indexer.as_ref().map_or(1, |x| x.block),
                _ => 1,
            };
            let c = cache_of(want, i);
            let of = |x: &[f32], j: usize| (j * block..(j + 1) * block).map(|t| x[t * d..(t + 1) * d].to_vec()).collect::<Vec<_>>();
            let other = (0..c.pos.len() / block).filter(|&j| {
                let (k, g) = (of(rows[0], j), of(rows[1], j));
                let made = region_summary(&k.iter().map(|r| &r[..]).collect::<Vec<_>>(), &g.iter().map(|r| &r[..]).collect::<Vec<_>>());
                made[..] != rows[2][j * d..(j + 1) * d]
            });
            words += &format!("\n  block {i}: regions whose key is not their tokens' {:?}", other.collect::<Vec<_>>());
            for (h, p) in c.picked.iter().flatten().enumerate() {
                words += &format!("\n  block {i}, head {h}: {:?}", p.last().map(|p| (&p.score, &p.own, p.gap)));
            }
        }
        words
    }

    /// The reference `want` made ready to go on from what the slot `slot` of `ms` keeps of the tokens from position `from` on: its caches' keys and values, and
    /// a regions indexer's keys and gates. What it makes of them itself is written down. The regions indexers.
    fn go_on(want: &mut RefModel, ms: &[MetalModel], slot: usize, from: usize, what: &str) -> Vec<(usize, usize, usize)> {
        let held = ms[0].seqs[slot].held;
        let mut kv = ms.iter().flat_map(|m| &m.seqs[slot].kv);
        for (_, mut c) in caches(want) {
            let (k, v) = kv.next().expect("a layer's keys and values");
            let (k, v, [wk, wv]) = (k.read::<u16>(), v.read::<u16>(), c.widths());
            let row = |x: &[u16], w: usize, i: usize| x[i * w..(i + 1) * w].iter().map(|&b| crate::hb_codec::f32_of(b)).collect::<Vec<f32>>();
            c.go_on_from((from..held).map(|i| [row(k, wk, i), row(v, wv, i)]));
            if let Kept::Keys(c, _) = &mut c {
                c.picked = Some(Vec::new());
            }
        }
        assert!(kv.next().is_none(), "{what}: a layer of Metal's the reference has not");
        let indexers = region_indexers(want);
        assert!(indexers.is_empty() || region_rows(ms, slot).count() == indexers.len(), "{what}: the indexers of regions");
        for (&(i, _, d), rows) in indexers.iter().zip(region_rows(ms, slot)) {
            let row = |x: &[f32], t: usize| x[t * d..(t + 1) * d].to_vec();
            let c = cache_of(want, i);
            (c.ikept, c.imade) = ((from..held).map(|t| (row(rows[0], t), row(rows[1], t))).collect(), Some(Vec::new()));
        }
        indexers
    }

    /// How far the reference `want` itself moves where every value of its layers' weights is a part in 2^20 more or less, by the draw: what a product of 256
    /// terms may differ by between two orders of its sum (`testing::f32_sums_apart`). For each of `rows` (a cache's place among them all, a token from `from`
    /// on, 0 its key and 1 its value, and what the reference made of it), the most a value of the row moved by, of four draws. Each draw goes on from the same kept
    /// keys and values, from the states `before` the tokens. A token at which the model multiplies what it is given moves by more than the others, on any
    /// engine.
    fn moves<T>(
        want: &mut RefModel,
        (ms, slot, from): (&[MetalModel], usize, usize),
        before: &[Option<crate::runtime::reference::SeqState>],
        rows: &[(usize, usize, usize, Vec<f32>)],
        run: &mut impl FnMut(&mut RefModel) -> T,
    ) -> Vec<f32> {
        use crate::runtime::reference::Held;
        let at = want.slot.at;
        let own: Vec<_> = want.layers.iter().map(|l| l.p.t.clone()).collect();
        let mut most = vec![0f32; rows.len()];
        for draw in 1..=4u64 {
            for (i, (l, own)) in want.layers.iter_mut().zip(&own).enumerate() {
                match &before[i] {
                    Some(s) => l.seqs.insert(at, s.clone()),
                    None => l.seqs.remove(&at),
                };
                // (a table of whole numbers is no weight)
                for (role, w) in own.iter().filter(|(r, _)| !matches!(r.as_str(), "ngram_map" | "hash")) {
                    let mut r = role.bytes().fold(draw * 1000 + i as u64 + 1, |a, b| a.wrapping_mul(0x100_0000_01b3) ^ b as u64) | 1;
                    let moved = w.f32s().iter().map(|x| {
                        (r ^= r << 13, r ^= r >> 7, r ^= r << 17);
                        x * if r >> 40 & 1 == 1 { 1.0 + 2f32.powi(-20) } else { 1.0 - 2f32.powi(-20) }
                    });
                    let moved = moved.collect();
                    l.p.t.insert(role.clone(), Held::new(w.shape.clone(), moved));
                }
            }
            go_on(want, ms, slot, from, "the reference moved");
            run(want);
            let made: Vec<Vec<[Vec<f32>; 2]>> = caches(want).map(|(_, mut c)| c.made().0).collect();
            for (most, (c, t, k, row)) in most.iter_mut().zip(rows) {
                *most = made[*c][*t][*k].iter().zip(row).fold(*most, |a, (x, y)| a.max((x - y).abs()));
            }
        }
        want.layers.iter_mut().zip(own).for_each(|(l, own)| l.p.t = own);
        most
    }

    /// What `run` gives of the reference `want` on the tokens that `ms` (a model whole, or its stages in order) ran last in their slot `slot`, those from
    /// position `from` on, where each layer goes on from the keys and values that Metal kept of them. A value that lies as near the middle of two bf16 as
    /// the two sides' f32 sums differ is rounded to one here and to the other there, and both are right; so the reference takes Metal's, and no such step is
    /// carried from layer to layer and from token to token: what is left between the two is their f32 arithmetic. Each value taken is held to be a right
    /// rounding of the one the reference itself made in f32 (`testing::rounds_to`, `near`).
    ///
    /// So too the keys and gates a regions indexer chooses by, bf16 whatever the attention's rounding: a closed region's score is made of them, and where two
    /// regions score within such a step of each other the step is the choice. The reference chooses by Metal's, each held to be one that right roundings
    /// make of the reference's own product (`RegionMade::makes`; a gate `rounds_to`); on the same keys its choice has to be Metal's.
    ///
    /// `near` is of sums alone, and there are tokens at which the model multiplies a small difference many times over, in any arithmetic. So where a row has a
    /// value past `near` and within eight times of it, the reference says what that token is worth: how far the row moves in it when its weights move by what
    /// a product's sum may (`moves`). The value has to be a right rounding within that. Every other row is held by `near`.
    fn on_the_kept<T>(want: &mut RefModel, ms: &[MetalModel], slot: usize, from: usize, what: &str, mut run: impl FnMut(&mut RefModel) -> T) -> T {
        use crate::runtime::reference::testing::rounds_to;
        let (hidden, held, at) = (want.desc.hidden, ms[0].seqs[slot].held, want.slot.at);
        let (before, text) = (want.layers.iter().map(|l| l.seqs.get(&at).cloned()).collect::<Vec<_>>(), want.before.clone());
        let indexers = go_on(want, ms, slot, from, what);
        let out = run(want);
        let mut failed = None;
        // (an indexer's own keys first: a wrong one shows in the values of the layers after it)
        for &(i, at, _) in &indexers {
            let c = cache_of(want, i);
            let made = c.imade.take().unwrap();
            assert_eq!((made.len(), c.ikept.len(), c.ikey.len()), (held - from, 0, held), "{what}, layer {at}: the tokens the indexer read");
            for (t, m) in (from..).zip(&made) {
                let (key, gate) = (&c.ikey[t], &c.igate[t]);
                let of = near(at, hidden, &m.gate);
                let gates = m.gate.iter().zip(gate).filter(|(&m, &k)| !rounds_to(k, m, of)).count();
                let other = if !m.makes(key, near(at, hidden, &m.key)) { "key" } else { "gate" };
                if (other == "key" || gates > 0) && failed.is_none() {
                    let words = format!("{what}, layer {at}, position {t}: the indexer's {other} is kept as no right rounding of the reference's product");
                    failed = Some((words, if other == "key" { key.len() } else { gates }, key.len()));
                }
            }
        }
        let mut asked = Vec::new();
        'layers: for (nth, (at, mut c)) in caches(want).enumerate() {
            let (made, left) = c.made();
            if failed.is_some() {
                continue;
            }
            let rows = c.rows();
            assert_eq!((made.len(), left, rows.len()), (held - from, 0, held), "{what}, layer {at}: the tokens run");
            for (i, (made, kept)) in made.iter().zip(&rows[from..]).enumerate() {
                for (k, name) in ["key", "value"].into_iter().enumerate() {
                    let (made, kept) = (&made[k], kept[k]);
                    let near = near(at, hidden, made);
                    let past = |near: f32| (0..made.len()).filter(move |&j| !rounds_to(kept[j], made[j], near));
                    let Some(j) = past(near).next() else { continue };
                    let words = move |near: f32, j: usize| {
                        format!(
                            "{what}, layer {at}, position {}: the {name}'s entry {j} is kept as {:e}, no rounding of {:e} or of an f32 within {near:.1e} of it",
                            from + i,
                            kept[j],
                            made[j]
                        )
                    };
                    if past(8.0 * near).next().is_some() {
                        failed = Some((words(near, j), past(near).count(), made.len()));
                        break 'layers;
                    }
                    asked.push(((nth, i, k, made.clone()), kept.to_vec(), near, words(near, j)));
                }
            }
        }
        if failed.is_none() && !asked.is_empty() {
            // (the states the tokens left are what the next ones go on from)
            let after: Vec<_> = want.layers.iter_mut().map(|l| l.seqs.remove(&at)).collect();
            let text_after = std::mem::replace(&mut want.before, text);
            let rows: Vec<_> = asked.iter().map(|x| x.0.clone()).collect();
            let most = moves(want, (ms, slot, from), &before, &rows, &mut run);
            for (l, s) in want.layers.iter_mut().zip(after) {
                l.seqs.remove(&at);
                s.map(|s| l.seqs.insert(at, s));
            }
            want.before = text_after;
            for ((row, kept, near, words), most) in asked.into_iter().zip(most) {
                println!("{words}: the reference moves the row by {most:.1e}");
                let past = row.3.iter().zip(&kept).filter(|(&m, &k)| !rounds_to(k, m, near.max(most))).count();
                if past > 0 && failed.is_none() {
                    failed = Some((format!("{words}, where the reference itself moves by {most:.1e}"), past, kept.len()));
                }
            }
        }
        if let Some((words, many, of)) = failed {
            println!("up to {many} of the row's {of} are none{}", regions_held(want, ms, slot));
            panic!("{words}");
        }
        out
    }

    /// The reference `want` run anew on `tokens` with roundings of its own from start to end, beside what `m` holds of them in slot 0 and the logits `got`
    /// it gave of the last: printed and not judged. How many of each layer's kept keys and values are another bf16, and how far the logits are off: what a
    /// step of bf16, right on both sides, comes to over the layers.
    fn on_its_own(want: &mut RefModel, m: &MetalModel, (tokens, run): (&[u32], Run), got: &[f32], what: &str) {
        want.clear();
        want.prompt_is(m.seqs[0].prompt.map(|n| n as u32));
        let a = run(want, tokens, 0);
        assert_eq!(m.seqs[0].held, tokens.len(), "{what}: the tokens Metal holds");
        let mut moved = Vec::new();
        for ((k, v), (_, c)) in m.seqs[0].kv.iter().zip(caches(want)) {
            let rows = c.rows();
            let other = |kept: &[u16], of: usize| rows.iter().flat_map(|r| r[of]).zip(kept).filter(|(w, b)| **w != crate::hb_codec::f32_of(**b)).count();
            moved.push((other(k.read::<u16>(), 0), other(v.read::<u16>(), 1), rows.iter().map(|r| r[0].len()).sum::<usize>()));
        }
        println!("{what}, the reference on roundings of its own: off by {:.2e}; other keys, other values, of so many, by layer: {moved:?}", rel(got, &a));
    }

    /// #186's acceptance on a small model: a dense model run whole on the Apple GPU gives the reference's logits (a prompt of 37 tokens in passes of 16,
    /// then eight decode steps, each step's logits) and its greedy tokens. Bound: against the reference in f32 arithmetic (`ModelDesc::f32_over_bf16_keys`), 1e-4 of
    /// the largest logit; against the reference as the family rounds (bf16 at the points its release's readers round), 3e-2, and the same greedy token at
    /// every step. Two layouts: Granite's (multipliers, scaled residual, own head) and Qwen's (queries' and keys' norms, a tied head).
    #[test]
    fn a_dense_model_on_metal_gives_the_references_logits_and_tokens() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for qk in [false, true] {
            let cfg = config(qk);
            let mut d = crate::runtime::describe::describe(&cfg).unwrap();
            crate::runtime::metal::takes::runs_all(&d).unwrap();
            let t = tensors(&d, 704);
            let src = |n: &str| t.get(n).cloned();
            let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
            let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap();
            m.chunk = 16;
            let mut want_rounded = RefModel::load(&d, &src).unwrap();
            d.desc.f32_over_bf16_keys();
            let mut want_f32 = RefModel::load(&d, &src).unwrap();
            // (the prompt in passes of 16, as the scheduler cuts it)
            let mut got = Vec::new();
            for (i, part) in prompt.chunks(16).enumerate() {
                got = m.forward_last(0, part, i * 16).unwrap();
            }
            let (what, mut tokens) = (format!("qk {qk}"), prompt.clone());
            let mut a = on_the_kept(&mut want_f32, std::slice::from_ref(&m), 0, 0, &what, |r| r.forward_last(&prompt, 0).unwrap());
            let mut b = want_rounded.forward_last(&prompt, 0).unwrap();
            let mut worst = (0.0f32, 0.0f32);
            for step in 0..9 {
                let (r32, r16) = (rel(&got, &a), rel(&got, &b));
                worst = (worst.0.max(r32), worst.1.max(r16));
                assert!(r32 <= 1e-4, "qk {qk}, step {step}: off the f32 reference by {r32:.2e}");
                assert!(r16 <= 3e-2, "qk {qk}, step {step}: off the rounded reference by {r16:.2e}");
                let (tg, tw) = (crate::runtime::cpu::largest(&got).token, crate::runtime::cpu::largest(&b).token);
                assert_eq!(tg, tw, "qk {qk}, step {step}: the greedy token");
                if step == 8 {
                    println!("qk {qk}: the largest distance from the f32 reference {:.2e}, from the rounded one {:.2e}", worst.0, worst.1);
                    on_its_own(&mut want_f32, &m, (&tokens, &mut plainly), &got, &what);
                    break;
                }
                let pos = prompt.len() + step;
                tokens.push(tg);
                got = m.forward_last(0, &[tg], pos).unwrap();
                a = on_the_kept(&mut want_f32, std::slice::from_ref(&m), 0, pos, &what, |r| r.forward_last(&[tg], pos as u32).unwrap());
                b = want_rounded.forward_last(&[tg], pos as u32).unwrap();
            }
        }
    }

    /// A step of several sequences through the scheduler's `decode`: `rows` are each sequence's slot, its token and its position; each row's logits.
    fn forward_rows(m: &mut MetalModel, rows: &[(usize, u32, usize)]) -> Result<Vec<Vec<f32>>> {
        let pages: Vec<[i32; 1]> = rows.iter().map(|r| [r.0 as i32]).collect();
        let step: Vec<Row> = rows.iter().zip(&pages).map(|(r, p)| Row::new(r.1, r.2, p)).collect();
        let samples = ModelStep::decode(m, &step)?;
        let logits = (0..rows.len()).map(|r| ModelStep::logits(m, r)).collect::<Result<Vec<_>>>()?;
        for (s, l) in samples.iter().zip(&logits) {
            let want = crate::runtime::cpu::largest(l);
            assert_eq!((s.token, s.logit), (want.token, want.logit), "the largest logit as the GPU finds it");
        }
        Ok(logits)
    }

    /// #1274's step of several sequences: three sequences of different lengths, a token each in one pass of the GPU (the scheduler's `decode` of three rows), give each sequence the logits and the greedy token its own pass gives it (a second model, one sequence
    /// after another), at every one of six steps, in both layouts; each sequence holds a token more after each step. Rows of one slot, a row at a
    /// position its sequence is not at and more rows than a pass's head are refused, and the sequences are as they were.
    #[test]
    fn several_sequences_in_one_step_on_metal_are_each_its_own_pass() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for qk in [false, true] {
            let d = crate::runtime::describe::describe(&config(qk)).unwrap();
            let t = tensors(&d, 704);
            let src = |n: &str| t.get(n).cloned();
            let (mut one, mut alone) =
                (MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap(), MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap());
            one.set_users(3).unwrap();
            alone.set_users(3).unwrap();
            let prompts: Vec<Vec<u32>> =
                [5usize, 16, 9].iter().enumerate().map(|(s, &n)| (0..n as u32).map(|i| (i * 37 + 11 * s as u32 + 3) % 512).collect()).collect();
            let mut next = Vec::new();
            // (in passes of 12 tokens: the first 12 of slot 1's prompt, which are kept below, are a pass of their own, as they are in the fresh run)
            let read = |m: &mut MetalModel, s: usize, p: &[u32]| p.chunks(12).enumerate().map(|(i, c)| m.forward_last(s, c, 12 * i).unwrap()).last().unwrap();
            for (s, p) in prompts.iter().enumerate() {
                let (a, b) = (read(&mut one, s, p), read(&mut alone, s, p));
                assert_eq!(a, b, "qk {qk}: the prompt of slot {s}");
                next.push(crate::runtime::cpu::largest(&a).token);
            }
            for step in 0..6 {
                let rows: Vec<(usize, u32, usize)> = (0..3).map(|s| (s, next[s], prompts[s].len() + step)).collect();
                // (the last three steps with the rows in another order)
                let order = if step < 3 { [0usize, 1, 2] } else { [2, 0, 1] };
                let mut got = vec![Vec::new(); 3];
                let step_rows: Vec<(usize, u32, usize)> = order.iter().map(|&i| rows[i]).collect();
                for (l, &i) in forward_rows(&mut one, &step_rows).unwrap().into_iter().zip(&order) {
                    got[i] = l;
                }
                for (s, r) in rows.iter().enumerate() {
                    let want = alone.forward_last(r.0, &[r.1], r.2).unwrap();
                    let off = rel(&got[s], &want);
                    assert!(off <= 1e-6, "qk {qk}, step {step}, slot {s}: off its own pass by {off:.2e}");
                    assert_eq!(crate::runtime::cpu::largest(&got[s]).token, crate::runtime::cpu::largest(&want).token, "qk {qk}, step {step}, slot {s}");
                    assert_eq!(one.held_at(s), r.2 + 1);
                    next[s] = crate::runtime::cpu::largest(&want).token;
                }
            }
            // (the prompt cache: slot 1 cut back to its first 12 tokens and gone on in, and those 12 shared into an emptied slot 2, give the
            // logits, to the bit, of a sequence that ran the same tokens from its first, in passes of the same lengths)
            let tail: Vec<u32> = (0..5).map(|i| 400 + i).collect();
            let fresh: Vec<u32> = prompts[1][..12].iter().chain(&tail).copied().collect();
            ModelStep::release(&mut alone, &[0]).unwrap();
            alone.forward_last(0, &fresh[..12], 0).unwrap();
            let want = alone.forward_last(0, &tail, 12).unwrap();
            assert!(ModelStep::keeps(&one));
            ModelStep::release(&mut one, &[2]).unwrap();
            assert_eq!(ModelStep::share(&mut one, 1, 2, 12).unwrap(), 12);
            assert_eq!(ModelStep::resume(&mut one, 1, 12).unwrap(), 12);
            assert_eq!(ModelStep::resume(&mut one, 1, 13).unwrap(), 0, "past what it holds");
            assert_eq!(ModelStep::share(&mut one, 1, 0, 12).unwrap(), 0, "a slot that holds a sequence takes no other's start");
            for slot in [1, 2] {
                let got = one.forward_last(slot, &tail, 12).unwrap();
                assert!(got == want, "qk {qk}: slot {slot} gone on from a kept start is off a fresh run by {:.2e}", rel(&got, &want));
            }
            // (what a step refuses, and nothing moved)
            let held: Vec<usize> = (0..3).map(|s| one.held_at(s)).collect();
            assert!(forward_rows(&mut one, &[(0, 1, held[0]), (0, 2, held[0])]).unwrap_err().msg.contains("each a slot of its own"));
            assert!(forward_rows(&mut one, &[(0, 1, held[0]), (1, 2, held[1] + 1)]).unwrap_err().msg.contains("where the sequence holds"));
            assert!(forward_rows(&mut one, &[(0, 1, held[0]), (3, 2, 0)]).unwrap_err().msg.contains("has 3 slots"));
            assert_eq!((0..3).map(|s| one.held_at(s)).collect::<Vec<_>>(), held);
        }
    }

    /// A reply's rows have the same bits alone and beside others: 15 sequences, each given its tokens in passes of its own in one model and, in another, in
    /// steps of 1 to 15 rows, most of them with the next tokens of a sixteenth sequence's prompt read beside them (31 to 128 of them). Every logit of every
    /// row is the same, for matrices as a release stores them and packed at each lossy level, dense models and one of experts.
    #[test]
    fn a_replys_rows_have_their_own_bits_beside_others_and_a_prompts_tokens() {
        let gpu = Arc::new(Gpu::open().unwrap());
        const REPLIES: usize = 15;
        for (what, cfg) in [("dense", config(false)), ("dense with key norms", config(true)), ("experts", experts_config(true))] {
            let d = crate::runtime::describe::describe(&cfg).unwrap();
            let t = if what == "experts" { drawn(&d) } else { tensors(&d, 704) };
            let from = release(&format!("own-bits-{}", what.replace(' ', "-")), &cfg, &t);
            for level in [None, Some(crate::weights::Layout::Int6), Some(crate::weights::Layout::Int5), Some(crate::weights::Layout::Int4)] {
                let what = format!("{what}, {}", level.map_or("as released", |l| l.name()));
                let load = || {
                    let mut m = match level {
                        None => MetalModel::load(gpu.clone(), &from, &ModelConfig::load(&from).unwrap(), 1024).unwrap(),
                        Some(l) => {
                            let save = from.join(l.name());
                            if !save.exists() {
                                crate::pack::run_with(&from.to_string_lossy(), &save, 2, l, true).unwrap();
                            }
                            MetalModel::load_saved(gpu.clone(), &save, &ModelConfig::load(&save).unwrap(), 1024).unwrap().0
                        }
                    };
                    m.set_users(REPLIES + 1).unwrap();
                    m
                };
                let (mut one, mut alone) = (load(), load());
                let mut next = Vec::new();
                for s in 0..REPLIES {
                    let p: Vec<u32> = (0..3 + 7 * s as u32 % 40).map(|i| (i * 37 + 11 * s as u32 + 3) % 512).collect();
                    let (a, b) = (one.forward_last(s, &p, 0).unwrap(), alone.forward_last(s, &p, 0).unwrap());
                    assert_eq!(a, b, "{what}: the prompt of slot {s}");
                    next.push(crate::runtime::cpu::largest(&a).token);
                }
                let slots: Vec<[i32; 1]> = (0..=REPLIES as i32).map(|s| [s]).collect();
                for n in 1..=REPLIES {
                    // (the rows in another order at each step, and not always the same sequences)
                    let who: Vec<usize> = (0..n).map(|i| (4 * i + n) % REPLIES).collect();
                    let rows: Vec<Row> = who.iter().map(|&s| Row::new(next[s], one.held_at(s), &slots[s])).collect();
                    let (start, long) = (one.held_at(REPLIES), [128u32, 0, 100, 44, 31][n % 5]);
                    let read: Vec<u32> = (0..long).map(|i| (i * 29 + 5 * n as u32) % 512).collect();
                    let jobs = [PrefillJob { pages: &slots[REPLIES], start, tokens: &read, last: false }];
                    ModelStep::round(&mut one, &rows, if long > 0 { &jobs } else { &[] }).unwrap();
                    for (r, &s) in who.iter().enumerate() {
                        let got = ModelStep::logits(&mut one, r).unwrap();
                        let want = alone.forward_last(s, &[next[s]], alone.held_at(s)).unwrap();
                        let apart = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        assert_eq!(apart, 0, "{what}: logits of row {r} of {n}, {long} tokens of a prompt beside them, that are not the reply's alone");
                        next[s] = crate::runtime::cpu::largest(&want).token;
                    }
                }
            }
            std::fs::remove_dir_all(&from).unwrap();
        }
    }

    /// #1275: a step launched while the one before it runs, its rows reading that one's tokens on the GPU, gives each sequence the tokens it gets a pass at a
    /// time; the first of them has a third prompt's chunk beside its two rows, whose first token the next step reads as well. A third step over two in flight,
    /// and a row after a head row the pass before does not have, are refused; steps given up leave a model that runs on.
    #[test]
    fn a_step_launched_over_the_one_before_it_goes_on_from_its_tokens() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for qk in [false, true] {
            let d = crate::runtime::describe::describe(&config(qk)).unwrap();
            let t = tensors(&d, 704);
            let src = |n: &str| t.get(n).cloned();
            let (mut one, mut alone) =
                (MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap(), MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap());
            one.set_users(3).unwrap();
            assert!(one.one_step() && one.overlaps());
            let prompts: Vec<Vec<u32>> =
                [5usize, 16, 21].iter().enumerate().map(|(s, &n)| (0..n as u32).map(|i| (i * 41 + 13 * s as u32 + 7) % 512).collect()).collect();
            let want: Vec<Vec<u32>> = prompts
                .iter()
                .map(|p| {
                    ModelStep::release(&mut alone, &[0]).unwrap();
                    let mut l = alone.forward_last(0, p, 0).unwrap();
                    let mut out = vec![crate::runtime::cpu::largest(&l).token];
                    for i in 0..6 {
                        l = alone.forward_last(0, &[out[i]], p.len() + i).unwrap();
                        out.push(crate::runtime::cpu::largest(&l).token);
                    }
                    out
                })
                .collect();
            let slots = [[0i32], [1], [2]];
            for s in 0..2 {
                assert_eq!(one.prefill(&slots[s], 0, &prompts[s], true).unwrap().unwrap().token, want[s][0]);
            }
            let rows: Vec<Row> = (0..2).map(|s| Row::new(want[s][0], prompts[s].len(), &slots[s])).collect();
            let mut flying = one.launch(&rows, &[PrefillJob { pages: &slots[2], start: 0, tokens: &prompts[2], last: true }]).unwrap();
            let mut got: Vec<Vec<u32>> = vec![vec![want[0][0]], vec![want[1][0]], Vec::new()];
            for step in 0..5 {
                let after: Vec<Row> = (0..3).map(|s| Row::after(s, one.held_at(s), &slots[s])).collect();
                let next = one.launch(&after, &[]).unwrap();
                if step == 0 {
                    let third: Vec<Row> = (0..3).map(|s| Row::after(s, one.held_at(s), &slots[s])).collect();
                    assert!(one.launch(&third, &[]).err().unwrap().msg.contains("not finished"));
                }
                let (decoded, prompted) = one.finish(std::mem::replace(&mut flying, next)).unwrap();
                decoded.iter().chain(prompted.iter().flatten()).zip(&mut got).for_each(|(s, g)| g.push(s.token));
            }
            assert!(one.launch(&[Row::after(3, one.held_at(0), &[0])], &[]).is_err());
            one.abandon();
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g[..], w[..g.len()], "qk {qk}");
            }
            // (and the one answer of `run`, whose steps are launched so)
            let o = Reply { max_new: 7, ignore_eos: true, ..Default::default() };
            assert_eq!(crate::conv::Gen::reply(&mut one, &prompts[2], &o, &mut |_| true).unwrap().0, want[2], "qk {qk}");
        }
    }

    /// A small mixture of experts. `stacked`: Granite Swash's layout (every expert of a layer in one tensor a matrix, a softmax over the chosen logits, a
    /// shared expert, the family's multipliers, a tied head); else Flint's (a tensor an expert, a sigmoid router renormed, a shared expert, a dense layer
    /// first, queries' and keys' norms, a head of its own). Both choose 2 of 6 experts, with windows of 8 positions and a learned sink a head.
    fn experts_config(stacked: bool) -> serde_json::Value {
        match stacked {
            true => serde_json::json!({
                "architectures": ["GraniteMoeSWAForCausalLM"], "model_type": "granitemoe_swa", "hidden_size": 256, "intermediate_size": 128,
                "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 512, "rms_norm_eps": 1e-5,
                "max_position_embeddings": 4096, "attention_multiplier": 0.125, "embedding_multiplier": 4.0, "residual_multiplier": 0.5,
                "logits_scaling": 2.0, "tie_word_embeddings": true, "attention_bias": false, "mlp_bias": false, "hidden_act": "silu",
                "num_local_experts": 6, "num_experts_per_tok": 2, "shared_intermediate_size": 128, "sliding_window": 8,
                "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}
            }),
            false => serde_json::json!({
                "architectures": ["FlintForCausalLM"], "model_type": "flint", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 3,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
                "max_position_embeddings": 4096, "tie_word_embeddings": false, "attention_bias": false, "hidden_act": "silu", "decoder_sparse_step": 1,
                "mlp_only_layers": [0], "moe_intermediate_size": 128, "norm_topk_prob": true, "num_experts": 6, "num_experts_per_tok": 2,
                "router_score_function": "sigmoid", "shared_expert_intermediate_size": 192, "sliding_window": 8, "use_sliding_window": true,
                "softmax_type": "learnable", "no_rope_layer_indices": [0, 2],
                "layer_types": ["full_attention", "sliding_attention", "full_attention"]
            }),
        }
    }

    /// Every tensor of `d` at the shape its description gives, drawn from its name as `tensors` draws them; a head's learned sinks in [-1, 1].
    fn drawn(d: &Described) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        let one = |(name, shape): (&String, &Vec<usize>)| {
            let wide = (3.0 / shape[shape.len() - 1] as f32).sqrt();
            let (lo, hi) = match shape.len() {
                1 if name.ends_with("sinks") || name.ends_with("softmax_offset") => (-1.0, 1.0),
                1 => (0.5, 1.5),
                _ => (-wide, wide),
            };
            let v = fill(name, shape.iter().product(), lo, hi).into_iter().map(crate::runtime::reference::bf16).collect();
            (name.clone(), (shape.clone(), v))
        };
        d.shapes.iter().map(one).collect()
    }

    /// A model of config `cfg` and tensors `t` written as a release (its config and a bf16 safetensors file) in a new directory of `name`'s.
    fn release(name: &str, cfg: &serde_json::Value, t: &HashMap<String, (Vec<usize>, Vec<f32>)>) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("glyd-metal-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let mut names: Vec<&String> = t.keys().collect();
        names.sort();
        let bytes: Vec<(&str, Vec<u64>, Vec<u8>)> = names
            .iter()
            .map(|n| {
                let (shape, v) = &t[*n];
                (n.as_str(), shape.iter().map(|&x| x as u64).collect(), v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect())
            })
            .collect();
        let list: Vec<(&str, &str, Vec<u64>, &[u8])> = bytes.iter().map(|(n, s, b)| (*n, "BF16", s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &list).unwrap();
        dir
    }

    /// The reference in f32 arithmetic on the weights the save in `dir` decodes to on the CPU.
    pub fn f32_reference(dir: &Path, c: &ModelConfig) -> RefModel {
        let (mut d, _) = crate::runtime::describe::describe_dir_of(dir, c).unwrap();
        d.desc.f32_over_bf16_keys();
        let mut held = crate::runtime::cpu::Decoded::new();
        glyd_gpu::save::decoded_each(dir, 8, &glyd_gpu::save::Decoder::Cpu, &mut |n, s, v| {
            held.insert(n, (s.iter().map(|&x| x as usize).collect(), v));
        })
        .unwrap();
        let mut m = RefModel::load(&d, &|n| crate::runtime::cpu::saved_tensor(&held, n)).unwrap();
        crate::runtime::cpu::put_token_map(&mut m, dir).unwrap();
        m
    }

    /// How many of the keys and values the sequence in slot `s` of `m` holds are another bf16 than those of the same tokens in slot 0 of `whole`.
    #[cfg(feature = "dev")]
    pub fn kept_apart(m: &MetalModel, s: usize, whole: &MetalModel, what: &str) -> usize {
        let (a, b) = (&m.seqs[s], &whole.seqs[0]);
        assert_eq!((a.held, a.kv.len()), (b.held, b.kv.len()), "{what}: the tokens held and the layers that keep them");
        let widths = m.run.iter().filter_map(|s| m.blocks[s.block].kv).map(|(heads, hd, vd)| (heads * hd, heads * vd));
        let other = |x: &Buf, y: &Buf, n: usize| x.read::<u16>()[..n].iter().zip(&y.read::<u16>()[..n]).filter(|(x, y)| x != y).count();
        a.kv.iter().zip(&b.kv).zip(widths).map(|(((k, v), (wk, wv)), (kw, vw))| other(k, wk, a.held * kw) + other(v, wv, a.held * vw)).sum()
    }

    /// The logits `got` that the sequence in slot `s` of `m` gave after the tokens `text`, beside the reference `want` on those tokens read whole, on the keys
    /// and values that slot keeps (`on_the_kept`), the slot's prompt its prompt: within 1e-4 of the largest and the same greedy token. The distance, and the
    /// reference's logits.
    #[cfg(feature = "dev")]
    pub fn slot_held_to(want: &mut RefModel, m: &MetalModel, s: usize, text: &[u32], got: &[f32], what: &str) -> (f32, Vec<f32>) {
        slot_held_to_by(want, m, s, (text, &mut plainly), got, what)
    }

    /// The reference run on tokens from a position on: the logits of the last. `plainly`, or on a prompt with pictures (`seen::Looks::run`).
    pub type Run<'a> = &'a mut dyn FnMut(&mut RefModel, &[u32], u32) -> Vec<f32>;

    fn plainly(r: &mut RefModel, tokens: &[u32], start: u32) -> Vec<f32> {
        r.forward_last(tokens, start).unwrap()
    }

    /// `slot_held_to`, the reference run as `run` runs it.
    #[cfg(feature = "dev")]
    pub fn slot_held_to_by(want: &mut RefModel, m: &MetalModel, s: usize, (text, run): (&[u32], Run), got: &[f32], what: &str) -> (f32, Vec<f32>) {
        want.clear();
        want.prompt_is(m.seqs[s].prompt.map(|n| n as u32));
        let a = on_the_kept(want, std::slice::from_ref(m), s, 0, what, |r| run(r, text, 0));
        let off = rel(got, &a);
        assert!(off <= 1e-4, "{what}: off the f32 reference by {off:.2e}");
        assert_eq!(crate::runtime::cpu::largest(got).token, crate::runtime::cpu::largest(&a).token, "{what}: the greedy token");
        (off, a)
    }

    /// Whether `m` has recurrent layers: a sequence of it goes on from a marked position alone.
    #[cfg(feature = "dev")]
    pub fn recurs(m: &MetalModel) -> bool {
        m.recurs()
    }

    /// Whether a window of `m`'s keeps the prompt: a sequence of it goes on from a place in its prompt, or from its prompt's end.
    #[cfg(feature = "dev")]
    pub fn keeps_prompt(m: &MetalModel) -> bool {
        m.keeps_prompt()
    }

    /// `m`'s logits as the head's products, its factor and its soft cap make them, rounded nowhere, as the reference's in f32 are: a release's head may round
    /// each to bf16 (`Head::rounding`), a step some forty times the bound. (The rounding itself is the reference's own function, `Logits::one_at`.)
    pub fn head_in_f32(m: &mut MetalModel) {
        m.logits.as_mut().unwrap().head.rounding = Rounding::F32;
    }

    /// One key of each attention layer of `m` moved a single bf16 step, where the f32 value is far from the middle of two: the check of the kept keys
    /// (`on_the_kept`) stops at that layer, token and entry, and passes with the key as it was before and after. How many layers were tried. Printed: of all the
    /// keys, how many a step up and a step down would both be seen in, by the limit of the layer's place among all layers and by the one of its place among
    /// the attention layers.
    #[cfg(feature = "dev")]
    pub fn a_step_is_seen(m: &mut MetalModel, want: &mut RefModel, what: &str) -> usize {
        use crate::runtime::reference::testing::rounds_to;
        let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
        m.chunk = 16;
        for (i, part) in prompt.chunks(16).enumerate() {
            m.forward_last(0, part, i * 16).unwrap();
        }
        let hidden = want.desc.hidden;
        let mut made = Vec::new();
        want.clear();
        on_the_kept(want, std::slice::from_ref(m), 0, 0, what, |r| {
            r.forward_last(&prompt, 0).unwrap();
            made.extend(caches(r).map(|(at, c)| (at, c.keys_made())));
        });
        let step = |x: f32, by: i32| f32::from_bits(((x.to_bits() >> 16) as i32 + by) as u32 * 65536);
        for (layer, (at, rows)) in made.iter().enumerate() {
            let (mut all, mut seen, mut before, mut best) = (0, 0, 0, (1.0f32, 0, 0));
            for (t, row) in rows.iter().enumerate() {
                let largest = row.iter().fold(0f32, |a, x| a.max(x.abs()));
                let told = |x: f32, near: f32| [-1, 1].iter().all(|&by| !rounds_to(step(crate::runtime::reference::bf16(x), by), x, near));
                for (j, &x) in row.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    (all, seen, before) = (all + 1, seen + told(x, near(*at, hidden, row)) as usize, before + told(x, near(layer, hidden, row)) as usize);
                    let kept = crate::runtime::reference::bf16(x);
                    let from_it = (x - kept).abs() / (step(kept, 1) - kept).abs();
                    if x.abs() >= largest / 2.0 && from_it < best.0 {
                        best = (from_it, t, j);
                    }
                }
            }
            println!("{what}, layer {at}: a step is seen in {seen} of {all} keys, by the attention layers' count in {before}");
            let (_, t, j) = best;
            let entry = t * rows[t].len() + j;
            let was = m.seqs[0].kv[layer].0.read::<u16>()[entry];
            m.seqs[0].kv[layer].0.write(entry, &[was + 1]);
            want.clear();
            let run = std::panic::AssertUnwindSafe(|| {
                on_the_kept(want, std::slice::from_ref(m), 0, 0, what, |r| r.forward_last(&prompt, 0).unwrap());
            });
            let why = std::panic::catch_unwind(run).err().and_then(|e| e.downcast_ref::<String>().cloned()).unwrap_or_default();
            println!("a key one step off: {why}");
            let place = format!("layer {at}, position {t}: the key's entry {j} is kept as");
            assert!(why.contains(&place), "{what}: a key moved one step at {place}: {why:?}");
            m.seqs[0].kv[layer].0.write(entry, &[was]);
        }
        want.clear();
        on_the_kept(want, std::slice::from_ref(m), 0, 0, what, |r| r.forward_last(&prompt, 0).unwrap());
        made.len()
    }

    /// The tokens of a check's prompt for the model `d`: 37, or three more than the largest pool of a compressed attention holds, so that one has closed.
    pub fn prompt_tokens(d: &ModelDesc) -> usize {
        let of = |b: &crate::runtime::kinds::Block| if let Body::Mixer(Mixer::Compressed(c)) = &b.body { c.ratio } else { 0 };
        let largest = d.blocks.iter().map(of).max().unwrap_or(0);
        if largest > 34 {
            largest + 3
        } else {
            37
        }
    }

    /// `m` against the reference `want` in f32 arithmetic: a prompt (`prompt_tokens`) in passes of 16, then eight decode steps; each step's logits within
    /// 1e-4 of the largest and the same greedy token. Returns the largest distance.
    pub fn held_to(m: &mut MetalModel, want: &mut RefModel, what: &str) -> f32 {
        let prompt: Vec<u32> = (0..prompt_tokens(&want.desc) as u32).map(|i| (i * 37 + 11) % 512).collect();
        held_to_by(m, want, (&prompt, &mut plainly), what)
    }

    /// `held_to` on the tokens `prompt`, the reference run as `run` runs it.
    pub fn held_to_by(m: &mut MetalModel, want: &mut RefModel, (prompt, run): (&[u32], Run), what: &str) -> f32 {
        want.clear();
        head_in_f32(m);
        m.chunk = 16;
        let mut got = Vec::new();
        for (i, part) in prompt.chunks(16).enumerate() {
            got = m.forward_last(0, part, i * 16).unwrap();
        }
        let mut a = on_the_kept(want, std::slice::from_ref(m), 0, 0, what, |r| run(r, prompt, 0));
        // (the prompt ends here: an attention whose window keeps it reads no other token past the window)
        m.seqs[0].prompt = Some(prompt.len());
        want.prompt_is(Some(prompt.len() as u32));
        let (mut worst, mut tokens) = (0.0f32, prompt.to_vec());
        for pos in prompt.len()..prompt.len() + 9 {
            let off = rel(&got, &a);
            worst = worst.max(off);
            assert!(off <= 1e-4, "{what}, position {pos}: off the f32 reference by {off:.2e}");
            let token = crate::runtime::cpu::largest(&got).token;
            assert_eq!(token, crate::runtime::cpu::largest(&a).token, "{what}, position {pos}: the greedy token");
            tokens.push(token);
            got = m.forward_last(0, &[token], pos).unwrap();
            a = on_the_kept(want, std::slice::from_ref(m), 0, pos, what, |r| run(r, &[token], pos as u32));
        }
        println!("{what}: the largest distance from the f32 reference {worst:.2e}");
        on_its_own(want, m, (&tokens, run), &got, what);
        worst
    }

    /// #187's mixture of experts on a small model, its 16-bit experts multiplied as a release stores them, in one tensor a layer or a tensor each: the
    /// reference's logits and greedy tokens (`held_to`). (The reference as the family rounds is no bound here: a random model's router has near ties,
    /// which a rounding chooses otherwise; a release's run is held to it.)
    #[test]
    fn a_model_of_experts_on_metal_gives_the_references_logits_and_tokens() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for stacked in [true, false] {
            let mut d = crate::runtime::describe::describe(&experts_config(stacked)).unwrap();
            crate::runtime::metal::takes::runs_all(&d).unwrap();
            let t = drawn(&d);
            let src = |n: &str| t.get(n).cloned();
            let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap();
            d.desc.f32_over_bf16_keys();
            held_to(&mut m, &mut RefModel::load(&d, &src).unwrap(), &format!("experts as stored, stacked {stacked}"));
        }
    }

    /// A small model saved at each lossy level (kestrel, linnet, wren) by the packer and run from its packs as `glyd run` loads them: a dense one, and
    /// mixtures of experts whose release stacks a layer's experts or stores a tensor each. The logits and greedy tokens are the reference's on the weights
    /// the CPU decodes from the same save (`held_to`), and the weights held on the GPU are the packs, smaller at each level.
    #[test]
    fn a_save_at_each_lossy_level_on_metal_is_its_own_weights() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for (what, cfg) in [("dense", config(false)), ("stacked experts", experts_config(true)), ("experts a tensor each", experts_config(false))] {
            let d = crate::runtime::describe::describe(&cfg).unwrap();
            let t = if what == "dense" { tensors(&d, 704) } else { drawn(&d) };
            let from = release(&what.replace(' ', "-"), &cfg, &t);
            let mut held = 16 * t.values().map(|(_, v)| v.len()).sum::<usize>() / 8;
            for level in [crate::weights::Layout::Int6, crate::weights::Layout::Int5, crate::weights::Layout::Int4] {
                let save = from.join(level.name());
                crate::pack::run_with(&from.to_string_lossy(), &save, 2, level, true).unwrap();
                let c = ModelConfig::load(&save).unwrap();
                let (mut m, layouts) = MetalModel::load_saved(gpu.clone(), &save, &c, 256).unwrap();
                assert!(m.weights_bytes() < held, "{what} at {}: {} bytes held, {held} at the level before", level.name(), m.weights_bytes());
                held = m.weights_bytes();
                held_to(&mut m, &mut f32_reference(&save, &c), &format!("{what} at {} ({layouts:?})", level.name()));
            }
            std::fs::remove_dir_all(&from).unwrap();
        }
    }

    /// #186's acceptance on a release: the model in GLYD_METAL_MODEL (a directory of a dense release, Granite 4.2 3B's on an M1 Max) run by the Metal
    /// backend and by the CPU backend (the reference, as the family rounds) on one prompt, then `GLYD_METAL_TOKENS` greedy tokens (16 where none is said):
    /// every step's logits within 5e-2 of the CPU backend's largest and the same greedy token. Prints each step's distance and both backends' tokens a
    /// second. Needs a Mac's GPU and a downloaded model: not in the gate.
    #[test]
    #[ignore]
    fn a_released_dense_model_on_metal_is_the_cpu_backends() {
        use crate::sched::ModelStep;
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_MODEL").expect("GLYD_METAL_MODEL: a model's directory"));
        let n: usize = std::env::var("GLYD_METAL_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let c = ModelConfig::load(&dir).unwrap();
        let tok = crate::tok::Tok::load(&dir).unwrap();
        let prompt = tok.encode("The three primary colors of light are red, green and blue. Mixing all three gives").unwrap();
        let t0 = std::time::Instant::now();
        let mut m = MetalModel::load(Arc::new(Gpu::open().unwrap()), &dir, &c, 1024).unwrap();
        println!("metal: loaded in {:.1} s, {:.2} GiB of weights on the GPU", t0.elapsed().as_secs_f64(), m.weights_bytes() as f64 / (1u64 << 30) as f64);
        let t0 = std::time::Instant::now();
        let mut r = crate::runtime::cpu::CpuModel::load(&dir, &c, 1024).unwrap();
        println!("cpu: loaded in {:.1} s", t0.elapsed().as_secs_f64());
        let run = |s: &mut dyn ModelStep, toks: &[u32], at: usize, first: bool| -> (Vec<f32>, f64) {
            let t0 = std::time::Instant::now();
            match first {
                true => s.prefill(&[0], at, toks, true).unwrap(),
                false => Some(s.decode(&[Row::new(toks[0], at, &[0])]).unwrap()[0]),
            };
            (s.logits(0).unwrap(), t0.elapsed().as_secs_f64())
        };
        let (mut gm, tm) = run(&mut m, &prompt, 0, true);
        let (mut gc, tc) = run(&mut r, &prompt, 0, true);
        println!("prompt of {} tokens: metal {tm:.2} s, cpu {tc:.2} s", prompt.len());
        let (mut out, mut sm, mut sc) = (Vec::new(), 0.0, 0.0);
        for step in 0..n {
            let d = rel(&gm, &gc);
            let (a, b) = (crate::runtime::cpu::largest(&gm), crate::runtime::cpu::largest(&gc));
            println!("step {step}: off by {d:.2e} of the largest logit; metal {} ({:.3}), cpu {} ({:.3})", a.token, a.logit, b.token, b.logit);
            assert!(d <= 5e-2, "step {step}: off by {d:.2e}");
            assert_eq!(a.token, b.token, "step {step}: the greedy token");
            out.push(a.token);
            let at = prompt.len() + step;
            let (x, t1) = run(&mut m, &[a.token], at, false);
            let (y, t2) = run(&mut r, &[a.token], at, false);
            (gm, gc, sm, sc) = (x, y, sm + t1, sc + t2);
        }
        println!("greedy: {:?}", tok.decode(&out));
        println!("decode: metal {:.2} tokens a second, cpu {:.2}", n as f64 / sm, n as f64 / sc);
    }

    /// #187's acceptance on a save: the model saved at a level in GLYD_METAL_SAVE (a glyd-v7 directory: kestrel, linnet, wren or penguin) run by the Metal
    /// backend from its packs (`load_saved`: each matrix multiplied by the kernels of its format) and by the CPU backend from the same packs decoded on the
    /// CPU (`CpuModel::load_saved`, the reference as the family rounds); or, where GLYD_METAL_SAVE is a release's directory, penguin packed as it loads
    /// (`load_penguin`) against the CPU backend on the release on one prompt, then `GLYD_METAL_TOKENS` greedy tokens (16 where none is said): every
    /// step's logits within 5e-2 of the CPU backend's largest and the same greedy token. Prints the packs' layouts, each step's distance, the greedy
    /// tokens, the first logits (`GLYD_METAL_LOGITS`: a file they are written to, one per line, for a comparison with another engine) and both backends'
    /// tokens a second. Needs a Mac's GPU and a saved model: not in the gate.
    #[test]
    #[ignore]
    fn a_saved_model_on_metal_is_the_cpu_backends() {
        use crate::sched::ModelStep;
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_SAVE").expect("GLYD_METAL_SAVE: a saved model's directory"));
        let n: usize = std::env::var("GLYD_METAL_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let c = ModelConfig::load(&dir).unwrap();
        let tok = crate::tok::Tok::load(&dir).unwrap();
        let prompt = tok.encode("The three primary colors of light are red, green and blue. Mixing all three gives").unwrap();
        let t0 = std::time::Instant::now();
        // (a release's directory, with no glyd.json: penguin, packed as it loads, and the CPU backend on the release)
        let saved = dir.join("glyd.json").exists();
        let gpu = Arc::new(Gpu::open().unwrap());
        let (mut m, layouts) = match saved {
            true => MetalModel::load_saved(gpu, &dir, &c, 1024).unwrap(),
            false => MetalModel::load_penguin(gpu, &dir, &c, 1024).unwrap(),
        };
        println!(
            "metal: loaded in {:.1} s, {:.2} GiB of weights on the GPU; packs {layouts:?}",
            t0.elapsed().as_secs_f64(),
            m.weights_bytes() as f64 / (1u64 << 30) as f64
        );
        assert!(!layouts.is_empty(), "a save with no packs");
        let t0 = std::time::Instant::now();
        let mut r = match saved {
            true => crate::runtime::cpu::CpuModel::load_saved(&dir, &c, 1024, 8).unwrap(),
            false => crate::runtime::cpu::CpuModel::load(&dir, &c, 1024).unwrap(),
        };
        println!("cpu: loaded in {:.1} s", t0.elapsed().as_secs_f64());
        let run = |s: &mut dyn ModelStep, toks: &[u32], at: usize, first: bool| -> (Vec<f32>, f64) {
            let t0 = std::time::Instant::now();
            match first {
                true => s.prefill(&[0], at, toks, true).unwrap(),
                false => Some(s.decode(&[Row::new(toks[0], at, &[0])]).unwrap()[0]),
            };
            (s.logits(0).unwrap(), t0.elapsed().as_secs_f64())
        };
        // (GLYD_METAL_F32: the reference in f32 arithmetic on the same weights beside it, the one the logits (1e-3) and greedy tokens are held to; the
        // CPU backend, which rounds as the family's release does, is then reported, its distance and its greedy tokens counted: a mixture of experts'
        // router has near ties that a rounding chooses otherwise)
        let mut f32_ref = match (std::env::var("GLYD_METAL_F32").is_ok(), saved) {
            (true, true) => Some(f32_reference(&dir, &c)),
            (true, false) => {
                let (mut d, _) = crate::runtime::describe::describe_dir_of(&dir, &c).unwrap();
                d.desc.f32_over_bf16_keys();
                let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
                let src = crate::runtime::reference::model::described_source(&ck, &d);
                let r = RefModel::load(&d, &src).unwrap();
                Some(r)
            }
            _ => None,
        };
        let (mut gm, tm) = run(&mut m, &prompt, 0, true);
        let mut gf = f32_ref.as_mut().map(|f| on_the_kept(f, std::slice::from_ref(&m), 0, 0, "the prompt", |f| f.forward_last(&prompt, 0).unwrap()));
        let (mut gc, tc) = run(&mut r, &prompt, 0, true);
        if let Ok(f) = std::env::var("GLYD_METAL_LOGITS") {
            std::fs::write(&f, gm.iter().map(|v| format!("{v}\n")).collect::<String>()).unwrap();
        }
        println!("prompt of {} tokens: metal {tm:.2} s, cpu {tc:.2} s", prompt.len());
        let (mut out, mut sm, mut sc, mut worst, mut worst32, mut same) = (Vec::new(), 0.0, 0.0, 0.0f32, 0.0f32, 0);
        for step in 0..n {
            let d = rel(&gm, &gc);
            worst = worst.max(d);
            let (a, b) = (crate::runtime::cpu::largest(&gm), crate::runtime::cpu::largest(&gc));
            println!("step {step}: off by {d:.2e} of the largest logit; metal {} ({:.3}), cpu {} ({:.3})", a.token, a.logit, b.token, b.logit);
            // (with the f32 reference beside it, the CPU backend's distance is reported, not bounded: a router's choices under the family's roundings
            // move the logits further than the backends' arithmetic does)
            assert!(gf.is_some() || d <= 5e-2, "step {step}: off by {d:.2e}");
            same += (a.token == b.token) as usize;
            match &gf {
                Some(f) => {
                    let (d32, t32) = (rel(&gm, f), crate::runtime::cpu::largest(f).token);
                    worst32 = worst32.max(d32);
                    println!("        the f32 reference's: off by {d32:.2e}, its token {t32}");
                    assert!(d32 <= 1e-3, "step {step}: off the f32 reference by {d32:.2e}");
                    assert_eq!(a.token, t32, "step {step}: the f32 reference's greedy token");
                }
                None => assert_eq!(a.token, b.token, "step {step}: the greedy token"),
            }
            out.push(a.token);
            let at = prompt.len() + step;
            let (x, t1) = run(&mut m, &[a.token], at, false);
            let (y, t2) = run(&mut r, &[a.token], at, false);
            let step = format!("step {step}");
            gf = f32_ref.as_mut().map(|f| on_the_kept(f, std::slice::from_ref(&m), 0, at, &step, |f| f.forward_last(&[a.token], at as u32).unwrap()));
            (gm, gc, sm, sc) = (x, y, sm + t1, sc + t2);
        }
        println!("greedy: {:?} {out:?}", tok.decode(&out));
        println!("greedy tokens equal to the CPU backend's: {same} of {n}; largest distance from the f32 reference {worst32:.2e}");
        println!("largest distance {worst:.2e}; decode: metal {:.2} tokens a second, cpu {:.2}", n as f64 / sm, n as f64 / sc);
    }

    /// Where a decode step of the model in GLYD_METAL_SAVE goes on the Apple GPU (a save's directory, or a release's for penguin packed as it loads): the
    /// step's wall time; every product of the model alone (each in a pass of its own, ten times, so a pass's cost is apart), summed by its format; a
    /// pass's own cost (one tiny kernel, committed and waited for) and a launch's (two hundred tiny kernels in one pass); the host's share of a step (the
    /// logits read back and put through the head's rule); the launches a step makes. A measurement, nothing tuned: not in the gate.
    #[test]
    #[ignore]
    fn where_a_metal_step_goes() {
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_SAVE").expect("GLYD_METAL_SAVE: a saved model's directory"));
        let c = ModelConfig::load(&dir).unwrap();
        let gpu = Arc::new(Gpu::open().unwrap());
        let mut m = match dir.join("glyd.json").exists() {
            true => MetalModel::load_saved(gpu.clone(), &dir, &c, 512).unwrap().0,
            false => MetalModel::load_penguin(gpu.clone(), &dir, &c, 512).unwrap().0,
        };
        let now = std::time::Instant::now;
        let prompt: Vec<u32> = (0..16).map(|i| 100 + i).collect();
        m.forward_last(0, &prompt, 0).unwrap();
        let t0 = now();
        for i in 0..8 {
            m.forward_last(0, &[200 + i as u32], 16 + i).unwrap();
        }
        let step = t0.elapsed().as_secs_f64() / 8.0;
        // (each product alone, by its format)
        let (mut by, mut launches) = (std::collections::BTreeMap::<String, (usize, f64)>::new(), 2usize);
        let x = gpu.buffer(4 * 1 << 16).unwrap();
        let y = gpu.buffer(4 * m.desc.vocab.max(1 << 16)).unwrap();
        let time = |l: &Lin| -> f64 {
            let t = now();
            for _ in 0..10 {
                let mut p = gpu.pass().unwrap();
                l.product(&mut p, &x, &y, 1).unwrap();
                p.wait().unwrap();
            }
            t.elapsed().as_secs_f64() / 10.0
        };
        let name = |l: &Lin| match l {
            Lin::Dense(d) => format!("dense {}", if d.bf16 { "bf16" } else { "f32" }),
            Lin::Packed { m, .. } => format!("{:?}", m.fmt),
            Lin::Affine(m) => format!("MLX {}-bit", m.bits),
        };
        let mut lins = Vec::new();
        for op in m.in_order().flat_map(|b| &b.ops) {
            launches += op.launches();
            lins.clear();
            op.products(&mut lins);
            for l in &lins {
                let t = time(l);
                let e = by.entry(name(l)).or_default();
                *e = (e.0 + 1, e.1 + t);
            }
        }
        let head = match &m.head {
            Some(h) => time(h),
            None => {
                let t = now();
                for _ in 0..10 {
                    let mut p = gpu.pass().unwrap();
                    m.embed.as_ref().unwrap().product(&mut p, &x, &y, 1).unwrap();
                    p.wait().unwrap();
                }
                t.elapsed().as_secs_f64() / 10.0
            }
        };
        // (a pass's cost, and a launch's)
        let tiny = gpu.buffer(4 * 32).unwrap();
        let t = now();
        for _ in 0..50 {
            let mut p = gpu.pass().unwrap();
            p.add_scaled(&tiny, &tiny, 1, 0.0).unwrap();
            p.wait().unwrap();
        }
        let pass = t.elapsed().as_secs_f64() / 50.0;
        let t = now();
        let mut p = gpu.pass().unwrap();
        for _ in 0..200 {
            p.add_scaled(&tiny, &tiny, 1, 0.0).unwrap();
        }
        p.wait().unwrap();
        let launch = (t.elapsed().as_secs_f64() - pass) / 200.0;
        // (the host's share: the logits read back and put through the head's rule)
        let t = now();
        let _: Vec<f32> = m.flights[0].logits.read::<f32>()[..m.desc.vocab].iter().enumerate().map(|(v, &z)| m.logits.as_ref().unwrap().one_at(v, z)).collect();
        let host = t.elapsed().as_secs_f64();
        let products: f64 = by.values().map(|v| v.1).sum::<f64>() + head;
        println!("a decode step: {:.1} ms ({:.2} tokens a second), {launches} launches in one pass", 1e3 * step, 1.0 / step);
        for (k, (n, t)) in &by {
            println!("  {n} products {k}: {:.1} ms a step ({:.3} ms each, alone with its pass)", 1e3 * t, 1e3 * t / *n as f64);
        }
        println!("  the head's product: {:.1} ms", 1e3 * head);
        println!("  every product alone, with a pass each: {:.1} ms; a pass alone {:.3} ms; a launch {:.4} ms", 1e3 * products, 1e3 * pass, 1e3 * launch);
        println!("  the host's logits: {:.2} ms", 1e3 * host);
    }

    /// A checkpoint whose head has more rows than the config's vocabulary: the head is its first `vocab` rows, and a step writes `vocab` logits (a head of
    /// all its rows wrote past the logits' buffer). A head of fewer rows is refused.
    #[test]
    fn a_head_of_more_rows_than_the_vocabulary_writes_the_vocabularys_logits() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let mut t = tensors(&d, 704);
        let head = d.head.clone().unwrap();
        let (v, h) = (d.desc.vocab, d.desc.hidden);
        t.insert(head.clone(), (vec![v + 4096, h], fill("wide head", (v + 4096) * h, -0.1, 0.1)));
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 64).unwrap();
        let l = m.forward_last(0, &[1, 2, 3], 0).unwrap();
        assert!(l.len() == v && l.iter().all(|x| x.is_finite()));
        t.insert(head, (vec![v - 1, h], fill("short head", (v - 1) * h, -0.1, 0.1)));
        let src = |n: &str| t.get(n).cloned();
        assert!(MetalModel::from_described(gpu, &d, &src, 64).is_err());
    }

    /// A small model of `cfg` as an MLX checkpoint in `dir`: every matrix in MLX's affine layout at `bits` in groups of `group` (the embedding and a router at
    /// 8 bits, their own setting in the config's block), a layer's experts stacked as mlx-lm's switch layers name them, the norms as they are. Each tensor's
    /// exact values, by the release's names.
    fn mlx_checkpoint(dir: &Path, cfg: &serde_json::Value, bits: u32, group: usize, inters: (usize, usize)) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        use crate::quantized::Affine;
        type Files = std::collections::BTreeMap<String, (String, Vec<u64>, Vec<u8>)>;
        let d = crate::runtime::describe::describe(cfg).unwrap();
        let (h, v) = (d.desc.hidden, d.desc.vocab);
        let bf = |x: Vec<f32>| x.into_iter().map(crate::runtime::reference::bf16).collect::<Vec<f32>>();
        let le = |x: &[f32]| x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<u8>>();
        let (mut values, mut files) = (HashMap::new(), Files::new());
        let mut own = serde_json::Map::new();
        let made = |name: &str, rows: usize, cols: usize, bits: u32| -> Affine {
            let codes = fill(&format!("{name} codes"), rows * cols / 8 * bits as usize, 0.0, 255.99).iter().map(|&v| v as u8).collect();
            // (weights over about +-sqrt(3 / columns), each group's range its own)
            let most = (3.0 / cols as f32).sqrt();
            let at = bf(fill(&format!("{name} ranges"), rows * cols / group, 0.5 * most, most));
            let scales = bf(at.iter().map(|m| 2.0 * m / ((1u32 << bits) - 1) as f32).collect());
            let biases: Vec<f32> = at.iter().map(|m| -m).collect();
            Affine { rows, cols, bits, group, dtype: "BF16".into(), codes, scales: le(&scales), biases: le(&biases) }
        };
        let store = |files: &mut Files, x: &str, a: Affine, stack: Option<u64>| {
            let shape = |last: usize| -> Vec<u64> {
                let r = a.rows as u64 / stack.unwrap_or(1);
                stack.into_iter().chain([r, last as u64]).collect()
            };
            let (words, runs) = (shape(a.cols / 32 * a.bits as usize), shape(a.cols / a.group));
            files.insert(format!("{x}.weight"), ("U32".into(), words, a.codes));
            files.insert(format!("{x}.scales"), ("BF16".into(), runs.clone(), a.scales));
            files.insert(format!("{x}.biases"), ("BF16".into(), runs, a.biases));
        };
        let mut one = |files: &mut Files, name: &str, rows: usize, cols: usize, bits: u32| {
            let a = made(name, rows, cols, bits);
            values.insert(name.to_string(), (vec![rows, cols], a.decoded().unwrap()));
            store(files, name.strip_suffix(".weight").unwrap(), a, None);
        };
        let mut norms: Vec<(String, usize)> = vec![(d.final_norm.clone(), h)];
        let mut stacks = Vec::new();
        one(&mut files, &d.embed, v, h, 8);
        own.insert(d.embed.strip_suffix(".weight").unwrap().into(), serde_json::json!({"group_size": group, "bits": 8}));
        if let Some(n) = &d.head {
            one(&mut files, n, v, h, bits);
        }
        for (b, roles) in d.desc.blocks.iter().zip(&d.blocks) {
            for (role, s) in roles {
                match (&b.body, role.as_str(), s) {
                    (_, "norm_in", Source::Tensor(n)) => norms.push((n.clone(), h)),
                    (Body::Mixer(Mixer::Attention(a)), r, Source::Tensor(n)) => match r {
                        "q" => one(&mut files, n, a.heads * a.head_dim, h, bits),
                        "k" => one(&mut files, n, a.kv_heads * a.head_dim, h, bits),
                        "v" => one(&mut files, n, a.kv_heads * a.v_head_dim, h, bits),
                        "o" => one(&mut files, n, h, a.heads * a.v_head_dim, bits),
                        "q_norm" | "k_norm" => norms.push((n.clone(), a.head_dim)),
                        r => panic!("an attention role {r}"),
                    },
                    (Body::Ffn(Ffn::Moe(m)), "router", Source::Tensor(n)) => {
                        one(&mut files, n, m.experts, h, 8);
                        own.insert(n.strip_suffix(".weight").unwrap().into(), serde_json::json!({"group_size": group, "bits": 8}));
                    }
                    (_, "gate" | "up", Source::Tensor(n)) => one(&mut files, n, inters.0, h, bits),
                    (_, "down", Source::Tensor(n)) => one(&mut files, n, h, inters.0, bits),
                    (Body::Ffn(Ffn::Moe(_)), r, Source::Experts(e)) => {
                        let (rows, cols) = if r == "experts_down" { (h, inters.1) } else { (inters.1, h) };
                        for at in 0..e[0].len() {
                            stacks.push((e.iter().map(|x| x[at].clone()).collect::<Vec<_>>(), rows, cols));
                        }
                    }
                    (_, r, _) => panic!("a role {r}"),
                }
            }
        }
        for (names, rows, cols) in stacks {
            let parts: Vec<Affine> = names.iter().map(|n| made(n, rows, cols, bits)).collect();
            for (n, a) in names.iter().zip(&parts) {
                values.insert(n.clone(), (vec![rows, cols], a.decoded().unwrap()));
            }
            let x = names[0].replace(".experts.0.", ".switch_mlp.");
            store(&mut files, x.strip_suffix(".weight").unwrap(), Affine::stacked(parts).unwrap(), Some(names.len() as u64));
        }
        for (n, len) in norms {
            let w = bf(fill(&n, len, 0.5, 1.5));
            files.insert(n.clone(), ("BF16".into(), vec![len as u64], le(&w)));
            values.insert(n, (vec![len], w));
        }
        std::fs::create_dir_all(dir).unwrap();
        let list: Vec<(&str, &str, Vec<u64>, &[u8])> = files.iter().map(|(n, (t, s, b))| (n.as_str(), t.as_str(), s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "mlx".to_string())], &list).unwrap();
        let mut c = cfg.clone();
        own.extend([("group_size".to_string(), group.into()), ("bits".to_string(), bits.into())]);
        c["quantization"] = own.clone().into();
        c["quantization_config"] = own.into();
        std::fs::write(dir.join("config.json"), c.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        values
    }

    /// #1090: an MLX checkpoint run on the Apple GPU from its own codes. Small models (Qwen's dense layout with a tied head, Granite's with its own,
    /// Mellum's layers of experts beside a dense one, Nanbeige's layers run twice), at 3 to 8 bits with the embedding and the routers at 8: the directory that stands for each holds
    /// no weights; the bytes the plan counts are the bytes the model holds, to the byte; and the logits are the reference's on the checkpoint's exact values
    /// (`scale q + bias` in f32, never rounded to 16 bits) to 1e-4 of the largest, with its greedy tokens, for a prompt of 37 tokens in passes of 16 and eight
    /// steps. Files changed or gone since then are refused.
    #[test]
    fn an_mlx_checkpoint_on_metal_runs_from_its_own_codes() {
        use crate::quantized::{native_files, native_held, stand_in, Native};
        let mellum = serde_json::json!({
            "architectures": ["MellumForCausalLM"], "model_type": "mellum", "hidden_size": 256, "intermediate_size": 704, "moe_intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096, "hidden_act": "silu", "attention_bias": false, "norm_topk_prob": true, "num_experts": 6,
            "num_experts_per_tok": 2, "sliding_window": 8, "tie_word_embeddings": false,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "mlp_layer_types": ["sparse", "sparse", "dense", "sparse"],
            "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 10000.0}, "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}}
        });
        let root = std::env::temp_dir().join(format!("glyd-mlx-metal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let gpu = Arc::new(Gpu::open().unwrap());
        let nanbeige = |skip: bool| {
            serde_json::json!({
                "architectures": ["NanbeigeForCausalLM"], "model_type": "nanbeige", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 3,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
                "max_position_embeddings": 4096, "hidden_act": "silu", "num_loops": 2, "skip_loop_final_norm": skip, "tie_word_embeddings": false
            })
        };
        let models = [
            ("dense, tied", config(true), 4, 64),
            ("dense, own head", config(false), 3, 32),
            ("experts", mellum, 6, 64),
            ("looped", nanbeige(false), 4, 64),
            ("looped, no norm between", nanbeige(true), 8, 64),
        ];
        for (what, cfg, bits, group) in models {
            let src = root.join(what.replace([',', ' '], "-"));
            let values = mlx_checkpoint(&src, &cfg, bits, group, (704, 128));
            let said = std::cell::RefCell::new(String::new());
            let log = |s: &str| said.borrow_mut().push_str(s);
            let dir = stand_in(&src, "org/small", &root.join("cache"), &log).unwrap().expect("a model the Metal backend runs");
            assert!(said.borrow().contains("no 16-bit copy is made") && said.borrow().contains("as lossy as the checkpoint"), "{}", said.borrow());
            assert_eq!(stand_in(&src, "org/small", &root.join("cache"), &|_| {}).unwrap().as_ref(), Some(&dir), "found again");
            assert!(!glyd_gpu::safetensors::holds_checkpoint(&dir) && dir.join("tokenizer_config.json").exists());
            assert_eq!(native_files(&dir), [std::fs::canonicalize(&src).unwrap().join("model.safetensors")]);
            let c = ModelConfig::load(&dir).unwrap();
            let n = Native::open(&dir).unwrap().expect("it stands for the checkpoint");
            let (mut m, widths) = MetalModel::load_native(gpu.clone(), &dir, &n, &c, 256).unwrap();
            assert_eq!(native_held(&dir), Some(m.weights_bytes() as u64), "{what}: the plan's bytes and the model's");
            assert!(widths.iter().any(|(w, k)| *w == format!("{bits}-bit") && *k > 7) && widths.iter().any(|(w, _)| w == "8-bit"), "{widths:?}");
            let held16 = values.iter().filter(|(_, (s, _))| s.len() == 2).map(|(_, (_, v))| 2 * v.len()).sum::<usize>();
            assert!(m.weights_bytes() * 16 < held16 * (bits as usize + 3), "{what}: {} bytes against a 16-bit copy's {held16}", m.weights_bytes());
            m.chunk = 16;
            let mut d = crate::runtime::describe::describe(&cfg).unwrap();
            d.desc.f32_over_bf16_keys();
            let exact = |n: &str| values.get(n).cloned();
            let mut want = RefModel::load(&d, &exact).unwrap();
            let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
            let mut got = Vec::new();
            for (i, part) in prompt.chunks(16).enumerate() {
                got = m.forward_last(0, part, i * 16).unwrap();
            }
            let mut a = on_the_kept(&mut want, std::slice::from_ref(&m), 0, 0, what, |r| r.forward_last(&prompt, 0).unwrap());
            let (mut worst, mut tokens) = (0.0f32, prompt.clone());
            for step in 0..9 {
                worst = worst.max(rel(&got, &a));
                assert!(worst <= 1e-4, "{what}, step {step}: off the reference on the exact values by {worst:.2e}");
                let t = crate::runtime::cpu::largest(&got).token;
                assert_eq!(t, crate::runtime::cpu::largest(&a).token, "{what}, step {step}: the greedy token");
                let pos = prompt.len() + step;
                tokens.push(t);
                got = m.forward_last(0, &[t], pos).unwrap();
                a = on_the_kept(&mut want, std::slice::from_ref(&m), 0, pos, what, |r| r.forward_last(&[t], pos as u32).unwrap());
            }
            on_its_own(&mut want, &m, (&tokens, &mut plainly), &got, what);
            println!("{what}: {} bytes held ({held16} as 16-bit), off the reference by at most {worst:.2e}", m.weights_bytes());
            // (the checkpoint's file changed, then gone)
            let file = src.join("model.safetensors");
            let mut bytes = std::fs::read(&file).unwrap();
            bytes.extend([0u8; 8]);
            std::fs::write(&file, bytes).unwrap();
            let refused = |dir: &Path| Native::open(dir).err().expect("refused").what;
            let e = refused(&dir);
            assert!(e.contains("org/small") && (e.contains("has changed") || e.contains("is not there")), "{e}");
            std::fs::remove_file(&file).unwrap();
            assert!(refused(&dir).contains("is not there"));
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A tied head whose embedding has more rows than the vocabulary, and a packed head of more rows than it: the logits' buffer holds every row the head
    /// writes, and a step gives the vocabulary's logits.
    #[test]
    fn a_tied_or_packed_head_of_more_rows_than_the_vocabulary_stays_in_its_buffer() {
        let gpu = Arc::new(Gpu::open().unwrap());
        // (tied: Qwen's dense layout, its embedding 4,096 rows past the vocabulary)
        let d = crate::runtime::describe::describe(&config(true)).unwrap();
        let mut t = tensors(&d, 704);
        let (v, h) = (d.desc.vocab, d.desc.hidden);
        t.insert(d.embed.clone(), (vec![v + 4096, h], fill("wide embed", (v + 4096) * h, -0.1, 0.1)));
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 64).unwrap();
        let l = m.forward_last(0, &[1, 2, 3], 0).unwrap();
        assert!(l.len() == v && l.iter().all(|x| x.is_finite()));
        // (packed: Granite's own head as a six-bit pack of 4,096 rows past the vocabulary)
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let rows = v + 4096;
        let w: Vec<u16> = fill("packed head", rows * h, -0.1, 0.1).iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        let pk = glyd_gpu::pack::pack_int6_checked(&w, rows, h).unwrap();
        let qm = Arc::new(super::super::quant::QMat::of_tiered(&gpu, &pk).unwrap());
        let packed = HashMap::from([(d.head.clone().unwrap(), Lin::Packed { m: qm, row0: 0, rows })]);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_parts(gpu, &d, &src, packed, 64).unwrap();
        let l = m.forward_last(0, &[1, 2, 3], 0).unwrap();
        assert!(l.len() == v && l.iter().all(|x| x.is_finite()));
    }

    /// A token at or past the vocabulary and a position at or past the context are refused before any kernel runs; the slot's sequence is as it was.
    #[test]
    fn tokens_past_the_vocabulary_and_positions_past_the_context_are_refused() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu, &d, &src, 64).unwrap();
        let v = d.desc.vocab as u32;
        for bad in [v, v + 1, u32::MAX] {
            let e = m.forward_last(0, &[1, bad], 0).unwrap_err();
            assert!(e.msg.contains("past the vocabulary"), "{}", e.msg);
        }
        for (tokens, at) in [(vec![1u32], 64usize), (vec![1], 65), (vec![1, 2], 63)] {
            assert!(m.forward_last(0, &tokens, at).unwrap_err().msg.contains("the context holds 64"));
        }
        assert_eq!(m.held_tokens(), 0);
        m.forward_last(0, &[1], 63).unwrap();
    }

    /// A config of no key heads, no query heads, no head width, or query heads that are no multiple of the key heads is refused in words, with a window
    /// and sinks as without; a mixture of experts of more experts or more a token than the router's kernel takes is refused.
    #[test]
    fn heads_the_kernels_cannot_group_are_refused() {
        use crate::runtime::metal::takes::runs_all;
        for (heads, kv, hd) in [(8, 0, 32), (0, 2, 32), (8, 2, 0), (8, 3, 32)] {
            for windowed in [false, true] {
                let mut d = crate::runtime::describe::describe(&config(false)).unwrap();
                if let Body::Mixer(Mixer::Attention(a)) = &mut d.desc.blocks[0].body {
                    (a.heads, a.kv_heads, a.head_dim) = (heads, kv, hd);
                    if windowed {
                        (a.window, a.sinks) = (Some(8), true);
                    }
                }
                assert!(runs_all(&d).unwrap_err().msg.contains("block 0"), "{heads} {kv} {hd}");
            }
        }
        let cfg = serde_json::json!({
            "architectures": ["GraniteMoeSWAForCausalLM"], "model_type": "granitemoe_swa", "hidden_size": 256, "intermediate_size": 128,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 512, "num_local_experts": 8192,
            "num_experts_per_tok": 2, "tie_word_embeddings": true
        });
        let d = crate::runtime::describe::describe(&cfg).unwrap();
        assert!(runs_all(&d).unwrap_err().msg.contains("more experts than"));
    }

    /// A pass that does not end within the GPU's deadline is a lost device (a sticky device error), and so is every step after it: nothing it was given
    /// is used again.
    #[test]
    fn a_pass_past_its_deadline_is_a_lost_device_and_so_is_every_step_after() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu.clone(), &d, &src, 64).unwrap();
        m.forward_last(0, &[1, 2], 0).unwrap();
        gpu.set_deadline(std::time::Duration::ZERO);
        let e = m.forward_last(0, &[3], 2).unwrap_err();
        assert!(e.sticky() && e.msg.contains("did not end"), "{e:?}");
        gpu.set_deadline(crate::runtime::metal::gpu::DEADLINE);
        let e = m.forward_last(0, &[3], 2).unwrap_err();
        assert!(e.sticky() && e.msg.contains("unusable"), "{e:?}");
    }

    /// A long prompt served to the end on a release (GLYD_METAL_MODEL; GLYD_METAL_LONG tokens, 13,000 where none is said): the chunk was sized so each
    /// pass's expected time is under the target where a 512-token pass would have passed the old 120-second constant; every pass ends within its deadline;
    /// prints each pass's time against its estimate. Needs a Mac's GPU, a downloaded model and half an hour: not in the gate.
    #[test]
    #[ignore]
    fn a_long_prompt_on_metal_is_served_to_the_end() {
        use crate::sched::ModelStep;
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_MODEL").expect("GLYD_METAL_MODEL: a model's directory"));
        let n: usize = std::env::var("GLYD_METAL_LONG").ok().and_then(|v| v.parse().ok()).unwrap_or(13000);
        let c = ModelConfig::load(&dir).unwrap();
        let mut m = MetalModel::load(Arc::new(Gpu::open().unwrap()), &dir, &c, n + 64).unwrap();
        let cost = m.cost.clone();
        println!("chunk {} (a 512-token pass at {n} positions: about {:.0} s expected)", m.chunk, cost.seconds(512, n));
        assert!(cost.seconds(512, n) > 120.0 && m.chunk < 512);
        let prompt: Vec<u32> = (0..n as u32).map(|i| 1000 + i % 5000).collect();
        let (mut worst, t0) = (0.0f64, std::time::Instant::now());
        for (i, part) in prompt.chunks(m.chunk).enumerate() {
            let at = i * m.chunk;
            let t = std::time::Instant::now();
            m.prefill(&[0], at, part, at + part.len() == n).unwrap();
            let (took, est) = (t.elapsed().as_secs_f64(), cost.seconds(part.len(), at + part.len()));
            worst = worst.max(took / est);
            if i % 100 == 0 || at + part.len() == n {
                println!(
                    "pass {i} at {}: {took:.2} s, expected {est:.2} s, deadline {:.0} s",
                    at + part.len(),
                    cost.deadline(part.len(), at + part.len()).as_secs_f64()
                );
            }
        }
        let s = m.decode(&[Row::new(1000, n, &[0])]).unwrap();
        println!("{n} tokens in {:.0} s; the slowest pass {worst:.2} of its estimate; then token {}", t0.elapsed().as_secs_f64(), s[0].token);
    }

    /// A step after a pass that failed is refused: the failed pass's kernels may still write the scratch and the caches.
    #[test]
    fn a_model_after_a_failed_pass_is_refused() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut m = MetalModel::from_described(gpu, &d, &src, 64).unwrap();
        m.broken = Some("a pass that did not end".into());
        assert!(m.forward_last(0, &[1], 0).unwrap_err().msg.contains("unusable"));
    }

    /// What the backend does not run is refused in words: a score's soft-cap.
    #[test]
    fn a_soft_cap_is_refused_in_words() {
        let mut d = crate::runtime::describe::describe(&config(false)).unwrap();
        if let Body::Mixer(Mixer::Attention(a)) = &mut d.desc.blocks[0].body {
            a.softcap = Some(30.0);
        }
        let e = crate::runtime::metal::takes::runs_all(&d).unwrap_err();
        assert!(e.msg.contains("block 0") && e.msg.contains("cap"), "{}", e.msg);
    }

    /// Stages of `bounds` (layers a..b each) of the described model `d` on the GPU, each its own `MetalModel` holding its own layers, passes of 16.
    fn stages_of(gpu: &Arc<Gpu>, d: &Described, src: Tensors, bounds: &[(usize, usize)], nl: usize) -> Vec<MetalModel> {
        bounds
            .iter()
            .map(|&(a, b)| {
                let mut m = MetalModel::from_parts_cut(gpu.clone(), d, (src, None), HashMap::new(), 256, Cut::of(a, b, nl).unwrap()).unwrap();
                m.chunk = 16;
                m
            })
            .collect()
    }

    /// The stages chained as `glyd-range/1` chains them: the tokens into the first, each stage's bf16 rows into the next, the last's logits of its last
    /// `k` tokens.
    pub(crate) fn chained(stages: &mut [MetalModel], tokens: &[u32], start: usize, k: usize) -> Vec<Vec<f32>> {
        handed_on(stages, tokens, start, k).0
    }

    /// `chained`, with the rows each stage but the last handed on, a boundary after another.
    fn handed_on(stages: &mut [MetalModel], tokens: &[u32], start: usize, k: usize) -> (Vec<Vec<f32>>, Vec<Vec<u16>>) {
        let (mut rows, mut handed) = (Vec::new(), Vec::new());
        for (i, m) in stages.iter_mut().enumerate() {
            let input = if i == 0 { StageIn::Tokens(tokens) } else { StageIn::Rows(&rows) };
            match m.stage(0, input, start, k).unwrap() {
                StageOut::Rows(r) => {
                    assert_eq!(r.len(), tokens.len() * m.desc.hidden, "stage {i}: a boundary row a token");
                    handed.push(r.clone());
                    rows = r;
                }
                StageOut::Logits(l) => return (l, handed),
            }
        }
        panic!("no last stage")
    }

    /// The blocks where a stage of `cuts` begins (a dense layer is two blocks), as the reference's `forward_seen` counts them: the residual seen there is
    /// rounded to bf16, as the boundary is.
    fn cut_blocks(d: &Described, cuts: &[usize]) -> Vec<usize> {
        let of = block_layers(d).unwrap();
        cuts.iter().map(|&c| of.iter().position(|&l| l == c).unwrap()).collect()
    }

    /// A model cut into stages on Metal (M5a, #200): a small model cut into two and three ranges of its layers, each stage holding its own layers alone
    /// (the first the embedding, the last the final norm and head, each its own keys and values), the boundary between them bf16 rows [tokens, hidden] as
    /// `glyd-range/1` hands them on. A prompt of 37 tokens in passes of 16, then eight decode steps, the head on the prompt's last 4 rows. Bounds: against
    /// the CPU reference cut the same way (f32 arithmetic, going on from the rows the stages handed on and the keys and values they kept, each held to be a
    /// right rounding of its own: `on_the_kept`) 1e-4 of the largest logit, every row; against
    /// the whole model on Metal, which keeps the residual f32 (so a cut model is not bit for bit the whole one), 3e-2 and printed; the same greedy token as
    /// both at every step. Granite's layout (multipliers, scaled residual, own head) and Qwen's (queries' and keys' norms, a tied head: the last stage holds
    /// the embedding for its head, the middle one no embedding at all).
    #[test]
    fn a_model_cut_in_stages_on_metal_is_the_reference_cut_the_same_way() {
        let gpu = Arc::new(Gpu::open().unwrap());
        for qk in [false, true] {
            let cfg = config(qk);
            let mut d = crate::runtime::describe::describe(&cfg).unwrap();
            assert_eq!(block_layers(&d).unwrap(), [0, 0, 1, 1, 2, 2]);
            let t = tensors(&d, 704);
            let src = |n: &str| t.get(n).cloned();
            let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
            let mut whole = MetalModel::from_described(gpu.clone(), &d, &src, 256).unwrap();
            whole.chunk = 16;
            let all = whole.weights_bytes();
            let cases: [&[usize]; 3] = [&[1], &[2], &[1, 2]];
            let mut staged: Vec<Vec<MetalModel>> = Vec::new();
            for cuts in cases {
                let mut b: Vec<usize> = vec![0];
                b.extend(cuts);
                b.push(3);
                let st = stages_of(&gpu, &d, &src, &b.windows(2).map(|w| (w[0], w[1])).collect::<Vec<_>>(), 3);
                // (each stage holds its own layers: together no more than the whole but for a tied head's embedding held twice)
                assert!(st.iter().all(|m| m.weights_bytes() < all), "qk {qk}, cuts {cuts:?}");
                assert!(st.iter().skip(1).all(|m| !m.cut.first) && st.iter().rev().skip(1).all(|m| !m.cut.last));
                staged.push(st);
            }
            d.desc.f32_over_bf16_keys();
            for (cuts, st) in cases.iter().zip(staged.iter_mut()) {
                whole.set_users(1).unwrap();
                let at = cut_blocks(&d, cuts);
                let mut r = RefModel::load(&d, &src).unwrap();
                let what = format!("qk {qk}, cuts {cuts:?}");
                // (the reference on what the stages kept and handed on: its residual where a stage begins is the row that stage was given, each value a
                // right rounding of the reference's own, as a kept key is: `on_the_kept`)
                let reference = |r: &mut RefModel, ms: &[MetalModel], handed: &[Vec<u16>], toks: &[u32], start: usize| -> Vec<Vec<f32>> {
                    on_the_kept(r, ms, 0, start, &what, |r| {
                        let (mut n, hidden) = (0usize, r.desc.hidden);
                        r.forward_seen(toks, start as u32, &mut |x: &mut [f32]| {
                            if let Some(c) = at.iter().position(|&b| b == n) {
                                assert_eq!(x.len(), handed[c].len(), "{what}: the boundary's rows");
                                for (t, (row, given)) in x.chunks_mut(hidden).zip(handed[c].chunks(hidden)).enumerate() {
                                    let near = near(cuts[c], hidden, row);
                                    for (j, (v, &g)) in row.iter_mut().zip(given).enumerate() {
                                        let g = crate::hb_codec::f32_of(g);
                                        let right = crate::runtime::reference::testing::rounds_to(g, *v, near);
                                        assert!(right, "{what}: the boundary at layer {}, position {}, entry {j}: {g:e} of {v:e}", cuts[c], start + t);
                                        *v = g;
                                    }
                                }
                            }
                            n += 1;
                        })
                        .unwrap()
                    })
                };
                let (mut got, mut w, mut handed) = (Vec::new(), Vec::new(), vec![Vec::new(); cuts.len()]);
                for (i, part) in prompt.chunks(16).enumerate() {
                    let k = if (i + 1) * 16 >= prompt.len() { 4 } else { 1 };
                    let (logits, rows) = handed_on(st, part, i * 16, k);
                    handed.iter_mut().zip(rows).for_each(|(h, r)| h.extend(r));
                    got = logits;
                    w = whole.forward_last(0, part, i * 16).unwrap();
                }
                let want = reference(&mut r, st, &handed, &prompt, 0);
                // (the head on the prompt's last 4 rows: each row against the reference's)
                for (j, row) in got.iter().enumerate() {
                    let e = rel(row, &want[want.len() - 4 + j]);
                    assert!(e <= 1e-4, "qk {qk}, cuts {cuts:?}: the prompt's row {} off the reference cut so by {e:.2e}", prompt.len() - 4 + j);
                }
                let (mut g, mut a) = (got.pop().unwrap(), want.last().unwrap().clone());
                let mut worst = (0.0f32, 0.0f32);
                for step in 0..9 {
                    let (rr, rw) = (rel(&g, &a), rel(&g, &w));
                    worst = (worst.0.max(rr), worst.1.max(rw));
                    assert!(rr <= 1e-4, "qk {qk}, cuts {cuts:?}, step {step}: off the reference cut so by {rr:.2e}");
                    assert!(rw <= 3e-2, "qk {qk}, cuts {cuts:?}, step {step}: off the whole model by {rw:.2e}");
                    let tg = crate::runtime::cpu::largest(&g).token;
                    assert_eq!(tg, crate::runtime::cpu::largest(&a).token, "qk {qk}, cuts {cuts:?}, step {step}: the reference's greedy token");
                    assert_eq!(tg, crate::runtime::cpu::largest(&w).token, "qk {qk}, cuts {cuts:?}, step {step}: the whole model's greedy token");
                    if step == 8 {
                        break;
                    }
                    let pos = prompt.len() + step;
                    let (mut logits, rows) = handed_on(st, &[tg], pos, 1);
                    g = logits.pop().unwrap();
                    a = reference(&mut r, st, &rows, &[tg], pos).pop().unwrap();
                    w = whole.forward_last(0, &[tg], pos).unwrap();
                }
                println!(
                    "qk {qk}, cuts {cuts:?}: the largest distance from the reference cut so {:.2e}, from the whole model on Metal {:.2e}",
                    worst.0, worst.1
                );
            }
        }
    }

    /// A stage is held to its place: a later stage refuses tokens and the first a boundary; a boundary of rows not whole, a pass out of the sequence's
    /// order, logits of more rows than `HEAD_ROWS` or than the pass are refused; the whole model's step refuses a stage; ranges outside the model are refused.
    #[test]
    fn a_stage_refuses_what_is_not_its_own() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let d = crate::runtime::describe::describe(&config(false)).unwrap();
        let t = tensors(&d, 704);
        let src = |n: &str| t.get(n).cloned();
        let mut st = stages_of(&gpu, &d, &src, &[(0, 1), (1, 3)], 3);
        let msg = |r: Result<StageOut>| r.err().map(|e| e.msg).unwrap_or_default();
        assert!(msg(st[1].stage(0, StageIn::Tokens(&[1, 2]), 0, 1)).contains("not tokens"));
        assert!(msg(st[0].stage(0, StageIn::Rows(&[0; 256]), 0, 1)).contains("takes tokens"));
        assert!(msg(st[1].stage(0, StageIn::Rows(&[0; 300]), 0, 1)).contains("whole rows"));
        assert!(msg(st[1].stage(0, StageIn::Rows(&[0; 256]), 5, 1)).contains("holds 0"));
        assert!(msg(st[1].stage(0, StageIn::Rows(&[0; 256 * 2]), 0, 3)).contains("1 to 2"));
        assert!(msg(st[1].stage(0, StageIn::Rows(&[0; 256 * 16]), 0, HEAD_ROWS + 1)).contains("1 to 8"));
        assert!(st[0].forward_last(0, &[1], 0).unwrap_err().msg.contains("through `stage`"));
        assert!(Cut::of(2, 2, 3).is_err() && Cut::of(1, 4, 3).is_err());
        assert!(MetalModel::from_parts_cut(gpu.clone(), &d, (&src, None), HashMap::new(), 64, Cut { layers: (2, 5), first: false, last: true }).is_err());
        // (the sequence goes on from where a refused pass left it; a reset starts it again)
        assert!(matches!(st[0].stage(0, StageIn::Tokens(&[1, 2]), 0, 1).unwrap(), StageOut::Rows(r) if r.len() == 512));
        assert_eq!(st[0].held_at(0), 2);
        st[0].reset(0).unwrap();
        assert_eq!(st[0].held_at(0), 0);
    }

    /// Penguin cut into stages: the random Granite saved as a release (bf16 safetensors) and loaded at penguin whole and as two stages (`load_cut`), each
    /// stage packing its own layers' matrices alone (fewer packs than the whole model's, together as many): the stages chained give the whole model's greedy
    /// tokens over a prompt and eight steps, its logits within 3e-2 (the boundary's bf16 rounding).
    #[test]
    fn penguin_cut_into_stages_is_the_whole_model_at_penguin() {
        let gpu = Arc::new(Gpu::open().unwrap());
        let cfg = config(false);
        let d = crate::runtime::describe::describe(&cfg).unwrap();
        let t = tensors(&d, 704);
        let dir = release("stages", &cfg, &t);
        let c = ModelConfig::load(&dir).unwrap();
        let (mut whole, lw) = MetalModel::load_cut(gpu.clone(), &dir, &c, 256, Weights::Penguin, None).unwrap();
        let (s0, l0) = MetalModel::load_cut(gpu.clone(), &dir, &c, 256, Weights::Penguin, Some((0, 2))).unwrap();
        let (s1, l1) = MetalModel::load_cut(gpu.clone(), &dir, &c, 256, Weights::Penguin, Some((2, 3))).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let count = |l: &[(String, usize)]| l.iter().map(|x| x.1).sum::<usize>();
        assert!(count(&l0) < count(&lw) && count(&l1) < count(&lw) && count(&l0) + count(&l1) == count(&lw), "{lw:?} {l0:?} {l1:?}");
        let mut st = vec![s0, s1];
        whole.chunk = 16;
        st.iter_mut().for_each(|m| m.chunk = 16);
        let prompt: Vec<u32> = (0..37).map(|i| (i * 37 + 11) % 512).collect();
        let (mut g, mut w) = (Vec::new(), Vec::new());
        for (i, part) in prompt.chunks(16).enumerate() {
            g = chained(&mut st, part, i * 16, 1).pop().unwrap();
            w = whole.forward_last(0, part, i * 16).unwrap();
        }
        let mut worst = 0.0f32;
        for step in 0..9 {
            let e = rel(&g, &w);
            worst = worst.max(e);
            assert!(e <= 3e-2, "step {step}: off the whole model at penguin by {e:.2e}");
            let tg = crate::runtime::cpu::largest(&g).token;
            assert_eq!(tg, crate::runtime::cpu::largest(&w).token, "step {step}: the greedy token");
            if step == 8 {
                break;
            }
            let pos = prompt.len() + step;
            g = chained(&mut st, &[tg], pos, 1).pop().unwrap();
            w = whole.forward_last(0, &[tg], pos).unwrap();
        }
        println!("penguin in two stages: packs {lw:?} whole, {l0:?} and {l1:?} the stages; the largest distance from the whole model {worst:.2e}");
    }

    /// A release cut into stages (M5a, #200): the model in GLYD_METAL_MODEL (a dense release's directory; GLYD_METAL_LEVEL `penguin` packs it as it loads,
    /// else its own tensors) whole and cut in two and in three ranges of its layers (the halves; the thirds), on one prompt then `GLYD_METAL_TOKENS` greedy
    /// tokens (16 where none is said): the stages chained give the whole model's greedy tokens, the logits within 5e-2 of the largest (the boundary's bf16
    /// rounding; printed each step), and the tokens a second of each (one process, stages one after another). Needs a Mac's GPU and a downloaded model: not
    /// in the gate.
    #[test]
    #[ignore]
    fn a_release_cut_into_stages_on_metal_is_the_whole_one() {
        let dir = std::path::PathBuf::from(std::env::var("GLYD_METAL_MODEL").expect("GLYD_METAL_MODEL: a model's directory"));
        let n: usize = std::env::var("GLYD_METAL_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let held = match std::env::var("GLYD_METAL_LEVEL").as_deref() {
            Ok("penguin") => Weights::Penguin,
            _ => Weights::Release,
        };
        let c = ModelConfig::load(&dir).unwrap();
        let tok = crate::tok::Tok::load(&dir).unwrap();
        let prompt = tok.encode("The three primary colors of light are red, green and blue. Mixing all three gives").unwrap();
        let gpu = Arc::new(Gpu::open().unwrap());
        let (whole_tokens, whole_logits, whole_rate) = {
            let t0 = std::time::Instant::now();
            let (mut m, _) = MetalModel::load_cut(gpu.clone(), &dir, &c, 1024, held, None).unwrap();
            println!("whole: loaded in {:.1} s, {:.2} GiB of weights", t0.elapsed().as_secs_f64(), m.weights_bytes() as f64 / (1u64 << 30) as f64);
            let mut l = m.forward_last(0, &prompt, 0).unwrap();
            let (mut toks, mut logits, t0) = (Vec::new(), Vec::new(), std::time::Instant::now());
            for step in 0..n {
                let tg = crate::runtime::cpu::largest(&l).token;
                toks.push(tg);
                logits.push(l);
                l = m.forward_last(0, &[tg], prompt.len() + step).unwrap();
            }
            (toks, logits, n as f64 / t0.elapsed().as_secs_f64())
        };
        println!("whole: {:?} {whole_tokens:?}; {whole_rate:.2} tokens a second", tok.decode(&whole_tokens));
        let nl = c.num("num_hidden_layers").unwrap_or(0);
        for parts in [2usize, 3] {
            let b: Vec<usize> = (0..=parts).map(|i| i * nl / parts).collect();
            let t0 = std::time::Instant::now();
            let mut st: Vec<MetalModel> =
                b.windows(2).map(|w| MetalModel::load_cut(gpu.clone(), &dir, &c, 1024, held, Some((w[0], w[1]))).unwrap().0).collect();
            let sizes: Vec<String> =
                st.iter().map(|m| format!("{}..{}: {:.2} GiB", m.cut.layers.0, m.cut.layers.1, m.weights_bytes() as f64 / (1u64 << 30) as f64)).collect();
            println!("{parts} stages: loaded in {:.1} s: {}", t0.elapsed().as_secs_f64(), sizes.join(", "));
            let chunk = st.iter().map(|m| m.chunk).min().unwrap();
            let mut l = Vec::new();
            for (i, part) in prompt.chunks(chunk).enumerate() {
                l = chained(&mut st, part, i * chunk, 1).pop().unwrap();
            }
            let (mut worst, t0) = (0.0f32, std::time::Instant::now());
            for step in 0..n {
                let e = rel(&l, &whole_logits[step]);
                worst = worst.max(e);
                let tg = crate::runtime::cpu::largest(&l).token;
                println!("{parts} stages, step {step}: off the whole model by {e:.2e} of the largest logit; token {tg} (whole {})", whole_tokens[step]);
                assert!(e <= 5e-2, "{parts} stages, step {step}: off by {e:.2e}");
                assert_eq!(tg, whole_tokens[step], "{parts} stages, step {step}: the greedy token");
                l = chained(&mut st, &[tg], prompt.len() + step, 1).pop().unwrap();
            }
            println!(
                "{parts} stages: the same {n} greedy tokens; the largest distance {worst:.2e}; {:.2} tokens a second",
                n as f64 / t0.elapsed().as_secs_f64()
            );
        }
    }
}
