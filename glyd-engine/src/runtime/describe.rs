//! Model descriptions from `config.json` (R3a, #136): a `ModelDesc` of layer kinds and the weight map that names each block role's
//! checkpoint tensors, with no per-model code. Families: Qwen3.8 dense and MoE (the Qwen3.5 architecture), Qwen3.8-Flash-Next (Ibis's
//! model: gated residuals, the indexer on GQA, the hashed n-gram embedding), gemma-4 text, GLM-5.3 and
//! GLM-5.3-Flash (transformers' keys or the release's, FP8 block-scaled matrices), Kimi-K3, Muse Spark, DeepSeek-V4, Nemotron 3
//! (`nemotron_h`), LFM3 (`lfm3`), Ling 3 (`bailing_hybrid`: a row of its own, its release read by the latent route's loader as released), ERNIE 5.5
//! (`ernie5_5_moe`: described, its layers lowered to the executor and its random model a case of the checks; its release a family of the dynamic
//! route, run without its drafter), Hy4 Flash (`hy_v4_flash`: described, its layers lowered to the executor and its random model a case of the checks;
//! its release Hunyuan's family of the dynamic route), Mistral Large (`mistral_large4_text`: a row of its own, its release read by the latent route's
//! loader by the scales' names its description gives), MiniMax M3 (`minimax_m3_vl`: a family of described layers, its release read by the dense loader
//! in its stored forms), Cosmos3-Edge (`cosmos3_edge`: a family of described layers, its text model alone, its checkpoint's shards in folders), Command A+
//! (`cohere2_moe`: a family of described layers, its layers parallel blocks), North (`cohere_compass`: a family of described layers, parallel blocks
//! on LayerNorms, with the Qwen-VL vision tower and its deepstack mergers), and the Llama-style standard architectures (Llama, Mistral, Qwen2, Qwen3).
//! Weight maps name the released tensors, through the tables of their naming convention (`names`); a format detail such as Kimi-K3's MXFP4 experts
//! (`.weight_packed` for `.weight`) is the loader's. The config comes parsed once (`config::ModelConfig`).
//!
//! A config key the builder does not know fails with the key named; keys that cannot change the math (ids, dtypes, training settings)
//! are listed in `INERT`. A decoder layer is two blocks: the mixer's, then the feed-forward's (a Nemotron layer is one block: its
//! pattern names a mixer or a feed-forward per layer).

use super::config::ModelConfig;
use super::kinds::*;
use super::names::{self, all, part, Convention};
use crate::ffi::{err, Error, Result};
use serde_json::{Map, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

/// Where a role's tensor comes from in the checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Tensor(String),
    /// Matrices stacked along their rows (a gate and an up projection as one `gate_up`); vectors joined end to end (three stored scalars as the one vector
    /// of a role: ERNIE's `alpha_pre`, `alpha_post`, `alpha_res` as `hc_scale`); stacks of experts' matrices, each [experts, rows, cols] as stored, each
    /// expert's rows of the first then its rows of the next (Step5's `moe.gate_proj.weight` and `moe.up_proj.weight` as `experts_gate_up`).
    Rows(Vec<String>),
    /// One entry per expert (each its rows stacked), as [experts, rows, cols].
    Experts(Vec<Vec<String>>),
    /// Ranges of one matrix's rows [from, to), joined in order (a query, key or value product of a checkpoint that holds the three as one matrix).
    RowsOf(String, Vec<(usize, usize)>),
    /// A matrix the checkpoint stores transposed: the role's [rows, cols] is the tensor's [cols, rows] turned (ERNIE's hyper-connections' `mapping_proj.weight`,
    /// its hyper-head's `hc_head_fn`, its drafter's `markov_w1`).
    Transposed(String),
    /// A matrix whose rows the checkpoint stores as two halves interleaved (Inkling's `w13`: a gate's row i at row 2i, the up's at 2i + 1), read as the
    /// role's rows, the first half's then the second's (a gate's rows, then the up's: a `gate_up` role); a stack of experts' such matrices [experts, rows,
    /// cols] each expert's own rows so.
    Deinterleaved(String),
}

impl Source {
    /// The checkpoint's tensors the source reads.
    pub fn names(&self) -> Vec<String> {
        match self {
            Source::Tensor(n) | Source::RowsOf(n, _) | Source::Transposed(n) | Source::Deinterleaved(n) => vec![n.clone()],
            Source::Rows(v) => v.clone(),
            Source::Experts(v) => v.iter().flatten().cloned().collect(),
        }
    }
}

/// A description and its weight map.
#[derive(Clone, Debug)]
pub struct Described {
    pub desc: ModelDesc,
    pub embed: String,
    pub final_norm: String,
    /// None: the head is the embedding (tied).
    pub head: Option<String>,
    /// Per block, its roles' sources.
    pub blocks: Vec<Vec<(String, Source)>>,
    /// The model's own roles besides the embedding, final norm and head (Kimi-K3's `out_mix_norm`, `out_mix_proj`).
    pub extra: Vec<(String, Source)>,
    /// Draft layers in the checkpoint that the description does not use yet (`mtp_num_hidden_layers`).
    pub mtp_layers: usize,
    /// Matrices stored quantized (FP8 blocks as released, FP4 experts), each with the tensor of its scales. The weight map names them;
    /// decoding a stored format is the tensor source's job.
    pub scales: std::collections::BTreeMap<String, String>,
    /// The FP8 matrices' blocks (the quantization_config's weight_block_size, square), where the config says the release's matrices are FP8 and the
    /// builder reads it: the format a release's inference quantizes its activations to as well (DeepSeek-V4's 128, V4.1's 32).
    pub fp8_block: Option<usize>,
    /// Each tensor's shape as the config makes it, where the builder says it (Gemma 4's: its matrices, norms and scalars; empty for the builders that do not yet):
    /// what a lowering to the executor sizes its matrices by, for a packed directory too, whose tensors are not stored at their shapes.
    pub shapes: std::collections::BTreeMap<String, Vec<usize>>,
    /// The naming convention the weight map is in (`names::Convention::name`).
    pub convention: &'static str,
    /// Parts of the checkpoint the description does not read: the towers and the draft layers, as prefixes of their tensors' names.
    pub unread: Vec<String>,
    /// Per draft head of `desc.mtp` whose tensors are mapped: its blocks' roles' sources, and its own roles' (DSpark's `main_proj`, `markov_embed`, ...).
    pub mtp: Vec<(Vec<Vec<(String, Source)>>, Vec<(String, Source)>)>,
    /// The vision tower's roles (`desc.vision`, or `tower`), where the description reads one.
    pub vision: Option<VisionRoles>,
    /// A vision tower of described stages (`kinds::TowerDesc`), where the description reads one: its roles are `vision`'s (its own and its projector's,
    /// then each layer's by its mixer).
    pub tower: Option<crate::runtime::kinds::TowerDesc>,
    /// An audio tower (`kinds::AudioDesc`), where the description reads one, and its roles (its own, then each stage's by stage: `VisionRoles::blocks`
    /// is a stage's own roles and its blocks', `b{j}.` before a block's).
    pub audio: Option<(crate::runtime::kinds::AudioDesc, VisionRoles)>,
    /// Looped depth (`kinds::Looped`): the run of `desc.blocks` (and of `blocks`, their roles) that runs more than once over the same tensors, where the
    /// model has one. The blocks and the weight map name each block once; `order` is what runs.
    pub looped: Option<crate::runtime::kinds::Looped>,
    /// How the model writes a block of tokens at a time, where it does (`kinds::BlockSteps`, a text diffusion model). None: a token at a time.
    pub steps: Option<crate::runtime::kinds::BlockSteps>,
    /// Why the model reads no images although its config says a vision part: the keys of `vision_config` this engine does not know (`text_alone`). None where
    /// the vision part is described, or the config says none.
    pub blind: Option<String>,
}

/// A vision tower's roles (`kinds::VisionDesc`): its own (`names::part::VISION`: the patch product, the position table, the merger), then each block's
/// (`VISION_BLOCK`).
#[derive(Clone, Debug, Default)]
pub struct VisionRoles {
    pub own: Vec<(String, Source)>,
    pub blocks: Vec<Vec<(String, Source)>>,
}

impl VisionRoles {
    /// Role `r`'s tensor: the tower's own (`block` None) or block `b`'s.
    pub fn tensor(&self, block: Option<usize>, r: &str) -> Result<&str> {
        let roles = match block {
            None => &self.own,
            Some(b) => self.blocks.get(b).ok_or_else(|| Error(format!("the vision tower has no block {b}")))?,
        };
        match roles.iter().find(|(x, _)| x == r) {
            Some((_, Source::Tensor(n))) => Ok(n),
            _ => err(format!("the vision tower has no tensor for its role {r}")),
        }
    }
}

impl Described {
    /// The description's blocks in the order they run, each with its pass: block i once where the model has no loop, else `kinds::Looped::order`.
    pub fn order(&self) -> Vec<(usize, usize)> {
        let n = self.desc.blocks.len();
        self.looped.map_or_else(|| (0..n).map(|i| (i, 0)).collect(), |l| l.order(n))
    }

    /// The layers whose weights the description names, of a model the executor runs as `run` layers: `run` itself where the model has no loop, else
    /// the layers once, however many passes run them (a save's layers, and a plan's: `pack::walk`).
    pub fn named_layers(&self, run: usize) -> usize {
        let n = self.desc.blocks.len();
        match self.looped {
            Some(l) if l.run(n) > 0 => run * n / l.run(n),
            _ => run,
        }
    }

    /// Every checkpoint tensor the description reads.
    pub fn names(&self) -> BTreeSet<String> {
        // (a final norm with no weight names no tensor: its name is empty, Dory's)
        let mut s: BTreeSet<String> = [self.embed.clone(), self.final_norm.clone()].into_iter().filter(|n| !n.is_empty()).chain(self.head.clone()).collect();
        for (_, src) in &self.extra {
            s.extend(src.names());
        }
        s.extend(self.scales.values().cloned());
        for b in &self.blocks {
            for (_, src) in b {
                s.extend(src.names());
            }
        }
        for (blocks, own) in &self.mtp {
            for (_, src) in blocks.iter().flatten().chain(own) {
                s.extend(src.names());
            }
        }
        if let Some(v) = &self.vision {
            for (_, src) in v.own.iter().chain(v.blocks.iter().flatten()) {
                s.extend(src.names());
            }
        }
        if let Some((_, v)) = &self.audio {
            for (_, src) in v.own.iter().chain(v.blocks.iter().flatten()) {
                s.extend(src.names());
            }
        }
        s
    }

    /// The tensors of its attention blocks' own matrices (a block whose mixer attends over the context: `Mixer::Attention`, `Mla`, `Compressed`), its residual's
    /// and its norms' roles aside, and the LM head where it is not the embedding: the matrices a second layout holds (Ibis's server's `--hi`, v0.34.2's
    /// engine's: the long context's precision kept where the rest is at fewer bits).
    pub fn attention_and_head(&self) -> BTreeSet<String> {
        let mut s: BTreeSet<String> = self.head.iter().cloned().collect();
        for (b, roles) in self.desc.blocks.iter().zip(&self.blocks) {
            if !matches!(b.body, Body::Mixer(Mixer::Attention(_) | Mixer::Mla(_) | Mixer::Compressed(_))) {
                continue;
            }
            let aside = |r: &str| r == "norm_in" || r == "norm_out" || b.residual.roles().contains(&r);
            s.extend(roles.iter().filter(|(r, _)| !aside(r)).flat_map(|(_, src)| src.names()));
        }
        s
    }

    /// What each matrix it reads is a part of (`parts::Part`), by its tensor's name: a block's by its kind and the role, the draft heads' blocks' too; the embedding and the LM head.
    pub fn parts(&self) -> BTreeMap<String, crate::parts::Part> {
        use crate::parts::Part;
        let heads = self.desc.mtp.iter().zip(&self.mtp).flat_map(|(h, (roles, _))| h.blocks.iter().zip(roles));
        let mut parts: BTreeMap<String, Part> = self
            .desc
            .blocks
            .iter()
            .zip(&self.blocks)
            .chain(heads)
            .flat_map(|(b, roles)| roles.iter().flat_map(move |(r, src)| src.names().into_iter().map(move |n| (n, Part::of(b, r)))))
            .collect();
        parts.insert(self.embed.clone(), Part::Embedding);
        parts.extend(self.head.iter().map(|h| (h.clone(), Part::Head)));
        parts
    }

    /// The routed experts' tensors it reads (the Moe kind's `experts_*` roles, the draft heads' too).
    pub fn routed_experts(&self) -> BTreeSet<String> {
        let heads = self.mtp.iter().flat_map(|(blocks, _)| blocks.iter());
        self.blocks.iter().chain(heads).flatten().filter(|(r, _)| r.starts_with("experts_")).flat_map(|(_, s)| s.names()).collect()
    }

    /// The stored formats as the description says them, for a reader of the checkpoint (`formats::Stored::tensor`): each quantized matrix's scales, the
    /// FP8 matrices' block, and the shards of a matrix whose roles are each cut from it a range of rows a shard (`Source::RowsOf`: as many shards as a
    /// role has ranges, MiMo V2's fused `qkv_proj`), where its block scales may start again.
    pub fn stored(&self) -> crate::formats::Stored {
        let mut shards = BTreeMap::new();
        let heads = self.mtp.iter().flat_map(|(blocks, own)| blocks.iter().flatten().chain(own));
        for (_, src) in self.blocks.iter().flatten().chain(&self.extra).chain(heads) {
            if let Source::RowsOf(n, ranges) = src {
                let k = shards.entry(n.clone()).or_insert(0);
                *k = ranges.len().max(*k);
            }
        }
        crate::formats::Stored { scales: self.scales.clone(), block: self.fp8_block, shards }
    }

    /// Whether a checkpoint of the tensor names `have` is slim: it holds none of the routed experts the description reads (in any stored form, `stored`),
    /// where it reads some; a codes pack holds them (Glyd's release of Qwen3.8-Flash-Next: `model/` beside its packs).
    pub fn slim(&self, have: &BTreeSet<String>) -> bool {
        let routed = self.routed_experts();
        !routed.is_empty() && !routed.iter().any(|n| stored(have, n, false))
    }

    /// The weight map against a checkpoint's safetensors index (`have`): every tensor it reads is there; with `all`, as the config says it (a quantized
    /// matrix with its scales), and every tensor there is read but the parts the description leaves (`unread`). Without `all`, which a loader asks, a
    /// matrix is there in any stored form (`stored`), its scales are not asked (the format is the loader's to read from the checkpoint), and a checkpoint
    /// may hold none of the routed experts (`slim`: a codes pack holds them, which its loader is given; a loader that reads them from the checkpoint names
    /// them missing). An error names the convention, how many differ and the first of them.
    pub fn check(&self, have: &BTreeSet<String>, all: bool) -> Result<()> {
        let few = |v: &[String]| {
            let (n, first) = (v.len(), v.iter().take(4).cloned().collect::<Vec<_>>().join(", "));
            format!("{n} tensor{}: {first}{}", if n == 1 { "" } else { "s" }, if n > 4 { ", ..." } else { "" })
        };
        let scales: BTreeSet<&String> = self.scales.values().collect();
        let routed = if !all && self.slim(have) { self.routed_experts() } else { BTreeSet::new() };
        // (a draft head the config counts and the checkpoint does not hold is not asked for: the model runs without it)
        let names = match self.own_head() && !self.holds_head(have) {
            true => {
                let mut d = self.clone();
                d.leave_heads();
                d.names()
            }
            false => self.names(),
        };
        let missing: Vec<String> = names.iter().filter(|n| !stored(have, n, all) && (all || !scales.contains(n)) && !routed.contains(*n)).cloned().collect();
        if !missing.is_empty() {
            return err(format!("the description reads tensors that are not in the checkpoint ({} names), {}", self.convention, few(&missing)));
        }
        self.rows_read_once()?;
        let unread = |n: &str| self.unread.iter().any(|p| p.strip_prefix('*').map_or(n.starts_with(p.as_str()), |sfx| n.ends_with(sfx)));
        let left: Vec<String> = have.iter().filter(|n| !names.contains(*n) && !unread(n)).cloned().collect();
        if all && !left.is_empty() {
            return err(format!("the checkpoint holds tensors not read by its description ({} names), {}", self.convention, few(&left)));
        }
        Ok(())
    }
}

impl Described {
    /// Whether it names a draft head of the joined form (`kinds::MtpInput::Joined`).
    pub fn joined_head(&self) -> bool {
        self.desc.mtp.first().is_some_and(|h| h.dspark.is_none() && h.input == MtpInput::Joined) && !self.mtp.is_empty()
    }

    /// Whether it names a draft head of the model's own layers, of either form (`kinds::MtpInput`): one that reads a row's state and the token after it. Not a drafter of a block of tokens.
    pub fn own_head(&self) -> bool {
        self.desc.mtp.first().is_some_and(|h| h.dspark.is_none()) && !self.mtp.is_empty()
    }

    /// Whether a checkpoint of the tensors `have` holds the draft heads' own tensors: each head's final norm, which a release and every packed copy keep
    /// by its own name (a pack's matrices are under names of their own).
    fn holds_head(&self, have: &BTreeSet<String>) -> bool {
        self.mtp.iter().all(|(_, own)| own.iter().any(|(r, s)| r == "final_norm" && s.names().iter().all(|n| have.contains(n))))
    }

    /// Its first draft head as a model of its own blocks and final norm beside the model's embedding and LM head: what the head's lowering lowers
    /// (`dynamic::lower::draft_head`) and a save packs (`pack::walk`). The head's front, and the model's other own tensors, are the caller's. None: no head, or
    /// one whose final norm is not one tensor.
    pub fn head_alone(&self) -> Option<Described> {
        let (h, (blocks, own)) = (self.desc.mtp.first()?, self.mtp.first()?);
        let final_norm = own.iter().find_map(|(r, s)| if let (true, Source::Tensor(n)) = (r == "final_norm", s) { Some(n.clone()) } else { None })?;
        let mut d = self.clone();
        (d.desc.blocks, d.blocks) = (h.blocks.clone(), blocks.clone());
        (d.desc.final_norm, d.final_norm) = (h.final_norm, final_norm);
        d.desc.mtp.clear();
        d.mtp.clear();
        Some(d)
    }

    /// The draft heads taken out of the description, their tensors' shapes with them: `mtp_layers` still counts them, and the model runs without them.
    pub(crate) fn leave_heads(&mut self) {
        for (blocks, own) in std::mem::take(&mut self.mtp) {
            for n in blocks.iter().flatten().chain(&own).flat_map(|(_, s)| s.names()) {
                self.shapes.remove(&n);
                self.scales.remove(&n);
            }
        }
        self.desc.mtp.clear();
    }

    /// Whether a block of experts reads its routed experts' matrices as the checkpoint stacks them, one tensor of them all a layer [experts, rows, cols]
    /// as stored (the description's shape of it three-dimensional: Granite Swash's `gate_up_proj` and `down_proj`), not a tensor an expert's. A stack whose
    /// rows are two halves interleaved (`Source::Deinterleaved`, Inkling's) is not this; a stack whose every matrix is stored turned (`Source::Transposed`,
    /// Ergo's) is, and so are stacks that are the parts of each expert's matrix in order (`Source::Rows` of stacks, Step5's gate and up).
    pub fn experts_stacked(&self) -> bool {
        let three = |n: &String| self.shapes.get(n).is_some_and(|x| x.len() == 3);
        // (one stack of them all, as stored or turned; or a stack a part of an expert's matrix, Step5's gate and up)
        let stack = |s: &Source| match s {
            Source::Tensor(n) | Source::Transposed(n) => three(n),
            Source::Rows(v) => !v.is_empty() && v.iter().all(three),
            _ => false,
        };
        self.desc
            .blocks
            .iter()
            .zip(&self.blocks)
            .any(|(b, roles)| matches!(&b.body, Body::Ffn(Ffn::Moe(_))) && roles.iter().any(|(r, s)| r.starts_with("experts_") && stack(s)))
    }

    /// The description of a save of this model (a directory the packer wrote at a level, `pack::plan`): a block of experts whose routed experts the
    /// checkpoint stacks in one tensor a layer (`stack_members`) reads them a pack an expert, each expert's matrix named by where its rows are in the
    /// stack, as the packer saves them (`pack::walk`) and the loader reads them (`Source::Experts`, those names' shapes the description's), and so do the
    /// draft heads' blocks, whose experts the packer saves the same way (`pack::head_groups`); every other role as it is (the experts every token takes,
    /// `sink_*`, the stacks the save keeps as they are).
    pub fn as_saved(&self) -> Result<Described> {
        let mut out = self.clone();
        let shape = |n: &str| self.shapes.get(n).cloned();
        let Described { blocks, mtp, shapes, .. } = &mut out;
        let heads = self.desc.mtp.iter().zip(mtp.iter_mut()).flat_map(|(h, (roles, _))| h.blocks.iter().zip(roles.iter_mut()));
        for (blk, roles) in self.desc.blocks.iter().zip(blocks.iter_mut()).chain(heads) {
            let Body::Ffn(Ffn::Moe(m)) = &blk.body else { continue };
            for (_, s) in roles.iter_mut().filter(|(r, _)| r.starts_with("experts_")) {
                let Some(each) = stack_members(s, &shape, m.experts)? else { continue };
                for x in each.iter().flatten() {
                    let inner = crate::weights::member_turned(x).or(crate::weights::member_halves(x)).unwrap_or(x);
                    if let Some((rows, cols)) = crate::weights::member_shape(inner, &shape) {
                        shapes.insert(inner.to_string(), vec![rows, cols]);
                    }
                }
                *s = Source::Experts(each);
            }
        }
        Ok(out)
    }

    /// The description with every tensor name of the text model that begins with `from` begun with `to` instead (its embedding, final norm, head, blocks',
    /// own and draft heads' roles, scales and shapes): a save that names the model otherwise than its config does. A tower's names are left as they are.
    pub fn renamed(&self, from: &str, to: &str) -> Described {
        let name = |n: &String| n.strip_prefix(from).map_or_else(|| n.clone(), |r| format!("{to}{r}"));
        let source = |s: &Source| match s {
            Source::Tensor(n) => Source::Tensor(name(n)),
            Source::Rows(v) => Source::Rows(v.iter().map(name).collect()),
            Source::Experts(v) => Source::Experts(v.iter().map(|x| x.iter().map(name).collect()).collect()),
            Source::RowsOf(n, r) => Source::RowsOf(name(n), r.clone()),
            Source::Transposed(n) => Source::Transposed(name(n)),
            Source::Deinterleaved(n) => Source::Deinterleaved(name(n)),
        };
        let roles = |v: &Vec<(String, Source)>| v.iter().map(|(r, s)| (r.clone(), source(s))).collect::<Vec<_>>();
        let mut out = self.clone();
        (out.embed, out.final_norm, out.head) = (name(&self.embed), name(&self.final_norm), self.head.as_ref().map(name));
        out.blocks = self.blocks.iter().map(roles).collect();
        out.extra = roles(&self.extra);
        out.mtp = self.mtp.iter().map(|(b, own)| (b.iter().map(roles).collect(), roles(own))).collect();
        out.scales = self.scales.iter().map(|(m, s)| (name(m), name(s))).collect();
        out.shapes = self.shapes.iter().map(|(n, s)| (name(n), s.clone())).collect();
        out
    }

    /// The blocks of experts that read another block's router and routed experts (a bank several layers read, `kinds::Moe::experts_from`: Intern-S2-Mobius's),
    /// each with the block that holds the bank, in order: empty where every block of experts holds its own.
    pub fn bank_reads(&self) -> Vec<(usize, usize)> {
        let blocks = self.desc.blocks.iter().enumerate();
        blocks.filter_map(|(b, blk)| if let Body::Ffn(Ffn::Moe(m)) = &blk.body { m.experts_from.map(|j| (b, j)) } else { None }).collect()
    }

    /// The tensors a bank's holder reads that no layer's name is of (`sizes::layer_of`: a bank's router and experts, beside the layers), each with the layer
    /// of the block that holds it, of a model of `nl` layers (block b of the description's is layer b nl / blocks): where the planner and the expert cache
    /// count a bank, once. Empty where no layer reads another's bank.
    pub fn bank_tensors(&self, nl: usize) -> std::collections::BTreeMap<String, usize> {
        let nb = self.desc.blocks.len().max(1);
        let holders: std::collections::BTreeSet<usize> = self.bank_reads().into_iter().map(|(_, j)| j).collect();
        let mut at = std::collections::BTreeMap::new();
        for &j in &holders {
            for n in self.blocks.get(j).into_iter().flatten().flat_map(|(_, s)| s.names()) {
                if crate::sizes::layer_of(&n).is_none() {
                    at.insert(n, j * nl / nb);
                }
            }
        }
        at
    }

    /// Every role's source, the blocks', the model's own and the draft heads' (not the vision tower's, which reads no rows of a matrix).
    fn sources(&self) -> impl Iterator<Item = &(String, Source)> {
        let heads = self.mtp.iter().flat_map(|(blocks, own)| blocks.iter().flatten().chain(own));
        self.blocks.iter().flatten().chain(&self.extra).chain(heads)
    }

    /// The tensors roles read by ranges of their rows (`Source::RowsOf`), each held to what the checkpoint has of it: no row read twice (no two ranges
    /// overlap, over every role that cuts it, and no role reads it whole besides), none left out (the ranges, put in order, run from row 0 to its last
    /// without a gap, its rows as the description's shape of it says). Where the description gives it no shape, the last range's end is its last row.
    /// The error names the tensor and the rows.
    pub fn rows_read_once(&self) -> Result<()> {
        let mut cut: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
        let mut whole = BTreeSet::new();
        for (_, src) in self.sources() {
            match src {
                Source::RowsOf(n, ranges) => cut.entry(n.as_str()).or_default().extend(ranges.iter().copied()),
                other => whole.extend(other.names()),
            }
        }
        for (n, mut ranges) in cut {
            if whole.contains(n) {
                return err(format!("{n}: read whole by one role and by ranges of its rows by another, its rows read twice"));
            }
            ranges.sort_unstable();
            let mut at = 0;
            for &(a, b) in &ranges {
                if b <= a {
                    return err(format!("{n}: rows {a}..{b}, a range of no rows"));
                }
                if a < at {
                    return err(format!("{n}: rows {a}..{b} read again, rows to {at} read by another range"));
                }
                if a > at {
                    return err(format!("{n}: rows {at}..{a} read by no range"));
                }
                at = b;
            }
            if let Some(rows) = self.shapes.get(n).and_then(|s| s.first()).filter(|&&r| r != at) {
                return err(format!("{n}: its ranges read rows 0..{at} of its {rows}"));
            }
        }
        Ok(())
    }
}

/// Each of `experts` experts' matrix as an item's member names it, where `src` is a stack of them all in one tensor (the tensor's shape by `shape`:
/// [experts, rows, cols]): expert e's rows of the stack seen as [experts rows, cols] (`weights::rows_member`); of a stack whose every matrix is stored
/// turned (`Source::Transposed`, Ergo's: [experts, cols, rows]) those rows turned (`weights::turned_member` of them); of a stack whose rows are two halves
/// interleaved (`Source::Deinterleaved`, Inkling's gate and up) those rows put back (`weights::halves_member` of them); of several stacks that are the
/// parts of each expert's matrix in order (`Source::Rows` of tensors all three-dimensional, of one width: Step5's gate and up), expert e's rows of each,
/// a member a stack. None for any other source (a tensor an expert, a matrix of no stack); an error where a stack holds another count of experts than
/// the block has.
pub fn stack_members(src: &Source, shape: &dyn Fn(&str) -> Option<Vec<usize>>, experts: usize) -> Result<Option<Vec<Vec<String>>>> {
    if let Source::Rows(v) = src {
        let shapes: Vec<Vec<usize>> = v.iter().filter_map(|n| shape(n).filter(|s| s.len() == 3)).collect();
        if v.is_empty() || shapes.len() != v.len() {
            return Ok(None);
        }
        if let Some((n, s)) = v.iter().zip(&shapes).find(|(_, s)| s[0] != experts || s[2] != shapes[0][2]) {
            return err(format!("{n}: {s:?}, where the matrices of {experts} experts are stacked, {} columns each", shapes[0][2]));
        }
        let member = |e: usize| v.iter().zip(&shapes).map(|(n, s)| crate::weights::rows_member(n, e * s[1], (e + 1) * s[1])).collect();
        return Ok(Some((0..experts).map(member).collect()));
    }
    let (n, form): (&String, fn(String) -> String) = match src {
        Source::Tensor(n) => (n, |m| m),
        Source::Transposed(n) => (n, |m| crate::weights::turned_member(&m)),
        Source::Deinterleaved(n) => (n, |m| crate::weights::halves_member(&m)),
        _ => return Ok(None),
    };
    let Some(s) = shape(n).filter(|s| s.len() == 3) else { return Ok(None) };
    if s[0] != experts {
        return err(format!("{n}: {s:?}, where the matrices of {experts} experts are stacked"));
    }
    let rows = s[1];
    Ok(Some((0..experts).map(|e| vec![form(crate::weights::rows_member(n, e * rows, (e + 1) * rows))]).collect()))
}

/// The one tensor that `srcs` read whole between them, each one range of its rows starting where the one before ends, the first at row 0 (a gate's rows
/// then an up's of one stored matrix: Granite Swash's shared MLP's `input_linear`, `Source::RowsOf`): what a loader reads as one matrix. None where they
/// are not so. That the last range ends at the tensor's last row is `Described::rows_read_once`'s to hold.
pub fn rows_whole(srcs: &[&Source]) -> Option<String> {
    let (mut name, mut at) = (None::<&String>, 0);
    for s in srcs {
        let Source::RowsOf(n, r) = s else { return None };
        match (name, &r[..]) {
            (Some(m), _) if m != n => return None,
            (_, &[(a, b)]) if a == at && b > a => (name, at) = (Some(n), b),
            _ => return None,
        }
    }
    name.cloned()
}

/// Whether `have` holds the tensor `n` a description reads: as named, or (`!all`, a loader's check) in another stored form of a matrix: `.weight`,
/// compressed-tensors' `.weight_packed`, or a table read by rows at 4 bits (`X.q4`, `formats::q4_name`).
fn stored(have: &BTreeSet<String>, n: &str, all: bool) -> bool {
    let base = n.strip_suffix(".weight_packed").or(n.strip_suffix(".weight"));
    have.contains(n)
        || (!all
            && base.is_some_and(|b| have.contains(&format!("{b}.weight")) || have.contains(&format!("{b}.weight_packed")) || have.contains(&format!("{b}.q4"))))
}

/// The text model's prefix under a multimodal wrapper, which a save of the causal model's names drops (`describe_dir_of`).
const SAVED_WRAPPER: &str = super::config::WRAPPED;

/// The description of the model in `dir`, from its config.json alone, and the file's path for the words of an error. A directory in the Hub's format (its
/// safetensors, no glyd.json) is held to its index: a tensor the description reads and the checkpoint lacks is named here, with all of its kind.
pub fn describe_dir(dir: &std::path::Path) -> Result<(Described, String)> {
    describe_dir_of(dir, &ModelConfig::load(dir)?)
}

/// Whether the checkpoint or saved copy in `dir` holds the draft head the description `d` names (`Described::holds_head`): one it cannot read holds none.
pub fn holds_head_in(dir: &std::path::Path, d: &Described) -> bool {
    names::index_names(dir).is_ok_and(|have| d.holds_head(&have))
}

/// `describe_dir` of a config.json parsed once.
pub fn describe_dir_of(dir: &std::path::Path, c: &ModelConfig) -> Result<(Described, String)> {
    let label = dir.join("config.json").display().to_string();
    // (transformers' form, or a consolidated checkpoint's: Mistral's)
    let hub = !dir.join("glyd.json").exists() && glyd_gpu::safetensors::holds_checkpoint(dir);
    let have = if hub { Some(names::index_names(dir)?) } else { None };
    let mut d = describe_config_in(c, have.as_ref())?;
    // (a copy packed before its draft head was kept holds none of it: it runs without one, as it did; a directory of a config alone, a plan's, has no
    // tensors to ask)
    if have.is_none() && d.own_head() && glyd_gpu::safetensors::holds_checkpoint(dir) && !d.holds_head(&names::index_names(dir)?) {
        d.leave_heads();
    }
    if let Some(have) = &have {
        d.check(have, false).map_err(|e| e.context(&label))?;
    }
    // (a save that names the text model as transformers' causal LM does, `model.layers.*`, where the config's wrapper names it `model.language_model.*`:
    // the published glyd/*-kestrel repos of the Qwen3.5 layout, packed by glyd 0.29, as `qwen35::Config35::as_saved` reads them; #614)
    if d.embed.starts_with(SAVED_WRAPPER) && crate::qwen35::saved_causal(dir) {
        d = d.renamed(SAVED_WRAPPER, "model.");
    }
    // (a save of a model whose experts the release stacks a layer holds them a pack an expert: `Described::as_saved`; a hummingbird directory holds the
    // release's tensors by the release's names but its routed experts, which are files of their own: src/hb_pack.rs)
    let interleaved = || d.blocks.iter().flatten().any(|(r, s)| r.starts_with("experts_") && matches!(s, Source::Deinterleaved(_)));
    let hummingbird = || matches!(crate::hb_pack::HbDir::open(dir), Ok(Some(_)));
    if dir.join("glyd.json").exists() && (d.experts_stacked() || interleaved()) && !hummingbird() {
        d = d.as_saved().map_err(|e| e.context(&label))?;
    }
    Ok((d, label))
}

/// Keys that cannot change what a step computes.
const INERT: &[&str] = &[
    "architectures",
    "model_type",
    "dtype",
    "torch_dtype",
    "transformers_version",
    "initializer_range",
    "use_cache",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "attention_dropout",
    "output_router_logits",
    "router_aux_loss_coef",
    "pretraining_tp",
    "_name_or_path",
    "output_attentions",
    "output_hidden_states",
    "return_dict",
    "chunk_size_feed_forward",
    "id2label",
    "label2id",
    "problem_type",
    "tokenizer_class",
    "is_encoder_decoder",
    "tie_encoder_decoder",
    "vocab_size_per_layer_input",
    "max_position_embeddings",
    "auto_map",
    "hidden_dropout",
    // (transformers' PretrainedConfig writes its generation and training defaults into some releases' configs: Kimi-K3's text config has them all; none is the model's shape)
    "add_cross_attention",
    "bad_words_ids",
    "begin_suppress_tokens",
    "cross_attention_hidden_size",
    "diversity_penalty",
    "do_sample",
    "early_stopping",
    "encoder_no_repeat_ngram_size",
    "exponential_decay_length_penalty",
    "finetuning_task",
    "is_decoder",
    "length_penalty",
    "max_length",
    "min_length",
    "no_repeat_ngram_size",
    "num_beam_groups",
    "num_beams",
    "num_return_sequences",
    "output_scores",
    "prefix",
    "pruned_heads",
    "remove_invalid_values",
    "repetition_penalty",
    "return_dict_in_generate",
    "suppress_tokens",
    "task_specific_params",
    "temperature",
    "tf_legacy_loss",
    "top_k",
    "top_p",
    "torchscript",
    "typical_p",
    "use_bfloat16",
    // (the loss's ignored label, and the text a prompt marks an image with: the training's and the processor's, not the language model's)
    "ignore_index",
    "image_placeholder",
];

/// A key that says nothing of the model's shape: one of INERT, or a special token's number (`decoder_start_token_id`, `image_token_index`).
fn inert(k: &str) -> bool {
    INERT.contains(&k) || k.ends_with("_token_id") || k.ends_with("_token_index")
}

/// A config's keys, each read at most through these getters; `finish` names a key nobody read.
pub(crate) struct Keys<'a> {
    m: &'a Map<String, Value>,
    used: RefCell<BTreeSet<String>>,
    what: String,
}

impl<'a> Keys<'a> {
    pub(crate) fn new(m: &'a Map<String, Value>, what: &str) -> Keys<'a> {
        Keys { m, used: RefCell::new(BTreeSet::new()), what: what.to_string() }
    }
    pub(crate) fn raw(&self, k: &str) -> Option<&'a Value> {
        self.used.borrow_mut().insert(k.to_string());
        self.m.get(k).filter(|v| !v.is_null())
    }
    pub(crate) fn usize(&self, k: &str) -> Result<usize> {
        self.opt_usize(k)?.ok_or_else(|| Error(format!("{}: no {k}", self.what)))
    }
    pub(crate) fn opt_usize(&self, k: &str) -> Result<Option<usize>> {
        self.raw(k).map(|v| v.as_u64().map(|n| n as usize).ok_or_else(|| Error(format!("{}: {k} is not a count", self.what)))).transpose()
    }
    pub(crate) fn f64(&self, k: &str) -> Result<f64> {
        self.opt_f64(k)?.ok_or_else(|| Error(format!("{}: no {k}", self.what)))
    }
    pub(crate) fn opt_f64(&self, k: &str) -> Result<Option<f64>> {
        self.raw(k).map(|v| v.as_f64().ok_or_else(|| Error(format!("{}: {k} is not a number", self.what)))).transpose()
    }
    pub(crate) fn bool(&self, k: &str, default: bool) -> Result<bool> {
        self.raw(k).map_or(Ok(default), |v| v.as_bool().ok_or_else(|| Error(format!("{}: {k} is not true or false", self.what))))
    }
    pub(crate) fn str(&self, k: &str) -> Result<Option<&'a str>> {
        self.raw(k).map(|v| v.as_str().ok_or_else(|| Error(format!("{}: {k} is not a string", self.what)))).transpose()
    }
    /// The key must be absent, null, or `want` (a setting the builder does not support otherwise).
    pub(crate) fn expect(&self, k: &str, want: &Value) -> Result<()> {
        match self.raw(k) {
            Some(v) if v != want => err(format!("{}: {k} = {v} is not supported (only {want})", self.what)),
            _ => Ok(()),
        }
    }
    /// A key no getter read refuses the config, unless it is inert or null: a null value sets nothing (a dense release's config may carry its
    /// family's expert keys as null, as gemma-4-31B-it's `expert_intermediate_size` is), as a getter reads null as absent. A tower's config that is an
    /// empty object sets nothing either (a text model's MLX checkpoint may carry `"vision_config": {}`, as LFM3-1.7B-MLX-8bit's does).
    pub(crate) fn finish(&self) -> Result<()> {
        let used = self.used.borrow();
        let said = |k: &str, v: &Value| !v.is_null() && !(matches!(k, "vision_config" | "audio_config") && v.as_object().is_some_and(Map::is_empty));
        not_understood(&self.what, self.m.iter().filter(|(k, v)| !used.contains(*k) && !inert(k) && said(k, v)).map(|(k, _)| k))
    }
}

/// The refusal of a config whose keys `keys` no builder read: every one of them named, so that a new release is read once and not a key a run
/// (`keys_named` reads them back out of the words).
fn not_understood<'k>(what: &str, keys: impl Iterator<Item = &'k String>) -> Result<()> {
    let keys: Vec<&str> = keys.map(String::as_str).collect();
    match keys[..] {
        [] => Ok(()),
        [k] => err(format!("{what}: config key {k} is not understood by the description builder")),
        _ => err(format!("{what}: config keys {} are not understood by the description builder", keys.join(", "))),
    }
}

/// The keys a refusal of `not_understood` names (none where the words are another refusal's).
pub fn keys_named(refusal: &str) -> Vec<String> {
    let Some(rest) = refusal.split_once(": config key").map(|(_, r)| r.strip_prefix('s').unwrap_or(r)) else { return Vec::new() };
    let Some((keys, _)) = rest.split_once(" not understood by the description builder") else { return Vec::new() };
    let keys = keys.trim().trim_end_matches(" is").trim_end_matches(" are");
    keys.split(", ").map(str::to_string).filter(|k| !k.is_empty()).collect()
}

/// Whether a config key says nothing of the model's shape (`inert`), for a reader of a config no builder takes.
pub fn is_inert(k: &str) -> bool {
    inert(k)
}

pub(crate) fn act(name: &str) -> Result<Act> {
    Ok(match name {
        "silu" | "swish" => Act::Silu,
        "gelu_pytorch_tanh" | "gelu_tanh" => Act::GeluTanh,
        "gelu" => Act::Gelu,
        "quick_gelu" => Act::QuickGelu,
        "relu2" => Act::Relu2,
        "sigmoid" => Act::Sigmoid,
        a => return err(format!("activation {a} is not supported")),
    })
}

/// A rope from transformers' `rope_parameters` (or the older `rope_theta` + `rope_scaling`) for heads of `head_dim`.
pub(crate) fn rope(p: &Map<String, Value>, head_dim: usize, max_pos: Option<usize>, what: &str) -> Result<Rope> {
    let k = Keys::new(p, what);
    let theta = k.f64("rope_theta")?;
    let partial = k.opt_f64("partial_rotary_factor")?.unwrap_or(1.0);
    let dim = (head_dim as f64 * partial) as usize;
    let ty = k.str("rope_type")?.or(k.str("type")?).unwrap_or("default");
    let orig = || -> Result<u32> { Ok(k.usize("original_max_position_embeddings")? as u32) };
    let mut r = Rope::plain(theta, dim);
    let mrope = match k.raw("mrope_section") {
        Some(Value::Array(a)) if a.len() == 3 => Some([0, 1, 2].map(|i| a[i].as_u64().unwrap_or(0) as usize)),
        Some(v) => return err(format!("{what}: mrope_section {v}")),
        None => None,
    };
    k.bool("mrope_interleaved", false)?;
    r.mrope = mrope;
    r.scaling = match ty {
        "default" => RopeScaling::None,
        "proportional" => {
            r = Rope { mrope, ..Rope::proportional(theta, head_dim, partial) };
            match k.opt_f64("factor")? {
                Some(f) if f != 1.0 => RopeScaling::Linear { factor: f },
                _ => RopeScaling::None,
            }
        }
        "linear" => RopeScaling::Linear { factor: k.f64("factor")? },
        "dynamic" => RopeScaling::DynamicNtk {
            factor: k.f64("factor")?,
            max_positions: max_pos.ok_or_else(|| Error(format!("{what}: dynamic rope without max_position_embeddings")))? as u32,
        },
        "yarn" => RopeScaling::Yarn {
            factor: k.f64("factor")?,
            original_max: orig()?,
            beta_fast: k.opt_f64("beta_fast")?.unwrap_or(32.0),
            beta_slow: k.opt_f64("beta_slow")?.unwrap_or(1.0),
            mscale: k.opt_f64("mscale")?,
            mscale_all_dim: k.opt_f64("mscale_all_dim")?,
            attention_factor: k.opt_f64("attention_factor")?,
            truncate: k.bool("truncate", true)?,
        },
        "llama3" => RopeScaling::Llama3 {
            factor: k.f64("factor")?,
            low_freq_factor: k.f64("low_freq_factor")?,
            high_freq_factor: k.f64("high_freq_factor")?,
            original_max: orig()?,
        },
        "longrope" => {
            let fs = |n: &str| -> Result<Vec<f64>> {
                k.raw(n)
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(1.0)).collect())
                    .ok_or_else(|| Error(format!("{what}: no {n}")))
            };
            let max = max_pos.ok_or_else(|| Error(format!("{what}: longrope without max_position_embeddings")))? as u32;
            k.opt_f64("factor")?;
            RopeScaling::LongRope {
                short: fs("short_factor")?,
                long: fs("long_factor")?,
                original_max: orig()?,
                max_positions: max,
                attention_factor: k.opt_f64("attention_factor")?,
            }
        }
        t => return err(format!("{what}: rope_type {t} is not supported")),
    };
    k.finish()?;
    Ok(r)
}

/// The rope of a config without `rope_parameters`: `rope_theta` and the older `rope_scaling`; the base 10,000 where the config says none.
fn legacy_rope(k: &Keys, head_dim: usize, max_pos: Option<usize>) -> Result<Rope> {
    legacy_rope_or(k, head_dim, max_pos, 10_000.0)
}

/// `legacy_rope` with the base `theta` where the config says none: the family's own class's `default_theta`, where it is not 10,000 and the engines
/// that serve the family take the class's (LongCat-Flash's 10,000,000; Qwen3-VL's text model's 500,000, Alpamayo 2 Super's).
fn legacy_rope_or(k: &Keys, head_dim: usize, max_pos: Option<usize>, theta: f64) -> Result<Rope> {
    let mut m = match k.raw("rope_scaling") {
        Some(Value::Object(o)) => o.clone(),
        _ => Map::new(),
    };
    m.insert("rope_theta".into(), Value::from(k.opt_f64("rope_theta")?.unwrap_or(theta)));
    if let Some(p) = k.opt_f64("partial_rotary_factor")? {
        m.insert("partial_rotary_factor".into(), Value::from(p));
    }
    rope(&m, head_dim, max_pos, &format!("{} rope", k.what))
}

/// The rope parameters of a text config as transformers' config classes make them (`modeling_rope_utils.py`, `convert_rope_params_to_dict`): the older
/// `rope_scaling` where it is given, else `rope_parameters`; a `rope_theta` those lack from the config's own key, else 10,000 (`default_theta`); a
/// `partial_rotary_factor` they lack from the config's own key, else `default_partial` (the Qwen3.5 classes' `setdefault("partial_rotary_factor", 0.25)`; None where
/// the class has no default, which leaves the whole head rotated).
pub(crate) fn standard_rope(t: &Map<String, Value>, default_partial: Option<f64>) -> Map<String, Value> {
    let given = |k: &str| t.get(k).filter(|v| !v.is_null());
    let object = |k: &str| t.get(k).and_then(Value::as_object).filter(|o| !o.is_empty());
    let mut m = object("rope_scaling").or_else(|| object("rope_parameters")).cloned().unwrap_or_default();
    m.entry("rope_theta").or_insert_with(|| given("rope_theta").cloned().unwrap_or_else(|| Value::from(10_000.0)));
    if let Some(p) = given("partial_rotary_factor").cloned().or_else(|| default_partial.map(Value::from)) {
        m.entry("partial_rotary_factor").or_insert(p);
    }
    m
}

/// The rope of a Qwen3.5-layout text config (`qwen35`'s and `qwen4x`'s), by `standard_rope`: every key it reads is marked read.
fn standard_rope_of(k: &Keys, head_dim: usize, max_pos: Option<usize>, default_partial: Option<f64>) -> Result<Rope> {
    for key in ["rope_scaling", "rope_parameters", "rope_theta", "partial_rotary_factor"] {
        k.raw(key);
    }
    rope(&standard_rope(k.m, default_partial), head_dim, max_pos, &format!("{} rope_parameters", k.what))
}

fn gated(act: Act) -> Mlp {
    Mlp { act, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None }
}

/// The roles of `table` but those in `drop`'s list, under `at` (`experts` of them where a role is each expert's).
fn but(table: names::Roles, at: &str, experts: usize, drop: &[&str]) -> Vec<(String, Source)> {
    names::roles(table, at, experts, |r| !drop.contains(&r))
}

/// Shapes by role: each of `want`'s roles that `r` names as one tensor, that tensor's shape.
fn shape_roles(shapes: &mut std::collections::BTreeMap<String, Vec<usize>>, r: &[(String, Source)], want: &[(&str, Vec<usize>)]) {
    for (role, s) in want {
        match r.iter().find(|(x, _)| x == role) {
            // (a matrix of two halves interleaved by rows is stored at the role's shape: `Source::Deinterleaved`)
            Some((_, Source::Tensor(n) | Source::Deinterleaved(n))) => {
                shapes.insert(n.clone(), s.clone());
            }
            // (an expert's matrices, each its own tensor of the shape given: a gate and an up projection alike)
            Some((_, Source::Experts(e))) => shapes.extend(e.iter().flatten().map(|n| (n.clone(), s.clone()))),
            _ => {}
        }
    }
}

/// The model types the `llama` builder reads: the pre-norm dense decoders of one attention and one gated MLP a layer. Ministral 3's (`ministral3`) is read
/// as its retrieval releases have it, which read both ways: alone (Nemotron 3 Embed's Ministral3Model) or inside Mistral 3's wrapper, its text model alone
/// (Nemotron 3.5 Rerank's): `ministral3_rope`.
pub const LLAMA: &[&str] = &["llama", "mistral", "qwen2", "qwen3", "ministral3"];

/// Why a Ministral 3 that writes text is not read (`ministral3` with `is_causal` true or unsaid).
pub const MINISTRAL3_TEXT_NOT_READ: &str = "Ministral 3 as a model that writes text is not read yet: its queries are scaled by 1 + beta ln(1 + \
     floor(position / original_max_position_embeddings)) (`llama_4_scaling`), which no attention kind makes past that position; its embedding releases \
     (is_causal false), whose input is one pass of fewer tokens, are read";

/// Ministral 3's rotary parameters (`rope_parameters`, a text config of `ministral3`) as the rotary reader takes them, read as transformers reads them:
/// `llama_4_scaling_beta` is the queries' scale by position (1 below `original_max_position_embeddings`, past which no input of an embedding release
/// reaches: src/embed.rs holds an input to it), with the config's own `llama_4_scaling`, which says the same, read beside it; `apply_yarn_scaling`, which
/// SGLang reads as the yarn attention factor on or off, where that factor is 1 either way (`mscale` equal to `mscale_all_dim`), and refused where it is not;
/// the config's `rope_theta` beside the parameters' own, where they agree; `nemo_version`, the converter's.
fn ministral3_rope(k: &Keys, o: &Map<String, Value>) -> Result<Map<String, Value>> {
    let mut o = o.clone();
    let beta = o.remove("llama_4_scaling_beta").and_then(|v| v.as_f64()).unwrap_or(0.0);
    if let Some(l4) = k.raw("llama_4_scaling") {
        if l4.get("beta").and_then(Value::as_f64).is_some_and(|b| b != beta) {
            return err(format!("ministral3: llama_4_scaling {l4} beside rope_parameters' llama_4_scaling_beta {beta}"));
        }
    }
    if o.remove("apply_yarn_scaling").and_then(|v| v.as_bool()) == Some(false) && o.get("mscale") != o.get("mscale_all_dim") {
        return err("ministral3: apply_yarn_scaling false with mscale and mscale_all_dim apart: the readers differ on the yarn attention factor");
    }
    if let (Some(t), Some(p)) = (k.opt_f64("rope_theta")?, o.get("rope_theta").and_then(Value::as_f64)) {
        if t != p {
            return err(format!("ministral3: rope_theta {t} beside rope_parameters' {p}"));
        }
    }
    k.raw("nemo_version");
    Ok(o)
}

/// The model types of the families whose description is the whole of them (`support::Family::Layers`): each has a builder here whose blocks the dense
/// lowering takes, and nothing else of its own in the engine. A new family of that kind adds its builder and its model type to this list (a wrapper's
/// for a release in one: MiniMax M3's `minimax_m3_vl`, whose text model names none, Muse Glimmer's `muse_glimmer`, Cosmos3-Edge's `cosmos3_edge`,
/// whose checkpoint is the release's unified one, North's `cohere_compass`, Apertus 1.5's `apertus1p5`, and Granite Speech's, Granite Docling's and
/// Granite Vision's, `granite_speech`, `granite_docling` and `granite4_vision`, each text model the dense Granite layout's, and Unlimited OCR's
/// `unlimited_ocr`). Unlimited OCR's second release's type, `unlimited-ocr`, is the dense lowering's too, its DASH sparse attention with it
/// (`dynamic::picked::IdxDash`; every other lowering refuses it in DASH's name, `kinds::Dash::NOT_RUN`). Step5's two
/// types, `step5_vl` and `step5`, are the dense lowering's, its full layers' indexer over closed regions with them (`dynamic::picked::IdxRegions`).
pub const LAYERS: &[&str] = &[
    "domynedge",
    "embedding_gemma2",
    "embedding_gemma2_text",
    "modernbert",
    "granite",
    "granite_speech",
    "granite_docling",
    "granite4_vision",
    "granite_swa",
    "granitemoe_swa",
    "mellum",
    "aion_instruct",
    "lfm3",
    "lfm3_vl",
    "mimo_v2",
    "minimax_m3_vl",
    "muse_glimmer",
    "flint",
    "cosmos3_edge",
    "cosmos3_omni",
    "cohere2_moe",
    "cohere_compass",
    "kolibri1",
    "bienenelfe1",
    "apertus1p5",
    "apertus1p5_text",
    "ricursive",
    "beam",
    "nanbeige",
    "dory",
    "inkling_mm_model",
    "alpamayo2_edge",
    "alpamayo2_edge_robotics",
    "alpamayo2_super",
    "ergo",
    "unlimited_ocr",
    "unlimited-ocr",
    "step5_vl",
    "step5",
];

/// The description of the model whose `config.json` is `cfg`.
pub fn describe(cfg: &Value) -> Result<Described> {
    describe_config(&ModelConfig::from_value(cfg)?)
}

/// The description of the model whose `config.json` is `cfg`, for a checkpoint whose tensor names are `have` (`describe_config_in`).
pub fn describe_held(cfg: &Value, have: &BTreeSet<String>) -> Result<Described> {
    describe_config_in(&ModelConfig::from_value(cfg)?, Some(have))
}

/// Where a checkpoint holds a role's experts as one tensor of them all, [experts, rows, cols] (`held`: its description held to its index, `describe_held`),
/// and `named` (the same model's description from its config alone) names each expert's matrix a tensor (or its rows stacked: an expert's gate and up):
/// each such tensor's name, with the stacked tensor and its rows there (the stacked tensor seen as [experts rows, cols]), expert e's members its rows
/// `e rows..(e + 1) rows` in order, each as many as its own shape says. Every other role, and a checkpoint that holds a tensor an expert's matrix, adds
/// nothing. A shape the two descriptions do not agree on is refused.
pub fn stacked_rows(named: &Described, held: &Described) -> Result<BTreeMap<String, (String, usize, usize)>> {
    if named.blocks.len() != held.blocks.len() {
        return err(format!("{} blocks from the config, {} as the checkpoint holds them", named.blocks.len(), held.blocks.len()));
    }
    let shape = |d: &Described, n: &str| d.shapes.get(n).cloned().ok_or_else(|| Error(format!("the description has no shape for {n}")));
    let mut out = BTreeMap::new();
    // (the draft heads' blocks after the model's)
    let blocks = |d: &'_ Described| -> Vec<Vec<(String, Source)>> { d.blocks.iter().chain(d.mtp.iter().flat_map(|(b, _)| b)).cloned().collect() };
    for (b, (nr, hr)) in blocks(named).iter().zip(&blocks(held)).enumerate() {
        for (role, hs) in hr {
            let (Source::Tensor(t), Some((_, Source::Experts(each)))) = (hs, nr.iter().find(|(r, _)| r == role)) else { continue };
            let [n, rows, cols] = shape(held, t)?[..] else {
                return err(format!("block {b}: {t}: {:?}, where experts stacked are three-dimensional", shape(held, t)?));
            };
            if n != each.len() {
                return err(format!("block {b}: {t} holds {n} experts, where the config has {}", each.len()));
            }
            for (e, members) in each.iter().enumerate() {
                let mut at = e * rows;
                for m in members {
                    match shape(named, m)?[..] {
                        [r, c] if c == cols => {
                            out.insert(m.clone(), (t.clone(), at, at + r));
                            at += r;
                        }
                        ref s => return err(format!("block {b}: {m}: {s:?}, where rows of {t}'s {cols} columns are")),
                    }
                }
                if at != (e + 1) * rows {
                    return err(format!("block {b}: {t}: expert {e}'s matrices take {} of its {rows} rows", at - e * rows));
                }
            }
        }
    }
    Ok(out)
}

/// The description of a config.json parsed once.
pub fn describe_config(c: &ModelConfig) -> Result<Described> {
    describe_config_in(c, None)
}

/// `describe_config`, the last one kept on each thread: one plan asks for the same config's dozens of times, and only reads it.
pub(crate) fn described(c: &ModelConfig) -> Result<std::sync::Arc<Described>> {
    type Kept = Option<(ModelConfig, std::sync::Arc<Described>)>;
    thread_local! {
        static LAST: std::cell::RefCell<Kept> = const { std::cell::RefCell::new(None) };
    }
    if let Some(d) = LAST.with_borrow(|l| l.as_ref().filter(|(of, _)| of.same(c)).map(|(_, d)| d.clone())) {
        return Ok(d);
    }
    let d = std::sync::Arc::new(describe_config(c)?);
    LAST.set(Some((c.clone(), d.clone())));
    Ok(d)
}

/// The description of a config.json parsed once as a checkpoint that stacks each layer's experts holds it, where the layout has that form besides a tensor
/// an expert's matrix (the Qwen3.5 layout's: transformers' form, the one Qwen3.8-2.4T-A95B is released in); else the config's own.
pub fn describe_stacked(c: &ModelConfig) -> Result<Described> {
    let first = names::HF.layer(c.prefix(), 0);
    let experts = names::roles(part::QWEN_MOE_STACKED, &first, 0, |r| r == "experts_gate_up");
    // (its draft head there too, by the tensor that says so: `Described::holds_head`)
    let head = names::roles(part::QWEN_MTP, "mtp", 0, |r| r == "final_norm");
    let have: BTreeSet<String> = experts.iter().chain(&head).flat_map(|(_, s)| s.names()).collect();
    describe_config_in(c, Some(&have))
}

/// The description of a config.json parsed once, in the stored form of the checkpoint whose tensor names are `have` where its config does not say how it
/// stores them: the Qwen3.5 layout's routed experts are one tensor an expert's matrix (as its earlier releases are saved) unless the checkpoint holds each
/// layer's experts as two stacked tensors (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`: the form transformers keeps them in, and the one
/// Qwen3.8-2.4T-A95B is released in). With no `have`, the form the config alone gives. A draft head that the config counts and the
/// checkpoint does not hold (a release's text model saved without it) is left out: the model is described all the same.
pub fn describe_config_in(c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    // (a config of the text model alone whose checkpoint names it as its wrapper does: the names say so)
    let named = have.filter(|_| !c.nested && !c.wrapped).map(|h| c.clone().with_names(h.iter().map(String::as_str))).filter(|n| n.wrapped);
    let c = named.as_ref().unwrap_or(c);
    let mut d = described_as(c, have).or_else(|refusal| text_alone(c, have, refusal))?;
    if have.is_some_and(|h| d.own_head() && !d.holds_head(h)) {
        d.leave_heads();
    }
    Ok(d)
}

/// The text model of a config refused (`refusal`) for keys of its `vision_config` that no builder knows: a new release of a family says something new of its
/// vision part, and no key there says anything of the text model. It is described as a config without a vision part is, with those keys as why it reads no
/// images (`Described::blind`): an image read without them could be read wrongly. Any other refusal stands, as does this one where the family has no
/// description without its vision part.
fn text_alone(c: &ModelConfig, have: Option<&BTreeSet<String>>, refusal: Error) -> Result<Described> {
    let keys = keys_named(&refusal.msg);
    if !refusal.msg.starts_with("vision_config") || keys.is_empty() || !c.top.contains_key("vision_config") {
        return Err(refusal);
    }
    let mut text = c.clone();
    text.top.remove("vision_config");
    match described_as(&text, have) {
        Ok(mut d) if d.vision.is_none() && d.tower.is_none() => {
            d.blind = Some(format!("its config.json says {} of its vision part, which this engine does not know", keys.join(" and ")));
            Ok(d)
        }
        _ => Err(refusal),
    }
}

/// `describe_config_in`, by the config's type, its draft head as the config counts it.
fn described_as(c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    let (tc, prefix) = (&c.text, c.prefix());
    // (a block draft model released apart from the model it drafts for, whatever type its config names: refused by its class)
    if super::drafter::is_block_drafter(c) {
        return err(block_drafter_alone(&c.model_type, &c.arch));
    }
    // (the Kimi-K3 layout by its text model's, not the wrapper's release name: Kimi-K3's wrapper is `kimi_k3`, Kimi-K3.1's `kimi_k31`)
    if c.nested && c.text_type == "kimi_linear" {
        return kimi(c).and_then(|d| kimi_tower(d, c, have));
    }
    // (Ling by its text model's type, in the vision-language wrapper `bailing_moe_v3_vl` or alone)
    if c.text_type == "bailing_hybrid" {
        return ling(c).and_then(|d| if tower_held(have) { vl_tower(d, c, VlForm::Ling) } else { Ok(d) });
    }
    // (Mistral Large by its text model's type, in the vision-language wrapper `mistral_large4` or alone)
    if c.text_type == "mistral_large4_text" {
        return mistral_large4(c);
    }
    // (Ministral 3 inside Mistral 3's vision-language wrapper: its retrieval releases', which read both ways (Nemotron 3.5 Rerank's and Embed's), the text
    // model with its Pixtral tower, its score head left by name; one that writes text is refused as Ministral 3 alone is)
    if c.nested && c.text_type == "ministral3" {
        if c.model_type != "mistral3" {
            return err(format!("{}: Ministral 3 inside a wrapper other than Mistral 3's (mistral3) is not read", c.model_type));
        }
        let tied_top = c.top.get("tie_word_embeddings").and_then(|v| v.as_bool());
        // (the wrapper's base model saved alone, `Mistral3Model` with no head, as Nemotron 3.5 Embed is released: its names have no `model.` before them)
        let (prefix, at) = if c.arch == "Mistral3Model" { ("language_model.", "") } else { (prefix, "model.") };
        let d = llama_in(tc, prefix, "ministral3", tied_top, &names::MISTRAL3_RETRIEVAL)?;
        // (a copy that holds the text model alone, or a config that says nothing of the tower: the text model, its tower left by name)
        let patch = format!("{at}{}.patch_conv.weight", part::PIXTRAL_AT);
        let told = c.top.get("vision_config").and_then(Value::as_object).is_some_and(|v| !v.is_empty());
        return if told && have.is_none_or(|h| h.contains(&patch)) { pixtral_tower(d, c, PixtralNames::Hf(at)) } else { Ok(d) };
    }
    // (LLaDA2 by its architecture, the name the family's reader has for it)
    if c.arch == LLADA2 {
        return llada2(tc, c.top.get("tie_word_embeddings").and_then(|v| v.as_bool()), have);
    }
    match c.model_type.as_str() {
        "muse_spark" => return muse(c),
        "muse_glimmer" => return muse_glimmer(c),
        "deepseek_v4" => return deepseek_v4(tc),
        "deepseek_v41" => return deepseek_v41(c),
        "nemotron_h" | "nemotron_h_puzzle" => return nemotron_h(tc, &names::NEMOTRON, &c.model_type),
        // (Nemotron 3.5 Super-VL by its wrapper's type, its text model alone)
        "nemotron_h_omni" => return nemotron_omni(c),
        "ernie5_5_moe" => return ernie5_5(tc),
        "hy_v4_flash" => return hy4_flash(c),
        // (Hy4's first release, alone or under its vision-language wrapper: Flash's builder without Flash's parts, its indexer a key a token)
        "hy_v4" | "hy_v4_vl" => return hy4_flash(c),
        // (Cosmos3-Edge by its wrapper's type, its checkpoint the release's unified one: the text model's names have no prefix)
        "cosmos3_edge" => return cosmos3_edge(c).and_then(|d| cosmos_tower(d, &c.top, "model", have)),
        // (Cosmos3-Nano by its wrapper's type, its text model Qwen3-VL's in the release's unified checkpoint)
        // (Cosmos3-Nano's images by Qwen3-VL's tower, its tensors at the top of the names)
        "cosmos3_omni" => {
            let deep = VlForm::Deep(crate::runtime::kinds::QWEN_IMAGE_PLACE);
            return cosmos3_omni(c).and_then(|d| if held_at(have, "") { vl_tower_at(d, &c.top, &c.text, "", deep) } else { Ok(d) });
        }
        // (North by its wrapper's type, its text model Cohere2's: `cohere_compass_text`)
        "cohere_compass" => return cohere_compass(c),
        // (Apertus 1.5 by its wrapper's type, its text model's alone too)
        "apertus1p5" | "apertus1p5_text" => return apertus1p5(c),
        // (dots3.note by its wrapper's type, its text model's keys at the top as released, or its text model's alone)
        "dots3_note" | "dots3_note_text" => return dots3_note(c).and_then(|d| dots3_tower(d, c, have)),
        // (MiniCPM-V by its wrapper's type, its text model the Qwen3.5 layout's)
        m if MINICPM_V.contains(&m) => return minicpm_v(c, have),
        // (Alpamayo 2 by its policy's type, its text model its vision-language model's)
        // (Alpamayo 2's images by the tower of the vision-language model it wraps: Edge's Cosmos3-Edge's, Super's Qwen3-VL's)
        m if ALPAMAYO2.contains(&m) => {
            return alpamayo2(c).and_then(|d| match c.top.get("vlm_config").and_then(Value::as_object) {
                Some(vlm) if vlm.get("model_type").and_then(Value::as_str) == Some("cosmos3_edge") => cosmos_tower(d, vlm, "vlm.model", have),
                Some(vlm) if held_at(have, "vlm.model.visual") => {
                    vl_tower_at(d, vlm, &c.text, "vlm.model.visual", VlForm::Deep(crate::runtime::kinds::QWEN_IMAGE_PLACE))
                }
                _ => Ok(d),
            })
        }
        // (Granite Speech and Granite Docling by their wrappers' types, each text model the dense Granite layout's)
        "granite_speech" => return granite_speech(c),
        "granite_docling" => return granite_docling(c),
        // (Granite Vision by its wrapper's type, its text model the dense Granite layout's)
        "granite4_vision" => return granite4_vision(c),
        // (Unlimited OCR by its wrapper's type)
        "unlimited_ocr" => return unlimited_ocr(c).and_then(|d| unlimited_ocr_tower(d, c, have)),
        // (its second release's type: the same text layers, their attention DASH sparse attention)
        "unlimited-ocr" => return unlimited_ocr(c).and_then(|d| unlimited_ocr_tower(d, c, have)),
        // (LFM3-VL by its wrapper's type, its text model the LFM layout's)
        "lfm3_vl" => return lfm3_vl(c),
        // (Step5 by its wrapper's type or its text model's alone)
        "step5_vl" | "step5" => return step5(c).and_then(|d| step5_tower(d, c, have)),
        _ => {}
    }
    let mt = c.text_type.as_str();
    // (a multimodal config's tie flag can sit at the top)
    let tied_top = c.top.get("tie_word_embeddings").and_then(|v| v.as_bool());
    match mt {
        t if LLAMA.contains(&t) => llama(tc, prefix, mt, tied_top),
        "qwen3_5_text" | "qwen3_5_moe_text" | "qwen3_5" | "qwen3_5_moe" => qwen35(tc, prefix, mt, tied_top, have),
        // (Intern-S2-Mobius's text model: the same layout, its routed experts in banks beside the layers; its images through the Qwen-VL tower)
        "interns2_mobius_text" => qwen35(tc, prefix, mt, tied_top, have).and_then(|d| if tower_held(have) { with_tower(d, c) } else { Ok(d) }),
        "qwen4_exp_text" => qwen4x(tc, prefix, mt, tied_top, QxClass::Preview).and_then(|d| with_tower(d, c)),
        // (Qwen4, the release of the preview's layers: its own class's defaults and names, the same kinds and tower)
        "qwen4_moe_text" => match c.top.get("quantization_config").or(tc.get("quantization_config")) {
            // (its FP8 release: refused by the part no reader takes)
            Some(q) if !q.is_null() => err(format!("{mt}: {QWEN4_FP8_NOT_READ}")),
            _ => qwen4x(tc, prefix, mt, tied_top, QxClass::Release).and_then(|d| with_tower(d, c)),
        },
        "alice_ai" => alice_ai(tc, prefix, mt, tied_top),
        "gemma4_text" | "gemma4_unified_text" => gemma4(tc, prefix, mt, tied_top),
        // (EmbeddingGemma 2's text encoder: Gemma 4's layers read both ways, its per-layer inputs projection-only; the wrapper's base model saved alone,
        // `EmbeddingGemma2Model`, its text model's names under `language_model.`)
        "embedding_gemma2_text" => {
            let prefix = if c.arch == "EmbeddingGemma2Model" { "language_model." } else { prefix };
            gemma4_as(tc, prefix, mt, tied_top, G4Form::EmbeddingGemma2)
        }
        // (ModernBERT's encoder: alone, `ModernBertModel`, its names with no prefix, or under a head's class, `model.`)
        "modernbert" => modernbert(tc, if c.arch == "ModernBertModel" { "" } else { "model." }, mt),
        "domynedge" => domyn_edge(tc, prefix, mt, tied_top),
        "granite" => granite(tc, prefix, mt, tied_top),
        "granite_swa" => granite_swa(tc, prefix, mt, tied_top),
        "granitemoe_swa" => granitemoe_swa(tc, prefix, mt, tied_top),
        "ergo" => ergo(tc, prefix, mt, tied_top, c.top.get("quantization_config").or(tc.get("quantization_config"))),
        // (Granite Switch: refused by the part no layer kind holds, the control-token LoRA switch)
        "granite_switch" => err(format!("{mt}: {GRANITE_SWITCH_NOT_DESCRIBED}")),
        // (NeoMME: refused as what it is, an encoder that reads the tokens after a token as well as those before)
        "neomme" => err(format!("{mt}: {NEOMME_ENCODER_NOT_DESCRIBED}")),
        "ricursive" => ricursive(tc, prefix, mt, tied_top),
        "mellum" => layer_typed(tc, prefix, mt, tied_top, &MELLUM),
        "aion_instruct" => layer_typed(tc, prefix, mt, tied_top, &AION),
        "lfm3" => lfm3(tc, prefix, mt, tied_top, &names::LFM),
        "flint" => flint(tc, prefix, mt, tied_top),
        "cohere2_moe" => cohere2_moe(tc, prefix, mt, tied_top),
        // (Bienenelfe: Kolibri renamed by its maker, the same layers under the new model type and class, as Bienenelfe-Mini is published)
        "kolibri1" | "bienenelfe1" => kolibri1(tc, prefix, mt, tied_top, c.top.get("quantization_config").or(tc.get("quantization_config"))),
        "mimo_v2" => mimo_v2(tc, prefix, mt, tied_top, c.top.get("quantization_config").or(tc.get("quantization_config"))),
        "glm_moe_dsa" | "glm5_next_text" | "glm5_next" => {
            // (the tower where the checkpoint holds it, or where no checkpoint is said: a conversion of the text model alone, a GGUF's, reads text)
            let tower = have.is_none_or(|h| h.contains(&format!("{}.patch_embed.proj.weight", part::GLM_TOWER_AT)));
            glm(tc, prefix, mt, tied_top, c.top.get("quantization_config").or(tc.get("quantization_config"))).and_then(|d| {
                if tower {
                    glm_tower(d, c)
                } else {
                    Ok(d)
                }
            })
        }
        "axk2" => axk2(tc, prefix, mt, tied_top, c.top.get("quantization_config").or(tc.get("quantization_config"))),
        "beam" => beam(tc, prefix, mt, tied_top),
        "nanbeige" => nanbeige(tc, prefix, mt, tied_top),
        "dory" => dory(tc, mt, tied_top),
        // (Inkling by its text model's type where the config is its text model's alone; its release's names no text type, below)
        "inkling_text" => inkling(c),
        // (Inkling 2, by its wrapper's type or its text model's; its Mini size's looped layers with it)
        t if INKLING2.contains(&t) || INKLING2.contains(&c.model_type.as_str()) => inkling2(c).and_then(|d| inkling2_tower(d, c, have)),
        "" if c.nested && INKLING.contains(&c.model_type.as_str()) => inkling(c),
        // (a wrapper whose text model has no type of its own: the family is the wrapper's. MiniMax M3's is one)
        "" if c.nested && c.model_type == "minimax_m3_vl" => minimax_m3(c, have).and_then(|d| minimax_tower(d, c, have)),
        // (LongCat-Flash's configs name no model type: its architecture tells the family apart)
        "" if LONGCAT.contains(&c.arch.as_str()) => longcat_flash(c),
        "" if c.nested && !c.model_type.is_empty() => from_files(c, format!("model_type {} has no description builder yet", c.model_type)),
        "" => err("config.json names no model_type"),
        m => from_files(c, format!("model_type {m} has no description builder yet")),
    }
}

/// A config no builder takes (`why`): its description from its files where they were read and recognised (`generic`), else the refusal with what kept
/// them from being recognised.
fn from_files(c: &ModelConfig, why: String) -> Result<Described> {
    match c.files.as_deref() {
        Some(super::generic::FromFiles::Recognised(r)) => Ok(r.described.clone()),
        Some(super::generic::FromFiles::Refused(no)) => err(format!("{why}, and its files are not recognised without one: {}", no.join("; "))),
        None => err(why),
    }
}

fn common(k: &Keys, tied_top: Option<bool>) -> Result<(usize, usize, usize, f32, bool)> {
    let (d, layers, vocab) = (k.usize("hidden_size")?, k.usize("num_hidden_layers")?, k.usize("vocab_size")?);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-6) as f32;
    let tied = k.bool("tie_word_embeddings", tied_top.unwrap_or(false))?;
    Ok((d, layers, vocab, eps, tied))
}

/// The description, its blocks' roles and its own tensors named by `cv` (the text model's under `prefix`), once every key of `k` is read.
fn finish(k: &Keys, desc: ModelDesc, cv: &Convention, prefix: &str, blocks: Vec<Vec<(String, Source)>>, mtp_layers: usize) -> Result<Described> {
    k.finish()?;
    let tied = desc.head.tied;
    Ok(Described {
        desc,
        embed: cv.embed(prefix),
        final_norm: cv.final_norm(prefix),
        head: (!tied).then(|| cv.head(prefix)),
        blocks,
        extra: cv.extra(prefix),
        mtp_layers,
        scales: Default::default(),
        fp8_block: None,
        shapes: Default::default(),
        convention: cv.name,
        unread: cv.unread(),
        mtp: Vec::new(),
        vision: None,
        tower: None,
        audio: None,
        looped: None,
        steps: None,
        blind: None,
    })
}

/// The class of a plain dense type's config that is the release's own code and by its name does not read or give what the type's does: `architectures` names it,
/// the config's `auto_map` maps to it, and it says both ways (`Bi` before another word, `Bidir`, a masked language model or its training, `ForMaskedLM`,
/// `ForMNTP`) or a ranking of its own (`ForRanking`). No key of such a config says so. Most classes of a release's own code are the type's own model under
/// another name (a cut one, a quantized one, a draft model), which is why the name decides and not the `auto_map` alone.
fn own_class(tc: &Map<String, Value>) -> Option<&str> {
    let class = tc.get("architectures")?.as_array()?.first()?.as_str()?;
    let bi = class.match_indices("Bi").any(|(i, _)| class[i + 2..].starts_with(|c: char| c.is_ascii_uppercase()));
    if !bi && !["Bidir", "ForMaskedLM", "ForMNTP", "ForRanking"].iter().any(|w| class.contains(w)) {
        return None;
    }
    let mapped = tc.get("auto_map")?.as_object()?.values().filter_map(Value::as_str).any(|v| v.rsplit('.').next() == Some(class));
    mapped.then_some(class)
}

pub(crate) fn llama(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    llama_in(tc, prefix, mt, tied_top, &names::HF)
}

/// `llama`'s reading under the convention `cv` (Alpamayo 2 Super's vision-language model's: its text model Qwen3-VL's, `qwen3_vl_text`, which has
/// Qwen3's q and k norms).
fn llama_in(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, cv: &Convention) -> Result<Described> {
    llama_parts(tc, prefix, mt, tied_top, cv, part::ATTN)
}

/// `llama_in` with a layer's attention named by the table `attn` (its norm, q, k, v and o, their biases and the q and k norms): Hugging Face's
/// (`part::ATTN`), or diffusers' as Cosmos3-Nano's unified checkpoint has them (`part::COSMOS_QK_ATTN`).
fn llama_parts(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, cv: &Convention, attn: names::Roles) -> Result<Described> {
    let k = Keys::new(tc, mt);
    if let Some(class) = own_class(tc) {
        return err(format!(
            "{mt}: the release's class is {class}, code of its own (the config's auto_map), which is not run here: by its name it reads its input both ways or \
             ranks in a way of its own, and run as a plain {mt} model it would give other results than the release"
        ));
    }
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    // (Qwen3-VL's text model, Alpamayo 2 Super's: where the config says none, its class's head of 128 and base of 500,000, which its readers take)
    let qwen3_vl = mt == "qwen3_vl_text";
    let heads = k.usize("num_attention_heads")?;
    // (a key that is absent reads as the family's own config class does, which is what the reference engines run, their configs being read through
    // those classes: the key-value heads 32 in Qwen2's and Qwen3's and 8 in Mistral's, the heads' own count where the key is null and in Llama's;
    // a head of 128 in Qwen3's, hidden / heads in the others)
    let kv = match (k.opt_usize("num_key_value_heads")?, mt) {
        (Some(n), _) => n,
        (None, "qwen2" | "qwen3") if !tc.contains_key("num_key_value_heads") => 32,
        (None, "mistral") if !tc.contains_key("num_key_value_heads") => 8,
        (None, _) => heads,
    };
    let hd = match k.opt_usize("head_dim")? {
        Some(n) => n,
        None if mt == "qwen3" && !tc.contains_key("head_dim") => 128,
        None if qwen3_vl => 128,
        None => d / heads,
    };
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let rp = match k.raw("rope_parameters") {
        Some(Value::Object(o)) if mt == "ministral3" => rope(&ministral3_rope(&k, o)?, hd, max_pos, &format!("{mt} rope_parameters"))?,
        Some(Value::Object(o)) => rope(o, hd, max_pos, &format!("{mt} rope_parameters"))?,
        _ => legacy_rope_or(&k, hd, max_pos, if qwen3_vl { 500_000.0 } else { 10_000.0 })?,
    };
    // (`is_causal: false`, an embedding release's whose every token reads the tokens after it too, as transformers' masks read the config: the layers
    // are the same, and the embedding path runs them so (src/embed.rs `Spec::both_ways`); a model that writes text reads its tokens in order)
    let causal = k.bool("is_causal", true)?;
    if mt == "ministral3" && causal {
        return err(format!("{mt}: {MINISTRAL3_TEXT_NOT_READ}"));
    }
    // (an embedding release's pooling, which its embedding path reads: src/embed.rs)
    k.raw("pooling");
    let bias = k.bool("attention_bias", mt == "qwen2")?;
    // (Qwen2's attention has a bias on q, k and v and none on o. In Llama's, Mistral's and Qwen3's classes `attention_bias` puts one on the output
    // product too, `o_proj.bias`: the role `o_bias`, named below beside the output product, so that a checkpoint's is read and not left)
    let o_bias = bias && mt != "qwen2";
    k.expect("mlp_bias", &Value::Bool(false))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let inter = k.usize("intermediate_size")?;
    // sliding windows: Mistral's `sliding_window` for every layer; Qwen2's past `max_window_layers` when `use_sliding_window`
    let window = k.opt_usize("sliding_window")?;
    let qwen_sliding = k.bool("use_sliding_window", mt == "mistral")?;
    let qwen = matches!(mt, "qwen2" | "qwen3" | "qwen3_vl_text");
    // (Qwen's classes drop the window where `use_sliding_window` is false, whatever `layer_types` says: no layer is windowed then)
    let window = if qwen && !qwen_sliding { None } else { window };
    // (a window key left out is refused, not defaulted: the readers differ. transformers' classes read an absent `sliding_window` as 4096 and an
    // absent `max_window_layers` as 28; vLLM runs Mistral with no window at all and stops on a Qwen whose layers differ in type. A null
    // `sliding_window` is no window in every one of them)
    if window.is_none() && !tc.contains_key("sliding_window") && (mt == "mistral" || (qwen && qwen_sliding)) {
        return err(format!(
            "{mt}: no sliding_window: its config class reads an absent one as a window of 4096 and other readers as none; say null for no window"
        ));
    }
    let listed = k.raw("layer_types").is_some();
    let max_window_layers = match k.opt_usize("max_window_layers")? {
        Some(n) => n,
        None if qwen && qwen_sliding && window.is_some() && !listed => {
            return err(format!("{mt}: use_sliding_window with no max_window_layers and no layer_types: which layers are windowed is not said"));
        }
        None => 0,
    };
    let layer_types: Option<Vec<String>> =
        k.raw("layer_types").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect());
    let qk_norm = mt == "qwen3" || mt == "qwen3_vl_text";
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    for l in 0..layers {
        let sliding = match &layer_types {
            Some(lt) => lt.get(l).map(|s| s == "sliding_attention").unwrap_or(false),
            None => qwen_sliding && window.is_some() && (mt == "mistral" || l >= max_window_layers),
        };
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: if sliding { window } else { None },
            sinks: false,
            rope: Some(rp.clone()),
            q_norm: qk_norm.then(|| Norm::rms(eps)),
            k_norm: qk_norm.then(|| Norm::rms(eps)),
            v_norm: None,
            gate: None,
            softcap: None,
            bias,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = cv.layer(prefix, l);
        let (mut ar, fr) = (
            names::roles(attn, &p, 0, |r| (bias || !r.ends_with("_bias")) && (qk_norm || !matches!(r, "q_norm" | "k_norm"))),
            names::roles(part::MLP, &p, 0, all),
        );
        if o_bias {
            // (the output product's bias under its product's own name: `X.weight`'s is `X.bias`)
            let at = ar.iter().position(|(r, _)| r == "o").ok_or_else(|| Error(format!("{mt}: an attention with no output product")))?;
            let Source::Tensor(w) = &ar[at].1 else { return err(format!("{mt}: an output product that is not one tensor, with a bias")) };
            let b = w.strip_suffix(".weight").map(|x| format!("{x}.bias")).ok_or_else(|| Error(format!("{mt}: {w} with a bias")))?;
            ar.insert(at + 1, ("o_bias".to_string(), Source::Tensor(b)));
        }
        // (the shapes: each matrix [rows, columns] as the heads and widths make it, each norm and bias its width)
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("q_bias", vec![q]),
                ("k", vec![kvw, d]),
                ("k_bias", vec![kvw]),
                ("v", vec![kvw, d]),
                ("v_bias", vec![kvw]),
                ("o", vec![d, q]),
                ("o_bias", vec![d]),
                ("q_norm", vec![hd]),
                ("k_norm", vec![hd]),
            ],
        );
        shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: None, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rp),
    };
    let mut out = finish(&k, desc, cv, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// Nanbeige (`nanbeige`, NanbeigeForCausalLM; Nanbeige4.2): a Llama decoder whose whole layer stack runs `num_loops` times over the same weights
/// (`kinds::Looped`, K4). A layer is `llama`'s: an attention and a gated SiLU MLP, each after an RMS norm, a plain add; the plain rotary over heads of
/// `head_dim` whatever the hidden width (Nanbeige4.2's 48 heads of 128 are twice its 3,072) with grouped keys; no bias. The Llama keys are read by
/// `llama`, with the release's configuration class's values for the ones a config leaves unsaid. Of its own:
///  - `num_loops` (unsaid: 2): the passes over the layers. Each pass's attention has keys and values of its own; 1 is a model with no loop;
///  - `skip_loop_final_norm` (unsaid: false): unless it is set, the hidden state goes through the model's final norm after every pass
///    (`Between::FinalNorm`: the last pass's is the final norm before the head); set, the one norm follows the last pass alone (`Between::AsIs`);
///  - `loop_loss_weights`: training's, a loss a pass. Where a checkpoint lists them they must be one fewer than the passes: one reader of the family
///    counts its passes from them and the others from `num_loops`, so a config in which the two differ is another model to each, and is refused;
///  - `loop_share_kv`, `enable_double_loop_split`, `enable_depth_attention`: forms of the class with no tensors of their own that no release sets;
///    true is refused by name;
///  - `kv_channels`, which a release writes and no reader takes: held to the head's width, which it restates;
///  - `embd_pdrop`, `resid_pdrop` (Nanbeige4.3's): training's dropout, which no reader takes (not SGLang's class, mlx-lm's, llama.cpp's converter or the
///    release's own code): set aside, a probability from 0 to 1;
///  - the parts the 4.2 class's own code builds where its config turns them on (`NANBEIGE_OFF`, the first-party FP8 release's config writes them all,
///    each off), which no reference engine reads: each must be off as released, and is refused by name where it is on; the settings of a part that is
///    off (`NANBEIGE_SETTINGS`) are set aside, a value each;
///  - `quantization_config`: FP8 E4M3 in square blocks (`fp8`, the 4.3 FP8 release's: every product but the modules of `modules_to_not_convert`, its
///    scales `X.weight_scale_inv`, as `Fp8` reads every family's). Any other stored form is refused by name (`nanbeige_quant`).
fn nanbeige(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    use crate::runtime::kinds::{Between, Looped};
    const OWN: [&str; 10] = [
        "num_loops",
        "skip_loop_final_norm",
        "loop_loss_weights",
        "loop_share_kv",
        "enable_double_loop_split",
        "enable_depth_attention",
        "kv_channels",
        "embd_pdrop",
        "resid_pdrop",
        "quantization_config",
    ];
    let k = Keys::new(tc, mt);
    for key in ["embd_pdrop", "resid_pdrop"] {
        if let Some(p) = k.opt_f64(key)? {
            if !(0.0..=1.0).contains(&p) {
                return err(format!("{mt}: {key} = {p}, where a dropout is a probability from 0 to 1"));
            }
        }
    }
    for (key, off) in NANBEIGE_OFF {
        match tc.get(*key) {
            None | Some(Value::Null) => {}
            // (the layers the n-gram embeddings are fused into: none, as an empty list)
            Some(v) if v == off || (*key == "insert_ngram_layer_idx" && v.as_array().is_some_and(Vec::is_empty)) => {}
            Some(v) => return err(format!("{mt}: {key} = {v}: {}, which no reader of the family but the release's own code builds", nanbeige_part(key))),
        }
    }
    for key in NANBEIGE_SETTINGS {
        if tc.get(*key).is_some_and(|v| v.is_array() || v.is_object()) {
            return err(format!("{mt}: {key} = {}, where a setting of {} is one value", tc[*key], nanbeige_part(key)));
        }
    }
    let quant = nanbeige_quant(tc.get("quantization_config"), mt)?;
    // (must be said: the family's readers default it to 2 and to 1)
    let passes = k.usize("num_loops")?;
    if passes == 0 {
        return err(format!("{mt}: num_loops = 0, where the layers run once or more"));
    }
    let skip = k.bool("skip_loop_final_norm", false)?;
    if let Some(w) = k.raw("loop_loss_weights") {
        let n = w.as_array().map(Vec::len).ok_or_else(|| Error(format!("{mt}: loop_loss_weights is not a list")))?;
        if n != 0 && n + 1 != passes {
            return err(format!("{mt}: {n} loop_loss_weights beside num_loops = {passes}, where a loss a pass after the first is {} of them", passes - 1));
        }
    }
    for key in ["loop_share_kv", "enable_double_loop_split", "enable_depth_attention"] {
        k.expect(key, &Value::Bool(false))?;
    }
    k.expect("hidden_act", &Value::from("silu"))?;
    // (what the family's readers disagree on is not guessed: the rotary's base where the config says none (50,000 and 10,000), and a bias on the
    // attention's products, which one reader builds and another never does)
    if tc.get("rope_theta").is_none_or(Value::is_null) && tc.get("rope_parameters").is_none_or(Value::is_null) {
        return err(format!("{mt}: no rope_theta, where the family's readers take a base of 50,000 and of 10,000"));
    }
    if tc.get("attention_bias").and_then(Value::as_bool) == Some(true) {
        return err(format!("{mt}: attention_bias = true, which one reader of the family builds and another does not"));
    }
    // (the Llama keys, the class's values where the config says none)
    let mut plain = tc.clone();
    OWN.iter().chain(NANBEIGE_OFF.iter().map(|(key, _)| key)).chain(NANBEIGE_SETTINGS).for_each(|key| {
        plain.remove(*key);
    });
    for (key, v) in [
        ("vocab_size", Value::from(166_144)),
        ("hidden_size", Value::from(3072)),
        ("intermediate_size", Value::from(10_752)),
        ("num_hidden_layers", Value::from(22)),
        ("num_attention_heads", Value::from(48)),
        ("max_position_embeddings", Value::from(4096)),
        ("rms_norm_eps", Value::from(1e-5)),
    ] {
        if plain.get(key).is_none_or(Value::is_null) {
            plain.insert(key.to_string(), v);
        }
    }
    let mut out = llama(&plain, prefix, mt, tied_top)?;
    let hd = out.desc.blocks.iter().find_map(|b| match &b.body {
        Body::Mixer(Mixer::Attention(a)) => Some(a.head_dim),
        _ => None,
    });
    if let (Some(c), Some(hd)) = (k.opt_usize("kv_channels")?, hd) {
        if c != hd {
            return err(format!("{mt}: kv_channels = {c} beside heads of {hd}: no reader of the family takes it, and it is read here as the head's width"));
        }
    }
    if passes > 1 && !out.desc.blocks.is_empty() {
        out.looped = Some(Looped::whole(out.desc.blocks.len(), passes, if skip { Between::AsIs } else { Between::FinalNorm }));
    }
    // (the stored formats: each product FP8 with its block scales beside it, but the modules the config leaves in bf16)
    if let Some(f) = &quant {
        for (role, src) in out.blocks.iter().flatten() {
            if let Source::Tensor(w) = src {
                if ["q", "k", "v", "o", "gate", "up", "down"].contains(&role.as_str()) && f.holds(w) {
                    out.scales.insert(w.clone(), format!("{w}_scale_inv"));
                }
            }
        }
        out.fp8_block = Some(f.block);
    }
    Ok(out)
}

/// The parts of Nanbeige's 4.2 class that its own code builds where its config turns them on, each key with the value it has when the part is off (null:
/// absent, and an empty list). No reference engine reads them: SGLang's class, mlx-lm's arguments and llama.cpp's converter know none of them, and the
/// release's config (Nanbeige4.2-3B-FP8's) writes each one off. A part is the class's: n-gram embeddings (built only where `emb_neighbor_num`,
/// `emb_split_num` and `ngram_vocab_size_ratio` are all said) and their fusion into the layers, hyper-connections (`enable_hyper_connection`, under which
/// mHC and its identity forms are), the queries' and keys' norms (`qk_layernorm`), and the middle run of the double-loop split.
pub(crate) const NANBEIGE_OFF: &[(&str, Value)] = &[
    ("emb_neighbor_num", Value::Null),
    ("emb_split_num", Value::Null),
    ("ngram_vocab_size_ratio", Value::Null),
    ("insert_ngram_layer_idx", Value::Null),
    ("ngram_insert_all_layers", Value::Bool(false)),
    ("enable_hyper_connection", Value::Bool(false)),
    ("enable_mhc", Value::Bool(false)),
    ("enable_h_res_identity", Value::Bool(false)),
    ("mhc_identity_nohresparam", Value::Bool(false)),
    ("mhc_diff_for_loop", Value::Bool(false)),
    ("mhc_double_stream_position_for_loop", Value::Null),
    ("qk_layernorm", Value::Bool(false)),
    ("loop_middle_layers", Value::Null),
];

/// The settings of the parts of `NANBEIGE_OFF`, which the release's code reads only where the part is on: set aside, as it sets them aside.
const NANBEIGE_SETTINGS: &[&str] = &[
    "ngram_mod_force_prime",
    "ngram_embedding_hidden_size",
    "ngram_fused_mode",
    "emb_tp_num",
    "ngram_compressed_tokenizer",
    "skip_ngram_for_input",
    "ngram_layer_downproject_size",
    "num_residual_streams",
    "mhc_sinkhorn_iterations",
    "mhc_init_gating_factor",
    "depth_attention_stride",
    "depth_attention_recent_window",
    "depth_attention_static_anchor_once",
];

/// The part of Nanbeige's 4.2 class a key of `NANBEIGE_OFF` or `NANBEIGE_SETTINGS` turns on or sets.
fn nanbeige_part(key: &str) -> &'static str {
    match key {
        "insert_ngram_layer_idx" | "ngram_insert_all_layers" | "ngram_layer_downproject_size" => "the n-gram embeddings' fusion into the layers",
        k if k.starts_with("emb_") || k.contains("ngram") => "n-gram embeddings beside the token embedding",
        k if k.starts_with("depth_attention") => "depth attention (a layer's keys and values reading an earlier layer's)",
        "qk_layernorm" => "an RMS norm a head on the queries and the keys",
        "loop_middle_layers" => "the middle run of the double-loop split",
        _ => "hyper-connections (residual streams mixed by learned weights, mHC)",
    }
}

/// A Nanbeige release's stored form (`quantization_config`): FP8 E4M3 in square blocks, as `Fp8` reads every family's, or none. Each other form is
/// refused by its name: SGLang's `w8a8_int8` (int8 weights with a scale a row, the 4.3 INT8 release's), compressed-tensors' (the 4.2 FP8 release's FP8
/// with a scale a channel, the 4.3 INT4 release's packed integers: what `quantized` decodes before a description is made, a form it takes).
fn nanbeige_quant(q: Option<&Value>, mt: &str) -> Result<Option<Fp8>> {
    let Some(o) = q.and_then(Value::as_object) else { return Ok(None) };
    match o.get("quant_method").and_then(Value::as_str) {
        Some("fp8") => Fp8::parse(q, mt),
        Some("w8a8_int8") => err(format!(
            "{mt}: quantization_config w8a8_int8 (int8 weights with a scale a row, int8 activations a token), which the engine does not decode: its \
             bf16 release runs"
        )),
        Some("compressed-tensors") => err(format!(
            "{mt}: quantization_config compressed-tensors ({}), which the description does not read: the engine decodes the integer forms it takes \
             before the description is made, and its bf16 release runs",
            o.get("format").and_then(Value::as_str).unwrap_or("no format")
        )),
        m => err(format!("{mt}: quantization_config of quant_method {}, which the description does not read: its bf16 release runs", m.unwrap_or("none"))),
    }
}

/// Nemotron-Labs Dory (`dory`, DoryForCausalLM; NVIDIA-Nemotron-Labs-Dory1.0): a decoder on the normalized GPT design (nGPT: hidden states held on
/// the unit sphere) whose middle layers run more than once, read as transformers' `dory` and vLLM's read the release's config. A layer of the checkpoint is
/// a block (`layer_types` names each: "sliding_attention" or "full_attention", then "mlp", in turn; `num_hidden_layers` and the `n_*_layers` count
/// blocks, as released), its body under `mixer.`:
///  - every norm is a weightless L2 norm, x / sqrt(sum x^2 + 1e-6): a block's before its body and after it, the queries' and the keys' a head, the
///    attention's whole output before its product, the MLP's activated product before `down`, and the final one;
///  - the residual (`Residual::Lerp`): the residual normed, then moved toward the block's normed output at |rate s| a channel, rate the block's
///    `attn_alpha` or `mlp_alpha`, s `ngpt_alpha_init / initializer_range`;
///  - the attention: `num_attention_heads` query heads over `num_key_value_heads` of `head_dim` (256 where unsaid), the plain rotary of the block's type
///    (`rope_parameters` by type, the whole head: a `partial_rotary_factor` of 1 or none, which one reader takes and the other does not), a window of
///    `sliding_window` (1024 where unsaid) on sliding blocks; after the rotary each query channel times (sqk sqrt(head_dim) / initializer_range)^2
///    (`Attn::q_chan`); the scores times head_dim^-0.5; the output gated a channel by sigmoid(g (s_gate hidden^0.25 / initializer_range)^2), g its own
///    product `g_proj` (`Attn::gate_scale`), then normed whole before `o_proj` (`Attn::o_norm`);
///  - the MLP: the gate's and the up's sums times suv_gate and suv_up times sqrt(hidden) a channel (`Mlp::scales`), SiLU(gate) up normed before `down`;
///  - the head its own matrix (a tied one is refused: no reader ties it), the logits times `logit_scale / initializer_range` a vocabulary entry
///    (`Head::vocab_scale`);
///  - depth: the blocks `n_input_layers` .. `n_input_layers + n_recurrent_layers` (the rest, where `n_recurrent_layers` is unsaid) run `n_recurrent_loops`
///    times (`kinds::Looped`), every pass from the final norm of the residual plus that of the residual the run was entered with
///    (`Between::FinalNormPlusEntry`); keys and values a pass (`recurrent_kv_cache_mode` "per_loop"; "last_loop", the earlier passes reading the last
///    one's, is `PassCache::Last`, which nothing runs yet). The run is whole layers: an even number of blocks before it and in it.
/// The keys the two readers default differently are required: `initializer_range` (0.0177 and 0.02), `n_input_layers` and `n_output_layers` (8 layers
/// and 0 blocks), `n_recurrent_loops` (2 and 1), `layer_types` and `rope_parameters` (each reader makes its own). `attention_output_gate_logit_scale_init`,
/// which vLLM reads in the place of sqrt(hidden) and transformers does not, is held to null.
fn dory(tc: &Map<String, Value>, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    use crate::runtime::kinds::{Between, Looped, PassCache};
    let k = Keys::new(tc, mt);
    let (d, n, vocab, _, tied) = common(&k, tied_top)?;
    if tied {
        return err(format!("{mt}: a head tied to the embedding beside its logits' scale a vocabulary entry: no reader of the family ties it"));
    }
    let (heads, kv) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?);
    let hd = k.opt_usize("head_dim")?.unwrap_or(256);
    if kv == 0 || heads % kv != 0 {
        return err(format!("{mt}: {heads} query heads over {kv} key-value heads: not a whole number of query heads a key-value head"));
    }
    let inter = k.usize("intermediate_size")?;
    k.expect("hidden_act", &Value::from("silu"))?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("mlp_bias", &Value::Bool(false))?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let init = k
        .opt_f64("initializer_range")?
        .ok_or_else(|| Error(format!("{mt}: no initializer_range, which scales the learned rates and its readers default differently (0.0177 and 0.02)")))?;
    if !(init > 0.0 && init.is_finite()) {
        return err(format!("{mt}: initializer_range = {init}, where the learned scales are divided by it"));
    }
    let alpha = k.opt_f64("ngpt_alpha_init")?.unwrap_or(0.05);
    if let Some(g0) = k.opt_f64("attention_output_gate_logit_scale_init")? {
        return err(format!(
            "{mt}: attention_output_gate_logit_scale_init = {g0}, which one reader of the family takes in the place of sqrt(hidden) and the other does not"
        ));
    }
    // (the depth's sections, in blocks; the keys whose readers' defaults differ are required)
    let need = |key: &str| k.opt_usize(key)?.ok_or_else(|| Error(format!("{mt}: no {key}, which the family's readers default differently")));
    let (n_in, n_out, passes) = (need("n_input_layers")?, need("n_output_layers")?, need("n_recurrent_loops")?);
    let n_rec = match k.opt_usize("n_recurrent_layers")? {
        Some(r) => r,
        None => n.checked_sub(n_in + n_out).ok_or_else(|| Error(format!("{mt}: n_input_layers {n_in} and n_output_layers {n_out} of {n} blocks")))?,
    };
    if n_in + n_rec + n_out != n || passes == 0 || n % 2 != 0 || n_in % 2 != 0 || n_rec % 2 != 0 {
        return err(format!(
            "{mt}: blocks {n_in} + {n_rec} + {n_out} of num_hidden_layers {n}, run {passes} times: the three sections are the blocks, each of whole layers (an \
             attention's block and an MLP's), the recurrent one run once or more"
        ));
    }
    let cache = match k.str("recurrent_kv_cache_mode")?.unwrap_or("per_loop") {
        "per_loop" => PassCache::Own,
        "last_loop" => PassCache::Last,
        m => return err(format!("{mt}: recurrent_kv_cache_mode {m} is not per_loop or last_loop")),
    };
    let types = per_layer(&k, "layer_types", n)?;
    let mut sliding = Vec::with_capacity(n / 2);
    for (i, t) in types.iter().enumerate() {
        match (i % 2, t.as_str()) {
            (0, Some("sliding_attention")) => sliding.push(true),
            (0, Some("full_attention")) => sliding.push(false),
            (1, Some("mlp")) => {}
            _ => {
                return err(format!(
                    "{mt}: layer_types[{i}] = {t}, where the blocks are an attention (sliding_attention or full_attention), then an mlp, in turn"
                ))
            }
        }
    }
    let window = k.opt_usize("sliding_window")?.unwrap_or(1024);
    if sliding.iter().any(|s| *s) && window == 0 {
        return err(format!("{mt}: sliding_window = 0, where layer_types names sliding blocks"));
    }
    // (a block type's rotary: the plain one over the whole head, its theta the type's)
    let rope_of = |ty: &str| -> Result<Rope> {
        let Some(Value::Object(o)) = k.raw("rope_parameters") else {
            return err(format!("{mt}: no rope_parameters by layer type, which each reader of the family makes otherwise"));
        };
        not_understood(&format!("{mt} rope_parameters"), o.keys().filter(|x| !["sliding_attention", "full_attention"].contains(&x.as_str())))?;
        let Some(Value::Object(p)) = o.get(ty) else { return err(format!("{mt}: rope_parameters.{ty} is not a rotary's parameters")) };
        if p.get("partial_rotary_factor").and_then(Value::as_f64).is_some_and(|f| f != 1.0) {
            return err(format!("{mt}: rope_parameters.{ty}: a partial rotary, which one reader of the family takes and the other does not"));
        }
        let r = rope(p, hd, max_pos, &format!("{mt} rope_parameters.{ty}"))?;
        if r.not_plain().is_some() {
            return err(format!("{mt}: rope_parameters.{ty}: {:?}, where the family's rotary is the plain one", r.scaling));
        }
        Ok(r)
    };
    let (rope_sliding, rope_full) = (
        sliding.iter().any(|s| *s).then(|| rope_of("sliding_attention")).transpose()?,
        sliding.iter().any(|s| !*s).then(|| rope_of("full_attention")).transpose()?,
    );
    let l2 = Norm { kind: NormKind::L2, weight: NormWeight::None, eps: 1e-6, rounding: Rounding::F32 };
    let residual = Residual::Lerp { scale: (alpha / init) as f32 };
    let (q, kvw) = (heads * hd, kv * hd);
    let (mut blocks, mut roles, mut shapes) = (Vec::with_capacity(n), Vec::with_capacity(n), BTreeMap::new());
    for (l, &sl) in sliding.iter().enumerate() {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: sl.then_some(window),
            sinks: false,
            rope: if sl { rope_sliding.clone() } else { rope_full.clone() },
            q_norm: Some(l2),
            k_norm: Some(l2),
            v_norm: None,
            gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: None }),
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: Some(((hd as f64).sqrt() / init) as f32),
            gate_scale: Some(((d as f64).powf(0.25) / init) as f32),
            o_norm: Some(l2),
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let (ar, fr) =
            (names::roles(part::DORY_ATTN, &names::DORY.layer("", 2 * l), 0, all), names::roles(part::DORY_MLP, &names::DORY.layer("", 2 * l + 1), 0, all));
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("o", vec![d, q]),
                ("g", vec![q, d]),
                ("q_chan", vec![q]),
                ("g_scale", vec![q]),
                ("rate", vec![d]),
            ],
        );
        shape_roles(
            &mut shapes,
            &fr,
            &[
                ("gate", vec![inter, d]),
                ("up", vec![inter, d]),
                ("down", vec![d, inter]),
                ("gate_scale", vec![inter]),
                ("up_scale", vec![inter]),
                ("rate", vec![d]),
            ],
        );
        let mlp = Mlp { scales: Some((d as f64).sqrt() as f32), norm: Some(l2), ..Mlp::gated(Act::Silu) };
        blocks.push(Block { norm_in: l2, body: Body::Mixer(Mixer::Attention(a)), norm_out: Some(l2), residual: residual.clone() });
        blocks.push(Block { norm_in: l2, body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: Some(l2), residual: residual.clone() });
        roles.extend([ar, fr]);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: l2,
        // (the product's bf16 output, then each logit times its entry's scale in fp32)
        head: Head {
            tied: false,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::None,
            rounding: Rounding::Once,
            correction: false,
            vocab_scale: Some((1.0 / init) as f32),
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: rope_sliding.or(rope_full),
    };
    let mut out = finish(&k, desc, &names::DORY, "", roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    shapes.extend(out.extra.iter().flat_map(|(_, s)| s.names()).map(|nm| (nm, vec![vocab])));
    out.shapes = shapes;
    if passes > 1 && n_rec > 0 {
        out.looped = Some(Looped { blocks: (n_in, n_in + n_rec), passes, between: Between::FinalNormPlusEntry, cache });
    }
    Ok(out)
}

/// The architectures of the LongCat-Flash family, whose configs name no model type (each told apart by its architecture, as its readers do): Flash (the
/// latent attention and the shortcut-connected experts, `longcat_flash`), Flash-Lite (the same with a hashed n-gram embedding beside the word one) and
/// Flash-Lite-Sparse (Flash-Lite with an indexer of its own on each layer's first attention, its keys `oe_*`).
pub const LONGCAT: &[&str] = &["LongcatFlashForCausalLM", "LongcatFlashNgramForCausalLM", "LongcatCausalLM"];

/// The refusal of LongCat-Flash-Lite-Sparse (`LongcatCausalLM`): Flash-Lite's layers and n-gram embedding (which the kinds hold, `kinds::NgramMean`) with
/// an indexer on each layer's first attention that none of the family's readers computes: unsloth's reader runs every key and keeps the indexer's tensors
/// to load and save, SGLang's loads the checkpoint as Flash's with no indexer, vLLM has no reader of it. What the indexer keeps past `index_topk` keys is
/// then written nowhere the description could be held to.
///
/// It is not Step5's sparse attention (`kinds::IndexForm::Regions`: regions of positions summed under gates of their own, `index_q`, `index_k`, `index_z`
/// and `index_w`). Its tensors are those of a key a token (`IndexForm::Gated` with `Indexer::block` 1, GLM-5.3's and Kimi-K3.1's on the latent attention):
/// `wq_b` of the query latent, `wk` normed by `k_norm` (`index_k_norm_type` rms), `weights_proj` a head. What no kind holds is the choice its config adds
/// beside the `index_topk` best: `index_local_tokens` (1,024) and `index_init_tokens` (16) kept whatever they score, `cli_factor` (2) and `dsa_mtp_cli`,
/// and where its rotary turns (`indexer_rope_interleave`), which no published code computes.
pub const LONGCAT_SPARSE_NOT_DESCRIBED: &str =
    "LongCat-Flash-Lite-Sparse's layers, whose indexer no reader computes: an indexer on each layer's first latent attention \
     (`self_attn.0.indexer`: `index_n_heads` heads of `index_head_dim`, the `index_topk` best keys kept beside `index_local_tokens` recent and \
     `index_init_tokens` first ones, `cli_factor`), which the family's readers load and never run (they attend to every key), so the keys it keeps \
     are written in no reader. Missing: a layer kind for that choice of keys (the indexer's own products are a kind the engine has), and a reader \
     that computes it to hold one to";

/// LongCat-Flash (`LongcatFlashForCausalLM`; LongCat-Flash-Chat), read as transformers' `longcat_flash` and vLLM's and SGLang's readers read the release's
/// config. A layer of the checkpoint (`num_layers` of them) is five blocks, in the order they add to the residual:
///  - a latent attention (`self_attn.0`) after the RMS norm `input_layernorm.0`; then a gated SiLU MLP of `ffn_hidden_size` (`mlps.0`) after
///    `post_attention_layernorm.0`; the second latent attention and MLP the same under `.1`; each a plain add;
///  - last, the shortcut-connected experts: on the normed input of the layer's first MLP (`Moe::input_of`), added after its second MLP;
///    `n_routed_experts` gated SiLU experts of `expert_ffn_hidden_size` and `zero_expert_num` experts that are the identity (`Moe::zero_experts`, the
///    "identity" `zero_expert_type`), one softmax over the router's fp32 logits of them all, the `moe_topk` best of the scores plus the choice bias
///    chosen, each weighed by its score unnormalized times `routed_scaling_factor` (6 where unsaid), an identity expert's weight times the input (as
///    transformers and vLLM weigh it; one SGLang path leaves that weight unscaled).
///  - the latent attention: `num_attention_heads` heads, the query latent of `q_lora_rank` and the key-value latent of `kv_lora_rank`, both normed by an
///    RMS norm at `rms_norm_eps` (as vLLM and SGLang norm them; transformers' at 1e-6) and scaled by sqrt(hidden / rank) (`Mla::lora_scales`;
///    `mla_scale_q_lora` and `mla_scale_kv_lora`, which transformers takes as true whatever they say: false is refused), the rotary on `qk_rope_head_dim`
///    channels in interleaved pairs at `rope_theta` (yarn where `rope_scaling` says, the scores' factor times its mscale squared).
/// Every norm is the release's RMS norm (the normed value cast to bf16, then times the weight: `Rounding::Twice`), and the head's logits are its bf16
/// product's. The head is its own matrix unless the config ties it; `model.mtp.` (a draft layer) is not read. Flash-Lite
/// (`LongcatFlashNgramForCausalLM`) is the same layers after a hashed n-gram embedding averaged with the word embedding (`Embed::ngram`,
/// `kinds::NgramMean`: `ngram_vocab_size_ratio`, `emb_neighbor_num`, `emb_split_num`; its tables `ngram_embeddings.embedders.{i}` and their projections
/// `ngram_embeddings.post_projs.{i}`), which the CPU reference computes and the latent lowering on plain residuals runs, its tables on the host (`lower::latent_moe`). Flash-Lite-Sparse is refused by
/// its indexer (`LONGCAT_SPARSE_NOT_DESCRIBED`), as is `num_hidden_layers` (which transformers takes for twice the layers and SGLang for the layers)
/// and `attention_method` other than MLA.
fn longcat_flash(c: &ModelConfig) -> Result<Described> {
    let (tc, prefix, mt) = (&c.text, c.prefix(), c.arch.as_str());
    if mt == "LongcatCausalLM" {
        return err(format!("{mt}: {LONGCAT_SPARSE_NOT_DESCRIBED}"));
    }
    let k = Keys::new(tc, mt);
    if k.raw("num_hidden_layers").is_some() {
        return err(format!(
            "{mt}: num_hidden_layers, which the family's readers count otherwise (twice the layers, or the layers): its layers are num_layers"
        ));
    }
    let (d, layers, vocab) = (k.usize("hidden_size")?, k.usize("num_layers")?, k.usize("vocab_size")?);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let tied = k.bool("tie_word_embeddings", c.top.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false))?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("router_bias", &Value::Bool(false))?;
    k.expect("norm_topk_prob", &Value::Bool(false))?;
    k.expect("hidden_act", &Value::from("silu"))?;
    k.expect("attention_method", &Value::from("MLA"))?;
    k.expect("zero_expert_type", &Value::from("identity"))?;
    k.expect("rounter_params_dtype", &Value::from("float32"))?;
    for key in ["mla_scale_q_lora", "mla_scale_kv_lora"] {
        if !k.bool(key, true)? {
            return err(format!("{mt}: {key} = false, which transformers reads as true and vLLM and SGLang do not"));
        }
    }
    // (the draft layer's keys: its tensors are left by name)
    k.opt_usize("num_nextn_predict_layers")?;
    k.bool("nextn_use_scmoe", false)?;
    k.opt_usize("mtp_num_layers")?;
    let (heads, nope, rd, vd, kvl, ql) = (
        k.usize("num_attention_heads")?,
        k.usize("qk_nope_head_dim")?,
        k.usize("qk_rope_head_dim")?,
        k.usize("v_head_dim")?,
        k.usize("kv_lora_rank")?,
        k.usize("q_lora_rank")?,
    );
    k.opt_usize("num_key_value_heads")?;
    if let Some(hd) = k.opt_usize("head_dim")? {
        if hd != rd {
            return err(format!("{mt}: head_dim = {hd} beside qk_rope_head_dim = {rd}: transformers turns head_dim channels, the others qk_rope_head_dim"));
        }
    }
    if let Some(qh) = k.opt_usize("qk_head_dim")? {
        if qh != nope + rd {
            return err(format!("{mt}: qk_head_dim = {qh}, where a query head is {nope} + {rd}"));
        }
    }
    // (unsaid: the class's base, 10,000,000, as transformers' and SGLang's configs of the family have it)
    let mut r = legacy_rope_or(&k, rd, max_pos, 10_000_000.0)?;
    r.style = RopeStyle::Interleaved;
    let mut scale = ((nope + rd) as f32).powf(-0.5);
    if let RopeScaling::Yarn { factor, mscale_all_dim: Some(m), .. } = &r.scaling {
        let ms = if *factor <= 1.0 { 1.0 } else { 0.1 * m * factor.ln() + 1.0 };
        scale *= (ms * ms) as f32;
    }
    let (inter, moe_inter) = (k.usize("ffn_hidden_size")?, k.usize("expert_ffn_hidden_size")?);
    let (ne, nz, top_k) = (k.usize("n_routed_experts")?, k.opt_usize("zero_expert_num")?.unwrap_or(256), k.usize("moe_topk")?);
    if top_k == 0 || top_k > ne + nz {
        return err(format!("{mt}: moe_topk = {top_k} of {ne} experts and {nz} identity ones"));
    }
    // (the release's RMS norm: the normed value in fp32, cast to bf16, then times the weight, as every one of its norms, the latents' too)
    let n = Norm { rounding: Rounding::Twice, ..Norm::rms(eps) };
    let mla = Mla {
        heads,
        q_lora: Some(ql),
        kv_lora: kvl,
        nope,
        rope_dim: rd,
        v_dim: vd,
        rope: Some(r.clone()),
        q_norm: n,
        kv_norm: n,
        gate: None,
        scale,
        absorbed: false,
        indexer: None,
        head_mix: 0,
        mix_whole: false,
        sinks: false,
        window: None,
        pos_scale: false,
        kv_from: None,
        rope_learned: false,
        q_raw: false,
        lora_scales: Some(((d as f64 / ql as f64).sqrt() as f32, (d as f64 / kvl as f64).sqrt() as f32)),
        k_rope_norm: None,
        kept: false,
    };
    let silu = Mlp::gated(Act::Silu);
    let router = Router {
        score: RouterScore::Softmax,
        logit_scale: 1.0,
        bias: true,
        groups: None,
        top_k,
        renorm: false,
        scale: k.opt_f64("routed_scaling_factor")?.unwrap_or(6.0) as f32,
        hash: false,
        routers: 1,
        expert_scale: false,
        bias_on_logits: false,
        groups_zero: false,
        learned_scale: false,
        rounded: false,
        capacity: None,
    };
    let qw = heads * (nope + rd);
    // (Flash-Lite's hashed n-gram embedding, vLLM's `NgramEmbedding` and SGLang's: `emb_split_num` tables for each order up to `emb_neighbor_num`, table
    // i of ratio vocab + 2 i + 1 rows; the hash's radix the vocabulary, a walk back ending before an earlier end token)
    let lite = mt == "LongcatFlashNgramForCausalLM";
    let ngram = match (lite, k.opt_f64("ngram_vocab_size_ratio")?, k.opt_usize("emb_neighbor_num")?, k.opt_usize("emb_split_num")?) {
        (false, None, None, None) => None,
        (true, Some(ratio), Some(order), Some(splits)) => {
            let base = ratio * vocab as f64;
            let tables = order.max(1).saturating_sub(1).saturating_mul(splits);
            if order < 2 || order > 64 || splits == 0 || tables > 4096 || d % tables != 0 || base < 1.0 || base.fract() != 0.0 || base >= (1u64 << 30) as f64 {
                return err(format!(
                    "{mt}: an n-gram embedding of {splits} tables for each order up to {order} over {ratio} times the vocabulary, in a width of {d}: \
                     whole tables of whole rows, each a whole part of the width"
                ));
            }
            let eos = match k.raw("eos_token_id") {
                Some(Value::Array(a)) => a.first().and_then(Value::as_u64),
                Some(v) => v.as_u64(),
                None => None,
            };
            let eos = eos.ok_or_else(|| Error(format!("{mt}: an n-gram embedding and no eos_token_id")))? as u32;
            // (its tables read by rows on the host: the release's are 12 of about 10.2M rows of 256 in bf16, about 63 GB)
            Some(NgramMean { order, splits, base: base as u64, radix: vocab as u64, eos, table: TableAt::Host })
        }
        (true, ..) => {
            return err(format!("{mt}: an n-gram embedding without ngram_vocab_size_ratio, emb_neighbor_num and emb_split_num, which its readers size it by"))
        }
        (false, ..) => return err(format!("{mt}: n-gram embedding keys in a model whose architecture has no n-gram embedding")),
    };
    let (mut blocks, mut roles, mut shapes) = (Vec::with_capacity(5 * layers), Vec::with_capacity(5 * layers), BTreeMap::new());
    for l in 0..layers {
        let p = names::HF.layer(prefix, l);
        let first = blocks.len();
        for s in 0..2 {
            let mut ar = vec![("norm_in".to_string(), Source::Tensor(format!("{p}.input_layernorm.{s}.weight")))];
            ar.extend(names::roles(part::LONGCAT_MLA, &format!("{p}.self_attn.{s}"), 0, all));
            shape_roles(
                &mut shapes,
                &ar,
                &[
                    ("norm_in", vec![d]),
                    ("q_a", vec![ql, d]),
                    ("q_a_norm", vec![ql]),
                    ("q_b", vec![qw, ql]),
                    ("kv_a", vec![kvl + rd, d]),
                    ("kv_a_norm", vec![kvl]),
                    ("kv_b", vec![heads * (nope + vd), kvl]),
                    ("o", vec![d, heads * vd]),
                ],
            );
            let mut fr = vec![("norm_in".to_string(), Source::Tensor(format!("{p}.post_attention_layernorm.{s}.weight")))];
            fr.extend(names::roles(part::LONGCAT_MLP, &format!("{p}.mlps.{s}"), 0, all));
            shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Mla(mla.clone())), norm_out: None, residual: Residual::Add });
            blocks.push(Block { norm_in: n, body: Body::Ffn(Ffn::Mlp(silu)), norm_out: None, residual: Residual::Add });
            roles.extend([ar, fr]);
        }
        let er = names::roles(part::LONGCAT_MOE, &p, ne, all);
        shape_roles(
            &mut shapes,
            &er,
            &[("router", vec![ne + nz, d]), ("choice_bias", vec![ne + nz]), ("experts_gate_up", vec![moe_inter, d]), ("experts_down", vec![d, moe_inter])],
        );
        let moe = Moe {
            router: router.clone(),
            experts: ne,
            expert: silu,
            shared: None,
            shared_gate: false,
            latent: None,
            shared_average: false,
            experts_from: None,
            zero_experts: nz,
            input_of: Some(first + 1),
            sink: 0,
            out_norm: None,
            conv: None,
        };
        blocks.push(Block { norm_in: Norm::identity(), body: Body::Ffn(Ffn::Moe(moe)), norm_out: None, residual: Residual::Add });
        roles.push(er);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram },
        blocks,
        final_norm: n,
        // (its head a bf16 Linear: the logits rounded once)
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::Once, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(r),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    if let Some(g) = &ngram {
        // (the tables and their projections, a tensor a table: the roles are each the tables' stacked in order)
        let (at, tables) = (format!("{prefix}ngram_embeddings"), g.tables());
        for (role, pat) in part::LONGCAT_NGRAM {
            let src = names::shards(pat, &at, tables);
            for (i, nm) in src.names().into_iter().enumerate() {
                shapes.insert(nm, if *role == "ngram" { vec![(g.base + 2 * i as u64 + 1) as usize, d / tables] } else { vec![d, d / tables] });
            }
            out.extra.push((role.to_string(), src));
        }
    }
    out.shapes = shapes;
    out.unread = vec![format!("{prefix}mtp.")];
    Ok(out)
}

/// The model type of Inkling's release (thinkingmachines' Inkling and Inkling-Small), whose text model names no type of its own; its text model's type where a
/// config is the text model's alone.
pub const INKLING: &[&str] = &["inkling_mm_model", "inkling_text"];

/// The refusal of Granite Switch (`granite_switch`, GraniteSwitchForCausalLM: granite-switch-4.1-8b): Granite's dense layers (its fused q, k and v product,
/// a shared MLP whose gate and up are one matrix, Granite's multipliers) beside the part no layer kind holds yet, named here. Its config counts the switch's
/// layers, which hold no weights, in `num_hidden_layers` (42, where the checkpoint holds 40).
pub const GRANITE_SWITCH_NOT_DESCRIBED: &str = "Granite Switch's layers, whose part no layer kind holds yet: a control-token LoRA switch (activated-LoRA \
     adapters, a token's adapter the one its latest control token switched on, as the switch's codebook of counting heads reads it, its gains \
     `control_token_gain` and `ms_memory_gain`; each of the attention's q, k, v and output products and the shared MLP's three that adapter's low-rank \
     product added to the base one; the control tokens embedded as their substitutes)";

/// The refusal of NeoMME (`neomme`, NeoMMEModel, NeoMMEForMaskedLM and NeoMMEForRetrieval: Hcompany/NeoMME-260M and its retriever). It is no model that
/// writes text: one encoder over text tokens and image patches whose every layer reads both ways (transformers' modular_neomme.py, the only reader:
/// `is_causal = False`, its masks `create_bidirectional_mask` and `create_bidirectional_sliding_window_mask`), with heads that fill masked tokens or
/// return vectors to retrieve by. Its layers hold parts no layer kind holds either, named with it.
pub const NEOMME_ENCODER_NOT_DESCRIBED: &str = "NeoMME is an encoder, not a model that writes text: each layer's attention reads the tokens after a \
     token as well as those before it (every token on a full layer, `sliding_window` to each side on a sliding one), and its heads fill masked tokens \
     or return vectors to retrieve by, where the engine computes the next token from the tokens before it. Its layers also hold parts no layer kind \
     holds yet: a block's input mixed with the first layer's input by two learned weights (`lambdas`), each head's output less tanh(`alpha`) of its \
     projection on its own unit value, and an embedding table of `embedding_rank` values a token under a projection to the hidden width";

/// The refusal of a block draft model asked to run alone (`runtime::drafter::CLASSES`, `arch` its class, `model_type` its config's): it drafts a block of
/// `block_size` positions at once from its model's hidden states at the layers `target_layer_ids`, side by side, and reads that model's embedding and head.
pub fn block_drafter_alone(model_type: &str, arch: &str) -> String {
    format!(
        "{model_type}: a block draft model released apart from the model it drafts for ({arch}): it drafts a block of `block_size` tokens at once from that \
         model's hidden states, and reads that model's embedding and head; it runs only beside the model it drafts for, not alone: run the model it drafts \
         for, and name this one with --draft DIR"
    )
}

/// DASH sparse attention's settings (`sparse_attention_config` of Unlimited OCR's second release) for a model of `layers` layers of heads of `hd`: the
/// attention's rotary, each layer's router (`kinds::Dash`) and the local window in positions. Read as the family's two readers read them (vLLM's
/// `dash_attention` and its config's checks, SGLang's `dash_router`, `_rope_from_cfg` and `dash_stage0`), with the default both give a key; a key
/// their defaults differ on must be said (`dash_topk_blocks`, `sparse_rope_page_pairs`, `sparse_main_rope_tok_freq_mode`, and the scale and the floor
/// where no list a layer gives them).
///  - what must be so, as vLLM's reader holds it: `use_sparse_attention` true, `training_stage` "dash", `dash_stage0` "head_cls" (a block's summary
///    weighed by the learned vector), `dash_router` "entmax_topk_perlayer", both rotary modes "page2d" with no page span, `dash_image_only` and
///    `image_bucket_constraint` true, every layer sparse (`sparse_attention_freq`), one router head (`sparse_num_index_heads`) of the attention's head
///    width (`sparse_index_dim`);
///  - the blocks: `sparse_block_size` positions, `sparse_local_block` of them the local window, `dash_topk_blocks` remote ones read of the 16 best the
///    entmax is over (`dash_infer_topm`, which SGLang reads and vLLM fixes at 16: 16 or unsaid);
///  - the scores' scale and the prior's floor a layer (`dash_scale_per_layer`, `dash_floor_per_layer`, a value a sparse layer in order; else
///    `dash_scaling_factor` and `dash_prior_floor`), `dash_sigma` (1);
///  - the rotary: of a head's pairs the last `sparse_rope_page_pairs` turn by the page (`sparse_rope_page_theta`, 256; `sparse_rope_page_mod`, 0) and
///    the others by the position within the page at `sparse_rope_tok_theta` (10,000), their exponents i / (the pairs that turn by position)
///    ("resample") or 2 i / head ("truncate"), the attention's (`sparse_main_rope_tok_freq_mode`) and the router's (`sparse_rope_tok_freq_mode`,
///    "resample" where unsaid) the same: the router turns by the attention's rotary. `kinds::Rope` holds the position's pairs, the page's with no
///    frequency (page 0, a prompt of text alone).
/// Read by neither reader, left by name: `sparse_rope_theta`, `sparse_topk_blocks` and `sparse_init_block` (an earlier indexer's), the training's
/// (`kl_chunk_size`, `kl_log_interval`, `kl_loss_weight`, `use_kl_loss`), the implementations' (`dash_query_chunk`, `dash_use_triton`,
/// `use_flex_attention`, `use_xformers`) and the image tokens a page (`per_page_image_tokens`). The image's and the marker's token ids are the images'
/// (`unlimited_ocr_tower`).
fn unlimited_ocr_dash(o: &Map<String, Value>, mt: &str, layers: usize, hd: usize, eps: f32) -> Result<(Rope, Vec<Indexer>, usize)> {
    let s = Keys::new(o, &format!("{mt}: sparse_attention_config"));
    for key in [
        "sparse_rope_theta",
        "sparse_topk_blocks",
        "sparse_init_block",
        "kl_chunk_size",
        "kl_log_interval",
        "kl_loss_weight",
        "use_kl_loss",
        "dash_query_chunk",
        "dash_use_triton",
        "use_flex_attention",
        "use_xformers",
        "per_page_image_tokens",
    ] {
        s.raw(key);
    }
    let must = |key: &str, want: Value| -> Result<()> {
        match s.raw(key) {
            Some(v) if *v == want => Ok(()),
            v => err(format!(
                "{}: {key} = {} is not supported (only {want}: the family's DASH sparse attention as its readers run it)",
                s.what,
                v.unwrap_or(&Value::Null)
            )),
        }
    };
    must("use_sparse_attention", Value::Bool(true))?;
    must("training_stage", Value::from("dash"))?;
    must("dash_stage0", Value::from("head_cls"))?;
    s.expect("dash_router", &Value::from("entmax_topk_perlayer"))?;
    must("sparse_main_rope_mode", Value::from("page2d"))?;
    must("sparse_rope_mode", Value::from("page2d"))?;
    if s.opt_usize("sparse_rope_page_span")?.unwrap_or(0) != 0 {
        return err(format!("{}: sparse_rope_page_span is not supported other than 0 (positions within a page as they are)", s.what));
    }
    must("dash_image_only", Value::Bool(true))?;
    must("image_bucket_constraint", Value::Bool(true))?;
    let freq = per_layer(&s, "sparse_attention_freq", layers)?;
    if let Some(l) = freq.iter().position(|v| v.as_u64().is_none_or(|x| x == 0)) {
        return err(format!("{}: sparse_attention_freq[{l}] = {} is not supported: DASH in every layer", s.what, freq[l]));
    }
    let (heads, idim) = (s.opt_usize("sparse_num_index_heads")?.unwrap_or(1), s.opt_usize("sparse_index_dim")?.unwrap_or(128));
    if heads != 1 || idim != hd {
        return err(format!("{}: a router of {heads} heads of {idim} beside attention heads of {hd} is not supported: one head, as wide", s.what));
    }
    // (a key the two readers default differently is one the config must say)
    let said = |key: &str| format!("{}: no {key}, which the family's readers give different defaults", s.what);
    let (block, local) = (s.usize("sparse_block_size")?, s.usize("sparse_local_block")?);
    let keep = s.opt_usize("dash_topk_blocks")?.ok_or_else(|| Error(said("dash_topk_blocks")))?;
    const TOP_M: usize = 16;
    if s.opt_usize("dash_infer_topm")?.is_some_and(|m| m != 0 && m != TOP_M) {
        return err(format!("{}: dash_infer_topm is not supported other than {TOP_M}, which one of the family's readers fixes", s.what));
    }
    let sigma = s.opt_f64("dash_sigma")?.unwrap_or(1.0);
    if block == 0 || local == 0 || keep == 0 || keep > TOP_M || !(sigma > 0.0) {
        return err(format!(
            "{}: blocks of {block} positions, {local} of them local, {keep} remote ones read of the {TOP_M} best, sigma {sigma}: each at least 1, sigma above 0",
            s.what
        ));
    }
    // (a value a sparse layer in order, every layer sparse: layer l's is the l-th; else the one for all)
    let by_layer = |list: &str, one: &str| -> Result<Vec<f64>> {
        let all = s.opt_f64(one)?;
        match s.raw(list).filter(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
            Some(_) => per_layer(&s, list, layers)?
                .iter()
                .enumerate()
                .map(|(l, v)| v.as_f64().ok_or_else(|| Error(format!("{}: {list}[{l}] = {v} is not a number", s.what))))
                .collect(),
            None => Ok(vec![all.ok_or_else(|| Error(said(one)))?; layers]),
        }
    };
    let (scale, floor) = (by_layer("dash_scale_per_layer", "dash_scaling_factor")?, by_layer("dash_floor_per_layer", "dash_prior_floor")?);
    if let Some(l) = (0..layers).find(|&l| !(scale[l].is_finite() && floor[l] > 0.0 && floor[l].is_finite())) {
        return err(format!("{}: layer {l}'s scale {} and floor {}: a number, and a floor above 0", s.what, scale[l], floor[l]));
    }
    // the rotary
    let pairs = s.opt_usize("sparse_rope_page_pairs")?.ok_or_else(|| Error(said("sparse_rope_page_pairs")))?;
    if pairs == 0 || pairs >= hd / 2 {
        return err(format!("{}: sparse_rope_page_pairs = {pairs} of a head's {} pairs: at least 1, and a pair left for the positions", s.what, hd / 2));
    }
    let mode = |key: &str, unsaid: Option<&str>| -> Result<bool> {
        match s.str(key)?.or(unsaid) {
            Some("truncate") => Ok(true),
            Some("resample") => Ok(false),
            Some(m) => err(format!("{}: {key} {m:?} is not supported (truncate or resample)", s.what)),
            None => Err(Error(said(key))),
        }
    };
    let (main, index) = (mode("sparse_main_rope_tok_freq_mode", None)?, mode("sparse_rope_tok_freq_mode", Some("resample"))?);
    if main != index {
        return err(format!(
            "{}: the attention's rotary's exponents ({}) are not the router's ({}), which is not supported: the router turns by the attention's rotary",
            s.what,
            if main { "truncate" } else { "resample" },
            if index { "truncate" } else { "resample" }
        ));
    }
    let tok = hd / 2 - pairs;
    let rp = Rope {
        theta: s.opt_f64("sparse_rope_tok_theta")?.unwrap_or(10_000.0),
        dim: hd,
        freqs: tok,
        freq_dim: if main { hd } else { 2 * tok },
        style: RopeStyle::Half,
        scaling: RopeScaling::None,
        mrope: None,
        alternate: false,
    };
    let pages = PageAxis { pairs, theta: s.opt_f64("sparse_rope_page_theta")?.unwrap_or(256.0), modulo: s.opt_usize("sparse_rope_page_mod")?.unwrap_or(0) };
    s.finish()?;
    let routers = (0..layers)
        .map(|l| Indexer {
            heads: 1,
            head_dim: idim,
            top_k: keep * block,
            block,
            shared: false,
            form: IndexForm::Dash(Dash {
                norm: Norm::rms_plus_one(eps),
                local,
                top_m: TOP_M,
                scale: scale[l] as f32,
                floor: floor[l] as f32,
                sigma: sigma as f32,
                pages,
                image_only: true,
            }),
            rope: 0,
            rope_style: None,
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
        })
        .collect();
    Ok((rp, routers, local * block))
}

/// Unlimited OCR's text model (`unlimited_ocr`, UnlimitedOCRForCausalLM: baidu/Unlimited-OCR), as vLLM's and SGLang's readers compute it (their
/// DeepSeek-V2 decoder with plain multi-head attention under the release's wrapper; the release's config class is DeepSeek-V2's, whose defaults these
/// are). The text model's keys are read from `language_config`, as those readers read them, and where the release repeats one at the top the two must
/// say the same; a config with no `language_config` holds them at the top. A config re-saved by transformers' own class (`UnlimitedOcrConfig`, its
/// text model `unlimited_ocr_text` in `text_config`: JW-Hubs/Unlimited-OCR-W4A16-GPTQ's) is read the same way from `text_config`, with the keys that
/// class writes: `head_dim` (hidden_size / num_attention_heads, as the class sets it), `mlp_bias` (false), `rope_parameters` (the rotary's, read as
/// transformers reads it), `layer_types` (every layer "reference_sliding_attention", the window that keeps the prompt: the class's only kind with a
/// window) and `mlp_layer_types` ("dense" or "sparse" a layer, which must be what `first_k_dense_replace` and `moe_layer_freq` say).
///  - every layer an attention, then a feed-forward, each on an RMS norm times its weight (`rms_norm_eps`, 1e-6) and added;
///  - the attention: plain multi-head (`use_mla` false, `qk_nope_head_dim` and `qk_rope_head_dim` 0: the readers take it by the two widths),
///    `num_attention_heads` query heads over `num_key_value_heads`, heads of hidden_size / num_attention_heads, no biases, the rotary over the whole
///    head in pairs (i, i + head / 2) at `rope_theta` (10,000) with the config's `rope_scaling` where it has one, the scores times 1 / sqrt(head).
///    `q_lora_rank`, `kv_lora_rank` and `v_head_dim` are the latent attention's, which a plain one does not read;
///  - its mask the reference sliding window (`Attn::prompt_kept`): a token of the prompt attends to every token before it, a token the model writes to
///    the whole prompt and to the last `sliding_window_size` positions, its own among them. The window is what the config says (`sliding_window_size` in
///    `language_config` or at the top, `sliding_window` at the top, vLLM's `rswa_window`): at least one, and all the same;
///  - the first `first_k_dense_replace` layers' feed-forward (0 where unsaid) the gated SiLU MLP of `intermediate_size`; from there every
///    `moe_layer_freq`-th layer's `n_routed_experts` experts of `moe_intermediate_size` (none: every layer the MLP), `num_experts_per_tok` a token by the
///    softmax of the router's logits over every expert (`scoring_func` "softmax", `topk_method` "greedy": no choice bias, `n_group` and `topk_group` 1),
///    the chosen scores as they are or divided by their sum (`norm_topk_prob`, false), beside `n_shared_experts` shared experts held as one MLP of
///    `moe_intermediate_size` x `n_shared_experts`, added in full. `routed_scaling_factor` must be 1 (vLLM scales the experts' sum by it and SGLang's
///    reader does not: at 1 the two agree);
///  - the embedding as it is, the final norm, the head a matrix of its own (`lm_head` true, `rm_head` false; `tie_word_embeddings` false).
/// Left to `unlimited_ocr_tower`: the SAM and CLIP vision encoders, the projector into the text model's width and the two vectors a page's lines and an
/// image end with (`vision_config`, `projector_config`, `tile_tag`, `global_view_pos`, `candidate_resolutions`).
///
/// The second release (`unlimited-ocr`, baidu/Unlimited-OCR-2; told by its `sparse_attention_config`, as vLLM's reader tells it) has the same layers,
/// their attention DASH sparse attention (`unlimited_ocr_dash`, `kinds::Dash`): a router a layer, the rotary DASH's own (the config's `rope_theta` and
/// `rope_scaling` are then read by no attention), the window the local one. Its checkpoint also holds, a layer, the products and norms of an earlier
/// indexer (`self_attn.indexer.`), which both readers drop where the router is there: left by name.
fn unlimited_ocr(c: &ModelConfig) -> Result<Described> {
    let mt = c.model_type.as_str();
    // (transformers' class keeps the text model in `text_config`, of its own type; a text model of another type is another wrapper's)
    let inner = if c.nested { "text_config" } else { "language_config" };
    if c.nested && (c.text_type != "unlimited_ocr_text" || c.top.contains_key("language_config")) {
        return err(format!(
            "{mt}: a text model {:?} in text_config, where the release keeps its text model's keys in language_config and at the top (transformers' \
             class: an unlimited_ocr_text model in text_config, with no language_config)",
            c.text_type
        ));
    }
    let sparse = match c.top.get("sparse_attention_config").filter(|v| !v.is_null()) {
        None if mt == "unlimited-ocr" => {
            return err(format!("{mt}: no sparse_attention_config, where the release's attention is DASH sparse attention (its router's settings)"))
        }
        None => None,
        Some(Value::Object(o)) => Some(o),
        Some(v) => return err(format!("{mt}: sparse_attention_config = {v} is not a config")),
    };
    // (the text model's keys: `language_config`'s, then the top's that it does not say; one both say must be the same, but the keys that say nothing of
    // the model's shape, which name the two classes)
    let mut tc = c.top.clone();
    tc.remove("sparse_attention_config");
    match tc.remove(inner) {
        None | Some(Value::Null) => {}
        Some(Value::Object(lc)) => {
            for (key, v) in lc {
                match c.top.get(&key).filter(|t| !t.is_null()) {
                    Some(t) if *t != v && !inert(&key) => {
                        return err(format!("{mt}: {key} is {t} at the top and {v} in {inner}, where the release says the same in both"));
                    }
                    Some(_) => {}
                    None => {
                        tc.insert(key, v);
                    }
                }
            }
        }
        Some(v) => return err(format!("{mt}: {inner} = {v} is not a config")),
    }
    let k = Keys::new(&tc, mt);
    for key in ["vision_config", "projector_config", "tile_tag", "global_view_pos", "candidate_resolutions"] {
        k.raw(key);
    }
    // (the latent attention's keys, which plain attention does not read; the training's)
    for key in ["q_lora_rank", "kv_lora_rank", "v_head_dim", "aux_loss_alpha", "seq_aux", "ep_size"] {
        k.raw(key);
    }
    let d = k.opt_usize("hidden_size")?.unwrap_or(4096);
    let layers = k.opt_usize("num_hidden_layers")?.unwrap_or(30);
    let vocab = k.opt_usize("vocab_size")?.unwrap_or(102_400);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-6) as f32;
    k.expect("tie_word_embeddings", &Value::Bool(false))?;
    k.expect("lm_head", &Value::Bool(true))?;
    k.expect("rm_head", &Value::Bool(false))?;
    k.expect("attention_bias", &Value::Bool(false))?;
    // (plain attention: the readers take it where both widths are 0, the class's own defaults being the latent attention's)
    let (nope, rope_dim) = (k.opt_usize("qk_nope_head_dim")?.unwrap_or(128), k.opt_usize("qk_rope_head_dim")?.unwrap_or(64));
    if k.bool("use_mla", true)? || nope != 0 || rope_dim != 0 {
        return err(format!(
            "{mt}: latent attention (use_mla true where unsaid, qk_nope_head_dim {nope}, qk_rope_head_dim {rope_dim}) is not supported: the family's attention \
             is plain multi-head, use_mla false and both widths 0"
        ));
    }
    let heads = k.opt_usize("num_attention_heads")?.unwrap_or(32);
    let kv = k.opt_usize("num_key_value_heads")?.unwrap_or(32);
    if heads == 0 || kv == 0 || heads % kv != 0 || d % heads != 0 {
        return err(format!("{mt}: {heads} heads over {kv} key heads of a hidden size of {d} are not whole heads"));
    }
    let hd = d / heads;
    // (transformers' class: the head's width it sets, and no bias in the MLPs)
    if let Some(h) = k.opt_usize("head_dim")?.filter(|&h| h != hd) {
        return err(format!("{mt}: head_dim {h}, where the class's heads are hidden_size / num_attention_heads = {hd} wide"));
    }
    k.expect("mlp_bias", &Value::Bool(false))?;
    if let Some(t) = k.raw("layer_types") {
        let kinds: Vec<Option<&str>> = t.as_array().map(|a| a.iter().map(Value::as_str).collect()).unwrap_or_default();
        if kinds.len() != layers || kinds.iter().any(|&t| t != Some("reference_sliding_attention")) {
            return err(format!(
                "{mt}: layer_types {t}, where every one of the {layers} layers is \"reference_sliding_attention\" (the window that keeps the prompt)"
            ));
        }
    }
    let max_pos = k.opt_usize("max_position_embeddings")?;
    // (DASH: the rotary and a router a layer are its own; the config's rotary keys are then read by no attention)
    let dash = match sparse {
        Some(o) => {
            for key in ["rope_theta", "rope_scaling"] {
                k.raw(key);
            }
            Some(unlimited_ocr_dash(o, mt, layers, hd, eps)?)
        }
        None => None,
    };
    let rp = match &dash {
        Some((rp, _, _)) => rp.clone(),
        // (transformers' class writes the rotary as `rope_parameters`)
        None if tc.get("rope_parameters").is_some_and(|v| !v.is_null()) => standard_rope_of(&k, hd, max_pos, None)?,
        None => legacy_rope(&k, hd, max_pos)?,
    };
    // (the window: every key that says it, the same; the second release says its ring's too)
    const WINDOW: [&str; 4] = ["sliding_window_size", "sliding_window", "rswa_window", "_ring_window"];
    let said: Vec<(&str, usize)> = WINDOW[..if dash.is_some() { 4 } else { 3 }]
        .iter()
        .map(|&key| Ok(k.opt_usize(key)?.map(|w| (key, w))))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let window = match (said.first(), &dash) {
        // (DASH: the window that keeps the prompt is its local window, vLLM's default where no key says it; another is no reader's)
        (_, Some((_, _, local))) if said.iter().any(|&(_, x)| x != *local) => {
            return err(format!(
                "{mt}: a window of {said:?} is not supported beside DASH's local window of {local} positions (sparse_local_block blocks of \
                 sparse_block_size): a token the model writes is read through that window alone"
            ));
        }
        (_, Some((_, _, local))) => *local,
        (None, None) => return err(format!("{mt}: no sliding_window_size: the family's attention is over a window that keeps the prompt")),
        (Some(&(_, w)), None) if w == 0 || said.iter().any(|&(_, x)| x != w) => {
            return err(format!("{mt}: a window of {said:?}: one count of positions, at least 1, where more than one key says it"));
        }
        (Some(&(_, w)), None) => w,
    };
    // the feed-forward
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    if act != Act::Silu {
        return err(format!("{mt}: hidden_act {act:?} is not supported (only silu, the readers' one)"));
    }
    let mlp = gated(act);
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(11_008);
    let moe_inter = k.opt_usize("moe_intermediate_size")?.unwrap_or(1407);
    let (first_dense, freq) = (k.opt_usize("first_k_dense_replace")?.unwrap_or(0), k.opt_usize("moe_layer_freq")?.unwrap_or(1));
    if freq == 0 {
        return err(format!("{mt}: moe_layer_freq = 0 is not an interval of layers"));
    }
    let ne = k.opt_usize("n_routed_experts")?;
    let top_k = k.opt_usize("num_experts_per_tok")?;
    let n_shared = k.opt_usize("n_shared_experts")?.unwrap_or(0);
    k.expect("scoring_func", &Value::from("softmax"))?;
    match k.str("topk_method")? {
        // (the class's own default is spelled "gready")
        None | Some("greedy" | "gready") => {}
        Some(m) => return err(format!("{mt}: topk_method {m:?} is not supported (only greedy: the softmax's best, with no choice bias)")),
    }
    for key in ["n_group", "topk_group"] {
        k.expect(key, &Value::from(1))?;
    }
    if k.opt_f64("routed_scaling_factor")?.is_some_and(|f| f != 1.0) {
        return err(format!("{mt}: routed_scaling_factor is not supported other than 1: vLLM's reader scales the experts' sum by it and SGLang's does not"));
    }
    let renorm = k.bool("norm_topk_prob", false)?;
    let moe = match (ne, top_k) {
        (None, _) => None,
        (Some(ne), Some(top_k)) if ne > 0 && top_k > 0 && top_k <= ne => Some(Moe {
            router: Router {
                score: RouterScore::Softmax,
                logit_scale: 1.0,
                bias: false,
                groups: None,
                top_k,
                renorm,
                scale: 1.0,
                hash: false,
                routers: 1,
                expert_scale: false,
                bias_on_logits: false,
                groups_zero: false,
                learned_scale: false,
                rounded: false,
                capacity: None,
            },
            experts: ne,
            expert: mlp,
            shared: (n_shared > 0).then_some(mlp),
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        }),
        (Some(ne), top_k) => return err(format!("{mt}: num_experts_per_tok = {top_k:?} of {ne} experts")),
    };
    let shared_inter = moe_inter * n_shared;
    // (transformers' class says each layer's feed-forward: it must be the one the keys above choose)
    let sparse_at = |l: usize| moe.is_some() && l >= first_dense && l % freq == 0;
    if let Some(t) = k.raw("mlp_layer_types") {
        let want: Vec<&str> = (0..layers).map(|l| if sparse_at(l) { "sparse" } else { "dense" }).collect();
        if t.as_array().map(|a| a.iter().map(Value::as_str).collect::<Vec<_>>()) != Some(want.iter().map(|&w| Some(w)).collect()) {
            return err(format!("{mt}: mlp_layer_types {t}, where first_k_dense_replace and moe_layer_freq say {want:?}"));
        }
    }
    let n = Norm::rms(eps);
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    let cv = if dash.is_some() { &names::UNLIMITED_OCR_2 } else { &names::UNLIMITED_OCR };
    let prefix = "model.";
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: Some(window),
            sinks: false,
            rope: Some(rp.clone()),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: dash.as_ref().map(|(_, ix, _)| ix[l].clone()),
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: true,
            two_sided: false,
            block: None,
        };
        let p = cv.layer(prefix, l);
        let mut ar = names::roles(part::ATTN, &p, 0, |r| !r.ends_with("_bias") && !matches!(r, "q_norm" | "k_norm"));
        let (q, kvw) = (heads * hd, kv * hd);
        if dash.is_some() {
            ar.extend(names::roles(part::DASH_ROUTER, &p, 0, all));
        }
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("o", vec![d, q]),
                ("index_q", vec![hd, d]),
                ("index_k", vec![hd, d]),
                ("index_q_norm", vec![hd]),
                ("index_k_norm", vec![hd]),
                ("index_cls", vec![hd]),
            ],
        );
        blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        let (fr, body) = match &moe {
            Some(m) if sparse_at(l) => {
                let mut fr = names::roles(part::NORM_POST, &p, 0, all);
                fr.extend(names::roles(part::MOE, &p, m.experts, |r| r != "choice_bias" && (n_shared > 0 || !r.starts_with("shared_"))));
                shape_roles(
                    &mut shapes,
                    &fr,
                    &[
                        ("norm_in", vec![d]),
                        ("router", vec![m.experts, d]),
                        ("experts_gate_up", vec![moe_inter, d]),
                        ("experts_down", vec![d, moe_inter]),
                        ("shared_gate", vec![shared_inter, d]),
                        ("shared_up", vec![shared_inter, d]),
                        ("shared_down", vec![d, shared_inter]),
                    ],
                );
                (fr, Ffn::Moe(m.clone()))
            }
            _ => {
                let fr = names::roles(part::MLP, &p, 0, all);
                shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
                (fr, Ffn::Mlp(mlp))
            }
        };
        blocks.push(Block { norm_in: n, body: Body::Ffn(body), norm_out: None, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head {
            tied: false,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::None,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rp),
    };
    let mut out = finish(&k, desc, cv, prefix, roles, 0)?;
    for name in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        shapes.insert(name.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![d]);
    out.shapes = shapes;
    Ok(out)
}

/// Step 5's vision tower and its way into the text (`kinds::TowerDesc`; the release's own `Step5VisionEncoder` and `Step5ForConditionalGeneration`) added
/// to its text model's description `d`: an image read as crops of 504 pixels and an overview of `image_size` (`kinds::Crops`: vLLM's processor of the
/// family, the crops' side by the tokens the wrapper says a crop is, `patch_token_len`), each alone; the patch product with no bias plus the learned
/// table of the overview's grid resized to the square's, a LayerNorm (`PatchEmbed::LinearEdgeTable`, no class row); `layers` layers with layer scales
/// over the square, the queries', keys' and values' product one tensor, turned by a 2-D rotary at the patches' places from 0, whose angles are made in
/// f32 and rounded to bf16 before their cos and sin (`TowerMixer::Scaled`); no norm after them; two convolutions of stride 2 and a product into the
/// text's width (`TowerOut::Convs`). The rows at their places in the sequence, as `image_token_id` (128,001 where the config does not say it). `d` as it is
/// where the config says no tower, or the checkpoint of the tensors `have` holds none. Video is not read.
fn step5_tower(mut d: Described, c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    use crate::runtime::kinds::{Angles, Convs, Crops, ImagePositions, PatchEmbed, Patches, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let said = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(v) = said("vision_config") else { return Ok(d) };
    // (a copy of the text model alone: the tower's names stay left, `names::STEP5`)
    if !c.nested || have.is_some_and(|h| !h.contains(part::STEP5_TOWER[0].1)) {
        return Ok(d);
    }
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let one = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, n, heads, channels) = (one("width", 1536)?, one("layers", 47)?, one("heads", 16)?, one("num_channels", 3)?);
    let (whole, patch) = (one("image_size", 728)?, one("patch_size", 14)?);
    // (the release's class cuts the product to a whole number of neurons)
    let inter = (hidden as f64 * k.opt_f64("mlp_ratio")?.unwrap_or(8960.0 / 1536.0)) as usize;
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-5) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("quick_gelu"))?;
    let theta = k.opt_f64("rope_theta")?.unwrap_or(10_000.0);
    k.expect("model_type", &Value::from("perception_encoder"))?;
    for key in ["use_ln_pre", "use_abs_posemb", "use_rope2d"] {
        k.expect(key, &Value::Bool(true))?;
    }
    for key in ["use_cls_token", "ues_cls_token", "use_ln_post"] {
        k.expect(key, &Value::Bool(false))?;
    }
    k.expect("pool_type", &Value::from("none"))?;
    k.expect("rope_theta_rescale_factor", &Value::from(1.0))?;
    k.expect("rope_freqs_for", &Value::from("lang"))?;
    // (the width a pool that is not there would give; a scale's first value, before it is learned)
    k.raw("output_dim");
    k.opt_f64("ls_init_value")?;
    k.finish()?;
    let top = Keys::new(&c.top, "step5_vl");
    top.expect("understand_projector_stride", &Value::from(2))?;
    top.expect("vision_select_layer", &Value::from(-1))?;
    if top.bool("projector_bias", false)? {
        return err("projector_bias true: a vision tower whose last product has a bias, which no release of the family has");
    }
    // (the two convolutions bring a square of patches down 4 times a side: a block of 4 x 4 patches a token)
    let merge = 4;
    let block = patch * merge;
    let (image_len, crop_len) = (top.opt_usize("image_token_len")?.unwrap_or(169), top.opt_usize("patch_token_len")?.unwrap_or(81));
    let root = |len: usize| (1..=len).find(|r| r * r >= len).filter(|r| r * r == len);
    let side = root(crop_len).map(|r| r * block);
    if [hidden, inter, n, heads, patch, whole].contains(&0) || hidden % heads != 0 || (hidden / heads) % 4 != 0 || channels != 3 || theta <= 0.0 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, patches of {patch} pixels of {channels} channels in a square of {whole}, a rotary at {theta}: not a tower of this kind"
        ));
    }
    let Some(side) = side.filter(|&s| s <= whole && whole % block == 0 && (whole / block).pow(2) == image_len) else {
        return err(format!(
            "vision_config: image_size {whole} in patches of {patch}, image_token_len {image_len} and patch_token_len {crop_len}: an overview is its blocks of {block} pixels, and a crop a smaller square of them"
        ));
    };
    if tower_act != Act::QuickGelu && !matches!(tower_act, Act::Gelu | Act::GeluTanh) {
        return err(format!("vision_config: hidden_act {tower_act:?}, where the tower's MLP takes a GELU"));
    }
    let image_token = match said("image_token_id").map_or(Some(128_001), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: an image's token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let (grid, out) = (whole / patch, d.desc.hidden);
    let convs = Convs { mid: 2 * hidden, wide: 4 * hidden, out };
    let mut shapes = std::mem::take(&mut d.shapes);
    let own = names::roles(part::STEP5_TOWER, "", 0, |r| r != "proj_down_bias");
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels, patch, patch]),
            ("pos", vec![grid * grid, hidden]),
            ("embed_norm", vec![hidden]),
            ("embed_norm_bias", vec![hidden]),
            ("conv1", vec![convs.mid, hidden, 3, 3]),
            ("conv1_bias", vec![convs.mid]),
            ("conv2", vec![convs.wide, convs.mid, 3, 3]),
            ("conv2_bias", vec![convs.wide]),
            ("proj_down", vec![out, convs.wide]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::STEP5_TOWER_LAYER, &format!("vision_model.transformer.resblocks.{l}"), 0, all);
            let mut want: Vec<(&str, Vec<usize>)> = vec![
                ("qkv", vec![3 * hidden, hidden]),
                ("qkv_bias", vec![3 * hidden]),
                ("o", vec![hidden, hidden]),
                ("up", vec![inter, hidden]),
                ("up_bias", vec![inter]),
                ("down", vec![hidden, inter]),
            ];
            for (role, _) in part::STEP5_TOWER_LAYER {
                if !want.iter().any(|(w, _)| w == role) {
                    want.push((role, vec![hidden]));
                }
            }
            shape_roles(&mut shapes, &r, &want);
            r
        })
        .collect();
    d.shapes = shapes;
    d.unread.retain(|u| !["vision_model.", "vit_large_projector."].contains(&u.as_str()));
    let layer = TowerLayer { mixer: TowerMixer::Scaled { heads, act: tower_act, theta, first: 0, angles: Angles::Rounded }, inter, eps };
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::LinearEdgeTable { side: grid, eps: Some(eps), class: false },
        layers: vec![layer; n],
        projector: TowerOut::Convs(convs),
        splice: Splice { image_token, place: "<im_patch>", positions: ImagePositions::Sequence, marks: None, after_norm: false },
        tiles: None,
        slices: None,
        crops: Some(Crops { whole, side }),
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    Ok(d)
}

/// Unlimited OCR's images (vLLM's `UnlimitedOCRForConditionalGeneration` and `DeepseekOCRProcessor`): `d`, its text model, with the two towers in a row of
/// `vision_config` and the projector of `projector_config`. SAM's image encoder (`kinds::DeepStem`: `width.sam_vit_b`, an MLP of 4 times the width, windows
/// of 14 patches of 16 pixels, a neck of 256 channels, its `global_attn_indexes` every k-th layer, the reader's numbers where the config says none), whose
/// rows CLIP's layers (`width.clip-l-14-224`, an MLP of 4 times the width, the quick GELU) read as their patches; the two towers' rows side by side
/// through one product (`projector_type` "linear", `kinds::Beside`); an image an overview of `image_size` pixels and crops of 640 (`kinds::Views`): up to
/// 32 and only of an image alone in its prompt in the first release, up to 16 of every image in the second, whose images are each a page behind a marker
/// (`page_token_id` of `sparse_attention_config`, `<PAGE>`: `ImagePositions::Pages`). `mlp_ratio`, `candidate_resolutions` and
/// CLIP's own patch product are read by no reader. A copy whose checkpoint holds no tower under the release's names is the text model alone.
fn unlimited_ocr_tower(mut d: Described, c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    use crate::runtime::kinds::{Beside, DeepStem, ImagePositions, PatchEmbed, Patches, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut, Views};
    let said = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(v) = said("vision_config") else { return Ok(d) };
    if c.nested || have.is_some_and(|h| !h.contains(part::UNLIMITED_TOWER[0].1)) {
        return Ok(d);
    }
    let sparse = said("sparse_attention_config").and_then(Value::as_object);
    let token = said("image_token_id").or_else(|| sparse.and_then(|s| s.get("image_token_id")));
    // (a vocabulary with no place for the releases' image token, and no other named: the text model alone)
    if token.is_none() && d.desc.vocab <= 128_815 {
        return Ok(d);
    }
    let object = |v: &Value, what: &str| v.as_object().cloned().ok_or_else(|| Error(format!("{what} {v}: not an object")));
    let v = object(v, "vision_config")?;
    let k = Keys::new(&v, "vision_config");
    k.expect("model_type", &Value::from("vision"))?;
    k.expect("model_name", &Value::from("deeplip_b_l"))?;
    k.raw("mlp_ratio");
    let whole = k.opt_usize("image_size")?.unwrap_or(1024);
    let widths = object(k.raw("width").unwrap_or(&Value::Null), "vision_config: width")?;
    k.finish()?;
    let both = Keys::new(&widths, "vision_config: width");
    let of = |key: &str| object(both.raw(key).unwrap_or(&Value::Null), &format!("vision_config: width: {key}"));
    let (sam, clip) = (of("sam_vit_b")?, of("clip-l-14-224")?);
    both.finish()?;
    let one = |k: &Keys, key: &str| k.opt_usize(key)?.ok_or_else(|| Error(format!("{}: no {key}", k.what)));
    let s = Keys::new(&sam, "vision_config: width: sam_vit_b");
    let (stem, blocks, stem_heads) = (one(&s, "width")?, one(&s, "layers")?, one(&s, "heads")?);
    let list = |key: &str| -> Result<Vec<usize>> {
        let v = s.raw(key).and_then(Value::as_array).and_then(|a| a.iter().map(|x| x.as_u64().map(|x| x as usize)).collect::<Option<Vec<_>>>());
        v.ok_or_else(|| Error(format!("{}: {key}: not a list of numbers", s.what)))
    };
    let (channels, wholes) = (list("downsample_channels")?, list("global_attn_indexes")?);
    s.finish()?;
    let l = Keys::new(&clip, "vision_config: width: clip-l-14-224");
    let (hidden, n, heads) = (one(&l, "width")?, one(&l, "layers")?, one(&l, "heads")?);
    let (clip_image, clip_patch) = (one(&l, "image_size")?, one(&l, "patch_size")?);
    l.finish()?;
    let out = d.desc.hidden;
    if let Some(p) = said("projector_config") {
        let p = object(p, "projector_config")?;
        let p = Keys::new(&p, "projector_config");
        p.expect("model_type", &Value::from("mlp_projector"))?;
        p.expect("projector_type", &Value::from("linear"))?;
        p.expect("input_dim", &Value::from(2 * hidden))?;
        p.expect("n_embed", &Value::from(out))?;
        p.finish()?;
    }
    let top = Keys::new(&c.top, "unlimited_ocr");
    top.expect("tile_tag", &Value::from("2D"))?;
    top.expect("global_view_pos", &Value::from("head"))?;
    let every = wholes.first().map_or(0, |x| x + 1);
    let steady = every > 0 && wholes == (0..blocks).filter(|i| (i + 1) % every == 0).collect::<Vec<_>>();
    // (the reader's own numbers: patches of 16 pixels, windows of 14, a neck of 256, crops of 640)
    let (patch, window, neck, side) = (16, 14, 256, 640);
    let whole_heads = |w: usize, h: usize| w > 0 && h > 0 && w % h == 0;
    let [mid, last] = channels[..] else { return err(format!("vision_config: downsample_channels {channels:?}: two convolutions' channels")) };
    let table = clip_image / clip_patch.max(1);
    if !whole_heads(stem, stem_heads) || !whole_heads(hidden, heads) || blocks == 0 || n == 0 || mid == 0 || last != hidden || !steady || table == 0 {
        return err(format!(
            "vision_config: a tower of {blocks} layers of {stem_heads} heads over {stem} (whole at {wholes:?}, brought down to {channels:?}) before one of {n} of {heads} heads over {hidden} with {table} x {table} places: not the family's towers"
        ));
    }
    if whole < side || !whole.is_multiple_of(4 * patch) {
        return err(format!(
            "vision_config: image_size {whole}, where an overview is whole blocks of {} pixels and no smaller than a crop's {side}",
            4 * patch
        ));
    }
    let image_token = match token.map_or(Some(128_815), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: an image's token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    // (the second release: each image a page behind a marker of its own, which its sparse attention's coordinates follow)
    let (place, positions) = match sparse {
        None => ("<image>", ImagePositions::Sequence),
        Some(s) => match s.get("page_token_id").and_then(Value::as_u64) {
            Some(t) if (t as usize) < d.desc.vocab && t != image_token as u64 => ("<PAGE><image>", ImagePositions::Pages { marker: t as u32 }),
            t => {
                return err(format!(
                    "sparse_attention_config: page_token_id {t:?}: a page's marker is a token of the vocabulary's {} that is not the image's",
                    d.desc.vocab
                ))
            }
        },
    };
    let (grid, (stem_inter, inter)) = (whole / patch, (4 * stem, 4 * hidden));
    let mut shapes = std::mem::take(&mut d.shapes);
    let mut own = names::roles(part::UNLIMITED_TOWER, "", 0, all);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![stem, 3, patch, patch]),
            ("patch_bias", vec![stem]),
            ("pos", vec![1, grid, grid, stem]),
            ("neck", vec![neck, stem, 1, 1]),
            ("neck_norm", vec![neck]),
            ("neck_norm_bias", vec![neck]),
            ("neck_mix", vec![neck, neck, 3, 3]),
            ("neck_mix_norm", vec![neck]),
            ("neck_mix_norm_bias", vec![neck]),
            ("half", vec![mid, neck, 3, 3]),
            ("quarter", vec![hidden, mid, 3, 3]),
            ("class", vec![hidden]),
            ("class_pos", vec![table * table + 1, hidden]),
            ("embed_norm", vec![hidden]),
            ("embed_norm_bias", vec![hidden]),
            ("proj_down", vec![out, 2 * hidden]),
            ("proj_down_bias", vec![out]),
            ("newline", vec![out]),
            ("closing", vec![out]),
        ],
    );
    // (a layer's products and its norms, `rest` the roles of its own)
    let layer = |w: usize, inter: usize, rest: &[(&'static str, Vec<usize>)]| -> Vec<(&'static str, Vec<usize>)> {
        let mut want = vec![
            ("norm_in", vec![w]),
            ("norm_in_bias", vec![w]),
            ("qkv", vec![3 * w, w]),
            ("qkv_bias", vec![3 * w]),
            ("o", vec![w, w]),
            ("o_bias", vec![w]),
            ("norm_ffn", vec![w]),
            ("norm_ffn_bias", vec![w]),
            ("up", vec![inter, w]),
            ("up_bias", vec![inter]),
            ("down", vec![w, inter]),
            ("down_bias", vec![w]),
        ];
        want.extend_from_slice(rest);
        want
    };
    for i in 0..blocks {
        let r = names::roles(part::UNLIMITED_STEM_LAYER, &format!("model.sam_model.blocks.{i}"), 0, all);
        let span = vec![2 * if (i + 1) % every == 0 { grid } else { window } - 1, stem / stem_heads];
        shape_roles(&mut shapes, &r, &layer(stem, stem_inter, &[("rel_h", span.clone()), ("rel_w", span)]));
        own.extend(r.into_iter().map(|(role, s)| (format!("stem.{i}.{role}"), s)));
    }
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::UNLIMITED_TOWER_LAYER, &format!("model.vision_model.transformer.layers.{l}"), 0, all);
            shape_roles(&mut shapes, &r, &layer(hidden, inter, &[]));
            r
        })
        .collect();
    d.shapes = shapes;
    let read = ["model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_seperator"];
    d.unread.retain(|u| !read.contains(&u.as_str()));
    d.unread.extend(["patch_embedding.weight", "position_ids"].map(|x| format!("model.vision_model.embeddings.{x}")));
    let stem =
        DeepStem { hidden: stem, layers: blocks, heads: stem_heads, inter: stem_inter, window, every, neck, mid, side: grid, eps: 1e-6, table, pre_eps: 1e-5 };
    d.tower = Some(TowerDesc {
        patches: Patches { channels: 3, patch, frames: 1, merge: 1, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::Deep(stem),
        layers: vec![TowerLayer { mixer: TowerMixer::Plain { heads, act: Act::QuickGelu }, inter, eps: 1e-5 }; n],
        projector: TowerOut::Beside(Beside { out }),
        splice: Splice { image_token, place, positions, marks: None, after_norm: false },
        tiles: None,
        slices: None,
        crops: None,
        views: Some(Views { whole, side, most: if sparse.is_some() { 16 } else { 32 }, each: sparse.is_some() }),
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    Ok(d)
}

/// Step5's sparse indexer (`sparse_config`), as vLLM's reader of the section takes it (its `models/step5/common/config.py`): the indexer of a full
/// layer, for an attention of `kv` key-value heads under the norm form `qn` at `eps`.
///  - `enabled` (true where unsaid) must be true; `apply_to_layer_types` ["full_attention"] (the full layers alone);
///  - what must be so, which the reader holds too: `sparse_indexer_use_rope` true, the queries RMS-normed and the keys LayerNormed
///    (`sparse_indexer_q_norm_type`, `sparse_indexer_k_norm_type`), no norm of the gate (`sparse_indexer_csa_z_norm_type` "none"),
///    `compression_method` "csa_block_compress", `attention_impl` "sparse_gqa", one key head (`sparse_indexer_num_k_heads`);
///  - `sparse_indexer_num_heads` (16) index heads of `proxy_dim` (256), the first `sparse_indexer_rope_dim` (32) channels turned; regions of
///    `region_block_size` (8) positions, the `topk` (512) best kept; the index heads in `index_tp_size` groups (the checkpoint's name for it,
///    `num_provider_groups`; 4), which are the attention's key-value heads: a group chooses for one;
///  - `sparse_indexer_softmax_variant` ("softmax", "standard" or "ssmax") and `sparse_indexer_ssmax_s_granularity` ("q_head") select nothing: the
///    reader scores by the weighted ReLU whatever they say, and loads the checkpoint's `ssmax_s` to read it nowhere.
/// The reader also holds the widths its kernels are written for (a proxy of 256, regions of 8, at most 1,024 kept, 2 or 4 index heads a group); the
/// kind computes any, and they are not held here. A section under another name (`step5_sparse_config`, `step3p5_sparse_config`) and a `softmax_variant`
/// key are refused, as the reader refuses them.
fn step5_sparse(o: &Map<String, Value>, mt: &str, kv: usize, qn: Norm, eps: f32) -> Result<Indexer> {
    let s = Keys::new(o, &format!("{mt}: sparse_config"));
    if s.raw("softmax_variant").is_some() {
        return err(format!("{}: softmax_variant is not supported (the family's reader takes sparse_indexer_softmax_variant, and refuses this key)", s.what));
    }
    s.expect("enabled", &Value::Bool(true))?;
    s.expect("apply_to_layer_types", &serde_json::json!(["full_attention"]))?;
    s.expect("sparse_indexer_use_rope", &Value::Bool(true))?;
    for (key, want) in [
        ("sparse_indexer_q_norm_type", "rmsnorm"),
        ("sparse_indexer_k_norm_type", "layernorm"),
        ("sparse_indexer_csa_z_norm_type", "none"),
        ("compression_method", "csa_block_compress"),
        ("attention_impl", "sparse_gqa"),
        ("sparse_indexer_ssmax_s_granularity", "q_head"),
    ] {
        s.expect(key, &Value::from(want))?;
    }
    match s.str("sparse_indexer_softmax_variant")? {
        None | Some("softmax" | "standard" | "ssmax") => {}
        Some(v) => return err(format!("{}: sparse_indexer_softmax_variant {v:?} is not supported (softmax, standard or ssmax)", s.what)),
    }
    s.expect("sparse_indexer_num_k_heads", &Value::from(1))?;
    let (dim, rope_dim) = (s.opt_usize("proxy_dim")?.unwrap_or(256), s.opt_usize("sparse_indexer_rope_dim")?.unwrap_or(32));
    let heads = s.opt_usize("sparse_indexer_num_heads")?.unwrap_or(16);
    let (topk, block) = (s.opt_usize("topk")?.unwrap_or(512), s.opt_usize("region_block_size")?.unwrap_or(8));
    // (the reader takes `index_tp_size`, and the checkpoint's name for it where that is unsaid)
    let groups = match (s.opt_usize("index_tp_size")?, s.opt_usize("num_provider_groups")?) {
        (Some(g), _) | (None, Some(g)) => g,
        (None, None) => 4,
    };
    s.finish()?;
    if dim == 0 || rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > dim || topk == 0 || block == 0 || heads == 0 {
        return err(format!(
            "{}: {heads} index heads of {dim} with {rope_dim} channels turned, the {topk} best regions of {block} positions kept: each at least 1, and \
             pairs of channels within a head turned",
            s.what
        ));
    }
    if groups != kv || heads % groups != 0 {
        return err(format!(
            "{}: {heads} index heads in {groups} groups beside {kv} key-value heads: a group of index heads chooses for one key-value head, whole groups",
            s.what
        ));
    }
    Ok(Indexer {
        heads,
        head_dim: dim,
        top_k: topk * block,
        block,
        shared: false,
        form: IndexForm::Regions { query: qn, key: Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps, rounding: Rounding::F32 } },
        rope: rope_dim,
        rope_style: None,
        q_in: None,
        pos_scale: false,
        rope_tail: false,
        key_eps_other: None,
    })
}

/// Step5 (`step5`, Step5ForCausalLM: the text model of Step5ForConditionalGeneration, `step5_vl`; stepfun-ai/Step-5-Preview), as vLLM's two readers of
/// the family compute it (its `models/step5`: one written for NVIDIA's GPUs and one for AMD's, the same arithmetic) with the defaults of vLLM's
/// configuration class for it. A pre-norm decoder on a plain residual, in f32 here; every norm an RMS norm times one plus its weight
/// (`zero_centered`, which must be true: one reader refuses another and the other norms its layers so whatever the key says) at `rms_norm_eps` (1e-5).
///  - `layer_types` says a layer "sliding_attention" or "full_attention" (required: where it is unsaid one reader alternates the two and the other
///    reads none). The list runs on over the draft layers, and so do the other lists a layer; `layer_types_with_mtp`, the name vLLM saves the whole
///    list under, must say the same where both are there.
///  - the attention: grouped-query, `num_attention_heads` query heads over `num_attention_groups` key-value heads of `head_dim` (hidden_size / heads
///    where unsaid), no biases; the queries and the keys normed a head with a weight, then turned; the scores times 1 / sqrt(head_dim). A sliding
///    layer's query sees `sliding_window` positions, its own among them (required where a layer is sliding), and has the heads the config gives the
///    sliding layers: `num_sliding_attention_heads`, `swa_num_attention_heads` or `attention_other_setting` (its `attention_type`
///    "sliding_attention"); each reader takes some of the three, so they must agree where more than one is said, and the setting's groups and head
///    width must be the model's. `head_dim_full_attention`, `head_dim_sliding_attention`, `num_attention_groups_full_attention` and
///    `num_attention_groups_sliding_attention`, which the release writes and neither reader takes, are held to the model's too.
///  - the rotary a layer: `rope_theta` (a number, or one a layer) over the first `partial_rotary_factors`[l] of the head (1 where unsaid; a whole
///    even number of channels), in pairs (i, i + half); with the config's scaling (`rope_parameters`, or the older `rope_scaling`) on the layer
///    types `yarn_only_types` names (on every layer where it names none). A llama3 scaling of factor 1, the release's, moves no frequency and is
///    described as none. `use_rope_layers` false: a layer with no positions. A scaling the list keeps from the full layers is refused beside their
///    indexer, which one reader turns by it all the same.
///  - `use_head_wise_attn_gate`: each head's output times the sigmoid of its one value of a product of the layer's normed input (`GateFrom::Head`,
///    `g_proj`), before the output product.
///  - the full layers' sparse attention (`sparse_config`, `step5_sparse`): an indexer over closed regions of positions (`IndexForm::Regions`), its
///    rotary of the layer's theta and scaling over its own channels. With no `sparse_config` the full layers attend to every key (one reader
///    refuses such a config; the other runs it so).
///  - the feed-forward: the gated SiLU MLP of `intermediate_size`, or on the layers `moe_layers_enum` names (a list in a string; every layer but
///    the first where unsaid; `moe_layer_list`, which one reader takes too, must name the same) `moe_num_experts` experts of
///    `moe_intermediate_size`: the sigmoid of the router's logits (`moe_router_activation`), the `moe_top_k` best of the scores plus the choice
///    bias (`use_moe_router_bias`, which must be true, as `need_fp32_gate`), their own scores divided by their sum (`norm_expert_weight`) and times
///    `moe_router_scaling_factor`; beside one shared expert of `share_expert_dim` (moe_intermediate_size x moe_top_k where unsaid), added in full.
///    `use_moe` is read by neither reader.
///  - `swiglu_limits` and `swiglu_limits_shared`, a limit a layer (0 or null: none) on the ACTIVATED gate, min(silu(gate), l) clamp(up, -l, l)
///    (`Clamp::Activated`): the first the routed experts', the second the shared expert's and the dense MLP's. A list that is said covers every
///    layer.
///  - the head is a matrix of its own (`tie_word_embeddings` false); the embedding as it is.
/// Stored formats: each layer's routed experts are three stacks, [experts, rows, cols] (`names::part::STEP5_MOE`). `quantization_config` (fp8, e4m3,
/// blocks of `weight_block_size`): a layer's stacks are FP8 with an fp32 scale a block of each expert's matrix (`weight_scale_inv`), but the layers
/// whose stacks `modules_to_not_convert` names, by vLLM's names of them (`moe.experts.w13_weight` the gate and the up, `moe.experts.w2_weight`
/// the down); every other product is bf16 as released, whatever the list leaves unsaid.
/// Left unread, by name: the vector `self_attn.ssmax_s` of a full layer, and the `num_nextn_predict_layers` draft layers after the model's
/// (`model.layers.{layers + j}.`); and the vision encoder and its projector, which `step5_tower` reads where the release has them.
fn step5(c: &ModelConfig) -> Result<Described> {
    let (mt, tc, prefix) = ("step5", &c.text, "model.");
    if c.nested {
        top_keys(
            &c.top,
            &c.model_type,
            &[
                "text_config",
                "vision_config",
                "quantization_config",
                "im_end_token",
                "im_patch_token",
                "im_start_token",
                "image_token_len",
                "patch_token_len",
                "understand_projector_stride",
                "use_im_start_end",
                "vision_select_layer",
                "projector_bias",
                "image_token_id",
            ],
        )?;
    }
    let k = Keys::new(tc, mt);
    for section in ["step5_sparse_config", "step3p5_sparse_config"] {
        if k.raw(section).is_some() {
            return err(format!("{mt}: {section} is not supported: the family's reader takes the sparse layout from sparse_config, and refuses this section"));
        }
    }
    // (the residual's and the norms' storage, and a key neither reader takes)
    for key in ["norm_dtype", "fp32_residual_connection", "use_moe"] {
        k.raw(key);
    }
    k.expect("att_impl_type", &Value::from("GQA"))?;
    k.expect("zero_centered", &Value::Bool(true))?;
    k.expect("tie_word_embeddings", &Value::Bool(false))?;
    k.expect("attention_bias", &Value::Bool(false))?;
    let d = k.opt_usize("hidden_size")?.unwrap_or(5120);
    let layers = k.opt_usize("num_hidden_layers")?.unwrap_or(48);
    let vocab = k.opt_usize("vocab_size")?.unwrap_or(65_536);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let mtp_layers = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(0);
    // (vLLM's class: the positions are `max_position_embeddings`, else `max_seq_len`)
    let max_pos = Some(match (k.opt_usize("max_position_embeddings")?, k.opt_usize("max_seq_len")?) {
        (Some(p), _) => p,
        (None, s) => s.unwrap_or(4096),
    });
    // (a list a layer: the model's layers', the draft layers' after them; none where unsaid or empty)
    let list = |key: &str| -> Result<Option<&Vec<Value>>> {
        match k.raw(key) {
            None => Ok(None),
            Some(Value::Array(a)) if a.is_empty() => Ok(None),
            Some(Value::Array(a)) if a.len() >= layers => Ok(Some(a)),
            Some(Value::Array(a)) => err(format!("{mt}: {key} has {} entries for {layers} layers", a.len())),
            Some(v) => err(format!("{mt}: {key} = {v} is not a list a layer")),
        }
    };
    // the two sorts of layer
    let types = match (list("layer_types")?, list("layer_types_with_mtp")?) {
        (Some(a), Some(b)) if a[..layers] != b[..layers] => {
            return err(format!("{mt}: layer_types and layer_types_with_mtp name the model's {layers} layers differently"))
        }
        (Some(a), _) | (None, Some(a)) => a,
        (None, None) => {
            return err(format!(
                "{mt}: no layer_types: one of the family's readers alternates sliding and full layers where it is unsaid, and the other reads none"
            ))
        }
    };
    let sliding: Vec<bool> = types[..layers]
        .iter()
        .enumerate()
        .map(|(l, t)| match t.as_str() {
            Some("sliding_attention") => Ok(true),
            Some("full_attention") => Ok(false),
            _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (sliding_attention or full_attention)")),
        })
        .collect::<Result<_>>()?;
    let window = k.opt_usize("sliding_window")?;
    if sliding.iter().any(|&s| s) && window.is_none_or(|w| w == 0) {
        return err(format!("{mt}: sliding_window = {window:?}, where layer_types names sliding layers: a count of positions, at least 1"));
    }
    // the heads
    let heads = k.opt_usize("num_attention_heads")?.unwrap_or(40);
    let kv = k.opt_usize("num_attention_groups")?.unwrap_or(8);
    let head_dim = k.opt_usize("head_dim")?;
    // (the sliding layers' heads: every key that says them, the same; the setting's groups and width the model's)
    let mut swa: Vec<(&str, usize)> = Vec::new();
    for key in ["num_sliding_attention_heads", "swa_num_attention_heads"] {
        swa.extend(k.opt_usize(key)?.map(|h| (key, h)));
    }
    match k.raw("attention_other_setting") {
        None => {}
        Some(Value::Object(o)) => {
            let s = Keys::new(o, &format!("{mt}: attention_other_setting"));
            s.expect("attention_type", &Value::from("sliding_attention"))?;
            if s.raw("attention_type").is_none() {
                return err(format!("{}: no attention_type (the layers the setting is of)", s.what));
            }
            swa.extend(s.opt_usize("num_attention_heads")?.map(|h| ("attention_other_setting.num_attention_heads", h)));
            s.expect("num_attention_groups", &Value::from(kv))?;
            for key in ["head_dim", "true_head_dim"] {
                match (s.opt_usize(key)?, head_dim) {
                    (None, _) => {}
                    (Some(a), Some(b)) if a == b => {}
                    (Some(a), b) => {
                        return err(format!(
                            "{}: {key} = {a} beside the model's head_dim of {b:?} is not supported: one reader takes the setting's and the other the model's",
                            s.what
                        ))
                    }
                }
            }
            s.finish()?;
        }
        Some(v) => return err(format!("{mt}: attention_other_setting = {v} is not a setting")),
    }
    if let Some(&(key, h)) = swa.iter().find(|x| x.1 != swa[0].1) {
        return err(format!(
            "{mt}: {key} = {h} beside {} = {}: the sliding layers' heads, which the family's readers take from different keys",
            swa[0].0, swa[0].1
        ));
    }
    let swa_heads = swa.first().map_or(heads, |x| x.1);
    let hd = |h: usize| head_dim.unwrap_or(d / h.max(1));
    for (key, want) in [
        ("head_dim_full_attention", hd(heads)),
        ("head_dim_sliding_attention", hd(swa_heads)),
        ("num_attention_groups_full_attention", kv),
        ("num_attention_groups_sliding_attention", kv),
    ] {
        k.expect(key, &Value::from(want))?;
    }
    for h in [heads, swa_heads] {
        if h == 0 || kv == 0 || h % kv != 0 || hd(h) == 0 || (head_dim.is_none() && d % h != 0) {
            return err(format!("{mt}: {h} heads over {kv} key-value heads of a hidden size of {d} (head_dim {head_dim:?}) are not whole heads"));
        }
    }
    // the rotary
    let thetas: Vec<f64> = match k.raw("rope_theta") {
        None => vec![500_000.0; layers],
        Some(Value::Array(_)) => list("rope_theta")?
            .ok_or_else(|| Error(format!("{mt}: rope_theta is an empty list")))?
            .iter()
            .take(layers)
            .enumerate()
            .map(|(l, v)| v.as_f64().ok_or_else(|| Error(format!("{mt}: rope_theta[{l}] = {v} is not a number"))))
            .collect::<Result<_>>()?,
        Some(_) => vec![k.f64("rope_theta")?; layers],
    };
    let partials: Vec<f64> = match list("partial_rotary_factors")? {
        None => vec![1.0; layers],
        Some(a) => a[..layers]
            .iter()
            .enumerate()
            .map(|(l, v)| v.as_f64().ok_or_else(|| Error(format!("{mt}: partial_rotary_factors[{l}] = {v} is not a number"))))
            .collect::<Result<_>>()?,
    };
    let turns: Vec<bool> = match list("use_rope_layers")? {
        None => vec![true; layers],
        Some(a) => a[..layers]
            .iter()
            .enumerate()
            .map(|(l, v)| v.as_bool().ok_or_else(|| Error(format!("{mt}: use_rope_layers[{l}] = {v} is not true or false"))))
            .collect::<Result<_>>()?,
    };
    let scaling = match (k.raw("rope_parameters"), k.raw("rope_scaling")) {
        (Some(Value::Object(o)), _) | (None, Some(Value::Object(o))) => o.clone(),
        (None, None) => Map::new(),
        (Some(v), _) | (None, Some(v)) => return err(format!("{mt}: rope parameters of {v} are not a rotary's")),
    };
    let scaled_types: Vec<&str> = match k.raw("yarn_only_types") {
        None => Vec::new(),
        Some(Value::Array(a)) => {
            a.iter().map(|v| v.as_str().ok_or_else(|| Error(format!("{mt}: yarn_only_types names {v}, not a layer type")))).collect::<Result<_>>()?
        }
        Some(v) => return err(format!("{mt}: yarn_only_types = {v} is not a list of layer types")),
    };
    // (layer l's rotary over the first `partial` of heads of `width`: the config's scaling on the layer types it is for (`whatever`: on any), the
    // layer's theta)
    let rope_for = |l: usize, width: usize, partial: f64, whatever: bool| -> Result<Rope> {
        let ty = if sliding[l] { "sliding_attention" } else { "full_attention" };
        let mut m = if whatever || scaled_types.is_empty() || scaled_types.contains(&ty) { scaling.clone() } else { Map::new() };
        m.insert("rope_theta".into(), Value::from(thetas[l]));
        m.insert("partial_rotary_factor".into(), Value::from(partial));
        let mut r = rope(&m, width, max_pos, &format!("{mt} layer {l}'s rotary"))?;
        if r.dim == 0 || r.dim % 2 != 0 || r.dim > width || r.freq_dim != r.dim {
            return err(format!(
                "{mt}: layer {l}'s rotary over {partial} of a head of {width} ({} channels, exponents over {}): a whole even number of the head's channels, \
                 the exponents over them",
                r.dim, r.freq_dim
            ));
        }
        // (a llama3 scaling of factor 1 moves no frequency)
        if matches!(r.scaling, RopeScaling::Llama3 { factor, .. } if factor == 1.0) {
            r.scaling = RopeScaling::None;
        }
        Ok(r)
    };
    let rope_of = |l: usize, width: usize, partial: f64| rope_for(l, width, partial, false);
    let gate = k.bool("use_head_wise_attn_gate", false)?.then_some(OutGate { act: Act::Sigmoid, from: GateFrom::Head, norm: None });
    let n = Norm::rms_plus_one(eps);
    // the full layers' sparse attention
    let indexer = match k.raw("sparse_config") {
        None => None,
        Some(Value::Object(o)) => Some(step5_sparse(o, mt, kv, n, eps)?),
        Some(v) => return err(format!("{mt}: sparse_config = {v} is not a section")),
    };
    // the feed-forward
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(13_312);
    let (ne, top_k, moe_inter) =
        (k.opt_usize("moe_num_experts")?.unwrap_or(16), k.opt_usize("moe_top_k")?.unwrap_or(4), k.opt_usize("moe_intermediate_size")?.unwrap_or(10_240));
    // (vLLM's class sets the one from the other)
    k.expect("num_experts_per_tok", &Value::from(top_k))?;
    let share = k.opt_usize("share_expert_dim")?.unwrap_or(moe_inter * top_k);
    let indices = |key: &str| -> Result<Option<BTreeSet<usize>>> {
        let bad = |v: &dyn std::fmt::Display| Error(format!("{mt}: {key} names {v}, not a layer"));
        let set: Vec<usize> = match k.raw(key) {
            None => return Ok(None),
            Some(Value::String(s)) => s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().map_err(|_| bad(&x))).collect::<Result<_>>()?,
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| bad(v))).collect::<Result<_>>()?,
            Some(v) => return err(format!("{mt}: {key} = {v} is not a list of layers")),
        };
        if let Some(l) = set.iter().find(|&&l| l >= layers + mtp_layers) {
            return err(format!("{mt}: {key} names layer {l} of {}", layers + mtp_layers));
        }
        Ok(Some(set.into_iter().collect()))
    };
    let moe_layers = match (indices("moe_layers_enum")?, indices("moe_layer_list")?) {
        (Some(a), Some(b)) if a != b => return err(format!("{mt}: moe_layers_enum and moe_layer_list name different layers")),
        (Some(a), _) => a,
        (None, Some(_)) => {
            return err(format!("{mt}: moe_layer_list with no moe_layers_enum: one of the family's readers takes the list and the other the default layers"))
        }
        (None, None) => (1..layers).collect(),
    };
    let any_moe = moe_layers.iter().any(|&l| l < layers);
    k.expect("moe_router_activation", &Value::from("sigmoid"))?;
    let renorm = k.bool("norm_expert_weight", true)?;
    let scale = k.opt_f64("moe_router_scaling_factor")?.unwrap_or(1.0);
    for key in ["use_moe_router_bias", "need_fp32_gate"] {
        if any_moe && !k.bool(key, false)? {
            return err(format!("{mt}: {key} is not true (false where unsaid), which the family's readers require of a model with experts"));
        }
        k.raw(key);
    }
    if any_moe && (ne == 0 || top_k == 0 || top_k > ne || moe_inter == 0 || share == 0) {
        return err(format!("{mt}: moe_top_k = {top_k} of {ne} experts of {moe_inter}, a shared expert of {share}"));
    }
    let router = Router {
        score: RouterScore::Sigmoid,
        logit_scale: 1.0,
        bias: true,
        groups: None,
        top_k,
        renorm,
        scale: scale as f32,
        hash: false,
        routers: 1,
        expert_scale: false,
        bias_on_logits: false,
        groups_zero: false,
        learned_scale: false,
        rounded: false,
        capacity: None,
    };
    // (a limit a layer: 0 and null are none)
    let limits = |key: &str| -> Result<Vec<Option<Clamp>>> {
        let Some(a) = list(key)? else { return Ok(vec![None; layers]) };
        a[..layers]
            .iter()
            .enumerate()
            .map(|(l, v)| match (v, v.as_f64()) {
                (Value::Null, _) => Ok(None),
                (_, Some(x)) if x > 0.0 && x.is_finite() => Ok(Some(Clamp::Activated(x as f32))),
                (_, Some(x)) if x.abs() < f64::MIN_POSITIVE => Ok(None),
                _ => err(format!("{mt}: {key}[{l}] = {v} is not a limit")),
            })
            .collect()
    };
    let (expert_limits, shared_limits) = (limits("swiglu_limits")?, limits("swiglu_limits_shared")?);
    let silu = |clamp: Option<Clamp>| Mlp { clamp, ..Mlp::gated(Act::Silu) };
    k.raw("quantization_config");
    let fp8 = Fp8::parse(c.top.get("quantization_config").or(tc.get("quantization_config")), mt)?;
    let cv = &names::STEP5;
    let (mut blocks, mut roles, mut shapes, mut scales) = (Vec::new(), Vec::new(), BTreeMap::new(), BTreeMap::new());
    let mut first_rope = None;
    for l in 0..layers {
        let h = if sliding[l] { swa_heads } else { heads };
        let w = hd(h);
        let rp = if turns[l] { Some(rope_of(l, w, partials[l])?) } else { None };
        let ix = indexer.clone().filter(|_| !sliding[l]);
        if let Some(ix) = &ix {
            if rp.is_none() {
                return err(format!(
                    "{mt}: layer {l} is a full layer with the sparse indexer and no rotary (use_rope_layers), which the family's reader refuses"
                ));
            }
            // (the indexer's own rotary: its channels of its heads, by the layer's theta and scaling, the span the reader's arithmetic gives it)
            let part = ix.rope as f64 / ix.head_dim as f64;
            let turned = rope_of(l, ix.head_dim, part)?;
            if turned.dim != ix.rope {
                return err(format!(
                    "{mt}: layer {l}'s indexer turns {} of its heads' {} channels, which the reader's arithmetic makes {}: not supported",
                    ix.rope, ix.head_dim, turned.dim
                ));
            }
            // (one reader gives the indexer's rotary the config's scaling whatever layer types it is for, the other on those types alone)
            if rope_for(l, ix.head_dim, part, true)?.scaling != turned.scaling {
                return err(format!(
                    "{mt}: a rotary scaling that yarn_only_types keeps from the full layers is not supported beside their sparse indexer: one of the \
                     family's readers turns the indexer by it all the same, and the other does not"
                ));
            }
        }
        first_rope = first_rope.or(rp.clone());
        let a = Attn {
            heads: h,
            kv_heads: kv,
            head_dim: w,
            v_head_dim: w,
            window: if sliding[l] { window } else { None },
            sinks: false,
            rope: rp,
            q_norm: Some(n),
            k_norm: Some(n),
            v_norm: None,
            gate,
            softcap: None,
            bias: false,
            scale: (w as f32).powf(-0.5),
            k_eq_v: false,
            indexer: ix.clone(),
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = cv.layer(prefix, l);
        let mut ar = names::roles(part::STEP5_ATTN, &p, 0, |r| r != "g" || gate.is_some());
        let (q, kvw) = (h * w, kv * w);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("o", vec![d, q]),
                ("q_norm", vec![w]),
                ("k_norm", vec![w]),
                ("g", vec![h, d]),
            ],
        );
        if let Some(ix) = &ix {
            let ir = names::roles(part::STEP5_INDEXER, &p, 0, all);
            let id = ix.head_dim;
            shape_roles(
                &mut shapes,
                &ir,
                &[
                    ("index_q", vec![ix.heads * id, d]),
                    ("index_k", vec![id, d]),
                    ("index_z", vec![id, d]),
                    ("index_w", vec![ix.heads, d]),
                    ("index_q_norm", vec![id]),
                    ("index_k_norm", vec![id]),
                    ("index_k_norm_bias", vec![id]),
                ],
            );
            ar.extend(ir);
        }
        blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        let (fr, body) = if moe_layers.contains(&l) {
            let fr = names::roles(part::STEP5_MOE, &p, 0, all);
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("norm_in", vec![d]),
                    ("router", vec![ne, d]),
                    ("choice_bias", vec![ne]),
                    ("shared_gate", vec![share, d]),
                    ("shared_up", vec![share, d]),
                    ("shared_down", vec![d, share]),
                ],
            );
            // (the routed experts' three stacks as stored, and where the config says they are FP8 each one's scales, a block of each expert's matrix;
            // the list of what is not FP8 names a layer's gate and up together and its down, by vLLM's names of them)
            for (role, shape, module) in [("experts_gate_up", [ne, moe_inter, d], "w13_weight"), ("experts_down", [ne, d, moe_inter], "w2_weight")] {
                let held = fp8.as_ref().filter(|f| f.holds(&format!("{p}.moe.experts.{module}")));
                for w in fr.iter().filter(|(r, _)| r == role).flat_map(|(_, s)| s.names()) {
                    if let Some(f) = held {
                        if f.block == 0 || shape[1] % f.block != 0 || shape[2] % f.block != 0 {
                            return err(format!("{mt}: {w} of {shape:?} in FP8 blocks of {}: whole blocks of each expert's matrix", f.block));
                        }
                        let s = format!("{w}_scale_inv");
                        shapes.insert(s.clone(), vec![ne, shape[1] / f.block, shape[2] / f.block]);
                        scales.insert(w.clone(), s);
                    }
                    shapes.insert(w, shape.to_vec());
                }
            }
            let m = Moe {
                router: router.clone(),
                experts: ne,
                expert: silu(expert_limits[l]),
                shared: Some(silu(shared_limits[l])),
                shared_gate: false,
                shared_average: false,
                experts_from: None,
                latent: None,
                zero_experts: 0,
                input_of: None,
                sink: 0,
                out_norm: None,
                conv: None,
            };
            (fr, Ffn::Moe(m))
        } else {
            let fr = names::roles(part::MLP, &p, 0, all);
            shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            (fr, Ffn::Mlp(silu(shared_limits[l])))
        };
        blocks.push(Block { norm_in: n, body: Body::Ffn(body), norm_out: None, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head {
            tied: false,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::None,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: first_rope,
    };
    let mut out = finish(&k, desc, cv, prefix, roles, mtp_layers)?;
    for name in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        shapes.insert(name.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![d]);
    // (the draft layers after the model's, by their numbers)
    out.unread.extend((0..mtp_layers).map(|j| format!("{}.", cv.layer(prefix, layers + j))));
    (out.shapes, out.scales) = (shapes, scales);
    out.fp8_block = fp8.map(|f| f.block);
    Ok(out)
}

/// Inkling 2's model types (Inkling-2-Small: `inkling2`; Inkling-2-Mini, its looped layers: `inkling2_loop`), and their text models' types.
pub const INKLING2: &[&str] = &["inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text"];

/// The refusal of Inkling 2 Mini's stored form (`quantization_config`'s `quant_method` "modelopt", `quant_algo` "NVFP4"): the experts of its first
/// twenty layers are NVFP4 as modelopt writes it and those of its last four MXFP8, and the config names neither the layers nor the scales. Its release's
/// header: layers 0 to 19 hold `mlp.experts.w13_weight` and `w2_weight` as U8 [128 experts, rows, columns / 2] beside `X_scale` F8_E4M3 [128, rows,
/// columns / 16], `X_amax` F32 [128] and `X_outer_scale_denominator` F32 [1]; layers 20 to 23 the MXFP8 this builder reads for Inkling 2 (`X` F8_E4M3,
/// `X_scale` U8 a run of 32). The quantized checkpoints' reader (`crate::quantized`) reads ModelOpt's NVFP4 a module at a time (`X.weight`,
/// `X.weight_scale`, one `X.weight_scale_2` a matrix), not experts stacked a layer with a factor an expert, and no checkpoint of two stored forms.
pub const INKLING2_MODELOPT_NOT_READ: &str =
    "experts stored by modelopt as NVFP4 (two 4-bit codes a byte, an E4M3 scale a run of 16 of a row in X_scale, and an fp32 factor an expert, X_amax over \
     X_outer_scale_denominator) on some layers and as MXFP8 on the others, which no loader reads yet: a weight is its code times its run's scale, exact \
     in bf16, times its expert's factor, which is not, so the factor has to be held beside the experts and applied in their products, which no \
     operation of the experts does; a bf16 copy of the release (every tensor BF16 or F32 under the release's names, no quantization_config) runs, \
     and `glyd run` and `serve` make that copy of the release first, each weight its code times its scales rounded to bf16 once";

/// Inkling (`inkling_mm_model`, whose `text_config` names no type; Inkling and Inkling-Small), its text model read as transformers' `inkling` reads the
/// release's config, and SGLang's and vLLM's readers with it. A layer is two blocks, each after an RMS norm (`attn_norm`, `mlp_norm`) and added plainly:
///  - the attention: on sliding layers (`local_layer_ids`; else `layer_types` "hybrid_sliding"; else every layer but each sixth) `swa_num_attention_heads`
///    over `swa_num_key_value_heads` of `swa_head_dim`, windowed over `sliding_window_size` positions; on the others `num_attention_heads` over
///    `num_key_value_heads` of `head_dim`, over the whole context. No rotary: relative-position logits (`Attn::rel`, `d_rel` values a head mixing a bank
///    of biases by distance over the window on sliding layers, over `rel_extent` positions on the others); the queries and keys normed a head by RMS norms
///    times their weight, the scores times 1 / head_dim; on the layers over the whole context, where `log_scaling_n_floor` is set, the queries and the bias
///    times the log-scaled temperature (`Attn::log_scale`, `log_scaling_alpha`); the keys and values each through a short convolution with its residual
///    after its product, and the output after `o` through another (`Attn::conv`, `sconv_kernel_size` taps);
///  - the feed-forward: on the first `dense_mlp_idx` layers (or by `mlp_layer_types`) a gated SiLU MLP times its learned scalar (`Mlp::out_scale`); on
///    the others `n_routed_experts` gated SiLU experts, `num_experts_per_tok` a token by their sigmoid scores plus the choice bias, beside the
///    `n_shared_experts` shared experts, which the router scores after the routed ones and every token takes (`Moe::sink`): each weight the score over
///    the sum of the chosen and the shared ones' scores, times `route_scale` and the router's learned scalar (`Router::learned_scale`). Its gate and up
///    are one matrix of their rows interleaved (`Source::Deinterleaved`). Where the config gives `dense_intermediate_size`, that is the dense MLP's
///    width and `intermediate_size` the experts' (the checkpoints' form; transformers swaps them so); else `intermediate_size` and
///    `moe_intermediate_size`. Either through a short convolution with its residual after it (`Mlp::conv`, `Moe::conv`).
///  - the embedding normed by an RMS norm times its weight (`Embed::norm`, the model's role `embed_norm`); the head its own matrix (`unembed`), the
///    final normed state divided by `logits_mup_width_multiplier` before it (`Head::scale`).
/// The keys transformers' reader builds its part for whatever they say (`use_embed_norm`, `use_sconv`, `shared_expert_sink`, `norm_after_topk`,
/// `use_global_scale`, `use_gate_bias`) are required true. The head's rows past `unpadded_vocab_size` are padding: transformers' reader cuts the logits
/// there, so their entries are never written (`Head::masked`). The towers (`model.visual.`, `model.audio.`) and the draft layers (`model.mtp.`) are not
/// read.
fn inkling(c: &ModelConfig) -> Result<Described> {
    let (tc, mt) = (&c.text, if c.nested { c.model_type.as_str() } else { c.text_type.as_str() });
    if c.nested {
        top_keys(&c.top, mt, &["text_config", "vision_config", "audio_config", "mtp_config", "tie_word_embeddings"])?;
    }
    let k = Keys::new(tc, mt);
    let (d, n, vocab, eps, tied) = common(&k, c.top.get("tie_word_embeddings").and_then(Value::as_bool))?;
    if tied {
        return err(format!("{mt}: a head tied to the embedding, which no reader of the family ties"));
    }
    k.expect("q_bias", &Value::Bool(false))?;
    k.expect("o_bias", &Value::Bool(false))?;
    k.expect("hidden_act", &Value::from("silu"))?;
    k.expect("gate_activation", &Value::from("sigmoid"))?;
    if let Some(cap) = k.opt_f64("final_logit_softcapping")? {
        return err(format!("{mt}: final_logit_softcapping = {cap}, which transformers' reader of the family does not apply"));
    }
    for key in ["use_embed_norm", "use_sconv", "shared_expert_sink", "norm_after_topk", "use_global_scale", "use_gate_bias"] {
        if !k.bool(key, true)? {
            return err(format!("{mt}: {key} = false, where transformers' reader of the family builds the part whatever the key says"));
        }
    }
    // (the draft layers' keys and the router's own norm's eps, which no reader applies: read, their tensors left by name)
    for key in ["num_mtp_layers", "rms_norm_eps_moe_gate"] {
        k.raw(key);
    }
    k.bool("chain_hidden_post_norm", false)?;
    k.bool("mtp_hidden_states_first", true)?;
    k.raw("mtp_local_layer_ids");
    let mtp_layers = c.top.get("mtp_config").and_then(|m| m.get("num_nextn_predict_layers")).and_then(Value::as_u64).unwrap_or(0) as usize;
    k.opt_usize("model_max_length")?;
    let (heads, kv, hd) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?, k.opt_usize("head_dim")?.unwrap_or(128));
    let (sheads, skv, shd) = (
        k.opt_usize("swa_num_attention_heads")?.unwrap_or(64),
        k.opt_usize("swa_num_key_value_heads")?.unwrap_or(16),
        k.opt_usize("swa_head_dim")?.unwrap_or(128),
    );
    for (q, kvh, what) in [(heads, kv, "the full layers'"), (sheads, skv, "the sliding layers'")] {
        if kvh == 0 || q % kvh != 0 {
            return err(format!("{mt}: {what} {q} query heads over {kvh} key-value heads: not a whole number of query heads a key-value head"));
        }
    }
    let window = k.opt_usize("sliding_window_size")?.unwrap_or(512);
    let (d_rel, extent) = (k.opt_usize("d_rel")?.unwrap_or(16), k.opt_usize("rel_extent")?.unwrap_or(1024));
    let log_floor = k.opt_f64("log_scaling_n_floor")?;
    let alpha = k.opt_f64("log_scaling_alpha")?.unwrap_or(0.1);
    if log_floor.is_some_and(|f| !(f > 0.0 && f.is_finite())) || window == 0 || d_rel == 0 || extent == 0 {
        return err(format!(
            "{mt}: log_scaling_n_floor = {log_floor:?}, sliding_window_size = {window}, d_rel = {d_rel}, rel_extent = {extent}: a floor above 0, a window and a bank"
        ));
    }
    let taps = match (k.opt_usize("sconv_kernel_size")?, k.opt_usize("conv_kernel_size")?) {
        (Some(a), Some(b)) if a != b => return err(format!("{mt}: sconv_kernel_size = {a} beside conv_kernel_size = {b}, two names of one width")),
        (a, b) => a.or(b).unwrap_or(4),
    };
    if taps == 0 {
        return err(format!("{mt}: sconv_kernel_size = 0, where a short convolution has a tap or more"));
    }
    let conv = ConvRes::plain(taps);
    // (the sliding layers: `layer_types`, else `local_layer_ids`, else every layer but each sixth)
    let sliding: Vec<bool> = match (k.raw("layer_types"), k.raw("local_layer_ids")) {
        (Some(_), _) => per_layer(&k, "layer_types", n)?
            .iter()
            .enumerate()
            .map(|(i, t)| match t.as_str() {
                Some("hybrid_sliding") => Ok(true),
                Some("hybrid") => Ok(false),
                _ => err(format!("{mt}: layer_types[{i}] = {t}, where a layer is hybrid or hybrid_sliding")),
            })
            .collect::<Result<_>>()?,
        (None, Some(Value::Array(ids))) => {
            let ids: Vec<usize> = ids
                .iter()
                .map(|v| v.as_u64().map(|x| x as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| Error(format!("{mt}: local_layer_ids is not a list of layers")))?;
            if ids.iter().any(|&i| i >= n) {
                return err(format!("{mt}: local_layer_ids {ids:?} past the {n} layers"));
            }
            (0..n).map(|i| ids.contains(&i)).collect()
        }
        (None, Some(v)) => return err(format!("{mt}: local_layer_ids = {v}, not a list of layers")),
        (None, None) => (0..n).map(|i| (i + 1) % 6 != 0).collect(),
    };
    // (the dense layers: `mlp_layer_types`, else the first `dense_mlp_idx`, which transformers leaves where the list is given)
    let first_dense = k.opt_usize("dense_mlp_idx")?.unwrap_or(0);
    let dense: Vec<bool> = match k.raw("mlp_layer_types") {
        Some(_) => per_layer(&k, "mlp_layer_types", n)?
            .iter()
            .enumerate()
            .map(|(i, t)| match t.as_str() {
                Some("dense") => Ok(true),
                Some("sparse") => Ok(false),
                _ => err(format!("{mt}: mlp_layer_types[{i}] = {t}, where a layer is dense or sparse")),
            })
            .collect::<Result<_>>()?,
        None => (0..n).map(|i| i < first_dense).collect(),
    };
    // (the widths: a checkpoint's `dense_intermediate_size` is the dense MLP's, its `intermediate_size` then the experts')
    let (inter, moe_inter) = match (k.opt_usize("dense_intermediate_size")?, k.opt_usize("intermediate_size")?, k.opt_usize("moe_intermediate_size")?) {
        (Some(_), _, Some(m)) => {
            return err(format!("{mt}: moe_intermediate_size = {m} beside dense_intermediate_size, where intermediate_size is then the experts' width"));
        }
        (Some(di), Some(i), None) => (di, i),
        // (transformers' class then takes its own `intermediate_size`, 24,576, for the experts')
        (Some(di), None, None) => (di, 24_576),
        (None, i, m) => (i.unwrap_or(24_576), m.unwrap_or(3072)),
    };
    let (ne, top_k, ns) =
        (k.opt_usize("n_routed_experts")?.unwrap_or(256), k.opt_usize("num_experts_per_tok")?.unwrap_or(6), k.opt_usize("n_shared_experts")?.unwrap_or(2));
    if dense.iter().any(|x| !x) && (top_k == 0 || top_k > ne) {
        return err(format!("{mt}: num_experts_per_tok = {top_k} of {ne} experts"));
    }
    let route_scale = k.opt_f64("route_scale")?.unwrap_or(8.0) as f32;
    let mup = k.opt_f64("logits_mup_width_multiplier")?.unwrap_or(24.0);
    if !(mup > 0.0 && mup.is_finite()) {
        return err(format!("{mt}: logits_mup_width_multiplier = {mup}, which the final state is divided by"));
    }
    // (the head's rows past the unpadded vocabulary are padding, which the family's readers drop: never written, `Head::masked`)
    let unpadded = k.opt_usize("unpadded_vocab_size")?.unwrap_or(vocab);
    if unpadded > vocab || unpadded == 0 {
        return err(format!("{mt}: unpadded_vocab_size = {unpadded} of vocab_size = {vocab}"));
    }
    let masked = (unpadded < vocab).then_some((unpadded as u32, vocab as u32));
    let rms = Norm::rms(eps);
    let silu = Mlp::gated(Act::Silu);
    let router = Router {
        score: RouterScore::Sigmoid,
        logit_scale: 1.0,
        bias: true,
        groups: None,
        top_k,
        renorm: true,
        scale: route_scale,
        hash: false,
        routers: 1,
        expert_scale: false,
        bias_on_logits: false,
        groups_zero: false,
        learned_scale: true,
        rounded: false,
        capacity: None,
    };
    let (mut blocks, mut roles, mut shapes) = (Vec::with_capacity(2 * n), Vec::with_capacity(2 * n), BTreeMap::new());
    for l in 0..n {
        let p = names::INKLING.layer("", l);
        let sl = sliding[l];
        let (nq, nk, hdl) = if sl { (sheads, skv, shd) } else { (heads, kv, hd) };
        let rel = RelPos { dim: d_rel, extent: if sl { window } else { extent } };
        let a = Attn {
            heads: nq,
            kv_heads: nk,
            head_dim: hdl,
            v_head_dim: hdl,
            window: sl.then_some(window),
            sinks: false,
            rope: None,
            q_norm: Some(rms),
            k_norm: Some(rms),
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: 1.0 / hdl as f32,
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::Flash,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: Some(rel),
            log_scale: log_floor.filter(|_| !sl).map(|f| (alpha as f32, f as f32)),
            conv: Some(conv),
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let ar = names::roles(part::INKLING_ATTN, &p, 0, all);
        let (q, kvw) = (nq * hdl, nk * hdl);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("rel", vec![nq * d_rel, d]),
                ("o", vec![d, q]),
                ("q_norm", vec![hdl]),
                ("k_norm", vec![hdl]),
                ("k_conv", vec![kvw, 1, taps]),
                ("v_conv", vec![kvw, 1, taps]),
                ("rel_table", vec![d_rel, rel.extent]),
                ("o_conv", vec![d, 1, taps]),
            ],
        );
        blocks.push(Block { norm_in: rms, body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        let (fr, ffn) = if dense[l] {
            let fr = names::roles(part::INKLING_MLP, &p, 0, all);
            shape_roles(
                &mut shapes,
                &fr,
                &[("norm_in", vec![d]), ("gate_up", vec![2 * inter, d]), ("down", vec![d, inter]), ("out_scale", vec![1]), ("out_conv", vec![d, 1, taps])],
            );
            (fr, Ffn::Mlp(Mlp { out_scale: true, conv: Some(conv), ..silu }))
        } else {
            let fr = names::roles(part::INKLING_MOE, &p, 0, |r| ns > 0 || !r.starts_with("sink_"));
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("norm_in", vec![d]),
                    ("router", vec![ne + ns, d]),
                    ("choice_bias", vec![ne]),
                    ("router_scale", vec![1]),
                    ("experts_gate_up", vec![ne, 2 * moe_inter, d]),
                    ("experts_down", vec![ne, d, moe_inter]),
                    ("sink_gate_up", vec![ns, 2 * moe_inter, d]),
                    ("sink_down", vec![ns, d, moe_inter]),
                    ("out_conv", vec![d, 1, taps]),
                ],
            );
            let moe = Moe {
                router: router.clone(),
                experts: ne,
                expert: silu,
                shared: None,
                shared_gate: false,
                latent: None,
                shared_average: false,
                experts_from: None,
                zero_experts: 0,
                input_of: None,
                sink: ns,
                out_norm: None,
                conv: Some(conv),
            };
            (fr, Ffn::Moe(moe))
        };
        blocks.push(Block { norm_in: rms, body: Body::Ffn(ffn), norm_out: None, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: Some(rms), streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: rms,
        // (the final normed state divided by the width's multiplier before the head's bf16 product: the logits times its inverse, rounded once)
        head: Head {
            tied: false,
            softcap: None,
            scale: (1.0 / mup) as f32,
            collapse: Collapse::None,
            rounding: Rounding::Once,
            correction: false,
            vocab_scale: None,
            masked,
        },
        mtp: Vec::new(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, &names::INKLING, "", roles, mtp_layers)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    shapes.extend(out.extra.iter().flat_map(|(_, s)| s.names()).map(|nm| (nm, vec![d])));
    out.shapes = shapes;
    Ok(out)
}

/// Inkling 2 (`inkling2`, Inkling2ForConditionalGeneration: Inkling-2-Small; its text model's type `inkling2_text`), its text model read as transformers'
/// `inkling2` reads the release's config (llama.cpp's converter and SGLang's reader beside it). A layer is an attention and a block of experts, each of
/// them a block of the block attention residuals (`DepthMixP::normed`): the residual is the embedding and the sums of the groups of
/// `n_layers_per_attn_res_block` layers before (the sources), and the partial sum of the open group; each block reads the normed mix of them all by a
/// learned query of its own (`attn_res.attn_queries.{l - 1}`, `attn_res.mlp_queries.{l}`), the first layer's attention the embedding as it is; a layer
/// whose number is a multiple of the group's length closes the group (its attention's input is the mix before it closes) and its attention's output opens
/// the next one; the final norm reads the mix by `attn_res.output_query` (`Collapse::NormedMix`).
///  - the attention: on sliding layers (`layer_types` "hybrid_sliding", else `local_layer_ids`, else every layer but each sixth) `swa_num_attention_heads`
///    over `swa_num_key_value_heads` of `swa_head_dim`, windowed over `sliding_window_size` positions, after an RMS norm times its weight (`attn_norm`); on
///    the others `num_attention_heads` over `num_key_value_heads` of `head_dim` over the whole context, its queries', keys' and values' inputs three mixes
///    (`DepthMixP::queries` 3), each normed by its own weight (`q_input_norm`, `k_input_norm`, `v_input_norm`: `Attn::kv_in`). No rotary: the relative
///    logits (`Attn::rel`, `d_rel` values a head, over the window on sliding layers and `rel_extent` on the full ones); queries, keys and relative states
///    clipped to an L2 length after a learned scale (`Attn::clip`: `qk_l2_clip_threshold`, `rel_l2_clip_threshold`); the values normed with no weight
///    (`use_value_norm_no_gamma`); the scores times 1 / sqrt(head_dim); on the full layers the log-scaled temperature (`Attn::log_scale`); a sink of each
///    token's own product (`Attn::token_sinks`) and an output gate, the sigmoid of a product of the input a channel; the keys and values each through a
///    short convolution of `sconv_kernel_size` taps with its residual, divided by sqrt(taps + 1) (`ConvRes::scaled`), on the full layers a dynamic one
///    whose taps are each token's own product plus static ones, divided by sqrt(2 taps + 1) (`Attn::kv_dyn`); the output after `o` through a scaled one;
///  - the experts: `n_routed_experts` of `intermediate_size` (transformers' `moe_intermediate_size`), the soft-capped SwiGLU (Kimi-K3's situ, `Act::Situ`:
///    `mlp_gate_softcap`, `mlp_up_softcap`), `num_experts_per_tok` a token by their sigmoid scores plus the choice bias, the chosen scores divided by their
///    sum, times `route_scale`, after an RMS norm (`mlp_norm`); their gate and up one matrix of their rows interleaved (`Source::Deinterleaved`); the
///    block's output through a scaled short convolution;
///  - the embedding normed by an RMS norm times its weight (`embed_norm`); the head its own matrix (`unembed`), the logits soft-capped at
///    `final_logit_softcapping`.
///
/// Required as transformers builds the part whatever the key says: `attn_res_normalize_values`, `use_value_norm_no_gamma`, `use_gate_bias` true;
/// `n_shared_experts` 0; `q_bias`, `o_bias`, `pre_norm_pre_affine`, `final_norm_pre_affine` false. The head's rows past `unpadded_vocab_size` are padding the readers drop on load: never written (`Head::masked`). Stored
/// formats (`quantization_config`): the release's `fp8` of a scale a run of 32 columns of a row (`weight_block_size` [1, 32], `scale_fmt` ue8m0) on the
/// experts alone (`modules_to_not_convert` the attention and the head), each stack's scales beside it (`X_scale`). Left unread, by name: the draft
/// layers (`mtp_config`: `layers.`, `markov_head.` and their own tensors at the top). The vision tower (`model.visual.`) is `inkling2_tower`'s.
///
/// The Mini size (`inkling2_loop`, transformers' `Inkling2LoopTextConfig`: 24 heads, a floor of 8,192, 128 experts of 1,152 where a key is not given)
/// loops its middle layers (`loop_config`'s `core_start` to `core_end`, 6 to 18, in `num_passes`, 3; transformers' `loop_layer_index_start`,
/// `loop_layer_index_end`, `loop_num_passes`; whole groups of the depth mix's layers, after the first): `kinds::Looped` over those layers' blocks with
/// `Between::Messages` of `gate_rank` (64; `loop_gate_rank`). A looped layer's gates are `controllers.{attn,k,v,mlp}.{down,forget,gain}_weight` (the
/// attention block's roles `msg_`, `msg_k_`, `msg_v_` and the experts' block's `msg_`), and the messages' queries the model's roles `msg_queries`
/// and `msg_kv_queries` (`middle_cycle_cross_pass_queries`, `middle_cycle_cross_pass_kv_queries`, each [2 layers of the run, hidden]: transformers'
/// `Inkling2LoopMergeMessageQueries` reads a layer's two rows of the first as its queries' and its feed-forward's, of the second as its keys' and its
/// values'). `is_varloop` true is refused, and the release's stored form (`INKLING2_MODELOPT_NOT_READ`).
fn inkling2(c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{Between, DepthMixP, L2Clip, Looped, PassCache};
    let (tc, mt) = (&c.text, if c.nested { c.model_type.as_str() } else { c.text_type.as_str() });
    // (the Mini size: its classes' own defaults, and its looped layers)
    let mini = c.model_type.starts_with("inkling2_loop") || c.text_type.starts_with("inkling2_loop");
    if c.nested {
        top_keys(&c.top, mt, &["text_config", "vision_config", "image_token_id", "mtp_config", "quantization_config", "tie_word_embeddings"])?;
    }
    let k = Keys::new(tc, mt);
    let (d, n, vocab, eps, tied) = common(&k, c.top.get("tie_word_embeddings").and_then(Value::as_bool))?;
    if tied {
        return err(format!("{mt}: a head tied to the embedding, which no reader of the family ties"));
    }
    k.expect("q_bias", &Value::Bool(false))?;
    k.expect("o_bias", &Value::Bool(false))?;
    k.expect("hidden_act", &Value::from("silu"))?;
    k.expect("scoring_func", &Value::from("sigmoid"))?;
    k.expect("n_shared_experts", &Value::from(0))?;
    for (key, want) in [
        ("attn_res_normalize_values", true),
        ("use_value_norm_no_gamma", true),
        ("use_gate_bias", true),
        ("pre_norm_pre_affine", false),
        ("final_norm_pre_affine", false),
    ] {
        if k.bool(key, want)? != want {
            return err(format!("{mt}: {key} = {}, where transformers' reader of the family builds the part as {want} whatever the key says", !want));
        }
    }
    k.opt_usize("model_max_length")?;
    let (heads, kv, hd) = (
        k.opt_usize("num_attention_heads")?.unwrap_or(if mini { 24 } else { 48 }),
        k.opt_usize("num_key_value_heads")?.unwrap_or(8),
        k.opt_usize("head_dim")?.unwrap_or(128),
    );
    let (sheads, skv, shd) = (
        k.opt_usize("swa_num_attention_heads")?.unwrap_or(if mini { 24 } else { 48 }),
        k.opt_usize("swa_num_key_value_heads")?.unwrap_or(8),
        k.opt_usize("swa_head_dim")?.unwrap_or(128),
    );
    for (q, kvh, what) in [(heads, kv, "the full layers'"), (sheads, skv, "the sliding layers'")] {
        if kvh == 0 || q % kvh != 0 {
            return err(format!("{mt}: {what} {q} query heads over {kvh} key-value heads: not a whole number of query heads a key-value head"));
        }
    }
    let window = k.opt_usize("sliding_window_size")?.unwrap_or(1024);
    let (d_rel, extent) = (k.opt_usize("d_rel")?.unwrap_or(16), k.opt_usize("rel_extent")?.unwrap_or(1024));
    let floor = k.opt_f64("log_scaling_n_floor")?.unwrap_or(if mini { 8192.0 } else { 128_000.0 });
    let alpha = k.opt_f64("log_scaling_alpha")?.unwrap_or(0.1);
    let (qk_clip, rel_clip) = (k.opt_f64("qk_l2_clip_threshold")?.unwrap_or(22.627_416_997_969_522), k.opt_f64("rel_l2_clip_threshold")?.unwrap_or(8.0));
    let group = k.opt_usize("n_layers_per_attn_res_block")?.unwrap_or(6);
    let (gate_cap, up_cap) = (k.opt_f64("mlp_gate_softcap")?.unwrap_or(4.0), k.opt_f64("mlp_up_softcap")?.unwrap_or(25.0));
    let cap = k.opt_f64("final_logit_softcapping")?.unwrap_or(30.0);
    let positive = |x: f64| x > 0.0 && x.is_finite();
    if !(positive(floor) && positive(qk_clip) && positive(rel_clip) && positive(gate_cap) && positive(up_cap) && positive(cap))
        || window == 0
        || d_rel == 0
        || extent == 0
        || group == 0
    {
        return err(format!(
            "{mt}: log_scaling_n_floor {floor}, the clips {qk_clip} and {rel_clip}, the soft-caps {gate_cap}, {up_cap} and {cap}, sliding_window_size \
             {window}, d_rel {d_rel}, rel_extent {extent}, n_layers_per_attn_res_block {group}: each above 0"
        ));
    }
    let taps = match (k.opt_usize("sconv_kernel_size")?, k.opt_usize("conv_kernel_size")?) {
        (Some(a), Some(b)) if a != b => return err(format!("{mt}: sconv_kernel_size = {a} beside conv_kernel_size = {b}, two names of one width")),
        (a, b) => a.or(b).unwrap_or(4),
    };
    if taps == 0 {
        return err(format!("{mt}: sconv_kernel_size = 0, where a short convolution has a tap or more"));
    }
    let conv = ConvRes { taps, scaled: true };
    let sliding: Vec<bool> = match (k.raw("layer_types"), k.raw("local_layer_ids")) {
        (Some(_), _) => per_layer(&k, "layer_types", n)?
            .iter()
            .enumerate()
            .map(|(i, t)| match t.as_str() {
                Some("hybrid_sliding") => Ok(true),
                Some("hybrid") => Ok(false),
                _ => err(format!("{mt}: layer_types[{i}] = {t}, where a layer is hybrid or hybrid_sliding")),
            })
            .collect::<Result<_>>()?,
        (None, Some(Value::Array(ids))) => {
            let ids: Vec<usize> = ids
                .iter()
                .map(|v| v.as_u64().map(|x| x as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| Error(format!("{mt}: local_layer_ids is not a list of layers")))?;
            if ids.iter().any(|&i| i >= n) {
                return err(format!("{mt}: local_layer_ids {ids:?} past the {n} layers"));
            }
            (0..n).map(|i| ids.contains(&i)).collect()
        }
        (None, Some(v)) => return err(format!("{mt}: local_layer_ids = {v}, not a list of layers")),
        (None, None) => (0..n).map(|i| (i + 1) % 6 != 0).collect(),
    };
    // (the experts' width: `intermediate_size`, which transformers names `moe_intermediate_size`)
    let inter = match (k.opt_usize("intermediate_size")?, k.opt_usize("moe_intermediate_size")?) {
        (Some(a), Some(b)) if a != b => {
            return err(format!("{mt}: intermediate_size = {a} beside moe_intermediate_size = {b}, two names of the experts' width"))
        }
        (a, b) => a.or(b).unwrap_or(if mini { 1152 } else { 2304 }),
    };
    let (ne, top_k) = (k.opt_usize("n_routed_experts")?.unwrap_or(if mini { 128 } else { 384 }), k.opt_usize("num_experts_per_tok")?.unwrap_or(8));
    if top_k == 0 || top_k > ne {
        return err(format!("{mt}: num_experts_per_tok = {top_k} of {ne} experts"));
    }
    let route_scale = k.opt_f64("route_scale")?.unwrap_or(8.0) as f32;
    // (the head's rows past the unpadded vocabulary are padding, which the family's readers drop: never written, `Head::masked`)
    let unpadded = k.opt_usize("unpadded_vocab_size")?.unwrap_or(vocab);
    if unpadded > vocab || unpadded == 0 {
        return err(format!("{mt}: unpadded_vocab_size = {unpadded} of vocab_size = {vocab}"));
    }
    let masked = (unpadded < vocab).then_some((unpadded as u32, vocab as u32));
    // (the draft layers: counted, their tensors left)
    let mtp_layers = c.top.get("mtp_config").and_then(|m| m.get("num_hidden_layers")).and_then(Value::as_u64).unwrap_or(0) as usize;
    // (the Mini size's looped layers: the release's `loop_config`, or the keys transformers' class reads; the other size has none)
    let looped = match mini {
        false => None,
        true => {
            let what = format!("{mt}: loop_config");
            let given = match k.raw("loop_config") {
                None => None,
                Some(Value::Object(o)) => Some(o),
                Some(v) => return err(format!("{what} = {v} is not an object")),
            };
            let lk = given.map(|o| Keys::new(o, &what));
            // (a key of `loop_config`, else transformers' key of the text model, else its class's default; the two names of one value agree)
            let read = |inner: &str, outer: &str, default: usize| -> Result<usize> {
                let (a, b) = (lk.as_ref().map(|l| l.opt_usize(inner)).transpose()?.flatten(), k.opt_usize(outer)?);
                match (a, b) {
                    (Some(a), Some(b)) if a != b => err(format!("{what}: {inner} = {a} beside {outer} = {b}, two names of one value")),
                    (a, b) => Ok(a.or(b).unwrap_or(default)),
                }
            };
            let (a, b) = (read("core_start", "loop_layer_index_start", 6)?, read("core_end", "loop_layer_index_end", 18)?);
            let (passes, rank) = (read("num_passes", "loop_num_passes", 3)?, read("gate_rank", "loop_gate_rank", 64)?);
            if let Some(l) = &lk {
                // (a checkpoint served at another number of passes than its own, which no released one is)
                if l.bool("is_varloop", false)? {
                    return err(format!("{what}: is_varloop = true, a loop served at a number of passes that is not the checkpoint's, which is not built"));
                }
                l.finish()?;
            }
            if a == 0 || a >= b || b > n || a % group != 0 || b % group != 0 || passes == 0 || rank == 0 {
                return err(format!(
                    "{what}: layers {a}..{b} of {n} in {passes} passes through gates of rank {rank}, where the run is whole groups of {group} layers after \
                     the first, run once or more, and a gate has a rank"
                ));
            }
            // (a run that runs once is no loop: its layers are the other size's, and its gates and queries are read by nothing)
            (passes > 1).then_some((a, b, passes, rank))
        }
    };
    // (the stored formats: the release's FP8 experts, a byte's power-of-two scale a run of 32 of a row)
    let fp8_experts = match c.top.get("quantization_config").or(k.raw("quantization_config")) {
        None => false,
        Some(q) => {
            let what = format!("{mt}: quantization_config");
            let Some(o) = q.as_object() else { return err(format!("{what} = {q} is not an object")) };
            if o.get("quant_method").and_then(Value::as_str) == Some("modelopt") {
                return err(format!("{what} {q}: {INKLING2_MODELOPT_NOT_READ}"));
            }
            let qk = Keys::new(o, &what);
            qk.expect("quant_method", &Value::from("fp8"))?;
            qk.expect("activation_scheme", &Value::from("dynamic"))?;
            qk.expect("scale_fmt", &Value::from("ue8m0"))?;
            if qk.raw("weight_block_size") != Some(&serde_json::json!([1, 32])) {
                return err(format!("{what}: weight_block_size {:?}, where the release's is [1, 32]", o.get("weight_block_size")));
            }
            let left: Vec<&str> =
                qk.raw("modules_to_not_convert").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            for m in ["model.llm.unembed", "model.llm.layers.*.attn.*"] {
                if !left.contains(&m) {
                    return err(format!("{what}: modules_to_not_convert {left:?} without {m}: the release's FP8 matrices are its experts' alone"));
                }
            }
            qk.finish()?;
            true
        }
    };
    let rms = Norm::rms(eps);
    let situ = Mlp::gated(Act::Situ { beta: gate_cap as f32, linear: up_cap as f32 });
    let router = Router {
        score: RouterScore::Sigmoid,
        logit_scale: 1.0,
        bias: true,
        groups: None,
        top_k,
        renorm: true,
        scale: route_scale,
        hash: false,
        routers: 1,
        expert_scale: false,
        bias_on_logits: false,
        groups_zero: false,
        learned_scale: false,
        rounded: false,
        capacity: None,
    };
    let (mut blocks, mut roles, mut shapes, mut scales) = (Vec::with_capacity(2 * n), Vec::with_capacity(2 * n), BTreeMap::new(), BTreeMap::new());
    for l in 0..n {
        let p = names::INKLING2.layer("", l);
        let sl = sliding[l];
        let (nq, nk, hdl) = if sl { (sheads, skv, shd) } else { (heads, kv, hd) };
        let rel = RelPos { dim: d_rel, extent: if sl { window } else { extent } };
        let a = Attn {
            heads: nq,
            kv_heads: nk,
            head_dim: hdl,
            v_head_dim: hdl,
            window: sl.then_some(window),
            sinks: false,
            rope: None,
            q_norm: None,
            k_norm: None,
            v_norm: Some(Norm::rms_bare(eps)),
            gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: None }),
            softcap: None,
            bias: false,
            scale: 1.0 / (hdl as f32).sqrt(),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::Flash,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: Some(rel),
            log_scale: (!sl).then_some((alpha as f32, floor as f32)),
            conv: Some(conv),
            clip: Some(L2Clip { qk: qk_clip as f32, rel: rel_clip as f32 }),
            kv_dyn: !sl,
            token_sinks: true,
            kv_in: !sl,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let mut ar = names::roles(if sl { part::INKLING2_ATTN } else { part::INKLING2_FULL }, &p, 0, all);
        // (the attention's mix's query or queries: the first layer reads the embedding as it is, and has none)
        if l > 0 {
            ar.push(("mix_query".into(), Source::Tensor(format!("model.llm.attn_res.attn_queries.{}", l - 1))));
        }
        // (a looped layer's message gates, which its later passes read: the attention's three)
        let in_run = looped.filter(|&(a, b, ..)| (a..b).contains(&l));
        if let Some((.., rank)) = in_run {
            for (role, part) in [("msg", "attn"), ("msg_k", "k"), ("msg_v", "v")] {
                for (end, name, shape) in
                    [("down", "down_weight", vec![rank, 2 * d]), ("forget", "forget_weight", vec![d, rank]), ("gain", "gain_weight", vec![d, rank])]
                {
                    let t = format!("{p}.controllers.{part}.{name}");
                    shapes.insert(t.clone(), shape);
                    ar.push((format!("{role}_{end}"), Source::Tensor(t)));
                }
            }
        }
        let (q, kvw) = (nq * hdl, nk * hdl);
        let mix = if sl { vec![d] } else { vec![3, d] };
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("k_in_norm", vec![d]),
                ("v_in_norm", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("rel", vec![nq * d_rel, d]),
                ("g", vec![q, d]),
                ("sink_proj", vec![nq, d]),
                ("o", vec![d, q]),
                ("q_scale", vec![nq, hdl]),
                ("rel_scale", vec![nq, d_rel]),
                ("k_conv", vec![kvw, 1, taps]),
                ("v_conv", vec![kvw, 1, taps]),
                ("k_dconv", vec![taps, kvw]),
                ("v_dconv", vec![taps, kvw]),
                ("k_dconv_proj", vec![nk * taps, d]),
                ("v_dconv_proj", vec![nk * taps, d]),
                ("rel_table", vec![d_rel, rel.extent]),
                ("o_conv", vec![d, 1, taps]),
                ("mix_query", mix),
            ],
        );
        let residual = |starts: bool, queries: usize| Residual::DepthMix(DepthMixP { starts, normed: true, queries });
        blocks.push(Block { norm_in: rms, body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: residual(l % group == 0, if sl { 1 } else { 3 }) });
        roles.push(ar);
        let mut fr = names::roles(part::INKLING2_MOE, &p, 0, all);
        fr.push(("mix_query".into(), Source::Tensor(format!("model.llm.attn_res.mlp_queries.{l}"))));
        if let Some((.., rank)) = in_run {
            for (end, name, shape) in
                [("down", "down_weight", vec![rank, 2 * d]), ("forget", "forget_weight", vec![d, rank]), ("gain", "gain_weight", vec![d, rank])]
            {
                let t = format!("{p}.controllers.mlp.{name}");
                shapes.insert(t.clone(), shape);
                fr.push((format!("msg_{end}"), Source::Tensor(t)));
            }
        }
        shape_roles(
            &mut shapes,
            &fr,
            &[
                ("norm_in", vec![d]),
                ("router", vec![ne, d]),
                ("choice_bias", vec![ne]),
                ("experts_gate_up", vec![ne, 2 * inter, d]),
                ("experts_down", vec![ne, d, inter]),
                ("out_conv", vec![d, 1, taps]),
                ("mix_query", vec![d]),
            ],
        );
        if fp8_experts {
            for (w, s) in
                [(format!("{p}.mlp.experts.w13_weight"), vec![ne, 2 * inter, d / 32]), (format!("{p}.mlp.experts.w2_weight"), vec![ne, d, inter / 32])]
            {
                shapes.insert(format!("{w}_scale"), s);
                scales.insert(w.clone(), format!("{w}_scale"));
            }
        }
        let moe = Moe {
            router: router.clone(),
            experts: ne,
            expert: situ,
            shared: None,
            shared_gate: false,
            latent: None,
            shared_average: false,
            experts_from: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: Some(conv),
        };
        blocks.push(Block { norm_in: rms, body: Body::Ffn(Ffn::Moe(moe)), norm_out: None, residual: residual(false, 1) });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: Some(rms), streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: rms,
        // (the head's bf16 product as f32, then its soft-cap in f32)
        head: Head {
            tied: false,
            softcap: Some(cap as f32),
            scale: 1.0,
            collapse: Collapse::NormedMix,
            rounding: Rounding::Once,
            correction: false,
            vocab_scale: None,
            masked,
        },
        mtp: Vec::new(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, &names::INKLING2, "", roles, mtp_layers)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    shapes.extend(out.extra.iter().flat_map(|(_, s)| s.names()).map(|nm| (nm, vec![d])));
    // (the looped run, of blocks: a layer is two; the messages' queries the model's own, two rows a layer of the run in each tensor)
    if let Some((a, b, passes, rank)) = looped {
        for (role, t) in [("msg_queries", "model.llm.middle_cycle_cross_pass_queries"), ("msg_kv_queries", "model.llm.middle_cycle_cross_pass_kv_queries")] {
            shapes.insert(t.to_string(), vec![2 * (b - a), d]);
            out.extra.push((role.into(), Source::Tensor(t.into())));
        }
        out.looped = Some(Looped { blocks: (2 * a, 2 * b), passes, between: Between::Messages { rank }, cache: PassCache::Own });
    }
    (out.shapes, out.scales) = (shapes, scales);
    Ok(out)
}

/// A list a config gives a value a layer in (`key`), as long as the model has layers.
fn per_layer<'a>(k: &Keys<'a>, key: &str, layers: usize) -> Result<&'a Vec<Value>> {
    let v = k.raw(key).and_then(Value::as_array).ok_or_else(|| Error(format!("{}: no list {key}", k.what)))?;
    if v.len() != layers {
        return err(format!("{}: {key} has {} entries for {layers} layers", k.what, v.len()));
    }
    Ok(v)
}

/// Domyn Edge (`domynedge`, DomynEdgeForCausalLM): a dense decoder of Llama-style parts where each part has a norm before it and a norm after it (the
/// part's output is normed, then added), and where the layers are of two sorts, said a layer in the config's lists:
///  - `position_layers`: "rope" (rotary positions, `rope_parameters`) or "nope" (none);
///  - `window_sizes`: [left, right] keys a query sees besides its own; left -1 is the whole context, left w a window of w + 1 with itself (the release's
///    `sliding_window`, which counts the query's own position, is that w + 1); right is 0 (a decoder sees nothing after itself);
///  - `head_sizes`: the head width, with which a layer's q, k, v and o matrices and its k norm change size (`num_attention_heads` and
///    `num_key_value_heads` are every layer's): Domyn-Edge-Base has 256 on its 12 whole-context layers and 64 on its 24 windowed ones;
///  - `layer_types`: "full_attention" or "sliding_attention", which must say what `window_sizes` says.
/// The queries are normed a head with no weight and the keys with one, both before the rotation; the scores are scaled by 1 / sqrt(head width).
/// The MLP is the gated one (`hidden_act`), with no biases anywhere. The embedding is tied to the head and not scaled.
fn domyn_edge(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    let (heads, kv) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let inter = k.usize("intermediate_size")?;
    let Some(Value::Object(rp)) = k.raw("rope_parameters") else { return err(format!("{mt}: no rope_parameters")) };
    let (positions, windows, head_sizes, types) = (
        per_layer(&k, "position_layers", layers)?,
        per_layer(&k, "window_sizes", layers)?,
        per_layer(&k, "head_sizes", layers)?,
        per_layer(&k, "layer_types", layers)?,
    );
    let sliding_window = k.opt_usize("sliding_window")?;
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    let mut first_rope = None;
    for l in 0..layers {
        let hd = head_sizes[l].as_u64().filter(|&h| h > 0).ok_or_else(|| Error(format!("{mt}: head_sizes[{l}] = {} is not a width", head_sizes[l])))? as usize;
        let rope = match positions[l].as_str() {
            Some("rope") => Some(rope(rp, hd, max_pos, &format!("{mt} rope_parameters"))?),
            Some("nope") => None,
            _ => return err(format!("{mt}: position_layers[{l}] = {} is not supported (rope or nope)", positions[l])),
        };
        let window = match windows[l].as_array().map(|w| w.iter().map(Value::as_i64).collect::<Vec<_>>()).as_deref() {
            Some([Some(-1), Some(0)]) => None,
            Some([Some(left), Some(0)]) if *left > 0 => Some(*left as usize + 1),
            _ => return err(format!("{mt}: window_sizes[{l}] = {} is not supported ([-1, 0] or [left, 0])", windows[l])),
        };
        match (types[l].as_str(), window) {
            (Some("full_attention"), None) | (Some("sliding_attention"), Some(_)) => {}
            _ => return err(format!("{mt}: layer_types[{l}] = {} does not agree with window_sizes[{l}] = {}", types[l], windows[l])),
        }
        if let (Some(w), Some(sw)) = (window, sliding_window) {
            if w != sw {
                return err(format!("{mt}: window_sizes[{l}] = {} is a window of {w} and sliding_window says {sw}", windows[l]));
            }
        }
        first_rope = first_rope.or(rope.clone());
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window,
            sinks: false,
            rope,
            q_norm: Some(Norm::rms_bare(eps)),
            k_norm: Some(Norm::rms(eps)),
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let (ar, fr) = (names::roles(part::DOMYN_ATTN, &p, 0, all), names::roles(part::DOMYN_MLP, &p, 0, all));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("o", vec![d, q]),
                ("k_norm", vec![hd]),
                ("norm_out", vec![d]),
            ],
        );
        shape_roles(
            &mut shapes,
            &fr,
            &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter]), ("norm_out", vec![d])],
        );
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(a)), norm_out: Some(Norm::rms(eps)), residual: Residual::Add });
        roles.push(ar);
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: Some(Norm::rms(eps)), residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: first_rope,
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// Granite Swash, dense (`granite_swa`, GraniteSWAForCausalLM): a Llama-style decoder with Granite's four multipliers and, a layer, a window and a sink.
///  - `embedding_multiplier` scales the embedding, `residual_multiplier` each part's output before it is added, `attention_multiplier` is the scores'
///    factor (in place of 1 / sqrt(head width)), and the logits are divided by `logits_scaling`; each is 1 where the config does not say;
///  - `layer_types` says a layer "full_attention" or "sliding_attention" (unsaid: every fourth layer, from the first, is full); a sliding layer's query
///    sees `sliding_window` positions, its own among them (128 unsaid);
///  - every layer has a learned logit a head, `sinks`, that takes part in the softmax and attends to nothing (transformers scales the output by
///    sigmoid(logsumexp(scores) - sink), which is that softmax);
///  - `layer_rope_theta`, where a config has it, is the rotary base a layer, 0 for a layer with no positions; unsaid, every layer has the model's.
/// The defaults are transformers' configuration class's (`rms_norm_eps` 1e-5, the head tied to the embedding, 4 key heads where the key is absent and as many as heads where it is null).
/// No biases (`attention_bias`, `mlp_bias` false). The mixture of experts of the family (`granitemoe_swa`) is another model type: `granitemoe_swa`.
fn granite_swa(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    granite_swash(tc, prefix, mt, tied_top, false)
}

/// Granite Swash's mixture of experts (`granitemoe_swa`, GraniteMoeSWAForCausalLM): the dense layout's attention, multipliers, windows and sinks
/// (`granite_swa`), and in each layer's feed-forward GraniteMoeShared's block in the MLP's place, on the same normed input:
///  - `num_local_experts` experts of `intermediate_size` (the gated MLP of `hidden_act`), stacked a layer (`gate_up_proj` [experts, 2 inter, hidden], each
///    expert's gate rows first, `down_proj` [experts, hidden, inter]); the router's best `num_experts_per_tok` of its logits, each weighed by the softmax
///    over those alone (`RouterScore::SoftmaxChosen`);
///  - where `shared_intermediate_size` is not 0, a shared MLP of that width on the same input, added in full to the experts' sum, whose gate's and up's
///    rows are one stored matrix (`shared_mlp.input_linear` [2 shared, hidden], the gate's first: two roles, each a range of its rows, `Source::RowsOf`);
///  - the sum (and the shared MLP's output) times `residual_multiplier` before it is added, as the attention's.
/// The defaults are its configuration class's: `rms_norm_eps` 1e-6, the head its own, 8 experts, 2 a token, no shared MLP. `mlp_bias`, which the class
/// does not read and the release writes, must be false.
fn granitemoe_swa(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    granite_swash(tc, prefix, mt, tied_top, true)
}

/// `granite_swa` (`moe` false) and `granitemoe_swa` (true).
fn granite_swash(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, moe: bool) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, _, tied) = common(&k, tied_top.or(Some(!moe)))?;
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(if moe { 1e-6 } else { 1e-5 }) as f32;
    let heads = k.usize("num_attention_heads")?;
    // (the classes' own: an absent key is 4 key-value heads in the dense class and the heads' count in the experts'; a null one the heads' count in both)
    let kv = match k.opt_usize("num_key_value_heads")? {
        Some(n) => n,
        None if !moe && !tc.contains_key("num_key_value_heads") => 4,
        None => heads,
    };
    if heads == 0 || d % heads != 0 {
        return err(format!("{mt}: hidden_size {d} is not num_attention_heads {heads} heads of one width"));
    }
    let hd = d / heads;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("mlp_bias", &Value::Bool(false))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let inter = k.usize("intermediate_size")?;
    // (the mixture of experts: its experts, a token's, and the shared MLP's width, 0 for none)
    let (experts, top_k, shared) = match moe {
        true => (
            k.opt_usize("num_local_experts")?.unwrap_or(8),
            k.opt_usize("num_experts_per_tok")?.unwrap_or(2),
            k.opt_usize("shared_intermediate_size")?.unwrap_or(0),
        ),
        false => (0, 0, 0),
    };
    if moe && (experts == 0 || top_k == 0 || top_k > experts) {
        return err(format!("{mt}: num_experts_per_tok {top_k} of num_local_experts {experts}"));
    }
    let mult = |key: &str| -> Result<f32> { Ok(k.opt_f64(key)?.unwrap_or(1.0) as f32) };
    let (embed_x, residual_x, attn_x, logits_div) =
        (mult("embedding_multiplier")?, mult("residual_multiplier")?, mult("attention_multiplier")?, mult("logits_scaling")?);
    if logits_div == 0.0 {
        return err(format!("{mt}: logits_scaling = 0"));
    }
    let window = k.opt_usize("sliding_window")?.unwrap_or(128);
    let types: Vec<bool> = match k.raw("layer_types") {
        None => (0..layers).map(|l| l % 4 != 0).collect(),
        Some(_) => per_layer(&k, "layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("full_attention") => Ok(false),
                Some("sliding_attention") => Ok(true),
                _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (full_attention or sliding_attention)")),
            })
            .collect::<Result<_>>()?,
    };
    // (the model's rotary: `rope_parameters`, or the earlier keys a release may still write, `rope_theta` among them)
    let top_theta = k.opt_f64("rope_theta")?;
    let model_rope: Map<String, Value> = match k.raw("rope_parameters") {
        Some(Value::Object(o)) => o.clone(),
        _ => Map::from_iter([("rope_type".to_string(), Value::from("default")), ("rope_theta".to_string(), Value::from(top_theta.unwrap_or(10000.0)))]),
    };
    let thetas: Option<&Vec<Value>> = if k.raw("layer_rope_theta").is_some() { Some(per_layer(&k, "layer_rope_theta", layers)?) } else { None };
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    let mut first_rope = None;
    for l in 0..layers {
        let theta = match thetas {
            None => None,
            Some(t) => Some(t[l].as_f64().filter(|x| *x >= 0.0).ok_or_else(|| Error(format!("{mt}: layer_rope_theta[{l}] = {} is not a base", t[l])))?),
        };
        let rope = match theta {
            Some(0.0) => None,
            _ => {
                let mut p = model_rope.clone();
                if let Some(t) = theta {
                    p.insert("rope_theta".to_string(), Value::from(t));
                }
                Some(rope(&p, hd, max_pos, &format!("{mt} rope_parameters"))?)
            }
        };
        first_rope = first_rope.or(rope.clone());
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: types[l].then_some(window),
            sinks: true,
            rope,
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: attn_x,
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let mut ar = names::roles(part::ATTN, &p, 0, |r| !r.ends_with("_bias") && !matches!(r, "q_norm" | "k_norm"));
        ar.extend(names::roles(part::GRANITE_SINKS, &p, 0, all));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kvw, d]), ("v", vec![kvw, d]), ("o", vec![d, q]), ("sinks", vec![heads])],
        );
        let residual = if residual_x == 1.0 { Residual::Add } else { Residual::AddScaled(residual_x) };
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: residual.clone() });
        roles.push(ar);
        let (body, fr) = if moe {
            let mut fr = names::roles(part::GRANITE_MOE, &p, 0, all);
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("norm_in", vec![d]),
                    ("router", vec![experts, d]),
                    ("experts_gate_up", vec![experts, 2 * inter, d]),
                    ("experts_down", vec![experts, d, inter]),
                ],
            );
            if shared > 0 {
                // (the shared MLP's gate and up: the gate's rows of the one stored matrix, then the up's)
                for (role, src) in names::roles(part::GRANITE_SHARED, &p, 0, all) {
                    match (role.as_str(), src) {
                        ("shared_gate_up", Source::Tensor(w)) => {
                            shapes.insert(w.clone(), vec![2 * shared, d]);
                            fr.push(("shared_gate".into(), Source::RowsOf(w.clone(), vec![(0, shared)])));
                            fr.push(("shared_up".into(), Source::RowsOf(w, vec![(shared, 2 * shared)])));
                        }
                        (_, src) => fr.push((role, src)),
                    }
                }
                shape_roles(&mut shapes, &fr, &[("shared_down", vec![d, shared])]);
            }
            let router = Router {
                score: RouterScore::SoftmaxChosen,
                logit_scale: 1.0,
                bias: false,
                groups: None,
                top_k,
                renorm: false,
                scale: 1.0,
                hash: false,
                routers: 1,
                expert_scale: false,
                bias_on_logits: false,
                groups_zero: false,
                learned_scale: false,
                rounded: false,
                capacity: None,
            };
            let m = Moe {
                router,
                experts,
                expert: gated(act),
                shared: (shared > 0).then(|| gated(act)),
                shared_gate: false,
                latent: None,
                shared_average: false,
                experts_from: None,
                zero_experts: 0,
                input_of: None,
                sink: 0,
                out_norm: None,
                conv: None,
            };
            (Ffn::Moe(m), fr)
        } else {
            let fr = names::roles(part::MLP, &p, 0, all);
            shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            (Ffn::Mlp(gated(act)), fr)
        };
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(body), norm_out: None, residual });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: embed_x, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head {
            tied,
            softcap: None,
            scale: 1.0 / logits_div,
            collapse: Collapse::None,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: first_rope,
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// A class of the dense Granite layout's text model: its defaults where a config is silent.
struct GraniteClass {
    hidden: usize,
    layers: usize,
    vocab: usize,
    heads: usize,
    /// The key-value heads (None: as many as the heads).
    kv: Option<usize>,
    inter: usize,
    eps: f64,
    tied: bool,
    /// `embedding_multiplier`, `residual_multiplier`, `attention_multiplier`, `logits_scaling`.
    mult: [f64; 4],
}

/// transformers' `GraniteConfig` (`granite`; Granite Speech's text model is one, and Granite Vision's `Granite4VisionTextConfig` has its fields and defaults).
const GRANITE_CONFIG: GraniteClass =
    GraniteClass { hidden: 4096, layers: 32, vocab: 32_000, heads: 32, kv: None, inter: 11_008, eps: 1e-6, tied: false, mult: [1.0; 4] };

/// transformers' `GraniteDoclingTextConfig` (`granite_docling_text`): GraniteConfig's fields at the 500M release's shape and multipliers.
const GRANITE_DOCLING_TEXT: GraniteClass =
    GraniteClass { hidden: 1024, layers: 28, vocab: 133_800, heads: 16, kv: Some(4), inter: 2048, eps: 1e-5, tied: true, mult: [12.0, 0.263, 0.015625, 4.0] };

/// Granite, dense (`granite`, GraniteForCausalLM; Granite 4.1 and 4.2): Llama's decoder with Granite's four multipliers, as transformers' `GraniteModel`
/// and vLLM's `granite.py` read it:
///  - pre-norm residuals on RMS norms with a weight (`rms_norm_eps`); each part's output times `residual_multiplier` before it is added;
///  - `num_attention_heads` query heads over `num_key_value_heads` (unsaid: as many) of `head_dim` (unsaid: hidden / heads), no q or k norm, no biases
///    (`attention_bias` must be false), the scores times `attention_multiplier` in the place of 1 / sqrt(head width); the rotary of `rope_parameters` (or
///    the older `rope_theta` and `rope_scaling`: Granite Speech's yarn) over the whole head on every layer;
///  - the gated MLP of `hidden_act`, `intermediate_size` wide, no biases (`mlp_bias` must be false);
///  - the embedding times `embedding_multiplier`; the logits divided by `logits_scaling`; the head the embedding where `tie_word_embeddings` says.
/// The attention's rounding points are its bf16 readers' (`AttnRounding::FlashTable`): the releases are bf16, and both readers hold the products, the
/// probabilities and the output in bf16 and the rotary's cos and sin as bf16 values (transformers' `cos.to(dtype)`, vLLM's `cos_sin_cache`), as the
/// executor does. Held as the f32 function, granite-4.2-3b's own tensors on 800 real tokens put five attention blocks' decode steps past the layer
/// check's bound (benchmarks/gpu/rtx4080s-granite-4.2-3b-2026-12-04).
/// The defaults are the configuration class's (`GRANITE_CONFIG`: every multiplier 1, `rms_norm_eps` 1e-6, the head its own).
fn granite(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    granite_dense(tc, prefix, mt, tied_top, &names::HF, &GRANITE_CONFIG, &[])
}

/// Granite Speech (`granite_speech`, GraniteSpeechForConditionalGeneration: granite-speech-5.0-2b), its text model alone: a `granite` model
/// (`text_config`), read as `granite` reads one, under the release's names (`names::GRANITE_SPEECH`: `language_model.model.`, its head
/// `language_model.lm_head`). The logits are divided by the text model's `logits_scaling`, as its own class (GraniteForCausalLM) and vLLM's
/// `granite_speech.py`, which runs it, divide them; transformers' wrapper puts a head of its own beside the text model and does not.
/// Left unread, by name: the speech encoder and the projector (`encoder_config`, `projector_config`, `window_size`, `downsample_rate`), whose features the
/// release puts in an audio token's place, and the encoder's projection onto the vocabulary in the release's second file. `has_lora_adapter` says whether
/// the release's code turns a LoRA of the text model on for a prompt with audio; a prompt of text runs without one, whichever it says.
fn granite_speech(c: &ModelConfig) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    if !c.nested || mt != "granite" {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is a granite model"));
    }
    let known = ["text_config", "encoder_config", "projector_config", "window_size", "downsample_rate", "has_lora_adapter", "tie_word_embeddings"];
    top_keys(&c.top, top, &known)?;
    let tied_top = c.top.get("tie_word_embeddings").and_then(Value::as_bool);
    granite_dense(&c.text, "language_model.model.", mt, tied_top, &names::GRANITE_SPEECH, &GRANITE_CONFIG, &[])
}

/// Granite Docling (`granite_docling`, GraniteDoclingForConditionalGeneration: granite-docling-v2), its text model alone: a `granite_docling_text` model,
/// Granite's layout (`granite`) with its class's defaults (`GRANITE_DOCLING_TEXT`), under the release's names (`names::GRANITE_DOCLING`:
/// `model.text_model.`, the head `lm_head`, the embedding as released). The deepstack features the release adds to the text's hidden states at an image's
/// tokens after its first layers have no place in a prompt of text. Its vision encoder, connector and router are described where the config says them
/// (`docling_tower`); else they are left unread, by name. Left unread besides: the multi-token-prediction layers the release holds for serving engines
/// (`num_mtp_layers` of them, `mtp.`), which the release's class does not load, and the copy of the tied head the 2B release holds (`lm_head`, equal to
/// the embedding).
fn granite_docling(c: &ModelConfig) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    if !c.nested || mt != "granite_docling_text" {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is a granite_docling_text model"));
    }
    let known = ["text_config", "vision_config", "density_router_hidden_size", "density_router_threshold", "density_router_loss_weight", "tie_word_embeddings"];
    top_keys(&c.top, top, &known)?;
    let tied_top = c.top.get("tie_word_embeddings").and_then(Value::as_bool);
    docling_tower(granite_dense(&c.text, "model.text_model.", mt, tied_top, &names::GRANITE_DOCLING, &GRANITE_DOCLING_TEXT, &["num_mtp_layers"])?, c)
}

/// Granite Docling's tower, connector and router (`kinds::TowerDesc` with `kinds::Routes`; transformers' modeling_granite_docling.py) added to its text
/// model's description `d`: a page read as tiles of `vision_config.image_size` pixels (the grid the image processor's), a SigLIP vision transformer
/// over each tile (a patch product with a bias, a learned row a place, plain layers, its last norm), the connector's coarse route of blocks of
/// `scale_factor` patches a side and, with `use_fine_route`, its fine one of half that; a set of rows for each layer of `deepstack_visual_indexes`, the
/// i-th added after the text model's layer i (before layer i + 1), beside the main one; the density router where `density_router_hidden_size` is set.
/// `d` as it is where `vision_config` says nothing: the text model alone. Refused in words: tiles its patches or its blocks do not divide, rows of
/// another width than the text's, a router with no fine route to pick.
fn docling_tower(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{
        ImagePositions, PageRouter, PatchEmbed, Patches, RouteTap, Routes, Splice, Tiles, TowerDesc, TowerLayer, TowerMixer, TowerOut,
    };
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(Value::Object(v)) = top("vision_config").filter(|v| v.as_object().is_some_and(|o| !o.is_empty())) else { return Ok(d) };
    let k = Keys::new(v, "vision_config");
    let _ = (k.raw("model_type"), k.raw("attention_dropout"), k.raw("initializer_range"), k.raw("dtype"));
    let or = |key: &str, x: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(x)) };
    let (hidden, inter, n, heads) = (or("hidden_size", 768)?, or("intermediate_size", 3072)?, or("num_hidden_layers", 12)?, or("num_attention_heads", 12)?);
    let (side, patch, channels, out, block) =
        (or("image_size", 512)?, or("patch_size", 16)?, or("num_channels", 3)?, or("out_hidden_size", 1024)?, or("scale_factor", 4)?);
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-6) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu_pytorch_tanh"))?;
    let two = k.bool("use_fine_route", true)?;
    let after: Vec<usize> = match k.raw("deepstack_visual_indexes").filter(|x| !x.is_null()) {
        None => vec![3, 7, 10],
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize + 1))
            .collect::<Option<_>>()
            .ok_or_else(|| Error("vision_config: deepstack_visual_indexes: not a list of the encoder's layers".into()))?,
        Some(x) => return err(format!("vision_config: deepstack_visual_indexes {x}: not a list")),
    };
    k.finish()?;
    let fine = two.then_some(block / 2);
    let grid = if patch > 0 { side / patch } else { 0 };
    let whole = |b: usize| b > 0 && grid % b == 0;
    if [hidden, inter, n, heads, side, patch, channels, grid].contains(&0)
        || hidden % heads != 0
        || side % patch != 0
        || !whole(block)
        || !fine.is_none_or(whole)
    {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, tiles of {side} pixels in patches of {patch}, blocks of {block} patches a side: not a tower of this kind"
        ));
    }
    if out != d.desc.hidden || out % 4 != 0 {
        return err(format!("vision_config: rows of {out} values for a text model {} wide", d.desc.hidden));
    }
    // (the i-th tapped layer's rows go in after the text's layer i: before the next; the class takes the taps in the encoder's order)
    let text_layers = d.desc.blocks.len() / 2;
    if after.iter().any(|&a| a > n) || after.windows(2).any(|w| w[0] >= w[1]) || after.len() >= text_layers {
        return err(format!(
            "vision_config: deepstack_visual_indexes after layers {after:?} of {n}, for a text model of {text_layers} layers: each must be a later layer of the encoder, one a layer of the text model"
        ));
    }
    let router = match c.top.get("density_router_hidden_size").filter(|x| !x.is_null()).map(|x| x.as_u64().filter(|&x| x > 0)) {
        None => None,
        Some(Some(_)) if fine.is_none() => return err("density_router_hidden_size: a router beside a connector of one route"),
        Some(Some(h)) => {
            let threshold = c.top.get("density_router_threshold").and_then(Value::as_f64).unwrap_or(0.4);
            Some(PageRouter { hidden: h as usize, threshold })
        }
        Some(None) => return err("density_router_hidden_size: not a whole number above 0"),
    };
    let image_token = match top("image_token_id").map_or(Some(100_337), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: the image token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let at = part::ROUTE_TOWER_AT;
    let mut own = names::roles(part::TILE_TOWER, at, 0, all);
    own.extend(names::roles(part::ROUTES, at, 0, all));
    let mut shapes = std::mem::take(&mut d.shapes);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels, patch, patch]),
            ("patch_bias", vec![hidden]),
            ("pos", vec![grid * grid, hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_norm_bias", vec![hidden]),
            ("route_in", vec![hidden]),
            ("route_in_bias", vec![hidden]),
            ("route_mid", vec![out]),
            ("route_mid_bias", vec![out]),
            ("route_down", vec![out, out]),
            ("route_out", vec![out]),
            ("route_out_bias", vec![out]),
        ],
    );
    for (route, b) in [("coarse", Some(block)), ("fine", fine)].into_iter().filter_map(|(r, b)| b.map(|b| (r, b))) {
        let (wide, at) = (hidden * b * b, format!("{at}.connector.{route}"));
        let product = format!("{at}.{}", part::ROUTE_PRODUCT);
        shapes.insert(product.clone(), vec![out, wide]);
        own.push((format!("{route}.up"), Source::Tensor(product)));
        for i in 0..after.len() {
            let r = names::roles(part::ROUTE_TAP, &format!("{at}.deepstack_mergers.{i}"), 0, all);
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("norm", vec![wide]),
                    ("norm_bias", vec![wide]),
                    ("up", vec![out, wide]),
                    ("up_bias", vec![out]),
                    ("down", vec![out, out]),
                    ("down_bias", vec![out]),
                ],
            );
            own.extend(r.into_iter().map(|(role, src)| (format!("{route}.{i}.{role}"), src)));
        }
    }
    if let Some(g) = &router {
        let r = names::roles(part::ROUTER, part::ROUTER_AT, 0, all);
        shape_roles(
            &mut shapes,
            &r,
            &[
                ("att", vec![1, hidden]),
                ("att_bias", vec![1]),
                ("norm", vec![hidden]),
                ("norm_bias", vec![hidden]),
                ("up", vec![g.hidden, hidden]),
                ("up_bias", vec![g.hidden]),
                ("down", vec![1, g.hidden]),
                ("down_bias", vec![1]),
            ],
        );
        own.extend(r.into_iter().map(|(role, src)| (format!("router.{role}"), src)));
    }
    let blocks = plain_layers(&mut shapes, at, n, hidden, inter);
    d.shapes = shapes;
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge: 1, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::BiasPositions { side: grid },
        layers: vec![TowerLayer { mixer: TowerMixer::Plain { heads, act: tower_act }, inter, eps }; n],
        projector: TowerOut::Routes(Routes {
            norm_eps: eps,
            eps: 1e-5,
            block,
            fine,
            router,
            scale: d.desc.embed.scale as f32,
            out,
            taps: after.iter().enumerate().map(|(i, &after)| RouteTap { after, layer: i + 1 }).collect(),
        }),
        splice: Splice { image_token, place: "<image>", positions: ImagePositions::Sequence, marks: None, after_norm: false },
        tiles: Some(Tiles { side, grids: Vec::new() }),
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks });
    // (read from here on: the encoder and its connector, and the router where the config has one)
    let routed = d.tower.as_ref().and_then(|t| t.projector.routes()).is_some_and(|r| r.router.is_some());
    d.unread.retain(|u| u != &format!("{at}.") && !(routed && u == &format!("{}.", part::ROUTER_AT)));
    Ok(d)
}

/// The roles of `n` plain layers (`names::part::TILE_LAYER`) under `{at}.encoder.layers`, `hidden` wide with an MLP of `inter`, their shapes put in `shapes`.
fn plain_layers(shapes: &mut std::collections::BTreeMap<String, Vec<usize>>, at: &str, n: usize, hidden: usize, inter: usize) -> Vec<Vec<(String, Source)>> {
    (0..n)
        .map(|l| {
            let r = names::roles(part::TILE_LAYER, &format!("{at}.encoder.layers.{l}"), 0, all);
            let mut want: Vec<(&str, Vec<usize>)> = vec![("up", vec![inter, hidden]), ("up_bias", vec![inter]), ("down", vec![hidden, inter])];
            for (role, _) in part::TILE_LAYER {
                if !want.iter().any(|(w, _)| w == role) {
                    want.push((role, if ["q", "k", "v", "o"].contains(role) { vec![hidden, hidden] } else { vec![hidden] }));
                }
            }
            shape_roles(shapes, &r, &want);
            r
        })
        .collect()
}

/// Granite Vision (`granite4_vision`, Granite4VisionForConditionalGeneration: granite-vision-5.0-4b), its text model alone: a `granite4_vision_text`
/// model, Granite's layout (`granite`) with its class's defaults (transformers' `Granite4VisionTextConfig`, whose fields and defaults are GraniteConfig's:
/// `GRANITE_CONFIG`), under the release's names (`names::GRANITE_VISION`: `model.language_model.`, the head `lm_head` or the embedding where tied). The
/// logits are divided by the text model's `logits_scaling`, as the release's class and vLLM's `granite4_vision.py` divide them. The deepstack and spatial
/// features the release adds to the hidden states at an image's tokens before some layers (`deepstack_layer_map`, `spatial_target_layers`) are zero at a
/// text token, so a prompt of text runs the text model alone. The SigLIP vision tower, the image-newline vector and the window Q-Former projectors of
/// those features are described where the config says them (`granite_vision_tower`); else they are left unread, by name.
fn granite4_vision(c: &ModelConfig) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    if !c.nested || mt != "granite4_vision_text" {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is a granite4_vision_text model"));
    }
    // (the image's path: the tower, its tiles, the projectors and where their features are added; `use_image_newline_parameter` and
    // `use_spatial_sampling` are the release's own, which neither reader reads)
    const IMAGE: [&str; 13] = [
        "vision_config",
        "qformer_config",
        "image_grid_pinpoints",
        "image_seq_length",
        "vision_feature_layer",
        "vision_feature_select_strategy",
        "downsample_rate",
        "deepstack_layer_map",
        "spatial_vision_layer",
        "spatial_target_layers",
        "projector_dropout",
        "use_image_newline_parameter",
        "use_spatial_sampling",
    ];
    top_keys(&c.top, top, &[&["text_config", "tie_word_embeddings"][..], &IMAGE[..]].concat())?;
    let tied_top = c.top.get("tie_word_embeddings").and_then(Value::as_bool);
    granite_vision_tower(granite_dense(&c.text, "model.language_model.", mt, tied_top, &names::GRANITE_VISION, &GRANITE_CONFIG, &[])?, c)
}

/// Granite Vision's tower and projectors (`kinds::TowerDesc` of tiles; transformers' modeling_granite4_vision.py, vLLM's granite4_vision.py) added to
/// its text model's description `d`: an image read as tiles of `vision_config.image_size` pixels in the grids of `image_grid_pinpoints`; a SigLIP
/// vision transformer over each tile (a patch product with a bias, a learned row a place, plain layers); a window Q-Former projector for each pair of
/// `deepstack_layer_map` (the tower's rows after a layer, a window's rows brought down by their mean, added before a layer of the text model) and
/// one for each of the four corners of `spatial_target_layers` (the rows after `spatial_vision_layer`, one row of each block of four), the queries
/// and keys a window `downsample_rate` says. The Q-Former's width and heads are the tower's (its width over 64), as the release's config class sets
/// them whatever `qformer_config` says. `d` as it is where the config says no tower of the kind (no SigLIP `vision_config`, no deepstack map or no
/// downsample rate): the text model alone. Its tensors then read; the tower's pooling head and its last norm, which no feature passes, stay unread.
/// A corner's projector the list of `spatial_target_layers` does not reach is not run, and stays unread too.
/// Refused in words: a feature selection that drops a first row (`vision_feature_select_strategy` default: SigLIP has no class token), a Q-Former of
/// more than one layer or with text inputs, a window its queries do not divide, two sets of rows for one layer of the text model.
fn granite_vision_tower(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Pick, Splice, Tap, Tiles, TowerDesc, TowerLayer, TowerMixer, TowerOut, Windows};
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let (Some(Value::Object(v)), Some(map), Some(rate)) = (top("vision_config"), top("deepstack_layer_map"), top("downsample_rate")) else { return Ok(d) };
    if v.get("model_type").and_then(Value::as_str) != Some("siglip_vision_model") {
        return Ok(d);
    }
    let k = Keys::new(v, "vision_config");
    let _ = (k.raw("model_type"), k.raw("attention_dropout"));
    let (hidden, inter, n) =
        (k.opt_usize("hidden_size")?.unwrap_or(768), k.opt_usize("intermediate_size")?.unwrap_or(3072), k.opt_usize("num_hidden_layers")?.unwrap_or(12));
    let heads = k.opt_usize("num_attention_heads")?.unwrap_or(12);
    let (side, patch, channels) =
        (k.opt_usize("image_size")?.unwrap_or(224), k.opt_usize("patch_size")?.unwrap_or(16), k.opt_usize("num_channels")?.unwrap_or(3));
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-6) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu_pytorch_tanh"))?;
    k.finish()?;
    if [hidden, inter, n, heads, side, patch, channels].contains(&0) || hidden % heads != 0 || side % patch != 0 || hidden % 64 != 0 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden} (a Q-Former head is 64), tiles of {side} pixels in patches of {patch}: not a tower of this kind"
        ));
    }
    if top("vision_feature_select_strategy").and_then(Value::as_str) != Some("full") {
        return err("vision_feature_select_strategy: only \"full\" is supported (a SigLIP tower has no class token to drop)");
    }
    // (the Q-Former: one layer, every layer with its attention over the keys, no text inputs; its width and heads the tower's)
    let (mut q_inter, mut q_eps, mut q_act) = (3072, 1e-12f32, Act::Gelu);
    if let Some(Value::Object(q)) = top("qformer_config") {
        let k = Keys::new(q, "qformer_config");
        for inert in [
            "model_type",
            "hidden_size",
            "encoder_hidden_size",
            "num_attention_heads",
            "attention_probs_dropout_prob",
            "hidden_dropout_prob",
            "max_position_embeddings",
            "vocab_size",
            "initializer_range",
        ] {
            let _ = k.raw(inert);
        }
        let (layers, every) = (k.opt_usize("num_hidden_layers")?.unwrap_or(1), k.opt_usize("cross_attention_frequency")?.unwrap_or(1));
        if layers != 1 || every != 1 || k.bool("use_qformer_text_input", false)? {
            return err(format!("qformer_config: a Q-Former of {layers} layers, its attention over the keys every {every}, or with text inputs: only one layer with it is supported"));
        }
        q_inter = k.opt_usize("intermediate_size")?.unwrap_or(3072);
        q_eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-12) as f32;
        q_act = act(k.str("hidden_act")?.unwrap_or("gelu"))?;
        k.finish()?;
    }
    let Some((queries, window)) = rate.as_str().and_then(|r| r.split_once('/')).and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))
    else {
        return err(format!("downsample_rate {rate}: not \"queries/window\""));
    };
    let grid = side / patch;
    if queries == 0 || window == 0 || window % queries != 0 || grid % window != 0 || q_inter == 0 {
        return err(format!(
            "downsample_rate {queries}/{window} over tiles of {grid} x {grid} patches: the windows must divide a tile and the queries a window"
        ));
    }
    // (each tap: the tower's hidden state it reads, counted from the patch stage's, so after that many layers)
    let after = |x: &Value| -> Result<usize> {
        let i = x.as_i64().ok_or_else(|| Error(format!("a vision layer {x}: not a whole number")))?;
        let at = if i < 0 { i + n as i64 + 1 } else { i };
        if at < 0 || at > n as i64 {
            return err(format!("vision layer {i} of a tower of {n} layers"));
        }
        Ok(at as usize)
    };
    let text_layers = d.desc.blocks.len() / 2;
    let layer = |x: &Value| -> Result<usize> {
        match x.as_u64() {
            Some(l) if (l as usize) < text_layers => Ok(l as usize),
            _ => err(format!("a text layer {x} of a model of {text_layers} layers")),
        }
    };
    let mut taps: Vec<Tap> = Vec::new();
    let Value::Array(pairs) = map else { return err(format!("deepstack_layer_map {map}: not a list")) };
    for p in pairs {
        match p.as_array().map(Vec::as_slice) {
            Some([v, l]) => taps.push(Tap { after: after(v)?, pick: Pick::Mean, layer: layer(l)? }),
            _ => return err(format!("deepstack_layer_map: {p} is not a pair of a vision layer and a text layer")),
        }
    }
    let spatial_at = after(top("spatial_vision_layer").unwrap_or(&Value::from(-1)))?;
    // (a corner's projector for each layer listed, in order: the release's class makes four and runs as many as the list is long)
    let corners: Vec<Value> = match top("spatial_target_layers") {
        None => [12, 15, 18, 21].map(Value::from).to_vec(),
        Some(Value::Array(a)) if a.len() <= 4 => a.clone(),
        Some(x) => return err(format!("spatial_target_layers {x}: up to four layers of the text model are wanted, a corner each")),
    };
    if window != 2 * queries {
        return err(format!("downsample_rate {queries}/{window}: the spatial projectors take one row of each block of 2 x 2"));
    }
    for (i, l) in corners.iter().enumerate() {
        taps.push(Tap { after: spatial_at, pick: Pick::Corner(i), layer: layer(l)? });
    }
    let mut layers_hit: Vec<usize> = taps.iter().map(|t| t.layer).collect();
    layers_hit.sort_unstable();
    if taps.is_empty() || layers_hit.windows(2).any(|w| w[0] == w[1]) {
        return err(format!("the projectors' rows are added before layers {layers_hit:?} of the text model: one set a layer is supported"));
    }
    let grids: Vec<(usize, usize)> = match top("image_grid_pinpoints") {
        None => vec![(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)],
        Some(Value::Array(a)) => a
            .iter()
            .map(|g| match g.as_array().map(Vec::as_slice) {
                Some([h, w]) => h.as_u64().zip(w.as_u64()).map(|(h, w)| (h as usize, w as usize)),
                _ => None,
            })
            .collect::<Option<_>>()
            .ok_or_else(|| Error("image_grid_pinpoints: not a list of heights and widths".into()))?,
        Some(x) => return err(format!("image_grid_pinpoints {x}: not a list")),
    };
    if grids.is_empty() || grids.iter().any(|g| g.0 == 0 || g.1 == 0 || g.0 % side != 0 || g.1 % side != 0) {
        return err(format!("image_grid_pinpoints {grids:?}: each must be whole tiles of {side} pixels"));
    }
    let image_token = match top("image_token_index").map_or(Some(32_000), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_index {t:?}: the image token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let out = d.desc.hidden;
    let at = part::TILE_TOWER_AT;
    let mut own = names::roles(part::TILE_TOWER, at, 0, all);
    own.push(("newline".to_string(), Source::Tensor(part::TILE_NEWLINE.to_string())));
    let mut shapes = std::mem::take(&mut d.shapes);
    shape_roles(
        &mut shapes,
        &own,
        &[("patch", vec![hidden, channels, patch, patch]), ("patch_bias", vec![hidden]), ("pos", vec![grid * grid, hidden]), ("newline", vec![out])],
    );
    let lw = (0..pairs.len()).map(|i| format!("{}.{i}", part::WINDOW_MEAN_AT)).chain((0..corners.len()).map(|i| format!("{}.{i}", part::WINDOW_CORNER_AT)));
    for (k, p) in lw.enumerate() {
        let r = names::roles(part::WINDOW, &p, 0, all);
        let (vec, sq) = (vec![hidden], vec![hidden, hidden]);
        let mut want: Vec<(&str, Vec<usize>)> = vec![
            ("places", vec![1, window * window, hidden]),
            ("query", vec![1, queries * queries, hidden]),
            ("up", vec![q_inter, hidden]),
            ("up_bias", vec![q_inter]),
            ("down", vec![hidden, q_inter]),
            ("out", vec![out, hidden]),
            ("out_bias", vec![out]),
        ];
        for (role, _) in part::WINDOW {
            if !want.iter().any(|(w, _)| w == role) {
                let matrix = ["self_q", "self_k", "self_v", "self_o", "cross_q", "cross_k", "cross_v", "cross_o"].contains(role);
                want.push((role, if matrix { sq.clone() } else { vec.clone() }));
            }
        }
        shape_roles(&mut shapes, &r, &want);
        own.extend(r.into_iter().map(|(role, src)| (format!("p{k}.{role}"), src)));
    }
    let roles = plain_layers(&mut shapes, at, n, hidden, inter);
    d.shapes = shapes;
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge: 1, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::BiasPositions { side: grid },
        layers: vec![TowerLayer { mixer: TowerMixer::Plain { heads, act: tower_act }, inter, eps }; n],
        projector: TowerOut::Windows(Windows { norm_eps: 1e-6, window, queries, heads: hidden / 64, inter: q_inter, act: q_act, eps: q_eps, out, taps }),
        splice: Splice { image_token, place: "<image>\n", positions: ImagePositions::Sequence, marks: None, after_norm: false },
        tiles: Some(Tiles { side, grids }),
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread = vec![format!("{at}.head."), format!("{at}.post_layernorm.")];
    d.unread.extend((corners.len()..4).map(|i| format!("{}.{i}.", part::WINDOW_CORNER_AT)));
    Ok(d)
}

/// The dense Granite layout (`granite`) of the class `class`, its text model's names `cv` under `prefix`; `leave` the keys of the text config that say what
/// is left by name.
fn granite_dense(
    tc: &Map<String, Value>,
    prefix: &str,
    mt: &str,
    tied_top: Option<bool>,
    cv: &Convention,
    class: &GraniteClass,
    leave: &[&str],
) -> Result<Described> {
    let k = Keys::new(tc, mt);
    for key in leave {
        k.raw(key);
    }
    let d = k.opt_usize("hidden_size")?.unwrap_or(class.hidden);
    let layers = k.opt_usize("num_hidden_layers")?.unwrap_or(class.layers);
    let vocab = k.opt_usize("vocab_size")?.unwrap_or(class.vocab);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(class.eps) as f32;
    let tied = k.bool("tie_word_embeddings", tied_top.unwrap_or(class.tied))?;
    let heads = k.opt_usize("num_attention_heads")?.unwrap_or(class.heads);
    let kv = k.opt_usize("num_key_value_heads")?.or(class.kv).unwrap_or(heads);
    let hd = k.opt_usize("head_dim")?.unwrap_or(d / heads.max(1));
    if heads == 0 || kv == 0 || hd == 0 || heads % kv != 0 {
        return err(format!("{mt}: {heads} heads of {hd} over {kv} key heads are not whole heads a key head"));
    }
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("mlp_bias", &Value::Bool(false))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(class.inter);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let rp = standard_rope_of(&k, hd, max_pos, None)?;
    let [embed_x, residual_x, attn_x, logits_div] = [
        ("embedding_multiplier", class.mult[0]),
        ("residual_multiplier", class.mult[1]),
        ("attention_multiplier", class.mult[2]),
        ("logits_scaling", class.mult[3]),
    ]
    .map(|(key, unsaid)| k.opt_f64(key).map(|x| x.unwrap_or(unsaid) as f32));
    let (embed_x, residual_x, attn_x, logits_div) = (embed_x?, residual_x?, attn_x?, logits_div?);
    if logits_div == 0.0 {
        return err(format!("{mt}: logits_scaling = 0"));
    }
    let residual = if residual_x == 1.0 { Residual::Add } else { Residual::AddScaled(residual_x) };
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: Some(rp.clone()),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: attn_x,
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = cv.layer(prefix, l);
        let ar = names::roles(part::ATTN, &p, 0, |r| !r.ends_with("_bias") && !matches!(r, "q_norm" | "k_norm"));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(&mut shapes, &ar, &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kvw, d]), ("v", vec![kvw, d]), ("o", vec![d, q])]);
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: residual.clone() });
        roles.push(ar);
        let fr = names::roles(part::MLP, &p, 0, all);
        shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: None, residual: residual.clone() });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: embed_x, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head {
            tied,
            softcap: None,
            scale: 1.0 / logits_div,
            collapse: Collapse::None,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rp),
    };
    let mut out = finish(&k, desc, cv, prefix, roles, 0)?;
    for n in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        shapes.insert(n.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![d]);
    out.shapes = shapes;
    // (a head tied to the embedding that the checkpoint holds a copy of as well, granite-docling-v2-2b's, equal to the embedding: transformers ties the head
    // to the embedding over it and vLLM skips it)
    if tied {
        out.unread.push(cv.head(prefix));
    }
    Ok(out)
}

/// Ergo (`ergo`, ErgoForCausalLM; Amazon's), as transformers' reader of the family computes it (its modeling and configuration classes, written with the
/// release's authors; vLLM's, SGLang's and llama.cpp's readers compute the same), in its release's names (`names::ERGO`):
///  - every layer an attention, then a feed-forward, each between two RMS norms times their weight (eps `rms_norm_eps`), and each added by a gate a
///    channel: x = a x + b norm(o), b = sigmoid(w) and a = sqrt(1 - b^2) of the block's parameter w (`res_gate`; `GateP::unfloored`), the residual fp32;
///  - the attention: `num_attention_heads` query heads over `num_key_value_heads`, heads of hidden_size / num_attention_heads (`head_dim`, where it is
///    said, the same: the readers take one and the other), q, k and v one stored matrix (`attention.wqkv`: the query heads' rows, then the key heads',
///    then the value heads'), each head's queries and keys RMS-normed times their weight; every `global_attention_every_n_layers`-th layer (the 4th, the
///    8th, ..: `layer_types` where it is said) over the whole context with no positions, its scores times `global_attention_scale` where it is set; the
///    others over the last `local_attention_window` positions, the query's own among them, with the rotary of `rope_theta` over the whole head in
///    interleaved pairs; the scores times 1 / sqrt(head_dim); no biases;
///  - the first `num_dense_blocks` layers' feed-forward (`mlp_layer_types` where it is said) an MLP of `first_dense_intermediate_size` with no gate,
///    relu(x)^2 between its two products; the others' `num_experts` experts of `moe_intermediate_size`, the same MLP, `num_experts_per_tok` a token by
///    sigmoid scores (`moe_routing_method` "sigmoid_topk") chosen with a choice bias (`router_bias`) and weighed by the scores alone, divided by their
///    sum and times `moe_routed_scaling_factor`; each expert's output RMS-normed times its own weight before it is weighed (`Moe::out_norm`), and a
///    shared expert of `shared_intermediate_size` (the same MLP, its output normed so) added to the sum;
///  - the embedding fp32 and not scaled; the final norm; the head its own (its logits fp32: transformers' reader ties none).
/// The roundings are the reader's on a bf16 model: a block's input norm and the queries' and keys' norms rounded once to bf16, a block's output norm
/// and the residual fp32, each expert's normed output rounded once, the logits fp32.
/// As released every matrix is bf16 and [out, in] but the router and the shared expert's, stored [in, out], and the routed experts, stacked a layer and
/// each stored [in, out] (`Source::Transposed`: each turned as it is read). The MXFP8 release (`quantization_config` "mxfp8", [1, 32]) holds its routed
/// experts stacked as [experts, out, in] in FP8 E4M3 with a byte's power-of-two scale a run of 32 of a row (`X_scale`), named as their scales; every
/// other matrix as the bf16 release's. The MXFP4 release (`quantization_config` "mxfp4" and no other key) holds them stacked the same way in FP4:
/// E2M1 codes two a byte (U8 `[experts, out, in / 2]`, a row's even column in its byte's low four bits) with the same scales, a byte's power of two a
/// run of 32 values of a row (`X_scale`, U8 `[experts, out, in / 32]`); the description gives each stack its matrices' shape, `[experts, out, in]`. `moe_expert_output_rms_norm`, `moe_latent_size`, `moe_load_balance_strategy` and `source_tp_size`, which no
/// reader reads (the second builds no latent, the third is the training's), are held to the released values; `model_flavor` and `intermediate_size`
/// name nothing the readers compute. The defaults are the configuration class's.
///
/// `residual_gates_folded` (no release has it: the reading of a GGUF file writes it, `gguf_arch`'s `ergo` row) describes the file as llama.cpp's
/// converter writes it, which is not the release: each residual gate folded into its block, the output norm's weight times b (`*_norm.folded_weight`)
/// and the residual's factor a stored as the converter computed it (`*_residual.factor`), x = a x + norm(o) (`GateP::merged`).
fn ergo(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, quant: Option<&Value>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let d = k.opt_usize("hidden_size")?.unwrap_or(8192);
    let layers = k.opt_usize("num_hidden_layers")?.unwrap_or(64);
    let vocab = k.opt_usize("vocab_size")?.unwrap_or(262_144);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-12) as f32;
    if k.bool("tie_word_embeddings", tied_top.unwrap_or(false))? {
        return err(format!("{mt}: a head tied to the embedding, which no reader of the family ties"));
    }
    let (heads, kv) = (k.opt_usize("num_attention_heads")?.unwrap_or(64), k.opt_usize("num_key_value_heads")?.unwrap_or(8));
    if heads == 0 || kv == 0 || heads % kv != 0 || d % heads != 0 {
        return err(format!("{mt}: {heads} heads over {kv} key heads in a width of {d} are not whole heads of one width, a whole number a key head"));
    }
    let hd = d / heads;
    if let Some(h) = k.opt_usize("head_dim")?.filter(|&h| h != hd) {
        return err(format!(
            "{mt}: head_dim {h}, where hidden_size / num_attention_heads is {hd}: transformers' reader makes heads of the second, vLLM's of the first"
        ));
    }
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let every = k.opt_usize("global_attention_every_n_layers")?.unwrap_or(4);
    let window = match (k.opt_usize("local_attention_window")?, k.opt_usize("sliding_window")?) {
        (Some(a), Some(b)) if a != b => return err(format!("{mt}: local_attention_window {a} and sliding_window {b}, which are one setting")),
        (a, b) => a.or(b).unwrap_or(512),
    };
    if every == 0 || window == 0 {
        return err(format!("{mt}: global_attention_every_n_layers {every} and a window of {window}: each is 1 or more"));
    }
    let global_scale = match k.opt_f64("global_attention_scale")? {
        Some(s) if s <= 0.0 || !s.is_finite() => return err(format!("{mt}: global_attention_scale {s} is not a factor above 0")),
        s => s.map(|s| s as f32),
    };
    // (a layer's sort: the list where the config says one, else every `every`-th layer, from the `every`-th, over the whole context)
    let sliding: Vec<bool> = match k.raw("layer_types") {
        None => (0..layers).map(|l| (l + 1) % every != 0).collect(),
        Some(_) => per_layer(&k, "layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (sliding_attention or full_attention)")),
            })
            .collect::<Result<_>>()?,
    };
    let dense_blocks = k.opt_usize("num_dense_blocks")?.unwrap_or(1);
    let sparse: Vec<bool> = match k.raw("mlp_layer_types") {
        None => (0..layers).map(|l| l >= dense_blocks).collect(),
        Some(_) => per_layer(&k, "mlp_layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("sparse") => Ok(true),
                Some("dense") => Ok(false),
                _ => err(format!("{mt}: mlp_layer_types[{l}] = {t} is not supported (dense or sparse)")),
            })
            .collect::<Result<_>>()?,
    };
    let dense_inter = k.opt_usize("first_dense_intermediate_size")?.unwrap_or(32_768);
    let (mi, si) = (k.opt_usize("moe_intermediate_size")?.unwrap_or(4096), k.opt_usize("shared_intermediate_size")?.unwrap_or(8192));
    let (ne, top_k) = (k.opt_usize("num_experts")?.unwrap_or(256), k.opt_usize("num_experts_per_tok")?.unwrap_or(8));
    let route_scale = k.opt_f64("moe_routed_scaling_factor")?.unwrap_or(8f64.sqrt()) as f32;
    if sparse.iter().any(|&s| s) && (ne == 0 || top_k == 0 || top_k > ne || mi == 0 || si == 0) {
        return err(format!("{mt}: {top_k} of {ne} experts of {mi} beside a shared expert of {si}: experts of a width, and a shared expert, are wanted"));
    }
    // (read for their types and held to what the release says: what no reader computes otherwise)
    k.opt_usize("intermediate_size")?;
    k.str("model_flavor")?;
    k.expect("moe_routing_method", &Value::from("sigmoid_topk"))?;
    k.expect("moe_latent_size", &Value::from(0))?;
    k.expect("moe_expert_output_rms_norm", &Value::Bool(true))?;
    k.expect("moe_load_balance_strategy", &Value::from("deepseek"))?;
    k.expect("source_tp_size", &Value::from(1))?;
    // (the rotary of the sliding layers: transformers' rope parameters (a flat set, or a set a layer sort, the full layers' none), the base 1e6 unsaid)
    for key in ["rope_scaling", "rope_parameters", "rope_theta", "partial_rotary_factor"] {
        k.raw(key);
    }
    let object = |key: &str| tc.get(key).and_then(Value::as_object).filter(|o| !o.is_empty());
    let mut rp = object("rope_scaling").or_else(|| object("rope_parameters")).cloned().unwrap_or_default();
    if rp.contains_key("sliding_attention") || rp.contains_key("full_attention") {
        if rp.get("full_attention").is_some_and(|v| !v.is_null()) {
            return err(format!("{mt}: rope parameters of the full layers, which have no positions in the family's readers"));
        }
        rp = rp.get("sliding_attention").and_then(Value::as_object).cloned().unwrap_or_default();
    }
    if let Some(t) = tc.get("rope_theta").filter(|v| !v.is_null()) {
        rp.entry("rope_theta").or_insert(t.clone());
    }
    rp.entry("rope_theta").or_insert(Value::from(1_000_000.0));
    if let Some(p) = tc.get("partial_rotary_factor").filter(|v| !v.is_null()) {
        rp.entry("partial_rotary_factor").or_insert(p.clone());
    }
    let mut r = rope(&rp, hd, max_pos, &format!("{mt} rope_parameters"))?;
    if r.dim != hd {
        return err(format!("{mt}: a rotary of {} channels of a head of {hd}, where the family's turns the whole head", r.dim));
    }
    r.style = RopeStyle::Interleaved;
    // (the stored formats: none, or the MXFP8 or the MXFP4 release's routed experts; the scales' runs are of 32 values of a row in both)
    k.raw("quantization_config");
    let coded = match quant {
        None => false,
        Some(q) => {
            let what = format!("{mt}: quantization_config");
            let Some(o) = q.as_object() else { return err(format!("{what} = {q} is not an object")) };
            let qk = Keys::new(o, &what);
            match qk.str("quant_method")? {
                Some("mxfp8") => {
                    if qk.raw("weight_block_size") != Some(&serde_json::json!([1, 32])) {
                        return err(format!("{what}: weight_block_size {:?}, where the release's is [1, 32]", o.get("weight_block_size")));
                    }
                    qk.expect("activation_scheme", &Value::from("dynamic"))?;
                }
                // (the MXFP4 release names its method alone: the format's runs are of 32, and it says no other block)
                Some("mxfp4") => {
                    if let Some(b) = qk.raw("weight_block_size") {
                        return err(format!(
                            "{what}: quant_method \"mxfp4\" with weight_block_size {b}, where the release names none (MXFP4's runs are of 32)"
                        ));
                    }
                }
                m => {
                    return err(format!(
                        "{what}: quant_method {m:?}, where the description reads mxfp8 (the routed experts' FP8, a byte's scale a run of 32) and mxfp4 \
                         (their FP4 codes two a byte, such a scale a run of 32)"
                    ))
                }
            }
            qk.finish()?;
            if d % 32 != 0 || mi % 32 != 0 {
                return err(format!("{what}: experts of {mi} on a width of {d}, where each row is runs of 32"));
            }
            true
        }
    };
    let relu2 = Mlp { act: Act::Relu2, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
    let once = Norm { rounding: Rounding::Once, ..Norm::rms(eps) };
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: None,
            top_k,
            renorm: true,
            scale: route_scale,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            // (the family's readers hold the router in bf16: its fp32 matrix rounded before the fp32 product, the chosen weights rounded)
            rounded: true,
            capacity: None,
        },
        experts: ne,
        expert: relu2,
        shared: Some(relu2),
        shared_gate: false,
        latent: None,
        shared_average: false,
        experts_from: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        conv: None,
        out_norm: Some(once),
    };
    // (the gate as the GGUF converter folds it, `GateP::merged`: a key the release's config does not have, which the reading of such a file writes; the
    // tensors are then not the release's, and are named so: the folded weight of the output norm, and the residual's factor stored)
    let folded = k.bool("residual_gates_folded", false)?;
    let residual = Residual::Gated(GateP { temperature: 1.0, unfloored: true, merged: folded });
    let fold = |roles: &mut Vec<(String, Source)>| {
        if folded {
            for (role, src) in roles.iter_mut() {
                if let (Source::Tensor(n), "norm_out" | "res_gate") = (&mut *src, role.as_str()) {
                    *n = n.replace("_norm.weight", "_norm.folded_weight").replace("_residual.scale", "_residual.factor");
                }
            }
        }
    };
    let (q, kvw) = (heads * hd, kv * hd);
    let (mut blocks, mut roles, mut shapes, mut scales) = (Vec::new(), Vec::new(), BTreeMap::new(), BTreeMap::new());
    for l in 0..layers {
        let s = sliding[l];
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: s.then_some(window),
            sinks: false,
            rope: s.then(|| r.clone()),
            q_norm: Some(once),
            k_norm: Some(once),
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5) * if s { 1.0 } else { global_scale.unwrap_or(1.0) },
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::ERGO.layer(prefix, l);
        // (q, k and v: the rows of the one stored matrix, the query heads' first)
        let w = format!("{p}.{}", part::ERGO_QKV);
        let mut ar = names::roles(part::ERGO_ATTN, &p, 0, all);
        ar.extend(
            [("q", (0, q)), ("k", (q, q + kvw)), ("v", (q + kvw, q + 2 * kvw))].map(|(role, cut)| (role.to_string(), Source::RowsOf(w.clone(), vec![cut]))),
        );
        fold(&mut ar);
        shapes.insert(w, vec![q + 2 * kvw, d]);
        shape_roles(
            &mut shapes,
            &ar,
            &[("norm_in", vec![d]), ("o", vec![d, q]), ("q_norm", vec![hd]), ("k_norm", vec![hd]), ("norm_out", vec![d]), ("res_gate", vec![d])],
        );
        blocks.push(Block { norm_in: once, body: Body::Mixer(Mixer::Attention(a)), norm_out: Some(Norm::rms(eps)), residual: residual.clone() });
        roles.push(ar);
        let (body, fr) = if !sparse[l] {
            let mut fr = names::roles(part::ERGO_MLP, &p, 0, all);
            fold(&mut fr);
            shape_roles(
                &mut shapes,
                &fr,
                &[("norm_in", vec![d]), ("up", vec![dense_inter, d]), ("down", vec![d, dense_inter]), ("norm_out", vec![d]), ("res_gate", vec![d])],
            );
            (Ffn::Mlp(relu2), fr)
        } else {
            let mut fr = names::roles(if coded { part::ERGO_MOE_FP8 } else { part::ERGO_MOE }, &p, 0, all);
            fold(&mut fr);
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("norm_in", vec![d]),
                    ("choice_bias", vec![ne]),
                    ("expert_out_norm", vec![ne, d]),
                    ("shared_out_norm", vec![d]),
                    ("norm_out", vec![d]),
                    ("res_gate", vec![d]),
                ],
            );
            shape_sources(&mut shapes, &fr, &[("router", vec![ne, d]), ("shared_up", vec![si, d]), ("shared_down", vec![d, si])]);
            // (the routed experts' stacks as stored: each expert's [in, out], or the MXFP8 and MXFP4 releases' [out, in] with its scales a run of 32 of
            // a row; an expert's matrices at their rows and columns: the MXFP4 release's codes as released are two to a byte)
            let (up, down) = (format!("{p}.feed_forward.up_proj"), format!("{p}.feed_forward.down_proj"));
            if coded {
                for (w, shape) in [(up, vec![ne, mi, d]), (down, vec![ne, d, mi])] {
                    let mut grid = shape.clone();
                    grid[2] /= 32;
                    shapes.insert(format!("{w}_scale"), grid);
                    scales.insert(w.clone(), format!("{w}_scale"));
                    shapes.insert(w, shape);
                }
            } else {
                shapes.insert(up, vec![ne, d, mi]);
                shapes.insert(down, vec![ne, mi, d]);
            }
            (Ffn::Moe(moe.clone()), fr)
        };
        blocks.push(Block { norm_in: once, body: Body::Ffn(body), norm_out: Some(Norm::rms(eps)), residual: residual.clone() });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head {
            tied: false,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::None,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: sliding.iter().any(|&s| s).then_some(r),
    };
    let mut out = finish(&k, desc, &names::ERGO, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    (out.shapes, out.scales) = (shapes, scales);
    Ok(out)
}

/// Ricursive (`ricursive`, RicursiveForCausalLM; Ripple): a dense decoder of Llama-style parts, each between two RMS norms with a weight (the part's
/// output is normed, then added), with these of its own:
///  - `layer_types` says a layer "sliding_attention" or "full_attention" (unsaid: every fifth layer, the fifth first, is full). A sliding layer's query
///    sees `sliding_window` positions, its own among them (1,024 unsaid; null: every position), and its queries and keys turn by the plain rotary of
///    `rope_theta` over the whole head; a full layer has no positions at all. `is_hybrid_swa` and `hybrid_layer_pattern`, which a release writes, are
///    the class's own restatement of `layer_types`, and the second must agree with it;
///  - the queries and keys are normed a head, each norm with a weight, before the rotation; the scores scaled by 1 / sqrt(`head_dim`), the heads of
///    `head_dim` whatever the hidden width (Ripple's 80 heads of 128 are twice its 5,120);
///  - `use_gated_attention` (unsaid: true): each channel of the heads' outputs times the sigmoid of its value of a product of the block's input
///    (`self_attn.g_proj`), before the output product. `gate_full_precision` says where the release rounds that sigmoid and selects nothing here;
///  - `use_valres` (unsaid: false): the value residual (`Attn::v_res`), the values' product of the blend of the block's input and the scaled embedding by
///    the sigmoid of the layer's `self_attn.value_res_lambda`;
///  - `ffn_clamp_threshold` (unsaid, null or 0: none): the gated MLP's gate held to it above and its up within it of zero, before the gate's SiLU
///    (`Clamp::Gate`); `hidden_act` must be silu;
///  - `embed_scale` (unsaid or null: none) multiplies the embedding. The release multiplies its bf16 rows by the number as bf16 holds it, so the
///    description's scale is that bf16 (Ripple's 71.554 is 71.5); a reader that multiplies in fp32 uses the number itself.
/// No biases. The head is its own unless `tie_word_embeddings`. `hidden_size`, `num_hidden_layers`, `num_attention_heads` and `intermediate_size` must
/// be said (the readers' classes default them differently), and a `sliding_window` of 0 is refused (one reader refuses it, another gives it to its
/// attention as it is).
fn ricursive(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    // (the width, the depth, the heads and the MLP's width must be said: the readers' classes of the family default them differently)
    let (d, layers) = (k.usize("hidden_size")?, k.usize("num_hidden_layers")?);
    let vocab = k.opt_usize("vocab_size")?.unwrap_or(100_352);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-6) as f32;
    let tied = k.bool("tie_word_embeddings", tied_top.unwrap_or(false))?;
    let (heads, kv) = (k.usize("num_attention_heads")?, k.opt_usize("num_key_value_heads")?.unwrap_or(8));
    let hd = k.opt_usize("head_dim")?.unwrap_or(128);
    if heads == 0 || kv == 0 || hd == 0 || heads % kv != 0 {
        return err(format!("{mt}: {heads} heads of {hd} over {kv} key heads are not whole heads a key head"));
    }
    let inter = k.usize("intermediate_size")?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("hidden_act", &Value::from("silu"))?;
    let theta = k.opt_f64("rope_theta")?.unwrap_or(10_000.0);
    // (null: a sliding layer sees every position, and still turns; unsaid: the class's 1,024)
    let window = match k.m.get("sliding_window") {
        Some(Value::Null) => k.raw("sliding_window").and(None),
        _ => match k.opt_usize("sliding_window")?.unwrap_or(1024) {
            0 => return err(format!("{mt}: sliding_window = 0, which one reader of the family refuses and another gives its attention as it is")),
            w => Some(w),
        },
    };
    let sliding: Vec<bool> = match k.raw("layer_types") {
        None => (0..layers).map(|l| l % 5 != 4).collect(),
        Some(_) => per_layer(&k, "layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("full_attention") => Ok(false),
                Some("sliding_attention") => Ok(true),
                _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (full_attention or sliding_attention)")),
            })
            .collect::<Result<_>>()?,
    };
    // (the class recomputes these two from layer_types; a pattern that says otherwise is another model than the one the class builds)
    k.raw("is_hybrid_swa");
    if let Some(p) = k.raw("hybrid_layer_pattern") {
        let said: Option<Vec<bool>> = p.as_array().map(|v| v.iter().map(|x| x.as_u64() == Some(1)).collect());
        if said.as_ref() != Some(&sliding) {
            return err(format!("{mt}: hybrid_layer_pattern = {p} does not agree with layer_types (1 a sliding layer, 0 a full one)"));
        }
    }
    let gated_out = k.bool("use_gated_attention", true)?;
    k.bool("gate_full_precision", true)?;
    let v_res = k.bool("use_valres", false)?;
    let clamp = match k.opt_f64("ffn_clamp_threshold")? {
        None | Some(0.0) => None,
        Some(c) if c > 0.0 && c.is_finite() => Some(Clamp::Gate(c as f32)),
        Some(c) => return err(format!("{mt}: ffn_clamp_threshold = {c} is not a limit")),
    };
    let scale = match k.opt_f64("embed_scale")? {
        None => 1.0,
        Some(x) if x != 0.0 && x.is_finite() => crate::runtime::reference::bf16(x as f32),
        Some(x) => return err(format!("{mt}: embed_scale = {x} is not a factor")),
    };
    let rope = rope(
        &Map::from_iter([("rope_type".to_string(), Value::from("default")), ("rope_theta".to_string(), Value::from(theta))]),
        hd,
        max_pos,
        &format!("{mt} rope_theta"),
    )?;
    let (n, mlp) = (Norm::rms(eps), Mlp { act: Act::Silu, gated: true, bias: false, clamp, scales: None, norm: None, out_scale: false, conv: None });
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for (l, &slides) in sliding.iter().enumerate() {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: window.filter(|_| slides),
            sinks: false,
            rope: slides.then(|| rope.clone()),
            q_norm: Some(n),
            k_norm: Some(n),
            v_norm: None,
            gate: gated_out.then_some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: None }),
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let ar = names::roles(part::RICURSIVE_ATTN, &p, 0, |r| (r != "g" || gated_out) && (r != "v_res" || v_res));
        let fr = names::roles(part::RICURSIVE_MLP, &p, 0, all);
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("o", vec![d, q]),
                ("q_norm", vec![hd]),
                ("k_norm", vec![hd]),
                ("g", vec![q, d]),
                ("v_res", vec![1]),
                ("norm_out", vec![d]),
            ],
        );
        shape_roles(
            &mut shapes,
            &fr,
            &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter]), ("norm_out", vec![d])],
        );
        blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Attention(a)), norm_out: Some(n), residual: Residual::Add });
        blocks.push(Block { norm_in: n, body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: Some(n), residual: Residual::Add });
        roles.extend([ar, fr]);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: sliding.iter().any(|s| *s).then_some(rope),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// What a family of layers by type leaves unsaid, and whether some layers' feed-forward is a mixture of experts (`layer_typed`).
struct LayerTyped {
    heads: usize,
    kv: usize,
    inter: usize,
    window: usize,
    /// The rotary's base on the layers over the whole context and on the windowed ones, where a config has no `rope_parameters`: None where the class's
    /// own default is a scaled rotary, which a config must then say.
    thetas: Option<(f64, f64)>,
    experts: bool,
}

const MELLUM: LayerTyped = LayerTyped { heads: 32, kv: 4, inter: 7168, window: 1024, thetas: Some((500_000.0, 10_000.0)), experts: true };
/// Aion 1.0 Instruct (`aion_instruct`): the same attention a layer type, a gated MLP in every layer, no draft layers.
const AION: LayerTyped = LayerTyped { heads: 24, kv: 8, inter: 8192, window: 2048, thetas: None, experts: false };

/// Mellum 2 (`mellum`, MellumForCausalLM): a pre-norm decoder of Qwen3-style attention (queries and keys normed a head, each norm with a weight,
/// before the rotation) and, a layer, a mixture of experts or a gated MLP.
///  - `layer_types` says a layer "full_attention" or "sliding_attention" (unsaid: every layer full); a sliding layer's query sees `sliding_window`
///    positions, its own among them (1,024 unsaid);
///  - `rope_parameters` holds the rotary of each layer type under the type's name (Mellum 2.1: yarn at a base of 500,000 on the full layers, plain
///    on the sliding ones); unsaid, the class's: plain, 500,000 on full layers and 10,000 on sliding ones. A type's `partial_rotary_factor` rotates a
///    part of the head;
///  - `mlp_layer_types` says a layer "sparse" (the experts: `num_experts` of `moe_intermediate_size`, the softmax of the router's logits, the best
///    `num_experts_per_tok` kept and, with `norm_topk_prob`, divided by their sum; no shared expert) or "dense" (an MLP of `intermediate_size`);
///    unsaid, every layer sparse.
/// The defaults are transformers' configuration class's. The draft layers of the releases that have them (`num_mtp_layers`, `mtp.`) are counted and
/// left unread. `use_sliding_window` and `max_window_layers`, which the releases still write, are an earlier class's keys and select nothing here.
fn layer_typed(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, f: &LayerTyped) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    // (a null `num_key_value_heads` is refused: the class's default is its count where the key is absent, and what a null one means the classes do not say alike)
    if tc.get("num_key_value_heads").is_some_and(Value::is_null) {
        return err(format!("{mt}: num_key_value_heads is null: say the count"));
    }
    let (heads, kv) = (k.opt_usize("num_attention_heads")?.unwrap_or(f.heads), k.opt_usize("num_key_value_heads")?.unwrap_or(f.kv));
    let hd = k.opt_usize("head_dim")?.unwrap_or(128);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(f.inter);
    // (the experts' keys are read where the family has experts: elsewhere a config that names them is refused, by its unknown keys)
    let (moe_inter, experts) =
        if f.experts { (k.opt_usize("moe_intermediate_size")?.unwrap_or(896), k.opt_usize("num_experts")?.unwrap_or(64)) } else { (0, 0) };
    let moe = Moe {
        router: Router {
            score: RouterScore::Softmax,
            logit_scale: 1.0,
            bias: false,
            groups: None,
            top_k: if f.experts { k.opt_usize("num_experts_per_tok")?.unwrap_or(8) } else { 0 },
            renorm: !f.experts || k.bool("norm_topk_prob", true)?,
            scale: 1.0,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts,
        expert: gated(act),
        shared: None,
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let window = k.opt_usize("sliding_window")?.unwrap_or(f.window);
    // (an earlier class's keys, still in the releases' configs; the class reads `layer_types`)
    k.raw("use_sliding_window");
    k.raw("max_window_layers");
    let list = |key: &str, a: &str, b: &str, unsaid: bool| -> Result<Vec<bool>> {
        match k.raw(key) {
            None => Ok(vec![unsaid; layers]),
            Some(_) => per_layer(&k, key, layers)?
                .iter()
                .enumerate()
                .map(|(l, t)| match t.as_str() {
                    Some(x) if x == a => Ok(false),
                    Some(x) if x == b => Ok(true),
                    _ => err(format!("{mt}: {key}[{l}] = {t} is not supported ({a} or {b})")),
                })
                .collect(),
        }
    };
    let sliding = list("layer_types", "full_attention", "sliding_attention", false)?;
    let sparse = if f.experts { list("mlp_layer_types", "dense", "sparse", true)? } else { vec![false; layers] };
    let plain = |theta: f64| Map::from_iter([("rope_type".to_string(), Value::from("default")), ("rope_theta".to_string(), Value::from(theta))]);
    let (full_rope, sliding_rope) = match k.raw("rope_parameters") {
        None => match f.thetas {
            Some((full, sliding)) => (plain(full), plain(sliding)),
            None => return err(format!("{mt}: no rope_parameters, where the class's own are a scaled rotary: the config must say them")),
        },
        Some(Value::Object(o)) => {
            let of = |ty: &str, needed: bool, unsaid: f64| match o.get(ty) {
                Some(Value::Object(p)) => Ok(p.clone()),
                None if !needed => Ok(plain(unsaid)),
                _ => err(format!("{mt}: rope_parameters has no {ty}, which its layer_types name")),
            };
            if let Some(other) = o.keys().find(|t| !matches!(t.as_str(), "full_attention" | "sliding_attention")) {
                return err(format!("{mt}: rope_parameters.{other} is not a layer type (full_attention, sliding_attention)"));
            }
            let (full, slid) = f.thetas.unwrap_or((10_000.0, 10_000.0));
            (of("full_attention", sliding.iter().any(|s| !s), full)?, of("sliding_attention", sliding.iter().any(|s| *s), slid)?)
        }
        Some(v) => return err(format!("{mt}: rope_parameters = {v} is not the rotary of each layer type")),
    };
    let ropes = (
        rope(&full_rope, hd, max_pos, &format!("{mt} rope_parameters.full_attention"))?,
        rope(&sliding_rope, hd, max_pos, &format!("{mt} rope_parameters.sliding_attention"))?,
    );
    // (the draft layers' count under the class's name, or the one the -MTP releases write)
    let mtp_layers = if f.experts { k.opt_usize("num_mtp_layers")?.or(k.opt_usize("num_nextn_predict_layers")?).unwrap_or(0) } else { 0 };
    if f.experts {
        k.raw("mtp_layer_types");
        k.raw("mtp_mlp_layer_types");
    }
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: sliding[l].then_some(window),
            sinks: false,
            rope: Some(if sliding[l] { ropes.1.clone() } else { ropes.0.clone() }),
            q_norm: Some(Norm::rms(eps)),
            k_norm: Some(Norm::rms(eps)),
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let ar = names::roles(part::ATTN, &p, 0, |r| !r.ends_with("_bias"));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kvw, d]), ("v", vec![kvw, d]), ("o", vec![d, q]), ("q_norm", vec![hd]), ("k_norm", vec![hd])],
        );
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        if sparse[l] {
            let fr = names::roles(part::QWEN_MOE, &p, experts, |r| !r.starts_with("shared"));
            shape_roles(
                &mut shapes,
                &fr,
                &[("norm_in", vec![d]), ("router", vec![experts, d]), ("experts_gate_up", vec![moe_inter, d]), ("experts_down", vec![d, moe_inter])],
            );
            blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Moe(moe.clone())), norm_out: None, residual: Residual::Add });
            roles.push(fr);
        } else {
            let fr = names::roles(part::MLP, &p, 0, all);
            shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: None, residual: Residual::Add });
            roles.push(fr);
        }
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(ropes.0),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, mtp_layers)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// Flint (`flint`, FlintForCausalLM): a Qwen3-MoE-style decoder of attention with a learned sink a head and, past its first layers, a mixture of experts
/// beside a shared expert added in full.
///  - the attention's queries and keys are normed a head, each norm with a weight, before the rotation; the scores scaled by 1 / sqrt(head_dim); a learned
///    logit a head (`softmax_type` "learnable", the checkpoint's `softmax_offset`) takes part in the softmax and attends to nothing;
///  - `layer_types` says a layer "full_attention" or "sliding_attention", a sliding layer's query seeing `sliding_window` positions, its own among them
///    (`use_sliding_window`: true); `no_rope_layer_indices` lists the layers with no positions, every other turning by the model's rotary (`rope_theta`);
///  - the layers of `mlp_only_layers` are the gated MLP of `intermediate_size`; every other is `num_experts` experts of `moe_intermediate_size`: the
///    router's sigmoid scores with no choice bias, the best `num_experts_per_tok` divided by their sum (`norm_topk_prob`), and a gated shared expert of
///    `shared_expert_intermediate_size` added in full, with no gate (`decoder_sparse_step` 1: every layer the list does not name);
///  - pre-norm residuals, RMS norms with a weight at `rms_norm_eps`; no biases; a head of its own.
/// The family's two readers read the three lists otherwise where a config does not give them (transformers' class: layer i full where i < 2, i mod 4 is 1
/// or it is the last, the first two layers dense; vLLM's: every layer full and sparse) and tell a layer's positions apart otherwise (transformers' turns the
/// sliding layers alone, vLLM's every layer the list does not name): a config is read where it gives the three and its layers with no positions are
/// exactly its full ones, as the release's, and refused otherwise. The other defaults are the configuration classes' (the two agree on them).
fn flint(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    let (heads, kv) = (k.opt_usize("num_attention_heads")?.unwrap_or(32), k.opt_usize("num_key_value_heads")?.unwrap_or(4));
    let hd = k.opt_usize("head_dim")?.unwrap_or(128);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(6144);
    let (moe_inter, shared_inter) = (k.opt_usize("moe_intermediate_size")?.unwrap_or(512), k.opt_usize("shared_expert_intermediate_size")?.unwrap_or(1024));
    let (experts, top_k) = (k.opt_usize("num_experts")?.unwrap_or(256), k.opt_usize("num_experts_per_tok")?.unwrap_or(6));
    k.expect("router_score_function", &Value::from("sigmoid"))?;
    k.expect("softmax_type", &Value::from("learnable"))?;
    k.expect("decoder_sparse_step", &Value::from(1))?;
    k.expect("use_sliding_window", &Value::Bool(true))?;
    let renorm = k.bool("norm_topk_prob", true)?;
    let window = k.opt_usize("sliding_window")?.unwrap_or(513);
    let unsaid = |key: &str| Error(format!("{mt}: no {key}, which the family's two readers read otherwise where a config does not give it"));
    let sliding: Vec<bool> = per_layer(&k, "layer_types", layers)?
        .iter()
        .enumerate()
        .map(|(l, t)| match t.as_str() {
            Some("full_attention") => Ok(false),
            Some("sliding_attention") => Ok(true),
            _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (full_attention or sliding_attention)")),
        })
        .collect::<Result<_>>()?;
    // (a list of layer numbers, each a layer of the model's)
    let layer_list = |key: &str| -> Result<BTreeSet<usize>> {
        let v = k.raw(key).ok_or_else(|| unsaid(key))?;
        let list = v.as_array().ok_or_else(|| Error(format!("{mt}: {key} = {v} is not a list of layers")))?;
        list.iter()
            .map(|x| x.as_u64().map(|l| l as usize).filter(|&l| l < layers).ok_or_else(|| Error(format!("{mt}: {key} names {x}, not one of {layers} layers"))))
            .collect()
    };
    let full: BTreeSet<usize> = (0..layers).filter(|&l| !sliding[l]).collect();
    let nope = layer_list("no_rope_layer_indices")?;
    if nope != full {
        return err(format!(
            "{mt}: no_rope_layer_indices {nope:?} are not the full-attention layers {full:?}: the family's readers tell such a layer's positions apart otherwise"
        ));
    }
    let dense = layer_list("mlp_only_layers")?;
    let rope = standard_rope_of(&k, hd, max_pos, None)?;
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: false,
            groups: None,
            top_k,
            renorm,
            scale: 1.0,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts,
        expert: gated(act),
        shared: Some(gated(act)),
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: sliding[l].then_some(window),
            sinks: true,
            rope: (!nope.contains(&l)).then(|| rope.clone()),
            q_norm: Some(Norm::rms(eps)),
            k_norm: Some(Norm::rms(eps)),
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let mut ar = names::roles(part::ATTN, &p, 0, |r| !r.ends_with("_bias"));
        ar.extend(names::roles(part::FLINT_SINKS, &p, 0, all));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("o", vec![d, q]),
                ("q_norm", vec![hd]),
                ("k_norm", vec![hd]),
                ("sinks", vec![heads]),
            ],
        );
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        if dense.contains(&l) {
            let fr = names::roles(part::MLP, &p, 0, all);
            shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: None, residual: Residual::Add });
            roles.push(fr);
        } else {
            let fr = names::roles(part::QWEN_MOE, &p, experts, |r| r != "shared_router");
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("norm_in", vec![d]),
                    ("router", vec![experts, d]),
                    ("experts_gate_up", vec![moe_inter, d]),
                    ("experts_down", vec![d, moe_inter]),
                    ("shared_gate", vec![shared_inter, d]),
                    ("shared_up", vec![shared_inter, d]),
                    ("shared_down", vec![d, shared_inter]),
                ],
            );
            blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Moe(moe.clone())), norm_out: None, residual: Residual::Add });
            roles.push(fr);
        }
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rope),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// The architecture LLaDA2's configs name (`LLaDA2MoeModelLM`): what the family is told apart by.
pub const LLADA2: &str = "LLaDA2MoeModelLM";

/// The mask token of the family's vocabulary and its block where a config says none, as SGLang's reader has them (python/sglang/srt/dllm/config.py).
const LLADA2_MASK: usize = 156_895;
const LLADA2_BLOCK: usize = 32;

/// LLaDA2 (`LLaDA2MoeModelLM`), a text diffusion model of routed experts, for the config as SGLang's reader defines it (python/sglang/srt/models/llada2.py and
/// python/sglang/srt/dllm/config.py; Apache License 2.0, Copyright 2023-2026 SGLang Team):
///  - it writes a block of `block_size` tokens at a time (`kinds::BlockSteps`): every attention is over whole blocks from the sequence's first token
///    (`Attn::block`), the prompt's too; the mask token is the family's own; a config that names both `delete_token_id` and `split_token_id` is of a model
///    that says them;
///  - `num_attention_heads` query heads over `num_key_value_heads` of `head_dim` (unsaid: hidden_size / heads); q, k and v are one stored matrix
///    (`attention.query_key_value`: the queries' rows, the keys', the values'), no biases (`use_bias`, `use_qkv_bias`); an RMS norm with a weight on each
///    head's queries and keys (`use_qk_norm`, true unsaid); the rotary of `rope_theta` over `partial_rotary_factor` of a head (or `rotary_dim`);
///  - the first `first_k_dense_replace` layers a gated MLP of `intermediate_size`, every other `num_experts` experts of `moe_intermediate_size`,
///    `num_experts_per_tok` a token, scored by a sigmoid with a choice bias or a softmax with none (`score_function`, `moe_router_enable_expert_bias`),
///    within the best `topk_group` of `n_group` groups where a config has them, divided by their sum (`norm_topk_prob`), times `routed_scaling_factor`;
///    beside them `num_shared_experts` shared experts as one MLP of that many times `moe_shared_expert_intermediate_size` (unsaid: `moe_intermediate_size`);
///  - with `expert_capacity` the tokens of a block choose among the same experts of that many (`Router::capacity`), the chosen always divided by their sum, and
///    `n_group` and `topk_group` say nothing: the choice is among all the experts;
///  - pre-norm residuals, RMS norms with a weight at `rms_norm_eps`; the embedding under the name `word_embeddings`; a head of its own or tied.
/// The router's product is of bf16 weights with fp32 sums whatever `router_dtype` says (`experts::router_bf16`). Refused by name: biases, a head normed by
/// its columns (`norm_head`), a block size other than the reader's where `expert_capacity` does not fix it, one of the two edit tokens without the other.
/// A checkpoint may hold the text model under `model.language_model.` with the head at `model.lm_head`, and a layer's experts as three stacks, as the
/// reader takes both; `have` its tensors' names, where they are known.
fn llada2(tc: &Map<String, Value>, tied_top: Option<bool>, have: Option<&BTreeSet<String>>) -> Result<Described> {
    let mt = LLADA2;
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    let heads = k.usize("num_attention_heads")?;
    let kv = k.opt_usize("num_key_value_heads")?.unwrap_or(heads);
    let hd = match k.opt_usize("head_dim")? {
        Some(h) => h,
        None if heads > 0 && d % heads == 0 => d / heads,
        None => return err(format!("{mt}: {heads} heads in a width of {d} are not whole heads, and no head_dim is given")),
    };
    if heads == 0 || kv == 0 || heads % kv != 0 || hd == 0 {
        return err(format!("{mt}: {heads} heads of {hd} over {kv} key heads: a whole number of heads a key head is wanted"));
    }
    for key in ["use_bias", "use_qkv_bias", "norm_head", "norm_softmax", "using_split_qkv_in_self_attention", "use_sliding_window"] {
        k.expect(key, &Value::Bool(false))?;
    }
    k.expect("use_rmsnorm", &Value::Bool(true))?;
    // (training's, and the first layer of a window that is off)
    for key in ["embedding_dropout", "output_dropout", "max_window_layers"] {
        k.raw(key);
    }
    k.str("router_dtype")?;
    let qk = k.bool("use_qk_norm", true)?.then(|| Norm::rms(eps));
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let turned = k.opt_usize("rotary_dim")?;
    let rope = standard_rope_of(&k, hd, max_pos, None)?;
    if let Some(r) = turned.filter(|&r| r != rope.dim) {
        return err(format!("{mt}: rotary_dim {r}, where partial_rotary_factor and a head of {hd} make {}", rope.dim));
    }
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    if act != Act::Silu {
        return err(format!("{mt}: hidden_act {act:?}, where the family's reader takes silu alone"));
    }
    let experts = k.opt_usize("num_experts")?.unwrap_or(0);
    let dense = if experts == 0 { layers } else { k.opt_usize("first_k_dense_replace")?.unwrap_or(0).min(layers) };
    let inter = if dense > 0 { k.usize("intermediate_size")? } else { k.opt_usize("intermediate_size")?.unwrap_or(0) };
    // (the blocks: the config's, which an expert capacity needs; without one the family's reader takes its own number whatever the config says)
    let capacity = k.opt_usize("expert_capacity")?;
    let size = match (k.opt_usize("block_size")?, capacity) {
        (Some(n), Some(_)) if n.is_power_of_two() => n,
        (n, Some(_)) => return err(format!("{mt}: expert_capacity with a block_size of {n:?}, where a power of two is wanted")),
        (None | Some(LLADA2_BLOCK), None) => LLADA2_BLOCK,
        (Some(n), None) => return err(format!("{mt}: block_size {n} without expert_capacity, where the family's reader runs blocks of {LLADA2_BLOCK}")),
    };
    let mask = match k.opt_usize("mask_token_id")? {
        None | Some(LLADA2_MASK) => LLADA2_MASK,
        Some(m) => return err(format!("{mt}: mask_token_id {m}, where the family's reader has {LLADA2_MASK}")),
    };
    let edits = match (k.opt_usize("delete_token_id")?, k.opt_usize("split_token_id")?) {
        (None, None) => None,
        (Some(a), Some(b)) if a != b && a != mask && b != mask && a < vocab && b < vocab => {
            Some(crate::runtime::kinds::BlockEdits { delete: a as u32, split: b as u32 })
        }
        (a, b) => {
            return err(format!(
                "{mt}: delete_token_id {a:?} and split_token_id {b:?}: two tokens of the vocabulary of {vocab} beside the mask {mask} are wanted"
            ))
        }
    };
    if mask >= vocab {
        return err(format!("{mt}: the family's mask token {mask} is past the vocabulary of {vocab}"));
    }
    let moe = if dense < layers {
        let (mi, top_k) = (k.usize("moe_intermediate_size")?, k.usize("num_experts_per_tok")?);
        let bias = k.bool("moe_router_enable_expert_bias", false)?;
        let score = match (k.str("score_function")?, bias) {
            (Some("sigmoid"), true) => RouterScore::Sigmoid,
            (Some("softmax") | None, false) => RouterScore::Softmax,
            (s, b) => {
                return err(format!(
                    "{mt}: score_function {s:?} with moe_router_enable_expert_bias {b}: a sigmoid with a bias or a softmax with none is wanted"
                ))
            }
        };
        let renorm = k.bool("norm_topk_prob", false)?;
        let groups = match (k.opt_usize("n_group")?.unwrap_or(0), k.opt_usize("topk_group")?.unwrap_or(0)) {
            (0, 0) => None,
            (g, keep) if g > 0 && keep > 0 && keep <= g && experts % g == 0 => Some((g, keep)),
            (g, keep) => return err(format!("{mt}: the best {keep} of {g} groups of {experts} experts")),
        };
        // (one group of which one is kept is every expert; a block's choice is among all the experts, and the release's reader leaves the groups out of it)
        let groups = groups.filter(|&g| g != (1, 1) && capacity.is_none());
        if top_k == 0 || top_k > experts {
            return err(format!("{mt}: {top_k} experts a token of {experts}"));
        }
        if let Some(c) = capacity {
            if c < top_k || c > experts || score != RouterScore::Sigmoid {
                return err(format!("{mt}: expert_capacity {c} of {experts} experts, {top_k} a token, {score:?} scores: sigmoid scores are wanted"));
            }
        }
        let shared = match k.opt_usize("num_shared_experts")?.unwrap_or(0) {
            0 => {
                k.raw("moe_shared_expert_intermediate_size");
                None
            }
            n => Some(n * k.opt_usize("moe_shared_expert_intermediate_size")?.unwrap_or(mi)),
        };
        let router = Router {
            score,
            logit_scale: 1.0,
            bias,
            groups,
            top_k,
            // (a block's choice divides the chosen by their sum whatever the config says; of one expert a token there is nothing to divide)
            renorm: if capacity.is_some() { top_k > 1 } else { renorm },
            scale: k.opt_f64("routed_scaling_factor")?.unwrap_or(1.0) as f32,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: capacity.map(|c| (size, c)),
        };
        let moe = Moe {
            router,
            experts,
            expert: gated(act),
            shared: shared.map(|_| gated(act)),
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        };
        Some((moe, mi, shared))
    } else {
        for key in
            ["moe_intermediate_size", "num_experts_per_tok", "moe_router_enable_expert_bias", "score_function", "norm_topk_prob", "n_group", "topk_group"]
        {
            k.raw(key);
        }
        for key in ["num_shared_experts", "moe_shared_expert_intermediate_size", "routed_scaling_factor", "first_k_dense_replace"] {
            k.raw(key);
        }
        None
    };
    // (the text model's place in the checkpoint: `model.`, or under `language_model` with the head beside it)
    let under = "model.language_model.";
    let wrapped = have.is_some_and(|h| h.iter().any(|n| n.starts_with(under)));
    let prefix = if wrapped { under } else { "model." };
    let cv = &names::LLADA2;
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: Some(rope.clone()),
            q_norm: qk,
            k_norm: qk,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: Some(size),
        };
        let p = cv.layer(prefix, l);
        let (q, kvw) = (heads * hd, kv * hd);
        // (q, k and v: the rows of the one stored matrix, the query heads' first)
        let w = format!("{p}.{}", part::LLADA2_QKV);
        let mut ar = names::roles(part::LLADA2_ATTN, &p, 0, |r| qk.is_some() || !r.ends_with("_norm"));
        ar.extend([("q", (0, q)), ("k", (q, q + kvw)), ("v", (q + kvw, q + 2 * kvw))].map(|(r, cut)| (r.to_string(), Source::RowsOf(w.clone(), vec![cut]))));
        shapes.insert(w, vec![q + 2 * kvw, d]);
        shape_roles(&mut shapes, &ar, &[("norm_in", vec![d]), ("o", vec![d, q]), ("q_norm", vec![hd]), ("k_norm", vec![hd])]);
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        let (body, fr) = match moe.as_ref().filter(|_| l >= dense) {
            None => {
                let fr = names::roles(part::MLP, &p, 0, all);
                shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
                (Ffn::Mlp(gated(act)), fr)
            }
            Some((m, mi, shared)) => {
                let stacked = have.is_some_and(|h| h.contains(&format!("{p}.mlp.experts.gate_proj")));
                let table = if stacked { part::LLADA2_MOE_STACKED } else { part::LING_MOE };
                let keep = |r: &str| (m.router.bias || r != "choice_bias") && (shared.is_some() || !r.starts_with("shared_"));
                let mut fr = names::roles(part::LLADA2_FFN_NORM, &p, 0, all);
                fr.extend(names::roles(table, &p, experts, keep));
                let si = shared.unwrap_or(0);
                let (up, down) = match stacked {
                    true => (vec![experts, *mi, d], vec![experts, d, *mi]),
                    false => (vec![*mi, d], vec![d, *mi]),
                };
                if let Some((_, Source::Rows(two))) = fr.iter().find(|(r, _)| r == "experts_gate_up") {
                    shapes.extend(two.iter().map(|n| (n.clone(), up.clone())));
                }
                shape_roles(
                    &mut shapes,
                    &fr,
                    &[
                        ("norm_in", vec![d]),
                        ("router", vec![experts, d]),
                        ("choice_bias", vec![experts]),
                        ("experts_gate_up", up),
                        ("experts_down", down),
                        ("shared_gate", vec![si, d]),
                        ("shared_up", vec![si, d]),
                        ("shared_down", vec![d, si]),
                    ],
                );
                (Ffn::Moe(m.clone()), fr)
            }
        };
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(body), norm_out: None, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rope),
    };
    let mut out = finish(&k, desc, cv, prefix, roles, 0)?;
    if wrapped {
        out.head = out.head.map(|_| "model.lm_head.weight".to_string());
    }
    out.steps = Some(crate::runtime::kinds::BlockSteps { size, mask: mask as u32, edits });
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// Cohere2 MoE (`cohere2_moe`, Cohere2MoeForCausalLM: Command A+), as transformers' `Cohere2MoeConfig` and its modelling read it, held to vLLM's and SGLang's
/// `cohere2_moe.py` where they read it otherwise:
///  - each layer a parallel block (`Residual::Parallel`): one input norm, the attention and the feed-forward both on its output, both added to the residual;
///    the norm RMS times its weight where `rms_norm_eps` is given, else Cohere's LayerNorm, times its weight and with no bias, at `layer_norm_eps`; the
///    final norm so too. `use_parallel_block`, `use_gated_activation`, `use_qk_norm` and `use_parallel_embedding` (the release's own keys, which no reader
///    reads) must say the form the readers build: true, true, false; the last is how a serving engine cuts its embedding, nothing of the model;
///  - `num_attention_heads` query heads over `num_key_value_heads` (unsaid: as many) of `head_dim` (unsaid: 128), no biases (`attention_bias` false), no q
///    or k norm, the scores scaled by 1 / sqrt(head_dim); the rotary of `rope_theta` (and `rope_scaling`) over the whole head, its pairs interleaved, (2i,
///    2i + 1) (Cohere's `rotate_half`; `is_neox_style` false in the serving readers);
///  - `layer_types` says a layer "sliding_attention" or "full_attention" (unsaid: the first `first_k_dense_replace` layers by `prefix_dense_sliding_window_pattern`,
///    the rest by `sliding_window_pattern`, a layer full where its number plus one is a multiple of the pattern); a sliding layer turns by the rotary and sees
///    `sliding_window` positions before its own, the window `sliding_window` + 1 with its own (the serving readers' window, [pos - window, pos], the
///    training's by vLLM's word; transformers' mask sees `sliding_window` with its own); a full layer has no positions (NoPE), but for a layer of the dense
///    prefix where `prefix_dense_sliding_window_pattern` is 1, which turns as a sliding one does (`force_rope`);
///  - `mlp_layer_types` says a layer "dense" or "sparse" (unsaid: the first `first_k_dense_replace` dense): a dense layer the gated MLP of
///    `prefix_dense_intermediate_size` (unsaid: `intermediate_size`), its activation `hidden_act`; a sparse one `num_experts` experts of `intermediate_size`
///    (the gated MLP), the router's best `num_experts_per_tok` of the raw logits: weighed by the softmax over those alone (`expert_selection_fn` "softmax",
///    `RouterScore::SoftmaxChosen`), or by their sigmoids, divided by their sum where `norm_topk_prob` (`expert_selection_fn` "sigmoid"); with
///    `num_shared_experts` a shared MLP of `intermediate_size` x `num_shared_experts`, averaged with the routed sum (`shared_expert_combination_strategy`
///    "average", `Moe::shared_average`) or added ("sum");
///  - the logits times `logit_scale`; the head the embedding unless `tie_word_embeddings` says not.
/// Refused by name where the readers read a config two ways: a dense layer after a sparse one (vLLM's rotary of the dense prefix counts the layers before the
/// first sparse one, transformers' every dense layer), the softmax with `norm_topk_prob` false (transformers' softmax of the chosen whatever it says, vLLM's
/// softmax over every expert unnormalised), and shared experts with no `shared_expert_combination_strategy` (transformers' class averages, vLLM's adds). The
/// other defaults are the configuration class's. The checkpoint holds each expert's matrices on their own (the release's form).
fn cohere2_moe(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let d = k.opt_usize("hidden_size")?.unwrap_or(8192);
    let layers = k.opt_usize("num_hidden_layers")?.unwrap_or(40);
    let vocab = k.opt_usize("vocab_size")?.unwrap_or(256_000);
    let tied = k.bool("tie_word_embeddings", tied_top.unwrap_or(true))?;
    let norm = match (k.opt_f64("rms_norm_eps")?, k.opt_f64("layer_norm_eps")?) {
        (Some(e), _) => Norm::rms(e as f32),
        (None, e) => Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps: e.unwrap_or(1e-5) as f32, rounding: Rounding::F32 },
    };
    let heads = k.opt_usize("num_attention_heads")?.unwrap_or(64);
    let kv = k.opt_usize("num_key_value_heads")?.unwrap_or(heads);
    let hd = k.opt_usize("head_dim")?.unwrap_or(128);
    if heads == 0 || kv == 0 || hd == 0 || heads % kv != 0 {
        return err(format!(
            "{mt}: {heads} heads of {hd} over {kv} key heads (num_attention_heads, head_dim, num_key_value_heads) are not whole heads a key head"
        ));
    }
    k.expect("attention_bias", &Value::Bool(false))?;
    for (key, want) in [("use_parallel_block", true), ("use_gated_activation", true), ("use_qk_norm", false)] {
        k.expect(key, &Value::Bool(want))?;
    }
    k.bool("use_parallel_embedding", false)?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(22528);
    let dense_inter = k.opt_usize("prefix_dense_intermediate_size")?.unwrap_or(inter);
    let (experts, top_k) = (k.opt_usize("num_experts")?.unwrap_or(8), k.opt_usize("num_experts_per_tok")?.unwrap_or(2));
    let shared_n = k.opt_usize("num_shared_experts")?.unwrap_or(0);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    // (absent: the class's 4096. Null is another thing in the class, sliding layers with no window and no rotary, which is not described: refused)
    if tc.get("sliding_window").is_some_and(Value::is_null) {
        return err(format!("{mt}: sliding_window is null: say the window (an absent key is the class's 4096; a null one is no window, which is not read)"));
    }
    let window = k.opt_usize("sliding_window")?.unwrap_or(4096);
    let first_dense = k.opt_usize("first_k_dense_replace")?.unwrap_or(0);
    let (pattern, prefix_pattern) = (k.opt_usize("sliding_window_pattern")?.unwrap_or(4), k.opt_usize("prefix_dense_sliding_window_pattern")?.unwrap_or(1));
    if pattern == 0 || prefix_pattern == 0 || first_dense > layers {
        return err(format!("{mt}: sliding_window_pattern {pattern}, prefix_dense_sliding_window_pattern {prefix_pattern} and first_k_dense_replace {first_dense} of {layers} layers"));
    }
    // (a list of strings a layer, given, or as the class makes it)
    let list = |key: &str, made: &dyn Fn(usize) -> &'static str, of: &[&str]| -> Result<Vec<String>> {
        let v: Vec<String> = match k.raw(key) {
            None => (0..layers).map(|l| made(l).to_string()).collect(),
            Some(_) => per_layer(&k, key, layers)?.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect(),
        };
        match v.iter().enumerate().find(|(_, t)| !of.contains(&t.as_str())) {
            Some((l, t)) => err(format!("{mt}: {key}[{l}] = {t:?} is not supported ({})", of.join(" or "))),
            None => Ok(v),
        }
    };
    let full = |i: usize, p: usize| if (i + 1) % p == 0 { "full_attention" } else { "sliding_attention" };
    let types = list(
        "layer_types",
        &|l| if l < first_dense { full(l, prefix_pattern) } else { full(l - first_dense, pattern) },
        &["sliding_attention", "full_attention"],
    )?;
    let mlps = list("mlp_layer_types", &|l| if l < first_dense { "dense" } else { "sparse" }, &["dense", "sparse"])?;
    // (the dense prefix: the layers before the first sparse one; a dense layer after a sparse one the readers turn otherwise)
    let prefix_end = mlps.iter().position(|t| t == "sparse").unwrap_or(layers);
    if let Some(l) = (prefix_end..layers).find(|&l| mlps[l] == "dense") {
        return err(format!("{mt}: mlp_layer_types[{l}] is dense after a sparse layer: the family's readers turn such a layer's positions otherwise"));
    }
    let (score, renorm) = match k.str("expert_selection_fn")?.unwrap_or("softmax") {
        "softmax" if !k.bool("norm_topk_prob", true)? => {
            return err(format!("{mt}: expert_selection_fn softmax with norm_topk_prob false, which the family's readers read two ways"))
        }
        "softmax" => (RouterScore::SoftmaxChosen, false),
        "sigmoid" => (RouterScore::Sigmoid, k.bool("norm_topk_prob", true)?),
        f => return err(format!("{mt}: expert_selection_fn {f} is not supported (softmax or sigmoid)")),
    };
    let average = match (shared_n, k.str("shared_expert_combination_strategy")?) {
        (0, _) => false,
        (_, Some("average")) => true,
        (_, Some("sum")) => false,
        (_, Some(s)) => return err(format!("{mt}: shared_expert_combination_strategy {s} is not supported (average or sum)")),
        (_, None) => return err(format!("{mt}: shared experts and no shared_expert_combination_strategy, which the family's readers read two ways")),
    };
    let rope = Rope { style: RopeStyle::Interleaved, ..standard_rope_of(&k, hd, max_pos, None)? };
    let moe = Moe {
        router: Router {
            score,
            logit_scale: 1.0,
            bias: false,
            groups: None,
            top_k,
            renorm,
            scale: 1.0,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts,
        expert: gated(act),
        shared: (shared_n > 0).then(|| gated(act)),
        shared_gate: false,
        latent: None,
        shared_average: average,
        experts_from: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for l in 0..layers {
        let sliding = types[l] == "sliding_attention";
        let turns = sliding || (l < prefix_end && prefix_pattern == 1);
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: sliding.then_some(window + 1),
            sinks: false,
            rope: turns.then(|| rope.clone()),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let ar = names::roles(part::ATTN, &p, 0, |r| !r.ends_with("_bias") && !matches!(r, "q_norm" | "k_norm"));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(&mut shapes, &ar, &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kvw, d]), ("v", vec![kvw, d]), ("o", vec![d, q])]);
        blocks.push(Block { norm_in: norm, body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Parallel });
        roles.push(ar);
        let (body, fr) = if l < prefix_end {
            let fr = names::roles(part::MLP_BODY, &p, 0, all);
            shape_roles(&mut shapes, &fr, &[("gate", vec![dense_inter, d]), ("up", vec![dense_inter, d]), ("down", vec![d, dense_inter])]);
            (Ffn::Mlp(gated(act)), fr)
        } else {
            let fr = names::roles(part::COHERE_MOE, &p, experts, |r| shared_n > 0 || !r.starts_with("shared_"));
            let si = inter * shared_n;
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("router", vec![experts, d]),
                    ("experts_gate_up", vec![inter, d]),
                    ("experts_down", vec![d, inter]),
                    ("shared_gate", vec![si, d]),
                    ("shared_up", vec![si, d]),
                    ("shared_down", vec![d, si]),
                ],
            );
            (Ffn::Moe(moe.clone()), fr)
        };
        blocks.push(Block { norm_in: Norm::identity(), body: Body::Ffn(body), norm_out: None, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: norm,
        head: Head {
            tied,
            softcap: None,
            scale: k.opt_f64("logit_scale")?.unwrap_or(0.0625) as f32,
            collapse: Collapse::None,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rope),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// Apertus 1.5 (`apertus1p5`, Apertus1p5ForConditionalGeneration, over an `apertus1p5_text` model; or that text model alone): Apertus's decoder, a text
/// model whose vocabulary holds the image and audio codes too.
///  - pre-norm residuals, RMS norms with a weight at `rms_norm_eps` (the attention's `attention_layernorm`, the MLP's `feedforward_layernorm`);
///  - attention of `num_attention_heads` over `num_key_value_heads` (all of them unsaid) of hidden / heads, queries and keys normed a head with a weight
///    before the rotary (`qk_norm`, which the class does not read, must be true), the scores scaled by 1 / sqrt(head_dim), no biases; the rotary of
///    `rope_parameters` over the whole head (the class's where unsaid: llama3, base 1.2e7, factor 8 over 8,192 positions);
///  - the MLP up, xIELU, down (`hidden_act` "xielu", `Act::Xielu`: its four numbers each layer's `mlp.act_fn` parameters and buffers), no gate, no biases;
///    `post_norm`, which the class does not read, must be false;
///  - the head its own, of `output_vocab_size` rows (the vocabulary's first, the text's: the head is pruned of the codes' rows), or of the vocabulary's
///    where unsaid; the embedding of the whole vocabulary. The description's vocabulary is the head's: a token past it (an image's or an audio's code) is
///    refused.
/// The VQ image tokenizer and the audio tokenizer (`vision_config`, `audio_config`; the checkpoint's `model.vision_tokenizer.`, `model.audio_tokenizer.`) are
/// left by name: the text model reads and writes the codes as tokens, which only a prompt of images or audio has. The defaults are transformers' classes'.
fn apertus1p5(c: &ModelConfig) -> Result<Described> {
    let (top, mt, tc) = (c.model_type.as_str(), c.text_type.as_str(), &c.text);
    if mt != "apertus1p5_text" {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is an apertus1p5_text model"));
    }
    if c.nested {
        top_keys(&c.top, top, &["text_config", "vision_config", "audio_config", "image_token_offset", "audio_token_offset", "tie_word_embeddings"])?;
    }
    let k = Keys::new(tc, mt);
    let (d, layers) = (k.opt_usize("hidden_size")?.unwrap_or(4096), k.opt_usize("num_hidden_layers")?.unwrap_or(32));
    let vocab = k.opt_usize("vocab_size")?.unwrap_or(266_752);
    let out = k.opt_usize("output_vocab_size")?.unwrap_or(vocab);
    if out == 0 || out > vocab {
        return err(format!("{mt}: output_vocab_size {out} of a vocabulary of {vocab}: the head's rows are the vocabulary's first"));
    }
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let tied = k.bool("tie_word_embeddings", c.top.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false))?;
    if tied {
        return err(format!("{mt}: tie_word_embeddings true: the releases' head is its own, pruned to the text's rows"));
    }
    let heads = k.opt_usize("num_attention_heads")?.unwrap_or(32);
    let kv = k.opt_usize("num_key_value_heads")?.unwrap_or(heads);
    let hd = k.opt_usize("head_dim")?.unwrap_or(d / heads.max(1));
    if heads == 0 || kv == 0 || hd == 0 || heads % kv != 0 {
        return err(format!("{mt}: {heads} heads of {hd} over {kv} key heads are not whole heads a key head"));
    }
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("mlp_bias", &Value::Bool(false))?;
    k.expect("qk_norm", &Value::Bool(true))?;
    k.expect("post_norm", &Value::Bool(false))?;
    k.expect("hidden_act", &Value::from("xielu"))?;
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(14_336);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    for key in ["rope_scaling", "rope_parameters", "rope_theta"] {
        k.raw(key);
    }
    // (the class's rotary where the config gives none: llama3 at a base of 1.2e7)
    let mut rp = standard_rope(k.m, None);
    if !tc.contains_key("rope_scaling") && !tc.get("rope_parameters").is_some_and(|v| v.as_object().is_some_and(|o| !o.is_empty())) {
        rp = Map::from_iter(
            [
                ("rope_type", Value::from("llama3")),
                ("rope_theta", tc.get("rope_theta").cloned().unwrap_or(Value::from(12_000_000.0))),
                ("factor", Value::from(8.0)),
                ("original_max_position_embeddings", Value::from(8192)),
                ("low_freq_factor", Value::from(1.0)),
                ("high_freq_factor", Value::from(4.0)),
            ]
            .map(|(a, b)| (a.to_string(), b)),
        );
    }
    let rope = self::rope(&rp, hd, max_pos, &format!("{mt} rope_parameters"))?;
    let (n, mlp) = (Norm::rms(eps), Mlp { act: Act::Xielu, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None });
    let cv = if c.nested { &names::APERTUS } else { &names::HF };
    let prefix = c.prefix();
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: Some(rope.clone()),
            q_norm: Some(n),
            k_norm: Some(n),
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = cv.layer(prefix, l);
        let (ar, fr) = (names::roles(part::APERTUS_ATTN, &p, 0, all), names::roles(part::APERTUS_MLP, &p, 0, all));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kvw, d]), ("v", vec![kvw, d]), ("o", vec![d, q]), ("q_norm", vec![hd]), ("k_norm", vec![hd])],
        );
        // (the xIELU's numbers: alpha_p and alpha_n of one value, beta and eps scalars, as the class holds them)
        shape_roles(
            &mut shapes,
            &fr,
            &[
                ("norm_in", vec![d]),
                ("up", vec![inter, d]),
                ("down", vec![d, inter]),
                ("act_alpha_p", vec![1]),
                ("act_alpha_n", vec![1]),
                ("act_beta", vec![]),
                ("act_eps", vec![]),
            ],
        );
        blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        blocks.push(Block { norm_in: n, body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: None, residual: Residual::Add });
        roles.extend([ar, fr]);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab: out,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rope),
    };
    let mut o = finish(&k, desc, cv, prefix, roles, 0)?;
    shapes.insert(o.embed.clone(), vec![vocab, d]);
    shapes.insert(o.final_norm.clone(), vec![d]);
    if let Some(h) = &o.head {
        shapes.insert(h.clone(), vec![out, d]);
    }
    o.shapes = shapes;
    Ok(o)
}

/// Kolibri-1 (`kolibri1`, Kolibri1ForCausalLM) and, under its maker's newer name, Bienenelfe (`bienenelfe1`, Bienenelfe1ForCausalLM): EXAONE-4's attention and DeepSeek-V3's block of experts, each part between two norms (GLM-4's sandwich:
/// `x + norm_after(part(norm_before(x)))`), every layer a mixture of experts.
///  - the attention's queries and keys are normed a head, each norm with a weight, before the rotation; the scores scaled by 1 / sqrt(head_dim);
///    `layer_types` says a layer "sliding_attention" (its query sees `sliding_window` positions, its own among them, and turns by the rotary) or
///    "full_attention" (over the whole context with no positions); unsaid, layer i is full where i + 1 is a multiple of 5. A `sliding_window` of null
///    leaves every layer over the whole context, turning by the rotary (the class's reading); `use_sliding_window`, an earlier class's key the release
///    still writes, selects nothing;
///  - `num_experts` experts of `moe_intermediate_size` and a gated shared expert of `shared_expert_intermediate_size` added in full: the router's logits
///    fp32 of its bf16 product, the best `num_experts_per_tok` of the logits plus the choice bias (`Router::bias_on_logits`: the bias on the logits, not
///    on the scores), each weighed by the sigmoid of its logit and, with `norm_topk_prob` (false unsaid), divided by their sum; the experts' sum not
///    scaled;
///  - RMS norms with a weight at `rms_norm_eps`; no biases; a head of its own (`head_dtype` "float32": vLLM's head of fp32 logits, the description's).
/// Stored formats: `quantization_config` FP8 E4M3 with fp32 scales a block of `weight_block_size` (`weight_scale_inv`) for every product but the modules of
/// `modules_to_not_convert` (as released: the head and the routers). The defaults are transformers' configuration class's.
fn kolibri1(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, quant: Option<&Value>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab) =
        (k.opt_usize("hidden_size")?.unwrap_or(2560), k.opt_usize("num_hidden_layers")?.unwrap_or(50), k.opt_usize("vocab_size")?.unwrap_or(128_000));
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-6) as f32;
    let tied = k.bool("tie_word_embeddings", tied_top.unwrap_or(false))?;
    let (heads, kv) = (k.opt_usize("num_attention_heads")?.unwrap_or(48), k.opt_usize("num_key_value_heads")?.unwrap_or(4));
    let hd = k.opt_usize("head_dim")?.unwrap_or(128);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let (moe_inter, shared_inter) = (k.opt_usize("moe_intermediate_size")?.unwrap_or(512), k.opt_usize("shared_expert_intermediate_size")?.unwrap_or(512));
    let (experts, top_k) = (k.opt_usize("num_experts")?.unwrap_or(384), k.opt_usize("num_experts_per_tok")?.unwrap_or(6));
    let renorm = k.bool("norm_topk_prob", false)?;
    // (null: no window, every layer over the whole context; unsaid: the class's 513)
    let window = match k.m.get("sliding_window") {
        Some(Value::Null) => k.raw("sliding_window").and(None),
        _ => Some(k.opt_usize("sliding_window")?.unwrap_or(513)),
    };
    k.raw("use_sliding_window");
    // (the release's own head: vLLM's logits in fp32 of the bf16 product, which the description's head is)
    k.expect("head_dtype", &Value::from("float32"))?;
    let sliding: Vec<bool> = match k.raw("layer_types") {
        None => (0..layers).map(|l| (l + 1) % 5 != 0).collect(),
        Some(_) => per_layer(&k, "layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("full_attention") => Ok(false),
                Some("sliding_attention") => Ok(true),
                _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (full_attention or sliding_attention)")),
            })
            .collect::<Result<_>>()?,
    };
    if window.is_none() && sliding.iter().any(|s| *s) {
        return err(format!("{mt}: sliding_window is null, where layer_types names sliding layers: the class refuses such a config"));
    }
    let rope = standard_rope_of(&k, hd, max_pos, None)?;
    k.raw("quantization_config");
    let fp8 = Fp8::parse(quant, mt)?;
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: None,
            top_k,
            renorm,
            scale: 1.0,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: true,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts,
        expert: gated(act),
        shared: Some(gated(act)),
        shared_gate: false,
        latent: None,
        shared_average: false,
        experts_from: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let n = Norm::rms(eps);
    let (mut blocks, mut roles, mut shapes, mut scales) = (Vec::new(), Vec::new(), BTreeMap::new(), BTreeMap::new());
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: window.filter(|_| sliding[l]),
            sinks: false,
            // (EXAONE-4's: no positions on a full layer where the model has sliding ones)
            rope: (window.is_none() || sliding[l]).then(|| rope.clone()),
            q_norm: Some(n),
            k_norm: Some(n),
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let ar = names::roles(part::KOLIBRI_ATTN, &p, 0, all);
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("o", vec![d, q]),
                ("q_norm", vec![hd]),
                ("k_norm", vec![hd]),
                ("norm_out", vec![d]),
            ],
        );
        let fr = names::roles(part::KOLIBRI_MOE, &p, experts, all);
        shape_roles(
            &mut shapes,
            &fr,
            &[
                ("norm_in", vec![d]),
                ("router", vec![experts, d]),
                ("choice_bias", vec![experts]),
                ("experts_gate_up", vec![moe_inter, d]),
                ("experts_down", vec![d, moe_inter]),
                ("shared_gate", vec![shared_inter, d]),
                ("shared_up", vec![shared_inter, d]),
                ("shared_down", vec![d, shared_inter]),
                ("norm_out", vec![d]),
            ],
        );
        // (the stored formats: each product FP8 with its block scales, but the modules the config leaves in bf16)
        if let Some(f) = &fp8 {
            for (role, src) in ar.iter().chain(&fr) {
                let products = ["q", "k", "v", "o", "router", "shared_gate", "shared_up", "shared_down"];
                match src {
                    Source::Tensor(w) if products.contains(&role.as_str()) && f.holds(w) => {
                        scales.insert(w.clone(), format!("{w}_scale_inv"));
                    }
                    Source::Experts(e) => scales.extend(e.iter().flatten().filter(|w| f.holds(w)).map(|w| (w.clone(), format!("{w}_scale_inv")))),
                    _ => {}
                }
            }
        }
        blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Attention(a)), norm_out: Some(n), residual: Residual::Add });
        blocks.push(Block { norm_in: n, body: Body::Ffn(Ffn::Moe(moe.clone())), norm_out: Some(n), residual: Residual::Add });
        roles.extend([ar, fr]);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rope),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    (out.shapes, out.scales) = (shapes, scales);
    out.fp8_block = fp8.map(|f| f.block);
    Ok(out)
}

/// LFM3 (`lfm3`, Lfm3ForCausalLM): a decoder whose layers are of three sorts, each a mixer then the gated SiLU MLP (`feed_forward`: w1 the gate, w3 the up
/// projection, w2 the down; no biases), each part `x + norm_after(part(norm_before(x)))`.
///  - `layer_types` says a layer "conv", "full_attention" or "sliding_attention" (unsaid: layer i full where i mod 4 is 2, sliding where i mod 4 is 0 past the
///    first, else conv);
///  - a conv layer is the gated short convolution (`kinds::ShortConv`): `conv_L_cache` taps a channel (7 unsaid), with `conv_bias` a bias on its two products
///    and its convolution (false unsaid);
///  - an attention layer has Qwen3-style queries and keys (normed a head, each norm with a weight, before the rotation), scores scaled by 1 / sqrt(head
///    width), and with `use_attention_gate` (true unsaid: transformers' key; the release's own code has the gate always) each head's output times
///    sigmoid(g_h . x), x the layer's normed input, the one the queries read: a value a head (`GateFrom::Head`). A sliding layer's query sees
///    `sliding_window` positions, its own among them (256 unsaid);
///  - `use_sandwich_norm` (true unsaid) gives each part the norm after it; without it a part's output is added as it is;
///  - `rope_parameters` holds the rotary of each attention layer type under the type's name. Unsaid: the sliding layers' plain at a base of 10,000, the
///    full layers' at 1,000,000 with `partial_rotary_factor` 0.5. A `rope_type` "default" with a partial factor below 1 is what transformers calls
///    "proportional": the whole head pairs as (i, i + head / 2), the first factor x head / 2 pairs turn at theta^(-2i / head) (the exponent over the whole
///    head) and the rest do not turn. That is how the release's own modelling file reads the "default" + 0.5 its config writes, and what vLLM and SGLang
///    rewrite it to; transformers' own port, as first added, turns the whole head given "default" (it reads the factor only under "proportional", its class's
///    default), and the plain reading of a partial rotary (the first half of the head, exponents over that half: `rope`'s) is a third function. The
///    release's is taken. A scaled type with a partial factor is refused: the release cuts such a type's frequencies of the whole head, which no rotary
///    here does.
/// The norms are RMS with a weight at `norm_eps` (1e-5 unsaid; `rms_norm_eps` is the same key by the class's attribute map). The norm after the last layer
/// is named `embedding_norm`. The head is the embedding unless `tie_word_embeddings` (or the older `tie_embedding`) says not. The defaults are the config
/// class's.
fn lfm3(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, cv: &Convention) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab) =
        (k.opt_usize("hidden_size")?.unwrap_or(2048), k.opt_usize("num_hidden_layers")?.unwrap_or(24), k.opt_usize("vocab_size")?.unwrap_or(128_000));
    let eps = match (k.opt_f64("norm_eps")?, k.opt_f64("rms_norm_eps")?) {
        (Some(a), Some(b)) if a != b => return err(format!("{mt}: norm_eps {a} and rms_norm_eps {b} differ")),
        (a, b) => a.or(b).unwrap_or(1e-5) as f32,
    };
    // (the older key wins where a config has both, as the release's config class takes it)
    let tied = k.bool("tie_embedding", k.bool("tie_word_embeddings", tied_top.unwrap_or(true))?)?;
    let (heads, kv) = (k.opt_usize("num_attention_heads")?.unwrap_or(16), k.opt_usize("num_key_value_heads")?.unwrap_or(4));
    if heads == 0 || kv == 0 || !heads.is_multiple_of(kv) {
        return err(format!("{mt}: {heads} query heads to {kv} KV heads"));
    }
    let hd = k.opt_usize("head_dim")?.unwrap_or(d / heads);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(7680);
    let conv = ShortConv { taps: k.opt_usize("conv_L_cache")?.unwrap_or(7), bias: k.bool("conv_bias", false)? };
    if conv.taps == 0 {
        return err(format!("{mt}: conv_L_cache = 0 is not a convolution"));
    }
    let (sandwich, gate) = (k.bool("use_sandwich_norm", true)?, k.bool("use_attention_gate", true)?);
    #[derive(Clone, Copy, PartialEq)]
    enum Sort {
        Conv,
        Full,
        Sliding,
    }
    let sorts: Vec<Sort> = match k.raw("layer_types") {
        None => (0..layers)
            .map(|i| {
                if i % 4 == 2 {
                    Sort::Full
                } else if i % 4 == 0 && i > 0 {
                    Sort::Sliding
                } else {
                    Sort::Conv
                }
            })
            .collect(),
        Some(_) => per_layer(&k, "layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("conv") => Ok(Sort::Conv),
                Some("full_attention") => Ok(Sort::Full),
                Some("sliding_attention") => Ok(Sort::Sliding),
                _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (conv, full_attention or sliding_attention)")),
            })
            .collect::<Result<_>>()?,
    };
    let has = |s: Sort| sorts.contains(&s);
    // (the class's 256 where the key is absent; a null is no window, which a config with sliding layers cannot say)
    let window = k.opt_usize("sliding_window")?;
    if has(Sort::Sliding) && matches!(tc.get("sliding_window"), Some(Value::Null)) {
        return err(format!("{mt}: sliding_window = null, where its layer_types name sliding_attention layers"));
    }
    let window = window.unwrap_or(256);
    let unsaid = |theta: f64, partial: Option<f64>| {
        let mut m = Map::from_iter([("rope_type".to_string(), Value::from("default")), ("rope_theta".to_string(), Value::from(theta))]);
        m.extend(partial.map(|p| ("partial_rotary_factor".to_string(), Value::from(p))));
        m
    };
    let (full_rope, sliding_rope) = match k.raw("rope_parameters") {
        None => (unsaid(1_000_000.0, Some(0.5)), unsaid(10_000.0, None)),
        Some(Value::Object(o)) => {
            if let Some(other) = o.keys().find(|t| !matches!(t.as_str(), "full_attention" | "sliding_attention")) {
                return err(format!("{mt}: rope_parameters.{other} is not an attention layer type (full_attention, sliding_attention)"));
            }
            // (a type no layer is of may be left out: its rotary is then read by nothing)
            let of = |ty: &str, needed: bool| match o.get(ty) {
                Some(Value::Object(p)) => Ok(p.clone()),
                None if !needed => Ok(unsaid(10_000.0, None)),
                _ => err(format!("{mt}: rope_parameters has no {ty}, which its layer_types name")),
            };
            (of("full_attention", has(Sort::Full))?, of("sliding_attention", has(Sort::Sliding))?)
        }
        Some(v) => return err(format!("{mt}: rope_parameters = {v} is not the rotary of each attention layer type")),
    };
    // (the release's reading of a partial factor: see above)
    let rope_of = |mut p: Map<String, Value>, ty: &str| -> Result<Rope> {
        let what = format!("{mt} rope_parameters.{ty}");
        let partial = p.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0);
        match p.get("rope_type").and_then(Value::as_str).unwrap_or("default") {
            "default" if partial < 1.0 => {
                p.insert("rope_type".into(), Value::from("proportional"));
            }
            "default" | "proportional" => {}
            // (the release's config class refuses the two: their frequencies are made anew in a pass, over the rotated part alone)
            t @ ("dynamic" | "longrope") => return err(format!("{what}: rope_type {t} is not supported (the release's class refuses it)")),
            t if partial != 1.0 => {
                return err(format!("{what}: rope_type {t} with partial_rotary_factor {partial} is not supported (default or proportional)"))
            }
            _ => {}
        }
        rope(&p, hd, max_pos, &what)
    };
    let ropes = (rope_of(full_rope, "full_attention")?, rope_of(sliding_rope, "sliding_attention")?);
    let n = Norm::rms(eps);
    let after = sandwich.then_some(n);
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    let mut first_rope = None;
    for (l, sort) in sorts.iter().enumerate() {
        let p = cv.layer(prefix, l);
        let (body, mr) = match sort {
            Sort::Conv => {
                let r = names::roles(part::LFM_CONV, &p, 0, |r| (conv.bias || !r.ends_with("_bias")) && (sandwich || r != "norm_out"));
                // (the convolution as the checkpoint holds it: a channel, one input channel, its taps)
                let want = [
                    ("in", vec![3 * d, d]),
                    ("in_bias", vec![3 * d]),
                    ("conv", vec![d, 1, conv.taps]),
                    ("conv_bias", vec![d]),
                    ("o", vec![d, d]),
                    ("o_bias", vec![d]),
                ];
                shape_roles(&mut shapes, &r, &want);
                (Body::Mixer(Mixer::ShortConv(conv)), r)
            }
            Sort::Full | Sort::Sliding => {
                let sliding = *sort == Sort::Sliding;
                let a = Attn {
                    heads,
                    kv_heads: kv,
                    head_dim: hd,
                    v_head_dim: hd,
                    window: sliding.then_some(window),
                    sinks: false,
                    rope: Some(if sliding { ropes.1.clone() } else { ropes.0.clone() }),
                    q_norm: Some(n),
                    k_norm: Some(n),
                    v_norm: None,
                    gate: gate.then_some(OutGate { act: Act::Sigmoid, from: GateFrom::Head, norm: None }),
                    softcap: None,
                    bias: false,
                    scale: (hd as f32).powf(-0.5),
                    k_eq_v: false,
                    indexer: None,
                    rounding: AttnRounding::FlashTable,
                    kv_from: None,
                    v_scale: 1.0,
                    q_pos_scale: None,
                    v_res: false,
                    q_chan: None,
                    gate_scale: None,
                    o_norm: None,
                    rel: None,
                    log_scale: None,
                    conv: None,
                    clip: None,
                    kv_dyn: false,
                    token_sinks: false,
                    kv_in: false,
                    prompt_kept: false,
                    two_sided: false,
                    block: None,
                };
                first_rope = first_rope.or(a.rope.clone());
                let r = names::roles(part::LFM_ATTN, &p, 0, |r| (gate || r != "g") && (sandwich || r != "norm_out"));
                let (q, kvw) = (heads * hd, kv * hd);
                let want = [
                    ("q", vec![q, d]),
                    ("k", vec![kvw, d]),
                    ("v", vec![kvw, d]),
                    ("o", vec![d, q]),
                    ("q_norm", vec![hd]),
                    ("k_norm", vec![hd]),
                    ("g", vec![heads, d]),
                ];
                shape_roles(&mut shapes, &r, &want);
                (Body::Mixer(Mixer::Attention(a)), r)
            }
        };
        let fr = names::roles(part::LFM_MLP, &p, 0, |r| sandwich || r != "norm_out");
        for r in [&mr, &fr] {
            shape_roles(&mut shapes, r, &[("norm_in", vec![d]), ("norm_out", vec![d])]);
        }
        shape_roles(&mut shapes, &fr, &[("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
        blocks.push(Block { norm_in: n, body, norm_out: after, residual: Residual::Add });
        roles.push(mr);
        blocks.push(Block { norm_in: n, body: Body::Ffn(Ffn::Mlp(gated(Act::Silu))), norm_out: after, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: first_rope,
    };
    let mut out = finish(&k, desc, cv, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// LFM3-VL (`lfm3_vl`, Lfm3VlForConditionalGeneration: LiquidAI/LFM3-VL-2B), its text model alone: an `lfm3` model (`lfm3`, the builder LFM3's releases
/// take) under the wrapper's names (`names::LFM_VL`: `model.language_model.`, the head the embedding where tied, as the release's is). A prompt of text
/// is the text model's own computation: the wrapper puts an image's or a video's projected features in the place of its placeholder tokens' embeddings
/// and changes nothing else, and a text token's position is its place in the sequence (transformers' modular_lfm3_vl.py; vLLM's lfm3_vl.py loads the
/// text model as its own class). Left unread, by name: the vision tower (`model.vision_tower.`, `vision_config`) and its projector
/// (`model.multi_modal_projector.`), with the wrapper's keys of the placeholder tokens and the projector, where the config has no `vision_config`; with
/// one, its tower is described (`lfm3_tower`).
fn lfm3_vl(c: &ModelConfig) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    if !c.nested || mt != "lfm3" {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is an lfm3 model"));
    }
    let known = [
        "text_config",
        "vision_config",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "projector_hidden_act",
        "projector_hidden_size",
        "projector_bias",
        "projector_layer_norm_eps",
        "downsample_factor",
        "tie_word_embeddings",
    ];
    top_keys(&c.top, top, &known)?;
    // (the wrapper's class ties the head where the key is absent, as the text model's does)
    let tied_top = c.top.get("tie_word_embeddings").and_then(Value::as_bool);
    lfm3_tower(lfm3(&c.text, "model.language_model.", mt, tied_top, &names::LFM_VL)?, c)
}

/// LFM3-VL's vision tower and projector (`kinds::TowerDesc`; the release's modeling_lfm3_vl.py `Lfm3VlVisionModel`, `Lfm3VlMultiModalProjector`) added to
/// its text model's description `d`: patches of 16 x 16 pixels two frames deep in blocks of 2 x 2 (the release's image processor, the Qwen-VL one's
/// cut), one product and an RMS norm, layers of a gated depthwise convolution over the grid or of attention under a 2-D axial rotary, each with a gated
/// MLP, and the projector of a LayerNorm, a block's four rows as one and two products with a GELU between. An image's rows take their places in the
/// sequence: the text's rotary turns by one position. `d` as it is where the config has no `vision_config`. Its tensors then read, no longer parts left.
/// Video (`video_token_id`, frames two a patch) is not read: an image alone.
fn lfm3_tower(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let Some(v) = c.top.get("vision_config").filter(|v| !v.is_null()) else { return Ok(d) };
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let (hidden, inter, n) =
        (k.opt_usize("hidden_size")?.unwrap_or(1024), k.opt_usize("intermediate_size")?.unwrap_or(2560), k.opt_usize("num_hidden_layers")?.unwrap_or(14));
    let (heads, kv_heads) = (k.opt_usize("num_attention_heads")?.unwrap_or(16), k.opt_usize("num_key_value_heads")?.unwrap_or(8));
    let patches = Patches {
        channels: k.opt_usize("in_channels")?.unwrap_or(3),
        patch: k.opt_usize("patch_size")?.unwrap_or(16),
        frames: k.opt_usize("temporal_patch_size")?.unwrap_or(2),
        merge: k.opt_usize("spatial_merge_size")?.unwrap_or(2),
        frame_major: false,
        channel_last: false,
    };
    let kernel = k.opt_usize("conv_kernel_size")?.unwrap_or(3);
    let eps = k.opt_f64("norm_eps")?.unwrap_or(1e-5) as f32;
    let theta = match k.raw("rope_parameters") {
        None => 1_000_000.0,
        Some(Value::Object(o)) => {
            let r = Keys::new(o, "vision_config rope_parameters");
            if r.str("rope_type")?.unwrap_or("axial") != "axial" {
                return err(format!("vision_config: rope_parameters {}: only the axial rotary is supported", Value::Object(o.clone())));
            }
            let t = r.opt_f64("rope_theta")?.unwrap_or(1_000_000.0);
            r.finish()?;
            t
        }
        Some(x) => return err(format!("vision_config: rope_parameters {x}")),
    };
    // (the release's default: two convolution layers, then attention at the even layers)
    let sorts: Vec<String> = match k.raw("layer_types") {
        None => (0..n).map(|i| if i < 2 || i % 2 == 1 { "conv" } else { "full_attention" }.to_string()).collect(),
        Some(Value::Array(a)) => {
            a.iter().map(|x| x.as_str().map(str::to_string).ok_or_else(|| Error(format!("vision_config: layer_types {x}")))).collect::<Result<_>>()?
        }
        Some(x) => return err(format!("vision_config: layer_types {x}")),
    };
    k.finish()?;
    if [hidden, inter, n, heads, kv_heads, patches.channels, patches.patch, patches.frames, patches.merge].contains(&0)
        || sorts.len() != n
        || hidden % heads != 0
        || heads % kv_heads != 0
        || (hidden / heads) % 4 != 0
        || kernel % 2 == 0
    {
        return err(format!(
            "vision_config: a tower of {n} layers ({} named) of {heads} heads to {kv_heads} over {hidden}, a kernel of {kernel}, patches {patches:?}: not a tower of this kind",
            sorts.len()
        ));
    }
    let layers: Vec<TowerLayer> = sorts
        .iter()
        .map(|t| {
            let mixer = match t.as_str() {
                "conv" => TowerMixer::GatedConv { kernel },
                "full_attention" => TowerMixer::Attention { heads, kv_heads, theta },
                x => return err(format!("vision_config: a layer of type {x:?}, where a tower's layers are conv or full_attention")),
            };
            Ok(TowerLayer { mixer, inter, eps })
        })
        .collect::<Result<_>>()?;
    // (the projector's keys, at the top level; its block of patches is the tower's)
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let merge = top("downsample_factor").map_or(Some(2), |x| x.as_u64().map(|x| x as usize));
    if merge != Some(patches.merge) {
        return err(format!("downsample_factor {merge:?}, where the tower's blocks are {} patches a side", patches.merge));
    }
    let act = act(top("projector_hidden_act").map_or(Some("gelu"), Value::as_str).ok_or_else(|| Error("projector_hidden_act is not a string".into()))?)?;
    let bias = top("projector_bias").map_or(Some(true), Value::as_bool).ok_or_else(|| Error("projector_bias is not true or false".into()))?;
    let proj_hidden = top("projector_hidden_size").map_or(Some(4096), |x| x.as_u64().map(|x| x as usize)).filter(|&x| x > 0);
    let Some(proj_hidden) = proj_hidden else { return err("projector_hidden_size is not a count") };
    let norm_eps =
        top("projector_layer_norm_eps").map_or(Some(1e-6), Value::as_f64).ok_or_else(|| Error("projector_layer_norm_eps is not a number".into()))? as f32;
    let image_token = match top("image_token_id").map_or(Some(125_030), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: the image token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let out = d.desc.hidden;
    let (at, pat) = (part::TOWER_AT, part::TOWER_PROJECTOR_AT);
    let mut own = names::roles(part::TOWER, at, 0, all);
    own.extend(names::roles(part::TOWER_PROJECTOR, pat, 0, |r| bias || !r.ends_with("_bias") || r == "proj_norm_bias"));
    let m = hidden * patches.merge * patches.merge;
    let mut shapes = std::mem::take(&mut d.shapes);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, patches.dim()]),
            ("embed_norm", vec![hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_norm_bias", vec![hidden]),
            ("proj_up", vec![proj_hidden, m]),
            ("proj_up_bias", vec![proj_hidden]),
            ("proj_down", vec![out, proj_hidden]),
            ("proj_down_bias", vec![out]),
        ],
    );
    let (hd, kvw) = (hidden / heads, kv_heads * (hidden / heads));
    let roles: Vec<Vec<(String, Source)>> = layers
        .iter()
        .enumerate()
        .map(|(l, layer)| {
            let p = format!("{at}.layers.{l}");
            let mut r = names::roles(part::TOWER_LAYER, &p, 0, all);
            match layer.mixer {
                TowerMixer::Attention { .. } => r.extend(names::roles(part::TOWER_ATTENTION, &p, 0, all)),
                TowerMixer::GatedConv { .. } => r.extend(names::roles(part::TOWER_CONV, &p, 0, all)),
                TowerMixer::Plain { .. }
                | TowerMixer::WindowMerge { .. }
                | TowerMixer::Windowed { .. }
                | TowerMixer::Axial { .. }
                | TowerMixer::Scaled { .. }
                | TowerMixer::Fused { .. }
                | TowerMixer::Clamped { .. }
                | TowerMixer::Slim { .. }
                | TowerMixer::Triaxial { .. } => {
                    unreachable!("the layers above are convolutions and attention")
                }
            }
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("norm_in", vec![hidden]),
                    ("norm_ffn", vec![hidden]),
                    ("gate", vec![inter, hidden]),
                    ("up", vec![inter, hidden]),
                    ("down", vec![hidden, inter]),
                    ("q", vec![hidden, hidden]),
                    ("k", vec![kvw, hidden]),
                    ("v", vec![kvw, hidden]),
                    ("o", vec![hidden, hidden]),
                    ("q_norm", vec![hd]),
                    ("k_norm", vec![hd]),
                    ("conv_in", vec![3 * hidden, hidden]),
                    ("conv", vec![hidden, 1, kernel, kernel]),
                    ("conv_out", vec![hidden, hidden]),
                ],
            );
            r
        })
        .collect();
    d.shapes = shapes;
    d.tower = Some(TowerDesc {
        patches,
        hidden,
        embed: PatchEmbed::LinearRms { eps },
        layers,
        projector: TowerOut::Mlp(Projector {
            norm_eps,
            hidden: proj_hidden,
            act,
            out,
            bias,
            merged_norm: None,
            merging: false,
            post_norm: None,
            post_rms: None,
            bare: false,
            out_rms: None,
        }),
        splice: Splice { image_token, place: "<|vision_start|><|image|><|vision_end|>", positions: ImagePositions::Sequence, marks: None, after_norm: false },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|p| p != &format!("{at}.") && p != &format!("{pat}."));
    Ok(d)
}

/// MiMo V2's `quantization_config` as released: FP8 E4M3 matrices in square blocks, each with its scales (`weight_scale_inv`), but the modules of
/// `ignored_layers` (bf16); the routed experts stored as MXFP4 (`store_dtype`: 4-bit floats two a byte in runs of `mxfp4_block_size` 32 along a row, a
/// byte's power-of-two scale a run, `weight_scale`). Anything else is refused with what differs.
struct MimoQuant {
    block: usize,
    ignored: Vec<String>,
}

fn mimo_quant(q: &Value, mt: &str) -> Result<MimoQuant> {
    let what = format!("{mt}: quantization_config");
    let Some(o) = q.as_object() else { return err(format!("{what} = {q} is not an object")) };
    let k = Keys::new(o, &what);
    let (method, fmt, store) = (k.str("quant_method")?, k.str("fmt")?, k.str("store_dtype")?);
    if method != Some("fp8") || fmt != Some("e4m3") {
        return err(format!("{what}: {method:?} {fmt:?}, where the description reads fp8 e4m3"));
    }
    let block = match k.raw("weight_block_size").and_then(Value::as_array).map(|a| a.iter().map(Value::as_u64).collect::<Vec<_>>()).as_deref() {
        Some([Some(a), Some(b)]) if a == b && *a > 0 => *a as usize,
        _ => {
            return err(format!(
                "{what}: weight_block_size {} is not supported: square blocks of scales are",
                o.get("weight_block_size").unwrap_or(&Value::Null)
            ))
        }
    };
    // (the experts' format: the one the release's loader reads, bytes of two 4-bit floats and a byte's exponent a run of 32)
    if store != Some("mxfp4") {
        return err(format!("{what}: store_dtype {store:?}: the experts' stored format is read as mxfp4 only"));
    }
    k.expect("mxfp4_block_size", &Value::from(32))?;
    // (the activations' quantization is the serving engine's choice of arithmetic, not the weights': only the release's own is taken)
    k.expect("activation_scheme", &Value::from("dynamic"))?;
    let ignored = match k.raw("ignored_layers") {
        None => Vec::new(),
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        Some(v) => return err(format!("{what}: ignored_layers = {v} is not a list of modules")),
    };
    k.finish()?;
    Ok(MimoQuant { block, ignored })
}

/// One sort of MiMo V2 layer's attention: the layers over the whole context, or the sliding ones.
struct MimoSort {
    heads: usize,
    kv: usize,
    hd: usize,
    vd: usize,
    sinks: bool,
    window: Option<usize>,
    rope: Rope,
}

/// MiMo V2 (`mimo_v2`, MiMoV2ForCausalLM): a pre-norm decoder of two sorts of attention layer and, a layer, a gated MLP or a mixture of experts, read as
/// the release's own serving code reads its config (SGLang's `mimo_v2.py`).
///  - `hybrid_layer_pattern` says a layer 0 (attention over the whole context: `num_attention_heads`, `num_key_value_heads`, `head_dim`, `v_head_dim`,
///    the rotary's base `rope_theta`) or 1 (sliding: the `swa_` keys of the same names, base `swa_rope_theta`). The queries and keys are `head_dim` wide
///    and the values `v_head_dim` (192 and 128 in the releases), so `o` reads heads x `v_head_dim`; the scores are scaled by 1 / sqrt(head_dim);
///  - a sliding layer's query sees `sliding_window_size` positions before it and its own (SGLang gives the size to the kernel as the window's left edge;
///    transformers' earlier class says the same as a `sliding_window` of the size + 1). The config's `sliding_window`, which the release's code does not
///    read, must be one of those two;
///  - `add_full_attention_sink_bias` and `add_swa_attention_sink_bias` give a layer sort a learned logit a head, `attention_sink_bias`, that takes part
///    in the softmax and attends to nothing;
///  - `attention_value_scale` multiplies the values after their product (`Attn::v_scale`); `partial_rotary_factor` rotates that part of a head, from its
///    first channel (int(head_dim x factor) channels); no q or k norm, no biases;
///  - `attention_projection_layout` "fused_qkv" stores the three products as one matrix, `qkv_proj`, cut for `num_key_value_heads` shards (the whole-context
///    sort's count, on the sliding layers too): shard i's rows are its query heads', then its key heads', then its value heads', so the matrix is not
///    q, then k, then v (SGLang's `load_mimo_v2_qkv_proj_weight`, vLLM's `_shard_fp8_qkv_proj`). The description cuts it into the kind's `q`, `k` and `v`
///    (`Source::RowsOf`). "split" or unsaid: a matrix a product;
///  - `moe_layer_freq` says a layer 0 (a gated SiLU MLP of `intermediate_size`) or 1 (`n_routed_experts` of `moe_intermediate_size`: the sigmoid of the
///    router's logits, a choice bias `e_score_correction_bias`, the best `num_experts_per_tok` kept and, with `norm_topk_prob`, divided by their sum; no
///    shared expert, and the experts' sum is not scaled: the release's code gives 1 for `routed_scaling_factor` whatever the config says);
///  - `num_nextn_predict_layers` draft layers under `model.mtp.layers.`: each a draft head of DeepSeek-V3's form (`MtpInput::Joined`: `enorm`, `hnorm`,
///    `eh_proj`, `final_layernorm`, the model's embedding and head) whose block is a sliding layer's attention and a dense MLP (SGLang's
///    `mimo_v2_nextn.py`; layer j drafts step j, vLLM's `mimo_v2_mtp.py`).
/// Stored formats (`quantization_config`, `mimo_quant`): the fused products and the dense MLPs FP8 with their block scales, which on a fused matrix
/// start again at every shard (a shard's rows are not a whole number of blocks); `o`, the routers, the norms, the embedding and the head bf16; the
/// routed experts MXFP4, `weight` the codes and `weight_scale` the scales, the format Kimi-K3's experts are packed in under compressed-tensors' names
/// (two codes a byte, the even column in the low four bits, as llama.cpp's converter unpacks this release's experts). The CPU reference reads the
/// three forms by the description's scales and shards (`Described::stored`, `formats::Stored`); the executor's loaders read none of them.
/// Where the references differ: an unsaid `rope_theta` is 10,000 in SGLang and 1,000,000 in vLLM (SGLang's is taken); transformers' earlier class has
/// one set of heads with twice the key heads on sliding layers and a rotary a layer type in `rope_parameters`, where this layout says each sort's keys.
/// The audio encoder, the speech embeddings and the vision tower (`audio_config`, `vision_config`, `processor_config`, `vision_model_type`) are left
/// unread (`names::MIMO`). `attention_chunk_size` is another family's chunked local attention's key in the release's code, which this attention does not
/// turn on: read, and nothing is selected by it.
fn mimo_v2(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, quant: Option<&Value>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab) = (k.usize("hidden_size")?, k.usize("num_hidden_layers")?, k.usize("vocab_size")?);
    let eps = k.f64("layernorm_epsilon")? as f32;
    let tied = k.bool("tie_word_embeddings", tied_top.unwrap_or(false))?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("hidden_act", &Value::from("silu"))?;
    let embed_x = k.opt_f64("scale_emb")?.unwrap_or(1.0) as f32;
    for tower in ["audio_config", "vision_config", "processor_config", "vision_model_type", "attention_chunk_size"] {
        k.raw(tower);
    }
    // (the audio encoder's block size where a config says it at the top: not a key of the text model's that the release's code reads)
    k.expect("hybrid_block_size", &Value::Null)?;
    let flags = |key: &str| -> Result<Vec<bool>> {
        per_layer(&k, key, layers)?
            .iter()
            .enumerate()
            .map(|(l, v)| match v.as_u64() {
                Some(0) => Ok(false),
                Some(1) => Ok(true),
                _ => err(format!("{mt}: {key}[{l}] = {v} is not supported (0 or 1)")),
            })
            .collect()
    };
    let (sliding, sparse) = (flags("hybrid_layer_pattern")?, flags("moe_layer_freq")?);
    let mtp_layers = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(0);
    // the rotary: plain, a base a layer sort, a part of the head
    let theta = k.opt_f64("rope_theta")?.unwrap_or(10_000.0);
    let swa_theta = k.opt_f64("swa_rope_theta")?.unwrap_or(theta);
    let partial = k.opt_f64("partial_rotary_factor")?.unwrap_or(1.0);
    // (transformers 5 writes the model's rotary again as `rope_parameters`, which the release's code reads as `rope_scaling` and takes for none where its type
    // is "default": it must say what the keys above say; a scaled rotary is not described)
    for key in ["rope_parameters", "rope_scaling"] {
        let o = match k.raw(key) {
            None => continue,
            Some(Value::Object(o)) => o,
            Some(v) => return err(format!("{mt}: {key} = {v} is not a rotary's parameters")),
        };
        let ty = o.get("rope_type").or(o.get("type")).and_then(Value::as_str).unwrap_or("default");
        if ty != "default" {
            return err(format!("{mt}: {key}.rope_type {ty} is not supported (only the plain rotary, default)"));
        }
        for (name, want) in [("rope_theta", theta), ("partial_rotary_factor", partial)] {
            if let Some(v) = o.get(name).filter(|v| v.as_f64() != Some(want)) {
                return err(format!("{mt}: {key}.{name} = {v}, where the config's {name} is {want}"));
            }
        }
        not_understood(&format!("{mt} {key}"), o.keys().filter(|x| !matches!(x.as_str(), "rope_type" | "type" | "rope_theta" | "partial_rotary_factor")))?;
    }
    let rope_of = |base: f64, hd: usize, what: &str| -> Result<Rope> {
        let p = Map::from_iter([
            ("rope_type".to_string(), Value::from("default")),
            ("rope_theta".to_string(), Value::from(base)),
            ("partial_rotary_factor".to_string(), Value::from(partial)),
        ]);
        rope(&p, hd, max_pos, &format!("{mt} {what}"))
    };
    // the two sorts of attention; a sort no layer is (and no draft layer: those are sliding) may be left unsaid
    let size = k.opt_usize("sliding_window_size")?;
    if let (Some(s), Some(w)) = (size, k.opt_usize("sliding_window")?) {
        if w != s && w != s + 1 {
            return err(format!("{mt}: sliding_window = {w}, where sliding_window_size {s} is a window of {} with the query's own position", s + 1));
        }
    }
    let fused = match k.str("attention_projection_layout")? {
        None | Some("split") => false,
        Some("fused_qkv") => true,
        Some(o) => return err(format!("{mt}: attention_projection_layout {o} is not supported (fused_qkv or split)")),
    };
    let sort = |pre: &str, theta: f64, sink_key: &str, window: Option<Option<usize>>, used: bool| -> Result<Option<MimoSort>> {
        let key = |x: &str| format!("{pre}{x}");
        let (heads, kv, hd) = (k.opt_usize(&key("num_attention_heads"))?, k.opt_usize(&key("num_key_value_heads"))?, k.opt_usize(&key("head_dim"))?);
        let (vd, sinks) = (k.opt_usize(&key("v_head_dim"))?, k.bool(sink_key, false)?);
        if !used {
            return Ok(None);
        }
        let need = |v: Option<usize>, x: &str| v.filter(|n| *n > 0).ok_or_else(|| Error(format!("{mt}: no {}", key(x))));
        let (heads, kv, hd) = (need(heads, "num_attention_heads")?, need(kv, "num_key_value_heads")?, need(hd, "head_dim")?);
        if heads % kv != 0 {
            return err(format!(
                "{mt}: {} {heads} is not a whole number of heads a key head ({} {kv})",
                key("num_attention_heads"),
                key("num_key_value_heads")
            ));
        }
        let window = match window {
            None => None,
            Some(w) => Some(w.ok_or_else(|| Error(format!("{mt}: no sliding_window_size, which its sliding layers read")))? + 1),
        };
        Ok(Some(MimoSort { heads, kv, hd, vd: vd.unwrap_or(hd), sinks, window, rope: rope_of(theta, hd, &format!("{pre}rope_theta"))? }))
    };
    let full = sort("", theta, "add_full_attention_sink_bias", None, sliding.iter().any(|s| !s))?;
    let swa = sort("swa_", swa_theta, "add_swa_attention_sink_bias", Some(size), sliding.iter().any(|s| *s) || mtp_layers > 0)?;
    let v_scale = k.opt_f64("attention_value_scale")?.unwrap_or(1.0) as f32;
    if !v_scale.is_finite() || v_scale == 0.0 {
        return err(format!("{mt}: attention_value_scale = {v_scale} is not a factor"));
    }
    // (a fused matrix's shards: the whole-context sort's key heads, whichever sort the layer is; each shard holds whole heads of each product)
    let shards = k.opt_usize("num_key_value_heads")?.unwrap_or(0);
    if fused {
        for s in full.iter().chain(&swa) {
            if shards == 0 || s.heads % shards != 0 || s.kv % shards != 0 {
                return err(format!("{mt}: a fused qkv_proj of {shards} shards (num_key_value_heads) does not hold {} heads over {} key heads", s.heads, s.kv));
            }
        }
    }
    // the feed-forward
    let inter = k.usize("intermediate_size")?;
    let any_sparse = sparse.iter().any(|s| *s);
    let count = |key: &str| -> Result<usize> {
        match k.opt_usize(key)? {
            Some(n) => Ok(n),
            None if !any_sparse => Ok(0),
            None => err(format!("{mt}: no {key}")),
        }
    };
    let (moe_inter, ne, top_k) = (count("moe_intermediate_size")?, count("n_routed_experts")?, count("num_experts_per_tok")?);
    k.expect("scoring_func", &Value::from("sigmoid"))?;
    k.expect("topk_method", &Value::from("noaux_tc"))?;
    // (the router's product is in this type and its logits are float32 either way: the same sums of the same bf16 values)
    match k.str("moe_router_dtype")? {
        None | Some("float32" | "bfloat16") => {}
        Some(o) => return err(format!("{mt}: moe_router_dtype {o} is not supported (float32 or bfloat16)")),
    }
    if k.opt_usize("n_shared_experts")?.unwrap_or(0) != 0 {
        return err(format!("{mt}: n_shared_experts is not supported: the layout's mixture has no shared expert"));
    }
    if let Some(f) = k.opt_f64("routed_scaling_factor")?.filter(|f| *f != 1.0) {
        return err(format!("{mt}: routed_scaling_factor = {f} is not supported: the release's code weighs the experts' sum by 1 whatever the config says"));
    }
    let (ng, tg) = (k.opt_usize("n_group")?.unwrap_or(1), k.opt_usize("topk_group")?.unwrap_or(1));
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: (ng > 1).then_some((ng, tg)),
            top_k,
            renorm: k.bool("norm_topk_prob", true)?,
            scale: 1.0,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: gated(Act::Silu),
        shared: None,
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    k.raw("quantization_config");
    let quant = quant.map(|q| mimo_quant(q, mt)).transpose()?;
    // (a matrix the release holds in FP8: one its quantization_config does not leave out, under its own module's name or the one the release's draft model
    // gives a draft layer's, `model.decoder.`)
    let fp8 = |w: &str, alias: Option<(&str, &str)>| {
        quant.as_ref().is_some_and(|q| {
            let m = w.strip_suffix(".weight").unwrap_or(w);
            !q.ignored.iter().any(|x| x == m || alias.is_some_and(|(at, a)| m.strip_prefix(at).is_some_and(|rest| *x == format!("{a}{rest}"))))
        })
    };
    let n = Norm::rms(eps);
    let (mut shapes, mut scales) = (BTreeMap::new(), BTreeMap::new());
    // (a layer's two blocks and their roles: under `p`, of sort `s`, its feed-forward the experts or the dense MLP under `mlp`'s names)
    let mut layer = |p: &str, s: &MimoSort, experts: bool, mlp: names::Roles, alias: Option<(&str, &str)>| -> (Vec<Block>, Vec<Vec<(String, Source)>>) {
        let a = Attn {
            heads: s.heads,
            kv_heads: s.kv,
            head_dim: s.hd,
            v_head_dim: s.vd,
            window: s.window,
            sinks: s.sinks,
            rope: Some(s.rope.clone()),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (s.hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let (q, kw, vw) = (s.heads * s.hd, s.kv * s.hd, s.kv * s.vd);
        let mut ar = Vec::new();
        for (role, src) in names::roles(if fused { part::MIMO_ATTN } else { part::MIMO_ATTN_SPLIT }, p, 0, |r| s.sinks || r != "sinks") {
            match (role.as_str(), src) {
                // (shard i of the fused matrix: its queries' rows, its keys', its values')
                ("qkv", Source::Tensor(w)) => {
                    let each = (q + kw + vw) / shards;
                    let cut = |from: usize, len: usize| (0..shards).map(|i| (i * each + from, i * each + from + len)).collect::<Vec<_>>();
                    shapes.insert(w.clone(), vec![q + kw + vw, d]);
                    let parts = [("q", cut(0, q / shards)), ("k", cut(q / shards, kw / shards)), ("v", cut((q + kw) / shards, vw / shards))];
                    ar.extend(parts.map(|(x, rows)| (x.to_string(), Source::RowsOf(w.clone(), rows))));
                }
                (_, src) => ar.push((role, src)),
            }
        }
        shape_roles(
            &mut shapes,
            &ar,
            &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kw, d]), ("v", vec![vw, d]), ("o", vec![d, s.heads * s.vd]), ("sinks", vec![s.heads])],
        );
        let (fr, body) = if experts {
            let fr = names::roles(part::MIMO_MOE, p, ne, all);
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("norm_in", vec![d]),
                    ("router", vec![ne, d]),
                    ("choice_bias", vec![ne]),
                    ("experts_gate_up", vec![moe_inter, d]),
                    ("experts_down", vec![d, moe_inter]),
                ],
            );
            (fr, Ffn::Moe(moe.clone()))
        } else {
            let fr = names::roles(mlp, p, 0, all);
            shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            (fr, Ffn::Mlp(gated(Act::Silu)))
        };
        // (the stored formats: the products FP8 with their scales, an expert's matrices MXFP4 with theirs)
        for (role, src) in ar.iter().chain(&fr) {
            match (role.as_str(), src) {
                ("q" | "k" | "v" | "o" | "gate" | "up" | "down", Source::Tensor(w) | Source::RowsOf(w, _)) if fp8(w, alias) => {
                    scales.insert(w.clone(), format!("{w}_scale_inv"));
                }
                (_, Source::Experts(e)) if quant.is_some() => scales.extend(e.iter().flatten().map(|w| (w.clone(), format!("{w}_scale")))),
                _ => {}
            }
        }
        let block = |body: Body| Block { norm_in: n, body, norm_out: None, residual: Residual::Add };
        (vec![block(Body::Mixer(Mixer::Attention(a))), block(Body::Ffn(body))], vec![ar, fr])
    };
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    for l in 0..layers {
        let s = if sliding[l] { &swa } else { &full }.as_ref().expect("a sort a layer is was read");
        let (b, r) = layer(&names::MIMO.layer(prefix, l), s, sparse[l], part::MLP, None);
        blocks.extend(b);
        roles.extend(r);
    }
    // (the draft layers: each a head of its own, a sliding layer's attention and a dense MLP between the head's own roles)
    let (mut mtp, mut mtp_roles, mut own_shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for j in 0..mtp_layers {
        let p = format!("{prefix}mtp.layers.{j}");
        let (at, s) = (format!("{p}."), swa.as_ref().expect("the sliding sort was read for the draft layers"));
        let (b, r) = layer(&p, s, false, part::MIMO_MTP_MLP, Some((&at, "model.decoder.")));
        let own = names::roles(part::MIMO_MTP, &p, 0, all);
        shape_roles(&mut own_shapes, &own, &[("eh_proj", vec![d, 2 * d]), ("norm_embed", vec![d]), ("norm_hidden", vec![d]), ("final_norm", vec![d])]);
        mtp.push(MtpHead { blocks: b, norm_embed: n, norm_hidden: n, final_norm: n, dspark: None, input: MtpInput::Joined });
        mtp_roles.push((r, own));
    }
    shapes.extend(own_shapes);
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: embed_x, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp,
        vision: None,
        rope: full.as_ref().or(swa.as_ref()).map(|s| s.rope.clone()),
    };
    let mut out = finish(&k, desc, &names::MIMO, prefix, roles, mtp_layers)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    (out.shapes, out.scales, out.mtp) = (shapes, scales, mtp_roles);
    out.fp8_block = quant.map(|q| q.block);
    Ok(out)
}

/// MiniMax M3's `quantization_config` as released (M3.1): `quant_method` "mxfp8", every product of a layer but the modules of `ignored_layers` FP8 E4M3 with
/// a byte's power-of-two scale a run of 32 columns of a row (`weight_block_size` [1, 32]; the scales under the name `weight_scale_inv`, which here is what a
/// value is multiplied by, 2^(byte - 127)); the routed experts NVFP4 as llm-compressor packs it (`moe_quant_algo` "NVFP4", `moe_quant_format`
/// "nvfp4-pack-quantized", `group_size` 16: `weight_packed` two 4-bit E2M1 values a byte, `weight_scale` an FP8 E4M3 scale a run of 16 columns of a row,
/// `weight_global_scale` one fp32 number a matrix that the block scales were multiplied by, so a weight is its E2M1 value times its run's scale over the
/// global scale). Anything else is refused with what differs.
struct MinimaxQuant {
    ignored: Vec<String>,
}

impl MinimaxQuant {
    /// Whether the config leaves the matrix `w`'s module in bf16: the module, or a part of the model above it, is in `ignored_layers` (a name there is a
    /// whole path, `language_model.model.layers.3.block_sparse_moe.gate`, or its end, `lm_head`, `model.embed_tokens`).
    fn leaves(&self, w: &str) -> bool {
        let m = w.strip_suffix(".weight").unwrap_or(w);
        self.ignored.iter().any(|x| m == x || m.ends_with(&format!(".{x}")) || m.starts_with(&format!("{x}.")) || m.contains(&format!(".{x}.")))
    }
}

fn minimax_quant(q: &Value, mt: &str) -> Result<MinimaxQuant> {
    let what = format!("{mt}: quantization_config");
    let Some(o) = q.as_object() else { return err(format!("{what} = {q} is not an object")) };
    let k = Keys::new(o, &what);
    let method = k.str("quant_method")?;
    if method != Some("mxfp8") {
        return err(format!("{what}: quant_method {method:?}, where the description reads mxfp8"));
    }
    match k.raw("weight_block_size").and_then(Value::as_array).map(|a| a.iter().map(Value::as_u64).collect::<Vec<_>>()).as_deref() {
        Some([Some(1), Some(32)]) => {}
        _ => {
            return err(format!(
                "{what}: weight_block_size {} is not supported: a scale a run of 32 columns of a row, [1, 32], is",
                o.get("weight_block_size").unwrap_or(&Value::Null)
            ))
        }
    }
    // (the activations' quantization is the serving engine's choice of arithmetic, not the weights': only the release's own is taken)
    k.expect("activation_scheme", &Value::from("dynamic"))?;
    // (the experts' format: the one the release's loader reads)
    let (algo, fmt) = (k.str("moe_quant_algo")?, k.str("moe_quant_format")?);
    if algo != Some("NVFP4") || fmt != Some("nvfp4-pack-quantized") {
        return err(format!(
            "{what}: moe_quant_algo {algo:?}, moe_quant_format {fmt:?}: the experts' stored format is read as NVFP4, nvfp4-pack-quantized, only"
        ));
    }
    k.expect("group_size", &Value::from(16))?;
    let ignored = match k.raw("ignored_layers") {
        None => Vec::new(),
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        Some(v) => return err(format!("{what}: ignored_layers = {v} is not a list of modules")),
    };
    k.finish()?;
    Ok(MinimaxQuant { ignored })
}

/// Cosmos3-Edge (the wrapper `cosmos3_edge`, Cosmos3EdgeForConditionalGeneration, over a `cosmos3_edge_text` model), its text model alone: a pre-norm
/// decoder of Llama's layout, as transformers' `Cosmos3EdgeTextModel` and vLLM's `cosmos3_edge.py` read it:
///  - `num_attention_heads` query heads over `num_key_value_heads` of `head_dim`, no biases (`attention_bias` false), no q or k norm, the scores scaled
///    by 1 / sqrt(head_dim); every layer over the whole context;
///  - the rotary: Qwen3-VL's M-RoPE over the whole head (`rope_parameters`: `rope_type` "default" alone, base `rope_theta`, `mrope_section` [t, h, w]
///    summing to head_dim / 2, the sections interleaved as `Rope::mrope_axis` lays them). A text token's three positions are one, and then M-RoPE is the
///    plain rotary (`reference::rope::apply_mrope`): the dense lowering takes it so, and turns an image's tokens by the three positions of their places. Unsaid, the
///    class's default: base 1e8, sections [24, 20, 20];
///  - the MLP: two products and no gate, `hidden_act` between them (relu(x)^2 as released: `fc1`, relu2, `fc2`, transformers' `CLIPMLP` without biases;
///    `mlp_bias` must be false);
///  - RMS norms of eps `rms_norm_eps` (unsaid: 1e-5), times their weight; the head its own (`tie_word_embeddings` false as released).
/// The checkpoint is the release's unified one (`names::COSMOS`): no prefix, the attention's products under diffusers' names. The SigLIP-2 vision encoder
/// and its projector (`vision_config`, `projector_config`, `projector_hidden_size`) are `cosmos_tower`'s. Left unread, by name: the diffusion generator
/// whose tensors its text model's shards hold beside it (its config is the repo's `transformer/config.json`, which this reads none of).
/// `allow_patterns_overrides` says which files of the repo its serving code downloads, nothing of the model.
fn cosmos3_edge(c: &ModelConfig) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    if !c.nested || mt != "cosmos3_edge_text" {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is a cosmos3_edge_text model"));
    }
    top_keys(&c.top, top, &["text_config", "vision_config", "projector_config", "projector_hidden_size", "tie_word_embeddings", "allow_patterns_overrides"])?;
    let tied_top = c.top.get("tie_word_embeddings").and_then(Value::as_bool);
    cosmos3_edge_text(&c.text, mt, tied_top, &names::COSMOS, "", (part::COSMOS_ATTN, part::COSMOS_MLP))
}

/// What Inkling 2's chat template writes for an image part: a turn of its own, the user's.
pub(crate) const INKLING2_IMAGE_PLACE: &str = "<|message_user|><|content_image|><|unused_200054|><|end_message|>";

/// MiniMax-M3.1's vision tower and its two MLPs (`kinds::TowerDesc`; transformers' `MiniMaxM3VLVisionModel` and `MiniMaxM3VLMultiModalProjector`) added
/// to its text model's description `d`: an image resized whole to blocks of `spatial_merge_size` x `spatial_merge_size` patches of `patch_size` pixels,
/// the picture taken as `temporal_patch_size` like frames; the patch product with no bias, then a LayerNorm (`PatchEmbed::LinearNorm`; its matrix the
/// tower's one tensor stored in f32); `num_hidden_layers` CLIP layers over the whole image, the heads turned by a rotary of three axes
/// (`TowerMixer::Triaxial`: `rope_mode` "3d"); no norm after them; each patch's row through one MLP into the text's width, then a block's rows side by side
/// through a second (`Twofold`: `projector_hidden_size` neurons, biases). The rows at the text's positions, at `image_token_index` between two marks.
/// `d` as it is where the config says no tower, or the checkpoint of the tensors `have` holds none. Refused in words: another layer's rows than the
/// last's, a class row, another rotary.
fn minimax_tower(mut d: Described, c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut, Twofold};
    let said = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(v) = said("vision_config") else { return Ok(d) };
    if have.is_some_and(|h| !h.contains(part::MINIMAX_TOWER[0].1)) {
        return Ok(d);
    }
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let one = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, n, heads) = (one("hidden_size", 1280)?, one("num_hidden_layers", 32)?, one("num_attention_heads", 16)?);
    let (inter, patch, channels) = (one("intermediate_size", 5120)?, one("patch_size", 14)?, one("num_channels", 3)?);
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-5) as f32;
    let theta = k.opt_f64("rope_theta")?.unwrap_or(10_000.0);
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu"))?;
    k.expect("position_embedding_type", &Value::from("rope"))?;
    k.expect("rope_mode", &Value::from("3d"))?;
    k.expect("model_type", &Value::from("clip_vision_model"))?;
    k.expect("attention_dropout", &Value::from(0.0))?;
    // (the side of a picture the class was first built for, CLIP's text side, how weights were first drawn, a video's frames, and the width of a
    // projector of CLIP's own, which the checkpoint does not hold)
    let _ = ["image_size", "projection_dim", "vocab_size", "initializer_factor", "initializer_range", "vision_segment_max_frames"].map(|x| k.raw(x));
    // (the block and the frames a patch, said in the tower's config and the wrapper's: the two the same)
    let (mut merge, mut frames) = (2, 2);
    for (what, said) in [("vision_config", k.raw("img_token_compression_config")), ("the config", said("img_token_compression_config"))] {
        let Some(x) = said.filter(|x| !x.is_null()) else { continue };
        let Value::Object(o) = x else { return err(format!("{what}: img_token_compression_config {x}: not an object")) };
        let ck = Keys::new(o, &format!("{what}: img_token_compression_config"));
        ck.expect("image_token_compression_method", &Value::from("patch_merge"))?;
        let now = (ck.opt_usize("spatial_merge_size")?.unwrap_or(2), ck.opt_usize("temporal_patch_size")?.unwrap_or(2));
        if what == "the config" && k.raw("img_token_compression_config").is_some() && now != (merge, frames) {
            return err(format!("img_token_compression_config: blocks of {} and {} frames, where vision_config says {merge} and {frames}", now.0, now.1));
        }
        (merge, frames) = now;
        ck.finish()?;
    }
    k.finish()?;
    for (key, want) in [
        ("vision_feature_layer", Value::from(-1)),
        ("vision_feature_select_strategy", Value::from("full")),
        ("multimodal_projector_bias", Value::Bool(true)),
        ("process_image_mode", Value::from("dynamic_res")),
    ] {
        if let Some(x) = said(key).filter(|&x| *x != want) {
            return err(format!("{key} = {x} is not supported (only {want})"));
        }
    }
    let proj_act = act(said("projector_hidden_act").and_then(Value::as_str).unwrap_or("gelu"))?;
    let out = d.desc.hidden;
    let neurons = said("projector_hidden_size").map_or(Some(out as u64), Value::as_u64).unwrap_or(0) as usize;
    if [hidden, n, heads, inter, patch, merge, frames, neurons].contains(&0) || channels != 3 || hidden % heads != 0 || hidden / heads < 6 || theta <= 0.0 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, an MLP of {inter}, patches of {patch} pixels of {channels} channels and {frames} frames in blocks of {merge}, a projector of {neurons} neurons: not a tower of this kind"
        ));
    }
    if !matches!(tower_act, Act::Gelu | Act::GeluTanh) || !matches!(proj_act, Act::Gelu | Act::GeluTanh) {
        return err(format!("hidden_act {tower_act:?} and projector_hidden_act {proj_act:?}, where the tower and its projector take GELUs"));
    }
    let image_token = match said("image_token_index").map_or(Some(200_025), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_index {t:?}: an image's token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let mut shapes = std::mem::take(&mut d.shapes);
    let own = names::roles(part::MINIMAX_TOWER, "", 0, all);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels, frames, patch, patch]),
            ("embed_norm", vec![hidden]),
            ("embed_norm_bias", vec![hidden]),
            ("each_up", vec![neurons, hidden]),
            ("each_up_bias", vec![neurons]),
            ("each_down", vec![out, neurons]),
            ("each_down_bias", vec![out]),
            ("proj_up", vec![neurons, merge * merge * out]),
            ("proj_up_bias", vec![neurons]),
            ("proj_down", vec![out, neurons]),
            ("proj_down_bias", vec![out]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::MINIMAX_TOWER_LAYER, &format!("vision_tower.vision_model.encoder.layers.{l}"), 0, all);
            let mut want: Vec<(&str, Vec<usize>)> = vec![("up", vec![inter, hidden]), ("up_bias", vec![inter]), ("down", vec![hidden, inter])];
            for (role, _) in part::MINIMAX_TOWER_LAYER {
                if !want.iter().any(|(w, _)| w == role) {
                    want.push((role, if ["q", "k", "v", "o"].contains(role) { vec![hidden, hidden] } else { vec![hidden] }));
                }
            }
            shape_roles(&mut shapes, &r, &want);
            r
        })
        .collect();
    d.shapes = shapes;
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames, merge, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::LinearNorm { eps },
        layers: vec![TowerLayer { mixer: TowerMixer::Triaxial { heads, act: tower_act, theta }, inter, eps }; n],
        projector: TowerOut::Twofold(Twofold { hidden: neurons, act: proj_act, out }),
        splice: Splice {
            image_token,
            place: "]<]start of image[>[]<]image[>[]<]end of image[>[",
            positions: ImagePositions::Sequence,
            marks: None,
            after_norm: false,
        },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| !["vision_tower.", "multi_modal_projector.", "patch_merge_mlp."].contains(&u.as_str()));
    Ok(d)
}

/// Inkling 2's vision tower and its projector (`kinds::TowerDesc`; transformers' `Inkling2VisionModel` and `Inkling2VisionMerger`) added to its text
/// model's description `d`: an image as it is, padded to whole squares of `adapter_merge_size` x `adapter_merge_size` patches of `native_patch_size`
/// pixels, a patch's pixels each its channels in turn (`Patches::channel_last`; `temporal_patch_size` is read by nothing: a patch is one frame's); the
/// patch product with no bias plus the learned table of `posemb_grid_size` rows a side resized to the image's grid, a class row before the patches', a
/// LayerNorm (`PatchEmbed::LinearEdgeTable`); `num_hidden_layers` plain layers with layer scales over the whole image, turned by a 2-D rotary at the
/// patches' places from 1 (`TowerMixer::Scaled`; `rope_parameters`, axial, theta 10,000 where not said); no norm after them, the class row dropped; a
/// square's rows side by side through `projection_hidden_dim` neurons and the tower's GELU into the text's width, with biases where `projector_bias`.
/// The rows at their places in the sequence, one a square, after the norm of the text's embedding (`Splice::after_norm`), as `image_token_id`
/// (transformers' 200,054 where the config does not say it) in a turn of their own. `d` as it is where the config says no tower, or the checkpoint of
/// the tensors `have` holds none.
fn inkling2_tower(mut d: Described, c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    use crate::runtime::kinds::{Angles, ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let said = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let at = part::VISION_AT;
    let Some(v) = said("vision_config") else { return Ok(d) };
    if !c.nested || have.is_some_and(|h| !h.contains(&format!("{at}.{}", part::INKLING2_TOWER[0].1))) {
        return Ok(d);
    }
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    // (a key by either of its two names: the release's, transformers' own)
    let num = |keys: [&str; 2], default: usize| -> Result<usize> {
        match (k.opt_usize(keys[0])?, k.opt_usize(keys[1])?) {
            (Some(a), Some(b)) if a != b => err(format!("vision_config: {} = {a} beside {} = {b}, two names of one value", keys[0], keys[1])),
            (a, b) => Ok(a.or(b).unwrap_or(default)),
        }
    };
    let one = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, n, heads) = (one("hidden_size", 1024)?, one("num_hidden_layers", 23)?, one("num_attention_heads", 16)?);
    let (patch, merge) = (num(["native_patch_size", "patch_size"], 20)?, num(["adapter_merge_size", "spatial_merge_size"], 2)?);
    let (channels, side, neurons) = (one("num_channels", 3)?, one("posemb_grid_size", 32)?, one("projection_hidden_dim", 4096)?);
    let ratio = k.opt_f64("mlp_ratio")?.unwrap_or(4.0);
    let inter = one("intermediate_size", (hidden as f64 * ratio) as usize)?;
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-5) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu"))?;
    let bias = k.bool("projector_bias", false)?;
    let out = d.desc.hidden;
    k.expect("model_type", &Value::from("inkling2_vision"))?;
    k.expect("text_hidden_size", &Value::from(out))?;
    // (the frames a video's patch would be deep: no reader of the tower has them; a scale's first value, before it is learned)
    k.opt_usize("temporal_patch_size")?;
    k.opt_f64("layer_scale_init_value")?;
    let theta = match k.raw("rope_parameters") {
        None => 10_000.0,
        Some(Value::Object(r)) => {
            let rk = Keys::new(r, "vision_config rope_parameters");
            rk.expect("rope_type", &Value::from("axial"))?;
            let theta = rk.opt_f64("rope_theta")?.unwrap_or(10_000.0);
            rk.finish()?;
            theta
        }
        Some(r) => return err(format!("vision_config: rope_parameters {r}: not an object")),
    };
    k.finish()?;
    if [hidden, inter, n, heads, patch, merge, side, neurons].contains(&0) || hidden % heads != 0 || (hidden / heads) % 4 != 0 || channels != 3 || theta <= 0.0
    {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, patches of {patch} pixels of {channels} channels in blocks of {merge}, a table of {side} rows a side, a rotary at {theta}: not a tower of this kind"
        ));
    }
    if !matches!(tower_act, Act::Gelu | Act::GeluTanh) {
        return err(format!("vision_config: hidden_act {tower_act:?}, where the tower's MLP takes a GELU"));
    }
    let image_token = match said("image_token_id").map_or(Some(200_054), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: an image's token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let mut shapes = std::mem::take(&mut d.shapes);
    let own = names::roles(part::INKLING2_TOWER, at, 0, |r| bias || !["proj_up_bias", "proj_down_bias"].contains(&r));
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels * patch * patch]),
            ("pos", vec![side * side, hidden]),
            ("class", vec![hidden]),
            ("class_pos", vec![hidden]),
            ("embed_norm", vec![hidden]),
            ("embed_norm_bias", vec![hidden]),
            ("proj_up", vec![neurons, merge * merge * hidden]),
            ("proj_up_bias", vec![neurons]),
            ("proj_down", vec![out, neurons]),
            ("proj_down_bias", vec![out]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::INKLING2_TOWER_LAYER, &format!("{at}.backbone.layers.{l}"), 0, all);
            let mut want: Vec<(&str, Vec<usize>)> = vec![("up", vec![inter, hidden]), ("up_bias", vec![inter]), ("down", vec![hidden, inter])];
            for (role, _) in part::INKLING2_TOWER_LAYER {
                if !want.iter().any(|(w, _)| w == role) {
                    want.push((role, if ["q", "k", "v", "o"].contains(role) { vec![hidden, hidden] } else { vec![hidden] }));
                }
            }
            shape_roles(&mut shapes, &r, &want);
            r
        })
        .collect();
    d.shapes = shapes;
    let layer = TowerLayer { mixer: TowerMixer::Scaled { heads, act: tower_act, theta, first: 1, angles: Angles::Exact }, inter, eps };
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge, frame_major: false, channel_last: true },
        hidden,
        embed: PatchEmbed::LinearEdgeTable { side, eps: Some(eps), class: true },
        layers: vec![layer; n],
        projector: TowerOut::Mlp(Projector {
            norm_eps: 0.0,
            hidden: neurons,
            act: tower_act,
            out,
            bias,
            merged_norm: None,
            merging: false,
            post_norm: None,
            post_rms: None,
            bare: true,
            out_rms: None,
        }),
        splice: Splice { image_token, place: INKLING2_IMAGE_PLACE, positions: ImagePositions::Sequence, marks: None, after_norm: true },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| u != "model.visual.");
    Ok(d)
}

/// Cosmos3-Edge's vision tower and its projector (`kinds::TowerDesc`; transformers' `Cosmos3EdgeVisionModel` and `Cosmos3EdgePatchMerger`) added to its text
/// model's description `d`, read from the wrapper's keys `top` (Alpamayo 2 Edge's: its `vlm_config`'s), its tensors under `at`: an image resized whole to
/// blocks of `spatial_merge_size` x `spatial_merge_size` patches of `patch_size` pixels, a patch's pixels each its channels in turn
/// (`Patches::channel_last`); the patch stage a product with a bias plus the learned table of `num_patches` rows resized to the image's grid with
/// antialiasing (`PatchEmbed::BiasSmooth`); `num_hidden_layers` plain layers over the whole image, no rotary (LayerNorms at `layer_norm_eps` and products
/// with biases, an MLP of `intermediate_size` with `hidden_act`; `TowerMixer::Windowed` at theta 0); the tower's last LayerNorm (`Projector::post_norm`)
/// and the projector's (eps 1e-6, the class's own), a block's rows side by side through `projector_hidden_size` neurons and an exact GELU into the text's
/// width. The image's tokens (`image_token_id`) between the vision marks at M-RoPE positions of its blocks (`ImagePositions::Grid`). `d` as it is where the
/// config says no tower, or the checkpoint of the tensors `have` holds none. Video is not read.
fn cosmos_tower(mut d: Described, top: &Map<String, Value>, at: &str, have: Option<&BTreeSet<String>>) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let said = |key: &str| top.get(key).filter(|x| !x.is_null());
    let Some(v) = said("vision_config") else { return Ok(d) };
    if have.is_some_and(|h| !h.contains(&format!("{at}.{}", part::COSMOS_TOWER[0].1))) {
        return Ok(d);
    }
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let num = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, inter, n, heads) =
        (num("hidden_size", 1152)?, num("intermediate_size", 4304)?, num("num_hidden_layers", 27)?, num("num_attention_heads", 16)?);
    let (patch, merge, channels, places) = (num("patch_size", 16)?, num("spatial_merge_size", 2)?, num("num_channels", 3)?, num("num_patches", 256)?);
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-6) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu_pytorch_tanh"))?;
    k.expect("model_type", &Value::from("cosmos3_edge_vision"))?;
    k.finish()?;
    let side = (places as f64).sqrt() as usize;
    if [hidden, inter, n, heads, patch, merge, side].contains(&0) || hidden % heads != 0 || side * side != places || channels != 3 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, patches of {patch} pixels of {channels} channels in blocks of {merge}, a table of {places} places: not a tower of this kind"
        ));
    }
    if !matches!(tower_act, Act::Gelu | Act::GeluTanh) {
        return err(format!("vision_config: hidden_act {tower_act:?}, where the tower's MLP takes a GELU"));
    }
    let neurons = match said("projector_hidden_size") {
        None => 11_520,
        Some(x) => x.as_u64().filter(|&x| x > 0).ok_or_else(|| Error(format!("projector_hidden_size {x}: not a count of neurons")))? as usize,
    };
    // (the release says the projector's shape a second time, beside the class's one key: it must say the same)
    if let Some(p) = said("projector_config") {
        let Value::Object(p) = p else { return err(format!("projector_config {p}: not an object")) };
        let k = Keys::new(p, "projector_config");
        k.raw("model_type");
        for (key, want) in
            [("input_hidden_size", hidden), ("merger_intermediate_size", neurons), ("out_hidden_size", d.desc.hidden), ("spatial_merge_size", merge)]
        {
            k.expect(key, &Value::from(want))?;
        }
        k.expect("use_postshuffle_norm", &Value::Bool(false))?;
        k.finish()?;
    }
    let image_token = match said("image_token_id").map_or(Some(19), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: an image's token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let out = d.desc.hidden;
    let mut shapes = std::mem::take(&mut d.shapes);
    // (a conversion's names of the tower's layers: `part::COSMOS_TOWER_LAYER`)
    let renamed = have.is_some_and(|h| h.contains(&format!("{at}.visual.encoder.layers.0.self_attn.to_q.weight")));
    let layer_names = if renamed { part::COSMOS_TOWER_LAYER } else { part::TILE_LAYER };
    let own = names::roles(part::COSMOS_TOWER, at, 0, all);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels * patch * patch]),
            ("patch_bias", vec![hidden]),
            ("pos", vec![places, hidden]),
            ("post_norm", vec![hidden]),
            ("post_norm_bias", vec![hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_norm_bias", vec![hidden]),
            ("proj_up", vec![neurons, merge * merge * hidden]),
            ("proj_up_bias", vec![neurons]),
            ("proj_down", vec![out, neurons]),
            ("proj_down_bias", vec![out]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(layer_names, &format!("{at}.visual.encoder.layers.{l}"), 0, all);
            let mut want: Vec<(&str, Vec<usize>)> = vec![("up", vec![inter, hidden]), ("up_bias", vec![inter]), ("down", vec![hidden, inter])];
            for (role, _) in layer_names {
                if !want.iter().any(|(w, _)| w == role) {
                    want.push((role, if ["q", "k", "v", "o"].contains(role) { vec![hidden, hidden] } else { vec![hidden] }));
                }
            }
            shape_roles(&mut shapes, &r, &want);
            r
        })
        .collect();
    d.shapes = shapes;
    let layer = TowerLayer { mixer: TowerMixer::Windowed { heads, act: tower_act, theta: 0.0, window: 0 }, inter, eps };
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge, frame_major: false, channel_last: true },
        hidden,
        embed: PatchEmbed::BiasSmooth { side },
        layers: vec![layer; n],
        projector: TowerOut::Mlp(Projector {
            norm_eps: 1e-6,
            hidden: neurons,
            act: Act::Gelu,
            out,
            bias: true,
            merged_norm: None,
            merging: false,
            post_norm: Some(eps),
            post_rms: None,
            bare: false,
            out_rms: None,
        }),
        splice: Splice { image_token, place: "<|vision_start|><|image_pad|><|vision_end|>", positions: ImagePositions::Grid, marks: None, after_norm: false },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    let left = [format!("{at}.visual."), format!("{at}.projector.")];
    d.unread.retain(|u| !left.iter().any(|x| x == u));
    Ok(d)
}

/// Cosmos3-Nano (the wrapper `cosmos3_omni`, the release's Cosmos3ForConditionalGeneration, over a `qwen3_vl_text` model): its text model is
/// Qwen3-VL's, which is Qwen3's layers as `llama` reads them (an attention with its queries and keys normed a head, the gated SiLU MLP, RMS norms, the
/// rotary M-RoPE in interleaved sections, which a text's tokens turn by as the plain rotary) in the release's unified checkpoint (`names::COSMOS_NANO`:
/// no prefix, the attention's products and its two norms under diffusers' names, `part::COSMOS_QK_ATTN`). That is how the family's two readers take it:
/// each serves the release as Qwen3-VL after renaming `to_q`, `to_k`, `to_v`, `to_out`, `norm_q` and `norm_k` and dropping the generator's tensors
/// (vLLM's models/cosmos3.py `hf_to_vllm_mapper`, SGLang's models/cosmos3.py). The vision encoder, its merger and its deepstack mergers
/// (`vision_config`) are `vl_tower_at`'s, Qwen3-VL's. Left unread, by name: the diffusion generator the text model's shards hold beside it, with its
/// sound and action projections. `model` is
/// the generator's training config and `allow_patterns_overrides` says which files of the repo a serving engine downloads: neither says anything of
/// the text model.
fn cosmos3_omni(c: &ModelConfig) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    if !c.nested || mt != "qwen3_vl_text" {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is a qwen3_vl_text model"));
    }
    let known = [
        "text_config",
        "vision_config",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "tie_word_embeddings",
        "allow_patterns_overrides",
        "model",
    ];
    top_keys(&c.top, top, &known)?;
    // (the wrapper's class has a head of its own where the key is absent)
    let tied_top = Some(c.top.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false));
    llama_parts(&c.text, "", mt, tied_top, &names::COSMOS_NANO, part::COSMOS_QK_ATTN)
}

/// A text model of Cosmos3-Edge's layout (`cosmos3_edge_text`, as `cosmos3_edge` says it), its tensors under the convention `cv` at `prefix`, a layer's
/// attention and MLP named by the two tables of `parts` (the attention's norm, q, k, v and o; the MLP's norm, up and down): Cosmos3-Edge's release's
/// diffusers names, or transformers' (Alpamayo 2 Edge's vision-language model's).
fn cosmos3_edge_text(
    tc: &Map<String, Value>,
    mt: &str,
    tied_top: Option<bool>,
    cv: &Convention,
    prefix: &str,
    parts: (names::Roles, names::Roles),
) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, _, tied) = common(&k, tied_top)?;
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let (heads, kv) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?);
    // (unsaid: the class's 128; null: hidden / heads, as the class makes it)
    let hd = match k.m.get("head_dim") {
        None => 128,
        _ => k.opt_usize("head_dim")?.unwrap_or(d / heads.max(1)),
    };
    if heads == 0 || kv == 0 || hd == 0 || heads % kv != 0 {
        return err(format!(
            "{mt}: {heads} heads of {hd} over {kv} key heads (num_attention_heads, head_dim, num_key_value_heads) are not whole heads a key head"
        ));
    }
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("mlp_bias", &Value::Bool(false))?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let rp = match k.raw("rope_parameters") {
        None => Rope { mrope: Some([24, 20, 20]), ..Rope::plain(1e8, hd) },
        Some(Value::Object(o)) => {
            let r = rope(o, hd, max_pos, &format!("{mt} rope_parameters"))?;
            if o.get("rope_type").and_then(Value::as_str).unwrap_or("default") != "default" || o.contains_key("partial_rotary_factor") {
                return err(format!("{mt}: rope_parameters {}: the release's rotary is rope_type default over the whole head", Value::Object(o.clone())));
            }
            r
        }
        Some(v) => return err(format!("{mt}: rope_parameters = {v} is not an object")),
    };
    match rp.mrope {
        Some([t, h, w]) if t + h + w == hd / 2 && rp.dim == hd => {}
        s => return err(format!("{mt}: mrope_section {s:?}: three sections summing to head_dim / 2 = {} are the release's", hd / 2)),
    }
    let act = act(k.str("hidden_act")?.unwrap_or("relu2"))?;
    let inter = k.usize("intermediate_size")?;
    let mlp = Mlp { act, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: Some(rp.clone()),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = cv.layer(prefix, l);
        let (ar, fr) = (names::roles(parts.0, &p, 0, |r| matches!(r, "norm_in" | "q" | "k" | "v" | "o")), names::roles(parts.1, &p, 0, all));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(&mut shapes, &ar, &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kvw, d]), ("v", vec![kvw, d]), ("o", vec![d, q])]);
        shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Mlp(mlp)), norm_out: None, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rp),
    };
    let mut out = finish(&k, desc, cv, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// Alpamayo 2's model types (NVIDIA's driving policies): Alpamayo 2 Edge (`alpamayo2_edge`, its vision-language model Cosmos3-Edge's), Alpamayo 2 Edge
/// for Robotics (`alpamayo2_edge_robotics`, the same vision-language model under the same names beside its own action expert) and Alpamayo 2 Super
/// (`alpamayo2_super`, its vision-language model Qwen3-VL's).
pub const ALPAMAYO2: &[&str] = &["alpamayo2_edge", "alpamayo2_edge_robotics", "alpamayo2_super"];

/// Alpamayo 2 (`ALPAMAYO2`), the text model of its vision-language model alone (`vlm_config`'s `text_config`), which writes every text the policy writes:
/// its answers, its reasoning and the trajectory tokens of its plan. vLLM's `alpamayo2_super.py` serves Super's as Qwen3-VL's, its checkpoint's
/// `vlm.model.language_model.` and `vlm.lm_head.` its text model's and head's, and `expert.` not read (`names::ALPAMAYO`).
///  - Alpamayo 2 Edge's vision-language model is Cosmos3-Edge's (`vlm_config` a `cosmos3_edge` model over a `cosmos3_edge_text` one): its text model read
///    as `cosmos3_edge` reads Cosmos3-Edge's (an MLP of relu(x)^2 with no gate, its M-RoPE the plain rotary at a text token's one position), under
///    transformers' names (`q_proj`, `k_proj`, `v_proj`, `o_proj`; `mlp.fc1`, `mlp.fc2`: `names::part::FC_MLP`);
///  - Alpamayo 2 Super's is Qwen3-VL's (`vlm_config` a `qwen3_vl` model over a `qwen3_vl_text` one): Qwen3's layers as `llama` reads them, with their q and
///    k norms, its M-RoPE (interleaved sections) the plain rotary at a text token's one position. Its vision tower's deepstack rows are added to the
///    text's hidden states at an image's tokens after the first layers.
/// Edge's vision tower and its projector are Cosmos3-Edge's (`cosmos_tower`, under `vlm.model`), Super's vision tower Qwen3-VL's (`vl_tower_at`, under
/// `vlm.model.visual`). Left unread, by name: the action expert (`expert_config`: a flow-matching trajectory decoder of its own
/// layers, `enable_expert`, `cotrain_*`), with the trajectory tokens' tokenizers and ids (`traj_ids`, `*_traj_tokenizer_cfg`, `*_vocab_size`,
/// `tokens_per_*`), the processor's frames and pixels and training's loss weights. Super's trajectory tokens (`traj_vocab_size` ids from the lower of
/// `traj_ids`'s `history_id0` and `future_id0`) are a prompt's alone: vLLM's reader masks their logits so that a reply never samples one, and so does
/// the description (`Head::masked`); a config that gives no such ids masks nothing, as that reader. Edge's are left as the model makes them: no reader
/// of it says which it masks.
///  - Alpamayo 2 Edge for Robotics (`alpamayo2_edge_robotics`) is Edge's vision-language model (its text model read as Edge's, under the same names) beside
///    a navigation policy's action expert: `expert_config` (a `cosmos3_edge_text` model of its own), the waypoints' horizon, statistics and embodiments
///    (`action_*`, `pose_history_horizon`, `embodiment_names`), the flow's steps (`num_inference_steps`) and the processor's `model_max_length`, all the
///    expert's or the processor's and left unread. Its vocabulary holds no trajectory tokens (`traj_ids` unsaid), so nothing is masked.
fn alpamayo2(c: &ModelConfig) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    let edge = top != "alpamayo2_super";
    let (vlm_type, text_type) = if edge { ("cosmos3_edge", "cosmos3_edge_text") } else { ("qwen3_vl", "qwen3_vl_text") };
    let vlm = c.top.get("vlm_config").and_then(Value::as_object).ok_or_else(|| Error(format!("{top}: no vlm_config")))?;
    let vt = vlm.get("model_type").and_then(Value::as_str).unwrap_or("");
    if !c.nested || vt != vlm_type || mt != text_type {
        return err(format!(
            "{top}: a vision-language model {vt:?} over a text model {mt:?}, where its vlm_config is a {vlm_type} model over a {text_type} one"
        ));
    }
    const EXPERT: [&str; 6] = ["expert_config", "enable_expert", "cotrain_expert_vlm", "cotrain_detach_expert_kv", "loss_weights", "enable_thinking"];
    const TRAJ: [&str; 11] = [
        "traj_ids",
        "traj_vocab_size",
        "history_vocab_size",
        "future_vocab_size",
        "hist_traj_tokenizer_cfg",
        "future_traj_tokenizer_cfg",
        "tokens_per_history_traj",
        "tokens_per_future_traj",
        "token_layout",
        "frame_label",
        "include_camera_ids",
    ];
    const FRAMES: [&str; 9] = [
        "max_pixels",
        "min_pixels",
        "video_max_pixels",
        "video_min_pixels",
        "video_pixels_per_frame",
        "encode_as_video",
        "padding_side",
        "vlm_class",
        "vlm_name_or_path",
    ];
    const ROBOTICS: [&str; 8] = [
        "action_horizon",
        "action_interval_s",
        "action_mean",
        "action_std",
        "embodiment_names",
        "pose_history_horizon",
        "num_inference_steps",
        "model_max_length",
    ];
    let robotics = if top == "alpamayo2_edge_robotics" { &ROBOTICS[..] } else { &[] };
    let known: Vec<&str> = ["vlm_config"].into_iter().chain(EXPERT).chain(TRAJ).chain(FRAMES).chain(robotics.iter().copied()).collect();
    top_keys(&c.top, top, &known)?;
    top_keys(vlm, &format!("{top}: vlm_config"), &["text_config", "vision_config", "projector_hidden_size", "tie_word_embeddings"])?;
    let tied_top = vlm.get("tie_word_embeddings").and_then(Value::as_bool);
    if edge {
        return cosmos3_edge_text(&c.text, mt, tied_top, &names::ALPAMAYO, c.prefix(), (part::ATTN, part::FC_MLP));
    }
    let mut out = llama_in(&c.text, c.prefix(), mt, tied_top, &names::ALPAMAYO)?;
    let id = |key: &str| c.top.get("traj_ids").and_then(|t| t.get(key)).and_then(Value::as_u64);
    if let (Some(h), Some(f)) = (id("history_id0"), id("future_id0")) {
        let size = c.top.get("traj_vocab_size").and_then(Value::as_u64).ok_or_else(|| Error(format!("{top}: traj_ids with no traj_vocab_size")))?;
        let (from, to) = (h.min(f), h.min(f) + size);
        if size == 0 || to > out.desc.vocab as u64 {
            return err(format!("{top}: {size} trajectory tokens from id {from}, in a vocabulary of {}", out.desc.vocab));
        }
        out.desc.head.masked = Some((from as u32, to as u32));
    }
    Ok(out)
}

/// North (the wrapper `cohere_compass`, CohereCompassForConditionalGeneration: Cohere's vision-language model), its text model alone (`cohere_compass_text`),
/// as transformers' `CohereCompassTextModel` and vLLM's `cohere_compass.py` read it:
///  - Cohere2's layers, each a parallel block (`Residual::Parallel`): one LayerNorm of `layer_norm_eps` (unsaid: 1e-5) times its weight with no bias, the
///    attention and the gated MLP (`intermediate_size`, `hidden_act`) both on its output, both added to the residual; the final norm the same LayerNorm;
///  - `num_attention_heads` query heads over `num_key_value_heads` (unsaid: as many) of hidden / heads (the class's width, whatever `head_dim` says: one that
///    says another is refused), no biases (`attention_bias` false), no q or k norm, the scores scaled by 1 / sqrt(head width);
///  - `layer_types` (unsaid: every layer full) says a layer "sliding_attention", seeing `sliding_window` positions with its own (the two readers' mask), or
///    "full_attention"; the rotary is the layer type's own, `rope_parameters` keyed by the type: an object of `rope_type` "default", `rope_theta`, over the
///    whole head, its pairs (i, i + head / 2) (Qwen3-VL's `rotate_half`; `is_neox_style` true), M-RoPE of sections `mrope_section` (unsaid: [24, 20, 20],
///    the class's) interleaved; null: no positions (NoPE). A text token's three positions are one, at which M-RoPE is the plain rotary. A `rope_theta` or a
///    `rope_type` beside the types' entries is the release's dangling key, which transformers drops and vLLM never reads;
///  - the logits times `logit_scale` (unsaid: 1); the head the embedding unless `tie_word_embeddings` says not (true as released).
/// `score_shift_a` and `score_shift_b` must be null: no reader reads them. `pooling` is the sequence classifier's choice of rows (bos, eos, mean), nothing of
/// the language model: not read. The vision tower (`vision_config`) is Qwen3-VL's (`vl_tower`: the Qwen-VL tower kind, `kinds::VisionDesc`, its
/// patch product, position table, blocks and merger under `model.visual`), with its deepstack mergers: the merger's rows are the image's tokens'
/// embeddings (`image_token_id`, written as the release's chat template writes an image part), and merger k's, reading the rows after the tower's
/// block `deepstack_visual_indexes[k]` (8, 16 and 24 as released), are added to the residual at the image's tokens after the text model's layer k
/// (transformers' and vLLM's `_deepstack_process` after layers 0, 1 and 2). An image's tokens take M-RoPE positions (`vision::positions`): the
/// sliding layers turn by them, the full ones by none. `fusion_config` (`patch_embeddings`) is read by no reader of the family; video is not read.
fn cohere_compass(c: &ModelConfig) -> Result<Described> {
    let (top, mt, tc, prefix) = (c.model_type.as_str(), c.text_type.as_str(), &c.text, c.prefix());
    if !c.nested || mt != "cohere_compass_text" {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is a cohere_compass_text model"));
    }
    top_keys(&c.top, top, &["text_config", "vision_config", "fusion_config", "tie_word_embeddings"])?;
    let k = Keys::new(tc, mt);
    let (d, layers, vocab) = (k.usize("hidden_size")?, k.usize("num_hidden_layers")?, k.usize("vocab_size")?);
    let tied = k.bool("tie_word_embeddings", c.top.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(true))?;
    let norm = Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps: k.opt_f64("layer_norm_eps")?.unwrap_or(1e-5) as f32, rounding: Rounding::F32 };
    let heads = k.usize("num_attention_heads")?;
    let kv = k.opt_usize("num_key_value_heads")?.unwrap_or(heads);
    // (the class sets its head width to hidden_size / num_attention_heads whatever the config says, and vLLM reads the class's: a config that says another is
    // refused)
    let hd = d / heads.max(1);
    if let Some(h) = k.opt_usize("head_dim")?.filter(|&h| h != hd) {
        return err(format!("{mt}: head_dim {h}, where the family's readers take hidden_size / num_attention_heads = {hd}"));
    }
    if heads == 0 || kv == 0 || hd == 0 || heads % kv != 0 || hd * heads != d {
        return err(format!("{mt}: {heads} heads of {hd} over {kv} key heads (num_attention_heads, num_key_value_heads) are not whole heads a key head"));
    }
    k.expect("attention_bias", &Value::Bool(false))?;
    for key in ["score_shift_a", "score_shift_b"] {
        if let Some(v) = k.raw(key) {
            return err(format!("{mt}: {key} = {v}, which no reader of the family reads (null as released)"));
        }
    }
    k.raw("pooling");
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let inter = k.usize("intermediate_size")?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let window = k.opt_usize("sliding_window")?.unwrap_or(4096);
    let types: Vec<String> = match k.raw("layer_types") {
        None => vec!["full_attention".to_string(); layers],
        Some(_) => per_layer(&k, "layer_types", layers)?.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect(),
    };
    if let Some((l, t)) = types.iter().enumerate().find(|(_, t)| !matches!(t.as_str(), "sliding_attention" | "full_attention")) {
        return err(format!("{mt}: layer_types[{l}] = {t:?} is not supported (full_attention or sliding_attention)"));
    }
    // (the rotary of each layer type: its entry's, or none where the entry is null)
    let params = match k.raw("rope_parameters") {
        Some(Value::Object(o)) => o.clone(),
        None => Map::new(),
        Some(v) => return err(format!("{mt}: rope_parameters = {v} is not an object")),
    };
    if let Some(key) = params.keys().find(|key| !matches!(key.as_str(), "sliding_attention" | "full_attention" | "rope_theta" | "rope_type")) {
        return err(format!("{mt}: rope_parameters names {key}, where an entry is a layer type's"));
    }
    let mut ropes: BTreeMap<String, Option<Rope>> = BTreeMap::new();
    for t in types.iter().collect::<BTreeSet<_>>() {
        let r = match params.get(t.as_str()) {
            Some(Value::Null) => None,
            Some(Value::Object(o)) => {
                if o.get("rope_type").and_then(Value::as_str).unwrap_or("default") != "default" || o.contains_key("partial_rotary_factor") {
                    return err(format!(
                        "{mt}: rope_parameters.{t} {}: the release's rotary is rope_type default over the whole head",
                        Value::Object(o.clone())
                    ));
                }
                let r = rope(o, hd, max_pos, &format!("{mt} rope_parameters.{t}"))?;
                Some(Rope { mrope: r.mrope.or(Some([24, 20, 20])), ..r })
            }
            _ => return err(format!("{mt}: rope_parameters has no entry for the layer type {t}, which both readers look up")),
        };
        if let Some(Some([a, b, w])) = r.as_ref().map(|r| r.mrope) {
            if a + b + w != hd / 2 {
                return err(format!(
                    "{mt}: mrope_section [{a}, {b}, {w}] of the {t} layers: three sections summing to head_dim / 2 = {} are the release's",
                    hd / 2
                ));
            }
        }
        ropes.insert(t.clone(), r);
    }
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for (l, t) in types.iter().enumerate() {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: (t == "sliding_attention").then_some(window),
            sinks: false,
            rope: ropes[t].clone(),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let ar = names::roles(part::ATTN, &p, 0, |r| !r.ends_with("_bias") && !matches!(r, "q_norm" | "k_norm"));
        let fr = names::roles(part::MLP_BODY, &p, 0, all);
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(&mut shapes, &ar, &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kvw, d]), ("v", vec![kvw, d]), ("o", vec![d, q])]);
        shape_roles(&mut shapes, &fr, &[("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
        blocks.push(Block { norm_in: norm, body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Parallel });
        roles.push(ar);
        blocks.push(Block { norm_in: Norm::identity(), body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: None, residual: Residual::Add });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: norm,
        head: Head {
            tied,
            softcap: None,
            scale: k.opt_f64("logit_scale")?.unwrap_or(1.0) as f32,
            collapse: Collapse::None,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: ropes.values().flatten().next().cloned(),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    // (the tower, with its deepstack mergers)
    vl_tower(out, c, VlForm::Deep(NORTH_IMAGE_PLACE))
}

/// An image's place in North's text, as the release's chat template writes an image part.
pub const NORTH_IMAGE_PLACE: &str = "<|VISION_START|><|IMAGE_PAD|><|VISION_END|>";

/// MiniMax M3 (the wrapper `minimax_m3_vl`, MiniMaxM3SparseForConditionalGeneration, whose `text_config` names no model type of its own): a pre-norm decoder
/// of one grouped-query attention and, a layer, a dense gated MLP or a mixture of experts, read as the release's own serving code reads its config (SGLang's
/// `minimax_m3.py`, of which the release's `configuration_minimax_m3_vl.py` says it is the mirror) and held to transformers' `minimax_m3_vl` and llama.cpp's
/// `minimax-m3.cpp` where those say the same thing in other keys.
///  - `use_gemma_norm`: every norm of the model (a layer's two, the last one, the q and k norms and the indexer's) is the RMS norm times (1 + weight)
///    (`NormWeight::PlusOne`); false or unsaid, times the weight;
///  - `num_attention_heads` query heads over `num_key_value_heads` of `head_dim` (unsaid: hidden / heads), no biases, the scores scaled by 1 / sqrt(head_dim);
///    `qk_norm_type` "per_head" norms each query and key head with one weight of `head_dim` (the other types, one vector a layer and a weight a head, are
///    not described; `use_qk_norm` is read by no code and must not say false); `attention_output_gate` is read by no code and must be false;
///  - the rotary: plain, base `rope_theta` (unsaid: 10,000 in SGLang, 5,000,000 in transformers' class; SGLang's is taken), on the first `rotary_dim`
///    channels of a head (unsaid: the whole head), paired (i, i + rotary_dim / 2); `partial_rotary_factor`, which transformers reads in its place, must say
///    the same span;
///  - `sparse_attention_config`: `sparse_attention_freq` says a layer 1 (sparse) or 0; a sparse layer has the block-max indexer (`IndexForm::Max`):
///    `sparse_num_index_heads` queries of `sparse_index_dim` and one key a token, normed as the attention's and rotated by its rotary; blocks of
///    `sparse_block_size` positions; `sparse_score_type` "max" scores a block by its best key ("lse", the log of the sum of the exponentials, is not
///    described); `sparse_local_block` blocks ending at the query's own are always kept, among the `sparse_topk_blocks` kept; `sparse_init_block` first
///    blocks of the sequence always kept: only 0; an index head chooses for one KV head, so the two counts must be equal (SGLang joins the choices of
///    several index heads a KV head, which no release has); `sparse_disable_index_value` 1 says the indexer has no values of its own: 0 (an
///    `index_v_proj` and an `index_o_proj` whose product is added to the attention's output) is not described; `use_sparse_attention` is read by no code;
///  - `hidden_act` "swigluoai" with `swiglu_alpha` and `swiglu_limit`: min(g, l) sigmoid(alpha min(g, l)) (clamp(u, -l, l) + 1) in the dense MLPs, the
///    experts and the shared expert alike (`Act::SwigluOai`, `Clamp::Gate`);
///  - `moe_layer_freq` says a layer 0 (a dense MLP of `dense_intermediate_size`) or not 0 (unsaid: every layer): `num_local_experts` of
///    `intermediate_size`, the sigmoid of the router's logits (`scoring_func`), with `use_routing_bias` a choice bias `e_score_correction_bias`, the best
///    `num_experts_per_tok` kept and divided by their sum, the experts' sum times `routed_scaling_factor`; with `n_shared_experts` a shared expert of
///    `intermediate_size` x `n_shared_experts` added unscaled (transformers sizes it by `shared_intermediate_size`, which must say the same; it and vLLM
///    build one whatever the count says, vLLM of `intermediate_size`: at the releases' one shared expert of that width the four agree).
/// Stored formats (`quantization_config`, `minimax_quant`): the attention's and the indexer's products, the dense MLPs and the shared expert FP8 with a
/// scale a run of 32 (`X.weight_scale_inv`); the routed experts NVFP4, `X.weight_packed` the codes, `X.weight_scale` their runs' scales and, the scales' own
/// scale, `X.weight_global_scale`; the routers fp32, the norms, the embedding and the head bf16. The CPU reference reads both formats by the
/// tensors the description names (`Described::stored`, `formats::Stored`: the block [1, 32] from the scales' shape, `formats::nvfp4`); the dense
/// lowering hands them to its loader (`ModelDesc::stored`), which dequantises each to bf16 as it reads it, and the block of experts takes the release's
/// fp32 routers rounded to bf16 (`experts::router_bf16`, as the release's serving code holds them by default). No GPU has run a release. The blocks
/// are not square, so `fp8_block` says none.
/// The vision tower, its projector and the patch merger (`vision_config` and the wrapper's keys of the image's path) are `minimax_tower`'s. Left unread:
/// the release's draft model, which is a checkpoint of its own beside this one (`dspark/`).
fn minimax_m3(c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    let (mt, tc) = (c.model_type.as_str(), &c.text);
    const IMAGE: [&str; 11] = [
        "vision_config",
        "img_token_compression_config",
        "image_grid_pinpoints",
        "image_seq_length",
        "multimodal_projector_bias",
        "process_image_mode",
        "projector_hidden_act",
        "projector_hidden_size",
        "vision_feature_layer",
        "vision_feature_select_strategy",
        "num_reward_heads",
    ];
    top_keys(&c.top, mt, &[&["text_config", "quantization_config", "tie_word_embeddings"][..], &IMAGE[..]].concat())?;
    // (a key no code of the release reads; only what the release says of it is taken)
    if let Some(v) = c.top.get("num_reward_heads").filter(|v| !v.is_null() && v.as_u64() != Some(0)) {
        return err(format!("{mt}: num_reward_heads = {v} is not supported (only 0)"));
    }
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, c.top.get("tie_word_embeddings").and_then(Value::as_bool))?;
    let n = if k.bool("use_gemma_norm", false)? { Norm::rms_plus_one(eps) } else { Norm::rms(eps) };
    // the attention
    let (heads, kv) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?);
    let hd = k.opt_usize("head_dim")?.unwrap_or(d / heads.max(1));
    if heads == 0 || kv == 0 || hd == 0 || heads % kv != 0 {
        return err(format!(
            "{mt}: {heads} heads of {hd} over {kv} key heads (num_attention_heads, head_dim, num_key_value_heads) are not whole heads a key head"
        ));
    }
    k.expect("use_qk_norm", &Value::Bool(true))?;
    match k.str("qk_norm_type")? {
        Some("per_head") => {}
        None => return err(format!("{mt}: no qk_norm_type: the release's code then norms a layer's heads as one vector (per_layer), which is not described")),
        Some(o) => return err(format!("{mt}: qk_norm_type {o} is not supported (only per_head: a norm a head, one weight of the head's width)")),
    }
    k.expect("attention_output_gate", &Value::Bool(false))?;
    for key in ["rope_scaling", "rope_parameters"] {
        k.expect(key, &Value::Null)?;
    }
    let theta = k.opt_f64("rope_theta")?.unwrap_or(10_000.0);
    let rdim = k.opt_usize("rotary_dim")?.unwrap_or(hd);
    if rdim == 0 || rdim % 2 != 0 || rdim > hd {
        return err(format!("{mt}: rotary_dim = {rdim} is not an even span of a head of {hd}"));
    }
    if let Some(p) = k.opt_f64("partial_rotary_factor")?.filter(|p| (hd as f64 * p) as usize != rdim) {
        return err(format!("{mt}: partial_rotary_factor = {p} of a head of {hd}, where rotary_dim rotates {rdim} channels: the two must say the same span"));
    }
    let rp = Rope::plain(theta, rdim);
    // the sparse attention: which layers, and their indexer
    let (indexed, indexer) = match k.raw("sparse_attention_config") {
        None => (vec![false; layers], None),
        Some(Value::Object(o)) => {
            let s = Keys::new(o, &format!("{mt}: sparse_attention_config"));
            s.expect("use_sparse_attention", &Value::Bool(true))?;
            let flags = |key: &str| -> Result<Vec<bool>> {
                per_layer(&s, key, layers)?
                    .iter()
                    .enumerate()
                    .map(|(l, v)| v.as_u64().map(|x| x != 0).ok_or_else(|| Error(format!("{}: {key}[{l}] = {v} is not 0 or 1", s.what))))
                    .collect()
            };
            let indexed = flags("sparse_attention_freq")?;
            let (ih, idim) = (s.usize("sparse_num_index_heads")?, s.usize("sparse_index_dim")?);
            let (keep, block, local) = (s.usize("sparse_topk_blocks")?, s.usize("sparse_block_size")?, s.usize("sparse_local_block")?);
            match s.str("sparse_score_type")? {
                None | Some("max") => {}
                Some(o) => return err(format!("{}: sparse_score_type {o} is not supported (only max: a block's best key)", s.what)),
            }
            if let Some(i) = s.raw("sparse_init_block").filter(|v| v.as_u64() != Some(0)) {
                return err(format!("{}: sparse_init_block = {i} is not supported (only 0: no block of the sequence's start is always kept)", s.what));
            }
            // (1: the indexer chooses and adds nothing; unsaid, the release's code gives a layer the indexer's own values and output product)
            let chooses = match s.raw("sparse_disable_index_value") {
                None => vec![false; layers],
                Some(_) => flags("sparse_disable_index_value")?,
            };
            if let Some(l) = (0..layers).find(|&l| indexed[l] && !chooses[l]) {
                return err(format!(
                    "{}: sparse_disable_index_value does not say 1 for the sparse layer {l}: an indexer with values of its own (index_v_proj, index_o_proj) is not described",
                    s.what
                ));
            }
            if ih != kv {
                return err(format!(
                    "{}: sparse_num_index_heads = {ih} for {kv} key heads is not supported: an index head chooses the blocks of one key head",
                    s.what
                ));
            }
            if idim == 0 || block == 0 || keep == 0 || local > keep || rdim > idim {
                return err(format!(
                    "{}: an indexer of heads of {idim} keeping {keep} blocks of {block}, {local} of them the query's own and the ones before it, under a rotary of {rdim}",
                    s.what
                ));
            }
            s.finish()?;
            let form = IndexForm::Max { norm: n, local };
            (
                indexed,
                Some(Indexer {
                    heads: ih,
                    head_dim: idim,
                    top_k: keep * block,
                    block,
                    shared: false,
                    form,
                    rope: 0,
                    rope_style: None,
                    q_in: None,
                    pos_scale: false,
                    rope_tail: false,
                    key_eps_other: None,
                }),
            )
        }
        Some(v) => return err(format!("{mt}: sparse_attention_config = {v} is not an object")),
    };
    // the feed-forward
    match k.str("hidden_act")? {
        Some("swigluoai") => {}
        o => return err(format!("{mt}: hidden_act {o:?} is not supported (only swigluoai, with swiglu_alpha and swiglu_limit)")),
    }
    let (alpha, limit) = (k.f64("swiglu_alpha")? as f32, k.f64("swiglu_limit")? as f32);
    if !(alpha.is_finite() && limit.is_finite() && alpha > 0.0 && limit > 0.0) {
        return err(format!("{mt}: swiglu_alpha = {alpha} and swiglu_limit = {limit} are not a sigmoid's gain and a limit"));
    }
    let mlp = Mlp {
        act: Act::SwigluOai { alpha },
        gated: true,
        bias: false,
        clamp: Some(Clamp::Gate(limit)),
        scales: None,
        norm: None,
        out_scale: false,
        conv: None,
    };
    let sparse: Vec<bool> = match k.raw("moe_layer_freq") {
        None => vec![true; layers],
        Some(_) => per_layer(&k, "moe_layer_freq", layers)?
            .iter()
            .enumerate()
            .map(|(l, v)| v.as_u64().map(|x| x != 0).ok_or_else(|| Error(format!("{mt}: moe_layer_freq[{l}] = {v} is not a count"))))
            .collect::<Result<_>>()?,
    };
    let (any_sparse, any_dense) = (sparse.iter().any(|s| *s), sparse.iter().any(|s| !*s));
    let count = |key: &str, used: bool| -> Result<usize> {
        match k.opt_usize(key)? {
            Some(x) if x > 0 || !used => Ok(x),
            None if !used => Ok(0),
            _ => err(format!("{mt}: no {key}")),
        }
    };
    let dense_inter = count("dense_intermediate_size", any_dense)?;
    let (inter, ne, top_k) = (count("intermediate_size", any_sparse)?, count("num_local_experts", any_sparse)?, count("num_experts_per_tok", any_sparse)?);
    if top_k > ne {
        return err(format!("{mt}: num_experts_per_tok = {top_k} of {ne} experts"));
    }
    k.expect("scoring_func", &Value::from("sigmoid"))?;
    let scale = k.opt_f64("routed_scaling_factor")?.unwrap_or(1.0) as f32;
    let n_shared = k.opt_usize("n_shared_experts")?.unwrap_or(0);
    let shared_inter = inter * n_shared;
    if let Some(s) = k.opt_usize("shared_intermediate_size")?.filter(|s| any_sparse && n_shared > 0 && *s != shared_inter) {
        return err(format!(
            "{mt}: shared_intermediate_size = {s}, where {n_shared} shared experts of intermediate_size {inter} are {shared_inter} wide: the references size it by one and by the other"
        ));
    }
    let bias = k.bool("use_routing_bias", false)?;
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias,
            groups: None,
            top_k,
            renorm: true,
            scale,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: mlp,
        shared: (n_shared > 0).then_some(mlp),
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    k.raw("quantization_config");
    let quant = c.top.get("quantization_config").or(tc.get("quantization_config")).map(|q| minimax_quant(q, mt)).transpose()?;
    let (ih, idim) = indexer.as_ref().map_or((0, 0), |x| (x.heads, x.head_dim));
    let (mut shapes, mut scales) = (BTreeMap::new(), BTreeMap::new());
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    for l in 0..layers {
        let p = names::MINIMAX.layer("", l);
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: Some(rp.clone()),
            q_norm: Some(n),
            k_norm: Some(n),
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: indexer.clone().filter(|_| indexed[l]),
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let ar = names::roles(part::MINIMAX_ATTN, &p, 0, |r| indexed[l] || !r.starts_with("index_"));
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![heads * hd, d]),
                ("k", vec![kv * hd, d]),
                ("v", vec![kv * hd, d]),
                ("o", vec![d, heads * hd]),
                ("q_norm", vec![hd]),
                ("k_norm", vec![hd]),
                ("index_q", vec![ih * idim, d]),
                ("index_k", vec![idim, d]),
                ("index_q_norm", vec![idim]),
                ("index_k_norm", vec![idim]),
            ],
        );
        let (fr, body) = if sparse[l] {
            let mut fr = names::roles(part::MINIMAX_MOE, &p, ne, |r| (bias || r != "choice_bias") && (n_shared > 0 || !r.starts_with("shared_")));
            // (NVFP4 experts as released: each matrix its codes, `.weight_packed`, their runs' scales, and the scales' own scale)
            for (_, src) in fr.iter_mut().filter(|(role, _)| quant.is_some() && role.starts_with("experts_")) {
                if let Source::Experts(e) = src {
                    for w in e.iter_mut().flatten() {
                        let at = w.strip_suffix(".weight").unwrap_or(w).to_string();
                        w.push_str("_packed");
                        scales.insert(w.clone(), format!("{at}.weight_scale"));
                        scales.insert(format!("{at}.weight_scale"), format!("{at}.weight_global_scale"));
                    }
                }
            }
            // (an expert's matrices at their rows and columns: its codes as released are two to a byte)
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("norm_in", vec![d]),
                    ("router", vec![ne, d]),
                    ("choice_bias", vec![ne]),
                    ("experts_gate_up", vec![inter, d]),
                    ("experts_down", vec![d, inter]),
                    ("shared_gate", vec![shared_inter, d]),
                    ("shared_up", vec![shared_inter, d]),
                    ("shared_down", vec![d, shared_inter]),
                ],
            );
            (fr, Ffn::Moe(moe.clone()))
        } else {
            let fr = names::roles(part::MLP, &p, 0, all);
            shape_roles(
                &mut shapes,
                &fr,
                &[("norm_in", vec![d]), ("gate", vec![dense_inter, d]), ("up", vec![dense_inter, d]), ("down", vec![d, dense_inter])],
            );
            (fr, Ffn::Mlp(mlp))
        };
        // (the stored formats: a product whose module the quantization_config does not leave out is FP8, its scales a run of 32 beside it)
        const FP8: [&str; 12] = ["q", "k", "v", "o", "index_q", "index_k", "gate", "up", "down", "shared_gate", "shared_up", "shared_down"];
        for (role, src) in ar.iter().chain(&fr) {
            if let (true, Source::Tensor(w), Some(q)) = (FP8.contains(&role.as_str()), src, &quant) {
                if !q.leaves(w) {
                    // (the scale's name: `X.weight_scale_inv` as released; a newer export of the same format names the same tensor
                    // `X.weight_scale` (SGLang's loader takes either as the one parameter). Under both names it is what a code is multiplied
                    // by, a byte's 2^(b - 127): the name a checkpoint holds is the one read, the released one where it holds neither or both)
                    let (inv, plain) = (format!("{w}_scale_inv"), format!("{w}_scale"));
                    let renamed = have.is_some_and(|h| !h.contains(&inv) && h.contains(&plain));
                    scales.insert(w.clone(), if renamed { plain } else { inv });
                }
            }
        }
        let block = |body: Body| Block { norm_in: n, body, norm_out: None, residual: Residual::Add };
        blocks.extend([block(Body::Mixer(Mixer::Attention(a))), block(Body::Ffn(body))]);
        roles.extend([ar, fr]);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rp),
    };
    let mut out = finish(&k, desc, &names::MINIMAX, "", roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    (out.shapes, out.scales) = (shapes, scales);
    Ok(out)
}

/// The head width of the Qwen3.5 layout's config classes (`head_dim`), and the fraction of it the Qwen3.5 classes rotate where a config gives no `partial_rotary_factor`.
pub(crate) const QWEN35_HEAD: usize = 256;
pub(crate) const QWEN35_PARTIAL: f64 = 0.25;

fn qwen35(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, have: Option<&BTreeSet<String>>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    // (the defaults of a key a config leaves out are transformers' `Qwen3_5TextConfig` and `Qwen3_5MoeTextConfig`: heads of 256, the rotary on a quarter of them)
    let (heads, kv, hd) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?, k.opt_usize("head_dim")?.unwrap_or(QWEN35_HEAD));
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let rp = standard_rope_of(&k, hd, max_pos, Some(QWEN35_PARTIAL))?;
    // (the routed experts' stored form, which the config does not say: each expert's matrices a tensor, unless the checkpoint holds the layer's experts stacked)
    let first = names::HF.layer(prefix, 0);
    let stacked = have.is_some_and(|h| {
        names::roles(part::QWEN_MOE_STACKED, &first, 0, |r| r == "experts_gate_up").iter().all(|(_, s)| s.names().iter().all(|n| h.contains(n)))
    });
    k.expect("attention_bias", &Value::Bool(false))?;
    let gate = k.bool("attn_output_gate", true)?;
    let lin_gate = act(k.str("output_gate_type")?.unwrap_or("swish"))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    k.expect("mamba_ssm_dtype", &Value::from("float32"))?;
    let interval = k.opt_usize("full_attention_interval")?.unwrap_or(4);
    // (a config without `layer_types` has transformers': a full attention at every interval-th layer, the others linear)
    let types: Vec<String> = match k.raw("layer_types").and_then(|v| v.as_array()) {
        Some(a) => a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect(),
        None if interval == 0 => return err(format!("{mt}: full_attention_interval 0 and no layer_types")),
        None => (0..layers).map(|l| if (l + 1) % interval == 0 { "full_attention" } else { "linear_attention" }.to_string()).collect(),
    };
    if types.len() != layers {
        return err(format!("{mt}: {} layer_types for {layers} layers", types.len()));
    }
    let lin = Linear {
        kind: LinearKind::GatedDeltaNet,
        k_heads: k.usize("linear_num_key_heads")?,
        v_heads: k.usize("linear_num_value_heads")?,
        k_dim: k.usize("linear_key_head_dim")?,
        v_dim: k.usize("linear_value_head_dim")?,
        conv: k.usize("linear_conv_kernel_dim")?,
        decay: Decay::Softplus,
        gate_act: lin_gate,
        norm_eps: eps,
        state_f32: true,
        rounding: LinearRounding::Stored,
    };
    let mut dense_inter = None;
    let (mut moe_inter, mut shared_inter) = (0, 0);
    // (the Qwen3.5 layout's mixture of experts is its `moe` model types': 256 experts, 8 a token, 512 wide and a gated shared expert of 512, where a config says nothing)
    let moe = if k.raw("num_experts").is_some() || mt.starts_with("qwen3_5_moe") {
        let ne = k.opt_usize("num_experts")?.unwrap_or(256);
        moe_inter = k.opt_usize("moe_intermediate_size")?.unwrap_or(512);
        shared_inter = k.opt_usize("shared_expert_intermediate_size")?.unwrap_or(512);
        let shared = shared_inter > 0;
        Some(Moe {
            router: Router {
                score: RouterScore::Softmax,
                logit_scale: 1.0,
                bias: false,
                groups: None,
                top_k: k.opt_usize("num_experts_per_tok")?.unwrap_or(8),
                renorm: k.bool("norm_topk_prob", true)?,
                scale: 1.0,
                hash: false,
                routers: 1,
                expert_scale: false,
                bias_on_logits: false,
                groups_zero: false,
                learned_scale: false,
                rounded: false,
                capacity: None,
            },
            experts: ne,
            expert: gated(act),
            shared: shared.then(|| gated(act)),
            shared_gate: shared,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        })
    } else {
        dense_inter = Some(k.usize("intermediate_size")?);
        None
    };
    k.expect("mlp_only_layers", &Value::Array(Vec::new()))?;
    let mtp_layers = k.opt_usize("mtp_num_hidden_layers")?.unwrap_or(0);
    let own_embeddings = k.bool("mtp_use_dedicated_embeddings", false)?;
    // Intern-S2-Mobius (`interns2_mobius_text`): the layout with its routers and routed experts in `num_blocks` banks beside the layers, layer l
    // reading bank l mod `num_blocks`, and each layer's own gated shared expert; with `layer_scale`, each part's output times one plus a weight a
    // channel before its add. Its draft layer's experts (`mtp_num_experts`, `mtp_num_experts_per_tok`) are the draft layer's, left by name
    let s2 = mt == "interns2_mobius_text";
    let banks = if s2 { Some(k.usize("num_blocks")?) } else { None };
    let scaled = s2 && k.bool("layer_scale", false)?;
    if s2 {
        k.opt_usize("mtp_num_experts")?;
        k.opt_usize("mtp_num_experts_per_tok")?;
        match (banks, &moe) {
            (Some(0), _) => return err(format!("{mt}: num_blocks 0")),
            (Some(n), _) if n > layers => return err(format!("{mt}: {n} banks of experts for {layers} layers")),
            (_, None) => return err(format!("{mt}: no experts, where every layer reads a bank of them")),
            (_, Some(m)) if m.shared.is_none() => return err(format!("{mt}: no shared expert, where every layer has its own")),
            _ => {}
        }
    }
    // (a part's output times one plus its scale: no norm, the weight added to one)
    let scale_out = scaled.then_some(Norm { kind: NormKind::Identity, weight: NormWeight::PlusOne, eps: 0.0, rounding: Rounding::F32 });
    let pn = Norm::rms_plus_one(eps);
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    // (the shapes of the tensors, as the heads and widths make them: a mixture of experts' each expert's, the router's and the gated shared expert's too)
    let mut shapes = std::collections::BTreeMap::new();
    let (kh, vh, kd, vd) = (lin.k_heads, lin.v_heads, lin.k_dim, lin.v_dim);
    let qkv = 2 * kh * kd + vh * vd;
    // (a full-attention block's mixer, roles and shapes under the path `p`: the model's layers' and the draft head's)
    let full = |p: &str| {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: Some(rp.clone()),
            q_norm: Some(pn),
            k_norm: Some(pn),
            v_norm: None,
            gate: gate.then_some(OutGate { act: Act::Sigmoid, from: GateFrom::InQuery, norm: None }),
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let sh = vec![
            ("q", vec![heads * hd * if gate { 2 } else { 1 }, d]),
            ("k", vec![kv * hd, d]),
            ("v", vec![kv * hd, d]),
            ("o", vec![d, heads * hd]),
            ("q_norm", vec![hd]),
            ("k_norm", vec![hd]),
        ];
        (Mixer::Attention(a), names::roles(part::ATTN, p, 0, |r| !r.ends_with("_bias")), sh)
    };
    // (the shapes of a feed-forward's tensors, `stacked`: its routed experts one tensor a matrix of them all)
    let ffn_shapes = |stacked: bool| match (dense_inter, &moe) {
        (Some(inter), _) => vec![("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])],
        (None, Some(m)) => vec![
            ("norm_in", vec![d]),
            ("router", vec![m.experts, d]),
            // (a tensor an expert's matrix, or the stacked [experts, 2 inter, in] and [experts, out, inter])
            ("experts_gate_up", if stacked { vec![m.experts, 2 * moe_inter, d] } else { vec![moe_inter, d] }),
            ("experts_down", if stacked { vec![m.experts, d, moe_inter] } else { vec![d, moe_inter] }),
            ("shared_gate", vec![shared_inter, d]),
            ("shared_up", vec![shared_inter, d]),
            ("shared_down", vec![d, shared_inter]),
            ("shared_router", vec![1, d]),
            ("norm_out", vec![1, 1, d]),
        ],
        (None, None) => unreachable!("a dense width or experts"),
    };
    for (l, ty) in types.iter().enumerate() {
        let p = names::HF.layer(prefix, l);
        let (mixer, r, sh) = match ty.as_str() {
            "linear_attention" => (
                Mixer::Linear(lin.clone()),
                names::roles(part::QWEN_LINEAR, &p, 0, all),
                vec![
                    ("qkv", vec![qkv, d]),
                    ("gate", vec![vh * vd, d]),
                    ("beta", vec![vh, d]),
                    ("decay", vec![vh, d]),
                    ("conv", vec![qkv, 1, lin.conv]),
                    ("a_log", vec![vh]),
                    ("dt_bias", vec![vh]),
                    ("norm", vec![vd]),
                    ("o", vec![d, vh * vd]),
                ],
            ),
            "full_attention" => full(&p),
            other => return err(format!("{mt}: layer type {other} at layer {l}")),
        };
        let mut r = r;
        if scaled {
            r.extend(names::roles(part::S2_ATTN_SCALE, &p, 0, all));
        }
        blocks.push(Block { norm_in: pn, body: Body::Mixer(mixer), norm_out: scale_out, residual: Residual::Add });
        let f = match (&moe, banks) {
            (None, _) => {
                blocks.push(Block { norm_in: pn, body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: None, residual: Residual::Add });
                names::roles(part::MLP, &p, 0, all)
            }
            (Some(m), None) => {
                blocks.push(Block { norm_in: pn, body: Body::Ffn(Ffn::Moe(m.clone())), norm_out: None, residual: Residual::Add });
                names::roles(if stacked { part::QWEN_MOE_STACKED } else { part::QWEN_MOE }, &p, m.experts, |r| m.shared.is_some() || !r.starts_with("shared_"))
            }
            // (a bank is named once, by the first layer that reads it: its feed-forward block holds the bank's router and experts beside its own
            // shared expert, and the later layers of the bank read that block's)
            (Some(m), Some(n)) => {
                let own = l < n;
                let m = Moe { experts_from: (!own).then_some(2 * (l % n) + 1), ..m.clone() };
                blocks.push(Block { norm_in: pn, body: Body::Ffn(Ffn::Moe(m)), norm_out: scale_out, residual: Residual::Add });
                let mut f = names::roles(part::QWEN_MOE_STACKED, &p, 0, |r| r == "norm_in" || r.starts_with("shared_"));
                if own {
                    f.extend(names::roles(part::S2_BANK, &format!("{prefix}meta_mlp.{l}"), 0, all));
                }
                if scaled {
                    f.extend(names::roles(part::S2_FFN_SCALE, &p, 0, all));
                }
                f
            }
        };
        let stacked = stacked || banks.is_some();
        shape_roles(&mut shapes, &r, &[sh, vec![("norm_in", vec![d]), ("norm_out", vec![1, 1, d])]].concat());
        shape_roles(&mut shapes, &f, &ffn_shapes(stacked));
        roles.push(r);
        roles.push(f);
    }
    // the draft head (`MtpInput::Joined`): one full-attention layer under `mtp.layers.0`, its feed-forward the model's kind, the front's two norms (1 + w) as
    // every norm of the layout, `mtp.fc` their joined product, `mtp.norm` the head's final norm (vLLM's and SGLang's qwen3_5_mtp.py). A head of several layers
    // (each a draft step's), of embeddings of its own, or of a model whose layers share banks of experts is counted and left by name
    let described = mtp_layers == 1 && !own_embeddings && !s2;
    let (mut mtp, mut mtp_roles) = (Vec::new(), Vec::new());
    if described {
        let p = "mtp.layers.0";
        let (mixer, r, sh) = full(p);
        let (body, f) = match &moe {
            None => (Body::Ffn(Ffn::Mlp(gated(act))), names::roles(part::MLP, p, 0, all)),
            Some(m) => (
                Body::Ffn(Ffn::Moe(m.clone())),
                names::roles(if stacked { part::QWEN_MOE_STACKED } else { part::QWEN_MOE }, p, m.experts, |r| m.shared.is_some() || !r.starts_with("shared_")),
            ),
        };
        let own = names::roles(part::QWEN_MTP, "mtp", 0, all);
        shape_roles(&mut shapes, &r, &[sh, vec![("norm_in", vec![d])]].concat());
        shape_roles(&mut shapes, &f, &ffn_shapes(stacked));
        shape_roles(&mut shapes, &own, &[("eh_proj", vec![d, 2 * d]), ("norm_embed", vec![d]), ("norm_hidden", vec![d]), ("final_norm", vec![d])]);
        let block = |body| Block { norm_in: pn, body, norm_out: None, residual: Residual::Add };
        mtp.push(MtpHead {
            blocks: vec![block(Body::Mixer(mixer)), block(body)],
            norm_embed: pn,
            norm_hidden: pn,
            final_norm: pn,
            dspark: None,
            input: MtpInput::Joined,
        });
        mtp_roles.push((vec![r, f], own));
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: pn,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp,
        vision: None,
        rope: Some(rp),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, mtp_layers)?;
    for n in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        shapes.insert(n.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![d]);
    (out.shapes, out.mtp) = (shapes, mtp_roles);
    Ok(out)
}

/// The model types of MiniCPM-V's releases (openbmb's MiniCPM-V 4.6, `minicpmv4_6`; MiniCPM-V 4.7, `minicpmv4_7`; MiniCPM-OCR, `minicpm_ocr`): each a wrapper
/// over a text model of the Qwen3.5 layout.
pub const MINICPM_V: &[&str] = &["minicpmv4_6", "minicpmv4_7", "minicpm_ocr"];

/// MiniCPM-V (`MINICPM_V`), its text model alone. transformers' `MiniCPMV4_6Model`, `MiniCPMV4_7Model` and `MiniCPMOcrModel` build their language model
/// from `text_config` by its own type (`AutoModel`: the Qwen3.5 layout, `qwen3_5_text` dense or `qwen3_5_moe_text` with experts) and put the head beside
/// it (`lm_head`, tied as `tie_word_embeddings` says), so the text model is read as the Qwen3.5 layout's builder reads it, under `model.language_model.`
/// (`names::MINICPM`). A text token's three M-RoPE positions are its one position (the canvas positions, `mrope_mode`, are an image's tokens'), at which
/// M-RoPE is the plain rotary. MiniCPM-V 4.7's and MiniCPM-OCR's vision towers are read (`minicpm_v_tower`); MiniCPM-V 4.6's is left unread, by name:
/// the SigLIP vision tower with its window-attention merger after layer `insert_layer_id` and the merger into the text model's width (`vision_config`,
/// `image_size`, `downsample_mode`, `merge_kernel_size`, `merger_times`, `drop_vision_last_layer`); the image, slice and newline ids are the
/// processor's, `version` the release's number.
fn minicpm_v(c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    if !c.nested || !matches!(mt, "qwen3_5_text" | "qwen3_5_moe_text") {
        return err(format!("{top}: a text model of type {mt:?}, where its text_config is one of the Qwen3.5 layout (qwen3_5_text, qwen3_5_moe_text)"));
    }
    let tower = ["vision_config", "image_size", "insert_layer_id", "downsample_mode", "merge_kernel_size", "merger_times", "drop_vision_last_layer"];
    let ids = ["image_start_id", "image_end_id", "slice_start_id", "slice_end_id", "newline_id"];
    let known: Vec<&str> = ["text_config", "tie_word_embeddings", "mrope_mode", "version"].into_iter().chain(tower).chain(ids).collect();
    top_keys(&c.top, top, &known)?;
    let mut d = qwen35(&c.text, c.prefix(), mt, c.top.get("tie_word_embeddings").and_then(Value::as_bool), have)?;
    (d.convention, d.unread) = (names::MINICPM.name, names::MINICPM.unread());
    // (the text config counts a draft layer that no release holds: `names::MINICPM`)
    d.leave_heads();
    if matches!(top, "minicpmv4_7" | "minicpm_ocr") {
        return minicpm_v_tower(d, c);
    }
    Ok(d)
}

/// MiniCPM-V 4.7's and MiniCPM-OCR's vision tower and merger (`kinds::TowerDesc` of slices; transformers' modeling_minicpmv4_6.py, modeling_minicpmv4_7.py
/// and modular_minicpm_ocr.py, vLLM's minicpmv4_6.py and minicpmv4_7.py) added to its text model's description `d`: an image read as a thumbnail and
/// slices (`kinds::Slices`, the processor class's `scale_resolution` 448 and `max_slice_nums` 9); a SigLIP vision transformer over each crop (a patch
/// product with a bias, the learned row of the patch's bucketed place, `kinds::PatchEmbed::BiasBuckets`), its plain layers, in the "16x" mode
/// (`downsample_mode`; MiniCPM-V's class's default) with the window merge (`vit_merger`) after layer `insert_layer_id`, in the "4x" mode (MiniCPM-OCR's
/// class's default) with none, the window merge's tensors left by name; the tower's last norm and the merger (blocks of `merge_kernel_size`, a LayerNorm
/// of the block's row, two products with a GELU between) into the text's width. MiniCPM-V 4.7's image takes canvas M-RoPE positions (`mrope_mode`
/// "canvas") and its marks are the config's: where one is not said, `d` as it is; MiniCPM-OCR's (the 4.6 class's) takes its places in the sequence on
/// the text's plain rotary, its marks the config's where it says all of them, else the tokenizer's. Refused in words: a mode other than these two, a
/// merger of more than one round, a window or a block other than 2 x 2, a 4.7 text rotary that is not interleaved M-RoPE, an OCR text rotary with
/// M-RoPE sections, a mark that is not a token of the vocabulary. `d` as it is where the config says no vision tower.
fn minicpm_v_tower(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Projector, SliceMarks, Slices, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(Value::Object(v)) = top("vision_config") else { return Ok(d) };
    // (MiniCPM-V 4.7's class: canvas positions, the config's marks; the 4.6 class's, MiniCPM-OCR's: positions in the sequence, the tokenizer's marks
    // where the config does not say them)
    let canvas = c.model_type == "minicpmv4_7";
    // (an image's marks are the config's: where 4.7's does not say one, no image can be placed, and the text model is read alone)
    let marks = ["image_start_id", "image_end_id", "slice_start_id", "slice_end_id", "newline_id"];
    let said = marks.iter().all(|m| top(m).is_some());
    if top("image_token_id").is_none() || (canvas && !said) {
        return Ok(d);
    }
    let k = Keys::new(v, "vision_config");
    let _ = (k.raw("model_type"), k.raw("attention_dropout"), k.raw("insert_layer_id"));
    let (hidden, inter, n) =
        (k.opt_usize("hidden_size")?.unwrap_or(768), k.opt_usize("intermediate_size")?.unwrap_or(3072), k.opt_usize("num_hidden_layers")?.unwrap_or(12));
    let heads = k.opt_usize("num_attention_heads")?.unwrap_or(12);
    let (size, patch, channels) =
        (k.opt_usize("image_size")?.unwrap_or(224), k.opt_usize("patch_size")?.unwrap_or(16), k.opt_usize("num_channels")?.unwrap_or(3));
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-6) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu_pytorch_tanh"))?;
    // (a pair of twos where it is said)
    let two = |x: Option<&Value>| x.is_none_or(|x| x.as_array().is_some_and(|a| a.len() == 2 && a.iter().all(|v| v.as_u64() == Some(2))));
    if !two(k.raw("window_kernel_size")) {
        return err("vision_config: window_kernel_size other than [2, 2]: only windows of 2 x 2 are supported");
    }
    k.finish()?;
    if [hidden, inter, n, heads, size, patch, channels].contains(&0) || hidden % heads != 0 || size % patch != 0 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, a table of {size} pixels in patches of {patch}: not a tower of this kind"
        ));
    }
    // (the class's default: MiniCPM-OCR's "4x", MiniCPM-V's "16x")
    let window = match top("downsample_mode").map_or(Some(if c.model_type == "minicpm_ocr" { "4x" } else { "16x" }), Value::as_str) {
        Some("16x") => true,
        Some("4x") => false,
        m => return err(format!("downsample_mode {m:?}: only \"16x\" (the window merge) and \"4x\" (none) are supported")),
    };
    // (where the window merge goes: read in the "16x" mode alone, which runs it)
    let at = match top("insert_layer_id").map_or(Some(6), Value::as_u64) {
        Some(l) if (l as usize) < n || !window => l as usize,
        l => return err(format!("insert_layer_id {l:?}: the window merge goes after one of the tower's {n} layers")),
    };
    if !two(top("merge_kernel_size")) {
        return err("merge_kernel_size other than [2, 2]: only blocks of 2 x 2 are supported");
    }
    if top("merger_times").map_or(Some(1), Value::as_u64) != Some(1) {
        return err(format!("merger_times {:?}: only one round of the merger is supported", top("merger_times")));
    }
    let positions = if canvas {
        if top("mrope_mode").and_then(Value::as_str) != Some("canvas") {
            return err(format!("mrope_mode {:?}: only \"canvas\" positions are supported", top("mrope_mode")));
        }
        if !window {
            return err("downsample_mode \"4x\" beside canvas positions: only the \"16x\" mode's canvas (blocks of 4 x 4 patches a token) is supported");
        }
        let interleaved = ["rope_parameters", "rope_scaling"].iter().find_map(|r| c.text.get(*r)?.get("mrope_interleaved")?.as_bool()) == Some(true);
        if !d.desc.rope.as_ref().is_some_and(|r| r.mrope.is_some()) || !interleaved {
            return err(format!("text_config: a rotary of {:?}, where an image's tokens take canvas positions of interleaved M-RoPE sections", d.desc.rope));
        }
        ImagePositions::Canvas
    } else {
        // (the 4.6 class: every token at its place in the sequence, which the text's rotary turns as a text's)
        if top("mrope_mode").is_some() || d.desc.rope.as_ref().is_some_and(|r| r.mrope.is_some()) {
            return err(format!(
                "{}: a rotary of {:?} (mrope_mode {:?}), where the class puts an image's tokens at their places in the sequence on the plain rotary",
                c.model_type,
                d.desc.rope,
                top("mrope_mode")
            ));
        }
        ImagePositions::Sequence
    };
    let vocab = d.desc.vocab;
    let id = |key: &str| -> Result<u32> {
        match top(key).and_then(Value::as_u64) {
            Some(t) if (t as usize) < vocab => Ok(t as u32),
            t => err(format!("{key} {t:?}: an image's mark must be one of the vocabulary's {vocab} tokens")),
        }
    };
    let image_token = id("image_token_id")?;
    let slice_marks = if said {
        Some(SliceMarks {
            image: [id("image_start_id")?, id("image_end_id")?],
            slice: [id("slice_start_id")?, id("slice_end_id")?],
            newline: id("newline_id")?,
        })
    } else {
        None
    };
    let scale = match top("image_size").map_or(Some(448), Value::as_u64) {
        Some(s) if s > 0 => s as usize,
        s => return err(format!("image_size {s:?}: not a side in pixels")),
    };
    let (out, side, merged) = (d.desc.hidden, size / patch, 4 * hidden);
    let mut shapes = std::mem::take(&mut d.shapes);
    let mut own = names::roles(part::TILE_TOWER, part::SLICE_TOWER_AT, 0, all);
    own.extend(names::roles(part::SLICE_TOWER_NORM, part::SLICE_TOWER_AT, 0, all));
    own.extend(names::roles(part::SLICE_MERGER, part::SLICE_MERGER_AT, 0, all));
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels, patch, patch]),
            ("patch_bias", vec![hidden]),
            ("pos", vec![side * side, hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_norm_bias", vec![hidden]),
            ("proj_merged_norm", vec![merged]),
            ("proj_merged_norm_bias", vec![merged]),
            ("proj_up", vec![merged, merged]),
            ("proj_up_bias", vec![merged]),
            ("proj_down", vec![out, merged]),
            ("proj_down_bias", vec![out]),
        ],
    );
    let plain = TowerLayer { mixer: TowerMixer::Plain { heads, act: tower_act }, inter, eps };
    let merge = TowerLayer { mixer: TowerMixer::WindowMerge { heads, window: 2, act: tower_act }, inter: 4 * inter, eps };
    let mut layers = Vec::with_capacity(n + 1);
    let mut roles: Vec<Vec<(String, Source)>> = Vec::with_capacity(n + 1);
    for l in 0..n {
        let r = names::roles(part::TILE_LAYER, &format!("{}.encoder.layers.{l}", part::SLICE_TOWER_AT), 0, all);
        let mut want: Vec<(&str, Vec<usize>)> = vec![("up", vec![inter, hidden]), ("up_bias", vec![inter]), ("down", vec![hidden, inter])];
        for (role, _) in part::TILE_LAYER {
            if !want.iter().any(|(w, _)| w == role) {
                want.push((role, if ["q", "k", "v", "o"].contains(role) { vec![hidden, hidden] } else { vec![hidden] }));
            }
        }
        shape_roles(&mut shapes, &r, &want);
        (layers.push(plain), roles.push(r));
        if window && l == at {
            let r = names::roles(part::WINDOW_MERGE, part::SLICE_WINDOW_AT, 0, all);
            let mut want: Vec<(&str, Vec<usize>)> = vec![
                ("norm_ffn", vec![merged]),
                ("norm_ffn_bias", vec![merged]),
                ("up", vec![4 * inter, merged]),
                ("up_bias", vec![4 * inter]),
                ("down", vec![hidden, 4 * inter]),
            ];
            for (role, _) in part::WINDOW_MERGE {
                if !want.iter().any(|(w, _)| w == role) {
                    want.push((role, if ["q", "k", "v", "o"].contains(role) { vec![hidden, hidden] } else { vec![hidden] }));
                }
            }
            shape_roles(&mut shapes, &r, &want);
            (layers.push(merge), roles.push(r));
        }
    }
    d.shapes = shapes;
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge: 2, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::BiasBuckets { side },
        layers,
        projector: TowerOut::Mlp(Projector {
            norm_eps: eps,
            hidden: merged,
            act: Act::Gelu,
            out,
            bias: true,
            merged_norm: Some(1e-6),
            merging: false,
            post_norm: None,
            post_rms: None,
            bare: false,
            out_rms: None,
        }),
        splice: Splice { image_token, place: "<|image_pad|>\n", positions, marks: None, after_norm: false },
        tiles: None,
        slices: Some(Slices { scale, most: 9, block: patch * if window { 4 } else { 2 }, marks: slice_marks }),
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| u != "model.vision_tower." && u != "model.merger.");
    // (the window merge the "4x" mode skips: its tensors in the release, read by no stage)
    if !window {
        d.unread.push(format!("{}.", part::SLICE_WINDOW_AT));
    }
    Ok(d)
}

/// GLM-5.3's vision tower and merger (`kinds::TowerDesc`; transformers' modeling_glm5_next.py `Glm5NextVisionModel`) added to its text model's description
/// `d` where its wrapper says one (`glm5_next`'s `vision_config`): patches of 14 x 14 pixels two frames deep in blocks of 2 x 2 (the Qwen-VL processors'
/// cut), one product with a bias (`kinds::PatchEmbed::LinearBias`); layers of attention with q, k and v one product with a bias, its heads normed and
/// turned by the 2-D axial rotary, and a gated MLP with biases clamped at `swiglu_limit` (`kinds::TowerMixer::Clamped`); the tower's last RMS norm,
/// the 2 x 2 convolution into `out_hidden_size` and the merger (`kinds::TowerOut::Downsample`) into the text model's width. An image's tokens are
/// `<|image|>` a block between `<|begin_of_image|>` and `<|end_of_image|>` (the release's chat template and processor), at their places in the sequence
/// (the text's rotary turns by one position: the release's text model has no M-RoPE). `d` as it is where the config has no tower, or is the text
/// model's alone. Refused in words: a rotary other than the axial one, a tower's width that is not the text model's at the merger, an image token past
/// the vocabulary. Video is not read.
fn glm_tower(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{Downsample, ImagePositions, PatchEmbed, Patches, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    if c.model_type != "glm5_next" {
        return Ok(d);
    }
    let Some(v) = c.top.get("vision_config").filter(|v| !v.is_null()) else { return Ok(d) };
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let _ = (k.raw("model_type"), k.raw("attention_dropout"), k.raw("initializer_range"), k.raw("image_size"));
    let (n, hidden, heads, inter) = (
        k.opt_usize("depth")?.unwrap_or(24),
        k.opt_usize("hidden_size")?.unwrap_or(1024),
        k.opt_usize("num_heads")?.unwrap_or(16),
        k.opt_usize("intermediate_size")?.unwrap_or(4096),
    );
    let patches = Patches {
        channels: k.opt_usize("in_channels")?.unwrap_or(3),
        patch: k.opt_usize("patch_size")?.unwrap_or(14),
        frames: k.opt_usize("temporal_patch_size")?.unwrap_or(2),
        merge: k.opt_usize("spatial_merge_size")?.unwrap_or(2),
        frame_major: false,
        channel_last: false,
    };
    let (out_hidden, proj_inter) = (k.opt_usize("out_hidden_size")?.unwrap_or(1536), k.opt_usize("projection_intermediate_size")?.unwrap_or(10240));
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let limit = k.opt_f64("swiglu_limit")?.unwrap_or(10.0) as f32;
    if k.str("hidden_act")?.unwrap_or("silu") != "silu" {
        return err("vision_config: hidden_act other than silu: only the gated SiLU MLP is supported");
    }
    if k.raw("attention_bias").is_some_and(|b| b.as_bool() != Some(true)) {
        return err("vision_config: attention_bias false: only the tower with its products' biases is supported");
    }
    let theta = match k.raw("rope_parameters") {
        None | Some(Value::Null) => 10_000.0,
        Some(Value::Object(o)) => {
            let r = Keys::new(o, "vision_config rope_parameters");
            if r.str("rope_type")?.unwrap_or("axial") != "axial" {
                return err(format!("vision_config: rope_parameters {}: only the axial rotary is supported", Value::Object(o.clone())));
            }
            let t = r.opt_f64("rope_theta")?.unwrap_or(10_000.0);
            r.finish()?;
            t
        }
        Some(x) => return err(format!("vision_config: rope_parameters {x}")),
    };
    k.finish()?;
    let out = d.desc.hidden;
    if [n, hidden, heads, inter, out_hidden, proj_inter, patches.channels, patches.patch, patches.frames, patches.merge].contains(&0)
        || hidden % heads != 0
        || (hidden / heads) % 4 != 0
        || !(limit > 0.0)
    {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, an MLP of {inter}, a merger of {proj_inter}, patches {patches:?}: not a tower of this kind"
        ));
    }
    if out_hidden != out {
        return err(format!("vision_config: out_hidden_size {out_hidden}, where the text model's rows are {out}"));
    }
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let image_token = match top("image_token_id").map_or(Some(154_854), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: the image token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let at = part::GLM_TOWER_AT;
    let own = names::roles(part::GLM_TOWER, at, 0, all);
    let hd = hidden / heads;
    let mut shapes = std::mem::take(&mut d.shapes);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, patches.channels, patches.frames, patches.patch, patches.patch]),
            ("patch_bias", vec![hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_merge", vec![out, hidden, patches.merge, patches.merge]),
            ("proj_merge_bias", vec![out]),
            ("proj_up", vec![out, out]),
            ("proj_merged_norm", vec![out]),
            ("proj_merged_norm_bias", vec![out]),
            ("proj_gate", vec![proj_inter, out]),
            ("proj_mid", vec![proj_inter, out]),
            ("proj_down", vec![out, proj_inter]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::GLM_TOWER_LAYER, &format!("{at}.blocks.{l}"), 0, all);
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("norm_in", vec![hidden]),
                    ("qkv", vec![3 * hidden, hidden]),
                    ("qkv_bias", vec![3 * hidden]),
                    ("q_norm", vec![hd]),
                    ("k_norm", vec![hd]),
                    ("o", vec![hidden, hidden]),
                    ("o_bias", vec![hidden]),
                    ("norm_ffn", vec![hidden]),
                    ("gate", vec![inter, hidden]),
                    ("gate_bias", vec![inter]),
                    ("up", vec![inter, hidden]),
                    ("up_bias", vec![inter]),
                    ("down", vec![hidden, inter]),
                    ("down_bias", vec![hidden]),
                ],
            );
            r
        })
        .collect();
    d.shapes = shapes;
    d.tower = Some(TowerDesc {
        patches,
        hidden,
        embed: PatchEmbed::LinearBias,
        layers: vec![TowerLayer { mixer: TowerMixer::Clamped { heads, theta, limit }, inter, eps }; n],
        projector: TowerOut::Downsample(Downsample { rms_eps: eps, ln_eps: 1e-5, inter: proj_inter, limit, out }),
        splice: Splice {
            image_token,
            place: "<|begin_of_image|><|image|><|end_of_image|>",
            positions: ImagePositions::Sequence,
            marks: None,
            after_norm: false,
        },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| u != "model.visual.");
    Ok(d)
}

/// AliceAI (`alice_ai`): the Qwen3.5 layout's gated attention and experts around the Kimi delta attention, on the blocks' depth mix. A layer is a mixer
/// block and a block of experts (`layer_types`): the Kimi delta attention (`linear_attention`: one decay a key channel, its forget gate with no lower
/// bound, g = -exp(A_log) softplus(f + dt_bias) (`Decay::Softplus`: the family's one reader gives the layer no `gate_lower_bound`); the forget gate and
/// the sigmoid output gate each two products of a head's rank; beta the sigmoid of its product, `kda_allow_negative_eigenvalues` false) or the gated
/// full attention (heads of `head_dim`, the gate's rows beside the queries', queries and keys normed a head by (1 + w), the rotary on
/// `partial_rotary_factor` of a head). The experts are sigmoid-routed (`router_score_function`), chosen by their scores plus a choice bias
/// (`router_bias_correction`), the chosen scores over their sum, beside a shared expert whose output is times the sigmoid of a product of its own. Every
/// block's input is the depth mix of the embedding, the groups of `block_attn_res_block_size` layers closed so far and the open group's partial sum
/// (`Residual::DepthMix`, Kimi-K3's rule), normed by (1 + w); the first layer's attention reads the embedding and has no mix of its own (no roles). The
/// final norm follows the depth mix of every source (`Collapse::DepthMix`). The routed experts are stored stacked, a layer's two tensors. The draft layer
/// (`mtp_num_hidden_layers`, `mtp.`) is counted and left by name: the family's one reader does not run it.
fn alice_ai(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    // (no default for the head's width or the rotary's share of it: the family's one reader takes hidden / heads and the whole head where a config
    // leaves them out, the layout's own classes 256 and a quarter. The release says both; a config that does not is refused, not guessed at)
    let (heads, kv, hd) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?, k.usize("head_dim")?);
    let said = |m: Option<&Value>| m.and_then(|v| v.get("partial_rotary_factor")).is_some_and(|v| !v.is_null());
    if !tc.get("partial_rotary_factor").is_some_and(|v| !v.is_null()) && !said(tc.get("rope_parameters")) && !said(tc.get("rope_scaling")) {
        return err(format!(
            "{mt}: no partial_rotary_factor: the share of a head the rotary turns is not said (its reader takes the whole head, the layout's classes a quarter)"
        ));
    }
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let rp = standard_rope_of(&k, hd, max_pos, Some(QWEN35_PARTIAL))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let types: Vec<&str> = match k.raw("layer_types").and_then(|v| v.as_array()) {
        Some(a) => a.iter().map(|x| x.as_str().unwrap_or("")).collect(),
        None => return err(format!("{mt}: no layer_types")),
    };
    if types.len() != layers {
        return err(format!("{mt}: {} layer_types for {layers} layers", types.len()));
    }
    // (the reader's refusals: beta doubled for negative eigenvalues, a router of another score or with no choice bias)
    k.expect("kda_allow_negative_eigenvalues", &Value::Bool(false))?;
    k.expect("router_score_function", &Value::from("sigmoid"))?;
    k.expect("router_bias_correction", &Value::Bool(true))?;
    // (the queries', keys' and values' convolutions, each its own state)
    k.expect("number_of_conv_states", &Value::from(3))?;
    let (kh, kd) = (k.usize("linear_num_key_heads")?, k.usize("linear_key_head_dim")?);
    if (k.usize("linear_num_value_heads")?, k.usize("linear_value_head_dim")?) != (kh, kd) {
        return err(format!("{mt}: the delta attention's value heads are not its key heads ({kh} of {kd})"));
    }
    let lin = Linear {
        kind: LinearKind::KimiDelta,
        k_heads: kh,
        v_heads: kh,
        k_dim: kd,
        v_dim: kd,
        conv: k.usize("linear_conv_kernel_dim")?,
        decay: Decay::Softplus,
        gate_act: Act::Sigmoid,
        norm_eps: eps,
        state_f32: true,
        rounding: LinearRounding::F32,
    };
    let (ne, moe_inter, shared_inter) = (k.usize("num_experts")?, k.usize("moe_intermediate_size")?, k.usize("shared_expert_intermediate_size")?);
    if ne == 0 {
        return err(format!("{mt}: no experts, where every layer's feed-forward is a mixture of experts"));
    }
    let shared = shared_inter > 0;
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: None,
            top_k: k.usize("num_experts_per_tok")?,
            renorm: k.bool("norm_topk_prob", true)?,
            scale: 1.0,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: gated(act),
        shared: shared.then(|| gated(act)),
        shared_gate: shared,
        shared_average: false,
        experts_from: None,
        latent: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let group = k.usize("block_attn_res_block_size")?;
    if group == 0 {
        return err(format!("{mt}: block_attn_res_block_size 0"));
    }
    let mtp_layers = k.opt_usize("mtp_num_hidden_layers")?.unwrap_or(0);
    let pn = Norm::rms_plus_one(eps);
    let a = Attn {
        v_res: false,
        q_pos_scale: None,
        heads,
        kv_heads: kv,
        head_dim: hd,
        v_head_dim: hd,
        window: None,
        sinks: false,
        rope: Some(rp.clone()),
        q_norm: Some(pn),
        k_norm: Some(pn),
        v_norm: None,
        gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::InQuery, norm: None }),
        softcap: None,
        bias: false,
        scale: (hd as f32).powf(-0.5),
        k_eq_v: false,
        indexer: None,
        rounding: AttnRounding::FlashTable,
        kv_from: None,
        v_scale: 1.0,
        q_chan: None,
        gate_scale: None,
        o_norm: None,
        rel: None,
        log_scale: None,
        conv: None,
        clip: None,
        kv_dyn: false,
        token_sinks: false,
        kv_in: false,
        prompt_kept: false,
        two_sided: false,
        block: None,
    };
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    let qd = kh * kd;
    for (l, ty) in types.iter().enumerate() {
        let p = names::ALICE.layer(prefix, l);
        // (the first layer's attention reads the embedding: it has no mix)
        let mut r = names::roles(part::ALICE_ATTN_MIX, &p, 0, |x| l > 0 || !x.starts_with("mix_"));
        let (mixer, x, sh) = match *ty {
            "linear_attention" => (
                Mixer::Linear(lin.clone()),
                names::roles(part::ALICE_KDA, &p, 0, all),
                vec![
                    ("q", vec![qd, d]),
                    ("k", vec![qd, d]),
                    ("v", vec![qd, d]),
                    ("o", vec![d, qd]),
                    ("decay_a", vec![kd, d]),
                    ("decay_b", vec![qd, kd]),
                    ("gate_a", vec![kd, d]),
                    ("gate_b", vec![qd, kd]),
                    ("beta", vec![kh, d]),
                    ("a_log", vec![kh]),
                    ("dt_bias", vec![qd]),
                    ("norm", vec![kd]),
                ],
            ),
            "full_attention" => (
                Mixer::Attention(a.clone()),
                names::roles(part::ALICE_ATTN, &p, 0, all),
                vec![
                    ("q", vec![2 * heads * hd, d]),
                    ("k", vec![kv * hd, d]),
                    ("v", vec![kv * hd, d]),
                    ("o", vec![d, heads * hd]),
                    ("q_norm", vec![hd]),
                    ("k_norm", vec![hd]),
                ],
            ),
            other => return err(format!("{mt}: layer type {other} at layer {l}")),
        };
        r.extend(x);
        shape_roles(&mut shapes, &r, &[sh, vec![("norm_in", vec![d]), ("mix_norm", vec![d]), ("mix_proj", vec![1, d])]].concat());
        // (the three convolutions, each a tensor of a tap's weights a channel)
        if let Some((_, Source::Rows(convs))) = r.iter().find(|(x, _)| x == "conv") {
            shapes.extend(convs.iter().map(|n| (n.clone(), vec![qd, 1, lin.conv])));
        }
        blocks.push(Block { norm_in: pn, body: Body::Mixer(mixer), norm_out: None, residual: Residual::DepthMix(DepthMixP::kimi(l % group == 0)) });
        roles.push(r);
        let mut f = names::roles(part::ALICE_FFN_MIX, &p, 0, all);
        f.extend(names::roles(part::ALICE_MOE, &p, 0, |x| shared || !x.starts_with("shared_")));
        shape_roles(
            &mut shapes,
            &f,
            &[
                ("norm_in", vec![d]),
                ("mix_norm", vec![d]),
                ("mix_proj", vec![1, d]),
                ("router", vec![ne, d]),
                ("choice_bias", vec![ne]),
                ("experts_gate_up", vec![ne, 2 * moe_inter, d]),
                ("experts_down", vec![ne, d, moe_inter]),
                ("shared_gate", vec![shared_inter, d]),
                ("shared_up", vec![shared_inter, d]),
                ("shared_down", vec![d, shared_inter]),
                ("shared_router", vec![1, d]),
            ],
        );
        blocks.push(Block { norm_in: pn, body: Body::Ffn(Ffn::Moe(moe.clone())), norm_out: None, residual: Residual::DepthMix(DepthMixP::kimi(false)) });
        roles.push(f);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: pn,
        head: Head {
            tied,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::DepthMix,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rp),
    };
    let mut out = finish(&k, desc, &names::ALICE, prefix, roles, mtp_layers)?;
    for n in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        shapes.insert(n.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![d]);
    shape_roles(&mut shapes, &out.extra, &[("out_mix_norm", vec![d]), ("out_mix_proj", vec![1, d])]);
    out.shapes = shapes;
    Ok(out)
}

/// The class a Qwen 4 text config is read by: the preview's (`qwen4_exp_text`, Qwen3.8-Flash-Next: transformers' `Qwen4ExpTextConfig`) or the
/// release's (`qwen4_moe_text`, Qwen4: `Qwen4MoeTextConfig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QxClass {
    Preview,
    Release,
}

/// Why Qwen4's FP8 release (`quantization_config` fp8, blocks of 128 x 128) is not described: its routed experts are a tensor an expert in FP8 with a
/// scale a block, a form the FP8 readers take, but its n-gram table is FP8 with one scale for the whole table (`ngram_embedding.weight_scale`), which no
/// reader of a table read by rows takes (they take bf16 rows, 4-bit rows, or FP8 rows with a scale a block: `dynamic::tables::HostTable`).
pub const QWEN4_FP8_NOT_READ: &str = "an FP8 release whose n-gram table is FP8 with one scale for the whole table (ngram_embedding.weight_scale), which no \
     reader of a table read by rows takes (bf16 rows, 4-bit rows, or FP8 rows with a scale a block); its experts' FP8 form is one the FP8 readers take. \
     The bf16 release runs";

/// The release's class's indexer where a config leaves its keys out, in the order of the builder's `IX`: heads, key heads, a head's width, the tokens
/// kept, the tokens a pool (`Qwen4MoeTextConfig`).
const QX_RELEASE_INDEXER: [usize; 5] = [4, 1, 256, 2048, 4];

/// Qwen3.8-Flash-Next (`qwen4_exp_text`, Ibis's model): the Qwen3.5 hybrid's Gated DeltaNet and gated attention, the attention's Qwen Sparse
/// Attention indexer (`IndexForm::Mean`), the softmax-routed experts with the gated shared expert, every block inside gated residuals over
/// `hc_count` streams (`Residual::GatedStreams`), the final mixer (`Collapse::GatedMix`), and the hashed n-gram embedding (`Body::Ngram`)
/// before each layer `ple_layer_ids` names. A layer is two blocks, three with the n-gram embedding. The MTP layers are the draft head
/// (`MtpInput::Streams`: each an indexed attention and its experts in gated residuals, as the model's layers, its front's norms and products
/// and its own final mixer, `names::part::QX_MTP`). The vision tower is the multimodal config's (`with_tower`). The defaults of a key a config leaves
/// out are transformers' (`Qwen4ExpTextConfig`). Each tensor's shape is said.
/// Qwen4 (`qwen4_moe_text`, `class` the release's) is these layers under its own class, `Qwen4MoeTextConfig`, which is the preview's with the indexer on
/// where a config leaves its keys out (four heads of 256 keeping 2,048 tokens in pools of four) and the draft head's own keys (`num_mtp_layers`,
/// `mtp_layer_types`) before the preview's; its names are the preview's (`names::QWEN4`).
fn qwen4x(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, class: QxClass) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let cv = match class {
        QxClass::Preview => &names::QWEN4X,
        QxClass::Release => &names::QWEN4,
    };
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    let (heads, kv, hd) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?, k.opt_usize("head_dim")?.unwrap_or(QWEN35_HEAD));
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let rp = standard_rope_of(&k, hd, max_pos, None)?;
    k.expect("attention_bias", &Value::Bool(false))?;
    let gate = k.bool("attn_output_gate", true)?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    let lin_gate = match k.str("output_gate_type")? {
        Some(g) => self::act(g)?,
        None => act,
    };
    k.expect("mamba_ssm_dtype", &Value::from("float32"))?;
    let interval = k.opt_usize("full_attention_interval")?.unwrap_or(4).max(1);
    // (the release writes "full_attention" for the layers transformers calls "indexed_attention")
    let types: Vec<String> = match k.raw("layer_types").and_then(|v| v.as_array()) {
        Some(a) => a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect(),
        None => (0..layers).map(|l| if (l + 1) % interval == 0 { "indexed_attention" } else { "linear_attention" }.to_string()).collect(),
    };
    if types.len() != layers {
        return err(format!("{mt}: {} layer_types for {layers} layers", types.len()));
    }
    let lin = Linear {
        kind: LinearKind::GatedDeltaNet,
        k_heads: k.usize("linear_num_key_heads")?,
        v_heads: k.usize("linear_num_value_heads")?,
        k_dim: k.usize("linear_key_head_dim")?,
        v_dim: k.usize("linear_value_head_dim")?,
        conv: k.usize("linear_conv_kernel_dim")?,
        decay: Decay::Softplus,
        gate_act: lin_gate,
        norm_eps: eps,
        state_f32: true,
        rounding: LinearRounding::F32,
    };
    let pn = Norm::rms_plus_one(eps);
    // the indexer: all five keys or none
    const IX: [&str; 5] = ["indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio"];
    let ix: Vec<Option<usize>> = IX.iter().map(|x| k.opt_usize(x)).collect::<Result<_>>()?;
    // (the release's class has each of them where a config leaves it out: transformers' `Qwen4MoeTextConfig`; the preview's has none)
    let ix: Vec<Option<usize>> = match class {
        QxClass::Release => ix.iter().zip(QX_RELEASE_INDEXER).map(|(v, d)| Some(v.unwrap_or(d))).collect(),
        QxClass::Preview => ix,
    };
    let indexer = match ix[..] {
        [Some(ih), Some(ikv), Some(idim), Some(budget), Some(ratio)] => {
            if ikv != 1 {
                return err(format!("{mt}: indexer_kv_heads = {ikv} is not supported (only 1: one key head)"));
            }
            if ih == 0 || idim == 0 || ratio == 0 || budget == 0 || budget % ratio != 0 || rp.dim > idim {
                return err(format!("{mt}: an indexer of {ih} heads of {idim} keeping {budget} tokens in pools of {ratio}, under a rotary of {}", rp.dim));
            }
            Some(Indexer {
                heads: ih,
                head_dim: idim,
                top_k: budget,
                block: ratio,
                shared: false,
                form: IndexForm::Mean { norm: pn },
                rope: 0,
                rope_style: None,
                q_in: None,
                pos_scale: false,
                rope_tail: false,
                key_eps_other: None,
            })
        }
        [None, None, None, None, None] => None,
        _ => return err(format!("{mt}: the indexer's keys come together ({}), and some are missing", IX.join(", "))),
    };
    let ne = k.opt_usize("num_experts")?.unwrap_or(512);
    // (a config without the experts' widths has transformers' `Qwen4ExpTextConfig`: 512 and a shared expert of 512)
    let (inter, shared_inter) = (k.opt_usize("moe_intermediate_size")?.unwrap_or(512), k.opt_usize("shared_expert_intermediate_size")?.unwrap_or(512));
    let moe = Moe {
        router: Router {
            score: RouterScore::Softmax,
            logit_scale: 1.0,
            bias: false,
            groups: None,
            top_k: k.opt_usize("num_experts_per_tok")?.unwrap_or(10),
            renorm: k.bool("norm_topk_prob", true)?,
            scale: 1.0,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: gated(act),
        shared: (shared_inter > 0).then(|| gated(act)),
        shared_gate: shared_inter > 0,
        shared_average: false,
        experts_from: None,
        latent: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let (hc, rank) = (k.opt_usize("hc_count")?.unwrap_or(4), k.opt_usize("hc_lowrank")?.unwrap_or(320));
    if hc < 2 || rank == 0 {
        return err(format!("{mt}: gated residuals over {hc} streams of a rank of {rank}"));
    }
    let gr = Residual::GatedStreams(GatedStreamsP { streams: hc, lowrank: rank });
    // the n-gram embedding: one-based layer ids, each a linear-attention layer
    let mut ple: Vec<usize> = match k.raw("ple_layer_ids") {
        Some(Value::Array(a)) => {
            a.iter().map(|x| x.as_u64().map(|v| v as usize).ok_or_else(|| Error(format!("{mt}: ple_layer_ids {x}")))).collect::<Result<_>>()?
        }
        Some(v) => return err(format!("{mt}: ple_layer_ids {v}")),
        None => Vec::new(),
    };
    ple.sort_unstable();
    ple.dedup();
    let (order, per) = (k.opt_usize("ngram_size")?.unwrap_or(3), k.opt_usize("heads_per_ngram")?.unwrap_or(8));
    let ple_dim = k.opt_usize("ple_embed_dim")?.unwrap_or(d);
    let base = k.opt_usize("ngram_vocab_size_base")?.unwrap_or(20_000_000) as u64;
    let pad = k.opt_usize("make_ngram_vocab_size_divisible_by")?.unwrap_or(128);
    let seed = k.opt_usize("seed")?.unwrap_or(1234) as u64;
    let parts = k.opt_usize("split_ngram_parts")?.unwrap_or(512);
    let taps = k.opt_usize("ple_conv_kernel_size")?.unwrap_or(4);
    let states = if ple.is_empty() { 1 } else { 3 };
    k.expect("number_of_conv_states", &Value::from(states))?;
    let eos = match k.raw("eos_token_id") {
        Some(Value::Array(a)) => a.first().and_then(Value::as_u64),
        Some(v) => v.as_u64(),
        None => None,
    };
    let tables = (order.max(1) - 1).saturating_mul(per);
    let ngram = |index: usize| -> Result<Ngram> {
        let eos = eos.ok_or_else(|| Error(format!("{mt}: an n-gram embedding and no eos_token_id")))? as u32;
        // (sizes past these are no model's, and would keep the builder finding primes or naming shards for long: 2e7 and 512 are transformers' defaults)
        let huge = base > 1 << 40 || tables.saturating_mul(index + 1) > 4096 || parts > 1 << 16 || order > 64;
        if order < 2 || per == 0 || ple_dim == 0 || ple_dim % tables != 0 || taps == 0 || parts == 0 || huge {
            return err(format!(
                "{mt}: an n-gram embedding of {ple_dim} over {per} tables for each order up to {order}, a convolution of {taps}, {parts} shards"
            ));
        }
        Ok(Ngram {
            order,
            heads: per,
            dim: ple_dim,
            base,
            vocab,
            seed,
            index,
            eos,
            streams: hc,
            conv: taps,
            dilation: order,
            norm: pn,
            form: NgramForm::Segmented,
            table: TableAt::Host,
        })
    };
    for &l in &ple {
        if l == 0 || l > layers || types[l - 1] != "linear_attention" {
            return err(format!("{mt}: ple_layer_ids {l} is not a linear_attention layer (one-based)"));
        }
    }
    // (the draft head's config: its layers, each an indexed attention with its experts on the model's last streams, at the model's rotary)
    let mtp = match k.raw("mtp") {
        Some(Value::Object(o)) => {
            let types = o.get("layer_types").and_then(Value::as_array).map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect::<Vec<_>>());
            if let Some(t) = types.iter().flatten().find(|t| !["full_attention", "indexed_attention"].contains(&t.as_str())) {
                return err(format!("{mt}: an MTP layer of type {t}: the draft head's layers are indexed attentions"));
            }
            if o.get("mtp_use_hidden_state_from_layer").is_some_and(|v| !v.is_null()) {
                return err(format!("{mt}: an MTP head on the hidden state of a layer before the last ({})", o["mtp_use_hidden_state_from_layer"]));
            }
            if let Some(t) = o.get("rope_theta").and_then(Value::as_f64).filter(|&t| t != rp.theta as f64) {
                return err(format!("{mt}: an MTP head's rotary of theta {t}, where the model's is {}", rp.theta));
            }
            o.get("num_hidden_layers").and_then(Value::as_u64)
        }
        Some(v) => return err(format!("{mt}: mtp {v}")),
        None => None,
    };
    // (the release's class: the draft head's layers by `num_mtp_layers` before the preview's keys, their types by `mtp_layer_types`, each an indexed attention)
    let (own_layers, own_types) = match class {
        QxClass::Release => (k.opt_usize("num_mtp_layers")?, k.raw("mtp_layer_types")),
        QxClass::Preview => (None, None),
    };
    let mtp_layers = own_layers.or(k.opt_usize("mtp_num_hidden_layers")?).or(mtp.map(|n| n as usize)).unwrap_or(0);
    match own_types {
        None => {}
        Some(Value::Array(a)) if a.len() == mtp_layers && a.iter().all(|t| matches!(t.as_str(), Some("full_attention" | "indexed_attention"))) => {}
        Some(v) => {
            return err(format!("{mt}: mtp_layer_types {v} for {mtp_layers} MTP layers: the draft head's layers are indexed attentions, one type a layer"))
        }
    }
    k.bool("mtp_use_dedicated_embeddings", false)?;
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    let mut shapes = std::collections::BTreeMap::new();
    let w = hc * d;
    let gr_shapes = vec![("norm_in", vec![w]), ("mix_down", vec![rank, w]), ("mix_up", vec![w, rank]), ("inject", vec![hc, w])];
    let (kh, vh, kd, vd) = (lin.k_heads, lin.v_heads, lin.k_dim, lin.v_dim);
    let qkv = 2 * kh * kd + vh * vd;
    // (an indexed attention block's mixer, roles and shapes under the path `p`: the model's attention layers' and the draft head's)
    let attention = |p: &str, at: &str| -> Result<(Mixer, Vec<(String, Source)>, Vec<(&'static str, Vec<usize>)>)> {
        let ix = indexer.clone().ok_or_else(|| Error(format!("{mt}: {at} is an indexed attention, and the config has no indexer_* keys")))?;
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: Some(rp.clone()),
            q_norm: Some(pn),
            k_norm: Some(pn),
            v_norm: None,
            gate: gate.then_some(OutGate { act: Act::Sigmoid, from: GateFrom::InQuery, norm: None }),
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            indexer: Some(ix.clone()),
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let mut r = names::roles(part::ATTN, p, 0, |r| r != "norm_in" && !r.ends_with("_bias"));
        r.extend(names::roles(part::QX_INDEXER, p, 0, all));
        let sh = vec![
            ("q", vec![heads * hd * if gate { 2 } else { 1 }, d]),
            ("k", vec![kv * hd, d]),
            ("v", vec![kv * hd, d]),
            ("o", vec![d, heads * hd]),
            ("q_norm", vec![hd]),
            ("k_norm", vec![hd]),
            ("index_qk", vec![(ix.heads + 1) * ix.head_dim, d]),
            ("index_q_norm", vec![ix.head_dim]),
            ("index_k_norm", vec![ix.head_dim]),
        ];
        Ok((Mixer::Attention(a), r, sh))
    };
    // (the experts' block in its gated residual under the path `p`, its roles, their shapes said)
    let experts = |p: &str, shapes: &mut std::collections::BTreeMap<String, Vec<usize>>| -> (Block, Vec<(String, Source)>) {
        let mut f = names::roles(part::QX_MOE, p, 0, |r| moe.shared.is_some() || !r.starts_with("shared_"));
        f.extend(names::roles(part::QX_GR_MLP, p, 0, all));
        let fs = vec![
            ("router", vec![ne, d]),
            ("experts_gate_up", vec![ne, 2 * inter, d]),
            ("experts_down", vec![ne, d, inter]),
            ("shared_gate", vec![shared_inter, d]),
            ("shared_up", vec![shared_inter, d]),
            ("shared_down", vec![d, shared_inter]),
            ("shared_router", vec![1, d]),
        ];
        shape_roles(shapes, &f, &[fs, gr_shapes.clone()].concat());
        (Block { norm_in: pn, body: Body::Ffn(Ffn::Moe(moe.clone())), norm_out: None, residual: gr.clone() }, f)
    };
    for (l, ty) in types.iter().enumerate() {
        let p = cv.layer(prefix, l);
        if let Some(index) = ple.iter().position(|&x| x == l + 1) {
            let n = ngram(index)?;
            let rows = super::reference::ngram::rows(&n, pad);
            if rows % parts != 0 {
                return err(format!("{mt}: an n-gram table of {rows} rows in {parts} shards"));
            }
            let mut r = names::roles(part::QX_NGRAM, &p, 0, all);
            let sh = vec![
                ("norm_in", vec![w]),
                ("key", vec![w, ple_dim]),
                ("value", vec![d, ple_dim]),
                ("norm_key", vec![w]),
                ("norm_conv", vec![w]),
                ("conv", vec![w, 1, taps]),
                ("ngram_mult", vec![order]),
                ("ngram_sizes", vec![tables]),
                ("ngram_offsets", vec![tables]),
            ];
            shape_roles(&mut shapes, &r, &sh);
            let table = names::shards(part::QX_NGRAM_SHARD, &p, parts);
            if let Source::Rows(v) = &table {
                shapes.extend(v.iter().map(|s| (s.clone(), vec![rows / parts, ple_dim / tables])));
            }
            r.push(("ngram".into(), table));
            blocks.push(Block { norm_in: pn, body: Body::Ngram(n), norm_out: None, residual: Residual::Add });
            roles.push(r);
        }
        let (mixer, mut r, sh) = match ty.as_str() {
            "linear_attention" => (
                Mixer::Linear(lin.clone()),
                names::roles(part::QWEN_LINEAR, &p, 0, |r| r != "norm_in"),
                vec![
                    ("qkv", vec![qkv, d]),
                    ("gate", vec![vh * vd, d]),
                    ("beta", vec![vh, d]),
                    ("decay", vec![vh, d]),
                    ("conv", vec![qkv, 1, lin.conv]),
                    ("a_log", vec![vh]),
                    ("dt_bias", vec![vh]),
                    ("norm", vec![vd]),
                    ("o", vec![d, vh * vd]),
                ],
            ),
            "full_attention" | "indexed_attention" => {
                let (a, r, sh) = attention(&p, &format!("layer {l}"))?;
                (a, r, sh)
            }
            other => return err(format!("{mt}: layer type {other} at layer {l}")),
        };
        r.extend(names::roles(part::QX_GR_ATTN, &p, 0, all));
        shape_roles(&mut shapes, &r, &[sh, gr_shapes.clone()].concat());
        blocks.push(Block { norm_in: pn, body: Body::Mixer(mixer), norm_out: None, residual: gr.clone() });
        roles.push(r);
        let (b, f) = experts(&p, &mut shapes);
        blocks.push(b);
        roles.push(f);
    }
    // the draft head (`MtpInput::Streams`): each MTP layer an indexed attention and its experts in gated residuals, as the model's layers; its own front
    // (the two norms and the two products) and its own final mixer
    let (mut head_blocks, mut head_roles) = (Vec::new(), Vec::new());
    for j in 0..mtp_layers {
        let p = format!("mtp.layers.{j}");
        let (mixer, mut r, sh) = attention(&p, &format!("MTP layer {j}"))?;
        r.extend(names::roles(part::QX_GR_ATTN, &p, 0, all));
        shape_roles(&mut shapes, &r, &[sh, gr_shapes.clone()].concat());
        head_blocks.push(Block { norm_in: pn, body: Body::Mixer(mixer), norm_out: None, residual: gr.clone() });
        head_roles.push(r);
        let (b, f) = experts(&p, &mut shapes);
        head_blocks.push(b);
        head_roles.push(f);
    }
    let head_own = if mtp_layers > 0 { names::roles(part::QX_MTP, "mtp", 0, all) } else { Vec::new() };
    shape_roles(
        &mut shapes,
        &head_own,
        &[
            ("norm_embed", vec![d]),
            ("norm_hidden", vec![w]),
            ("fc_embedding", vec![d, d]),
            ("fc_hidden", vec![d, d]),
            ("final_norm", vec![w]),
            ("out_mix_down", vec![rank, w]),
            ("out_mix_up", vec![w, rank]),
        ],
    );
    let head =
        (mtp_layers > 0).then_some(MtpHead { blocks: head_blocks, norm_embed: pn, norm_hidden: pn, final_norm: pn, dspark: None, input: MtpInput::Streams });
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: hc, per_layer: None, table: if tied { TableAt::Gpu } else { TableAt::Host }, ngram: None },
        blocks,
        final_norm: pn,
        head: Head {
            tied,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::GatedMix,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: head.into_iter().collect(),
        vision: None,
        rope: Some(rp),
    };
    let mut out = finish(&k, desc, cv, prefix, roles, mtp_layers)?;
    for n in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        shapes.insert(n.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![w]);
    shape_roles(&mut shapes, &out.extra, &[("out_mix_down", vec![rank, w]), ("out_mix_up", vec![w, rank])]);
    out.shapes = shapes;
    // (the draft head named: its tensors are read, no longer a part left)
    if mtp_layers > 0 {
        out.mtp = vec![(head_roles, head_own)];
        out.unread.retain(|p| p != "mtp.");
    }
    Ok(out)
}

/// The Qwen-VL vision tower of a multimodal config (`kinds::VisionDesc`, `vision_config`) added to its text model's description `d`: the kind's
/// parameters, the image token (the top level's `image_token_id`), its roles under `model.visual` (`names::part::VISION`, `VISION_BLOCK`) and each
/// tensor's shape; its tensors then read, no longer a part left. `d` as it is where the config has no tower, or is the language model alone
/// (`language_model_only`). The tower's tokens take M-RoPE positions in the text: the text's rotary must have interleaved sections. A tower with
/// deepstack layers (its features added into the text's layers too) is refused, and so is a key the builder does not know.
fn with_tower(d: Described, c: &ModelConfig) -> Result<Described> {
    vl_tower(d, c, VlForm::Plain)
}

/// Whether a checkpoint of the tensors `have` holds the Qwen-VL tower (`names::part::VISION_AT`): so where no checkpoint is said, and not where it is a
/// conversion of the text model alone, which then reads text.
fn tower_held(have: Option<&BTreeSet<String>>) -> bool {
    held_at(have, part::VISION_AT)
}

/// `tower_held` of a tower under `at`.
fn held_at(have: Option<&BTreeSet<String>>, at: &str) -> bool {
    let patch = names::roles(part::VISION, at, 0, |r| r == "patch");
    have.is_none_or(|h| patch.iter().flat_map(|(_, s)| s.names()).all(|n| h.contains(&n)))
}

/// A release's form of the Qwen-VL tower (`vl_tower`).
#[derive(Clone, Copy, PartialEq)]
enum VlForm {
    /// The tower and its merger alone (Qwen 4's, Intern-S2-Mobius's).
    Plain,
    /// It may have deepstack mergers (Qwen3-VL's, North's: `deepstack_visual_indexes`, the blocks after which each reads, in order; at most as many as
    /// the text model has layers after its first, set k's rows added after the text's layer k - 1), and its chat template writes an image part as this.
    Deep(&'static str),
    /// Ling 3's: the merger its LayerNorm alone (`disable_merger_proj`), the two products after it a projector's of the text's width (`linear_proj`,
    /// `names::part::LING_PROJECTOR`); an image's positions about its own (`VisionDesc::centred`) and the text's `mrope_section` laid as its own code
    /// lays it (`Rope::alternate`), both of which the description then says.
    Ling,
}

/// `with_tower`, of a family whose tower has the form `form`.
fn vl_tower(d: Described, c: &ModelConfig, form: VlForm) -> Result<Described> {
    vl_tower_at(d, &c.top, &c.text, part::VISION_AT, form)
}

/// `vl_tower` of a wrapper's keys `top` over a text model's `text`, the tower's tensors under `at` (nothing: at the top of the names, Cosmos3-Nano's).
fn vl_tower_at(mut d: Described, top: &Map<String, Value>, text: &Map<String, Value>, at: &str, form: VlForm) -> Result<Described> {
    let (deep_ok, ling) = (matches!(form, VlForm::Deep(_)), form == VlForm::Ling);
    let place = if let VlForm::Deep(p) = form { p } else { crate::runtime::kinds::QWEN_IMAGE_PLACE };
    let Some(v) = top.get("vision_config").filter(|v| !v.is_null()) else { return Ok(d) };
    if top.get("language_model_only").and_then(Value::as_bool) == Some(true) {
        return Ok(d);
    }
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let (blocks, hidden, heads, inter) = (k.usize("depth")?, k.usize("hidden_size")?, k.usize("num_heads")?, k.usize("intermediate_size")?);
    let act = act(k.str("hidden_act")?.unwrap_or("gelu_pytorch_tanh"))?;
    let (channels, patch) = (k.opt_usize("in_channels")?.unwrap_or(3), k.usize("patch_size")?);
    let (frames, merge) = (k.opt_usize("temporal_patch_size")?.unwrap_or(2), k.opt_usize("spatial_merge_size")?.unwrap_or(2));
    let (out, positions) = (k.usize("out_hidden_size")?, k.usize("num_position_embeddings")?);
    let deep: Vec<usize> = match k.raw("deepstack_visual_indexes") {
        None => Vec::new(),
        Some(Value::Array(a)) if a.is_empty() => Vec::new(),
        Some(Value::Array(a)) if deep_ok => {
            let at: Vec<usize> = a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect();
            let layers = d.desc.blocks.len() / 2;
            if at.len() != a.len() || at.windows(2).any(|w| w[0] >= w[1]) || at.iter().any(|&b| b >= blocks) || at.len() >= layers {
                return err(format!(
                    "vision_config: deepstack_visual_indexes {a:?}: blocks of the tower's {blocks} in order, and fewer than the text's {layers} layers"
                ));
            }
            at
        }
        Some(x) => return err(format!("vision_config: deepstack_visual_indexes {x}: a tower whose features go into the text's layers too is not supported")),
    };
    // (transformers' newer configs say the tower's rotary: the axial one, its theta; the release's says none, the default's 10,000)
    let theta = match k.raw("rope_parameters") {
        None => 10_000.0,
        Some(Value::Object(o)) => {
            let r = Keys::new(o, "vision_config rope_parameters");
            if r.str("rope_type")?.unwrap_or("axial") != "axial" {
                return err(format!("vision_config: rope_parameters {}: only the axial rotary is supported", Value::Object(o.clone())));
            }
            let t = r.opt_f64("rope_theta")?.unwrap_or(10_000.0);
            r.finish()?;
            t
        }
        Some(x) => return err(format!("vision_config: rope_parameters {x}")),
    };
    if ling && !k.bool("disable_merger_proj", false)? {
        return err("vision_config: disable_merger_proj is not true: a merger with products of its own before the projector is not supported");
    }
    // (a config saved with every key of transformers' base class, Alpamayo 2 Super's: a tower has no head to tie)
    k.raw("tie_word_embeddings");
    k.finish()?;
    // (Ling 3's rows leave the projector at the text's width; `out_hidden_size` is then the merger's row, which its code does not read)
    let row = hidden * merge * merge;
    let (mid, out) = if ling { (d.desc.hidden, d.desc.hidden) } else { (row, out) };
    let table = (positions as f64).sqrt().round() as usize;
    if [blocks, hidden, heads, inter, channels, patch, frames, merge, out].contains(&0)
        || hidden % heads != 0
        || (hidden / heads) % 4 != 0
        || table * table != positions
    {
        return err(format!(
            "vision_config: a tower of {blocks} blocks of {heads} heads over {hidden}, {inter} neurons, {positions} positions (a square table), patches of {channels} x {frames} x {patch} x {patch}, merged {merge} x {merge}: not a tower of this kind"
        ));
    }
    if out != d.desc.hidden {
        return err(format!("vision_config: out_hidden_size {out}, where the text model's rows are {}", d.desc.hidden));
    }
    let image_token = match top.get("image_token_id").and_then(Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: the image token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    if ling {
        ling_sections(&mut d, text)?;
    }
    // (the image's tokens take M-RoPE positions: the text's rotary has sections, interleaved; or Ling 3's, laid as its own code lays them)
    let rope = d.desc.blocks.iter().find_map(|b| if let Body::Mixer(Mixer::Attention(a)) = &b.body { a.rope.clone() } else { None }).or(d.desc.rope.clone());
    // (the flag at the rotary's top, or, where the rotary is a layer type's (North's `rope_parameters` keyed by type), in every type's entry that turns)
    let said = |o: &Value| o.get("mrope_interleaved").and_then(Value::as_bool);
    let interleaved = ling
        || match ["rope_parameters", "rope_scaling"].iter().find_map(|r| text.get(*r).and_then(said)) {
            Some(x) => x,
            None => match text.get("rope_parameters").and_then(Value::as_object) {
                Some(by_type) if deep_ok => {
                    let turning: Vec<&Value> = by_type.values().filter(|e| e.is_object()).collect();
                    !turning.is_empty() && turning.iter().all(|e| said(e) == Some(true))
                }
                _ => false,
            },
        };
    if !rope.as_ref().is_some_and(|r| r.mrope.is_some()) || !interleaved {
        return err(format!("vision_config: a tower whose tokens' positions the text's rotary ({rope:?}) does not turn as interleaved M-RoPE sections"));
    }
    let under = |x: String| if at.is_empty() { x } else { format!("{at}.{x}") };
    let mut own = names::roles(part::VISION, at, 0, |r| !(ling && (r.starts_with("merge_up") || r.starts_with("merge_down"))));
    if ling {
        own.extend(names::roles(part::LING_PROJECTOR, part::LING_PROJECTOR_AT, 0, all));
    }
    let m = row;
    let mut shapes = std::mem::take(&mut d.shapes);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels, frames, patch, patch]),
            ("patch_bias", vec![hidden]),
            ("pos", vec![positions, hidden]),
            ("merge_norm", vec![hidden]),
            ("merge_norm_bias", vec![hidden]),
            ("merge_up", vec![mid, m]),
            ("merge_up_bias", vec![mid]),
            ("merge_down", vec![out, mid]),
            ("merge_down_bias", vec![out]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..blocks)
        .map(|l| {
            let r = names::roles(part::VISION_BLOCK, &under(format!("blocks.{l}")), 0, all);
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("norm1", vec![hidden]),
                    ("norm1_bias", vec![hidden]),
                    ("qkv", vec![3 * hidden, hidden]),
                    ("qkv_bias", vec![3 * hidden]),
                    ("o", vec![hidden, hidden]),
                    ("o_bias", vec![hidden]),
                    ("norm2", vec![hidden]),
                    ("norm2_bias", vec![hidden]),
                    ("up", vec![inter, hidden]),
                    ("up_bias", vec![inter]),
                    ("down", vec![hidden, inter]),
                    ("down_bias", vec![hidden]),
                ],
            );
            r
        })
        .collect();
    // (each deepstack merger's roles, the tower's own: `deep{k}_` and the merger's role)
    for k in 0..deep.len() {
        let r: Vec<(String, Source)> = names::roles(part::VISION_DEEP, &under(format!("deepstack_merger_list.{k}")), 0, all)
            .into_iter()
            .map(|(role, s)| (format!("deep{k}_{role}"), s))
            .collect();
        let shape = |role: &str, s: Vec<usize>| (format!("deep{k}_{role}"), s);
        let want = [
            shape("norm", vec![m]),
            shape("norm_bias", vec![m]),
            shape("up", vec![m, m]),
            shape("up_bias", vec![m]),
            shape("down", vec![out, m]),
            shape("down_bias", vec![out]),
        ];
        let want: Vec<(&str, Vec<usize>)> = want.iter().map(|(r, s)| (r.as_str(), s.clone())).collect();
        shape_roles(&mut shapes, &r, &want);
        own.extend(r);
    }
    d.shapes = shapes;
    d.desc.vision = Some(VisionDesc {
        blocks,
        hidden,
        heads,
        inter,
        act,
        channels,
        patch,
        frames,
        merge,
        out,
        table,
        theta,
        eps: 1e-6,
        image_token,
        deep,
        place,
        mid,
        centred: ling,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    let read = |p: &str| match at.is_empty() {
        true => part::VISION_PARTS.contains(&p),
        false => p.strip_suffix('.') == Some(at),
    };
    d.unread.retain(|p| !read(p) && !(ling && p == &format!("{}.", part::LING_PROJECTOR_AT)));
    Ok(d)
}

/// Ling 3's text model described with its images' positions: every latent attention's rotary, and the model's own, given the config's `mrope_section`
/// ([t, h, w], checked by `ling`), laid as the release's `apply_video_rope` lays them (`Rope::alternate`). A text's rows turn as before: their three
/// positions are one. No sections in the config is refused: the release's code would take [12, 10, 10], whatever the rotary's width.
fn ling_sections(d: &mut Described, text: &Map<String, Value>) -> Result<()> {
    let said = text.get("mrope_section").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect::<Vec<_>>());
    let Some(&[t, h, w]) = said.as_deref() else { return err("vision_config: a tower and no mrope_section, the sections its tokens' positions turn by") };
    let with = |r: &mut Rope| (r.mrope, r.alternate) = (Some([t, h, w]), true);
    d.desc.rope.iter_mut().for_each(with);
    let heads = d.desc.mtp.iter_mut().flat_map(|m| m.blocks.iter_mut());
    for b in d.desc.blocks.iter_mut().chain(heads) {
        if let Body::Mixer(Mixer::Mla(m)) = &mut b.body {
            m.rope.iter_mut().for_each(with);
        }
    }
    Ok(())
}

/// The refusal of a Gemma 4 config whose `layer_types` does not end in a full attention (the description's and the family reader's, `gemma4::ConfigG4`).
pub const LAST_LAYER_NOT_FULL: &str =
    "the last of layer_types is not full_attention: transformers runs the last layer as a full attention whatever the list says, with tensors of that shape";

/// The bases of ModernBERT's two rotary tables where its config says none: the full layers' and the sliding ones' (transformers'
/// `ModernBertConfig.default_theta`).
const MODERNBERT_THETA: [(&str, &str, f64); 2] = [("full_attention", "global_rope_theta", 160_000.0), ("sliding_attention", "local_rope_theta", 10_000.0)];

/// ModernBERT's encoder (transformers' `ModernBertModel`): the token's row through a LayerNorm of its own; each layer an attention and a gated MLP on a plain
/// residual, each after a LayerNorm, the first layer's attention on the residual as it is (the embedding's norm stands for its own); a LayerNorm after the
/// last. The attention is plain heads of hidden / heads, its q, k and v rows of one matrix (`attn.Wqkv`), every layer of `layer_types` (or, where the
/// config lists none, every layer but each `global_attn_every_n_layers`th) over a window reaching `local_attention` / 2 to either side
/// (`Attn::two_sided`), the others over the whole input; a rotary of its own for each of the two. The MLP's gate and up are rows of one matrix (`mlp.Wi`), the gate
/// activated. No product and no norm has a bias (the config's `attention_bias`, `mlp_bias` and `norm_bias` refused where they say otherwise: no release
/// read has one). It reads every token from every other (an encoder's: src/embed.rs `ENCODERS`) and writes no text; the head of a classifier or a masked
/// token's model is not the description's.
fn modernbert(tc: &Map<String, Value>, prefix: &str, mt: &str) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab) = (k.usize("hidden_size")?, k.usize("num_hidden_layers")?, k.usize("vocab_size")?);
    let (heads, inter) = (k.usize("num_attention_heads")?, k.usize("intermediate_size")?);
    if heads == 0 || !d.is_multiple_of(heads) {
        return err(format!("{mt}: a hidden width of {d} for {heads} heads"));
    }
    let hd = d / heads;
    let eps = k.opt_f64("norm_eps")?.unwrap_or(1e-5) as f32;
    let act = act(k.str("hidden_activation")?.unwrap_or("gelu"))?;
    for x in ["attention_bias", "mlp_bias", "norm_bias"] {
        k.expect(x, &Value::Bool(false))?;
    }
    k.expect("tie_word_embeddings", &Value::Bool(true))?;
    // (an encoder whether its config says so or not; the heads' settings, the embedding path's; the training's; `layer_norm_eps` and
    // `position_embedding_type`, which no reader of the class reads)
    for x in ["is_causal", "causal_mask"] {
        k.expect(x, &Value::Bool(false))?;
    }
    for x in [
        "classifier_activation",
        "classifier_bias",
        "classifier_dropout",
        "classifier_pooling",
        "decoder_bias",
        "deterministic_flash_attn",
        "embedding_dropout",
        "gradient_checkpointing",
        "initializer_cutoff_factor",
        "layer_norm_eps",
        "mlp_dropout",
        "pooling",
        "position_embedding_type",
        "reference_compile",
        "repad_logits_with_grad",
        "sparse_pred_ignore_index",
        "sparse_prediction",
    ] {
        k.raw(x);
    }
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let radius = k.opt_usize("local_attention")?.unwrap_or(128) / 2;
    let every = k.opt_usize("global_attn_every_n_layers")?.unwrap_or(3);
    let sliding: Vec<bool> = match k.raw("layer_types") {
        None if every == 0 => return err(format!("{mt}: global_attn_every_n_layers 0")),
        None => (0..layers).map(|l| !l.is_multiple_of(every)).collect(),
        Some(v) => v
            .as_array()
            .ok_or_else(|| Error(format!("{mt}: layer_types is not a list")))?
            .iter()
            .map(|t| match t.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => err(format!("{mt}: layer type {t}")),
            })
            .collect::<Result<_>>()?,
    };
    if sliding.len() != layers {
        return err(format!("{mt}: {} layer_types for {layers} layers", sliding.len()));
    }
    // (each kind of layer's rotary: `rope_parameters` of its kind, its base there, else the config's older key, else the class's own)
    k.expect("rope_scaling", &Value::Null)?;
    let params = match k.raw("rope_parameters") {
        None => None,
        Some(Value::Object(o)) => Some(o),
        Some(v) => return err(format!("{mt}: rope_parameters {v}")),
    };
    let mut ropes = Vec::with_capacity(2);
    for (kind, older, theta) in MODERNBERT_THETA {
        let older = k.opt_f64(older)?.unwrap_or(theta);
        let mut p = match params.and_then(|o| o.get(kind)).filter(|v| !v.is_null()) {
            None => Map::new(),
            Some(Value::Object(o)) => o.clone(),
            Some(v) => return err(format!("{mt}: rope_parameters.{kind} {v}")),
        };
        p.entry("rope_theta").or_insert_with(|| older.into());
        ropes.push(rope(&p, hd, max_pos, &format!("{mt} rope_parameters.{kind}"))?);
    }
    let n = Norm { kind: NormKind::Layer, ..Norm::rms(eps) };
    let (mut blocks, mut roles, mut shapes) = (Vec::with_capacity(2 * layers), Vec::with_capacity(2 * layers), std::collections::BTreeMap::new());
    for (l, &sliding) in sliding.iter().enumerate() {
        let p = names::MODERNBERT.layer(prefix, l);
        let t = |x: &str| Source::Tensor(format!("{p}.{x}.weight"));
        let cut = |x: &str, i: usize, w: usize| Source::RowsOf(format!("{p}.{x}.weight"), vec![(i * w, (i + 1) * w)]);
        let a = Attn {
            heads,
            kv_heads: heads,
            head_dim: hd,
            v_head_dim: hd,
            // (the keys within the radius on either side, the query's own among them)
            window: sliding.then_some(radius + 1),
            sinks: false,
            rope: Some(ropes[sliding as usize].clone()),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: sliding,
            block: None,
        };
        let (first, norm) = (l == 0, |x: &str| ("norm_in".to_string(), t(x)));
        let norm_in = if first { Norm::identity() } else { n };
        let mut r: Vec<(String, Source)> = (!first).then(|| norm("attn_norm")).into_iter().collect();
        r.extend(["q", "k", "v"].iter().enumerate().map(|(i, x)| (x.to_string(), cut("attn.Wqkv", i, d))));
        r.push(("o".into(), t("attn.Wo")));
        blocks.push(Block { norm_in, body: Body::Mixer(Mixer::Attention(a)), norm_out: None, residual: Residual::Add });
        roles.push(r);
        let f = vec![
            norm("mlp_norm"),
            ("gate".to_string(), cut("mlp.Wi", 0, inter)),
            ("up".to_string(), cut("mlp.Wi", 1, inter)),
            ("down".to_string(), t("mlp.Wo")),
        ];
        blocks.push(Block { norm_in: n, body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: None, residual: Residual::Add });
        roles.push(f);
        if !first {
            shapes.insert(format!("{p}.attn_norm.weight"), vec![d]);
        }
        for (x, s) in
            [("attn.Wqkv", vec![3 * d, d]), ("attn.Wo", vec![d, d]), ("mlp_norm", vec![d]), ("mlp.Wi", vec![2 * inter, d]), ("mlp.Wo", vec![d, inter])]
        {
            shapes.insert(format!("{p}.{x}.weight"), s);
        }
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: Some(n), streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head {
            tied: true,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::None,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, &names::MODERNBERT, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    shape_roles(&mut shapes, &out.extra, &[("embed_norm", vec![d])]);
    out.shapes = shapes;
    Ok(out)
}

/// The models a Gemma 4 description reads: Gemma 4's text model, or EmbeddingGemma 2's text encoder (`gemma4_as`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum G4Form {
    Gemma4,
    EmbeddingGemma2,
}

fn gemma4(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    gemma4_as(tc, prefix, mt, tied_top, G4Form::Gemma4)
}

/// Gemma 4's text model, or (`G4Form::EmbeddingGemma2`) EmbeddingGemma 2's text encoder (transformers' `EmbeddingGemma2TextModel`): Gemma 4's layers
/// (sandwich norms, q and k norms with weights and a weightless v norm, scale 1, the layer scalar after the per-layer branch), read both ways by its
/// embedding pass (an encoder's: no causal mask), its sliding layers' window two-sided (`Attn::two_sided`: the release's `sliding_window` is the
/// inclusive radius, so the window is one more), its global layers' head and key-value heads from `per_layer_config` (512 and 1, the keys their own
/// products), its per-layer inputs projection-only (`PerLayerIn::own` false: the normed projection of the scaled embedding, no table, no blend), the
/// branch under `ple_block.` and the projection and its norm under `ple.`. The projection to `embedding_dim` after the final norm is the embedding
/// path's (src/embed.rs `Spec::read`), not the description's; the vision and audio towers are left by name.
fn gemma4_as(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, form: G4Form) -> Result<Described> {
    let eg2 = form == G4Form::EmbeddingGemma2;
    let k = Keys::new(tc, mt);
    // (transformers' Gemma 4 ties the head to the embedding unless the config says otherwise, where Llama and Qwen default to a head of their own)
    let (d, layers, vocab, eps, tied) = common(&k, tied_top.or(Some(true)))?;
    let (heads, kv, hd) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?, k.usize("head_dim")?);
    // the global layers' head dim and KV heads: the release's keys, or (transformers 5.18 writes these instead) `per_layer_config`
    let per = match k.raw("per_layer_config") {
        Some(Value::Object(o)) => Some(o),
        Some(v) => return err(format!("{mt}: per_layer_config {v}")),
        None => None,
    };
    let per_first = |key: &str| per.and_then(|o| o.values().find_map(|v| v.get(key).and_then(|x| x.as_u64()))).map(|x| x as usize);
    // (with neither, the config class's own: 512, whatever the sliding layers' head is)
    let ghd = k.opt_usize("global_head_dim")?.or(per_first("head_dim")).unwrap_or(if per.is_some() { hd } else { 512 });
    let k_eq_v = k.bool("attention_k_eq_v", false)?;
    // (EmbeddingGemma 2's global layers: fewer key-value heads, each its own keys and values, as per_layer_config says)
    let gkv = if k_eq_v || eg2 { k.opt_usize("num_global_key_value_heads")?.or(per_first("num_key_value_heads")).unwrap_or(kv) } else { kv };
    k.opt_usize("num_global_key_value_heads")?;
    let window = k.usize("sliding_window")?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("enable_moe_block", &Value::Bool(false))?;
    // per-layer inputs (E2B, E4B): `ple` values a layer for each token, from a second table of `vocab_size_per_layer_input` rows
    let ple = k.opt_usize("hidden_size_per_layer_input")?.unwrap_or(0);
    let ple_vocab = k.opt_usize("vocab_size_per_layer_input")?;
    // (EmbeddingGemma 2: the width its embedding path projects the pooled vector to, and its projection-only per-layer inputs)
    // (and the pooling, where a GGUF of it gives the config: the embedding path's)
    if eg2 {
        k.raw("pooling");
    }
    if eg2 && (k.usize("embedding_dim")? == 0 || ple == 0 || ple_vocab.is_some()) {
        return err(format!("{mt}: an encoder of no embedding width, or per-layer inputs of {ple} values from a table ({ple_vocab:?} rows)"));
    }
    // KV sharing (E2B, E4B): the last `shared` layers' queries attend to the keys and values of the last earlier layer of their type; with the
    // double-wide MLP those layers' intermediate width is twice the config's
    let shared = k.opt_usize("num_kv_shared_layers")?.unwrap_or(0);
    let wide = k.bool("use_double_wide_mlp", false)?;
    for x in ["num_experts", "top_k_experts", "moe_intermediate_size"] {
        k.expect(x, &Value::Null)?;
    }
    if k.str("use_bidirectional_attention")? == Some("all") {
        return err(format!("{mt}: bidirectional attention for text is not supported"));
    }
    let inter = k.usize("intermediate_size")?;
    let act = act(k.str("hidden_activation")?.or(k.str("hidden_act")?).unwrap_or("gelu_pytorch_tanh"))?;
    let softcap = k.opt_f64("final_logit_softcapping")?.map(|v| v as f32);
    let rps = match k.raw("rope_parameters") {
        Some(Value::Object(o)) => o,
        _ => return err(format!("{mt}: no rope_parameters per layer type")),
    };
    let rope_of = |ty: &str, head: usize| -> Result<Rope> {
        match rps.get(ty) {
            Some(Value::Object(o)) => rope(o, head, max_pos, &format!("{mt} rope_parameters.{ty}")),
            _ => err(format!("{mt}: no rope_parameters for {ty}")),
        }
    };
    let types: Vec<String> = k
        .raw("layer_types")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("{mt}: no layer_types")))?
        .iter()
        .map(|x| x.as_str().unwrap_or("").to_string())
        .collect();
    if types.len() != layers {
        return err(format!("{mt}: {} layer_types for {layers} layers", types.len()));
    }
    // (transformers' config class makes the last layer a full attention whatever the list says: a list that ends otherwise is not the model it runs)
    if types.last().is_some_and(|t| t != "full_attention") {
        return err(format!("{mt}: {LAST_LAYER_NOT_FULL}"));
    }
    let (sl, gl) = (rope_of("sliding_attention", hd)?, rope_of("full_attention", ghd)?);
    // transformers writes the global layers' head dim and KV heads again per layer; they must agree
    if let Some(per) = per {
        for (l, o) in per {
            let i: usize = l.parse().map_err(|_| Error(format!("{mt}: per_layer_config key {l}")))?;
            let (h, n) = (o.get("head_dim").and_then(|v| v.as_u64()), o.get("num_key_value_heads").and_then(|v| v.as_u64()));
            if types.get(i).map(String::as_str) != Some("full_attention")
                || h.is_some_and(|h| h as usize != ghd)
                || n.is_some_and(|n| n as usize != gkv)
                || o.as_object().is_none_or(|m| m.len() > 2)
            {
                return err(format!("{mt}: per_layer_config for layer {l} ({o:?}) is not the global layers' shape"));
            }
        }
    }
    if shared >= layers {
        return err(format!("{mt}: {shared} of {layers} layers share keys and values, where an earlier layer of each type must make them"));
    }
    let first_shared = layers - shared;
    // (each shared layer's store: the last layer before the shared ones of its type, by its attention block: a layer is an attention and an MLP block, and with per-layer
    // inputs their branch)
    let a_layer = if ple > 0 { 3 } else { 2 };
    let store = |l: usize| -> Result<Option<usize>> {
        if l < first_shared {
            return Ok(None);
        }
        match types[..first_shared].iter().rposition(|t| *t == types[l]) {
            Some(j) => Ok(Some(a_layer * j)),
            None => err(format!("{mt}: layer {l} ({}) shares keys and values, and no earlier layer of its type makes them", types[l])),
        }
    };
    let n = Norm::rms(eps);
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    let mut unread = Vec::new();
    for (l, ty) in types.iter().enumerate() {
        let sliding = match ty.as_str() {
            "sliding_attention" => true,
            "full_attention" => false,
            o => return err(format!("{mt}: layer type {o} at layer {l}")),
        };
        let kv_from = store(l)?;
        let inter = if wide && kv_from.is_some() { 2 * inter } else { inter };
        let (h, kvh, kev) = if sliding { (hd, kv, false) } else { (ghd, gkv, k_eq_v) };
        let a = Attn {
            heads,
            kv_heads: kvh,
            head_dim: h,
            v_head_dim: h,
            // (EmbeddingGemma 2's window: the keys within the radius on either side, the query's own among them)
            window: sliding.then_some(if eg2 { window + 1 } else { window }),
            sinks: false,
            rope: Some(if sliding { sl.clone() } else { gl.clone() }),
            q_norm: Some(n),
            k_norm: Some(n),
            v_norm: Some(Norm::rms_bare(eps)),
            gate: None,
            softcap: None,
            bias: false,
            scale: 1.0,
            k_eq_v: kev,
            indexer: None,
            // (the release's class takes torch's scaled-dot-product attention where nothing else is asked for: its scores stay f32)
            rounding: AttnRounding::Sdpa,
            kv_from,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: eg2 && sliding,
            block: None,
        };
        let p = names::GEMMA.layer(prefix, l);
        let own_kv = kv_from.is_none();
        let r = [
            names::roles(part::ATTN, &p, 0, |r| !r.ends_with("_bias") && !(kev && r == "v") && (own_kv || !matches!(r, "k" | "v" | "k_norm"))),
            names::roles(part::GEMMA_ATTN_OUT, &p, 0, all),
        ]
        .concat();
        // (a shared layer's checkpoint may still hold its key and value products and k norm: not read)
        if !own_kv {
            unread.extend(["k_proj.", "v_proj.", "k_norm."].map(|t| format!("{p}.self_attn.{t}")));
        }
        // (with per-layer inputs the layer scalar follows their branch, the MLP's residual a plain add)
        let f = names::roles(part::GEMMA_MLP, &p, 0, |r| ple == 0 || r != "res_scale");
        // (the shapes: each matrix [rows, columns] as the layer's heads and widths make it, each norm and scalar its width)
        shape_roles(
            &mut shapes,
            &r,
            &[
                ("norm_in", vec![d]),
                ("q", vec![heads * h, d]),
                ("k", vec![kvh * h, d]),
                ("v", vec![kvh * h, d]),
                ("o", vec![d, heads * h]),
                ("q_norm", vec![h]),
                ("k_norm", vec![h]),
                ("norm_out", vec![d]),
            ],
        );
        shape_roles(
            &mut shapes,
            &f,
            &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter]), ("norm_out", vec![d]), ("res_scale", vec![1])],
        );
        blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Attention(a)), norm_out: Some(n), residual: Residual::Add });
        roles.push(r);
        let mlp_res = if ple == 0 { Residual::AddThenScale } else { Residual::Add };
        blocks.push(Block { norm_in: n, body: Body::Ffn(Ffn::Mlp(gated(act))), norm_out: Some(n), residual: mlp_res });
        roles.push(f);
        if ple > 0 {
            let g = names::roles(if eg2 { part::EG2_PER_LAYER } else { part::GEMMA_PER_LAYER }, &p, 0, all);
            shape_roles(&mut shapes, &g, &[("gate", vec![ple, d]), ("proj", vec![d, ple]), ("norm_out", vec![d]), ("res_scale", vec![1])]);
            let norm_in = Norm { kind: NormKind::Identity, weight: NormWeight::None, eps, rounding: Rounding::F32 };
            blocks.push(Block { norm_in, body: Body::PerLayer(PerLayer { layer: l, act }), norm_out: Some(n), residual: Residual::AddThenScale });
            roles.push(g);
        }
    }
    let per_layer = (ple > 0).then(|| PerLayerIn {
        dim: ple,
        layers,
        vocab: ple_vocab.unwrap_or(vocab),
        norm: n,
        own: !eg2,
        table: if eg2 { TableAt::Gpu } else { TableAt::Host },
    });
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: (d as f32).sqrt(), norm: None, streams: 1, per_layer, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        // (the release's head is bf16: transformers soft-caps `lm_head`'s bf16 logits by three bf16 operations)
        head: Head { tied, softcap, scale: 1.0, collapse: Collapse::None, rounding: Rounding::Twice, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, if eg2 { &names::EMBEDDING_GEMMA2 } else { &names::GEMMA }, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(pl) = per_layer {
        let x = names::roles(if eg2 { part::EG2_PER_LAYER_IN } else { part::GEMMA_PER_LAYER_IN }, prefix.trim_end_matches('.'), 0, all);
        shape_roles(&mut shapes, &x, &[("ple_embed", vec![pl.vocab, layers * ple]), ("ple_proj", vec![layers * ple, d]), ("ple_norm", vec![ple])]);
        out.extra.extend(x);
    }
    out.shapes = shapes;
    out.unread.extend(unread);
    Ok(out)
}

/// FP8 block quantization as released (`quantization_config`): which matrices hold FP8 and their block.
struct Fp8 {
    block: usize,
    skip: Vec<String>,
}

impl Fp8 {
    fn parse(q: Option<&Value>, what: &str) -> Result<Option<Fp8>> {
        let Some(q) = q.and_then(|v| v.as_object()) else { return Ok(None) };
        let method = q.get("quant_method").and_then(|v| v.as_str()).unwrap_or("fp8");
        let fmt = q.get("fmt").and_then(|v| v.as_str()).unwrap_or("e4m3");
        if method != "fp8" || fmt != "e4m3" {
            return err(format!("{what}: quantization {method} {fmt} is not supported"));
        }
        let block = match q.get("weight_block_size") {
            Some(Value::Array(a)) if a.len() == 2 && a[0] == a[1] => a[0].as_u64().unwrap_or(128) as usize,
            Some(v) => return err(format!("{what}: weight_block_size {v}")),
            // (no block size: one scale a tensor or a channel, not the block scales the loaders read; refused, as the GLM loader refuses it)
            None => return err(format!("{what}: FP8 with no weight_block_size (scales a tensor or a channel) is not supported: block scales are")),
        };
        let skip = q
            .get("modules_to_not_convert")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        Ok(Some(Fp8 { block, skip }))
    }

    /// Whether the matrix `w` (`x.weight`, the language model's prefix dropped as the config lists modules) is FP8.
    fn holds(&self, w: &str) -> bool {
        let m = w.strip_suffix(".weight").unwrap_or(w).replace("language_model.", "");
        !self.skip.iter().any(|s| names_it(s, &m))
    }
}

/// Whether the module `s` of a config's list is the module `m`, its last names or its first: a whole name each time, `mlp` and not `my_mlp`. (With no text made: a release with FP8 experts asks this of
/// each of its experts' matrices for each module of the list, millions of times.)
fn names_it(s: &str, m: &str) -> bool {
    m.strip_suffix(s).is_some_and(|before| before.is_empty() || before.ends_with('.')) || m.strip_prefix(s).is_some_and(|after| after.starts_with('.'))
}

/// The layer kinds of a GLM config, from transformers' keys (`layer_types`) or the release's (`linear_attn_config`). With neither, the config class's
/// own schedule: GLM-5.3-Flash's (`flash`) the Kimi delta attention on every layer but each fourth (idx % 4 != 3, as `Glm5NextTextConfig` fills
/// `layer_types` in, and as the family's reader `glm::ConfigGlm` does); `glm_moe_dsa` has the latent attention alone.
fn glm_types(k: &Keys, layers: usize, mt: &str, flash: bool) -> Result<Vec<bool>> {
    if let Some(Value::Array(a)) = k.raw("layer_types") {
        let t: Vec<bool> = a
            .iter()
            .map(|x| match x.as_str() {
                Some("linear_attention") => Ok(true),
                Some("indexed_attention" | "deepseek_sparse_attention" | "full_attention") => Ok(false),
                o => err(format!("{mt}: layer type {o:?}")),
            })
            .collect::<Result<_>>()?;
        if t.len() < layers {
            return err(format!("{mt}: {} layer_types for {layers} layers", t.len()));
        }
        return Ok(t[..layers].to_vec());
    }
    Ok((0..layers).map(|l| flash && l % 4 != 3).collect())
}

/// Each layer's indexer, `full` (its own) or `shared` (the picks of the layer before), as transformers' GlmMoeDsaConfig reads them: `indexer_types` where the
/// config lists them; else the schedule they are made from, `index_topk_pattern` (a string of F and S, or a list), else `index_topk_freq` and
/// `index_skip_topk_offset` (layer i's own where max(i - offset + 1, 0) is a multiple of freq; 1 and 2 where absent). A config with neither: every one full.
fn indexer_types(k: &Keys, layers: usize, mt: &str) -> Result<Vec<String>> {
    let pattern = k.raw("index_topk_pattern").filter(|v| !v.is_null());
    let (freq, offset) = (k.opt_usize("index_topk_freq")?, k.opt_usize("index_skip_topk_offset")?);
    let kind = |x: &Value| match x.as_str() {
        Some(t @ ("full" | "shared")) => Ok(t.to_string()),
        Some("F") => Ok("full".to_string()),
        Some("S") => Ok("shared".to_string()),
        o => err(format!("{mt}: an indexer of type {o:?}")),
    };
    let types: Vec<String> = match (k.raw("indexer_types").filter(|v| !v.is_null()), pattern) {
        (Some(Value::Array(a)), _) => a.iter().map(kind).collect::<Result<_>>()?,
        (Some(v), _) => return err(format!("{mt}: indexer_types {v}")),
        (None, Some(Value::String(p))) => p.chars().map(|c| kind(&Value::from(c.to_string()))).collect::<Result<_>>()?,
        (None, Some(Value::Array(a))) => a.iter().map(kind).collect::<Result<_>>()?,
        (None, Some(v)) => return err(format!("{mt}: index_topk_pattern {v}")),
        (None, None) if freq.is_none() && offset.is_none() => return Ok(Vec::new()),
        (None, None) => {
            let (f, o) = (freq.unwrap_or(1).max(1), offset.unwrap_or(2));
            (0..layers).map(|i| if (i + 1).saturating_sub(o) % f == 0 { "full" } else { "shared" }.to_string()).collect()
        }
    };
    if types.first().is_some_and(|t| t == "shared") {
        return err(format!("{mt}: the first layer's indexer is shared, with no layer before it to take picks from"));
    }
    Ok(types)
}

/// The key of Glyd's own by which a test model of the GLM layout or of Ling's says a looped span (`test_looped`). No release has it.
#[cfg(feature = "dev")]
pub const TEST_LOOPED_KEY: &str = "glyd_test_looped";

/// A looped span of a test model of the GLM layout on plain residuals (`glm_moe_dsa`) or of Ling's (`bailing_hybrid`), by a key of Glyd's own that no
/// release has (`TEST_LOOPED_KEY`): `{"layers": [a, b], "passes": n, "between": "as_is" | "final_norm" | "final_norm_plus_entry"}`, decoder layers a..b
/// run n times over the same weights (`kinds::Looped` over their blocks, keys and values a pass and a recurrent layer's state a pass: `PassCache::Own`).
/// It is how the logits checks' made-up models of the layouts with a looped run (`glm-looped`, `ling-looped`) say their loops, so that every reader of
/// their directories (the CPU reference, kindcheck, the loader, the planner) describes them alike. A development build's alone: a release build reads no such key, and refuses it as a key no builder understands. None where the key is
/// absent. A release that loops its layers says so by keys of its own, read from its authors' code when it comes; none is guessed here.
#[cfg(feature = "dev")]
fn test_looped(k: &Keys, mt: &str, streams: bool, layers: usize) -> Result<Option<Looped>> {
    let Some(v) = k.raw(TEST_LOOPED_KEY) else { return Ok(None) };
    let what = format!("{mt}: {TEST_LOOPED_KEY}");
    if streams {
        return err(format!("{what}: a test model's looped span on residual streams, which no reader runs"));
    }
    let o = v.as_object().ok_or_else(|| Error(format!("{what} is not an object")))?;
    if let Some(x) = o.keys().find(|x| !["layers", "passes", "between"].contains(&x.as_str())) {
        return err(format!("{what}: {x} is not one of its keys (layers, passes, between)"));
    }
    let count = |x: &Value| x.as_u64().map(|n| n as usize);
    let span = match o.get("layers").and_then(Value::as_array).map(|a| a.iter().map(count).collect::<Option<Vec<usize>>>()) {
        Some(Some(s)) if s.len() == 2 => (s[0], s[1]),
        _ => return err(format!("{what}: layers is not [first, end]")),
    };
    let passes = o.get("passes").and_then(count).ok_or_else(|| Error(format!("{what}: passes is not a count")))?;
    let between = match o.get("between").and_then(Value::as_str) {
        Some("as_is") => Between::AsIs,
        Some("final_norm") => Between::FinalNorm,
        Some("final_norm_plus_entry") => Between::FinalNormPlusEntry,
        x => return err(format!("{what}: between is {x:?}, not as_is, final_norm or final_norm_plus_entry")),
    };
    let lp = Looped { blocks: (2 * span.0, 2 * span.1), passes, between, cache: PassCache::Own };
    lp.held_by(2 * layers).map_err(|e| e.context(&what))?;
    Ok(Some(lp))
}

fn glm(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, quant: Option<&Value>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let flash = mt != "glm_moe_dsa";
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("mlp_bias", &Value::Bool(false))?;
    k.raw("quantization_config");
    let fp8 = Fp8::parse(quant, mt)?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    if let Some(sf) = k.str("scoring_func")? {
        if sf != "sigmoid" {
            return err(format!("{mt}: scoring_func {sf}"));
        }
    }
    if let Some(tm) = k.str("topk_method")? {
        if tm != "noaux_tc" {
            return err(format!("{mt}: topk_method {tm}"));
        }
    }
    k.expect("moe_router_dtype", &Value::from("float32"))?;
    k.expect("moe_layer_freq", &Value::from(1))?;
    k.opt_usize("ep_size")?;
    let types = glm_types(&k, layers, mt, flash)?;
    // the release's linear-attention block (else transformers' keys)
    let lac = match k.raw("linear_attn_config") {
        Some(Value::Object(o)) => Some(o),
        _ => None,
    };
    let lin_num = |a: &str, b: &str| -> Result<Option<usize>> {
        match lac.and_then(|o| o.get(a)).and_then(|v| v.as_u64()) {
            Some(v) => Ok(Some(v as usize)),
            None => k.opt_usize(b),
        }
    };
    // (the release's block lists the delta attention's layers; a block that does not leaves the class's schedule, `glm_types`)
    let types = match lac.and_then(|o| o.get("kda_layers")).and_then(|v| v.as_array()) {
        Some(a) if k.m.get("layer_types").is_none() => {
            let kda: BTreeSet<u64> = a.iter().filter_map(|x| x.as_u64()).collect();
            (0..layers).map(|l| kda.contains(&(l as u64))).collect()
        }
        _ => types,
    };
    // (the forget gate's lower bound by transformers' rule, `glm::gate_bound`: a key absent and a key null are told apart; none: the softplus decay)
    let given = |v: Option<&Value>, what: &str| -> Result<crate::runtime::config::Given<f64>> {
        use crate::runtime::config::Given;
        match v {
            None => Ok(Given::Missing),
            Some(Value::Null) => Ok(Given::Null),
            Some(x) => x.as_f64().map(Given::Some).ok_or_else(|| Error(format!("{mt}: {what} is not a number"))),
        }
    };
    k.raw("linear_lower_bound");
    let flat = given(k.m.get("linear_lower_bound"), "linear_lower_bound")?;
    let block = match lac {
        Some(o) => {
            let safe = match o.get("safe_gate") {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_bool().ok_or_else(|| Error(format!("{mt}: linear_attn_config.safe_gate is not true or false")))?),
            };
            Some((given(o.get("gate_lower_bound"), "linear_attn_config.gate_lower_bound")?, safe))
        }
        None => None,
    };
    let bound = crate::glm::gate_bound(&flat, block.as_ref().map(|(b, s)| (b, *s)));
    let lin = Linear {
        kind: LinearKind::KimiDelta,
        k_heads: lin_num("num_heads", "linear_num_heads")?.unwrap_or(0),
        v_heads: lin_num("num_heads", "linear_num_heads")?.unwrap_or(0),
        k_dim: lin_num("head_dim", "linear_head_dim")?.unwrap_or(0),
        v_dim: lin_num("head_dim", "linear_head_dim")?.unwrap_or(0),
        conv: lin_num("short_conv_kernel_size", "linear_conv_kernel_dim")?.unwrap_or(4),
        decay: match bound {
            Some(b) => Decay::Bounded(b as f32),
            None => Decay::Softplus,
        },
        gate_act: Act::Sigmoid,
        norm_eps: eps,
        state_f32: true,
        rounding: LinearRounding::F32,
    };
    if types.iter().any(|&t| t) && lin.k_heads == 0 {
        return err(format!("{mt}: linear-attention layers without their heads"));
    }
    // the latent attention
    let (heads, nope, rd, vd, kvl) = (
        k.usize("num_attention_heads")?,
        k.usize("qk_nope_head_dim")?,
        k.opt_usize("qk_rope_head_dim")?.unwrap_or(0),
        k.usize("v_head_dim")?,
        k.usize("kv_lora_rank")?,
    );
    k.opt_usize("num_key_value_heads")?;
    k.opt_usize("qk_head_dim")?;
    k.opt_usize("head_dim")?;
    let q_lora = k.opt_usize("q_lora_rank")?;
    let nope_only = k.bool("mla_use_nope", rd == 0)?;
    let rope = if rd > 0 && !nope_only {
        let mut r = match k.raw("rope_parameters") {
            Some(Value::Object(o)) => rope(o, rd, max_pos, &format!("{mt} rope_parameters"))?,
            _ => legacy_rope(&k, rd, max_pos)?,
        };
        r.style = RopeStyle::Interleaved;
        Some(r)
    } else {
        k.raw("rope_parameters");
        k.raw("rope_theta");
        None
    };
    let mut scale = ((nope + rd) as f32).powf(-0.5);
    if let Some(Rope { scaling: RopeScaling::Yarn { factor, mscale_all_dim: Some(m), .. }, .. }) = &rope {
        let ms = if *factor <= 1.0 { 1.0 } else { 0.1 * m * factor.ln() + 1.0 };
        scale *= (ms * ms) as f32;
    }
    let mla_eps = if flash { eps } else { 1e-6 };
    let (ih, idim, itop) = (k.opt_usize("index_n_heads")?, k.opt_usize("index_head_dim")?, k.opt_usize("index_topk")?);
    // (GLM-5.3-Flash's pools: transformers' Glm5NextTextConfig has 16 where the key is absent; GLM-5.3's indexer keys a token each)
    let pool = k.opt_usize("index_kpool")?.unwrap_or(if flash { 16 } else { 1 });
    // (the releases' flags of the one form this builder describes: the rotary of the attention and of the indexer in interleaved pairs (2i, 2i + 1), as
    // transformers' GlmMoeDsaAttention and GlmMoeDsaIndexer turn them whatever the flags say; the pools' keys the gated softmax of their tokens' keys, and
    // the open pool's tokens attended to beside the picked pools (Glm5NextTextIndexer). A flag of another form is refused where it changes what is computed:
    // no rotary, no rotated indexer channels, keys a token each. index_share_for_mtp_iteration is the draft head's: drafting only, either way)
    k.bool("index_share_for_mtp_iteration", true)?;
    for (x, applies, form) in [
        ("rope_interleave", rope.is_some(), "a rotary in halves (i, i + d/2): the latent attention turns interleaved pairs (2i, 2i + 1)"),
        (
            "indexer_rope_interleave",
            rope.is_some() && idim.is_some(),
            "an indexer's rotary in halves (i, i + d/2): the indexer turns interleaved pairs (2i, 2i + 1)",
        ),
        ("index_kpool_compress", pool > 1, "pools whose keys are not the gated softmax of their tokens' keys"),
        ("index_kpool_always_select_tail", pool > 1, "picks without the open pool's tokens"),
    ] {
        if !k.bool(x, true)? && applies {
            return err(format!("{mt}: {x} = false ({form}) is not supported: the engine runs {x} = true"));
        }
    }
    let itypes = indexer_types(&k, layers, mt)?;
    // the feed-forward
    let first_dense = k.opt_usize("first_k_dense_replace")?;
    let mlp_types: Option<Vec<bool>> = k.raw("mlp_layer_types").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_str() == Some("sparse")).collect());
    let dense_inter = k.usize("intermediate_size")?;
    let moe_inter = k.usize("moe_intermediate_size")?;
    // (absent keys at the config classes' defaults, which is what the reference engines run, their configs being read through those classes:
    // `swiglu_limit` 10 in GLM-5.3-Flash's, `routed_scaling_factor` 2.5 in both)
    let clamp = if flash { Some(Clamp::Gate(k.opt_f64("swiglu_limit")?.unwrap_or(10.0) as f32)) } else { None };
    let mlp = Mlp { act, gated: true, bias: false, clamp, scales: None, norm: None, out_scale: false, conv: None };
    let ne = k.usize("n_routed_experts")?;
    let ng = k.opt_usize("n_group")?.unwrap_or(1);
    let tg = k.opt_usize("topk_group")?.unwrap_or(1);
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: (ng > 1).then_some((ng, tg)),
            top_k: k.usize("num_experts_per_tok")?,
            renorm: k.bool("norm_topk_prob", true)?,
            scale: k.opt_f64("routed_scaling_factor")?.unwrap_or(2.5) as f32,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: mlp,
        shared: (k.opt_usize("n_shared_experts")?.unwrap_or(0) > 0).then_some(mlp),
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let shared_inter = moe_inter * k.opt_usize("n_shared_experts")?.unwrap_or(0);
    // the residual streams (GLM-5.3-Flash)
    let streams = if flash && k.bool("mhc", true)? {
        Some(StreamsP {
            lagged: false,
            eps_outside: false,
            apart: None,
            streams: k.opt_usize("hc_mult")?.unwrap_or(4),
            sinkhorn_iters: k.opt_usize("hc_sinkhorn_iters")?.unwrap_or(20),
            eps: k.opt_f64("hc_eps")?.unwrap_or(1e-6) as f32,
            norm_eps: eps,
            rounding: Rounding::Twice,
        })
    } else {
        None
    };
    let mtp_layers = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(0);
    // (the RMS norms round as the release's do, Glm5NextTextRMSNorm and GlmMoeDsaRMSNorm in bf16: the normed value to bf16, times the bf16 weight, rounded:
    // the blocks', the final one, the latent attention's q and key-value latents')
    let n = Norm { rounding: Rounding::Twice, ..Norm::rms(eps) };
    // (the matrices a release holds in FP8: those of these roles that its quantization_config does not leave out; a layer's experts as its first expert's)
    let held = |w: &str| fp8.as_ref().is_some_and(|f| f.holds(w));
    let mark = |r: &[(String, Source)], out: &mut BTreeSet<String>| {
        for (role, src) in r {
            if !FP8_ROLES.contains(&role.as_str()) {
                continue;
            }
            match src {
                Source::Tensor(w) if held(w) => {
                    out.insert(w.clone());
                }
                Source::Experts(e) => out.extend(e.first().into_iter().flatten().filter(|w| held(w)).cloned()),
                _ => {}
            }
        }
        let first = r.iter().find_map(|(role, s)| match s {
            Source::Experts(e) if role == "experts_gate_up" => e.first().and_then(|x| x.first()),
            _ => None,
        });
        if first.is_some_and(|w| held(w)) {
            out.extend(r.iter().filter(|(role, _)| role.starts_with("experts_")).flat_map(|(_, s)| s.names()));
        }
    };
    let mut fp8set = BTreeSet::new();
    // (the shapes of the tensors the full-size layout reads, which a loader by the kinds and a random model take: the norms, the latent attention and its
    // indexer, the experts, the dense MLP; the streams' too. Not yet the delta attention's)
    let mut shapes = std::collections::BTreeMap::new();
    let hc = streams.map(|s| s.streams).unwrap_or(0);
    let hc_shapes = [("hc_fn", vec![(2 + hc) * hc, hc * d]), ("hc_base", vec![(2 + hc) * hc]), ("hc_scale", vec![3])];
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    // (the draft layers after the model's, GLM-5.3's: each a draft head of DeepSeek-V3's form (`MtpInput::Joined`), its block a latent attention with an
    // indexer of its own, then the experts, on a plain residual; GLM-5.3-Flash's sits in a model of streams and is left unread)
    let drafts = if streams.is_none() { mtp_layers } else { 0 };
    let (mut head_blocks, mut head_roles) = (Vec::new(), Vec::new());
    for (l, is_lin) in types.iter().copied().chain(std::iter::repeat_n(false, drafts)).enumerate() {
        let (blocks, roles) = if l < layers { (&mut blocks, &mut roles) } else { (&mut head_blocks, &mut head_roles) };
        let p = names::HF.layer(prefix, l);
        let residual = |table: names::Roles, r: &mut Vec<(String, Source)>| -> Residual {
            match streams {
                Some(s) => {
                    r.extend(names::roles(table, &p, 0, all));
                    Residual::Streams(s)
                }
                None => Residual::Add,
            }
        };
        let mut r = names::roles(part::NORM_IN, &p, 0, all);
        let mixer = if is_lin {
            r.extend(but(part::KDA, &p, 0, &["gate"]));
            Mixer::Linear(lin.clone())
        } else {
            let q = if q_lora.is_some() { "q" } else { "q_a q_a_norm q_b" };
            r.extend(names::roles(part::MLA, &p, 0, |x| x != "g" && !q.split(' ').any(|y| y == x)));
            let shared = itypes.get(l).is_some_and(|s| s == "shared");
            let indexer = match (ih, idim, itop) {
                (Some(h), Some(dim), Some(top)) => {
                    if !shared {
                        r.extend(names::roles(part::MLA_INDEXER, &p, 0, |x| flash || !x.starts_with("indexer_pool")));
                    }
                    // (with a rotary the indexer's queries and keys turn their first channels by it too: transformers' GlmMoeDsaIndexer)
                    let turned = if rope.is_some() { rd } else { 0 };
                    if turned > dim {
                        return err(format!("{mt}: an indexer of heads of {dim} under a rotary of {turned} channels"));
                    }
                    Some(Indexer {
                        heads: h,
                        head_dim: dim,
                        top_k: top,
                        block: pool,
                        shared,
                        form: IndexForm::LAYER_KEYS,
                        rope: turned,
                        q_in: None,
                        pos_scale: false,
                        rope_tail: false,
                        key_eps_other: None,
                        rope_style: None,
                    })
                }
                _ => None,
            };
            let qw = heads * (nope + rd);
            let mut sh = vec![("kv_a", vec![kvl + rd, d]), ("kv_a_norm", vec![kvl]), ("kv_b", vec![heads * (nope + vd), kvl]), ("o", vec![d, heads * vd])];
            match q_lora {
                Some(ql) => sh.extend([("q_a", vec![ql, d]), ("q_a_norm", vec![ql]), ("q_b", vec![qw, ql])]),
                None => sh.push(("q", vec![qw, d])),
            }
            if let (Some(h), Some(dim)) = (ih, idim) {
                sh.extend([
                    ("indexer_wq_b", vec![h * dim, q_lora.unwrap_or(d)]),
                    ("indexer_wk", vec![dim, d]),
                    ("indexer_k_norm", vec![dim]),
                    ("indexer_k_norm_bias", vec![dim]),
                    ("indexer_weights", vec![h, d]),
                    ("indexer_pool_ape", vec![pool, dim]),
                    ("indexer_pool_gate", vec![dim, d]),
                ]);
            }
            shape_roles(&mut shapes, &r, &sh);
            Mixer::Mla(Mla {
                heads,
                q_lora,
                kv_lora: kvl,
                nope,
                rope_dim: rd,
                v_dim: vd,
                rope: rope.clone(),
                q_norm: Norm { rounding: Rounding::Twice, ..Norm::rms(mla_eps) },
                kv_norm: Norm { rounding: Rounding::Twice, ..Norm::rms(mla_eps) },
                gate: None,
                scale,
                absorbed: true,
                indexer,
                head_mix: 0,
                mix_whole: false,
                sinks: false,
                window: None,
                pos_scale: false,
                kv_from: None,
                rope_learned: false,
                q_raw: false,
                lora_scales: None,
                k_rope_norm: None,
                kept: false,
            })
        };
        mark(&r, &mut fp8set);
        let res = residual(part::HC_ATTN, &mut r);
        shape_roles(&mut shapes, &r, &[vec![("norm_in", vec![d])], hc_shapes.to_vec()].concat());
        blocks.push(Block { norm_in: n, body: Body::Mixer(mixer), norm_out: None, residual: res });
        roles.push(r);
        // (with neither key, transformers' first three layers dense: GlmMoeDsaConfig's first_k_dense_replace of 3, Glm5NextTextConfig's three)
        let sparse = match (&mlp_types, first_dense) {
            (Some(t), _) => t.get(l).copied().unwrap_or(true),
            (None, Some(f)) => l >= f,
            (None, None) => l >= 3,
        };
        let mut r = names::roles(part::NORM_POST, &p, 0, all);
        let body = if sparse {
            r.extend(names::roles(part::MOE, &p, ne, |x| moe.shared.is_some() || !x.starts_with("shared_")));
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("router", vec![ne, d]),
                    ("choice_bias", vec![ne]),
                    ("experts_gate_up", vec![moe_inter, d]),
                    ("experts_down", vec![d, moe_inter]),
                    ("shared_gate", vec![shared_inter, d]),
                    ("shared_up", vec![shared_inter, d]),
                    ("shared_down", vec![d, shared_inter]),
                ],
            );
            Body::Ffn(Ffn::Moe(moe.clone()))
        } else {
            r.extend(names::roles(part::MLP_BODY, &p, 0, all));
            // (a dense MLP's shapes, which the lowering to the executor reads its width from)
            shape_roles(&mut shapes, &r, &[("gate", vec![dense_inter, d]), ("up", vec![dense_inter, d]), ("down", vec![d, dense_inter])]);
            Body::Ffn(Ffn::Mlp(mlp))
        };
        mark(&r, &mut fp8set);
        let res = residual(part::HC_FFN, &mut r);
        shape_roles(&mut shapes, &r, &[vec![("norm_in", vec![d])], hc_shapes.to_vec()].concat());
        blocks.push(Block { norm_in: n, body, norm_out: None, residual: res });
        roles.push(r);
    }
    // (each draft head: its layer's two blocks, its own roles beside them (vLLM deepseek_mtp.py, SGLang deepseek_nextn.py: enorm, hnorm, eh_proj,
    // shared_head.norm; the model's embedding and LM head))
    let (mut mtp, mut mtp_roles) = (Vec::new(), Vec::new());
    for (j, (bs, rs)) in head_blocks.chunks(2).zip(head_roles.chunks(2)).enumerate() {
        let own = names::roles(part::MTP_LAYER, &names::HF.layer(prefix, layers + j), 0, all);
        shape_roles(&mut shapes, &own, &[("eh_proj", vec![d, 2 * d]), ("norm_embed", vec![d]), ("norm_hidden", vec![d]), ("final_norm", vec![d])]);
        mtp.push(MtpHead { blocks: bs.to_vec(), norm_embed: n, norm_hidden: n, final_norm: n, dspark: None, input: MtpInput::Joined });
        mtp_roles.push((rs.to_vec(), own));
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: streams.map_or(1, |s| s.streams), per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        // (the logits in bf16: the release's lm_head is a bf16 product, its output the logits (modeling_glm5_next.py, modeling_glm_moe_dsa.py))
        head: Head {
            tied,
            softcap: None,
            scale: 1.0,
            collapse: if streams.is_some() { Collapse::Mean } else { Collapse::None },
            rounding: Rounding::Once,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp,
        vision: None,
        rope,
    };
    // (a test model's looped span, by a key of Glyd's own that no release has: a development build's alone, `test_looped`)
    #[cfg(feature = "dev")]
    let looped = test_looped(&k, mt, streams.is_some(), layers)?;
    #[cfg(not(feature = "dev"))]
    let looped = None;
    let mut out = finish(&k, desc, &names::HF, prefix, roles, mtp_layers)?;
    out.looped = looped;
    out.scales = fp8set.into_iter().map(|w| (w.clone(), format!("{w}_scale_inv"))).collect();
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    // (the draft layers follow the model's, under the same names: the ones described as heads are read)
    out.unread.extend((drafts..mtp_layers).map(|i| format!("{}.", names::HF.layer(prefix, layers + i))));
    out.mtp = mtp_roles;
    let _ = fp8.map(|f| f.block);
    Ok(out)
}

/// dots3.note's text model (`dots3_note`, Dots3NoteForCausalLM as released, its text model's keys at the top beside `vision_config` and `audio_config`;
/// or `dots3_note_text` alone), read as transformers' Dots3NoteTextConfig and Dots3NoteTextModel read it (DeepSeek-V3's latent attention, GLM-5's indexer,
/// DeepSeek-V3.2's experts):
///  - `layer_types` a layer: "sliding_attention" (a window of `sliding_window_size` positions, its own among them: the release's 513; transformers'
///    `sliding_window`, 512 where neither is said), or "full_attention" / "indexed_attention" (the whole context through GLM-5's indexer: `index_n_heads`
///    heads of `index_head_dim`, the best `index_topk` tokens, its keys LayerNorm-ed with a bias, its first `qk_rope_head_dim` channels turned; with
///    `use_dsa` false a full layer has none). Unsaid: the first two layers and every fourth from the second full, the others sliding;
///  - the latent attention of each sort of layer, `num_attention_heads` (`num_key_value_heads` as many) over a query latent of `q_lora_rank` and a key-value
///    latent of `kv_lora_rank`, `qk_nope_head_dim` + `qk_rope_head_dim` a query head and `v_head_dim` a value head; a sliding layer's from the `swa_` keys
///    of the same names (64 heads, latents of 1,024 and 1,024, 192 + 64 and 128 where unsaid). Both latents normed, then scaled (sqrt(hidden / q_lora),
///    sqrt(hidden / kv_lora): `Mla::lora_scales`), the indexer's queries reading the scaled query latent; the shared key part RMS-normed by a weight of its own
///    before its rotary (`Mla::k_rope_norm`); the scores times 1 / sqrt(nope + rope); each head's output times the sigmoid of its own product of the
///    layer's input (`GateFrom::Head`, `g_proj`); every norm transformers' RMSNorm in bf16 (`Rounding::Twice`) at `rms_norm_eps`;
///  - the rotary in interleaved pairs over the rope channels, a layer type's own base: `rope_theta` on the full layers, `swa_rope_theta` on the sliding ones
///    (or `rope_parameters` by layer type);
///  - `mlp_layer_types` a layer (unsaid: the first `first_k_dense_replace` dense, then every `moe_layer_freq`-th sparse): a dense layer the gated MLP of
///    `intermediate_size`; a sparse one `n_routed_experts` of `moe_intermediate_size`, the sigmoid of the router's logits, the best `num_experts_per_tok` of
///    the scores plus the choice bias (in the best `topk_group` of `n_group` groups), their scores divided by their sum where `norm_topk_prob`, times
///    `routed_scaling_factor`, beside `n_shared_experts` shared experts of `shared_experts_intermediate_size` (`moe_shared_expert_intermediate_size`) as one
///    MLP added in full;
///  - the head its own matrix unless the config ties it, its logits in bf16.
/// What the class always does and a key may say otherwise is refused by name: `attention_gate_type` other than "headwise", `apply_mla_qkv_lora_rescale`
/// false, `scoring_func` other than "sigmoid", `topk_method` other than "noaux_tc", key heads other than the query heads. The vision encoder
/// (`vision_encoder.`) is `dots3_tower`'s; the audio encoder (`audio_encoder.`) and the draft layer after the model's (`model.layers.{num_hidden_layers}.`,
/// `model.mtp.`) are left by name.
fn dots3_note(c: &ModelConfig) -> Result<Described> {
    let mt = c.model_type.as_str();
    if c.nested {
        return err(format!(
            "{mt}: a text model in text_config, where the release keeps its text model's keys at the top: its checkpoint's names are the release's"
        ));
    }
    let (tc, prefix) = (&c.text, c.prefix());
    let k = Keys::new(tc, mt);
    k.raw("vision_config");
    k.raw("audio_config");
    let (d, layers, vocab, _, tied) = common(&k, None)?;
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("mlp_bias", &Value::Bool(false))?;
    for (key, want) in [("scoring_func", "sigmoid"), ("topk_method", "noaux_tc"), ("attention_gate_type", "headwise"), ("swa_attention_gate_type", "headwise")]
    {
        k.expect(key, &Value::from(want))?;
    }
    k.expect("apply_mla_qkv_lora_rescale", &Value::Bool(true))?;
    let act = act(k.str("hidden_act")?.unwrap_or("silu"))?;
    // (each layer's sort: transformers' default schedule where the config lists none, full layers indexed unless use_dsa says not)
    let use_dsa = k.bool("use_dsa", true)?;
    let use_sliding = k.bool("use_sliding_window", true)?;
    // (`use_dsa` false beside layers the config itself names indexed: transformers' class makes them full layers, with no indexer; not guessed here)
    if !use_dsa && k.m.get("layer_types").and_then(Value::as_array).is_some_and(|t| t.iter().any(|x| x.as_str() == Some("indexed_attention"))) {
        return err(format!("{mt}: use_dsa = false beside layer_types that name indexed_attention layers: say the layers full_attention, or use_dsa true"));
    }
    let types: Vec<String> = match k.raw("layer_types") {
        None => (0..layers).map(|i| if !use_sliding || i < 2 || i % 4 == 1 { "full_attention" } else { "sliding_attention" }.to_string()).collect(),
        Some(_) => per_layer(&k, "layer_types", layers)?.iter().map(|t| t.as_str().unwrap_or("").to_string()).collect(),
    };
    let indexed: Vec<Option<bool>> = types
        .iter()
        .map(|t| match t.as_str() {
            "sliding_attention" => None,
            "full_attention" => Some(use_dsa),
            "indexed_attention" => Some(true),
            _ => Some(false),
        })
        .collect();
    if let Some((l, t)) = types.iter().enumerate().find(|(_, t)| !matches!(t.as_str(), "sliding_attention" | "full_attention" | "indexed_attention")) {
        return err(format!("{mt}: layer_types[{l}] = {t:?} is not supported (sliding_attention, full_attention or indexed_attention)"));
    }
    let window = match k.opt_usize("sliding_window")? {
        Some(w) => w,
        None => k.opt_usize("sliding_window_size")?.unwrap_or(512),
    };
    // (a sort of layer's latent attention: its heads, latents and widths, its keys' prefix `swa_` for the sliding layers)
    struct Sort {
        heads: usize,
        q_lora: usize,
        kv_lora: usize,
        nope: usize,
        rope: usize,
        v: usize,
    }
    let sort = |swa: bool| -> Result<Sort> {
        let key = |x: &str| if swa { format!("swa_{x}") } else { x.to_string() };
        let num = |x: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(&key(x))?.unwrap_or(default)) };
        let heads = num("num_attention_heads", if swa { 64 } else { 128 })?;
        let kv = num("num_key_value_heads", heads)?;
        let (head_dim, nope) = (num("head_dim", 256)?, num("qk_nope_head_dim", if swa { 192 } else { 128 })?);
        let rope = num("qk_rope_head_dim", if swa { head_dim.saturating_sub(nope) } else { 64 })?;
        let s = Sort {
            heads,
            q_lora: num("q_lora_rank", 1024)?,
            kv_lora: num("kv_lora_rank", if swa { 1024 } else { 512 })?,
            nope,
            rope,
            v: num("v_head_dim", 128)?,
        };
        if kv != heads || heads == 0 || (swa && head_dim != nope + rope) {
            return err(format!(
                "{mt}: {} layers of {heads} heads over {kv} key heads, heads of {head_dim} as {nope} + {rope}: the class's latent attention has as many key heads \
                 as heads, and a sliding layer's head is its two parts",
                if swa { "sliding" } else { "full" }
            ));
        }
        Ok(s)
    };
    let (full, swa) = (sort(false)?, sort(true)?);
    // (each sort's rotary: interleaved pairs, its own base)
    let rope_params = match k.raw("rope_parameters") {
        Some(Value::Object(o)) => Some(o),
        _ => None,
    };
    let (theta, swa_theta) = (k.opt_f64("rope_theta")?.unwrap_or(80_000_000.0), k.opt_f64("swa_rope_theta")?.unwrap_or(50_000.0));
    // (one rotary for the model, a `rope_parameters` not keyed by layer type or a `rope_scaling`: transformers' class gives it to every layer type, the
    // sliding ones too, over their own base; no release writes one, and it is not guessed here)
    let by_type = |o: &Map<String, Value>| ["sliding_attention", "indexed_attention", "full_attention"].iter().any(|t| o.contains_key(*t));
    if rope_params.is_some_and(|o| !by_type(o)) {
        return err(format!("{mt}: rope_parameters not keyed by layer type, which transformers' class gives every layer type: say it a layer type"));
    }
    if k.raw("rope_scaling").is_some_and(|v| !v.is_null()) {
        return err(format!("{mt}: a rope_scaling, which transformers' class gives every layer type: say rope_parameters a layer type"));
    }
    let rope_of = |sliding: bool, rd: usize| -> Result<Rope> {
        let names: &[&str] = if sliding { &["sliding_attention"] } else { &["indexed_attention", "full_attention"] };
        // (by layer type, transformers' form; or one for the model, the full layers', a sliding layer's base its own key's)
        let nested = rope_params.and_then(|o| names.iter().find_map(|n| o.get(*n)).and_then(Value::as_object));
        let given = nested.or(rope_params.filter(|o| !sliding && o.contains_key("rope_theta")));
        let mut r = match (given, k.m.get("rope_scaling").and_then(Value::as_object)) {
            (Some(p), _) => rope(p, rd, max_pos, &format!("{mt} rope_parameters"))?,
            (None, Some(o)) if !sliding => rope(o, rd, max_pos, &format!("{mt} rope_scaling"))?,
            _ => {
                let m = Map::from_iter([
                    ("rope_type".to_string(), Value::from("default")),
                    ("rope_theta".to_string(), Value::from(if sliding { swa_theta } else { theta })),
                ]);
                rope(&m, rd, max_pos, &format!("{mt} rope"))?
            }
        };
        if r.dim != rd {
            return err(format!("{mt}: a rotary of {} channels on a shared key part of {rd}", r.dim));
        }
        r.style = RopeStyle::Interleaved;
        Ok(r)
    };
    let (full_rope, swa_rope) = (rope_of(false, full.rope)?, rope_of(true, swa.rope)?);
    let (ih, idim, itop) =
        (k.opt_usize("index_n_heads")?.unwrap_or(64), k.opt_usize("index_head_dim")?.unwrap_or(128), k.opt_usize("index_topk")?.unwrap_or(2048));
    if full.rope > idim {
        return err(format!("{mt}: an indexer of heads of {idim} under a rotary of {} channels", full.rope));
    }
    // the feed-forward
    let first_dense = k.opt_usize("first_k_dense_replace")?.unwrap_or(1);
    let freq: Vec<bool> = match k.raw("moe_layer_freq") {
        Some(Value::Array(a)) if a.len() >= layers => a.iter().map(|x| x.as_bool().unwrap_or_else(|| x.as_u64().is_some_and(|v| v != 0))).collect(),
        Some(Value::Array(a)) => return err(format!("{mt}: moe_layer_freq has {} entries for {layers} layers", a.len())),
        _ => {
            let f = k.opt_usize("moe_layer_freq")?.unwrap_or(1).max(1);
            (0..layers).map(|i| i % f == 0).collect()
        }
    };
    let sparse: Vec<bool> = match k.raw("mlp_layer_types") {
        Some(_) => per_layer(&k, "mlp_layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("sparse") => Ok(true),
                Some("dense") => Ok(false),
                _ => err(format!("{mt}: mlp_layer_types[{l}] = {t} is not supported (dense or sparse)")),
            })
            .collect::<Result<_>>()?,
        None => (0..layers).map(|i| i >= first_dense && freq[i]).collect(),
    };
    let dense_inter = k.opt_usize("intermediate_size")?.unwrap_or(13824);
    let moe_inter = k.opt_usize("moe_intermediate_size")?.unwrap_or(1536);
    let n_shared = k.opt_usize("n_shared_experts")?.unwrap_or(1);
    // (two keys of one width: where a config says both they must agree; transformers' class takes the `moe_` one)
    let shared_inter = match (k.opt_usize("shared_experts_intermediate_size")?, k.opt_usize("moe_shared_expert_intermediate_size")?) {
        (Some(a), Some(b)) if a != b => {
            return err(format!("{mt}: shared_experts_intermediate_size = {a} beside moe_shared_expert_intermediate_size = {b}, two keys of one width"));
        }
        (a, b) => b.or(a).unwrap_or(1536),
    } * n_shared;
    let ne = k.opt_usize("n_routed_experts")?.unwrap_or(256);
    let (ng, tg) = (k.opt_usize("n_group")?.unwrap_or(1), k.opt_usize("topk_group")?.unwrap_or(1));
    if ng == 0 || ne % ng != 0 || tg == 0 || tg > ng {
        return err(format!("{mt}: {ne} experts in {ng} groups, {tg} of them kept"));
    }
    let mlp = gated(act);
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: (ng > 1).then_some((ng, tg)),
            top_k: k.opt_usize("num_experts_per_tok")?.unwrap_or(8),
            renorm: k.bool("norm_topk_prob", true)?,
            scale: k.opt_f64("routed_scaling_factor")?.unwrap_or(1.0) as f32,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: mlp,
        shared: (n_shared > 0).then_some(mlp),
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: None,
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    // (the RMS norms in bf16: the normed value rounded, times the weight, rounded)
    let n = Norm { rounding: Rounding::Twice, ..Norm::rms(eps) };
    let gate = OutGate { act: Act::Sigmoid, from: GateFrom::Head, norm: None };
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for l in 0..layers {
        let p = names::HF.layer(prefix, l);
        let (s, r0) = match indexed[l] {
            None => (&swa, &swa_rope),
            Some(_) => (&full, &full_rope),
        };
        let indexer = (indexed[l] == Some(true)).then_some(Indexer {
            heads: ih,
            head_dim: idim,
            top_k: itop,
            block: 1,
            shared: false,
            form: IndexForm::LAYER_KEYS,
            rope: s.rope,
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
            rope_style: None,
        });
        let mut r = names::roles(part::NORM_IN, &p, 0, all);
        r.extend(names::roles(part::MLA, &p, 0, |x| x != "q"));
        r.extend(names::roles(part::DOTS_K_ROPE_NORM, &p, 0, all));
        if indexer.is_some() {
            r.extend(names::roles(part::MLA_INDEXER, &p, 0, |x| !x.starts_with("indexer_pool")));
        }
        let qw = s.heads * (s.nope + s.rope);
        shape_roles(
            &mut shapes,
            &r,
            &[
                ("norm_in", vec![d]),
                ("q_a", vec![s.q_lora, d]),
                ("q_a_norm", vec![s.q_lora]),
                ("q_b", vec![qw, s.q_lora]),
                ("kv_a", vec![s.kv_lora + s.rope, d]),
                ("kv_a_norm", vec![s.kv_lora]),
                ("kv_b", vec![s.heads * (s.nope + s.v), s.kv_lora]),
                ("g", vec![s.heads, d]),
                ("o", vec![d, s.heads * s.v]),
                ("k_rope_norm", vec![s.rope]),
                ("indexer_wq_b", vec![ih * idim, s.q_lora]),
                ("indexer_wk", vec![idim, d]),
                ("indexer_k_norm", vec![idim]),
                ("indexer_k_norm_bias", vec![idim]),
                ("indexer_weights", vec![ih, d]),
            ],
        );
        let root = |x: usize| (d as f64 / x as f64).sqrt() as f32;
        let a = Mla {
            heads: s.heads,
            q_lora: Some(s.q_lora),
            kv_lora: s.kv_lora,
            nope: s.nope,
            rope_dim: s.rope,
            v_dim: s.v,
            rope: Some(r0.clone()),
            q_norm: n,
            kv_norm: n,
            gate: Some(gate),
            scale: ((s.nope + s.rope) as f32).powf(-0.5),
            absorbed: true,
            indexer,
            head_mix: 0,
            mix_whole: false,
            sinks: false,
            window: indexed[l].is_none().then_some(window),
            pos_scale: false,
            kv_from: None,
            rope_learned: false,
            q_raw: false,
            lora_scales: Some((root(s.q_lora), root(s.kv_lora))),
            k_rope_norm: Some(n),
            kept: false,
        };
        blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Mla(a)), norm_out: None, residual: Residual::Add });
        roles.push(r);
        let mut r = names::roles(part::NORM_POST, &p, 0, all);
        let body = if sparse[l] {
            r.extend(names::roles(part::MOE, &p, ne, |x| moe.shared.is_some() || !x.starts_with("shared_")));
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("router", vec![ne, d]),
                    ("choice_bias", vec![ne]),
                    ("experts_gate_up", vec![moe_inter, d]),
                    ("experts_down", vec![d, moe_inter]),
                    ("shared_gate", vec![shared_inter, d]),
                    ("shared_up", vec![shared_inter, d]),
                    ("shared_down", vec![d, shared_inter]),
                ],
            );
            Body::Ffn(Ffn::Moe(moe.clone()))
        } else {
            r.extend(names::roles(part::MLP_BODY, &p, 0, all));
            shape_roles(&mut shapes, &r, &[("gate", vec![dense_inter, d]), ("up", vec![dense_inter, d]), ("down", vec![d, dense_inter])]);
            Body::Ffn(Ffn::Mlp(mlp))
        };
        shape_roles(&mut shapes, &r, &[("norm_in", vec![d])]);
        blocks.push(Block { norm_in: n, body, norm_out: None, residual: Residual::Add });
        roles.push(r);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::Once, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(full_rope),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    // (the encoders, and the draft layer after the model's with its own embedding)
    out.unread.extend(["vision_encoder.".to_string(), "audio_encoder.".to_string(), format!("{}.", names::HF.layer(prefix, layers)), format!("{prefix}mtp.")]);
    Ok(out)
}

/// dots3.note's vision encoder and its adapter (`kinds::TowerDesc`; transformers' `Dots3NoteVisionModel`) added to its text model's description `d`: an
/// image resized whole to blocks of `spatial_merge_size` x `spatial_merge_size` patches of `patch_size` pixels, one frame a patch, a block's patches one after
/// another (`pre_pixel_shuffle`); the patch stage a product with a bias, then an RMS norm (`PatchEmbed::BiasRms`); `num_hidden_layers` layers over the whole
/// image (`TowerMixer::Fused`: heads normed and turned by the 2-D rotary of base 10,000), each with a gated SiLU MLP of `intermediate_size` or, where
/// `pyramid_num_routed` says a count for it, that many routed experts of `moe_intermediate_size`, `capacity_factor` of them a patch by the sigmoid of the
/// router's sums, their scores over their sum times `router_scale` (`TowerExperts`); the tower's own last RMS norm (`Projector::post_rms`), then the adapter
/// (a LayerNorm, a block's rows side by side through as many neurons and an exact GELU, into the text's width, biases). The image's tokens
/// (`image_token_id`) between two marks, at the text's positions. `d` as it is where the config says no tower, or the checkpoint of the tensors `have` holds
/// none. Refused in words: another score, another adapter, biases in the layers, no norm of the heads, frames a patch other than one.
fn dots3_tower(mut d: Described, c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerDesc, TowerExperts, TowerLayer, TowerMixer, TowerOut};
    let at = part::DOTS_TOWER_AT;
    let Some(v) = c.top.get("vision_config").filter(|v| !v.is_null()) else { return Ok(d) };
    if have.is_some_and(|h| !h.contains(&format!("{at}.{}", part::DOTS_TOWER[0].1))) {
        return Ok(d);
    }
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let one = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, n, heads) = (one("embed_dim", 1536)?, one("num_hidden_layers", 42)?, one("num_attention_heads", 24)?);
    let (inter, moe_inter, picks) = (one("intermediate_size", 4224)?, one("moe_intermediate_size", 2112)?, one("capacity_factor", 2)?);
    let (channels, patch, merge) = (one("num_channels", 3)?, one("patch_size", 14)?, one("spatial_merge_size", 2)?);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let scale = k.opt_f64("router_scale")?.unwrap_or(1.0) as f32;
    let out = d.desc.hidden;
    // (the class's own: whatever a config says otherwise is another tower)
    for (key, want) in [
        ("temporal_patch_size", Value::from(1)),
        ("use_bias", Value::Bool(false)),
        ("use_qk_norm", Value::Bool(true)),
        ("is_causal", Value::Bool(false)),
        ("post_norm", Value::Bool(true)),
        ("pre_pixel_shuffle", Value::Bool(true)),
        ("router_scoring_func", Value::from("sigmoid")),
        ("adapter_type", Value::from("patch_merger")),
        ("adapter_in_dim", Value::from(hidden)),
        ("adapter_out_dim", Value::from(out)),
        ("adapter_merge_size", Value::from(merge)),
    ] {
        k.expect(key, &want)?;
    }
    // (the text's width again, how a server runs the attention, how weights were first drawn, the class's name)
    let _ = (k.raw("hidden_size"), k.raw("attn_implementation"), k.raw("initializer_range"), k.raw("model_type"));
    let routed: Vec<Option<usize>> = match k.raw("pyramid_num_routed") {
        None | Some(Value::Null) => vec![None; n],
        Some(Value::Array(a)) if a.len() == n => a
            .iter()
            .map(|x| match x.as_i64() {
                Some(e) if e > 0 => Ok(Some(e as usize)),
                Some(_) => Ok(None),
                None => err(format!("vision_config: pyramid_num_routed {x}: not a count of experts")),
            })
            .collect::<Result<_>>()?,
        Some(x) => return err(format!("vision_config: pyramid_num_routed {x}: not a count for each of the {n} layers")),
    };
    k.finish()?;
    if [n, hidden, heads, inter, moe_inter, channels, patch, merge, picks].contains(&0)
        || hidden % heads != 0
        || (hidden / heads) % 4 != 0
        || routed.iter().flatten().any(|&e| e < picks)
    {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, an MLP of {inter}, experts of {moe_inter} ({picks} a patch of {routed:?}), patches of {patch} pixels of {channels} channels in blocks of {merge}: not a tower of this kind"
        ));
    }
    let image_token = match c.top.get("image_token_id").filter(|x| !x.is_null()).map_or(Some(151_660), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: the image token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let (block, hd) = (merge * merge * hidden, hidden / heads);
    let own = names::roles(part::DOTS_TOWER, at, 0, all);
    let mut shapes = std::mem::take(&mut d.shapes);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels, patch, patch]),
            ("patch_bias", vec![hidden]),
            ("embed_norm", vec![hidden]),
            ("post_norm", vec![hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_norm_bias", vec![hidden]),
            ("proj_up", vec![block, block]),
            ("proj_up_bias", vec![block]),
            ("proj_down", vec![out, block]),
            ("proj_down_bias", vec![out]),
        ],
    );
    let mlp_shapes = |i: usize| [("gate", vec![i, hidden]), ("up", vec![i, hidden]), ("down", vec![hidden, i])];
    let roles: Vec<Vec<(String, Source)>> = routed
        .iter()
        .enumerate()
        .map(|(l, experts)| {
            let p = format!("{at}.blocks.{l}");
            let mut r = names::roles(part::DOTS_TOWER_LAYER, &p, 0, all);
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("norm_in", vec![hidden]),
                    ("qkv", vec![3 * hidden, hidden]),
                    ("q_norm", vec![hd]),
                    ("k_norm", vec![hd]),
                    ("o", vec![hidden, hidden]),
                    ("norm_ffn", vec![hidden]),
                ],
            );
            let Some(count) = *experts else {
                let m = names::roles(part::DOTS_TOWER_MLP, &format!("{p}.mlp"), 0, all);
                shape_roles(&mut shapes, &m, &mlp_shapes(inter));
                r.extend(m);
                return r;
            };
            let router = names::roles(part::DOTS_TOWER_ROUTER, &p, 0, all);
            shape_roles(&mut shapes, &router, &[("router", vec![count, hidden]), ("router_bias", vec![count])]);
            r.extend(router);
            for e in 0..count {
                let m = names::roles(part::DOTS_TOWER_MLP, &format!("{p}.mlp.experts.{e}"), 0, all);
                shape_roles(&mut shapes, &m, &mlp_shapes(moe_inter));
                r.extend(m.into_iter().map(|(role, s)| (format!("{role}.{e}"), s)));
            }
            r
        })
        .collect();
    d.shapes = shapes;
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::BiasRms { eps },
        layers: routed
            .iter()
            .map(|e| TowerLayer {
                mixer: TowerMixer::Fused { heads, theta: 10_000.0, experts: e.map(|count| TowerExperts { count, picks, scale }) },
                inter: if e.is_some() { moe_inter } else { inter },
                eps,
            })
            .collect(),
        projector: TowerOut::Mlp(Projector {
            norm_eps: 1e-6,
            hidden: block,
            act: Act::Gelu,
            out,
            bias: true,
            merged_norm: None,
            merging: false,
            post_norm: None,
            post_rms: Some(eps),
            bare: false,
            out_rms: None,
        }),
        splice: Splice { image_token, place: "<|img|><|imgpad|><|endofimg|>", positions: ImagePositions::Sequence, marks: None, after_norm: false },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| u != "vision_encoder.");
    Ok(d)
}

/// Beam (`beam`): a decoder of sliding and full attention layers and a gated SiLU MLP or a mixture of experts, each part between two norms and added by a
/// depth-scaled residual, read as transformers' `beam` reads the config (`BeamConfig`, `BeamAttention`, `BeamTopKRouter`, `BeamMoE`, `BeamDecoderLayer`):
///  - `layer_types` a layer, "sliding_attention" (a window of `sliding_window` positions, 512 where unsaid) or "full_attention"; without it every sixth
///    layer is full, and the last one. `rope_parameters` is keyed by the layer type: a type's rotary (over `head_dim`), or null, a type with no positions;
///    unsaid, the sliding layers turn at theta 10,000 and the full ones have none.
///  - the attention: `num_attention_heads` query heads over `num_key_value_heads` of `head_dim` (128 where unsaid), queries and keys RMS-normed a head
///    with a weight; on a layer with no rotary each query, after its norm, times (1 + (pos + 1) / 2048)^0.1, pos its position from 0
///    (`Attn::q_pos_scale`: the class's `compute_attention_scaling`, exp(0.1 log1p(.)) in fp32); the output gated a channel by the sigmoid of a product
///    of the layer's input plus a bias a head (`GateFrom::OwnBias`: `gate_proj`, `gate_bias`), then the output product.
///  - four norms a layer: before and after the attention (`input_layernorm`, `post_attention_layernorm`) and before and after the feed-forward
///    (`pre_feedforward_layernorm`, `post_feedforward_layernorm`), RMS norms computed in fp32, times the weight, cast once.
///  - the residual (`Residual::Mixed`): the layer's attention is add number i = 2 (layer + 1) and its feed-forward i + 1; an add keeps the residual times
///    sqrt((i - 1) / i) and adds the normed output times 1 / sqrt(i), the two numbers in fp32.
///  - `mlp_layer_types` a layer, "dense" (a gated MLP of `intermediate_size`, its activation and product in fp32, cast once) or "sparse"; without it the
///    first three layers are dense. The experts: `num_experts` of `moe_intermediate_size`, the sigmoid of the router's fp32 logits, the choice among
///    the scores plus the choice bias inside the best `topk_group` of `n_group` groups (8 and 4 where unsaid; a group's score the sum of its two best;
///    the other groups' experts out of the choice), the best `num_experts_per_tok` kept, their own scores divided by their sum plus 1e-20
///    (`norm_topk_prob`, true where unsaid); the weighed sum times `routed_scaling_factor` (2.5 where unsaid: the class multiplies the experts' sum, the
///    description the weights, the same number to a rounding). No shared expert.
///  - the head is its own matrix unless the config ties it; the logits soft-capped in fp32, cap tanh(logit / cap), `final_logit_softcapping` (30 where
///    unsaid; null: none).
/// The release is bf16 but its routers and their choice biases, fp32 (the class keeps both so): the dense loader holds a router as bf16.
fn beam(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    let (heads, kv) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?);
    let hd = k.opt_usize("head_dim")?.unwrap_or(128);
    if kv == 0 || heads % kv != 0 {
        return err(format!("{mt}: {heads} query heads over {kv} key-value heads: not a whole number of query heads a key-value head"));
    }
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("hidden_act", &Value::from("silu"))?;
    // (null: no window, which a config with sliding layers cannot have; unsaid: the class's 512)
    let window = match k.m.get("sliding_window") {
        Some(Value::Null) => k.raw("sliding_window").and(None),
        _ => Some(k.opt_usize("sliding_window")?.unwrap_or(512)),
    };
    let sliding: Vec<bool> = match k.raw("layer_types") {
        None | Some(Value::Null) => (0..layers).map(|l| (l + 1) % 6 != 0 && l + 1 != layers).collect(),
        Some(_) => per_layer(&k, "layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("full_attention") => Ok(false),
                Some("sliding_attention") => Ok(true),
                _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (full_attention or sliding_attention)")),
            })
            .collect::<Result<_>>()?,
    };
    if sliding.iter().any(|s| *s) && window.is_none_or(|w| w == 0) {
        return err(format!("{mt}: sliding_window = {window:?}, where layer_types names sliding layers"));
    }
    // (a layer type's rotary, or none: the config's by the type, else the class's: the sliding layers' the default one at theta 10,000, the full ones' none)
    let rope_of = |ty: &str, default: Option<Rope>| -> Result<Option<Rope>> {
        match k.raw("rope_parameters") {
            None | Some(Value::Null) => Ok(default),
            Some(Value::Object(o)) => match o.get(ty) {
                // (a layer type left out of a `rope_parameters` that is given: the class reads the type's entry and stops; null says none)
                None => err(format!("{mt}: rope_parameters has no {ty}: say its rotary's parameters, or null for none")),
                Some(Value::Null) => Ok(None),
                Some(Value::Object(p)) => rope(p, hd, max_pos, &format!("{mt} rope_parameters.{ty}")).map(Some),
                Some(v) => err(format!("{mt}: rope_parameters.{ty} = {v} is not a rotary's parameters or null")),
            },
            Some(v) => err(format!("{mt}: rope_parameters = {v} is not a rotary's parameters a layer type")),
        }
    };
    if let Some(Value::Object(o)) = k.raw("rope_parameters") {
        not_understood(&format!("{mt} rope_parameters"), o.keys().filter(|x| !["sliding_attention", "full_attention"].contains(&x.as_str())))?;
    }
    let (rope_sliding, rope_full) = (rope_of("sliding_attention", Some(Rope::plain(10_000.0, hd)))?, rope_of("full_attention", None)?);
    // the feed-forward
    let sparse: Vec<bool> = match k.raw("mlp_layer_types") {
        None | Some(Value::Null) => (0..layers).map(|l| l >= 3).collect(),
        Some(_) => per_layer(&k, "mlp_layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("dense") => Ok(false),
                Some("sparse") => Ok(true),
                _ => err(format!("{mt}: mlp_layer_types[{l}] = {t} is not dense or sparse")),
            })
            .collect::<Result<_>>()?,
    };
    let inter = k.usize("intermediate_size")?;
    let (ne, top_k, moe_inter) = (k.usize("num_experts")?, k.usize("num_experts_per_tok")?, k.usize("moe_intermediate_size")?);
    let (ng, tg) = (k.opt_usize("n_group")?.unwrap_or(8), k.opt_usize("topk_group")?.unwrap_or(4));
    if ng == 0 || ne % ng != 0 || tg == 0 || tg > ng || top_k == 0 || top_k > tg * (ne / ng) || (ng > 1 && ne / ng < 2) {
        return err(format!(
            "{mt}: {ne} experts in n_group = {ng} groups of which topk_group = {tg} are kept, {top_k} a token: not groups of two experts or more that hold a \
             token's experts"
        ));
    }
    let router = Router {
        score: RouterScore::Sigmoid,
        logit_scale: 1.0,
        bias: true,
        groups: (ng > 1).then_some((ng, tg)),
        top_k,
        renorm: k.bool("norm_topk_prob", true)?,
        scale: k.opt_f64("routed_scaling_factor")?.unwrap_or(2.5) as f32,
        hash: false,
        routers: 1,
        expert_scale: false,
        bias_on_logits: false,
        groups_zero: false,
        learned_scale: false,
        rounded: false,
        capacity: None,
    };
    let silu = Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
    let softcap = match k.m.get("final_logit_softcapping") {
        Some(Value::Null) => k.raw("final_logit_softcapping").and(None),
        _ => Some(k.opt_f64("final_logit_softcapping")?.unwrap_or(30.0)),
    };
    if softcap.is_some_and(|c| !(c > 0.0 && c.is_finite())) {
        return err(format!("{mt}: final_logit_softcapping = {softcap:?} is not a cap: the head divides the logits by it"));
    }
    let n = Norm::rms(eps);
    // (add number i: the residual times sqrt((i - 1) / i) plus the output times 1 / sqrt(i), each number made in f64 and taken in fp32)
    let mixed = |i: usize| Residual::Mixed { keep: ((i as f64 - 1.0) / i as f64).sqrt() as f32, add: (1.0 / (i as f64).sqrt()) as f32 };
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for l in 0..layers {
        let rope = if sliding[l] { rope_sliding.clone() } else { rope_full.clone() };
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: window.filter(|_| sliding[l]),
            sinks: false,
            // (a layer with no rotary scales its queries by their position: the class makes one where it does not make the other)
            q_pos_scale: rope.is_none().then_some((2048.0, 0.1)),
            v_res: false,
            rope,
            q_norm: Some(n),
            k_norm: Some(n),
            v_norm: None,
            gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::OwnBias, norm: None }),
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::HF.layer(prefix, l);
        let ar = names::roles(part::BEAM_ATTN, &p, 0, all);
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![q, d]),
                ("k", vec![kvw, d]),
                ("v", vec![kvw, d]),
                ("o", vec![d, q]),
                ("q_norm", vec![hd]),
                ("k_norm", vec![hd]),
                ("g", vec![q, d]),
                ("g_head_bias", vec![heads]),
                ("norm_out", vec![d]),
            ],
        );
        let (fr, body) = if sparse[l] {
            let fr = names::roles(part::BEAM_MOE, &p, ne, all);
            shape_roles(
                &mut shapes,
                &fr,
                &[("router", vec![ne, d]), ("choice_bias", vec![ne]), ("experts_gate_up", vec![moe_inter, d]), ("experts_down", vec![d, moe_inter])],
            );
            let moe = Moe {
                router: router.clone(),
                experts: ne,
                expert: silu,
                shared: None,
                shared_gate: false,
                latent: None,
                shared_average: false,
                experts_from: None,
                zero_experts: 0,
                input_of: None,
                sink: 0,
                out_norm: None,
                conv: None,
            };
            (fr, Ffn::Moe(moe))
        } else {
            let fr = names::roles(part::BEAM_MLP, &p, 0, all);
            shape_roles(&mut shapes, &fr, &[("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            (fr, Ffn::Mlp(silu))
        };
        shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("norm_out", vec![d])]);
        let i = 2 * (l + 1);
        blocks.push(Block { norm_in: n, body: Body::Mixer(Mixer::Attention(a)), norm_out: Some(n), residual: mixed(i) });
        blocks.push(Block { norm_in: n, body: Body::Ffn(body), norm_out: Some(n), residual: mixed(i + 1) });
        roles.extend([ar, fr]);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        // (the product's bf16 output, then the cap in fp32)
        head: Head {
            tied,
            softcap: softcap.map(|c| c as f32),
            scale: 1.0,
            collapse: Collapse::None,
            rounding: Rounding::Once,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: rope_sliding.or(rope_full),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    Ok(out)
}

/// The roles whose matrices an A.X-K2 release holds in FP8 where its `quantization_config` does not leave their module out: the products of the latent
/// attention, of its indexer and of the feed-forward (as released the indexer's head weights, `weights_proj`, and the gated norms' two products are left
/// out by name, and the head); not the routers (bf16 parameters), the norms or the embedding.
const AXK2_FP8: &[&str] = &[
    "q_a",
    "q_b",
    "kv_a",
    "kv_b",
    "o",
    "indexer_wq_b",
    "indexer_wk",
    "indexer_weights",
    "gate",
    "up",
    "down",
    "shared_gate",
    "shared_up",
    "shared_down",
    "experts_gate_up",
    "experts_down",
];

/// A.X-K2 (`axk2`): DeepSeek-V3.2's decoder on a plain residual, every layer a latent attention with a sparse indexer, then a gated SiLU MLP or a mixture of
/// experts, read as transformers' `axk2` reads the config (`AXK2Config`, `AXK2Attention`, `AXK2GatedRMSNorm`, `AXK2TopkRouter`), with these of its own:
///  - the norm before every layer's attention, and before the experts of a layer that has them, is a gated RMS norm (`NormKind::GatedRms`): the RMS norm
///    with its weight, then times the sigmoid of a low-rank product pair of the normed value, rank `gated_norm_rank` (16 where unsaid); a dense layer's
///    norm before its MLP, and the final norm, are plain. `gated_norm` must be true or unsaid.
///  - the latent attention (`Mla`): the query latent of `q_lora_rank` (required), RMS-normed; ONE product of the normed and the raw latent side by side
///    (`Mla::q_raw`: the release's `q_b_proj`, [heads (qk + v), 2 q_lora_rank]) gives, a head, the queries of `qk_nope_head_dim + qk_rope_head_dim` and
///    then `v_head_dim` gate values (`GateFrom::InQuery`): each channel of the heads' outputs times the sigmoid, in f32, of its gate value before the
///    output product. `attention_output_gate` and `attn_gate_fused` must be true or unsaid: no other form is read. The key-value latent of
///    `kv_lora_rank`, RMS-normed, with `qk_rope_head_dim` shared key channels beside it; the queries' last `qk_rope_head_dim` channels and the shared key
///    part turned in interleaved pairs; the scores times 1 / sqrt(qk_nope_head_dim + qk_rope_head_dim), times the square of YaRN's `mscale_all_dim`
///    factor where the rotary has one. The latents' two norms are at 1e-6, the norm class's own, whatever `rms_norm_eps` is.
///  - the rotary: `rope_parameters`, its frequencies over `qk_rope_head_dim` (the config class sets `head_dim` to it).
///  - the indexer, every layer its own (`layer_types`, where said, every one "indexed_attention"): `index_n_heads` heads (16 where unsaid) of
///    `index_head_dim` (128), the best `index_topk` tokens (2048) kept, a key a token; its queries a product of the normed query latent, its keys of the
///    layer's input LayerNorm-ed at 1e-6 with a bias; the first `qk_rope_head_dim` channels of each query head and of each key turned in HALVES (j, j +
///    qk_rope_head_dim / 2) by the attention's angles (`Indexer::rope_style`), where the attention's own are interleaved pairs; a token's score sum_h
///    w_h relu(q_h . k / sqrt(index_head_dim)), w the weights' product of the input over sqrt(heads).
///  - `mlp_layer_types` a layer, "dense" (a gated MLP of `intermediate_size`) or "sparse" (the experts); without it layer i is sparse where i >=
///    `first_k_dense_replace` (1 where unsaid) and i is a multiple of `moe_layer_freq` (1). The experts: `n_routed_experts` of `moe_intermediate_size`,
///    the sigmoid of the router's fp32 logits, the choice among the scores plus the choice bias; with `n_group` and `topk_group` (both or neither), inside
///    the best groups (a group's score the sum of its two best), the other groups' experts at a rank of 0 and not out of the choice
///    (`Router::groups_zero`: the release fills their scores with 0.0); the best `num_experts_per_tok` kept, their own scores divided by their sum plus
///    1e-20 (`norm_topk_prob`, true where unsaid) and times `routed_scaling_factor` (2.5); and one shared MLP of `moe_intermediate_size` x
///    `n_shared_experts` (1), added.
///  - the head is its own matrix unless the config ties it; the logits the product's bf16 output.
/// The norms are RMS norms computed in fp32, cast, then times the weight (`Rounding::Twice`); a gated norm's gate is bf16 products around a bf16 SiLU.
/// Stored formats (`quantization_config`): FP8 E4M3 matrices in square blocks, each with its scales (`weight_scale_inv`), every product of a layer but the
/// modules of `modules_to_not_convert` (as released: the head, the gated norms' two products and the indexer's head weights); the routers, the norms and
/// the embedding are bf16. `num_nextn_predict_layers` must be 0 or unsaid: the release has no draft layers.
fn axk2(tc: &Map<String, Value>, prefix: &str, mt: &str, tied_top: Option<bool>, quant: Option<&Value>) -> Result<Described> {
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, tied_top)?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("hidden_act", &Value::from("silu"))?;
    for x in ["attention_bias", "mlp_bias"] {
        k.expect(x, &Value::Bool(false))?;
    }
    // (the forms the release's keys name, the one the class has: a gated norm, the output gate, in the queries' product)
    for x in ["gated_norm", "attention_output_gate", "attn_gate_fused"] {
        k.expect(x, &Value::Bool(true))?;
    }
    k.expect("num_nextn_predict_layers", &Value::from(0))?;
    k.expect("scoring_func", &Value::from("sigmoid"))?;
    k.expect("topk_method", &Value::from("noaux_tc"))?;
    if let Some(v) = k.raw("layer_types") {
        let ok = v.as_array().is_some_and(|a| a.len() >= layers && a.iter().all(|x| x.as_str() == Some("indexed_attention")));
        if !ok {
            return err(format!("{mt}: layer_types is not {layers} layers of indexed_attention: no other sort of layer is supported"));
        }
    }
    let rank = k.opt_usize("gated_norm_rank")?.unwrap_or(16);
    if rank == 0 {
        return err(format!("{mt}: gated_norm_rank = 0 is not a rank"));
    }
    // the latent attention
    let heads = k.usize("num_attention_heads")?;
    // (the latent attention has one shared key part and a latent, not key heads: a ratio of the two counts other than 1 is not this layout)
    k.expect("num_key_value_heads", &Value::from(heads))?;
    let (nope, rd, vd, kvl) = (k.usize("qk_nope_head_dim")?, k.usize("qk_rope_head_dim")?, k.usize("v_head_dim")?, k.usize("kv_lora_rank")?);
    if rd == 0 || rd % 2 != 0 {
        return err(format!("{mt}: qk_rope_head_dim = {rd} is not a rotary's pairs"));
    }
    // (both overwritten by the config class: head_dim is qk_rope_head_dim, which the rotary's frequencies are over; qk_head_dim the two widths' sum)
    k.opt_usize("head_dim")?;
    k.opt_usize("qk_head_dim")?;
    let ql = match k.opt_usize("q_lora_rank")? {
        Some(r) if r > 0 => r,
        r => return err(format!("{mt}: q_lora_rank = {r:?}: the layout's indexer and its output gate read the query latent, which it must have")),
    };
    let rope = match k.raw("rope_parameters") {
        Some(Value::Object(o)) => rope(o, rd, max_pos, &format!("{mt} rope_parameters"))?,
        _ => legacy_rope(&k, rd, max_pos)?,
    };
    let rope = Rope { style: RopeStyle::Interleaved, ..rope };
    let mut scale = ((nope + rd) as f32).powf(-0.5);
    if let Rope { scaling: RopeScaling::Yarn { factor, mscale_all_dim: Some(m), .. }, .. } = &rope {
        let ms = if *factor <= 1.0 || *m == 0.0 { 1.0 } else { 0.1 * m * factor.ln() + 1.0 };
        scale *= (ms * ms) as f32;
    }
    // the indexer
    let (ih, idim, itop) =
        (k.opt_usize("index_n_heads")?.unwrap_or(16), k.opt_usize("index_head_dim")?.unwrap_or(128), k.opt_usize("index_topk")?.unwrap_or(2048));
    if ih == 0 || idim < rd || itop == 0 {
        return err(format!("{mt}: an indexer of {ih} heads of {idim} keeping {itop} tokens, under a rotary of {rd} channels"));
    }
    let twice = |e: f32| Norm { rounding: Rounding::Twice, ..Norm::rms(e) };
    let mla = Mla {
        heads,
        q_lora: Some(ql),
        kv_lora: kvl,
        nope,
        rope_dim: rd,
        v_dim: vd,
        rope: Some(rope.clone()),
        // (the latents' norms take the norm class's own epsilon, not the config's)
        q_norm: twice(1e-6),
        kv_norm: twice(1e-6),
        gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::InQuery, norm: None }),
        scale,
        absorbed: true,
        indexer: Some(Indexer {
            heads: ih,
            head_dim: idim,
            top_k: itop,
            block: 1,
            shared: false,
            form: IndexForm::LAYER_KEYS,
            rope: rd,
            // (the indexer turns its channels in halves, where its attention's rotary is interleaved pairs)
            rope_style: Some(RopeStyle::Half),
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
        }),
        head_mix: 0,
        mix_whole: false,
        sinks: false,
        window: None,
        pos_scale: false,
        kv_from: None,
        rope_learned: false,
        q_raw: true,
        lora_scales: None,
        k_rope_norm: None,
        kept: false,
    };
    // the feed-forward
    let (first_dense, freq) = (k.opt_usize("first_k_dense_replace")?.unwrap_or(1), k.opt_usize("moe_layer_freq")?.unwrap_or(1));
    if freq == 0 {
        return err(format!("{mt}: moe_layer_freq = 0 is not an interval of layers"));
    }
    let sparse: Vec<bool> = match k.raw("mlp_layer_types") {
        None | Some(Value::Null) => (0..layers).map(|l| l >= first_dense && l % freq == 0).collect(),
        Some(Value::Array(a)) if a.len() >= layers => a[..layers]
            .iter()
            .enumerate()
            .map(|(l, x)| match x.as_str() {
                Some("dense") => Ok(false),
                Some("sparse") => Ok(true),
                _ => err(format!("{mt}: mlp_layer_types[{l}] = {x} is not dense or sparse")),
            })
            .collect::<Result<_>>()?,
        Some(v) => return err(format!("{mt}: mlp_layer_types = {v} is not a sort a layer for {layers} layers")),
    };
    let inter = k.usize("intermediate_size")?;
    let (ne, top_k, moe_inter) = (k.usize("n_routed_experts")?, k.usize("num_experts_per_tok")?, k.usize("moe_intermediate_size")?);
    let n_shared = k.opt_usize("n_shared_experts")?.unwrap_or(1);
    if n_shared == 0 {
        return err(format!("{mt}: n_shared_experts = 0 is not supported: the layout's mixture has a shared MLP"));
    }
    let shared_inter = moe_inter * n_shared;
    if top_k == 0 || top_k > ne {
        return err(format!("{mt}: num_experts_per_tok = {top_k} of {ne} experts"));
    }
    // (groups: both keys or neither, as the config class holds them; the Light releases route with none)
    let groups = match (k.opt_usize("n_group")?, k.opt_usize("topk_group")?) {
        (None, None) => None,
        (Some(ng), Some(tg)) if ng > 0 && ne % ng == 0 && tg > 0 && tg <= ng => Some((ng, tg)),
        (ng, tg) => {
            return err(format!(
                "{mt}: n_group = {ng:?} and topk_group = {tg:?} for {ne} experts: both or neither, the experts in whole groups of which no more are kept"
            ))
        }
    };
    let router = Router {
        score: RouterScore::Sigmoid,
        logit_scale: 1.0,
        bias: true,
        groups,
        top_k,
        renorm: k.bool("norm_topk_prob", true)?,
        scale: k.opt_f64("routed_scaling_factor")?.unwrap_or(2.5) as f32,
        hash: false,
        routers: 1,
        expert_scale: false,
        bias_on_logits: false,
        // (the groups not kept: their scores filled with 0.0, not left out)
        groups_zero: groups.is_some(),
        learned_scale: false,
        rounded: false,
        capacity: None,
    };
    let silu = Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
    k.raw("quantization_config");
    let fp8 = Fp8::parse(quant, mt)?;
    let held = |w: &str| fp8.as_ref().is_some_and(|f| f.holds(w));
    let n = twice(eps);
    let gated = Norm { kind: NormKind::GatedRms, ..n };
    let gate_shapes = [("norm_in", vec![d]), ("norm_in_gate_down", vec![rank, d]), ("norm_in_gate_up", vec![d, rank])];
    let (mut shapes, mut scales) = (BTreeMap::new(), BTreeMap::new());
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    for (l, &is_sparse) in sparse.iter().enumerate() {
        let p = names::HF.layer(prefix, l);
        let mut ar = names::roles(part::AXK2_NORM_IN, &p, 0, all);
        ar.extend(but(part::MLA, &p, 0, &["q", "g"]));
        ar.extend(but(part::MLA_INDEXER, &p, 0, &["indexer_pool_ape", "indexer_pool_gate"]));
        shape_roles(&mut shapes, &ar, &gate_shapes);
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("q_a", vec![ql, d]),
                ("q_a_norm", vec![ql]),
                ("q_b", vec![heads * (nope + rd + vd), 2 * ql]),
                ("kv_a", vec![kvl + rd, d]),
                ("kv_a_norm", vec![kvl]),
                ("kv_b", vec![heads * (nope + vd), kvl]),
                ("o", vec![d, heads * vd]),
                ("indexer_wq_b", vec![ih * idim, ql]),
                ("indexer_wk", vec![idim, d]),
                ("indexer_k_norm", vec![idim]),
                ("indexer_k_norm_bias", vec![idim]),
                ("indexer_weights", vec![ih, d]),
            ],
        );
        let (fr, body) = if is_sparse {
            let mut fr = names::roles(part::AXK2_NORM_POST, &p, 0, all);
            fr.extend(names::roles(part::MOE, &p, ne, all));
            shape_roles(&mut shapes, &fr, &gate_shapes);
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("router", vec![ne, d]),
                    ("choice_bias", vec![ne]),
                    ("experts_gate_up", vec![moe_inter, d]),
                    ("experts_down", vec![d, moe_inter]),
                    ("shared_gate", vec![shared_inter, d]),
                    ("shared_up", vec![shared_inter, d]),
                    ("shared_down", vec![d, shared_inter]),
                ],
            );
            let moe = Moe {
                router: router.clone(),
                experts: ne,
                expert: silu,
                shared: Some(silu),
                shared_gate: false,
                latent: None,
                shared_average: false,
                experts_from: None,
                zero_experts: 0,
                input_of: None,
                sink: 0,
                out_norm: None,
                conv: None,
            };
            (fr, Ffn::Moe(moe))
        } else {
            let mut fr = names::roles(part::NORM_POST, &p, 0, all);
            fr.extend(names::roles(part::MLP_BODY, &p, 0, all));
            shape_roles(&mut shapes, &fr, &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            (fr, Ffn::Mlp(silu))
        };
        // (the stored formats: a product the quantization_config does not leave out is FP8 with its scales; a layer's experts as its first expert's)
        for (_, src) in ar.iter().chain(&fr).filter(|(role, _)| AXK2_FP8.contains(&role.as_str())) {
            let fp8 = match src {
                Source::Tensor(w) => held(w),
                Source::Experts(e) => e.first().and_then(|x| x.first()).is_some_and(|w| held(w)),
                _ => false,
            };
            if fp8 {
                scales.extend(src.names().into_iter().map(|w| (w.clone(), format!("{w}_scale_inv"))));
            }
        }
        blocks.push(Block { norm_in: gated, body: Body::Mixer(Mixer::Mla(mla.clone())), norm_out: None, residual: Residual::Add });
        blocks.push(Block { norm_in: if is_sparse { gated } else { n }, body: Body::Ffn(body), norm_out: None, residual: Residual::Add });
        roles.push(ar);
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        // (the logits in bf16: the release's lm_head is a bf16 product, its output the logits)
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::Once, correction: false, vocab_scale: None, masked: None },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rope),
    };
    let mut out = finish(&k, desc, &names::HF, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    (out.shapes, out.scales) = (shapes, scales);
    out.fp8_block = fp8.map(|f| f.block);
    Ok(out)
}

/// The roles whose matrices a release may hold in FP8 (GLM's `quantization_config`): the products of the attention and the feed-forward, and the indexer's
/// query and key products (GLM-5.3 holds them so; GLM-5.3-Flash's list leaves its attention out); not the routers, the norms, the convolutions or the
/// indexer's head weights (bf16 in both releases, fp32 in transformers: GlmMoeDsaPreTrainedModel's `_keep_in_fp32_modules`).
const FP8_ROLES: &[&str] = &[
    "indexer_wq_b",
    "indexer_wk",
    "q",
    "k",
    "v",
    "beta",
    "decay_a",
    "decay_b",
    "gate_a",
    "gate_b",
    "o",
    "q_a",
    "q_b",
    "kv_a",
    "kv_b",
    "gate",
    "up",
    "down",
    "shared_gate",
    "shared_up",
    "shared_down",
    "experts_gate_up",
    "experts_down",
];

/// The top-level keys of a multimodal config that the text model does not read.
fn top_keys(top: &Map<String, Value>, what: &str, known: &[&str]) -> Result<()> {
    not_understood(what, top.keys().filter(|k| !known.contains(&k.as_str()) && !inert(k)))
}

/// Kimi-K3 (`kimi_k3`, a `kimi_linear` text model; Kimi-K3.1's `kimi_k31` is the same layout with the latent attention's sparse indexer, `dsa_config`): Kimi
/// delta attention and gated NoPE MLA, the depth mix over groups of `attn_res_block_size` layers, a dense first layer then the latent MoE, situ activations,
/// KimiRMSNorm (two roundings).
fn kimi(c: &ModelConfig) -> Result<Described> {
    let (mt, tc) = ("kimi_linear", &c.text);
    top_keys(&c.top, &c.model_type, &["text_config", "vision_config", "quantization_config", "tie_word_embeddings"])?;
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, None)?;
    if k.str("hidden_act")? != Some("situ") {
        return err(format!("{mt}: only situ is supported"));
    }
    let situ = Act::Situ { beta: k.f64("activation_situ_beta")? as f32, linear: k.f64("activation_situ_linear_beta")? as f32 };
    let mlp = Mlp { act: situ, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
    let twice = |e: f32| Norm { rounding: Rounding::Twice, ..Norm::rms(e) };
    for (x, want) in [("mla_use_nope", true), ("mla_use_output_gate", true), ("latent_moe_use_norm", true), ("moe_renormalize", true)] {
        if k.bool(x, want)? != want {
            return err(format!("{mt}: {x} = {} is not supported", !want));
        }
    }
    k.expect("moe_router_activation_func", &Value::from("sigmoid"))?;
    k.expect("num_expert_group", &Value::from(1))?;
    k.expect("topk_group", &Value::from(1))?;
    k.expect("topk_method", &Value::from("noaux_tc"))?;
    // (grouped top-k over one group of all the experts, which the two above make it, is the plain top-k)
    let _ = k.raw("use_grouped_topk");
    k.expect("moe_layer_freq", &Value::from(1))?;
    k.expect("rope_scaling", &Value::Null)?;
    k.opt_usize("max_position_embeddings")?;
    let la = match k.raw("linear_attn_config") {
        Some(Value::Object(o)) => o,
        _ => return err(format!("{mt}: no linear_attn_config")),
    };
    let lk = Keys::new(la, "linear_attn_config");
    let list = |x: &str| -> Result<BTreeSet<u64>> {
        lk.raw(x)
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .ok_or_else(|| Error(format!("{mt}: no linear_attn_config.{x}")))
    };
    let (kda_l, full_l) = (list("kda_layers")?, list("full_attn_layers")?);
    if (1..=layers as u64).any(|n| kda_l.contains(&n) == full_l.contains(&n)) {
        return err(format!("{mt}: kda_layers and full_attn_layers are not the {layers} layers (1-based) split in two"));
    }
    if !lk.bool("use_full_rank_gate", false)? {
        return err(format!("{mt}: a low-rank output gate in the delta attention is not supported"));
    }
    let (kh, kd) = (lk.usize("num_heads")?, lk.usize("head_dim")?);
    let lin = Linear {
        kind: LinearKind::KimiDelta,
        k_heads: kh,
        v_heads: kh,
        k_dim: kd,
        v_dim: kd,
        conv: lk.usize("short_conv_kernel_size")?,
        decay: Decay::Bounded(lk.f64("gate_lower_bound")? as f32),
        gate_act: Act::Sigmoid,
        // (the release gives the delta attention's output norm `config.rms_norm_eps`, as the GPU operation takes it)
        norm_eps: eps,
        state_f32: true,
        rounding: LinearRounding::F32,
    };
    lk.finish()?;
    let heads = k.usize("num_attention_heads")?;
    k.expect("num_key_value_heads", &Value::from(heads))?;
    let (nope, rd) = (k.usize("qk_nope_head_dim")?, k.usize("qk_rope_head_dim")?);
    let mla = Mla {
        heads,
        q_lora: Some(k.usize("q_lora_rank")?),
        kv_lora: k.usize("kv_lora_rank")?,
        nope,
        rope_dim: rd,
        v_dim: k.usize("v_head_dim")?,
        rope: None,
        q_norm: twice(crate::kimi::LATENT_NORM_EPS),
        kv_norm: twice(crate::kimi::LATENT_NORM_EPS),
        gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: None }),
        scale: ((nope + rd) as f32).powf(-0.5),
        absorbed: true,
        indexer: None,
        head_mix: 0,
        mix_whole: false,
        sinks: false,
        window: None,
        pos_scale: false,
        kv_from: None,
        rope_learned: false,
        q_raw: false,
        lora_scales: None,
        k_rope_norm: None,
        kept: false,
    };
    // Kimi-K3.1's sparse attention (`dsa_config`): on the latent attention layers it names (1-based), the sparse attention's indexer of a key a token, the
    // gated form, its keys RMS-normed at the model's eps or LayerNorm-ed with a bias (`index_k_norm_type`); the indexer's query from the q latent
    let dsa = match k.raw("dsa_config") {
        None | Some(Value::Null) => None,
        Some(Value::Object(o)) => {
            let dk = Keys::new(o, "kimi_linear: dsa_config");
            let named = if dk.raw("dsa_layers").is_some() { "dsa_layers" } else { "layers" };
            let on: BTreeSet<u64> = dk
                .raw(named)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(Value::as_u64).collect())
                .ok_or_else(|| Error(format!("{mt}: dsa_config names no layers")))?;
            if let Some(l) = on.iter().find(|&&l| l == 0 || l > layers as u64 || kda_l.contains(&l)) {
                return err(format!("{mt}: dsa_config names layer {l}, which is not one of the latent attention's (1-based)"));
            }
            let key = match dk.str("index_k_norm_type")?.unwrap_or("rmsnorm") {
                "rmsnorm" => Norm::rms(eps),
                "layernorm" => Norm { kind: NormKind::Layer, ..Norm::rms(eps) },
                other => return err(format!("{mt}: dsa_config.index_k_norm_type {other}: rmsnorm or layernorm")),
            };
            // (a rotary on the indexer's first dims, picks shared across layers and an FP8 indexer are not described)
            for (x, want) in [("index_rope_dim", 0), ("index_topk_freq", 1), ("index_skip_topk_offset", 1)] {
                dk.expect(x, &Value::from(want))?;
            }
            dk.expect("indexer_use_fp8", &Value::Bool(false))?;
            let ix = Indexer {
                heads: dk.usize("index_num_heads")?,
                head_dim: dk.usize("index_head_dim")?,
                top_k: dk.usize("index_topk")?,
                block: 1,
                shared: false,
                form: IndexForm::Gated { key },
                rope: 0,
                rope_style: None,
                q_in: None,
                pos_scale: false,
                rope_tail: false,
                key_eps_other: None,
            };
            dk.finish()?;
            Some((on, ix))
        }
        Some(v) => return err(format!("{mt}: dsa_config {v}: an object")),
    };
    let dense = k.usize("first_k_dense_replace")?;
    let inter = k.usize("intermediate_size")?;
    let moe_inter = k.usize("moe_intermediate_size")?;
    let ne = k.usize("num_experts")?;
    // (the routed experts as released: MXFP4, 4-bit floats in groups of 32 with a byte's scale each, as compressed-tensors packs them; every other matrix bf16)
    let mxfp4 = match k.raw("quantization_config") {
        None => false,
        Some(q) => {
            kimi_mxfp4(q)?;
            true
        }
    };
    let mut scales = std::collections::BTreeMap::new();
    let n_shared = k.usize("num_shared_experts")?;
    let shared = n_shared > 0;
    let lat = k.usize("routed_expert_hidden_size")?;
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: None,
            top_k: k.usize("num_experts_per_token")?,
            renorm: true,
            scale: k.f64("routed_scaling_factor")? as f32,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: mlp,
        shared: shared.then_some(mlp),
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: Some(Latent { dim: lat, norm_in: None, expert_norm: None, norm_out: Some(twice(eps)) }),
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let group = k.usize("attn_res_block_size")?;
    let prefix = "language_model.model.";
    let n = twice(eps);
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    for l in 0..layers {
        let p = names::KIMI.layer(prefix, l);
        let mut r = names::roles(part::KIMI_ATTN_MIX, &p, 0, all);
        let mixer = if kda_l.contains(&(l as u64 + 1)) {
            let x = but(part::KDA, &p, 0, &["gate_a", "gate_b"]);
            // (each matrix's shape, which the lowering to the executor sizes its products by and names its tensors with; the forget gate's low rank the delta
            // heads' size)
            let qd = kh * kd;
            shape_roles(
                &mut shapes,
                &x,
                &[
                    ("q", vec![qd, d]),
                    ("k", vec![qd, d]),
                    ("v", vec![qd, d]),
                    ("gate", vec![qd, d]),
                    ("decay_a", vec![kd, d]),
                    ("beta", vec![kh, d]),
                    ("o", vec![d, qd]),
                    ("decay_b", vec![qd, kd]),
                ],
            );
            r.extend(x);
            Mixer::Linear(lin.clone())
        } else {
            let x = but(part::MLA, &p, 0, &["q"]);
            let (ql, hv) = (mla.q_lora.unwrap_or(0), heads * mla.v_dim);
            shape_roles(
                &mut shapes,
                &x,
                &[
                    ("q_a", vec![ql, d]),
                    ("g", vec![hv, d]),
                    ("kv_a", vec![mla.kv_lora + rd, d]),
                    ("q_b", vec![heads * (nope + rd), ql]),
                    ("kv_b", vec![heads * (nope + mla.v_dim), mla.kv_lora]),
                    ("o", vec![d, hv]),
                ],
            );
            r.extend(x);
            let indexer = dsa.as_ref().filter(|(on, _)| on.contains(&(l as u64 + 1))).map(|(_, ix)| ix.clone());
            if let Some((IndexForm::Gated { key }, ix)) = indexer.as_ref().map(|ix| (ix.form, ix)) {
                let x =
                    names::roles(part::MLA_INDEXER, &p, 0, |x| !x.starts_with("indexer_pool") && (key.kind == NormKind::Layer || x != "indexer_k_norm_bias"));
                let (ih, id) = (ix.heads, ix.head_dim);
                shape_roles(&mut shapes, &x, &[("indexer_wq_b", vec![ih * id, ql]), ("indexer_wk", vec![id, d]), ("indexer_weights", vec![ih, d])]);
                r.extend(x);
            }
            Mixer::Mla(Mla { indexer, ..mla.clone() })
        };
        blocks.push(Block { norm_in: n, body: Body::Mixer(mixer), norm_out: None, residual: Residual::DepthMix(DepthMixP::kimi(l % group == 0)) });
        roles.push(r);
        let mut r = names::roles(part::KIMI_FFN_MIX, &p, 0, all);
        let body = if l < dense {
            r.extend(names::roles(part::MLP_BODY, &p, 0, all));
            shape_roles(&mut shapes, &r, &[("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            Body::Ffn(Ffn::Mlp(mlp))
        } else {
            let mut x = names::roles(part::KIMI_MOE, &p, ne, |x| shared || !x.starts_with("shared_"));
            // (MXFP4 experts as released: each matrix its codes, `.weight_packed`, and its scales)
            for (_, src) in x.iter_mut().filter(|(role, _)| mxfp4 && role.starts_with("experts_")) {
                if let Source::Experts(e) = src {
                    for w in e.iter_mut().flatten() {
                        w.push_str("_packed");
                        scales.insert(w.clone(), w.replace(".weight_packed", ".weight_scale"));
                    }
                }
            }
            let si = n_shared * moe_inter;
            // (an expert's matrices at their rows and columns, on the latent: its codes as released are two to a byte, their scales `scales`')
            shape_roles(
                &mut shapes,
                &x,
                &[
                    ("router", vec![ne, d]),
                    ("latent_down", vec![lat, d]),
                    ("latent_up", vec![d, lat]),
                    ("experts_gate_up", vec![moe_inter, lat]),
                    ("experts_down", vec![lat, moe_inter]),
                    ("shared_gate", vec![si, d]),
                    ("shared_up", vec![si, d]),
                    ("shared_down", vec![d, si]),
                ],
            );
            r.extend(x);
            Body::Ffn(Ffn::Moe(moe.clone()))
        };
        blocks.push(Block { norm_in: n, body, norm_out: None, residual: Residual::DepthMix(DepthMixP::kimi(false)) });
        roles.push(r);
    }
    // (the checkpoint's next-token-prediction layers, which the description does not use yet)
    let mtp_layers = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(0);
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head {
            tied,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::DepthMix,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, &names::KIMI, prefix, roles, mtp_layers)?;
    // (the embedding's and the head's too: every matrix a product multiplies by or a token's row is read from)
    shapes.extend(std::iter::once(&out.embed).chain(&out.head).map(|n| (n.clone(), vec![vocab, d])));
    (out.scales, out.shapes) = (scales, shapes);
    Ok(out)
}

/// Kimi-K3's vision tower and its projector (`kinds::TowerDesc`; the release's `MoonViT3dPretrainedModel` and `PatchMergerMLPV2`, as SGLang's
/// `kimi_k3_vl` runs them) added to its text model's description `d`: an image at its own size where the processor's bounds hold it, padded with black to
/// whole blocks of `merge_kernel_size` patches of `patch_size` pixels; the patch product with no bias plus the learned table of `init_pos_emb_height` x
/// `init_pos_emb_width` rows resized to the image's grid (`PatchEmbed::LinearEdgeTable` with no norm; the class's fixed table of times is of a video's
/// frames, and zero for a picture's one); `vt_num_hidden_layers` layers over the whole image (`TowerMixer::Slim`: RMS norms, `vt_num_attention_heads`
/// heads over `qkv_hidden_size`, turned by the patches' columns and rows at theta 10,000, no bias anywhere); the tower's last RMS norm, a block's rows
/// side by side through as many neurons and the projector's GELU into the text's width, and an RMS norm of that (`projector_ln_eps`). The tower's own
/// norms name no eps: torch's own then, f32's. The rows at the text's positions, at `media_placeholder_token_id`: one place an image in the prompt, which
/// the processor writes the image's size before (`vision::NavitCut`). `d` as it is where the config says no tower, or the checkpoint of the tensors
/// `have` holds none. Refused in words: any other form of the class's parts (its LayerNorms, biases, other mergers).
fn kimi_tower(mut d: Described, c: &ModelConfig, have: Option<&BTreeSet<String>>) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let Some(v) = c.top.get("vision_config").filter(|v| !v.is_null()) else { return Ok(d) };
    if have.is_some_and(|h| !h.contains(part::KIMI_TOWER[0].1)) {
        return Ok(d);
    }
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let one = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, n, heads) = (one("vt_hidden_size", 1024)?, one("vt_num_hidden_layers", 27)?, one("vt_num_attention_heads", 12)?);
    let (width, inter) = (one("qkv_hidden_size", 1536)?, one("vt_intermediate_size", 4096)?);
    let (patch, side) = (one("patch_size", 14)?, one("init_pos_emb_height", 64)?);
    let tower_act = act(k.str("activation_func")?.unwrap_or("gelu_pytorch_tanh"))?;
    let proj_act = act(k.str("projector_hidden_act")?.unwrap_or("gelu"))?;
    let out_eps = k.opt_f64("projector_ln_eps")?.unwrap_or(1e-5) as f32;
    let merge = match k.raw("merge_kernel_size") {
        None => 2,
        Some(Value::Array(a)) if a.len() == 2 && a[0] == a[1] && a[0].as_u64().is_some_and(|m| m > 0) => a[0].as_u64().unwrap_or(0) as usize,
        Some(x) => return err(format!("vision_config: merge_kernel_size {x}: not a square of patches")),
    };
    let out = d.desc.hidden;
    // (the class's parts this tower is made of: whatever a config says otherwise is another tower)
    for (key, want) in [
        ("init_pos_emb_width", Value::from(side)),
        ("pos_emb_type", Value::from("divided_fixed")),
        ("pos_emb_interpolation_mode", Value::from("bilinear")),
        ("patch_embed_proj_bias", Value::Bool(false)),
        ("attn_bias", Value::Bool(false)),
        ("linear_bias", Value::Bool(false)),
        ("norm_type", Value::from("rmsnorm")),
        ("mlp_type", Value::from("mlp2")),
        ("merge_type", Value::from("sd2_tpool")),
        ("mm_projector_type", Value::from("patchmergerv2")),
        ("mm_hidden_size", Value::from(hidden)),
        ("text_hidden_size", Value::from(out)),
    ] {
        k.expect(key, &want)?;
    }
    // (a video's frames, and how a server runs the attention)
    let _ = (k.raw("init_pos_emb_time"), k.raw("_attn_implementation"));
    k.finish()?;
    if [hidden, n, heads, width, inter, patch, side].contains(&0) || width % heads != 0 || (width / heads) % 4 != 0 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {width} of {hidden}, an MLP of {inter}, patches of {patch} pixels in blocks of {merge}, a table of {side} rows a side: not a tower of this kind"
        ));
    }
    if !matches!(tower_act, Act::Gelu | Act::GeluTanh) || !matches!(proj_act, Act::Gelu | Act::GeluTanh) {
        return err(format!(
            "vision_config: activation_func {tower_act:?} and projector_hidden_act {proj_act:?}, where the tower and its projector take GELUs"
        ));
    }
    let image_token = match c.top.get("media_placeholder_token_id").filter(|x| !x.is_null()).map_or(Some(163_605), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("media_placeholder_token_id {t:?}: an image's token must be one of the vocabulary's {}", d.desc.vocab)),
    };
    let block = merge * merge * hidden;
    let mut shapes = std::mem::take(&mut d.shapes);
    let own = names::roles(part::KIMI_TOWER, "", 0, all);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, 3, patch, patch]),
            ("pos", vec![side, side, hidden]),
            ("post_norm", vec![hidden]),
            ("proj_up", vec![block, block]),
            ("proj_down", vec![out, block]),
            ("out_norm", vec![out]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::KIMI_TOWER_LAYER, &format!("vision_tower.encoder.blocks.{l}"), 0, all);
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("norm_in", vec![hidden]),
                    ("qkv", vec![3 * width, hidden]),
                    ("o", vec![hidden, width]),
                    ("norm_ffn", vec![hidden]),
                    ("up", vec![inter, hidden]),
                    ("down", vec![hidden, inter]),
                ],
            );
            r
        })
        .collect();
    d.shapes = shapes;
    let layer = TowerLayer { mixer: TowerMixer::Slim { heads, width, act: tower_act, theta: 10_000.0 }, inter, eps: f32::EPSILON };
    d.tower = Some(TowerDesc {
        patches: Patches { channels: 3, patch, frames: 1, merge, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::LinearEdgeTable { side, eps: None, class: false },
        layers: vec![layer; n],
        projector: TowerOut::Mlp(Projector {
            norm_eps: 0.0,
            hidden: block,
            act: proj_act,
            out,
            bias: false,
            merged_norm: None,
            merging: false,
            post_norm: None,
            post_rms: Some(f32::EPSILON),
            bare: true,
            out_rms: Some(out_eps),
        }),
        splice: Splice { image_token, place: "<|media_pad|>", positions: ImagePositions::Sequence, marks: None, after_norm: false },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| !["vision_tower.", "mm_projector."].contains(&u.as_str()));
    Ok(d)
}

/// Kimi-K3's `quantization_config` as released: compressed-tensors' `mxfp4-pack-quantized`, 4-bit floats in symmetric groups of 32, the attention, the shared experts, the
/// dense layer's MLP and the head left out (so only the routed experts are packed). Anything else is refused with what differs.
fn kimi_mxfp4(q: &Value) -> Result<()> {
    let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
    let what = "kimi_linear: quantization_config";
    if s(q, "quant_method").as_deref() != Some("compressed-tensors") || s(q, "format").as_deref() != Some("mxfp4-pack-quantized") {
        return err(format!("{what}: {:?} {:?}, where the description reads compressed-tensors' mxfp4-pack-quantized", s(q, "quant_method"), s(q, "format")));
    }
    let groups = q.get("config_groups").and_then(Value::as_object).ok_or_else(|| Error(format!("{what}: no config_groups")))?;
    if groups.len() != 1 {
        return err(format!("{what}: {} config groups, where the description reads one", groups.len()));
    }
    let w = groups.values().next().and_then(|g| g.get("weights")).ok_or_else(|| Error(format!("{what}: a config group with no weights")))?;
    let n = |k: &str| w.get(k).and_then(Value::as_u64);
    if n("num_bits") != Some(4)
        || n("group_size") != Some(32)
        || s(w, "type").as_deref() != Some("float")
        || s(w, "strategy").as_deref() != Some("group")
        || w.get("symmetric").and_then(Value::as_bool) != Some(true)
    {
        return err(format!("{what}: weights {w}, where the description reads 4-bit floats in symmetric groups of 32"));
    }
    let ignore: Vec<String> =
        q.get("ignore").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    for part in ["self_attn", "shared_experts", "mlp", "lm_head"] {
        if !ignore.iter().any(|x| x.contains(part)) {
            return err(format!("{what}: the {part} matrices are packed too, where the description reads them in bf16"));
        }
    }
    Ok(())
}

/// The roles whose matrices a Ling release holds in FP8 where its `quantization_config` does not leave their module out: every product of a layer (the
/// modules that are `nn.Linear`); not the router (a parameter, and listed), the convolutions, the norms, A_log or dt_bias.
const LING_FP8: &[&str] = &[
    "q",
    "k",
    "v",
    "o",
    "decay",
    "gate",
    "beta",
    "q_a",
    "q_b",
    "kv_a",
    "kv_b",
    "g",
    "up",
    "down",
    "shared_gate",
    "shared_up",
    "shared_down",
    "experts_gate_up",
    "experts_down",
];

/// The wrapper's own `rope_scaling`, which the release's config.json gained on 2026-12-07 (the repository's "YaRN rope scaling for 1M context") beside a
/// wrapper `max_position_embeddings` four times the text model's: `{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144,
/// "partial_rotary_factor": 0.5, "rope_theta": 6000000}`. No reader of the text model applies it. The release's rotary is built from the text config (the
/// text model is made from `config.text_config`, whose own `rope_scaling` is null), vLLM's from the text config's `rope_parameters`, SGLang's from the
/// same with the type set to the default, and the GGUF converter takes the text config's keys over the wrapper's. The description therefore keeps the
/// plain rotary and the text model's own 262,144 positions (`ModelConfig::shared` reads the text model's `max_position_embeddings` over the wrapper's).
/// Only this form is set aside, and only where it agrees with the text model (yarn, a factor past 1, the text model's positions and base, the wrapper's
/// positions their product); any other `rope_scaling` here is refused by name, as the text model's own is.
fn ling_wrapper_rope(c: &ModelConfig) -> Result<()> {
    let Some(v) = c.top.get("rope_scaling").filter(|v| !v.is_null()) else { return Ok(()) };
    let bad = |why: String| -> Result<()> { err(format!("{}: rope_scaling = {v} is not supported: {why}", c.model_type)) };
    let Some(m) = v.as_object() else { return bad("it is not an object".into()) };
    const KEYS: [&str; 6] = ["rope_type", "type", "factor", "original_max_position_embeddings", "partial_rotary_factor", "rope_theta"];
    if let Some(k) = m.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return bad(format!("its key {k} is not one of the wrapper's YaRN extension ({})", KEYS.join(", ")));
    }
    if m.get("rope_type").or_else(|| m.get("type")) != Some(&Value::from("yarn")) {
        return bad("only yarn is set aside here".into());
    }
    let factor = match m.get("factor").and_then(Value::as_f64) {
        Some(f) if f.is_finite() && f > 1.0 => f,
        _ => return bad("its factor is not a number past 1".into()),
    };
    let Some(original) = m.get("original_max_position_embeddings").and_then(Value::as_u64) else {
        return bad("no original_max_position_embeddings".into());
    };
    if let Some(t) = c.text.get("max_position_embeddings").and_then(Value::as_u64).filter(|t| *t != original) {
        return bad(format!("its original_max_position_embeddings is not the text model's {t} positions"));
    }
    if let (Some(a), Some(b)) = (m.get("rope_theta").and_then(Value::as_f64), c.text.get("rope_theta").and_then(Value::as_f64)) {
        if a != b {
            return bad(format!("its rope_theta {a} is not the text model's {b}"));
        }
    }
    if let Some(p) = c.top.get("max_position_embeddings") {
        if p.as_f64() != Some(original as f64 * factor) {
            return bad(format!("the wrapper's max_position_embeddings {p} is not its original_max_position_embeddings times its factor"));
        }
    }
    Ok(())
}

/// Ling 3 (`bailing_hybrid`, the text model of BailingMoeV3VLForConditionalGeneration, `bailing_moe_v3_vl`): a pre-norm decoder on a plain residual whose
/// layers are of two sorts of mixer and, a layer, a gated SiLU MLP or a mixture of experts, read as the release's own modelling code reads its config
/// (`modeling_bailing_moe_v3_vl.py`), with vLLM's, SGLang's, llama.cpp's and transformers' readings beside it.
///  - `layer_group_size` g: layer l is a latent attention where (l + 1) is a multiple of g, and where l is past the last whole group (l >= layers / g * g);
///    every other layer is the Kimi delta attention. (transformers and SGLang have the first rule alone: the two differ only where the layers are not a
///    whole number of groups, and the release's, vLLM's and llama.cpp's is taken.)
///  - the delta attention (`Linear`, `LinearKind::KimiDelta`): `num_attention_heads` heads of `head_dim` for the queries, keys and values, each of q, k
///    and v its own product and its own causal convolution of `short_conv_kernel_size` taps with a SiLU; q and k l2-normed, q times 1 / sqrt(head_dim);
///    beta the sigmoid of one value a head (`b_proj`); the decay a value a key channel from the full-rank `f_proj` (`no_kda_lora`), with
///    `kda_safe_gate` g = `kda_lower_bound` sigmoid(exp(A_log[head]) (f + dt_bias)) (`Decay::Bounded`), else -exp(A_log[head]) softplus(f + dt_bias);
///    the output RMS-normed a head and times sigmoid of the full-rank `g_proj`, then `o_proj`. No positions.
///  - the latent attention (`Mla`): the queries one product (`q_proj`; with `q_lora_rank`, `q_a_proj`, a norm and `q_b_proj`), the key-value latent of
///    `kv_lora_rank` normed at 1e-6 (the release's norm of the latents takes its default eps, not `rms_norm_eps`; vLLM gives it the config's) with
///    `qk_rope_head_dim` shared key channels beside it; those channels and the queries' last `qk_rope_head_dim` turned in interleaved pairs (2i, 2i + 1)
///    at `rope_theta`, angle i's frequency theta^(-2i / qk_rope_head_dim): `partial_rotary_factor` is in the config and every reference sets it aside
///    (the rotary is the whole of `qk_rope_head_dim`). The scores times 1 / sqrt(qk_nope_head_dim + qk_rope_head_dim). The output gate
///    (`gated_attention_proj_granularity_type`): "head_wise", sigmoid of one value a head on the layer's input, every channel of the head's output
///    times it (`GateFrom::Head`, `g_proj` [heads, hidden]); "element_wise", a value a channel (`GateFrom::Own`). Then the output product, `dense`.
///  - `mrope_section` [t, h, w] (in pairs, summing to qk_rope_head_dim / 2, h = w): where an image's tokens have three positions, the first h + w
///    angles turn by the row's (even angles) and the column's (odd ones) and the last t by the temporal one. A text token's three positions are one,
///    so the text model's rotary is the plain one, and the text model alone is described with no sections. With the vision tower and its projector
///    (`vl_tower`, `VlForm::Ling`: a config's `vision_config`, where the checkpoint holds them) the sections are said (`Rope::alternate`).
///  - the wrapper's own `rope_scaling` (YaRN, for 1M context) is read and set aside: no reader of the text model applies it (`ling_wrapper_rope`).
///  - the first `first_k_dense_replace` layers' feed-forward is a gated MLP of `intermediate_size`; the others `num_experts` of
///    `moe_intermediate_size`: the sigmoid of the router's fp32 logits, the choice among the scores plus `expert_bias`, inside the best `topk_group` of
///    `n_group` groups (a group's score the sum of its two best), the best `num_experts_per_tok` kept, their own scores divided by their sum (not with
///    one expert a token) and times `routed_scaling_factor`; and one shared MLP of `moe_shared_expert_intermediate_size` x `num_shared_experts`, added.
///  - `expert_swiglu_limit_list` and `share_expert_swiglu_limit_list`: a limit a layer for the routed experts and for the shared MLP (0, null or past
///    the list's end: none), on the ACTIVATED gate: min(silu(gate), l) clamp(up, -l, l) (`Clamp::Activated`; not DeepSeek-V4's, which holds the gate
///    before its activation). The dense layers' MLP has none.
///  - `num_nextn_predict_layers` draft layers follow the model's under the same names (`model.layers.{layers + j}`): each a draft head of DeepSeek-V3's
///    form (`MtpInput::Joined`: `enorm`, `hnorm`, `eh_proj`, `final_layernorm`, the model's embedding and head) whose block is a latent attention and
///    the experts; its number is past the limit lists, so its experts have no limit.
/// The norms are RMS norms computed in fp32, cast, then times the weight (`Rounding::Twice`); the head is not the embedding.
/// Keys whose default differs between the release's config class and transformers' are required, not defaulted: `layer_group_size`,
/// `first_k_dense_replace`, `routed_scaling_factor`, `rope_theta`, `kda_safe_gate`, `gated_attention_proj_granularity_type`. Keys of the family's
/// earlier softmax attention that no code of this layout reads (`use_qk_norm`, `group_norm_size`, `linear_silu`, `rotary_dim`) and the config class's
/// training settings are read and select nothing; `use_mla_nope` (SGLang: no rotary) must be false. Ling-3.0's configs write keys no code reads, not
/// the release's own: `use_nGPT`, `up_proj_norm`, `value_norm`, `scale_router_input`, `use_kda_lora`, `mtp_use_kda` (each false) and
/// `num_kv_heads_for_linear_attn` (0) must be as released, and `qk_head_dim` the sum its class makes of it.
/// Stored formats (`quantization_config`): FP8 E4M3 matrices in square blocks, each with its scales (`weight_scale_inv`), every product of a layer but
/// the modules of `modules_to_not_convert` (as released: the embedding, the head, the routers, the delta attention's `b_proj` and the model's latent
/// attentions' `g_proj`; a draft layer's `g_proj` is FP8); the convolutions, the norms, A_log, dt_bias and a draft head's `eh_proj` are not FP8.
fn ling(c: &ModelConfig) -> Result<Described> {
    let (mt, tc, prefix) = ("bailing_hybrid", &c.text, "model.");
    if c.nested {
        top_keys(&c.top, &c.model_type, &["text_config", "vision_config", "quantization_config", "tie_word_embeddings", "norm_query_embeds", "rope_scaling"])?;
        ling_wrapper_rope(c)?;
        // (a key no code of the release reads; only what the release says of it is taken)
        if let Some(v) = c.top.get("norm_query_embeds").filter(|v| !v.is_null() && **v != Value::Bool(false)) {
            return err(format!("{}: norm_query_embeds = {v} is not supported (only false)", c.model_type));
        }
    }
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, c.top.get("tie_word_embeddings").and_then(Value::as_bool))?;
    k.expect("hidden_act", &Value::from("silu"))?;
    for x in ["use_bias", "use_qkv_bias"] {
        k.expect(x, &Value::Bool(false))?;
    }
    // (the config class's keys that its modelling code does not read, the training's; and the earlier softmax attention's, which this layout has none of)
    for x in [
        "max_window_layers",
        "seq_aux",
        "mtp_loss_scaling_factor",
        "embedding_dropout",
        "output_dropout",
        "use_qk_norm",
        "group_norm_size",
        "linear_silu",
        "rotary_dim",
    ] {
        k.raw(x);
    }
    // (keys Ling-3.0's configs write that no code reads, the release's own, vLLM's, SGLang's and llama.cpp's included: each held to the value its
    // release writes, the layout with none of the part it names, and refused by name at another: nGPT's normalised residual, a norm after the up
    // product, a norm on the values, the router's input scaled, the delta attention in a low rank or with key heads of its own count, a draft layer of
    // delta attention)
    for x in ["use_nGPT", "up_proj_norm", "value_norm", "scale_router_input", "use_kda_lora", "mtp_use_kda"] {
        k.expect(x, &Value::Bool(false))?;
    }
    k.expect("num_kv_heads_for_linear_attn", &Value::from(0))?;
    let need = |key: &str, why: &str| -> Error { Error(format!("{mt}: no {key} ({why})")) };
    // the two sorts of mixer
    let group = k.opt_usize("layer_group_size")?.ok_or_else(|| need("layer_group_size", "the release's code has 5 where unsaid and transformers' 6"))?;
    if group == 0 {
        return err(format!("{mt}: layer_group_size = 0 is not a group of layers"));
    }
    let latent = |l: usize| (l + 1) % group == 0 || l >= layers / group * group;
    let any_delta = (0..layers).any(|l| !latent(l));
    let heads = k.usize("num_attention_heads")?;
    // (the latent attention has one shared key part and a latent, not key heads: the release's code takes the two counts' ratio as 1)
    k.expect("num_key_value_heads", &Value::from(heads))?;
    // the delta attention
    let (kd, conv) = (k.opt_usize("head_dim")?.unwrap_or(128), k.opt_usize("short_conv_kernel_size")?.unwrap_or(4));
    let full_rank = k.bool("no_kda_lora", false)?;
    let safe = match k.raw("kda_safe_gate") {
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => return err(format!("{mt}: kda_safe_gate = {v} is not true or false")),
        None => None,
    };
    let bound = k.opt_f64("kda_lower_bound")?;
    let decay = match (safe, bound) {
        (Some(true), Some(b)) if b < 0.0 => Decay::Bounded(b as f32),
        (Some(true), b) => return err(format!("{mt}: kda_safe_gate with kda_lower_bound = {b:?}, where the bounded decay's bound is below 0")),
        (Some(false), _) => Decay::Softplus,
        (None, _) if !any_delta => Decay::Softplus,
        (None, _) => return Err(need("kda_safe_gate", "the release's code has the softplus decay where unsaid and transformers' the bounded one")),
    };
    if any_delta && !full_rank {
        return err(format!(
            "{mt}: no_kda_lora is not true: the delta attention's forget and output gates in a low rank (f_a_proj, g_a_proj) are not supported"
        ));
    }
    if any_delta && (kd == 0 || conv == 0) {
        return err(format!("{mt}: a delta attention of heads of {kd} and a convolution of {conv} taps"));
    }
    let lin = Linear {
        kind: LinearKind::KimiDelta,
        k_heads: heads,
        v_heads: heads,
        k_dim: kd,
        v_dim: kd,
        conv,
        decay,
        gate_act: Act::Sigmoid,
        norm_eps: eps,
        state_f32: true,
        rounding: LinearRounding::F32,
    };
    // the latent attention
    let (nope, rd, vd, kvl) = (k.usize("qk_nope_head_dim")?, k.usize("qk_rope_head_dim")?, k.usize("v_head_dim")?, k.usize("kv_lora_rank")?);
    // (the release's class makes the query's width of its two parts whatever the config says (Ling-3.0's writes it): held to them)
    if let Some(q) = k.opt_usize("qk_head_dim")?.filter(|q| *q != nope + rd) {
        return err(format!("{mt}: qk_head_dim = {q} beside qk_nope_head_dim + qk_rope_head_dim = {}, which the release's class takes it for", nope + rd));
    }
    let q_lora = k.opt_usize("q_lora_rank")?;
    let gate = match k.str("gated_attention_proj_granularity_type")? {
        Some("head_wise") => GateFrom::Head,
        Some("element_wise") => GateFrom::Own,
        Some(o) => return err(format!("{mt}: gated_attention_proj_granularity_type {o} is not supported (head_wise or element_wise)")),
        None => {
            return Err(need("gated_attention_proj_granularity_type", "the release's code has no output gate where unsaid and transformers' a head-wise one"))
        }
    };
    // (the rotary: plain, the whole of the shared key part, in interleaved pairs; SGLang's use_mla_nope turns it off, the release's code never)
    k.expect("use_mla_nope", &Value::Bool(false))?;
    k.expect("rope_interleave", &Value::Bool(true))?;
    k.expect("rope_scaling", &Value::Null)?;
    k.expect("rope_parameters", &Value::Null)?;
    k.opt_f64("partial_rotary_factor")?;
    let theta = k.opt_f64("rope_theta")?.ok_or_else(|| need("rope_theta", "the release's code has 600,000 where unsaid and transformers' 6,000,000"))?;
    if rd == 0 || rd % 2 != 0 {
        return err(format!("{mt}: qk_rope_head_dim = {rd} is not a rotary's pairs"));
    }
    match k.raw("mrope_section").map(|v| (v, v.as_array().map(|a| a.iter().map(Value::as_u64).collect::<Vec<_>>()))) {
        None => {}
        Some((_, Some(a))) if matches!(a[..], [Some(t), Some(h), Some(w)] if h == w && 2 * (t + h + w) == rd as u64) => {}
        Some((v, _)) => {
            return err(format!("{mt}: mrope_section = {v} is not supported: [t, h, w] pairs with h = w that sum to qk_rope_head_dim / 2 = {}", rd / 2))
        }
    }
    let rope = Rope { style: RopeStyle::Interleaved, ..Rope::plain(theta, rd) };
    let twice = |e: f32| Norm { rounding: Rounding::Twice, ..Norm::rms(e) };
    let mla = Mla {
        heads,
        q_lora,
        kv_lora: kvl,
        nope,
        rope_dim: rd,
        v_dim: vd,
        rope: Some(rope.clone()),
        q_norm: twice(1e-6),
        kv_norm: twice(1e-6),
        gate: Some(OutGate { act: Act::Sigmoid, from: gate, norm: None }),
        scale: ((nope + rd) as f32).powf(-0.5),
        absorbed: true,
        indexer: None,
        head_mix: 0,
        mix_whole: false,
        sinks: false,
        window: None,
        pos_scale: false,
        kv_from: None,
        rope_learned: false,
        q_raw: false,
        lora_scales: None,
        k_rope_norm: None,
        kept: false,
    };
    // the feed-forward
    let dense =
        k.opt_usize("first_k_dense_replace")?.ok_or_else(|| need("first_k_dense_replace", "the release's code has 1 where unsaid and transformers' 2"))?;
    let inter = k.usize("intermediate_size")?;
    let (ne, top_k, moe_inter) = (k.usize("num_experts")?, k.usize("num_experts_per_tok")?, k.usize("moe_intermediate_size")?);
    let n_shared = k.opt_usize("num_shared_experts")?.unwrap_or(1);
    if n_shared == 0 {
        return err(format!("{mt}: num_shared_experts = 0 is not supported: the layout's mixture has a shared MLP"));
    }
    let shared_inter = k.usize("moe_shared_expert_intermediate_size")? * n_shared;
    for x in ["score_function", "scoring_func"] {
        k.expect(x, &Value::from("sigmoid"))?;
    }
    k.expect("topk_method", &Value::from("noaux_tc"))?;
    k.expect("moe_router_enable_expert_bias", &Value::Bool(true))?;
    // (the release's code divides the chosen scores by their sum whatever the key says; SGLang reads it)
    k.expect("norm_topk_prob", &Value::Bool(true))?;
    k.expect("router_dtype", &Value::from("fp32"))?;
    let (ng, tg) = (k.opt_usize("n_group")?.unwrap_or(8), k.opt_usize("topk_group")?.unwrap_or(4));
    if ng == 0 || ne % ng != 0 || tg == 0 || tg > ng || (ng > 1 && ne / ng < 2) {
        return err(format!("{mt}: {ne} experts in n_group = {ng} groups of which topk_group = {tg} are kept: not groups of two experts or more"));
    }
    let scale =
        k.opt_f64("routed_scaling_factor")?.ok_or_else(|| need("routed_scaling_factor", "the release's code has 1 where unsaid and transformers' 2.5"))?;
    let router = Router {
        score: RouterScore::Sigmoid,
        logit_scale: 1.0,
        bias: true,
        groups: (ng > 1).then_some((ng, tg)),
        top_k,
        renorm: top_k > 1,
        scale: scale as f32,
        hash: false,
        routers: 1,
        expert_scale: false,
        bias_on_logits: false,
        groups_zero: false,
        learned_scale: false,
        rounded: false,
        capacity: None,
    };
    // (a limit a layer: 0 and null are none, and so is a layer past the list's end, a draft layer among them)
    let limits = |key: &str| -> Result<Vec<Option<Clamp>>> {
        let list = match k.raw(key) {
            None => return Ok(Vec::new()),
            Some(Value::Array(a)) => a,
            Some(v) => return err(format!("{mt}: {key} = {v} is not a list of limits")),
        };
        list.iter()
            .enumerate()
            .map(|(l, v)| match (v, v.as_f64()) {
                (Value::Null, _) => Ok(None),
                (_, Some(x)) if x > 0.0 && x.is_finite() => Ok(Some(Clamp::Activated(x as f32))),
                (_, Some(x)) if x.abs() < f64::MIN_POSITIVE => Ok(None),
                _ => err(format!("{mt}: {key}[{l}] = {v} is not a limit")),
            })
            .collect()
    };
    let (expert_limits, shared_limits) = (limits("expert_swiglu_limit_list")?, limits("share_expert_swiglu_limit_list")?);
    let silu = |clamp: Option<Clamp>| Mlp { act: Act::Silu, gated: true, bias: false, clamp, scales: None, norm: None, out_scale: false, conv: None };
    let mtp_layers = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(0);
    k.raw("quantization_config");
    let quant = c.top.get("quantization_config").or(tc.get("quantization_config"));
    // (two keys another reader takes for other releases of the family, which name stored forms this builder does not describe: the routed experts
    // as MXFP4, 4-bit codes under the FP8 names with their scales renamed, and FP8 scales kept as a byte's power of two. Described as the
    // release's FP8 with a float scale a block they would be read by the wrong rule or stop on a shape: refused by name)
    if let Some(o) = quant.and_then(Value::as_object) {
        if let Some(v) = o.get("routed_experts_quant_method").filter(|v| !v.is_null()) {
            return err(format!(
                "{mt}: quantization_config.routed_experts_quant_method {v}: routed experts stored in another format than the FP8 beside them are not read"
            ));
        }
        if let Some(v) = o.get("scale_fmt").filter(|v| !v.is_null()) {
            return err(format!(
                "{mt}: quantization_config.scale_fmt {v}: FP8 scales in a format of their own (a byte's power of two) are not read; the release's are floats"
            ));
        }
    }
    let fp8 = Fp8::parse(quant, mt)?;
    let held = |w: &str| fp8.as_ref().is_some_and(|f| f.holds(w));
    let n = twice(eps);
    let (mut shapes, mut scales) = (BTreeMap::new(), BTreeMap::new());
    // (a layer's two blocks and their roles: layer `l` of the checkpoint, its mixer the latent attention or the delta attention, its feed-forward the
    // experts or the dense MLP)
    let mut layer = |l: usize, latent: bool, sparse: bool| -> (Vec<Block>, Vec<Vec<(String, Source)>>) {
        let p = names::LING.layer(prefix, l);
        let mut ar = names::roles(part::NORM_IN, &p, 0, all);
        let mixer = if latent {
            ar.extend(but(part::LING_MLA, &p, 0, if q_lora.is_some() { &["q"] } else { &["q_a", "q_a_norm", "q_b"] }));
            let (qw, ql) = (heads * (nope + rd), q_lora.unwrap_or(0));
            shape_roles(
                &mut shapes,
                &ar,
                &[
                    ("q", vec![qw, d]),
                    ("q_a", vec![ql, d]),
                    ("q_a_norm", vec![ql]),
                    ("q_b", vec![qw, ql]),
                    ("kv_a", vec![kvl + rd, d]),
                    ("kv_a_norm", vec![kvl]),
                    ("kv_b", vec![heads * (nope + vd), kvl]),
                    ("g", vec![if gate == GateFrom::Head { heads } else { heads * vd }, d]),
                    ("o", vec![d, heads * vd]),
                ],
            );
            Mixer::Mla(mla.clone())
        } else {
            ar.extend(names::roles(part::LING_KDA, &p, 0, all));
            let qd = heads * kd;
            shape_roles(
                &mut shapes,
                &ar,
                &[
                    ("q", vec![qd, d]),
                    ("k", vec![qd, d]),
                    ("v", vec![qd, d]),
                    ("o", vec![d, qd]),
                    ("decay", vec![qd, d]),
                    ("gate", vec![qd, d]),
                    ("beta", vec![heads, d]),
                    ("a_log", vec![heads]),
                    ("dt_bias", vec![qd]),
                    ("norm", vec![kd]),
                ],
            );
            // (each product's convolution, a tensor of one input channel: [channels, 1, taps])
            for (_, src) in ar.iter().filter(|(role, _)| role == "conv") {
                shapes.extend(src.names().into_iter().map(|w| (w, vec![qd, 1, conv])));
            }
            Mixer::Linear(lin.clone())
        };
        let mut fr = names::roles(part::NORM_POST, &p, 0, all);
        let body = if sparse {
            fr.extend(names::roles(part::LING_MOE, &p, ne, all));
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("router", vec![ne, d]),
                    ("choice_bias", vec![ne]),
                    ("experts_gate_up", vec![moe_inter, d]),
                    ("experts_down", vec![d, moe_inter]),
                    ("shared_gate", vec![shared_inter, d]),
                    ("shared_up", vec![shared_inter, d]),
                    ("shared_down", vec![d, shared_inter]),
                ],
            );
            let limit = |list: &[Option<Clamp>]| list.get(l).copied().flatten();
            Ffn::Moe(Moe {
                router: router.clone(),
                experts: ne,
                expert: silu(limit(&expert_limits)),
                shared: Some(silu(limit(&shared_limits))),
                shared_gate: false,
                shared_average: false,
                experts_from: None,
                latent: None,
                zero_experts: 0,
                input_of: None,
                sink: 0,
                out_norm: None,
                conv: None,
            })
        } else {
            fr.extend(names::roles(part::MLP_BODY, &p, 0, all));
            shape_roles(&mut shapes, &fr, &[("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            Ffn::Mlp(silu(None))
        };
        shape_roles(&mut shapes, &ar, &[("norm_in", vec![d])]);
        shape_roles(&mut shapes, &fr, &[("norm_in", vec![d])]);
        // (the stored formats: a product the quantization_config does not leave out is FP8 with its scales; a layer's experts as its first expert's)
        for (_, src) in ar.iter().chain(&fr).filter(|(role, _)| LING_FP8.contains(&role.as_str())) {
            let fp8 = match src {
                Source::Tensor(w) => held(w),
                Source::Experts(e) => e.first().and_then(|x| x.first()).is_some_and(|w| held(w)),
                _ => false,
            };
            if fp8 {
                scales.extend(src.names().into_iter().map(|w| (w.clone(), format!("{w}_scale_inv"))));
            }
        }
        let block = |body: Body| Block { norm_in: n, body, norm_out: None, residual: Residual::Add };
        (vec![block(Body::Mixer(mixer)), block(Body::Ffn(body))], vec![ar, fr])
    };
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    for l in 0..layers {
        let (b, r) = layer(l, latent(l), l >= dense);
        blocks.extend(b);
        roles.extend(r);
    }
    // (the draft layers: each a head of its own, a latent attention and the experts between the head's own roles, which are not FP8)
    let (mut mtp, mut mtp_roles, mut own_shapes) = (Vec::new(), Vec::new(), BTreeMap::new());
    for j in 0..mtp_layers {
        let (b, r) = layer(layers + j, true, true);
        let own = names::roles(part::LING_MTP, &names::LING.layer(prefix, layers + j), 0, all);
        shape_roles(&mut own_shapes, &own, &[("eh_proj", vec![d, 2 * d]), ("norm_embed", vec![d]), ("norm_hidden", vec![d]), ("final_norm", vec![d])]);
        mtp.push(MtpHead { blocks: b, norm_embed: n, norm_hidden: n, final_norm: n, dspark: None, input: MtpInput::Joined });
        mtp_roles.push((r, own));
    }
    shapes.extend(own_shapes);
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        // (the logits in bf16: the release's lm_head is a bf16 product, its output the logits)
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::Once, correction: false, vocab_scale: None, masked: None },
        mtp,
        vision: None,
        rope: Some(rope),
    };
    // (a test model's looped span, by a key of Glyd's own that no release has: a development build's alone, `test_looped`)
    #[cfg(feature = "dev")]
    let looped = test_looped(&k, mt, false, layers)?;
    #[cfg(not(feature = "dev"))]
    let looped = None;
    let mut out = finish(&k, desc, &names::LING, prefix, roles, mtp_layers)?;
    out.looped = looped;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    (out.shapes, out.scales, out.mtp) = (shapes, scales, mtp_roles);
    out.fp8_block = fp8.map(|f| f.block);
    Ok(out)
}

/// The modules of a Mistral Large layer whose matrices a release may hold in FP8, each role with the name transformers gives its module (the names its
/// `quantization_config` leaves modules out by): every product of the attention, of its indexer and of the feed-forward; not the router (a parameter kept in
/// fp32), the norms or the scales by position.
const MISTRAL_FP8: &[(&str, &str)] = &[
    ("q", "self_attn.q_proj"),
    ("kv_a", "self_attn.kv_a_proj_with_mqa"),
    ("kv_b", "self_attn.kv_b_proj"),
    ("o", "self_attn.o_proj"),
    ("indexer_wq_b", "self_attn.indexer.wq_b"),
    ("indexer_wk", "self_attn.indexer.wk"),
    ("indexer_weights", "self_attn.indexer.weights_proj"),
    ("gate", "mlp.gate_proj"),
    ("up", "mlp.up_proj"),
    ("down", "mlp.down_proj"),
    ("shared_gate", "mlp.shared_experts.gate_proj"),
    ("shared_up", "mlp.shared_experts.up_proj"),
    ("shared_down", "mlp.shared_experts.down_proj"),
    ("experts_gate_up", "mlp.experts"),
    ("experts_down", "mlp.experts"),
];

/// Mistral Large (`mistral_large4_text`, the text model of MistralLarge4ForConditionalGeneration, `mistral_large4`): a pre-norm decoder on a plain residual,
/// every layer a latent attention with a sparse indexer, then a gated SiLU MLP or a mixture of experts, read as transformers' `mistral_large4` reads the
/// config, with vLLM's and llama.cpp's readings of the same release beside it.
///  - the latent attention (`Mla`): the queries one product (`wq`, no query latent: a `q_lora_rank` is refused); the key-value latent of `kv_lora_rank`,
///    RMS-normed at `rms_norm_eps`, with `qk_rope_head_dim` shared key channels beside it; the scores times 1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)
///    (times the square of YaRN's `mscale_all_dim` factor where the rotary has one; the release has none).
///  - `no_rope_layers`, a value a layer: 1, the layer rotates the queries' last `qk_rope_head_dim` channels and the shared key part, in interleaved pairs
///    (2i, 2i + 1); 0, it has no positions: its key-value product makes the latent alone (no shared key part) and its heads' keys are `qk_nope_head_dim +
///    qk_rope_head_dim` wide, all from the latent (`Mla` with `rope_dim` 0 and that `nope`). Without the list, layer l rotates unless (l + 1) is a multiple
///    of `no_rope_layer_interval` (4 where unsaid).
///  - the rotary: `rope_parameters` (YaRN over 512 positions by 2048 with no magnitude factor, where unsaid), its frequencies over `qk_rope_head_dim`;
///    then each angle's frequency times exp(alpha_i), alpha the checkpoint's `lerope.alpha` (`Mla::rope_learned`): one tensor, every rotating layer's and
///    its indexer's. `head_dim` and `qk_head_dim` are in the config and the config class overwrites both from the two key widths.
///  - the queries' scale by position (`Mla::pos_scale`): each query head, after its rotary, times s_h ln(pos + 1) + b_h (`ssmax_scaling.s`, `.b`), pos the
///    query's position from 0. Every layer has it; the keys are not scaled.
///  - `kv_source_layers`, a layer's number a layer: its own, the layer makes and caches its latents; an earlier one's, it has no key-value latent product and
///    no norm of it and attends to that layer's latents, expanded by its own `wkv_b` (`Mla::kv_from`). The source makes its own latents, is earlier, and
///    is the last layer before it that lends any of the same sort (rotating or not): transformers keeps one lent cache a sort, vLLM and llama.cpp the
///    named layer's, and the two agree exactly there. Without the list every layer makes its own.
///  - the indexer (`index_n_heads` heads of `index_head_dim`, the best `index_topk` tokens kept, a key a token): `indexer_types` a layer, "full" (its own)
///    or "shared" (the picks of the layer before); its queries are a LayerNorm (`indexer_norm_eps`, 1e-6 where unsaid; a bias) of the layer's normed
///    input through `wq_b` (`Indexer::q_in`), each head times its own scale by position (`Indexer::pos_scale`), then on a rotating layer the first
///    `qk_rope_head_dim` channels of each head turned as the attention's; its keys `wk` of the same input, LayerNorm-ed (the same eps, a bias) and
///    turned alike (transformers has 1e-6 in its code, vLLM and llama.cpp read the eps); a token's score sum_h w_h
///    relu(q_h . k / sqrt(index_head_dim)), w the weights' product of the input over sqrt(heads).
///  - `mlp_layer_types` a layer, "dense" (a gated MLP of `intermediate_size`) or "sparse" (the experts); without it the first `first_k_dense_replace`
///    layers (1 where unsaid) are dense. The experts: `n_routed_experts` of `moe_intermediate_size`, chosen by the softmax of the router's fp32 logits, the
///    best `num_experts_per_tok` kept, their scores divided by their sum and times `routed_scaling_factor`; and one shared MLP of `moe_intermediate_size` x
///    `n_shared_experts`, added. `n_group` and `topk_group` must be 1 (vLLM refuses groups; transformers would take the best groups first).
///  - the head is its own matrix unless the config ties it; the logits soft-capped, cap tanh(logit / cap), `final_logit_softcapping` (30 where unsaid).
/// The norms are RMS norms computed in fp32, cast, then times the weight (`Rounding::Twice`).
/// Stored formats: the checkpoint is Mistral's consolidated one, in Mistral's names (`names::MISTRAL`). `quantization_config` (fp8, blocks of
/// `weight_block_size`): every product of a layer but the modules of `modules_to_not_convert` is FP8 E4M3 with an fp32 scale a block, W = code x scale, in a
/// tensor named `X.qscale_weight` beside `X.weight` (the scales of DeepSeek's `weight_scale_inv`, under Mistral's name: the CPU reference reads them by
/// the description's `scales`, `formats::Stored`, and so does the latent route's loader, `Stored::block_scales`). As released the key-value latent's two
/// products, the indexer's key product and head weights, the routers, the embedding and the head are bf16.
/// Left unread: the vision encoder, its norm, patch merger and adapter (`vision_config` and the wrapper's projector keys), and the draft model under
/// `mtp_dspark.`, which the config says nothing of.
fn mistral_large4(c: &ModelConfig) -> Result<Described> {
    let (mt, tc) = ("mistral_large4_text", &c.text);
    if c.nested {
        top_keys(
            &c.top,
            &c.model_type,
            &[
                "text_config",
                "vision_config",
                "quantization_config",
                "tie_word_embeddings",
                "transformers_weights",
                "projector_hidden_act",
                "vision_feature_layer",
                "multimodal_projector_bias",
                "spatial_merge_size",
            ],
        )?;
    }
    let k = Keys::new(tc, mt);
    let (d, layers, vocab) = (k.usize("hidden_size")?, k.usize("num_hidden_layers")?, k.usize("vocab_size")?);
    // (the config class's default, not the 1e-6 of the Llama-style ones)
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let tied = k.bool("tie_word_embeddings", c.top.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false))?;
    k.expect("hidden_act", &Value::from("silu"))?;
    k.expect("attention_bias", &Value::Bool(false))?;
    if let Some(v) = k.raw("q_lora_rank") {
        return err(format!("{mt}: q_lora_rank = {v} is not supported: the layout's queries are one product, with no query latent"));
    }
    // (a layer's sort: the config class has the one)
    if let Some(v) = k.raw("layer_types") {
        let ok = v.as_array().is_some_and(|a| a.len() >= layers && a.iter().all(|x| x.as_str() == Some("indexed_attention")));
        if !ok {
            return err(format!("{mt}: layer_types is not {layers} layers of indexed_attention: no other sort of layer is supported"));
        }
    }
    // the latent attention
    let heads = k.usize("num_attention_heads")?;
    // (the latent attention has one shared key part and a latent, not key heads: a ratio of the two counts other than 1 is not this layout)
    k.expect("num_key_value_heads", &Value::from(heads))?;
    let (nope, rd, vd, kvl) = (k.usize("qk_nope_head_dim")?, k.usize("qk_rope_head_dim")?, k.usize("v_head_dim")?, k.usize("kv_lora_rank")?);
    if rd == 0 || rd % 2 != 0 {
        return err(format!("{mt}: qk_rope_head_dim = {rd} is not a rotary's pairs"));
    }
    // (both overwritten by the config class: head_dim is qk_rope_head_dim, which the rotary's frequencies are over; qk_head_dim the two widths' sum)
    k.opt_usize("head_dim")?;
    k.opt_usize("qk_head_dim")?;
    let rotates: Vec<bool> = match k.raw("no_rope_layers") {
        Some(Value::Array(a)) if a.len() >= layers => a[..layers]
            .iter()
            .enumerate()
            .map(|(l, x)| match x.as_u64() {
                Some(v @ (0 | 1)) => Ok(v == 1),
                _ => err(format!("{mt}: no_rope_layers[{l}] = {x} is not 1 (a rotary) or 0 (no positions)")),
            })
            .collect::<Result<_>>()?,
        Some(v) => return err(format!("{mt}: no_rope_layers = {v} is not a value a layer for {layers} layers")),
        None => Vec::new(),
    };
    let interval = k.opt_usize("no_rope_layer_interval")?.unwrap_or(4);
    let rotates = if rotates.is_empty() {
        if interval == 0 {
            return err(format!("{mt}: no_rope_layer_interval = 0 is not an interval of layers"));
        }
        (0..layers).map(|l| (l + 1) % interval != 0).collect()
    } else {
        rotates
    };
    let max_pos = k.opt_usize("max_position_embeddings")?;
    // (the config class's rotary where the config has none: YaRN over a window of 512 positions, no magnitude factor)
    let default_rope: Map<String, Value> = [
        ("rope_type", Value::from("yarn")),
        ("rope_theta", Value::from(10_000.0)),
        ("factor", Value::from(2048.0)),
        ("original_max_position_embeddings", Value::from(512)),
        ("beta_fast", Value::from(32.0)),
        ("beta_slow", Value::from(1.0)),
        ("attention_factor", Value::from(1.0)),
    ]
    .into_iter()
    .map(|(key, v)| (key.to_string(), v))
    .collect();
    let rope = match k.raw("rope_parameters") {
        Some(Value::Object(o)) => rope(o, rd, max_pos, &format!("{mt} rope_parameters"))?,
        Some(v) => return err(format!("{mt}: rope_parameters = {v} is not a rotary's parameters")),
        None => rope(&default_rope, rd, max_pos, &format!("{mt} rope_parameters"))?,
    };
    let rope = Rope { style: RopeStyle::Interleaved, ..rope };
    let mut scale = ((nope + rd) as f32).powf(-0.5);
    if let Rope { scaling: RopeScaling::Yarn { factor, mscale_all_dim: Some(m), .. }, .. } = &rope {
        let ms = if *factor <= 1.0 || *m == 0.0 { 1.0 } else { 0.1 * m * factor.ln() + 1.0 };
        scale *= (ms * ms) as f32;
    }
    // (each layer's latents: its own, or an earlier layer's)
    let sources: Vec<usize> = match k.raw("kv_source_layers") {
        None => (0..layers).collect(),
        Some(Value::Array(a)) if a.len() == layers => a
            .iter()
            .enumerate()
            .map(|(l, x)| x.as_u64().map(|v| v as usize).ok_or_else(|| Error(format!("{mt}: kv_source_layers[{l}] = {x} is not a layer's number"))))
            .collect::<Result<_>>()?,
        Some(v) => return err(format!("{mt}: kv_source_layers = {v} is not a layer's number a layer for {layers} layers")),
    };
    for (l, &src) in sources.iter().enumerate() {
        if src == l {
            continue;
        }
        if src > l || sources[src] != src {
            return err(format!("{mt}: kv_source_layers[{l}] = {src} is not an earlier layer that makes its own latents"));
        }
        if rotates[src] != rotates[l] {
            return err(format!(
                "{mt}: kv_source_layers[{l}] = {src}: a layer {} positions attending to the latents of one {}, which no reference runs",
                if rotates[l] { "with" } else { "without" },
                if rotates[src] { "with" } else { "without" }
            ));
        }
        // (transformers keeps one lent cache a sort of layer, the last lender's; vLLM and llama.cpp the named layer's: the same where it is that one)
        let lends = |s: usize| sources[s] == s && sources[s + 1..].contains(&s);
        if let Some(later) = (src + 1..l).rev().find(|&s| rotates[s] == rotates[l] && lends(s)) {
            return err(format!(
                "{mt}: kv_source_layers[{l}] = {src}, with layer {later} lending its latents between them: the references differ there (transformers \
                 attends to the last lender's, vLLM to the named layer's) and the form is not supported"
            ));
        }
    }
    // the indexer
    let (ih, idim, itop) = (k.usize("index_n_heads")?, k.usize("index_head_dim")?, k.usize("index_topk")?);
    if ih == 0 || idim < rd || itop == 0 {
        return err(format!("{mt}: an indexer of {ih} heads of {idim} keeping {itop} tokens, under a rotary of {rd} channels"));
    }
    let itypes = indexer_types(&k, layers, mt)?;
    if !itypes.is_empty() && itypes.len() < layers {
        return err(format!("{mt}: indexer_types has {} entries for {layers} layers", itypes.len()));
    }
    // (the eps of the indexer's two LayerNorms, its queries' and its keys')
    let ix_eps = k.opt_f64("indexer_norm_eps")?.unwrap_or(1e-6);
    if !(ix_eps > 0.0 && ix_eps < 1.0) {
        return err(format!("{mt}: indexer_norm_eps = {ix_eps} is not a LayerNorm's"));
    }
    let layer_norm = Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps: ix_eps as f32, rounding: Rounding::F32 };
    // the feed-forward
    let first_dense = k.opt_usize("first_k_dense_replace")?.unwrap_or(1);
    let sparse: Vec<bool> = match k.raw("mlp_layer_types") {
        None => (0..layers).map(|l| l >= first_dense).collect(),
        Some(Value::Array(a)) if a.len() >= layers => a[..layers]
            .iter()
            .enumerate()
            .map(|(l, x)| match x.as_str() {
                Some("dense") => Ok(false),
                Some("sparse") => Ok(true),
                _ => err(format!("{mt}: mlp_layer_types[{l}] = {x} is not dense or sparse")),
            })
            .collect::<Result<_>>()?,
        Some(v) => return err(format!("{mt}: mlp_layer_types = {v} is not a sort a layer for {layers} layers")),
    };
    let inter = k.usize("intermediate_size")?;
    // (`num_experts` is the config class's older name of the count, and overrides it)
    let ne = match k.opt_usize("num_experts")? {
        Some(n) => {
            k.opt_usize("n_routed_experts")?;
            n
        }
        None => k.usize("n_routed_experts")?,
    };
    let (top_k, moe_inter) = (k.usize("num_experts_per_tok")?, k.usize("moe_intermediate_size")?);
    let n_shared = k.opt_usize("n_shared_experts")?.unwrap_or(1);
    if n_shared == 0 {
        return err(format!("{mt}: n_shared_experts = 0 is not supported: the layout's mixture has a shared MLP"));
    }
    let shared_inter = moe_inter * n_shared;
    for x in ["n_group", "topk_group"] {
        k.expect(x, &Value::from(1))?;
    }
    if top_k == 0 || top_k > ne {
        return err(format!("{mt}: num_experts_per_tok = {top_k} of {ne} experts"));
    }
    let router = Router {
        score: RouterScore::Softmax,
        logit_scale: 1.0,
        bias: false,
        groups: None,
        top_k,
        // (the chosen scores are always divided by their sum: the router has no key for it)
        renorm: true,
        scale: k.opt_f64("routed_scaling_factor")?.unwrap_or(1.0) as f32,
        hash: false,
        routers: 1,
        expert_scale: false,
        bias_on_logits: false,
        groups_zero: false,
        learned_scale: false,
        rounded: false,
        capacity: None,
    };
    let silu = Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
    let cap = k.opt_f64("final_logit_softcapping")?.unwrap_or(30.0);
    if !(cap > 0.0 && cap.is_finite()) {
        return err(format!("{mt}: final_logit_softcapping = {cap} is not a cap: the head divides the logits by it"));
    }
    k.raw("quantization_config");
    let fp8 = Fp8::parse(c.top.get("quantization_config").or(tc.get("quantization_config")), mt)?;
    let twice = |e: f32| Norm { rounding: Rounding::Twice, ..Norm::rms(e) };
    let n = twice(eps);
    let cv = &names::MISTRAL;
    let (mut shapes, mut scales) = (BTreeMap::new(), BTreeMap::new());
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    for l in 0..layers {
        let p = cv.layer("", l);
        let (turns, own) = (rotates[l], sources[l] == l);
        // (a layer without positions: no shared key part, its heads' keys the whole of the two key widths from the latent)
        let (nope_l, rd_l) = if turns { (nope, rd) } else { (nope + rd, 0) };
        let shared_ix = itypes.get(l).is_some_and(|t| t == "shared");
        let mut ar = but(part::MISTRAL_MLA, &p, 0, if own { &[] } else { &["kv_a", "kv_a_norm"] });
        if turns {
            ar.push(("rope_alpha".to_string(), Source::Tensor(part::MISTRAL_ROPE_ALPHA.to_string())));
        }
        if !shared_ix {
            ar.extend(names::roles(part::MISTRAL_INDEXER, &p, 0, all));
        }
        shape_roles(
            &mut shapes,
            &ar,
            &[
                ("norm_in", vec![d]),
                ("q", vec![heads * (nope + rd), d]),
                ("kv_a", vec![kvl + rd_l, d]),
                ("kv_a_norm", vec![kvl]),
                ("kv_b", vec![heads * (nope_l + vd), kvl]),
                ("o", vec![d, heads * vd]),
                ("q_scale_s", vec![heads]),
                ("q_scale_b", vec![heads]),
                ("rope_alpha", vec![rd / 2]),
                ("indexer_q_norm", vec![d]),
                ("indexer_q_norm_bias", vec![d]),
                ("indexer_wq_b", vec![ih * idim, d]),
                ("indexer_scale_s", vec![ih]),
                ("indexer_scale_b", vec![ih]),
                ("indexer_wk", vec![idim, d]),
                ("indexer_k_norm", vec![idim]),
                ("indexer_k_norm_bias", vec![idim]),
                ("indexer_weights", vec![ih, d]),
            ],
        );
        let mla = Mla {
            heads,
            q_lora: None,
            kv_lora: kvl,
            nope: nope_l,
            rope_dim: rd_l,
            v_dim: vd,
            rope: turns.then(|| rope.clone()),
            q_norm: twice(eps),
            kv_norm: twice(eps),
            gate: None,
            scale,
            absorbed: true,
            indexer: Some(Indexer {
                heads: ih,
                head_dim: idim,
                top_k: itop,
                block: 1,
                shared: shared_ix,
                form: IndexForm::Gated { key: layer_norm },
                rope: if turns { rd } else { 0 },
                q_in: Some(layer_norm),
                pos_scale: true,
                rope_tail: false,
                key_eps_other: None,
                rope_style: None,
            }),
            pos_scale: true,
            // (a layer's mixer is its first block: layer j's is block 2 j)
            kv_from: (!own).then_some(2 * sources[l]),
            rope_learned: turns,
            q_raw: false,
            head_mix: 0,
            mix_whole: false,
            sinks: false,
            window: None,
            lora_scales: None,
            k_rope_norm: None,
            kept: false,
        };
        let mut fr = Vec::new();
        let body = if sparse[l] {
            fr.extend(names::roles(part::MISTRAL_MOE, &p, ne, all));
            shape_roles(
                &mut shapes,
                &fr,
                &[
                    ("router", vec![ne, d]),
                    ("experts_gate_up", vec![moe_inter, d]),
                    ("experts_down", vec![d, moe_inter]),
                    ("shared_gate", vec![shared_inter, d]),
                    ("shared_up", vec![shared_inter, d]),
                    ("shared_down", vec![d, shared_inter]),
                ],
            );
            Ffn::Moe(Moe {
                router: router.clone(),
                experts: ne,
                expert: silu,
                shared: Some(silu),
                shared_gate: false,
                latent: None,
                shared_average: false,
                experts_from: None,
                zero_experts: 0,
                input_of: None,
                sink: 0,
                out_norm: None,
                conv: None,
            })
        } else {
            fr.extend(names::roles(part::MISTRAL_MLP, &p, 0, all));
            shape_roles(&mut shapes, &fr, &[("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])]);
            Ffn::Mlp(silu)
        };
        shape_roles(&mut shapes, &fr, &[("norm_in", vec![d])]);
        // (the stored formats: a product whose module the quantization_config does not leave out is FP8, its scales beside it under Mistral's name)
        for (role, src) in ar.iter().chain(&fr) {
            let Some((_, module)) = MISTRAL_FP8.iter().find(|(r, _)| r == role) else { continue };
            if fp8.as_ref().is_some_and(|f| f.holds(&format!("model.language_model.layers.{l}.{module}.weight"))) {
                scales.extend(src.names().into_iter().map(|w| {
                    let scale = format!("{}.qscale_weight", w.strip_suffix(".weight").unwrap_or(&w));
                    (w, scale)
                }));
            }
        }
        let block = |body: Body| Block { norm_in: n, body, norm_out: None, residual: Residual::Add };
        blocks.extend([block(Body::Mixer(Mixer::Mla(mla))), block(Body::Ffn(body))]);
        roles.extend([ar, fr]);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        // (the logits in the model's type, as transformers' head makes them: the product's bf16 output, then the cap's division, tanh and product)
        head: Head {
            tied,
            softcap: Some(cap as f32),
            scale: 1.0,
            collapse: Collapse::None,
            rounding: Rounding::Twice,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rope),
    };
    let mut out = finish(&k, desc, cv, "", roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    (out.shapes, out.scales) = (shapes, scales);
    out.fp8_block = fp8.map(|f| f.block);
    if c.nested {
        return pixtral_tower(out, c, PixtralNames::Native);
    }
    Ok(out)
}

/// How a checkpoint names Pixtral's tower and its projector (`pixtral_tower`).
#[derive(Clone, Copy, PartialEq)]
enum PixtralNames {
    /// Mistral's own names, q and k in the pairs its code turns.
    Native,
    /// transformers', after this prefix.
    Hf(&'static str),
}

/// Mistral Large's vision tower and projector (`kinds::TowerDesc`; transformers' `PixtralVisionModel` and `MistralLarge4MultiModalProjector`, which is
/// Mistral 3's) added to its text model's description `d`, read from the wrapper's `vision_config` (`pixtral`) and keys, as the release's consolidated
/// checkpoint names them (`form`: `names::part::PIXTRAL_NATIVE`, `MISTRAL_PROJECTOR`, or transformers' `PIXTRAL_LAYER`, `MISTRAL3_PROJECTOR`): an image resized whole (Pixtral's processor: its longest side at most
/// the processor's `longest_edge`, each side up to whole blocks of `spatial_merge_size` x `spatial_merge_size` patches of `patch_size` pixels, bicubic),
/// a patch's pixels a channel after a channel; the patch stage a product with no bias and an RMS norm (`ln_pre`, 1e-5: `PatchEmbed::LinearRms`);
/// `num_hidden_layers` layers of RMS norms (1e-5), Pixtral's attention of `num_attention_heads` heads of `head_dim` over the whole image
/// (`TowerMixer::Axial`, its rotary's base `rope_parameters.rope_theta`; Mistral's own names keep q and k in the pairs its code turns: `interleaved`)
/// and a gated SiLU MLP of `intermediate_size`; the projector (`Projector::merging`): an RMS norm at the text's `rms_norm_eps`, each block of patches
/// through the merging product, then `linear_1` into the text's width, `projector_hidden_act`, `linear_2`, biases as `multimodal_projector_bias`
/// says. An image's tokens are `image_token_index` a block, a row of blocks ended by `[IMG_BREAK]` and the last by `[IMG_END]`
/// (`ImagePositions::Lines`); its place in a chat the template's `[IMG]`. Refused in words: a tower other than Pixtral's, a feature layer other than
/// the last, an MLP other than SiLU's, a projector's activation other than a GELU, a rotary other than the axial one. `d` as it is where the config
/// says no vision tower.
fn pixtral_tower(mut d: Described, c: &ModelConfig, form: PixtralNames) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(v) = top("vision_config") else { return Ok(d) };
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    k.expect("model_type", &Value::from("pixtral"))?;
    let num = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, inter, n, heads) =
        (num("hidden_size", 1024)?, num("intermediate_size", 4096)?, num("num_hidden_layers", 24)?, num("num_attention_heads", 16)?);
    let head = num("head_dim", if heads > 0 { hidden / heads } else { 0 })?;
    let (patch, channels, largest) = (num("patch_size", 16)?, num("num_channels", 3)?, num("image_size", 1024)?);
    k.expect("hidden_act", &Value::from("silu"))?;
    let theta = match k.raw("rope_parameters") {
        Some(Value::Object(r)) => {
            if r.get("rope_type").and_then(Value::as_str).is_some_and(|t| !["axial", "default"].contains(&t)) {
                return err(format!("vision_config: rope_parameters {:?}, where Pixtral's tower turns by its axial rotary", r.get("rope_type")));
            }
            r.get("rope_theta").and_then(Value::as_f64).unwrap_or(10_000.0)
        }
        Some(x) => return err(format!("vision_config: rope_parameters {x}: not an object")),
        None => k.opt_f64("rope_theta")?.unwrap_or(10_000.0),
    };
    // (settings that change nothing the tower computes)
    for key in [
        "attention_dropout",
        "initializer_range",
        "_name_or_path",
        "architectures",
        "dtype",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        "chunk_size_feed_forward",
        "is_encoder_decoder",
        "problem_type",
        "id2label",
        "label2id",
    ] {
        k.raw(key);
    }
    k.finish()?;
    let merge = top("spatial_merge_size").and_then(Value::as_u64).unwrap_or(2) as usize;
    if top("vision_feature_layer").is_some_and(|x| x.as_i64() != Some(-1)) {
        return err(format!("vision_feature_layer {:?}: the projector reads the tower's last layer", top("vision_feature_layer")));
    }
    let proj_act = act(top("projector_hidden_act").and_then(Value::as_str).unwrap_or("gelu"))?;
    let bias = top("multimodal_projector_bias").and_then(Value::as_bool).unwrap_or(true);
    if [hidden, inter, n, heads, patch, merge, largest].contains(&0) || heads * head != hidden || channels != 3 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads of {head} over {hidden}, patches of {patch} in blocks of {merge}, {channels} channels: not a tower of this kind"
        ));
    }
    if !matches!(proj_act, Act::Gelu | Act::GeluTanh) {
        return err(format!("projector_hidden_act {proj_act:?}: the projector takes a GELU"));
    }
    let out = d.desc.hidden;
    let image_token = match top("image_token_index").or_else(|| top("image_token_id")).and_then(Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_index {t:?}: an image's tokens must be the vocabulary's")),
    };
    let eps_text = c.text.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32;
    let mut shapes = std::mem::take(&mut d.shapes);
    let (tower_at, layer_names, projector, projector_at) = match form {
        PixtralNames::Native => (part::PIXTRAL_NATIVE_AT.to_string(), part::PIXTRAL_NATIVE_LAYER, part::MISTRAL_PROJECTOR, String::new()),
        PixtralNames::Hf(at) => {
            (format!("{at}{}", part::PIXTRAL_AT), part::PIXTRAL_LAYER, part::MISTRAL3_PROJECTOR, format!("{at}{}", part::MISTRAL3_PROJECTOR_AT))
        }
    };
    let mut own = names::roles(part::PIXTRAL_NATIVE, &tower_at, 0, all);
    own.extend(names::roles(projector, &projector_at, 0, |r: &str| bias || !r.ends_with("_bias")));
    let m = hidden * merge * merge;
    let mut want: Vec<(&str, Vec<usize>)> = vec![
        ("patch", vec![hidden, channels, patch, patch]),
        ("embed_norm", vec![hidden]),
        ("proj_norm", vec![hidden]),
        ("proj_merge", vec![hidden, m]),
        ("proj_up", vec![out, hidden]),
        ("proj_down", vec![out, out]),
    ];
    if bias {
        want.extend([("proj_up_bias", vec![out]), ("proj_down_bias", vec![out])]);
    }
    shape_roles(&mut shapes, &own, &want);
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(layer_names, &format!("{tower_at}.transformer.layers.{l}"), 0, all);
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("norm_in", vec![hidden]),
                    ("q", vec![hidden, hidden]),
                    ("k", vec![hidden, hidden]),
                    ("v", vec![hidden, hidden]),
                    ("o", vec![hidden, hidden]),
                    ("norm_ffn", vec![hidden]),
                    ("gate", vec![inter, hidden]),
                    ("up", vec![inter, hidden]),
                    ("down", vec![hidden, inter]),
                ],
            );
            r
        })
        .collect();
    d.shapes = shapes;
    let layer = TowerLayer { mixer: TowerMixer::Axial { heads, theta, interleaved: form == PixtralNames::Native }, inter, eps: 1e-5 };
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::LinearRms { eps: 1e-5 },
        layers: vec![layer; n],
        projector: TowerOut::Mlp(Projector {
            norm_eps: eps_text,
            hidden: out,
            act: proj_act,
            out,
            bias,
            merged_norm: None,
            merging: true,
            post_norm: None,
            post_rms: None,
            bare: false,
            out_rms: None,
        }),
        splice: Splice { image_token, place: "[IMG]", positions: ImagePositions::Lines, marks: Some(["[IMG_BREAK]", "[IMG_END]"]), after_norm: false },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    // (what the text model's names leave of the tower and its projector is read now)
    const TOWER: [&str; 6] =
        ["vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.", "vision_tower.", "multi_modal_projector."];
    d.unread.retain(|u| !TOWER.contains(&u.strip_prefix("model.").unwrap_or(u)));
    Ok(d)
}

/// Muse Spark (`muse_spark`): GQA with weightless q/k norms, rope and a window on the sliding layers only, a gated output with a per-head
/// norm; a normed embedding; sandwich norms with Muse's gated residual; the latent MoE in every layer; a soft-capped head. Its numbers read as
/// its family's reader reads them (`muse::number`: transformers' defaults where absent); a quantized checkpoint refused (`muse::quantized`); its
/// audio and vision towers unread (`names::MUSE`).
fn muse(c: &ModelConfig) -> Result<Described> {
    let (tc, prefix, mt) = (&c.text, c.prefix(), "muse_spark_text");
    crate::muse::quantized(&c.top, tc, mt)?;
    let k = Keys::new(tc, mt);
    let num = |key: &str| {
        k.raw(key);
        crate::muse::number(tc, key, mt)
    };
    let (d, layers, vocab, _, tied) = common(&k, None)?;
    let (eps, pe) = (num("rms_norm_eps")?, num("post_norm_eps")?);
    k.expect("hidden_act", &Value::from("silu"))?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("num_shared_experts", &Value::from(0))?;
    // (read for their types: the reader takes the longest context; the dense MLP's width, where every MLP is sparse, is none's)
    k.opt_usize("max_position_embeddings")?;
    k.opt_usize("intermediate_size")?;
    let (heads, kv, hd) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?, k.usize("head_dim")?);
    let window = k.usize("sliding_window")?;
    let strs = |x: &str| -> Result<Vec<String>> {
        Ok(k.raw(x).and_then(|v| v.as_array()).ok_or_else(|| Error(format!("{mt}: no {x}")))?.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
    };
    let (lt, mlt) = (strs("layer_types")?, strs("mlp_layer_types")?);
    if lt.len() != layers || mlt.iter().any(|m| m != "sparse") {
        return err(format!("{mt}: layer types other than one per layer, every MLP sparse"));
    }
    let thetas: Vec<f64> = k
        .raw("layer_rope_theta")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("{mt}: no layer_rope_theta")))?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0))
        .collect();
    if let Some(Value::Object(rp)) = k.raw("rope_parameters") {
        if rp.get("rope_type").and_then(|v| v.as_str()).is_some_and(|t| t != "default") {
            return err(format!("{mt}: rope scaling is not supported"));
        }
    }
    let (qk, out_mult, softcap, temperature) =
        (num("qk_scale_factor")?, num("output_multiplier")?, num("final_logit_softcapping")?, num("residual_gate_temperature")?);
    let (ne, lat) = (k.usize("num_local_experts")?, k.usize("moe_hidden_size")?);
    k.usize("moe_intermediate_size")?;
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: out_mult,
            bias: true,
            groups: None,
            top_k: k.usize("num_experts_per_tok")?,
            renorm: true,
            scale: num("routed_scaling_factor")?,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None },
        shared: None,
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: Some(Latent {
            dim: lat,
            norm_in: Some(Norm::rms_plus_one(eps)),
            expert_norm: Some(Norm { weight: NormWeight::InputPlusOne, ..Norm::rms(pe) }),
            norm_out: None,
        }),
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    let bare = Norm::rms_bare(eps);
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    for l in 0..layers {
        let sliding = lt[l] == "sliding_attention";
        let theta = thetas.get(l).copied().unwrap_or(0.0);
        if sliding != (theta > 0.0) {
            return err(format!("{mt}: layer {l}: a rotary that is not on exactly the window's layers"));
        }
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: sliding.then_some(window),
            sinks: false,
            rope: sliding.then(|| Rope::plain(theta, hd)),
            q_norm: Some(bare),
            k_norm: Some(bare),
            v_norm: None,
            gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: Some(bare) }),
            softcap: None,
            bias: false,
            scale: qk / (hd as f32).sqrt(),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::Sdpa,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::MUSE.layer(prefix, l);
        blocks.push(Block {
            norm_in: Norm::rms_plus_one(eps),
            body: Body::Mixer(Mixer::Attention(a)),
            norm_out: Some(Norm::rms_bare(pe)),
            residual: Residual::Gated(GateP::muse(temperature)),
        });
        roles.push(names::roles(part::MUSE_ATTN, &p, 0, all));
        blocks.push(Block {
            norm_in: Norm::rms_plus_one(eps),
            body: Body::Ffn(Ffn::Moe(moe.clone())),
            norm_out: Some(Norm { weight: NormWeight::InputPlusOne, ..Norm::rms(pe) }),
            residual: Residual::Gated(GateP::muse(temperature)),
        });
        roles.push(names::roles(part::MUSE_MOE, &p, 0, all));
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: Some(bare), streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        // (the release's head is bf16: its product, the output multiplier's product and the soft-cap's three operations each rounded, as muse_ref.rs
        // computes them)
        head: Head {
            tied,
            softcap: Some(softcap),
            scale: out_mult,
            collapse: Collapse::None,
            rounding: Rounding::Twice,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: None,
    };
    muse_audio(muse_tower(finish(&k, desc, &names::MUSE, prefix, roles, 0)?, c)?, c)
}

/// Muse Spark's audio tower (`kinds::AudioDesc`; transformers' `MuseSparkAudioModel` and `MuseSparkModel.get_audio_features`) added to its description `d`:
/// `num_hidden_layers` stages, stage k folding `patch_sizes[k]` rows into one, a product into `hidden_sizes[k]` and its norm, then `depths[k]` blocks of a
/// depthwise causal convolution of `conv_kernel_size` taps, a norm and an MLP of `mlp_ratio` times the width with `hidden_act`; the norm, the projection
/// into `out_hidden_size` (the text's width) and its norm; every RMS norm at `rms_norm_eps`. The waveform is the class's processor's: 24,000 samples a
/// second, mono. A clip's tokens (`audio_token_id`) go between the tokenizer's `<|soft_audio_start|>` and `<|soft_audio_end|>`, as the processor puts
/// them, at their places in the sequence. Refused in words: lists of other lengths than the stages', a projection that is not the text's width, an
/// activation other than a GELU. `d` as it is where the config says no audio tower.
fn muse_audio(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{AudioDesc, AudioStage};
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(v) = top("audio_config") else { return Ok(d) };
    let Value::Object(v) = v else { return err(format!("audio_config {v}: not an object")) };
    let k = Keys::new(v, "audio_config");
    let _ = (k.raw("model_type"), k.raw("initializer_range"));
    let counts_of = |key: &str, default: &[usize]| -> Result<Vec<usize>> {
        match k.raw(key) {
            None => Ok(default.to_vec()),
            Some(Value::Array(a)) => {
                a.iter().map(|x| x.as_u64().map(|n| n as usize).ok_or_else(|| Error(format!("audio_config: {key} {x}: not a count")))).collect()
            }
            Some(x) => err(format!("audio_config: {key} {x}: not a list")),
        }
    };
    let (patches, widths, depths) =
        (counts_of("patch_sizes", &[16, 6, 5, 4])?, counts_of("hidden_sizes", &[256, 512, 1024, 2048])?, counts_of("depths", &[2, 2, 2, 2])?);
    let n = k.opt_usize("num_hidden_layers")?.unwrap_or(4);
    let ratio = k.opt_f64("mlp_ratio")?.unwrap_or(4.0);
    let kernel = k.opt_usize("conv_kernel_size")?.unwrap_or(7);
    let act_ = act(k.str("hidden_act")?.unwrap_or("gelu"))?;
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-6) as f32;
    let out = k.opt_usize("out_hidden_size")?.unwrap_or(8192);
    k.finish()?;
    if patches.len() != n || widths.len() != n || depths.len() != n || n == 0 || kernel == 0 || patches.contains(&0) || widths.contains(&0) {
        return err(format!("audio_config: {n} stages and patch_sizes {patches:?}, hidden_sizes {widths:?}, depths {depths:?}: one of each a stage"));
    }
    if out != d.desc.hidden || !matches!(act_, Act::Gelu | Act::GeluTanh) {
        return err(format!("audio_config: out_hidden_size {out} and {act_:?}, where the text's width is {} and the tower's MLP takes a GELU", d.desc.hidden));
    }
    let audio_token = match top("audio_token_id").map_or(Some(200_038), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("audio_token_id {t:?}: a clip's token must be one of the vocabulary's {} tokens", d.desc.vocab)),
    };
    let stages: Vec<AudioStage> =
        (0..n).map(|s| AudioStage { patch: patches[s], width: widths[s], depth: depths[s], kernel, inter: (widths[s] as f64 * ratio) as usize }).collect();
    let mut shapes = std::mem::take(&mut d.shapes);
    let own = names::roles(part::MUSE_AUDIO, part::MUSE_AUDIO_AT, 0, all);
    let last = widths[n - 1];
    shape_roles(&mut shapes, &own, &[("norm", vec![last]), ("proj", vec![out, last]), ("proj_bias", vec![out]), ("post_norm", vec![out])]);
    let mut blocks = Vec::with_capacity(n);
    for (s, st) in stages.iter().enumerate() {
        let at = format!("{}.layers.{s}", part::MUSE_AUDIO_AT);
        let mut r = names::roles(part::MUSE_AUDIO_STAGE, &at, 0, all);
        let before = if s == 0 { 1 } else { widths[s - 1] };
        shape_roles(&mut shapes, &r, &[("patch", vec![st.width, before * st.patch]), ("patch_bias", vec![st.width]), ("patch_norm", vec![st.width])]);
        for j in 0..st.depth {
            let b = names::roles(part::MUSE_AUDIO_BLOCK, &format!("{at}.conv_blocks.{j}"), 0, all);
            let w = st.width;
            shape_roles(
                &mut shapes,
                &b,
                &[
                    ("conv", vec![w, 1, kernel]),
                    ("conv_bias", vec![w]),
                    ("norm", vec![w]),
                    ("up", vec![st.inter, w]),
                    ("up_bias", vec![st.inter]),
                    ("down", vec![w, st.inter]),
                    ("down_bias", vec![w]),
                ],
            );
            r.extend(b.into_iter().map(|(role, src)| (format!("b{j}.{role}"), src)));
        }
        blocks.push(r);
    }
    d.shapes = shapes;
    let desc = AudioDesc { stages, eps, act: act_, out, rate: 24_000, audio_token, place: "<|audio|>", marks: ["<|soft_audio_start|>", "<|soft_audio_end|>"] };
    d.audio = Some((desc, VisionRoles { own, blocks }));
    d.unread.retain(|u| u != "model.audio_tower.");
    Ok(d)
}

/// Muse Spark's vision tower, its adapter and its projection (`kinds::TowerDesc`; transformers' `MuseSparkVisionModel`, which is Muse Glimmer's class, and
/// `MuseSparkModel.get_image_features`) added to its text model's description `d`: an image resized whole to a grid of blocks of 2 x 2 patches of 14
/// pixels (`vision::Prep`), each patch two frames deep, a frame's channels in turn (`kinds::Patches::frame_major`); the patch product with no bias and the
/// learned table of 32 x 32 rows resampled to the image's grid, then `ln_pre` (`kinds::PatchEmbed::LinearTable`); `num_hidden_layers` plain layers turned
/// by a 2-D rotary (`rope_parameters`, `axial`), each over the patches of its window of `pos_emb_height` patches a side (`window_attention`) or of
/// the whole image (`full_attention`), as `layer_types` says (`kinds::TowerMixer::Windowed`); `ln_post`, each block of 2 x 2 patches as one row of
/// their channels interleaved, the adapter's two products with `projector_hidden_act` after each and the projection into the text's width
/// (`kinds::Adapter`); the image's tokens (`image_token_id`) between the tokenizer's `<|image_start|>` and `<|image_end|>`, at their places in the
/// sequence (the text's positions are one a token). The class's layers' norms take 1e-5 whatever the config says (its `norm1` and `norm2`); its
/// `ln_pre` and `ln_post` the config's `layer_norm_eps`. The release's perception norm of the rows (no weight, the text's `rms_norm_eps`) is the text
/// model's own norm of its embedding, which reads them (`kinds::Adapter`). Refused in words: a table that is not square, a rotary that is not axial,
/// a layer of another type, an activation other than a GELU, a projection that is not the text's width. `d` as it is where the config says no
/// vision tower. Video and audio are not read: images alone. Muse Glimmer's tower is this one (its builder adds it here too); its release's config
/// says the rotary's type `default`, which the class reads as its own `axial`.
fn muse_tower(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{Adapter, ImagePositions, PatchEmbed, Patches, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(v) = top("vision_config") else { return Ok(d) };
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let _ = k.raw("model_type");
    let num = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, inter, n, heads) =
        (num("hidden_size", 1536)?, num("intermediate_size", 8960)?, num("num_hidden_layers", 50)?, num("num_attention_heads", 16)?);
    let (patch, frames, merge) = (num("patch_size", 14)?, num("patch_temporal", 2)?, num("merge_size", 2)?);
    let (side, side_w) = (num("pos_emb_height", 32)?, num("pos_emb_width", 32)?);
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-5) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu"))?;
    if side != side_w || k.opt_usize("max_position_embeddings")?.is_some_and(|m| m != side * side) {
        return err(format!("vision_config: a learned table of {side} x {side_w} rows: the release's class reads a square one (its pos_emb_height a side)"));
    }
    let theta = match k.raw("rope_parameters") {
        Some(Value::Object(rp)) => {
            let rk = Keys::new(rp, "vision_config.rope_parameters");
            // (the class's own rotary is axial, its configuration's `default_rope_type`: a `default` is read as it, as transformers' rope
            // standardisation reads it; Muse Glimmer's release says `default`, Muse Spark's `axial`)
            match rk.str("rope_type")? {
                None | Some("axial" | "default") => {}
                Some(other) => return err(format!("vision_config.rope_parameters: rope_type {other:?}, where the tower's rotary is axial")),
            }
            let t = rk.f64("rope_theta")?;
            rk.finish()?;
            t
        }
        other => return err(format!("vision_config: rope_parameters {other:?}: the tower's axial rotary's base is not said")),
    };
    let types: Vec<String> = match k.raw("layer_types") {
        None => (0..n).map(|i| if (i + 1) % 4 == 0 || i + 1 == n { "full_attention" } else { "window_attention" }.to_string()).collect(),
        Some(t) => t.as_array().map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default(),
    };
    k.finish()?;
    if [hidden, inter, n, heads, patch, frames, merge, side].contains(&0) || hidden % heads != 0 || side % merge != 0 || types.len() != n {
        return err(format!(
            "vision_config: a tower of {n} layers ({} layer_types) of {heads} heads over {hidden}, patches of {patch} in blocks of {merge}, a table of {side}: not a tower of this kind",
            types.len()
        ));
    }
    let layers: Vec<TowerLayer> = types
        .iter()
        .enumerate()
        .map(|(l, t)| {
            let window = match t.as_str() {
                "window_attention" => side,
                "full_attention" => 0,
                other => return err(format!("vision_config: layer {l} is {other:?}, where a layer is window_attention or full_attention")),
            };
            // (the class's layer norms: 1e-5, its own)
            Ok(TowerLayer { mixer: TowerMixer::Windowed { heads, act: tower_act, theta, window }, inter, eps: 1e-5 })
        })
        .collect::<Result<_>>()?;
    let out = d.desc.hidden;
    let merged = hidden * merge * merge;
    let said = |key: &str, default: usize| -> Result<usize> {
        match top(key) {
            None => Ok(default),
            Some(x) => x.as_u64().map(|x| x as usize).ok_or_else(|| Error(format!("{key} {x}: not a count"))),
        }
    };
    let (out_hidden, proj_hidden) = (said("out_hidden_size", 6144)?, said("projector_hidden_size", 4096)?);
    if out_hidden != merged || proj_hidden == 0 {
        return err(format!("out_hidden_size {out_hidden}, projector_hidden_size {proj_hidden}: the merged rows of a tower {hidden} wide in blocks of {merge} x {merge} are {merged}"));
    }
    let proj_act = act(top("projector_hidden_act").and_then(Value::as_str).unwrap_or("gelu"))?;
    if !matches!(tower_act, Act::Gelu | Act::GeluTanh) || !matches!(proj_act, Act::Gelu | Act::GeluTanh) {
        return err(format!("vision_config: activations {tower_act:?} and {proj_act:?}, where the tower and the adapter take a GELU"));
    }
    let image_token = match top("image_token_id").map_or(Some(200_092), Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("image_token_id {t:?}: an image's token must be one of the vocabulary's {} tokens", d.desc.vocab)),
    };
    let mut shapes = std::mem::take(&mut d.shapes);
    let mut own = names::roles(part::MUSE_TOWER, part::MUSE_TOWER_AT, 0, all);
    own.extend(names::roles(part::MUSE_ADAPTER, part::MUSE_ADAPTER_AT, 0, all));
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, frames * 3 * patch * patch]),
            ("pos", vec![side * side, hidden]),
            ("embed_norm", vec![hidden]),
            ("embed_norm_bias", vec![hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_norm_bias", vec![hidden]),
            ("proj_up", vec![proj_hidden, merged]),
            ("proj_mid", vec![proj_hidden, proj_hidden]),
            ("proj_down", vec![out, proj_hidden]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::MUSE_TOWER_LAYER, &format!("{}.layers.{l}", part::MUSE_TOWER_AT), 0, all);
            let mut want: Vec<(&str, Vec<usize>)> = vec![("up", vec![inter, hidden]), ("up_bias", vec![inter]), ("down", vec![hidden, inter])];
            for (role, _) in part::MUSE_TOWER_LAYER {
                if !want.iter().any(|(w, _)| w == role) {
                    want.push((role, if ["q", "k", "v", "o"].contains(role) { vec![hidden, hidden] } else { vec![hidden] }));
                }
            }
            shape_roles(&mut shapes, &r, &want);
            r
        })
        .collect();
    d.shapes = shapes;
    d.tower = Some(TowerDesc {
        patches: Patches { channels: 3, patch, frames, merge, frame_major: true, channel_last: false },
        hidden,
        embed: PatchEmbed::LinearTable { side, eps },
        layers,
        projector: TowerOut::Adapter(Adapter { norm_eps: eps, hidden: proj_hidden, act: proj_act, out }),
        splice: Splice {
            image_token,
            place: "<|patch|>",
            positions: ImagePositions::Sequence,
            marks: Some(["<|image_start|>", "<|image_end|>"]),
            after_norm: false,
        },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| !["model.vision_tower.", "model.vision_adapter.", "model.vision_projection."].contains(&u.as_str()));
    Ok(d)
}

/// Muse Glimmer (`muse_glimmer`, a `muse_glimmer_text` text model beside a vision tower): a dense decoder of Gemma 2's four norms around Llama-style parts.
///  - each part has a norm before it and one after it (its output normed, then added), every one times (1 + its weight), the norms after a part at
///    `post_norm_eps` and the others at `rms_norm_eps`; the final norm times its weight; the embedding normed with no weight;
///  - the attention's queries and keys are normed a head with no weight, the queries then times `qk_scale_factor` on top of 1 / sqrt(head_dim); its
///    output times the sigmoid of its own product of the block's input, a value a channel, before the output product;
///  - `layer_types` says a layer "full_attention" or "sliding_attention" (a window of `sliding_window` positions, the query's own among them); a layer
///    whose `layer_rope_theta` is 0 has no positions and every other turns by the model's rotary (`rope_parameters`: the family's readers turn every such
///    layer by it, so a base a layer other than it is refused); unsaid, every fourth layer counted back from the last attends over the whole context with
///    no positions and the others slide with them;
///  - the gated MLP (`hidden_activation`); the logits times `output_multiplier`, then soft-capped at `final_logit_softcapping`, each operation in the
///    model's type (both readers' heads).
/// The defaults are transformers' configuration class's. The attention rounds as vLLM's reader does (`AttnRounding::FlashTable`). The vision tower, its adapter
/// and its projection into the text model's width are Muse Spark's (transformers' `MuseSparkVisionModel` is `MuseGlimmerVisionModel`), described by
/// `muse_tower` where the config says a tower; with none they are left by name (`names::MUSE_GLIMMER`).
fn muse_glimmer(c: &ModelConfig) -> Result<Described> {
    let (tc, prefix, mt) = (&c.text, c.prefix(), "muse_glimmer_text");
    if !c.nested || c.text_type != mt {
        return err(format!("{}: a text model of type {:?}, where Muse Glimmer's is {mt}", c.model_type, c.text_type));
    }
    top_keys(
        &c.top,
        &c.model_type,
        &["text_config", "vision_config", "out_hidden_size", "projector_hidden_size", "projector_hidden_act", "tie_word_embeddings"],
    )?;
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, _, tied) = common(&k, c.top.get("tie_word_embeddings").and_then(Value::as_bool))?;
    let num = |key: &str, unsaid: f64| -> Result<f64> { Ok(k.opt_f64(key)?.unwrap_or(unsaid)) };
    let (eps, pe) = (num("rms_norm_eps", 1e-5)? as f32, num("post_norm_eps", 1e-8)? as f32);
    let (heads, kv) = (k.opt_usize("num_attention_heads")?.unwrap_or(32), k.opt_usize("num_key_value_heads")?.unwrap_or(2));
    let hd = k.opt_usize("head_dim")?.unwrap_or(128);
    let inter = k.opt_usize("intermediate_size")?.unwrap_or(19968);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("attention_bias", &Value::Bool(false))?;
    let act = act(k.str("hidden_activation")?.unwrap_or("silu"))?;
    let window = k.opt_usize("sliding_window")?.unwrap_or(2048);
    let (qk, out_mult, cap) = (num("qk_scale_factor", 3.87)?, num("output_multiplier", 0.19611613513818404)?, num("final_logit_softcapping", 20.0)?);
    if cap <= 0.0 {
        return err(format!("{mt}: final_logit_softcapping = {cap}, where the logits are soft-capped by a positive bound"));
    }
    // (unsaid: every fourth layer counted back from the last is over the whole context with no positions, the class's `__post_init__`)
    let nope_by_default = |l: usize| (layers - 1 - l) % 4 == 0;
    let sliding: Vec<bool> = match k.raw("layer_types") {
        None => (0..layers).map(|l| !nope_by_default(l)).collect(),
        Some(_) => per_layer(&k, "layer_types", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_str() {
                Some("full_attention") => Ok(false),
                Some("sliding_attention") => Ok(true),
                _ => err(format!("{mt}: layer_types[{l}] = {t} is not supported (full_attention or sliding_attention)")),
            })
            .collect::<Result<_>>()?,
    };
    let rope = standard_rope_of(&k, hd, max_pos, None)?;
    let positions: Vec<bool> = match k.raw("layer_rope_theta") {
        None => (0..layers).map(|l| !nope_by_default(l)).collect(),
        Some(_) => per_layer(&k, "layer_rope_theta", layers)?
            .iter()
            .enumerate()
            .map(|(l, t)| match t.as_f64() {
                Some(0.0) => Ok(false),
                Some(x) if x == rope.theta => Ok(true),
                _ => err(format!(
                    "{mt}: layer_rope_theta[{l}] = {t}, where the family's readers turn every layer with positions by the model's rotary (rope_theta {})",
                    rope.theta
                )),
            })
            .collect::<Result<_>>()?,
    };
    let bare = Norm::rms_bare(eps);
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    for l in 0..layers {
        let a = Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: sliding[l].then_some(window),
            sinks: false,
            rope: positions[l].then(|| rope.clone()),
            q_norm: Some(bare),
            k_norm: Some(bare),
            v_norm: None,
            gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: None }),
            softcap: None,
            bias: false,
            scale: qk as f32 / (hd as f32).sqrt(),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let p = names::MUSE_GLIMMER.layer(prefix, l);
        let (ar, fr) = (names::roles(part::GLIMMER_ATTN, &p, 0, all), names::roles(part::GEMMA_MLP, &p, 0, |r| r != "res_scale"));
        let (q, kvw) = (heads * hd, kv * hd);
        shape_roles(
            &mut shapes,
            &ar,
            &[("norm_in", vec![d]), ("q", vec![q, d]), ("k", vec![kvw, d]), ("v", vec![kvw, d]), ("g", vec![q, d]), ("o", vec![d, q]), ("norm_out", vec![d])],
        );
        shape_roles(
            &mut shapes,
            &fr,
            &[("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter]), ("norm_out", vec![d])],
        );
        blocks.push(Block {
            norm_in: Norm::rms_plus_one(eps),
            body: Body::Mixer(Mixer::Attention(a)),
            norm_out: Some(Norm::rms_plus_one(pe)),
            residual: Residual::Add,
        });
        roles.push(ar);
        blocks.push(Block {
            norm_in: Norm::rms_plus_one(eps),
            body: Body::Ffn(Ffn::Mlp(gated(act))),
            norm_out: Some(Norm::rms_plus_one(pe)),
            residual: Residual::Add,
        });
        roles.push(fr);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: Some(bare), streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head {
            tied,
            softcap: Some(cap as f32),
            scale: out_mult as f32,
            collapse: Collapse::None,
            rounding: Rounding::Twice,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: Some(rope),
    };
    let mut out = finish(&k, desc, &names::MUSE_GLIMMER, prefix, roles, 0)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    out.shapes = shapes;
    // (its vision tower is Muse Spark's class: the same description, read from its own vision_config)
    muse_tower(out, c)
}

/// DeepSeek-V4 (`deepseek_v4`): the compressed attention (`kinds::Comp`), MoE with hash routing in the first layers then sqrt-softplus
/// with a choice bias, SwiGLU limits, 4 mHC streams and the weighted hyper-head. Two config flavours: the release's (`compress_ratios`
/// per layer, a ratio of 4 being the overlapping windows with the indexer; `num_hash_layers`; YaRN `rope_scaling` and
/// `compress_rope_theta` on the compressing layers; FP8 matrices and FP4 experts with `.scale` tensors; names without a prefix) and
/// transformers' (`layer_types`, `compress_rates`, `rope_parameters` main and compress, `mlp_layer_types`; names under `model.`).
fn deepseek_v4(tc: &Map<String, Value>) -> Result<Described> {
    let mt = "deepseek_v4";
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, None)?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("hidden_act", &Value::from("silu"))?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("mlp_bias", &Value::Bool(false))?;
    k.expect("scoring_func", &Value::from("sqrtsoftplus"))?;
    k.expect("topk_method", &Value::from("noaux_tc"))?;
    k.expect("num_key_value_heads", &Value::from(1))?;
    k.expect("n_shared_experts", &Value::from(1))?;
    k.expect("norm_topk_prob", &Value::Bool(true))?;
    k.expect("router_jitter_noise", &Value::from(0.0))?;
    k.raw("architectures");
    let released = k.m.contains_key("compress_ratios");
    let fp4 = k.str("expert_dtype")? == Some("fp4");
    let fp8_block = Fp8::parse(k.raw("quantization_config"), mt)?.map(|f| f.block);
    let fp8 = fp8_block.is_some();
    let (heads, hd, rd) = (k.usize("num_attention_heads")?, k.usize("head_dim")?, k.usize("qk_rope_head_dim")?);
    k.opt_f64("partial_rotary_factor")?;
    let (q_lora, o_lora, o_groups, window) =
        (k.usize("q_lora_rank")?, k.usize("o_lora_rank")?, k.usize("o_groups")?, k.opt_usize("sliding_window")?.unwrap_or(128));
    let (ih, idim, itop) = (k.usize("index_n_heads")?, k.usize("index_head_dim")?, k.usize("index_topk")?);
    let (ne, top_k) = (k.usize("n_routed_experts")?, k.usize("num_experts_per_tok")?);
    k.usize("moe_intermediate_size")?;
    // (keys a config leaves out take transformers' DeepseekV4Config defaults: the SwiGLU clamp at 10, the routed weights times 1.5, the first three layers
    // routed by the token (below); a limit of 0 or less clamps nothing)
    let limit = Some(k.opt_f64("swiglu_limit")?.unwrap_or(10.0)).filter(|&l| l > 0.0).map(|l| l as f32);
    let scale = k.opt_f64("routed_scaling_factor")?.unwrap_or(1.5) as f32;
    let hash_layers = k.opt_usize("num_hash_layers")?.unwrap_or(3);
    let streams = StreamsP {
        lagged: false,
        eps_outside: false,
        apart: None,
        streams: k.usize("hc_mult")?,
        sinkhorn_iters: k.opt_usize("hc_sinkhorn_iters")?.unwrap_or(20),
        eps: k.opt_f64("hc_eps")?.unwrap_or(1e-6) as f32,
        norm_eps: eps,
        rounding: Rounding::Once,
    };
    let mtp_layers = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(0);
    // each layer's compression ratio and whether it is CSA (overlap and indexer), its rope, and whether its MoE is hash-routed
    let (ratios, csa, hash, main_rope, comp_rope): (Vec<usize>, Vec<bool>, Vec<bool>, Rope, Rope) = if released {
        let r: Vec<usize> =
            k.raw("compress_ratios").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()).unwrap_or_default();
        if r.len() < layers {
            return err(format!("{mt}: {} compress_ratios for {layers} layers", r.len()));
        }
        let r = r[..layers].to_vec();
        let mut main = Rope::plain(k.opt_f64("rope_theta")?.unwrap_or(10_000.0), rd);
        main.style = RopeStyle::Interleaved;
        let mut comp_m = Map::new();
        if let Some(Value::Object(o)) = k.raw("rope_scaling") {
            comp_m = o.clone();
        }
        comp_m.insert("rope_theta".into(), Value::from(k.opt_f64("compress_rope_theta")?.unwrap_or(160_000.0)));
        // (the release's model.py stretches the frequencies only: YaRN without the attention factor transformers puts on cos and sin)
        if comp_m.contains_key("factor") && !comp_m.contains_key("attention_factor") {
            comp_m.insert("attention_factor".into(), Value::from(1.0));
        }
        let mut comp = rope(&comp_m, rd, max_pos, &format!("{mt} rope_scaling"))?;
        comp.style = RopeStyle::Interleaved;
        (r.clone(), r.iter().map(|&x| x == 4).collect(), (0..layers).map(|l| l < hash_layers).collect(), main, comp)
    } else {
        let rates = match k.raw("compress_rates") {
            Some(Value::Object(o)) => o.clone(),
            _ => Map::new(),
        };
        let rate = |t: &str| rates.get(t).and_then(|v| v.as_u64()).map(|x| x as usize);
        let types: Vec<String> = k
            .raw("layer_types")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error(format!("{mt}: no layer_types")))?
            .iter()
            .map(|x| x.as_str().unwrap_or("").to_string())
            .collect();
        let mut r = Vec::new();
        for t in types.iter().take(layers) {
            r.push(match t.as_str() {
                "sliding_attention" => 0,
                "compressed_sparse_attention" | "heavily_compressed_attention" => rate(t).ok_or_else(|| Error(format!("{mt}: no compress_rates.{t}")))?,
                o => return err(format!("{mt}: layer type {o}")),
            });
        }
        // (no mlp_layer_types: transformers' schedule, the first num_hash_layers (3) routed by the token)
        let mlp: Option<Vec<String>> =
            k.raw("mlp_layer_types").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect());
        let rp = match k.raw("rope_parameters") {
            Some(Value::Object(o)) => o.clone(),
            _ => return err(format!("{mt}: no rope_parameters")),
        };
        let one = |t: &str| -> Result<Rope> {
            let o = rp.get(t).and_then(|v| v.as_object()).ok_or_else(|| Error(format!("{mt}: no rope_parameters.{t}")))?;
            let mut o = o.clone();
            o.insert("partial_rotary_factor".into(), Value::from(1.0));
            let mut r = rope(&o, rd, max_pos, &format!("{mt} rope_parameters.{t}"))?;
            r.style = RopeStyle::Interleaved;
            Ok(r)
        };
        k.opt_f64("rope_theta")?;
        k.opt_f64("compress_rope_theta")?;
        (
            r,
            types.iter().take(layers).map(|t| t == "compressed_sparse_attention").collect(),
            (0..layers).map(|l| mlp.as_ref().map_or(l < hash_layers, |m| m.get(l).is_some_and(|m| m == "hash_moe"))).collect(),
            one("main")?,
            one("compress")?,
        )
    };
    // (a ratio of 1 is no DeepSeek-V4 layer's: its layers compress by 4 or 128, or not at all (0, the window alone); vLLM and TensorRT-LLM read a 1 as the
    // window alone, transformers maps 0, 4 and 128 only, and this builder's ratio of 1 is DeepSeek-V4.1's compressor of a token: refused, never computed)
    if let Some(l) = ratios.iter().position(|&r| r == 1) {
        return err(format!(
            "{mt}: layer {l} compresses by 1, which no DeepSeek-V4 layer does (a ratio of 4 or 128, or 0 for the window alone): not supported"
        ));
    }
    let cv = if released { &names::DEEPSEEK } else { &names::DEEPSEEK_HF };
    // (the release's quantized matrices, each with its `.scale`: the FP8 products of the attention and the shared experts, the FP4 routed experts)
    let mut scales = std::collections::BTreeMap::new();
    let q8 = ["q_a", "q_b", "kv", "o_a", "o_b", "idx_q_b", "shared_gate", "shared_up", "shared_down", "main_proj"];
    let mark = |r: &[(String, Source)], scales: &mut std::collections::BTreeMap<String, String>| {
        for (_, src) in r.iter().filter(|(role, _)| released && if role.starts_with("experts_") { fp4 } else { fp8 && q8.contains(&role.as_str()) }) {
            for w in src.names() {
                scales.insert(w.clone(), w.replace(".weight", ".scale"));
            }
        }
    };
    let mlp = Mlp { act: Act::Silu, gated: true, bias: false, clamp: limit.map(Clamp::Gate), scales: None, norm: None, out_scale: false, conv: None };
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    // (the last layer's attention and feed-forward, of which a DSpark drafter's are made)
    let (mut comp_template, mut moe_template) = (None, None);
    for l in 0..layers {
        let p = cv.layer("", l);
        let (ratio, is_csa) = (ratios[l], csa[l]);
        let mut r = names::roles(part::V4_ATTN, &p, 0, all);
        r.extend(names::roles(if released { part::V4_KV_NORM } else { part::V4_KV_NORM_HF }, &p, 0, all));
        r.extend(names::roles(part::V4_SINKS, &p, 0, all));
        if ratio > 0 {
            r.extend(names::roles(part::V4_COMP, &p, 0, all));
        }
        if ratio > 0 && is_csa {
            r.extend(names::roles(part::V4_INDEXER, &p, 0, all));
        }
        r.extend(names::roles(part::HC_ATTN, &p, 0, all));
        mark(&r, &mut scales);
        let c = Comp {
            heads,
            head_dim: hd,
            q_lora,
            o_groups,
            o_lora,
            window,
            ratio,
            overlap: ratio > 0 && is_csa,
            rope: if ratio > 0 { comp_rope.clone() } else { main_rope.clone() },
            // (its compressed entries' keys normed by the compressor's RMS norm, `idx_norm`)
            indexer: (ratio > 0 && is_csa).then_some(Indexer {
                heads: ih,
                head_dim: idim,
                top_k: itop,
                block: ratio,
                shared: false,
                form: IndexForm::Gated { key: Norm::rms(eps) },
                rope: 0,
                rope_style: None,
                q_in: None,
                pos_scale: false,
                rope_tail: false,
                key_eps_other: None,
            }),
            norm_eps: eps,
            ape: true,
            q_head_norm: true,
            share: None,
            gate: None,
            head_mix: 0,
            mix_whole: false,
            kept: false,
        };
        comp_template = Some(c.clone());
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Mixer(Mixer::Compressed(c)), norm_out: None, residual: Residual::Streams(streams) });
        roles.push(r);
        // (a hash-routed layer's table of experts by token, else the choice bias)
        let mut r = names::roles(part::V4_MOE, &p, ne, |x| x != if hash[l] { "choice_bias" } else { "hash" });
        r.extend(names::roles(part::HC_FFN, &p, 0, all));
        mark(&r, &mut scales);
        let moe = Moe {
            router: Router {
                score: RouterScore::SqrtSoftplus,
                logit_scale: 1.0,
                bias: !hash[l],
                groups: None,
                top_k,
                renorm: true,
                scale,
                hash: hash[l],
                routers: 1,
                expert_scale: false,
                bias_on_logits: false,
                groups_zero: false,
                learned_scale: false,
                rounded: false,
                capacity: None,
            },
            experts: ne,
            expert: mlp,
            shared: Some(mlp),
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        };
        moe_template = Some(moe.clone());
        blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ffn(Ffn::Moe(moe)), norm_out: None, residual: Residual::Streams(streams) });
        roles.push(r);
    }
    for x in [
        "expert_dtype",
        "quantization_config",
        "rope_scaling",
        "num_hash_layers",
        "compress_ratios",
        "rope_theta",
        "compress_rope_theta",
        "layer_types",
        "mlp_layer_types",
        "compress_rates",
        "rope_parameters",
    ] {
        k.raw(x);
    }
    // (a DSpark drafter: `n_mtp_layers` of the decoder's layers with the window alone, the format's default where the config does not say. Its targets are read
    // after their layers: every V4 release with a drafter keeps `h.mean(dim=2)` of what the layer returns, inference/model.py's `Transformer.forward`)
    let draft = match (comp_template, moe_template) {
        (Some(c), Some(mut m)) => {
            let window = Comp { ratio: 0, overlap: false, rope: main_rope.clone(), indexer: None, ..c };
            (m.router.hash, m.router.bias) = (false, true);
            dspark_head(&k, k.opt_usize("n_mtp_layers")?.unwrap_or(DSPARK_LAYERS), window, m, Residual::Streams(streams), Norm::rms(eps), true)?
        }
        _ => None,
    };
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: streams.streams, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: Norm::rms(eps),
        head: Head {
            tied,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::Weighted { eps: streams.eps, norm_eps: eps },
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: draft.into_iter().collect(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, cv, "", roles, mtp_layers)?;
    // (the 0731 release's drafter's tensors, under DeepSeek's names)
    if let (Some(h), true) = (out.desc.mtp.first(), released) {
        let (blocks, own) = dspark_roles(h.blocks.len() / 2, ne, false);
        for r in blocks.iter().chain(std::iter::once(&own)) {
            mark(r, &mut scales);
        }
        out.mtp = vec![(blocks, own)];
    }
    out.scales = scales;
    out.fp8_block = fp8_block;
    Ok(out)
}

/// A DSpark drafter's layers where its config has the drafter's keys and no `n_mtp_layers`: the format's default, which its readers define (vLLM's
/// `models/deepseek_v4/nvidia/dspark.py`: `n_mtp_layers`, else 3). A directory is held to its index (`describe_dir`): a checkpoint that lacks a draft layer
/// the count reads is refused, its tensors named.
const DSPARK_LAYERS: usize = 3;

/// A DeepSeek release's DSpark drafter (`dspark_*` keys; `kinds::DSpark`), where the config has one: `layers` draft layers, each the model's
/// decoder layer with the window alone (the attention `window` with the model's own form, the feed-forward `moe`) on the model's residual rule,
/// drafting `dspark_block_size` tokens from main_x of `dspark_target_layer_ids`; a Markov head of `dspark_markov_rank` and a confidence head. `after`: where
/// the release's own code reads a target layer (`DSpark::after`; no key of the config says it).
fn dspark_head(k: &Keys, layers: usize, window: Comp, moe: Moe, residual: Residual, norm: Norm, after: bool) -> Result<Option<MtpHead>> {
    let Some(block) = k.opt_usize("dspark_block_size")? else { return Ok(None) };
    let targets: Vec<usize> = k
        .raw("dspark_target_layer_ids")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
        .ok_or_else(|| Error("dspark_target_layer_ids: a list of layers".into()))?;
    let dspark = DSpark {
        block,
        noise: k.usize("dspark_noise_token_id")? as u32,
        targets,
        markov_rank: k.usize("dspark_markov_rank")?,
        confidence: true,
        after,
        flash: None,
    };
    let b = |body: Body| Block { norm_in: norm, body, norm_out: None, residual: residual.clone() };
    let blocks = (0..layers).flat_map(|_| [b(Body::Mixer(Mixer::Compressed(window.clone()))), b(Body::Ffn(Ffn::Moe(moe.clone())))]).collect();
    Ok(Some(MtpHead { blocks, norm_embed: norm, norm_hidden: norm, final_norm: norm, dspark: Some(dspark), input: MtpInput::Joined }))
}

/// A DSpark drafter's tensors as DeepSeek releases name them (`mtp.{i}.`): each draft layer's attention (the window's: no compressor) and its
/// experts as the model's layers name them; the head's own on its first module (`main_proj`, `main_norm`) and its last (the Markov head's two factors,
/// `markov_w1` and `markov_w2`, V4.1's `embed` and `head`; the confidence head, the final norm, and V4's hyper-head `hc_head_*`).
fn dspark_roles(layers: usize, experts: usize, v41: bool) -> (Vec<Vec<(String, Source)>>, Vec<(String, Source)>) {
    let mut blocks = Vec::new();
    for i in 0..layers {
        let p = format!("mtp.{i}");
        let mut r = names::roles(part::V4_ATTN, &p, 0, all);
        for t in [part::V4_KV_NORM, part::V4_SINKS, part::HC_ATTN] {
            r.extend(names::roles(t, &p, 0, all));
        }
        blocks.push(r);
        let mut r = names::roles(part::V4_MOE, &p, experts, |x| x != "hash");
        r.extend(names::roles(part::HC_FFN, &p, 0, all));
        blocks.push(r);
    }
    let (first, last) = ("mtp.0".to_string(), format!("mtp.{}", layers.saturating_sub(1)));
    let t = |at: &str, n: &str| Source::Tensor(format!("{at}.{n}"));
    let (w1, w2) = if v41 { ("markov_head.embed.weight", "markov_head.head.weight") } else { ("markov_head.markov_w1.weight", "markov_head.markov_w2.weight") };
    let mut own = vec![
        ("main_proj".to_string(), t(&first, "main_proj.weight")),
        ("main_norm".to_string(), t(&first, "main_norm.weight")),
        ("markov_embed".to_string(), t(&last, w1)),
        ("markov_head".to_string(), t(&last, w2)),
        ("confidence".to_string(), t(&last, "confidence_head.proj.weight")),
        ("final_norm".to_string(), t(&last, "norm.weight")),
    ];
    if !v41 {
        own.extend(
            [("out_hc_fn", "hc_head_fn"), ("out_hc_base", "hc_head_base"), ("out_hc_scale", "hc_head_scale")].map(|(r, n)| (r.to_string(), t(&last, n))),
        );
    }
    (blocks, own)
}

/// DeepSeek-V4.1 (`deepseek_v41`, its text model `deepseek_v41_text`, a vision tower beside it): V4's decoder with V4.1's three mechanisms, each a
/// parameter of a kind V4 has. Its attention is CSA2 (`Comp` with no window bias and no per-head query norm): `compress_ratios` 0 (the window
/// alone), 1 or 2, every compressing layer reading the entries of the most recent kv source at or below it (`kv_source_layer_ids`) and the picks of
/// the most recent index source (`index_source_layer_ids`), the candidate source (`candidate_source_layer_id`) publishing blocks of
/// `candidate_block_size` entries, `candidate_topk_blocks` kept, which the index sources after it score inside (`CompShare`). Its residual is lagged
/// mHC (`StreamsP::lagged`, the head's collapse `Collapse::LastPre`: no hyper-head). On `engram_layer_ids` an Engram block (`NgramForm::Engram`)
/// comes before the layer's attention, its tables read by rows on the host (`TableAt::Host`). The MoE is V4's sqrt-softplus router (no hash layers;
/// `gate_temp` 1 alone). Not read: the DSpark draft layers (counted), the vision tower, the routers' image-token bias.
fn deepseek_v41(c: &ModelConfig) -> Result<Described> {
    let (mt, tc) = ("deepseek_v41", &c.text);
    // (the image token beside the vision tower's config: the tower is not read)
    top_keys(&c.top, mt, &["text_config", "vision_config", "quantization_config", "architectures", "tie_word_embeddings", "image_token_id"])?;
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, c.top.get("tie_word_embeddings").and_then(|v| v.as_bool()))?;
    let max_pos = k.opt_usize("max_position_embeddings")?;
    k.expect("hidden_act", &Value::from("silu"))?;
    k.expect("attention_bias", &Value::Bool(false))?;
    k.expect("scoring_func", &Value::from("sqrtsoftplus"))?;
    k.expect("topk_method", &Value::from("noaux_tc"))?;
    k.expect("num_key_value_heads", &Value::from(1))?;
    k.expect("n_shared_experts", &Value::from(1))?;
    k.expect("norm_topk_prob", &Value::Bool(true))?;
    // (the router's logits divided by the gate temperature before the score: as their factor 1 / it, the same at the release's 1)
    let temperature = match (k.opt_f64("gate_temperature")?, k.opt_f64("gate_temp")?) {
        (Some(a), Some(b)) if a != b => return err(format!("{mt}: gate_temperature {a} and gate_temp {b} differ")),
        (a, b) => a.or(b).unwrap_or(1.0),
    };
    if temperature <= 0.0 {
        return err(format!("{mt}: a gate temperature of {temperature}"));
    }
    // (the Engram tables' scale blocks: one a 32 values, which the scales' shapes say)
    k.expect("engram_block_size", &Value::from(32))?;
    k.expect("num_hash_layers", &Value::from(0))?;
    let q = c.top.get("quantization_config").or(k.raw("quantization_config"));
    // (the Engram tables' format, said in the quantization_config: FP8 with a power-of-two scale a block of 32 is what is read. Tables of MXFP4,
    // rows of half the width, are another reader's format and are refused by name, as is any `engram_` key of the block that is not one of these)
    if let Some(o) = q.and_then(Value::as_object) {
        for (key, v) in o.iter().filter(|(key, v)| key.starts_with("engram_") && !v.is_null()) {
            let ok = match key.as_str() {
                "engram_embed_quant" => *v == "fp8",
                "engram_embed_block_size" => *v == 32,
                "engram_embed_scale_dtype" => *v == "ue8m0",
                "engram_embed_layers" => {
                    let set = |x: Option<&Value>| x.and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect::<BTreeSet<u64>>());
                    set(Some(v)).is_some() && set(Some(v)) == set(tc.get("engram_layer_ids"))
                }
                _ => return err(format!("{mt}: quantization_config.{key} is not a key of the Engram tables' format that is read")),
            };
            if !ok {
                return err(format!(
                    "{mt}: quantization_config.{key} {v}: the Engram tables are read as FP8 with a power-of-two scale a block of 32, on engram_layer_ids"
                ));
            }
        }
    }
    let fp8_block = Fp8::parse(
        q.map(|v| {
            let mut o = v.as_object().cloned().unwrap_or_default();
            // (the experts' and the Engram tables' formats, said beside the dense matrices' FP8)
            o.retain(|key, _| !key.starts_with("engram_") && !matches!(key.as_str(), "expert_dtype" | "scale_fmt" | "activation_scheme"));
            Value::Object(o)
        })
        .as_ref(),
        mt,
    )?
    .map(|f| f.block);
    let fp8 = fp8_block.is_some();
    let fp4 = q.and_then(|v| v.get("expert_dtype")).or(k.raw("expert_dtype")).and_then(|v| v.as_str()) == Some("fp4");
    let (heads, hd, rd) = (k.usize("num_attention_heads")?, k.usize("head_dim")?, k.usize("qk_rope_head_dim")?);
    let (q_lora, o_lora, o_groups, window) =
        (k.usize("q_lora_rank")?, k.usize("o_lora_rank")?, k.usize("o_groups")?, k.opt_usize("sliding_window")?.unwrap_or(128));
    let (ih, idim, itop) = (k.usize("index_n_heads")?, k.usize("index_head_dim")?, k.usize("index_topk")?);
    let (ne, top_k) = (k.usize("n_routed_experts")?, k.usize("num_experts_per_tok")?);
    k.usize("moe_intermediate_size")?;
    // (no default for either: the family has no config class in transformers, vLLM reads both keys with none and stops on a config without them,
    // and another reader's class says 1.5 and 10. A config that leaves one out is refused, not guessed at)
    let limit = Some(k.f64("swiglu_limit")?).filter(|&l| l > 0.0).map(|l| l as f32);
    let scale = k.f64("routed_scaling_factor")? as f32;
    let streams = StreamsP {
        streams: k.usize("hc_mult")?,
        sinkhorn_iters: k.opt_usize("hc_sinkhorn_iters")?.unwrap_or(20),
        eps: k.opt_f64("hc_eps")?.unwrap_or(1e-6) as f32,
        norm_eps: eps,
        rounding: Rounding::Once,
        lagged: true,
        eps_outside: false,
        apart: None,
    };
    // (the release's RMSNorm: fp32, the weight times the normed value cast to bf16 once; Engram's gate normalises in fp32 and keeps it)
    let rn = Norm { rounding: Rounding::Once, ..Norm::rms(eps) };
    let mtp_layers = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(0);
    // (a list of counts: one that is not a list, or holds an entry that is not a count, is refused by name, never read as the entries that are)
    let list = |x: &str| -> Result<Vec<usize>> {
        let v = k.raw(x).ok_or_else(|| Error(format!("{mt}: no {x}")))?;
        let a = v.as_array().ok_or_else(|| Error(format!("{mt}: {x} = {v} is not a list")))?;
        a.iter().map(|e| e.as_u64().map(|n| n as usize).ok_or_else(|| Error(format!("{mt}: {x} = {v}: {e} is not a count")))).collect()
    };
    let ratios = list("compress_ratios")?;
    if ratios.len() < layers || ratios[..layers].iter().any(|r| *r > 2) {
        return err(format!("{mt}: compress_ratios {ratios:?} for {layers} layers: 0, 1 or 2 each"));
    }
    let (kv_src, idx_src) = (list("kv_source_layer_ids")?, list("index_source_layer_ids")?);
    let cand = k.raw("candidate_source_layer_id").and_then(|v| v.as_i64()).filter(|&c| c >= 0).map(|c| c as usize);
    let cand_shape = match cand {
        Some(_) => Some((k.usize("candidate_block_size")?, k.usize("candidate_topk_blocks")?)),
        None => None,
    };
    // (each compressing layer's sources: the most recent at or below it, which compresses by the same ratio. The layouts described are the release's: a
    // source of another ratio is refused (vLLM takes the most recent of any ratio), and so is an index source that keeps no entries of its own whose kv
    // source is no index source: its indexer keys are its entries' source's, which keeps none)
    let latest = |ids: &[usize], l: usize| ids.iter().copied().filter(|&s| s <= l).max();
    let source = |ids: &[usize], l: usize| latest(ids, l).filter(|&s| ratios[s] == ratios[l]);
    for l in (0..layers).filter(|&l| ratios[l] > 0) {
        for (key, ids) in [("kv_source_layer_ids", &kv_src), ("index_source_layer_ids", &idx_src)] {
            match latest(ids, l) {
                None => return err(format!("{mt}: layer {l} compresses by {}, and {key} {ids:?} has no layer at or below it", ratios[l])),
                Some(s) if ratios[s] != ratios[l] => {
                    return err(format!(
                        "{mt}: layer {l} compresses by {}, and its source in {key}, layer {s} (the most recent at or below it), by {}: a source of another ratio is not supported",
                        ratios[l], ratios[s]
                    ))
                }
                _ => {}
            }
        }
        if let Some(s) = latest(&kv_src, l).filter(|s| idx_src.contains(&l) && !kv_src.contains(&l) && !idx_src.contains(s)) {
            return err(format!(
                "{mt}: index source {l} takes its entries from kv source {s}, which is not in index_source_layer_ids and so keeps no indexer keys for them: not supported"
            ));
        }
        // (a candidate block is a span of positions of the candidate source's ratio: an index source of another ratio is not described)
        if let Some(c) = cand.filter(|&c| c < l && idx_src.contains(&l) && ratios[c] != ratios[l]) {
            return err(format!("{mt}: index source {l} compresses by {}, the candidate source {c} by {}", ratios[l], ratios[c]));
        }
    }
    let mut main = Rope::plain(k.opt_f64("rope_theta")?.unwrap_or(10_000.0), rd);
    main.style = RopeStyle::Interleaved;
    // (the compressing layers' YaRN: rope_scaling, else the rope_yarn_* keys, else the release's defaults: 16, 65,536, 32, 1)
    let mut comp_m = match k.raw("rope_scaling") {
        Some(Value::Object(o)) => o.clone(),
        _ => {
            let mut o = Map::new();
            o.insert("type".into(), Value::from("yarn"));
            for (key, own, dflt) in [
                ("factor", "rope_yarn_factor", 16.0),
                ("original_max_position_embeddings", "rope_yarn_original_max_position_embeddings", 65536.0),
                ("beta_fast", "rope_yarn_beta_fast", 32.0),
                ("beta_slow", "rope_yarn_beta_slow", 1.0),
            ] {
                let v = k.opt_f64(own)?.unwrap_or(dflt);
                o.insert(key.into(), if key == "original_max_position_embeddings" { Value::from(v as u64) } else { Value::from(v) });
            }
            o
        }
    };
    comp_m.insert("rope_theta".into(), Value::from(k.opt_f64("compress_rope_theta")?.unwrap_or(160_000.0)));
    if comp_m.contains_key("factor") && !comp_m.contains_key("attention_factor") {
        comp_m.insert("attention_factor".into(), Value::from(1.0));
    }
    let mut comp_rope = rope(&comp_m, rd, max_pos, &format!("{mt} rope_scaling"))?;
    comp_rope.style = RopeStyle::Interleaved;
    // Engram's layers, each a block before the layer's attention: its tables the next primes past engram_vocab_size, their rows engram_num_embeddings
    // (no engram_layer_ids: a model with no Engram layers; one that is there and is not a list of layers is refused, not read as none)
    let engram: Vec<usize> = match k.raw("engram_layer_ids") {
        None => Vec::new(),
        Some(_) => list("engram_layer_ids")?,
    };
    let engram_kind = |place: usize, layer: usize| -> Result<Ngram> {
        let (order, heads, head_dim) = (k.usize("engram_max_ngram_size")?, k.usize("engram_n_heads")?, k.usize("engram_head_dim")?);
        let (base, vocab) = (k.usize("engram_vocab_size")? as u64, k.usize("engram_compressed_vocab_size")?);
        // (sizes that are no model's: an order under 2 has no table, no heads or head width divides by zero, and past these the builder would keep finding
        // primes; the bounds are the other n-gram form's, above)
        let tables = order.saturating_sub(1).saturating_mul(heads);
        if order < 2 || order > 64 || heads == 0 || head_dim == 0 || vocab == 0 || base == 0 || base > 1 << 40 || tables.saturating_mul(place + 1) > 4096 {
            return err(format!(
                "{mt}: Engram of engram_max_ngram_size {order}, engram_n_heads {heads}, engram_head_dim {head_dim}, engram_vocab_size {base}, engram_compressed_vocab_size {vocab}: an order of 2 to 64, heads and widths above 0, a vocabulary up to 2^40 and at most 4096 tables"
            ));
        }
        let n = Ngram {
            order,
            heads,
            dim: (order - 1) * heads * head_dim,
            base,
            vocab,
            seed: 10007 * layer as u64,
            index: place,
            eos: k.usize("engram_pad_token_id")? as u32,
            streams: streams.streams,
            conv: 0,
            dilation: 1,
            norm: Norm::rms(eps),
            form: NgramForm::Engram,
            // (its tables read by rows on the host: the release's are 384M rows of 256 a layer, FP8 with a scale a run of 32, about 98 GB each)
            table: TableAt::Host,
        };
        let rows = list("engram_num_embeddings")?;
        let want = super::reference::ngram::tables(&n).0.iter().sum::<u64>();
        if rows.get(place).map(|&r| r as u64) != Some(want) {
            return err(format!("{mt}: engram_num_embeddings {rows:?}: Engram layer {layer}'s tables hold {want} rows"));
        }
        Ok(n)
    };
    let cv = &names::DEEPSEEK_V41;
    let mut scales = std::collections::BTreeMap::new();
    let q8 = ["q_a", "q_b", "kv", "o_a", "o_b", "idx_q_b", "shared_gate", "shared_up", "shared_down", "ngram", "main_proj"];
    let mark = |r: &[(String, Source)], scales: &mut std::collections::BTreeMap<String, String>| {
        for (_, src) in r.iter().filter(|(role, _)| if role.starts_with("experts_") { fp4 } else { fp8 && q8.contains(&role.as_str()) }) {
            for w in src.names() {
                scales.insert(w.clone(), w.replace(".weight", ".scale"));
            }
        }
    };
    let mlp = Mlp { act: Act::Silu, gated: true, bias: false, clamp: limit.map(Clamp::Gate), scales: None, norm: None, out_scale: false, conv: None };
    let (mut blocks, mut roles, mut attn_block) = (Vec::new(), Vec::new(), vec![0usize; layers]);
    // (the last layer's attention and feed-forward, of which the drafter's are made)
    let (mut comp_template, mut moe_template) = (None, None);
    for l in 0..layers {
        let p = cv.layer("", l);
        if let Some(place) = engram.iter().position(|&e| e == l) {
            let r = names::roles(part::ENGRAM, &p, 0, all);
            mark(&r, &mut scales);
            blocks.push(Block { norm_in: Norm::rms(eps), body: Body::Ngram(engram_kind(place, l)?), norm_out: None, residual: Residual::Add });
            roles.push(r);
        }
        attn_block[l] = blocks.len();
        let ratio = ratios[l];
        let (is_kv, is_idx) = (kv_src.contains(&l), idx_src.contains(&l));
        let mut r = names::roles(part::V4_ATTN, &p, 0, all);
        r.extend(names::roles(part::V4_KV_NORM, &p, 0, all));
        r.extend(names::roles(part::V4_SINKS, &p, 0, all));
        if ratio > 0 && is_kv {
            r.extend(names::roles(part::V41_COMP, &p, 0, |x| ratio > 1 || x != "comp_gate"));
        }
        if ratio > 0 && is_idx {
            r.extend(names::roles(part::V41_INDEXER, &p, 0, |x| is_kv || !x.starts_with("idx_k")));
        }
        r.extend(names::roles(part::HC_ATTN, &p, 0, all));
        mark(&r, &mut scales);
        let share = (ratio > 0).then(|| CompShare {
            entries: (!is_kv).then(|| attn_block[source(&kv_src, l).expect("checked above")]),
            picks: (!is_idx).then(|| attn_block[source(&idx_src, l).expect("checked above")]),
            candidates: cand.filter(|&c| is_idx && c < l).map(|c| attn_block[c]),
            publish: cand_shape.filter(|_| cand == Some(l)),
        });
        let comp = Comp {
            heads,
            head_dim: hd,
            q_lora,
            o_groups,
            o_lora,
            window,
            ratio,
            overlap: false,
            rope: if ratio > 0 { comp_rope.clone() } else { main.clone() },
            indexer: (ratio > 0).then_some(Indexer {
                heads: ih,
                head_dim: idim,
                top_k: itop,
                block: ratio,
                shared: false,
                form: IndexForm::Gated { key: Norm::rms(eps) },
                rope: 0,
                rope_style: None,
                q_in: None,
                pos_scale: false,
                rope_tail: false,
                key_eps_other: None,
            }),
            norm_eps: eps,
            ape: false,
            q_head_norm: false,
            share,
            gate: None,
            head_mix: 0,
            mix_whole: false,
            kept: false,
        };
        comp_template = Some(comp.clone());
        blocks.push(Block { norm_in: rn, body: Body::Mixer(Mixer::Compressed(comp)), norm_out: None, residual: Residual::Streams(streams) });
        roles.push(r);
        let mut r = names::roles(part::V4_MOE, &p, ne, |x| x != "hash");
        r.extend(names::roles(part::HC_FFN, &p, 0, all));
        mark(&r, &mut scales);
        let moe = Moe {
            router: Router {
                score: RouterScore::SqrtSoftplus,
                logit_scale: (1.0 / temperature) as f32,
                bias: true,
                groups: None,
                top_k,
                renorm: true,
                scale,
                hash: false,
                routers: 1,
                expert_scale: false,
                bias_on_logits: false,
                groups_zero: false,
                learned_scale: false,
                rounded: false,
                capacity: None,
            },
            experts: ne,
            expert: mlp,
            shared: Some(mlp),
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        };
        moe_template = Some(moe.clone());
        blocks.push(Block { norm_in: rn, body: Body::Ffn(Ffn::Moe(moe)), norm_out: None, residual: Residual::Streams(streams) });
        roles.push(r);
    }
    for x in ["rope_scaling", "rope_theta", "compress_rope_theta", "candidate_source_layer_id", "candidate_block_size", "candidate_topk_blocks", "expert_dtype"]
    {
        k.raw(x);
    }
    for x in [
        "engram_max_ngram_size",
        "engram_n_heads",
        "engram_head_dim",
        "engram_vocab_size",
        "engram_compressed_vocab_size",
        "engram_pad_token_id",
        "engram_num_embeddings",
    ] {
        k.raw(x);
    }
    // (the DSpark drafter: its layers the decoder's with the window alone, their experts its own count; its targets read before their layers and after an
    // Engram block there, as the release's inference/model.py says of its own: "the attention input of its target layers, not their output")
    let window_attn = Comp { ratio: 0, rope: main.clone(), indexer: None, share: None, ..comp_template.ok_or_else(|| Error(format!("{mt}: no layers")))? };
    let mut dmoe = moe_template.ok_or_else(|| Error(format!("{mt}: no layers")))?;
    dmoe.router.top_k = k.opt_usize("dspark_num_experts_per_tok")?.unwrap_or(top_k);
    dmoe.experts = k.opt_usize("dspark_n_routed_experts")?.unwrap_or(ne);
    let n_draft = k.opt_usize("n_mtp_layers")?.unwrap_or(mtp_layers);
    let draft = dspark_head(&k, n_draft, window_attn, dmoe, Residual::Streams(streams), rn, false)?;
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: streams.streams, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: rn,
        head: Head {
            tied,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::LastPre,
            rounding: Rounding::F32,
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: draft.into_iter().collect(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, cv, "", roles, mtp_layers)?;
    if let Some(h) = out.desc.mtp.first() {
        let experts = h.blocks.iter().find_map(|b| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some(m.experts) } else { None }).unwrap_or(0);
        let (blocks, own) = dspark_roles(h.blocks.len() / 2, experts, true);
        for r in blocks.iter().chain(std::iter::once(&own)) {
            mark(r, &mut scales);
        }
        out.mtp = vec![(blocks, own)];
    }
    out.scales = scales;
    out.fp8_block = fp8_block;
    out.shapes = v41_shapes(&out, k.usize("moe_intermediate_size")?);
    Ok(out)
}

/// Each tensor's shape in a DeepSeek-V4.1 description (its blocks', its drafter's), from the kinds' widths and the experts' `inter`: what a lowering sizes
/// its matrices by and what a random model of the config is made at.
fn v41_shapes(out: &Described, inter: usize) -> std::collections::BTreeMap<String, Vec<usize>> {
    let (d, v) = (out.desc.hidden, out.desc.vocab);
    let mut sh = std::collections::BTreeMap::new();
    let mut put = |b: &Block, r: &[(String, Source)]| {
        let n = match b.residual {
            Residual::Streams(s) => s.streams,
            _ => 1,
        };
        let hc = [("hc_fn", vec![(2 + n) * n, n * d]), ("hc_base", vec![(2 + n) * n]), ("hc_scale", vec![3])];
        let want: Vec<(&str, Vec<usize>)> = match &b.body {
            Body::Mixer(Mixer::Compressed(c)) => {
                let (q, hd, (ih, idim)) = (c.q_lora, c.head_dim, c.indexer.as_ref().map_or((0, 0), |x| (x.heads, x.head_dim)));
                vec![
                    ("norm_in", vec![d]),
                    ("q_a", vec![q, d]),
                    ("q_a_norm", vec![q]),
                    ("q_b", vec![c.heads * hd, q]),
                    ("kv", vec![hd, d]),
                    ("kv_norm", vec![hd]),
                    ("o_a", vec![c.o_groups * c.o_lora, c.heads * hd / c.o_groups.max(1)]),
                    ("o_b", vec![d, c.o_groups * c.o_lora]),
                    ("sinks", vec![c.heads]),
                    ("comp_kv", vec![hd, d]),
                    ("comp_gate", vec![hd, d]),
                    ("comp_norm", vec![hd]),
                    ("idx_q_b", vec![ih * idim, q]),
                    ("idx_weights", vec![ih, d]),
                    ("idx_k", vec![idim, hd]),
                    ("idx_k_norm", vec![idim]),
                ]
            }
            Body::Ffn(Ffn::Moe(m)) => vec![
                ("norm_in", vec![d]),
                ("router", vec![m.experts, d]),
                ("choice_bias", vec![m.experts]),
                ("experts_gate_up", vec![inter, d]),
                ("experts_down", vec![d, inter]),
                ("shared_gate", vec![inter, d]),
                ("shared_up", vec![inter, d]),
                ("shared_down", vec![d, inter]),
            ],
            Body::Ngram(g) => {
                let rows = super::reference::ngram::tables(g).0.iter().sum::<u64>() as usize;
                vec![
                    ("ngram", vec![rows, g.dim / ((g.order - 1) * g.heads)]),
                    ("kv", vec![(g.streams + 1) * d, g.dim]),
                    ("norm_in", vec![g.streams, d]),
                    ("norm_key", vec![g.streams, d]),
                ]
            }
            _ => Vec::new(),
        };
        shape_roles(&mut sh, r, &[want, hc.to_vec()].concat());
    };
    for (b, r) in out.desc.blocks.iter().zip(&out.blocks) {
        put(b, r);
    }
    if let (Some(h), Some((blocks, own))) = (out.desc.mtp.first(), out.mtp.first()) {
        for (b, r) in h.blocks.iter().zip(blocks) {
            put(b, r);
        }
        if let Some(ds) = &h.dspark {
            let own_shapes = [
                ("main_proj", vec![d, ds.targets.len() * d]),
                ("main_norm", vec![d]),
                ("markov_embed", vec![v, ds.markov_rank]),
                ("markov_head", vec![v, ds.markov_rank]),
                ("confidence", vec![1, d + ds.markov_rank]),
                ("final_norm", vec![d]),
            ];
            shape_roles(&mut sh, own, &own_shapes);
        }
    }
    for n in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        sh.insert(n.clone(), vec![v, d]);
    }
    sh.insert(out.final_norm.clone(), vec![d]);
    sh
}

/// Each of `want`'s roles' tensors at the shape the checkpoint stores it in, from the role's own shape: one tensor as it is; a matrix stored transposed
/// turned; tensors stacked by rows (or scalars joined) each an equal part of the rows; an expert's matrices each the shape given.
fn shape_sources(shapes: &mut BTreeMap<String, Vec<usize>>, r: &[(String, Source)], want: &[(&str, Vec<usize>)]) {
    for (role, s) in want {
        match r.iter().find(|(x, _)| x == role) {
            Some((_, Source::Tensor(n))) => {
                shapes.insert(n.clone(), s.clone());
            }
            Some((_, Source::Transposed(n))) => {
                shapes.insert(n.clone(), s.iter().rev().copied().collect());
            }
            Some((_, Source::Rows(v))) => {
                let mut part = s.clone();
                part[0] /= v.len().max(1);
                shapes.extend(v.iter().map(|n| (n.clone(), part.clone())));
            }
            Some((_, Source::Experts(e))) => shapes.extend(e.iter().flatten().map(|n| (n.clone(), s.clone()))),
            _ => {}
        }
    }
}

/// ERNIE 5.5 (`ernie5_5_moe`, `Ernie5_5_MoeForCausalLM`; text in, text out: no tower): DeepSeek-V4's decoder (residual streams, the compressed
/// attention with a window, grouped low-rank output) with layers of a second sort and parts of its own, each a parameter of a kind. `compress_ratios`
/// says each layer's attention: 128, the compressed attention (`Comp`: one key-value head of `head_dim`, the window of `sliding_window` tokens and every
/// closed window of 128 as one entry, sinks, no indexer; the YaRN rotary of `compress_rope_theta`); -2, a latent attention (`Mla` of the `hybrid_mla_*`
/// widths, the plain rotary of `rope_theta` in interleaved pairs, sinks) that reads its last `sliding_window` tokens and the `index_topk` tokens before
/// them its indexer keeps (a key a token, LayerNorm-ed with a bias, its own rotary in halves; DeepSeek-V3.2's form). Both gate their output by the
/// query latent (`GateFrom::Latent`) and mix their heads' outputs at a rank of a quarter of the heads (`head_mix`). The feed-forward is a dense SiTU
/// MLP on the first `first_k_dense_replace` layers and experts after them: `n_routed_experts` in a latent of `moe_latent_size` (a projection down, the
/// weighed sum normed, a projection up), two routers whose sigmoid scores add and a learned scale an expert, a shared expert on the full vector. The
/// residual streams' norm has its epsilon outside the root (`StreamsP::eps_outside`); the head's logits take the four-part correction
/// (`Head::correction`), a bf16 tensor between operations. A DSpark drafter of `dspark_target_layer_ids`' length is under `model.mtp.`: its layers the
/// compressed attention's window with the compressing layers' rotary, its targets read after their layers (`DSpark::after`); the executor runs the model
/// without it, and drafting with it is refused by name.
///
/// Read from SGLang's implementation (models/ernie55.py, configs/ernie55.py, models/ernie55_dspark.py, layers/attention/ernie55_backend.py), the one
/// reader of the family: the release ships no modeling code. Every key is read and held to what that reader computes; a key it does not read is held to
/// the released value, so that a release that changes one is stopped here. Nothing here is held to a run of the release: the CPU reference of each part
/// is its formula as that reader computes it, in f32 (the reader rounds to bf16 between operations in places the kinds do not say: the gate's sigmoid,
/// the heads' mix, the routers' weights).
///
/// `head_mix_whole` (no release has it: the reading of a GGUF file writes it, `gguf_arch`'s `ernie5_5` row) describes the file as llama.cpp's converter
/// writes it, which is not the release: each layer's heads' mix held as the one matrix I + V U^T the converter computed (`self_attn.vha_mix` [heads,
/// heads], `Comp::mix_whole`, `Mla::mix_whole`), which cannot be split back into U and V.
fn ernie5_5(tc: &Map<String, Value>) -> Result<Described> {
    let mt = "ernie5_5_moe";
    let k = Keys::new(tc, mt);
    let (d, layers, vocab, eps, tied) = common(&k, None)?;
    if tied {
        return err(format!("{mt}: tie_word_embeddings = true is not supported (the release has a head of its own)"));
    }
    k.opt_usize("max_position_embeddings")?;
    // (the settings the reader's config class asks for by value: configs/ernie55.py `_REQUIRED_CHECKPOINT_VALUES`)
    for (key, want) in [
        ("hidden_act", Value::from("situ")),
        ("latent_moe_use_norm", Value::Bool(true)),
        ("moe_split_feature_routing", Value::Bool(true)),
        ("multimax", Value::from("lm_head")),
        ("n_group", Value::from(1)),
        ("topk_group", Value::from(1)),
        ("routed_scaling_factor_learnable", Value::Bool(true)),
    ] {
        k.expect(key, &want)?;
    }
    // (the settings no reader reads: the release's values say the form its reader computes, each named for what it turns on where the name says so.
    // gated_linear_unit: the MLPs are gated pairs. use_qk_norm, qk_norm_type: the weightless RMS norm of each query head. use_gated_attn,
    // gated_attn_act, gated_attn_use_q_lora: the output gate, a sigmoid, from the query latent. use_vha_attention: the heads' mix.
    // add_full_attention_sink_bias: the latent layers' sinks. enable_hyper_connections: the residual streams. scoring_func, topk_method,
    // norm_topk_prob: sigmoid scores, a bias for the choice, the chosen scores divided by their sum. rope_interleave: pairs (2i, 2i + 1))
    for (key, want) in [
        ("attention_bias", Value::Bool(false)),
        ("use_bias", Value::Bool(false)),
        ("gated_linear_unit", Value::Bool(true)),
        ("num_key_value_heads", Value::from(1)),
        ("use_mla", Value::Bool(false)),
        ("experimental_attention_variant", Value::from("dsv4_hybrid")),
        ("hybrid_mla_attention", Value::from("mqa_dsa")),
        ("csa_dense_mode", Value::Bool(true)),
        ("mqa_split_kv_b_proj", Value::Bool(true)),
        ("use_attn_merger", Value::Bool(true)),
        ("use_fast_hadamard", Value::Bool(true)),
        ("use_qk_norm", Value::Bool(true)),
        ("qk_norm_type", Value::from("per_head")),
        ("use_gated_attn", Value::Bool(true)),
        ("gated_attn_act", Value::from("sigmoid")),
        ("gated_attn_use_q_lora", Value::Bool(true)),
        ("use_vha_attention", Value::Bool(true)),
        ("add_full_attention_sink_bias", Value::Bool(true)),
        ("enable_hyper_connections", Value::Bool(true)),
        ("scoring_func", Value::from("sigmoid")),
        ("topk_method", Value::from("noaux_tc")),
        ("norm_topk_prob", Value::Bool(true)),
        ("moe_group_experts", Value::Bool(false)),
        ("moe_shared_expert_gate", Value::Bool(false)),
        ("moe_layer_freq", Value::from(1)),
        ("n_shared_experts", Value::from(1)),
        ("rope_interleave", Value::Bool(true)),
        ("rope_type", Value::from("rope")),
        ("hca_rope_type", Value::from("yarn")),
        ("use_dense_mtp", Value::Bool(false)),
        ("mtp_shared_last_layer", Value::Bool(true)),
    ] {
        k.expect(key, &want)?;
    }
    // (how the experts' tokens travel between GPUs in the reader: no part of what a layer computes)
    k.str("moe_token_dispatcher_type")?;
    let (beta, linear) = (k.f64("activation_situ_beta")?, k.f64("activation_situ_linear_beta")?);
    if beta <= 0.0 || linear <= 0.0 {
        return err(format!("{mt}: activation_situ_beta = {beta}, activation_situ_linear_beta = {linear}: both divide, and are above 0"));
    }
    // the compressed attention: one key-value head whose keys are its values, the rotary on the trailing channels of a head
    let (heads, hd, rd) = (k.usize("num_attention_heads")?, k.usize("head_dim")?, k.usize("qk_rope_head_dim")?);
    let (q_lora, o_lora, o_groups) = (k.usize("q_lora_rank")?, k.usize("o_lora_rank")?, k.usize("o_groups")?);
    let window = k.opt_usize("sliding_window")?.unwrap_or(128);
    for (key, want, why) in [
        ("qk_nope_head_dim", hd.saturating_sub(rd), "head_dim less qk_rope_head_dim: the channels of a head the rotary leaves"),
        ("v_head_dim", hd, "head_dim: the keys are the values"),
        ("kv_lora_rank", hd, "head_dim: the one key-value head's width"),
        ("qk_pos_emb_head_dim", rd, "qk_rope_head_dim: the channels the rotary turns"),
    ] {
        match k.opt_usize(key)? {
            Some(v) if v != want => return err(format!("{mt}: {key} = {v} is not supported (only {want}, {why})")),
            _ => {}
        }
    }
    if rd > hd || rd % 2 != 0 || o_groups == 0 || heads % o_groups != 0 {
        return err(format!("{mt}: {heads} heads of {hd} with a rotary of {rd} channels in {o_groups} output groups"));
    }
    // the rotaries: the latent layers' plain one, the compressing layers' YaRN (the frequencies stretched, no factor on cos and sin: DeepSeek-V4's)
    let theta = k.opt_f64("rope_theta")?.unwrap_or(10_000.0);
    if k.opt_f64("rotary_base")?.is_some_and(|b| b != theta) {
        return err(format!("{mt}: rotary_base is not rope_theta ({theta}): one rotary's base under two names"));
    }
    if k.opt_f64("rotary_percent")?.is_some_and(|p| p != 1.0) {
        return err(format!("{mt}: rotary_percent is not supported (only 1.0)"));
    }
    let mut comp_m = match k.raw("rope_scaling") {
        Some(Value::Object(o)) => o.clone(),
        _ => return err(format!("{mt}: no rope_scaling (the compressing layers' YaRN)")),
    };
    let ty = comp_m.get("rope_type").or(comp_m.get("type")).and_then(Value::as_str).unwrap_or("default").to_string();
    if ty != "yarn" {
        return err(format!("{mt}: rope_scaling of type {ty} is not supported (only yarn)"));
    }
    // (no default: the family's reader reads `compress_rope_theta` and `first_k_dense_replace` with none and stops on a config without them)
    comp_m.insert("rope_theta".into(), Value::from(k.f64("compress_rope_theta")?));
    comp_m.entry("attention_factor").or_insert(Value::from(1.0));
    let mut comp_rope = rope(&comp_m, rd, k.opt_usize("max_position_embeddings")?, &format!("{mt} rope_scaling"))?;
    comp_rope.style = RopeStyle::Interleaved;
    // the latent attention and its indexer
    let (mh, mnope, mrd, mvd) = (
        k.usize("hybrid_mla_num_attention_heads")?,
        k.usize("hybrid_mla_qk_nope_head_dim")?,
        k.usize("hybrid_mla_qk_rope_head_dim")?,
        k.usize("hybrid_mla_v_head_dim")?,
    );
    let (mq, mkv) = (k.usize("hybrid_mla_q_lora_rank")?, k.usize("hybrid_mla_kv_lora_rank")?);
    // (a latent attention's keys and values are a head's each, made from the one shared latent: the count of them is the heads')
    if k.opt_usize("hybrid_mla_num_key_value_heads")?.is_some_and(|v| v != mh) {
        return err(format!("{mt}: hybrid_mla_num_key_value_heads is not supported (only hybrid_mla_num_attention_heads, {mh})"));
    }
    let (ih, idim, itop) = (k.usize("index_n_heads")?, k.usize("index_head_dim")?, k.usize("index_topk")?);
    // (the indexer turns the first channels of its heads by the latent attention's rotary: as many as that turns)
    if mrd % 2 != 0 || mrd > idim || mh == 0 || mvd == 0 || itop == 0 || mq == 0 || mkv == 0 || mnope + mrd == 0 || ih == 0 {
        return err(format!("{mt}: a latent attention of {mh} heads ({mnope} + {mrd}, values of {mvd}) with an indexer of {ih} heads of {idim}"));
    }
    // each layer's sort
    let ratios: Vec<i64> = match k.raw("compress_ratios") {
        Some(Value::Array(a)) => a.iter().map(|x| x.as_i64().unwrap_or(i64::MIN)).collect(),
        _ => return err(format!("{mt}: no compress_ratios (each layer's attention: 128 or -2)")),
    };
    // (the reader's class has one draft layer where the key is absent, and its ratio after the layers'; the release has none)
    let nextn = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(1);
    if nextn != 0 {
        return err(format!("{mt}: num_nextn_predict_layers = {nextn} is not supported (only 0: a draft layer after the model's is not read)"));
    }
    if ratios.len() != layers {
        return err(format!("{mt}: {} compress_ratios for {layers} layers", ratios.len()));
    }
    if let Some((l, r)) = ratios.iter().enumerate().find(|(_, &r)| r != 128 && r != -2) {
        return err(format!("{mt}: layer {l} has compress ratio {r} (only 128, the compressed attention, and -2, the latent one)"));
    }
    let latent_layers = ratios.iter().filter(|&&r| r == -2).count();
    // the residual streams
    let (hc, hc_iters, hc_eps) = (k.usize("hc_mult")?, k.usize("hc_sinkhorn_iters")?, k.f64("hc_eps")?);
    if hc == 0 || hc_iters == 0 || hc_eps <= 0.0 {
        return err(format!("{mt}: {hc} residual streams, {hc_iters} Sinkhorn passes, hc_eps {hc_eps}"));
    }
    // the feed-forward
    let dense = k.usize("first_k_dense_replace")?.min(layers);
    let (inter, moe_inter, latent) = (k.usize("intermediate_size")?, k.usize("moe_intermediate_size")?, k.usize("moe_latent_size")?);
    let (ne, top_k) = (k.usize("n_routed_experts")?, k.usize("num_experts_per_tok")?);
    // (the routed weights' factor where it is not learned; the release learns one an expert, `gate.routed_scaling_factor_param`, and its reader does not read this)
    k.opt_f64("routed_scaling_factor")?;
    if top_k == 0 || top_k > ne || inter == 0 || moe_inter == 0 || latent == 0 {
        return err(format!("{mt}: {top_k} of {ne} experts a token, of {moe_inter} in a latent of {latent}; a dense MLP of {inter}"));
    }
    // the drafter
    let targets: Vec<usize> = match k.raw("dspark_target_layer_ids") {
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect(),
        Some(v) => return err(format!("{mt}: dspark_target_layer_ids {v}: a list of layers")),
        None => Vec::new(),
    };
    let draft = (k.opt_usize("dspark_block_size")?, k.opt_usize("dspark_markov_rank")?, k.opt_usize("dspark_noise_token_id")?);
    if let Some(l) = targets.iter().find(|&&l| l >= layers) {
        return err(format!("{mt}: dspark_target_layer_ids names layer {l} of {layers}"));
    }
    if !targets.is_empty() && !matches!(draft, (Some(b), Some(r), Some(_)) if b > 0 && r > 0) {
        return err(format!("{mt}: a DSpark drafter without its dspark_block_size, dspark_markov_rank (its Markov head) or dspark_noise_token_id"));
    }
    // (the heads' mix has a rank of a quarter of the heads, as the reader makes it; its indexer keeps more tokens than the window it does not pick among)
    if heads % 4 != 0 || mh % 4 != 0 {
        return err(format!("{mt}: {heads} and {mh} heads, where the heads' mix has a rank of a quarter of them"));
    }
    if latent_layers > 0 && itop <= window {
        return err(format!(
            "{mt}: index_topk = {itop} is not above sliding_window ({window}): a latent layer reads its window and the tokens before it its indexer keeps"
        ));
    }
    // (the heads' mix held whole, `Comp::mix_whole`: a key the release's config does not have, which the reading of a GGUF file writes, whose converter
    // stores I + V U^T as one matrix a layer; that matrix is then the tensor read, `self_attn.vha_mix`, not the release's U and V)
    let whole = k.bool("head_mix_whole", false)?;
    let cv = &names::ERNIE;
    let norm = Norm::rms(eps);
    let gate = Some(OutGate { act: Act::Sigmoid, from: GateFrom::Latent, norm: None });
    let streams = StreamsP {
        streams: hc,
        sinkhorn_iters: hc_iters,
        eps: hc_eps as f32,
        norm_eps: eps,
        rounding: Rounding::Once,
        lagged: false,
        eps_outside: true,
        apart: None,
    };
    let residual = Residual::Streams(streams);
    let comp = Comp {
        heads,
        head_dim: hd,
        q_lora,
        o_groups,
        o_lora,
        window,
        ratio: 128,
        overlap: false,
        rope: comp_rope.clone(),
        indexer: None,
        norm_eps: eps,
        ape: true,
        q_head_norm: true,
        share: None,
        gate,
        head_mix: heads / 4,
        mix_whole: whole,
        kept: false,
    };
    let main_rope = Rope { style: RopeStyle::Interleaved, ..Rope::plain(theta, mrd) };
    let mla = Mla {
        heads: mh,
        q_lora: Some(mq),
        kv_lora: mkv,
        nope: mnope,
        rope_dim: mrd,
        v_dim: mvd,
        rope: (mrd > 0).then(|| main_rope.clone()),
        q_norm: norm,
        kv_norm: norm,
        gate,
        scale: ((mnope + mrd) as f32).powf(-0.5),
        absorbed: true,
        indexer: Some(Indexer {
            heads: ih,
            head_dim: idim,
            top_k: itop,
            block: 1,
            shared: false,
            form: IndexForm::LAYER_KEYS,
            rope: mrd,
            rope_style: Some(RopeStyle::Half),
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
        }),
        head_mix: mh / 4,
        mix_whole: whole,
        sinks: true,
        window: Some(window),
        pos_scale: false,
        kv_from: None,
        rope_learned: false,
        q_raw: false,
        lora_scales: None,
        k_rope_norm: None,
        kept: false,
    };
    let situ = Mlp {
        act: Act::Situ { beta: beta as f32, linear: linear as f32 },
        gated: true,
        bias: false,
        clamp: None,
        scales: None,
        norm: None,
        out_scale: false,
        conv: None,
    };
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: None,
            top_k,
            renorm: true,
            scale: 1.0,
            hash: false,
            routers: 2,
            expert_scale: true,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: situ,
        shared: Some(situ),
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: Some(Latent { dim: latent, norm_in: None, expert_norm: None, norm_out: Some(norm) }),
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    // each block's roles, and every tensor's shape as the checkpoint stores it
    let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let hc_shapes = [("hc_fn", vec![(2 + hc) * hc, hc * d]), ("hc_base", vec![(2 + hc) * hc]), ("hc_scale", vec![3])];
    let comp_shapes = |ratio: usize| {
        let mut v = vec![
            ("norm_in", vec![d]),
            ("q_a", vec![q_lora, d]),
            ("q_a_norm", vec![q_lora]),
            ("q_b", vec![heads * hd, q_lora]),
            ("kv", vec![hd, d]),
            ("kv_norm", vec![hd]),
            ("o_a", vec![o_groups * o_lora, heads * hd / o_groups]),
            ("o_b", vec![d, o_groups * o_lora]),
            ("g", vec![o_groups * o_lora, q_lora]),
            ("mix_u", vec![heads, heads / 4]),
            ("mix_v", vec![heads, heads / 4]),
            ("mix", vec![heads, heads]),
            ("sinks", vec![heads]),
        ];
        if ratio > 0 {
            v.extend([("comp_kv", vec![hd, d]), ("comp_gate", vec![hd, d]), ("comp_ape", vec![ratio, hd]), ("comp_norm", vec![hd])]);
        }
        v
    };
    let mla_shapes = [
        ("norm_in", vec![d]),
        ("q_a", vec![mq, d]),
        ("q_a_norm", vec![mq]),
        ("q_b", vec![mh * (mnope + mrd), mq]),
        ("kv_a", vec![mkv + mrd, d]),
        ("kv_a_norm", vec![mkv]),
        ("kv_b", vec![mh * (mnope + mvd), mkv]),
        ("o", vec![d, mh * mvd]),
        ("g", vec![mh * mvd, mq]),
        ("mix_u", vec![mh, mh / 4]),
        ("mix_v", vec![mh, mh / 4]),
        ("mix", vec![mh, mh]),
        ("sinks", vec![mh]),
        ("indexer_wq_b", vec![ih * idim, mq]),
        ("indexer_wk", vec![idim, d]),
        ("indexer_k_norm", vec![idim]),
        ("indexer_k_norm_bias", vec![idim]),
        ("indexer_weights", vec![ih, d]),
    ];
    let moe_shapes = [
        ("norm_in", vec![d]),
        ("router", vec![2 * ne, d]),
        ("choice_bias", vec![ne]),
        ("expert_scale", vec![ne]),
        ("latent_down", vec![latent, d]),
        ("latent_up", vec![d, latent]),
        ("latent_norm_out", vec![latent]),
        ("shared_gate", vec![moe_inter, d]),
        ("shared_up", vec![moe_inter, d]),
        ("shared_down", vec![d, moe_inter]),
        ("experts_gate_up", vec![moe_inter, latent]),
        ("experts_down", vec![latent, moe_inter]),
    ];
    let mlp_shapes = [("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter])];
    // (a layer's attention block at `at`: the compressed attention of `ratio`, a compressor where it compresses)
    // (a mix held whole: its one matrix in place of U and V)
    let held = |r: &mut Vec<(String, Source)>, at: &str| {
        if whole {
            r.retain(|(role, _)| role != "mix_u" && role != "mix_v");
            r.push(("mix".into(), Source::Tensor(format!("{at}.self_attn.vha_mix"))));
        }
    };
    let comp_roles = |at: &str, ratio: usize, shapes: &mut BTreeMap<String, Vec<usize>>| {
        let mut r = names::roles(part::ERNIE_COMP_ATTN, at, 0, all);
        held(&mut r, at);
        if ratio > 0 {
            r.extend(names::roles(part::ERNIE_COMP, at, 0, all));
        }
        r.extend(names::roles(part::ERNIE_HC_ATTN, at, 0, all));
        shape_sources(shapes, &r, &[comp_shapes(ratio), hc_shapes.to_vec()].concat());
        r
    };
    let moe_roles = |at: &str, shapes: &mut BTreeMap<String, Vec<usize>>| {
        let mut r = names::roles(part::ERNIE_MOE, at, ne, all);
        r.extend(names::roles(part::ERNIE_HC_FFN, at, 0, all));
        shape_sources(shapes, &r, &[moe_shapes.to_vec(), hc_shapes.to_vec()].concat());
        r
    };
    let block = |body: Body| Block { norm_in: norm, body, norm_out: None, residual: residual.clone() };
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    for (l, &ratio) in ratios.iter().enumerate() {
        let p = cv.layer("model.", l);
        if ratio == -2 {
            let mut r = names::roles(part::ERNIE_MLA, &p, 0, all);
            held(&mut r, &p);
            r.extend(names::roles(part::ERNIE_HC_ATTN, &p, 0, all));
            shape_sources(&mut shapes, &r, &[mla_shapes.to_vec(), hc_shapes.to_vec()].concat());
            blocks.push(block(Body::Mixer(Mixer::Mla(mla.clone()))));
            roles.push(r);
        } else {
            blocks.push(block(Body::Mixer(Mixer::Compressed(comp.clone()))));
            roles.push(comp_roles(&p, 128, &mut shapes));
        }
        if l < dense {
            let mut r = names::roles(part::NORM_POST, &p, 0, all);
            r.extend(names::roles(part::MLP_BODY, &p, 0, all));
            r.extend(names::roles(part::ERNIE_HC_FFN, &p, 0, all));
            shape_sources(&mut shapes, &r, &[mlp_shapes.to_vec(), hc_shapes.to_vec()].concat());
            blocks.push(block(Body::Ffn(Ffn::Mlp(situ))));
            roles.push(r);
        } else {
            blocks.push(block(Body::Ffn(Ffn::Moe(moe.clone()))));
            roles.push(moe_roles(&p, &mut shapes));
        }
    }
    // the drafter: a stage a target layer, each the compressed attention's window (with the compressing layers' rotary) and the experts
    let stage = Comp { ratio: 0, ..comp.clone() };
    let draft = if targets.is_empty() { None } else { dspark_head(&k, targets.len(), stage, moe.clone(), residual.clone(), norm, true)? };
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: hc, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: norm,
        head: Head {
            tied,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::Weighted { eps: hc_eps as f32, norm_eps: eps },
            rounding: Rounding::Twice,
            correction: true,
            vocab_scale: None,
            masked: None,
        },
        mtp: draft.into_iter().collect(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, cv, "model.", roles, 0)?;
    let head_shapes = [("out_hc_fn", vec![hc, hc * d]), ("out_hc_base", vec![hc]), ("out_hc_scale", vec![1])];
    shape_sources(&mut shapes, &out.extra, &[head_shapes.to_vec(), vec![("logit_ranges", vec![4]), ("logit_ts", vec![4])]].concat());
    for n in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        shapes.insert(n.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(ds) = out.desc.mtp.first().and_then(|h| h.dspark.as_ref()) {
        let mut stages = Vec::new();
        for i in 0..ds.targets.len() {
            let p = format!("model.mtp.{i}");
            stages.push(comp_roles(&p, 0, &mut shapes));
            stages.push(moe_roles(&p, &mut shapes));
        }
        let own = names::roles(part::ERNIE_DRAFT, "model.mtp", 0, all);
        let own_shapes = [
            ("main_proj", vec![d, ds.targets.len() * d]),
            ("main_norm", vec![d]),
            ("markov_embed", vec![vocab, ds.markov_rank]),
            ("markov_head", vec![vocab, ds.markov_rank]),
            ("confidence", vec![1, d + ds.markov_rank]),
            ("final_norm", vec![d]),
        ];
        shape_sources(&mut shapes, &own, &[own_shapes.to_vec(), head_shapes.to_vec()].concat());
        out.mtp = vec![(stages, own)];
    }
    out.shapes = shapes;
    Ok(out)
}

/// Hy4 Flash's latent attention of one sort of layer: `heads` heads of `nope` + `rd` and values of `vd` (`w`) from the latents `q_lora` and `kv_lora`
/// (`lora`), each latent RMS-normed, the rotary on a head's trailing `rd` channels in interleaved pairs, the score's scale (nope + rd)^-0.5, a sink a
/// head, each channel of the heads' outputs times the sigmoid of a product of the block's input (`self_attn.linear_gate`). A sliding layer's has the
/// `window` and no indexer; a layer with the indexer no window.
///
/// The sink is `Mla::sinks` as it stands: the readers hand the fp32 `learnable_sink_param` to their sparse kernel, which multiplies a head's output by
/// exp(lse) / (exp(lse) + exp(sink)), lse over the scaled scores (vLLM models/hy_v4/nvidia/flashmla_sparse.py): one more logit in the softmax, the value
/// as it is, which weighs nothing. The window is `Mla::window` with no indexer: both readers give a sliding layer's query the tokens
/// p - sliding_window + 1 ..= p that are in the sequence, itself the last (vLLM models/hy_v4_flash/nvidia/swa.py `window_indices`, SGLang's
/// `window_indices` kernel), and `window_size` is held to [sliding_window - 1, 0].
fn hy4_mla(w: (usize, usize, usize, usize), lora: (usize, usize), rope: Rope, eps: f32, window: Option<usize>, indexer: Option<Indexer>) -> Mla {
    let (heads, nope, rd, vd) = w;
    Mla {
        heads,
        q_lora: Some(lora.0),
        kv_lora: lora.1,
        nope,
        rope_dim: rd,
        v_dim: vd,
        rope: Some(Rope { style: RopeStyle::Interleaved, ..rope }),
        q_norm: Norm::rms(eps),
        kv_norm: Norm::rms(eps),
        gate: Some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: None }),
        scale: ((nope + rd) as f32).powf(-0.5),
        absorbed: true,
        indexer,
        head_mix: 0,
        mix_whole: false,
        sinks: true,
        window,
        pos_scale: false,
        kv_from: None,
        rope_learned: false,
        q_raw: false,
        lora_scales: None,
        k_rope_norm: None,
        kept: false,
    }
}

/// The epsilon of the norms in Hy4 Flash's n-gram memory's gate (a stream's, a key's): the readers' `nn.RMSNorm` with no eps on bf16 values, which is
/// bf16's machine epsilon, 2^-7 (SGLang names it: `torch.finfo(torch.bfloat16).eps`).
const HY4_GATE_EPS: f32 = 0.0078125;

/// The names a config gives a layer of latent attention with the indexer (`layer_types`, and the per-sort `rope_parameters`): transformers' own, and the
/// three the family's readers fold into it.
const HY4_SPARSE: &[&str] = &["deepseek_sparse_attention", "indexed_attention", "sparse_attention", "sparse"];

/// Hy4 Flash (`hy_v4_flash`, `HYV4FlashForConditionalGeneration`): a decoder of latent attention on residual streams that do not mix. `layer_types` says
/// each layer's attention. `deepseek_sparse_attention`: the latent attention (`Mla`: `num_attention_heads` heads of `qk_nope_head_dim` +
/// `qk_rope_head_dim` and values of `v_head_dim`, latents of `q_lora_rank` and `kv_lora_rank`) over the tokens its compressed indexer picks
/// (`IndexForm::Grouped`: groups of `compressed_indexer_compress_ratio` tokens, the best `compressed_indexer_group_topk` - 1 closed groups and the
/// query's own, `index_topk` tokens at most). `sliding_attention`: the same attention with the `swa_*` heads and widths over the last `sliding_window`
/// tokens (`Mla::window`), no indexer. Both (`hy4_mla`): the rotary of their sort (`rope_parameters` by layer type: plain, in interleaved pairs, its
/// angles by three axes for the tower's tokens), a sink a head, the heads' output times the sigmoid of a product of the block's input, and with
/// `sandwich_norm` an RMS norm of each block's output before the residual. The feed-forward is a dense SiLU MLP or, where `mlp_layer_types` says
/// sparse, `n_routed_experts` experts in a latent of `routed_expert_hidden_size` (a projection down and one up, no norm between; the router and the
/// shared expert on the full vector; sigmoid scores, a bias for the choice, the chosen scores over their sum times `routed_scaling_factor`; the routed
/// experts' SwiGLU held to `swiglu_limit`, the gate before its activation). The residual is `hc_mult` streams (`StreamsP::apart`, the magnitude
/// `hc_magnitude`, each result rounded once): each block reads their weighed sum and each stream adds its own weight of the output; a hyper-head
/// (`Collapse::Weighted`) joins them for the final norm, and the logits are fp32 (`enable_lm_head_fp32`). On the layers of `engram_layer_ids`
/// (numbered from 1: the checkpoint's layer one less, where its tensors are) the n-gram memory (`NgramForm::EngramNormed`) adds to the streams before
/// the layer's attention, a block of its own; its tables are read by rows on the host.
///
/// Two parts of the checkpoint are left, by name (`names::HUNYUAN`'s `unread`), and the text model runs without either. The drafter
/// (`model.dfly_layers.`, the top level's `dfly_*` keys): a block of mask tokens after the last token drafted in one pass by `dfly_num_hidden_layers`
/// layers of one residual that read the model's own keys at `dfly_target_kv_layers` with its picks at `dfly_target_index_layer`. Its keys are read and
/// held to the readers' form, so that a release that changes one is stopped here; its tensors are not read and drafting is not described. The vision
/// tower and its adapter (`vit.`, `vision_config`): not read.
///
/// Read from the family's two readers, vLLM (models/hy_v4_flash, over models/hy_v4) and SGLang (models/hunyuan_v4_flash.py, configs/hy_v4_flash.py):
/// the release ships no modeling code, and transformers and llama.cpp read Hy4 without Flash's parts. Every key is read. A key a reader reads is held
/// to what the readers compute; a key neither reads is held to the released value; a key of the training alone (an initial value, a loss's weight) is
/// read and not held. Nothing here is held to a run of the release: the CPU reference of each part is its formula as the readers compute it, in f32
/// but for the streams (rounded once, where the readers cast their fp32 results). The readers round to bf16 in places the kinds do not say: each
/// product's output and each norm's, the gate's sigmoid, the n-gram memory's normed rows, keys and gate, and the indexer's keys and queries, which
/// they also turn by a Hadamard transform and quantize to FP8 before scoring.
///
/// Hy4's first release (`hy_v4`, `HYV4ForCausalLM`, and under its vision-language wrapper `hy_v4_vl`: tencent/Hy4-preview) is this builder's too, read
/// as transformers' models/hy_v4 reads it: Flash's layers without the sliding layers, the n-gram memory, the experts' latent and the norms after a
/// block (a config that sets a key of Flash's own is refused by that key), and with another indexer, a key a token (`IndexForm::Gated`:
/// `self_attn.indexer`, `index_n_heads` heads of `index_head_dim`, the best `index_topk` tokens kept): the key normed by a LayerNorm with a bias, the
/// queries from the query latent, each head's and each key's TRAILING `qk_rope_head_dim` channels turned in interleaved pairs (`Indexer::rope_tail`).
/// A layer whose `indexer_types` entry is "shared" holds no indexer and takes the picks of the last "full" layer before it (unsaid: layer 0 and
/// every fourth layer from layer 1 are full, the class's default). The readers differ on the key norm's epsilon, transformers' `rms_norm_eps` and
/// vLLM's 1e-6: the kind holds transformers', and where the config's is not 1e-6 it names the other (`Indexer::key_eps_other`), so that the CPU
/// reference refuses a position past those where every key is kept. The draft layer (`model.mtp_layers.`, whatever `num_nextn_predict_layers`
/// says) is left by name: it holds the same indexer and no reader of the family runs it. The lowering of the latent attention on streams that do
/// not mix runs the model (`lower::latent_streams`: the indexer's rotary at its trailing channels, the shared layers' picks lent), within the positions
/// where its indexer keeps every key where the epsilons differ (`lower::whole_within`).
fn hy4_flash(c: &ModelConfig) -> Result<Described> {
    let preview = c.model_type != "hy_v4_flash" && c.text_type != "hy_v4_flash";
    let (mt, tc) = (if preview { "hy_v4" } else { "hy_v4_flash" }, &c.text);
    let k = Keys::new(tc, mt);
    // (the drafter's keys are the top level's, which is the text model's own where the config is not nested)
    let top = Keys::new(&c.top, mt);
    let dk = if c.nested { &top } else { &k };
    if c.nested {
        // (the tower and its processor's settings: not read)
        for key in ["text_config", "vision_config", "processor_class", "spatial_merge_size", "language_model_only"] {
            top.raw(key);
        }
    }
    let (d, layers, vocab) = (k.usize("hidden_size")?, k.usize("num_hidden_layers")?, k.usize("vocab_size")?);
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5);
    let max_pos = k.opt_usize("max_position_embeddings")?;
    let tied = k.bool("tie_word_embeddings", false)?;
    if d == 0 || layers == 0 || vocab == 0 || eps <= 0.0 {
        return err(format!("{mt}: {layers} layers of {d} over a vocabulary of {vocab}, rms_norm_eps {eps}"));
    }
    if preview {
        // (Hy4 Flash's own keys, which transformers' `hy_v4` class does not read: a config that sets one is another model than its reader runs)
        let flash = |key: &str| {
            ["compressed_indexer_", "engram_", "swa_", "dfly_"].iter().any(|p| key.starts_with(p))
                || ["use_compressed_indexer", "sliding_window", "window_size", "sandwich_norm", "dsa_skip_attn_post_norm", "routed_expert_hidden_size"]
                    .contains(&key)
        };
        if let Some((key, _)) = tc.iter().find(|(key, v)| flash(key) && !v.is_null()) {
            return err(format!("{mt}: {key}, a key of Hy4 Flash's that the reader of `hy_v4` does not read"));
        }
        // (the class sets these from the other keys whatever the config says: the key heads, a query head's width, the turned channels; a loss's weight)
        for key in ["num_key_value_heads", "qk_head_dim", "head_dim", "mtp_loss_factor"] {
            k.raw(key);
        }
    }
    // (the settings the readers ask for by value, or compute one form of: models/hy_v4_flash/configs.py `validate_flash_config`, nvidia/attention.py,
    // configs/hy_v4_flash.py `_validate`. gate_lora_rank, o_lora_rank, gate_groups, o_groups: the gate and the output are one product each. full_nope:
    // the rotary turns its channels. qk_norm: the query and key-value latents are normed)
    for (key, want) in [
        ("hidden_act", Value::from("silu")),
        ("gated_mla", Value::Bool(true)),
        ("gating_type", Value::from("elementwise")),
        ("learnable_sink", Value::Bool(true)),
        ("enable_ihc", Value::Bool(true)),
        ("use_compressed_indexer", Value::Bool(true)),
        ("compressed_indexer_skip_fine_select", Value::Bool(true)),
        ("compressed_indexer_reuse_fine_indexer", Value::Bool(false)),
        ("compressed_indexer_key_pooling", Value::from("gated")),
        ("compressed_indexer_head_dim", Value::from(128)),
        ("index_head_dim", Value::from(128)),
        ("gate_lora_rank", Value::Null),
        ("o_lora_rank", Value::Null),
        ("gate_groups", Value::from(1)),
        ("o_groups", Value::from(1)),
        ("full_nope", Value::Bool(false)),
        ("qk_norm", Value::Bool(true)),
    ] {
        k.expect(key, &want)?;
    }
    // (the settings no reader reads: the release's values say the form its readers compute. use_mla, use_dsa: the latent attention, its indexer.
    // n_group, topk_group, moe_router_use_sigmoid, moe_router_enable_expert_bias: one group of all the experts, sigmoid scores, the bias for the choice.
    // The rest name how a reader's kernels run, or what its server returns)
    for (key, want) in [
        ("attention_bias", Value::Bool(false)),
        ("use_mla", Value::Bool(true)),
        ("use_dsa", Value::Bool(true)),
        ("gate_lora_op", Value::from("none")),
        ("o_lora_op", Value::from("none")),
        ("n_group", Value::from(1)),
        ("topk_group", Value::from(1)),
        ("moe_router_use_sigmoid", Value::Bool(true)),
        ("moe_router_enable_expert_bias", Value::Bool(true)),
        ("ihc_kernel_backend", Value::from("naive")),
        ("compressed_indexer_stage2_query_block_size", Value::from(8192)),
        ("compressed_indexer_teacher_pooling_type", Value::from("max")),
        ("compressed_indexer_triton_pooling_min_groups", Value::from(1)),
        ("compressed_indexer_use_triton_pooling", Value::Bool(true)),
        ("engram_isolate_fffd_namespace", Value::Bool(false)),
        ("engram_tokenizer_name_or_path", Value::Null),
        ("engram_vocab_map_path", Value::Null),
        ("bitwise_backward_align", Value::Bool(true)),
        ("fast_op_fp32_linear_gemm", Value::Bool(true)),
        ("return_bos_score", Value::Bool(true)),
        ("return_max_logit", Value::Bool(true)),
        ("use_grouped_mm", Value::Bool(false)),
    ] {
        // (Hy4's first release says bitwise_backward_align false, a key no reader of it reads)
        if preview && key == "bitwise_backward_align" {
            k.raw(key);
            continue;
        }
        k.expect(key, &want)?;
    }
    // (the training's alone: a loss's weight, the sinks' and the tables' initial values; a key the readers drop before they read the rest)
    k.opt_f64("moe_aux_loss_coeff")?;
    k.opt_f64("learnable_sink_init")?;
    k.opt_f64("engram_embed_random_seed")?;
    k.raw("engram_enable");
    // (lists: one that is not a list, or holds an entry of another type, is refused by name)
    let names = |key: &str| -> Result<Option<Vec<&str>>> {
        let Some(v) = k.raw(key) else { return Ok(None) };
        let a = v.as_array().ok_or_else(|| Error(format!("{mt}: {key} = {v} is not a list")))?;
        a.iter().map(|e| e.as_str().ok_or_else(|| Error(format!("{mt}: {key}: {e} is not a name")))).collect::<Result<_>>().map(Some)
    };
    let counts = |from: &Keys, key: &str| -> Result<Option<Vec<usize>>> {
        let Some(v) = from.raw(key) else { return Ok(None) };
        let a = v.as_array().ok_or_else(|| Error(format!("{mt}: {key} = {v} is not a list")))?;
        a.iter().map(|e| e.as_u64().map(|n| n as usize).ok_or_else(|| Error(format!("{mt}: {key} = {v}: {e} is not a count")))).collect::<Result<_>>().map(Some)
    };
    // the latent attention, of the layers with the indexer and of the sliding ones (a width the config does not give the sliding layers is the others')
    let (heads, nope, rd, vd) = (k.usize("num_attention_heads")?, k.usize("qk_nope_head_dim")?, k.usize("qk_rope_head_dim")?, k.usize("v_head_dim")?);
    let (q_lora, kv_lora) = (k.usize("q_lora_rank")?, k.usize("kv_lora_rank")?);
    let swa = (
        k.opt_usize("swa_num_attention_heads")?.unwrap_or(heads),
        k.opt_usize("swa_qk_nope_head_dim")?.unwrap_or(nope),
        k.opt_usize("swa_qk_rope_head_dim")?.unwrap_or(rd),
        k.opt_usize("swa_v_head_dim")?.unwrap_or(vd),
    );
    for (key, want, why) in [
        ("swa_qk_rope_head_dim", rd, "qk_rope_head_dim: one rotary's channels in both sorts of layer"),
        ("qk_head_dim", nope + rd, "qk_nope_head_dim + qk_rope_head_dim"),
        ("swa_qk_head_dim", swa.1 + swa.2, "swa_qk_nope_head_dim + swa_qk_rope_head_dim"),
        ("head_dim", rd, "qk_rope_head_dim: the channels the rotary turns"),
        ("num_key_value_heads", heads, "num_attention_heads: a key and a value a head, from the one latent"),
    ] {
        match k.opt_usize(key)? {
            // (Hy4's first release: transformers' class sets the key heads, a query head's width and the turned channels from the other keys)
            Some(_) if preview && !key.starts_with("swa_") => {}
            Some(v) if v != want => return err(format!("{mt}: {key} = {v} is not supported (only {want}, {why})")),
            _ => {}
        }
    }
    if heads == 0 || swa.0 == 0 || q_lora == 0 || kv_lora == 0 || rd == 0 || rd % 2 != 0 || vd == 0 || swa.3 == 0 {
        return err(format!(
            "{mt}: a latent attention of {heads} heads ({nope} + {rd}, values of {vd}; {} of {} + {}, values of {} on a sliding layer) from latents of {q_lora} and {kv_lora}",
            swa.0, swa.1, swa.2, swa.3
        ));
    }
    // each layer's sort
    let sliding: Vec<bool> = match names("layer_types")? {
        None => vec![false; layers],
        Some(t) => {
            if t.len() != layers {
                return err(format!("{mt}: {} layer_types for {layers} layers", t.len()));
            }
            let sort = |(l, x): (usize, &&str)| match *x {
                "sliding_attention" => Ok(true),
                x if HY4_SPARSE.contains(&x) => Ok(false),
                x => err(format!(
                    "{mt}: layer {l} is of type {x:?} (only deepseek_sparse_attention, the latent attention with the indexer, and sliding_attention)"
                )),
            };
            t.iter().enumerate().map(sort).collect::<Result<_>>()?
        }
    };
    if preview && sliding.iter().any(|&s| s) {
        return err(format!("{mt}: a sliding_attention layer, which is Hy4 Flash's (`hy_v4_flash`)"));
    }
    // (the same list as numbers, which no reader reads: 1 a sliding layer)
    if counts(&k, "swa_pattern")?.is_some_and(|p| p.len() != layers || p.iter().zip(&sliding).any(|(&p, &s)| p != s as usize)) {
        return err(format!("{mt}: swa_pattern is not layer_types' (1 where a layer is sliding_attention, 0 where it is not)"));
    }
    // (which layers pick for themselves. Flash: every one, its readers have no layer that takes another's picks. Hy4's first release: a "shared"
    // layer takes the picks of the last "full" layer before it; unsaid, transformers' class makes layer 0 and every fourth layer from layer 1 full)
    let lends: Vec<bool> = match names("indexer_types")? {
        Some(t) if !preview && (t.len() != layers || t.iter().any(|x| *x != "full")) => {
            return err(format!("{mt}: indexer_types is not \"full\" for each of the {layers} layers (a layer that shares another's picks is not read)"))
        }
        Some(t) if t.len() != layers => return err(format!("{mt}: {} indexer_types for {layers} layers", t.len())),
        Some(t) => {
            let sort = |(l, x): (usize, &&str)| match *x {
                "full" => Ok(true),
                "shared" => Ok(false),
                x => err(format!("{mt}: layer {l}'s indexer is of type {x:?} (only full and shared)")),
            };
            t.iter().enumerate().map(sort).collect::<Result<_>>()?
        }
        None => (0..layers).map(|l| !preview || l == 0 || (l - 1) % 4 == 0).collect(),
    };
    if lends.first() == Some(&false) {
        return err(format!("{mt}: layer 0's indexer is shared, with no layer before it whose picks it could take"));
    }
    let window = k.opt_usize("sliding_window")?.unwrap_or(512);
    if window == 0 {
        return err(format!("{mt}: sliding_window = 0 (a sliding layer's query reads itself at least)"));
    }
    if let Some(v) = k.raw("window_size").filter(|v| **v != serde_json::json!([window - 1, 0])) {
        return err(format!("{mt}: window_size = {v} is not supported (only [{}, 0]: sliding_window - 1 tokens before a query and none after it)", window - 1));
    }
    // the rotaries: one a sort of layer, or one for both; plain, its angles by three axes (which a text's positions make one)
    let given = match k.raw("rope_parameters") {
        Some(Value::Object(o)) => o.clone(),
        Some(v) => return err(format!("{mt}: rope_parameters = {v}")),
        None => Map::new(),
    };
    let by_sort = given.values().any(Value::is_object);
    if let Some((key, _)) = given.iter().find(|(key, v)| by_sort && !v.is_object() && !matches!(key.as_str(), "mrope_section" | "mrope_interleaved")) {
        return err(format!("{mt}: rope_parameters has {key} beside a rotary a sort of layer"));
    }
    let mut sections = BTreeSet::new();
    let mut ropes: [Option<Rope>; 2] = [None, None];
    for (is_sliding, sort) in [(false, "deepseek_sparse_attention"), (true, "sliding_attention")] {
        if !sliding.contains(&is_sliding) {
            continue;
        }
        let mut m = if by_sort {
            let own = given.iter().find(|(key, _)| if is_sliding { *key == sort } else { HY4_SPARSE.contains(&key.as_str()) });
            let Some(mut m) = own.and_then(|(_, v)| v.as_object()).cloned() else {
                return err(format!("{mt}: rope_parameters has no rotary for the {sort} layers"));
            };
            for key in ["mrope_section", "mrope_interleaved"] {
                if let Some(v) = given.get(key) {
                    m.entry(key).or_insert(v.clone());
                }
            }
            m
        } else {
            given.clone()
        };
        m.entry("rope_theta").or_insert(Value::from(10_000.0));
        let what = format!("{mt} rope_parameters ({sort})");
        let r = rope(&m, rd, max_pos, &what)?;
        if r.scaling != RopeScaling::None {
            return err(format!("{what}: rope_type {} is not supported (only default)", r.scaling.name()));
        }
        if let Some(s) = r.mrope {
            if 2 * s.iter().sum::<usize>() != rd {
                return err(format!("{what}: mrope_section {s:?} is not the {} angles of qk_rope_head_dim", rd / 2));
            }
            if m.get("mrope_interleaved") == Some(&Value::Bool(false)) {
                return err(format!("{what}: mrope_interleaved = false is not supported (the three axes' angles interleave)"));
            }
        }
        sections.insert(r.mrope);
        ropes[is_sliding as usize] = Some(r);
    }
    if sections.len() > 1 {
        return err(format!("{mt}: rope_parameters' mrope_section differs between the two sorts of layer"));
    }
    // the compressed indexer: groups of `ratio` tokens, the best `group_topk` - 1 of them and the query's own, which is `index_topk` tokens at most
    let (itop, ratio) = (k.opt_usize("index_topk")?.unwrap_or(2048), k.opt_usize("compressed_indexer_compress_ratio")?.unwrap_or(4));
    // (a key's width, which both readers fix: compressed_indexer_head_dim and index_head_dim are held to it above)
    let idim = 128;
    if rd > idim {
        return err(format!("{mt}: qk_rope_head_dim = {rd} is past the indexer's keys of {idim}, whose trailing channels the rotary turns"));
    }
    let (iheads, gtop, ctop) = (
        k.opt_usize("compressed_indexer_num_attention_heads")?.unwrap_or(16),
        k.opt_usize("compressed_indexer_group_topk")?.unwrap_or(512),
        k.opt_usize("compressed_indexer_candidate_topk")?.unwrap_or(2048),
    );
    // (the heads of an indexer with a key a token, which Flash does not build)
    // (Hy4's first release's indexer: `index_n_heads` heads, a key a token, the best `index_topk` tokens kept; Flash's readers do not read the key)
    let token_heads = k.opt_usize("index_n_heads")?.unwrap_or(16);
    if preview && (token_heads == 0 || token_heads > 64 || itop == 0) {
        return err(format!("{mt}: an indexer of {token_heads} heads (1 to 64) that keeps {itop} tokens"));
    }
    if ![2, 4, 8, 16].contains(&ratio) {
        return err(format!("{mt}: compressed_indexer_compress_ratio = {ratio} is not supported (only 2, 4, 8 or 16 tokens a group)"));
    }
    if iheads == 0 || iheads > 64 || gtop < 2 {
        return err(format!("{mt}: a compressed indexer of {iheads} heads (1 to 64) that keeps {gtop} groups (2 at least: one is the query's own)"));
    }
    if !preview && (ctop != gtop * ratio || itop != gtop * ratio) {
        return err(format!(
            "{mt}: index_topk = {itop} and compressed_indexer_candidate_topk = {ctop}, where both are compressed_indexer_group_topk x compressed_indexer_compress_ratio ({})",
            gtop * ratio
        ));
    }
    // the residual streams
    let (hc, hc_eps, hc_magnitude) = (k.opt_usize("hc_mult")?.unwrap_or(4), k.opt_f64("hc_eps")?.unwrap_or(1e-6), k.opt_f64("hc_magnitude")?.unwrap_or(2.0));
    if hc == 0 || hc_eps < 0.0 || hc_magnitude <= 0.0 {
        return err(format!("{mt}: {hc} residual streams, hc_eps {hc_eps}, hc_magnitude {hc_magnitude}"));
    }
    // the feed-forward
    let dense: Vec<bool> = match names("mlp_layer_types")? {
        None => (0..layers).map(|l| l == 0).collect(),
        Some(t) => {
            if t.len() != layers {
                return err(format!("{mt}: {} mlp_layer_types for {layers} layers", t.len()));
            }
            let sort = |(l, x): (usize, &&str)| match *x {
                "dense" => Ok(true),
                "sparse" => Ok(false),
                x => err(format!("{mt}: layer {l}'s feed-forward is of type {x:?} (only dense and sparse)")),
            };
            t.iter().enumerate().map(sort).collect::<Result<_>>()?
        }
    };
    // (the count of dense layers before the first of experts, which no reader reads: mlp_layer_types says each layer's)
    let leading = dense.iter().take_while(|&&x| x).count();
    if let Some(f) = k.opt_usize("first_k_dense_replace")?.filter(|&f| f != leading) {
        return err(format!("{mt}: first_k_dense_replace = {f}, where mlp_layer_types has {leading} dense layers before its first of experts"));
    }
    let (inter, moe_inter, ne, top_k) =
        (k.usize("intermediate_size")?, k.usize("moe_intermediate_size")?, k.usize("n_routed_experts")?, k.usize("num_experts_per_tok")?);
    let (shared, latent) = (k.opt_usize("n_shared_experts")?.unwrap_or(1), k.opt_usize("routed_expert_hidden_size")?);
    // (the readers' classes differ where the factor is absent, 2.827 and 3.998: it is asked for)
    let scale = k.f64("routed_scaling_factor")?;
    let renorm = k.bool("norm_topk_prob", true)?;
    // (0 or less: no limit)
    // (absent: 10, the default of every reader's config class (transformers', vLLM's and SGLang's); 0 or less is no clamp)
    let limit = Some(k.opt_f64("swiglu_limit")?.unwrap_or(10.0)).filter(|&l| l > 0.0);
    if top_k == 0 || top_k > ne || inter == 0 || moe_inter == 0 || latent == Some(0) || scale <= 0.0 {
        return err(format!(
            "{mt}: {top_k} of {ne} experts a token, of {moe_inter} in a latent of {}, {shared} shared, routed_scaling_factor {scale}; a dense MLP of {inter}",
            latent.unwrap_or(d)
        ));
    }
    // (with sandwich_norm each block's output is normed before the residual; dsa_skip_attn_post_norm leaves the attention's of the layers with the indexer out)
    let (sandwich, skip_post) = (k.bool("sandwich_norm", !preview)?, k.bool("dsa_skip_attn_post_norm", false)?);
    let fp32_head = k.bool("enable_lm_head_fp32", true)?;
    // (draft layers after the model's, DeepSeek-V3's: the release has none, and the readers' classes differ where the key is absent, one and none)
    match k.opt_usize("num_nextn_predict_layers")? {
        // (Hy4's first release: its draft layer is left by name, whatever the count)
        _ if preview => {}
        Some(0) => {}
        Some(n) => return err(format!("{mt}: num_nextn_predict_layers = {n} is not supported (only 0: a draft layer after the model's is not read)")),
        None => return err(format!("{mt}: no num_nextn_predict_layers (0 in the release; its readers' classes have one and none where it is absent)")),
    }
    // the n-gram memory: its layers numbered from 1, and each one's tables' sizes (an order's heads each a size, the orders 2 to engram_max_ngram_size)
    let engram = counts(&k, "engram_layer_ids")?.unwrap_or_default();
    let (order, edim, eheads) = (
        k.opt_usize("engram_max_ngram_size")?.unwrap_or(3),
        k.opt_usize("engram_n_embed_per_ngram")?.unwrap_or(768),
        k.opt_usize("engram_n_head_per_ngram")?.unwrap_or(8),
    );
    let pad = k.opt_usize("engram_pad_id")?.unwrap_or(120_002);
    let eseed = k.opt_usize("engram_seed")?.unwrap_or(0);
    // (the tables bf16; FP8 with a scale a row beside the table is a stored format the description does not name)
    if k.bool("engram_fp8_embedding", false)? {
        return err(format!("{mt}: engram_fp8_embedding = true is not supported (only false: the n-gram tables in bf16)"));
    }
    let sizes = k.raw("engram_layer_head_vocab_sizes");
    let past = counts(&k, "engram_vocab_size")?;
    let mut base: Option<u64> = past.as_ref().and_then(|p| p.first()).map(|&b| b as u64);
    let mut memories: Vec<Ngram> = Vec::new();
    if !engram.is_empty() {
        let unique: BTreeSet<&usize> = engram.iter().collect();
        if let Some(l) = engram.iter().find(|&&l| l == 0 || l > layers) {
            return err(format!("{mt}: engram_layer_ids names layer {l}: the layers numbered from 1, 1 to {layers}"));
        }
        if unique.len() != engram.len() {
            return err(format!("{mt}: engram_layer_ids {engram:?} names a layer twice"));
        }
        if order < 2 || eheads == 0 || edim % eheads != 0 || pad >= vocab {
            return err(format!("{mt}: an n-gram memory of orders up to {order}, {eheads} heads an order over {edim} values, engram_pad_id {pad} of {vocab}"));
        }
        if past.as_ref().is_some_and(|p| p.len() != order - 1) {
            return err(format!("{mt}: engram_vocab_size {past:?} for {} orders", order - 1));
        }
        for (place, l) in engram.iter().enumerate() {
            let tables = sizes.and_then(|s| s.get(l.to_string())).and_then(Value::as_array).filter(|o| o.len() == order - 1);
            let rows = |o: &Value| o.as_array().filter(|h| h.len() == eheads).map(|h| h.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect::<Vec<_>>());
            let Some(tables) = tables.and_then(|t| t.iter().map(rows).collect::<Option<Vec<_>>>()).filter(|t| t.iter().flatten().all(|&n| n > 0)) else {
                return err(format!("{mt}: engram_layer_head_vocab_sizes has no tables for layer {l} ({} orders of {eheads} sizes)", order - 1));
            };
            // (no reader reads engram_vocab_size: the sizes the config lists are primes past it, an order's past its entry)
            if let Some((o, n)) =
                tables.iter().enumerate().flat_map(|(o, t)| t.iter().map(move |n| (o, *n))).find(|&(o, n)| past.as_ref().is_some_and(|p| n <= p[o]))
            {
                return err(format!(
                    "{mt}: engram_layer_head_vocab_sizes: layer {l}'s table of {n} rows is not past engram_vocab_size ({})",
                    past.as_ref().map_or(0, |p| p[o])
                ));
            }
            // (the kind makes a layer's tables' sizes: the model's primes in order past the base, a layer's after the layer's before; the config's list
            // is held to them. The multipliers are seeded by the layer's number as the config counts it, from 1)
            let b = *base.get_or_insert(tables[0][0] as u64);
            if order > 64 || b > 1 << 40 || (order - 1) * eheads * (place + 1) > 4096 {
                return err(format!("{mt}: an n-gram memory of orders up to {order} with {eheads} tables an order past {b}: no model's"));
            }
            let n = Ngram {
                order,
                heads: eheads,
                dim: (order - 1) * edim,
                base: b,
                vocab,
                seed: (eseed + 10007 * l) as u64,
                index: place,
                eos: pad as u32,
                streams: hc,
                conv: 0,
                dilation: 1,
                norm: Norm::rms(HY4_GATE_EPS),
                form: NgramForm::EngramNormed,
                // (its tables read by rows on the host: the release's are about 165M rows of 96 a layer in bf16, about 30 GiB each)
                table: TableAt::Host,
            };
            let want = super::reference::ngram::tables(&n).0;
            if !tables.iter().flatten().map(|&x| x as u64).eq(want.iter().copied()) {
                return err(format!(
                    "{mt}: engram_layer_head_vocab_sizes: layer {l}'s tables are not the primes {} to {} past {b} in order ({} to {})",
                    place * want.len() + 1,
                    (place + 1) * want.len(),
                    want[0],
                    want[want.len() - 1]
                ));
            }
            memories.push(n);
        }
    }
    // the drafter (models/hy_v4/dfly_config.py `_derive_dfly_config`, models/hy_v4_flash/dfly_config.py): absent with no dfly_num_hidden_layers
    let drafts = dk.opt_usize("dfly_num_hidden_layers")?.unwrap_or(0);
    for (key, want) in [
        ("dfly_mtp_fusion", Value::from("slot0")),
        ("dfly_enable_hidden_correction", Value::Bool(true)),
        ("dfly_enable_ihc", Value::Bool(false)),
        ("dfly_mlp_type", Value::from("dense")),
        ("dfly_attn_causal", Value::Bool(true)),
    ] {
        dk.expect(key, &want)?;
    }
    let (block, mask, target_top) =
        (dk.opt_usize("dfly_block_size")?, dk.opt_usize("dfly_mask_token_id")?, dk.opt_usize("dfly_target_index_topk")?.unwrap_or(itop));
    // (the tokens before the last a draft layer reads besides the picks; its MLPs' widths, which the checkpoint's shapes say where the keys are absent;
    // whether its attention's output is normed, which the checkpoint's tensors say where the key is null)
    dk.opt_usize("dfly_context_local_window")?;
    dk.opt_usize("dfly_intermediate_size")?;
    dk.opt_usize("dfly_hidden_correction_intermediate_size")?;
    if dk.raw("dfly_attn_post_proj_norm").is_some_and(|v| !v.is_boolean()) {
        return err(format!("{mt}: dfly_attn_post_proj_norm is not true or false"));
    }
    let index_layer = match dk.raw("dfly_target_index_layer") {
        Some(v) if v.is_u64() => Some(vec![v.as_u64().unwrap_or(0) as usize; drafts]),
        _ => counts(dk, "dfly_target_index_layer")?,
    };
    let kv_layers = counts(dk, "dfly_target_kv_layers")?;
    if drafts > 0 {
        if !block.is_some_and(|b| (2..=17).contains(&b)) || !mask.is_some_and(|m| m < vocab) {
            return err(format!("{mt}: a drafter without its dfly_block_size (2 to 17 tokens a pass) or its dfly_mask_token_id (a token of the vocabulary)"));
        }
        if target_top != itop {
            return err(format!("{mt}: dfly_target_index_topk = {target_top} is not supported (only index_topk, {itop}: the drafter reads the model's picks)"));
        }
        for (key, list) in [("dfly_target_index_layer", &index_layer), ("dfly_target_kv_layers", &kv_layers)] {
            let Some(list) = list.as_ref().filter(|x| x.len() == drafts) else {
                return err(format!("{mt}: {key} is not a layer of the model for each of the {drafts} draft layers"));
            };
            if let Some(l) = list.iter().find(|&&l| l == 0 || l >= layers || sliding[l]) {
                return err(format!("{mt}: {key} names layer {l}: a layer of latent attention with the indexer, 1 to {}", layers - 1));
            }
        }
        if kv_layers.as_ref().is_some_and(|x| x.iter().collect::<BTreeSet<_>>().len() != drafts) {
            return err(format!("{mt}: dfly_target_kv_layers names a layer twice"));
        }
    }
    // (every key of the text model and of the top level is read: one that is not is named, with all of them)
    let unread = |x: &Keys| -> Vec<String> { x.m.keys().filter(|key| !x.used.borrow().contains(*key) && !inert(key)).cloned().collect() };
    let mut left = if c.nested { unread(&top) } else { Vec::new() };
    // (the vision-language wrapper's top level repeats its text model's keys (tencent/Hy4's 44): each must say what text_config says, and is read there)
    if let Some((key, v)) = left.iter().filter_map(|key| tc.get(key).map(|v| (key, v))).find(|&(key, v)| c.top.get(key) != Some(v)) {
        return err(format!("{mt}: {key} is {} at the top and {v} in text_config, where the release says the same in both", c.top[key]));
    }
    left.retain(|key| !tc.contains_key(key));
    left.extend(unread(&k));
    not_understood(mt, left.iter())?;
    // (what is left of the checkpoint, by name: the drafter's tensors and the tower's; `names::HUNYUAN`)
    let (eps, cv) = (eps as f32, &names::HUNYUAN);
    let norm = Norm::rms(eps);
    let residual = Residual::Streams(StreamsP {
        streams: hc,
        sinkhorn_iters: 0,
        eps: hc_eps as f32,
        norm_eps: eps,
        rounding: Rounding::Once,
        lagged: false,
        eps_outside: false,
        apart: Some(hc_magnitude as f32),
    });
    // each sort of layer's attention. The indexer is the f32 form: the readers round its keys and queries to bf16, turn them by a Hadamard transform
    // and quantize them to FP8 with a power-of-two scale a vector before they score (models/hy_v4_flash/nvidia/indexpool_ops.py `fwht_quantize`,
    // SGLang's `_rope_quant_row`), which moves a score and so, near a tie, a pick
    let indexer = Indexer {
        heads: iheads,
        head_dim: idim,
        top_k: itop,
        block: ratio,
        shared: false,
        form: IndexForm::Grouped { key: norm, pool: norm },
        rope: rd,
        rope_style: None,
        q_in: None,
        pos_scale: false,
        rope_tail: false,
        key_eps_other: None,
    };
    // (Hy4's first release's: a key a token normed by a LayerNorm with a bias at the model's epsilon (transformers' `HYV4Indexer`; vLLM's at 1e-6,
    // named where the two differ), the queries from the query latent, each head's and each key's trailing `rd` channels turned)
    let token_indexer = |shared: bool| Indexer {
        heads: token_heads,
        head_dim: idim,
        top_k: itop,
        block: 1,
        shared,
        form: IndexForm::Gated { key: Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps, rounding: Rounding::F32 } },
        rope: rd,
        rope_style: None,
        q_in: None,
        pos_scale: false,
        rope_tail: true,
        key_eps_other: (eps != 1e-6).then_some(1e-6),
    };
    let [sparse_rope, sliding_rope] = ropes;
    let sparse = |ix: Indexer| sparse_rope.clone().map(|r| hy4_mla((heads, nope, rd, vd), (q_lora, kv_lora), r, eps, None, Some(ix)));
    let (sparse_attn, shared_attn) = if preview { (sparse(token_indexer(false)), sparse(token_indexer(true))) } else { (sparse(indexer), None) };
    let iheads = if preview { token_heads } else { iheads };
    let sliding_attn = sliding_rope.map(|r| hy4_mla(swa, (q_lora, kv_lora), r, eps, Some(window), None));
    let dense_mlp = Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
    let moe = Moe {
        router: Router {
            score: RouterScore::Sigmoid,
            logit_scale: 1.0,
            bias: true,
            groups: None,
            top_k,
            renorm,
            scale: scale as f32,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        },
        experts: ne,
        expert: Mlp { clamp: limit.map(|l| Clamp::Gate(l as f32)), ..dense_mlp },
        shared: (shared > 0).then_some(dense_mlp),
        shared_gate: false,
        shared_average: false,
        experts_from: None,
        latent: latent.map(|dim| Latent { dim, norm_in: None, expert_norm: None, norm_out: None }),
        zero_experts: 0,
        input_of: None,
        sink: 0,
        out_norm: None,
        conv: None,
    };
    // each block's roles, and every tensor's shape as the checkpoint stores it (the compressed vocabulary's length is the checkpoint's own: no shape)
    let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let hc_shapes = [("hc_fn", vec![2 * hc, hc * d]), ("hc_base", vec![2 * hc]), ("hc_scale", vec![2])];
    let mla_shapes = |m: &Mla| {
        let (h, ql) = (m.heads, q_lora);
        vec![
            ("norm_in", vec![d]),
            ("q_a", vec![ql, d]),
            ("q_a_norm", vec![ql]),
            ("q_b", vec![h * (m.nope + m.rope_dim), ql]),
            ("kv_a", vec![m.kv_lora + m.rope_dim, d]),
            ("kv_a_norm", vec![m.kv_lora]),
            ("kv_b", vec![h * (m.nope + m.v_dim), m.kv_lora]),
            ("g", vec![h * m.v_dim, d]),
            ("o", vec![d, h * m.v_dim]),
            ("sinks", vec![h]),
            ("norm_out", vec![d]),
            ("indexer_wk", vec![idim, d]),
            ("indexer_k_norm", vec![idim]),
            ("indexer_k_norm_bias", vec![idim]),
            ("indexer_pool_value", vec![idim, idim]),
            ("indexer_pool_gate", vec![idim, idim]),
            ("indexer_pool_ape", vec![ratio, idim]),
            ("indexer_pool_norm", vec![idim]),
            ("indexer_wq_b", vec![iheads * idim, ql]),
            ("indexer_weights", vec![iheads, d]),
        ]
    };
    let width = latent.unwrap_or(d);
    let moe_shapes = [
        ("norm_in", vec![d]),
        ("router", vec![ne, d]),
        ("choice_bias", vec![ne]),
        ("latent_down", vec![width, d]),
        ("latent_up", vec![d, width]),
        ("shared_gate", vec![moe_inter * shared, d]),
        ("shared_up", vec![moe_inter * shared, d]),
        ("shared_down", vec![d, moe_inter * shared]),
        ("experts_gate_up", vec![ne, 2 * moe_inter, width]),
        ("experts_down", vec![ne, width, moe_inter]),
        ("norm_out", vec![d]),
    ];
    let mlp_shapes = [("norm_in", vec![d]), ("gate", vec![inter, d]), ("up", vec![inter, d]), ("down", vec![d, inter]), ("norm_out", vec![d])];
    let (mut blocks, mut roles) = (Vec::new(), Vec::new());
    for l in 0..layers {
        let p = cv.layer("model.", l);
        // (the memory of the layer the config numbers l + 1, on the streams before the layer's attention: its gate's norm of each stream is the block's)
        if let Some(n) = engram.iter().position(|&id| id == l + 1).map(|place| memories[place]) {
            let tables = (n.order - 1) * n.heads;
            let r = names::hy_memory(&p, tables, hc);
            let rows = super::reference::ngram::tables(&n).0.iter().sum::<u64>() as usize;
            let memory_shapes = [
                ("ngram", vec![rows, n.dim / tables]),
                ("ngram_norm", vec![n.dim]),
                ("kv", vec![(hc + 1) * d, n.dim]),
                ("kv_bias", vec![(hc + 1) * d]),
                ("norm_in", vec![hc * d]),
                ("norm_key", vec![hc * d]),
                ("value_gamma", vec![d]),
                ("stream_scale", vec![hc * d]),
            ];
            shape_sources(&mut shapes, &r, &memory_shapes);
            blocks.push(Block { norm_in: n.norm, body: Body::Ngram(n), norm_out: None, residual: Residual::Add });
            roles.push(r);
        }
        let attn = match (sliding[l], lends[l]) {
            (true, _) => &sliding_attn,
            (false, true) => &sparse_attn,
            (false, false) => &shared_attn,
        };
        let Some(attn) = attn.clone() else { return err(format!("{mt}: layer {l}'s sort of attention has no rotary")) };
        // (the norm of the attention's output, which dsa_skip_attn_post_norm leaves out of the layers with the indexer)
        let post = sandwich && (sliding[l] || !skip_post);
        let mut r = names::roles(part::HY_MLA, &p, 0, |x| x != "norm_out" || post);
        // (the indexer's tensors: Flash's compressed one's; the first release's on the layers that pick for themselves)
        if preview && lends[l] {
            r.extend(names::roles(part::HY_INDEXER_TOKEN, &p, 0, all));
        } else if !preview && !sliding[l] {
            r.extend(names::roles(part::HY_INDEXER, &p, 0, all));
        }
        r.extend(names::roles(part::HY_HC_ATTN, &p, 0, all));
        shape_sources(&mut shapes, &r, &[mla_shapes(&attn), hc_shapes.to_vec()].concat());
        blocks.push(Block { norm_in: norm, body: Body::Mixer(Mixer::Mla(attn)), norm_out: post.then_some(norm), residual: residual.clone() });
        roles.push(r);
        let (body, mut r, want) = if dense[l] {
            (Ffn::Mlp(dense_mlp), names::roles(part::HY_MLP, &p, 0, |x| x != "norm_out" || sandwich), mlp_shapes.to_vec())
        } else {
            let keep = |x: &str| match x {
                "norm_out" => sandwich,
                "latent_down" | "latent_up" => latent.is_some(),
                "shared_gate" | "shared_up" | "shared_down" => shared > 0,
                _ => true,
            };
            (Ffn::Moe(moe.clone()), names::roles(part::HY_MOE, &p, ne, keep), moe_shapes.to_vec())
        };
        r.extend(names::roles(part::HY_HC_FFN, &p, 0, all));
        shape_sources(&mut shapes, &r, &[want, hc_shapes.to_vec()].concat());
        blocks.push(Block { norm_in: norm, body: Body::Ffn(body), norm_out: sandwich.then_some(norm), residual: residual.clone() });
        roles.push(r);
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: hc, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: norm,
        // (the logits' product summed in fp32 from the model's bf16 state and weights; without enable_lm_head_fp32 it is the model's type's)
        head: Head {
            tied,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::Weighted { eps: hc_eps as f32, norm_eps: eps },
            rounding: if fp32_head { Rounding::F32 } else { Rounding::Once },
            correction: false,
            vocab_scale: None,
            masked: None,
        },
        mtp: Vec::new(),
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, cv, "model.", roles, 0)?;
    shape_sources(&mut shapes, &out.extra, &[("out_hc_fn", vec![hc, hc * d]), ("out_hc_base", vec![hc]), ("out_hc_scale", vec![1])]);
    for n in [Some(&out.embed), out.head.as_ref()].into_iter().flatten() {
        shapes.insert(n.clone(), vec![vocab, d]);
    }
    shapes.insert(out.final_norm.clone(), vec![d]);
    out.shapes = shapes;
    if preview {
        // (Hy4-preview has no drafter of Flash's, its draft layer the one part left beside a wrapper's tower; tencent/Hy4 has the drafter
        // (`dfly_num_hidden_layers`), left by name as Flash's is)
        if drafts == 0 {
            out.unread.retain(|p| !p.contains("dfly_layers"));
        }
        out.unread.push("model.mtp_layers.".to_string());
        if c.nested {
            return hy4_tower(out, c);
        }
    }
    Ok(out)
}

/// Hy4's vision tower and its merger (`kinds::TowerDesc`; transformers' `HYV4VLVisionModel`, which is HunYuan-VL's tower, and
/// `HYV4VLVisionPatchMerger`) added to its text model's description `d`, read from the wrapper's `vision_config`: an image resized whole to blocks of
/// `spatial_merge_size` x `spatial_merge_size` patches of `patch_size` pixels (the Qwen-VL processors' arithmetic, bicubic whatever its file says), a
/// patch's pixels a channel after a channel; the patch stage a product with a bias plus the learned table of (max_image_size / patch_size)^2 rows after
/// the class's dropped first, resized by (size + 0.1) / side (`PatchEmbed::BiasTable`), no norm after it; `num_hidden_layers` plain layers over the
/// whole image with no rotary (LayerNorms and products with biases, an MLP of `intermediate_size` with `hidden_act`; `TowerMixer::Windowed` at theta
/// 0, the norms at `rms_norm_eps`, the class's `layer_norm_eps`); the merger (`kinds::Merger`): its RMS norm at `rms_norm_eps`, the 2 x 2 convolution
/// into `out_hidden_size` (the text's width), the activation, the 1 x 1 convolution, a line's end after each row of blocks. The image's tokens are
/// the pad token (`image_token_id`) between `image_start_token_id` and `image_end_token_id`, as the release's template writes them (its "Picture
/// N: " label is not written), at M-RoPE positions of rows x (columns + 1) (`ImagePositions::Rows`). Refused in words: a 2-D rotary (`use_2d_rope`;
/// none of the release's readers turns its tower where the config does not set it, and the release does not), a norm after the merger, a table
/// read otherwise than bilinearly, video frames merged in time, a projection that is not the text's width. `d` as it is where the config says no
/// vision tower.
fn hy4_tower(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, Merger, PatchEmbed, Patches, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(v) = top("vision_config") else { return Ok(d) };
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    let num = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, inter, n, heads) =
        (num("hidden_size", 1152)?, num("intermediate_size", 4304)?, num("num_hidden_layers", 27)?, num("num_attention_heads", 16)?);
    let kv = num("num_key_value_heads", heads)?;
    let (patch, merge, frames, channels) = (num("patch_size", 16)?, num("spatial_merge_size", 2)?, num("temporal_patch_size", 1)?, num("num_channels", 3)?);
    let largest = num("max_image_size", 2048)?;
    let out = num("out_hidden_size", 4096)?;
    let eps = k.opt_f64("rms_norm_eps")?.unwrap_or(1e-5) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu"))?;
    // (what the release's readers require of the tower, as they read it)
    let flag = |key: &str, want: bool| -> Result<()> {
        match k.bool(key, want)? == want {
            true => Ok(()),
            false => err(format!("vision_config: {key} = {}, where the tower's readers take {want}", !want)),
        }
    };
    flag("add_patchemb_bias", true)?;
    flag("use_2d_rope", false)?;
    flag("perceive_post_norm", false)?;
    flag("perceive_pre_norm", true)?;
    flag("remove_prenorm", true)?;
    flag("video_temporal_compression", false)?;
    k.expect("interpolate_mode", &Value::from("bilinear"))?;
    k.expect("projector_type", &Value::from("rmsnorm_mlp_adapter"))?;
    k.expect("spatial_patch_size", &Value::from(1))?;
    k.expect("cat_extra_token", &Value::from(0))?;
    k.expect("learnable_mlp_pooling_size", &Value::from(0))?;
    // (the tower's own settings that change nothing it computes: the processor's bounds, the text's width again, kept heads, the 2-D rotary's unused
    // numbers where it is off, the attention's span, which the class reads per image either way)
    for key in [
        "model_type",
        "anyres_vit_max_image_size",
        "img_max_token_num",
        "max_vit_seq_len",
        "min_image_size",
        "resize_resolution",
        "text_hidden_size",
        "video_max_image_size",
        "video_min_image_size",
        "video_spatial_compression",
        "rope_2d_percent",
        "rope_2d_theta",
        "vision_full_attention",
        "attention_dropout",
        "hidden_dropout",
    ] {
        k.raw(key);
    }
    k.finish()?;
    let side = if patch > 0 { largest / patch } else { 0 };
    if [hidden, inter, n, heads, patch, merge, side].contains(&0) || hidden % heads != 0 || kv != heads || frames != 1 || channels != 3 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads ({kv} key heads) over {hidden}, patches of {patch} in blocks of {merge}, {frames} frames of {channels} channels: not a tower of this kind"
        ));
    }
    if out != d.desc.hidden {
        return err(format!("vision_config: out_hidden_size {out}, where the text's width is {}", d.desc.hidden));
    }
    if !matches!(tower_act, Act::Gelu | Act::GeluTanh) {
        return err(format!("vision_config: hidden_act {tower_act:?}, where the tower and the merger take a GELU"));
    }
    let token = |key: &str| -> Result<u32> {
        match top(key).and_then(Value::as_u64) {
            Some(t) if (t as usize) < d.desc.vocab => Ok(t as u32),
            t => err(format!("{key} {t:?}: an image's tokens must be the vocabulary's")),
        }
    };
    let image_token = token("image_token_id")?;
    let mut shapes = std::mem::take(&mut d.shapes);
    let own = names::roles(part::HY_TOWER, part::HY_TOWER_AT, 0, all);
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels, patch, patch]),
            ("patch_bias", vec![hidden]),
            ("pos", vec![side * side + 1, hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_up", vec![out, hidden, merge, merge]),
            ("proj_up_bias", vec![out]),
            ("proj_down", vec![out, out, 1, 1]),
            ("proj_down_bias", vec![out]),
            ("newline", vec![out]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::HY_TOWER_LAYER, &format!("{}.layers.{l}", part::HY_TOWER_AT), 0, all);
            let mut want: Vec<(&str, Vec<usize>)> = vec![("up", vec![inter, hidden]), ("up_bias", vec![inter]), ("down", vec![hidden, inter])];
            for (role, _) in part::HY_TOWER_LAYER {
                if !want.iter().any(|(w, _)| w == role) {
                    want.push((role, if ["q", "k", "v", "o"].contains(role) { vec![hidden, hidden] } else { vec![hidden] }));
                }
            }
            shape_roles(&mut shapes, &r, &want);
            r
        })
        .collect();
    d.shapes = shapes;
    let layer = TowerLayer { mixer: TowerMixer::Windowed { heads, act: tower_act, theta: 0.0, window: 0 }, inter, eps };
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames, merge, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::BiasTable { side },
        layers: vec![layer; n],
        projector: TowerOut::Merger(Merger { norm_eps: eps, hidden: out, act: tower_act, out }),
        splice: Splice {
            image_token,
            place: "<\u{ff5c}hy_image\u{2581}start:opensource\u{ff5c}><\u{ff5c}hy_image\u{2581}pad:opensource\u{ff5c}><\u{ff5c}hy_image\u{2581}end:opensource\u{ff5c}>",
            positions: ImagePositions::Rows,
            marks: None,
            after_norm: false,
        },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| u != "vit.");
    Ok(d)
}

/// The refusal of a Nemotron omni wrapper (`nemotron_h_omni`) whose release holds an audio encoder (`sound_config`, transformers' `audio_config`): the
/// wrapper's names leave the vision tower and its projector, and an audio encoder's tensors are not among them.
pub const NEMOTRON_OMNI_AUDIO_NOT_READ: &str = "an audio encoder beside the text model (sound_config, or audio_config), whose tensors the wrapper's names \
     do not leave: only a release of the text model, the RADIO vision tower and its projector is read";

/// Nemotron 3.5 Super-VL (`nemotron_h_omni`, NemotronH_Omni_Reasoning_V3: NVIDIA-Nemotron-3.5-Super-VL-120B-A12B), its text model alone: a `nemotron_h`
/// model (`nemotron_h`, the builder Nemotron 3's releases take) under the release's names (`names::NEMOTRON_OMNI`: `language_model.`). The release holds
/// the text model's config under `llm_config`, which transformers' class reads as `text_config`'s older name (configuration_nemotron_h_omni.py); either
/// key is read (`ModelConfig`). A prompt of text is the text model's own computation: the wrapper puts an image's features in the place of its
/// placeholder tokens' embeddings and changes nothing else (transformers' modular_nemotron_h_omni.py; vLLM's and SGLang's nano_nemotron_vl.py), and the
/// text model has no position embedding for an image to take part in. Its RADIO vision tower (`vision_model.`, `vision_config`), the norm of its
/// features (`vision_projector.`) and its projector (`mlp1.`) are read where the config says a tower (`radio_tower`); left unread, by name: the text
/// model's draft head (`language_model.mtp.`), the tower's video patch product and its pixels' normalization (`part::RADIO_UNREAD`), with the wrapper's
/// keys of a video's and a sound's path. A release with an audio encoder is refused (`NEMOTRON_OMNI_AUDIO_NOT_READ`), and a text model of another
/// type is refused by its type. Nemotron 3.5 Bolt's is the wrapper over a puzzle text model (`nemotron_h_puzzle`), described the same way.
fn nemotron_omni(c: &ModelConfig) -> Result<Described> {
    let (top, mt) = (c.model_type.as_str(), c.text_type.as_str());
    if !c.nested || !["nemotron_h", "nemotron_h_puzzle"].contains(&mt) {
        return err(format!("{top}: a text model of type {mt:?}, where its llm_config (or text_config) is a nemotron_h or nemotron_h_puzzle model"));
    }
    if ["sound_config", "audio_config"].iter().any(|key| c.top.get(*key).is_some_and(|v| !v.is_null())) {
        return err(format!("{top}: {NEMOTRON_OMNI_AUDIO_NOT_READ}"));
    }
    top_keys(&c.top, top, NEMOTRON_OMNI_KEYS)?;
    radio_tower(nemotron_h(&c.text, &names::NEMOTRON_OMNI, mt)?, c)
}

/// Nemotron 3.5's RADIO vision tower and its projector (`kinds::TowerDesc`; the release's `vision_model`, `vision_projector` and `mlp1`, transformers'
/// `RadioModel` and `NemotronH_Omni_Reasoning_V3MultiModalProjector`) added to its text model's description `d`, read from the wrapper's
/// `vision_config` (`radio`) and its own keys: an image resized whole to a grid of `patch_size` patches in blocks of 1 / `downsample_ratio` a side
/// (the release's processor: `vision::GridCut`), a patch's pixels a channel after a channel; the patch stage a product with no bias plus the learned
/// table of (max_img_size / patch_size)^2 rows resized to the image (`PatchEmbed::LinearCropTable`), then `num_cls_tokens` + `num_registers` learned
/// rows before the patches; `num_hidden_layers` plain layers over the image and those rows, no rotary (LayerNorms at `layer_norm_eps` and products with
/// biases, q, k and v one product, an MLP of `hidden_size` x `mlp_ratio` with `hidden_act`: `TowerMixer::Windowed` at theta 0); the projector
/// (`kinds::Shuffle`): the tower's final LayerNorm where the release has one (its text model's draft layers, or its `vision_final_layernorm`), each
/// block's rows side by side, the RMS norm, `projector_hidden_size`, relu2, the text's width. An image's tokens are `img_context_token_id` between
/// `<img>` and `</img>` (the release's processor), at their places in the sequence (the text model has no positions). Refused in words: SwiGLU MLPs,
/// a layer scale other than 1, a pixel shuffle other than the release's (`ps_version` v2), a tower of another type. `d` as it is where the config says
/// no tower.
fn radio_tower(mut d: Described, c: &ModelConfig) -> Result<Described> {
    use crate::runtime::kinds::{ImagePositions, PatchEmbed, Patches, Shuffle, Splice, TowerDesc, TowerLayer, TowerMixer, TowerOut};
    let top = |key: &str| c.top.get(key).filter(|x| !x.is_null());
    let Some(v) = top("vision_config") else { return Ok(d) };
    let Value::Object(v) = v else { return err(format!("vision_config {v}: not an object")) };
    let k = Keys::new(v, "vision_config");
    k.expect("model_type", &Value::from("radio"))?;
    let num = |key: &str, default: usize| -> Result<usize> { Ok(k.opt_usize(key)?.unwrap_or(default)) };
    let (hidden, n, heads, patch, channels) =
        (num("hidden_size", 1280)?, num("num_hidden_layers", 32)?, num("num_attention_heads", 16)?, num("patch_size", 16)?, num("num_channels", 3)?);
    let largest = num("max_img_size", 2048)?;
    let prefix = num("num_cls_tokens", 3)? + num("num_registers", 7)?;
    let ratio = k.opt_f64("mlp_ratio")?.unwrap_or(4.0);
    let inter = (hidden as f64 * ratio) as usize;
    let eps = k.opt_f64("layer_norm_eps")?.unwrap_or(1e-6) as f32;
    let tower_act = act(k.str("hidden_act")?.unwrap_or("gelu"))?;
    if k.bool("use_swiglu_ffn", false)? {
        return err("vision_config: use_swiglu_ffn, where the tower's MLPs are of two products with an activation between");
    }
    if !k.bool("qkv_bias", true)? {
        return err("vision_config: qkv_bias false, where the tower's products have biases");
    }
    if k.opt_f64("layerscale_value")?.is_some_and(|x| x != 1.0) {
        return err("vision_config: a layerscale_value other than 1, which the release's tensors do not hold");
    }
    // (the tower's settings that change nothing it computes for an image: the processor's bounds and normalization (made external), training's
    // dropouts and initialization, the summary's tokens, the video's frames (video is not read), the trained size, the teachers' settings)
    for key in [
        "args",
        "attention_probs_dropout_prob",
        "drop_path_rate",
        "dtype",
        "hidden_dropout_prob",
        "image_size",
        "initializer_range",
        "max_num_patches",
        "min_num_patches",
        "norm_mean",
        "norm_std",
        "summary_idxs",
        "video_temporal_patch_size",
    ] {
        k.raw(key);
    }
    k.finish()?;
    let side = if patch > 0 { largest / patch } else { 0 };
    let ds = top("downsample_ratio").and_then(Value::as_f64).unwrap_or(0.5);
    let merge = (1.0 / ds).round() as usize;
    if [hidden, n, heads, patch, side, inter, merge].contains(&0) || hidden % heads != 0 || channels != 3 || (1.0 / merge as f64 - ds).abs() > 1e-9 {
        return err(format!(
            "vision_config: a tower of {n} layers of {heads} heads over {hidden}, patches of {patch} of {channels} channels, a table of {side} a side, a downsample ratio of {ds}: not a tower of this kind"
        ));
    }
    if top("ps_version").is_some_and(|v| v.as_str() != Some("v2")) || top("vit_hidden_size").is_some_and(|v| v.as_u64() != Some(hidden as u64)) {
        return err("ps_version or vit_hidden_size: a pixel shuffle other than the release's (v2) or a tower of another width");
    }
    let proj_hidden = top("projector_hidden_size").and_then(Value::as_u64).unwrap_or(4096) as usize;
    // (the tower's final LayerNorm: where the text model has draft layers, as transformers' class builds it; the release's own key says so where it has it)
    let mtp = c.text.get("num_nextn_predict_layers").and_then(Value::as_u64).unwrap_or(0) > 0;
    let final_norm = top("vision_final_layernorm").and_then(Value::as_bool).unwrap_or(mtp);
    let image_token = match top("img_context_token_id").or(top("image_token_id")).and_then(Value::as_u64) {
        Some(t) if (t as usize) < d.desc.vocab => t as u32,
        t => return err(format!("img_context_token_id {t:?}: an image's token must be the vocabulary's")),
    };
    let out = d.desc.hidden;
    let m = hidden * merge * merge;
    let mut shapes = std::mem::take(&mut d.shapes);
    let own = names::roles(part::RADIO_TOWER, "", 0, |r| final_norm || !r.starts_with("proj_norm"));
    shape_roles(
        &mut shapes,
        &own,
        &[
            ("patch", vec![hidden, channels * patch * patch]),
            ("pos", vec![1, side * side, hidden]),
            ("prefix", vec![prefix, hidden]),
            ("proj_norm", vec![hidden]),
            ("proj_norm_bias", vec![hidden]),
            ("proj_merged_norm", vec![m]),
            ("proj_up", vec![proj_hidden, m]),
            ("proj_down", vec![out, proj_hidden]),
        ],
    );
    let roles: Vec<Vec<(String, Source)>> = (0..n)
        .map(|l| {
            let r = names::roles(part::RADIO_TOWER_LAYER, &format!("{}.{l}", part::RADIO_TOWER_AT), 0, all);
            shape_roles(
                &mut shapes,
                &r,
                &[
                    ("norm_in", vec![hidden]),
                    ("norm_in_bias", vec![hidden]),
                    ("qkv", vec![3 * hidden, hidden]),
                    ("qkv_bias", vec![3 * hidden]),
                    ("o", vec![hidden, hidden]),
                    ("o_bias", vec![hidden]),
                    ("norm_ffn", vec![hidden]),
                    ("norm_ffn_bias", vec![hidden]),
                    ("up", vec![inter, hidden]),
                    ("up_bias", vec![inter]),
                    ("down", vec![hidden, inter]),
                    ("down_bias", vec![hidden]),
                ],
            );
            r
        })
        .collect();
    d.shapes = shapes;
    let layer = TowerLayer { mixer: TowerMixer::Windowed { heads, act: tower_act, theta: 0.0, window: 0 }, inter, eps };
    d.tower = Some(TowerDesc {
        patches: Patches { channels, patch, frames: 1, merge, frame_major: false, channel_last: false },
        hidden,
        embed: PatchEmbed::LinearCropTable { side, prefix },
        layers: vec![layer; n],
        projector: TowerOut::Shuffle(Shuffle { norm_eps: final_norm.then_some(eps), rms_eps: 1e-5, hidden: proj_hidden, act: Act::Relu2, out }),
        splice: Splice { image_token, place: "<image>", positions: ImagePositions::Sequence, marks: Some(["<img>", "</img>"]), after_norm: false },
        tiles: None,
        slices: None,
        crops: None,
        views: None,
    });
    d.vision = Some(VisionRoles { own, blocks: roles });
    d.unread.retain(|u| !["vision_model.", "vision_projector.", "mlp1."].contains(&u.as_str()));
    d.unread.extend(part::RADIO_UNREAD.iter().map(|u| u.to_string()));
    Ok(d)
}

/// The Nemotron omni wrapper's own keys (`nemotron_omni`), which the text model does not read: the text model's and the towers' configs, under the
/// releases' names and transformers'; the placeholder tokens; the image's tiling, normalization and pixel shuffle; the projector's widths; the video
/// sampling; the chat template's and the processor's names.
const NEMOTRON_OMNI_KEYS: &[&str] = &[
    "llm_config",
    "text_config",
    "vision_config",
    "sound_config",
    "audio_config",
    "img_context_token",
    "img_context_token_id",
    "image_token_id",
    "video_context_token",
    "video_context_token_id",
    "video_token_id",
    "sound_context_token",
    "sound_context_token_id",
    "audio_token_id",
    "downsample_ratio",
    "force_image_size",
    "image_tag_type",
    "norm_mean",
    "norm_std",
    "patch_size",
    "processor_class",
    "projector_hidden_size",
    "ps_version",
    "template",
    "tie_word_embeddings",
    "use_thumbnail",
    "video_pruning_rate",
    "video_temporal_patch_size",
    "vit_hidden_size",
    "vision_hidden_size",
    "vision_final_layernorm",
];

/// Nemotron 3 (`nemotron_h`, `NemotronHForCausalLM`): a layer is one block, `x + mixer(norm(x))`, its mixer named by the pattern:
/// Mamba-2 (`M`), attention without any position embedding (`*`), or a mixture of experts (`E`) whose routed experts run in a latent
/// (two projections around them; none where `moe_latent_size` is null) with a shared expert on the full vector. The router is
/// DeepSeek-V3's: sigmoid scores, a bias for the choice, the chosen scores normed and times `routed_scaling_factor`. The pattern is
/// `hybrid_override_pattern`, or a list of types (`layers_block_type`). The draft head (`mtp.*`, `mtp_layers_block_type`) is one of the joined form
/// (`kinds::MtpInput::Joined`), its blocks the model's kinds.
///
/// A puzzle config (`mt` `nemotron_h_puzzle`, NemotronHPuzzleForCausalLM: Nemotron 3.5 Bolt's text model) is the same model with layers that differ:
/// `block_configs` holds a dict a layer, and a mixture-of-experts layer's dict gives its own count of experts, their width inside and how many a token
/// takes, in the place of the config's keys (SGLang's configs/nemotron_h.py `get_nemotron_h_config_for_layer`; vLLM's nemotron_h.py calls the same
/// hook a layer). Each such layer is its own `Moe`, and every level but hummingbird takes each by its own numbers
/// (`kinds::Mamba2::MOE_LAYERS_DIFFER_HB_NOT_RUN`).
fn nemotron_h(tc: &Map<String, Value>, cv: &Convention, mt: &str) -> Result<Described> {
    let k = Keys::new(tc, "nemotron_h");
    let puzzle = mt == "nemotron_h_puzzle";
    let (d, vocab) = (k.usize("hidden_size")?, k.usize("vocab_size")?);
    let tied = k.bool("tie_word_embeddings", false)?;
    // (one eps for the layers' norms, the final norm and the Mamba-2 gated norm; a config with two that differ does not say which is whose)
    let eps = match (k.opt_f64("layer_norm_epsilon")?, k.opt_f64("norm_eps")?) {
        (Some(a), Some(b)) if a != b => return err(format!("nemotron_h: layer_norm_epsilon {a} and norm_eps {b} differ")),
        // (the reference engines read `layer_norm_epsilon` alone, 1e-5 where it is absent: a config that says another number under `norm_eps` only
        // would run at 1e-5 in them, so it is refused here, not run at its `norm_eps`)
        (None, Some(b)) if b != 1e-5 => {
            return err(format!("nemotron_h: norm_eps {b} with no layer_norm_epsilon, which is the key the norms' eps is read from"))
        }
        (a, b) => a.or(b),
    };
    // (a puzzle config writes the same eps under a third name)
    let eps = match (eps, if puzzle { k.opt_f64("rms_norm_eps")? } else { None }) {
        (Some(a), Some(b)) if a != b => return err(format!("nemotron_h: rms_norm_eps {b} and the layers' norm eps {a} differ")),
        (a, b) => a.or(b).unwrap_or(1e-5) as f32,
    };
    let kinds: Vec<char> = if let Some(p) = k.str("hybrid_override_pattern")? {
        p.chars().collect()
    } else if let Some(a) = k.raw("layers_block_type").or(k.raw("layer_types")).and_then(|v| v.as_array()) {
        a.iter()
            .map(|x| match x.as_str() {
                Some("mamba" | "linear_attention") => Ok('M'),
                Some("attention" | "full_attention") => Ok('*'),
                Some("moe") => Ok('E'),
                other => err(format!("nemotron_h: a layer of type {other:?} is not supported (mamba, attention, moe)")),
            })
            .collect::<Result<_>>()?
    } else {
        return err("nemotron_h: no hybrid_override_pattern");
    };
    (k.raw("layers_block_type"), k.raw("layer_types"));
    if let Some(c) = kinds.iter().find(|c| !"M*E".contains(**c)) {
        return err(format!("nemotron_h: a layer {c:?} in hybrid_override_pattern is not supported (M, * and E)"));
    }
    if kinds.is_empty() || k.opt_usize("num_hidden_layers")?.is_some_and(|n| n != kinds.len()) {
        return err(format!("nemotron_h: {} layers in the pattern, num_hidden_layers {:?}", kinds.len(), tc.get("num_hidden_layers")));
    }
    // settings the description does not take otherwise
    for (key, want) in [
        ("use_bias", Value::Bool(false)),
        ("mlp_bias", Value::Bool(false)),
        ("attention_bias", Value::Bool(false)),
        ("mamba_proj_bias", Value::Bool(false)),
        ("use_conv_bias", Value::Bool(true)),
        ("residual_in_fp32", Value::Bool(false)),
        ("mamba_hidden_act", Value::from("silu")),
        ("mamba_ssm_cache_dtype", Value::from("float32")),
    ] {
        k.expect(key, &want)?;
    }
    // (when the shared experts' work overlaps the routed experts' exchange between GPUs: a schedule, not arithmetic; the releases say true, the transformers
    // default; either is read)
    k.bool("moe_shared_expert_overlap", true)?;
    if k.raw("sliding_window").is_some() {
        return err("nemotron_h: a sliding window is not supported");
    }
    // (read and without effect: the attention has no position embedding; the time steps' range and floor and the rescaling are how the weights were
    // first set; the kernels and the logits kept are transformers' own choices; no layer of the pattern is a plain MLP. One difference, not measured: transformers'
    // modeling also takes `time_step_min` as the floor of the step (`time_step_limit = (time_step_min, inf)`), where vLLM's and SGLang's Mamba-2 pass (0, inf)
    // whatever the config says; the engine does what those two do)
    for x in [
        "rope_theta",
        "partial_rotary_factor",
        "time_step_floor",
        "time_step_max",
        "time_step_min",
        "time_step_rank",
        "time_step_scale",
        "time_step_limit",
        "rescale_prenorm_residual",
        "use_mamba_kernels",
        "num_logits_to_keep",
        "intermediate_size",
    ] {
        k.raw(x);
    }
    // (the draft head's, multi-token prediction: `num_nextn_predict_layers` steps, each the layers `mtp_layers_block_type` lists (["attention", "moe"] where
    // the config says none, as the family's config class has it), or `mtp_hybrid_override_pattern`, the same list as a string ("*E"), an older config's; a
    // config without a head may fill the key in too: it counts for nothing with `num_nextn_predict_layers` 0)
    let head_kinds: Vec<char> = match (k.raw("mtp_layers_block_type"), k.raw("mtp_hybrid_override_pattern")) {
        (Some(Value::Array(a)), _) => a
            .iter()
            .map(|x| match x.as_str() {
                Some("mamba" | "linear_attention") => 'M',
                Some("attention" | "full_attention") => '*',
                Some("moe") => 'E',
                _ => '?',
            })
            .collect(),
        (_, Some(Value::String(p))) => p.chars().collect(),
        _ => vec!['*', 'E'],
    };
    let has = |c: char| kinds.contains(&c);
    let mamba = if has('M') {
        let (heads, head_dim, groups) = (k.usize("mamba_num_heads")?, k.usize("mamba_head_dim")?, k.usize("n_groups")?);
        if heads == 0 || groups == 0 || !heads.is_multiple_of(groups) {
            return err(format!("nemotron_h: {heads} Mamba-2 heads in {groups} groups"));
        }
        // (the inner width is the heads' channels; `expand` is not what sets it: the toy model of the GPU check has 64 heads of 64 on a width of 256)
        k.raw("expand");
        Some(Mamba2 {
            heads,
            head_dim,
            state: k.usize("ssm_state_size")?,
            groups,
            conv: k.usize("conv_kernel")?,
            chunk: k.opt_usize("chunk_size")?.unwrap_or(128),
            norm_eps: eps,
        })
    } else {
        for x in ["mamba_num_heads", "mamba_head_dim", "n_groups", "expand", "ssm_state_size", "conv_kernel", "chunk_size"] {
            k.raw(x);
        }
        None
    };
    let attn = {
        let (heads, kv) = (k.usize("num_attention_heads")?, k.usize("num_key_value_heads")?);
        if heads == 0 || kv == 0 || !heads.is_multiple_of(kv) {
            return err(format!("nemotron_h: {heads} query heads to {kv} KV heads"));
        }
        // (the config class's head where the key is absent is 128 whatever the width, not hidden / heads)
        let hd = k.opt_usize("head_dim")?.unwrap_or(if puzzle { d / heads } else { 128 });
        Attn {
            heads,
            kv_heads: kv,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: None,
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).powf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::Flash,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        }
    };
    let moe_keys =
        ["n_routed_experts", "num_experts_per_tok", "moe_intermediate_size", "moe_shared_expert_intermediate_size", "moe_latent_size", "mlp_hidden_act"];
    // (a puzzle config's layers: `block_configs` holds a dict a layer whose keys take the place of the config's own for that layer, as the family's
    // readers apply them (SGLang's `get_nemotron_h_config_for_layer`, the hook vLLM's layers call): the layer's type, which must be the pattern's, and
    // a mixture-of-experts layer's count of experts, their width inside and how many a token takes. A key of another name is refused by name)
    let per_layer: Vec<Map<String, Value>> = if puzzle {
        let Some(list) = k.raw("block_configs").and_then(Value::as_array) else {
            return err("nemotron_h_puzzle: no block_configs (a dict a layer)");
        };
        if list.len() != kinds.len() {
            return err(format!("nemotron_h_puzzle: {} block_configs for {} layers", list.len(), kinds.len()));
        }
        let mut out = Vec::new();
        for (l, (b, kind)) in list.iter().zip(&kinds).enumerate() {
            let Some(o) = b.as_object() else { return err(format!("nemotron_h_puzzle: block_configs[{l}] = {b} is not a dict")) };
            let is = match o.get("block_type").and_then(Value::as_str) {
                Some("mamba" | "linear_attention") => 'M',
                Some("attention" | "full_attention") => '*',
                Some("moe") => 'E',
                other => return err(format!("nemotron_h_puzzle: block_configs[{l}] is of type {other:?} (mamba, attention, moe)")),
            };
            if is != *kind {
                return err(format!("nemotron_h_puzzle: block_configs[{l}] is a layer {is:?}, where the pattern has {kind:?}"));
            }
            let own = ["block_type", "n_routed_experts", "moe_intermediate_size", "num_experts_per_tok"];
            if let Some(key) = o.keys().find(|key| !own.contains(&key.as_str()) || (is != 'E' && *key != "block_type")) {
                return err(format!(
                    "nemotron_h_puzzle: block_configs[{l}] sets {key} for a layer {is:?} (only a mixture-of-experts layer's n_routed_experts, \
                     moe_intermediate_size and num_experts_per_tok are read a layer)"
                ));
            }
            out.push(o.clone());
        }
        // (the keys that vary by layer, as the config lists them; the draft head's own dicts and its count, the head left as `mtp.` is; the largest count
        // of experts under two names; training's weights; the name of the checkpoint's prefix in the framework it was trained in)
        for x in [
            "blockwise_members",
            "mtp_block_configs",
            "mtp_num_hidden_layers",
            "num_experts",
            "num_local_experts",
            "aux_loss_alpha",
            "router_aux_loss_coef",
            "_megatron_bridge_hf_prefix",
        ] {
            k.raw(x);
        }
        k.expect("scoring_func", &Value::from("sigmoid"))?;
        k.expect("use_qk_norm", &Value::Bool(false))?;
        k.expect("hidden_act", &Value::from("relu2"))?;
        out
    } else {
        vec![Map::new(); kinds.len()]
    };
    // (a layer's value of a key: its dict's, else the config's own; a mixture-of-experts layer with neither is refused by the key's name)
    let layer_usize = |l: usize, key: &str, base: Option<usize>| -> Result<usize> {
        match per_layer[l].get(key) {
            Some(v) => v.as_u64().map(|x| x as usize).ok_or_else(|| Error(format!("nemotron_h_puzzle: block_configs[{l}]: {key} = {v} is not a count"))),
            None => base.ok_or_else(|| Error(format!("nemotron_h: no {key}"))),
        }
    };
    // (each mixture-of-experts layer's kind and its experts' width inside; the shared expert's width is the model's)
    let mut moes: Vec<Option<(Moe, usize)>> = vec![None; kinds.len()];
    let mut shared_inter = 0;
    if has('E') {
        let base = (k.opt_usize("n_routed_experts")?, k.opt_usize("num_experts_per_tok")?, k.opt_usize("moe_intermediate_size")?);
        for g in ["n_group", "topk_group", "n_shared_experts"] {
            k.expect(g, &Value::from(1))?;
        }
        shared_inter = k.usize("moe_shared_expert_intermediate_size")?;
        let mlp = Mlp {
            act: act(k.str("mlp_hidden_act")?.unwrap_or("relu2"))?,
            gated: false,
            bias: false,
            clamp: None,
            scales: None,
            norm: None,
            out_scale: false,
            conv: None,
        };
        let (renorm, scale) = (k.bool("norm_topk_prob", true)?, k.opt_f64("routed_scaling_factor")?.unwrap_or(1.0) as f32);
        let latent = k.opt_usize("moe_latent_size")?.filter(|&l| l > 0);
        for l in (0..kinds.len()).filter(|&l| kinds[l] == 'E') {
            let (experts, top_k) = (layer_usize(l, "n_routed_experts", base.0)?, layer_usize(l, "num_experts_per_tok", base.1)?);
            let inter = layer_usize(l, "moe_intermediate_size", base.2)?;
            if top_k == 0 || top_k > experts || inter == 0 {
                return err(format!("nemotron_h: layer {l}: {top_k} experts a token of {experts}, each {inter} wide"));
            }
            let moe = Moe {
                router: Router {
                    score: RouterScore::Sigmoid,
                    logit_scale: 1.0,
                    bias: true,
                    groups: None,
                    top_k,
                    renorm,
                    scale,
                    hash: false,
                    routers: 1,
                    expert_scale: false,
                    bias_on_logits: false,
                    groups_zero: false,
                    learned_scale: false,
                    rounded: false,
                    capacity: None,
                },
                experts,
                expert: mlp,
                shared: Some(mlp),
                shared_gate: false,
                shared_average: false,
                experts_from: None,
                latent: latent.map(|dim| Latent { dim, norm_in: None, expert_norm: None, norm_out: None }),
                zero_experts: 0,
                input_of: None,
                sink: 0,
                out_norm: None,
                conv: None,
            };
            moes[l] = Some((moe, inter));
        }
    } else {
        for x in moe_keys.iter().chain(&["n_group", "topk_group", "n_shared_experts", "norm_topk_prob", "routed_scaling_factor"]) {
            k.raw(x);
        }
    }
    let mtp_layers = k.opt_usize("num_nextn_predict_layers")?.unwrap_or(0);
    let n = Norm::rms(eps);
    let (mut blocks, mut roles, mut shapes) = (Vec::new(), Vec::new(), std::collections::BTreeMap::new());
    // (a layer of kind `c` under the path `p`, a mixture of experts' as `moe` gives it, its roles, and their shapes said: the model's and the draft head's)
    let layer = |c: char, p: &str, moe: &Option<(Moe, usize)>, shapes: &mut std::collections::BTreeMap<String, Vec<usize>>| {
        // (the shapes: each matrix [rows, columns] as the heads and widths make it, each norm, bias and per-head value its width)
        let (body, r, want) = match (c, &mamba, moe) {
            ('M', Some(mb), _) => {
                let (nh, inner) = (mb.heads, mb.heads * mb.head_dim);
                let cd = inner + 2 * mb.groups * mb.state;
                let want = vec![
                    ("in", vec![inner + cd + nh, d]),
                    ("conv", vec![cd, 1, mb.conv]),
                    ("conv_bias", vec![cd]),
                    ("a_log", vec![nh]),
                    ("d", vec![nh]),
                    ("dt_bias", vec![nh]),
                    ("norm", vec![inner]),
                    ("o", vec![d, inner]),
                ];
                (Body::Mixer(Mixer::Mamba2(mb.clone())), names::roles(part::NH_MAMBA, p, 0, all), want)
            }
            // (no latent: the experts read the model's width, and there are no projections around them)
            ('E', _, Some((me, inter))) => {
                let ((inter, shared), lat) = ((*inter, shared_inter), me.latent.as_ref().map_or(0, |x| x.dim));
                let w = if lat > 0 { lat } else { d };
                let want = vec![
                    ("router", vec![me.experts, d]),
                    ("choice_bias", vec![me.experts]),
                    ("latent_down", vec![lat, d]),
                    ("latent_up", vec![d, lat]),
                    ("shared_up", vec![shared, d]),
                    ("shared_down", vec![d, shared]),
                    ("experts_up", vec![inter, w]),
                    ("experts_down", vec![w, inter]),
                ];
                let r = names::roles(part::NH_MOE, p, me.experts, |x| me.latent.is_some() || !x.starts_with("latent_"));
                (Body::Ffn(Ffn::Moe(me.clone())), r, want)
            }
            _ => {
                let (q, kv) = (attn.heads * attn.head_dim, attn.kv_heads * attn.head_dim);
                let want = vec![("q", vec![q, d]), ("k", vec![kv, d]), ("v", vec![kv, d]), ("o", vec![d, q])];
                (Body::Mixer(Mixer::Attention(attn.clone())), names::roles(part::NH_ATTN, p, 0, all), want)
            }
        };
        shape_roles(shapes, &r, &want);
        shape_roles(shapes, &r, &[("norm_in", vec![d])]);
        (Block { norm_in: n, body, norm_out: None, residual: Residual::Add }, r)
    };
    for (l, &c) in kinds.iter().enumerate() {
        let (b, r) = layer(c, &cv.layer("", l), &moes[l], &mut shapes);
        blocks.push(b);
        roles.push(r);
    }
    // the draft head (`MtpInput::Joined`; vLLM's and SGLang's nemotron_h_mtp.py): its layers under `mtp.layers.` as the model's kinds, its front's two norms and
    // their product in the first, its final norm in the last; its experts the model's, as every mixture-of-experts layer's are where the layers do not
    // differ. A head of several steps, one with a Mamba-2 layer (a state of its own beside the model's), or a puzzle config's (`mtp_block_configs`: its
    // experts have numbers of their own) is counted and left by name
    let head_moe = moes.iter().flatten().next().cloned();
    let runs = !head_kinds.is_empty() && head_kinds.iter().all(|&c| c == '*' || (c == 'E' && head_moe.is_some()));
    let (mut mtp, mut mtp_roles) = (Vec::new(), Vec::new());
    if mtp_layers == 1 && runs && !puzzle {
        let at = |j: usize| format!("{}mtp.layers.{j}", cv.layers.trim_end_matches("backbone.layers."));
        let (b, r): (Vec<Block>, Vec<_>) = head_kinds.iter().enumerate().map(|(j, &c)| layer(c, &at(j), &head_moe, &mut shapes)).unzip();
        let mut own = names::roles(part::NH_MTP_FIRST, &at(0), 0, all);
        own.extend(names::roles(part::NH_MTP_LAST, &at(head_kinds.len() - 1), 0, all));
        shape_roles(&mut shapes, &own, &[("eh_proj", vec![d, 2 * d]), ("norm_embed", vec![d]), ("norm_hidden", vec![d]), ("final_norm", vec![d])]);
        mtp.push(MtpHead { blocks: b, norm_embed: n, norm_hidden: n, final_norm: n, dspark: None, input: MtpInput::Joined });
        mtp_roles.push((r, own));
    }
    let desc = ModelDesc {
        hidden: d,
        vocab,
        embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
        blocks,
        final_norm: n,
        head: Head { tied, softcap: None, scale: 1.0, collapse: Collapse::None, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
        mtp,
        vision: None,
        rope: None,
    };
    let mut out = finish(&k, desc, cv, "", roles, mtp_layers)?;
    shapes.insert(out.embed.clone(), vec![vocab, d]);
    shapes.insert(out.final_norm.clone(), vec![d]);
    if let Some(h) = &out.head {
        shapes.insert(h.clone(), vec![vocab, d]);
    }
    (out.shapes, out.mtp) = (shapes, mtp_roles);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module of a config's list is found by whole names, as by the text compared in full.
    #[test]
    fn a_module_of_a_list_is_found_by_whole_names() {
        let modules = [
            "model.layers.3.mlp.gate",
            "model.layers.31.mlp.gate",
            "lm_head",
            "model.layers.3.my_mlp.gate",
            "model.norm",
            "mlp",
            "a.mlp",
            "mlp.a",
            "",
            ".",
            "mlp.",
        ];
        let listed = ["mlp.gate", "gate", "model.layers.3", "model", "lm_head", "mlp", "head", "", "model.layers.3.mlp.gate", "layers.3", "."];
        for s in listed {
            for m in modules {
                let in_full = m == s || m.ends_with(&format!(".{s}")) || m.starts_with(&format!("{s}."));
                assert_eq!(names_it(s, m), in_full, "{s:?} in {m:?}");
            }
        }
        assert!(
            names_it("mlp.gate", modules[0])
                && names_it("model.layers.3", modules[0])
                && !names_it("model.layers.3", modules[1])
                && !names_it("mlp.gate", modules[3])
        );
    }

    /// The description that a plan asks for again is the one it had, and that of another config, or of the same one changed, is its own.
    #[test]
    fn a_description_is_kept_for_the_same_config_alone() {
        let of = |layers: usize| {
            let text = format!(
                r#"{{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": {layers}, "num_attention_heads": 4,
                    "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": false, "hidden_act": "silu"}}"#
            );
            ModelConfig::parse(&text).unwrap()
        };
        let (two, three) = (of(2), of(3));
        let first = described(&two).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &described(&of(2)).unwrap()), "the same keys, parsed again");
        assert_eq!(format!("{:?}", first.desc), format!("{:?}", describe_config(&two).unwrap().desc));
        assert_ne!(described(&three).unwrap().desc.blocks.len(), first.desc.blocks.len());
        let mut changed = two.clone();
        changed.top.insert("vocab_size".into(), 1024.into());
        changed.text.insert("vocab_size".into(), 1024.into());
        assert!(described(&two).is_ok() && !changed.same(&two));
        assert!(!std::sync::Arc::ptr_eq(&described(&changed).unwrap(), &described(&two).unwrap()));
    }
}
