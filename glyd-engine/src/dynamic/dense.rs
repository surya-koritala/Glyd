//! Every pre-norm dense decoder of the config types the description builder's `llama` builder reads (`runtime::describe::LLAMA`) on the
//! executor (R3c, #139), but one with an attention bias or a scaled rope, which `lower::dense` refuses by name though `is_dense` says yes to its
//! config: the config's layer kinds lowered to the shared operations (`lower::dense`: the attention kind, the gated SiLU MLP, the RMS norms),
//! loaded by the executor's own loader at any level its products take (penguin's lossless packs, kestrel's, linnet's and wren's), served by the scheduler with
//! paged keys and values (12-bit pages where the tables are set).

use super::{Dyn, ModelDesc, Opts};
use crate::ffi::Result;
use crate::runtime::config::ModelConfig;
use crate::weights::Layout;
use std::path::Path;

/// The executor description's family name.
pub const FAMILY: &str = "plain dense";

/// Whether a config.json's text is one the `llama` builder reads (its text model's type).
pub fn is_dense(text: &str) -> bool {
    ModelConfig::parse(text).is_ok_and(|c| c.is_dense())
}

/// The end tokens (generation_config.json's, else the config's) and the longest context of the model in `dir`, whose config.json is `c`.
pub(crate) fn ends(dir: &Path, c: &ModelConfig) -> (Vec<i64>, usize) {
    let generation = ModelConfig::generation(dir);
    (crate::weights::eos_ids(&c.top, generation.as_deref()), c.shared.max_position_embeddings.unwrap_or(crate::support::DEFAULT_CTX))
}

/// The executor's description of the model in `dir`, from its config.json alone (its tensors' shapes the description's: a packed directory's too).
pub fn lowered(dir: &Path) -> Result<ModelDesc> {
    lowered_of(dir, &ModelConfig::load(dir)?)
}

/// `lowered` of a config.json parsed once.
pub fn lowered_of(dir: &Path, c: &ModelConfig) -> Result<ModelDesc> {
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, c)?;
    let (eos, max_pos) = ends(dir, c);
    super::lower::dense(&kinds, eos, max_pos).map_err(|e| e.context(&label))
}

/// The model in `dir` on the executor: a Hub-format directory packed here at `o.layout` (the GPU's where none), a glyd-v7 directory read as saved.
pub fn load(dir: &Path, o: &Opts) -> Result<Dyn> {
    load_of(dir, &ModelConfig::load(dir)?, o)
}

/// `load` of a config.json parsed once (`m`: `dir`'s). A model whose feed-forwards are mixtures of experts (Mellum's) loads each layer's as the Moe kind's
/// block (`experts::block`: its router, its experts and a shared expert where it has one, at the level of the other matrices), every expert on the GPU.
pub fn load_of(dir: &Path, m: &ModelConfig, o: &Opts) -> Result<Dyn> {
    load_cached(dir, m, o, None)
}

/// `load_of`, its experts in the expert cache where `caching` is given (a plan that keeps them in the computer's memory: src/tiering.rs, its places a
/// layer on the GPU, the cache's layer a block's number among the model's blocks of experts), as the Qwen3.5 layout's loader takes one; and the last
/// layers' matrices in the computer's memory where the caching says so (src/dense_ram.rs: each copied to the GPU before it runs, at any level). A model
/// with no experts refuses every other caching but one of its last layers' matrices alone (`HbCaching::dense_only`: a dense model larger than its GPU).
pub fn load_cached(dir: &Path, m: &ModelConfig, o: &Opts, caching: Option<&crate::hbg_store::HbCaching>) -> Result<Dyn> {
    load_part(dir, m, o, caching, None)
}

/// `load_of`, drafted by the block draft model of a checkpoint of its own in `drafter` (src/dynamic/block.rs), `k` tokens a round: the whole model on one GPU, its experts too where its layers hold
/// any, which leaves the drafter the residual after each of its target layers (`block::taps`).
pub fn load_drafting(dir: &Path, m: &ModelConfig, o: &Opts, drafter: &Path, k: usize) -> Result<Dyn> {
    load_with(dir, m, o, None, None, Some((drafter, k)))
}

/// `load_cached` of a stage of the model's layers (`part`: the first stage holds the embedding, the last the head; none: the whole model): a model cut into
/// stages over GPUs (src/dynamic/split.rs), each stage's experts and its last layers' matrices where the caching says.
pub fn load_part(dir: &Path, m: &ModelConfig, o: &Opts, caching: Option<&crate::hbg_store::HbCaching>, part: Option<super::Stage>) -> Result<Dyn> {
    load_with(dir, m, o, caching, part, None)
}

/// `load_part`, and beside the whole model on one GPU a block draft model of a checkpoint of its own, `drafter`'s directory and its tokens a round.
fn load_with(
    dir: &Path,
    m: &ModelConfig,
    o: &Opts,
    caching: Option<&crate::hbg_store::HbCaching>,
    part: Option<super::Stage>,
    drafter: Option<(&Path, usize)>,
) -> Result<Dyn> {
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
    let (eos, max_pos) = ends(dir, m);
    // (a model a lowering holds to the positions within which its indexers keep every key, `lower::whole_within`: a longer context is refused here,
    // in words, before anything is loaded)
    if let Some(most) = super::lower::whole_within(&kinds).filter(|&most| o.ctx > most) {
        return crate::ffi::err(format!("{label}: {}", super::lower::past_whole(o.ctx, most, super::lower::whole_why(&kinds))));
    }
    let d = super::lower::dense(&kinds, eos, max_pos).map_err(|e| e.context(&label))?;
    // (a model that writes in blocks runs lossless: no level has been made or checked on whole blocks)
    if d.blocks.is_some() {
        if let Some(l) = o.layout.filter(|l| !matches!(l, Layout::Tiered | Layout::Twelve)) {
            return crate::ffi::err(format!("{label}: a text diffusion model at the {} level: it runs lossless alone (penguin)", crate::levels::name_of(l)));
        }
        if crate::hb_pack::HbDir::open(dir)?.is_some() {
            return crate::ffi::err(format!("{label}: a text diffusion model at the hummingbird level: it runs lossless alone (penguin)"));
        }
        if caching.is_some() {
            return crate::ffi::err(format!("{label}: a text diffusion model larger than the GPU: its weights run from the GPU's memory alone"));
        }
    }
    let st = part.unwrap_or_else(|| super::Stage::whole(d.layers.len()));
    // (its blocks of experts numbered as this stage's loader reads them, the stage's alone (`ModelDesc::staged`): a stage after the first read the whole
    // model's numbers into its own list of blocks and stopped, out of its bounds)
    let mut d = d.staged(&st);
    let spec = match drafter {
        Some(_) if caching.is_some() || !(st.first && st.last) => {
            return crate::ffi::err(format!("{label}: a block draft model beside a model that one GPU does not hold whole"));
        }
        Some((at, k)) => Some(super::block::beside(at, k, &kinds, &mut d, o.chunk).map_err(|e| e.context(&label))?),
        None => None,
    };
    if super::experts::of_layers(&kinds, (0, d.layers.len()), 2).next().is_none() {
        return match caching {
            // (on a GPU of a group, every layer across them: its slice of each large matrix, src/dynamic/tp.rs)
            None => {
                let placing = super::Placing { across: spec.is_none(), ..Default::default() };
                Dyn::new_placed(dir, m, d, spec, st, o, &|_, _| Ok(Vec::new()), &placing).map_err(|e| e.context(&label))
            }
            // (a dense model larger than its GPU: its last layers' matrices in the computer's memory, the rest on the GPU)
            Some(c) if c.dense_only() => {
                let placing = super::Placing { across: true, ram: crate::dense_ram::Placer::last(st.layers.0, st.layers.1, c.dense), ..Default::default() };
                Dyn::new_placed(dir, m, d, None, st, o, &|_, _| Ok(Vec::new()), &placing).map_err(|e| e.context(&label))
            }
            Some(_) => crate::ffi::err(format!("{label}: it has no experts to keep in the expert cache")),
        };
    }
    let store = caching.map(crate::hbg_store::store_for);
    // (a hummingbird directory of its experts, src/hb_pack.rs: each layer's routed experts codebook rows of 2 or 3 bits by their use, read by the generic
    // block (`experts::held`, src/moe_hbg.rs) on the GPU or in the expert cache as `caching` says; every other tensor the release's, held lossless)
    let hb = crate::hb_pack::HbDir::open(dir)?;
    let hb_o;
    let o = match &hb {
        Some(_) => {
            if caching.is_some_and(|c| c.dense > 0) {
                return crate::ffi::err(format!("{label}: {}", crate::hb_pack::RAM_NOT_RUN));
            }
            hb_o = Opts { layout: Some(o.layout.filter(|l| matches!(l, Layout::Tiered | Layout::Twelve)).unwrap_or(Layout::Tiered)), ..o.clone() };
            &hb_o
        }
        None => o,
    };
    // (experts a release stores quantized, by the scales its description names: dequantised as they are read, then held at the level as bf16 ones are;
    // but stacks in FP8 with an fp32 scale a block of each expert's matrix (Step5's release), whose weights no bf16 holds: held as released at
    // penguin, the bytes bit for bit and the scales in the product (`experts::F8`), and refused at a block level in words)
    let stored = kinds.stored();
    let f8_on = match super::lower::stacked_f8_blocks(&kinds) {
        true => Some((crate::dev::Dev::new(o.device)?, crate::ffi::Lib::find()?)),
        false => None,
    };
    let f8 = f8_on.as_ref().map(|(dev, lib)| super::experts::F8 { scales: &kinds.scales, dev, lib });
    let held = super::experts::Held {
        hb: hb.as_ref(),
        cache: caching.zip(store.as_ref()),
        ordinal: o.device,
        f8,
        family: m.family(),
        codebooks: None,
        codes: None,
        stored: Some(&stored),
        saved: None,
    };
    let hidden = kinds.desc.hidden;
    let experts = |ck: &glyd_gpu::safetensors::Checkpoint, level: crate::weights::Layout| -> Result<Vec<Box<dyn super::experts::MoeBlock>>> {
        super::experts::of_layers(&kinds, st.layers, 2)
            .map(|(ix, moe, roles)| {
                crate::status::STATUS.beat(); // (a block of experts takes seconds to read)
                super::experts::block(moe, roles, hidden, ck, level, (ix, &held))
            })
            .collect()
    };
    let placing =
        super::Placing { across: true, ram: crate::dense_ram::Placer::last(st.layers.0, st.layers.1, caching.map_or(0, |x| x.dense)), ..Default::default() };
    Dyn::new_placed(dir, m, d, spec, st, o, &experts, &placing).map_err(|e| e.context(&label))
}
