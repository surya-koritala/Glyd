//! Hunyuan's layout (Hy4 Flash, `hy_v4_flash`) on the executor: the latent attention with its sinks, over the tokens its indexer of groups picks or, on a
//! sliding layer, in its window, on four residual streams that do not mix (`lower::latent_streams`), the feed-forward a dense MLP or a block of experts in
//! a latent of its own projections (`experts::block`), every expert on the GPU; the n-gram memory before the layers that have one, its tables on the host
//! where its kind holds them (`tables`), its compressed vocabulary the checkpoint's int32 tensor and its other small tensors read as stored into fp32; the
//! hyper-head and the final norm. The drafter and the vision tower are the description's to leave: it has neither.

use super::{Dyn, ModelDesc, Opts, Placing, Stage};
use crate::ffi::{err, Error, Result};
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::Described;
use std::path::Path;

/// The model in `dir`, every layer on the options' GPU.
pub fn load(dir: &Path, o: &Opts) -> Result<Dyn> {
    let m = ModelConfig::load(dir)?;
    let layers = ends(dir, &m)?.0;
    stage(dir, &m, o, Stage::whole(layers), None)
}

/// The model's description, its label, its end tokens (generation_config.json's, else the config's) and its most positions.
fn config(dir: &Path, cfg: &ModelConfig) -> Result<(Described, String, Vec<i64>, usize)> {
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, cfg)?;
    let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok();
    let mut eos = crate::runtime::config::eos_ids(&cfg.text, generation.as_deref());
    if eos.is_empty() {
        eos = crate::runtime::config::eos_ids(&cfg.top, None);
    }
    let max_pos = cfg.shared.max_position_embeddings.ok_or_else(|| Error("no max_position_embeddings".into()))?;
    Ok((kinds, label, eos, max_pos))
}

/// The layers and end tokens of the model in `dir` (the dynamic route's `Loader::ends`): a layer is an attention block and a feed-forward block, an n-gram
/// memory before some: a layer a feed-forward block.
pub fn ends(dir: &Path, m: &ModelConfig) -> Result<(usize, Vec<i64>)> {
    let (kinds, _, eos, _) = config(dir, m)?;
    Ok((kinds.desc.blocks.iter().filter(|b| matches!(b.body, crate::runtime::kinds::Body::Ffn(_))).count(), eos))
}

/// The description of the model in `dir` lowered for stage `st` (`lower::latent_streams`).
pub fn lowered(dir: &Path, m: &ModelConfig, st: &Stage) -> Result<ModelDesc> {
    let (kinds, label, eos, max_pos) = config(dir, m)?;
    super::lower::latent_streams(&kinds, eos, max_pos, st).map_err(|e| e.context(&label))
}

/// The dynamic route's stage of the model (src/dynamic/split.rs `StageLoad`): stage `st`'s layers, each block of experts the Moe kind's (`experts::block`:
/// its router with its choice bias, its experts on the latent of its own projections, its shared expert on the full vector) at the options' level, every
/// expert on its GPU, or in the expert cache as `caching` says where it is given (as the dense layout's loader takes one, `dense::load_cached`); the
/// stage's last layers' matrices in the computer's memory where it says so. No GPU has run a caching of this layout.
pub fn stage(dir: &Path, m: &ModelConfig, o: &Opts, st: Stage, caching: Option<&crate::hbg_store::HbCaching>) -> Result<Dyn> {
    let (kinds, label, eos, max_pos) = config(dir, m)?;
    // (a model the lowering holds to the positions within which its indexers keep every key, Hy4's first release where its readers' epsilons differ: a
    // longer context is refused here, in words, before anything is loaded)
    if let Some(most) = super::lower::whole_within(&kinds).filter(|&most| o.ctx > most) {
        return err(format!("{label}: {}", super::lower::past_whole(o.ctx, most, super::lower::whole_why(&kinds))));
    }
    let d = super::lower::latent_streams(&kinds, eos, max_pos, &st).map_err(|e| e.context(&label))?;
    if caching.is_some() && super::experts::of_ffn_layers(&kinds, st.layers).next().is_none() {
        return err(format!("{label}: it has no experts to keep in the expert cache"));
    }
    let store = caching.map(crate::hbg_store::store_for);
    // (experts a release stores quantized, by the scales its description names: dequantised as they are read)
    let stored = kinds.stored();
    let held = super::experts::Held {
        hb: None,
        cache: caching.zip(store.as_ref()),
        ordinal: o.device,
        f8: None,
        family: m.family(),
        codebooks: None,
        codes: None,
        stored: Some(&stored),
        saved: None,
    };
    let hidden = kinds.desc.hidden;
    let experts = |ck: &glyd_gpu::safetensors::Checkpoint, level: crate::weights::Layout| -> Result<Vec<Box<dyn super::experts::MoeBlock>>> {
        super::experts::of_ffn_layers(&kinds, st.layers)
            .map(|(ix, moe, roles)| {
                crate::status::STATUS.beat(); // (a block of experts takes seconds to read)
                super::experts::block(moe, roles, hidden, ck, level, (ix, &held))
            })
            .collect()
    };
    let placing = Placing { across: true, ram: crate::dense_ram::Placer::last(st.layers.0, st.layers.1, caching.map_or(0, |x| x.dense)), ..Default::default() };
    Dyn::new_placed(dir, m, d, None, st, o, &experts, &placing).map_err(|e| e.context(&label))
}
