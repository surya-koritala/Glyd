//! AliceAI's layout (`alice_ai`) on the executor: the Kimi delta attention (its forget gate with no lower bound) or the gated full attention of heads of
//! 256, then a block of sigmoid-routed experts beside a gated shared expert (`experts::block`), every block's input the depth mix over the groups of
//! layers before it, normed by one plus its weight (`lower::depth_gated`); the final depth mix, the final norm and the head. Loaded by the executor's
//! loader from the lowered description, which names every matrix and small tensor; the draft layer is the description's to leave by name.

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

/// The layers and end tokens of the model in `dir` (the dynamic route's `Loader::ends`): a layer is a mixer block and a block of experts.
pub fn ends(dir: &Path, m: &ModelConfig) -> Result<(usize, Vec<i64>)> {
    let (kinds, _, eos, _) = config(dir, m)?;
    Ok((kinds.desc.blocks.len() / 2, eos))
}

/// The description of the model in `dir` lowered for stage `st` (`lower::depth_gated`).
pub fn lowered(dir: &Path, m: &ModelConfig, st: &Stage) -> Result<ModelDesc> {
    let (kinds, label, eos, max_pos) = config(dir, m)?;
    super::lower::depth_gated(&kinds, eos, max_pos, st).map_err(|e| e.context(&label))
}

/// The dynamic route's stage of the model (src/dynamic/split.rs `StageLoad`): stage `st`'s layers, each block of experts the Moe kind's (`experts::block`:
/// its router with its choice bias, its experts as the checkpoint stacks them, its gated shared expert) at the options' level, every expert on its GPU,
/// or in the expert cache as `caching` says where it is given (src/tiering.rs: its places a layer on the GPU, every expert in the computer's memory),
/// the stage's last layers' matrices in the computer's memory where it says so. No GPU has run this layout.
pub fn stage(dir: &Path, m: &ModelConfig, o: &Opts, st: Stage, caching: Option<&crate::hbg_store::HbCaching>) -> Result<Dyn> {
    let (kinds, label, eos, max_pos) = config(dir, m)?;
    let d = super::lower::depth_gated(&kinds, eos, max_pos, &st).map_err(|e| e.context(&label))?;
    if caching.is_some() && super::experts::of_layers(&kinds, st.layers, 2).next().is_none() {
        return err(format!("{label}: it has no experts to keep in the expert cache"));
    }
    let store = caching.map(crate::hbg_store::store_for);
    let held = super::experts::Held {
        hb: None,
        cache: caching.zip(store.as_ref()),
        ordinal: o.device,
        f8: None,
        family: m.family(),
        codebooks: None,
        codes: None,
        stored: None,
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
    let placing = Placing { across: true, ram: crate::dense_ram::Placer::last(st.layers.0, st.layers.1, caching.map_or(0, |x| x.dense)), ..Default::default() };
    Dyn::new_placed(dir, m, d, None, st, o, &experts, &placing).map_err(|e| e.context(&label))
}
