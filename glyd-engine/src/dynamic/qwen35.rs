//! Qwen3.5 (dense: 9B, 27B; Qwen3.6-27B, Qwen3.8-27B) as a description: Gated DeltaNet layers and gated full-attention layers, the (1 + w) norms,
//! the SiLU MLP, the final norm on the last row (models/qwen3_5; the arithmetic is the kernels', as src/kern35.rs names them). It loads from its layer kinds
//! lowered (`lower::qwen35`), the executor's loader reading the tensors the lowered description names (the small matrices dense, the fp32 parameters, the
//! gated norm's weight as vLLM holds it).

#[cfg(any(test, feature = "dev"))]
use super::attn::{AttnOp, GateAt, QkNorm, RopeAt};
use super::block::Drafts;
#[cfg(any(test, feature = "dev"))]
use super::Slot;
use super::{Dyn, ModelDesc, Opts, Placing, Stage};
#[cfg(test)]
use super::{NormW, Op, Ring, Rope};
use crate::dynamic::experts::MoeBlock;
#[cfg(test)]
use crate::ffi::err;
use crate::ffi::{Error, Result};
use crate::qwen35::Kind;
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::Described;
use crate::runtime::kinds::{Body, Ffn};
use crate::weights::Layout;
use glyd_gpu::safetensors::Checkpoint;
use std::path::Path;

pub fn load(dir: &Path, o: &Opts) -> Result<Dyn> {
    load_of(dir, &ModelConfig::load(dir)?, o)
}

/// `load` of a config.json parsed once (`m`: `dir`'s).
pub fn load_of(dir: &Path, m: &ModelConfig, o: &Opts) -> Result<Dyn> {
    stage(dir, m, o, Stage::whole(ends(dir, m)?.0), None)
}

/// `load` with the model's draft head (its MTP layer, `kinds::MtpInput::Joined`: `lower::draft_head`, src/dynamic/head.rs) drafting `k` tokens a round (at
/// most `VERIFY_ROWS` - 1), its matrices and experts held at the model's level. An error where the directory holds none.
pub fn load_drafting(dir: &Path, o: &Opts, k: usize) -> Result<Dyn> {
    load_drafting_of(dir, &ModelConfig::load(dir)?, o, k)
}

/// `load_drafting` of a config.json parsed once (`m`: `dir`'s).
pub fn load_drafting_of(dir: &Path, m: &ModelConfig, o: &Opts, k: usize) -> Result<Dyn> {
    load_drafted_of(dir, m, o, Drafts::Own(k))
}

/// `load_of`, drafted as `by` says: by its own draft head, or by a block draft model of a checkpoint of its own (src/dynamic/block.rs).
pub fn load_drafted_of(dir: &Path, m: &ModelConfig, o: &Opts, by: Drafts) -> Result<Dyn> {
    let st = Stage::whole(ends(dir, m)?.0);
    match with_experts(dir, m) {
        Some((kinds, label)) => load_experts(dir, m, o, st, &kinds, None, Some(by)).map_err(|e| e.context(&label)),
        None => load_dense(dir, m, o, st, 0, Some(by)),
    }
}

/// The dense layout's draft head as a model of its own (`head::alone`), at the model's level: what times its passes for several users (`headcost`).
#[cfg(feature = "dev")]
pub fn load_head(dir: &Path, o: &Opts) -> Result<Dyn> {
    let m = ModelConfig::load(dir)?;
    if with_experts(dir, &m).is_some() {
        return crate::ffi::err(format!("{}: a draft head with experts is not timed alone in this layout", dir.display()));
    }
    let c = crate::qwen35::Config35::load_of(dir, &m)?;
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, &m)?;
    let d = super::head::alone(head_of(&kinds, c.eos.clone(), c.max_pos).map_err(|e| e.context(&label))?)?;
    let st = Stage::whole(d.layers.len());
    Dyn::new_placed(dir, &m, d, None, st, o, &|_, _| Ok(Vec::new()), &Placing::default())
}

/// The draft head of the model `kinds` describes, lowered (`lower::draft_head` of the family's lowering).
fn head_of(kinds: &Described, eos: Vec<i64>, max_pos: usize) -> Result<ModelDesc> {
    super::lower::draft_head(kinds, eos, max_pos, |d: &Described, eos, max_pos| super::lower::qwen35(d, eos, max_pos, &Stage::whole(d.desc.blocks.len() / 2)))
}

/// The model's layers and end-of-sequence ids (the dynamic route's `split::Loader::ends`): the dense layout's config's (`Config35`), the layout with experts'
/// by its description (a block of attention and one of its feed-forward a layer) and its config's ids, as `load_experts` takes them.
pub fn ends(dir: &Path, m: &ModelConfig) -> Result<(usize, Vec<i64>)> {
    match with_experts(dir, m) {
        Some((kinds, _)) => Ok((kinds.desc.blocks.len() / 2, experts_config(dir, m)?.0)),
        None => crate::qwen35::Config35::load_of(dir, m).map(|c| (c.layers, c.eos)),
    }
}

/// The model of the config `c` as the lossy route packs and sizes it (src/pack.rs `plan`, src/plan.rs `lossy_plan_inner`), dense or with experts alike:
/// its description lowered whole (`lower::qwen35`: what the loader runs, its states and rings, its longest context), the matrices a level's save packs and the
/// tensors it keeps, in load order (`pack::described`: a layer's blocks of experts' too).
pub fn saved(c: &crate::runtime::config::ModelConfig) -> Result<(ModelDesc, Vec<crate::qwen35::Pack35>, Vec<crate::qwen35::Tensor35>)> {
    let d = crate::runtime::describe::describe_config(c)?;
    let max_pos = c.shared.max_position_embeddings.ok_or_else(|| Error("no max_position_embeddings".into()))?;
    let low = super::lower::qwen35(&d, Vec::new(), max_pos, &Stage::whole(d.desc.blocks.len() / 2))?;
    let (packs, kept) = crate::pack::described(&d, &low)?;
    Ok((low, packs, kept))
}

/// The description of the model in `dir` and its label, where a layer's feed-forward is a mixture of experts (None: the dense layout, or no description).
fn with_experts(dir: &Path, m: &ModelConfig) -> Option<(Described, String)> {
    crate::runtime::describe::describe_dir_of(dir, m).ok().filter(|(k, _)| k.desc.blocks.iter().any(|b| matches!(b.body, Body::Ffn(Ffn::Moe(_)))))
}

/// The layout with experts' end-of-sequence ids (generation_config.json's, else its text model's config's, else the top level's) and its longest context.
fn experts_config(dir: &Path, cfg: &ModelConfig) -> Result<(Vec<i64>, usize)> {
    let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok();
    let mut eos = crate::runtime::config::eos_ids(&cfg.text, generation.as_deref());
    if eos.is_empty() {
        eos = crate::runtime::config::eos_ids(&cfg.top, None);
    }
    let max_pos = cfg.shared.max_position_embeddings.ok_or_else(|| Error("no max_position_embeddings".into()))?;
    Ok((eos, max_pos))
}

/// The dynamic route's stage (src/dynamic/split.rs `StageLoad`): `load_stage`, the layout with experts' experts in the expert cache where `caching` is given
/// (`load_experts`); the dense layout has none to keep there, and refuses a caching but one of its last layers' matrices alone
/// (`HbCaching::dense_only`: src/dense_ram.rs, a dense model larger than the GPU's memory).
pub fn stage(dir: &Path, m: &ModelConfig, o: &Opts, st: Stage, caching: Option<&crate::hbg_store::HbCaching>) -> Result<Dyn> {
    match (with_experts(dir, m), caching) {
        (Some((kinds, label)), _) => load_experts(dir, m, o, st, &kinds, caching, None).map_err(|e| e.context(&label)),
        (None, Some(c)) if c.dense_only() => load_dense(dir, m, o, st, c.dense, None),
        (None, Some(_)) => crate::ffi::err(format!("{}: the dense Qwen3.5 layout has no experts to keep in the expert cache", dir.display())),
        (None, None) => load_dense(dir, m, o, st, 0, None),
    }
}

/// Stage `st` of it (a model split across GPUs: its layers, the embedding where it is the first, the head where the last; a layer of another
/// stage is an empty one here), on the executor's loader (`Dyn::new_stage`: the b and a gates' small parts held as saved, A_log and the gated norm's
/// weight in fp32, a saved directory's packs as saved). A model whose feed-forwards are mixtures of experts (the layout with experts, `Qwen3_5MoeForCausalLM`) loads by its
/// layer kinds alone (`load_experts`).
pub fn load_stage(dir: &Path, o: &Opts, st: Stage) -> Result<Dyn> {
    stage(dir, &ModelConfig::load(dir)?, o, st, None)
}

/// The dense layout's stage `st`, as `load_stage` loads it, from a config.json parsed once; the stage's last `in_ram` layers' packed matrices in the
/// computer's memory, each copied to the GPU before it runs (src/dense_ram.rs; 0: every layer on the GPU); drafted as `draft` says where
/// given.
fn load_dense(dir: &Path, m: &ModelConfig, o: &Opts, st: Stage, in_ram: usize, draft: Option<Drafts>) -> Result<Dyn> {
    let c = crate::qwen35::Config35::load_of(dir, m)?;
    let placing = Placing { across: true, ram: crate::dense_ram::Placer::last(st.layers.0, st.layers.1, in_ram), ..Default::default() };
    let mut d = lowered_of(dir, m, &c, &st)?;
    let spec = match draft {
        Some(by) => {
            let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
            let made = match by {
                Drafts::Own(k) => head_of(&kinds, c.eos.clone(), c.max_pos).map(|desc| super::DraftSpec { dir, desc, k, experts: None }),
                Drafts::Block(at, k) => super::block::beside(at, k, &kinds, &mut d, o.chunk),
            };
            Some(made.map_err(|e| e.context(&label))?)
        }
        None => None,
    };
    Dyn::new_placed(dir, m, d, spec, st, o, &|_, _| Ok(Vec::new()), &placing)
}

/// The layout with experts: its kinds lowered (`lower::qwen35`), each layer's experts the Moe kind's block (`experts::block`: the softmax router, the experts
/// and the gated shared expert at the level of the other matrices), the stage's layers' in order: every expert on the GPU, or in the expert cache as `caching`
/// says where it is given (src/tiering.rs: its places a layer on the GPU, every expert in the computer's memory, the cache's layer a block's number among the
/// model's blocks of experts), and the stage's last layers' matrices in the computer's memory where it says so (src/dense_ram.rs). A bank several layers
/// read (Intern-S2-Mobius's) is its first reader's block's alone, the later readers' blocks their shared experts (`experts::Reader`), in the stage of all
/// its readers (`lower::qwen35`): every expert of it on the GPU, or in the expert cache as one layer of it, the holder's, whose places and host tier every
/// reader's call goes through (`MoeOp::bank`: one bank's experts held once there too). With its draft head drafting `draft` tokens a round where given (not
/// with the expert cache: its verify pass takes the experts on the GPU), its experts the model's level, their block numbered after the model's.
fn load_experts(
    dir: &Path,
    m: &ModelConfig,
    o: &Opts,
    st: Stage,
    kinds: &Described,
    caching: Option<&crate::hbg_store::HbCaching>,
    draft: Option<Drafts>,
) -> Result<Dyn> {
    if draft.is_some() && caching.is_some() {
        return crate::ffi::err("a draft head with the model's experts in the expert cache: its verify pass takes the experts on the GPU");
    }
    let (eos, max_pos) = experts_config(dir, m)?;
    let head = match draft {
        Some(Drafts::Own(_)) => Some(head_of(kinds, eos.clone(), max_pos)?),
        _ => None,
    };
    let mut d = super::lower::qwen35(kinds, eos, max_pos, &st)?;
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
    let experts = |ck: &Checkpoint, level: Layout| -> Result<Vec<Box<dyn MoeBlock>>> {
        super::experts::of_layers(kinds, st.layers, 2)
            .map(|(ix, m, roles)| {
                crate::status::STATUS.beat(); // (a block of experts takes seconds to read)
                super::experts::block(m, roles, hidden, ck, level, (ix, &held))
            })
            .collect()
    };
    let (layers, model_moe) = (kinds.desc.blocks.len() / 2, super::experts::of_layers(kinds, (0, kinds.desc.blocks.len() / 2), 2).count());
    let head_experts = |ck: &Checkpoint, level: Layout| super::experts::blocks_of_head(kinds, (layers, 2, model_moe), ck, level, &held);
    let spec = match (draft, head) {
        (Some(Drafts::Own(k)), Some(desc)) => Some(super::DraftSpec { dir, desc, k, experts: Some(&head_experts) }),
        (Some(Drafts::Block(at, k)), _) => Some(super::block::beside(at, k, kinds, &mut d, o.chunk)?),
        _ => None,
    };
    let placing = Placing { across: true, ram: crate::dense_ram::Placer::last(st.layers.0, st.layers.1, caching.map_or(0, |x| x.dense)), ..Default::default() };
    Dyn::new_placed(dir, m, d, spec, st, o, &experts, &placing)
}

/// A layer's matrices and small tensors as the loader holds them: a linear-attention layer's qkvz, ba and out products and its MLP's two; its input and
/// post-attention norms, the convolution, A_log, dt_bias and the gated norm's weight. A full-attention layer's qkv and o products and its MLP's two; its norms and q
/// and k norms.
pub(crate) fn per_layer(k: Kind) -> (usize, usize) {
    match k {
        Kind::Linear => (5, 6),
        Kind::Full => (4, 4),
    }
}

/// Qwen3.5's executor description for stage `st` from the config.json in `dir` (R3a): its layer kinds lowered (`lower::qwen35`); `c` the same config as the
/// family's reader takes it, for its end tokens and its context. What the loader runs (the tests hold it to `describe` below).
pub fn lowered(dir: &Path, c: &crate::qwen35::Config35, st: &Stage) -> Result<ModelDesc> {
    lowered_of(dir, &ModelConfig::load(dir)?, c, st)
}

/// `lowered` of a config.json parsed once (`m`: `dir`'s).
pub fn lowered_of(dir: &Path, m: &ModelConfig, c: &crate::qwen35::Config35, st: &Stage) -> Result<ModelDesc> {
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
    super::lower::qwen35(&kinds, c.eos.clone(), c.max_pos, st).map_err(|e| e.context(&label))
}

/// The Qwen3.5 layout's gated attention (Qwen3.5, Qwen3.8 dense) as the tests' description and kcheck35 build it: heads of `d`, each query head with its gate in
/// Mix's rows; the (1 + w) q and k norms (small tensors `qk`) and the rotary on the first `rotary` dims in fp32 with one rounding; scale d^-0.5, the scores fp32;
/// the output times sigmoid(gate). Ring `ring`.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn attention(d: usize, nq: usize, nk: usize, rotary: usize, qk: (usize, usize), ring: usize) -> AttnOp {
    AttnOp {
        src: Slot::Mix,
        stride: 2 * nq * d + 2 * nk * d,
        q_step: 2 * d,
        k_off: nq * 2 * d,
        v_off: Some(nq * 2 * d + nk * d),
        d,
        dv: d,
        nq,
        nk,
        writes: true,
        ring,
        window: 0,
        norm: QkNorm::Plus1 { q: qk.0, k: qk.1 },
        v_norm: false,
        rope: Some(RopeAt { table: 0, span: rotary, pairs: rotary / 2, inter: false }),
        q_scale: 1.0,
        scale: (d as f32).powf(-0.5),
        softcap: 0.0,
        gate: Some(GateAt { off: d, step: 2 * d, norm: false, head: false }),
        round: false,
        sbf16: false,
        picked: false,
        kept: None,
        prompt_kept: None,
        dash: None,
        two_sided: false,
        in_order: false,
        keys_alone: false,
        spread: 1,
        sinks: None,
        v_scale: 1.0,
        q_pos_scale: None,
        gate_bias: None,
        shards: 1,
        q_chan: None,
        rel: None,
        log_scale: None,
        sink_col: None,
    }
}

/// The executor's description of Qwen3.5's layout for stage `st`, written by hand: what the tests hold the lowering of its layer kinds to (`lowered`).
#[cfg(test)]
pub fn describe(c: &crate::qwen35::Config35, st: &Stage) -> Result<ModelDesc> {
    if c.head_dim != 256 || c.lin_k_dim != 128 || c.lin_v_dim != 128 || c.conv_kernel != 4 {
        return err(format!(
            "head {}, linear heads {}/{}, convolution {}: this engine runs head 256, linear heads of 128 and a convolution of 4",
            c.head_dim, c.lin_k_dim, c.lin_v_dim, c.conv_kernel
        ));
    }
    let (nq, nk, nv) = (c.heads, c.kv_heads, c.lin_v_heads);
    let (cd, vd) = (c.conv_dim(), c.value_dim());
    let full_w = 2 * nq * 256 + 2 * nk * 256;
    let row = cd + vd;
    let (mut n_mats, mut n_small, mut rings, mut states, mut layers) = (0, 0, Vec::new(), Vec::new(), Vec::new());
    let mut first = None;
    for (l, &kind) in c.kinds.iter().enumerate() {
        if !(st.layers.0..st.layers.1).contains(&l) {
            // (another stage's layer: nothing here, never run)
            layers.push(Vec::new());
            continue;
        }
        let (b, s0) = (n_mats, n_small);
        let (m, n) = per_layer(kind);
        (n_mats, n_small) = (n_mats + m, n_small + n);
        let mut ops = Vec::new();
        if l == 0 {
            first = Some(Op::RmsNorm { x: Slot::X, w: s0, y: Slot::H, weight: NormW::PlusOne, eps: c.eps });
        } else {
            ops.push(Op::NormAdd { y: Slot::D, w: s0, plus1: true });
        }
        let mlp = match kind {
            Kind::Linear => {
                let (conv, ssm) = (states.len(), states.len() + 1);
                states.push(3 * cd * 2);
                states.push(nv * 128 * 128 * 4);
                ops.extend([
                    Op::Linear { w: b, x: Slot::H, y: Slot::Mix, name: "linear attention: qkvz product" },
                    Op::Linear { w: b + 1, x: Slot::H, y: Slot::Ba, name: "linear attention: ba product" },
                    Op::GdnConv { w: s0 + 2, state: conv, cd, row },
                    Op::GdnDelta { a_log: s0 + 3, dt_bias: s0 + 4, state: ssm, cd, nk: c.lin_k_heads, nv },
                    Op::GatedNorm { w: s0 + 5, row, nv, z_off: cd, sigmoid: false },
                    Op::Linear { w: b + 2, x: Slot::Core, y: Slot::O, name: "linear attention: out product" },
                ]);
                b + 3
            }
            Kind::Full => {
                let ring = rings.len();
                rings.push(Ring::kv(256, nk, 0));
                ops.extend([
                    Op::Linear { w: b, x: Slot::H, y: Slot::Mix, name: "attention: qkv product" },
                    Op::Attn(attention(256, nq, nk, c.rotary_dim, (s0 + 2, s0 + 3), ring)),
                    Op::Linear { w: b + 1, x: Slot::Att, y: Slot::O, name: "attention: o product" },
                ]);
                b + 2
            }
        };
        ops.extend([
            Op::NormAdd { y: Slot::O, w: s0 + 1, plus1: true },
            Op::GateUpSilu { w: mlp, inter: c.inter },
            Op::Linear { w: mlp + 1, x: Slot::M, y: Slot::D, name: "MLP: down product" },
        ]);
        layers.push(ops);
    }
    let final_norm = n_small;
    let e = n_mats;
    let lm = if c.tie { e } else { e + 1 };
    // (the tensors, named in the order the operations index them: a stage's layers' matrices and small tensors, then the final norm, the embedding and the head)
    let all = c.matrices();
    let item = |m: &crate::qwen35::Pack35| crate::weights::Item { members: m.parts.iter().map(|x| x.0.clone()).collect(), rows: m.rows(), cols: m.cols };
    let (mut mats, mut small) = (Vec::new(), Vec::new());
    for l in st.layers.0..st.layers.1.min(c.layers) {
        let p = format!("{}layers.{l}", c.prefix);
        mats.extend(all.iter().filter(|m| m.key.starts_with(&format!("{p}."))).map(item));
        small.extend([format!("{p}.input_layernorm.weight"), format!("{p}.post_attention_layernorm.weight")]);
        small.extend(match c.kinds[l] {
            Kind::Full => ["q_norm", "k_norm"].map(|x| format!("{p}.self_attn.{x}.weight")).to_vec(),
            Kind::Linear => ["conv1d.weight", "A_log", "dt_bias", "norm.weight"].map(|x| format!("{p}.linear_attn.{x}")).to_vec(),
        });
    }
    small.push(format!("{}norm.weight", c.prefix));
    mats.extend(all.iter().filter(|m| m.key == "embed" || m.key == "lm_head").map(item));
    let mut widths = [0usize; super::SLOTS];
    let q_w = nq * 256;
    for (s, w) in [
        (Slot::X, c.hidden),
        (Slot::H, c.hidden),
        (Slot::Mix, row.max(full_w)),
        (Slot::Ba, 2 * nv),
        (Slot::Xc, cd),
        (Slot::Core, vd),
        (Slot::Qo, q_w),
        (Slot::Att, q_w),
        (Slot::O, c.hidden),
        (Slot::Gu, 2 * c.inter),
        (Slot::M, c.inter),
        (Slot::D, c.hidden),
        (Slot::Hlast, c.hidden),
    ] {
        widths[s as usize] = w;
    }
    Ok(ModelDesc {
        family: "Qwen3.5",
        hidden: c.hidden,
        vocab: c.vocab,
        eps: c.eps,
        max_pos: c.max_pos,
        widths,
        mats,
        small,
        forms: Vec::new(),
        ropes: vec![Rope { theta: c.rope_theta, dim: c.rotary_dim, pairs: c.rotary_dim / 2, trig64: false, scaled: None, learned: None }],
        rings,
        // (a later stage never runs the first operation)
        first: first.unwrap_or(Op::RmsNorm { x: Slot::X, w: 0, y: Slot::H, weight: NormW::PlusOne, eps: c.eps }),
        layers,
        states,
        final_norm: Some((final_norm, Slot::D, true)),
        decoded: true,
        few_rows_as_before: false,
        embed: e,
        lm,
        softcap: 0.0,
        eos: c.eos.clone(),
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{MoeOp, Op, Slot, Stage};
    use crate::runtime::describe::describe;

    fn tiny() -> serde_json::Value {
        serde_json::from_str(include_str!("../../tests/fixtures/qwen35moe_tiny_config.json")).unwrap()
    }

    /// The dynamic route's ends of the layout with experts (`split::Loader::ends`) are its description's layers and its config's ids: the dense layout's config
    /// reader refuses it (`Config35`), so `run` at penguin failed there before its first stage.
    #[test]
    fn the_layout_with_experts_ends_by_its_description() {
        let dir = std::env::temp_dir().join(format!("glyd-q35moe-ends-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), include_str!("../../tests/fixtures/qwen35moe_tiny_config.json")).unwrap();
        let loader = crate::dynamic::split::loader(&describe(&tiny()).unwrap()).unwrap();
        let m = crate::runtime::config::ModelConfig::load(&dir).unwrap();
        let (got, routed) = (super::ends(&dir, &m), (loader.ends)(&dir, &m));
        let dense = crate::qwen35::Config35::load(&dir).map(|c| c.layers);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!((got.unwrap(), routed.unwrap()), ((4, vec![2]), (4, vec![2])));
        assert!(dense.unwrap_err().msg.contains("mixture of experts"));
    }

    /// The layout with experts, lowered from its kinds: each layer's mixer as the dense layout's, then the post-attention norm and `Op::Moe` in the MLP's place
    /// (block k the k-th layer's, the experts' sum the layer's update); no MLP matrix is named (the experts' tensors are their block's), every matrix and
    /// small tensor named is the description's, and no slot of the MLP's is sized.
    #[test]
    fn a_layer_of_experts_runs_the_experts_operation_in_the_mlps_place() {
        let d = describe(&tiny()).unwrap();
        let m = super::super::lower::qwen35(&d, vec![2], 1100, &Stage::whole(4)).unwrap();
        assert_eq!((m.layers.len(), m.hidden, m.rings.len(), m.states.len()), (4, 1024, 1, 6));
        for (l, ops) in m.layers.iter().enumerate() {
            let n = ops.len();
            assert!(matches!(ops[n - 2], Op::NormAdd { y: Slot::O, plus1: true, .. }), "{:?}", ops[n - 2]);
            assert!(matches!(ops[n - 1], Op::Moe(x) if x == MoeOp { y: Slot::D, ..MoeOp::of(l) }), "{:?}", ops[n - 1]);
            assert!(!ops.iter().any(|op| matches!(op, Op::GateUpSilu { .. })));
        }
        // (three Gated DeltaNet layers' qkvz, ba and out products, the attention layer's qkv and o, the embedding and the head)
        assert_eq!(m.mats.len(), 3 * 3 + 2 + 2);
        assert_eq!((m.width(Slot::Gu), m.width(Slot::M), m.width(Slot::D)), (0, 0, 1024));
        assert!(m.wanted(&Stage::whole(4)).iter().all(|&w| w), "a matrix no operation multiplies by");
        let names = d.names();
        assert!(m.mats.iter().all(|it| it.members.iter().all(|n| names.contains(n))) && m.small.iter().all(|n| names.contains(n)));
        assert!(m.mats.iter().all(|it| it.members.iter().all(|n| !n.contains(".mlp."))));
    }

    /// The published glyd/Qwen3.8-27B-kestrel (#614), from its recorded header cut to its first four layers: glyd 0.29's packer saved the text model under
    /// the causal model's names (`model.layers.*`, `model.embed_tokens`) beside a config whose wrapper names it `model.language_model.*`. The description
    /// a stage is lowered from names the save's tensors, as the dense layout's own reader does (`Config35::as_saved`): every matrix and small tensor a stage
    /// of layers 2 and 3 and the whole model read is the save's, kept or packed. Before, the stages read the config's names and found none of them ("no
    /// tensor model.language_model.layers.0.linear_attn.in_proj_qkv.weight").
    #[test]
    fn a_published_save_of_the_causal_names_is_read_by_its_names() {
        let f: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/saved_qwen38_27b_kestrel.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(f["config"].as_str().unwrap()).unwrap();
        let t = cfg["text_config"].as_object_mut().unwrap();
        t.insert("num_hidden_layers".into(), 4.into());
        let types: Vec<serde_json::Value> = t["layer_types"].as_array().unwrap()[..4].to_vec();
        t.insert("layer_types".into(), types.into());
        let mut glyd = f["glyd"].clone();
        let names = |k: &str| -> serde_json::Map<String, serde_json::Value> {
            f[k].as_array().unwrap().iter().map(|n| (n.as_str().unwrap().to_string(), serde_json::json!({}))).collect()
        };
        glyd["packs"] = names("packs").into();
        glyd["tensors"] = names("tensors").into();
        let dir = std::env::temp_dir().join(format!("glyd-published-kestrel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        std::fs::write(dir.join("glyd.json"), glyd.to_string()).unwrap();
        let m = crate::runtime::config::ModelConfig::load(&dir).unwrap();
        let c = crate::qwen35::Config35::load_of(&dir, &m).unwrap();
        let stages = [Stage::whole(4), Stage { layers: (0, 2), first: true, last: false }, Stage { layers: (2, 4), first: false, last: true }];
        let lowered: Vec<_> = stages.iter().map(|st| super::lowered_of(&dir, &m, &c, st)).collect();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(c.prefix, "model.");
        let index: std::collections::BTreeSet<&str> = f["index"].as_array().unwrap().iter().map(|n| n.as_str().unwrap()).collect();
        let held = |n: &str| index.contains(n) || index.contains(format!("{}.glyd_data", crate::qwen35::Pack35::saved(n)).as_str());
        for (st, low) in stages.iter().zip(lowered) {
            let low = low.unwrap_or_else(|e| panic!("{:?}: {}", st.layers, e.msg));
            let wanted = low.wanted(st);
            // (a matrix's members fused in one pack are saved under the first's name: q, k, v and the gate; gate and up)
            let mats = low.mats.iter().zip(&wanted).filter(|(_, &w)| w).map(|(it, _)| &it.members[0]);
            let read: Vec<&String> = mats.chain(low.small.iter()).collect();
            assert!(read.iter().any(|n| n.contains("layers.2.linear_attn.in_proj_qkv")) || st.layers.1 == 2);
            let missing: Vec<&&String> = read.iter().filter(|n| !held(n)).collect();
            assert!(missing.is_empty(), "{:?}: not in the save: {missing:?}", st.layers);
        }
    }

    /// A stage of a model split across GPUs counts its blocks of experts from its own first layer, as its loader reads them.
    #[test]
    fn a_stages_blocks_of_experts_count_from_its_first_layer() {
        let d = describe(&tiny()).unwrap();
        let m = super::super::lower::qwen35(&d, vec![2], 1100, &Stage { layers: (2, 4), first: false, last: true }).unwrap();
        let blocks: Vec<Vec<usize>> =
            m.layers.iter().map(|ops| ops.iter().filter_map(|op| if let Op::Moe(x) = op { Some(x.block) } else { None }).collect()).collect();
        assert_eq!(blocks, [vec![], vec![], vec![0], vec![1]]);
    }

    /// The dense layout's save by its description (`saved`) is what the dense layout's own lists name, in their order (`Config35::packs` and `kept`), with the
    /// same states a sequence, keys and values a token and longest context: the lossy route's saves and plans of a dense model are what they were. Every dense
    /// config of the fixtures and the family's two random cases.
    #[test]
    fn the_dense_layouts_save_by_its_description_is_its_own_lists() {
        let all: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen35_configs.json")).unwrap();
        let mut texts: Vec<(String, String)> = all.as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
        for m in [include_str!("../../tests/fixtures/qwen35_tiny_manifest.json"), include_str!("../../tests/fixtures/qwen35_wide_tiny_manifest.json")] {
            let man: serde_json::Value = serde_json::from_str(m).unwrap();
            texts.push(("a random case".into(), man["config"].as_str().unwrap().to_string()));
        }
        let mut dense = 0;
        for (name, text) in &texts {
            // (the layout with experts: the dense layout's reader refuses it)
            let Ok(c) = crate::qwen35::Config35::parse(text, name, None) else { continue };
            let (low, packs, kept) = super::saved(&crate::runtime::config::ModelConfig::parse(text).unwrap()).unwrap();
            assert_eq!((packs, kept), (c.packs(), c.kept()), "{name}");
            let (state, per) = (low.states.iter().sum::<usize>() as u64, low.rings.iter().map(|r| r.token_bytes()).sum::<usize>() as u64);
            assert_eq!((state, per, low.max_pos), (c.state_bytes(), c.kv_bytes_per_token(), c.max_pos), "{name}");
            dense += 1;
        }
        assert_eq!(dense, 7 + 2);
    }

    /// A vocabulary whose rows the library does not pack (not a multiple of 64: MiniCPM-V 4.7's is 248,094, MiniCPM-OCR's 248,100; with experts,
    /// MiniCPM-V 4.7's 35B-A3B has 248,144) is padded: the embedding and the head, where the model has one of its own, are their tensors and zero rows to
    /// the next 64, the logits are that wide, and the entries past the vocabulary are masked. Held as saved the embedding had no operation that read it, and
    /// such a release was refused at its first step ("the embedding is not packed"). A vocabulary that packs lowers as it did. The dense layout and the
    /// layout with experts alike, each tied and with a head of its own.
    #[test]
    fn a_vocabulary_that_does_not_pack_is_padded_and_masked() {
        let man: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen35_tiny_manifest.json")).unwrap();
        let dense: serde_json::Value = serde_json::from_str(man["config"].as_str().unwrap()).unwrap();
        for (layout, config, vocab) in [("dense", dense, 248_094), ("with experts", tiny(), 248_144)] {
            let to = 64 * (vocab / 64 + 1);
            let lowered = |vocab: usize, tie: bool| {
                let mut c = config.clone();
                let t = if c.get("text_config").is_some() { &mut c["text_config"] } else { &mut c };
                t["vocab_size"] = vocab.into();
                t["tie_word_embeddings"] = tie.into();
                c["tie_word_embeddings"] = tie.into();
                super::super::lower::qwen35(&describe(&c).unwrap(), vec![2], 1100, &Stage::whole(4)).unwrap()
            };
            for tie in [true, false] {
                let (odd, even) = (lowered(vocab, tie), lowered(to, tie));
                assert_eq!((odd.vocab, odd.masked, even.vocab, even.masked), (to, Some((vocab as u32, to as u32)), to, None), "{layout}, tied {tie}");
                let tables = if tie { vec![odd.embed] } else { vec![odd.embed, odd.lm] };
                assert_eq!(odd.lm != odd.embed, !tie, "{layout}");
                for k in tables {
                    let (o, e) = (&odd.mats[k], &even.mats[k]);
                    assert_eq!((o.rows, o.cols, o.members.len(), o.members.last().map(String::as_str)), (to, e.cols, 2, Some(crate::weights::ZERO_ROWS)));
                    assert_eq!((e.rows, e.members.len(), &e.members[0]), (to, 1, &o.members[0]));
                    assert!(!crate::dynamic::held_as_saved(&odd, k, &|_| Some(vocab)), "{layout}: the padded table is packed");
                }
                assert_eq!(format!("{:?}", odd.layers), format!("{:?}", even.layers), "{layout}");
                // (the layout with experts runs them: the lowering is the one its loader takes, `load_experts`)
                let moe = odd.layers.iter().flatten().filter(|op| matches!(op, Op::Moe(_))).count();
                assert_eq!(moe > 0, layout == "with experts", "{layout}: {moe} blocks of experts");
            }
        }
    }

    /// The dense layout lowers as it did: its MLP's two products, no block of experts.
    #[test]
    fn the_dense_layout_keeps_its_mlp() {
        let man: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen35_tiny_manifest.json")).unwrap();
        let d = describe(&serde_json::from_str(man["config"].as_str().unwrap()).unwrap()).unwrap();
        let m = super::super::lower::qwen35(&d, vec![2], 1100, &Stage::whole(4)).unwrap();
        assert!(m.layers.iter().all(|ops| ops.iter().any(|op| matches!(op, Op::GateUpSilu { .. })) && !ops.iter().any(|op| matches!(op, Op::Moe(_)))));
        assert_eq!((m.mats.len(), m.width(Slot::Gu), m.width(Slot::M)), (3 * 5 + 4 + 1, 2 * 3584, 3584));
    }

    // The config paths where the Qwen3.5 layout once computed another thing than transformers (and the other engines): a config that carries the variant, built here from
    // the released ones, is refused in words, or has the default transformers' config classes give a key it leaves out. Every released config is unchanged by them
    // (`fixture_descriptions_are_unchanged`, `the_plans_are_the_recorded_ones`).

    use crate::runtime::kinds::{Body, Ffn, Mixer};
    use serde_json::{json, Value};

    /// The released Qwen3.8-27B config (the layout's dense form); its text model is `text_config`.
    fn dense() -> Value {
        serde_json::from_str::<Value>(include_str!("../../tests/fixtures/qwen35_configs.json")).unwrap()["Qwen/Qwen3.8-27B"].clone()
    }

    /// The text model's keys of a config (`text_config` where there is one).
    fn text(c: &mut Value) -> &mut serde_json::Map<String, Value> {
        let nested = c.get("text_config").is_some();
        (if nested { &mut c["text_config"] } else { c }).as_object_mut().unwrap()
    }

    /// The layout lowered whole from `c`, as both of its forms are loaded.
    fn lowered(c: &Value) -> crate::ffi::Result<super::ModelDesc> {
        let d = describe(c).unwrap_or_else(|e| panic!("describes: {}", e.msg));
        let layers = d.desc.blocks.len() / 2;
        super::super::lower::qwen35(&d, vec![2], 262_144, &Stage::whole(layers))
    }

    /// A rope that scales its frequencies (yarn, linear) is refused by the lowering the layout with experts and the dense layout both go through, in the dense reader's
    /// words; before, the layout with experts took its theta and rotary dims and ran the plain rotary.
    #[test]
    fn a_rope_that_scales_is_refused_with_experts_and_without_in_the_same_words() {
        for (ty, rope) in [
            ("yarn", json!({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144, "rope_theta": 1e7, "partial_rotary_factor": 0.25})),
            ("linear", json!({"rope_type": "linear", "factor": 2.0, "rope_theta": 1e7, "partial_rotary_factor": 0.25})),
        ] {
            let words = format!("rope of type {ty}, which the engine does not run");
            let (mut moe, mut dense) = (tiny(), dense());
            moe["rope_parameters"] = rope.clone();
            text(&mut dense).insert("rope_parameters".into(), rope);
            assert_eq!(lowered(&moe).unwrap_err().msg, words, "with experts");
            assert_eq!(lowered(&dense).unwrap_err().msg, words, "dense");
            // (the dense reader says it before the lowering, and the same)
            assert_eq!(crate::qwen35::Config35::parse(&dense.to_string(), "m", None).unwrap_err().msg, format!("m: {words}"));
        }
        // (the released rope, with its mrope sections for text, lowers)
        assert!(lowered(&tiny()).is_ok() && lowered(&dense()).is_ok());
    }

    /// A config that gives no `partial_rotary_factor` rotates a quarter of the head, as `Qwen3_5TextConfig` and `Qwen3_5MoeTextConfig` default it; one that gives it at the
    /// top, not in `rope_parameters`, rotates that, and `rope_parameters` wins where both say. Before, the layout with experts rotated the whole head in the first case and
    /// dropped the top key in the second.
    #[test]
    fn the_partial_rotary_factor_is_transformers_quarter_and_its_top_key() {
        let dim = |c: &Value| lowered(c).unwrap().ropes[0].dim;
        let mut moe = tiny();
        moe["rope_parameters"].as_object_mut().unwrap().remove("partial_rotary_factor");
        moe.as_object_mut().unwrap().remove("partial_rotary_factor");
        assert_eq!(dim(&moe), 64, "no factor anywhere: a quarter of 256");
        moe["partial_rotary_factor"] = 0.5.into();
        assert_eq!(dim(&moe), 128, "the top key");
        moe["rope_parameters"]["partial_rotary_factor"] = 0.125.into();
        assert_eq!(dim(&moe), 32, "rope_parameters first");
        // (the dense layout: its reader and its lowering say the same)
        let mut c = dense();
        let t = text(&mut c);
        t["rope_parameters"].as_object_mut().unwrap().remove("mrope_section");
        t["rope_parameters"].as_object_mut().unwrap().remove("partial_rotary_factor");
        t.remove("partial_rotary_factor");
        for (top, want) in [(None, 64), (Some(0.5), 128)] {
            if let Some(f) = top {
                text(&mut c).insert("partial_rotary_factor".into(), f.into());
            }
            assert_eq!((crate::qwen35::Config35::parse(&c.to_string(), "m", None).unwrap().rotary_dim, dim(&c)), (want, want));
        }
    }

    /// A config that gives no `rope_theta` has 10,000, or its top key's; before, the layout refused one whose `rope_parameters` left it out.
    #[test]
    fn a_missing_rope_theta_is_the_top_key_else_ten_thousand() {
        let mut moe = tiny();
        moe["rope_parameters"].as_object_mut().unwrap().remove("rope_theta");
        assert_eq!(lowered(&moe).unwrap().ropes[0].theta, 10_000.0);
        moe["rope_theta"] = 5e6.into();
        assert_eq!(lowered(&moe).unwrap().ropes[0].theta, 5e6);
        moe.as_object_mut().unwrap().remove("rope_parameters");
        assert_eq!(lowered(&moe).unwrap().ropes[0].theta, 5e6);
    }

    /// A linear-attention output gate that is not the SiLU (`output_gate_type`, which `swish` reads as) is refused by the lowering, with experts too, in the words the dense
    /// reader has; before, the layout with experts ran the SiLU gate whatever the config said.
    #[test]
    fn a_gate_on_the_recurrent_layers_that_is_not_silu_is_refused_with_experts_and_without() {
        for (gate, ok) in [("sigmoid", false), ("gelu", false), ("swish", true), ("silu", true)] {
            let (mut moe, mut dense) = (tiny(), dense());
            moe["output_gate_type"] = gate.into();
            text(&mut dense).insert("output_gate_type".into(), gate.into());
            if ok {
                let silu = |m: &super::ModelDesc| m.layers.iter().flatten().all(|op| !matches!(op, Op::GatedNorm { sigmoid: true, .. }));
                assert!(silu(&lowered(&moe).unwrap()) && silu(&lowered(&dense).unwrap()), "{gate}");
                continue;
            }
            let words = format!("a linear-attention output gate of type {gate}, which the engine does not run");
            assert_eq!(lowered(&moe).unwrap_err().msg, words, "{gate}: with experts");
            assert_eq!(lowered(&dense).unwrap_err().msg, words, "{gate}: dense");
            if gate == "sigmoid" {
                assert_eq!(crate::qwen35::Config35::parse(&dense.to_string(), "m", None).unwrap_err().msg, format!("m: {words}"));
            }
        }
    }

    /// The layout's mixture of experts leaves out what `Qwen3_5MoeTextConfig` defaults: a shared expert of 512 (a config without `shared_expert_intermediate_size` had none),
    /// 256 experts of 512, 8 a token; a shared expert of 0 is none, as a zero-width one adds nothing.
    #[test]
    fn a_missing_experts_key_is_transformers_default_and_a_shared_zero_is_none() {
        let shapes = |c: &Value| {
            let d = describe(c).unwrap();
            let moe = d.desc.blocks.iter().find_map(|b| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some(m.clone()) } else { None }).unwrap();
            let shape = |suffix: &str| d.shapes.iter().find(|(n, _)| n.contains("layers.0.") && n.ends_with(suffix)).map(|(_, s)| s.clone());
            (moe.experts, moe.router.top_k, moe.shared.is_some(), shape("experts.0.up_proj.weight"), shape("shared_expert.up_proj.weight"))
        };
        let mut c = tiny();
        let wide = shapes(&c);
        assert_eq!(wide, (32, 10, true, Some(vec![128, 1024]), Some(vec![128, 1024])));
        // (the shared expert's width alone, then the experts' widths and counts)
        c.as_object_mut().unwrap().remove("shared_expert_intermediate_size");
        assert_eq!(shapes(&c), (32, 10, true, Some(vec![128, 1024]), Some(vec![512, 1024])));
        for k in ["moe_intermediate_size", "num_experts", "num_experts_per_tok"] {
            c.as_object_mut().unwrap().remove(k);
        }
        assert_eq!(shapes(&c), (256, 8, true, Some(vec![512, 1024]), Some(vec![512, 1024])));
        c["shared_expert_intermediate_size"] = 0.into();
        assert!(!shapes(&c).2);
    }

    /// A config that gives no `layer_types` has transformers': a full attention at every `full_attention_interval`-th layer (4 unless it says), the others linear; one
    /// that gives no `head_dim` has heads of 256, not the hidden size over its heads.
    #[test]
    fn a_missing_layer_types_and_head_dim_are_transformers_defaults() {
        let same = |a: &Value, b: &Value| assert_eq!(format!("{:?}", describe(a).unwrap().desc), format!("{:?}", describe(b).unwrap().desc));
        let released = dense();
        let mut c = dense();
        text(&mut c).remove("layer_types");
        same(&c, &released);
        text(&mut c).remove("full_attention_interval");
        same(&c, &released);
        text(&mut c).remove("head_dim");
        same(&c, &released);
        // (a different interval)
        text(&mut c).insert("full_attention_interval".into(), 2.into());
        let d = describe(&c).unwrap();
        assert!(d.desc.blocks.chunks(2).enumerate().all(|(l, b)| matches!(&b[0].body, Body::Mixer(Mixer::Attention(_))) == (l % 2 == 1)));
        text(&mut c).insert("full_attention_interval".into(), 0.into());
        assert!(describe(&c).unwrap_err().msg.contains("full_attention_interval"));
        // (the dense reader: the 27B's hidden size over its heads is no head; transformers' 256 is)
        let mut c = dense();
        text(&mut c).remove("head_dim");
        text(&mut c).remove("layer_types");
        assert_eq!(crate::qwen35::Config35::parse(&c.to_string(), "m", None).unwrap().head_dim, 256);
        assert_eq!(crate::qwen35::Config35::parse(&c.to_string(), "m", None).unwrap().kinds.len(), 64);
    }

    /// Qwen3.8-Flash-Next's config (`Qwen4ExpTextConfig`) leaves out its experts' widths (512 and a shared expert of 512) and its head width (256), and the top
    /// `partial_rotary_factor` reaches its rotary where `rope_parameters` lacks it; before, the widths and the head were refused and the top key dropped.
    #[test]
    fn flash_nexts_missing_widths_are_transformers_defaults_and_its_top_rotary_key_is_read() {
        let mut c: Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen4x_config.json")).unwrap();
        let released = describe(&c).unwrap();
        let shape = |d: &crate::runtime::describe::Described, suffix: &str| {
            d.shapes.iter().find(|(n, _)| n.contains("layers.0.") && n.ends_with(suffix)).map(|(_, s)| s.clone())
        };
        assert_eq!(
            (shape(&released, "experts.gate_up_proj"), shape(&released, "shared_expert.up_proj.weight")),
            (Some(vec![512, 1280, 2560]), Some(vec![640, 2560]))
        );
        for k in ["moe_intermediate_size", "shared_expert_intermediate_size", "head_dim"] {
            text(&mut c).remove(k);
        }
        let d = describe(&c).unwrap();
        assert_eq!((shape(&d, "experts.gate_up_proj"), shape(&d, "shared_expert.up_proj.weight")), (Some(vec![512, 1024, 2560]), Some(vec![512, 2560])));
        assert_eq!(d.desc.rope.as_ref().unwrap().dim, released.desc.rope.as_ref().unwrap().dim);
        // (the rotary: a top key when `rope_parameters` has none, and `rope_parameters` first)
        let t = text(&mut c);
        t["rope_parameters"].as_object_mut().unwrap().remove("partial_rotary_factor");
        t.insert("partial_rotary_factor".into(), 0.5.into());
        assert_eq!(describe(&c).unwrap().desc.rope.as_ref().unwrap().dim, 128);
        text(&mut c)["rope_parameters"]["partial_rotary_factor"] = 0.25.into();
        assert_eq!(describe(&c).unwrap().desc.rope.as_ref().unwrap().dim, 64);
    }
}
