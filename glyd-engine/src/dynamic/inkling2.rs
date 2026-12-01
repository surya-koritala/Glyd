//! Inkling 2's layout (`inkling2`, Inkling-2-Small) on the executor (`lower`): each layer an attention and a block of experts, every block's input the normed
//! depth mix of the groups of layers before it and the open group's partial sum (its block attention residuals, `kinds::DepthMixP::normed`: kernels/residual.cu
//! `depth_mix` of `normed`), the final norm's input the mix by the model's query. A layer's attention is the attention kind's operation (`attn::AttnOp`) of no
//! rotary: the relative logits and the log-scaled temperature in its warp kernels, its sink a row's own (`AttnOp::sink_col`), its output gate a value a
//! channel; before it, in the projection's rows, the keys' and values' short convolutions (`Op::ConvRes` divided by sqrt(taps + 1); on the full layers
//! `Op::ConvDyn`, the taps each row's own product plus the static ones, divided by sqrt(2 taps + 1)), and the queries', keys' and relative states' L2
//! clips (`Op::HeadClip`). A full layer's queries, keys and values read three mixes (`Op::DepthMix` then two `Op::DepthMixInto`), each normed by its own
//! weight, their products three matrices whose rows `Op::Cols` lays out as the attention reads them. The experts are the Moe kind's (`experts::block`:
//! sigmoid scores and a choice bias, the soft-capped SwiGLU, the stacks' interleaved rows put back as they are read); each block's output through a scaled
//! short convolution. Loaded by the executor's loader from the lowered description, which names every matrix and small tensor.

use super::{Dyn, ModelDesc, Op, Opts, Placing, Slot, SmallForm, Stage};
use crate::ffi::{err, Error, Result};
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::{Described, Source};
use std::path::Path;

/// The name of the layout in its refusals and its description.
pub(crate) const FAMILY: &str = "an Inkling 2 model";

/// The parts no other lowering runs that this one does (`split::not_run_except`): the normed depth mix, the L2 clips, the dynamic convolutions, a sink a row,
/// three inputs of an attention; and Inkling's, which it shares (the relative logits, the temperature, the convolutions with their residual, the stacks'
/// interleaved rows).
pub const RUNS: &[&str] = &[
    crate::runtime::kinds::DepthMixP::NORMED_NOT_RUN,
    crate::runtime::kinds::Attn::CLIP_NOT_RUN,
    crate::runtime::kinds::Attn::KV_DYN_NOT_RUN,
    crate::runtime::kinds::Attn::TOKEN_SINKS_NOT_RUN,
    crate::runtime::kinds::Attn::KV_IN_NOT_RUN,
    crate::runtime::kinds::Attn::REL_NOT_RUN,
    crate::runtime::kinds::Attn::LOG_SCALE_NOT_RUN,
    crate::runtime::kinds::ConvRes::NOT_RUN,
    super::split::DEINTERLEAVED_NOT_RUN,
];

/// The refusal of experts stored quantized in a stack whose gate and up rows are interleaved (the release's FP8 experts, `describe::Described::scales` of a
/// `Source::Deinterleaved` stack): the loader reads such a stack's bf16 rows alone.
pub const QUANTIZED_STACK_NOT_RUN: &str =
    "experts stored quantized (FP8 with a byte's scale a run of 32) in stacks whose gate and up rows are interleaved, which the executor's loaders do not read yet";

/// The model in `dir`, every layer on the options' GPU.
pub fn load(dir: &Path, o: &Opts) -> Result<Dyn> {
    let m = ModelConfig::load(dir)?;
    let layers = ends(dir, &m)?.0;
    stage(dir, &m, o, Stage::whole(layers), None)
}

/// The model's description, its label, its end tokens (generation_config.json's, else the config's) and its most positions (`model_max_length`).
fn config(dir: &Path, cfg: &ModelConfig) -> Result<(Described, String, Vec<i64>, usize)> {
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, cfg)?;
    let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok();
    let mut eos = crate::runtime::config::eos_ids(&cfg.text, generation.as_deref());
    if eos.is_empty() {
        eos = crate::runtime::config::eos_ids(&cfg.top, None);
    }
    let max_pos = cfg.shared.max_position_embeddings.ok_or_else(|| Error("no max_position_embeddings or model_max_length".into()))?;
    Ok((kinds, label, eos, max_pos))
}

/// The layers and end tokens of the model in `dir` (the dynamic route's `Loader::ends`): a layer is an attention block and a block of experts.
pub fn ends(dir: &Path, m: &ModelConfig) -> Result<(usize, Vec<i64>)> {
    let (kinds, _, eos, _) = config(dir, m)?;
    Ok((kinds.desc.blocks.len() / 2, eos))
}

/// The dynamic route's stage of the model (src/dynamic/split.rs `StageLoad`): stage `st`'s layers, each block of experts the Moe kind's (`experts::block`: its
/// router with its choice bias, its experts as the checkpoint stacks them, their interleaved rows put back as they are read) at the options' level, every expert
/// on its GPU, or in the expert cache as `caching` says where it is given, as AliceAI's (`alice::stage`). No GPU has run this layout.
pub fn stage(dir: &Path, m: &ModelConfig, o: &Opts, st: Stage, caching: Option<&crate::hbg_store::HbCaching>) -> Result<Dyn> {
    let (kinds, label, eos, max_pos) = config(dir, m)?;
    let d = lower(&kinds, eos, max_pos, &st).map_err(|e| e.context(&label))?;
    if caching.is_some() && super::experts::of_layers(&kinds, st.layers, 2).next().is_none() {
        return err(format!("{label}: it has no experts to keep in the expert cache"));
    }
    let store = caching.map(crate::hbg_store::store_for);
    let held = super::experts::Held {
        hb: None,
        cache: caching.zip(store.as_ref()),
        ordinal: o.device,
        f8: None,
        dense: None,
        codebooks: None,
        codes: None,
        stored: None,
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
    let placing = Placing { across: false, ram: crate::dense_ram::Placer::last(st.layers.0, st.layers.1, caching.map_or(0, |x| x.dense)), hi: None };
    Dyn::new_placed(dir, m, d, None, st, o, &experts, &placing).map_err(|e| e.context(&label))
}

/// The description `d` lowered for stage `st` (layers `st.layers`, the last stage's head): see the module's words. Refused by name: a part no operation of
/// this layout runs, a layer that is not an attention of no rotary (normed by L2 clips) then a block of experts on the depth mix, a depth mix whose norms are
/// not one RMS norm at 1e-6 (the mix's norms' epsilon, `kinds::NORMED_MIX_EPS`), more than 15 groups, experts stored quantized in interleaved stacks.
pub fn lower(d: &Described, eos: Vec<i64>, max_pos: usize, st: &Stage) -> Result<ModelDesc> {
    use super::attn::AttnOp;
    use super::lower::{item, role};
    use super::{DepthMixOp, MoeOp, NormW, Ring, SLOTS};
    use crate::runtime::kinds::{Body, Collapse, DepthMixP, Ffn, Mixer, NormKind, NormWeight, Residual, NORMED_MIX_EPS};
    super::split::runs_with(d, RUNS)?;
    let what = FAMILY;
    let m = &d.desc;
    let h = m.hidden;
    if m.blocks.len() % 2 != 0 || m.blocks.is_empty() {
        return err(format!("{what}: {} blocks, where each layer is an attention block and a block of experts", m.blocks.len()));
    }
    let layers = m.blocks.len() / 2;
    if m.head.collapse != Collapse::NormedMix
        || m.head.scale != 1.0
        || m.head.correction
        || m.head.vocab_scale.is_some()
        || m.embed.streams != 1
        || m.embed.scale != 1.0
    {
        return err(format!(
            "{what}: a head of {:?} over {} streams, where the normed mix of every source is normed into the head's product",
            m.head, m.embed.streams
        ));
    }
    // (one RMS norm times its weight everywhere, at the normed mix's epsilon: the kernel norms the sources and the mix at one epsilon)
    let n0 = m.final_norm;
    let rms = |n: &crate::runtime::kinds::Norm| n.kind == NormKind::Rms && n.weight == NormWeight::Plain && n.eps == NORMED_MIX_EPS;
    if !rms(&n0) || m.embed.norm.as_ref().is_some_and(|n| !rms(n)) || m.embed.norm.is_none() {
        return err(format!(
            "{what}: norms of {n0:?} and an embedding's of {:?}, where every norm is an RMS norm times its weight at {NORMED_MIX_EPS}",
            m.embed.norm
        ));
    }
    if let Some(b) = m.blocks.iter().position(|b| !rms(&b.norm_in) || b.norm_out.is_some()) {
        return err(format!(
            "{what}: block {b}'s norms are {:?} and {:?}, where every block has the model's one norm before it",
            m.blocks[b].norm_in, m.blocks[b].norm_out
        ));
    }
    // (the release's FP8 experts: their scales named beside stacks of interleaved rows, which no loader reads)
    if d.blocks.iter().flatten().any(|(r, s)| r.starts_with("experts_") && matches!(s, Source::Deinterleaved(n) if d.scales.contains_key(n))) {
        return err(QUANTIZED_STACK_NOT_RUN);
    }
    let eps = n0.eps;
    let shape = |n: &str| d.shapes.get(n).cloned();
    let one = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("{what}: the role {r} is {x:?}, where one tensor is")),
    };
    let mut starts = Vec::with_capacity(layers);
    for l in 0..layers {
        let (ab, fb) = (&m.blocks[2 * l], &m.blocks[2 * l + 1]);
        match (&ab.residual, &fb.residual) {
            (Residual::DepthMix(a @ DepthMixP { normed: true, .. }), Residual::DepthMix(DepthMixP { starts: false, normed: true, queries: 1 })) => {
                starts.push(a.starts)
            }
            r => return err(format!("{what}: layer {l}'s residuals are {r:?}, not the normed depth mix")),
        }
        match (&ab.body, &fb.body) {
            (Body::Mixer(Mixer::Attention(a)), Body::Ffn(Ffn::Moe(e))) => {
                let queries = if a.kv_in { 3 } else { 1 };
                if a.rope.is_some() || a.q_norm.is_some() || a.k_norm.is_some() || a.clip.is_none() || a.rel.is_none() || a.conv.is_none() || !a.token_sinks {
                    return err(format!("{what}: layer {l}'s attention is {a:?}, where it is Inkling 2's: no rotary, clips, relative logits, a sink a token"));
                }
                if !matches!(ab.residual, Residual::DepthMix(r) if r.queries == queries) || a.kv_dyn != a.kv_in || !a.conv.is_some_and(|c| c.scaled) {
                    return err(format!(
                        "{what}: layer {l}'s attention reads {queries} inputs and convolves {:?} (dynamic {}): three and dynamic together",
                        a.conv, a.kv_dyn
                    ));
                }
                if a.v_norm.is_none_or(|n| n.weight != NormWeight::None || n.eps != eps) || a.gate.is_none() || a.kv_from.is_some() || a.v_res || a.k_eq_v {
                    return err(format!("{what}: layer {l}'s attention's values, gate or keys are {a:?}, not Inkling 2's"));
                }
                if e.conv.is_none_or(|c| !c.scaled) || e.shared.is_some() || e.sink > 0 || e.latent.is_some() {
                    return err(format!("{what}: layer {l}'s experts are {e:?}, where they are Inkling 2's: a scaled convolution after them, nothing beside"));
                }
                super::experts::cfg(e, h, 0).map_err(|x| x.context(format!("{what}: layer {l}")))?;
            }
            b => return err(format!("{what}: layer {l}'s blocks are {b:?}, not an attention and a block of experts")),
        }
    }
    let groups = starts.iter().filter(|&&s| s).count();
    if starts.first() != Some(&true) || groups > 15 {
        return err(format!("{what}: {groups} groups of layers, the first layer opening one or not: the depth mix takes up to 15, from the first layer"));
    }
    let (mut mats, mut small, mut forms) = (Vec::new(), Vec::<String>::new(), Vec::new());
    let name = |small: &mut Vec<String>, n: String| -> usize {
        small.push(n);
        small.len() - 1
    };
    // (the normed mix's projection: a tensor of ones the hidden width, the query's factor; a weightless norm's ones too)
    let ones = name(&mut small, String::new());
    forms.push((ones, SmallForm::Ones(h)));
    let (mut n_moe, mut states, mut rings, mut ops_all) = (0, Vec::new(), Vec::new(), Vec::with_capacity(layers));
    let (mut proj_w, mut q_w, mut a_w, mut kv_w, mut three) = (0, 0, 0, 0, false);
    for l in 0..layers {
        let before = starts[..l].iter().filter(|&&s| s).count();
        if !(st.layers.0..st.layers.1).contains(&l) {
            ops_all.push(Vec::new());
            continue;
        }
        let (ar, fr) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        let Body::Mixer(Mixer::Attention(a)) = &m.blocks[2 * l].body else { unreachable!("checked above") };
        let Body::Ffn(Ffn::Moe(e)) = &m.blocks[2 * l + 1].body else { unreachable!("checked above") };
        let (taps, nq, nk, hd) = (a.conv.map_or(0, |c| c.taps), a.heads, a.kv_heads, a.head_dim);
        if taps == 0 || taps > crate::kern::SHORT_CONV_TAPS || hd > 512 {
            return err(format!(
                "{what}: layer {l}'s convolutions of {taps} taps and heads of {hd}: the kernels take 1 to {} taps and heads to 512",
                crate::kern::SHORT_CONV_TAPS
            ));
        }
        let (clip, rel) = (a.clip.unwrap_or(crate::runtime::kinds::L2Clip { qk: 0.0, rel: 0.0 }), a.rel.map_or(0, |r| r.dim));
        // (the mixes' queries, a row of the layer's tensor each; the first layer's attention, which no group precedes, has none: its mix is the embedding)
        let query = |small: &mut Vec<String>, forms: &mut Vec<(usize, SmallForm)>, roles: &[(String, Source)], row: usize| -> Result<usize> {
            match role(roles, "mix_query") {
                None if before == 0 && starts[l] => Ok(ones),
                None => err(format!("{what}: layer {l}'s mix has no query, after a group of layers closed")),
                Some(Source::Tensor(n)) => {
                    let at = name(small, n.clone());
                    forms.push((at, SmallForm::Row(row, h)));
                    Ok(at)
                }
                Some(x) => err(format!("{what}: layer {l}'s mix's query is {x:?}, where one tensor is")),
            }
        };
        let norm_in = name(&mut small, one(ar, "norm_in")?);
        let mix =
            |add: bool, nb: usize, w_n: usize, push: Option<usize>, w: usize| DepthMixOp { add, nb, w_n, w_p: ones, push, w, eps, plus1: false, normed: true };
        let push = starts[l].then_some(before);
        let mut op = AttnOp::of(a, Slot::Proj, rings.len(), None, None)?;
        let table = name(&mut small, one(ar, "rel_table")?);
        op = op.with_rel_table(table)?;
        rings.push(Ring::kv(hd, nk, a.window.unwrap_or(0)));
        let (stride, k_off, kv) = (op.stride, op.k_off, nk * hd);
        let v_off = op.v_off.ok_or_else(|| Error(format!("{what}: layer {l}'s attention with no values of its own")))?;
        let gate = op.gate.ok_or_else(|| Error(format!("{what}: layer {l}'s attention with no gate")))?;
        let rel_at = op.rel.map_or(0, |r| r.off);
        if v_off != k_off + kv || gate.off != v_off + kv {
            return err(format!(
                "{what}: layer {l}'s projection's rows of keys at {k_off}, values at {v_off}, gate at {}: not the layout laid out here",
                gate.off
            ));
        }
        let mut ops = Vec::new();
        let m0 = mats.len();
        let s0 = states.len();
        if a.kv_in {
            // (three mixes of the same sources, each by its own query and normed by its own weight: the queries' first (which adds the block before), the values'
            // last (which closes the group where the layer opens one))
            let (kn, vn) = (name(&mut small, one(ar, "k_in_norm")?), name(&mut small, one(ar, "v_in_norm")?));
            let (qq, kq, vq) = (query(&mut small, &mut forms, ar, 0)?, query(&mut small, &mut forms, ar, 1)?, query(&mut small, &mut forms, ar, 2)?);
            ops.push(Op::DepthMix(mix(l > st.layers.0, before, qq, None, norm_in)));
            ops.push(Op::DepthMixInto { mix: mix(false, before, kq, None, kn), y: Slot::Hq });
            ops.push(Op::DepthMixInto { mix: mix(false, before, vq, push, vn), y: Slot::Kv });
            // (the queries' input's products (q, the gate, the relative states, the sink), the keys' (k and its taps), the values' (v and its taps): three
            // matrices into slots of their own, then laid out in the projection's rows as the attention reads them)
            let (qa, kb, vc) = (
                item(vec![one(ar, "q")?, one(ar, "g")?, one(ar, "rel")?, one(ar, "sink_proj")?], &shape)?,
                item(vec![one(ar, "k")?, one(ar, "k_dconv_proj")?], &shape)?,
                item(vec![one(ar, "v")?, one(ar, "v_dconv_proj")?], &shape)?,
            );
            let (wa, wb) = (qa.rows, kb.rows);
            let wq = nq * hd;
            if wa != wq + (stride - gate.off) || wb != kv + nk * taps || vc.rows != wb {
                return err(format!("{what}: layer {l}'s products of {wa}, {wb} and {} rows, where the attention reads {stride} a row", vc.rows));
            }
            mats.extend([qa, kb, vc]);
            a_w = a_w.max(wa);
            kv_w = kv_w.max(wb);
            three = true;
            ops.extend([
                Op::Linear { w: m0, x: Slot::H, y: Slot::Mix, name: "attention: the queries' input's products" },
                Op::Linear { w: m0 + 1, x: Slot::Hq, y: Slot::Cp, name: "attention: the keys' input's products" },
                Op::Linear { w: m0 + 2, x: Slot::Kv, y: Slot::Iq, name: "attention: the values' input's products" },
                Op::Cols { from: Slot::Mix, from_row: wa, from_at: 0, to: Slot::Proj, to_row: stride, to_at: 0, width: wq },
                Op::Cols { from: Slot::Mix, from_row: wa, from_at: wq, to: Slot::Proj, to_row: stride, to_at: gate.off, width: wa - wq },
                Op::Cols { from: Slot::Cp, from_row: wb, from_at: 0, to: Slot::Proj, to_row: stride, to_at: k_off, width: kv },
                Op::Cols { from: Slot::Iq, from_row: wb, from_at: 0, to: Slot::Proj, to_row: stride, to_at: v_off, width: kv },
            ]);
            // (the keys' and values' dynamic convolutions, a state each, their taps the products' rows after the keys' and the values')
            let (kw, vw) = (name(&mut small, one(ar, "k_dconv")?), name(&mut small, one(ar, "v_dconv")?));
            states.extend([crate::runtime::kinds::ConvRes::plain(taps).state(kv) * 4, crate::runtime::kinds::ConvRes::plain(taps).state(kv) * 4]);
            let div = a.conv.map_or(1.0, |c| c.divisor(true));
            ops.extend([
                Op::ConvDyn { x: Slot::Proj, row: stride, at: k_off, d: kv, heads: nk, w: kw, dy: Slot::Cp, dy_row: wb, dy_at: kv, state: s0, taps, div },
                Op::ConvDyn { x: Slot::Proj, row: stride, at: v_off, d: kv, heads: nk, w: vw, dy: Slot::Iq, dy_row: wb, dy_at: kv, state: s0 + 1, taps, div },
            ]);
        } else {
            let q = query(&mut small, &mut forms, ar, 0)?;
            ops.push(Op::DepthMix(mix(l > st.layers.0, before, q, push, norm_in)));
            let all = item(vec![one(ar, "q")?, one(ar, "k")?, one(ar, "v")?, one(ar, "g")?, one(ar, "rel")?, one(ar, "sink_proj")?], &shape)?;
            if all.rows != stride {
                return err(format!("{what}: layer {l}'s product of {} rows, where the attention reads {stride} a row", all.rows));
            }
            mats.push(all);
            ops.push(Op::Linear { w: m0, x: Slot::H, y: Slot::Proj, name: "attention: the products" });
            // (the keys' and values' convolutions side by side, their taps the two tensors joined, one state)
            let w = name(&mut small, format!("{}|{}", one(ar, "k_conv")?, one(ar, "v_conv")?));
            forms.push((w, SmallForm::Joined));
            states.push(crate::runtime::kinds::ConvRes::plain(taps).state(2 * kv) * 4);
            let div = a.conv.map_or(1.0, |c| c.divisor(false));
            ops.push(Op::ConvRes { x: Slot::Proj, row: stride, at: k_off, d: 2 * kv, w, state: s0, taps, div });
        }
        // (the clips: the queries times their scales, the keys as they are after their convolution, the relative states times theirs)
        let (qs, rs) = (name(&mut small, one(ar, "q_scale")?), name(&mut small, one(ar, "rel_scale")?));
        ops.extend([
            Op::HeadClip { x: Slot::Proj, row: stride, at: 0, heads: nq, dim: hd, w: Some(qs), t: clip.qk },
            Op::HeadClip { x: Slot::Proj, row: stride, at: k_off, heads: nk, dim: hd, w: None, t: clip.qk },
            Op::HeadClip { x: Slot::Proj, row: stride, at: rel_at, heads: nq, dim: rel, w: Some(rs), t: clip.rel },
        ]);
        let o = mats.len();
        mats.push(item(vec![one(ar, "o")?], &shape)?);
        let oc = name(&mut small, one(ar, "o_conv")?);
        states.push(crate::runtime::kinds::ConvRes::plain(taps).state(h) * 4);
        let so = states.len() - 1;
        let div = a.conv.map_or(1.0, |c| c.divisor(false));
        ops.extend([
            Op::Attn(op),
            Op::Linear { w: o, x: Slot::Att, y: Slot::O, name: "attention: o product" },
            Op::ConvRes { x: Slot::O, row: h, at: 0, d: h, w: oc, state: so, taps, div },
        ]);
        (proj_w, q_w) = (proj_w.max(stride), q_w.max(nq * hd));
        // (the experts read the mix of the groups, this layer's attention in the partial sum, normed; their output through its convolution, the layer's second add)
        let post = name(&mut small, one(fr, "norm_in")?);
        let fq = query(&mut small, &mut forms, fr, 0)?;
        let nb = before + usize::from(starts[l]);
        let fc = name(&mut small, one(fr, "out_conv")?);
        states.push(crate::runtime::kinds::ConvRes::plain(taps).state(h) * 4);
        let sf = states.len() - 1;
        let fdiv = e.conv.map_or(1.0, |c| c.divisor(false));
        ops.extend([
            Op::DepthMix(mix(true, nb, fq, None, post)),
            Op::Moe(MoeOp::of(n_moe)),
            Op::ConvRes { x: Slot::O, row: h, at: 0, d: h, w: fc, state: sf, taps: e.conv.map_or(taps, |c| c.taps), div: fdiv },
        ]);
        n_moe += 1;
        if l + 1 == st.layers.1 && !st.last {
            ops.push(Op::Add { x: Slot::O });
        }
        ops_all.push(ops);
    }
    if st.last {
        let q = match role(&d.extra, "out_mix_query") {
            Some(Source::Tensor(n)) => {
                let at = name(&mut small, n.clone());
                forms.push((at, SmallForm::Row(0, h)));
                at
            }
            x => return err(format!("{what}: the final mix's query is {x:?}, where one tensor is")),
        };
        let w = name(&mut small, d.final_norm.clone());
        let last = ops_all.last_mut().ok_or_else(|| Error(format!("{what}: no layers")))?;
        last.push(Op::DepthMix(DepthMixOp { add: st.layers.1 > st.layers.0, nb: groups, w_n: q, w_p: ones, push: None, w, eps, plus1: false, normed: true }));
    }
    // (the embedding normed in place by its own weight, on the first stage)
    let first = match (st.layers.0, role(&d.extra, "embed_norm")) {
        (0, Some(Source::Tensor(n))) => Op::RmsNorm { x: Slot::X, w: name(&mut small, n.clone()), y: Slot::X, weight: NormW::Plain, eps },
        (0, x) => return err(format!("{what}: the embedding's norm's weight is {x:?}, where one tensor is (the model's role embed_norm)")),
        _ => Op::Nop,
    };
    let e = mats.len();
    mats.push(item(vec![d.embed.clone()], &shape)?);
    let lm = match &d.head {
        Some(head) => {
            mats.push(item(vec![head.clone()], &shape)?);
            e + 1
        }
        None => e,
    };
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, h),
        (Slot::H, h),
        (Slot::O, h),
        (Slot::Blk, groups * h),
        (Slot::Proj, proj_w),
        (Slot::Qo, q_w),
        (Slot::Att, q_w),
        (Slot::Hq, if three { h } else { 0 }),
        (Slot::Kv, if three { h } else { 0 }),
        (Slot::Mix, a_w),
        (Slot::Cp, kv_w),
        (Slot::Iq, kv_w),
    ] {
        widths[s as usize] = w;
    }
    Ok(ModelDesc {
        family: what,
        hidden: h,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms,
        ropes: Vec::new(),
        rings,
        first,
        layers: ops_all,
        states,
        final_norm: None,
        decoded: false,
        skinny: false,
        embed: e,
        lm,
        softcap: m.head.softcap.unwrap_or(0.0),
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Op, Slot, SmallForm};
    use super::lower;

    /// Inkling 2's layers lower (its small model's config, tests/fixtures/inkling2_tiny_manifest.json): the embedding normed in place by its own weight;
    /// a sliding layer's attention: its mix (layer 0's of no query, the embedding, which closes the first group), its six products one matrix, the keys'
    /// and values' convolution side by side divided by sqrt(5) (one state), the three clips, the attention (its relative logits, a sink a row, its
    /// gate), the output product and its convolution; a full layer's: three mixes (the queries', the keys' into Hq, the values' into Kv, a query each, the
    /// values' closing the group at layer 3), three products laid out by four copies, the keys' and values' dynamic convolutions divided by sqrt(9) (a
    /// state each); every block of experts on its own mix, its output's convolution; the final mix by the model's query. The planner's lowering is this.
    #[test]
    fn inkling2s_layers_lower() {
        let m: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/inkling2_tiny_manifest.json")).unwrap();
        let c: serde_json::Value = serde_json::from_str(m["config"].as_str().unwrap()).unwrap();
        let k = crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = lower(&k, Vec::new(), 4096, &super::super::Stage::whole(4)).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{d:?}"), format!("{:?}", super::super::split::lowered_described(&k, 4, 4096).unwrap()), "the planner's lowering is this one");
        let Op::RmsNorm { x: Slot::X, w, y: Slot::X, .. } = d.first else { panic!("{:?}", d.first) };
        assert_eq!(d.small[w], "model.llm.embed_norm.weight");
        // (states: a sliding layer's keys and values side by side, a full layer's apart, each output's and each feed-forward's; the last 3 inputs, fp32)
        let (kv_s, kv_f) = (2 * 64, 64);
        assert_eq!(d.states, [2 * kv_s * 3 * 4, 256 * 3 * 4, 256 * 3 * 4, kv_f * 3 * 4, kv_f * 3 * 4, 256 * 3 * 4, 256 * 3 * 4].repeat(2));
        let row = |w: usize| d.forms.iter().find(|(i, _)| *i == w).map(|x| x.1);
        for (l, ops) in d.layers.iter().enumerate() {
            let full = l % 2 == 1;
            let Op::DepthMix(q) = &ops[0] else { panic!("layer {l}: {ops:?}") };
            assert!(q.normed && q.add == (l > 0) && q.nb == usize::from(l > 0), "layer {l}: {q:?}");
            if l == 0 {
                assert_eq!((q.push, row(q.w_n)), (Some(0), Some(SmallForm::Ones(256))), "the first mix: the embedding, no query");
            }
            let at = if full {
                let [Op::DepthMixInto { mix: k, y: Slot::Hq }, Op::DepthMixInto { mix: v, y: Slot::Kv }, ..] = &ops[1..] else { panic!("layer {l}: {ops:?}") };
                assert_eq!((q.push, k.push, v.push), (None, None, (l == 3).then_some(1)), "layer {l}");
                assert_eq!((row(q.w_n), row(k.w_n), row(v.w_n)), (Some(SmallForm::Row(0, 256)), Some(SmallForm::Row(1, 256)), Some(SmallForm::Row(2, 256))));
                assert!(d.small[k.w].ends_with(&format!("layers.{l}.k_input_norm.weight")) && d.small[v.w].ends_with("v_input_norm.weight"));
                let copies = ops.iter().filter(|o| matches!(o, Op::Cols { to: Slot::Proj, .. })).count();
                let dynamic: Vec<f32> = ops.iter().filter_map(|o| if let Op::ConvDyn { div, heads: 1, taps: 4, .. } = o { Some(*div) } else { None }).collect();
                assert_eq!((copies, dynamic), (4, vec![3.0, 3.0]), "layer {l}");
                3
            } else {
                assert!(matches!(ops[2], Op::ConvRes { x: Slot::Proj, d: 256, taps: 4, div, .. } if div == 5f32.sqrt()), "layer {l}: {:?}", ops[2]);
                1
            };
            let clips: Vec<(usize, usize, bool)> =
                ops.iter().filter_map(|o| if let Op::HeadClip { heads, dim, w, .. } = o { Some((*heads, *dim, w.is_some())) } else { None }).collect();
            assert_eq!(clips, [(4, 64, true), (if full { 1 } else { 2 }, 64, false), (4, 16, true)], "layer {l}");
            let a = ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
            assert_eq!(
                (a.sink_col, a.window, a.v_norm, a.log_scale),
                (Some(a.stride - 4), if full { 0 } else { 16 }, true, full.then_some((0.5, 8.0))),
                "layer {l}"
            );
            assert!(a.rel.is_some() && a.gate.is_some() && a.warp_only() && ops[at..].iter().any(|o| matches!(o, Op::Moe(_))), "layer {l}");
            let tail: Vec<&Op> = ops.iter().rev().take(if l == 3 { 4 } else { 3 }).collect();
            assert!(matches!(tail[usize::from(l == 3)], Op::ConvRes { x: Slot::O, d: 256, .. }), "layer {l}: {tail:?}");
        }
        let Some(Op::DepthMix(last)) = d.layers[3].last() else { panic!("no final mix") };
        assert!(last.normed && last.add && last.nb == 2 && d.small[last.w_n].ends_with("output_query") && d.small[last.w] == "model.llm.norm.weight");
        assert_eq!((d.softcap, d.final_norm.is_none()), (30.0, true));
        // (the release's FP8 experts in stacks of interleaved rows: refused by name)
        let h: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/headers/Inkling-2-Small-MXFP8.json")).unwrap();
        let r = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
        let e = lower(&r, Vec::new(), 4096, &super::super::Stage::whole(48)).map(|_| ()).unwrap_err();
        assert!(e.msg.contains(super::QUANTIZED_STACK_NOT_RUN), "{}", e.msg);
    }
}
