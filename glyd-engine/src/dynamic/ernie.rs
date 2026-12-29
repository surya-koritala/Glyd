//! ERNIE 5.5's layout on the executor: layers of the compressed attention (`kinds::Comp` reading every closed window's entry, no indexer of its own) and
//! layers of the latent attention (`kinds::Mla` with its indexer), each layer's feed-forward a dense MLP or a block of experts in a latent, every block on
//! the residual streams (`Residual::Streams`), lowered for the executor's generic loader (`Dyn::new_placed_tables`). Every matrix and small tensor is
//! named from the description's roles in the order the operations index them, in the form the checkpoint stores it: a mixing matrix stored transposed is
//! turned as it is read (`SmallForm::Turned`), the three scalars of a block's mixing scale stored apart are read as one (`SmallForm::Joined`). The compressed
//! attention's rotary is the fp32 table its kernels read (kernels/dsv4.cu, `deepseek_v4::tables`), table 0; a latent attention's the bf16 one of the
//! description's, table 1. The parts of the kinds this lowering runs and no other does (`split::ERNIE_RUNS`): the stored forms, the attentions' output gate
//! from their query latent and their heads' mix, a latent attention's window beside its indexer's picks and its indexer's rotary in halves
//! (`MlaOp::with_parts`; its sinks are the operation's own), the logits' correction. The release's DSpark drafter, whose targets are read after their
//! layers, is described and left: the model lowers and loads without it, and drafting with it is refused by name (`lower::draft_head`, `head::tap`).

use super::mla::{MlaIn, MlaOp};
use super::{Dyn, HeadMix, ModelDesc, MoeOp, NormW, Op, Opts, Ring, Rope, Slot, SmallForm, Stage, StreamsMix, V4Dims, SLOTS};
use crate::ffi::{err, Error, Result};
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::{Described, Source};
use crate::runtime::kinds::{self, Act, Body, Collapse, Ffn, GateFrom, Mixer, NormKind, NormWeight, Residual};
use crate::weights::{Item, Layout};
use glyd_gpu::safetensors::Checkpoint;
use std::path::Path;

/// The model's name in its refusals.
pub(crate) const WHAT: &str = "a compressed and latent attention model";

/// The widths kernels/dsv4.cu's compressed attention takes: heads of 512, the rotary on their last 64 channels, and kernels/residual.cu's four streams.
const HEAD: usize = 512;
const ROTARY: usize = 64;
const STREAMS: usize = 4;

/// The rotary tables of the description: the compressed attention's (fp32, made by the loader: `comp_rope`) and a latent attention's (bf16).
const COMP_TABLE: usize = 0;
const MLA_TABLE: usize = 1;

/// The checkpoint tensor of a block's role (one tensor).
fn one(roles: &[(String, Source)], r: &str, at: usize) -> Result<String> {
    match roles.iter().find(|(n, _)| n == r).map(|(_, s)| s) {
        Some(Source::Tensor(t)) => Ok(t.clone()),
        Some(s) => err(format!("{WHAT}: block {at}: role {r} is {s:?}, not one tensor")),
        None => err(format!("{WHAT}: block {at}: no role {r}")),
    }
}

/// The checkpoint tensor of the model's own role `r` (`Described::extra`: the hyper-head's, the logits' correction's).
fn extra(d: &Described, r: &str) -> Result<String> {
    match d.extra.iter().find(|(n, _)| n == r).map(|(_, s)| s) {
        Some(Source::Tensor(t)) => Ok(t.clone()),
        s => err(format!("{WHAT}: the model's role {r} is {s:?}, where one tensor is")),
    }
}

/// A small tensor of role `r` as its operation reads it, its form where the checkpoint stores it otherwise: a matrix of `rows` stored transposed turned
/// (`SmallForm::Turned`), several tensors read as one (`SmallForm::Joined`: a mixing scale's three scalars stored apart).
fn small_of(roles: &[(String, Source)], r: &str, at: usize, rows: usize) -> Result<(String, Option<SmallForm>)> {
    match roles.iter().find(|(n, _)| n == r).map(|(_, s)| s) {
        Some(Source::Tensor(t)) => Ok((t.clone(), None)),
        Some(Source::Transposed(t)) => Ok((t.clone(), Some(SmallForm::Turned(rows)))),
        Some(Source::Rows(v)) if !v.is_empty() => Ok((v.join("|"), Some(SmallForm::Joined))),
        Some(s) => err(format!("{WHAT}: block {at}: role {r} is {s:?}, where a small tensor is")),
        None => err(format!("{WHAT}: block {at}: no role {r}")),
    }
}

/// The names and forms of the small tensors, in the order the operations index them.
#[derive(Default)]
struct Smalls {
    names: Vec<String>,
    forms: Vec<(usize, SmallForm)>,
}

impl Smalls {
    fn push(&mut self, (name, form): (String, Option<SmallForm>)) -> usize {
        if let Some(f) = form {
            self.forms.push((self.names.len(), f));
        }
        self.names.push(name);
        self.names.len() - 1
    }

    fn tensor(&mut self, name: String) -> usize {
        self.push((name, None))
    }
}

/// The compressed attention's rotary of `d` (its compressed layers' one, which the loader makes the fp32 table 0 of), where it has a compressed layer.
pub(crate) fn comp_rope(d: &Described) -> Option<kinds::Rope> {
    d.desc.blocks.iter().find_map(|b| match &b.body {
        Body::Mixer(Mixer::Compressed(c)) => Some(c.rope.clone()),
        _ => None,
    })
}

/// The executor's description of `d` for stage `st` (layers `st.layers`; the embedding where the stage is the first, the hyper-head, the final norm, the LM head
/// and the logits' correction where the last). Each layer is a mixer block (the compressed attention or the latent attention) then a feed-forward block (a
/// dense MLP or a block of experts), each between the streams' mix (`Op::StreamsPre`) and their update (`Op::StreamsPost`).
///
/// A compressed layer: q's low rank (q_a, its norm, q_b), the heads normed and turned (`Op::CompQ`), the key-value row into the window's ring (`Op::CompKv`),
/// the compressor of every `ratio` tokens into its entries' ring (`Op::Compress`, its two products one small tensor), the attention over the window and every
/// closed entry with the sinks (`Op::CompAttn`), the heads' mix (`Op::HeadMix`), the grouped low rank (`Op::OGroupLora`, a group's rows of o_a a matrix), the
/// gate of q's normed latent (`g` into Mid, `Op::SigmoidGate` on M) and o_b. A latent layer: the latent attention's operation (`MlaOp`, its products apart).
/// A dense MLP: its gate and up as one product, its activation (SiTU), down. A block of experts: the latent block's (`experts::latent_resident`).
pub fn lower(d: &Described, eos: Vec<i64>, max_pos: usize, st: &Stage) -> Result<ModelDesc> {
    super::split::runs_with(d, super::split::ERNIE_RUNS)?;
    let m = &d.desc;
    let h = m.hidden;
    if m.blocks.len() % 2 != 0 || m.blocks.is_empty() {
        return err(format!("{WHAT}: {} blocks, where each layer is a mixer block then a feed-forward block", m.blocks.len()));
    }
    let layers = m.blocks.len() / 2;
    // the streams: every block's the same mHC, four streams, not lagged
    let s0 = match m.blocks[0].residual {
        Residual::Streams(s) => s,
        ref r => return err(format!("{WHAT}: block 0's residual is {r:?}, not the streams'")),
    };
    if let Some((b, r)) = m.blocks.iter().enumerate().map(|(b, x)| (b, &x.residual)).find(|(_, r)| **r != Residual::Streams(s0)) {
        return err(format!("{WHAT}: block {b}'s residual is {r:?}, where block 0's is {s0:?}: one form of the streams"));
    }
    if s0.lagged || s0.apart.is_some() || s0.streams != STREAMS || m.embed.streams != STREAMS || m.embed.scale != 1.0 || m.embed.norm.is_some() {
        return err(format!(
            "{WHAT}: streams of {s0:?} from an embedding of {:?}: the kernels take mHC's four streams of the plain embedding, not lagged",
            m.embed
        ));
    }
    let norms = m.blocks.iter().map(|b| &b.norm_in).chain([&m.final_norm]);
    if let Some(n) = norms.clone().find(|n| n.kind != NormKind::Rms || n.weight != NormWeight::Plain) {
        return err(format!("{WHAT}: a norm of {n:?}, where the streams' norms are RMS norms with a weight"));
    }
    let eps = m.final_norm.eps;
    if norms.clone().any(|n| n.eps != eps) || m.blocks.iter().any(|b| b.norm_out.is_some()) {
        return err(format!("{WHAT}: norms of more than one epsilon, or a norm after a block"));
    }
    let round = s0.rounding;
    let mix = |f: usize| if s0.eps_outside { StreamsMix::HcOutside { f, base: f + 1, scale: f + 2 } } else { StreamsMix::Hc { f, base: f + 1, scale: f + 2 } };
    let hc_rows = (2 + STREAMS) * STREAMS;
    // the head: the hyper-head's weights of the streams, the final norm, the product unscaled and uncapped, rounded to bf16 (then corrected where it says)
    if m.head.collapse != (Collapse::Weighted { eps: s0.eps, norm_eps: s0.norm_eps }) || m.head.scale != 1.0 || m.head.softcap.is_some() || m.head.tied {
        return err(format!("{WHAT}: a head of {:?}, where the executor's weighs the streams by the hyper-head and rounds its own product to bf16", m.head));
    }
    // the compressed attention's widths: one model's, the first compressed layer's
    let comp = |b: usize| match &m.blocks[b].body {
        Body::Mixer(Mixer::Compressed(c)) => Some(c),
        _ => None,
    };
    let c0 = (0..layers).find_map(|l| comp(2 * l)).cloned();
    if let Some(c) = &c0 {
        if c.head_dim != HEAD
            || c.rope.dim != ROTARY
            || h % 512 != 0
            || c.q_lora % 128 != 0
            || c.o_lora % 128 != 0
            || c.o_groups == 0
            || c.heads % c.o_groups != 0
        {
            return err(format!(
                "{WHAT}: compressed heads of {} ({} rotary) in {} groups, widths {h} / {} / {}: the kernels take heads of 512 (64 rotary) and widths of 128s",
                c.head_dim, c.rope.dim, c.o_groups, c.q_lora, c.o_lora
            ));
        }
    }
    let (mut mats, mut small, mut rings, mut states, mut ops_all) = (Vec::new(), Smalls::default(), Vec::new(), Vec::new(), Vec::new());
    let mut ropes: Vec<Rope> = Vec::new();
    if let Some(c) = &c0 {
        // (table 0: the loader's fp32 one of the compressed layers' rotary; this entry its shape alone)
        ropes.push(Rope { theta: c.rope.theta, dim: c.rope.dim, pairs: c.rope.dim / 2, trig64: false, scaled: None, learned: None });
    }
    let it = |members: Vec<String>, rows: usize, cols: usize| Item { members, rows, cols };
    let (mut n_moe, mut inter, mut all_ratio) = (0usize, 0usize, 0usize);
    // (the blocks of experts' widths: their down projection's product's rows (the latent and the shared expert's gate and up) and the latent)
    let (mut dg_rows, mut latent) = (0usize, 0usize);
    for l in 0..layers {
        let (ab, fb) = (2 * l, 2 * l + 1);
        let (a, f) = (&d.blocks[ab], &d.blocks[fb]);
        // the layer's kinds, checked whatever the stage (a split hands each stage the same buffers)
        let mixer = match &m.blocks[ab].body {
            Body::Mixer(Mixer::Compressed(c)) => {
                let c0 = c0.as_ref().expect("a compressed layer");
                if (c.heads, c.head_dim, c.q_lora, c.o_groups, c.o_lora, c.window, &c.rope)
                    != (c0.heads, c0.head_dim, c0.q_lora, c0.o_groups, c0.o_lora, c0.window, &c0.rope)
                {
                    return err(format!("{WHAT}: layer {l}'s compressed attention is of other widths than the first's: {c:?}"));
                }
                if c.indexer.is_some() || c.share.is_some() || c.overlap || c.ratio == 1 {
                    return err(format!(
                        "{WHAT}: layer {l}'s compressed attention of an indexer, shared parts or windows that overlap: this lowering's read every closed entry \
                         of windows apart (the compressed attention's own lowering takes the others)"
                    ));
                }
                if let Some(g) = c.gate.filter(|g| g.from != GateFrom::Latent || g.act != Act::Sigmoid || g.norm.is_some()) {
                    return err(format!(
                        "{WHAT}: layer {l}'s compressed attention's gate of {g:?}: the kernels gate by the sigmoid of the query latent's product"
                    ));
                }
                if c.ratio > 0 {
                    all_ratio = if all_ratio == 0 { c.ratio } else { all_ratio.min(c.ratio) };
                }
                Some(c)
            }
            Body::Mixer(Mixer::Mla(_)) => None,
            b => return err(format!("{WHAT}: layer {l}'s first block is {b:?}, not a compressed or latent attention")),
        };
        let mlp = match &m.blocks[fb].body {
            Body::Ffn(Ffn::Mlp(x)) => {
                if let Some(why) = x.not_run() {
                    return err(format!("{WHAT}: layer {l}'s MLP: {why}"));
                }
                let act = match (x.act, x.gated, x.bias, x.clamp) {
                    (Act::Situ { beta, linear }, true, false, None) => crate::moe::Act::Situ { beta, linear },
                    (Act::Silu, true, false, None) => crate::moe::Act::SwiGlu { limit: None },
                    _ => return err(format!("{WHAT}: layer {l}'s MLP of {x:?}, where the executor's is a gated SiTU or SiLU with no bias")),
                };
                let gate = one(f, "gate", fb)?;
                let rows = d.shapes.get(&gate).map(|s| s[0]).ok_or_else(|| Error(format!("{WHAT}: no shape for {gate}")))?;
                if inter != 0 && inter != rows {
                    return err(format!("{WHAT}: layer {l}'s MLP of {rows}, where an earlier layer's is {inter}: one width"));
                }
                inter = rows;
                Some(act)
            }
            Body::Ffn(Ffn::Moe(e)) => {
                super::experts::cfg_shared(e, h, 0).map_err(|x| x.context(format!("{WHAT}: layer {l}")))?;
                let lat = e.latent.as_ref().ok_or_else(|| Error(format!("{WHAT}: layer {l}'s experts in no latent, where the latent block's work in one")))?;
                let shared = match (&e.shared, role_rows(d, f, "shared_gate")) {
                    (Some(_), Some(r)) => 2 * r,
                    (Some(_), None) => return err(format!("{WHAT}: layer {l}'s shared expert has no shape")),
                    (None, _) => 0,
                };
                dg_rows = dg_rows.max(if shared > 0 { super::lower::fused(lat.dim + shared) } else { lat.dim });
                latent = latent.max(lat.dim);
                None
            }
            b => return err(format!("{WHAT}: layer {l}'s feed-forward is {b:?}")),
        };
        // (a stage's blocks of experts are its own layers', numbered from its first: `experts::of_layers`)
        if !(st.layers.0..st.layers.1).contains(&l) {
            ops_all.push(Vec::new());
            continue;
        }
        let mut ops = Vec::new();
        // the streams' mix into the mixer's input, its norm the block's
        let streams_pre = |small: &mut Smalls, roles: &[(String, Source)], b: usize| -> Result<Op> {
            let norm = small.tensor(one(roles, "norm_in", b)?);
            let f = small.push(small_of(roles, "hc_fn", b, hc_rows)?);
            small.push(small_of(roles, "hc_base", b, 1)?);
            small.push(small_of(roles, "hc_scale", b, 1)?);
            Ok(Op::StreamsPre { mix: mix(f), norm, round })
        };
        ops.push(streams_pre(&mut small, a, ab)?);
        match (mixer, &m.blocks[ab].body) {
            (Some(c), _) => {
                let (nh, ql, og, ol) = (c.heads, c.q_lora, c.o_groups, c.o_lora);
                let hpg = nh / og;
                let wo_cols = nh * HEAD / og;
                let m0 = mats.len();
                mats.extend([it(vec![one(a, "q_a", ab)?], ql, h), it(vec![one(a, "q_b", ab)?], nh * HEAD, ql), it(vec![one(a, "kv", ab)?], HEAD, h)]);
                let q_norm = small.tensor(one(a, "q_a_norm", ab)?);
                let kv_norm = small.tensor(one(a, "kv_norm", ab)?);
                let ring = rings.len();
                rings.push(Ring::keys(HEAD, 1, c.window));
                ops.extend([
                    Op::Linear { w: m0, x: Slot::H, y: Slot::Proj, name: "attention: q down" },
                    Op::RmsNorm { x: Slot::Proj, w: q_norm, y: Slot::Qr, weight: NormW::Plain, eps: c.norm_eps },
                    Op::Linear { w: m0 + 1, x: Slot::Qr, y: Slot::Qo, name: "attention: q up" },
                    Op::CompQ { rope: COMP_TABLE, heads: nh, norm: c.q_head_norm },
                    Op::Linear { w: m0 + 2, x: Slot::H, y: Slot::Kv, name: "attention: kv" },
                    Op::CompKv { norm: kv_norm, rope: COMP_TABLE, ring },
                ]);
                // (the compressor of every `ratio` tokens: its key-value and gate products one small tensor [2 head, hidden], the window bias (fp32), the norm; its
                // entries a ring of their own, its open window's rows and scores two states)
                let cache = if c.ratio > 0 {
                    if !c.ape {
                        return err(format!("{WHAT}: layer {l}'s compressor has no position bias, which its kernel reads"));
                    }
                    let w = small.push((format!("{}|{}", one(a, "comp_kv", ab)?, one(a, "comp_gate", ab)?), Some(SmallForm::Joined)));
                    let ape = small.tensor(one(a, "comp_ape", ab)?);
                    let norm = small.tensor(one(a, "comp_norm", ab)?);
                    let (cache, state) = (rings.len(), states.len());
                    rings.push(Ring::entries(HEAD, c.ratio));
                    states.extend([c.ratio * HEAD * 4, c.ratio * HEAD * 4]);
                    ops.push(Op::Compress { w, ape, norm, d: HEAD, ratio: c.ratio, overlap: false, rope: COMP_TABLE, cache, state, indexer: false, raw: None });
                    Some(cache)
                } else {
                    None
                };
                let sink = small.tensor(one(a, "sinks", ab)?);
                ops.push(Op::CompAttn { ring, cache, ratio: c.ratio, picked: false, sink, rope: COMP_TABLE, heads: nh, hpg });
                // (the heads' mix over the head axis, before the grouped low rank reads them)
                // (held whole, the GGUF converter's I + V U^T: the one matrix as V, rank 0)
                if c.mix_whole {
                    let m = small.tensor(one(a, "mix", ab)?);
                    ops.push(Op::HeadMix { u: m, v: m, heads: nh, rank: 0, width: HEAD, hpg });
                } else if c.head_mix > 0 {
                    let (u, v) = (small.tensor(one(a, "mix_u", ab)?), small.tensor(one(a, "mix_v", ab)?));
                    ops.push(Op::HeadMix { u, v, heads: nh, rank: c.head_mix, width: HEAD, hpg });
                }
                // (the grouped low rank: group g's rows of o_a a matrix of its own, one after another)
                let (oa, wo) = (one(a, "o_a", ab)?, mats.len());
                mats.extend((0..og).map(|g| it(vec![crate::weights::rows_member(&oa, g * ol, (g + 1) * ol)], ol, wo_cols)));
                ops.push(Op::OGroupLora { w: wo, in_f8: false, groups: og, hpg, ol, y: Slot::M, fp8: 0 });
                // (the gate of q's normed latent on the grouped output: its product into Mid, which the low rank is done with)
                if c.gate.is_some() {
                    mats.push(it(vec![one(a, "g", ab)?], og * ol, ql));
                    ops.extend([
                        Op::Linear { w: mats.len() - 1, x: Slot::Qr, y: Slot::Mid, name: "attention: gate" },
                        Op::SigmoidGate { x: Slot::M, g: Slot::Mid, width: og * ol },
                    ]);
                }
                mats.push(it(vec![one(a, "o_b", ab)?], h, og * ol));
                ops.push(Op::Linear { w: mats.len() - 1, x: Slot::M, y: Slot::O, name: "attention: o" });
            }
            (None, Body::Mixer(Mixer::Mla(x))) => {
                // (the latent attention's rotary: table 1, its kind's; one for every latent layer)
                let table = match &x.rope {
                    None => None,
                    Some(r) => {
                        let want = Rope { theta: r.theta, dim: r.dim, pairs: r.freqs, trig64: false, scaled: None, learned: None };
                        while ropes.len() <= MLA_TABLE {
                            ropes.push(want.clone());
                        }
                        let t = &ropes[MLA_TABLE];
                        if (t.theta, t.dim, t.pairs) != (want.theta, want.dim, want.pairs) {
                            return err(format!("{WHAT}: layer {l}'s latent rotary {r:?}, where an earlier layer's is {t:?}: one table"));
                        }
                        Some(MLA_TABLE)
                    }
                };
                let q_rank = x.q_lora.ok_or_else(|| Error(format!("{WHAT}: layer {l}'s latent attention has no query latent")))?;
                let m0 = mats.len();
                let op = MlaOp::with_parts(x, MlaIn::Apart { q_a: m0, kv_a: m0 + 2 }, m0 + 1, m0 + 3, small.names.len(), rings.len(), false, table)
                    .map_err(|e| e.context(format!("{WHAT}: layer {l}")))?;
                mats.extend([
                    it(vec![one(a, "q_a", ab)?], q_rank, h),
                    it(vec![one(a, "q_b", ab)?], x.heads * (x.nope + x.rope_dim), q_rank),
                    it(vec![one(a, "kv_a", ab)?], x.kv_lora + x.rope_dim, h),
                    it(vec![one(a, "o", ab)?], h, x.heads * x.v_dim),
                ]);
                for r in ["q_a_norm", "kv_a_norm", "kv_b"] {
                    small.tensor(one(a, r, ab)?);
                }
                if let Some(ix) = op.indexer.as_ref() {
                    let layer = matches!(ix.key, super::mla::KeyNorm::Layer(_));
                    let names =
                        ["indexer_wq_b", "indexer_wk", "indexer_k_norm"].into_iter().chain(layer.then_some("indexer_k_norm_bias")).chain(["indexer_weights"]);
                    for r in names {
                        small.tensor(one(a, r, ab)?);
                    }
                }
                // (the sinks after them, then ERNIE's parts' tensors, in the operation's order: the gate of the query latent, the heads' mix's U and V)
                let parts = &op.parts;
                // (a mix held whole, rank 0, is its one matrix twice: U unread, V the matrix)
                let mix = |r: usize| if r == 0 { ["mix", "mix"] } else { ["mix_u", "mix_v"] };
                let names = op.sinks.map(|_| "sinks").into_iter().chain(parts.gate.map(|_| "g")).chain(parts.mix.iter().flat_map(|m| mix(m.2)));
                for r in names {
                    small.tensor(one(a, r, ab)?);
                }
                if small.names.len() != op.q_norm + op.small_count() {
                    return err(format!(
                        "{WHAT}: layer {l}'s latent attention: {} small tensors named, where its operation reads {}",
                        small.names.len(),
                        op.q_norm + op.small_count()
                    ));
                }
                rings.extend(op.rings());
                ops.push(Op::Mla(op));
            }
            (None, b) => return err(format!("{WHAT}: layer {l}'s first block is {b:?}")),
        }
        ops.push(Op::StreamsPost { round, gated: false });
        // the feed-forward block, on the streams
        ops.push(streams_pre(&mut small, f, fb)?);
        match mlp {
            Some(act) => {
                mats.extend([it(vec![one(f, "gate", fb)?, one(f, "up", fb)?], 2 * inter, h), it(vec![one(f, "down", fb)?], h, inter)]);
                ops.extend([
                    Op::Linear { w: mats.len() - 2, x: Slot::H, y: Slot::Gu, name: "MLP: gate and up product" },
                    Op::GatedAct { inter, act },
                    Op::Linear { w: mats.len() - 1, x: Slot::M, y: Slot::O, name: "MLP: down product" },
                ]);
            }
            None => {
                ops.push(Op::Moe(MoeOp::of(n_moe)));
                n_moe += 1;
            }
        }
        ops.push(Op::StreamsPost { round, gated: false });
        ops_all.push(ops);
    }
    // the ends: the hyper-head's collapse of the streams and the final norm into H; the logits' correction's ranges and factors
    let mut correction = None;
    if st.last {
        let x = &d.extra;
        let fns = small.push(small_of(x, "out_hc_fn", usize::MAX, STREAMS)?);
        small.push(small_of(x, "out_hc_base", usize::MAX, 1)?);
        small.push(small_of(x, "out_hc_scale", usize::MAX, 1)?);
        let norm = small.tensor(d.final_norm.clone());
        let w = [fns, fns + 1, fns + 2];
        let mix = if s0.eps_outside { HeadMix::WeightedOutside(w) } else { HeadMix::Weighted(w) };
        ops_all.last_mut().ok_or_else(|| Error(format!("{WHAT}: no layers")))?.push(Op::StreamsHead { mix, norm, round });
        if m.head.correction {
            correction = Some(small.push((format!("{}|{}", extra(d, "logit_ranges")?, extra(d, "logit_ts")?), Some(SmallForm::Joined))));
        }
    }
    let embed = mats.len();
    mats.push(it(vec![d.embed.clone()], m.vocab, h));
    let lm = match d.head.as_ref().filter(|_| st.last) {
        Some(n) => {
            mats.push(it(vec![n.clone()], m.vocab, h));
            embed + 1
        }
        None => embed,
    };
    let mut widths = [0usize; SLOTS];
    let (nh, ql, og, ol) = c0.as_ref().map_or((0, 0, 0, 0), |c| (c.heads, c.q_lora, c.o_groups, c.o_lora));
    for (sl, w) in [
        (Slot::X, h),
        (Slot::S, STREAMS * h),
        (Slot::H, h),
        (Slot::O, h),
        (Slot::Proj, ql),
        (Slot::Qr, ql),
        (Slot::Qo, nh * HEAD),
        (Slot::Kv, if c0.is_some() { HEAD } else { 0 }),
        (Slot::Cp, if c0.is_some() { 4 * HEAD } else { 0 }),
        (Slot::Att, nh * HEAD),
        (Slot::Mid, og * ol),
        (Slot::M, (og * ol).max(inter)),
        (Slot::Gu, 2 * inter),
        // (the latent block's: its down projection's product, and the latent, beside the router's input rows)
        (Slot::Mix, if n_moe > 0 { dg_rows.max(h) } else { 0 }),
        (Slot::Xc, if n_moe > 0 { latent.max(h) } else { 0 }),
    ] {
        widths[sl as usize] = w;
    }
    super::lower::pack_ends(ModelDesc {
        family: "ERNIE 5.5",
        hidden: h,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small: small.names,
        forms: small.forms,
        ropes,
        rings,
        first: Op::Streams,
        layers: ops_all,
        states,
        final_norm: None,
        decoded: false,
        few_rows_as_before: false,
        embed,
        lm,
        softcap: 0.0,
        eos,
        post: None,
        v4: c0.as_ref().map(|c| V4Dims {
            heads: c.heads,
            idx_heads: 0,
            topk: 0,
            window: c.window,
            all_ratio,
            sim: crate::cpu_fp4::Sim::Off,
            o_groups: c.o_groups,
            idx_ratio: 0,
        }),
        hc: (s0.eps, s0.sinkhorn_iters as i32),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// The rows of the tensor of role `r` in `roles`, by the description's shapes.
fn role_rows(d: &Described, roles: &[(String, Source)], r: &str) -> Option<usize> {
    match roles.iter().find(|(n, _)| n == r).map(|(_, s)| s) {
        Some(Source::Tensor(t)) => d.shapes.get(t).and_then(|s| s.first().copied()),
        _ => None,
    }
}

/// The model's layers and end tokens, from its config (`deepseek_v4::ends_of`: its mixer blocks, generation_config.json's end tokens, else the config's).
pub fn ends(dir: &Path, m: &ModelConfig) -> Result<(usize, Vec<i64>)> {
    super::deepseek_v4::ends_of(dir, m).map(|(l, e, _)| (l, e))
}

/// The whole model of `dir` on the executor.
pub fn load(dir: &Path, o: &Opts) -> Result<Dyn> {
    let m = ModelConfig::load(dir)?;
    stage(dir, &m, o, Stage::whole(ends(dir, &m)?.0), None)
}

/// Stage `st` of the model of `dir` (`m`: its config.json, parsed once), every expert on the GPU: the description lowered (`lower`), loaded by the
/// executor's loader with the compressed attention's rotary as its kernels' fp32 table (table 0), each layer's experts the latent block of bf16 experts
/// (`experts::latent_resident`). The expert cache is refused in words: none of its forms holds these experts yet.
pub fn stage(dir: &Path, m: &ModelConfig, o: &Opts, st: Stage, caching: Option<&crate::hbg_store::HbCaching>) -> Result<Dyn> {
    let (kinds, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
    if caching.is_some() {
        return err(format!("{label}: {WHAT}'s experts are all on the GPU: the expert cache holds none of their form yet"));
    }
    let (_, eos, max_pos) = super::deepseek_v4::ends_of(dir, m)?;
    let d = lower(&kinds, eos, max_pos, &st).map_err(|e| e.context(&label))?;
    let dev = crate::dev::Dev::new(o.device)?;
    let held = super::experts::Held {
        hb: None,
        cache: None,
        ordinal: o.device,
        f8: None,
        family: m.family(),
        codebooks: None,
        codes: None,
        stored: None,
        saved: None,
    };
    let hidden = kinds.desc.hidden;
    let experts = |ck: &Checkpoint, layout: Layout| -> Result<Vec<Box<dyn super::experts::MoeBlock>>> {
        let k = std::rc::Rc::new(super::experts::KernLatent::load(&dev)?);
        super::experts::of_layers(&kinds, st.layers, 2)
            .map(|(ix, moe, roles)| {
                crate::status::STATUS.beat();
                super::experts::latent_resident(moe, roles, hidden, ck, layout, (ix, &held), &k)
            })
            .collect()
    };
    // (table 0: the compressed attention's fp32 cos and sin of its frequencies, as its kernels read them)
    let comp = comp_rope(&kinds);
    let table = |k: usize, mp: usize| -> Result<Option<(crate::dev::Buf, crate::dev::Buf)>> {
        match (&comp, k) {
            (Some(r), COMP_TABLE) => super::deepseek_v4::tables(&super::deepseek_v4::freqs_of(r), mp).map(Some),
            _ => Ok(None),
        }
    };
    let o = Opts { layout: Some(o.layout.unwrap_or(Layout::Tiered)), ..o.clone() };
    Dyn::new_placed_tables(dir, m, d, None, st, &o, &experts, &super::Placing { across: true, ..Default::default() }, &table).map_err(|e| e.context(&label))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::describe::describe;

    /// The type ERNIE 5.5's release stores a tensor of the description in (its header's): the streams' and the hyper-head's mixing tensors, the routers'
    /// weights and scales, the choice bias, the compressed attention's sinks and its compressor's position bias fp32; every other bf16.
    fn released_dtype(name: &str) -> &'static str {
        let ends = ["e_score_correction_bias", "attn_sink", "compressor.ape"];
        let f32s = name.contains("hyper_connection.")
            || name.contains("mhc_contract.")
            || name.contains("block_sparse_moe.gate.")
            || ends.iter().any(|e| name.ends_with(e));
        if f32s {
            "F32"
        } else {
            "BF16"
        }
    }

    /// The small ERNIE model's manifest (tests/fixtures/ernie_tiny_manifest.json).
    fn manifest() -> serde_json::Value {
        serde_json::from_str(include_str!("../../tests/fixtures/ernie_tiny_manifest.json")).unwrap()
    }

    /// The small model's config with `keys` over it, described.
    fn tiny(keys: serde_json::Value) -> Described {
        let mut c: serde_json::Value = serde_json::from_str(manifest()["config"].as_str().unwrap()).unwrap();
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        describe(&c).unwrap_or_else(|e| panic!("{}", e.msg))
    }

    /// The manifest's tensors are its config's description's, each at the shape the description gives it and in the type the release stores it in
    /// (`released_dtype`). GLYD_BLESS_MANIFEST=1 writes them from the description.
    #[test]
    fn the_small_models_manifest_is_its_descriptions() {
        let d = tiny(serde_json::json!({}));
        let names = d.names();
        let want: Vec<serde_json::Value> = names.iter().map(|n| serde_json::json!([n, released_dtype(n), d.shapes[n]])).collect();
        if std::env::var_os("GLYD_BLESS_MANIFEST").is_some() {
            let mut m = manifest();
            m["tensors"] = serde_json::Value::Array(want.clone());
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ernie_tiny_manifest.json");
            std::fs::write(p, m.to_string()).unwrap();
            return;
        }
        assert_eq!(manifest()["tensors"].as_array().unwrap(), &want);
    }

    /// The small model is in the release's form (bf16 as released, no stored form of a quantization): each of its tensors is in the type the recorded
    /// header's tensor of its name stores (the layer and expert numbers aside), so the logits case of the release is this one, no case of its own.
    #[test]
    fn the_small_model_is_stored_as_the_release_is() {
        let h: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/headers/ERNIE-5.5-Flash-Preview-BF16.json")).unwrap();
        let released: std::collections::HashMap<&str, &str> =
            h["groups"].as_array().unwrap().iter().map(|g| (g["mask"].as_str().unwrap(), g["dtype"].as_str().unwrap())).collect();
        assert!(released.values().all(|t| matches!(*t, "BF16" | "F32")), "{released:?}");
        let tensors = manifest()["tensors"].as_array().unwrap().clone();
        assert_eq!(tensors.len(), 161);
        for t in &tensors {
            let (name, dtype) = (t[0].as_str().unwrap(), t[1].as_str().unwrap());
            assert_eq!(released.get(crate::sizes::masked(name).as_str()), Some(&dtype), "{name}");
        }
    }

    /// The small model of compressed layers lowers with every matrix and small tensor named in the form the checkpoint stores it: a mixing matrix turned,
    /// a mixing scale's three scalars joined, a group's rows of o_a a matrix of its own; each compressed layer's heads mixed and its grouped output gated by
    /// its query latent; the hyper-head's norm of the streams and every block's with the epsilon outside the root; the logits' correction; a dense MLP on
    /// the first layer and the latent block on the others. Its loader is this lowering's.
    #[test]
    fn the_small_model_of_compressed_layers_lowers_with_every_tensor_named() {
        let d = tiny(serde_json::json!({"compress_ratios": [128, 128, 128]}));
        assert!(super::super::split::loader(&d).is_ok());
        let x = super::super::split::lowered_described(&d, 3, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(super::super::unnamed(&x), None);
        let (ops, names) = (&x.layers, |i: usize| x.small[i].as_str());
        assert_eq!(ops.len(), 3);
        // (the streams' mixes: every block's with the epsilon outside the root, its matrix turned and its scale joined)
        for (l, layer) in ops.iter().enumerate() {
            let pres: Vec<&StreamsMix> = layer.iter().filter_map(|op| if let Op::StreamsPre { mix, .. } = op { Some(mix) } else { None }).collect();
            assert_eq!(pres.len(), 2, "layer {l}");
            for m in pres {
                let StreamsMix::HcOutside { f, base, scale } = *m else { panic!("layer {l}: {m:?}") };
                assert!(x.forms.contains(&(f, SmallForm::Turned(24))) && names(f).ends_with("mapping_proj.weight"), "{}", names(f));
                assert!(names(base).ends_with("hyper_connection.bias") && !x.forms.iter().any(|(i, _)| *i == base));
                assert!(x.forms.contains(&(scale, SmallForm::Joined)) && names(scale).split('|').count() == 3, "{}", names(scale));
            }
            // (the compressed attention's parts, in order: the compressor, the attention, the heads' mix, the grouped low rank, the gate, o)
            let kinds: Vec<String> = layer.iter().map(super::super::rows::op_name).collect();
            let at = |k: &str| kinds.iter().position(|x| x == k).unwrap_or_else(|| panic!("layer {l}: no {k} in {kinds:?}"));
            assert!(
                at("Compress") < at("CompAttn") && at("CompAttn") < at("HeadMix") && at("HeadMix") < at("OGroupLora") && at("OGroupLora") < at("SigmoidGate")
            );
            let Some(Op::OGroupLora { w, groups: 2, hpg: 2, ol: 128, .. }) = layer.iter().find(|op| matches!(op, Op::OGroupLora { .. })) else {
                panic!("layer {l}")
            };
            assert_eq!(x.mats[*w + 1].members, [crate::weights::rows_member(&format!("model.layers.{l}.self_attn.linear_o_group_proj"), 128, 256)]);
            assert!(matches!(
                layer.iter().find(|op| matches!(op, Op::Linear { name: "attention: gate", .. })),
                Some(Op::Linear { x: Slot::Qr, y: Slot::Mid, .. })
            ));
            assert_eq!(layer.iter().filter(|op| matches!(op, Op::Moe(_))).count(), (l > 0) as usize, "layer {l}");
            assert_eq!(layer.iter().filter(|op| matches!(op, Op::GatedAct { .. })).count(), (l == 0) as usize, "layer {l}");
        }
        let Some(Op::StreamsHead { mix: HeadMix::WeightedOutside([f, ..]), .. }) = ops[2].last() else { panic!("{:?}", ops[2].last()) };
        assert!(x.forms.contains(&(*f, SmallForm::Turned(4))) && names(*f) == "model.mhc_contract.hc_head_fn");
        let c = x.correction.expect("the logits' correction");
        assert_eq!((names(c), x.forms.contains(&(c, SmallForm::Joined))), ("model.lm_head.multimax_ranges|model.lm_head.multimax_ts", true));
        // (the fp32 reads: the sinks, the compressor's bias, the streams' and hyper-head's three, the heads' mix, the correction)
        let f32s = super::super::read_f32(&x);
        assert!(
            f32s.contains(&c)
                && x.small.iter().enumerate().filter(|(_, n)| n.ends_with("attn_sink") || n.ends_with("compressor.ape")).all(|(i, _)| f32s.contains(&i))
        );
        // (the rotary: the compressed layers' table alone; each layer's window and its compressor's entries rings, the compressor's two states)
        assert_eq!((x.ropes.len(), x.rings.len(), x.states.len()), (1, 6, 6));
        assert!(x.v4.as_ref().is_some_and(|v| (v.heads, v.window, v.all_ratio, v.o_groups, v.topk) == (4, 16, 128, 2, 0)));
        // (a stage of the last two layers: its blocks of experts numbered from its own first)
        let st = Stage { layers: (1, 3), first: false, last: true };
        let s = lower(&d, Vec::new(), 4096, &st).unwrap();
        assert!(s.layers[0].is_empty() && matches!(s.layers[1].iter().find(|op| matches!(op, Op::Moe(_))), Some(Op::Moe(MoeOp { block: 0, .. }))));
    }

    /// The small model's latent layer lowers to the latent attention's operation with ERNIE's parts (its sinks, its window beside its indexer's picks, its
    /// indexer's rotary in halves, its gate of the query latent, its heads' mix), their tensors named after its others; its rotary is table 1, bf16. The
    /// release's config, its DSpark drafter described, has its loader and lowers whole without the drafter, as the config without the drafter's keys does
    /// (the same 43 layers); drafting with it is refused by the drafter's part's name, where its head is lowered and where the model's taps are made.
    #[test]
    fn a_latent_layer_lowers_with_its_parts_and_the_release_without_its_drafter() {
        let d = tiny(serde_json::json!({}));
        let x = lower(&d, Vec::new(), 4096, &Stage::whole(3)).unwrap_or_else(|e| panic!("{}", e.msg));
        let Some(Op::Mla(op)) = x.layers[1].iter().find(|op| matches!(op, Op::Mla(_))) else { panic!("{:?}", x.layers[1]) };
        let p = &op.parts;
        assert!(op.sinks.is_some() && op.window.is_none() && p.window == 16 && p.index_half && p.gate.is_some() && p.mix.is_some_and(|m| m.2 == 1), "{op:?}");
        let name = |i: Option<usize>| x.small[i.unwrap()].clone();
        assert!(name(p.gate).ends_with("self_attn.gate_proj.weight") && name(op.sinks).ends_with("core_attention.softmax_offset"));
        assert!(name(p.mix.map(|m| m.1)).ends_with("vha_postmix_V") && op.rot.is_some_and(|r| r.table == MLA_TABLE));
        assert_eq!((x.ropes.len(), x.ropes[MLA_TABLE].pairs), (2, 32));
        let released = {
            let h: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/headers/ERNIE-5.5-Flash-Preview-BF16.json")).unwrap();
            serde_json::from_str::<serde_json::Value>(h["config"].as_str().unwrap()).unwrap()
        };
        let whole = describe(&released).unwrap();
        assert!(whole.desc.mtp.first().and_then(|h| h.dspark.as_ref()).is_some_and(|ds| ds.after && ds.targets == [40, 41, 42]));
        let mut bare = released.clone();
        for k in ["dspark_block_size", "dspark_markov_rank", "dspark_noise_token_id", "dspark_target_layer_ids"] {
            bare.as_object_mut().unwrap().remove(k);
        }
        let bare = describe(&bare).unwrap();
        let mut lowered = Vec::new();
        for d in [&whole, &bare] {
            assert!(super::super::split::loader(d).is_ok());
            let x = super::super::split::lowered_described(d, 43, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
            assert_eq!((x.layers.len(), x.layers.iter().filter(|l| l.iter().any(|op| matches!(op, Op::Mla(_)))).count()), (43, 6));
            lowered.push(x);
        }
        assert_eq!(format!("{:?}", lowered[0].layers), format!("{:?}", lowered[1].layers), "the drafter changes nothing of the model's layers");
        // (and none of the drafter's tensors is one the loader reads: the matrices and small tensors the lowering names)
        let x = &lowered[0];
        let names: Vec<&str> = x.mats.iter().flat_map(|m| m.members.iter().map(String::as_str)).chain(x.small.iter().flat_map(|s| s.split('|'))).collect();
        assert!(names.len() > 43 * 10 && !names.iter().any(|n| n.starts_with("model.mtp.")), "{} names", names.len());
        // (drafting with it: refused by name where its head is lowered and where the model's taps for it are made)
        let low = |d: &Described, e: Vec<i64>, mp: usize| lower(d, e, mp, &Stage::whole(d.desc.blocks.len() / 2));
        let e = super::super::lower::draft_head(&whole, vec![2], 4096, low).map(|_| ()).unwrap_err().msg;
        assert!(e.ends_with(kinds::DSpark::AFTER_NOT_RUN), "{e}");
        let e = super::super::head::tap(&mut lowered.remove(0), &whole).unwrap_err().msg;
        assert!(e.ends_with(kinds::DSpark::AFTER_NOT_RUN), "{e}");
    }

    /// A matrix stored transposed is turned as it is read: value (i, j) of the role's [rows, cols] is the stored [cols, rows]'s (j, i).
    #[test]
    fn a_matrix_stored_transposed_is_turned() {
        let stored: Vec<f32> = (0..6).map(|v| v as f32).collect();
        // (stored [3, 2]: rows (0 1) (2 3) (4 5); the role's [2, 3]: (0 2 4) (1 3 5))
        assert_eq!(super::super::turned(&stored, 2), Some(vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]));
        assert_eq!(super::super::turned(&stored, 4), None);
        assert_eq!(crate::weights::member_rows(&crate::weights::rows_member("a.b[1]", 128, 256)), Some(("a.b[1]", 128, 256)));
        assert_eq!(crate::weights::member_rows("model.layers.0.self_attn.linear_o_group_proj"), None);
    }
}
