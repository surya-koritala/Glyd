//! The layers of the normalized residual (`kinds::Residual::Lerp`, nGPT's: Nemotron-Labs Dory's) on the executor: a model of one attention and one gated MLP a
//! layer, every norm a weightless L2 norm, each block's output moved into the residual at a learned rate a channel; its middle layers looped, each pass from the
//! entry's norm (`kinds::Between::FinalNormPlusEntry`). The dense lowering hands it such a model (`lower::dense`), so the dense loader, the one-GPU route and the
//! planner take it as any family of the described layers.
//!
//! Every operation is one the executor has: an L2 norm is the RMS norm at eps / n times a weight of 1 / sqrt(n) (`SmallForm::L2`: x / sqrt(sum x^2 + eps) is
//! the RMS norm's value over sqrt(n)), the residual's step a blend of the residual's norm and the block's normed output by the rate's two factors (`Op::Blend`,
//! `SmallForm::Lerp`), a scale a channel a blend of a value with itself (`SmallForm::Chan`): the queries' after their preparation (`AttnOp::q_chan`), the
//! gate's before its sigmoid, the MLP's gate's and up's before the activation, the logits' after the head's product (`ModelDesc::logit_chan`).

use super::attn::AttnOp;
use super::lower::{item, role};
use super::{ModelDesc, NormW, Op, Ring, Rope, Slot, SmallForm, SLOTS};
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::{Described, Source};
use crate::runtime::kinds::{self, Act, Between, Body, Ffn, GateFrom, Mixer, Norm, NormKind, NormWeight, Residual, RopeScaling};

/// The executor description's family name.
pub const FAMILY: &str = "normalized layers";

/// Whether the description `d` is one of the normalized residual: a block of it has the rule (`kinds::Residual::Lerp`).
pub fn is_normalized(d: &Described) -> bool {
    d.desc.blocks.iter().any(|b| matches!(b.residual, Residual::Lerp { .. }))
}

/// The parts of a description that this lowering runs and the others refuse (`split::not_run_except`).
pub const RUNS: &[&str] =
    &[Residual::LERP_NOT_RUN, kinds::Looped::NOT_RUN, kinds::Mlp::NORMED_NOT_RUN, kinds::Attn::NORMED_NOT_RUN, kinds::Head::VOCAB_SCALE_NOT_RUN];

/// The description `d` lowered: pairs of blocks, an attention's of the normalized parts then a gated SiLU MLP's, each block between two weightless L2 norms
/// and of the normalized residual, at one eps; the embedding as it is; the final norm a weightless L2 norm at that eps; the head its own matrix or the
/// embedding, its logits scaled a vocabulary entry where the head says. Each layer's operations:
///
/// - its first run, from the residual X: where the layer starts a pass of the loop, the entry first (the first pass: X's norm into Blk; every pass: X its own
///   norm plus Blk, `Op::Add`); then the attention block's norm of X into H;
/// - the attention: q, k and v one product into Proj, the gate's its own into Hq, scaled a channel there (`Op::Blend`); the attention kind on Proj (its q and
///   k norms the L2 norm as a weight of 1 / sqrt(head) at eps / head, the model's eps: `ModelDesc::eps`), its prepared queries scaled a channel
///   (`AttnOp::q_chan`), into Att; Att times the sigmoid of Hq (`Op::SigmoidGate`); Att's norm into Qo; the output product into O;
/// - the residual's run: O normed in place (the block's norm after it), X normed in place (the residual's norm), X the blend of the two by the rate's factors,
///   the MLP block's norm of X into H;
/// - the MLP: gate and up one product into Gu, scaled a channel there; the SwiGLU into M (`Op::GatedAct`); M's norm into Gu; the down product into O;
/// - the residual's run as after the attention, the last layer's ending with the final norm of X into H, which the head reads.
///
/// A looped run's later passes are its layers again over the same matrices and small tensors, a ring of their own each (`kinds::PassCache::Own`). A part
/// of another form is refused, named.
pub fn lower(d: &Described, eos: Vec<i64>, max_pos: usize) -> Result<ModelDesc> {
    super::split::runs_with(d, RUNS)?;
    let m = &d.desc;
    let what = FAMILY;
    if m.blocks.len() % 2 != 0 || m.blocks.is_empty() {
        return err(format!("{what}: {} blocks, where each layer is an attention block and an MLP block", m.blocks.len()));
    }
    // (every norm a weightless L2 norm at one eps: the final one's)
    let eps = m.final_norm.eps;
    let l2 = |n: &Norm, at: &str| -> Result<()> {
        if n.kind != NormKind::L2 || n.weight != NormWeight::None || n.eps != eps {
            return err(format!("{what}: {at} is {n:?}, where the executor's is a weightless L2 norm at eps {eps}"));
        }
        Ok(())
    };
    l2(&m.final_norm, "the final norm")?;
    if m.embed.scale != 1.0 || m.embed.norm.is_some() || m.embed.streams != 1 || m.embed.per_layer.is_some() {
        return err(format!("{what}: an embedding of {:?}, where the executor's reads the rows as they are", m.embed));
    }
    if m.head.collapse != kinds::Collapse::None || m.head.correction {
        return err(format!("{what}: a head of {:?}, where the executor's is the product, its scale a vocabulary entry, its scale and its cap", m.head));
    }
    let one = |roles: &[(String, Source)], r: &str| -> Result<String> {
        match role(roles, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("{what}: the role {r} is {other:?}, where one tensor is")),
        }
    };
    let shape = |n: &str| d.shapes.get(n).cloned();
    let layers = m.blocks.len() / 2;
    let (mut mats, mut small, mut forms, mut ropes) = (Vec::new(), Vec::<String>::new(), Vec::<(usize, SmallForm)>::new(), Vec::<Rope>::new());
    let name = |small: &mut Vec<String>, n: String| -> usize {
        small.push(n);
        small.len() - 1
    };
    // (an L2 norm's weight a width, made once a width)
    let mut l2w: Vec<(usize, usize)> = Vec::new();
    let mut l2_of = |small: &mut Vec<String>, forms: &mut Vec<(usize, SmallForm)>, n: usize| -> usize {
        if let Some(&(_, at)) = l2w.iter().find(|x| x.0 == n) {
            return at;
        }
        let at = name(small, String::new());
        forms.push((at, SmallForm::L2(n)));
        l2w.push((n, at));
        at
    };
    let hid = m.hidden;
    let norm = |x: Slot, y: Slot, w: usize, n: usize| Op::RmsNorm { x, w, y, weight: NormW::Plain, eps: eps / n as f32 };
    // (each layer's own: its operations but the entry's, its ring's shape)
    struct Layer {
        ops: Vec<Op>,
        ring: Ring,
    }
    let (mut own, mut proj_w, mut q_w, mut inter_w) = (Vec::with_capacity(layers), 0, 0, 0);
    let mut head_eps: Option<f32> = None;
    for l in 0..layers {
        let (ab, fb) = (&m.blocks[2 * l], &m.blocks[2 * l + 1]);
        let (ar, fr) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        for (b, at) in [(ab, "attention"), (fb, "MLP")] {
            l2(&b.norm_in, &format!("layer {l}'s {at} block's norm"))?;
            l2(
                b.norm_out.as_ref().ok_or_else(|| Error(format!("{what}: layer {l}'s {at} block has no norm after it")))?,
                &format!("layer {l}'s norm after its {at}"),
            )?;
            if !matches!(b.residual, Residual::Lerp { .. }) {
                return err(format!("{what}: layer {l}'s {at} block's residual is {:?}, where every block's is the normalized one", b.residual));
            }
        }
        let Body::Mixer(Mixer::Attention(a)) = &ab.body else {
            return err(format!("{what}: layer {l}'s first block is {:?}, not attention", ab.body));
        };
        let Body::Ffn(Ffn::Mlp(mlp)) = &fb.body else {
            return err(format!("{what}: layer {l}'s second block is {:?}, not a dense MLP", fb.body));
        };
        // (the attention: plain heads of one width, unit queries and keys, a gate of its own product scaled a channel, its output normed)
        let unit = a.q_norm.is_some_and(|n| l2(&n, "").is_ok()) && a.k_norm.is_some_and(|n| l2(&n, "").is_ok()) && a.v_norm.is_none();
        let gated = a.gate.is_some_and(|g| g.act == Act::Sigmoid && g.from == GateFrom::Own && g.norm.is_none()) && a.gate_scale.is_some();
        if !unit
            || !gated
            || a.o_norm.is_none_or(|n| l2(&n, "").is_err())
            || a.v_head_dim != a.head_dim
            || a.sinks
            || a.bias
            || a.softcap.is_some()
            || a.k_eq_v
            || a.indexer.is_some()
            || a.kv_from.is_some()
            || a.v_res
            || a.v_scale != 1.0
            || a.q_pos_scale.is_some()
        {
            return err(format!(
                "{what}: layer {l}'s attention is {a:?}, where the executor's has its queries and keys L2-normed with no weight, values as wide, a gate of a \
                 value a channel of its own product scaled before its sigmoid, its output L2-normed, at eps {eps}, and nothing else"
            ));
        }
        if !(mlp.act == Act::Silu && mlp.gated && !mlp.bias && mlp.clamp.is_none()) || mlp.norm.is_some_and(|n| l2(&n, "").is_err()) {
            return err(format!(
                "{what}: layer {l}'s MLP is {mlp:?}, where the executor's is the gated SiLU MLP, its sums scaled a channel and its product normed"
            ));
        }
        let (hd, nq, nk) = (a.head_dim, a.heads, a.kv_heads);
        let table = match &a.rope {
            None => None,
            Some(r) if r.freq_dim != r.dim || r.scaling != RopeScaling::None || r.mrope.is_some() => {
                return err(format!("{what}: layer {l}'s rope is {r:?}, where the executor's tables are the plain rotary's"));
            }
            Some(r) => {
                let t = Rope { theta: r.theta, dim: r.dim, pairs: r.freqs, trig64: false, scaled: None, learned: None };
                Some(match ropes.iter().position(|x| (x.theta, x.dim, x.pairs) == (t.theta, t.dim, t.pairs)) {
                    Some(i) => i,
                    None => {
                        ropes.push(t);
                        ropes.len() - 1
                    }
                })
            }
        };
        // (the q and k norms: the RMS norm at eps / head times 1 / sqrt(head), the description's eps a head the model's: one head width in a model)
        let qk_eps = eps / hd as f32;
        if head_eps.replace(qk_eps).is_some_and(|e| e != qk_eps) {
            return err(format!("{what}: layer {l}'s heads of {hd}, where another layer's are another width (the q and k norms' eps is the model's)"));
        }
        let qk = l2_of(&mut small, &mut forms, hd);
        let rms = Norm { kind: NormKind::Rms, weight: NormWeight::Plain, eps: qk_eps, rounding: a.q_norm.map_or(kinds::Rounding::F32, |n| n.rounding) };
        let plain = kinds::Attn { q_norm: Some(rms), k_norm: Some(rms), gate: None, q_chan: None, gate_scale: None, o_norm: None, ..a.clone() };
        let mut attn = AttnOp::of(&plain, Slot::Proj, 0, table, Some((qk, qk)))?;
        attn.q_chan = match a.q_chan {
            Some(f) => {
                let at = name(&mut small, one(ar, "q_chan")?);
                forms.push((at, SmallForm::Chan { f, square: true, n: nq * hd }));
                Some(at)
            }
            None => None,
        };
        let gs = name(&mut small, one(ar, "g_scale")?);
        forms.push((gs, SmallForm::Chan { f: a.gate_scale.unwrap_or(1.0), square: true, n: nq * hd }));
        let w = mats.len();
        let qkv = item(vec![one(ar, "q")?, one(ar, "k")?, one(ar, "v")?], &shape)?;
        if qkv.rows != attn.stride {
            return err(format!("{what}: layer {l}'s q, k and v product is {} wide, where its attention reads {}", qkv.rows, attn.stride));
        }
        let stride = qkv.rows;
        mats.push(qkv);
        mats.push(item(vec![one(ar, "g")?], &shape)?);
        mats.push(item(vec![one(ar, "o")?], &shape)?);
        let gate_up = item(vec![one(fr, "gate")?, one(fr, "up")?], &shape)?;
        let inter = gate_up.rows / 2;
        mats.push(gate_up);
        mats.push(item(vec![one(fr, "down")?], &shape)?);
        if mats[w + 1].rows != nq * hd || mats[w + 2].cols != nq * hd || mats[w + 4].cols != inter {
            return err(format!(
                "{what}: layer {l}'s gate, output or down product of {:?}, where the heads are {nq} of {hd} and the MLP {inter} wide",
                &mats[w + 1..]
            ));
        }
        let rate = |roles: &[(String, Source)], b: &kinds::Block| -> Result<(String, f32)> {
            let Residual::Lerp { scale } = b.residual else { unreachable!("checked above") };
            Ok((one(roles, "rate")?, scale))
        };
        let (ra, sa) = rate(ar, ab)?;
        let (rf, sf) = rate(fr, fb)?;
        let (fa, ff) = (name(&mut small, ra), name(&mut small, rf));
        forms.extend([(fa, SmallForm::Lerp(sa, hid)), (ff, SmallForm::Lerp(sf, hid))]);
        let scales = match mlp.scales {
            Some(f) => {
                let at = name(&mut small, format!("{}|{}", one(fr, "gate_scale")?, one(fr, "up_scale")?));
                forms.push((at, SmallForm::Chan { f, square: false, n: 2 * inter }));
                Some(at)
            }
            None => None,
        };
        let (wh, wq, wi) = (l2_of(&mut small, &mut forms, hid), l2_of(&mut small, &mut forms, nq * hd), mlp.norm.map(|_| l2_of(&mut small, &mut forms, inter)));
        // (the residual's run after a block: its output normed in place, the residual's norm, the step toward the output)
        let step =
            |factors: usize| [norm(Slot::O, Slot::O, wh, hid), norm(Slot::X, Slot::X, wh, hid), Op::Blend { x: Slot::X, y: Slot::O, factors, width: hid }];
        let mut ops = vec![
            norm(Slot::X, Slot::H, wh, hid),
            Op::Linear { w, x: Slot::H, y: Slot::Proj, name: "attention: qkv product" },
            Op::Linear { w: w + 1, x: Slot::H, y: Slot::Hq, name: "attention: gate product" },
            Op::Blend { x: Slot::Hq, y: Slot::Hq, factors: gs, width: nq * hd },
            Op::Attn(attn),
            Op::SigmoidGate { x: Slot::Att, g: Slot::Hq, width: nq * hd },
            norm(Slot::Att, Slot::Qo, wq, nq * hd),
            Op::Linear { w: w + 2, x: Slot::Qo, y: Slot::O, name: "o" },
        ];
        ops.extend(step(fa));
        ops.push(norm(Slot::X, Slot::H, wh, hid));
        ops.push(Op::Linear { w: w + 3, x: Slot::H, y: Slot::Gu, name: "gate_up" });
        if let Some(s) = scales {
            ops.push(Op::Blend { x: Slot::Gu, y: Slot::Gu, factors: s, width: 2 * inter });
        }
        ops.push(Op::GatedAct { inter, act: crate::moe::Act::SwiGlu { limit: None } });
        let down_in = match wi {
            Some(wi) => {
                ops.push(norm(Slot::M, Slot::Gu, wi, inter));
                Slot::Gu
            }
            None => Slot::M,
        };
        ops.push(Op::Linear { w: w + 4, x: down_in, y: Slot::O, name: "down" });
        ops.extend(step(ff));
        (proj_w, q_w, inter_w) = (proj_w.max(stride), q_w.max(nq * hd), inter_w.max(inter));
        own.push(Layer { ops, ring: Ring::kv(hd, nk, a.window.unwrap_or(0)) });
    }
    // (the layers as they run: a looped run's again for each later pass, each with a ring of its own; a pass's first layer starting from the entry where the
    // loop says)
    let order: Vec<(usize, usize)> = match &d.looped {
        None => (0..layers).map(|l| (l, 0)).collect(),
        Some(lp) => {
            lp.held_by(m.blocks.len()).map_err(|e| e.context(what))?;
            if let Some(why) = lp.unbuilt() {
                return err(format!("{what}: {why}"));
            }
            if lp.blocks.0 % 2 != 0 || lp.blocks.1 % 2 != 0 {
                return err(format!("{what}: looped depth over blocks {}..{}, where a run is whole layers", lp.blocks.0, lp.blocks.1));
            }
            if lp.between != Between::FinalNormPlusEntry {
                return err(format!(
                    "{what}: looped depth of {:?} between passes, where the executor's normalized layers start each pass from the entry",
                    lp.between
                ));
            }
            d.order().into_iter().filter(|(b, _)| b % 2 == 0).map(|(b, p)| (b / 2, p)).collect()
        }
    };
    let enter_at = d.looped.map(|lp| lp.blocks.0 / 2);
    let wh = l2_of(&mut small, &mut forms, hid);
    let (mut rings, mut ops) = (Vec::with_capacity(order.len()), Vec::with_capacity(order.len()));
    for (k, &(l, pass)) in order.iter().enumerate() {
        let mut layer: Vec<Op> = Vec::with_capacity(own[l].ops.len() + 4);
        if enter_at == Some(l) {
            if pass == 0 {
                layer.push(norm(Slot::X, Slot::Blk, wh, hid));
            }
            layer.extend([norm(Slot::X, Slot::X, wh, hid), Op::Add { x: Slot::Blk }]);
        }
        let ring = rings.len();
        rings.push(own[l].ring.clone());
        layer.extend(own[l].ops.iter().map(|op| match op {
            Op::Attn(a) => Op::Attn(AttnOp { ring, ..a.clone() }),
            op => op.clone(),
        }));
        // (the last layer: the final norm of the residual into H, which the head reads)
        if k + 1 == order.len() {
            layer.push(norm(Slot::X, Slot::H, wh, hid));
        }
        ops.push(layer);
    }
    let logit_chan = match m.head.vocab_scale {
        Some(f) => {
            let at = name(&mut small, one(&d.extra, "logit_scale")?);
            // (a vocabulary whose rows do not pack: the head is padded, `lower::pack_ends`, and the scale is one of each entry it then has)
            let to = super::lower::packed_vocab(m.vocab, None)?.0;
            forms.push((at, if to == m.vocab { SmallForm::Chan { f, square: false, n: m.vocab } } else { SmallForm::ChanTo { f, n: m.vocab, to } }));
            Some(at)
        }
        None => None,
    };
    let embed = mats.len();
    mats.push(item(vec![d.embed.clone()], &shape)?);
    let lm = match (&d.head, m.head.tied) {
        (None, true) => embed,
        (Some(h), false) => {
            mats.push(item(vec![h.clone()], &shape)?);
            embed + 1
        }
        (h, tied) => return err(format!("{what}: a head of {h:?} where tied is {tied}")),
    };
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, hid),
        (Slot::H, hid),
        (Slot::Proj, proj_w),
        (Slot::Qo, q_w),
        (Slot::Att, q_w),
        (Slot::Hq, q_w),
        (Slot::O, hid),
        (Slot::Gu, 2 * inter_w),
        (Slot::M, inter_w),
        (Slot::Hlast, hid),
        (Slot::Blk, if enter_at.is_some() { hid } else { 0 }),
    ] {
        widths[s as usize] = w;
    }
    super::lower::pack_ends(ModelDesc {
        family: what,
        hidden: hid,
        vocab: m.vocab,
        eps: head_eps.ok_or_else(|| Error(format!("{what}: no layers")))?,
        max_pos,
        widths,
        mats,
        small,
        forms,
        ropes,
        rings,
        // (each layer makes its input from the residual: the embedding's rows as they are)
        first: Op::Nop,
        layers: ops,
        states: Vec::new(),
        final_norm: None,
        decoded: true,
        few_rows_as_before: false,
        embed,
        lm,
        softcap: m.head.softcap.unwrap_or(0.0),
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: if m.head.scale == 1.0 { 0.0 } else { m.head.scale },
        host: Vec::new(),
        context: Vec::new(),
        stored: d.stored(),
        correction: None,
        logit_chan,
        masked: None,
        blocks: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dory's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the lowering names
    /// every one of them once, a matrix's member or a small tensor's (the gate's and the up's scales one small tensor of two); the loop's two layers run
    /// twice, each pass its own ring, over the same matrices and small tensors as the model with no loop. Each layer makes its input from the residual: its
    /// first run norms X into H, after the entry where it starts a pass (the first pass: X's norm into Blk; every pass: X normed in place plus Blk); the
    /// residual's run after a body norms the body's output and the residual in place and blends them; the last layer's ends with the final norm into H,
    /// which the head reads. Every block that runs is a piece of the executor's: twelve. A cut hands over the entry with the residual. The other lowerings
    /// refuse the model by its parts' names, and this one refuses a loop of another rule.
    #[test]
    fn the_random_dory_lowers_to_the_normalized_layers() {
        use crate::runtime::kinds::{Looped, PassCache};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/dory_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        assert_eq!(kinds.looped, Some(Looped { blocks: (2, 6), passes: 2, between: Between::FinalNormPlusEntry, cache: PassCache::Own }));
        let d = super::super::lower::dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let once = Described { looped: None, ..kinds.clone() };
        let plain = lower(&once, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((d.family, d.layers.len(), plain.layers.len(), d.rings.len(), d.ropes.len(), d.states.len()), (FAMILY, 6, 4, 6, 2, 0));
        let members = |x: &ModelDesc| x.mats.iter().map(|it| (it.members.clone(), it.rows, it.cols)).collect::<Vec<_>>();
        assert!(members(&d) == members(&plain) && d.small == plain.small && format!("{:?}", d.forms) == format!("{:?}", plain.forms));
        let named: Vec<String> = d
            .mats
            .iter()
            .flat_map(|it| it.members.iter().map(String::as_str))
            .chain(d.small.iter().flat_map(|n| n.split('|')))
            .filter(|n| !n.is_empty())
            .map(String::from)
            .collect();
        assert_eq!(named.len(), have.len());
        assert_eq!(named.into_iter().collect::<std::collections::BTreeSet<_>>(), have);
        assert_eq!((d.width(Slot::Blk), plain.width(Slot::Blk), d.width(Slot::Proj), d.width(Slot::Hq), d.width(Slot::Gu)), (256, 0, 1024, 512, 1024));
        assert_eq!((d.final_norm.is_none(), d.eps, d.logit_chan.is_some(), d.lm, matches!(d.first, Op::Nop)), (true, 1e-6 / 256.0, true, d.embed + 1, true));
        assert!(d.rings.iter().enumerate().all(|(i, r)| (r.d, r.nk, r.window) == (256, 1, if i == 5 { 0 } else { 8 })), "{:?}", d.rings);
        // (the forms: the L2 norms' weights a width, the rates' factors, the scales a channel)
        let form = |f: &dyn Fn(&SmallForm) -> bool| d.forms.iter().filter(|(_, x)| f(x)).count();
        // (one a width: the hidden width's and a head's, 256; the heads' and the MLP's, 512)
        assert_eq!(form(&|f| matches!(f, SmallForm::L2(_))), 2);
        assert_eq!(form(&|f| matches!(f, SmallForm::Lerp(s, 256) if *s == (0.05f64 / 0.02) as f32)), 8);
        assert_eq!(form(&|f| matches!(f, SmallForm::Chan { square: true, n: 512, .. })), 8);
        assert_eq!(form(&|f| matches!(f, SmallForm::Chan { square: false, n: 1024, .. })), 4);
        assert_eq!(form(&|f| matches!(f, SmallForm::Chan { square: false, n: 4096, .. })), 1);
        let l2_of = |n: usize| d.forms.iter().find(|(_, f)| *f == SmallForm::L2(n)).map(|x| x.0).unwrap();
        let wh = l2_of(256);
        let rms = |x: Slot, y: Slot| Op::RmsNorm { x, w: wh, y, weight: NormW::Plain, eps: 1e-6 / 256.0 };
        let text_of = |ops: &[Op]| ops.iter().map(|o| format!("{o:?}")).collect::<Vec<_>>();
        // (the loop's layers: 1 and 2, then 1 and 2 again, each on a ring of its own)
        let ring = |ops: &[Op]| ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a.ring) } else { None });
        assert_eq!(d.layers.iter().map(|l| ring(l)).collect::<Vec<_>>(), (0..6).map(Some).collect::<Vec<_>>());
        let enter = [rms(Slot::X, Slot::Blk), rms(Slot::X, Slot::X), Op::Add { x: Slot::Blk }];
        assert_eq!(text_of(&d.layers[1][..3]), text_of(&enter));
        assert_eq!(text_of(&d.layers[3][..2]), text_of(&enter[1..]));
        for (l, from) in [(0, 0), (1, 3), (2, 0), (3, 2), (4, 0), (5, 0)] {
            assert_eq!(format!("{:?}", d.layers[l][from]), format!("{:?}", rms(Slot::X, Slot::H)), "layer {l}");
        }
        assert_eq!(format!("{:?}", d.layers[5].last()), format!("{:?}", Some(rms(Slot::X, Slot::H))));
        // (a later pass's layer is the first pass's on its own ring)
        let on_ring = |ops: &[Op], r: usize| -> Vec<String> {
            text_of(&ops.iter().map(|o| if let Op::Attn(a) = o { Op::Attn(AttnOp { ring: r, ..a.clone() }) } else { o.clone() }).collect::<Vec<_>>())
        };
        assert_eq!(text_of(&d.layers[3][2..]), on_ring(&d.layers[1][3..], 3));
        assert_eq!(text_of(&d.layers[4]), on_ring(&d.layers[2], 4));
        // (the attention: q, k and v, the gate's product and its scale, the queries' scale, the gate, the output's norm and product)
        let Some(Op::Attn(a)) = d.layers[0].iter().find(|o| matches!(o, Op::Attn(_))) else { panic!() };
        assert_eq!(
            (a.stride, a.nq, a.nk, a.d, a.gate, a.q_chan.is_some(), a.norm),
            (1024, 2, 1, 256, None, true, super::super::attn::QkNorm::Weight { q: l2_of(256), k: l2_of(256) })
        );
        assert!(d.layers[0].iter().any(|o| matches!(o, Op::SigmoidGate { x: Slot::Att, g: Slot::Hq, width: 512 })));
        // (each layer's runs: the residual's, the attention, the residual's, the MLP, the residual's; a cut hands over X, H, O and the entry)
        use super::super::entry::{runs, Run};
        for (l, ops) in d.layers.iter().enumerate() {
            let kinds: Vec<Run> = runs(ops).into_iter().map(|(k, _)| k).collect();
            assert_eq!(kinds, [Run::Residual, Run::Body, Run::Residual, Run::Body, Run::Residual], "layer {l}");
        }
        assert_eq!(super::super::entry::pieces(&d.layers).unwrap().body.len(), 12);
        assert_eq!(super::super::handed_over(&d), [(Slot::X, 256), (Slot::H, 256), (Slot::O, 256), (Slot::Blk, 256)]);
        assert_eq!(kinds.named_layers(d.layers.len()), 4);
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
        // (refused by name: the other lowerings, a loop of another rule, and keys and values the last pass's)
        assert!(super::super::split::runs(&kinds).unwrap_err().msg.contains(Residual::LERP_NOT_RUN));
        let refused = |d: &Described, words: &str| {
            let e = lower(d, vec![2], 4096).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(words), "{words}: {e}");
        };
        let lp = kinds.looped.unwrap();
        refused(&Described { looped: Some(Looped { between: Between::FinalNorm, ..lp }), ..kinds.clone() }, "start each pass from the entry");
        refused(&Described { looped: Some(Looped { cache: PassCache::Last, ..lp }), ..kinds.clone() }, kinds::Looped::LAST_CACHE_NOT_RUN);
        refused(&Described { looped: Some(Looped { blocks: (1, 5), ..lp }), ..kinds.clone() }, "whole layers");
    }
}
