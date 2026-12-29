//! The layers of a text encoder of LayerNorms on a plain residual (ModernBERT's): the token's row through a norm of its own, then a layer an attention
//! read both ways and a gated MLP, each after a LayerNorm, the first attention on the residual as it is. The dense lowering hands it such a model
//! (`lower::dense`), so the dense loader, the one-GPU route and the planner take it as any family of the described layers; what it gives is each token's
//! final normed row (`Dyn::hidden`), which the embedding path pools (src/embed.rs).
//!
//! Every operation is one the executor has: a LayerNorm (`Op::LayerNorm`, its bias a small tensor of zeros), the attention kind on plain heads, its
//! sliding layers' window centred on each row (`AttnOp::two_sided`) over a ring that holds every position (so that an input longer than a pass has every
//! chunk's keys there before a row reads them, `Dyn::hidden_long`), and the GELU's gate between the MLP's two products (`Op::GatedAct`).

use super::attn::AttnOp;
use super::lower::{item, role};
use super::{ModelDesc, Op, Ring, Rope, Slot, SmallForm, SLOTS};
use crate::ffi::{err, Result};
use crate::runtime::describe::{Described, Source};
use crate::runtime::kinds::{Act, Body, Collapse, Ffn, Mixer, Norm, NormKind, NormWeight, Residual, RopeScaling};

/// The executor description's family name.
pub const FAMILY: &str = "encoder layers";

/// Whether the description `d` is one of an encoder's: its embedding through a LayerNorm, its first block with no norm of its own.
pub fn is_encoder(d: &Described) -> bool {
    d.desc.embed.norm.is_some_and(|n| n.kind == NormKind::Layer) && d.desc.blocks.first().is_some_and(|b| b.norm_in.kind == NormKind::Identity)
}

/// The matrix whose rows the roles `parts` cut in order, `widths` rows each, with none left: q, k and v of one stored matrix, a gate and an up of another.
fn whole<'a>(roles: &'a [(String, Source)], parts: &[(&str, usize)]) -> Option<&'a String> {
    let (mut of, mut at) = (None, 0);
    for &(r, w) in parts {
        let Some(Source::RowsOf(n, cut)) = role(roles, r) else { return None };
        if cut[..] != [(at, at + w)] || of.is_some_and(|m| m != n) {
            return None;
        }
        (of, at) = (Some(n), at + w);
    }
    of
}

/// The description `d` lowered. The embedding's rows are normed in place first; then each layer:
///
/// - the q, k and v product of the block's input into Proj (the first layer's of the residual itself, a later one's of its norm in H), the attention into
///   Att, the output product into O, added to the residual (`Op::Add`);
/// - the residual's norm into H, the gate's and up's product into Gu, their GELU'd product into M, the down product into D, added;
/// - the next layer's norm of the residual into H, or the final one, which the head and the embedding path read.
///
/// The norms' weights are read rounded to bf16 where the release holds them fp32 or fp16 (`SmallForm::Rounded`). A part of another form is refused, named.
pub fn lower(d: &Described, eos: Vec<i64>, max_pos: usize) -> Result<ModelDesc> {
    super::split::runs(d)?;
    let m = &d.desc;
    let what = FAMILY;
    if !m.blocks.len().is_multiple_of(2) || m.blocks.is_empty() {
        return err(format!("{what}: {} blocks, where each layer is an attention block and an MLP block", m.blocks.len()));
    }
    let eps = m.final_norm.eps;
    let plain = |n: &Norm, at: &str| -> Result<()> {
        if n.kind != NormKind::Layer || n.weight != NormWeight::Plain || n.eps != eps {
            return err(format!("{what}: {at} is {n:?}, where the executor's is a LayerNorm times its weight at eps {eps}"));
        }
        Ok(())
    };
    plain(&m.final_norm, "the final norm")?;
    match m.embed.norm {
        Some(n) if m.embed.scale == 1.0 && m.embed.streams == 1 && m.embed.per_layer.is_none() => plain(&n, "the embedding's norm")?,
        _ => return err(format!("{what}: an embedding of {:?}, where the executor's norms the rows as they are", m.embed)),
    }
    if !m.head.tied || d.head.is_some() || m.head.collapse != Collapse::None || m.head.scale != 1.0 || m.head.softcap.is_some() {
        return err(format!("{what}: a head of {:?}, where an encoder's is the embedding (its rows are pooled, not its logits read)", m.head));
    }
    let one = |roles: &[(String, Source)], r: &str| -> Result<String> {
        match role(roles, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("{what}: the role {r} is {other:?}, where one tensor is")),
        }
    };
    let shape = |n: &str| d.shapes.get(n).cloned();
    let (hid, layers) = (m.hidden, m.blocks.len() / 2);
    let (mut mats, mut small, mut forms, mut ropes) = (Vec::new(), Vec::<String>::new(), Vec::<(usize, SmallForm)>::new(), Vec::<Rope>::new());
    let mut weight = |n: String| -> usize {
        small.push(n);
        forms.push((small.len() - 1, SmallForm::Rounded));
        small.len() - 1
    };
    let embed_norm = weight(one(&d.extra, "embed_norm")?);
    let final_norm = weight(d.final_norm.clone());
    // (each layer's two norms' weights: the first layer's attention has none)
    let mut norms = Vec::with_capacity(layers);
    for l in 0..layers {
        let (ab, fb) = (&m.blocks[2 * l], &m.blocks[2 * l + 1]);
        let first = match (l, ab.norm_in.kind) {
            (0, NormKind::Identity) => None,
            _ => {
                plain(&ab.norm_in, &format!("layer {l}'s attention's norm"))?;
                Some(weight(one(&d.blocks[2 * l], "norm_in")?))
            }
        };
        plain(&fb.norm_in, &format!("layer {l}'s MLP's norm"))?;
        norms.push((first, weight(one(&d.blocks[2 * l + 1], "norm_in")?)));
    }
    small.push(String::new());
    let zeros = small.len() - 1;
    forms.push((zeros, SmallForm::Zeros(hid)));
    let ln = |x: Slot, w: usize, y: Slot| Op::LayerNorm { x, w, b: zeros, y, eps };
    let (mut rings, mut ops, mut proj_w, mut q_w, mut inter_w) = (Vec::with_capacity(layers), Vec::with_capacity(layers), 0, 0, 0);
    for l in 0..layers {
        let (ab, fb) = (&m.blocks[2 * l], &m.blocks[2 * l + 1]);
        let (ar, fr) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        for (b, at) in [(ab, "attention"), (fb, "MLP")] {
            if b.residual != Residual::Add || b.norm_out.is_some() {
                return err(format!("{what}: layer {l}'s {at} block has a residual of {:?} and a norm after it of {:?}", b.residual, b.norm_out));
            }
        }
        let Body::Mixer(Mixer::Attention(a)) = &ab.body else {
            return err(format!("{what}: layer {l}'s first block is {:?}, not attention", ab.body));
        };
        let act = match &fb.body {
            Body::Ffn(Ffn::Mlp(p)) if p.gated && !p.bias && p.clamp.is_none() && p.scales.is_none() && p.norm.is_none() && !p.out_scale && p.conv.is_none() => {
                match p.act {
                    Act::Gelu => crate::moe::Act::GeGluErf,
                    Act::GeluTanh => crate::moe::Act::GeGlu,
                    Act::Silu => crate::moe::Act::SwiGlu { limit: None },
                    o => return err(format!("{what}: layer {l}'s MLP's activation is {o:?}, where the executor's gates by a GELU or a SiLU")),
                }
            }
            b => return err(format!("{what}: layer {l}'s second block is {b:?}, where the executor's is a gated MLP with no bias")),
        };
        let table = match &a.rope {
            Some(r) if r.freq_dim == r.dim && r.scaling == RopeScaling::None && r.mrope.is_none() => {
                let t = Rope { theta: r.theta, dim: r.dim, pairs: r.freqs, trig64: false, scaled: None, learned: None };
                match ropes.iter().position(|x| (x.theta, x.dim, x.pairs) == (t.theta, t.dim, t.pairs)) {
                    Some(i) => i,
                    None => {
                        ropes.push(t);
                        ropes.len() - 1
                    }
                }
            }
            r => return err(format!("{what}: layer {l}'s rope is {r:?}, where the executor's tables are the plain rotary's")),
        };
        // (its q and k norms, its gate and any other part: `AttnOp::of`'s to refuse, or none of an encoder's)
        if a.q_norm.is_some() || a.k_norm.is_some() || a.v_norm.is_some() || a.gate.is_some() || a.kv_from.is_some() || (a.window.is_some() && !a.two_sided) {
            return err(format!("{what}: layer {l}'s attention is {a:?}, where an encoder's is plain heads, a window on both sides of a row"));
        }
        let attn = AttnOp::of(a, Slot::Proj, l, Some(table), None)?;
        let (nq, nk, hd) = (a.heads, a.kv_heads, a.head_dim);
        // (every position's keys kept, a sliding layer's too: `Dyn::hidden_long`)
        rings.push(Ring::kv(hd, nk, 0));
        let w = mats.len();
        let qkv = match whole(ar, &[("q", nq * hd), ("k", nk * hd), ("v", nk * hd)]) {
            Some(n) => vec![n.clone()],
            None => vec![one(ar, "q")?, one(ar, "k")?, one(ar, "v")?],
        };
        mats.push(item(qkv, &shape)?);
        mats.push(item(vec![one(ar, "o")?], &shape)?);
        let down = item(vec![one(fr, "down")?], &shape)?;
        let inter = down.cols;
        let gate_up = match whole(fr, &[("gate", inter), ("up", inter)]) {
            Some(n) => vec![n.clone()],
            None => vec![one(fr, "gate")?, one(fr, "up")?],
        };
        mats.push(item(gate_up, &shape)?);
        mats.push(down);
        if mats[w].rows != attn.stride || mats[w + 1].cols != nq * hd || mats[w + 2].rows != 2 * inter {
            return err(format!(
                "{what}: layer {l}'s products of {:?}, where the attention reads {} and writes {}, and the MLP is {inter} wide",
                &mats[w..],
                attn.stride,
                nq * hd
            ));
        }
        (proj_w, q_w, inter_w) = (proj_w.max(attn.stride), q_w.max(nq * hd), inter_w.max(inter));
        let (own, mlp_norm) = norms[l];
        let next = norms.get(l + 1).and_then(|n| n.0).unwrap_or(final_norm);
        ops.push(vec![
            Op::Linear { w, x: if own.is_some() { Slot::H } else { Slot::X }, y: Slot::Proj, name: "attention: qkv product" },
            Op::Attn(attn),
            Op::Linear { w: w + 1, x: Slot::Att, y: Slot::O, name: "o" },
            Op::Add { x: Slot::O },
            ln(Slot::X, mlp_norm, Slot::H),
            Op::Linear { w: w + 2, x: Slot::H, y: Slot::Gu, name: "gate_up" },
            Op::GatedAct { inter, act },
            Op::Linear { w: w + 3, x: Slot::M, y: Slot::D, name: "down" },
            Op::Add { x: Slot::D },
            ln(Slot::X, next, Slot::H),
        ]);
    }
    let embed = mats.len();
    mats.push(item(vec![d.embed.clone()], &shape)?);
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, hid),
        (Slot::H, hid),
        (Slot::Proj, proj_w),
        (Slot::Qo, q_w),
        (Slot::Att, q_w),
        (Slot::O, hid),
        (Slot::Gu, 2 * inter_w),
        (Slot::M, inter_w),
        (Slot::D, hid),
        (Slot::Hlast, hid),
    ] {
        widths[s as usize] = w;
    }
    super::lower::pack_ends(ModelDesc {
        family: what,
        hidden: hid,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms,
        ropes,
        rings,
        first: ln(Slot::X, embed_norm, Slot::X),
        layers: ops,
        states: Vec::new(),
        final_norm: None,
        decoded: true,
        few_rows_as_before: false,
        embed,
        lm: embed,
        softcap: 0.0,
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: d.stored(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> (Described, std::collections::BTreeSet<String>) {
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/modernbert_tiny_manifest.json")).unwrap();
        let kinds =
            crate::runtime::describe::describe(&serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        (kinds, have)
    }

    /// ModernBERT's small encoder: the dense lowering hands it over; every tensor of its manifest is named once, a matrix or a norm's weight, and one small
    /// tensor of zeros is every norm's bias; the embedding's rows normed in place first; the first layer's q, k and v read the residual itself, a later
    /// one's its norm, which the layer before makes; the two middle layers' windows both ways, over rings of every position; the GELU by erf between the
    /// MLP's products; the final norm the last operation. Refused by name: another residual, a sliding window on one side.
    #[test]
    fn the_small_encoder_lowers() {
        let (kinds, have) = tiny();
        let d = super::super::lower::dense(&kinds, vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((d.family, d.layers.len(), d.rings.len(), d.ropes.len(), d.embed, d.lm), (FAMILY, 4, 4, 2, 16, 16));
        let named: Vec<String> = d.mats.iter().flat_map(|m| m.members.iter().cloned()).chain(d.small.iter().filter(|n| !n.is_empty()).cloned()).collect();
        assert_eq!((named.len(), d.small.len()), (have.len(), have.len() - 17 + 1));
        assert_eq!(named.into_iter().collect::<std::collections::BTreeSet<_>>(), have);
        let zeros = d.small.iter().position(String::is_empty).unwrap();
        assert!(d.forms.contains(&(zeros, SmallForm::Zeros(256))) && d.forms.iter().filter(|f| f.1 == SmallForm::Rounded).count() == d.small.len() - 1);
        let name = |w: usize| d.small[w].as_str();
        let norm = |o: &Op| match *o {
            Op::LayerNorm { x, w, b, y, eps } if b == zeros && eps == 1e-5 => (x, name(w).to_string(), y),
            _ => panic!("{o:?}"),
        };
        assert_eq!(norm(&d.first), (Slot::X, "embeddings.norm.weight".to_string(), Slot::X));
        assert!(d.rings.iter().all(|r| (r.d, r.nk, r.window) == (64, 4, 0)), "{:?}", d.rings);
        for (l, ops) in d.layers.iter().enumerate() {
            assert_eq!(ops.len(), 10, "layer {l}");
            assert!(matches!(ops[0], Op::Linear { x, y: Slot::Proj, .. } if x == if l == 0 { Slot::X } else { Slot::H }), "layer {l}: {:?}", ops[0]);
            assert!(matches!(&ops[1], Op::Attn(a) if a.two_sided == (l == 1 || l == 2) && a.ring == l), "layer {l}: {:?}", ops[1]);
            assert_eq!(norm(&ops[4]), (Slot::X, format!("layers.{l}.mlp_norm.weight"), Slot::H));
            assert!(matches!(ops[6], Op::GatedAct { inter: 512, act: crate::moe::Act::GeGluErf }), "layer {l}: {:?}", ops[6]);
            let next = if l == 3 { "final_norm.weight".to_string() } else { format!("layers.{}.attn_norm.weight", l + 1) };
            assert_eq!(norm(&ops[9]), (Slot::X, next, Slot::H));
        }
        let refused = |edit: &dyn Fn(&mut Described), said: &str| {
            let mut k = kinds.clone();
            edit(&mut k);
            let e = lower(&k, vec![1], 4096).err().unwrap_or_else(|| panic!("{said}: not refused"));
            assert!(e.msg.contains(said), "{said}: {}", e.msg);
        };
        refused(&|k| k.desc.blocks[1].norm_out = Some(k.desc.final_norm), "layer 0's MLP block");
        refused(
            &|k| {
                if let Body::Mixer(Mixer::Attention(a)) = &mut k.desc.blocks[2].body {
                    a.two_sided = false;
                }
            },
            "layer 1's attention",
        );
        refused(&|k| k.desc.final_norm.kind = NormKind::Rms, "the final norm");
    }
}
