//! A block draft model of a checkpoint of its own (`runtime::drafter`, DFlash's and DFlash2's) on the executor: a draft head (src/dynamic/head.rs) whose blocks are
//! plain attentions and gated MLPs on one residual, whose rows read each other, and whose context is the model's residual after some of its layers.
//!
//! `lower` makes its description for the model it drafts for: the embedding rows, the head and their arithmetic are that model's, its rings go after that
//! model's and its rotary tables after that model's tables (`head::shift_rings`, `shift_ropes`). `taps` has the model leave the residual its context reads.
//! `Dyn::flash_drafts` is one pass of the block and the choice of its tokens: each row's largest logit, or the best pair of a candidate and the token chosen
//! before it (`kinds::PairPick`, kernels/block_draft.cu), which a DSpark drafter's Markov head is too.
//!
//! Beside a server's steps the blocks of several sequences are one pass (`Dyn::follow_blocks`), queued behind the step before the host has read it where a head's passes are (`Dyn::queue_blocks`,
//! src/dynamic/behind.rs).

use super::attn::AttnOp;
use super::behind::{Asked, Lists};
use super::drawn::{Guess, Laid};
use super::follow::Said;
use super::lower::{item, role, Shape};
use super::{copy_d2h_async, Draft, Dyn, ModelDesc, MtpFront, NormW, Op, Pairs, Ring, Rope, Slot, SmallForm, EXACT_ROWS, SLOTS, VERIFY_ROWS};
use crate::dev::{Buf, Dev, Pinned};
use crate::ffi::{err, Error, Result};
use crate::kern::block_draft::{best_takes, conv_refused, pairs_refused, KernBlockDraft};
use crate::kern::TOPK;
use crate::runtime::describe::Source;
use crate::runtime::drafter::Drafter;
use crate::runtime::kinds::{Act, Body, Ffn, Mixer, Norm, NormKind, NormWeight, Residual, RopeScaling};

/// The family's name in what the engine says.
const WHAT: &str = "a block draft model";

/// The description of the drafter `d` for the model `big` it drafts for (`runtime::drafter::Target` is its width, vocabulary and layers).
///
/// A layer is an attention block and an MLP block. Each block's normed input goes through its first convolution, then the block's body, then its output
/// through its second, where the drafter has them (`kinds::BlockConv`): both sides' weights are one product of the normed input. The context, whose rows make
/// keys and values alone (`ModelDesc::context`), has a product of its own (`lower_as`).
pub fn lower(d: &Drafter, big: &ModelDesc) -> Result<ModelDesc> {
    lower_as(d, big, crate::tune!("GLYD_ENGINE_BLOCK_JOINED").is_none_or(|v| v != "0"))
}

/// `lower`, with a layer's queries, keys and values made by one product and the keys and values of the context for every layer by another (`joined`), or each by its own.
///
/// The context's product holds the layers' key and value matrices a second time, one layer's rows after another's: a pass then launches one product for all of them, and each layer's keys are read where it
/// left them. GLYD_ENGINE_BLOCK_JOINED=0 (a development build's): each by its own, to read what that is worth.
fn lower_as(d: &Drafter, big: &ModelDesc, joined: bool) -> Result<ModelDesc> {
    let (form, h) = (d.form(), &d.head);
    let flash = form.flash.as_ref().ok_or_else(|| Error(format!("{WHAT}: a drafter with none of DFlash's parts")))?;
    if d.hidden != big.hidden || d.vocab > big.vocab {
        return err(format!(
            "{WHAT}: {} wide over {} tokens, for a model {} wide of {} tokens, where it takes the model's width and no more than its tokens",
            d.hidden, d.vocab, big.hidden, big.vocab
        ));
    }
    let eps = h.final_norm.eps;
    let plain = |n: &Norm| n.kind == NormKind::Rms && n.weight == NormWeight::Plain && n.eps == eps;
    let shape = |n: &str| d.shapes.get(n).cloned();
    let shape: Shape = &shape;
    let one = |roles: &[(String, Source)], r: &str| -> Result<String> {
        match role(roles, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("{WHAT}: the role {r} is {other:?}, where one tensor is")),
        }
    };
    let hidden = d.hidden;
    let (mut mats, mut small, mut forms) = (Vec::new(), Vec::<String>::new(), Vec::new());
    let mut mat = |members: Vec<String>, want: (usize, usize)| -> Result<usize> {
        let it = item(members, shape)?;
        if (it.rows, it.cols) != want {
            return err(format!("{WHAT}: {} of {}x{}, where its layer multiplies by {}x{}", it.members.join(" + "), it.rows, it.cols, want.0, want.1));
        }
        mats.push(it);
        Ok(mats.len() - 1)
    };
    let mut name = |n: String| -> usize {
        small.push(n);
        small.len() - 1
    };
    if let Some(why) = flash.conv.as_ref().and_then(|c| conv_refused(c, hidden)) {
        return err(format!("{WHAT}: {why}"));
    }
    let targets = form.targets.len();
    let main = mat(vec![one(&d.own, "main_proj")?], (hidden, targets * hidden))?;
    let main_norm = name(one(&d.own, "main_norm")?);
    let mut context = vec![
        Op::Linear { w: main, x: Slot::Hid, y: Slot::X, name: "draft head: context" },
        Op::RmsNorm { x: Slot::X, w: main_norm, y: Slot::H, weight: NormW::Plain, eps: h.norm_hidden.eps },
    ];
    let (mut rings, mut ropes, mut layers) = (Vec::new(), Vec::<Rope>::new(), Vec::new());
    // (`qo`: the prepared queries, which every attention writes; `qw` and `kvw`: the products of the queries alone, and of the keys and values alone)
    let (mut qw, mut kvw, mut qo, mut proj, mut att, mut inter_w, mut cw) = (0, 0, 0, 0, 0, 0, 0);
    // (the context's keys and values where one product makes them: its matrix's members and rows, and each layer's attention that stores its part)
    let (mut kept, mut kept_rows, mut stored) = (Vec::new(), 0, Vec::<AttnOp>::new());
    let scale = flash.embed_scale;
    for (l, (pair, roles)) in h.blocks.chunks(2).zip(d.blocks.chunks(2)).enumerate() {
        let ([ab, fb], [ar, fr]) = (pair, roles) else { return err(format!("{WHAT}: layer {l} is not an attention block and an MLP block")) };
        let (Body::Mixer(Mixer::Attention(a)), Body::Ffn(Ffn::Mlp(mlp))) = (&ab.body, &fb.body) else {
            return err(format!("{WHAT}: layer {l} is {:?} and {:?}, where an attention and an MLP are", ab.body, fb.body));
        };
        for b in [ab, fb] {
            if !plain(&b.norm_in) || b.norm_out.is_some() || b.residual != Residual::Add {
                return err(format!("{WHAT}: layer {l}'s block has the norms {:?} and {:?} and a residual of {:?}", b.norm_in, b.norm_out, b.residual));
            }
        }
        if mlp.act != Act::Silu || !mlp.gated || mlp.bias || mlp.clamp.is_some() || mlp.scales.is_some() || mlp.norm.is_some() || a.gate.is_some() || a.k_eq_v {
            return err(format!("{WHAT}: layer {l}'s attention of {a:?} or its MLP of {mlp:?}: a gated SiLU MLP and an attention with no gate are lowered"));
        }
        // (a layer's operations begin with the block's normed input: in Hq for the convolution to read, else in H, which the body's products read)
        let conv = |ops: &mut Vec<Op>,
                    norm: usize,
                    roles: &[(String, Source)],
                    mat: &mut dyn FnMut(Vec<String>, (usize, usize)) -> Result<usize>,
                    name: &mut dyn FnMut(String) -> usize|
         -> Result<Option<usize>> {
            let y = if flash.conv.is_some() { Slot::Hq } else { Slot::H };
            ops.push(Op::RmsNorm { x: Slot::X, w: norm, y, weight: NormW::Plain, eps });
            let Some(c) = flash.conv else { return Ok(None) };
            let w = mat(vec![one(roles, "conv_proj")?], (2 * c.taps * hidden / c.group, hidden))?;
            let base = name(one(roles, "conv_base")?);
            ops.push(Op::Linear { w, x: Slot::Hq, y: Slot::Cp, name: "draft head: the convolutions' weights" });
            ops.push(Op::BlockConv { conv: c, side: 0, base, block: form.block, x: Slot::Hq, y: Slot::H });
            Ok(Some(base))
        };
        // (the block's output through the second convolution, then onto the residual)
        let add = |ops: &mut Vec<Op>, base: Option<usize>, y: Slot| match (flash.conv, base) {
            (Some(c), Some(base)) => {
                ops.push(Op::BlockConv { conv: c, side: 1, base, block: form.block, x: y, y: Slot::Xc });
                ops.push(Op::Add { x: Slot::Xc });
            }
            _ => ops.push(Op::Add { x: y }),
        };
        cw = flash.conv.map_or(0, |c| 2 * c.taps * hidden / c.group);
        let mut ops = Vec::with_capacity(20);
        if l == 0 && scale != 1.0 {
            // (the residual, the model's embedding row, times the factor: half of it added to itself, one rounding of the same fp32 value)
            let factors = name(String::new());
            forms.push((factors, SmallForm::Const(scale / 2.0, 2 * hidden)));
            ops.push(Op::Blend { x: Slot::X, y: Slot::X, factors, width: hidden });
        }
        let n_in = name(one(ar, "norm_in")?);
        let base = conv(&mut ops, n_in, ar, &mut mat, &mut name)?;
        let (q, kv) = (a.heads * a.head_dim, a.kv_heads * (a.head_dim + a.v_head_dim));
        let products = if joined {
            let w = mat(vec![one(ar, "q")?, one(ar, "k")?, one(ar, "v")?], (q + kv, hidden))?;
            vec![Op::Linear { w, x: Slot::H, y: Slot::Proj, name: "attention: qkv product" }]
        } else {
            let wq = mat(vec![one(ar, "q")?], (q, hidden))?;
            let wkv = mat(vec![one(ar, "k")?, one(ar, "v")?], (kv, hidden))?;
            vec![
                Op::Linear { w: wq, x: Slot::H, y: Slot::Qr, name: "attention: q product" },
                Op::Rows { x: Slot::Qr, from: q, y: Slot::Proj, to: q + kv, at: 0, width: q },
                Op::Linear { w: wkv, x: Slot::H, y: Slot::Kv, name: "attention: k and v product" },
                Op::Rows { x: Slot::Kv, from: kv, y: Slot::Proj, to: q + kv, at: q, width: kv },
            ]
        };
        let o = mat(vec![one(ar, "o")?], (hidden, a.heads * a.v_head_dim))?;
        let table = match &a.rope {
            None => None,
            Some(r) if r.mrope.is_some() || r.freq_dim != r.dim || matches!(r.scaling, RopeScaling::DynamicNtk { .. } | RopeScaling::LongRope { .. }) => {
                return err(format!("{WHAT}: layer {l}'s rope is {r:?}, where the tables are the plain rotary's or one scaled alike at every length"));
            }
            Some(r) => {
                let scaled = (r.scaling != RopeScaling::None).then(|| crate::runtime::reference::rope::inv_freq(r));
                let t = Rope { theta: r.theta, dim: r.dim, pairs: r.freqs, trig64: false, scaled, learned: None };
                Some(ropes.iter().position(|x| (x.theta, x.dim, x.pairs) == (t.theta, t.dim, t.pairs) && x.scaled == t.scaled).unwrap_or_else(|| {
                    ropes.push(t);
                    ropes.len() - 1
                }))
            }
        };
        let qk = match (&a.q_norm, &a.k_norm) {
            (None, None) => None,
            (Some(x), Some(y)) if plain(x) && plain(y) => Some((name(one(ar, "q_norm")?), name(one(ar, "k_norm")?))),
            other => return err(format!("{WHAT}: layer {l}'s queries and keys are normed by {other:?}")),
        };
        let attn = match a.sinks {
            true => AttnOp::of_sinks(a, Slot::Proj, rings.len(), table, qk, name(one(ar, "sinks")?)),
            false => AttnOp::of(a, Slot::Proj, rings.len(), table, qk),
        };
        let mut attn = attn.map_err(|e| e.context(&format!("{WHAT}: layer {l}")))?;
        if (attn.k_off, attn.stride) != (q, q + kv) {
            return err(format!("{WHAT}: layer {l}'s attention reads its keys at {} of {}, where they follow {q} of queries", attn.k_off, attn.stride));
        }
        attn.in_order = flash.causal.contains(&l);
        rings.push(Ring::kv(a.head_dim, a.kv_heads, a.window.unwrap_or(0)));
        let keys = AttnOp { keys_alone: true, ..attn.clone() };
        if joined {
            // (its row is as long as every layer's keys and values, which is known after the last one)
            stored.push(AttnOp { k_off: kept_rows, v_off: attn.v_off.map(|v| v - q + kept_rows), ..keys });
            kept.extend([one(ar, "k")?, one(ar, "v")?]);
            kept_rows += kv;
        } else {
            context.extend_from_slice(&products[2..]);
            context.push(Op::Attn(keys));
            (qw, kvw) = (qw.max(q), kvw.max(kv));
        }
        ops.extend(products);
        ops.push(Op::Attn(attn));
        ops.push(Op::Linear { w: o, x: Slot::Att, y: Slot::O, name: "attention: o product" });
        add(&mut ops, base, Slot::O);
        let n_post = name(one(fr, "norm_in")?);
        let base = conv(&mut ops, n_post, fr, &mut mat, &mut name)?;
        let up = shape(&one(fr, "up")?).map_or(0, |s| s[0]);
        let gate_up = mat(vec![one(fr, "gate")?, one(fr, "up")?], (2 * up, hidden))?;
        let down = mat(vec![one(fr, "down")?], (hidden, up))?;
        ops.extend([Op::GateUpSilu { w: gate_up, inter: up }, Op::Linear { w: down, x: Slot::M, y: Slot::D, name: "MLP: down product" }]);
        add(&mut ops, base, Slot::D);
        layers.push(ops);
        (qo, proj, att, inter_w) = (qo.max(q), proj.max(q + kv), att.max(a.heads * a.v_head_dim), inter_w.max(up));
    }
    if joined {
        let w = mat(kept, (kept_rows, hidden))?;
        context.push(Op::Linear { w, x: Slot::H, y: Slot::Proj, name: "draft head: the context's keys and values" });
        context.extend(stored.into_iter().map(|a| Op::Attn(AttnOp { stride: kept_rows, ..a })));
        proj = proj.max(kept_rows);
    }
    let final_norm = name(one(&d.own, "final_norm")?);
    let last = layers.last_mut().ok_or_else(|| Error(format!("{WHAT}: no layers")))?;
    last.push(Op::RmsNorm { x: Slot::X, w: final_norm, y: Slot::H, weight: NormW::Plain, eps });
    let pairs = match flash.pairs {
        None => None,
        Some(pick) => {
            if let Some(why) = pairs_refused(&pick) {
                return err(format!("{WHAT}: {why}"));
            }
            Some(Pairs {
                pick,
                vocab: d.vocab,
                hidden: pick.state.then(|| mat(vec![one(&d.own, "pair_hidden")?], (pick.rank, hidden))).transpose()?,
                before: mat(vec![one(&d.own, "pair_before")?], (d.vocab, pick.rank))?,
                after: mat(vec![one(&d.own, "pair_after")?], (d.vocab, pick.rank))?,
            })
        }
    };
    let conv_w = if flash.conv.is_some() { hidden } else { 0 };
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::Hid, targets * hidden),
        (Slot::X, hidden),
        (Slot::H, hidden),
        (Slot::Hq, conv_w),
        (Slot::Cp, cw),
        (Slot::Xc, conv_w),
        (Slot::Qr, qw),
        (Slot::Kv, kvw),
        (Slot::Proj, proj),
        (Slot::Qo, qo),
        (Slot::Att, att),
        (Slot::O, hidden),
        (Slot::Gu, 2 * inter_w),
        (Slot::M, inter_w),
        (Slot::D, hidden),
        (Slot::Hlast, hidden),
        (Slot::In, pairs.filter(|p| p.pick.state).map_or(0, |p| p.pick.rank)),
    ] {
        widths[s as usize] = w;
    }
    // (the model's embedding and head are named past the drafter's own matrices: it holds neither, and its passes read the model's)
    let ends = mats.len();
    // (the entries no guess may be: the model's own, or those past a drafter's smaller vocabulary, which hold them)
    let masked = match (big.masked, d.vocab < big.vocab) {
        (m, false) => m,
        (None, true) => Some((d.vocab as u32, big.vocab as u32)),
        (Some((from, to)), true) if from as usize >= d.vocab && to as usize == big.vocab => Some((d.vocab as u32, to)),
        (Some(m), true) => return err(format!("{WHAT}: a vocabulary of {} beside entries {m:?} the model never writes: two ranges of them", d.vocab)),
    };
    let desc = ModelDesc {
        family: WHAT,
        hidden,
        vocab: big.vocab,
        eps,
        max_pos: big.max_pos,
        widths,
        mats,
        small,
        forms,
        ropes,
        rings,
        first: Op::MtpIn {
            norm_embed: main_norm,
            norm_hidden: main_norm,
            front: MtpFront::Flash { block: form.block, noise: form.noise, fill: flash.fill, pairs },
        },
        layers,
        states: Vec::new(),
        final_norm: None,
        decoded: false,
        few_rows_as_before: false,
        embed: ends,
        lm: ends,
        softcap: flash.logit_cap.unwrap_or(0.0),
        eos: Vec::new(),
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: if flash.logit_scale == 1.0 { 0.0 } else { flash.logit_scale },
        host: Vec::new(),
        context,
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked,
        blocks: None,
    };
    match desc.narrow_slot() {
        Some(why) => err(format!("{WHAT}: {why}")),
        None => Ok(desc),
    }
}

/// The model `d`'s taps for a block drafter of its own checkpoint: the residual after each of the layers `targets`, the k-th in its place of Blk
/// (`Op::Tap`). Where a layer leaves its output for the next layer's first operation to add, the tap comes after that add. A layer whose output is added in
/// neither place, or a model whose passes use Blk, is refused. Of a model of several residual streams each is one row of them: `mixed` (`kinds::DFlash::mixed`).
pub fn taps(d: &mut ModelDesc, targets: &[usize], mixed: bool) -> Result<()> {
    let (family, of, layers) = (d.family, targets.len(), d.layers.len());
    if d.width(Slot::Blk) > 0 {
        return err(format!("{family}: its layers keep other rows where {WHAT}'s context is read from"));
    }
    if d.width(Slot::S) > 0 {
        for (at, &l) in targets.iter().enumerate() {
            let (list, place) =
                streams_after(d, l, mixed).ok_or_else(|| Error(format!("{family}: layer {l} of its {layers} leaves no streams where {WHAT} reads them")))?;
            d.layers[list].insert(place, Op::Tap { at, of, mixed });
        }
        d.widths[Slot::Blk as usize] = of * d.hidden;
        return Ok(());
    }
    if targets.contains(&(layers.wrapping_sub(1))) {
        // (the last layer's output is on the residual once the final norm is an operation of the layer's rows)
        super::head::norm_rows(d);
    }
    for (at, &l) in targets.iter().enumerate() {
        let ops = d.layers.get(l).ok_or_else(|| Error(format!("{family}: {WHAT} reads its layer {l}, and it has {layers}")))?;
        let adds = |op: &Op| matches!(op, Op::NormAdd { .. } | Op::AddNorm { .. } | Op::Add { .. } | Op::GatedResidual { .. });
        let whole = match &ops[..] {
            [.., Op::Tap { .. }] => true,
            [.., a, Op::RmsNorm { x: Slot::X, y: Slot::H, .. }] | [.., a] => adds(a),
            [] => false,
        };
        // (the layer whose list takes the tap, and its place there)
        let (list, place) = match d.layers.get(l + 1).and_then(|next| next.first()) {
            _ if whole => (l, ops.len()),
            Some(Op::NormAdd { .. } | Op::Add { .. }) => (l + 1, 1),
            _ => return err(format!("{family}: layer {l}'s output is not on the residual where {WHAT} reads it, after the layer or the next one's first add")),
        };
        d.layers[list].insert(place, Op::Tap { at, of, mixed: false });
    }
    d.widths[Slot::Blk as usize] = of * d.hidden;
    Ok(())
}

/// Where in the layers of `d` the streams that layer `l` leaves are read (`taps`): the layer whose list takes the tap, and its place there. The mean of them is taken at the layer's own end; the one row
/// of them after the operation that mixes it, the next layer's first or the head's.
fn streams_after(d: &ModelDesc, l: usize, mixed: bool) -> Option<(usize, usize)> {
    let head = |ops: &[Op]| ops.iter().position(|op| matches!(op, Op::StreamsHead { .. }));
    match (d.layers.get(l)?, d.layers.get(l + 1)) {
        (ops, _) if !mixed => Some((l, head(ops).unwrap_or(ops.len()))),
        (_, Some(next)) => Some((l + 1, next.iter().position(|op| matches!(op, Op::StreamsPre { .. }))? + 1)),
        (ops, None) => Some((l, head(ops)? + 1)),
    }
}

/// The rotary tables `d`'s operations name moved `by` places: a drafter's tables after the model's.
pub(super) fn shift_ropes(d: &mut ModelDesc, by: usize) {
    for op in d.layers.iter_mut().flatten().chain(d.context.iter_mut()) {
        if let Op::Attn(AttnOp { rope: Some(r), .. }) = op {
            r.table += by;
        }
    }
}

/// The front of a block drafter's description (`lower`), or None: its block, the token its open places hold, the first row that guesses, its pairs.
pub(super) fn front(h: &ModelDesc) -> Option<(usize, u32, usize, Option<Pairs>)> {
    match h.first {
        Op::MtpIn { front: MtpFront::Flash { block, noise, fill, pairs }, .. } => Some((block, noise, fill as usize, pairs)),
        _ => None,
    }
}

/// The most rows of a pass that checks the guesses of the draft head `h` on the model `d`, each row the bits of its own step: `VERIFY_ROWS`, or as many as a
/// block drafter's block has, up to `EXACT_ROWS`. More than `VERIFY_ROWS` only where every operation of `d`'s layers has them so: its experts' few-row kernels and
/// the residual streams' take eight rows, the picks of a compressed attention are made for as many, and the rows held beside recurrent states are of steps of as many (`held_rows::a_step`).
pub(super) fn checked_rows(d: &ModelDesc, h: &ModelDesc) -> usize {
    let eight =
        |op: &Op| matches!(op, Op::Moe(_) | Op::Compress { .. } | Op::IdxPick(_) | Op::NgramAdd(_) | Op::NgramRows(_) | Op::DepthMix(_)) || d.streams() > 1;
    match front(h) {
        Some((block, ..)) if d.states.is_empty() && !d.layers.iter().flatten().any(eight) => block.clamp(VERIFY_ROWS, EXACT_ROWS),
        _ => VERIFY_ROWS,
    }
}

/// The GPU bytes the block drafter `h` (`lower`) takes beside a model, for one sequence of `ctx` tokens and passes of `chunk` rows, its matrices at `bits` a
/// weight: those, its keys and values, its passes' rows, the rows the model's taps keep for its context (`taps`), and the logits of its block and of the pass
/// that checks it. A bound: `SMALL` for its norms, its rotary tables and a check pass's partial sums.
pub(crate) fn planned(h: &ModelDesc, ctx: usize, chunk: usize, bits: f64) -> u64 {
    let Some((block, ..)) = front(h) else { return 0 };
    let kv: usize = h.rings.iter().map(|r| r.rows(ctx, chunk) * r.token_bytes()).sum();
    let rows = (h.widths.iter().sum::<usize>() + h.width(Slot::Hid)) * chunk * 2;
    held(h, bits) + (kv + rows + super::LogitRows::bytes_of(h.vocab, block) + super::LogitRows::bytes_of(h.vocab, EXACT_ROWS)) as u64
}

/// The GPU bytes of the block drafter `h`'s weights with its matrices at `bits` a weight, and `SMALL` for its norms, its rotary tables and a check pass's partial sums.
pub(crate) fn held(h: &ModelDesc, bits: f64) -> u64 {
    const SMALL: u64 = 48 << 20;
    // (the tables of pairs are held as they are: `Dyn::flash_drafts`)
    let whole = |i: usize| front(h).and_then(|f| f.3).is_some_and(|p| i == p.before || i == p.after);
    let weights: f64 = h.mats.iter().enumerate().map(|(i, m)| (m.rows * m.cols) as f64 * if whole(i) { 16.0 } else { bits } / 8.0).sum();
    weights as u64 + SMALL
}

/// The most guesses of a block of the drafter `h`.
pub(crate) fn guesses(h: &ModelDesc) -> usize {
    front(h).map_or(0, |(block, _, first, _)| block - first)
}

/// The most of them that a server's steps check for a sequence of the model `d`: all of a block's, whose rows are the steps' own; beside recurrent states as many as a step of
/// `VERIFY_ROWS` rows has after the sequence's own, the rows its states are held for.
pub(crate) fn guesses_beside(d: &ModelDesc, h: &ModelDesc) -> usize {
    match d.states.is_empty() {
        true => guesses(h),
        false => guesses(h).min(VERIFY_ROWS - 1),
    }
}

/// The bytes a guessing row of the drafter `h` takes beside its logits: its choice among pairs (`BlockRun::room`), and what the lists of the passes after a step have for it (`BlockRun::listed`).
pub(super) fn row_bytes(h: &ModelDesc) -> usize {
    front(h).map_or(0, |f| listed_row(h) + f.3.map_or(0, |p| 4 * (2 * TOPK + p.pick.top)))
}

/// Of those bytes the lists' (`BlockRun::listed`).
fn listed_row(h: &ModelDesc) -> usize {
    4 * (6 + 2 * guesses(h))
}

/// What drafts beside a model that its family's loader loads whole on one GPU, and the tokens it guesses a round: the model's own draft head, or the block draft model in a directory of its own.
#[derive(Clone, Copy, Debug)]
pub enum Drafts<'a> {
    Own(usize),
    Block(&'a std::path::Path, usize),
}

/// Whether a block draft model is refused beside experts that the GPU does not hold whole: the pass that checks its guesses takes them all there. Not for `headkeep`, which checks none: it only
/// asks what the guesses after the model's own steps would have been.
pub(super) fn checks_its_guesses() -> bool {
    #[cfg(feature = "dev")]
    if UNCHECKED.with(std::cell::Cell::get) {
        return false;
    }
    true
}

#[cfg(feature = "dev")]
thread_local! {
    /// The engines this thread loads check no guess of their block draft model (`checks_its_guesses`).
    pub(super) static UNCHECKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The block draft model in `dir`, `k` tokens a round, beside the model described by `kinds` and lowered to `d`, whose layers leave it what its context reads from now on (`taps`), for passes of
/// `chunk` rows. Whatever the model's layers are: its context is the residual after some of them.
pub(super) fn beside<'a>(
    dir: &'a std::path::Path,
    k: usize,
    kinds: &crate::runtime::describe::Described,
    d: &mut ModelDesc,
    chunk: usize,
) -> Result<super::DraftSpec<'a>> {
    let target = crate::runtime::drafter::Target { hidden: d.hidden, vocab: kinds.desc.vocab, layers: d.layers.len() };
    let x = crate::runtime::drafter::drafter_for(dir, kinds, target)?;
    let (form, block) = (x.form(), x.form().block);
    if chunk < 2 * block {
        return err(format!("a draft model's block of {block} tokens, where a pass holds {chunk} rows: twice the block at least"));
    }
    let desc = lower(&x, d)?;
    taps(d, &form.targets, form.flash.as_ref().is_some_and(|f| f.mixed))?;
    Ok(super::DraftSpec { dir, desc, k, experts: None })
}

/// A check's planted fault in the taps of the model `d`: each reads the residual before the operation it comes after, which adds its layer's output.
#[cfg(feature = "dev")]
pub(super) fn taps_before_the_add(d: &mut ModelDesc) {
    for ops in &mut d.layers {
        for i in 1..ops.len() {
            if matches!(ops[i], Op::Tap { .. }) {
                ops.swap(i - 1, i);
            }
        }
    }
}

/// The drafter in `dir` lowered for the model described by `kinds` and lowered to `low`. Refused in words where the engine does not draft with it there.
pub(crate) fn lowered_in(dir: &std::path::Path, kinds: &crate::runtime::describe::Described, low: &ModelDesc) -> Result<ModelDesc> {
    let target = crate::runtime::drafter::Target { hidden: low.hidden, vocab: kinds.desc.vocab, layers: low.layers.len() };
    lower(&crate::runtime::drafter::drafter_for(dir, kinds, target)?, low)
}

/// Each matrix of the drafter `x` in `dir` that a load packs at the lossy `level`, by its tensor's name (`load_part`): all its products' but those held as saved.
#[cfg(feature = "dev")]
pub(crate) fn packed_at(
    dir: &std::path::Path,
    x: &Drafter,
    (model, layers): (&crate::runtime::describe::Described, usize),
    level: super::Layout,
) -> Result<std::collections::BTreeMap<String, super::Layout>> {
    let h = lower(x, &super::split::lowered_described(model, layers, usize::MAX)?)?;
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    let rows_of = |n: &str| ck.get(n).map(|(_, t)| t.shape[0] as usize);
    let packed = (0..h.mats.len()).filter(|&k| !super::held_as_saved(&h, k, &rows_of));
    Ok(packed.flat_map(|k| h.mats[k].members.iter().map(|n| (n.clone(), level))).collect())
}

/// A block drafter's kernels, and the room its choice among pairs takes: each guessing row's `TOPK` largest logits and their tokens, and its candidates' scores.
pub(super) struct BlockRun {
    pub kern: KernBlockDraft,
    cand: Buf,
    val: Buf,
    scores: Buf,
    /// The rows of its embedding that are its own (`Dyn::own_rows`); none where every row is the model's.
    own: Option<OwnRows>,
    /// Whether a block has the rows of the guesses asked of it and no more (`rows_for`), and the rows of each block of the pass that runs.
    cut: bool,
    each: std::cell::Cell<usize>,
    /// The same while a pass of whole blocks runs, a sequence's each, side by side from the pass's first row on (`Dyn::block_pass`); 0: none does.
    blocks: std::cell::Cell<usize>,
    /// The rows of the blocks to come where a shorter length than the whole one's was chosen (`Dyn::set_block_length`); 0: whole ones.
    short: std::cell::Cell<usize>,
    /// The guessing rows it has that room for; and the lists of the passes (`lay`), as the host writes them and on the GPU, with how many of their values are taken since the GPU was waited for last. Some
    /// values a guess: of the small things that `planned` counts (`SMALL`).
    rows: usize,
    host: Pinned,
    lists: Buf,
    laid: std::cell::Cell<usize>,
    /// Where the list is of the guessing rows of the pass that runs, each its place among them and its row (`Dyn::move_listed`); 0: they are moved each by itself, or stand where they are read.
    moves: std::cell::Cell<u64>,
    how: Launched,
    /// Whether the candidates are found in one reading of a row (`KernBlockDraft::best`) where that takes so many of them, and the largest logit of each row, which nothing reads beside a choice among pairs,
    /// is not looked for (`Dyn::head_at`). A development build's GLYD_ENGINE_BLOCK_BEST=0: neither.
    pub best: bool,
    /// A check's planted fault in the choice among pairs, or in those rows (`Astray`).
    pub astray: std::cell::Cell<Option<Astray>>,
}

/// The rows of a drafter's embedding that the model's table does not hold: their tokens in order, for the host and on the GPU, the rows, and room for where a pass's go.
struct OwnRows {
    tokens: Vec<u32>,
    named: Buf,
    rows: Buf,
    pairs: Buf,
}

/// The most bytes of such rows kept beside the model's table, a part of what `held` counts for the small things (`SMALL`). A release has one, its mask token's: one with more than these has trained the
/// table.
const OWN_MOST: usize = 16 << 20;

/// A fault planted in a block's choice among pairs, or in what its context reads, which its check is to name.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(not(feature = "dev"), allow(dead_code))]
pub(super) enum Astray {
    /// Each row's best token is left out of its candidates, and the one after its last is in.
    Candidates,
    /// Each candidate is scored after the token before it by the wrong table of the two.
    Scores,
    /// The model's taps are read before their layers' outputs are added (`taps_before_the_add`): planted in the model's description, not here.
    Taps,
    /// The drafter's own rows of its embedding are left out, and the model's are read: its mask token's among them.
    Mask,
    /// A block is cut to the guesses asked of it though its rows read those after them (`rows_for`).
    Cut,
}

/// How what a pass of a drafter's blocks does for each of its sequences is launched.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Launched {
    /// Once for all of them.
    Once,
    /// Once for each.
    Each,
    /// Once, each sequence with the guessing rows of the one after it: a planted fault, for a whole check to be run with it.
    Beside,
}

/// A development build's GLYD_ENGINE_BLOCK_ONE: `0` a launch for each sequence, `beside` the planted fault; without it one for all.
fn launched() -> Launched {
    match crate::tune!("GLYD_ENGINE_BLOCK_ONE").as_deref() {
        Some("0") => Launched::Each,
        Some("beside") => Launched::Beside,
        _ => Launched::Once,
    }
}

/// The guessing rows of a pass of blocks of `each` rows, of which the first `first` guess nothing, one block for each sequence that asks for so many guesses (`asks`): their rows in the pass, a
/// sequence's after those of the one before it; and of each sequence the first of its own among them, with how many they are.
fn guessing(each: usize, first: usize, asks: impl Iterator<Item = usize>) -> (Vec<usize>, Vec<(usize, usize)>) {
    let (mut rows, mut spans) = (Vec::new(), Vec::new());
    for (j, k) in asks.enumerate() {
        spans.push((rows.len(), k));
        rows.extend((0..k).map(|g| j * each + first + g));
    }
    (rows, spans)
}

/// The list by which a pass's guessing `rows` are moved to its last ones (`Dyn::move_listed`): the place of each among them, and its row; `spans` those of each sequence, in turn.
fn moved_by(rows: &[usize], spans: &[(usize, usize)], how: Launched) -> Vec<i32> {
    let by = if how == Launched::Beside && spans.len() > 1 { spans[0].1 } else { 0 };
    (0..rows.len()).flat_map(|i| [i as i32, rows[(i + by) % rows.len()] as i32]).collect()
}

/// Where the lists are on the GPU that the choice among pairs reads of a pass's sequences (`KernBlockDraft::pairs`): two values a sequence of its guessing rows, and one of the token before them, by itself or by its
/// row among the tokens at `tok`; and where the replies draw, the asks, and the places of the sequences' last tokens (0: each ask's numbers are from its first guess's on).
#[derive(Clone, Copy, Default)]
struct Chosen {
    spans: u64,
    last: u64,
    tok: u64,
    drawn: Option<Laid>,
    pos: u64,
}

impl BlockRun {
    /// For the drafter `h`; None for a head of another form.
    pub(super) fn new(dev: &Dev, h: &ModelDesc) -> Result<Option<BlockRun>> {
        let Some((block, _, first, _)) = front(h) else { return Ok(None) };
        let [cand, val, scores] = Self::room(h, block - first)?;
        let (rows, listed) = (block - first, Self::listed(h, block - first));
        let cut = match cut_asked() {
            Some(way) => way > 0 && (way > 1 || cuts(h)),
            None => cuts(h),
        };
        Ok(Some(BlockRun {
            kern: KernBlockDraft::load(dev)?,
            cand,
            val,
            scores,
            own: None,
            cut,
            short: Default::default(),
            each: block.into(),
            blocks: Default::default(),
            rows,
            host: Pinned::new(listed)?,
            lists: Buf::zeroed(listed)?,
            laid: Default::default(),
            moves: Default::default(),
            how: launched(),
            best: crate::tune!("GLYD_ENGINE_BLOCK_BEST").as_deref() != Some("0"),
            astray: Default::default(),
        }))
    }

    /// The bytes of the lists of all passes after a step whose rows and whose guesses of a sequence are `rows` at most: the context's rows, and of each pass its guessing rows' places, the sequences' rows among them
    /// and their last tokens, each pass's from a multiple of 8 bytes on.
    fn listed(h: &ModelDesc, rows: usize) -> usize {
        rows.max(1) * listed_row(h)
    }

    /// The passes that read the lists have run: their room is free.
    fn lists_read(&self) {
        self.laid.set(0);
    }

    /// `values` copied to the GPU behind what is queued: where they are there, at a multiple of 8 bytes.
    ///
    /// # Safety
    /// The passes that read what was laid before `lists_read` was called last have run.
    unsafe fn lay(&self, values: &[i32], s: crate::ffi::Stream) -> Result<u64> {
        let at = self.laid.get().next_multiple_of(2);
        if 4 * (at + values.len()) > self.host.bytes {
            return err(format!("{WHAT}: lists of {} values of its passes, where there is room for {}", at + values.len(), self.host.bytes / 4));
        }
        let host = (self.host.ptr as *mut i32).add(at);
        std::ptr::copy_nonoverlapping(values.as_ptr(), host, values.len());
        super::copy_h2d_async(self.lists.ptr + 4 * at as u64, host as *const _, 4 * values.len(), s)?;
        self.laid.set(at + values.len());
        Ok(self.lists.ptr + 4 * at as u64)
    }

    /// Where the list is of the guessing rows of the pass that runs (`Dyn::move_listed`); 0: there is none.
    pub(super) fn moves(&self) -> u64 {
        self.moves.get()
    }

    /// The rows of a block of the drafter `h` of which `k` guesses are asked: those up to the last of them where the rows after it change nothing before them (`cuts`), else all of it, or all of the shorter
    /// one that was chosen (`Dyn::set_block_length`).
    fn rows_for(&self, h: &ModelDesc, k: usize) -> usize {
        let Some((block, _, first, _)) = front(h) else { return 0 };
        let block = Some(self.short.get()).filter(|&s| s > 0 && first + k <= s).unwrap_or(block);
        match self.cut || self.astray.get() == Some(Astray::Cut) {
            true => rows_asked(block, first, k),
            false => block,
        }
    }

    /// Whether blocks are cut to the guesses asked of them.
    pub(super) fn is_cut(&self) -> bool {
        self.cut
    }

    /// How far apart the first rows of the sequences are in the pass that runs, where it is one of whole blocks (`blocks`); 1: they may be anywhere.
    pub(super) fn apart(&self) -> usize {
        self.blocks.get().max(1)
    }

    /// The rows of each block of the pass that runs, which its convolutions begin again at.
    pub(super) fn rows_now(&self) -> usize {
        self.each.get()
    }

    /// Whether the drafter has rows of its embedding of its own.
    #[cfg(feature = "dev")]
    pub(super) fn has_own_rows(&self) -> bool {
        self.own.is_some()
    }

    /// The room of a choice among pairs for `rows` guessing rows of the drafter `h`: their candidates, those's logits, and their scores. None for a drafter that makes no such choice.
    fn room(h: &ModelDesc, rows: usize) -> Result<[Buf; 3]> {
        let Some(pairs) = front(h).and_then(|f| f.3) else { return Ok([(); 3].map(|()| Buf::none())) };
        let of = |n: usize| Buf::zeroed(4 * (rows * n).max(1));
        Ok([of(TOPK)?, of(TOPK)?, of(pairs.pick.top)?])
    }

    /// The bytes of that room.
    #[cfg(feature = "dev")]
    pub(super) fn bytes(&self) -> usize {
        self.cand.bytes + self.val.bytes + self.scores.bytes + self.lists.bytes
    }

    /// The same, for a pass's blocks of several sequences, `rows` guessing rows in all.
    pub(super) fn grow(&mut self, h: &ModelDesc, rows: usize) -> Result<()> {
        [self.cand, self.val, self.scores] = Self::room(h, rows)?;
        let listed = Self::listed(h, rows);
        (self.rows, self.host, self.lists) = (rows, Pinned::new(listed)?, Buf::zeroed(listed)?);
        self.lists_read();
        Ok(())
    }
}

/// The fewest rows of a block that is chosen: with fewer it has a guess or two, for a pass that takes nearly as long.
const SHORTEST: usize = 4;

/// The guesses of the blocks among which the scheduler chooses by what each length makes, of a drafter whose whole block is of `block` rows, the first `first` of which guess nothing: a whole one, one of half as
/// many rows, and on, the shortest first.
fn lengths_of(block: usize, first: usize) -> Vec<usize> {
    let rows = std::iter::successors(Some(block), |b| Some(b / 2)).take_while(|&b| b >= SHORTEST.max(first + 1));
    let mut all: Vec<usize> = rows.take(crate::draft::LENGTHS).map(|b| b - first).collect();
    all.reverse();
    all
}

/// How many of a row's best tokens are left out of its candidates: none, but by the planted fault.
fn left_out(kb: &BlockRun) -> usize {
    (kb.astray.get() == Some(Astray::Candidates)) as usize
}

/// What a check reads of a block's guesses: each row's logits, and the candidates and scores of each choice among pairs (none where the largest logit is it).
#[derive(Clone, Debug, Default)]
pub(super) struct Seen {
    pub logits: Vec<Vec<f32>>,
    pub scores: Vec<Vec<(u32, f32)>>,
}

/// Whether the block drafter `h` guesses for every sequence of the scheduler's steps in one pass (`Dyn::follow_blocks`): each of its operations takes the rows of
/// several blocks, a row's keys through its own sequence's table.
pub(super) fn rides(h: &ModelDesc) -> bool {
    front(h).is_some() && h.layers.iter().chain([&h.context]).flatten().all(|op| super::op_rides(op) || matches!(op, Op::BlockConv { .. }))
}

/// Whether a block of the drafter `h` may be cut after any of its rows with the rows before it as they were: in each layer a row reads none after it (its convolutions' taps are of the rows before a
/// row in every drafter). A drafter whose rows read each other in both directions was trained on whole blocks, and a shorter one is another input: it runs whole, and a step that has rows for fewer
/// guesses checks the first of them.
pub(super) fn cuts(h: &ModelDesc) -> bool {
    front(h).is_some() && h.layers.iter().flatten().all(|op| !matches!(op, Op::Attn(a) if !a.in_order))
}

/// The place after the last row that a step gives a sequence, `rows` of them from its place `n` on: where its block begins at the furthest when it is queued behind the step, for the host does not know yet
/// which of the rows are kept. The room for the block (`Dyn::block_fits`) and its end (`Dyn::block_within`) are counted from there.
pub(super) fn queued_from(n: usize, rows: usize) -> usize {
    n + rows
}

/// The rows of a block of `block` whose first `first` guess nothing that make its first `k` guesses: two at least, for the block's convolutions and its tables are made for more than a row.
fn rows_asked(block: usize, first: usize, k: usize) -> usize {
    (first + k).max(2).min(block)
}

/// A development build's GLYD_ENGINE_BLOCK_CUT: blocks always whole (0), cut to the guesses asked where `cuts` says so (1, as without it), or cut whatever the form (2, as another engine runs them: for
/// a comparison with it).
pub(super) fn cut_asked() -> Option<u8> {
    crate::tune!("GLYD_ENGINE_BLOCK_CUT").and_then(|v| v.parse().ok())
}

/// The rows of a pass of whole blocks of the drafter `h` where a step has `rows` rows: as many blocks as those hold, and one at least. 0 for a head of another form. What the passes' room is made for:
/// blocks that are cut (`BlockRun::rows_for`) are as many rows at most.
pub(crate) fn pass_rows(h: &ModelDesc, rows: usize) -> usize {
    front(h).map_or(0, |f| (rows / f.0.max(1)).max(1) * f.0)
}

impl Dyn {
    /// The block drafter in `dir` held to the model it drafts for (`ck` its checkpoint) in the two tables they share: the rows of its own embedding that are not the model's are kept (`OwnRows`), its
    /// own mask token's row among them where a file of its own holds it, and a head of its own is refused where it is not the model's. Says at the start what was found, and names what of its files
    /// nothing reads.
    pub(super) fn own_rows(&mut self, dir: &std::path::Path, ck: &glyd_gpu::safetensors::Checkpoint) -> Result<()> {
        let Some(h) = self.draft.as_ref().map(|x| &x.p.d) else { return Ok(()) };
        let Some((_, noise, ..)) = front(h) else { return Ok(()) };
        let what = |why: String| Error(format!("the draft model in {}: {why}", dir.display()));
        let hidden = h.hidden;
        let read = h.mats.iter().flat_map(|m| m.members.iter().map(String::as_str)).chain(h.small.iter().flat_map(|n| n.split('|'))).filter(|n| !n.is_empty());
        let t = crate::runtime::drafter::tables_in(dir, &read.map(str::to_string).collect(), noise, hidden)?;
        let own = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| what(e.to_string()))?;
        if let Some((name, rows)) = &t.head {
            let (apart, _) = self.rows_not_the_models(&own, name, *rows, self.big.d.lm, ck)?;
            if !apart.is_empty() {
                return Err(what(format!("a head of its own ({name}), {} of whose {rows} rows are not the model's, where the model's is read", apart.len())));
            }
        }
        let (mut tokens, far, held) = match &t.embed {
            None => (Vec::new(), 0.0, None),
            Some((name, rows)) => {
                let (apart, far) = self.rows_not_the_models(&own, name, *rows, self.big.d.embed, ck)?;
                (apart, far, Some((name, *rows)))
            }
        };
        if t.mask.is_some() && !tokens.contains(&noise) {
            tokens.push(noise);
            tokens.sort_unstable();
        }
        if tokens.len() * hidden * 2 > OWN_MOST {
            let of = held.map_or(0, |x| x.1);
            return Err(what(format!(
                "an embedding of its own, {} of whose {of} rows are not the model's, where a few rows of its own are kept beside the model's",
                tokens.len()
            )));
        }
        let mut words = Vec::new();
        words.push(match (held, &t.mask) {
            (None, None) => "its files hold no embedding, and the model's is read".to_string(),
            (None, Some(_)) => "the model's embedding is read".to_string(),
            (Some((_, rows)), _) if tokens.is_empty() => format!("each of its embedding's {rows} rows is the model's"),
            (Some((_, rows)), _) => {
                let some: Vec<String> = tokens.iter().take(4).map(u32::to_string).collect();
                let more = if tokens.len() > some.len() { " and on" } else { "" };
                format!("{} of its embedding's {rows} rows not the model's and kept as its own (token {}{more})", tokens.len(), some.join(", "))
            }
        });
        if far > 0.0 {
            words.push(format!("the model's are held in codes, the furthest of the others {far:.3} of its size from its own"));
        }
        if let Some((name, _)) = &t.mask {
            words.push(format!("the row of its mask token ({noise}) read from {name}"));
        }
        if t.head.is_some() {
            words.push("its head is the model's".to_string());
        }
        if !t.unread.is_empty() {
            let some = t.unread.iter().take(6).map(String::as_str).collect::<Vec<_>>().join(", ");
            let more = t.unread.len().saturating_sub(6);
            words.push(format!("not read: {some}{}", if more > 0 { format!(" and {more} more") } else { String::new() }));
        }
        eprintln!("Draft model: {}", words.join("; "));
        if tokens.is_empty() {
            return Ok(());
        }
        let mut rows = vec![0u16; tokens.len() * hidden];
        for (&tok, row) in tokens.iter().zip(rows.chunks_exact_mut(hidden)) {
            match (&t.mask, held) {
                (Some((_, v)), _) if tok == noise => row.copy_from_slice(v),
                (_, Some((name, _))) => own.read_rows_bf16(name, tok as usize, tok as usize + 1, row).map_err(|e| what(e.to_string()))?,
                _ => return Err(what(format!("no row of its own of token {tok}"))),
            }
        }
        let kept = OwnRows { named: Buf::zeroed(4 * tokens.len())?, rows: Buf::zeroed(rows.len() * 2)?, pairs: Buf::zeroed(8 * self.chunk)?, tokens };
        kept.rows.write(0, &rows)?;
        kept.named.write(0, &kept.tokens.iter().map(|&t| t as i32).collect::<Vec<i32>>())?;
        let kb = self.kblock.as_mut().ok_or_else(|| Error(format!("{WHAT}: its kernels are not loaded")))?;
        kb.own = Some(kept);
        Ok(())
    }

    /// The rows of the table `name` of the drafter's checkpoint `own` (`rows` of them) that are not those of the model's matrix `k`, by their tokens, and how far the furthest of the others is
    /// (`drafter::rows_apart`): by every bit where the model's checkpoint `ck` holds the matrix in 16 bits, else against the rows the engine decodes from its codes.
    fn rows_not_the_models(
        &self,
        own: &glyd_gpu::safetensors::Checkpoint,
        name: &str,
        rows: usize,
        k: usize,
        ck: &glyd_gpu::safetensors::Checkpoint,
    ) -> Result<(Vec<u32>, f64)> {
        use crate::runtime::drafter::rows_apart;
        let io = |e: std::io::Error| Error(e.to_string());
        let (m, hidden) = (&self.big.d.mats[k], self.big.d.hidden);
        // (a table of more rows than the model has tokens: no pass reads those)
        let rows = rows.min(m.rows);
        let as_released = match &m.members[..] {
            [one] => ck.get(one).filter(|(_, t)| t.dtype == "BF16" && t.shape[..] == [m.rows as u64, hidden as u64]).map(|_| one),
            _ => None,
        };
        let Some(of) = as_released else {
            let (mut out, mut far) = (Vec::new(), 0f64);
            for from in (0..rows).step_by(self.chunk.max(1)) {
                let n = self.chunk.min(rows - from);
                let (mut a, mut b) = (vec![0u16; n * hidden], vec![0u16; n * hidden]);
                own.read_rows_bf16(name, from, from + n, &mut a).map_err(io)?;
                self.rows_held(k, from, &mut b)?;
                let (apart, off) = rows_apart(&a, &b, hidden, false);
                out.extend(apart.into_iter().map(|i| (from + i) as u32));
                far = far.max(off);
            }
            return Ok((out, far));
        };
        // (both tables of some hundreds of megabytes read from their files, a part a thread)
        const PART: usize = 4096;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let part = || -> Result<Vec<u32>> {
            let (mut a, mut b, mut out) = (vec![0u16; PART * hidden], vec![0u16; PART * hidden], Vec::new());
            loop {
                let from = next.fetch_add(PART, std::sync::atomic::Ordering::Relaxed);
                if from >= rows {
                    return Ok(out);
                }
                let n = PART.min(rows - from);
                own.read_rows_bf16(name, from, from + n, &mut a[..n * hidden]).map_err(io)?;
                ck.read_rows_bf16(of, from, from + n, &mut b[..n * hidden]).map_err(io)?;
                out.extend(rows_apart(&a[..n * hidden], &b[..n * hidden], hidden, true).0.into_iter().map(|i| (from + i) as u32));
            }
        };
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(16));
        let found: Vec<Result<Vec<u32>>> = std::thread::scope(|s| {
            let runs: Vec<_> = (0..threads).map(|_| s.spawn(part)).collect();
            runs.into_iter().map(|r| r.join().unwrap_or_else(|_| err("a thread that read a draft model's table stopped"))).collect()
        });
        let mut out = found.into_iter().collect::<Result<Vec<_>>>()?.concat();
        out.sort_unstable();
        Ok((out, 0.0))
    }

    /// The rows of the model's matrix `k` from `from` on, as many as `out` holds and a chunk at most, in the 16 bits that the engine's own codes of them decode to.
    fn rows_held(&self, k: usize, from: usize, out: &mut [u16]) -> Result<()> {
        let (n, x, s) = (out.len() / self.big.d.hidden, self.big.slot(Slot::X), self.dev.stream);
        let ids: Vec<u32> = (from as u32..(from + n) as u32).collect();
        self.dev.sync()?;
        // SAFETY: X holds a chunk's rows of the model's width, n at most, and nothing runs on the stream; what is queued is waited for before X is read.
        unsafe {
            if k != self.big.d.embed || !self.embed_host(&ids)? {
                match &self.big.mats[k] {
                    super::Mat::Dense(b, _, cols) => return b.read(from * cols * 2, out),
                    m => {
                        let p = m.packed_opt().ok_or_else(|| {
                            Error(format!("{WHAT}: the model's {} is in a form whose rows are not read alone", self.big.d.mats[k].members.join(" + ")))
                        })?;
                        self.embed_ids.write(0, &ids.iter().map(|&t| t as i64).collect::<Vec<i64>>())?;
                        self.lib.rows(&p.pack, self.embed_ids.ptr, n as i64, x, s)?;
                    }
                }
            }
            self.dev.sync()?;
            crate::dev::read_dev(x, out)
        }
    }

    /// The embedding rows of a block's tokens into the model's X, where the drafter's passes read them: the model's, and over them the drafter's own (`OwnRows`).
    ///
    /// # Safety
    /// As `embed`.
    unsafe fn embed_block(&self, tokens: &[u32]) -> Result<()> {
        self.embed(tokens)?;
        let Some(own) = self.kblock.as_ref().filter(|b| b.astray.get() != Some(Astray::Mask)).and_then(|b| b.own.as_ref()) else { return Ok(()) };
        let at = |(i, t): (usize, &u32)| own.tokens.binary_search(t).ok().map(|r| [i as i32, r as i32]);
        let pairs: Vec<i32> = tokens.iter().enumerate().filter_map(at).flatten().collect();
        if pairs.is_empty() {
            return Ok(());
        }
        // (the pass before, which read the pairs of its own, was waited for, as `embed`'s ids are written)
        own.pairs.write(0, &pairs)?;
        self.kern.copy_rows(self.dev.stream, own.rows.ptr, own.pairs.ptr, (pairs.len() / 2) as i32, self.big.d.hidden as i32, self.big.slot(Slot::X))
    }

    /// `embed_block` of the `n` tokens whose ids are at `ids` on the GPU alone.
    ///
    /// # Safety
    /// `ids` holds n tokens of the vocabulary (int64), written on the engine's stream; X holds n rows.
    unsafe fn embed_listed(&self, ids: u64, n: usize) -> Result<()> {
        let (x, s) = (self.big.slot(Slot::X), self.dev.stream);
        let Some(e) = self.big.mats[self.big.d.embed].packed_opt().map(|p| &p.pack) else { return err("the embedding is not packed") };
        self.lib.rows(e, ids, n as i64, x, s)?;
        match self.kblock.as_ref().filter(|b| b.astray.get() != Some(Astray::Mask)).and_then(|b| Some((b, b.own.as_ref()?))) {
            Some((b, own)) => b.kern.own_rows(s, (ids, n), (own.named.ptr, own.tokens.len()), own.rows.ptr, self.big.d.hidden, x),
            None => Ok(()),
        }
    }

    /// The end of the places a block's rows may stand at: the context's, which the windows and the sequences' tables of blocks are made for, or before it the longest context the model takes, where
    /// the rotary tables end.
    fn blocks_end(&self) -> usize {
        self.ctx.min(self.big.d.max_pos)
    }

    /// Whether a block of `each` rows may run after the first `n` tokens of the sequence in `slot`: all of it lies before `blocks_end`, and its places are taken where the keys are in pools. Asked
    /// of a whole block, of one that is cut too (`BlockRun::rows_for`): a sequence with no room for a whole one has no guess, and the last tokens of a full context are the model's alone.
    pub(super) fn block_fits(&mut self, slot: usize, n: usize, each: usize) -> Result<bool> {
        let end = self.blocks_end();
        let fits = n + each <= end;
        #[cfg(feature = "dev")]
        let fits = fits || self.blocks_past.get().1;
        Ok(fits && crate::sched::ModelStep::grow(self, slot as i32, (n + each).min(end))?)
    }

    /// A block of `each` rows after `n` tokens is refused where it would pass `blocks_end`: whoever asked for it did not ask `block_fits`.
    pub(super) fn block_within(&self, n: usize, each: usize) -> Result<()> {
        if n + each > self.blocks_end() {
            return err(format!("a block of {each} guesses' rows after {n} tokens, where the context ends at {}", self.blocks_end()));
        }
        #[cfg(feature = "dev")]
        self.blocks_past.set((self.blocks_past.get().0.max(n + each), self.blocks_past.get().1));
        Ok(())
    }

    /// The end of the furthest block that ran since this was asked last, and from now on whether blocks are asked for past their end too (`past`): the planted fault of the check that none is.
    #[cfg(feature = "dev")]
    pub(crate) fn furthest_block(&self, past: bool) -> usize {
        self.blocks_past.replace((0, past)).0
    }

    /// The end of the furthest pass that checked a round's guesses (`Dyn::verify_rows`) since this was asked last.
    #[cfg(feature = "dev")]
    pub(crate) fn furthest_round(&self) -> usize {
        self.rounds_to.replace(0)
    }

    /// Whether the engine's draft head guesses in blocks (`head::by_blocks`).
    #[cfg(feature = "dev")]
    pub(crate) fn guesses_by_blocks(&self) -> bool {
        self.draft.as_ref().is_some_and(|dr| super::head::by_blocks(&dr.p.d))
    }

    /// `ModelStep::head_lengths`: of a drafter that guesses in blocks behind the scheduler's steps. (A development build that says how blocks are cut has them as it says: `cut_asked`.)
    pub(super) fn block_lengths(&self) -> Vec<usize> {
        let front = self.draft.as_ref().and_then(|dr| front(&dr.p.d)).filter(|_| self.kblock.is_some() && cut_asked().is_none());
        front.map_or(Vec::new(), |(block, _, first, _)| lengths_of(block, first))
    }

    /// `ModelStep::head_length`.
    pub(super) fn set_block_length(&self, guesses: usize) {
        if let (Some((block, _, first, _)), Some(kb)) = (self.draft.as_ref().and_then(|dr| front(&dr.p.d)), &self.kblock) {
            kb.short.set(if guesses < block - first { first + guesses } else { 0 });
        }
    }

    /// The guesses a block has room for: of those the scheduler chose, or a whole one's.
    pub(super) fn block_guesses(&self, block: usize, first: usize) -> usize {
        self.kblock.as_ref().map(|b| b.short.get()).filter(|&s| s > first).unwrap_or(block) - first
    }

    /// `ModelStep::head_ran`: the guesses of a block of the pass that ran last.
    pub(super) fn block_ran(&self) -> usize {
        let first = self.draft.as_ref().and_then(|dr| front(&dr.p.d)).map_or(0, |f| f.2);
        self.kblock.as_ref().map_or(0, |b| b.rows_now().saturating_sub(first))
    }

    /// The rows of a whole block of a block draft model and those of one of which `k` guesses are asked in a pass that follows a step (`BlockRun::rows_for`); None for a head of another form.
    #[cfg(feature = "dev")]
    pub(crate) fn block_rows(&self, k: usize) -> Option<(usize, usize)> {
        let dr = self.draft.as_ref()?;
        let (whole, _, first, _) = front(&dr.p.d)?;
        Some((whole, self.kblock.as_ref().map_or(whole, |b| b.rows_for(&dr.p.d, k.min(whole - first)))))
    }

    /// The blocks of `each` rows in a pass of the drafter that follows several sequences: as many as its rows' slots and positions have room for, and their tables.
    fn blocks_of_pass(&self, each: usize) -> usize {
        let tables = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).map_or(0, |rt| rt.rows);
        let rows = self.follows.as_ref().map_or(0, |f| f.asked.bytes / 12).min(tables).min(self.chunk);
        #[cfg(feature = "dev")]
        let rows = self.blocks_held.map_or(rows, |most| rows.min(most));
        rows / each.max(1)
    }

    /// No pass of a block draft model has more than `rows` rows from now on: a check's, which holds its guesses to those of each sequence alone where a pass's rows have the bits of their own.
    #[cfg(feature = "dev")]
    pub(crate) fn hold_block_passes(&mut self, rows: usize) {
        self.blocks_held = Some(rows);
    }

    /// The same of this engine's drafter, for a check to say; None beside a head of another form.
    #[cfg(feature = "dev")]
    pub(crate) fn blocks_a_pass(&self) -> Option<usize> {
        front(&self.draft.as_ref()?.p.d).map(|f| self.blocks_of_pass(f.0))
    }

    /// The tokens of a pass's guessing rows of the drafter `dr`, which stand from its row `at` on and whose logits are its rows' from 0 on, `spans` those of each sequence (its first and how many, one
    /// sequence's after the other's): each its candidate of the best score after the token chosen before it, the sequence's last token before its first (`Pairs`), into `Part::tok`; or drawn by those
    /// scores, where its reply draws (`Dyn::lay_draws`). One launch of each kernel for all of them.
    ///
    /// # Safety
    /// The pass's rows are in the drafter's slots, their logits in its room, and their work is queued on the engine's stream; the lists `of` hold the same sequences.
    unsafe fn block_pairs(&self, dr: &Draft, p: &Pairs, at: usize, spans: &[(usize, usize)], of: Chosen) -> Result<()> {
        let kb = self.kblock.as_ref().ok_or_else(|| Error(format!("{WHAT}: its kernels are not loaded")))?;
        let (Some(super::Mat::Dense(before, ..)), Some(super::Mat::Dense(after, ..))) = (dr.p.mats.get(p.before), dr.p.mats.get(p.after)) else {
            return err(format!("{WHAT}: its tables of pairs are not held as they are"));
        };
        let (s, all) = (self.dev.stream, spans.iter().map(|x| x.1).sum::<usize>());
        if all > kb.rows {
            return err(format!("{WHAT}: {all} guesses chosen among pairs, where there is room for {}", kb.rows));
        }
        let (skip, wrong) = (4 * left_out(kb) as u64, kb.astray.get() == Some(Astray::Scores));
        let tables = if wrong { (after.ptr, before.ptr, p.vocab) } else { (before.ptr, after.ptr, p.vocab) };
        let given = (dr.p.tok.ptr, kb.scores.ptr, self.sums_at(0, all));
        // (the sequences of a launch, the first and how many: all of them, or each by itself)
        let n = if kb.how == Launched::Each { 1 } else { spans.len().max(1) };
        for (j, some) in spans.chunks(n).enumerate().map(|(i, some)| (i * n, some)) {
            let (out, rows) = (some[0].0, some.iter().map(|x| x.1).sum::<usize>());
            let of_row = |b: &Buf| b.ptr + (4 * out * TOPK) as u64;
            // (one more than the choice reads where a check leaves the best of them out)
            let (logits, vocab, found, to) = (dr.p.logits.at(out, rows)?, dr.p.d.vocab, p.pick.top + left_out(kb), (of_row(&kb.cand), of_row(&kb.val)));
            if kb.best && best_takes(vocab, found) {
                kb.kern.best(s, logits, vocab, rows, found, to)?;
            } else {
                self.kern.topk_rows(s, logits, vocab as i32, rows as u32, to.0, to.1)?;
            }
            let states = p.hidden.map(|w| (w, dr.p.slot(Slot::In)));
            if let Some((w, h)) = states {
                let from = dr.p.slot(Slot::H) + ((at + out) * dr.p.d.hidden * 2) as u64;
                self.lin(&dr.p.mats[w], from, rows, h + (out * p.pick.rank * 2) as u64)?;
            }
            let cand = (kb.cand.ptr + skip, kb.val.ptr + skip);
            let last = (of.spans + 8 * j as u64, of.last + 4 * j as u64, of.tok);
            let (drawn, pos) = of.drawn.map_or(((0, 0, 0), 0), |l| (l.of(j), if of.pos > 0 { of.pos + 4 * j as u64 } else { 0 }));
            kb.kern.pairs(s, &p.pick, cand, states.map_or(0, |x| x.1), tables, last, some.len(), given, drawn, pos)?;
        }
        Ok(())
    }

    /// The `k` guessing rows of a pass of `n` rows of the drafter `p` to the pass's last rows, where its head reads them, by the list at `pairs` (each its place among them and its row): one launch and one copy
    /// a slot for the rows of all sequences, by way of the model's X, which holds nothing once the drafter's first operation has read it.
    ///
    /// # Safety
    /// The pass's rows are in the drafter's slots (its layers are queued on the engine's stream), and the list has k places below k and rows below n.
    pub(super) unsafe fn move_listed(&self, p: &super::Part, pairs: u64, n: usize, k: usize) -> Result<()> {
        let (s, x, w) = (self.dev.stream, &self.big.slots[Slot::X as usize], p.d.hidden * 2);
        if k * w > x.bytes || k > n {
            return err(format!("{WHAT}: {k} guessing rows of a pass of {n} moved by way of a slot of {} bytes", x.bytes));
        }
        // (what the head reads: the rows normed, or the residual and the output that the final norm adds to it)
        let read = p.d.final_norm.map_or(vec![Slot::H], |f| vec![Slot::X, f.1]);
        for slot in read {
            let to = p.slot(slot) + ((n - k) * w) as u64;
            self.kern.copy_rows(s, p.slot(slot), pairs, k as i32, p.d.hidden as i32, x.ptr)?;
            super::copy_d2d_async(to, x.ptr, k * w, s)?;
        }
        Ok(())
    }

    /// A pass of the drafter `dr` over blocks of `each` rows, each row a part of its own (`parts`), whose slots, places and last keys' places are at `at` on the GPU, queued: the logits of its rows `guessing` are
    /// its room's, in order, and their rows its last (moved there by the list at `moves`, or each by itself where that is 0). `toks`: the rows' tokens; None: their embeddings are in the model's X.
    ///
    /// # Safety
    /// As `forward`; the pass before that wrote the lists at `at` by the host has run.
    unsafe fn block_pass(
        &mut self,
        dr: &Draft,
        (parts, each): (Vec<super::rows::Part>, usize),
        (guessing, moves): (Vec<usize>, u64),
        toks: Option<&[u32]>,
        at: (u64, u64, u64),
    ) -> Result<()> {
        let (n, asked) = (parts.len(), guessing.len());
        (self.parts, self.guess_rows) = (parts, guessing);
        self.lead.set(n);
        if let Some(b) = &self.kblock {
            b.each.set(each);
            b.moves.set(moves);
            b.blocks.set(if n % each.max(1) == 0 { each } else { 0 });
        }
        self.both.set(true);
        let r = toks.map_or(Ok(()), |t| self.embed_block(t));
        // (a row in order reads keys from a window before its own position on, up to a block before the last key's)
        let r = r.and_then(|()| self.row_tables_of(at.0, at.2, n, each)).and_then(|()| self.forward(&dr.p, n, (at.1, at.2), asked));
        self.both.set(false);
        self.lead.set(0);
        self.parts.clear();
        self.guess_rows.clear();
        self.kblock.iter().for_each(|b| {
            b.moves.set(0);
            b.blocks.set(0);
        });
        r
    }

    /// A block drafter's work behind a step that the host has not read (`Dyn::queue_behind`), whose lists are `at`: the context of every row of the step (`ran`), kept or not, and behind it a block for
    /// each sequence of `asked`, those that want the most guesses first, as many in a pass as it holds. Their guesses go to `Lists::guesses` with their chances, a sequence's after those of the one before it.
    ///
    /// The step's own lists name the context's rows. A block begins after the last row that was kept, which the GPU has found (`kept_rows`): its rows' places and its first token are made there too. The keys
    /// that a row not kept leaves are never read: they stand behind the last one kept, where the block's rows write their own before any of them reads, and none reads past its block's end; and the next step's
    /// rows of the sequence, which begin there as well, write over those.
    ///
    /// # Safety
    /// As `queue_behind`; every one of `asked` has blocks for its block's places after all of its rows (`Dyn::behind_room`), and the passes that the lists of the drafter were laid for last have run.
    pub(super) unsafe fn queue_blocks(&mut self, dr: &Draft, at: &Lists, ran: &[super::follow::Run], asked: &[Asked]) -> Result<()> {
        let (block, noise, first, pairs) = front(&dr.p.d).ok_or_else(|| Error("a block's guesses of a head of another form".into()))?;
        let (n, s, w) = (ran.len(), self.dev.stream, dr.p.d.width(Slot::Hid) * 2);
        let rt = self
            .paged
            .as_ref()
            .and_then(|pg| pg.rows.as_ref())
            .ok_or_else(|| Error(format!("{WHAT} that follows several sequences, whose keys are not in pools")))?;
        let own = (rt.slot_at(), rt.pos_at());
        super::copy_d2d_async(dr.p.slot(Slot::Hid), self.big.slot(super::head::state(&dr.p.d)), n * w, s)?;
        self.parts = ran.iter().map(|&(slot, row0, start, rows)| self.part_of(slot, row0, rows, start)).collect::<Result<Vec<_>>>()?;
        let r = self.context_pass(dr, n, (n, n), own);
        self.parts.clear();
        r?;
        let Some(most) = asked.first() else { return Ok(()) };
        // (blocks of as many rows as the most guesses asked of one need, where the drafter's rows read none after them)
        let each = self.kblock.as_ref().map_or(block, |b| b.rows_for(&dr.p.d, most.want));
        let per = self.blocks_of_pass(each);
        if per == 0 {
            return err(format!("{WHAT}: a pass without room for a block of {each} rows"));
        }
        for a in asked {
            if a.want == 0 || first + a.want > each {
                return err(format!("{WHAT}: {} guesses asked of a block of {each} rows", a.want));
            }
            self.block_within(queued_from(a.pos, a.rows), each)?;
        }
        let kb = self.kblock.as_ref().ok_or_else(|| Error(format!("{WHAT}: its kernels are not loaded")))?;
        kb.lists_read();
        // (for the replies that draw, one copy for the passes of all: where a sequence's first guess is made in its pass, and the place of it were none of its rows kept but the first, from which each pass
        // counts on to the one it guesses at)
        let mut firsts = Vec::with_capacity(asked.len());
        for some in asked.chunks(per) {
            let spans = guessing(each, first, some.iter().map(|a| a.want)).1;
            firsts.extend(some.iter().zip(spans).map(|(a, x)| Guess { slot: a.slot, token: a.pos + 2, row: x.0, nth: Some(0), many: a.want }));
        }
        let drawn = self.lay_draws(&firsts)?;
        // (the planted faults: a block's first token that of the sequence of the block after it, whose row the list has behind its own; and the blocks laid behind every row of the step, so that the keys of
        // those not kept are not written over, and are read)
        let (token_beside, unkept) = at.faults;
        let from = at.from + if token_beside && asked.len() < at.rows { 4 } else { 0 };
        let behind = match unkept {
            true => kb.lay(&asked.iter().map(|a| (queued_from(a.pos, a.rows) - 1) as i32).collect::<Vec<i32>>(), s)?,
            false => at.pos_of(0),
        };
        let out = self.follows.as_ref().ok_or_else(|| Error("a step followed by a head with no room for it".into()))?.asked.ptr;
        let ids32 = self.tok.as_ref().map_or(0, |b| b.ptr);
        let mut done = 0;
        for (lo, some) in asked.chunks(per).enumerate().map(|(i, some)| (i * per, some)) {
            let (nb, of) = (some.len() * each, |list: u64| list + 4 * lo as u64);
            let (rows, spans) = guessing(each, first, some.iter().map(|a| a.want));
            let made = rows.len();
            if 4 * made > dr.p.tok.bytes {
                return err(format!("{WHAT}: {made} guesses of a pass, where there is room for {}", dr.p.tok.bytes / 4));
            }
            let kb = self.kblock.as_ref().ok_or_else(|| Error(format!("{WHAT}: its kernels are not loaded")))?;
            // (the pass's own lists: its guessing rows' places, and the sequences' rows among them)
            let mut lists = moved_by(&rows, &spans, kb.how);
            lists.extend(spans.iter().flat_map(|x| [x.0 as i32, x.1 as i32]));
            let laid = kb.lay(&lists, s)?;
            let moves = if kb.how == Launched::Each || !super::moves(&rows, nb) { 0 } else { laid };
            kb.kern.rows(s, (of(at.slots), of(behind), of(from)), (self.big.tok.ptr, noise), (some.len(), each), out, (at.ids, ids32))?;
            self.embed_listed(at.ids, nb)?;
            // (each row's part says whose it is; the places on the GPU are the ones that are read)
            let parts = some.iter().enumerate().flat_map(|(j, a)| (0..each).map(move |r| (a.slot, j * each + r, a.pos + 1 + r)));
            let parts = parts.map(|(slot, row0, start)| self.part_of(slot, row0, 1, start)).collect::<Result<Vec<_>>>()?;
            self.block_pass(dr, (parts, each), (rows, moves), None, (out, out + 4 * nb as u64, out + 8 * nb as u64))?;
            let drawn = drawn.map(|l| l.after(lo));
            match (pairs, drawn) {
                (Some(p), _) => {
                    let of = Chosen { spans: laid + 8 * made as u64, last: of(from), tok: self.big.tok.ptr, drawn, pos: of(at.pos_of(0)) };
                    self.block_pairs(dr, &p, nb - made, &spans, of)?
                }
                (None, Some(l)) => self.draw_spans(dr, l, of(at.pos_of(0)), &spans)?,
                (None, None) => {}
            }
            super::copy_d2d_async(at.guesses + 4 * done as u64, dr.p.tok.ptr, 4 * made, s)?;
            // (the guesses whose chances nobody makes: the list keeps the zeros it was made with)
            match self.sums_at(0, dr.p.tok.bytes / 4) {
                0 => {}
                sums => self.kern.row_chances(s, at.own, sums, made, at.sure + 4 * done as u64)?,
            }
            done += made;
        }
        self.mark("draft head: the blocks' tokens")
    }

    /// A block drafter's work after a step (`Dyn::follow_rows`): the context of the rows the model kept, `rows` (each its row at `from`, its slot and its position, a sequence's in
    /// order), then a whole block for each sequence of `asks` (its place in `seqs` and its guesses), as many in a pass as it holds (`pass_rows`). The guesses of each of `seqs`.
    ///
    /// Each block's rows read their sequence's context and each other, every one through its own table, as rows that decode do: a sequence's guesses are the same whatever
    /// blocks are beside its own.
    ///
    /// # Safety
    /// `from` holds the rows' states, [the drafter's width of `Slot::Hid`] a row, on the GPU; every sequence that asks has blocks for its block's positions (`ModelStep::grow`).
    pub(super) unsafe fn follow_blocks(
        &mut self,
        dr: &Draft,
        seqs: &[crate::sched::Followed],
        asks: &[(usize, usize)],
        rows: &[(usize, usize, usize)],
        from: u64,
    ) -> Result<Vec<Vec<Said>>> {
        let (each, noise, first, pairs) = front(&dr.p.d).ok_or_else(|| Error("a block's guesses of a head of another form".into()))?;
        // (blocks of as many rows as the most guesses asked of one need, where the drafter's rows read none after them)
        let each = self.kblock.as_ref().map_or(each, |b| b.rows_for(&dr.p.d, asks.iter().map(|a| a.1).max().unwrap_or(0)));
        let (n, s, w) = (rows.len(), self.dev.stream, dr.p.d.width(Slot::Hid) * 2);
        if n > self.chunk {
            return err(format!("{WHAT}: a context of {n} rows, where a pass holds {}", self.chunk));
        }
        let runs = super::follow::runs_of(rows, |_| false);
        let parts_of =
            |e: &Dyn, runs: &[super::follow::Run]| runs.iter().map(|&(slot, row0, start, rows)| e.part_of(slot, row0, rows, start)).collect::<Result<Vec<_>>>();
        let context = parts_of(self, &runs)?;
        self.dev.sync()?;
        let no_tables = || Error(format!("{WHAT} that follows several sequences, whose keys are not in pools"));
        let rt = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()).ok_or_else(no_tables)?;
        // (as many whole runs of the first as there are tables for their rows: their keys in one launch)
        let mut tabled = (0, 0);
        for r in runs.iter().take_while(|r| r.3 <= rt.rows) {
            if tabled.0 + r.3 > rt.rows {
                break;
            }
            tabled = (tabled.0 + r.3, tabled.1 + 1);
        }
        let slots: Vec<i32> = rows[..tabled.0].iter().map(|r| r.1 as i32).collect();
        rt.write(&rows.iter().map(|r| r.2 as i32).collect::<Vec<i32>>(), &slots, &[])?;
        let (pp, ps) = (rt.pos_at(), rt.slot_at());
        #[cfg(feature = "dev")]
        let astray = self.follows.as_ref().is_some_and(|f| f.astray.get());
        #[cfg(not(feature = "dev"))]
        let astray = false;
        let f = self.follows.as_ref().ok_or_else(|| Error("a step followed by a head with no room for it".into()))?;
        let per = self.blocks_of_pass(each);
        if per == 0 {
            return err(format!("{WHAT}: a pass without room for a block of {each} rows"));
        }
        f.waited(0);
        // (the rows not kept leave gaps: a step's few rows in one launch, else the runs between the gaps copied one after another)
        let kb = self.kblock.as_ref().ok_or_else(|| Error(format!("{WHAT}: its kernels are not loaded")))?;
        kb.lists_read();
        if n <= kb.rows && w.is_multiple_of(16) && kb.how != Launched::Each && rows.windows(2).any(|r| r[1].0 != r[0].0 + 1) {
            let pairs: Vec<i32> = rows.iter().enumerate().flat_map(|(i, r)| [i as i32, r.0 as i32]).collect();
            self.kern.copy_rows(s, from, kb.lay(&pairs, s)?, n as i32, (w / 2) as i32, dr.p.slot(Slot::Hid))?;
        } else {
            let mut i = 0;
            while i < n {
                let k = (i..n).take_while(|&j| rows[j].0 == rows[i].0 + j - i).count();
                super::copy_d2d_async(dr.p.slot(Slot::Hid) + (i * w) as u64, from + (rows[i].0 * w) as u64, k * w, s)?;
                i += k;
            }
        }
        self.parts = context;
        let r = self.context_pass(dr, n, tabled, (ps, pp));
        self.parts.clear();
        r?;
        let mut out = vec![Vec::new(); seqs.len()];
        // (guess `g` of a sequence is of the token so far behind those it has)
        let token_of = |q: &crate::sched::Followed, g: usize| q.pos + q.next.len() + 1 + g;
        if asks.is_empty() {
            self.gap_end()?;
            self.dev.sync()?;
            return Ok(out);
        }
        for (pass, some) in asks.chunks(per).enumerate() {
            // the blocks: each row's slot, its position, and its last key, the block's end
            let (mut toks, mut meta) = (Vec::new(), vec![Vec::new(); 3]);
            let mut blocks: Vec<super::follow::Run> = Vec::new();
            let (guessing, spans) = guessing(each, first, some.iter().map(|x| x.1));
            for (j, &(i, k)) in some.iter().enumerate() {
                let q = &seqs[i];
                // (a check's planted fault: behind the context of the sequence of the block after it, where that one's own block lies, so that no key of a context is written over)
                let of = if astray { &seqs[asks[(pass * per + j + 1) % asks.len()].0] } else { q };
                let (slot, at) = (of.slot as usize, of.pos + of.next.len());
                let last = *q.next.last().ok_or_else(|| Error(format!("{WHAT}: a block after no token")))?;
                if k == 0 || first + k > each {
                    return err(format!("{WHAT}: {k} guesses asked of a block of {each} rows"));
                }
                self.block_within(at, each)?;
                toks.extend(std::iter::once(last).chain(std::iter::repeat_n(noise, each - 1)));
                for r in 0..each {
                    blocks.push((slot, j * each + r, at + r, 1));
                    [slot, at + r, at + each - 1].iter().zip(&mut meta).for_each(|(&x, m)| m.push(x as i32));
                }
            }
            let (nb, asked) = (toks.len(), guessing.len());
            if 4 * asked > dr.p.tok.bytes {
                return err(format!("{WHAT}: {asked} guesses of a pass, where there is room for {}", dr.p.tok.bytes / 4));
            }
            if pass > 0 {
                // (the tokens and the rows' tables are written where the pass before read its own)
                self.dev.sync()?;
            }
            let f = self.follows.as_ref().ok_or_else(|| Error("a step followed by a head with no room for it".into()))?;
            f.asked.write(0, &meta.concat())?;
            let (bs, bp, bl) = (f.asked.ptr, f.asked.ptr + 4 * nb as u64, f.asked.ptr + 8 * nb as u64);
            // (the pass's lists in one copy: its guessing rows' places, the sequences' rows among them, and their last tokens)
            let kb = self.kblock.as_ref().ok_or_else(|| Error(format!("{WHAT}: its kernels are not loaded")))?;
            let mut lists = moved_by(&guessing, &spans, kb.how);
            lists.extend(spans.iter().flat_map(|x| [x.0 as i32, x.1 as i32]));
            lists.extend(some.iter().map(|&(i, _)| seqs[i].next[seqs[i].next.len() - 1] as i32));
            let laid = kb.lay(&lists, s)?;
            let of = Chosen { spans: laid + 8 * asked as u64, last: laid + 8 * (asked + some.len()) as u64, ..Default::default() };
            let moves = if kb.how == Launched::Each || !super::moves(&guessing, nb) { 0 } else { laid };
            let parts = parts_of(self, &blocks)?;
            self.block_pass(dr, (parts, each), (guessing, moves), Some(&toks), (bs, bp, bl))?;
            if let Some(p) = pairs {
                // (the guessing rows are the pass's last now, each sequence's after those of the one before it: `logits_pass`)
                let first =
                    |(row, &(i, many)): (usize, &(usize, usize))| Guess { slot: seqs[i].slot as usize, token: token_of(&seqs[i], 0), row, nth: Some(0), many };
                let firsts: Vec<Guess> = some.iter().enumerate().map(first).collect();
                let drawn = self.lay_draws(&firsts)?;
                self.block_pairs(dr, &p, nb - asked, &spans, Chosen { drawn, ..of })?;
            } else {
                let of = |&(i, k): &(usize, usize)| {
                    (0..k).map(move |g| Guess { slot: seqs[i].slot as usize, token: token_of(&seqs[i], g), row: 0, nth: Some(g), many: 1 })
                };
                let guesses: Vec<Guess> = some.iter().flat_map(of).enumerate().map(|(row, g)| Guess { row, ..g }).collect();
                self.draw_guesses(dr, &guesses, 0)?;
            }
            self.mark("draft head: the blocks' tokens")?;
            self.dev.sync()?;
            let mut said = self.said(dr, asked)?.into_iter();
            for &(i, k) in some {
                out[i] = said.by_ref().take(k).collect();
            }
        }
        if let Some(f) = &self.follows {
            f.wait(1);
        }
        match out.iter().flatten().map(|x| x.0).find(|&t| t as usize >= dr.p.d.vocab) {
            Some(t) => err(format!("{WHAT}: a guess of token {t}, past the vocabulary of {}", dr.p.d.vocab)),
            None => Ok(out),
        }
    }

    /// The operations of the drafter `dr` on the context's `n` rows in its Hid, the pass's parts: every row's keys and values into each of its layers' windows.
    ///
    /// # Safety
    /// As `follow_blocks`; `slots` and `pos` are the rows' on the GPU.
    unsafe fn context_pass(&self, dr: &Draft, n: usize, tabled: (usize, usize), (slots, pos): (u64, u64)) -> Result<()> {
        // (a check that holds the blocks' passes to rows with their own bits: so are the context's, all in this one pass)
        #[cfg(feature = "dev")]
        let own = self.exact_pass.replace(self.exact_pass.get() || self.blocks_held.is_some());
        let run = || -> Result<()> {
            if tabled.0 > 0 {
                self.row_tables_of(slots, pos, tabled.0, 0)?;
            }
            for (i, op) in dr.p.d.context.iter().enumerate() {
                match op {
                    Op::Attn(a) => self.attn_keys(&dr.p, a, tabled, pos)?,
                    _ => self.op(&dr.p, 0, i, op, n, (pos, pos))?,
                }
            }
            Ok(())
        };
        let r = run();
        #[cfg(feature = "dev")]
        self.exact_pass.set(own);
        r?;
        self.mark("draft head: the context's keys")
    }

    /// The candidates of each of the last pass's first `rows` guessing rows with their scores; of a drafter that takes its largest logit, every token with its own.
    fn block_scores(&self, dr: &Draft, rows: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let Some(p) = front(&dr.p.d).and_then(|f| f.3) else {
            return (0..rows)
                .map(|j| {
                    let mut w = vec![0f32; dr.p.d.vocab];
                    dr.p.logits.read(j, &mut w)?;
                    Ok(w.into_iter().enumerate().map(|(t, x)| (t as u32, x)).collect())
                })
                .collect();
        };
        let kb = self.kblock.as_ref().ok_or_else(|| Error(format!("{WHAT}: its kernels are not loaded")))?;
        let (mut cand, mut scores) = (vec![0i32; rows * TOPK], vec![0f32; rows * p.pick.top]);
        kb.cand.read(0, &mut cand)?;
        kb.scores.read(0, &mut scores)?;
        let skip = left_out(kb);
        let row = |j: usize| cand[j * TOPK + skip..].iter().map(|&c| c as u32).zip(scores[j * p.pick.top..][..p.pick.top].iter().copied()).collect();
        Ok((0..rows).map(row).collect())
    }

    /// `block_scores` of the first `rows` guesses of the last pass that followed a step, for a check.
    #[cfg(feature = "dev")]
    pub(crate) fn guess_scores(&self, rows: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let dr = self.draft.as_ref().ok_or_else(|| Error("the scores of no draft head".into()))?;
        self.block_scores(dr, rows)
    }

    /// The first `k` guesses of the block drafter `dr` after `last`, the token after the cache's `self.n`: one pass of the block, its rows reading the context
    /// before them and each other (`Dyn::both`; a causal layer's in order), then its tokens' choice. With `seen`, what a check reads of them.
    pub(super) fn flash_drafts(&self, dr: &Draft, last: u32, k: usize, seen: Option<&mut Seen>) -> Result<Vec<u32>> {
        let (block, noise, first, pairs) = front(&dr.p.d).ok_or_else(|| Error("a block's guesses of a head of another form".into()))?;
        let k = k.min(block - first);
        let block = self.kblock.as_ref().map_or(block, |b| b.rows_for(&dr.p.d, k));
        let (n0, s, vocab, rows) = (self.n, self.dev.stream, dr.p.d.vocab, block - first);
        if 2 * block > self.chunk {
            return err(format!("{WHAT}: a block of {block} tokens, where a pass holds {} rows: twice the block at least", self.chunk));
        }
        let toks: Vec<u32> = std::iter::once(last).chain(std::iter::repeat_n(noise, block - 1)).collect();
        // (each row's position, then each row's last key: the block's end)
        let at: Vec<i32> = (n0..n0 + block).chain(std::iter::repeat_n(n0 + block - 1, block)).map(|x| x as i32).collect();
        self.dev.sync()?;
        self.pos.write(0, &at)?;
        self.start.set(n0);
        self.kblock.iter().for_each(|b| b.each.set(block));
        // SAFETY: live buffers of the engine, sized for a chunk, which holds the block twice; the drafter's slots are its own; the stream is synchronized below.
        unsafe {
            self.embed_block(&toks)?;
            self.both.set(true);
            let r = self.forward(&dr.p, block, (self.pos.ptr, self.pos.ptr + 4 * block as u64), rows);
            self.both.set(false);
            r?;
            let guess = |g: usize, many: usize| Guess { slot: self.seq, token: n0 + 1 + g, row: g, nth: Some(g), many };
            match pairs {
                Some(p) => {
                    let drawn = self.lay_draws(&[guess(0, rows)])?;
                    let kb = self.kblock.as_ref().ok_or_else(|| Error(format!("{WHAT}: its kernels are not loaded")))?;
                    kb.lists_read();
                    let laid = kb.lay(&[0, rows as i32, last as i32], s)?;
                    self.block_pairs(dr, &p, first, &[(0, rows)], Chosen { spans: laid, last: laid + 8, drawn, ..Default::default() })?;
                }
                None => self.draw_guesses(dr, &(0..rows).map(|g| guess(g, 1)).collect::<Vec<_>>(), 0)?,
            }
            copy_d2h_async(self.host.ptr, dr.p.tok.ptr, 4 * rows, s)?;
        }
        self.mark("draft head: the block's tokens")?;
        self.gap_end()?;
        self.dev.sync()?;
        // SAFETY: the pinned host buffer holds the block's tokens just copied (synchronized).
        let out: Vec<u32> = unsafe { std::slice::from_raw_parts(self.host.ptr as *const i32, rows) }.iter().map(|&t| t as u32).collect();
        if let Some(t) = out.iter().find(|&&t| t as usize >= vocab) {
            return err(format!("{WHAT}: a guess of token {t}, past the vocabulary of {vocab}"));
        }
        if let Some(seen) = seen {
            for j in 0..rows {
                let mut w = vec![0f32; vocab];
                dr.p.logits.read(j, &mut w)?;
                seen.logits.push(w);
            }
            if pairs.is_some() {
                seen.scores = self.block_scores(dr, rows)?;
            }
        }
        Ok(out[..k].to_vec())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::{HeadMix, Op, Slot, StreamsMix, EXACT_ROWS, VERIFY_ROWS};
    use crate::runtime::kinds::Rounding;

    /// A release's model by the dense lowering, from its config and nothing else.
    fn lowered(name: &str) -> (crate::runtime::describe::Described, super::ModelDesc) {
        let at = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/headers/{name}.json"));
        let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(at).unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
        let d = super::super::lower::dense(&kinds, Vec::new(), 1 << 17).unwrap();
        (kinds, d)
    }

    /// The three forms of a block drafter, each beside a model without recurrent states: by a chain of tokens, by a choice among pairs, and each row's largest logit.
    #[cfg(feature = "dev")]
    pub(in crate::dynamic) fn drafters() -> Vec<(String, super::ModelDesc, super::ModelDesc)> {
        let all = crate::runtime::reference::testing::Fixture::load("drafters").j;
        let of = |(name, hidden, vocab, layers): (&str, usize, usize, usize)| {
            let mut big = lowered("Muse-Glimmer-30B").1;
            (big.hidden, big.vocab) = (hidden, vocab);
            let c = crate::runtime::config::ModelConfig::from_value(&all[name]).unwrap();
            let d = crate::runtime::drafter::describe_drafter(&c, crate::runtime::drafter::Target { hidden, vocab, layers }, None).unwrap();
            let h = super::lower(&d, &big).unwrap();
            (name.to_string(), big, h)
        };
        [("a DSpark release", 2688, 131_072, 52), ("a DFlash2 release", 2048, 248_320, 40), ("a DFlash release", 2688, 131_072, 52)].map(of).to_vec()
    }

    /// The guessing rows of a pass's blocks, one sequence's after the other's whatever each asks for, and the list they are moved by: each to its own place, and with the fault planted those of the sequences to
    /// each other's.
    #[test]
    fn the_guessing_rows_of_a_pass_are_named_a_sequence_after_the_other() {
        use super::{guessing, moved_by, Launched};
        // (blocks of eight whose first row guesses nothing: seven, two and one guess)
        let (rows, spans) = guessing(8, 1, [7, 2, 1].into_iter());
        assert_eq!(rows, [1, 2, 3, 4, 5, 6, 7, 9, 10, 17]);
        assert_eq!(spans, [(0, 7), (7, 2), (9, 1)]);
        let pairs = |rows: &[usize], how| moved_by(rows, &spans, how).chunks(2).map(|x| (x[0] as usize, x[1] as usize)).collect::<Vec<_>>();
        assert_eq!(pairs(&rows, Launched::Once), rows.iter().copied().enumerate().collect::<Vec<_>>());
        assert_eq!(pairs(&rows, Launched::Beside)[..4], [(0, 9), (1, 10), (2, 17), (3, 1)]);
        // (one sequence alone has no other's; blocks whose first row guesses too)
        assert_eq!(moved_by(&[1, 2], &[(0, 2)], Launched::Beside), [0, 1, 1, 2]);
        assert_eq!(guessing(16, 0, [2, 1].into_iter()), (vec![0, 1, 16], vec![(0, 2), (2, 1)]));
    }

    /// A block that is queued behind a step ends at the place it was given room up to or before it, whichever of the step's rows are kept, and at that place where all of them are. Room for the block of a step
    /// that keeps its first row alone would be passed by every guess that is kept.
    #[test]
    fn a_block_behind_a_step_has_room_whichever_rows_are_kept() {
        let (n, each) = (40, 8);
        for rows in 1..=16 {
            // (as the kernel lays it, whose first row stands at the place after the last row kept: the step's first one and `kept` guesses)
            let end = |kept: usize| (n + kept) + 1 + each;
            let room = super::queued_from(n, rows) + each;
            assert!((0..rows).all(|kept| end(kept) <= room), "{rows} rows");
            assert_eq!((end(rows - 1), end(rows - 1) - end(0)), (room, rows - 1));
        }
    }

    /// A drafter's block of 16 is checked in one pass of 16 rows beside attentions and plain feed-forwards; beside experts, whose kernels for few rows take
    /// eight, in passes of 8. What a plan keeps for it holds its matrices at the level, and more for longer passes.
    #[test]
    fn a_block_is_checked_in_one_pass_and_planned_for() {
        let (kinds, big) = lowered("Muse-Glimmer-30B");
        let c = crate::runtime::config::ModelConfig::from_value(&crate::runtime::drafter::assistant_config()).unwrap();
        let target = crate::runtime::drafter::Target { hidden: big.hidden, vocab: kinds.desc.vocab, layers: big.layers.len() };
        let h = super::lower(&crate::runtime::drafter::describe_drafter(&c, target, None).unwrap(), &big).unwrap();
        assert_eq!((super::checked_rows(&big, &h), EXACT_ROWS), (16, 16));
        assert!(super::rides(&h) && super::super::behind::unqueued_by(&h).is_none(), "its blocks are queued behind a server's steps");
        let experts = lowered("Mellum2.1-12B-A2.5B-Instruct").1;
        assert!(experts.layers.iter().flatten().any(|op| matches!(op, Op::Moe(_))));
        assert_eq!((super::checked_rows(&experts, &h), VERIFY_ROWS), (8, 8));
        // (a head of another form)
        assert_eq!(super::checked_rows(&big, &big), 8);
        // (the release's file: 5,111,970,304 bytes of 16-bit weights)
        let at = |chunk: usize, bits: f64| super::planned(&h, 32_768, chunk, bits);
        let (four, sixteen) = (5_111_970_304 * 453 / 1600, 5_111_970_304);
        assert!((four..four + (1 << 30)).contains(&at(2048, 4.53)), "{}", at(2048, 4.53));
        assert!(at(2048, 16.0) - at(2048, 4.53) > (sixteen - four) * 99 / 100);
        assert!(at(2048, 4.53) > at(512, 4.53));
        assert_eq!(super::planned(&big, 32_768, 2048, 4.53), 0);
    }

    /// The products of a drafter's attentions joined: a layer's queries, keys and values are one matrix's, and the context's keys and values for every layer another's, whose row holds one layer's after
    /// another's: the tensors of the products that each makes by its own, the keys' and values' held twice.
    #[test]
    fn a_drafters_products_are_joined() {
        let (kinds, big) = lowered("Muse-Glimmer-30B");
        let c = crate::runtime::config::ModelConfig::from_value(&crate::runtime::drafter::assistant_config()).unwrap();
        let target = crate::runtime::drafter::Target { hidden: big.hidden, vocab: kinds.desc.vocab, layers: big.layers.len() };
        let x = crate::runtime::drafter::describe_drafter(&c, target, None).unwrap();
        let [one, each] = [true, false].map(|joined| super::lower_as(&x, &big, joined).unwrap());
        let linear = |ops: &[Op]| ops.iter().filter(|op| matches!(op, Op::Linear { .. })).count();
        let moves = |d: &super::ModelDesc| d.layers.iter().flatten().chain(&d.context).filter(|op| matches!(op, Op::Rows { .. })).count();
        let layers = each.layers.len();
        assert_eq!((one.layers.len(), linear(&one.context), linear(&each.context)), (layers, 2, 1 + layers));
        assert!(one.layers.iter().zip(&each.layers).all(|(a, b)| linear(a) + 1 == linear(b)));
        assert_eq!((moves(&one), moves(&each)), (0, 3 * layers));
        let attn = |ops: &[Op]| ops.iter().filter_map(|op| if let Op::Attn(a) = op { Some(a.clone()) } else { None }).collect::<Vec<_>>();
        let Some(Op::Linear { w, y: Slot::Proj, .. }) = one.context.iter().rfind(|op| matches!(op, Op::Linear { .. })) else { panic!("{:?}", one.context) };
        let (all, stored, mut at) = (&one.mats[*w], attn(&one.context), 0);
        assert_eq!(stored.len(), layers);
        for (l, keys) in stored.iter().enumerate() {
            let own = attn(&one.layers[l]).remove(0);
            let Some(Op::Linear { w, y: Slot::Proj, .. }) = one.layers[l].iter().find(|op| matches!(op, Op::Linear { y: Slot::Proj, .. })) else {
                panic!("layer {l}")
            };
            let (m, kv) = (&one.mats[*w], own.stride - own.k_off);
            assert_eq!((m.rows, m.members.len(), &m.members[1..]), (own.stride, 3, &all.members[2 * l..2 * l + 2]), "layer {l}");
            assert!(keys.keys_alone && !own.keys_alone && (keys.ring, keys.src) == (own.ring, own.src));
            assert_eq!((keys.k_off, keys.v_off, keys.stride), (at, own.v_off.map(|v| v - own.k_off + at), all.rows), "layer {l}");
            at += kv;
        }
        assert_eq!((at, one.width(Slot::Proj)), (all.rows, all.rows.max(attn(&one.layers[0])[0].stride)));
        assert_eq!((one.width(Slot::Qr), one.width(Slot::Kv)), (0, 0));
        // (the prepared queries and the attention's heads have their room whichever products made them)
        for s in [Slot::Qo, Slot::Att, Slot::H, Slot::O] {
            assert_eq!(one.width(s), each.width(s), "{s:?}");
        }
        assert!(one.layers.iter().flat_map(|ops| attn(ops)).all(|a| one.width(Slot::Qo) >= a.nq * a.d && one.width(Slot::Att) >= a.nq * a.dv));
    }

    /// A row that an operation writes fits its slot, of every release's config that is lowered: what does not would be written over the rows of the slot behind it, and be read as they are.
    #[test]
    fn every_slot_is_as_wide_as_what_is_written_to_it() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
        let (mut held, mut narrow) = (0, Vec::new());
        for f in std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "json")) {
            let name = f.file_stem().unwrap().to_string_lossy().into_owned();
            let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
            let Some(c) = h["config"].as_str().and_then(|c| serde_json::from_str(c).ok()) else { continue };
            let Ok(kinds) = crate::runtime::describe::describe(&c) else { continue };
            let Some(layers) = crate::runtime::config::ModelConfig::from_value(&c).ok().and_then(|c| c.layers()) else { continue };
            let Ok(d) = super::super::split::lowered_described(&kinds, layers, 4096) else { continue };
            held += 1;
            narrow.extend(d.narrow_slot().map(|why| format!("{name}: {why}")));
        }
        assert!(narrow.is_empty(), "of {held}:\n{}", narrow.join("\n"));
        assert!(held > 20, "{held}");
        // (and a slot made too narrow by hand is named)
        let mut d = lowered("Muse-Glimmer-30B").1;
        d.widths[Slot::Qo as usize] -= 1;
        assert!(d.narrow_slot().is_some_and(|why| why.contains("Qo")));
    }

    /// Which releases' blocks are cut to the guesses asked: those whose every layer reads in order, and the rows of a cut one are the first row, which guesses nothing, and one a guess. One whose rows
    /// read each other in both directions runs whole.
    #[test]
    fn a_block_in_order_has_the_rows_of_the_guesses_asked() {
        let all = crate::runtime::reference::testing::Fixture::load("drafters").j;
        let of = |name: &str, hidden: usize, vocab: usize, layers: usize| {
            let mut big = lowered("Muse-Glimmer-30B").1;
            (big.hidden, big.vocab) = (hidden, vocab);
            let c = crate::runtime::config::ModelConfig::from_value(&all[name]).unwrap();
            let d = crate::runtime::drafter::describe_drafter(&c, crate::runtime::drafter::Target { hidden, vocab, layers }, None).unwrap();
            let h = super::lower(&d, &big).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
            let (block, _, first, _) = super::front(&h).unwrap();
            // (what follows a server's sequences has its passes queued behind the steps too: `behind::unqueued_by`)
            assert!(super::rides(&h), "{name}");
            assert_eq!(super::super::behind::unqueued_by(&h), None, "{name}");
            (super::cuts(&h), (1..=block - first).map(|k| super::rows_asked(block, first, k)).collect::<Vec<_>>())
        };
        assert_eq!(of("a DSpark release", 2688, 131_072, 52), (true, vec![2, 3, 4, 5, 6, 7, 8]));
        assert_eq!(of("a DFlash2 release", 2048, 248_320, 40), (true, vec![2, 3, 4, 5, 6, 7, 8]));
        assert!(!of("a DFlash release", 2688, 131_072, 52).0);
        // (a block whose first row guesses too: one guess has two rows)
        assert_eq!((super::rows_asked(16, 0, 1), super::rows_asked(16, 0, 16)), (2, 16));
        // (the lengths a block is chosen among, by their guesses)
        assert_eq!(
            [(16, 1), (16, 0), (8, 1), (10, 2), (7, 1), (4, 1), (64, 1)].map(|(b, f)| super::lengths_of(b, f)),
            [vec![3, 7, 15], vec![4, 8, 16], vec![3, 7], vec![3, 8], vec![6], vec![3], vec![7, 15, 31, 63]]
        );
    }

    /// The taps of a model of several residual streams: the mean at the end of each target layer, before the head's mix after the last; the one row of them after the next layer's first mix, which is
    /// after that layer's n-gram embedding, and after the head's.
    #[test]
    fn a_tap_of_streams_is_their_mean_or_the_row_mixed_of_them() {
        let post = Op::StreamsPost { round: Rounding::Twice, gated: true };
        let pre = Op::StreamsPre { mix: StreamsMix::Gated { down: 0, up: 1, inject: 2 }, norm: 0, round: Rounding::Twice };
        let head = Op::StreamsHead { mix: HeadMix::Gated { down: 3, up: 4 }, norm: 1, round: Rounding::Twice };
        let ngram = Op::Linear { w: 5, x: Slot::In, y: Slot::Gu, name: "n-gram embedding" };
        let at = |mixed: bool| {
            let mut d = lowered("Muse-Glimmer-30B").1;
            d.layers = vec![vec![pre.clone(), post.clone()], vec![ngram.clone(), pre.clone(), post.clone()], vec![pre.clone(), post.clone(), head.clone()]];
            d.widths[Slot::S as usize] = 4 * d.hidden;
            super::taps(&mut d, &[0, 1, 2], mixed).unwrap();
            assert_eq!(d.width(Slot::Blk), 3 * d.hidden);
            let of = |(i, op): (usize, &Op)| if let Op::Tap { at, of: 3, mixed } = *op { Some((i, at, mixed)) } else { None };
            d.layers.iter().map(|ops| ops.iter().enumerate().filter_map(of).collect()).collect::<Vec<Vec<_>>>()
        };
        assert_eq!(at(false), [vec![(2, 0, false)], vec![(3, 1, false)], vec![(2, 2, false)]]);
        assert_eq!(at(true), [vec![], vec![(2, 0, true)], vec![(1, 1, true), (4, 2, true)]]);
    }

    /// Every release's config that a loader of the one-GPU route takes (`split::one_gpu`), a tap after each of its layers: the residual there holds what the layer's two blocks and all before
    /// them wrote, whether the layer adds its last output itself or leaves it to the next one's first operation, and nothing of a later block.
    #[test]
    fn a_tap_reads_the_residual_after_its_layer() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
        // (the releases whose layers add their last output themselves, and those whose next layer does)
        let (mut themselves, mut the_next, mut refused) = (Vec::new(), Vec::new(), std::collections::BTreeSet::new());
        for f in std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "json")) {
            let name = f.file_stem().unwrap().to_string_lossy().into_owned();
            let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
            let Some(c) = h["config"].as_str().and_then(|c| serde_json::from_str(c).ok()) else { continue };
            let Ok(kinds) = crate::runtime::describe::describe(&c) else { continue };
            let Some(layers) = crate::runtime::config::ModelConfig::from_value(&c).ok().and_then(|c| c.layers()) else { continue };
            if super::super::split::one_gpu(&kinds).is_err() {
                continue;
            }
            let Ok(mut d) = super::super::split::lowered_described(&kinds, layers, 4096) else { continue };
            // (more layers run than there are where some run again, and fewer than the config counts where it counts an attention and its feed-forward as two, as Dory's does, which runs some again too)
            assert_eq!(crate::runtime::drafter::runs_again(&kinds), d.layers.len() != layers, "{name}: {} layers run, of {layers}", d.layers.len());
            if d.layers.len() != layers {
                continue;
            }
            // (the streams' are `a_tap_of_streams_is_their_mean_or_the_row_mixed_of_them`'s)
            let blocks =
                kinds.desc.blocks.iter().filter(|b| matches!(b.body, crate::runtime::kinds::Body::Mixer(_) | crate::runtime::kinds::Body::Ffn(_))).count();
            if d.streams() > 1 || blocks % layers != 0 {
                continue;
            }
            if let Err(e) = super::taps(&mut d, &(0..layers).collect::<Vec<_>>(), true) {
                assert!(e.msg.contains("a block draft model"), "{name}: {}", e.msg);
                refused.insert(name);
                continue;
            }
            let (mut added, mut taps) = (0, 0);
            for (l, op) in d.layers.iter().enumerate().flat_map(|(l, ops)| ops.iter().map(move |op| (l, op))) {
                match op {
                    Op::NormAdd { .. } | Op::AddNorm { .. } | Op::Add { .. } | Op::GatedResidual { .. } => added += 1,
                    Op::Tap { at, of, mixed } => {
                        assert_eq!((*at, *of, *mixed, added), (taps, layers, false, blocks / layers * (taps + 1)), "{name}");
                        if *at == 0 {
                            [&mut themselves, &mut the_next][l.min(1)].push(name.clone());
                        }
                        taps += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(taps, layers, "{name}");
        }
        // (those whose layers leave no such row: a layer that adds its two blocks' outputs together, an encoder's norm after the add, and one that keeps other rows there; refused in words, before anything
        // is loaded)
        let words: Vec<&str> = refused.iter().map(String::as_str).collect();
        assert_eq!(words, ["North-Micro-Vision-Instruct", "Ripple-65B-Preview", "gemma-4-E2B-it", "gemma-4-E4B-it", "multilingual-reranker-small"]);
        assert!(!themselves.is_empty(), "no release's layer adds its last output itself: {the_next:?}");
        assert!(the_next.iter().any(|s| s == "Muse-Glimmer-30B"), "{the_next:?}, and by themselves {themselves:?}");
    }
}
