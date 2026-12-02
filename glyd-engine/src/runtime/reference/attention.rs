//! MHA, GQA and MQA attention (`kinds::Attn`): full or sliding window, optional q/k/v norms, rope (full, partial, proportional or none),
//! learned sinks, a score soft-cap, a factor on the values, an output gate (a value a channel, or one a head), and the rounding points of `kinds::AttnRounding`. Query head h reads KV head
//! h / (heads / kv_heads). One token at a time against the sequence's cache; a prompt is its tokens in order. With Ibis's indexer
//! (`IndexForm::Mean`) a query attends only to the tokens it picks (`mean_picks`); with MiniMax M3's (`IndexForm::Max`) each KV head's queries attend
//! only to the tokens of the blocks that head's index query keeps (`max_picks`). A window that keeps the prompt (`Attn::prompt_kept`) reads the sequence's
//! prompt length from its cache (`KvCache::prompt`).

use super::Libm;
use super::{act, bf16, dot, norm::norm, rope, softmax, Params};
use crate::ffi::{err, Result};
use crate::runtime::kinds::{Attn, AttnRounding, GateFrom, IndexForm, Indexer, L2Clip, Norm, Rope};

/// A sequence's keys and values in one layer, each after its norm and rope, with their positions; with an indexer, each token's indexer key (Ibis's:
/// raw; the block-max indexer's: normed and rotated at the token's position), and how near the last query's picks were to another (`ffn::margin`).
/// With the block-max indexer, where a check asks: `take`, a list a KV head of the picks of the queries to come, each query's in turn, in the place of
/// that index head's own (another engine's: the entries the head's queries attend to; an empty list, or none left: the head's own); and `picked`, a
/// list a KV head of each query's record in turn (`mla::Picked`: the entries taken, the head's own, its blocks' scores).
#[derive(Default)]
pub struct KvCache {
    pub pos: Vec<u32>,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub ikey: Vec<Vec<f32>>,
    pub margin: f32,
    pub take: Vec<std::collections::VecDeque<Vec<usize>>>,
    pub picked: Option<Vec<Vec<super::mla::Picked>>>,
    /// With a short convolution on the keys, values and output (`Attn::conv`): each one's last taps - 1 inputs a channel (`short_conv::residual_step`).
    pub kconv: Vec<f32>,
    pub vconv: Vec<f32>,
    pub oconv: Vec<f32>,
    /// How many of the sequence's first tokens are its prompt's, which an attention whose window keeps the prompt reads (`Attn::prompt_kept`; no other
    /// does): the positions before it are attended to from any later one. None: not said, the prompt has not ended, and every token is the prompt's
    /// (each attends to all before it). Whoever runs the sequence says it once the prompt's tokens are known (`RefLayer::prompt_is`).
    pub prompt: Option<u32>,
}

/// Whether the query at position `pos` attends to the key at position `key` (at or before it) under the attention's window: every key with none; the last
/// `window` positions, the query's own among them; and where the window keeps the prompt (`Attn::prompt_kept`), the keys of the sequence's prompt too
/// (`prompt` its length; None: every token so far is the prompt's).
pub fn in_window(a: &Attn, prompt: Option<u32>, pos: u32, key: u32) -> bool {
    match a.window {
        None => true,
        Some(w) => pos - key < w as u32 || (a.prompt_kept && prompt.is_none_or(|p| key < p)),
    }
}

/// A rope and its angles at a step (`rope::inv_freq_at`).
type Rot<'a> = Option<(&'a Rope, (Vec<f32>, f32))>;

/// Which of the cache entries `seen` (in order, the sequence's first token first) a query attends to with Ibis's indexer: while the complete
/// pools of `block` tokens number no more than the `top_k / block` it keeps, every one; else the pools of the best scores, each pool's key
/// the mean of its tokens' raw keys (rounded where the attention rounds), normed by `knorm` (role `index_k_norm`) and rotated at the
/// pool's first position, a pool's score sum_h relu(q_h . key) / sqrt(head_dim) with `q` the normed and rotated index queries; then the
/// tokens of the incomplete last pool (transformers' `Qwen4ExpTextQSAIndexer`). Equal scores keep the earlier pool. With the picks, how near
/// the choice was to another.
pub fn mean_picks(
    ix: &Indexer,
    knorm: &Norm,
    p: &Params,
    c: &KvCache,
    seen: &[usize],
    q: &[f32],
    rot: &Rot,
    r16: &dyn Fn(f32) -> f32,
    rope16: bool,
) -> Result<(Vec<usize>, f32)> {
    let (b, dim) = (ix.block.max(1), ix.head_dim);
    let (pools, keep) = (seen.len() / b, ix.top_k / b);
    if pools <= keep {
        return Ok((seen.to_vec(), f32::INFINITY));
    }
    if c.ikey.len() != c.pos.len() || q.len() != ix.heads * dim {
        return err(format!(
            "attention: an indexer of {} query values for {} heads of {dim}, {} keys for {} tokens",
            q.len(),
            ix.heads,
            c.ikey.len(),
            c.pos.len()
        ));
    }
    let wk = p.vec("index_k_norm")?;
    let score: Vec<f32> = (0..pools)
        .map(|j| {
            let toks = &seen[j * b..(j + 1) * b];
            let mean: Vec<f32> = (0..dim).map(|ch| r16((toks.iter().map(|&t| c.ikey[t][ch] as f64).sum::<f64>() / b as f64) as f32)).collect();
            let mut key: Vec<f32> = norm(knorm, &mean, Some(wk), None).into_iter().map(r16).collect();
            if let Some((r, (inv, af))) = rot {
                turn(r, inv, *af, &mut key, c.pos[toks[0]], r16, rope16);
            }
            (0..ix.heads).map(|h| dot(&q[h * dim..][..dim], &key).max(0.0)).sum::<f32>() / (dim as f32).sqrt()
        })
        .collect();
    let mut ord: Vec<usize> = (0..pools).collect();
    ord.sort_by(|&x, &y| score[y].total_cmp(&score[x]).then(x.cmp(&y)));
    ord.truncate(keep);
    ord.sort_unstable();
    let mut out: Vec<usize> = ord.iter().flat_map(|&j| seen[j * b..(j + 1) * b].iter().copied()).collect();
    out.extend_from_slice(&seen[pools * b..]);
    Ok((out, super::ffn::margin(&score, keep)))
}

/// Which of the cache entries `seen` (in order) each KV head's queries attend to with the block-max indexer (`IndexForm::Max`; `q` the normed and rotated
/// index queries of the token at `pos`, the cache's `ikey` each token's normed and rotated key): a token is in block position / `block`; while the blocks seen
/// number no more than the `top_k / block` kept, every head attends to every token; else index head h scores a block by the largest q_h . key among its
/// tokens seen, keeps the query's own block and the `local` - 1 before it, and fills its `top_k / block` with the best of the others (transformers'
/// `MiniMaxM3VLIndexer`: the local blocks' scores set to infinity before the top-k; SGLang's kernel adds 1e29 to them). Equal scores keep the earlier block.
/// With the picks, a list a head, how near the nearest head's choice was to another.
pub fn max_picks(ix: &Indexer, local: usize, c: &KvCache, seen: &[usize], q: &[f32], pos: u32) -> Result<(Vec<Vec<usize>>, f32)> {
    let each = max_choices(ix, local, c, seen, q, pos)?;
    let margin = each.iter().fold(f32::INFINITY, |m, p| m.min(p.gap));
    Ok((each.into_iter().map(|p| p.own).collect(), margin))
}

/// `max_picks`, each index head's choice as a record (`mla::Picked`): the entries it keeps (`own`, and `picks` the same), how near its choice was to another
/// (`gap`: among the blocks kept by their scores; infinite where every block is kept), and, where the sequence's entries are its positions from 0 on (a
/// block's tokens are then entries j block .. (j + 1) block), each whole block's score (a block kept whatever it scores: its own score all the same), so
/// that another choice of whole blocks is judged by them (`Picked::margin_between`); the query's own block, where it is not whole yet, is no pool of the
/// record and is in every choice.
pub fn max_choices(ix: &Indexer, local: usize, c: &KvCache, seen: &[usize], q: &[f32], pos: u32) -> Result<Vec<super::mla::Picked>> {
    use super::mla::Picked;
    let (b, dim) = (ix.block.max(1), ix.head_dim);
    let keep = ix.top_k / b;
    if c.ikey.len() != c.pos.len() || q.len() != ix.heads * dim || local > keep {
        return err(format!(
            "attention: a block-max indexer of {} query values for {} heads of {dim}, {} keys for {} tokens, {local} local blocks in the {keep} kept",
            q.len(),
            ix.heads,
            c.ikey.len(),
            c.pos.len()
        ));
    }
    let block_of = |t: usize| c.pos[t] as usize / b;
    let mut blocks: Vec<usize> = seen.iter().map(|&t| block_of(t)).collect();
    blocks.sort_unstable();
    blocks.dedup();
    if blocks.len() <= keep {
        return Ok(vec![Picked { picks: seen.to_vec(), own: seen.to_vec(), gap: f32::INFINITY, score: Vec::new(), block: b }; ix.heads]);
    }
    let own = pos as usize / b;
    let forced = |j: usize| j <= own && own - j < local;
    // (the whole blocks, where an entry is its position: blocks 0 .. (pos + 1) / block, each of `block` entries)
    let whole = if seen.iter().enumerate().all(|(i, &t)| t == i && c.pos[t] as usize == i) { (pos as usize + 1) / b } else { 0 };
    let mut out = Vec::with_capacity(ix.heads);
    for qh in q.chunks(dim) {
        let score: Vec<f32> =
            blocks.iter().map(|&j| seen.iter().filter(|&&t| block_of(t) == j).map(|&t| dot(qh, &c.ikey[t])).fold(f32::NEG_INFINITY, f32::max)).collect();
        let mut ord: Vec<usize> = (0..blocks.len()).collect();
        ord.sort_by(|&x, &y| forced(blocks[y]).cmp(&forced(blocks[x])).then(score[y].total_cmp(&score[x])).then(x.cmp(&y)));
        let kept: Vec<usize> = ord[..keep].iter().map(|&i| blocks[i]).collect();
        // (how near: among the blocks that are kept by their scores)
        let free: Vec<f32> = (0..blocks.len()).filter(|&i| !forced(blocks[i])).map(|i| score[i]).collect();
        let gap = super::ffn::margin(&free, keep - (blocks.len() - free.len()));
        let picks: Vec<usize> = seen.iter().copied().filter(|&t| kept.contains(&block_of(t))).collect();
        // (a block kept whatever it scores is above every other in a judge's eyes: a choice without it is no near tie)
        let judged = (0..whole).map(|j| if forced(j) { f32::INFINITY } else { score[j] }).collect();
        out.push(Picked { picks: picks.clone(), own: picks, gap, score: judged, block: b });
    }
    Ok(out)
}

/// The rope on `x` at `pos`: in bf16 arithmetic where `rope16`, else in f32 then rounded by `r16`.
fn turn(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: u32, r16: &dyn Fn(f32) -> f32, rope16: bool) {
    if rope16 {
        rope::apply_bf16(r, inv, af, x, pos);
    } else {
        rope::apply(r, inv, af, x, pos);
        x.iter_mut().for_each(|h| *h = r16(*h));
    }
}

/// One token's attention output (before nothing: `o` is applied) for the normed input `h` at `pos`; its key and value join the cache.
pub fn step(a: &Attn, p: &Params, c: &mut KvCache, h: &[f32], pos: u32) -> Result<Vec<f32>> {
    step_with(a, p, c, None, h, pos)
}

/// `step`, and for an attention that shares another block's keys and values (`Attn::kv_from`) its queries over that block's cache `store`
/// (the entries at positions up to `pos`, in its window); such an attention adds nothing to a cache.
pub fn step_with(a: &Attn, p: &Params, c: &mut KvCache, store: Option<&KvCache>, h: &[f32], pos: u32) -> Result<Vec<f32>> {
    step_valued(a, p, c, store, h, None, pos)
}

/// The input of the values' product of an attention with a value residual (`Attn::v_res`): the blend x0 + s (h - x0) of the block's normed input `h`
/// and the model's value source `x0`, s the sigmoid of the layer's number `lambda`. `round`: s rounded to bf16 and each blended value once (a bf16
/// weight, the blend computed in f32 and rounded, as the executor's is).
pub fn value_input(h: &[f32], x0: &[f32], lambda: f32, round: bool) -> Vec<f32> {
    let r = |v: f32| if round { bf16(v) } else { v };
    let s = r(super::sigmoid(lambda));
    h.iter().zip(x0).map(|(&h, &x)| r(x + s * (h - x))).collect()
}

/// `step_with`, with the token's value source `x0` (the model's: its embedding as the first block's norm reads it) where the attention has a value
/// residual (`Attn::v_res`), which reads it and nothing else does.
pub fn step_valued(a: &Attn, p: &Params, c: &mut KvCache, store: Option<&KvCache>, h: &[f32], x0: Option<&[f32]>, pos: u32) -> Result<Vec<f32>> {
    let (nh, nk, hd, vd) = (a.heads, a.kv_heads, a.head_dim, a.v_head_dim);
    if a.v_res && (a.k_eq_v || store.is_some() || x0.is_none_or(|x| x.len() != h.len())) {
        return err(format!(
            "attention: a value residual with a value source of {:?} values for an input of {}, the keys as the values {} or another block's values {}: it \
             blends the input of a values' product of its own with the model's value source (`RefModel::body`)",
            x0.map(<[f32]>::len),
            h.len(),
            a.k_eq_v,
            store.is_some()
        ));
    }
    if a.kv_from.is_some() != store.is_some() || (store.is_some() && a.indexer.is_some()) {
        return err(format!("attention: keys and values from block {:?}, a cache of its own {}", a.kv_from, store.is_none()));
    }
    if nh % nk != 0 || (a.k_eq_v && vd != hd) {
        return err(format!("attention: {nh} heads over {nk} KV heads, head dims {hd} and {vd}"));
    }
    // (a bf16 engine's activation: rounded where the kind names its rounding points, as it is otherwise; the variants' other points below)
    use AttnRounding::*;
    let r16 = |v: f32| if a.rounding == F32 { v } else { bf16(v) };
    let (rope16, score16, probs16, prescale) =
        (matches!(a.rounding, Eager | Sdpa), a.rounding == Eager, matches!(a.rounding, Flash | Eager), a.rounding == Sdpa);
    // (keys and values of inputs of their own, Inkling 2's full layers: `h` is the queries', the keys' and the values' normed inputs side by side)
    let (h, hk, hv) = match a.kv_in {
        true if h.len() % 3 == 0 && store.is_none() && !a.v_res && !a.k_eq_v => {
            let w = h.len() / 3;
            (&h[..w], &h[w..2 * w], &h[2 * w..])
        }
        true => return err(format!("attention: keys and values of inputs of their own from {} values, a store or a value residual", h.len())),
        false => (h, h, h),
    };
    if a.kv_dyn && (a.conv.is_none() || store.is_some()) {
        return err("attention: dynamic convolutions on the keys and values with no convolution of its own, or another block's keys and values");
    }
    if a.clip.is_some() && (a.q_norm.is_some() || a.k_norm.is_some() || a.rope.is_some()) {
        return err("attention: queries and keys clipped to an L2 length beside a q or k norm or a rotary, which the clip takes the place of");
    }
    let prod_of = |role: &str, x: &[f32]| -> Result<Vec<f32>> { Ok(p.prod(role, x)?.into_iter().map(r16).collect()) };
    let prod = |role: &str| prod_of(role, h);
    let raw_q = prod("q")?;
    if a.indexer.as_ref().is_some_and(|ix| ix.rope_style.is_some()) {
        return err("attention: its indexer turns as the attention does: a pairing of its own is a latent attention's indexer's");
    }
    if a.gate.is_some_and(|g| g.from == GateFrom::Latent) {
        return err("attention: an output gate from the query latent, where the queries are one product of the block's input (no latent)");
    }
    let in_q = a.gate.is_some_and(|g| g.from == GateFrom::InQuery);
    let (mut q, gate) = if in_q {
        let (mut q, mut g) = (Vec::with_capacity(nh * hd), Vec::with_capacity(nh * hd));
        for ch in raw_q.chunks(2 * hd) {
            q.extend_from_slice(&ch[..hd]);
            g.extend_from_slice(&ch[hd..]);
        }
        (q, Some(g))
    } else {
        let g = match a.gate {
            // (a bias a head beside the product, `GateFrom::OwnBias`: each of the head's values plus it, rounded as the product is)
            Some(g) if g.from == GateFrom::OwnBias => {
                let (mut gv, bias) = (prod("g")?, p.vec("g_head_bias")?);
                if bias.len() != nh || gv.len() != nh * vd {
                    return err(format!("attention: an output gate of {} values with a bias of {} for {nh} heads of {vd}", gv.len(), bias.len()));
                }
                gv.chunks_mut(vd).zip(bias).for_each(|(head, &b)| head.iter_mut().for_each(|z| *z = r16(*z + b)));
                Some(gv)
            }
            Some(_) => Some(prod("g")?),
            None => None,
        };
        (raw_q, g)
    };
    // (the gate's values scaled a channel before the activation, Dory's: (g_scale f)^2 in fp32, rounded where the product is)
    let gate = match (a.gate_scale, gate) {
        (Some(f), Some(mut gv)) if a.gate.is_some_and(|g| g.from == GateFrom::Own) => {
            let sc = p.vec("g_scale")?;
            if sc.len() != gv.len() {
                return err(format!("attention: a gate's scale of {} values for a gate of {}", sc.len(), gv.len()));
            }
            gv.iter_mut().zip(sc).for_each(|(z, &c)| {
                let k = c * f;
                *z = r16(*z * (k * k))
            });
            Some(gv)
        }
        (Some(_), _) => {
            return err(format!(
                "attention: a gate's scale a channel on a gate of {:?}, where it scales a gate of a value a channel of its own product",
                a.gate
            ))
        }
        (None, g) => g,
    };
    // (a gate of one value a head: `g` is [heads, hidden])
    let per_head = a.gate.is_some_and(|g| g.from == GateFrom::Head);
    if let Some(g) = gate.as_ref().filter(|g| g.len() != if per_head { nh } else { nh * vd }) {
        return err(format!("attention: an output gate of {} values for {nh} heads of {vd} ({:?})", g.len(), a.gate.map(|g| g.from)));
    }
    let raw_k = if store.is_some() { vec![0.0; nk * hd] } else { prod_of("k", hk)? };
    let mut v = match x0.filter(|_| a.v_res) {
        // (the value residual: the values' product of the blend of the block's input and the value source)
        Some(x0) => p.prod("v", &value_input(h, x0, p.vec("v_res")?[0], a.rounding != F32))?.into_iter().map(r16).collect(),
        None if a.k_eq_v || store.is_some() => raw_k.clone(),
        None => prod_of("v", hv)?,
    };
    let mut k = raw_k;
    if q.len() != nh * hd || k.len() != nk * hd || v.len() != nk * vd {
        return err(format!("attention: products of {}, {} and {} values for {nh} x {hd}, {nk} x {hd}, {nk} x {vd}", q.len(), k.len(), v.len()));
    }
    // (a short convolution with its residual on the keys and on the values, Inkling's: each after its product, before the keys' norm, in f32 over the
    // sequence's last inputs, rounded where the attention rounds)
    if let Some(cv) = &a.conv {
        if store.is_some() || a.k_eq_v || a.v_res {
            return err("attention: a short convolution on keys and values of their own products (not another block's, the keys', or a value residual's)");
        }
        if a.kv_dyn {
            // (Inkling 2's full layers: each token's own taps, a product of the keys' (the values') input, beside the static ones; f32, then rounded)
            let (dk, dv) = (prod_of("k_dconv_proj", hk)?, prod_of("v_dconv_proj", hv)?);
            k = super::short_conv::dynamic_step(cv, p.vec("k_dconv")?, &dk, nk, &mut c.kconv, &k)?.into_iter().map(r16).collect();
            v = super::short_conv::dynamic_step(cv, p.vec("v_dconv")?, &dv, nk, &mut c.vconv, &v)?.into_iter().map(r16).collect();
        } else {
            k = super::short_conv::residual_step(cv, p.vec("k_conv")?, &mut c.kconv, &k)?.into_iter().map(r16).collect();
            v = super::short_conv::residual_step(cv, p.vec("v_conv")?, &mut c.vconv, &v)?.into_iter().map(r16).collect();
        }
    }
    // (relative-position logits, Inkling's: the token's own product of the block's input, `dim` values a head, rounded as a product is; the bank by distance.
    // Inkling 2's: each head's states times their scale and clipped to an L2 length, in f32, then rounded as the product is)
    let rel = match &a.rel {
        Some(r) => {
            let (mut s, table) = (prod("rel")?, p.vec("rel_table")?);
            if let Some(cl) = &a.clip {
                let sc = p.vec("rel_scale")?;
                if sc.len() != s.len() {
                    return err(format!("attention: a relative states' scale of {} values for {} states", sc.len(), s.len()));
                }
                for (head, w) in s.chunks_mut(r.dim.max(1)).zip(sc.chunks(r.dim.max(1))) {
                    head.iter_mut().zip(w).for_each(|(x, &w)| *x *= w);
                    L2Clip::clip(head, cl.rel);
                    head.iter_mut().for_each(|x| *x = r16(*x));
                }
            }
            if s.len() != nh * r.dim || table.len() != r.dim * r.extent {
                return err(format!(
                    "attention: relative logits of {} values and a bank of {} for {nh} heads of {} over {} distances",
                    s.len(),
                    table.len(),
                    r.dim,
                    r.extent
                ));
            }
            Some((r, s, table))
        }
        None => None,
    };
    let rot = a.rope.as_ref().map(|r| (r, rope::inv_freq_at(r, pos + 1)));
    let prep = |x: &mut [f32], n: &Option<crate::runtime::kinds::Norm>, role: &str, d: usize, rotate: bool, by: f32| {
        for head in x.chunks_mut(d) {
            if let Some(n) = n {
                let y = norm(n, head, p.opt(role), None);
                head.iter_mut().zip(y).for_each(|(h, y)| *h = r16(y));
            }
            // (SDPA: the queries times the scale before the rope, rounded)
            if by != 1.0 {
                head.iter_mut().for_each(|h| *h = r16(*h * by));
            }
            if let (true, Some((r, (inv, af)))) = (rotate, &rot) {
                // (eager and SDPA: the rope in bf16 arithmetic; else in f32, then rounded once)
                if rope16 {
                    rope::apply_bf16(r, inv, *af, head, pos);
                } else {
                    rope::apply(r, inv, *af, head, pos);
                    head.iter_mut().for_each(|h| *h = r16(*h));
                }
            }
        }
    };
    let scale = if prescale { 1.0 } else { a.scale };
    prep(&mut q, &a.q_norm, "q_norm", hd, true, if prescale { a.scale } else { 1.0 });
    // (Inkling 2's clips: each query head times its scale, then clipped to an L2 length, in f32, rounded where the attention rounds; the keys below)
    if let Some(cl) = &a.clip {
        let sc = p.vec("q_scale")?;
        if sc.len() != q.len() {
            return err(format!("attention: a query scale of {} values for {} query values", sc.len(), q.len()));
        }
        for (head, w) in q.chunks_mut(hd).zip(sc.chunks(hd)) {
            head.iter_mut().zip(w).for_each(|(x, &w)| *x *= w);
            L2Clip::clip(head, cl.qk);
            head.iter_mut().for_each(|x| *x = r16(*x));
        }
    }
    // (the queries' scale by position, after their norm and rotary: (1 + (pos + 1) / base)^power as the release computes it, exp(power log1p(.)) in f32)
    if let Some((base, power)) = a.q_pos_scale {
        let f = (power * ((pos + 1) as f32 / base).lln_1p()).lexp();
        q.iter_mut().for_each(|x| *x = r16(*x * f));
    }
    // (the log-scaled temperature, Inkling's: tau = 1 + alpha ln(max(1, (pos + 1) / floor)) in f32, on the normed queries, rounded where the attention rounds,
    // and on the relative bias below)
    let tau = a.log_scale.map(|(alpha, floor)| 1.0 + alpha * ((pos + 1) as f32 / floor).max(1.0).lln());
    if let Some(t) = tau {
        q.iter_mut().for_each(|x| *x = r16(*x * t));
    }
    // (the queries scaled a channel after their norm and rotary, nGPT's `sqk`: (q_chan f)^2 in fp32, the product rounded where the attention rounds)
    if let Some(f) = a.q_chan {
        let sc = p.vec("q_chan")?;
        if sc.len() != q.len() {
            return err(format!("attention: a query scale of {} values for {} query values", sc.len(), q.len()));
        }
        q.iter_mut().zip(sc).for_each(|(x, &c)| {
            let k = c * f;
            *x = r16(*x * (k * k))
        });
    }
    if store.is_none() {
        prep(&mut k, &a.k_norm, "k_norm", hd, true, 1.0);
        if let Some(cl) = &a.clip {
            for head in k.chunks_mut(hd) {
                L2Clip::clip(head, cl.qk);
                head.iter_mut().for_each(|x| *x = r16(*x));
            }
        }
        prep(&mut v, &a.v_norm, "v_norm", vd, false, 1.0);
        // (the values' factor, on the values the cache holds)
        if a.v_scale != 1.0 {
            v.iter_mut().for_each(|x| *x = r16(*x * a.v_scale));
        }
    }
    // (the block-max indexer's queries and this token's key, each from its own product, normed and rotated at this token's position; a choice a KV head)
    let imax = match &a.indexer {
        Some(ix @ Indexer { form: IndexForm::Max { norm: inorm, local }, .. }) => {
            let dim = ix.head_dim;
            let (mut q, mut key) = (prod("index_q")?, prod("index_k")?);
            if ix.heads != nk || q.len() != nk * dim || key.len() != dim {
                return err(format!(
                    "attention: a block-max indexer of {} heads ({} query values, {} key values of {dim}) for {nk} KV heads: an index head a KV head, one key",
                    ix.heads,
                    q.len(),
                    key.len()
                ));
            }
            for (x, role) in [(&mut q, "index_q_norm"), (&mut key, "index_k_norm")] {
                let w = p.vec(role)?;
                for head in x.chunks_mut(dim) {
                    let y = norm(inorm, head, Some(w), None);
                    head.iter_mut().zip(y).for_each(|(h, y)| *h = r16(y));
                    if let Some((r, (inv, af))) = &rot {
                        turn(r, inv, *af, head, pos, &r16, rope16);
                    }
                }
            }
            // (the index query and key as every reader of the release holds them, bf16, whatever the attention's own rounding: the score is their
            // product summed in f32, as the kernel's)
            q.iter_mut().chain(key.iter_mut()).for_each(|x| *x = super::bf16(*x));
            c.ikey.push(key);
            Some((ix, *local, q))
        }
        _ => None,
    };
    // (the indexer's queries, normed and rotated as the attention's, and this token's raw key, from one product)
    let iq = match &a.indexer {
        None => None,
        Some(_) if imax.is_some() => None,
        Some(ix) => {
            let IndexForm::Mean { norm: inorm } = ix.form else {
                return err(
                    "attention: an indexer of the gated form is a latent or compressed attention's; on GQA the reference has Ibis's and the block-max one",
                );
            };
            let qk = prod("index_qk")?;
            let dim = ix.head_dim;
            if qk.len() != (ix.heads + 1) * dim {
                return err(format!("attention: an index product of {} values for {} queries and a key of {dim}", qk.len(), ix.heads));
            }
            let mut q = qk[..ix.heads * dim].to_vec();
            for head in q.chunks_mut(dim) {
                let y = norm(&inorm, head, Some(p.vec("index_q_norm")?), None);
                head.iter_mut().zip(y).for_each(|(h, y)| *h = r16(y));
                if let Some((r, (inv, af))) = &rot {
                    turn(r, inv, *af, head, pos, &r16, rope16);
                }
            }
            c.ikey.push(qk[ix.heads * dim..].to_vec());
            Some((ix, inorm, q))
        }
    };
    if store.is_none() {
        c.pos.push(pos);
        c.k.push(k);
        c.v.push(v);
    }
    // (a check's picks for this query, a list a KV head, in the place of the block-max indexer's own)
    let given: Vec<Option<Vec<usize>>> = match &imax {
        Some(_) => (0..nk).map(|h| c.take.get_mut(h).and_then(|t| t.pop_front()).filter(|t| !t.is_empty())).collect(),
        None => Vec::new(),
    };
    let src: &KvCache = match store {
        Some(st) => st,
        None => &*c,
    };
    if a.prompt_kept && (a.window.is_none() || store.is_some() || a.indexer.is_some()) {
        return err(format!(
            "attention: a window that keeps the prompt with a window of {:?}, another block's keys and values {}, an indexer {}: it is a window's option, over \
             keys of its own that no indexer picks among",
            a.window,
            store.is_some(),
            a.indexer.is_some()
        ));
    }
    let seen: Vec<usize> = (0..src.pos.len()).filter(|&j| src.pos[j] <= pos && in_window(a, src.prompt, pos, src.pos[j])).collect();
    // (the tokens attended to: one list for every head, or with the block-max indexer a list a KV head)
    let mut records = None;
    let (picked, margin) = match (iq, imax) {
        (Some((ix, inorm, q)), _) => {
            let (seen, margin) = mean_picks(ix, &inorm, p, src, &seen, &q, &rot, &r16, rope16)?;
            (vec![seen], margin)
        }
        (None, Some((ix, local, q))) => {
            let mut each = max_choices(ix, local, src, &seen, &q, pos)?;
            for (h, (rec, t)) in each.iter_mut().zip(given).enumerate() {
                if let Some(t) = t {
                    if t.iter().any(|j| !seen.contains(j)) || t.windows(2).any(|w| w[0] >= w[1]) {
                        return err(format!("attention: picks {t:?} given for KV head {h} at position {pos}: entries the query sees, in order"));
                    }
                    rec.picks = t;
                }
            }
            let out = (each.iter().map(|r| r.picks.clone()).collect(), each.iter().fold(f32::INFINITY, |m, r| m.min(r.gap)));
            records = Some(each);
            out
        }
        (None, None) => (vec![seen], f32::INFINITY),
    };
    // (a learned logit a head, or Inkling 2's: each token's own product of the queries' input, rounded as a product is)
    let own_sinks = if a.token_sinks { Some(prod("sink_proj")?) } else { None };
    if own_sinks.as_ref().is_some_and(|z| z.len() != nh) || (a.token_sinks && a.sinks) {
        return err(format!("attention: a sink a token of {:?} values for {nh} heads, beside a learned one {}", own_sinks.as_ref().map(Vec::len), a.sinks));
    }
    let sinks = if a.sinks { Some(p.vec("sinks")?) } else { own_sinks.as_deref() };
    // (eager: the score the bf16 of the product, then of its scale, then of the cap)
    let r_score = |v: f32| if score16 { bf16(v) } else { v };
    let r_prob = |v: f32| if probs16 { bf16(v) } else { v };
    let mut out = Vec::with_capacity(nh * vd);
    for head in 0..nh {
        let kv = head / (nh / nk);
        let seen = &picked[if picked.len() == 1 { 0 } else { kv }];
        let qh = &q[head * hd..][..hd];
        let mut s: Vec<f32> = seen
            .iter()
            .map(|&j| {
                let x = r_score(r_score(dot(qh, &src.k[j][kv * hd..][..hd])) * scale);
                let x = match a.softcap {
                    Some(cap) => r_score(cap * (x / cap).ltanh()),
                    None => x,
                };
                // (the relative bias of the key's distance, in f32, times the temperature where there is one)
                match &rel {
                    Some((r, sv, table)) => {
                        let dist = (pos - src.pos[j]) as usize;
                        let b = match dist < r.extent {
                            true => (0..r.dim).map(|i| sv[head * r.dim + i] * table[i * r.extent + dist]).sum::<f32>(),
                            false => 0.0,
                        };
                        x + b * tau.unwrap_or(1.0)
                    }
                    None => x,
                }
            })
            .collect();
        if let Some(sk) = sinks {
            s.push(sk[head]);
        }
        softmax(&mut s);
        let mut o = vec![0f64; vd];
        for (&j, &pj) in seen.iter().zip(&s) {
            for (ov, &vv) in o.iter_mut().zip(&src.v[j][kv * vd..][..vd]) {
                *ov += r_prob(pj) as f64 * vv as f64;
            }
        }
        let mut o: Vec<f32> = o.into_iter().map(|v| r16(v as f32)).collect();
        if let (Some(g), Some(gv)) = (a.gate, &gate) {
            if let Some(n) = g.norm {
                o = norm(&n, &o, None, None).into_iter().map(r16).collect();
            }
            // (SDPA: the gate's activation rounded too)
            let ga = |z: f32| if prescale { r16(act(g.act, z)) } else { act(g.act, z) };
            if per_head {
                // (the head's one gate on each of its channels)
                let z = ga(gv[head]);
                o.iter_mut().for_each(|x| *x = r16(*x * z));
            } else {
                o.iter_mut().zip(&gv[head * vd..][..vd]).for_each(|(x, &z)| *x = r16(*x * ga(z)));
            }
        }
        out.extend(o);
    }
    // (the whole output normed before its product, every head's after the gate: Dory's)
    if let Some(n) = &a.o_norm {
        out = norm(n, &out, None, None).into_iter().map(r16).collect();
    }
    c.margin = margin;
    // (each KV head's record of this query, where a check reads them)
    if let (Some(each), Some(kept)) = (records, c.picked.as_mut()) {
        kept.resize_with(each.len().max(kept.len()), Vec::new);
        kept.iter_mut().zip(each).for_each(|(k, r)| k.push(r));
    }
    let o = p.prod("o", &out)?;
    // (the output's short convolution with its residual, Inkling's `attn_sconv`: the product rounded as the attention's products are, then the convolution)
    match &a.conv {
        Some(cv) => Ok(super::short_conv::residual_step(cv, p.vec("o_conv")?, &mut c.oconv, &o.into_iter().map(r16).collect::<Vec<_>>())?
            .into_iter()
            .map(r16)
            .collect()),
        None => Ok(o),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::kinds::{OutGate, Rope};
    use crate::runtime::reference::bf16;
    use crate::runtime::reference::testing::{fill, rel};

    /// An attention of `nh` heads over `nk` KV heads of `hd` with roles from the generator (q/k norms with weights, a weightless v norm).
    fn layer(nh: usize, nk: usize, hd: usize, hidden: usize) -> (Attn, Params) {
        let a = Attn {
            heads: nh,
            kv_heads: nk,
            head_dim: hd,
            v_head_dim: hd,
            window: None,
            sinks: false,
            rope: Some(Rope::plain(1e4, hd)),
            q_norm: Some(Norm::rms(1e-6)),
            k_norm: Some(Norm::rms(1e-6)),
            v_norm: Some(Norm::rms_bare(1e-6)),
            gate: None,
            softcap: None,
            bias: false,
            scale: (hd as f32).lpowf(-0.5),
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::F32,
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
        };
        let mut p = Params::new();
        let bfv = |v: Vec<f32>| v.into_iter().map(bf16).collect::<Vec<_>>();
        for (role, rows, cols) in [("q", nh * hd, hidden), ("k", nk * hd, hidden), ("v", nk * hd, hidden), ("o", hidden, nh * hd)] {
            p.put(role, &[rows, cols], bfv(fill(&format!("attn.{role}"), rows * cols, -0.1, 0.1)));
        }
        p.put("q_norm", &[hd], bfv(fill("attn.q_norm", hd, 0.5, 1.5)));
        p.put("k_norm", &[hd], bfv(fill("attn.k_norm", hd, 0.5, 1.5)));
        (a, p)
    }

    fn run(a: &Attn, p: &Params, hidden: usize, tokens: usize) -> Vec<f32> {
        let mut c = KvCache::default();
        let x = fill("attn.input", tokens * hidden, -1.0, 1.0);
        (0..tokens).flat_map(|t| step(a, p, &mut c, &x[t * hidden..][..hidden], t as u32).unwrap()).collect()
    }

    /// A window that keeps the prompt, by hand: eight tokens, the first three the prompt's, a window of two. The keys each row attends to are the list
    /// written out here (a prompt's row: every token up to its own; a written row: the prompt, then its last two positions, its own among them; rows 5,
    /// 6 and 7 have masked keys between), and each row's output is, bit for bit, the attention over the whole context on a cache that holds those keys
    /// alone. So the prompt's rows are the plain attention's; so are the rows written while fewer than the window's tokens are (rows 3 and 4); and
    /// until the prompt's length is said every row is. The plain window, which forgets the prompt, is another function from row 2 on. At each rounding.
    /// With no window, beside another block's keys and values or beside an indexer the option is refused.
    #[test]
    fn a_window_that_keeps_the_prompt_by_hand() {
        let (nh, nk, hd, hidden, tokens, prompt, window) = (4, 2, 8, 16, 8usize, 3u32, 2usize);
        let kept: [&[usize]; 8] = [&[0], &[0, 1], &[0, 1, 2], &[0, 1, 2, 3], &[0, 1, 2, 3, 4], &[0, 1, 2, 4, 5], &[0, 1, 2, 5, 6], &[0, 1, 2, 6, 7]];
        for rounding in [AttnRounding::F32, AttnRounding::Flash] {
            let (whole, p) = layer(nh, nk, hd, hidden);
            let whole = Attn { rounding, ..whole };
            let a = Attn { window: Some(window), prompt_kept: true, ..whole.clone() };
            let x = fill("attn.input", tokens * hidden, -1.0, 1.0);
            let row = |t: usize| &x[t * hidden..][..hidden];
            // (the rule itself, key by key)
            for (t, keys) in kept.iter().enumerate() {
                let got: Vec<usize> = (0..=t).filter(|&j| in_window(&a, Some(prompt), t as u32, j as u32)).collect();
                assert_eq!(got, *keys, "row {t}");
                assert!((0..=t).all(|j| in_window(&a, None, t as u32, j as u32)), "row {t}, the prompt not ended");
            }
            // (the whole context's rows, and every token's key and value as a cache holds them)
            let mut all = KvCache::default();
            let plain: Vec<Vec<f32>> = (0..tokens).map(|t| step(&whole, &p, &mut all, row(t), t as u32).unwrap()).collect();
            // (each row on a cache of the keys the list gives it, its own pushed by the step)
            let by_hand = |t: usize| {
                let mut c = KvCache::default();
                for &j in kept[t].iter().filter(|&&j| j != t) {
                    (c.pos.push(all.pos[j]), c.k.push(all.k[j].clone()), c.v.push(all.v[j].clone()));
                }
                step(&whole, &p, &mut c, row(t), t as u32).unwrap()
            };
            let mut c = KvCache { prompt: Some(prompt), ..KvCache::default() };
            let got: Vec<Vec<f32>> = (0..tokens).map(|t| step(&a, &p, &mut c, row(t), t as u32).unwrap()).collect();
            for t in 0..tokens {
                assert_eq!(got[t], by_hand(t), "{rounding:?}, row {t}");
                assert_eq!(got[t] == plain[t], t < prompt as usize + window, "{rounding:?}, row {t} against the whole context");
            }
            // (every key is cached, the masked ones too: a later row of a longer window would read them)
            assert_eq!((c.pos.len(), &c.k, &c.v), (tokens, &all.k, &all.v));
            // (the prompt not ended: the whole context, at every row)
            let mut open = KvCache::default();
            assert!((0..tokens).all(|t| step(&a, &p, &mut open, row(t), t as u32).unwrap() == plain[t]), "{rounding:?}");
            // (said after its tokens ran, as a prompt run a token at a time says it: the rows after read it)
            let mut late = KvCache::default();
            for t in 0..tokens {
                if t == prompt as usize {
                    late.prompt = Some(prompt);
                }
                assert_eq!(step(&a, &p, &mut late, row(t), t as u32).unwrap(), got[t], "{rounding:?}, row {t}");
            }
            // (the plain window forgets the prompt: its rows 0 and 1 see what the option's do, and from row 2 on it is another function)
            let forgets = Attn { prompt_kept: false, ..a.clone() };
            let mut cw = KvCache { prompt: Some(prompt), ..KvCache::default() };
            let slid: Vec<Vec<f32>> = (0..tokens).map(|t| step(&forgets, &p, &mut cw, row(t), t as u32).unwrap()).collect();
            assert!((0..tokens).all(|t| (slid[t] == got[t]) == (t < window)), "{rounding:?}");
        }
        // (what it is not)
        let (whole, p) = layer(nh, nk, hd, hidden);
        let x = fill("attn.input", hidden, -1.0, 1.0);
        let no_window = Attn { prompt_kept: true, ..whole.clone() };
        let e = step(&no_window, &p, &mut KvCache::default(), &x, 0).unwrap_err();
        assert!(e.msg.contains("a window that keeps the prompt") && e.msg.contains("a window of None"), "{}", e.msg);
        let shares = Attn { window: Some(window), prompt_kept: true, kv_from: Some(0), ..whole.clone() };
        let e = step_with(&shares, &p, &mut KvCache::default(), Some(&KvCache::default()), &x, 0).unwrap_err();
        assert!(e.msg.contains("another block's keys and values true"), "{}", e.msg);
        // (its description says the option only where it is set)
        assert!(format!("{:?}", Attn { window: Some(window), prompt_kept: true, ..whole.clone() }).ends_with("prompt_kept: true }"));
        assert!(!format!("{whole:?}").contains("prompt_kept"));
    }

    /// A value residual by hand. The first token attends to itself alone, so each head's output is its key-value head's values: the output is `o` of
    /// the values' product of x0 + s (h - x0), s the sigmoid of the layer's number, repeated a query head. A number far above 0 leaves the block's input
    /// (the attention without the residual), one far below it the value source alone, whatever the input. Rounded, s and the blend are bf16's. The
    /// queries, the keys and the later tokens' scores read the input as they did: a second token's output moves with the first's value source only
    /// through the values it cached. Without its source, or beside another block's values, it is refused.
    #[test]
    fn a_value_residual_by_hand() {
        let (nh, nk, hd, hidden) = (4, 2, 8, 16);
        let (plain, mut p) = layer(nh, nk, hd, hidden);
        let plain = Attn { v_norm: None, ..plain };
        let a = Attn { v_res: true, ..plain.clone() };
        let (h, x0) = (fill("vres.h", 2 * hidden, -1.0, 1.0), fill("vres.x0", 2 * hidden, -2.0, 2.0));
        let first = |a: &Attn, p: &Params, x0: Option<&[f32]>| step_valued(a, p, &mut KvCache::default(), None, &h[..hidden], x0, 0).unwrap();
        for lambda in [-0.7f32, 0.0, 1.3] {
            p.put("v_res", &[1], vec![lambda]);
            let s = 1.0 / (1.0 + (-lambda).lexp());
            let blend: Vec<f32> = h[..hidden].iter().zip(&x0[..hidden]).map(|(&h, &x)| x + s * (h - x)).collect();
            assert_eq!(value_input(&h[..hidden], &x0[..hidden], lambda, false), blend);
            let v = p.prod("v", &blend).unwrap();
            let heads: Vec<f32> = (0..nh).flat_map(|q| v[(q / (nh / nk)) * hd..][..hd].to_vec()).collect();
            assert_eq!(first(&a, &p, Some(&x0[..hidden])), p.prod("o", &heads).unwrap(), "lambda {lambda}");
            // (rounded: a bf16 weight, a bf16 blend)
            let r = value_input(&h[..hidden], &x0[..hidden], lambda, true);
            assert!(r.iter().zip(&blend).all(|(&r, &b)| r == bf16(r) && (r - b).abs() <= 2e-2 * b.abs().max(1.0)), "lambda {lambda}");
        }
        p.put("v_res", &[1], vec![40.0]);
        assert!(rel(&first(&a, &p, Some(&x0[..hidden])), &first(&plain, &p, None)) < 1e-5);
        p.put("v_res", &[1], vec![-40.0]);
        let other = fill("vres.other", hidden, -1.0, 1.0);
        let source_alone = step_valued(&a, &p, &mut KvCache::default(), None, &other, Some(&x0[..hidden]), 0).unwrap();
        assert!(rel(&source_alone, &first(&a, &p, Some(&x0[..hidden]))) < 1e-5);
        // (two tokens: the second's keys and scores are the plain attention's, its values its own blend and the first's cached one)
        p.put("v_res", &[1], vec![0.4]);
        let (mut c, mut cp) = (KvCache::default(), KvCache::default());
        for t in 0..2 {
            step_valued(&a, &p, &mut c, None, &h[t * hidden..][..hidden], Some(&x0[t * hidden..][..hidden]), t as u32).unwrap();
            step(&plain, &p, &mut cp, &h[t * hidden..][..hidden], t as u32).unwrap();
        }
        assert_eq!(c.k, cp.k);
        assert_ne!(c.v, cp.v);
        assert_eq!(c.v[1], p.prod("v", &value_input(&h[hidden..], &x0[hidden..], 0.4, false)).unwrap());
        // (refused: no source, a source of another width, the keys as the values)
        assert!(step(&a, &p, &mut KvCache::default(), &h[..hidden], 0).is_err());
        assert!(step_valued(&a, &p, &mut KvCache::default(), None, &h[..hidden], Some(&x0[..3]), 0).is_err());
        assert!(step_valued(&Attn { k_eq_v: true, ..a.clone() }, &p, &mut KvCache::default(), None, &h[..hidden], Some(&x0[..hidden]), 0).is_err());
    }

    /// The rounding points move the output by what bf16 explains and no more (about one bf16 place of the output's scale, at heads of 128,
    /// 256 and 512), and Eager's rounded scores move it again; F32 is the function the transformers fixtures check.
    #[test]
    fn the_rounding_points_are_bf16s_size() {
        let (hidden, tokens) = (64, 12);
        for (nh, nk, hd) in [(4, 2, 128), (2, 1, 256), (2, 1, 512)] {
            let (a, p) = layer(nh, nk, hd, hidden);
            let f32s = run(&a, &p, hidden, tokens);
            let flash = run(&Attn { rounding: AttnRounding::Flash, ..a.clone() }, &p, hidden, tokens);
            let eager = run(&Attn { rounding: AttnRounding::Eager, ..a.clone() }, &p, hidden, tokens);
            let sdpa = run(&Attn { rounding: AttnRounding::Sdpa, ..a.clone() }, &p, hidden, tokens);
            let rs = rel(&sdpa, &f32s);
            assert!(rs > 0.0 && rs < 1e-2 && sdpa != flash && sdpa != eager, "head {hd}: sdpa {rs:.2e}");
            let (rf, re) = (rel(&flash, &f32s), rel(&eager, &f32s));
            // (measured: 2.8-3.6e-3 and 2.9-3.9e-3)
            assert!(rf > 0.0 && rf < 1e-2, "head {hd}: flash {rf:.2e}");
            assert!(re > 0.0 && re < 1e-2 && eager != flash, "head {hd}: eager {re:.2e}");
        }
    }

    /// KV sharing (`Attn::kv_from`): a layer with the store's queries on the store's inputs reads the store's cache and gives the store's outputs
    /// bit for bit, at every rounding and with a window; it adds nothing to a cache; without the store's cache it is refused.
    #[test]
    fn a_shared_attention_reads_the_stores_keys_and_values() {
        let (hidden, tokens) = (64, 10);
        let x = fill("attn.input", tokens * hidden, -1.0, 1.0);
        for (rounding, window) in [(AttnRounding::F32, None), (AttnRounding::Eager, Some(4)), (AttnRounding::Flash, Some(3))] {
            let (a, p) = layer(4, 2, 128, hidden);
            let a = Attn { rounding, window, ..a };
            let shared = Attn { kv_from: Some(0), ..a.clone() };
            let mut q = Params::new();
            for r in ["q", "o", "q_norm"] {
                q.t.insert(r.into(), p.t[r].clone());
            }
            let (mut store, mut own) = (KvCache::default(), KvCache::default());
            for t in 0..tokens {
                let h = &x[t * hidden..][..hidden];
                let want = step(&a, &p, &mut store, h, t as u32).unwrap();
                let got = step_with(&shared, &q, &mut own, Some(&store), h, t as u32).unwrap();
                assert_eq!(got, want, "{rounding:?}, window {window:?}, token {t}");
            }
            assert!(own.pos.is_empty() && own.k.is_empty());
            assert!(step(&shared, &q, &mut own, &x[..hidden], 0).is_err());
            assert!(step_with(&a, &p, &mut own, Some(&store), &x[..hidden], 0).is_err());
        }
    }

    /// Eager rounds each score: on one query against two keys the probabilities are those of the two bf16 scores, by hand.
    #[test]
    fn an_eager_score_is_its_bf16() {
        let (hd, hidden) = (128, 4);
        let mut a = layer(1, 1, hd, hidden).0;
        (a.rope, a.q_norm, a.k_norm, a.v_norm, a.scale) = (None, None, None, None, 1.0);
        a.rounding = AttnRounding::Eager;
        let mut p = Params::new();
        // (q = h0 e, k = h1 e over the head: their product hd h0 h1, made to fall between two bf16 values; v = h2 e, o the identity on dim 0)
        let e = |c: usize| (0..hd).flat_map(|_| (0..hidden).map(move |j| (j == c) as u32 as f32)).collect::<Vec<f32>>();
        p.put("q", &[hd, hidden], e(0));
        p.put("k", &[hd, hidden], e(1));
        p.put("v", &[hd, hidden], e(2));
        p.put("o", &[1, hd], (0..hd).map(|i| (i == 0) as u32 as f32).collect());
        let mut c = KvCache::default();
        let hs = [[0.75f32, 0.4, 1.0, 0.0], [0.75, 0.38, 3.0, 0.0]];
        step(&a, &p, &mut c, &hs[0], 0).unwrap();
        let got = step(&a, &p, &mut c, &hs[1], 1).unwrap()[0];
        // (the query of the second token against both keys, each product of bf16 values, then rounded)
        let exact: Vec<f32> = hs.iter().map(|h| (hd as f64 * 0.75 * bf16(h[1]) as f64) as f32).collect();
        let mut s: Vec<f32> = exact.iter().map(|&x| bf16(x)).collect();
        assert!(exact.iter().zip(&s).all(|(x, s)| x != s), "the scores {exact:?} are bf16 values");
        crate::runtime::reference::softmax(&mut s);
        let want = bf16((bf16(s[0]) as f64 * 1.0 + bf16(s[1]) as f64 * 3.0) as f32);
        assert_eq!(got, want);
        // (and not the f32 scores' output)
        let mut f = exact.clone();
        crate::runtime::reference::softmax(&mut f);
        assert_ne!(want, bf16((bf16(f[0]) as f64 + bf16(f[1]) as f64 * 3.0) as f32));
    }

    /// An attention of 2 query heads over one KV head of 16 (a rotary of 8) with Ibis's indexer of 2 heads of 16 keeping 4 tokens in pools of
    /// 2, its roles from the generator.
    fn qsa() -> (Attn, Params) {
        let (mut a, mut p) = layer(2, 1, 16, 32);
        let n = Norm::rms_plus_one(1e-6);
        (a.rope, a.q_norm, a.k_norm, a.v_norm) = (Some(Rope::plain(1e4, 8)), Some(n), Some(n), None);
        a.indexer = Some(Indexer {
            heads: 2,
            head_dim: 16,
            top_k: 4,
            block: 2,
            shared: false,
            form: IndexForm::Mean { norm: n },
            rope: 0,
            q_in: None,
            pos_scale: false,
            rope_style: None,
        });
        p.put("index_qk", &[48, 32], fill("qsa.qk", 48 * 32, -0.5, 0.5));
        p.put("index_q_norm", &[16], fill("qsa.qn", 16, -0.3, 0.3));
        p.put("index_k_norm", &[16], fill("qsa.kn", 16, -0.3, 0.3));
        (a, p)
    }

    /// While a query sees no more complete pools than the indexer keeps (2 pools: 5 tokens, the fifth a tail), it attends to every token: the
    /// attention without the indexer, to the bit; past that it does not.
    #[test]
    fn ibis_indexer_keeps_everything_until_its_pools_run_out() {
        let (a, p) = qsa();
        let plain = Attn { indexer: None, ..a.clone() };
        let (x, y) = (run(&a, &p, 32, 9), run(&plain, &p, 32, 9));
        for t in 0..9 {
            let (g, w) = (&x[t * 32..][..32], &y[t * 32..][..32]);
            if t < 5 {
                assert_eq!(g, w, "token {t}");
            } else {
                assert!(rel(g, w) > 1e-4, "token {t}: the indexer chose everything");
            }
        }
    }

    /// The picks by hand for the ninth token: its queries normed and rotated, the four complete pools' keys (the mean of the raw keys, normed,
    /// rotated at the pool's first position), their scores, the best two pools' tokens and the tail token 8.
    #[test]
    fn ibis_indexer_picks_by_hand() {
        let (a, p) = qsa();
        let mut c = KvCache::default();
        let xs = fill("attn.input", 9 * 32, -1.0, 1.0);
        for t in 0..9 {
            step(&a, &p, &mut c, &xs[t * 32..][..32], t as u32).unwrap();
        }
        let (n, r) = (Norm::rms_plus_one(1e-6), a.rope.clone().unwrap());
        let (inv, af) = rope::inv_freq_at(&r, 9);
        let qk = p.prod("index_qk", &xs[8 * 32..]).unwrap();
        let q: Vec<f32> = qk[..32]
            .chunks(16)
            .flat_map(|h| {
                let mut h = norm(&n, h, p.opt("index_q_norm"), None);
                rope::apply(&r, &inv, af, &mut h, 8);
                h
            })
            .collect();
        let score: Vec<f32> = (0..4)
            .map(|j| {
                let mean: Vec<f32> = (0..16).map(|ch| (c.ikey[2 * j][ch] + c.ikey[2 * j + 1][ch]) / 2.0).collect();
                let mut k = norm(&n, &mean, p.opt("index_k_norm"), None);
                rope::apply(&r, &inv, af, &mut k, 2 * j as u32);
                (dot(&q[..16], &k).max(0.0) + dot(&q[16..], &k).max(0.0)) / 4.0
            })
            .collect();
        let mut best: Vec<usize> = (0..4).collect();
        best.sort_by(|&x, &y| score[y].total_cmp(&score[x]));
        assert!(score[best[1]] - score[best[2]] > 1e-4, "the second and third pools are too near to tell: {score:?}");
        let mut want: Vec<usize> = best[..2].iter().flat_map(|&j| [2 * j, 2 * j + 1]).collect();
        want.sort_unstable();
        want.push(8);
        let got = mean_picks(a.indexer.as_ref().unwrap(), &n, &p, &c, &(0..9).collect::<Vec<_>>(), &q, &Some((&r, (inv, af))), &|v| v, false).unwrap().0;
        assert_eq!(got, want);
        assert!(c.margin.is_finite() && c.margin > 0.0);
    }

    /// The block-max indexer's choice on keys of one channel, by hand: blocks of 2 positions, 2 kept, the query's own among them. Head 0 (q = 1) scores
    /// the four blocks 5, 1, 9 and -8 and keeps its own (the worst) and block 2; head 1 (q = -1) scores them 0, 6, 3 and 9 and keeps its own and block 1.
    #[test]
    fn the_block_max_indexer_keeps_the_own_block_and_the_best_by_hand() {
        let ix = |keep: usize| Indexer {
            heads: 2,
            head_dim: 1,
            top_k: 2 * keep,
            block: 2,
            shared: false,
            form: IndexForm::Max { norm: Norm::rms_plus_one(1e-6), local: 1 },
            rope: 0,
            rope_style: None,
            q_in: None,
            pos_scale: false,
        };
        let cache = |pos: &[u32], keys: &[f32]| KvCache { pos: pos.to_vec(), ikey: keys.iter().map(|&k| vec![k]).collect(), ..KvCache::default() };
        let keys = [5.0, 0.0, -6.0, 1.0, 9.0, -3.0, -8.0, -9.0];
        let c = cache(&[0, 1, 2, 3, 4, 5, 6, 7], &keys);
        let all: Vec<usize> = (0..8).collect();
        let (got, margin) = max_picks(&ix(2), 1, &c, &all, &[1.0, -1.0], 7).unwrap();
        assert_eq!(got, vec![vec![4, 5, 6, 7], vec![2, 3, 6, 7]]);
        // (the blocks kept by their scores: head 0's 9 over 5 and 1, a gap of 4 in 9; head 1's 6 over 3 and 0, 3 in 6: the nearer choice is head 0's)
        assert_eq!(margin, 4.0 / 9.0);
        // (a query in the middle of its block sees the part of it up to itself: token 6 alone; head 1's own block then scores 8, and is kept as its own)
        let (mid, _) = max_picks(&ix(2), 1, &c, &all[..7], &[1.0, -1.0], 6).unwrap();
        assert_eq!(mid, vec![vec![4, 5, 6], vec![2, 3, 6]]);
        // (three kept: the best two besides the own)
        assert_eq!(max_picks(&ix(3), 1, &c, &all, &[1.0, -1.0], 7).unwrap().0, vec![vec![0, 1, 4, 5, 6, 7], vec![2, 3, 4, 5, 6, 7]]);
        // (two local blocks: the own and the one before it, and nothing else in two kept; three local in two kept is no indexer)
        assert_eq!(max_picks(&ix(2), 2, &c, &all, &[1.0, -1.0], 7).unwrap().0, vec![vec![4, 5, 6, 7]; 2]);
        assert!(max_picks(&ix(2), 3, &c, &all, &[1.0, -1.0], 7).is_err());
        // (no more blocks than are kept: every token, whatever the scores)
        let (few, far) = max_picks(&ix(4), 1, &c, &all, &[1.0, -1.0], 7).unwrap();
        assert_eq!((few, far), (vec![all.clone(); 2], f32::INFINITY));
        // (a block is its positions': tokens at 0, 1, 8, 9, 10 and 11 are blocks 0, 4 and 5, the query at 11 in block 5)
        let gap = cache(&[0, 1, 8, 9, 10, 11], &[2.0, 0.0, 1.0, 0.0, -4.0, -4.0]);
        assert_eq!(max_picks(&ix(2), 1, &gap, &[0, 1, 2, 3, 4, 5], &[1.0, -1.0], 11).unwrap().0, vec![vec![0, 1, 4, 5], vec![0, 1, 4, 5]]);
        // (equal scores keep the earlier block)
        let tie = cache(&[0, 1, 2, 3, 4, 5], &[3.0, 0.0, 3.0, 0.0, 0.0, 0.0]);
        assert_eq!(max_picks(&ix(2), 1, &tie, &[0, 1, 2, 3, 4, 5], &[1.0, 0.0], 5).unwrap().0, vec![vec![0, 1, 4, 5], vec![0, 1, 4, 5]]);
    }

    /// An attention of 4 query heads over 2 KV heads of 16 (a rotary of 8, q and k norms times 1 + w) with the block-max indexer of 2 heads of 16 keeping 3
    /// blocks of 4 positions, its roles from the generator.
    fn msa() -> (Attn, Params) {
        let (mut a, mut p) = layer(4, 2, 16, 32);
        let n = Norm::rms_plus_one(1e-6);
        (a.rope, a.q_norm, a.k_norm, a.v_norm) = (Some(Rope::plain(1e7, 8)), Some(n), Some(n), None);
        a.indexer = Some(Indexer {
            heads: 2,
            head_dim: 16,
            top_k: 12,
            block: 4,
            shared: false,
            form: IndexForm::Max { norm: n, local: 1 },
            rope: 0,
            rope_style: None,
            q_in: None,
            pos_scale: false,
        });
        p.put("index_q", &[32, 32], fill("msa.q", 32 * 32, -0.5, 0.5));
        p.put("index_k", &[16, 32], fill("msa.k", 16 * 32, -0.5, 0.5));
        p.put("index_q_norm", &[16], fill("msa.qn", 16, -0.3, 0.3));
        p.put("index_k_norm", &[16], fill("msa.kn", 16, -0.3, 0.3));
        (a, p)
    }

    /// While a query sees no more blocks than the indexer keeps (3 blocks of 4: 12 tokens), it attends to every token: the attention without the indexer,
    /// to the bit; from the fourth block on it does not.
    #[test]
    fn the_block_max_indexer_keeps_everything_until_its_blocks_run_out() {
        let (a, p) = msa();
        let plain = Attn { indexer: None, ..a.clone() };
        let (x, y) = (run(&a, &p, 32, 24), run(&plain, &p, 32, 24));
        for t in 0..24 {
            let (g, w) = (&x[t * 32..][..32], &y[t * 32..][..32]);
            assert_eq!(g == w, t < 12, "token {t}");
        }
        // (an index head a KV head: another count is refused)
        let mut odd = a.clone();
        odd.indexer.as_mut().unwrap().heads = 1;
        assert!(step(&odd, &p, &mut KvCache::default(), &fill("attn.input", 32, -1.0, 1.0), 0).is_err());
    }

    /// The twenty-third token (position 22, in block 5 of 6) by hand: the index queries and every token's index key normed (1 + w) and rotated at their own
    /// positions, a block's score the largest dot product of its tokens', the own block and the best two others a head; then each query head's output the
    /// softmax over its KV head's picks alone.
    #[test]
    fn the_block_max_indexer_by_hand() {
        let (a, p) = msa();
        let (mut c, hidden, last) = (KvCache::default(), 32, 22usize);
        let xs = fill("attn.input", (last + 1) * hidden, -1.0, 1.0);
        let mut got = Vec::new();
        for t in 0..=last {
            got = step(&a, &p, &mut c, &xs[t * hidden..][..hidden], t as u32).unwrap();
        }
        let (n, r) = (Norm::rms_plus_one(1e-6), a.rope.clone().unwrap());
        let (inv, af) = rope::inv_freq_at(&r, last as u32 + 1);
        let prep = |role: &str, w: &str, t: usize| -> Vec<f32> {
            let mut out = Vec::new();
            for h in p.prod(role, &xs[t * hidden..][..hidden]).unwrap().chunks(16) {
                let mut h = norm(&n, h, p.opt(w), None);
                rope::apply(&r, &inv, af, &mut h, t as u32);
                out.extend(h);
            }
            out
        };
        // (the index query and keys as the release's readers hold them: bf16)
        let b16 = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(crate::runtime::reference::bf16).collect() };
        let iq = b16(prep("index_q", "index_q_norm", last));
        let keys: Vec<Vec<f32>> = (0..=last).map(|t| b16(prep("index_k", "index_k_norm", t))).collect();
        assert_eq!(c.ikey, keys);
        let mut picks = Vec::new();
        for h in 0..2 {
            let score: Vec<f32> = (0..5).map(|j| (4 * j..4 * j + 4).map(|t| dot(&iq[16 * h..][..16], &keys[t])).fold(f32::NEG_INFINITY, f32::max)).collect();
            let mut best: Vec<usize> = (0..5).collect();
            best.sort_by(|&x, &y| score[y].total_cmp(&score[x]));
            assert!(score[best[1]] - score[best[2]] > 1e-4, "head {h}: the second and third blocks are too near to tell: {score:?}");
            let mut want: Vec<usize> = best[..2].iter().flat_map(|&j| 4 * j..4 * j + 4).collect();
            want.sort_unstable();
            want.extend(20..=last);
            picks.push(want);
        }
        let all: Vec<usize> = (0..=last).collect();
        let (chosen, margin) = max_picks(a.indexer.as_ref().unwrap(), 1, &c, &all, &iq, last as u32).unwrap();
        assert_eq!(chosen, picks);
        assert!(picks[0] != picks[1], "the two heads chose the same blocks: {picks:?}");
        assert!(c.margin == margin && margin.is_finite() && margin > 0.0);
        // (the attention: query head h over the picks of KV head h / 2)
        let q = prep("q", "q_norm", last);
        let mut o = Vec::new();
        for h in 0..4 {
            let (kv, qh) = (h / 2, &q[16 * h..][..16]);
            let mut s: Vec<f32> = picks[kv].iter().map(|&j| dot(qh, &c.k[j][16 * kv..][..16]) * a.scale).collect();
            softmax(&mut s);
            o.extend((0..16).map(|ch| picks[kv].iter().zip(&s).map(|(&j, &pj)| pj as f64 * c.v[j][16 * kv + ch] as f64).sum::<f64>() as f32));
        }
        assert_eq!(got, p.prod("o", &o).unwrap());
    }

    /// The output gate's form, its norm and the rounding after each: Muse's own gate with a weightless norm, and Qwen3.5's in-query gate.
    #[test]
    fn the_gate_after_the_rounded_output() {
        let (hidden, tokens) = (64, 6);
        let (mut a, mut p) = layer(2, 1, 128, hidden);
        a.rounding = AttnRounding::Flash;
        a.gate = Some(OutGate { act: crate::runtime::kinds::Act::Sigmoid, from: GateFrom::Own, norm: Some(Norm::rms_bare(1e-6)) });
        p.put("g", &[256, hidden], fill("attn.g", 256 * hidden, -0.1, 0.1).into_iter().map(bf16).collect());
        let gated = run(&a, &p, hidden, tokens);
        // (the gate moves the output, and the output is a bf16 product of bf16 values: o's input rounded at every point)
        assert!(rel(&gated, &run(&Attn { gate: None, ..a.clone() }, &p, hidden, tokens)) > 0.1);
        let mut q = a.clone();
        q.gate = Some(OutGate { act: crate::runtime::kinds::Act::Sigmoid, from: GateFrom::InQuery, norm: None });
        let mut pq = p.clone();
        // (q's rows per head: its 128 query rows, then the 128 rows the own gate had)
        let (qw, gw) = (p.vec("q").unwrap().to_vec(), p.vec("g").unwrap().to_vec());
        let rows: Vec<f32> = (0..2).flat_map(|h| [&qw[h * 128 * hidden..][..128 * hidden], &gw[h * 128 * hidden..][..128 * hidden]].concat()).collect();
        pq.put("q", &[512, hidden], rows);
        let in_q = run(&q, &pq, hidden, tokens);
        let own_no_norm = run(&Attn { gate: Some(OutGate { norm: None, ..a.gate.unwrap() }), ..a.clone() }, &p, hidden, tokens);
        assert_eq!(in_q, own_no_norm, "an in-query gate is the own gate of the same rows");
    }

    /// A gate of its own product plus a bias a head (`GateFrom::OwnBias`, Beam's `gate_proj` and `gate_bias`): with a bias of zero it is the own gate, bit
    /// for bit; a bias moves the output; it is the own gate of a product whose bias a row is the head's value (the reference's `g_bias`, a bias a row of
    /// the product), where the description's role is one value a head; a bias of another length is refused.
    #[test]
    fn a_gate_with_a_bias_a_head() {
        let (hidden, tokens, nh, hd) = (64, 7, 4, 128);
        let (mut a, mut p) = layer(nh, 2, hd, hidden);
        a.v_norm = None;
        let own = Attn { gate: Some(OutGate { act: crate::runtime::kinds::Act::Sigmoid, from: GateFrom::Own, norm: None }), ..a.clone() };
        a.gate = Some(OutGate { from: GateFrom::OwnBias, ..own.gate.unwrap() });
        p.put("g", &[nh * hd, hidden], fill("attn.g_own", nh * hd * hidden, -0.2, 0.2));
        let plain = run(&own, &p, hidden, tokens);
        let mut zero = p.clone();
        zero.put("g_head_bias", &[nh], vec![0.0; nh]);
        assert_eq!(run(&a, &zero, hidden, tokens), plain, "a bias of zero is no bias");
        let bias = vec![1.5f32, -2.0, 0.25, -0.75];
        let mut b = p.clone();
        b.put("g_head_bias", &[nh], bias.clone());
        let biased = run(&a, &b, hidden, tokens);
        assert!(rel(&biased, &plain) > 0.05, "the bias moves the output");
        let mut rows = p.clone();
        rows.put("g_bias", &[nh * hd], bias.iter().flat_map(|&x| std::iter::repeat_n(x, hd)).collect());
        assert_eq!(biased, run(&own, &rows, hidden, tokens), "a head's bias on each of its rows");
        let mut short = p.clone();
        short.put("g_head_bias", &[nh - 1], bias[..nh - 1].to_vec());
        assert!(step(&a, &short, &mut KvCache::default(), &fill("attn.input", hidden, -1.0, 1.0), 0).unwrap_err().msg.contains("with a bias of 3"));
        assert!(step(&a, &p, &mut KvCache::default(), &fill("attn.input", hidden, -1.0, 1.0), 0).is_err(), "no bias given");
    }

    /// The queries scaled by their position (`Attn::q_pos_scale`, Beam's layers with no rotary): each query times (1 + (pos + 1) / base)^power. The
    /// factor by hand, exp(power log1p((pos + 1) / base)); every score of a query is times it, so on one KV token the output is the unscaled one (a
    /// softmax over one score), and over several the attention sharpens: the layer with the queries' product times a position's factor is that position's
    /// scaled layer, to a rounding. Said in a description's text only where set.
    #[test]
    fn the_queries_scale_with_their_position() {
        let (hidden, tokens, nh, hd) = (64, 9, 4, 128);
        let (mut a, p) = layer(nh, 2, hd, hidden);
        (a.rope, a.q_norm, a.k_norm) = (None, None, None);
        let scaled = Attn { q_pos_scale: Some((4.0, 0.5)), ..a.clone() };
        let (plain, got) = (run(&a, &p, hidden, tokens), run(&scaled, &p, hidden, tokens));
        assert_eq!(got[..hidden], plain[..hidden], "one token: a softmax over one score");
        assert!(rel(&got[(tokens - 1) * hidden..], &plain[(tokens - 1) * hidden..]) > 1e-3, "the scale changes the answer");
        // (the last token, at position 8: the factor (1 + 9 / 4)^0.5 on its queries, which the product q times it gives; the keys and values are not scaled)
        let f = (0.5 * (9.0f32 / 4.0).lln_1p()).lexp();
        assert!((f - 3.25f32.sqrt()).abs() < 1e-6, "{f}");
        let mut by_hand = p.clone();
        by_hand.put("q", &[nh * hd, hidden], p.vec("q").unwrap().iter().map(|w| w * f).collect());
        let x = fill("attn.input", tokens * hidden, -1.0, 1.0);
        let last = |a: &Attn, first: &Params, at_last: &Params| {
            let mut c = KvCache::default();
            let mut out = Vec::new();
            for t in 0..tokens {
                out = step(a, if t + 1 == tokens { at_last } else { first }, &mut c, &x[t * hidden..][..hidden], t as u32).unwrap();
            }
            out
        };
        assert!(rel(&last(&a, &p, &by_hand), &last(&scaled, &p, &p)) < 1e-5);
        assert!(!format!("{a:?}").contains("q_pos_scale") && format!("{scaled:?}").ends_with("q_pos_scale: (4.0, 0.5) }"));
    }

    /// Inkling's three options by hand, each on an attention of normed queries and keys and no rotary. The short convolutions (`Attn::conv`): of no taps
    /// they leave every value as it is (the residual alone); with the current token's tap at 1 each doubles its input, which the keys' norm takes back and
    /// the values and the output do not: the output is four times the plain one, bit for bit. The relative logits (`Attn::rel`): a bank of zeros is no
    /// bias; one bias c at every distance within the extent moves no score of a query whose keys are all within it (a softmax of scores shifted alike), and
    /// moves the later queries', whose farther keys take none. The log-scaled temperature (`Attn::log_scale`): no factor before its floor; past it, the
    /// queries times tau = 1 + alpha ln((pos + 1) / floor), which the q norm's weight times tau gives. Each is said in the description only where set.
    #[test]
    fn inklings_attention_options_by_hand() {
        use crate::runtime::kinds::{ConvRes, RelPos};
        let (hidden, tokens, nh, nk, hd) = (32, 6, 2, 1, 64);
        let (mut a, mut p) = layer(nh, nk, hd, hidden);
        (a.rope, a.v_norm) = (None, None);
        let plain = run(&a, &p, hidden, tokens);
        // (the convolutions: no taps, then the current token's tap alone at 1)
        let conv = Attn { conv: Some(ConvRes::plain(3)), ..a.clone() };
        let taps = |w: [f32; 3], n: usize| (0..n).flat_map(|_| w).collect::<Vec<f32>>();
        for (role, n) in [("k_conv", nk * hd), ("v_conv", nk * hd), ("o_conv", hidden)] {
            p.put(role, &[n, 3], taps([0.0, 0.0, 0.0], n));
        }
        assert_eq!(run(&conv, &p, hidden, tokens), plain, "no taps: the residual alone");
        for (role, n) in [("k_conv", nk * hd), ("v_conv", nk * hd), ("o_conv", hidden)] {
            p.put(role, &[n, 3], taps([0.0, 0.0, 1.0], n));
        }
        // (the keys' norm takes their double back but for its epsilon: the first token, whose one score is all of its softmax, bit for bit)
        let four: Vec<f32> = plain.iter().map(|v| 4.0 * v).collect();
        let doubled = run(&conv, &p, hidden, tokens);
        assert!(doubled[..hidden] == four[..hidden] && rel(&doubled, &four) < 1e-5, "the keys' norm takes their double back");
        // (the relative logits over an extent of 3: a bank of zeros; one bias at every distance)
        let r = Attn { rel: Some(RelPos { dim: 2, extent: 3 }), ..a.clone() };
        p.put("rel", &[nh * 2, hidden], fill("attn.rel", nh * 2 * hidden, -0.5, 0.5));
        p.put("rel_table", &[2, 3], vec![0.0; 6]);
        assert_eq!(run(&r, &p, hidden, tokens), plain, "a bank of zeros");
        p.put("rel_table", &[2, 3], vec![0.75, 0.75, 0.75, -1.5, -1.5, -1.5]);
        let shifted = run(&r, &p, hidden, tokens);
        assert!(rel(&shifted[..3 * hidden], &plain[..3 * hidden]) < 1e-5, "every key within the extent: the same softmax");
        assert!(rel(&shifted[3 * hidden..], &plain[3 * hidden..]) > 1e-4, "keys past the extent take no bias");
        // (the temperature from a floor of 3: tokens 0 to 2 as they were; the last, at position 5, times 1 + 0.5 ln 2)
        let t = Attn { log_scale: Some((0.5, 3.0)), ..a.clone() };
        let got = run(&t, &p, hidden, tokens);
        assert_eq!(got[..3 * hidden], plain[..3 * hidden], "before the floor: no factor");
        let tau = 1.0 + 0.5 * 2f32.lln();
        let mut by_hand = p.clone();
        by_hand.put("q_norm", &[hd], p.vec("q_norm").unwrap().iter().map(|w| w * tau).collect());
        let x = fill("attn.input", tokens * hidden, -1.0, 1.0);
        let mut c = KvCache::default();
        let mut last = Vec::new();
        for i in 0..tokens {
            last = step(&a, if i + 1 == tokens { &by_hand } else { &p }, &mut c, &x[i * hidden..][..hidden], i as u32).unwrap();
        }
        assert!(rel(&got[(tokens - 1) * hidden..], &last) < 1e-5);
        assert!(!format!("{a:?}").contains("rel") && format!("{t:?}").ends_with("log_scale: (0.5, 3.0) }"));
        assert!(format!("{conv:?}").ends_with("conv: ConvRes { taps: 3 } }") && format!("{r:?}").ends_with("rel: RelPos { dim: 2, extent: 3 } }"));
    }

    /// Inkling 2's options by hand, each on an attention of no norms and no rotary. The L2 clip (`L2Clip::clip`): [3, 4] clipped at 2.5 is [1.5, 2] (its
    /// length 5, times 2.5 / (5 + 1e-6)), [0.3, 0.4] is left as it is. On the attention (`Attn::clip`): a threshold past every length with the queries'
    /// scale at 2 is the attention of twice the scores' factor; a threshold below every length makes each query and key head its L2 norm times the
    /// threshold t, the attention of L2-normed queries and keys whose scores are times t^2; the relative states so too (a threshold past them, their scale
    /// 1: the plain relative logits, bit for bit). A sink a token (`Attn::token_sinks`): the product of each token's input, which a learned sink of the
    /// same values gives step by step, bit for bit (zeros: the learned sinks of zeros). Keys and values of inputs of their own (`Attn::kv_in`): the
    /// attention of the three inputs side by side whose products read their own third (zeros elsewhere in their rows), bit for bit. Each is said in the
    /// description only where set.
    #[test]
    fn inkling2s_attention_options_by_hand() {
        use crate::runtime::kinds::{NormKind, NormWeight, RelPos};
        let mut v = [3.0f32, 4.0];
        L2Clip::clip(&mut v, 2.5);
        assert_eq!(v, [3.0 * (2.5 / (5.0 + 1e-6)), 4.0 * (2.5 / (5.0 + 1e-6))]);
        let mut short = [0.3f32, 0.4];
        L2Clip::clip(&mut short, 2.5);
        assert_eq!(short, [0.3, 0.4]);
        let (hidden, tokens, nh, nk, hd) = (32, 6, 2, 1, 64);
        let (mut a, mut p) = layer(nh, nk, hd, hidden);
        (a.rope, a.q_norm, a.k_norm, a.v_norm) = (None, None, None, None);
        let plain = run(&a, &p, hidden, tokens);
        // (a threshold past every length, the queries' scale 2: twice the scores' factor)
        let far = Attn { clip: Some(L2Clip { qk: 1e9, rel: 1e9 }), ..a.clone() };
        p.put("q_scale", &[nh, hd], vec![2.0; nh * hd]);
        assert!(rel(&run(&far, &p, hidden, tokens), &run(&Attn { scale: 2.0 * a.scale, ..a.clone() }, &p, hidden, tokens)) < 1e-6);
        // (below every length: L2-normed queries and keys, the scores times t^2)
        p.put("q_scale", &[nh, hd], vec![1.0; nh * hd]);
        let t = 0.1;
        let near = Attn { clip: Some(L2Clip { qk: t, rel: 1e9 }), ..a.clone() };
        let l2 = Norm { kind: NormKind::L2, weight: NormWeight::None, eps: 0.0, rounding: crate::runtime::kinds::Rounding::F32 };
        let normed = Attn { q_norm: Some(l2), k_norm: Some(l2), scale: a.scale * t * t, ..a.clone() };
        assert!(rel(&run(&near, &p, hidden, tokens), &run(&normed, &p, hidden, tokens)) < 1e-4);
        // (the relative states: past their threshold at a scale of 1, the plain relative logits)
        let r = Attn { rel: Some(RelPos { dim: 2, extent: 3 }), ..a.clone() };
        p.put("rel", &[nh * 2, hidden], fill("attn.rel", nh * 2 * hidden, -0.5, 0.5));
        p.put("rel_table", &[2, 3], fill("attn.rel_table", 6, -1.0, 1.0));
        p.put("rel_scale", &[nh, 2], vec![1.0; nh * 2]);
        let with_rel = run(&r, &p, hidden, tokens);
        assert_ne!(with_rel, plain);
        assert_eq!(run(&Attn { clip: Some(L2Clip { qk: 1e9, rel: 1e9 }), ..r.clone() }, &p, hidden, tokens), with_rel);
        assert_ne!(run(&Attn { clip: Some(L2Clip { qk: 1e9, rel: 1e-3 }), ..r.clone() }, &p, hidden, tokens), with_rel, "a small threshold moves the bias");
        // (a sink a token: step by step, the learned sinks of the token's product)
        let own = Attn { token_sinks: true, ..a.clone() };
        p.put("sink_proj", &[nh, hidden], vec![0.0; nh * hidden]);
        p.put("sinks", &[nh], vec![0.0; nh]);
        assert_eq!(run(&own, &p, hidden, tokens), run(&Attn { sinks: true, ..a.clone() }, &p, hidden, tokens), "zeros: the learned sinks of zeros");
        p.put("sink_proj", &[nh, hidden], fill("attn.sink_proj", nh * hidden, -1.0, 1.0));
        let x = fill("attn.input", tokens * hidden, -1.0, 1.0);
        let (mut c1, mut c2, mut learned) = (KvCache::default(), KvCache::default(), p.clone());
        for i in 0..tokens {
            let h = &x[i * hidden..][..hidden];
            learned.put("sinks", &[nh], p.prod("sink_proj", h).unwrap());
            let want = step(&Attn { sinks: true, ..a.clone() }, &learned, &mut c2, h, i as u32).unwrap();
            assert_eq!(step(&own, &p, &mut c1, h, i as u32).unwrap(), want, "token {i}");
        }
        // (keys and values of their own inputs: the three side by side, each product reading its own third)
        let three = Attn { kv_in: true, ..a.clone() };
        let x3 = fill("attn.three", tokens * 3 * hidden, -1.0, 1.0);
        let mut wide = Params::new();
        for (role, rows, third) in [("q", nh * hd, 0), ("k", nk * hd, 1), ("v", nk * hd, 2)] {
            let w = p.vec(role).unwrap();
            let mut m = vec![0.0; rows * 3 * hidden];
            for r in 0..rows {
                m[r * 3 * hidden + third * hidden..][..hidden].copy_from_slice(&w[r * hidden..][..hidden]);
            }
            wide.put(role, &[rows, 3 * hidden], m);
        }
        wide.put("o", &[hidden, nh * hd], p.vec("o").unwrap().to_vec());
        let (mut c1, mut c2) = (KvCache::default(), KvCache::default());
        for i in 0..tokens {
            let h = &x3[i * 3 * hidden..][..3 * hidden];
            assert_eq!(step(&three, &p, &mut c1, h, i as u32).unwrap(), step(&a, &wide, &mut c2, h, i as u32).unwrap(), "token {i}");
        }
        assert!(step(&three, &p, &mut KvCache::default(), &x3[..hidden], 0).is_err(), "one input where three are read");
        assert!(!format!("{a:?}").contains("clip") && !format!("{a:?}").contains("kv_in") && !format!("{a:?}").contains("token_sinks"));
        assert!(format!("{near:?}").ends_with("clip: L2Clip { qk: 0.1, rel: 1000000000.0 } }"));
        assert!(format!("{own:?}").ends_with("token_sinks: true }") && format!("{three:?}").ends_with("kv_in: true }"));
    }

    /// A gate of one value a head (`GateFrom::Head`, LFM's): each head's output times sigmoid of the head's row of `g` on the layer's input. It moves the
    /// output; it is the own gate whose rows are the head's row for every channel of the head, bit for bit; a `g` of another size is refused.
    #[test]
    fn a_gate_a_head_scales_the_whole_head() {
        let (hidden, tokens, nh, hd) = (64, 7, 4, 128);
        let (mut a, mut p) = layer(nh, 2, hd, hidden);
        a.gate = Some(OutGate { act: crate::runtime::kinds::Act::Sigmoid, from: GateFrom::Head, norm: None });
        let g = fill("attn.g_head", nh * hidden, -1.0, 1.0);
        p.put("g", &[nh, hidden], g.clone());
        let gated = run(&a, &p, hidden, tokens);
        assert!(rel(&gated, &run(&Attn { gate: None, ..a.clone() }, &p, hidden, tokens)) > 0.05);
        let mut own = p.clone();
        own.put("g", &[nh * hd, hidden], (0..nh).flat_map(|h| g[h * hidden..][..hidden].repeat(hd)).collect());
        let per_channel = Attn { gate: Some(OutGate { from: GateFrom::Own, ..a.gate.unwrap() }), ..a.clone() };
        assert_eq!(gated, run(&per_channel, &own, hidden, tokens));
        // (a `g` of a value a channel under a gate of a value a head)
        let mut c = KvCache::default();
        assert!(step(&a, &own, &mut c, &fill("attn.input", hidden, -1.0, 1.0), 0).unwrap_err().msg.contains("output gate"));
    }
}
