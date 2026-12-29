//! Feed-forward kinds: the dense MLP (`kinds::Mlp`) and the mixture of experts (`kinds::Moe`) with its router variants, shared experts
//! and latent projection. The routed sum is over the chosen experts in the router's order; equal scores pick the smaller expert.

use super::{gated, matvec_w, norm::norm, sigmoid, softmax, softplus, Libm, Params};
use crate::ffi::{err, Result};
use crate::runtime::kinds::{Clamp, Mlp, Moe, Router, RouterScore};

/// act(gate) * up, or act(up), from a gated MLP's two sums, with the SwiGLU limits (`Clamp`: the gate held before its activation, or the activated gate).
fn activate(m: &Mlp, g: Option<f32>, u: f32) -> f32 {
    match (g, m.clamp) {
        (Some(g), Some(Clamp::Gate(l))) => gated(m.act, g.min(l), u.clamp(-l, l)),
        (Some(g), Some(Clamp::Activated(l))) => super::act(m.act, g).min(l) * u.clamp(-l, l),
        (Some(g), None) => gated(m.act, g, u),
        (None, _) => super::act(m.act, u),
    }
}

/// An MLP from its first product's sums (gate rows then up rows, or up alone) through `down`.
fn finish(m: &Mlp, first: &[f32], down: impl FnOnce(&[f32]) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    down(&activated(m, first))
}

/// The activation of an MLP's first product's sums (gate rows then up rows, or up alone): what `down` multiplies (hummingbird's packer weighs an expert's
/// `down` by it, src/hb_codec.rs).
pub(crate) fn activated(m: &Mlp, first: &[f32]) -> Vec<f32> {
    if m.gated {
        let i = first.len() / 2;
        (0..i).map(|j| activate(m, Some(first[j]), first[i + j])).collect()
    } else {
        first.iter().map(|&u| activate(m, None, u)).collect()
    }
}

/// The dense MLP of roles `{prefix}gate`, `{prefix}up` (or `{prefix}gate_up`), `{prefix}down`.
pub fn mlp(m: &Mlp, p: &Params, prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
    let mut first = if p.has_prod(&format!("{prefix}gate_up")) {
        p.prod(&format!("{prefix}gate_up"), x)?
    } else if m.gated {
        let mut v = p.prod(&format!("{prefix}gate"), x)?;
        v.extend(p.prod(&format!("{prefix}up"), x)?);
        v
    } else {
        p.prod(&format!("{prefix}up"), x)?
    };
    // (the gate's and the up's sums scaled a channel before the activation, nGPT's `suv` (Dory's): each times its scale times the factor, in fp32)
    if let Some(f) = m.scales {
        let (g, u) = (p.vec(&format!("{prefix}gate_scale"))?, p.vec(&format!("{prefix}up_scale"))?);
        let i = first.len() / 2;
        if !m.gated || g.len() != i || u.len() != i {
            return err(format!("an MLP's scales of {} and {} values for a gate and an up of {i} (gated {})", g.len(), u.len(), m.gated));
        }
        for j in 0..i {
            first[j] *= g[j] * f;
            first[i + j] *= u[j] * f;
        }
    }
    // (the xIELU: its four numbers its own roles, an MLP of no gate, bias or limit)
    if m.act == crate::runtime::kinds::Act::Xielu {
        if let Some(why) = m.not_run() {
            return err(format!("an MLP of {m:?}: {why}"));
        }
        let x = xielu_numbers(p, prefix)?;
        let h: Vec<f32> = first.iter().map(|&u| super::xielu(x, u)).collect();
        return p.prod(&format!("{prefix}down"), &h);
    }
    // (the activated product normed before `down`, Dory's)
    let y = finish(m, &first, |h| match &m.norm {
        Some(n) => p.prod(&format!("{prefix}down"), &norm(n, h, None, None)),
        None => p.prod(&format!("{prefix}down"), h),
    })?;
    // (the output times a learned scalar, Inkling's dense MLP's `global_scale`)
    match m.out_scale {
        true => match p.vec(&format!("{prefix}out_scale"))? {
            [s] => Ok(y.into_iter().map(|v| v * s).collect()),
            other => err(format!("an MLP's output scalar of {} values", other.len())),
        },
        false => Ok(y),
    }
}

/// An xIELU's four numbers as its MLP's roles hold them (`kinds::Act::Xielu`): [alpha_p, alpha_n, beta, eps], each one value.
pub fn xielu_numbers(p: &Params, prefix: &str) -> Result<[f32; 4]> {
    let mut x = [0f32; 4];
    for (v, r) in x.iter_mut().zip(["act_alpha_p", "act_alpha_n", "act_beta", "act_eps"]) {
        match p.vec(&format!("{prefix}{r}"))? {
            [one] => *v = *one,
            other => return err(format!("an xIELU's {prefix}{r} of {} values, where it is one", other.len())),
        }
    }
    Ok(x)
}

/// A per-layer input's gated branch (`kinds::PerLayer`) on one token's residual `x` and its layer's input `input`: proj(act(gate x) input).
pub fn per_layer(pl: &crate::runtime::kinds::PerLayer, p: &Params, x: &[f32], input: &[f32]) -> Result<Vec<f32>> {
    let g = p.prod("gate", x)?;
    if g.len() != input.len() {
        return crate::ffi::err(format!("a per-layer branch of {} gates for an input of {}", g.len(), input.len()));
    }
    let m: Vec<f32> = g.iter().zip(input).map(|(&g, &i)| super::act(pl.act, g) * i).collect();
    p.prod("proj", &m)
}

/// One token's chosen experts (in order) and their weights, from the router's logits.
pub fn route(r: &Router, logits: &[f32], choice_bias: Option<&[f32]>, hash: Option<&[f32]>) -> Result<(Vec<usize>, Vec<f32>)> {
    route_margin(r, logits, choice_bias, hash).map(|(ids, w, _)| (ids, w))
}

/// The gap between the last chosen and the first not chosen of `rank` (largest first), over its largest magnitude: how near a choice of
/// `k` is to another (infinite where nothing is left out).
pub fn margin(rank: &[f32], k: usize) -> f32 {
    let mut v: Vec<f32> = rank.iter().copied().filter(|x| x.is_finite()).collect();
    v.sort_by(|a, b| b.total_cmp(a));
    if k == 0 || v.len() <= k {
        return f32::INFINITY;
    }
    (v[k - 1] - v[k]) / v.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-30)
}

/// One token's routing: the experts taken (in order) and their weights; the router's own choice (the experts taken, unless a check gave others:
/// `route_taking`), its `margin` (a hash table's: infinite) and every expert's rank (the score the choice is made by; a hash table's: none).
#[derive(Clone, Debug)]
pub struct Routed {
    pub ids: Vec<usize>,
    pub w: Vec<f32>,
    pub own: Vec<usize>,
    pub gap: f32,
    pub rank: Vec<f32>,
}

/// How far apart two choices of one token are by the router's `rank`: the largest rank among the experts only `own` holds less the smallest
/// among the experts only `other` holds, over the rank's largest magnitude (`margin`'s scale); the same experts, 0.
pub fn margin_between(rank: &[f32], own: &[usize], other: &[usize]) -> f32 {
    let top = own.iter().filter(|e| !other.contains(e)).map(|&e| rank[e]).fold(f32::NEG_INFINITY, f32::max);
    let low = other.iter().filter(|e| !own.contains(e)).map(|&e| rank[e]).fold(f32::INFINITY, f32::min);
    if top == f32::NEG_INFINITY || low == f32::INFINITY {
        return 0.0;
    }
    (top - low) / rank.iter().filter(|x| x.is_finite()).fold(0f32, |m, x| m.max(x.abs())).max(1e-30)
}

/// `route`, and the choice's `margin` (a hash table's: infinite).
pub fn route_margin(r: &Router, logits: &[f32], choice_bias: Option<&[f32]>, hash: Option<&[f32]>) -> Result<(Vec<usize>, Vec<f32>, f32)> {
    route_taking(r, logits, choice_bias, hash, None).map(|c| (c.ids, c.w, c.gap))
}

/// `route` with the experts `take` (a check's: another engine's choice of this token) in the place of the router's own where it is not empty,
/// in the router's order (by rank, so the router's own experts taken are the router's own sum), weighted by the router's rule on this token's
/// scores; the margin and the ranks are the router's own choice's.
pub fn route_taking(r: &Router, logits: &[f32], choice_bias: Option<&[f32]>, hash: Option<&[f32]>, take: Option<&[usize]>) -> Result<Routed> {
    route_scaled(r, logits, choice_bias, hash, take, None)
}

/// `route_taking` with the learned scale an expert `expert_scale` where the router has one (`Router::expert_scale`: each chosen expert's weight times its
/// own, after the sum's division). `logits`: every router's of the experts, a router after another (`Router::routers`): each router's scores are made
/// alone (a softmax over its own logits) and an expert's score is their sum, added in the routers' order. With `Router::bias_on_logits` an expert's rank
/// is its logit times the logit scale plus its bias (Kolibri-1's), its weight its score as without it.
pub fn route_scaled(
    r: &Router,
    logits: &[f32],
    choice_bias: Option<&[f32]>,
    hash: Option<&[f32]>,
    take: Option<&[usize]>,
    expert_scale: Option<&[f32]>,
) -> Result<Routed> {
    let routers = r.routers.max(1);
    let n = logits.len() / routers;
    if n * routers != logits.len() || r.expert_scale != expert_scale.is_some() || expert_scale.is_some_and(|e| e.len() != n) {
        return err(format!(
            "a router of {} logits for {routers} routers, a scale an expert of {:?} values where the kind says {}",
            logits.len(),
            expert_scale.map(<[f32]>::len),
            r.expert_scale
        ));
    }
    // (a bias on the logits: one router's, with its bias, and no groups: the choice is of logits there)
    if r.bias_on_logits && (routers != 1 || !r.bias || r.groups.is_some() || choice_bias.is_none_or(|b| b.len() != n)) {
        return err(format!(
            "a choice bias on the logits of {routers} routers with {:?} bias values and groups {:?}: one router's, with a bias an expert and no groups",
            choice_bias.map(<[f32]>::len),
            r.groups
        ));
    }
    if r.groups_zero && r.groups.is_none() {
        return err("a router whose groups not kept rank 0, with no groups");
    }
    let mut gap = f32::INFINITY;
    let mut rank = Vec::new();
    let mut s = vec![0f32; n];
    for one in logits.chunks(n.max(1)) {
        let mut t: Vec<f32> = one.iter().map(|&l| l * r.logit_scale).collect();
        match r.score {
            RouterScore::Softmax => softmax(&mut t),
            RouterScore::Sigmoid => t.iter_mut().for_each(|v| *v = sigmoid(*v)),
            RouterScore::SqrtSoftplus => t.iter_mut().for_each(|v| *v = softplus(*v).sqrt()),
            // (the raw logits rank the experts; the chosen ones' softmax weighs them, below)
            RouterScore::SoftmaxChosen if routers == 1 && choice_bias.is_none() && hash.is_none() => {}
            RouterScore::SoftmaxChosen => return err("a softmax over the chosen logits with several routers, a choice bias or hash routing"),
        }
        s.iter_mut().zip(&t).for_each(|(a, b)| *a += b);
    }
    let mut ids: Vec<usize> = if let Some(h) = hash {
        h.iter().map(|&e| e as usize).collect()
    } else {
        // (the rank: the score plus the bias, or with the bias on the logits the scaled logit plus the bias)
        rank = match r.bias_on_logits {
            false => (0..n).map(|e| s[e] + choice_bias.map_or(0.0, |b| b[e])).collect(),
            true => (0..n).map(|e| logits[e] * r.logit_scale + choice_bias.map_or(0.0, |b| b[e])).collect(),
        };
        if let Some((groups, keep)) = r.groups {
            if n % groups != 0 || keep > groups {
                return err(format!("a router of {n} experts in {groups} groups, keeping {keep}"));
            }
            let per = n / groups;
            let gs: Vec<f32> = (0..groups)
                .map(|g| {
                    let mut v = rank[g * per..][..per].to_vec();
                    v.sort_by(|a, b| b.total_cmp(a));
                    v.iter().take(2).sum()
                })
                .collect();
            let mut go: Vec<usize> = (0..groups).collect();
            go.sort_by(|&a, &b| gs[b].total_cmp(&gs[a]).then(a.cmp(&b)));
            // (the other groups' experts out of the choice; or, `Router::groups_zero`, at a rank of 0, which a kept expert at or below 0 does not beat)
            let out = if r.groups_zero { 0.0 } else { f32::NEG_INFINITY };
            for &g in &go[keep..] {
                rank[g * per..][..per].iter_mut().for_each(|v| *v = out);
            }
        }
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &b| rank[b].total_cmp(&rank[a]).then(a.cmp(&b)));
        ord.truncate(r.top_k);
        gap = margin(&rank, r.top_k);
        ord
    };
    if ids.len() != r.top_k || ids.iter().any(|&e| e >= n) {
        return err(format!("{} experts chosen of {n}, {:?}", ids.len(), ids));
    }
    let own = ids.clone();
    if let Some(t) = take.filter(|t| !t.is_empty()) {
        if t.len() != r.top_k || t.iter().any(|&e| e >= n) || (1..t.len()).any(|i| t[..i].contains(&t[i])) {
            return err(format!("a choice to take of {:?}: {} experts of {n}, each once", t, r.top_k));
        }
        ids = t.to_vec();
        if !rank.is_empty() {
            ids.sort_by(|&a, &b| rank[b].total_cmp(&rank[a]).then(a.cmp(&b)));
        }
    }
    // (a softmax over the chosen logits alone: each chosen expert's score exp(l - the largest of them), which the sum below divides; the exp the `libm`
    // crate's, as every function of the reference is, so that every computer computes the same bits: `Libm`)
    let s = match r.score {
        RouterScore::SoftmaxChosen => {
            let top = ids.iter().map(|&e| s[e]).fold(f32::NEG_INFINITY, f32::max);
            let mut e = vec![0f32; n];
            ids.iter().for_each(|&i| e[i] = (s[i] - top).lexp());
            let z: f32 = ids.iter().map(|&i| e[i]).sum();
            ids.iter().for_each(|&i| e[i] /= z);
            e
        }
        _ => s,
    };
    let sum: f32 = ids.iter().map(|&e| s[e]).sum();
    // (a router held in bf16: each chosen weight rounded after the scale, `Router::rounded`)
    let held = |w: f32| if r.rounded { super::bf16(w) } else { w };
    let w = ids.iter().map(|&e| held(if r.renorm { s[e] / (sum + 1e-20) } else { s[e] } * r.scale * expert_scale.map_or(1.0, |x| x[e]))).collect();
    Ok(Routed { ids, w, own, gap, rank })
}

/// The experts each token of a pass takes where a block of tokens chooses together (`Router::capacity`): `hs` the block's normed inputs, a token each from
/// the sequence's first of a block on. An expert's score of a block of n tokens is its largest rank over them, the best c stay (equal scores: the smaller
/// expert), and a token takes its best `top_k` among them by its own ranks, in that order. A pass's last block may hold fewer tokens.
pub fn block_choices(m: &Moe, p: &Params, hs: &[Vec<f32>], tokens: &[u32]) -> Result<Vec<Vec<usize>>> {
    let r = &m.router;
    let Some((n, c)) = r.capacity else { return err("a block's choice of a router whose tokens choose alone") };
    if n == 0 || r.top_k > c || c > m.experts || r.score != RouterScore::Sigmoid || !r.bias || r.groups.is_some() || r.routers != 1 {
        return err(format!(
            "{c} of {} experts a block of {n} tokens under {r:?}: sigmoid scores with a bias, one router, no groups, top_k at most {c}",
            m.experts
        ));
    }
    let ranks: Vec<Vec<f32>> =
        hs.iter().enumerate().map(|(t, h)| Ok(route_of(m, p, h, tokens.get(t).copied().unwrap_or(0), None)?.rank)).collect::<Result<_>>()?;
    Ok(ranks.chunks(n).flat_map(|block| capped(block, c, r.top_k)).collect())
}

/// The choices of one block's tokens from their ranks an expert: `block_choices`' rule.
pub fn capped(block: &[Vec<f32>], c: usize, top_k: usize) -> Vec<Vec<usize>> {
    let best = |v: &[f32], from: &[usize], k: usize| -> Vec<usize> {
        let mut ord = from.to_vec();
        ord.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
        ord.truncate(k);
        ord
    };
    let experts = block.first().map_or(0, Vec::len);
    let most: Vec<f32> = (0..experts).map(|e| block.iter().map(|r| r[e]).fold(f32::NEG_INFINITY, f32::max)).collect();
    let kept = best(&most, &(0..experts).collect::<Vec<_>>(), c);
    block.iter().map(|r| best(r, &kept, top_k)).collect()
}

/// One token through the MoE layer (`token`: its id, for hash routing).
pub fn moe(m: &Moe, p: &Params, x: &[f32], token: u32) -> Result<Vec<f32>> {
    Ok(moe_routed(m, p, x, token)?.0)
}

/// `moe`, the experts the router chose (hummingbird's corpus pass counts them: src/hb_usage.rs) and the choice's `margin`.
pub fn moe_routed(m: &Moe, p: &Params, x: &[f32], token: u32) -> Result<(Vec<f32>, Vec<usize>, f32)> {
    moe_taking(m, p, x, token, None).map(|(y, c)| (y, c.ids, c.gap))
}

/// The block's router alone on the input `x` (the block's normed input; `token`: its id, for hash routing), with the experts `take` in the
/// place of its own choice where given (`route_taking`): the token's routing. A check holds an engine's router to it on the engine's own
/// input row (`logits::held_on_choices`).
pub fn route_of(m: &Moe, p: &Params, x: &[f32], token: u32, take: Option<&[usize]>) -> Result<Routed> {
    let mut c = route_own(m, p, x, token, take)?;
    // (every weight times the router's learned scalar, Inkling's `gate.global_scale`)
    if m.router.learned_scale {
        let s = match p.vec("router_scale")? {
            [s] => *s,
            other => return err(format!("a router's learned scalar of {} values", other.len())),
        };
        c.w.iter_mut().for_each(|w| *w *= s);
    }
    Ok(c)
}

/// `route_of` before the router's learned scalar: with experts every token takes (`Moe::sink`), the choice is of the routed experts alone, by their sigmoid
/// scores plus the choice bias, and those experts follow the chosen ones (ids `experts` on), each chosen expert's and each of theirs weighed by its score,
/// divided by the sum over them all where the router renormalizes, times the router's scale. A choice to take (another engine's) may name those experts
/// too: they are every token's, and are not part of the choice.
fn route_own(m: &Moe, p: &Params, x: &[f32], token: u32, take: Option<&[usize]>) -> Result<Routed> {
    let logits = if m.router.rounded { p.prod_rounded("router", x)? } else { p.prod("router", x)? };
    if m.sink > 0 {
        let r = &m.router;
        if logits.len() != m.experts + m.sink || r.score != RouterScore::Sigmoid || r.routers != 1 || r.hash || r.expert_scale || m.zero_experts > 0 {
            return err(format!(
                "a router of {} logits for {} experts and {} every token takes: one router's sigmoid scores, with no hash table, scale an expert or identity experts",
                logits.len(),
                m.experts,
                m.sink
            ));
        }
        let bias = if r.bias { Some(p.vec("choice_bias")?) } else { None };
        let taken: Option<Vec<usize>> = take.map(|t| t.iter().copied().filter(|&e| e < m.experts).collect());
        let mut c = route_scaled(&Router { renorm: false, scale: 1.0, ..r.clone() }, &logits[..m.experts], bias, None, taken.as_deref(), None)?;
        let sink: Vec<f32> = logits[m.experts..].iter().map(|&l| sigmoid(l)).collect();
        let sum: f32 = c.w.iter().chain(&sink).sum();
        c.ids.extend(m.experts..m.experts + m.sink);
        c.w.extend(sink);
        // (the router's own choice holds them too, ranked past every routed expert: an engine's choice that names them is the same choice there)
        c.own.extend(m.experts..m.experts + m.sink);
        c.rank.extend(std::iter::repeat_n(f32::INFINITY, m.sink));
        c.w.iter_mut().for_each(|w| *w = if r.renorm { *w / (sum + 1e-20) } else { *w } * r.scale);
        return Ok(c);
    }
    // (experts that are the identity are scored after the routed ones: `Moe::zero_experts`)
    if logits.len() != m.router.routers.max(1) * (m.experts + m.zero_experts) {
        return err(format!(
            "a router of {} logits for {} experts and {} identity experts by {} routers",
            logits.len(),
            m.experts,
            m.zero_experts,
            m.router.routers
        ));
    }
    let hash = if m.router.hash {
        let t = p.vec("hash")?;
        let k = m.router.top_k;
        let row = token as usize * k;
        if row + k > t.len() {
            return err(format!("token {token} past the hash table"));
        }
        Some(&t[row..row + k])
    } else {
        None
    };
    let bias = if m.router.bias { Some(p.vec("choice_bias")?) } else { None };
    let scale = if m.router.expert_scale { Some(p.vec("expert_scale")?) } else { None };
    route_scaled(&m.router, &logits, bias, hash, take, scale)
}

/// `moe` with the token's experts `take` in the place of the router's own choice where given (`route_taking`), and the token's routing.
pub fn moe_taking(m: &Moe, p: &Params, x: &[f32], token: u32, take: Option<&[usize]>) -> Result<(Vec<f32>, Routed)> {
    moe_banked(m, p, None, x, token, take)
}

/// `moe_taking` of a block whose router and routed experts are another block's (`Moe::experts_from`): `bank`, that block's weights, which the router's
/// and the experts' roles are read from; the shared expert and its gate are the block's own (`own`), on its own input. With no bank the block's own
/// weights hold them all. A block that names a bank and is given none, or is given one and names none, is refused.
pub fn moe_banked(m: &Moe, own: &Params, bank: Option<&Params>, x: &[f32], token: u32, take: Option<&[usize]>) -> Result<(Vec<f32>, Routed)> {
    let p = match (m.experts_from, bank) {
        (None, None) => own,
        (Some(_), Some(b)) => b,
        (Some(j), None) => return err(format!("experts that read block {j}'s router and experts run with that block's weights (`moe_banked`)")),
        (None, Some(_)) => return err("a block of experts of its own given another block's weights"),
    };
    if m.experts_from.is_some() && (m.latent.is_some() || m.router.hash || m.out_norm.is_some()) {
        return err(
            "experts of another block's bank with a latent of their own, hash routing or a norm of each expert's output: the bank is a router and experts on \
             the model's width, whose outputs are its readers' sum as they are",
        );
    }
    let c = route_of(m, p, x, token, take)?;
    if m.zero_experts > 0 && (m.latent.is_some() || m.router.hash) {
        return err("experts that are the identity beside a latent of the experts' own or hash routing: the identity adds the block's input");
    }
    // (each expert's output normed by its own weight, Ergo's: a block of experts on the model's width alone)
    if m.out_norm.is_some() && (m.latent.is_some() || m.sink > 0) {
        return err("experts whose outputs are each normed by a weight of their own, beside a latent of the experts' own or experts every token takes");
    }
    // the experts' input: x, or its latent projection
    let z = match &m.latent {
        Some(l) => {
            let z = p.prod("latent_down", x)?;
            match l.norm_in {
                Some(n) => norm(&n, &z, p.opt("latent_norm_in"), None),
                None => z,
            }
        }
        None => x.to_vec(),
    };
    let (gu, down) = (p.w(if m.expert.gated { "experts_gate_up" } else { "experts_up" })?, p.w("experts_down")?);
    let rows = gu.len() / (m.experts * z.len());
    let out = down.len() / (m.experts * if m.expert.gated { rows / 2 } else { rows });
    let inter = if m.expert.gated { rows / 2 } else { rows };
    if rows * m.experts * z.len() != gu.len() || out * inter * m.experts != down.len() {
        return err(format!("experts of {} and {} values for {} experts on {} inputs", gu.len(), down.len(), m.experts, z.len()));
    }
    // (where the reference simulates the release's quantizations and its experts are stored quantized: their input rounded as a quantized product's, and each pair's
    // weight in its activation, which the second product's input rounds, as the release weighs it)
    let sim = p.sim > 0 && m.latent.is_none() && p.quantized.contains(if m.expert.gated { "experts_gate_up" } else { "experts_up" });
    let z = if sim { p.fp8(&z) } else { z };
    let mut acc = vec![0f64; out];
    // (the experts every token takes, `Moe::sink`: their own gated MLPs of the routed experts' kind and width, on the experts' input)
    let sink = match m.sink {
        0 => None,
        n => {
            if m.latent.is_some() || sim || m.experts_from.is_some() {
                return err("experts every token takes beside a latent of the experts' own, a simulated quantization or another block's bank");
            }
            let (sg, sd) = (p.w("sink_gate_up")?, p.w("sink_down")?);
            if sg.len() != n * rows * z.len() || sd.len() != n * out * inter {
                return err(format!("experts every token takes of {} and {} values for {n} experts of {inter} on {} inputs", sg.len(), sd.len(), z.len()));
            }
            Some((sg, sd))
        }
    };
    for (&e, &we) in c.ids.iter().zip(&c.w) {
        if let (Some((sg, sd)), true) = (&sink, e >= m.experts) {
            let j = e - m.experts;
            let first = matvec_w(sg.part(j * rows * z.len(), rows * z.len()), z.len(), &z);
            let y = finish(&m.expert, &first, |h| Ok(matvec_w(sd.part(j * out * inter, out * inter), inter, h)))?;
            acc.iter_mut().zip(&y).for_each(|(a, &v)| *a += we as f64 * v as f64);
            continue;
        }
        // (an identity expert: its weight times the block's input, `Moe::zero_experts`)
        if e >= m.experts {
            if x.len() != out {
                return err(format!("an identity expert on an input of {} values, where the experts' output is {out}", x.len()));
            }
            acc.iter_mut().zip(x).for_each(|(a, &v)| *a += we as f64 * v as f64);
            continue;
        }
        let first = matvec_w(gu.part(e * rows * z.len(), rows * z.len()), z.len(), &z);
        let dn = down.part(e * out * inter, out * inter);
        let mut y = if sim {
            finish(&m.expert, &first, |h| Ok(matvec_w(dn, inter, &p.fp8(&h.iter().map(|&v| we * v).collect::<Vec<_>>()))))?
        } else {
            finish(&m.expert, &first, |h| Ok(matvec_w(dn, inter, h)))?
        };
        if let Some(n) = m.latent.as_ref().and_then(|l| l.expert_norm) {
            y = norm(&n, &y, p.opt("expert_norm"), None);
        }
        // (the expert's output normed and times its own row of the weights, before its weight in the sum: `Moe::out_norm`)
        if let Some(n) = &m.out_norm {
            let w = p.vec("expert_out_norm")?;
            if w.len() != m.experts * out {
                return err(format!("the experts' output norms of {} values for {} experts of {out}", w.len(), m.experts));
            }
            y = norm(n, &y, Some(&w[e * out..(e + 1) * out]), None);
        }
        let we = if sim { 1.0 } else { we };
        acc.iter_mut().zip(&y).for_each(|(a, &v)| *a += we as f64 * v as f64);
    }
    let mut y: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
    if let Some(l) = &m.latent {
        if let Some(n) = l.norm_out {
            y = norm(&n, &y, p.opt("latent_norm_out"), None);
        }
        y = p.prod("latent_up", &y)?;
    }
    if let Some(s) = &m.shared {
        // (the shared expert is the block's own, whichever block's bank its routed experts are)
        let p = own;
        let mut so = mlp(s, p, "shared_", x)?;
        // (its output normed by the block's norm of each expert's output and its own weight, `Moe::out_norm`)
        if let Some(n) = &m.out_norm {
            so = norm(n, &so, Some(p.vec("shared_out_norm")?), None);
        }
        if m.shared_gate {
            let g = sigmoid(p.prod("shared_router", x)?[0]);
            so.iter_mut().for_each(|v| *v *= g);
        }
        y.iter_mut().zip(&so).for_each(|(a, &b)| *a += b);
        // (averaged: (routed + shared) / 2, the sum halved)
        if m.shared_average {
            y.iter_mut().for_each(|a| *a /= 2.0);
        }
    } else if m.shared_average {
        return err("a shared expert averaged with the routed sum, where the block has none");
    }
    Ok((y, c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::kinds::Act;
    use crate::runtime::reference::Libm;

    fn r(score: RouterScore, top_k: usize) -> Router {
        Router {
            score,
            logit_scale: 1.0,
            bias: false,
            groups: None,
            top_k,
            renorm: true,
            scale: 1.0,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        }
    }

    #[test]
    fn routing() {
        // softmax: the largest logits, weights renormed
        let (ids, w) = route(&r(RouterScore::Softmax, 2), &[0.0, 2.0, 1.0, 2.0], None, None).unwrap();
        assert_eq!(ids, [1, 3]);
        assert!((w[0] - 0.5).abs() < 1e-6 && (w[1] - 0.5).abs() < 1e-6);
        // the bias picks, the scores weigh
        let rb = Router { score: RouterScore::Sigmoid, bias: true, renorm: false, ..r(RouterScore::Sigmoid, 1) };
        let (ids, w) = route(&rb, &[1.0, 0.0], Some(&[0.0, 2.0]), None).unwrap();
        assert_eq!((ids, w), (vec![1], vec![0.5]));
        // groups: [0.9 0.8 | 0.95 0.1]: group 0 sums 1.7 against 1.05, so with one group kept expert 2 is not chosen
        let rg = Router { groups: Some((2, 1)), ..r(RouterScore::Sigmoid, 2) };
        let lg = |p: f32| (p / (1.0 - p)).lln();
        let (ids, _) = route(&rg, &[lg(0.9), lg(0.8), lg(0.95), lg(0.1)], None, None).unwrap();
        assert_eq!(ids, [0, 1]);
        // hash: the table's experts, weighed by their scores
        let rh = Router { hash: true, ..r(RouterScore::SqrtSoftplus, 2) };
        let (ids, w) = route(&rh, &[0.0, 1.0, 5.0], None, Some(&[0.0, 1.0])).unwrap();
        assert_eq!(ids, [0, 1]);
        assert!((w[0] / w[1] - (softplus(0.0) / softplus(1.0)).sqrt()).abs() < 1e-6);
    }

    /// Groups not kept at a rank of 0 (`Router::groups_zero`, A.X-K2's `masked_fill(~score_mask, 0.0)`): where every kept expert ranks above 0 the choice is
    /// the one that leaves the other groups out; where a kept expert's score plus its bias is at or below 0, an expert of a group not kept, at 0, is chosen
    /// before it, the smaller expert first, and weighed by its own score. By hand. Refused with no groups; said in a description's text only where set.
    #[test]
    fn groups_not_kept_rank_zero() {
        let lg = |p: f32| (p / (1.0 - p)).lln();
        let out = Router { bias: true, groups: Some((2, 1)), renorm: false, ..r(RouterScore::Sigmoid, 2) };
        let zero = Router { groups_zero: true, ..out.clone() };
        // (scores [0.9 0.8 | 0.95 0.1]: group 0 is kept, 1.7 against 1.05; no bias moves a rank below 0: experts 0 and 1 either way)
        let l = [lg(0.9), lg(0.8), lg(0.95), lg(0.1)];
        let none = [0.0f32; 4];
        let (a, b) = (route_scaled(&out, &l, Some(&none), None, None, None).unwrap(), route_scaled(&zero, &l, Some(&none), None, None, None).unwrap());
        assert_eq!((a.ids.clone(), a.w.clone()), (b.ids.clone(), b.w.clone()));
        assert_eq!((a.ids, &b.rank[2..]), (vec![0, 1], &[0.0f32, 0.0][..]));
        // (a bias of -0.85 on expert 1 and of 1 on expert 0: group 0 is kept still, 1.9 - 0.05 = 1.85 against 1.05, and expert 1 ranks -0.05. With the
        // other group out: experts 0 and 1. With it at 0: expert 0, then expert 2 (at 0, before expert 1 at -0.05), weighed by its own score)
        let bias = [1.0f32, -0.85, 0.0, 0.0];
        let (a, b) = (route_scaled(&out, &l, Some(&bias), None, None, None).unwrap(), route_scaled(&zero, &l, Some(&bias), None, None, None).unwrap());
        assert_eq!(a.ids, [0, 1]);
        assert_eq!((b.ids, b.w), (vec![0, 2], vec![sigmoid(l[0]), sigmoid(l[2])]));
        assert_eq!(b.rank, [sigmoid(l[0]) + 1.0, sigmoid(l[1]) - 0.85, 0.0, 0.0]);
        assert!(route_scaled(&Router { groups: None, ..zero.clone() }, &l, Some(&bias), None, None, None).is_err());
        assert!(!format!("{out:?}").contains("groups_zero") && format!("{zero:?}").ends_with("hash: false, groups_zero: true }"));
    }

    /// A choice's margin: the gap at the cut over the largest magnitude; nothing left out, infinite; a tie, 0. The router's is its rank's
    /// (the scores and the choice bias), a hash table's infinite.
    /// Two routers whose sigmoid scores add, and a learned scale an expert (ERNIE's): the score of an expert is sigmoid(l) + sigmoid(l'), the choice by
    /// the score plus the bias, the weights the chosen scores over their sum, each times its expert's own scale. By hand; and one router of the summed
    /// form with scales of one is the router it was.
    #[test]
    fn routers_whose_scores_add_and_a_scale_an_expert() {
        let two = Router { bias: true, routers: 2, expert_scale: true, ..r(RouterScore::Sigmoid, 2) };
        let (a, b) = ([0.5f32, -1.0, 2.0, 0.0], [1.5f32, 3.0, -2.0, 0.25]);
        let logits: Vec<f32> = a.iter().chain(&b).copied().collect();
        let (bias, scale) = ([0.0f32, 0.0, 0.0, 1.0], [2.0f32, 0.5, 3.0, 0.25]);
        let s: Vec<f32> = (0..4).map(|e| sigmoid(a[e]) + sigmoid(b[e])).collect();
        // (ranks: s + bias; expert 3's bias lifts it to the first place, expert 0 follows: s_0 = 1.44, s_1 = 1.22, s_2 = 1.00, s_3 + 1 = 2.06)
        let got = route_scaled(&two, &logits, Some(&bias), None, None, Some(&scale)).unwrap();
        assert_eq!(got.ids, [3, 0]);
        let sum = s[3] + s[0];
        assert_eq!(got.w, [s[3] / (sum + 1e-20) * scale[3], s[0] / (sum + 1e-20) * scale[0]]);
        assert_eq!(got.rank, (0..4).map(|e| s[e] + bias[e]).collect::<Vec<_>>());
        // (the scores add: neither router's alone makes this choice's weights, and the order of the routers is no matter to the sum of two)
        let swapped: Vec<f32> = b.iter().chain(&a).copied().collect();
        assert_eq!(route_scaled(&two, &swapped, Some(&bias), None, None, Some(&scale)).unwrap().w, got.w);
        let one = Router { routers: 1, ..two.clone() };
        assert_ne!(route_scaled(&one, &a, Some(&bias), None, None, Some(&scale)).unwrap().w, got.w);
        // (not renormed: the summed scores themselves, times the scales)
        let raw = route_scaled(&Router { renorm: false, ..two.clone() }, &logits, Some(&bias), None, None, Some(&scale)).unwrap();
        assert_eq!(raw.w, [s[3] * scale[3], s[0] * scale[0]]);
        // (scores of nothing: no weight, not a division by nothing)
        let none = route_scaled(&two, &[-200.0; 8], Some(&bias), None, None, Some(&scale)).unwrap();
        assert_eq!(none.w, [0.0, 0.0]);
        // (one router, scales of one: the router without the fields)
        let plain = Router { bias: true, ..r(RouterScore::Sigmoid, 2) };
        let ones = Router { expert_scale: true, ..plain.clone() };
        let want = route_taking(&plain, &a, Some(&bias), None, None).unwrap();
        let same = route_scaled(&ones, &a, Some(&bias), None, None, Some(&[1.0; 4])).unwrap();
        assert_eq!((same.ids, same.w), (want.ids, want.w));
        // (the kind and what it is given agree: logits of every router, a scale where the kind has one and only there)
        assert!(route_scaled(&two, &logits[..7], Some(&bias), None, None, Some(&scale)).is_err());
        assert!(route_scaled(&two, &logits, Some(&bias), None, None, None).is_err());
        assert!(route_scaled(&plain, &a, Some(&bias), None, None, Some(&scale)).is_err());
        // (said in a description's text only where set)
        assert!(!format!("{plain:?}").contains("routers") && format!("{two:?}").ends_with("hash: false, routers: 2, expert_scale: true }"));
    }

    /// A choice bias on the logits (Kolibri-1's): the experts are the largest logits plus their bias, each weighed by the sigmoid of its logit alone. By
    /// hand, where the same bias on the scores chooses otherwise: logits [2, 0, -1] and a bias [0, 1.5, 3] rank 2, 1.5 and 2 on the logits (expert 0 then 2,
    /// the smaller first of equal ones) and 0.88, 2.0 and 3.27 on the scores (2 then 1). Not renormed, the weights are the chosen sigmoids; renormed, over
    /// their sum. Refused beside several routers, groups or no bias; said in a description's text only where set.
    #[test]
    fn a_choice_bias_on_the_logits() {
        let on = Router { bias: true, renorm: false, bias_on_logits: true, ..r(RouterScore::Sigmoid, 2) };
        let (l, b) = ([2.0f32, 0.0, -1.0], [0.0f32, 1.5, 3.0]);
        let got = route_scaled(&on, &l, Some(&b), None, None, None).unwrap();
        assert_eq!((&got.ids, &got.w, &got.rank), (&vec![0, 2], &vec![sigmoid(2.0), sigmoid(-1.0)], &vec![2.0, 1.5, 2.0]));
        assert_eq!(got.gap, 0.25);
        let scores = route_scaled(&Router { bias_on_logits: false, ..on.clone() }, &l, Some(&b), None, None, None).unwrap();
        assert_eq!(scores.ids, [2, 1]);
        let renormed = route_scaled(&Router { renorm: true, ..on.clone() }, &l, Some(&b), None, None, None).unwrap();
        let sum = sigmoid(2.0) + sigmoid(-1.0);
        assert_eq!(renormed.w, [sigmoid(2.0) / (sum + 1e-20), sigmoid(-1.0) / (sum + 1e-20)]);
        // (the logits' factor scales the logit the bias is added to: at 2, logits [4, 0, -2] rank 4, 1.5 and 1)
        let scaled = route_scaled(&Router { logit_scale: 2.0, ..on.clone() }, &l, Some(&b), None, None, None).unwrap();
        assert_eq!(scaled.ids, [0, 1]);
        for bad in [Router { routers: 2, ..on.clone() }, Router { groups: Some((1, 1)), ..on.clone() }, Router { bias: false, ..on.clone() }] {
            assert!(route_scaled(&bad, &[l, l].concat(), Some(&b), None, None, None).is_err() && route_scaled(&bad, &l, Some(&b), None, None, None).is_err());
        }
        assert!(route_scaled(&on, &l, None, None, None, None).is_err());
        let plain = Router { bias_on_logits: false, ..on.clone() };
        assert!(!format!("{plain:?}").contains("bias_on_logits") && format!("{on:?}").ends_with("hash: false, bias_on_logits: true }"));
    }

    /// The experts' block reads the two routers as one stacked product and the scale as its role: the block's output is the hand-made sum of the chosen
    /// experts' outputs by the routed weights.
    #[test]
    fn a_block_of_experts_with_two_routers() {
        use crate::runtime::reference::{matvec, silu, testing::fill};
        let (d, inter, ne) = (6, 4, 4);
        let m = Moe {
            router: Router { bias: true, routers: 2, expert_scale: true, ..r(RouterScore::Sigmoid, 2) },
            experts: ne,
            expert: Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None },
            shared: None,
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        };
        let mut p = Params::new();
        p.put("router", &[2 * ne, d], fill("two.router", 2 * ne * d, -1.0, 1.0));
        p.put("choice_bias", &[ne], fill("two.bias", ne, -0.1, 0.1));
        p.put("expert_scale", &[ne], fill("two.scale", ne, 0.5, 2.0));
        p.put("experts_gate_up", &[ne, 2 * inter, d], fill("two.gu", ne * 2 * inter * d, -0.5, 0.5));
        p.put("experts_down", &[ne, d, inter], fill("two.down", ne * d * inter, -0.5, 0.5));
        let x = fill("two.x", d, -1.0, 1.0);
        let (y, c) = moe_taking(&m, &p, &x, 0, None).unwrap();
        let logits = p.prod("router", &x).unwrap();
        let want = route_scaled(&m.router, &logits, p.opt("choice_bias"), None, None, p.opt("expert_scale")).unwrap();
        assert_eq!((&c.ids, &c.w), (&want.ids, &want.w));
        let (gu, down) = (p.vec("experts_gate_up").unwrap(), p.vec("experts_down").unwrap());
        let mut acc = vec![0f64; d];
        for (&e, &w) in c.ids.iter().zip(&c.w) {
            let first = matvec(&gu[e * 2 * inter * d..][..2 * inter * d], d, &x);
            let h: Vec<f32> = (0..inter).map(|i| silu(first[i]) * first[inter + i]).collect();
            let o = matvec(&down[e * d * inter..][..d * inter], inter, &h);
            acc.iter_mut().zip(&o).for_each(|(a, &v)| *a += w as f64 * v as f64);
        }
        assert_eq!(y, acc.into_iter().map(|v| v as f32).collect::<Vec<_>>());
        // (a block without the scale's role, or with one router's rows, is refused)
        let mut q = p.clone();
        q.t.remove("expert_scale");
        assert!(moe_taking(&m, &q, &x, 0, None).is_err());
        q = p.clone();
        q.put("router", &[ne, d], fill("two.router", ne * d, -1.0, 1.0));
        assert!(moe_taking(&m, &q, &x, 0, None).is_err());
    }

    /// A puzzle Nemotron-H's layers of experts, each by its own numbers, by hand: a config whose `block_configs` gives its first layer 5 experts 4 wide,
    /// 2 a token, and its third 3 experts 6 wide, 1 a token, in one latent of 4 with one shared expert 5 wide (Nemotron 3.5 Bolt's kind of layers at
    /// toy sizes). The description gives each layer its own block, and each block's output is, by hand: the chosen experts by their sigmoid scores plus
    /// the choice bias, each weighed by its score over the chosen ones' sum times the router's scale; the input projected into the latent; each chosen
    /// expert's up product, relu(x)^2 and down product there; their weighted sum projected back; the shared expert on the full vector added. A layer
    /// run with the other's count a token gives another output.
    #[test]
    fn a_puzzles_layers_of_experts_each_by_its_own_numbers_by_hand() {
        use crate::runtime::kinds::{Body, Ffn};
        use crate::runtime::reference::{matvec, testing::fill};
        let cfg: serde_json::Value = serde_json::from_str(
            r#"{"architectures": ["NemotronHPuzzleForCausalLM"], "model_type": "nemotron_h_puzzle", "hidden_size": 8, "num_hidden_layers": 3,
            "layers_block_type": ["moe", "mamba", "moe"],
            "block_configs": [{"block_type": "moe", "n_routed_experts": 5, "moe_intermediate_size": 4, "num_experts_per_tok": 2}, {"block_type": "mamba"},
            {"block_type": "moe", "n_routed_experts": 3, "moe_intermediate_size": 6, "num_experts_per_tok": 1}],
            "vocab_size": 16, "layer_norm_epsilon": 1e-5, "max_position_embeddings": 64, "mamba_num_heads": 2, "mamba_head_dim": 4, "n_groups": 1,
            "ssm_state_size": 4, "conv_kernel": 4, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
            "moe_shared_expert_intermediate_size": 5, "moe_latent_size": 4, "routed_scaling_factor": 2.5, "norm_topk_prob": true, "n_group": 1,
            "topk_group": 1, "n_shared_experts": 1, "mlp_hidden_act": "relu2", "tie_word_embeddings": false, "eos_token_id": 2}"#,
        )
        .unwrap();
        let d = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let moes: Vec<&Moe> = d
            .desc
            .blocks
            .iter()
            .filter_map(|b| match &b.body {
                Body::Ffn(Ffn::Moe(m)) => Some(m),
                _ => None,
            })
            .collect();
        assert_eq!(moes.iter().map(|m| (m.experts, m.router.top_k, m.latent.as_ref().map(|l| l.dim))).collect::<Vec<_>>(), [(5, 2, Some(4)), (3, 1, Some(4))]);
        let (h, lat, si) = (8, 4, 5);
        let x = fill("puzzle.x", h, -1.0, 1.0);
        let relu2 = |v: f32| v.max(0.0) * v.max(0.0);
        let mut outs = Vec::new();
        // (each layer: its width inside, and the expert its choice bias puts first)
        for (k, (inter, forced)) in [(4usize, 3usize), (6, 2)].into_iter().enumerate() {
            let (m, ne) = (moes[k], moes[k].experts);
            let f = |role: &str, n: usize| fill(&format!("puzzle.{k}.{role}"), n, -0.8, 0.8);
            let (router, down_l, up_l) = (f("router", ne * h), f("latent_down", lat * h), f("latent_up", h * lat));
            let (s_up, s_down, e_up, e_down) =
                (f("shared_up", si * h), f("shared_down", h * si), f("experts_up", ne * inter * lat), f("experts_down", ne * lat * inter));
            let bias: Vec<f32> = (0..ne).map(|e| if e == forced { 3.0 } else { 0.0 }).collect();
            let mut p = Params::new();
            p.put("router", &[ne, h], router.clone());
            p.put("choice_bias", &[ne], bias);
            p.put("latent_down", &[lat, h], down_l.clone());
            p.put("latent_up", &[h, lat], up_l.clone());
            p.put("shared_up", &[si, h], s_up.clone());
            p.put("shared_down", &[h, si], s_down.clone());
            p.put("experts_up", &[ne, inter, lat], e_up.clone());
            p.put("experts_down", &[ne, lat, inter], e_down.clone());
            let (y, c) = moe_taking(m, &p, &x, 0, None).unwrap();
            // (the choice: the expert of the bias, then the best other scores, as many as the layer's own count a token)
            let score: Vec<f32> = matvec(&router, h, &x).into_iter().map(sigmoid).collect();
            let mut others: Vec<usize> = (0..ne).filter(|&e| e != forced).collect();
            others.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
            let ids: Vec<usize> = std::iter::once(forced).chain(others.into_iter().take(m.router.top_k - 1)).collect();
            assert_eq!(c.ids, ids, "layer {k}");
            let sum: f32 = ids.iter().map(|&e| score[e]).sum();
            let z = matvec(&down_l, h, &x);
            let mut routed = vec![0f32; lat];
            for (&e, &w) in ids.iter().zip(&c.w) {
                assert!((w - score[e] / (sum + 1e-20) * 2.5).abs() < 1e-6, "layer {k}, expert {e}: {w}");
                let mid: Vec<f32> = matvec(&e_up[e * inter * lat..][..inter * lat], lat, &z).into_iter().map(relu2).collect();
                let o = matvec(&e_down[e * lat * inter..][..lat * inter], inter, &mid);
                routed.iter_mut().zip(&o).for_each(|(a, v)| *a += w * v);
            }
            let back = matvec(&up_l, lat, &routed);
            let mid: Vec<f32> = matvec(&s_up, h, &x).into_iter().map(relu2).collect();
            let shared = matvec(&s_down, si, &mid);
            for (i, (got, want)) in y.iter().zip(back.iter().zip(&shared).map(|(a, b)| a + b)).enumerate() {
                assert!((got - want).abs() < 1e-5 * want.abs().max(1.0), "layer {k}, channel {i}: {got}, by hand {want}");
            }
            // (the other layer's count a token on this layer's weights is another output: the count is the layer's own)
            let other = Moe { router: Router { top_k: 3 - m.router.top_k, ..m.router.clone() }, ..m.clone() };
            let (y2, c2) = moe_taking(&other, &p, &x, 0, None).unwrap();
            assert!(c2.ids.len() != c.ids.len() && y2.iter().zip(&y).any(|(a, b)| (a - b).abs() > 1e-4), "layer {k}");
            outs.push(y);
        }
        assert_eq!((outs[0].len(), outs[1].len()), (h, h));
    }

    /// A softmax over the chosen logits alone (`RouterScore::SoftmaxChosen`, Cohere2 MoE's): the top k of the raw logits, weighed by exp(l - the largest)
    /// over the chosen ones' sum, by hand; the softmax over every expert renormalised over the chosen is the same weights within f32's rounding, and not
    /// renormalised is another function; the margin is of the raw logits. A choice bias, hash routing or two routers are refused.
    #[test]
    fn a_softmax_over_the_chosen_logits_alone() {
        let l = [0.5f32, 2.0, -1.0, 1.25, 1.0];
        let chosen = Router { renorm: false, ..r(RouterScore::SoftmaxChosen, 3) };
        let got = route_taking(&chosen, &l, None, None, None).unwrap();
        assert_eq!(got.ids, [1, 3, 4]);
        let e = [0.0f32, -0.75, -1.0].map(|x| x.lexp());
        let z: f32 = e.iter().sum();
        assert_eq!(got.w, e.iter().map(|v| v / z).collect::<Vec<_>>());
        let again = route_taking(&r(RouterScore::SoftmaxChosen, 3), &l, None, None, None).unwrap();
        assert!(again.w.iter().zip(&got.w).all(|(a, b)| (a - b).abs() < 1e-6) && (got.w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let all = route_taking(&r(RouterScore::Softmax, 3), &l, None, None, None).unwrap();
        assert!(all.ids == got.ids && all.w.iter().zip(&got.w).all(|(a, b)| (a - b).abs() < 1e-6));
        let raw = route_taking(&Router { renorm: false, ..r(RouterScore::Softmax, 3) }, &l, None, None, None).unwrap();
        assert!(raw.w.iter().zip(&got.w).all(|(a, b)| a < b));
        assert_eq!((got.rank, got.gap), (l.to_vec(), margin(&l, 3)));
        assert!(route(&r(RouterScore::SoftmaxChosen, 1), &l, Some(&[0.0; 5]), None).is_err());
        assert!(route(&Router { hash: true, ..r(RouterScore::SoftmaxChosen, 1) }, &l, None, Some(&[0.0])).is_err());
        assert!(route(&Router { routers: 2, ..r(RouterScore::SoftmaxChosen, 1) }, &[l, l].concat(), None, None).is_err());
    }

    /// A shared expert averaged with the routed sum (`Moe::shared_average`, Cohere2 MoE's "average"): the block's output is (routed + shared) / 2, half the
    /// block that adds them; said in the description's text only where set, and refused where the block has no shared expert.
    #[test]
    fn a_shared_expert_averaged_with_the_routed_sum() {
        use crate::runtime::reference::testing::fill;
        let (d, inter, ne) = (6, 4, 4);
        let silu = Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        let sum = Moe {
            router: r(RouterScore::SoftmaxChosen, 2),
            experts: ne,
            expert: silu,
            shared: Some(silu),
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        };
        let avg = Moe { shared_average: true, ..sum.clone() };
        let mut p = Params::new();
        p.put("router", &[ne, d], fill("avg.router", ne * d, -1.0, 1.0));
        p.put("experts_gate_up", &[ne, 2 * inter, d], fill("avg.gu", ne * 2 * inter * d, -0.5, 0.5));
        p.put("experts_down", &[ne, d, inter], fill("avg.down", ne * d * inter, -0.5, 0.5));
        for (role, shape) in [("shared_gate", [inter, d]), ("shared_up", [inter, d]), ("shared_down", [d, inter])] {
            p.put(role, &shape, fill(&format!("avg.{role}"), shape[0] * shape[1], -0.5, 0.5));
        }
        let x = fill("avg.x", d, -1.0, 1.0);
        let (added, _) = moe_taking(&sum, &p, &x, 0, None).unwrap();
        let (averaged, _) = moe_taking(&avg, &p, &x, 0, None).unwrap();
        assert_eq!(averaged, added.iter().map(|v| v / 2.0).collect::<Vec<_>>());
        assert!(!format!("{sum:?}").contains("shared_average") && format!("{avg:?}").ends_with("shared_average: true }"));
        assert!(moe_taking(&Moe { shared: None, ..avg }, &p, &x, 0, None).is_err());
    }

    /// A router its readers hold in bf16 (`Router::rounded`, Ergo's) by hand: the product is of the matrix's values rounded to bf16, so its scores and
    /// its choice are those of a router whose stored matrix is the rounded one; each chosen weight is then the bf16 nearest the weight that router
    /// makes. A router read as stored keeps its fp32 matrix and its fp32 weights, and the two differ.
    #[test]
    fn a_router_held_in_bf16_by_hand() {
        use crate::runtime::kinds::Norm;
        use crate::runtime::reference::bf16;
        use crate::runtime::reference::testing::fill;
        let (d, ne) = (6, 8);
        let relu2 = Mlp { act: Act::Relu2, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        let moe = |rounded: bool| Moe {
            router: Router { bias: true, scale: 2.828_427, rounded, ..r(RouterScore::Sigmoid, 3) },
            experts: ne,
            expert: relu2,
            shared: None,
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            conv: None,
            out_norm: Some(Norm::rms(1e-6)),
        };
        let w = fill("rounded.router", ne * d, -1.0, 1.0);
        let near: Vec<f32> = w.iter().map(|&v| bf16(v)).collect();
        assert!(w.iter().zip(&near).any(|(a, b)| a != b));
        let x = fill("rounded.x", d, -1.0, 1.0);
        let params = |router: &[f32]| {
            let mut p = Params::new();
            p.put("router", &[ne, d], router.to_vec());
            p.put("choice_bias", &[ne], vec![0.0; ne]);
            p
        };
        let held = route_of(&moe(true), &params(&w), &x, 0, None).unwrap();
        let stored_rounded = route_of(&moe(false), &params(&near), &x, 0, None).unwrap();
        let as_stored = route_of(&moe(false), &params(&w), &x, 0, None).unwrap();
        assert_eq!((&held.ids, &held.rank), (&stored_rounded.ids, &stored_rounded.rank));
        assert_eq!(held.w, stored_rounded.w.iter().map(|&v| bf16(v)).collect::<Vec<_>>());
        assert!(held.w.iter().all(|v| v.to_bits() & 0xffff == 0) && stored_rounded.w.iter().any(|v| v.to_bits() & 0xffff != 0));
        assert_ne!(held.rank, as_stored.rank);
        // (the description says it only where set)
        assert!(format!("{:?}", moe(true).router).contains("rounded: true") && !format!("{:?}", moe(false).router).contains("rounded"));
    }

    /// Ergo's experts whose outputs are each normed by a weight of their own (`Moe::out_norm`) by hand: the chosen experts by their sigmoid scores plus the
    /// choice bias, each weighed by its score over the chosen ones' sum times the router's scale; each expert's output (up, relu(x)^2, down) RMS-normed and
    /// times its own row of `expert_out_norm` before its weight; the shared expert's output normed and times `shared_out_norm`, then added. A weight
    /// an expert is read: two experts' rows that differ give another output than one row for both. Said in the description's text only where set, and
    /// refused beside experts every token takes.
    #[test]
    fn experts_normed_by_their_own_weights_by_hand() {
        use crate::runtime::kinds::Norm;
        use crate::runtime::reference::testing::fill;
        let (d, inter, si, ne, eps) = (6, 4, 5, 4, 1e-6);
        let relu2 = Mlp { act: Act::Relu2, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        let m = Moe {
            router: Router { bias: true, scale: 2.5, ..r(RouterScore::Sigmoid, 2) },
            experts: ne,
            expert: relu2,
            shared: Some(relu2),
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            conv: None,
            out_norm: Some(Norm::rms(eps)),
        };
        let mut p = Params::new();
        p.put("router", &[ne, d], fill("ergo.router", ne * d, -1.0, 1.0));
        p.put("choice_bias", &[ne], vec![0.0, 3.0, 0.0, 0.0]);
        p.put("experts_up", &[ne, inter, d], fill("ergo.up", ne * inter * d, -0.8, 0.8));
        p.put("experts_down", &[ne, d, inter], fill("ergo.down", ne * d * inter, -0.8, 0.8));
        p.put("expert_out_norm", &[ne, d], fill("ergo.out_norm", ne * d, 0.5, 1.5));
        p.put("shared_up", &[si, d], fill("ergo.shared_up", si * d, -0.8, 0.8));
        p.put("shared_down", &[d, si], fill("ergo.shared_down", d * si, -0.8, 0.8));
        p.put("shared_out_norm", &[d], fill("ergo.shared_out_norm", d, 0.5, 1.5));
        let x = fill("ergo.x", d, -1.0, 1.0);
        let (y, c) = moe_taking(&m, &p, &x, 0, None).unwrap();
        // (the choice: expert 1 by its bias, then the best other score; each weight its score over the two's sum, times 2.5)
        let s: Vec<f32> = p.prod("router", &x).unwrap().iter().map(|&l| sigmoid(l)).collect();
        let best = (0..ne).filter(|&e| e != 1).max_by(|&a, &b| s[a].total_cmp(&s[b]).then(b.cmp(&a))).unwrap();
        assert_eq!(c.ids, [1, best]);
        for (&e, &w) in c.ids.iter().zip(&c.w) {
            assert!((w - s[e] / (s[1] + s[best] + 1e-20) * 2.5).abs() < 1e-6, "expert {e}: {w}");
        }
        // (by hand: an MLP of no gate, the RMS norm, the weight a channel)
        let mlp_by_hand = |up: &[f32], down: &[f32], n: usize| -> Vec<f32> {
            let h: Vec<f32> = (0..n).map(|j| (0..d).map(|i| up[j * d + i] * x[i]).sum::<f32>().max(0.0).powi(2)).collect();
            (0..d).map(|i| (0..n).map(|j| down[i * n + j] * h[j]).sum::<f32>()).collect()
        };
        let normed = |v: &[f32], w: &[f32]| -> Vec<f32> {
            let r = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32 + eps).sqrt();
            v.iter().zip(w).map(|(a, b)| a * r * b).collect()
        };
        let (up, down, on) = (p.vec("experts_up").unwrap(), p.vec("experts_down").unwrap(), p.vec("expert_out_norm").unwrap());
        let expert = |e: usize| normed(&mlp_by_hand(&up[e * inter * d..][..inter * d], &down[e * d * inter..][..d * inter], inter), &on[e * d..][..d]);
        let shared = normed(&mlp_by_hand(p.vec("shared_up").unwrap(), p.vec("shared_down").unwrap(), si), p.vec("shared_out_norm").unwrap());
        let (a, b) = (expert(1), expert(best));
        for i in 0..d {
            let want = c.w[0] * a[i] + c.w[1] * b[i] + shared[i];
            assert!((y[i] - want).abs() < 1e-5, "{i}: {} {want}", y[i]);
        }
        // (each expert's own row: the first expert's row for every expert is another output)
        let mut one = p.clone();
        one.put("expert_out_norm", &[ne, d], on[..d].repeat(ne));
        assert_ne!(moe_taking(&m, &one, &x, 0, None).unwrap().0, y);
        assert!(format!("{m:?}").contains("out_norm: Norm {") && !format!("{:?}", Moe { out_norm: None, ..m.clone() }).contains("out_norm"));
        assert!(moe_taking(&Moe { sink: 1, ..m.clone() }, &p, &x, 0, None).is_err());
    }

    /// Inkling's experts every token takes (`Moe::sink`) by hand: the choice is the routed experts' alone (their sigmoid scores plus the bias), and the sink
    /// experts follow the chosen ones; every weight is its sigmoid score over the sum of them all, times the router's scale and its learned scalar; the
    /// output is the weighted sum of each one's gated MLP, the sink experts' their own matrices. A choice taken from another engine that names the sink
    /// experts too is the same choice. The dense MLP's learned scalar multiplies its output.
    #[test]
    fn experts_every_token_takes_by_hand() {
        use crate::runtime::reference::testing::fill;
        let (d, inter, ne, ns) = (6, 4, 4, 2);
        let silu = Mlp::gated(Act::Silu);
        let router = Router { bias: true, learned_scale: true, rounded: false, scale: 8.0, ..r(RouterScore::Sigmoid, 2) };
        let m = Moe {
            router,
            experts: ne,
            expert: silu,
            shared: None,
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: ns,
            out_norm: None,
            conv: None,
        };
        let mut p = Params::new();
        p.put("router", &[ne + ns, d], fill("sink.router", (ne + ns) * d, -1.0, 1.0));
        p.put("choice_bias", &[ne], vec![0.0, 0.0, 5.0, 0.0]);
        p.put("router_scale", &[1], vec![0.5]);
        for (role, n) in [("experts", ne), ("sink", ns)] {
            p.put(&format!("{role}_gate_up"), &[n, 2 * inter, d], fill(&format!("sink.{role}.gu"), n * 2 * inter * d, -0.5, 0.5));
            p.put(&format!("{role}_down"), &[n, d, inter], fill(&format!("sink.{role}.down"), n * d * inter, -0.5, 0.5));
        }
        let x = fill("sink.x", d, -1.0, 1.0);
        let (y, c) = moe_taking(&m, &p, &x, 0, None).unwrap();
        let logits = p.prod("router", &x).unwrap();
        let s: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
        // (expert 2 by its bias, then the best other routed score; the sink experts after them)
        let best = (0..ne).filter(|&e| e != 2).max_by(|&a, &b| s[a].total_cmp(&s[b]).then(b.cmp(&a))).unwrap();
        assert_eq!(c.ids, [2, best, 4, 5]);
        let sum: f32 = c.ids.iter().map(|&e| s[e]).sum();
        for (&e, &w) in c.ids.iter().zip(&c.w) {
            assert!((w - s[e] / (sum + 1e-20) * 8.0 * 0.5).abs() < 1e-6, "expert {e}: {w}");
        }
        // (each expert's MLP: the routed ones' and the sink ones' rows of their stacks)
        let one = |role: &str, j: usize| {
            let mut q = Params::new();
            q.put("gate_up", &[2 * inter, d], p.vec(&format!("{role}_gate_up")).unwrap()[j * 2 * inter * d..][..2 * inter * d].to_vec());
            q.put("down", &[d, inter], p.vec(&format!("{role}_down")).unwrap()[j * d * inter..][..d * inter].to_vec());
            mlp(&silu, &q, "", &x).unwrap()
        };
        let outs = [one("experts", 2), one("experts", best), one("sink", 0), one("sink", 1)];
        for i in 0..d {
            let want = outs.iter().zip(&c.w).map(|(o, &w)| w as f64 * o[i] as f64).sum::<f64>() as f32;
            assert!((y[i] - want).abs() < 1e-6, "{i}: {} {want}", y[i]);
        }
        // (another engine's choice naming the sink experts: the same choice, the same output)
        let (again, _) = moe_taking(&m, &p, &x, 0, Some(&[2, best, 4, 5])).unwrap();
        assert_eq!(again, y);
        assert!(format!("{m:?}").ends_with("sink: 2 }") && format!("{:?}", m.router).ends_with("learned_scale: true }"));
        // (the dense MLP's scalar)
        let mut q = Params::new();
        q.put("gate_up", &[2 * inter, d], p.vec("experts_gate_up").unwrap()[..2 * inter * d].to_vec());
        q.put("down", &[d, inter], p.vec("experts_down").unwrap()[..d * inter].to_vec());
        q.put("out_scale", &[1], vec![0.25]);
        let scaled = mlp(&Mlp { out_scale: true, ..silu }, &q, "", &x).unwrap();
        assert_eq!(scaled, mlp(&silu, &q, "", &x).unwrap().iter().map(|v| v * 0.25).collect::<Vec<_>>());
    }

    #[test]
    fn margins() {
        assert_eq!(margin(&[1.0, 4.0, 2.0], 2), 0.25);
        assert_eq!(margin(&[1.0, 4.0], 2), f32::INFINITY);
        assert_eq!(margin(&[3.0, 3.0, 1.0], 1), 0.0);
        let (_, _, g) = route_margin(&r(RouterScore::Softmax, 1), &[0.0, 1.0], None, None).unwrap();
        let p = sigmoid(1.0);
        assert!((g - (2.0 * p - 1.0) / p).abs() < 1e-6);
        let rh = Router { hash: true, ..r(RouterScore::Softmax, 1) };
        assert_eq!(route_margin(&rh, &[0.0, 1.0], None, Some(&[0.0])).unwrap().2, f32::INFINITY);
    }

    /// A choice taken in the router's place: those experts in that order, weighted by the router's rule on the token's scores; the margin
    /// and the ranks stay the router's own; a choice of another size, or naming an expert twice, is refused.
    #[test]
    fn a_choice_taken() {
        let rt = r(RouterScore::Softmax, 2);
        let l = [0.0f32, 1.0, 0.9];
        let own = route_taking(&rt, &l, None, None, None).unwrap();
        assert_eq!(own.ids, vec![1, 2]);
        assert_eq!((own.ids.clone(), own.w.clone(), own.gap), route_margin(&rt, &l, None, None).unwrap());
        assert_eq!(own.own, own.ids);
        let got = route_taking(&rt, &l, None, None, Some(&[0, 1])).unwrap();
        assert_eq!((got.ids.clone(), got.own.clone(), got.gap, &got.rank), (vec![1, 0], vec![1, 2], own.gap, &own.rank));
        // (the router's own experts in another order, and no experts: the router's own routing)
        for same in [&[2usize, 1][..], &[]] {
            let c = route_taking(&rt, &l, None, None, Some(same)).unwrap();
            assert_eq!((c.ids, c.w), (own.ids.clone(), own.w.clone()));
        }
        let s = &own.rank;
        assert!((got.w[0] - s[1] / (s[1] + s[0])).abs() < 1e-6 && (got.w[0] + got.w[1] - 1.0).abs() < 1e-6);
        // (the two choices differ by expert 2 for expert 0: their ranks' gap over the largest, which is the choice's margin here)
        assert_eq!(margin_between(s, &own.ids, &got.ids), (s[2] - s[0]) / s[1]);
        assert_eq!(margin_between(s, &own.ids, &got.ids), own.gap);
        assert_eq!(margin_between(s, &own.ids, &[2, 1]), 0.0);
        assert!(route_taking(&rt, &l, None, None, Some(&[1])).is_err());
        assert!(route_taking(&rt, &l, None, None, Some(&[1, 1])).is_err());
        assert!(route_taking(&rt, &l, None, None, Some(&[1, 3])).is_err());
    }

    /// The xIELU (Apertus's): by hand at the release's initial numbers (alpha_p = softplus^-1(0.8), alpha_n = softplus^-1(0.3), beta 0.5, eps -1e-6), on
    /// both sides of 0 and past eps; an MLP of it reads its four numbers as roles, and is refused gated or without them.
    #[test]
    fn the_xielu() {
        use crate::runtime::reference::xielu;
        let inv = |y: f32| (y.lexp() - 1.0).lln();
        let x = [inv(0.8), inv(0.3), 0.5, -1e-6];
        for (v, want) in [(2.0f32, 0.8 * 4.0 + 1.0), (0.5, 0.8 * 0.25 + 0.25), (0.0, 0.0), (-1.0, ((-1.0f32).lexp() - 1.0 + 1.0) * 0.8 - 0.5)] {
            let got = xielu(x, v);
            assert!((got - want).abs() < 1e-5, "{v}: {got}, by hand {want}");
        }
        // (past eps the exponential's argument is held at eps: expm1(-1e-6) - x, for a small x near 0 from below)
        assert!((xielu(x, -1e-8) - ((libm::expm1f(-1e-6) + 1e-8) * 0.8 - 0.5e-8)).abs() < 1e-9);
        let m = Mlp { act: Act::Xielu, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None };
        let mut p = Params::new();
        p.put("up", &[3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        p.put("down", &[2, 3], vec![1.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        for (r, v) in ["act_alpha_p", "act_alpha_n", "act_beta", "act_eps"].iter().zip(x) {
            p.put(r, &[1], vec![v]);
        }
        let y = mlp(&m, &p, "", &[2.0, -1.0]).unwrap();
        assert_eq!(y[0], xielu(x, 2.0));
        assert_eq!(y[1], (xielu(x, -1.0) as f64 + xielu(x, 1.0) as f64) as f32);
        assert!(mlp(&Mlp { gated: true, ..m }, &p, "", &[2.0, -1.0]).is_err());
        p.t.remove("act_eps");
        assert!(mlp(&m, &p, "", &[2.0, -1.0]).is_err());
        assert_eq!((m.act.name(), m.not_run(), Mlp { gated: true, ..m }.not_run()), ("xielu", None, Some(Act::XIELU_NOT_RUN)));
    }

    #[test]
    fn activations() {
        let m = Mlp { act: Act::Silu, gated: true, bias: false, clamp: Some(Clamp::Gate(1.0)), scales: None, norm: None, out_scale: false, conv: None };
        assert_eq!(activate(&m, Some(3.0), -5.0), -super::super::silu(1.0));
        // (the limit on the activated gate, Ling's: silu(3) is over 1 and held to it, where the gate held first gives silu(1); under the limit the two agree,
        // and the up is held both ways in both)
        let after = Mlp { clamp: Some(Clamp::Activated(1.0)), ..m };
        assert_eq!(activate(&after, Some(3.0), -5.0), -1.0);
        assert_eq!(activate(&after, Some(3.0), 0.25), 0.25);
        assert_eq!(activate(&after, Some(0.5), 0.25), activate(&m, Some(0.5), 0.25));
        assert_eq!(activate(&after, Some(-2.0), 7.0), super::super::silu(-2.0));
        assert_eq!((format!("{:?}", m.clamp), format!("{:?}", after.clamp)), ("Some(1.0)".to_string(), "Some(Activated(1.0))".to_string()));
        let k = Mlp { act: Act::Situ { beta: 4.0, linear: 25.0 }, ..m };
        // the kimi_ref formula
        let want = 4.0 * (0.5f32 / 4.0).ltanh() * sigmoid(0.5) * 25.0 * (2.0f32 / 25.0).ltanh();
        assert!((activate(&Mlp { clamp: None, ..k }, Some(0.5), 2.0) - want).abs() < 1e-6);
        let r2 = Mlp { act: Act::Relu2, gated: false, ..m };
        assert_eq!((activate(&r2, None, -1.0), activate(&r2, None, 3.0)), (0.0, 9.0));
        // (the gpt-oss SwiGLU, MiniMax M3's at alpha 1.702 and a limit of 7: min(g, 7) sigmoid(1.702 min(g, 7)) (clamp(u, -7, 7) + 1); the gate is held above
        // only, the shifted up reaches -6 and 8, and an up of -1 gives nothing)
        let oai = Mlp { act: Act::SwigluOai { alpha: 1.702 }, clamp: Some(Clamp::Gate(7.0)), ..m };
        let half = |g: f32| g / (1.0 + (-1.702 * g).lexp());
        for (g, u, want) in [
            (0.5f32, 2.0f32, half(0.5) * 3.0),
            (9.0, 2.0, half(7.0) * 3.0),
            (-9.0, 2.0, half(-9.0) * 3.0),
            (0.5, 20.0, half(0.5) * 8.0),
            (0.5, -20.0, half(0.5) * -6.0),
        ] {
            let got = activate(&oai, Some(g), u);
            assert!((got - want).abs() <= 1e-6 * want.abs().max(1.0), "gate {g}, up {u}: {got}, by hand {want}");
        }
        assert_eq!(activate(&oai, Some(3.0), -1.0), 0.0);
        // (at alpha 1 its gate is SiLU's, and the shift is what is left: silu(g) (u + 1))
        let one = Mlp { act: Act::SwigluOai { alpha: 1.0 }, clamp: None, ..m };
        assert_eq!(activate(&one, Some(0.75), 2.0), super::super::silu(0.75) * 3.0);
        // (the executor runs it gated, the limit on the gate before the activation or none; the other forms are refused by name)
        assert_eq!((oai.not_run(), one.not_run(), m.not_run()), (None, None, None));
        let held_after = Mlp { clamp: Some(Clamp::Activated(7.0)), ..oai };
        assert_eq!((held_after.not_run(), Mlp { gated: false, ..oai }.not_run()), (Some(Act::SWIGLU_OAI_NOT_RUN), Some(Act::SWIGLU_OAI_NOT_RUN)));
        assert_eq!(oai.act.name(), "swigluoai");
    }
}
