//! MHA, GQA and MQA attention (`kinds::Attn`): full or sliding window, optional q/k/v norms, rope (full, partial, proportional or none),
//! learned sinks, a score soft-cap, a factor on the values, an output gate (a value a channel, or one a head), and the rounding points of `kinds::AttnRounding`. Query head h reads KV head
//! h / (heads / kv_heads). One token at a time against the sequence's cache; a prompt is its tokens in order. With Ibis's indexer
//! (`IndexForm::Mean`) a query attends only to the tokens it picks (`mean_picks`); with MiniMax M3's (`IndexForm::Max`) each KV head's queries attend
//! only to the tokens of the blocks that head's index query keeps (`max_picks`). A window that keeps the prompt (`Attn::prompt_kept`) reads the sequence's
//! prompt length from its cache (`KvCache::prompt`). With DASH's router (`IndexForm::Dash`) a query attends to its local window and to the remote blocks the router reads, each
//! with a bias (`dash_picks`). With Step5's indexer (`IndexForm::Regions`) each KV head's queries attend to the query's own region of positions and to
//! the closed regions that head's index heads keep by their summaries' weighted scores (`region_choices`).

use super::Libm;
use super::{act, bf16, dot, norm::norm, rope, softmax, Params};
use crate::ffi::{err, Result};
use crate::runtime::kinds::{Attn, AttnRounding, Dash, GateFrom, IndexForm, Indexer, L2Clip, Norm, NormKind, NormWeight, Rope, RopeStyle};

/// A sequence's keys and values in one layer, each after its norm and rope, with their positions; with an indexer, each token's indexer key (Ibis's:
/// raw; the block-max indexer's: normed and rotated at the token's position), and how near the last query's picks were to another (`ffn::margin`).
/// With the block-max indexer, where a check asks: `take`, a list a KV head of the picks of the queries to come, each query's in turn, in the place of
/// that index head's own (another engine's: the entries the head's queries attend to; an empty list, or none left: the head's own); and `picked`, a
/// list a KV head of each query's record in turn (`mla::Picked`: the entries taken, the head's own, its blocks' scores). An indexer that makes one choice
/// for every head (Ibis's, DASH's router) has the first list of each alone.
#[derive(Clone, Default)]
pub struct KvCache {
    pub pos: Vec<u32>,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub ikey: Vec<Vec<f32>>,
    /// With the regions indexer (`IndexForm::Regions`): each token's gate, a value a channel of its key, as its product made it (a region's summary is
    /// its keys weighed by the softmax of these, `region_summary`). Empty with any other indexer.
    pub igate: Vec<Vec<f32>>,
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
    /// With DASH's router (`IndexForm::Dash`): what the sequence's last query read (`DashRead`: its keys, their biases, the blocks and their priors).
    pub dash: Option<DashRead>,
    /// Of an attention that computes in f32 and keeps bf16 (`AttnRounding::Kept`), where a check asks: `kept`, the key and the value another engine kept of
    /// each token to come, each token's in turn, which stand in the place of the rounding of the reference's own (none left: its own); and `made`, each
    /// token's key and value as the reference made them, before any rounding, which the check holds the other engine's to (`testing::rounds_to`).
    pub kept: std::collections::VecDeque<(Vec<f32>, Vec<f32>)>,
    pub made: Option<Vec<(Vec<f32>, Vec<f32>)>>,
    /// The same of the regions indexer's key and gate: `ikept`, those another engine kept of each token to come, in the place of the reference's own; and
    /// `imade`, what the reference made of each token's (`RegionMade`), which the check holds the other engine's to.
    pub ikept: std::collections::VecDeque<(Vec<f32>, Vec<f32>)>,
    pub imade: Option<Vec<RegionMade>>,
    /// The input is read both ways (an embedding model's pass, `model::RefModel::hidden_rows`): a query reads every key of the cache, those at positions
    /// after its own too, within its window on either side where the window is two-sided (`Attn::two_sided`). False: a key at or before the query alone.
    pub both: bool,
}

/// Whether the query at position `pos` attends to the key at position `key` (at or before it) under the attention's window: every key with none; the last
/// `window` positions, the query's own among them; and where the window keeps the prompt (`Attn::prompt_kept`), the keys of the sequence's prompt too
/// (`prompt` its length; None: every token so far is the prompt's). An attention over whole blocks (`Attn::block`): the keys up to the end of the query's block.
pub fn in_window(a: &Attn, prompt: Option<u32>, pos: u32, key: u32) -> bool {
    // (whole blocks, `Attn::block`: every key up to the end of the query's own block)
    if let Some(n) = a.block {
        return key / n as u32 <= pos / n as u32;
    }
    match a.window {
        None => true,
        // (a two-sided window, EmbeddingGemma 2's: the key's distance either way, the keys after the query read in a pass that reads both ways)
        Some(w) if a.two_sided => pos.abs_diff(key) < w as u32,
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
/// the choice was to another, and each complete pool's score (none where every one is kept).
fn mean_picks(
    ix: &Indexer,
    knorm: &Norm,
    p: &Params,
    c: &KvCache,
    seen: &[usize],
    q: &[f32],
    rot: &Rot,
    r16: &dyn Fn(f32) -> f32,
    rope16: RopeArith,
) -> Result<super::mla::Picked> {
    let (b, dim) = (ix.block.max(1), ix.head_dim);
    let (pools, keep) = (seen.len() / b, ix.top_k / b);
    if pools <= keep {
        return Ok(super::mla::Picked { picks: seen.to_vec(), own: seen.to_vec(), gap: f32::INFINITY, score: Vec::new(), block: b });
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
    Ok(super::mla::Picked { picks: out.clone(), own: out, gap: super::ffn::margin(&score, keep), score, block: b })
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

/// A closed region's summary of the regions indexer (`IndexForm::Regions`), as the family's release computes and holds it: a channel at a time, the
/// sum of its tokens' `keys` (each normed and turned at its own position, bf16) weighed by the softmax over those tokens of their `gates`' values in
/// that channel (bf16), the tokens in the order of their positions. In f32: every gate less the region's largest gate of any channel, the weights
/// their exponentials, the weighted sum over the weights' sum held to 1e-20 at least; a channel whose weights are all 0 there (its gates all some
/// hundred below that largest one) is 0. Then rounded to bf16, and that to E4M3 (`region_e4m3`).
pub fn region_summary(keys: &[&[f32]], gates: &[&[f32]]) -> Vec<f32> {
    let dim = keys.first().map_or(0, |k| k.len());
    let top = gates.iter().flat_map(|g| g.iter().copied()).fold(f32::NEG_INFINITY, f32::max);
    (0..dim)
        .map(|ch| {
            let e: Vec<f32> = gates.iter().map(|g| (g[ch] - top).lexp()).collect();
            let total: f32 = e.iter().sum();
            let sum: f32 = keys.iter().zip(&e).map(|(k, &w)| w * k[ch]).sum();
            region_e4m3(bf16(if total > 0.0 { sum / total.max(1e-20) } else { 0.0 }))
        })
        .collect()
}

/// The regions indexer's key under its LayerNorm `n`, as the family's release computes it in f32: the mean of the values, the variance their mean
/// square less the mean's square (not the mean of the squared differences: another f32), each value less the mean over the root of the variance plus
/// eps, times its weight `w`, plus its bias `b`.
pub fn region_key_norm(n: &Norm, x: &[f32], w: Option<&[f32]>, b: &[f32]) -> Vec<f32> {
    let dim = x.len() as f32;
    let mean = x.iter().sum::<f32>() / dim;
    let r = 1.0 / (x.iter().map(|&v| v * v).sum::<f32>() / dim - mean * mean + n.eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let y = (v - mean) * r;
            w.map_or(y, |w| y * if n.weight == NormWeight::Plain { w[i] } else { 1.0 + w[i] }) + b[i]
        })
        .collect()
}

/// How the regions indexer makes a token's key of its product: the norm with its weight and bias, and the rotary of its first channels.
#[derive(Clone)]
pub struct RegionKey {
    norm: Norm,
    w: Option<Vec<f32>>,
    b: Vec<f32>,
    rope: Rope,
    inv: Vec<f32>,
    af: f32,
}

impl RegionKey {
    /// The product's values `raw` normed, before any rounding.
    fn normed(&self, raw: &[f32]) -> Vec<f32> {
        match self.norm.kind {
            NormKind::Layer => region_key_norm(&self.norm, raw, self.w.as_deref(), &self.b),
            _ => norm(&self.norm, raw, self.w.as_deref(), None),
        }
    }

    /// The normed values `x` (bf16) turned at position `pos`, before the last rounding.
    fn turned(&self, x: &[f32], pos: u32) -> Vec<f32> {
        let mut x = x.to_vec();
        rope::apply_bf16_table(&self.rope, &self.inv, self.af, &mut x, pos);
        x
    }

    /// The key of the product's values `raw` (bf16) at position `pos`: normed, rounded, turned and rounded again.
    fn key(&self, raw: &[f32], pos: u32) -> Vec<f32> {
        let y: Vec<f32> = self.normed(raw).into_iter().map(bf16).collect();
        self.turned(&y, pos).into_iter().map(bf16).collect()
    }
}

/// What the reference made of a token's key and gate for the regions indexer, before any rounding: the two products, and how the key goes on from its.
#[derive(Clone)]
#[cfg_attr(not(any(test, feature = "dev")), allow(dead_code))]
pub struct RegionMade {
    pub key: Vec<f32>,
    pub gate: Vec<f32>,
    how: RegionKey,
    pos: u32,
}

impl RegionMade {
    /// The key where value `i` of the product is rounded to the bf16 on the other side of it.
    #[cfg(test)]
    pub fn other(&self, i: usize) -> Vec<f32> {
        let mut raw: Vec<f32> = self.key.iter().map(|&x| bf16(x)).collect();
        let away = if (raw[i] < self.key[i]) == (raw[i] > 0.0) { 0x1_0000 } else { -0x1_0000 };
        raw[i] = f32::from_bits((raw[i].to_bits() as i32 + away) as u32);
        self.how.key(&raw, self.pos)
    }

    /// Whether `kept`, a key another engine keeps, is one that right roundings make of this product, where the two engines' products lie within `near` of
    /// each other. The key is rounded three times (the product, the normed values, the turned ones), and the norm reads all of a row: one value of the
    /// product that lies at the middle of two bf16 and goes the other way moves every channel a little, and those near a middle of their own by a step
    /// or, turned with a larger one, by several. So each value of the product within `near` of a middle is taken both ways, each choice of them all is
    /// normed, and `kept` has to be, whole, what one of them gives: every channel, and every pair that turns, by `testing::rounds_to`. A value so close to 0
    /// that bf16's own steps are smaller than what the two engines differ by is any value within that. A row with more than sixteen values at a middle
    /// is refused, untried.
    #[cfg(any(test, feature = "dev"))]
    pub fn makes(&self, kept: &[f32], near: f32) -> bool {
        use super::testing::{f32_sums_apart, rounds_to};
        let dim = self.key.len();
        let two = |x: f32, near: f32| (bf16(x - near), bf16(x + near));
        let most = |x: &[f32]| x.iter().fold(0f32, |a, v| a.max(v.abs()));
        // (how far apart the two ends are where they lie close to 0, and not at a middle)
        let loose = |(a, b): (f32, f32), near: f32| if b - a <= 4.0 * near { b - a } else { 0.0 };
        let raw: Vec<(f32, f32)> = self.key.iter().map(|&x| two(x, near)).collect();
        let open: Vec<usize> = (0..dim).filter(|&i| raw[i].0 != raw[i].1 && loose(raw[i], near) == 0.0).collect();
        // (how far the values close to 0 move each channel of the norm, whose mean and variance read them too: each one's own move, all of them added)
        let low: Vec<f32> = raw.iter().map(|r| r.0).collect();
        let from = self.how.normed(&low);
        let mut moved = vec![0f32; dim];
        for j in (0..dim).filter(|&j| loose(raw[j], near) > 0.0) {
            let mut x = low.clone();
            x[j] = raw[j].1;
            moved.iter_mut().zip(self.how.normed(&x).iter().zip(&from)).for_each(|(m, (a, b))| *m += (a - b).abs());
        }
        if kept.len() != dim || open.len() > 16 {
            return false;
        }
        let half = self.how.rope.freqs;
        (0..1usize << open.len()).any(|way| {
            let mut x = low.clone();
            open.iter().enumerate().filter(|(b, _)| way >> b & 1 == 1).for_each(|(_, &i)| x[i] = raw[i].1);
            let y = self.how.normed(&x);
            // (the norm's two sums over the row, the mean's and the variance's)
            let sums = f32_sums_apart(2, dim, most(&y));
            let by = |i: usize| sums + moved[i];
            // (the first and the second channel of each pair rounded either way: four rows)
            let rows: Vec<Vec<f32>> = (0..4)
                .map(|w| {
                    let side = |i: usize| if i < half { w & 1 } else { w >> 1 };
                    let x: Vec<f32> = y.iter().enumerate().map(|(i, &v)| if side(i) == 0 { two(v, by(i)).0 } else { two(v, by(i)).1 }).collect();
                    self.how.turned(&x, self.pos)
                })
                .collect();
            // (a turn is two products and their sum)
            let turn = f32_sums_apart(1, 2, most(&y));
            let own = |i: usize| loose(two(y[i], by(i)), by(i));
            let slack = |i: usize| own(i) + if i < 2 * half { own((i + half) % (2 * half)) } else { 0.0 };
            let is = |row: &[f32], i: usize| rounds_to(kept[i], row[i], turn + slack(i));
            (0..half).all(|i| rows.iter().any(|r| is(r, i) && is(r, i + half))) && (2 * half..dim).all(|i| rows.iter().any(|r| is(r, i)))
        })
    }
}

/// The regions indexer's FP8: a bf16 value as the E4M3 value nearest it (no scale; a tie to the value whose last fraction bit is 0; 448 and more
/// in size is 448, a size of 2^-10 or less 0, the sign kept: `glyd_gpu::fp8::to_e4m3`, whose table of the format's values is the one the FP8
/// matrices are read by). What a region's summary is held as and what a query is scored as (`kinds::IndexForm::Regions`).
pub fn region_e4m3(x: f32) -> f32 {
    glyd_gpu::fp8::round_e4m3(x)
}

/// Which of the cache's entries each KV head's queries attend to with the regions indexer (`IndexForm::Regions`, `ix`; `groups` the attention's KV
/// heads): for the token at `pos`, `q` its normed and turned index queries and `w` its heads' weights as their product made them; the cache's `ikey`
/// and `igate` every token's turned key and gate, this token's among them. A token is in region position / `block`; the regions before the query's own
/// are closed, each one key (`region_summary`). Group g (index heads g heads / groups .. (g + 1) heads / groups) scores a closed region by
/// sum_h w_h (heads / groups)^-0.5 relu(q_h . summary), keeps the `top_k / block` best (every one while they number no more; equal scores keep the
/// earlier region) and the query's own region whatever it would score: the entries at or before `pos` of those regions, in order.
///
/// A record a group (`mla::Picked`): the entries it keeps (`own`, and `picks` the same), how near its choice of closed regions was to another (`gap`;
/// infinite where every one is kept) and, where the sequence's entries are its positions from 0 on, each closed region's score, so that another choice
/// of closed regions is judged by them (`Picked::margin_between`); the query's own region, whole or not, is no pool of the record: its entries are
/// past the pools, and in every choice.
pub fn region_choices(ix: &Indexer, groups: usize, c: &KvCache, q: &[f32], w: &[f32], pos: u32) -> Result<Vec<super::mla::Picked>> {
    use super::mla::Picked;
    let (b, dim) = (ix.block, ix.head_dim);
    if b == 0 || groups == 0 || ix.heads % groups != 0 || ix.top_k == 0 || ix.top_k % b != 0 {
        return err(format!(
            "attention: a regions indexer of {} heads for {groups} KV heads that keeps {} tokens in regions of {b}: whole groups of heads, whole regions, \
             one at least",
            ix.heads, ix.top_k
        ));
    }
    if c.ikey.len() != c.pos.len() || c.igate.len() != c.pos.len() || q.len() != ix.heads * dim || w.len() != ix.heads {
        return err(format!(
            "attention: a regions indexer of {} query values and {} weights for {} heads of {dim}, {} keys and {} gates for {} tokens",
            q.len(),
            w.len(),
            ix.heads,
            c.ikey.len(),
            c.igate.len(),
            c.pos.len()
        ));
    }
    let (per, keep, own) = (ix.heads / groups, ix.top_k / b, pos as usize / b);
    let at = |t: usize| c.pos[t] as usize;
    // (the closed regions before the query's own, each its tokens in the order of their positions)
    let mut closed: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for t in (0..c.pos.len()).filter(|&t| at(t) / b < own) {
        closed.entry(at(t) / b).or_default().push(t);
    }
    let mut summary = Vec::with_capacity(closed.len());
    for (r, toks) in closed.iter_mut() {
        toks.sort_by_key(|&t| at(t));
        if toks.len() != b || toks.iter().enumerate().any(|(i, &t)| at(t) != r * b + i) {
            return err(format!("attention: region {r} before position {pos} holds {} keys, where a closed region is its {b} positions' keys", toks.len()));
        }
        let (keys, gates): (Vec<&[f32]>, Vec<&[f32]>) = toks.iter().map(|&t| (&c.ikey[t][..], &c.igate[t][..])).unzip();
        summary.push(region_summary(&keys, &gates));
    }
    let regions: Vec<usize> = closed.keys().copied().collect();
    // (the closed regions as a record's pools, where an entry is its position: regions 0 .. pos / block, each of `block` entries)
    let whole = c.pos.iter().enumerate().all(|(i, &p)| p as usize == i) && regions.len() == own;
    let mut out = Vec::with_capacity(groups);
    for g in 0..groups {
        let (score, kept) = region_scores(per, dim, keep, &q[g * per * dim..][..per * dim], &w[g * per..][..per], &summary);
        let kept: Vec<usize> = kept.into_iter().map(|i| regions[i]).collect();
        let picks: Vec<usize> = (0..c.pos.len()).filter(|&t| at(t) <= pos as usize && (at(t) / b == own || kept.contains(&(at(t) / b)))).collect();
        let judged = if whole { score.clone() } else { Vec::new() };
        out.push(Picked { picks: picks.clone(), own: picks, gap: super::ffn::margin(&score, keep), score: judged, block: b });
    }
    Ok(out)
}

/// One key-value head's scores of the closed regions' `summary` and the `keep` it keeps (`region_choices`' rule): region j scores
/// sum_h w_h per^-0.5 relu(q_h . summary_j) over the head's `per` index heads (`q` their queries of `dim` each, `w` their weights), the queries and
/// the summaries as their E4M3 values (`region_e4m3`: a summary is held so, and one given otherwise is rounded here), the products and the sums
/// f32, the channels in order and the heads in theirs; the best `keep`, equal scores the earlier region first, in the order kept.
fn region_scores(per: usize, dim: usize, keep: usize, q: &[f32], w: &[f32], summary: &[Vec<f32>]) -> (Vec<f32>, Vec<usize>) {
    let by = 1.0 / (per as f32).sqrt();
    let q: Vec<f32> = q.iter().map(|&v| region_e4m3(v)).collect();
    let score: Vec<f32> = summary
        .iter()
        .map(|s| {
            let s: Vec<f32> = s.iter().map(|&v| region_e4m3(v)).collect();
            (0..per).map(|h| w[h] * by * dot(&q[h * dim..][..dim], &s).max(0.0)).sum::<f32>()
        })
        .collect();
    let mut ord: Vec<usize> = (0..summary.len()).collect();
    ord.sort_by(|&x, &y| score[y].total_cmp(&score[x]).then(x.cmp(&y)));
    ord.truncate(keep);
    (score, ord)
}

/// `region_choices`' rule for one key-value head on another engine's inputs (`dynamic::PickTrace` of a regions pick): the head's index queries `q`
/// (its `w.len()` heads of `ix.head_dim`, normed and turned), their weights `w`, and the summaries `summary` of the closed regions as that engine
/// held them, region j the positions j block .. (j + 1) block of a sequence from 0; for the query at `pos`, among the regions closed before its
/// own. The positions it attends to, as `region_choices` records them: what a check judges that engine's pick by.
pub fn regions_on(ix: &Indexer, q: &[f32], w: &[f32], summary: &[Vec<f32>], pos: usize) -> super::mla::Picked {
    let (b, dim, per) = (ix.block.max(1), ix.head_dim, w.len());
    let (own, keep) = (pos / b, ix.top_k / b);
    let closed = &summary[..own.min(summary.len())];
    let (score, kept) = region_scores(per, dim, keep, q, w, closed);
    let picks: Vec<usize> = (0..=pos).filter(|&j| j / b == own || kept.contains(&(j / b))).collect();
    super::mla::Picked { picks: picks.clone(), own: picks, gap: super::ffn::margin(&score, keep), score, block: b }
}

/// The bound DASH's router holds its values and scores to (the readers' activation clamp).
pub const DASH_CLAMP: f32 = 1e4;

/// The 1.5-entmax of the scores `x` (`kinds::Dash`): z = (x - max x) / 2, then max(z - tau, 0)^2 with tau the threshold at which they sum to 1, found
/// as the readers find it: over the values sorted from the largest, at each count k the running mean m and mean square s give
/// tau_k = m - sqrt(max((1 - k (s - m^2)) / k, 0)); the support is the count of k with tau_k <= the k-th value (at least 1), and tau the support's. In f32.
pub fn entmax15(x: &[f32]) -> Vec<f32> {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: Vec<f32> = x.iter().map(|&v| (v - top) / 2.0).collect();
    let mut sorted = z.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let (mut sum, mut sq, mut support, mut taus) = (0f32, 0f32, 0usize, Vec::with_capacity(z.len()));
    for (i, &v) in sorted.iter().enumerate() {
        let k = (i + 1) as f32;
        sum += v;
        sq += v * v;
        let (mean, mean_sq) = (sum / k, sq / k);
        let tau = mean - ((1.0 - k * (mean_sq - mean * mean)) / k).max(0.0).sqrt();
        support += usize::from(tau <= v);
        taus.push(tau);
    }
    let Some(&tau) = taus.get(support.max(1) - 1) else { return Vec::new() };
    z.iter().map(|&v| (v - tau).max(0.0) * (v - tau).max(0.0)).collect()
}

/// A token's router query or key of DASH (`kinds::Dash`) from its product `prod`, rounded where the family's reader rounds (vLLM's, whose router's
/// tensors are the model's bf16): the product's values to bf16; their norm `n` with the weight `w`, in f32, held to +-`DASH_CLAMP` and rounded to bf16;
/// and the rotary at `pos` in bf16 arithmetic (`rope::apply_bf16`: the cos and sin rounded to bf16, each product rounded and their sum rounded). What
/// is made of the rows after (`dash_summary`, the scores, `entmax15`, the priors, their logs and the biases) is f32 and rounded nowhere.
pub fn dash_router_row(n: &Norm, w: &[f32], r: &Rope, inv: &[f32], af: f32, prod: &[f32], pos: u32) -> Vec<f32> {
    let x: Vec<f32> = prod.iter().map(|&v| bf16(v)).collect();
    let mut y: Vec<f32> = norm(n, &x, Some(w), None).into_iter().map(|v| bf16(v.clamp(-DASH_CLAMP, DASH_CLAMP))).collect();
    rope::apply_bf16(r, inv, af, &mut y, pos);
    y
}

/// A block's summary of DASH's router (`kinds::Dash`): the weighted mean of its `keys` (each a token's normed and turned router key), the weights the
/// softmax over them of (key . `cls`) / sqrt(dim) held to +-`DASH_CLAMP`, their sum held to 1e-6 at least. In f32.
pub fn dash_summary(keys: &[&[f32]], cls: &[f32]) -> Vec<f32> {
    let inv = 1.0 / (cls.len() as f32).sqrt();
    let logit: Vec<f32> = keys.iter().map(|k| (dot(k, cls) * inv).clamp(-DASH_CLAMP, DASH_CLAMP)).collect();
    let top = logit.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logit.iter().map(|&l| (l - top).lexp()).collect();
    let total = e.iter().sum::<f32>().max(1e-6);
    (0..cls.len()).map(|ch| keys.iter().zip(&e).map(|(k, &w)| w / total * k[ch]).sum::<f32>()).collect()
}

/// The remote blocks DASH's router reads of the `scored` ones ((block, its summary's score held to +-`DASH_CLAMP`), `kinds::Dash`), `keep` at most:
/// each (block, prior, bias), in the blocks' order. The scores times `scale` / sqrt(`dim`); the `top_m` best (equal scores: the earlier block) take
/// their 1.5-entmax prior; the `keep` best of those are read, each with the bias (ln max(prior, floor) - the mean of those logs) / sigma. With them, how
/// near the choice was to another (`ffn::margin` of the scaled scores at `top_m` and, among those, at `keep`: the lesser).
pub fn dash_route(d: &Dash, dim: usize, keep: usize, scored: &[(usize, f32)]) -> (Vec<(usize, f32, f32)>, f32) {
    let (read, gap, _) = dash_route_taking(d, dim, keep, scored, None).expect("the router's own choice");
    (read, gap)
}

/// `dash_route`, reading the blocks `given` (a check's: another engine's choice, in the blocks' order) in the place of the router's own where they are
/// given: each with the prior the router's own scores give it (0 for one that is not among the `top_m` best, read at the floor all the same), and the
/// bias of those. As many as the router would read, each one scored: else refused. With the blocks read and the choice's margin, the blocks the router
/// reads by itself, in their order.
#[allow(clippy::type_complexity)]
pub fn dash_route_taking(
    d: &Dash,
    dim: usize,
    keep: usize,
    scored: &[(usize, f32)],
    given: Option<&[usize]>,
) -> Result<(Vec<(usize, f32, f32)>, f32, Vec<usize>)> {
    let by = d.scale / (dim as f32).sqrt();
    let mut x: Vec<(usize, f32)> = scored.iter().map(|&(b, s)| (b, s * by)).collect();
    let all: Vec<f32> = x.iter().map(|v| v.1).collect();
    x.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    x.truncate(d.top_m);
    let top: Vec<f32> = x.iter().map(|v| v.1).collect();
    let prior = entmax15(&top);
    let n = keep.min(x.len());
    let mut own: Vec<usize> = x[..n].iter().map(|v| v.0).collect();
    own.sort_unstable();
    let chosen: Vec<(usize, f32)> = match given {
        None => (0..n).map(|i| (x[i].0, prior[i])).collect(),
        Some(g) => {
            if g.len() != n || g.windows(2).any(|w| w[0] >= w[1]) || g.iter().any(|b| !scored.iter().any(|s| s.0 == *b)) {
                return err(format!(
                    "attention: blocks {g:?} given a DASH router that reads {n} of {} remote blocks: that many of them, in order",
                    scored.len()
                ));
            }
            g.iter().map(|&b| (b, x.iter().position(|v| v.0 == b).map_or(0.0, |i| prior[i]))).collect()
        }
    };
    let logp: Vec<f32> = chosen.iter().map(|&(_, p)| p.max(d.floor).lln()).collect();
    let mean = logp.iter().sum::<f32>() / n.max(1) as f32;
    let mut read: Vec<(usize, f32, f32)> = chosen.iter().zip(&logp).map(|(&(b, p), &lp)| (b, p, (lp - mean) / d.sigma)).collect();
    read.sort_by_key(|r| r.0);
    Ok((read, super::ffn::margin(&all, d.top_m).min(super::ffn::margin(&top, keep)), own))
}

/// What the query at `pos` attends to with DASH (`kinds::Dash`, `ix` its indexer; `q` the query's normed and turned router query, the cache's `ikey`
/// each token's normed and turned router key, `cls` the role `index_cls`): the cache entries, in order, each with the bias its score takes (a remote
/// block's; 0 in the local window); the blocks read as `dash_route` gives them; and how near the choice was to another. `prompt`: the length of the
/// sequence's prompt where the attention's window keeps it (the keys from it on are no remote keys); None: every key at or before the query may be one.
#[derive(Debug, Clone)]
pub struct DashRead {
    pub picks: Vec<usize>,
    pub bias: Vec<f32>,
    pub blocks: Vec<(usize, f32, f32)>,
    pub gap: f32,
    /// The blocks the router reads by itself, in order (`blocks`' but where a check gave others), and each remote block's score as the entmax takes
    /// it (times the layer's scale over sqrt(dim)), by block.
    pub own: Vec<usize>,
    pub scores: Vec<(usize, f32)>,
}

impl DashRead {
    /// The choice as a check's record of it (`mla::Picked`), a pool a remote block (`block` 1): the blocks read, the router's own, the margin, and
    /// each remote block's score where they are the blocks from 0 on (a sequence from its first position; none else, and a choice apart is then no tie).
    pub fn record(&self) -> super::mla::Picked {
        let whole = self.scores.iter().enumerate().all(|(i, s)| s.0 == i);
        super::mla::Picked {
            picks: self.blocks.iter().map(|r| r.0).collect(),
            own: self.own.clone(),
            gap: self.gap,
            score: if whole { self.scores.iter().map(|s| s.1).collect() } else { Vec::new() },
            block: 1,
        }
    }
}

pub fn dash_picks(ix: &Indexer, d: &Dash, cls: &[f32], c: &KvCache, q: &[f32], pos: u32, prompt: Option<u32>) -> Result<DashRead> {
    dash_picks_taking(ix, d, cls, c, q, pos, prompt, None)
}

/// `dash_picks` on another engine's inputs (`dynamic::PickTrace` of a DASH pick): the row's router query `q`, the learned vector `cls` and the tokens'
/// router keys `keys` as that engine held them, key j the position j of a sequence from 0, for the query at `pos` under the prompt length `prompt`
/// (None: every key may be remote). The record of the router's choice there (`DashRead::record`): what a check judges that engine's blocks by. None
/// where the inputs are not a router's (`dash_picks` refuses them).
pub fn dash_on(ix: &Indexer, d: &Dash, q: &[f32], cls: &[f32], keys: &[Vec<f32>], pos: usize, prompt: Option<usize>) -> Option<super::mla::Picked> {
    let c = KvCache { pos: (0..=pos as u32).collect(), ikey: keys.get(..=pos)?.to_vec(), ..Default::default() };
    dash_picks(ix, d, cls, &c, q, pos as u32, prompt.map(|n| n.min(u32::MAX as usize) as u32)).ok().map(|r| r.record())
}

/// `dash_picks`, reading the remote blocks `given` in the place of the router's own where they are given (`dash_route_taking`).
#[allow(clippy::too_many_arguments)]
pub fn dash_picks_taking(
    ix: &Indexer,
    d: &Dash,
    cls: &[f32],
    c: &KvCache,
    q: &[f32],
    pos: u32,
    prompt: Option<u32>,
    given: Option<&[usize]>,
) -> Result<DashRead> {
    let (b, dim) = (ix.block, ix.head_dim);
    let keep = ix.top_k / b.max(1);
    if b == 0 || keep == 0 || d.local == 0 || d.top_m < keep || !(d.sigma > 0.0) || !(d.floor > 0.0) || ix.top_k % b != 0 {
        return err(format!("attention: a DASH router of {ix:?}: blocks of a position or more, a local block or more, whole blocks read, no more than its entmax is over, a sigma and a floor above 0"));
    }
    if c.ikey.len() != c.pos.len() || q.len() != dim || cls.len() != dim || ix.heads != 1 {
        return err(format!(
            "attention: a DASH router of {} heads, {} query values and {} of its block weights of {dim}, {} keys for {} tokens: one head",
            ix.heads,
            q.len(),
            cls.len(),
            c.ikey.len(),
            c.pos.len()
        ));
    }
    let (p, local) = (pos as usize, d.local * b);
    let at = |t: usize| c.pos[t] as usize;
    // (the keys a remote block is made of: at or before the query, and of the prompt where the window keeps it)
    let remote = |t: usize| at(t) <= p && prompt.is_none_or(|n| at(t) < n as usize);
    let mut by_block: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    if p / b >= d.local {
        for t in (0..c.pos.len()).filter(|&t| remote(t) && at(t) / b <= p / b - d.local) {
            by_block.entry(at(t) / b).or_default().push(t);
        }
    }
    let inv = 1.0 / (dim as f32).sqrt();
    let scored: Vec<(usize, f32)> = by_block
        .iter()
        .map(|(&j, toks)| {
            let keys: Vec<&[f32]> = toks.iter().map(|&t| &c.ikey[t][..]).collect();
            (j, (dot(q, &dash_summary(&keys, cls)) * inv).clamp(-DASH_CLAMP, DASH_CLAMP))
        })
        .collect();
    let (blocks, gap, own) = dash_route_taking(d, dim, keep, &scored, given)?;
    let by = d.scale / (dim as f32).sqrt();
    let scores = scored.iter().map(|&(j, s)| (j, s * by)).collect();
    let (mut picks, mut bias) = (Vec::new(), Vec::new());
    for t in (0..c.pos.len()).filter(|&t| at(t) <= p) {
        if p - at(t) < local {
            picks.push(t);
            bias.push(0.0);
        } else if let Some(r) = blocks.iter().find(|r| r.0 == at(t) / b).filter(|_| remote(t)) {
            picks.push(t);
            bias.push(r.2);
        }
    }
    Ok(DashRead { picks, bias, blocks, gap, own, scores })
}

/// The arithmetic of a rounding's rope: f32 and rounded once (by the rounding's `r16`: not at all in f32); cos and sin bf16 values, the products and
/// their sum f32, rounded once (`AttnRounding::FlashTable`); or bf16 arithmetic throughout (Eager and Sdpa).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RopeArith {
    F32,
    Table,
    Bf16,
}

impl RopeArith {
    fn of(r: AttnRounding) -> RopeArith {
        match r {
            AttnRounding::F32 | AttnRounding::Kept | AttnRounding::Flash => RopeArith::F32,
            AttnRounding::FlashTable => RopeArith::Table,
            AttnRounding::Eager | AttnRounding::Sdpa => RopeArith::Bf16,
        }
    }
}

/// The rope on `x` at `pos` in the arithmetic `rope16` (`RopeArith`); what is not bf16 arithmetic is then rounded by `r16`.
fn turn(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: u32, r16: &dyn Fn(f32) -> f32, rope16: RopeArith) {
    match rope16 {
        RopeArith::Bf16 => rope::apply_bf16(r, inv, af, x, pos),
        RopeArith::Table => {
            rope::apply_bf16_table(r, inv, af, x, pos);
            x.iter_mut().for_each(|h| *h = r16(*h));
        }
        RopeArith::F32 => {
            rope::apply(r, inv, af, x, pos);
            x.iter_mut().for_each(|h| *h = r16(*h));
        }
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
    let plain = matches!(a.rounding, F32 | Kept);
    let r16 = |v: f32| if plain { v } else { bf16(v) };
    let (rope16, score16, probs16, prescale) =
        (RopeArith::of(a.rounding), a.rounding == Eager, matches!(a.rounding, Flash | FlashTable | Eager), a.rounding == Sdpa);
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
        Some(x0) => p.prod("v", &value_input(h, x0, p.vec("v_res")?[0], !plain))?.into_iter().map(r16).collect(),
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
                // (eager and SDPA: the rope in bf16 arithmetic; else in f32, from a bf16 table where the rounding has one, then rounded once)
                turn(r, inv, *af, head, pos, &r16, rope16);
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
    // (DASH's router: its query and this token's key, each from its own product, normed by one plus a weight, held to the clamp and turned at this
    // token's position by the attention's rotary; rounded as `dash_router_row` says, whatever the attention's rounding)
    let idash = match &a.indexer {
        Some(ix @ Indexer { form: IndexForm::Dash(d), .. }) => {
            let dim = ix.head_dim;
            let Some((r, (inv, af))) = &rot else {
                return err("attention: a DASH router with no rotary: its queries and keys turn by the attention's");
            };
            let windowed = match (a.window, a.prompt_kept) {
                (None, false) => false,
                (Some(w), true) if w == d.local * ix.block => true,
                (w, kept) => {
                    return err(format!(
                        "attention: a DASH router of {} local blocks of {} under a window of {w:?} (the prompt kept {kept}): no window, or its local window \
                         as the window that keeps the prompt",
                        d.local, ix.block
                    ))
                }
            };
            if store.is_some() || a.sinks || a.token_sinks || a.rel.is_some() || a.softcap.is_some() || dim != hd || r.dim != hd {
                return err(format!(
                    "attention: a DASH router of {dim} beside heads of {hd} under a rotary of {}, with sinks, relative logits, a soft-cap or another \
                     block's keys: its queries and keys are a head wide and turn as the attention's, whose scores take the blocks' biases alone",
                    r.dim
                ));
            }
            let (q, key) = (p.prod("index_q", h)?, p.prod("index_k", h)?);
            if q.len() != dim || key.len() != dim {
                return err(format!("attention: a DASH router's products of {} and {} values for one head of {dim}", q.len(), key.len()));
            }
            let q = dash_router_row(&d.norm, p.vec("index_q_norm")?, r, inv, *af, &q, pos);
            c.ikey.push(dash_router_row(&d.norm, p.vec("index_k_norm")?, r, inv, *af, &key, pos));
            Some((ix, d, q, windowed))
        }
        _ => None,
    };
    // (the regions indexer, Step5's: its queries, this token's key and gate and its heads' weights, four products of the block's input; each query head
    // and the key normed, their first channels turned at this token's position by a rotary of the attention's theta and scaling over those channels
    // alone; the products, the norms' weights, the normed values, the rotary's cos and sin and the turned values each bf16, the arithmetic between
    // them f32, as the family's release has them whatever the attention's own rounding)
    let iregion = match &a.indexer {
        Some(ix @ Indexer { form: IndexForm::Regions { query, key }, .. }) => {
            let dim = ix.head_dim;
            let Some(ar) = a.rope.as_ref() else {
                return err("attention: a regions indexer with no rotary: its queries and keys turn by a rotary of the attention's theta");
            };
            if store.is_some() || a.window.is_some() || ix.heads % nk != 0 || ix.rope == 0 || ix.rope % 2 != 0 || ix.rope > dim || ix.shared {
                return err(format!(
                    "attention: a regions indexer of {} heads of {dim}, {} channels turned, for {nk} KV heads under a window of {:?}, another block's keys \
                     {} or another layer's picks {}: whole groups of index heads a KV head, pairs of channels turned, over every key of its own",
                    ix.heads,
                    ix.rope,
                    a.window,
                    store.is_some(),
                    ix.shared
                ));
            }
            let ir = Rope { dim: ix.rope, freqs: ix.rope / 2, freq_dim: ix.rope, style: RopeStyle::Half, mrope: None, ..ar.clone() };
            let (inv, af) = rope::inv_freq_at(&ir, pos + 1);
            let prod = |role: &str| -> Result<Vec<f32>> { Ok(p.prod(role, h)?.into_iter().map(bf16).collect()) };
            let (mut q, key_made, gate_made, w) = (prod("index_q")?, p.prod("index_k", h)?, p.prod("index_z", h)?, prod("index_w")?);
            let round = |x: &[f32]| x.iter().map(|&v| bf16(v)).collect::<Vec<f32>>();
            let (key_raw, gate) = (round(&key_made), round(&gate_made));
            if q.len() != ix.heads * dim || key_raw.len() != dim || gate.len() != dim || w.len() != ix.heads {
                return err(format!(
                    "attention: a regions indexer's products of {}, {}, {} and {} values for {} heads of {dim}, one key, its gate and a weight a head",
                    q.len(),
                    key_raw.len(),
                    gate.len(),
                    w.len(),
                    ix.heads
                ));
            }
            let held = |role: &str| -> Result<Vec<f32>> { Ok(p.vec(role)?.iter().map(|&v| bf16(v)).collect()) };
            let weight = |n: &Norm, role: &str| -> Result<Option<Vec<f32>>> { Ok(if n.weight == NormWeight::None { None } else { Some(held(role)?) }) };
            // (a normed head: rounded, its first channels turned from the rounded values by the rounded table, and rounded again)
            let turned = |y: Vec<f32>, head: &mut [f32]| {
                head.iter_mut().zip(y).for_each(|(h, y)| *h = bf16(y));
                rope::apply_bf16_table(&ir, &inv, af, head, pos);
                head.iter_mut().for_each(|h| *h = bf16(*h));
            };
            let qw = weight(query, "index_q_norm")?;
            for head in q.chunks_mut(dim) {
                turned(norm(query, head, qw.as_deref(), None), head);
            }
            let b = if key.kind == NormKind::Layer { held("index_k_norm_bias")? } else { Vec::new() };
            let how = RegionKey { norm: *key, w: weight(key, "index_k_norm")?, b, rope: ir.clone(), inv: inv.clone(), af };
            // (another engine's, where a check gives them: `KvCache::ikept`)
            let (k, gate) = c.ikept.pop_front().unwrap_or_else(|| (how.key(&key_raw, pos), gate));
            if let Some(made) = c.imade.as_mut() {
                made.push(RegionMade { key: key_made, gate: gate_made, how, pos });
            }
            c.ikey.push(k);
            c.igate.push(gate);
            Some((ix, q, w))
        }
        _ => None,
    };
    // (the indexer's queries, normed and rotated as the attention's, and this token's raw key, from one product)
    let iq = match &a.indexer {
        None => None,
        Some(_) if imax.is_some() || idash.is_some() || iregion.is_some() => None,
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
        // (the cache of an engine that computes in f32 and keeps bf16: this token reads its own key and value from it too)
        let (k, v) = match a.rounding {
            Kept => {
                if let Some(made) = c.made.as_mut() {
                    made.push((k.clone(), v.clone()));
                }
                match c.kept.pop_front() {
                    Some((ok, ov)) if ok.len() == k.len() && ov.len() == v.len() => (ok, ov),
                    Some((ok, ov)) => return err(format!("attention: a kept key of {} and value of {} for {} and {}", ok.len(), ov.len(), k.len(), v.len())),
                    None => (k.into_iter().map(bf16).collect(), v.into_iter().map(bf16).collect()),
                }
            }
            _ => (k, v),
        };
        c.pos.push(pos);
        c.k.push(k);
        c.v.push(v);
    }
    // (a check's picks for this query, a list a KV head, in the place of the block-max indexer's own, or of the regions indexer's)
    let given: Vec<Option<Vec<usize>>> = match imax.is_some() || iregion.is_some() {
        true => (0..nk).map(|h| c.take.get_mut(h).and_then(|t| t.pop_front()).filter(|t| !t.is_empty())).collect(),
        false => Vec::new(),
    };
    // (and a check's one list for this query, whatever the head: in the place of DASH's router's own blocks, or of the entries Ibis's indexer picks)
    let one_given: Option<Vec<usize>> = match idash.is_some() || iq.is_some() {
        true => c.take.get_mut(0).and_then(|t| t.pop_front()).filter(|t| !t.is_empty()),
        false => None,
    };
    let src: &KvCache = match store {
        Some(st) => st,
        None => &*c,
    };
    if a.prompt_kept && (a.window.is_none() || store.is_some() || (a.indexer.is_some() && idash.is_none())) {
        return err(format!(
            "attention: a window that keeps the prompt with a window of {:?}, another block's keys and values {}, an indexer {}: it is a window's option, over \
             keys of its own that no indexer picks among",
            a.window,
            store.is_some(),
            a.indexer.is_some()
        ));
    }
    // (a pass that reads both ways: an attention of plain keys, whose window is none or two-sided)
    if src.both && (a.indexer.is_some() || a.prompt_kept || a.rel.is_some() || a.conv.is_some() || (a.window.is_some() && !a.two_sided)) {
        return err(format!(
            "attention: a pass that reads both ways over an indexer {}, a window of {:?} (two-sided {}), the prompt kept {}, relative positions {} or a \
             convolution {}: each reads the keys before a query alone",
            a.indexer.is_some(),
            a.window,
            a.two_sided,
            a.prompt_kept,
            a.rel.is_some(),
            a.conv.is_some()
        ));
    }
    let seen: Vec<usize> = (0..src.pos.len()).filter(|&j| (src.both || src.pos[j] <= pos) && in_window(a, src.prompt, pos, src.pos[j])).collect();
    // (the tokens attended to: one list for every head, or with the block-max indexer a list a KV head)
    let mut records = None;
    // (DASH: the local window and the remote blocks its router reads, each remote key with its block's bias; the keys from the prompt's end on are
    // remote to no query where the window keeps the prompt)
    let (mut biases, mut dash_read): (Option<Vec<f32>>, Option<DashRead>) = (None, None);
    let dash = match &idash {
        Some((ix, d, q, windowed)) => {
            let read = dash_picks_taking(ix, d, p.vec("index_cls")?, src, q, pos, src.prompt.filter(|_| *windowed), one_given.as_deref())?;
            if read.picks.iter().any(|j| !seen.contains(j)) {
                return err(format!("attention: a DASH router's keys at position {pos} that its window does not hold"));
            }
            biases = Some(read.bias.clone());
            records = Some(vec![read.record()]);
            let out = (vec![read.picks.clone()], read.gap);
            dash_read = Some(read);
            Some(out)
        }
        None => None,
    };
    // (a choice a KV head: the block-max indexer's, or the regions indexer's)
    let by_head = match (imax, iregion) {
        (Some((ix, local, q)), _) => Some(max_choices(ix, local, src, &seen, &q, pos)?),
        (None, Some((ix, q, w))) => Some(region_choices(ix, nk, src, &q, &w, pos)?),
        (None, None) => None,
    };
    let (picked, margin) = match (iq, by_head) {
        _ if dash.is_some() => dash.unwrap_or_default(),
        (Some((ix, inorm, q)), _) => {
            let mut rec = mean_picks(ix, &inorm, p, src, &seen, &q, &rot, &r16, rope16)?;
            if let Some(t) = one_given {
                if t.iter().any(|j| !seen.contains(j)) || t.windows(2).any(|w| w[0] >= w[1]) {
                    return err(format!("attention: picks {t:?} given at position {pos}: entries the query sees, in order"));
                }
                rec.picks = t;
            }
            let out = (vec![rec.picks.clone()], rec.gap);
            records = Some(vec![rec]);
            out
        }
        (None, Some(mut each)) => {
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
            .enumerate()
            .map(|(at, &j)| {
                let x = r_score(r_score(dot(qh, &src.k[j][kv * hd..][..hd])) * scale);
                // (DASH: a remote key's score plus its block's bias, in f32; any other attention's score as it is)
                let x = match &biases {
                    Some(b) => x + b[at],
                    None => x,
                };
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
    if dash_read.is_some() {
        c.dash = dash_read;
    }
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
            two_sided: false,
            block: None,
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

    /// `FlashTable`'s key in the cache, by hand: a head with no q or k norm, its key the bf16 of the product; at position 3 each pair (i, i + 4) of a
    /// head of 8 is turned with the bf16 of the angle's cos and sin, the two products and their sum in f32, and the sum rounded once. At position 0
    /// (cos 1, sin 0: bf16 values) it is `Flash`'s key; at position 3 it is not, and it is not the bf16 arithmetic's (each product rounded) either.
    /// Its probabilities and output round as `Flash`'s: with no rotary the two are one function.
    #[test]
    fn a_rotary_from_a_bf16_table_by_hand() {
        let (hidden, hd) = (16, 8);
        let (mut a, p) = layer(2, 1, hd, hidden);
        (a.q_norm, a.k_norm, a.v_norm) = (None, None, None);
        let x = fill("attn.table", 4 * hidden, -1.0, 1.0);
        let key_at = |rounding: AttnRounding, pos: u32| -> Vec<f32> {
            let mut c = KvCache::default();
            step(&Attn { rounding, ..a.clone() }, &p, &mut c, &x[pos as usize * hidden..][..hidden], pos).unwrap();
            c.k[0].clone()
        };
        let raw: Vec<f32> = p.prod("k", &x[3 * hidden..][..hidden]).unwrap().into_iter().map(bf16).collect();
        let mut want = raw.clone();
        for i in 0..4 {
            // (the frequency theta^(-2i / dim) in f64, kept as an f32; the angle the position times it in f32; its cos and sin through f64)
            let inv = (1.0 / 1e4f64.lpowf((2 * i) as f64 / hd as f64)) as f32;
            let angle = 3.0f32 * inv;
            let (c, sn) = (bf16((angle as f64).lcos() as f32), bf16((angle as f64).lsin() as f32));
            want[i] = bf16(raw[i] * c - raw[i + 4] * sn);
            want[i + 4] = bf16(raw[i + 4] * c + raw[i] * sn);
        }
        let table = key_at(AttnRounding::FlashTable, 3);
        assert_eq!(table, want);
        assert_ne!(table, key_at(AttnRounding::Flash, 3), "an f32 cos and sin make another key");
        assert_ne!(table, key_at(AttnRounding::Eager, 3), "products rounded one by one make another key");
        assert_eq!(key_at(AttnRounding::FlashTable, 0), key_at(AttnRounding::Flash, 0));
        // (the angles' cos and sin are not bf16 values, or the table would change nothing)
        let inv1 = (1.0 / 1e4f64.lpowf(2.0 / hd as f64)) as f32;
        assert_ne!(bf16(((3.0f32 * inv1) as f64).lcos() as f32), ((3.0f32 * inv1) as f64).lcos() as f32);
        let bare = Attn { rope: None, ..a.clone() };
        assert_eq!(
            run(&Attn { rounding: AttnRounding::FlashTable, ..bare.clone() }, &p, hidden, 6),
            run(&Attn { rounding: AttnRounding::Flash, ..bare }, &p, hidden, 6)
        );
        // (and with the rotary the output is within bf16's size of the f32 function's, as the other roundings are)
        let (f, t) = (run(&a, &p, hidden, 6), run(&Attn { rounding: AttnRounding::FlashTable, ..a.clone() }, &p, hidden, 6));
        let r = rel(&t, &f);
        assert!(r > 0.0 && r < 2e-2, "{r:.2e}");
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
            rope_tail: false,
            key_eps_other: None,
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
        let got =
            mean_picks(a.indexer.as_ref().unwrap(), &n, &p, &c, &(0..9).collect::<Vec<_>>(), &q, &Some((&r, (inv, af))), &|v| v, RopeArith::F32).unwrap().own;
        assert_eq!(got, want);
        assert!(c.margin.is_finite() && c.margin > 0.0);
        // (a check's own picks for the last query are taken for every head, and recorded beside the indexer's: another output than on its own picks, the same output where they are its own)
        let given = |last: Vec<usize>| {
            let take = vec![(0..8).map(|_| Vec::new()).chain([last]).collect::<std::collections::VecDeque<Vec<usize>>>()];
            let mut c = KvCache { take, picked: Some(vec![Vec::new()]), ..KvCache::default() };
            let out = (0..9).map(|t| step(&a, &p, &mut c, &xs[t * 32..][..32], t as u32).unwrap()).last().unwrap();
            (out, c.picked.unwrap()[0].clone())
        };
        let other: Vec<usize> = (0..8).filter(|e| !want.contains(e)).chain([8]).collect();
        let ((own, _), (same, _), (apart, rec)) = (given(Vec::new()), given(want.clone()), given(other.clone()));
        assert_eq!(own, same);
        assert_ne!(own, apart);
        assert_eq!((rec.len(), &rec[8].picks, &rec[8].own, rec[8].score.len(), rec[8].block), (9, &other, &want, 4, 2));
        assert!(rec[0].score.is_empty() && rec[0].picks == [0]);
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
            rope_tail: false,
            key_eps_other: None,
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
            rope_tail: false,
            key_eps_other: None,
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

    /// The three points at which a router row is a bf16 value (`dash_router_row`), each by hand in one pair of channels at a rotary frequency of 1.
    ///  - The normed value. The product (3, 4) has the mean square 12.5: normed, 0.848528 and 1.131371, which lie between bf16 values (steps of
    ///    1/256 below 1, 1/128 above): 217/256 and 145/128. At position 0 nothing turns, so those are the row.
    ///  - The product. 3.0075 is no bf16 value (steps of 1/64 from 2 to 4): it is read as 3, and the row is that of (3, 4). Normed as it is, its
    ///    first value would be 0.849884, nearer 218/256.
    ///  - The rotary, at position 1: cos 1 = 0.540302 is 138/256 and sin 1 = 0.841471 is 215/256. Of a = 217/256 and b = 145/128 the products are
    ///    a cos = 0.456940, 234/512; b sin = 0.951385, 244/256; b cos = 0.610657, 156/256; a sin = 0.711899, 182/256. The row is their difference and
    ///    their sum, -254/512 and 169/128, both bf16 values. With the products left unrounded the first would be -0.494445, which is -253/512.
    ///  - The clamp before the rounding: a weight of 3e4 carries the first value past 1e4, which is held there and rounded: 9984 (steps of 64).
    #[test]
    fn a_dash_router_row_is_bf16_at_three_points_by_hand() {
        use crate::runtime::kinds::{RopeScaling, RopeStyle};
        let n = Norm::rms_plus_one(0.0);
        let r = Rope { theta: 1e4, dim: 2, freqs: 1, freq_dim: 2, style: RopeStyle::Half, scaling: RopeScaling::None, mrope: None, alternate: false };
        let row = |prod: [f32; 2], w: [f32; 2], pos: u32| dash_router_row(&n, &w, &r, &[1.0], 1.0, &prod, pos);
        let (a, b) = (217.0 / 256.0, 145.0 / 128.0);
        // (the normed value)
        let plain = norm(&n, &[3.0, 4.0], Some(&[0.0, 0.0]), None);
        assert!((plain[0] - 0.848_528).abs() < 1e-6 && (plain[1] - 1.131_371).abs() < 1e-6, "{plain:?}");
        assert_eq!(row([3.0, 4.0], [0.0, 0.0], 0), vec![a, b]);
        // (the product)
        assert_eq!(bf16(3.0075), 3.0);
        assert_eq!(row([3.0075, 4.0], [0.0, 0.0], 0), vec![a, b]);
        assert_eq!(bf16(norm(&n, &[3.0075, 4.0], Some(&[0.0, 0.0]), None)[0]), 218.0 / 256.0);
        // (the rotary: its table, each product, the sum)
        let (c, s) = (138.0 / 256.0, 215.0 / 256.0);
        assert_eq!((bf16(1f32.lcos()), bf16(1f32.lsin())), (c, s));
        assert_eq!((bf16(a * c), bf16(b * s), bf16(b * c), bf16(a * s)), (234.0 / 512.0, 244.0 / 256.0, 156.0 / 256.0, 182.0 / 256.0));
        assert_eq!(row([3.0, 4.0], [0.0, 0.0], 1), vec![-254.0 / 512.0, 169.0 / 128.0]);
        assert_eq!(bf16(a * c - b * s), -253.0 / 512.0);
        // (the clamp, then the rounding)
        assert_eq!(row([3.0, 4.0], [3e4, 0.0], 0), vec![9984.0, b]);
    }

    /// A score at the edge of the entmax's support, and what the router's rounding does there (the row a record found on a release's own tensors:
    /// benchmarks/gpu/rtx4080s-unlimited-ocr-2-2026-12-03). The query at position 163 of blocks of 32 under a local window of 4 blocks has two remote
    /// blocks, 0 and 1, and reads both. The layer's scale is set so that the lesser block's z is -0.977: its prior is the square of
    /// (sqrt(2 - z^2) + z) / 2 = 0.023, and the bias, half the log of the two priors' ratio, moves by about 1 / 0.023 for each unit of z.
    ///
    /// The rows are made four ways from the same synthetic products, the arithmetic of the GPU's kernel written out here (`kernel_row`): rounded at
    /// no point (the reference before this rule), at the product alone (the kernel before it), at the three points (the kernel now), and by the
    /// reference (`dash_router_row`). Each way's biases are the reference's own arithmetic on its rows (`dash_picks`).
    ///  - Before: the two sides' z differ by a bf16 rounding's size and their biases by tens of times that, far more than any bound on a row's
    ///    output forgives.
    ///  - Now: the kernel's arithmetic and the reference's make the same rows, bit for bit, so the same z and the same biases.
    #[test]
    fn a_score_at_the_entmax_edge_reads_the_same_bias_on_both_sides() {
        use crate::runtime::kinds::{RopeScaling, RopeStyle};
        let (dim, block, pos, eps) = (128usize, 32usize, 163usize, 1e-6f32);
        let r =
            Rope { theta: 1e4, dim, freqs: dim / 2 - 1, freq_dim: dim - 2, style: RopeStyle::Half, scaling: RopeScaling::None, mrope: None, alternate: false };
        let n = Norm::rms_plus_one(eps);
        let (wq, wk) = (fill("edge.wq", dim, -0.1, 0.1), fill("edge.wk", dim, -0.1, 0.1));
        let cls = fill("edge.cls", dim, -1.0, 1.0);
        let (qs, ks) = (fill("edge.q", dim, -3.0, 3.0), fill("edge.k", (pos + 1) * dim, -3.0, 3.0));
        // (qx_ds_prep's arithmetic, a rounding at each of the three points where `at` says)
        let kernel_row = |prod: &[f32], w: &[f32], t: usize, at: [bool; 3]| -> Vec<f32> {
            let rd = |on: bool, v: f32| if on { bf16(v) } else { v };
            let (inv, _) = rope::inv_freq_at(&r, t as u32 + 1);
            let a: Vec<f32> = prod.iter().map(|&v| rd(at[0], v)).collect();
            let s = 1.0 / (a.iter().map(|&v| v * v).sum::<f32>() / dim as f32 + eps).sqrt();
            let nrm: Vec<f32> = a.iter().zip(w).map(|(&a, &w)| rd(at[1], (a * s * (1.0 + w)).clamp(-1e4, 1e4))).collect();
            let half = dim / 2;
            (0..dim)
                .map(|i| {
                    let k = i % half;
                    if k >= inv.len() {
                        return nrm[i];
                    }
                    let ang = t as f32 * inv[k];
                    let (c, sv) = (rd(at[2], (ang as f64).lcos() as f32), rd(at[2], (ang as f64).lsin() as f32));
                    let (mine, other) = (rd(at[2], nrm[i] * c), rd(at[2], nrm[if i < half { i + half } else { i - half }] * sv));
                    rd(at[2], if i < half { mine - other } else { mine + other })
                })
                .collect()
        };
        let reference_row = |prod: &[f32], w: &[f32], t: usize| {
            let (inv, af) = rope::inv_freq_at(&r, t as u32 + 1);
            dash_router_row(&n, w, &r, &inv, af, prod, t as u32)
        };
        // (a way's rows, then the reference's router on them: the scores as the entmax takes them and the two blocks' biases)
        let read = |scale: f32, row: &dyn Fn(&[f32], &[f32], usize) -> Vec<f32>| {
            let (ix, d) = dash_ix(dim, block, 4, 12, 16, scale, 1e-4, 1.0);
            let ikey: Vec<Vec<f32>> = (0..=pos).map(|t| row(&ks[t * dim..][..dim], &wk, t)).collect();
            let c = KvCache { pos: (0..=pos as u32).collect(), ikey: ikey.clone(), ..Default::default() };
            let got = dash_picks(&ix, &d, &cls, &c, &row(&qs, &wq, pos), pos as u32, None).unwrap();
            assert_eq!(got.blocks.iter().map(|b| b.0).collect::<Vec<_>>(), vec![0, 1], "both remote blocks are read");
            let z = (got.scores[0].1 - got.scores[1].1) / 2.0;
            (z, got.blocks[0].2, got.blocks[1].2, ikey)
        };
        // (the scale that puts the lesser block's z at -0.977 on the reference's rows; block 0 is the lesser where the unit z is negative)
        let (unit, ..) = read(1.0, &reference_row);
        let scale = 0.977 / unit.abs();
        let lesser = |z: f32, b0: f32, b1: f32| if unit < 0.0 { (z, b0, b1) } else { (-z, b1, b0) };
        let way = |at: [bool; 3]| {
            let (z, b0, b1, keys) = read(scale, &|p: &[f32], w: &[f32], t: usize| kernel_row(p, w, t, at));
            (lesser(z, b0, b1), keys)
        };
        let ((zr, lo, hi), keys_ref) = {
            let (z, b0, b1, keys) = read(scale, &reference_row);
            (lesser(z, b0, b1), keys)
        };
        assert!((zr + 0.977).abs() < 1e-4 && lo < -3.0 && (lo + hi).abs() < 1e-5, "the reference: z {zr}, biases {lo} and {hi}");
        // (the slope there: half the log of the priors' ratio, by the edge's formula)
        let edge = ((2.0 - zr * zr).sqrt() + zr) / 2.0;
        assert!((edge - 0.023).abs() < 1e-3 && (lo - (edge / (edge - zr)).ln()).abs() < 1e-3, "the edge {edge}, the bias {lo}");
        // (before: f32 rows against rows of bf16 products)
        let (((z_f32, lo_f32, _), _), ((z_prod, lo_prod, _), _)) = (way([false; 3]), way([true, false, false]));
        let (dz, db) = ((z_f32 - z_prod).abs(), (lo_f32 - lo_prod).abs());
        assert!(dz < 2e-2 && db > 20.0 * dz && db > 2e-2, "before: z {z_f32} and {z_prod}, biases {lo_f32} and {lo_prod}");
        // (rows rounded at the product alone against the reference's now: the two other points are of the same size)
        assert!((lo_prod - lo).abs() > 20.0 * (z_prod - zr).abs() && z_prod != zr, "the product alone: z {z_prod} against {zr}");
        // (now: the kernel's arithmetic makes the reference's rows)
        let ((z_now, lo_now, hi_now), keys_now) = way([true; 3]);
        assert_eq!(keys_now, keys_ref);
        assert_eq!((z_now, lo_now, hi_now), (zr, lo, hi));
        assert!(keys_ref.iter().flatten().all(|&v| v == bf16(v)));
    }

    /// DASH's router's kind for the tests: blocks of `block` positions, `local` of them the window, `keep` remote blocks read of the `top_m` best.
    fn dash_ix(dim: usize, block: usize, local: usize, keep: usize, top_m: usize, scale: f32, floor: f32, sigma: f32) -> (Indexer, Dash) {
        use crate::runtime::kinds::PageAxis;
        let pages = PageAxis { pairs: 1, theta: 256.0, modulo: 2 };
        let d = Dash { norm: Norm::rms_plus_one(1e-6), local, top_m, scale, floor, sigma, pages, image_only: true };
        let ix = Indexer {
            heads: 1,
            head_dim: dim,
            top_k: keep * block,
            block,
            shared: false,
            form: IndexForm::Dash(d),
            rope: 0,
            rope_style: None,
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
        };
        (ix, d)
    }

    /// The 1.5-entmax on vectors worked by hand. Scores 0 and -2 are z = 0 and -1: at one value tau = 0 - sqrt(1) = -1; at two, mean -1/2 and mean
    /// square 1/2, tau = -1/2 - sqrt((1 - 2/4) / 2) = -1, which the second value still reaches: the priors are (0 + 1)^2 and 0. Two equal scores share
    /// it. Scores 3, 2 and -1 are z = 0, -1/2 and -2: at two values tau = -1/4 - sqrt(0.4375) = -0.911438, at three the root's argument is below 0 and
    /// tau = -5/6, above -2: a support of two, priors 0.911438^2 and 0.411438^2, which sum to 1. The order of the scores is no part of it.
    #[test]
    fn the_entmax_by_hand() {
        assert_eq!(entmax15(&[0.0, -2.0]), vec![1.0, 0.0]);
        assert_eq!(entmax15(&[7.0]), vec![1.0]);
        assert!(entmax15(&[]).is_empty());
        let even = entmax15(&[1.5, 1.5]);
        assert!((even[0] - 0.5).abs() < 1e-6 && even[0] == even[1], "{even:?}");
        let p = entmax15(&[3.0, 2.0, -1.0]);
        assert!((p[0] - 0.830_719).abs() < 1e-5 && (p[1] - 0.169_281).abs() < 1e-5 && p[2] == 0.0, "{p:?}");
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let turned = entmax15(&[-1.0, 3.0, 2.0]);
        assert_eq!(turned, vec![p[2], p[0], p[1]]);
        // (a wide support: eight scores a hundredth apart all take part, and sum to 1)
        let wide = entmax15(&(0..8).map(|i| i as f32 * 0.01).collect::<Vec<_>>());
        assert!(wide.iter().all(|&v| v > 0.0) && wide.windows(2).all(|w| w[0] < w[1]) && (wide.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{wide:?}");
    }

    /// A block's summary by hand, in four channels with the weighing vector (2, 0, 0, 0): the keys (2, 1, 0, 0) and (0, 0, 1, 0) have the logits
    /// 2 x 2 / sqrt(4) = 2 and 0, the weights 1 / (1 + e^-2) = 0.880797 and 0.119203. One key is its own summary; a vector of zeros means the keys; and
    /// logits past the clamp are held to it (4e5 and 2e5 both 1e4: the mean).
    #[test]
    fn a_dash_blocks_summary_by_hand() {
        let (a, b) = ([2.0f32, 1.0, 0.0, 0.0], [0.0f32, 0.0, 1.0, 0.0]);
        let got = dash_summary(&[&a, &b], &[2.0, 0.0, 0.0, 0.0]);
        for (g, w) in got.iter().zip([1.761_594, 0.880_797, 0.119_203, 0.0]) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
        assert_eq!(dash_summary(&[&a], &[2.0, 0.0, 0.0, 0.0]), a.to_vec());
        assert_eq!(dash_summary(&[&a, &b], &[0.0; 4]), vec![1.0, 0.5, 0.5, 0.0]);
        let (far, nearer) = ([4e5f32, 0.0, 0.0, 0.0], [2e5f32, 0.0, 0.0, 0.0]);
        assert_eq!(dash_summary(&[&far, &nearer], &[2.0, 0.0, 0.0, 0.0]), vec![3e5, 0.0, 0.0, 0.0]);
    }

    /// The router's choice of blocks by hand, in heads of 4 with a scale of 4 (the scores times 4 / sqrt(4) = 2). Blocks 0 to 3 score 1.5, 1, -5 and
    /// -0.5: 3, 2, -10 and -1. The entmax is over the three best (blocks 0, 1 and 3: `the_entmax_by_hand`'s 3, 2 and -1), priors 0.830719, 0.169281 and
    /// 0. Two read: blocks 0 and 1, their logs -0.185464 and -1.776196 about their mean, over a sigma of 2: +-0.397683. Three read: block 3 at the
    /// floor 1e-4, a log of -9.210340; the mean -3.724000, the biases 1.769268, 0.973902 and -2.743170. The choice is as near to another as block 3
    /// is to block 2 at the cut of three (9 in 10), nearer than the second to the third at the cut of two (3 in 3). Equal scores keep the earlier block.
    #[test]
    fn the_dash_router_reads_the_best_blocks_by_hand() {
        let scored = [(0, 1.5f32), (1, 1.0), (2, -5.0), (3, -0.5)];
        let (_, d) = dash_ix(4, 2, 1, 2, 3, 4.0, 1e-4, 2.0);
        let (read, gap) = dash_route(&d, 4, 2, &scored);
        assert_eq!(read.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!((read[0].1 - 0.830_719).abs() < 1e-5 && (read[1].1 - 0.169_281).abs() < 1e-5, "{read:?}");
        assert!((read[0].2 - 0.397_683).abs() < 1e-5 && (read[1].2 + 0.397_683).abs() < 1e-5, "{read:?}");
        assert_eq!(gap, 0.9);
        let (three, _) = dash_route(&d, 4, 3, &scored);
        assert_eq!(three.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1, 3]);
        for (r, want) in three.iter().zip([1.769_268f32, 0.973_902, -2.743_170]) {
            assert!((r.2 - want).abs() < 1e-5, "{three:?}");
        }
        assert_eq!(three[2].1, 0.0);
        // (the biases of the blocks read are about 0: they move no score together)
        assert!(three.iter().map(|r| r.2).sum::<f32>().abs() < 1e-5);
        // (fewer blocks than are read: each is, and one alone has no bias)
        let (one, gap) = dash_route(&d, 4, 2, &scored[..1]);
        assert_eq!((one, gap), (vec![(0, 1.0, 0.0)], f32::INFINITY));
        assert_eq!(dash_route(&d, 4, 2, &[]).0, Vec::new());
        // (equal scores: the earlier blocks)
        let (_, two) = dash_ix(4, 2, 1, 2, 2, 4.0, 1e-4, 2.0);
        let even = dash_route(&two, 4, 2, &[(0, 1.0), (1, 1.0), (2, 1.0)]).0;
        assert_eq!(even.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1]);
    }

    /// The router reading blocks a check gives it (another engine's choice), on `the_dash_router_reads_the_best_blocks_by_hand`'s scores: blocks 0
    /// and 3 for its own 0 and 1 take the priors its own scores give them (0.830719, and 0 for block 3: the floor's log, -9.210340), the logs about
    /// their mean over the sigma of 2: +-2.256219; a block the entmax is not over (block 2, the fourth best of three) is read at the floor all the
    /// same. The record is the blocks read, the router's own and every block's scaled score, a pool a block, by which a choice apart is judged: block
    /// 1 for block 3 is (2 - -1) / 10 apart. Another count of blocks, blocks out of order and a block that is not remote are refused. And on an
    /// engine's traced inputs (`dash_on`) the record is `dash_picks`' own.
    #[test]
    fn the_dash_router_reads_the_blocks_it_is_given() {
        let scored = [(0, 1.5f32), (1, 1.0), (2, -5.0), (3, -0.5)];
        let (_, d) = dash_ix(4, 2, 1, 2, 3, 4.0, 1e-4, 2.0);
        let (read, gap, own) = dash_route_taking(&d, 4, 2, &scored, Some(&[0, 3])).unwrap();
        assert_eq!((read.iter().map(|r| r.0).collect::<Vec<_>>(), own, gap), (vec![0, 3], vec![0, 1], 0.9));
        assert!((read[0].1 - 0.830_719).abs() < 1e-5 && read[1].1 == 0.0, "{read:?}");
        assert!((read[0].2 - 2.256_219).abs() < 1e-5 && (read[1].2 + 2.256_219).abs() < 1e-5, "{read:?}");
        let (far, _, _) = dash_route_taking(&d, 4, 2, &scored, Some(&[0, 2])).unwrap();
        assert_eq!((far[1].0, far[1].1, far[1].2), (2, 0.0, read[1].2));
        for given in [&[0usize][..], &[3, 0], &[0, 4], &[0, 0]] {
            let e = dash_route_taking(&d, 4, 2, &scored, Some(given)).unwrap_err().msg;
            assert!(e.contains("given a DASH router that reads 2 of 4 remote blocks"), "{given:?}: {e}");
        }
        // (a row's record, and the same row on its inputs as an engine traced them)
        let firsts = [1.0f32, 3.0, 5.0, 5.0, -2.0, 0.0, 9.0, 9.0];
        let keys: Vec<Vec<f32>> = firsts.iter().map(|&a| vec![a, 0.0]).collect();
        let c = KvCache { pos: (0..8).collect(), ikey: keys.clone(), ..KvCache::default() };
        let (ix, d) = dash_ix(2, 2, 1, 1, 2, 2.0, 0.01, 1.0);
        let own = dash_picks(&ix, &d, &[0.0, 0.0], &c, &[1.0, 0.0], 7, None).unwrap().record();
        let near = |got: &[f32], want: &[f32]| got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5);
        assert_eq!((&own.picks, &own.own, own.block), (&vec![1], &vec![1], 1));
        assert!(near(&own.score, &[2.0, 5.0, -1.0]), "{:?}", own.score);
        assert!(near(&[own.margin_between(&[1]), own.margin_between(&[0]), own.margin_between(&[2])], &[0.0, 0.6, 1.2]));
        let given = dash_picks_taking(&ix, &d, &[0.0, 0.0], &c, &[1.0, 0.0], 7, None, Some(&[0])).unwrap();
        assert_eq!((given.picks.clone(), given.record().picks, given.record().own), (vec![0, 1, 6, 7], vec![0], vec![1]));
        let on = dash_on(&ix, &d, &[1.0, 0.0], &[0.0, 0.0], &keys, 7, None).unwrap();
        assert_eq!((on.picks, on.own, on.score), (own.picks.clone(), own.own.clone(), own.score.clone()));
        // (a prompt of 3 tokens under the window that keeps it: blocks 0 and 1 alone hold keys of the prompt, block 1 its one key, 5)
        let told = dash_on(&ix, &d, &[1.0, 0.0], &[0.0, 0.0], &keys, 7, Some(3)).unwrap();
        assert!(told.own == [1] && near(&told.score, &[2.0, 5.0]), "{told:?}");
        assert!(dash_on(&ix, &d, &[1.0, 0.0], &[0.0, 0.0], &keys[..4], 7, None).is_none());
    }

    /// A row's keys and biases by hand: keys of two channels, the first 1, 3, 5, 5, -2, 0, 9, 9 at positions 0 to 7 and the second 0, blocks of 2
    /// positions, one of them the local window, a weighing vector of zeros (a block's summary its keys' mean: 2, 5, -1, 9) and a scale of 2 (a score is
    /// the summary times the query over sqrt(2), times 2 / sqrt(2): the summary itself for the query (1, 0)).
    ///  - the query at position 7: its window positions 6 and 7; blocks 0, 1 and 2 remote (block 3 is its own). The two best, blocks 1 and 0 (5 and 2:
    ///    z = 0 and -1.5, a support of one), have priors 1 and 0. One read: block 1, no bias. Two read, at a floor of 0.01: the logs 0 and -4.60517
    ///    about -2.302585, so block 1's keys take +2.302585 and block 0's -2.302585;
    ///  - the query (-1, 0) at position 6: its window positions 5 and 6. Block 2 (positions 4 and 5) is the best (1), then block 0 (-2): position 4 is
    ///    read as block 2's, with its bias, and position 5 as the window's, with none;
    ///  - a prompt of 3 tokens where the window keeps it: block 1's summary is of position 2 alone (5), block 2 holds no key of the prompt and is no
    ///    remote block, and position 3, which the model wrote, is read by no query past its window;
    ///  - while the query is in the first local block there is nothing remote.
    #[test]
    fn a_dash_rows_keys_and_biases_by_hand() {
        let firsts = [1.0f32, 3.0, 5.0, 5.0, -2.0, 0.0, 9.0, 9.0];
        let c = KvCache { pos: (0..8).collect(), ikey: firsts.iter().map(|&a| vec![a, 0.0]).collect(), ..KvCache::default() };
        let cls = [0.0f32, 0.0];
        let ln100 = 100f32.lln();
        let (one, d1) = dash_ix(2, 2, 1, 1, 2, 2.0, 0.01, 1.0);
        let r = dash_picks(&one, &d1, &cls, &c, &[1.0, 0.0], 7, None).unwrap();
        assert_eq!((r.picks, r.bias, r.blocks), (vec![2, 3, 6, 7], vec![0.0; 4], vec![(1, 1.0, 0.0)]));
        let (two, d2) = dash_ix(2, 2, 1, 2, 2, 2.0, 0.01, 1.0);
        let r = dash_picks(&two, &d2, &cls, &c, &[1.0, 0.0], 7, None).unwrap();
        assert_eq!(r.picks, vec![0, 1, 2, 3, 6, 7]);
        for (b, want) in r.bias.iter().zip([-0.5, -0.5, 0.5, 0.5, 0.0, 0.0]) {
            assert!((b - want * ln100).abs() < 1e-5, "{:?}", r.bias);
        }
        assert_eq!(r.blocks.iter().map(|b| (b.0, b.1)).collect::<Vec<_>>(), vec![(0, 0.0), (1, 1.0)]);
        // (blocks 1 and 0 lead block 2 by 2 - -1 in the largest score, 5)
        assert!((r.gap - 0.6).abs() < 1e-6, "{}", r.gap);
        // (a block read that reaches into the window: its key there is the window's)
        let r = dash_picks(&two, &d2, &cls, &c, &[-1.0, 0.0], 6, None).unwrap();
        assert_eq!(r.picks, vec![0, 1, 4, 5, 6]);
        for (b, want) in r.bias.iter().zip([-0.5, -0.5, 0.5, 0.0, 0.0]) {
            assert!((b - want * ln100).abs() < 1e-5, "{:?}", r.bias);
        }
        // (the prompt kept: its keys alone are remote)
        let r = dash_picks(&two, &d2, &cls, &c, &[1.0, 0.0], 7, Some(3)).unwrap();
        assert_eq!(r.picks, vec![0, 1, 2, 6, 7]);
        assert_eq!(r.blocks.iter().map(|b| (b.0, b.1)).collect::<Vec<_>>(), vec![(0, 0.0), (1, 1.0)]);
        for (b, want) in r.bias.iter().zip([-0.5, -0.5, 0.5, 0.0, 0.0]) {
            assert!((b - want * ln100).abs() < 1e-5, "{:?}", r.bias);
        }
        // (a prompt that ends inside the first block: one remote block, of one key)
        let r = dash_picks(&two, &d2, &cls, &c, &[1.0, 0.0], 7, Some(1)).unwrap();
        assert_eq!((r.picks, r.bias, r.blocks), (vec![0, 6, 7], vec![0.0; 3], vec![(0, 1.0, 0.0)]));
        // (nothing remote yet: every key at or before the query, and no choice)
        let r = dash_picks(&two, &d2, &cls, &c, &[1.0, 0.0], 1, None).unwrap();
        assert_eq!((r.picks, r.bias, r.blocks.len(), r.gap), (vec![0, 1], vec![0.0; 2], 0, f32::INFINITY));
        // (two local blocks: at position 7 blocks 0 and 1 are remote, positions 4 to 7 the window)
        let (wide, dw) = dash_ix(2, 2, 2, 1, 2, 2.0, 0.01, 1.0);
        let r = dash_picks(&wide, &dw, &cls, &c, &[1.0, 0.0], 7, None).unwrap();
        assert_eq!((r.picks, r.blocks), (vec![2, 3, 4, 5, 6, 7], vec![(1, 1.0, 0.0)]));
        // (what is no router: more than one head, more read than the entmax is over, no local block)
        let heads = Indexer { heads: 2, ..two.clone() };
        assert!(dash_picks(&heads, &d2, &cls, &c, &[1.0, 0.0], 7, None).unwrap_err().msg.contains("one head"));
        let (many, dm) = dash_ix(2, 2, 1, 3, 2, 2.0, 0.01, 1.0);
        assert!(dash_picks(&many, &dm, &cls, &c, &[1.0, 0.0], 7, None).is_err());
        let (none, dn) = dash_ix(2, 2, 0, 1, 2, 2.0, 0.01, 1.0);
        assert!(dash_picks(&none, &dn, &cls, &c, &[1.0, 0.0], 7, None).is_err());
    }

    /// DASH's rotary at page 0 is a rotary by position of the stated frequencies: of a head of 8, three pairs turn at 10,000^(-i / 3) (the exponents
    /// over the pairs that turn by position, "resample") or 10,000^(-2 i / 8) ("truncate"), and the fourth, the page's, does not turn. So the six
    /// channels of the first three pairs are the plain rotary of a head of 6 where the exponents are over those pairs, and channels 3 and 7 are as
    /// they were.
    #[test]
    fn the_dash_rotary_at_page_0_is_the_rotary_by_position() {
        use crate::runtime::kinds::{RopeScaling, RopeStyle};
        let of = |freq_dim: usize| Rope {
            theta: 1e4,
            dim: 8,
            freqs: 3,
            freq_dim,
            style: RopeStyle::Half,
            scaling: RopeScaling::None,
            mrope: None,
            alternate: false,
        };
        let (inv, af) = rope::inv_freq(&of(6));
        let third = (1e4f64).lpowf(-1.0 / 3.0);
        assert_eq!((inv.clone(), af), (vec![1.0, third as f32, (third * third) as f32, 0.0], 1.0));
        assert_eq!(rope::inv_freq(&of(8)).0, vec![1.0, 0.1, 0.01, 0.0]);
        let x = fill("dash.rope", 8, -1.0, 1.0);
        let mut y = x.clone();
        rope::apply(&of(6), &inv, af, &mut y, 5);
        let plain = Rope::plain(1e4, 6);
        let mut six = vec![x[0], x[1], x[2], x[4], x[5], x[6]];
        let (pi, pa) = rope::inv_freq(&plain);
        rope::apply(&plain, &pi, pa, &mut six, 5);
        assert_eq!(vec![y[0], y[1], y[2], y[4], y[5], y[6]], six);
        assert_eq!((y[3], y[7]), (x[3], x[7]));
        assert!(y[0] != x[0] && y[2] != x[2]);
    }

    /// DASH on a layer, against its parts written out. Fourteen tokens, 4 heads over 2 key heads of 8, blocks of 2 positions, two of them the window
    /// (4 positions), 2 remote blocks read of the 3 best.
    ///  - each token's router key in the cache is its product, normed by one plus the weight and turned at its position by the attention's rotary;
    ///  - while a row is in the first two blocks nothing is remote, and its output is the attention's over the whole context, bit for bit;
    ///  - every row's output is the softmax a head over the keys `dash_picks` gives it, each score plus its bias, written out here from the cache's
    ///    keys and values and the row's own turned queries;
    ///  - with a sigma past any log the biases move no score and a row is, bit for bit, the attention over the whole context on a cache of the keys read alone;
    ///  - where the window keeps the prompt (7 tokens) a written row reads no written key past its window, and the rows of the prompt are as with no
    ///    window; until the prompt's length is said every row is.
    /// A window that is not the local one, sinks and a router of another width are refused.
    #[test]
    fn dash_attention_by_hand() {
        use crate::runtime::kinds::{RopeScaling, RopeStyle};
        let (nh, nk, hd, hidden, tokens, prompt) = (4usize, 2usize, 8usize, 16usize, 14usize, 7u32);
        let (base, mut p) = layer(nh, nk, hd, hidden);
        let r = Rope {
            theta: 1e4,
            dim: hd,
            freqs: hd / 2 - 1,
            freq_dim: hd - 2,
            style: RopeStyle::Half,
            scaling: RopeScaling::None,
            mrope: None,
            alternate: false,
        };
        let whole = Attn { q_norm: None, k_norm: None, v_norm: None, rope: Some(r.clone()), ..base };
        for (role, lo, hi) in [("index_q", -0.3, 0.3), ("index_k", -0.3, 0.3)] {
            p.put(role, &[hd, hidden], fill(&format!("dash.{role}"), hd * hidden, lo, hi));
        }
        p.put("index_q_norm", &[hd], fill("dash.index_q_norm", hd, -0.1, 0.1));
        p.put("index_k_norm", &[hd], fill("dash.index_k_norm", hd, -0.1, 0.1));
        p.put("index_cls", &[hd], fill("dash.index_cls", hd, -1.0, 1.0));
        let (ix, d) = dash_ix(hd, 2, 2, 2, 3, 6.0, 1e-3, 1.0);
        let a = Attn { indexer: Some(ix.clone()), ..whole.clone() };
        let x = fill("attn.input", tokens * hidden, -1.0, 1.0);
        let row = |t: usize| &x[t * hidden..][..hidden];
        let mut all = KvCache::default();
        let plain: Vec<Vec<f32>> = (0..tokens).map(|t| step(&whole, &p, &mut all, row(t), t as u32).unwrap()).collect();
        let mut c = KvCache::default();
        let got: Vec<Vec<f32>> = (0..tokens).map(|t| step(&a, &p, &mut c, row(t), t as u32).unwrap()).collect();
        assert_eq!((&c.k, &c.v, c.ikey.len()), (&all.k, &all.v, tokens));
        // (a token's router key, and a row's router query)
        let routed = |role: &str, t: usize| {
            let (inv, af) = rope::inv_freq_at(&r, t as u32 + 1);
            dash_router_row(&d.norm, p.vec(&format!("{role}_norm")).unwrap(), &r, &inv, af, &p.prod(role, row(t)).unwrap(), t as u32)
        };
        for t in 0..tokens {
            assert_eq!(c.ikey[t], routed("index_k", t), "token {t}'s router key");
        }
        // (a row written out: the softmax a head over the keys read, each score plus its bias)
        let by_hand = |t: usize, read: &DashRead| {
            let mut q = p.prod("q", row(t)).unwrap();
            let (inv, af) = rope::inv_freq_at(&r, t as u32 + 1);
            q.chunks_mut(hd).for_each(|h| rope::apply(&r, &inv, af, h, t as u32));
            let mut out = Vec::new();
            for head in 0..nh {
                let kv = head / (nh / nk);
                let mut s: Vec<f32> =
                    read.picks.iter().zip(&read.bias).map(|(&j, &b)| dot(&q[head * hd..][..hd], &all.k[j][kv * hd..][..hd]) * whole.scale + b).collect();
                softmax(&mut s);
                out.extend((0..hd).map(|ch| read.picks.iter().zip(&s).map(|(&j, &w)| w * all.v[j][kv * hd + ch]).sum::<f32>()));
            }
            p.prod("o", &out).unwrap()
        };
        let (mut biased, mut left_out) = (0, 0);
        for t in 0..tokens {
            let read = dash_picks(&ix, &d, p.vec("index_cls").unwrap(), &c, &routed("index_q", t), t as u32, None).unwrap();
            assert_eq!(read.blocks.len(), (t / 2).saturating_sub(1).min(2), "row {t}");
            assert_eq!(got[t] == plain[t], t < 4 || read.picks.len() == t + 1 && read.bias.iter().all(|&b| b == 0.0), "row {t} against the whole context");
            crate::runtime::reference::testing::assert_close(&got[t], &by_hand(t, &read), 1e-5, &format!("row {t}"));
            biased += usize::from(read.bias.iter().any(|&b| b != 0.0));
            left_out += usize::from(read.picks.len() < t + 1);
        }
        assert!(biased >= 6 && left_out >= 4, "{biased} rows with a bias, {left_out} with keys left out");
        // (no bias: the attention over the whole context on the keys read alone, bit for bit)
        let (flat_ix, flat) = dash_ix(hd, 2, 2, 2, 3, 6.0, 1e-3, 1e38);
        let unbiased = Attn { indexer: Some(flat_ix.clone()), ..whole.clone() };
        let mut cu = KvCache::default();
        for t in 0..tokens {
            let o = step(&unbiased, &p, &mut cu, row(t), t as u32).unwrap();
            let read = dash_picks(&flat_ix, &flat, p.vec("index_cls").unwrap(), &cu, &routed("index_q", t), t as u32, None).unwrap();
            // (a bias below any score's last bit)
            assert!(read.bias.iter().all(|&b| b.abs() < 1e-30), "row {t}: {:?}", read.bias);
            let mut alone = KvCache::default();
            for &j in read.picks.iter().filter(|&&j| j != t) {
                (alone.pos.push(all.pos[j]), alone.k.push(all.k[j].clone()), alone.v.push(all.v[j].clone()));
            }
            assert_eq!(o, step(&whole, &p, &mut alone, row(t), t as u32).unwrap(), "row {t}");
        }
        // (the window that keeps the prompt, the local one)
        let kept = Attn { window: Some(4), prompt_kept: true, ..a.clone() };
        let mut ck = KvCache { prompt: Some(prompt), ..KvCache::default() };
        let mut differs = 0;
        for t in 0..tokens {
            let o = step(&kept, &p, &mut ck, row(t), t as u32).unwrap();
            let read = dash_picks(&ix, &d, p.vec("index_cls").unwrap(), &ck, &routed("index_q", t), t as u32, Some(prompt)).unwrap();
            assert!(read.picks.iter().all(|&j| j < prompt as usize || t - j < 4), "row {t}: {:?}", read.picks);
            crate::runtime::reference::testing::assert_close(&o, &by_hand(t, &read), 1e-5, &format!("row {t}, the prompt kept"));
            // (rows 0 to 9: their remote blocks, up to block 2, are whole blocks of the prompt; row 10's block 3 holds position 7, a written key)
            if t < 10 {
                assert_eq!(o, got[t], "row {t}: no remote block holds a written key yet");
            }
            differs += usize::from(o != got[t]);
        }
        assert!(differs >= 1, "no row read a written key remotely with no window");
        let mut open = KvCache::default();
        assert!((0..tokens).all(|t| step(&kept, &p, &mut open, row(t), t as u32).unwrap() == got[t]), "the prompt not ended");
        // (what it is not)
        let refused = |a: Attn, word: &str| {
            let e = step(&a, &p, &mut KvCache::default(), row(0), 0).unwrap_err().msg;
            assert!(e.contains(word), "{word}: {e}");
        };
        refused(Attn { window: Some(6), prompt_kept: true, ..a.clone() }, "under a window of Some(6)");
        refused(Attn { window: Some(4), ..a.clone() }, "the prompt kept false");
        refused(Attn { sinks: true, ..a.clone() }, "with sinks");
        refused(Attn { rope: None, ..a.clone() }, "no rotary");
        refused(Attn { indexer: Some(Indexer { head_dim: 4, ..ix.clone() }), ..a.clone() }, "a DASH router of 4 beside heads of 8");
        // (a description says the form where it is set, and the other forms' read as they did)
        assert!(format!("{a:?}").contains("form: Dash(Dash { norm:") && !format!("{whole:?}").contains("Dash"));
    }

    /// The regions indexer (`IndexForm::Regions`, Step5's) of `heads` index heads of `dim` whose first `rope` channels turn, regions of `block`
    /// positions, the `keep` best kept: the queries normed by one plus a weight, the key by a LayerNorm.
    fn regions(heads: usize, dim: usize, rope: usize, block: usize, keep: usize) -> Indexer {
        let key = Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps: 1e-5, rounding: crate::runtime::kinds::Rounding::F32 };
        Indexer {
            heads,
            head_dim: dim,
            top_k: keep * block,
            block,
            shared: false,
            form: IndexForm::Regions { query: Norm::rms_plus_one(1e-5), key },
            rope,
            rope_style: None,
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
        }
    }

    /// A closed region's summary by hand: a channel at a time the keys weighed by the softmax of their gates in that channel, rounded to bf16 and that
    /// to E4M3. Equal gates, the keys' mean; a gate ln 3 above the other, a quarter and three quarters; a gate far below the other, the other key
    /// alone. A channel whose gates are all 300 below the region's largest of any channel has no weight left in f32 and is 0. The rounding: a mean of
    /// 1.0625 is halfway between E4M3's 1 and 1.125 and goes to 1, the even one; 1.1875 to 1.25; a mean of 500 is held to 448; one of 2^-10 is 0 and
    /// one of 3 * 2^-10 is 2^-8. And the bf16 between: 1.0625 + 2^-9 is above the halfway point in f32 but 1.0625 in bf16, so it is 1, where its f32
    /// rounded at once would be 1.125.
    #[test]
    fn a_regions_summary_by_hand() {
        let keys: [&[f32]; 2] = [&[1.0, 2.0, -8.0], &[3.0, 6.0, 4.0]];
        let gates: [&[f32]; 2] = [&[0.5, 0.0, 30.0], &[0.5, 3f32.lln(), 0.0]];
        let got = region_summary(&keys, &gates);
        // (the largest gate is 30: the weights of the others are e^-29.5 and less, and their ratios what they were)
        assert_eq!(got, [2.0, 5.0, -8.0]);
        let far: [&[f32]; 2] = [&[0.5, 0.0, 300.0], &[0.5, 3f32.lln(), 0.0]];
        assert_eq!(region_summary(&keys, &far), [0.0, 0.0, -8.0]);
        // (one key: itself)
        assert_eq!(region_summary(&keys[..1], &gates[..1]), keys[0]);
        // (the rounding, a channel each: the two keys' mean under equal gates)
        let tiny = 2f32.powi(-10);
        let means = [1.0625, 1.1875, -1.0625, 500.0, -1e6, tiny, 3.0 * tiny, -tiny, 1.0625 + 2f32.powi(-9), 0.3];
        let (lo, hi): (Vec<f32>, Vec<f32>) = means.iter().map(|&m: &f32| (m - m / 4.0, m + m / 4.0)).unzip();
        let zero = vec![0.0; means.len()];
        let got = region_summary(&[&lo, &hi], &[&zero, &zero]);
        assert_eq!(got, [1.0, 1.25, -1.0, 448.0, -448.0, 0.0, 4.0 * tiny, 0.0, 1.0, 0.3125]);
        assert_eq!((got[7].to_bits(), region_e4m3(1.0625 + 2f32.powi(-9))), (0x8000_0000, 1.125));
    }

    /// A query is scored as its E4M3 value, and a score is the f32 sum of f32 products of E4M3 values: one index head of 4 with a weight of 1.5,
    /// regions of 2 positions, one kept. The query [1.0625, 1.1875, -0.3, 600] is scored as [1, 1.25, -0.3125, 448]. Region 0's summary is
    /// [1, 1, 0, 0]: 2.25, times the weight 3.375. Region 1's is [0, 0, 1, 0.0078125 (2^-7)]: -0.3125 + 3.5 = 3.1875, times the weight 4.78125: it is
    /// kept. A summary another engine held unrounded is scored as its E4M3 value: against summaries [1, 0, ..] and [0, 1.03125, ..] the queries
    /// [1.0625, 1, 0, 0] and [1, 1.0625, 0, 0] both score each region 1.5 (every value is 1 in E4M3) and keep the earlier, where in f32 the second
    /// query scores them 1.5 and 1.6435547 and would keep the later.
    #[test]
    fn a_regions_score_is_of_e4m3_values_by_hand() {
        let ix = regions(1, 4, 2, 2, 1);
        let sums = vec![vec![1.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 0.0078125]];
        let on = regions_on(&ix, &[1.0625, 1.1875, -0.3, 600.0], &[1.5], &sums, 4);
        assert_eq!((on.score.clone(), on.own.clone()), (vec![3.375, 4.78125], vec![2, 3, 4]));
        // (a summary another engine held unrounded is scored as its E4M3 value: 1.03125 is 1)
        let sums = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.03125, 0.0, 0.0]];
        let on = regions_on(&ix, &[1.0625, 1.0, 0.0, 0.0], &[1.5], &sums, 4);
        assert_eq!((on.score.clone(), on.own.clone()), (vec![1.5, 1.5], vec![0, 1, 4]));
        let on = regions_on(&ix, &[1.0, 1.0625, 0.0, 0.0], &[1.5], &sums, 4);
        assert_eq!((on.score.clone(), on.own.clone()), (vec![1.5, 1.5], vec![0, 1, 4]));
    }

    /// On a long context the regions kept under the release's rounding are not the regions f32 would keep, and not at near ties alone: 512 tokens
    /// in regions of 4 (127 closed before the last), 4 index heads of 64 one group, the 8 best kept. The keys, gates, queries and weights are drawn
    /// (bf16 values); the f32 choice is made here from the plain summaries and scores. Of the 64 queries at positions 448 to 511, 16 keep another set
    /// of regions than f32 does on this draw, and for 13 of those the f32 scores of the regions exchanged are more than a hundredth of the best
    /// score apart (a bf16 value's rounding is 2^-9 of it, an f32's 2^-24): the rounding is the choice, which is why it is the kind's.
    #[test]
    fn the_regions_kept_under_the_rounding_are_not_f32s() {
        let (dim, b, per, keep, tokens) = (64usize, 4usize, 4usize, 8usize, 512usize);
        let ix = regions(per, dim, 16, b, keep);
        let rows = |tag: &str, n: usize, w: usize, lo: f32, hi: f32| -> Vec<Vec<f32>> {
            fill(tag, n * w, lo, hi).chunks(w).map(|r| r.iter().map(|&v| bf16(v)).collect()).collect()
        };
        let (ikey, igate) = (rows("rounded.key", tokens, dim, -2.0, 2.0), rows("rounded.gate", tokens, dim, -1.0, 1.0));
        let (qs, ws) = (rows("rounded.q", 64, per * dim, -2.0, 2.0), rows("rounded.w", 64, per, -1.0, 1.0));
        let plain: Vec<Vec<f32>> = (0..tokens / b)
            .map(|r| {
                (0..dim)
                    .map(|ch| {
                        let e: Vec<f32> = (0..b).map(|i| igate[r * b + i][ch].lexp()).collect();
                        (0..b).map(|i| e[i] * ikey[r * b + i][ch]).sum::<f32>() / e.iter().sum::<f32>()
                    })
                    .collect()
            })
            .collect();
        let (mut apart, mut clear) = (0, 0);
        for (i, (q, w)) in qs.iter().zip(&ws).enumerate() {
            let pos = tokens - 64 + i;
            let c = KvCache { pos: (0..=pos as u32).collect(), ikey: ikey[..=pos].to_vec(), igate: igate[..=pos].to_vec(), ..Default::default() };
            let got = region_choices(&ix, 1, &c, q, w, pos as u32).unwrap().remove(0);
            let rounded: std::collections::BTreeSet<usize> = got.own.iter().map(|j| j / b).filter(|&r| r < pos / b).collect();
            assert_eq!(rounded.len(), keep);
            let score: Vec<f32> =
                plain[..pos / b].iter().map(|s| (0..per).map(|h| w[h] / (per as f32).sqrt() * dot(&q[h * dim..][..dim], s).max(0.0)).sum()).collect();
            let mut ord: Vec<usize> = (0..score.len()).collect();
            ord.sort_by(|&x, &y| score[y].total_cmp(&score[x]).then(x.cmp(&y)));
            let exact: std::collections::BTreeSet<usize> = ord[..keep].iter().copied().collect();
            if exact != rounded {
                apart += 1;
                // (the least f32 score that f32 alone keeps against the largest that the rounding alone keeps)
                let least = exact.difference(&rounded).map(|&r| score[r]).fold(f32::INFINITY, f32::min);
                let most = rounded.difference(&exact).map(|&r| score[r]).fold(f32::NEG_INFINITY, f32::max);
                clear += usize::from(least - most > 0.01 * score[ord[0]].abs());
            }
        }
        println!("of 64 queries, {apart} keep other regions than f32, {clear} of them by more than a hundredth of the best score");
        assert!(apart >= 12 && clear >= 8, "{apart} apart, {clear} clear");
    }

    /// The regions indexer's choice by hand: regions of 2 positions, 2 index heads of 2, one a key-value head, the best closed region kept beside the
    /// query's own. Seven tokens: regions 0, 1 and 2 are closed (their summaries the keys' means, the gates all 0: [2, 0], [0, 3] and [-3, 2]) and the
    /// query at position 6 is alone in region 3. Head 0's query is [1, 0] with a weight of 2: its scores are 4, 0 and 2 relu(-3) = 0, so it keeps
    /// region 0. Head 1's is [0, 1] with a weight of 1: 0, 3 and 2, so it keeps region 1, its choice a third of its largest score from another. A
    /// weight below 0 turns head 0's best score into its worst: it then keeps the earlier of the two regions that score 0. A gate ln 3 above its
    /// region's other moves that region's summary. With room for every closed region all are kept and no choice is near another. The records' scores are
    /// the closed regions', the query's own never among them, whole or not. A region before the query's with a key missing is refused.
    #[test]
    fn the_regions_indexers_choice_by_hand() {
        let ix = regions(2, 2, 2, 2, 1);
        let ikey: Vec<Vec<f32>> =
            [[1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 5.0], [-4.0, 2.0], [-2.0, 2.0], [9.0, 9.0]].iter().map(|k: &[f32; 2]| k.to_vec()).collect();
        let cache = |n: usize| KvCache { pos: (0..n as u32).collect(), ikey: ikey[..n].to_vec(), igate: vec![vec![0.0; 2]; n], ..Default::default() };
        let (q, w) = ([1.0f32, 0.0, 0.0, 1.0], [2.0f32, 1.0]);
        let c = cache(7);
        let got = region_choices(&ix, 2, &c, &q, &w, 6).unwrap();
        assert_eq!((got[0].own.clone(), got[1].own.clone()), (vec![0, 1, 6], vec![2, 3, 6]));
        assert_eq!((got[0].score.clone(), got[1].score.clone()), (vec![4.0, 0.0, 0.0], vec![0.0, 3.0, 2.0]));
        assert_eq!((got[0].gap, got[1].gap, got[0].block), (1.0, 1.0 / 3.0, 2));
        assert!(got.iter().all(|r| r.picks == r.own));
        // (the same rule a key-value head on another engine's inputs, `regions_on`: the head's queries and weights and the closed regions' summaries
        // give the head's own record; summaries past the regions closed before the query are not read)
        let sums: Vec<Vec<f32>> = [[2.0, 0.0], [0.0, 3.0], [-3.0, 2.0], [7.0, 7.0]].iter().map(|s: &[f32; 2]| s.to_vec()).collect();
        for (g, rec) in got.iter().enumerate() {
            let on = regions_on(&ix, &q[2 * g..][..2], &w[g..][..1], &sums, 6);
            assert_eq!((&on.own, &on.picks, &on.score, on.gap, on.block), (&rec.own, &rec.picks, &rec.score, rec.gap, rec.block), "head {g}");
        }
        assert_eq!(regions_on(&ix, &q, &w, &sums, 5).own, [0, 1, 4, 5]);
        assert_eq!(regions_on(&ix, &q[..2], &w[..1], &sums[..1], 3).own, [0, 1, 2, 3]);
        // (a weight below 0: the region its head scored best is its worst, and of the two at 0 the earlier is kept)
        let got = region_choices(&ix, 2, &c, &q, &[-1.0, 1.0], 6).unwrap();
        assert_eq!((got[0].own.clone(), got[0].score.clone()), (vec![2, 3, 6], vec![-2.0, 0.0, 0.0]));
        // (the two heads one group: their weighted scores add, each times 2^-0.5; regions 0 and 1 score 4 and 3 over the root, and 0 is kept)
        let one = region_choices(&ix, 1, &c, &q, &w, 6).unwrap();
        let by = 1.0 / 2f32.sqrt();
        assert_eq!((one.len(), one[0].own.clone(), one[0].score.clone()), (1, vec![0, 1, 6], vec![2.0 * by * 2.0, by * 3.0, by * 2.0]));
        // (a gate: token 1's first channel ln 3 above token 0's, so region 0's summary is [2.5, 0] and head 0 scores it 5)
        let mut gated = cache(7);
        gated.igate[1][0] = 3f32.lln();
        assert!((region_choices(&ix, 2, &gated, &q, &w, 6).unwrap()[0].score[0] - 5.0).abs() < 1e-6);
        // (the query's own region whole: no pool of the record all the same, and another choice of closed regions is judged by their scores)
        let got = region_choices(&ix, 2, &cache(6), &q, &w, 5).unwrap();
        assert_eq!((got[1].own.clone(), got[1].score.clone()), (vec![2, 3, 4, 5], vec![0.0, 3.0]));
        assert_eq!((got[1].margin_between(&[0, 1, 4, 5]), got[1].margin_between(&[2, 3, 4, 5])), (1.0, 0.0));
        assert!(got[1].margin_between(&[0, 1, 2, 3]).is_nan());
        // (room for every closed region: all kept, no choice near another)
        let all = region_choices(&Indexer { top_k: 6, ..ix.clone() }, 2, &c, &q, &w, 6).unwrap();
        assert!(all.iter().all(|r| r.own == [0, 1, 2, 3, 4, 5, 6] && r.gap == f32::INFINITY));
        // (the first region's rows: nothing closed before them)
        assert_eq!(region_choices(&ix, 2, &cache(2), &q, &w, 1).unwrap()[0].own, vec![0, 1]);
        // (what it is not)
        let short = KvCache { pos: vec![1, 2, 3], ikey: ikey[..3].to_vec(), igate: vec![vec![0.0; 2]; 3], ..Default::default() };
        assert!(region_choices(&ix, 2, &short, &q, &w, 3).unwrap_err().msg.contains("region 0 before position 3 holds 1 keys"));
        assert!(region_choices(&Indexer { heads: 3, ..ix.clone() }, 2, &c, &q, &w, 6).unwrap_err().msg.contains("whole groups of heads"));
        assert!(region_choices(&ix, 2, &KvCache { igate: Vec::new(), ..cache(7) }, &q, &w, 6).unwrap_err().msg.contains("0 gates for 7 tokens"));
    }

    /// The positions within which the regions indexer keeps every key (`Indexer::regions_whole`, `top_k + block`) are the reference's own: on random
    /// keys, gates, queries and weights, every group of index heads keeps every entry at every position below the bound, the last one among them,
    /// and at the bound itself each leaves one closed region's entries out. For regions of 2 with 1 kept, of 4 with 3, of 3 with 5, the small case's
    /// (4 with 255: 1,024) and the release's (8 with 512: 4,104). Another form has no such positions, nor has one that keeps no whole region.
    #[test]
    fn the_regions_indexer_keeps_every_key_within_its_bound_and_leaves_a_region_out_at_it() {
        for (block, keep, want) in [(2usize, 1usize, 4usize), (4, 3, 16), (3, 5, 18), (4, 255, 1024), (8, 512, 4104)] {
            let ix = regions(4, 2, 2, block, keep);
            let bound = ix.regions_whole().unwrap();
            assert_eq!(bound, want, "regions of {block}, {keep} kept");
            let n = bound + 1;
            let (keys, gates) = (fill("bound.keys", n * 2, -1.0, 1.0), fill("bound.gates", n * 2, -2.0, 2.0));
            let (q, w) = (fill("bound.q", 4 * 2, -1.0, 1.0), fill("bound.w", 4, -1.0, 1.0));
            let cache = |n: usize| KvCache {
                pos: (0..n as u32).collect(),
                ikey: keys.chunks(2).take(n).map(<[f32]>::to_vec).collect(),
                igate: gates.chunks(2).take(n).map(<[f32]>::to_vec).collect(),
                ..Default::default()
            };
            // (below the bound: every entry, for both groups; the positions near a region's edge and the last one)
            for p in (0..bound).filter(|p| p % block == 0 || p % block == block - 1 || *p + 2 * block >= bound) {
                let got = region_choices(&ix, 2, &cache(p + 1), &q, &w, p as u32).unwrap();
                assert!(got.iter().all(|r| r.own.len() == p + 1 && r.gap == f32::INFINITY), "regions of {block}, {keep} kept: position {p}");
            }
            // (at the bound: one closed region more than a group keeps is before the query, and each group leaves a whole one out)
            let got = region_choices(&ix, 2, &cache(bound + 1), &q, &w, bound as u32).unwrap();
            assert!(got.iter().all(|r| r.own.len() == bound + 1 - block && r.gap.is_finite()), "regions of {block}, {keep} kept: the bound");
        }
        assert_eq!(Indexer { form: IndexForm::LAYER_KEYS, ..regions(4, 2, 2, 4, 3) }.regions_whole(), None);
        assert_eq!(Indexer { top_k: 2, ..regions(4, 2, 2, 4, 3) }.regions_whole(), None);
    }

    /// A regions indexer's key that another engine keeps is taken where right roundings of the reference's product make it, and no other (`RegionMade::makes`):
    /// 200 keys of 64 channels, 16 of them turned, one value of each product at the middle of two bf16. The key made from it rounded either way is taken,
    /// and it is another in channels the value is not in; one made from a value a step off that lies at no middle, a channel a step off, half of the one way's
    /// channels beside half of the other's, and a key not rounded before its turn are not.
    #[test]
    fn a_regions_key_is_one_that_right_roundings_make_or_it_is_refused() {
        let (dim, near) = (64usize, 1e-5f32);
        let key = Norm { kind: NormKind::Layer, ..Norm::rms(1e-5) };
        let rope = Rope::plain(1e4, 16);
        let (inv, af) = rope::inv_freq(&rope);
        let bfs = |v: Vec<f32>| v.into_iter().map(bf16).collect::<Vec<f32>>();
        let step = |x: f32| f32::from_bits(x.to_bits() + 0x1_0000);
        let (mut spread, mut stepped, mut mixed, mut once) = (0, 0, 0, 0);
        for n in 0..200u32 {
            let mut raw = fill(&format!("regions.middle.{n}"), dim, 0.25, 2.0);
            raw.iter_mut().enumerate().for_each(|(i, x)| *x = bf16(*x) * if i % 3 == 0 { -1.0 } else { 1.0 });
            let at = n as usize % dim;
            raw[at] = (raw[at].abs() + step(raw[at].abs())) / 2.0 + 0.3 * near;
            let (w, b) = (bfs(fill("regions.middle.w", dim, 0.5, 1.5)), bfs(fill("regions.middle.b", dim, -0.1, 0.1)));
            let how = RegionKey { norm: key, w: Some(w), b, rope: rope.clone(), inv: inv.clone(), af };
            let made = RegionMade { key: raw.clone(), gate: Vec::new(), how, pos: n };
            let (own, other) = (made.how.key(&bfs(raw.clone()), n), made.other(at));
            assert!(made.makes(&own, near) && made.makes(&other, near), "key {n}, its product's value {at} either way");
            let apart: Vec<usize> = (0..dim).filter(|&i| own[i] != other[i]).collect();
            spread += apart.iter().filter(|&&i| i != at).count();
            // (a value that lies at no middle, rounded the wrong way, where that moves the key at all; and one channel of the key a step off)
            let wrong = made.other((at + 1) % dim);
            if wrong != own && wrong != other {
                assert!(!made.makes(&wrong, near), "key {n}: a value of the product a step off");
                stepped += 1;
            }
            let mut off = own.clone();
            off[(at + 30) % dim] = step(off[(at + 30) % dim]);
            assert!(!made.makes(&off, near) || off == other, "key {n}: a channel a step off");
            // (half of the channels by one rounding of the value, half by the other: no one key)
            if apart.len() > 1 {
                let cut = apart[apart.len() / 2];
                let halves: Vec<f32> = (0..dim).map(|i| if i < cut { own[i] } else { other[i] }).collect();
                mixed += usize::from(!made.makes(&halves, near));
            }
            let late = bfs(made.how.turned(&made.how.normed(&bfs(raw.clone())), n));
            once += usize::from(late != own && !made.makes(&late, near));
        }
        println!("{spread} other channels moved; refused: {stepped} keys of a wrong step, {mixed} mixed, {once} rounded once");
        assert!(spread >= 200 && stepped >= 100 && mixed >= 50 && once >= 150, "{spread}, {stepped}, {mixed}, {once}");
    }

    /// Every key that right roundings make is taken, of 3,000 products each made four times more in f32 values moved by up to half of what two engines' may
    /// differ by, normed with the mean taken away before the squares and not after them; a value close to 0 moves the mean and the variance, and so each of the
    /// other channels. Every third product has one value some four times the others: what the engines may differ by is by the largest, so more of its values lie
    /// at a middle, in some rows more than ten. The same keys with one channel a step off are refused.
    #[test]
    fn every_key_that_right_roundings_make_is_taken() {
        let dim = 64usize;
        let key = Norm { kind: NormKind::Layer, ..Norm::rms(1e-5) };
        let rope = Rope::plain(1e4, 16);
        let (inv, af) = rope::inv_freq(&rope);
        let bfs = |v: Vec<f32>| v.into_iter().map(bf16).collect::<Vec<f32>>();
        let (w, b) = (bfs(fill("regions.right.w", dim, 0.5, 1.5)), bfs(fill("regions.right.b", dim, -0.1, 0.1)));
        let (mut refused, mut stepped, mut many) = (0, 0, 0);
        for n in 0..3000u32 {
            let two = ["x", "y"].map(|k| fill(&format!("regions.right.{k}.{n}"), dim, -1.3, 1.3));
            let mut raw: Vec<f32> = two[0].iter().zip(&two[1]).map(|(x, y)| x + y).collect();
            if n % 3 == 0 {
                raw.iter_mut().for_each(|x| *x *= 0.4);
                raw[n as usize % dim] = 4.5;
            }
            let near = crate::runtime::reference::testing::f32_sums_apart(16, 256, raw.iter().fold(0f32, |m, x| m.max(x.abs())));
            let middle = |x: &&f32| bf16(**x - near) != bf16(**x + near) && bf16(**x + near) - bf16(**x - near) > 4.0 * near;
            many += usize::from(raw.iter().filter(middle).count() > 10);
            let how = RegionKey { norm: key, w: Some(w.clone()), b: b.clone(), rope: rope.clone(), inv: inv.clone(), af };
            let made = RegionMade { key: raw.clone(), gate: Vec::new(), how, pos: n % 40 };
            for k in 0..4 {
                let off = fill(&format!("regions.right.off.{n}.{k}"), dim, -0.5, 0.5);
                let x: Vec<f32> = raw.iter().zip(&off).map(|(r, e)| bf16(r + e * near)).collect();
                let mean = x.iter().sum::<f32>() / dim as f32;
                let r = 1.0 / (x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32 + key.eps).sqrt();
                let y: Vec<f32> = x.iter().enumerate().map(|(i, v)| (v - mean) * r * w[i] + b[i]).collect();
                let mut kept = bfs(made.how.turned(&bfs(y), made.pos));
                refused += usize::from(!made.makes(&kept, near));
                let at = (4 * n as usize + k) % dim;
                kept[at] = f32::from_bits(kept[at].to_bits() + 0x1_0000);
                stepped += usize::from(!made.makes(&kept, near));
            }
        }
        println!("of 12,000 keys {refused} refused; with a channel a step off {stepped}; {many} products of more than ten values at a middle");
        assert!(refused == 0 && stepped > 11_000 && many > 10, "{refused}, {stepped}, {many}");
    }

    /// A layer with the regions indexer against its parts. Four heads of 8 over two key-value heads, a gate a head, the output product the identity
    /// (so a row's output is its heads' outputs side by side); four index heads of 8, two a key-value head, their first 4 channels turned, regions of 2
    /// positions, the best one kept beside the query's own. Each row's index queries, key, gate and weights are made here from the products, the
    /// norms and a rotary of the attention's theta over 4 channels (not the attention's own, which spans the head), each product, norm weight, normed
    /// value, cos, sin and turned value rounded to bf16 by its bits; each closed region's summary by its exponentials, rounded to bf16 and then to the
    /// FP8 format by the format's definition; each group's choice by its scores of the queries' FP8 values. A row's output is then, bit for bit and a key-value head at a time, the attention with
    /// no indexer on a cache of the keys that group kept; while one region at most is closed (the first four rows) that is the attention over every
    /// key, and later rows leave regions out. The cache holds every token's key and gate, and the records are the choices made here. Under a window,
    /// with no rotary, or with index heads that are no whole groups, the layer is refused.
    #[test]
    fn a_layer_with_the_regions_indexer_against_its_parts() {
        let (nh, nk, hd, hidden, tokens) = (4usize, 2usize, 8usize, 32usize, 11usize);
        let (plain, mut p) = layer(nh, nk, hd, hidden);
        let plain = Attn { gate: Some(OutGate { act: crate::runtime::kinds::Act::Sigmoid, from: GateFrom::Head, norm: None }), ..plain };
        p.put("o", &[hidden, hidden], (0..hidden * hidden).map(|i| if i / hidden == i % hidden { 1.0 } else { 0.0 }).collect());
        p.put("g", &[nh, hidden], fill("regions.g", nh * hidden, -0.2, 0.2));
        let ix = regions(4, 8, 4, 2, 1);
        for (role, rows) in [("index_q", 4 * 8), ("index_k", 8), ("index_z", 8), ("index_w", 4)] {
            p.put(role, &[rows, hidden], fill(&format!("regions.{role}"), rows * hidden, -0.3, 0.3));
        }
        p.put("index_q_norm", &[8], fill("regions.qn", 8, -0.5, 0.5));
        p.put("index_k_norm", &[8], fill("regions.kn", 8, 0.5, 1.5));
        p.put("index_k_norm_bias", &[8], fill("regions.kb", 8, -0.1, 0.1));
        let a = Attn { indexer: Some(ix.clone()), ..plain.clone() };
        let x = fill("regions.input", tokens * hidden, -1.0, 1.0);
        let row = |t: usize| &x[t * hidden..][..hidden];
        // (every token's key and value as the attention holds them, and the attention over every key)
        let mut all = KvCache::default();
        let whole: Vec<Vec<f32>> = (0..tokens).map(|t| step(&plain, &p, &mut all, row(t), t as u32).unwrap()).collect();
        // (the indexer's parts, made here)
        let IndexForm::Regions { query, key } = ix.form else { unreachable!() };
        let turn = Rope::plain(1e4, 4);
        let (inv, af) = rope::inv_freq(&turn);
        let (mut keys, mut gates, mut queries, mut weights) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        // (a bf16 value, and a value of the FP8 format by its definition: the nearest of the 127 sizes m 2^-9 (m 0 to 7) and (1 + m / 8) 2^(e - 7)
        // (e 1 to 15, but for the last of e 15), a tie to the one of an even place among them)
        let r16 = |v: f32| f32::from_bits((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) & 0xffff_0000);
        let sizes: Vec<f64> =
            (0..8).map(|m| m as f64 / 512.0).chain((1..16).flat_map(|e| (0..8).map(move |m| (1.0 + m as f64 / 8.0) * 2f64.powi(e - 7)))).take(127).collect();
        let fp8 = |v: f32| -> f32 {
            let a = v.abs() as f64;
            let i = (0..127).min_by(|&x, &y| (sizes[x] - a).abs().total_cmp(&(sizes[y] - a).abs()).then((x % 2).cmp(&(y % 2)))).unwrap();
            (sizes[i] as f32).copysign(v)
        };
        let bfs = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(r16).collect() };
        let turn_at = |x: &mut [f32], t: usize| {
            for (i, &f) in inv.iter().enumerate() {
                let ang = t as f32 * f;
                let (cos, sin) = (r16((ang as f64).lcos() as f32 * af), r16((ang as f64).lsin() as f32 * af));
                let (re, im) = (x[i], x[i + 2]);
                (x[i], x[i + 2]) = (r16(re * cos - im * sin), r16(im * cos + re * sin));
            }
        };
        let (qn, kn, kb) =
            (bfs(p.vec("index_q_norm").unwrap().to_vec()), bfs(p.vec("index_k_norm").unwrap().to_vec()), bfs(p.vec("index_k_norm_bias").unwrap().to_vec()));
        for t in 0..tokens {
            let mut q = bfs(p.prod("index_q", row(t)).unwrap());
            for head in q.chunks_mut(8) {
                let y = bfs(norm(&query, head, Some(&qn), None));
                head.copy_from_slice(&y);
                turn_at(head, t);
            }
            // (the key's LayerNorm with the variance as the mean square less the mean's square)
            let raw = bfs(p.prod("index_k", row(t)).unwrap());
            let mean = raw.iter().sum::<f32>() / 8.0;
            let rstd = 1.0 / (raw.iter().map(|v| v * v).sum::<f32>() / 8.0 - mean * mean + key.eps).sqrt();
            let mut k: Vec<f32> = (0..8).map(|i| r16((raw[i] - mean) * rstd * kn[i] + kb[i])).collect();
            turn_at(&mut k, t);
            (keys.push(k), gates.push(bfs(p.prod("index_z", row(t)).unwrap())), queries.push(q), weights.push(bfs(p.prod("index_w", row(t)).unwrap())));
        }
        // (a region's summary: every gate less the region's largest of any channel, then bf16, then the FP8 value)
        let summary = |r: usize| -> Vec<f32> {
            let top = (0..2).flat_map(|i| gates[2 * r + i].iter().copied()).fold(f32::NEG_INFINITY, f32::max);
            (0..8)
                .map(|ch| {
                    let e: Vec<f32> = (0..2).map(|i| (gates[2 * r + i][ch] - top).lexp()).collect();
                    fp8(r16((e[0] * keys[2 * r][ch] + e[1] * keys[2 * r + 1][ch]) / (e[0] + e[1])))
                })
                .collect()
        };
        let chosen = |t: usize, g: usize| -> Vec<usize> {
            let score = |r: usize| -> f32 {
                let s = summary(r);
                let q: Vec<f32> = queries[t].iter().map(|&v| fp8(v)).collect();
                (0..2).map(|i| 2 * g + i).map(|h| weights[t][h] / 2f32.sqrt() * dot(&q[h * 8..][..8], &s).max(0.0)).sum()
            };
            let best = (0..t / 2).max_by(|&x, &y| score(x).total_cmp(&score(y)).then(y.cmp(&x)));
            (0..=t).filter(|&j| j / 2 == t / 2 || Some(j / 2) == best).collect()
        };
        let mut c = KvCache { picked: Some(vec![Vec::new(); nk]), ..KvCache::default() };
        let mut left_out = 0;
        for t in 0..tokens {
            let got = step(&a, &p, &mut c, row(t), t as u32).unwrap();
            for g in 0..nk {
                let picks = chosen(t, g);
                assert_eq!(c.picked.as_ref().unwrap()[g][t].own, picks, "row {t}, key-value head {g}");
                let mut part = KvCache::default();
                for &j in picks.iter().filter(|&&j| j != t) {
                    (part.pos.push(all.pos[j]), part.k.push(all.k[j].clone()), part.v.push(all.v[j].clone()));
                }
                let want = step(&plain, &p, &mut part, row(t), t as u32).unwrap();
                assert_eq!(got[g * 16..][..16], want[g * 16..][..16], "row {t}, key-value head {g}");
                left_out += usize::from(picks.len() <= t);
            }
            assert_eq!(got == whole[t], t < 4 || (0..nk).all(|g| chosen(t, g).len() == t + 1), "row {t} against every key");
            assert_eq!((&c.ikey[t], &c.igate[t]), (&keys[t], &gates[t]), "row {t}: the cache's key and gate");
        }
        assert!(left_out >= 12, "{left_out} choices leave a region out");
        assert_eq!((c.k, c.v, c.ikey.len(), c.igate.len()), (all.k, all.v, tokens, tokens));
        // (another engine's keys and gates in the place of its own, here those of the tokens in the opposite order: held and chosen by; and what it made of
        // each token itself, which makes the token's own key and not another token's)
        let theirs: Vec<(Vec<f32>, Vec<f32>)> = keys.iter().cloned().zip(gates.iter().cloned()).rev().collect();
        let mut on = KvCache { ikept: theirs.iter().cloned().collect(), imade: Some(Vec::new()), picked: Some(vec![Vec::new(); nk]), ..KvCache::default() };
        for t in 0..tokens {
            step(&a, &p, &mut on, row(t), t as u32).unwrap();
            assert_eq!((&on.ikey[t], &on.igate[t]), (&theirs[t].0, &theirs[t].1), "row {t}: the key and gate given");
            let made = &on.imade.as_ref().unwrap()[t];
            assert!(made.makes(&keys[t], 1e-7) && !made.makes(&keys[(t + 1) % tokens], 1e-7), "row {t}: the key it made");
        }
        assert!(on.ikept.is_empty() && (0..nk).any(|g| (0..tokens).any(|t| on.picked.as_ref().unwrap()[g][t].own != chosen(t, g))));
        // (a check's picks in the place of a group's own: taken for that key-value head, the other's its own)
        let mut given = KvCache { take: vec![Default::default(); nk], picked: Some(vec![Vec::new(); nk]), ..KvCache::default() };
        for t in 0..6 {
            if t == 5 {
                given.take[1].push_back(vec![0, 1, 2, 3, 4, 5]);
            } else {
                given.take.iter_mut().for_each(|q| q.push_back(Vec::new()));
            }
            if t == 5 {
                given.take[0].push_back(Vec::new());
            }
            let got = step(&a, &p, &mut given, row(t), t as u32).unwrap();
            if t == 5 {
                assert_eq!((&got[16..], &got[..16] != &whole[t][..16]), (&whole[t][16..], chosen(t, 0).len() < 6));
                let rec = &given.picked.as_ref().unwrap()[1][t];
                assert_eq!((rec.picks.clone(), rec.own.clone()), (vec![0, 1, 2, 3, 4, 5], chosen(t, 1)));
            }
        }
        // (what it is not)
        let refused = |a: Attn, words: &str| {
            let e = step(&a, &p, &mut KvCache::default(), row(0), 0).unwrap_err();
            assert!(e.msg.contains(words), "{}", e.msg);
        };
        refused(Attn { window: Some(4), ..a.clone() }, "under a window of Some(4)");
        refused(Attn { rope: None, ..a.clone() }, "a regions indexer with no rotary");
        refused(Attn { indexer: Some(Indexer { heads: 3, ..ix.clone() }), ..a.clone() }, "a regions indexer of 3 heads of 8");
        refused(Attn { indexer: Some(Indexer { rope: 3, ..ix.clone() }), ..a.clone() }, "3 channels turned");
        // (a description says the form where it is set)
        assert!(format!("{a:?}").contains("form: Regions { query:") && !format!("{plain:?}").contains("Regions"));
    }
}
