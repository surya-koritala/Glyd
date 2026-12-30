//! DeepSeek-V4's attention (`kinds::Comp`), as transformers' `DeepseekV4Attention` computes it: one K = V head over a sliding window and
//! the compressed entries of closed windows (HCA, or CSA with overlapping windows and an indexer's choice), learned sinks, the output
//! rotated back at the query's position and projected through grouped low-rank products. Where the reference simulates a release's quantizations
//! (`Params::sim`: the form of FP8 blocks of 32, src/cpu_fp4.rs `Sim::B32`), each after its rotary: the window's key E4M3 in 32s, the entries E2M1 in
//! 16s at E4M3 scales, the indexer's queries and keys E2M1 in 32s; and the output E4M3 in 32s before its grouped low rank.

use super::Libm;
use super::{dot, norm::norm, rope, softmax, Params};
use crate::cpu_fp4::{fp4_e4m3_sim, fp4_sim, fp8_sim};
use crate::ffi::{err, Result};
use crate::runtime::kinds::{Comp, CompShare, GateFrom, IndexForm, Indexer, Norm, Rope};
use std::collections::BTreeMap;

/// One compressor's tokens (each its projection and its gate plus the position bias) and the entries of its closed windows, normed and
/// rotated, and as normed before the rotation (`raw`: V4.1's indexer keys are made of these).
#[derive(Clone, Default)]
pub struct Pool {
    rows: Vec<(Vec<f32>, Vec<f32>)>,
    pub entries: Vec<Vec<f32>>,
    pub raw: Vec<Vec<f32>>,
}

/// A sequence's state in one layer: the window's keys by position, the compressor's and the indexer's pools; and V4.1's shared parts (`kinds::CompShare`):
/// the indexer's keys of the entries, each query position's picks and published candidate blocks, which a layer that reads another's has from it.
/// `take`: a check's picks for the queries to come, each in turn (another engine's), in the place of this layer's own indexer's choice (an empty one: its
/// own); `picked`, where Some, each query's choice as the kinds' reference records them (`mla::Picked`, an entry a pool of its own): the indexer's own
/// beside the one taken, the visible entries' scores (those its candidate blocks leave out, -inf). A layer that reads another's picks has none of either.
#[derive(Clone, Default)]
pub struct CompState {
    pub win: Vec<(u32, Vec<f32>)>,
    pub comp: Pool,
    pub idx: Pool,
    /// The last query's indexer choice: how near it was to another (`ffn::margin`).
    pub margin: f32,
    pub ikeys: Vec<Vec<f32>>,
    pub picks: BTreeMap<u32, Vec<usize>>,
    pub cands: BTreeMap<u32, (usize, Vec<usize>)>,
    pub take: std::collections::VecDeque<Vec<usize>>,
    pub picked: Option<Vec<super::mla::Picked>>,
    /// Of an attention that keeps bf16 over f32 sums (`Comp::kept`), where a check asks: the window's keys another engine kept of the tokens to come, in the
    /// place of the rounding of the reference's own, and each token's before any rounding (`mla::LatentCache`'s `kept` and `made_f32`).
    pub kept: std::collections::VecDeque<Vec<f32>>,
    pub made_f32: Option<Vec<Vec<f32>>>,
}

impl CompState {
    /// The query at `pos`'s choice among its `n` visible entries: the indexer's own (`own`, by `score`) or a check's in its place (`take`'s next, entries the
    /// query sees, each once, in order); recorded where `picked` is kept.
    fn choose(&mut self, own: Vec<usize>, score: Vec<f32>, top_k: usize, pos: u32, n: usize) -> Result<Vec<usize>> {
        let gap = super::ffn::margin(&score, top_k);
        self.margin = gap;
        let picks = match self.take.pop_front().filter(|t| !t.is_empty()) {
            Some(t) if t.windows(2).any(|w| w[0] >= w[1]) || t.iter().any(|&e| e >= n) => {
                return err(format!("a compressed attention's picks to take of {t:?}: entries the query at {pos} sees ({n}), each once, in order"))
            }
            Some(t) => t,
            None => own.clone(),
        };
        if let Some(v) = self.picked.as_mut() {
            v.push(super::mla::Picked { picks: picks.clone(), own, gap, score, block: 1 });
        }
        Ok(picks)
    }
}

/// `x` rotated by `pos` (or back by it) on its trailing `r.dim` values.
fn turn(r: &Rope, x: &mut [f32], pos: u32, back: bool) {
    let (inv, af) = rope::inv_freq(r);
    let n = x.len();
    let t = &mut x[n - r.dim..];
    if back {
        let neg: Vec<f32> = inv.iter().map(|f| -f).collect();
        rope::apply(r, &neg, af, t, pos);
    } else {
        rope::apply(r, &inv, af, t, pos);
    }
}

impl Pool {
    /// Token `pos`'s input x into the pool `pre` (`comp` or `idx`) of width `d`: where it closes a window, that window's entry.
    #[allow(clippy::too_many_arguments)]
    fn step(&mut self, c: &Comp, p: &Params, pre: &str, d: usize, x: &[f32], pos: u32) -> Result<()> {
        let (r, ov) = (c.ratio, c.overlap);
        let w = (1 + ov as usize) * d;
        let kv = p.prod(&format!("{pre}_kv"), x)?;
        // (a window of one token has no gate: its softmax is 1; V4.1's windows no position bias)
        let mut g = if r == 1 { vec![0.0; w] } else { p.prod(&format!("{pre}_gate"), x)? };
        if c.ape {
            let ape = p.vec(&format!("{pre}_ape"))?;
            g.iter_mut().zip(&ape[(pos as usize % r) * w..][..w]).for_each(|(a, b)| *a += b);
        }
        if kv.len() != w || g.len() != w {
            return err(format!("DeepSeek-V4 {pre}: projections of {} and {} values for {w}", kv.len(), g.len()));
        }
        self.rows.push((kv, g));
        if (pos as usize + 1) % r != 0 {
            return Ok(());
        }
        let i = (pos as usize + 1) / r - 1;
        let mut entry = vec![0f32; d];
        for (ch, e) in entry.iter_mut().enumerate() {
            // (value, gate) of each token the channel pools
            let mut cand: Vec<(f32, f32)> = Vec::new();
            if ov && i > 0 {
                cand.extend(self.rows[(i - 1) * r..i * r].iter().map(|(k, g)| (k[ch], g[ch])));
            }
            let o = if ov { d } else { 0 };
            cand.extend(self.rows[i * r..(i + 1) * r].iter().map(|(k, g)| (k[o + ch], g[o + ch])));
            let mut s: Vec<f32> = cand.iter().map(|c| c.1).collect();
            softmax(&mut s);
            *e = cand.iter().zip(&s).map(|(c, &a)| c.0 * a).sum();
        }
        // (the indexer's entries normed as its gated form's keys are, `idx_norm`; the attention's by `comp_norm`)
        let n = match (&c.indexer, pre) {
            (Some(Indexer { form: IndexForm::Gated { key }, .. }), "idx") => *key,
            _ => Norm::rms(c.norm_eps),
        };
        let mut entry = norm(&n, &entry, Some(p.vec(&format!("{pre}_norm"))?), None);
        self.raw.push(entry.clone());
        turn(&c.rope, &mut entry, (i * r) as u32, false);
        if pre == "idx" {
            p.quantize(&mut entry, fp4_sim, 32);
        } else {
            p.quantize(&mut entry, fp4_e4m3_sim, 16);
        }
        self.entries.push(entry);
        Ok(())
    }
}

/// A V4.1 index source's picks for the query at `pos` (its `n` visible entries, their keys `st.ikeys`): the scores, masked outside the candidate
/// source's blocks where it reads them; where this layer is the candidate source, its blocks published; the best `top_k` kept, in order. Both are
/// kept in the state by position for the layers that read them.
#[allow(clippy::too_many_arguments)]
fn shared_picks(c: &Comp, ix: &Indexer, sh: &CompShare, p: &Params, st: &mut CompState, qr: &[f32], x: &[f32], pos: u32, n: usize) -> Result<Vec<usize>> {
    if st.ikeys.len() < n {
        return err(format!("CSA2: {} indexer keys for {n} entries", st.ikeys.len()));
    }
    // (before the first window closes there is nothing to pick, or to publish)
    if n == 0 {
        let none = st.choose(Vec::new(), Vec::new(), ix.top_k, pos, 0)?;
        st.picks.insert(pos, none.clone());
        return Ok(none);
    }
    let mut qi = p.prod("idx_q_b", qr)?;
    for h in qi.chunks_mut(ix.head_dim) {
        turn(&c.rope, h, pos, false);
        p.quantize(h, fp4_sim, 32);
    }
    let wts: Vec<f32> = p.prod("idx_weights", x)?.iter().map(|w| w * (ix.heads as f32).lpowf(-0.5)).collect();
    let sc = (ix.head_dim as f32).lpowf(-0.5);
    let score: Vec<f32> =
        st.ikeys[..n].iter().map(|k| (0..ix.heads).map(|h| dot(&qi[h * ix.head_dim..][..ix.head_dim], k).max(0.0) * sc * wts[h]).sum()).collect();
    // (the candidate source: each block's best score, the newest visible entry's block first, then the best others; published with the block's size)
    if let Some((b, top)) = sh.publish {
        let nb = n.div_ceil(b);
        let best: Vec<f32> = (0..nb).map(|k| score[k * b..((k + 1) * b).min(n)].iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
        let newest = (n - 1) / b;
        let mut ord: Vec<usize> = (0..nb).filter(|&k| k != newest).collect();
        ord.sort_by(|&a, &z| best[z].total_cmp(&best[a]).then(a.cmp(&z)));
        let mut blocks: Vec<usize> = std::iter::once(newest).chain(ord).take(top).collect();
        blocks.sort();
        st.cands.insert(pos, (b, blocks));
    }
    // (an index source after it: the entries outside the published blocks are not candidates)
    let inside: Box<dyn Fn(usize) -> bool> = match (sh.candidates, sh.publish) {
        (Some(src), None) => {
            let (b, blocks) =
                st.cands.get(&pos).cloned().ok_or_else(|| crate::ffi::Error(format!("CSA2: no candidate blocks of position {pos} from block {src}")))?;
            Box::new(move |j| blocks.binary_search(&(j / b)).is_ok())
        }
        _ => Box::new(|_| true),
    };
    let mut ord: Vec<usize> = (0..n).filter(|&j| inside(j)).collect();
    ord.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    ord.truncate(ix.top_k);
    ord.sort();
    // (the entries the candidate blocks leave out scored -inf: no choice of the indexer's)
    let score: Vec<f32> = score.iter().enumerate().map(|(j, &v)| if inside(j) { v } else { f32::NEG_INFINITY }).collect();
    let chosen = st.choose(ord, score, ix.top_k, pos, n)?;
    st.picks.insert(pos, chosen.clone());
    Ok(chosen)
}

/// The q latent of `x` (the block's normed input) and its query heads at `pos`, each normed (where the kind says) and rotated.
pub fn queries(c: &Comp, p: &Params, x: &[f32], pos: u32) -> Result<(Vec<f32>, Vec<f32>)> {
    let (nh, hd) = (c.heads, c.head_dim);
    let qr = norm(&Norm::rms(c.norm_eps), &p.prod("q_a", x)?, Some(p.vec("q_a_norm")?), None);
    let mut q = p.prod("q_b", &qr)?;
    if q.len() != nh * hd || hd % c.o_groups != 0 && (nh * hd) % c.o_groups != 0 {
        return err(format!("DeepSeek-V4 attention: {} query values for {nh} heads of {hd}", q.len()));
    }
    for h in q.chunks_mut(hd) {
        if c.q_head_norm {
            let y = norm(&Norm::rms_bare(c.norm_eps), h, None, None);
            h.copy_from_slice(&y);
        }
        turn(&c.rope, h, pos, false);
    }
    Ok((qr, q))
}

/// The key (= value) of `x` at `pos`: its `kv` product normed and rotated.
pub fn key(c: &Comp, p: &Params, x: &[f32], pos: u32) -> Result<Vec<f32>> {
    let mut kv = norm(&Norm::rms(c.norm_eps), &p.prod("kv", x)?, Some(p.vec("kv_norm")?), None);
    turn(&c.rope, &mut kv, pos, false);
    p.quantize(&mut kv, fp8_sim, 32);
    Ok(kv)
}

/// The queries `q` at `pos` over `keys` (each its value too) with the sinks: each head's output rotated back at `pos`, then the grouped low-rank
/// products, the first's output gated where the kind has a gate (`Comp::gate`: by `g`'s product of the normed query latent `qr`).
pub fn attend(c: &Comp, p: &Params, qr: &[f32], q: &[f32], keys: &[&[f32]], pos: u32) -> Result<Vec<f32>> {
    let (nh, hd) = (c.heads, c.head_dim);
    let sinks = p.vec("sinks")?;
    let mut out = Vec::with_capacity(nh * hd);
    for h in 0..nh {
        let qh = &q[h * hd..][..hd];
        let mut s: Vec<f32> = keys.iter().map(|k| dot(qh, k) * (hd as f32).lpowf(-0.5)).collect();
        s.push(sinks[h]);
        softmax(&mut s);
        let mut o = vec![0f32; hd];
        for (k, &a) in keys.iter().zip(&s) {
            o.iter_mut().zip(k.iter()).for_each(|(v, &kv)| *v += a * kv);
        }
        out.extend(o);
    }
    // (the heads' outputs mixed with each other where the kind says, then each rotated back)
    if c.mix_whole {
        super::head_mix_whole(p.vec("mix")?, nh, &mut out)?;
    } else if c.head_mix > 0 {
        super::head_mix(p.vec("mix_u")?, p.vec("mix_v")?, nh, c.head_mix, &mut out)?;
    }
    for o in out.chunks_mut(hd) {
        turn(&c.rope, o, pos, true);
    }
    // the grouped low-rank output: group g's heads through its rows of o_a (its input E4M3 in 32s where simulated: the groups' widths are of 32s)
    p.quantize(&mut out, fp8_sim, 32);
    let (oa, gs) = (p.vec("o_a")?, nh * hd / c.o_groups);
    if oa.len() != c.o_groups * c.o_lora * gs {
        return err(format!("DeepSeek-V4 attention: o_a of {} values for {} groups of {} to {}", oa.len(), c.o_groups, gs, c.o_lora));
    }
    let mut y = Vec::with_capacity(c.o_groups * c.o_lora);
    for g in 0..c.o_groups {
        let xg = &out[g * gs..][..gs];
        y.extend((0..c.o_lora).map(|r| dot(&oa[(g * c.o_lora + r) * gs..][..gs], xg)));
    }
    if let Some(g) = c.gate {
        if g.from != GateFrom::Latent || g.norm.is_some() {
            return err(format!("a compressed attention's gate of {g:?}: its gate is of the query latent, on the grouped output, with no norm"));
        }
        let gv = p.prod("g", qr)?;
        if gv.len() != y.len() {
            return err(format!("a compressed attention's gate of {} values on a grouped output of {}", gv.len(), y.len()));
        }
        y.iter_mut().zip(&gv).for_each(|(v, &z)| *v *= super::act(g.act, z));
    }
    p.prod("o_b", &y)
}

/// One token's attention output for its input `x` (the block's normed input) at `pos`.
pub fn step(c: &Comp, p: &Params, st: &mut CompState, x: &[f32], pos: u32) -> Result<Vec<f32>> {
    st.margin = f32::INFINITY;
    if c.indexer.as_ref().is_some_and(|ix| ix.rope_style.is_some()) {
        return err("a compressed attention's indexer turns as its attention does: a pairing of its own is a latent attention's indexer's");
    }
    let (qr, q) = queries(c, p, x, pos)?;
    let mut k = key(c, p, x, pos)?;
    if c.kept {
        if let Some(made) = st.made_f32.as_mut() {
            made.push(k.clone());
        }
        k = match st.kept.pop_front() {
            Some(other) if other.len() == k.len() => other,
            Some(other) => return err(format!("a compressed attention's kept key of {} values for {}", other.len(), k.len())),
            None => k.into_iter().map(super::bf16).collect(),
        };
    }
    st.win.push((pos, k));
    // the compressed entries this query may read
    let mut chosen = Vec::new();
    if c.ratio > 0 {
        if c.share.is_none_or(|s| s.entries.is_none()) {
            st.comp.step(c, p, "comp", c.head_dim, x, pos)?;
        }
        // (V4.1: the indexer's keys of the new entries, where this source has their product)
        if let (Some(ix), true) = (&c.indexer, c.share.is_some() && p.has("idx_k")) {
            let IndexForm::Gated { key } = ix.form else { return err("a compressed attention's indexer of the gated form") };
            for j in st.ikeys.len()..st.comp.raw.len() {
                let mut k = norm(&key, &p.prod("idx_k", &st.comp.raw[j])?, Some(p.vec("idx_k_norm")?), None);
                turn(&c.rope, &mut k, (j * c.ratio) as u32, false);
                p.quantize(&mut k, fp4_sim, 32);
                st.ikeys.push(k);
            }
        }
        // (an entry is read once its window has closed: what another layer's compressor made for later positions is not)
        let n = st.comp.entries.len().min((pos as usize + 1) / c.ratio);
        chosen = match (&c.indexer, &c.share) {
            (None, _) => (0..n).collect(),
            (Some(_), Some(sh)) if sh.picks.is_some() => {
                st.picks.get(&pos).cloned().ok_or_else(|| crate::ffi::Error(format!("CSA2: no picks of position {pos} from block {:?}", sh.picks)))?
            }
            (Some(ix), Some(sh)) => shared_picks(c, ix, sh, p, st, &qr, x, pos, n)?,
            (Some(ix), None) => {
                st.idx.step(c, p, "idx", ix.head_dim, x, pos)?;
                let mut qi = p.prod("idx_q_b", &qr)?;
                for h in qi.chunks_mut(ix.head_dim) {
                    turn(&c.rope, h, pos, false);
                    p.quantize(h, fp4_sim, 32);
                }
                let wts: Vec<f32> = p.prod("idx_weights", x)?.iter().map(|w| w * (ix.heads as f32).lpowf(-0.5)).collect();
                let sc = (ix.head_dim as f32).lpowf(-0.5);
                let score: Vec<f32> =
                    st.idx.entries.iter().map(|k| (0..ix.heads).map(|h| dot(&qi[h * ix.head_dim..][..ix.head_dim], k).max(0.0) * sc * wts[h]).sum()).collect();
                let mut ord: Vec<usize> = (0..score.len()).collect();
                ord.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
                ord.truncate(ix.top_k);
                ord.sort();
                let n = score.len();
                st.choose(ord, score, ix.top_k, pos, n)?
            }
        };
    }
    let mut keys: Vec<&[f32]> = st.win.iter().filter(|(pj, _)| *pj <= pos && pos - pj < c.window as u32).map(|(_, k)| &k[..]).collect();
    keys.extend(chosen.iter().map(|&e| &st.comp.entries[e][..]));
    attend(c, p, &qr, &q, &keys, pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::kinds::{Block, Body, Embed, Head, Mixer, ModelDesc, Residual, RopeScaling, RopeStyle, TableAt};
    use crate::runtime::reference::{model::RefModel, testing::fill, RefLayer, SeqState};

    const D: usize = 16;
    const HD: usize = 8;

    fn rope() -> Rope {
        Rope { theta: 10000.0, dim: 4, freqs: 2, freq_dim: 4, style: RopeStyle::Interleaved, scaling: RopeScaling::None, mrope: None, alternate: false }
    }

    /// A V4.1 compressed attention of 2 heads of 8 (K = V), compressing by `ratio`, with an indexer of 2 heads of 8 keeping 2 entries where
    /// `indexer`; its parts' sources `share`.
    fn kind(ratio: usize, indexer: bool, share: CompShare) -> Comp {
        Comp {
            heads: 2,
            head_dim: HD,
            q_lora: 12,
            o_groups: 2,
            o_lora: 4,
            window: 3,
            ratio,
            overlap: false,
            rope: rope(),
            indexer: indexer.then_some(Indexer {
                heads: 2,
                head_dim: HD,
                top_k: 2,
                block: ratio,
                shared: false,
                form: IndexForm::Gated { key: Norm::rms(1e-6) },
                rope: 0,
                rope_style: None,
                q_in: None,
                pos_scale: false,
                rope_tail: false,
                key_eps_other: None,
            }),
            norm_eps: 1e-6,
            ape: false,
            q_head_norm: false,
            share: Some(share),
            gate: None,
            head_mix: 0,
            mix_whole: false,
            kept: false,
        }
    }

    /// The weights of block `k`: the attention's, a compressor's where it makes the entries (with the indexer's key product where `keys`), the
    /// indexer's queries where it picks.
    fn params(k: usize, c: &Comp, keys: bool) -> Params {
        let mut p = Params::new();
        let sh = c.share.unwrap();
        let mut put = |role: &str, shape: [usize; 2], lo: f32, hi: f32| p.put(role, &shape, fill(&format!("csa2.{k}.{role}"), shape[0] * shape[1], lo, hi));
        for (role, shape) in [("q_a", [12, D]), ("q_b", [2 * HD, 12]), ("kv", [HD, D]), ("o_a", [8, HD]), ("o_b", [D, 8])] {
            put(role, shape, -0.4, 0.4);
        }
        put("q_a_norm", [1, 12], 0.5, 1.5);
        put("kv_norm", [1, HD], 0.5, 1.5);
        put("sinks", [1, 2], -0.5, 0.5);
        if sh.entries.is_none() {
            put("comp_kv", [HD, D], -0.4, 0.4);
            put("comp_norm", [1, HD], 0.5, 1.5);
            if c.ratio > 1 {
                put("comp_gate", [HD, D], -0.4, 0.4);
            }
            if keys {
                put("idx_k", [HD, HD], -0.5, 0.5);
                put("idx_k_norm", [1, HD], 0.5, 1.5);
            }
        }
        if c.indexer.is_some() && sh.picks.is_none() {
            put("idx_q_b", [2 * HD, 12], -0.5, 0.5);
            put("idx_weights", [2, D], -0.5, 0.5);
        }
        p
    }

    /// A ratio-1 layer's entries are each token's normed compressor product rotated at its position (no gate, no bias); a ratio-2 layer's,
    /// each complete pair's per-channel softmax over its two gates weighing their products, normed, rotated at the pair's first position;
    /// an open pair makes none.
    #[test]
    fn csa2s_entries_by_hand() {
        let own = CompShare { entries: None, picks: None, candidates: None, publish: None };
        let xs: Vec<Vec<f32>> = (0..5).map(|t| fill(&format!("csa2.x{t}"), D, -1.0, 1.0)).collect();
        for ratio in [1, 2] {
            let c = kind(ratio, false, own);
            let p = params(9, &c, false);
            let mut st = CompState::default();
            for (t, x) in xs.iter().enumerate() {
                step(&c, &p, &mut st, x, t as u32).unwrap();
            }
            assert_eq!(st.comp.entries.len(), 5 / ratio, "ratio {ratio}");
            for (j, e) in st.comp.entries.iter().enumerate() {
                let toks = &xs[j * ratio..(j + 1) * ratio];
                let kv: Vec<Vec<f32>> = toks.iter().map(|x| p.prod("comp_kv", x).unwrap()).collect();
                let mut want: Vec<f32> = if ratio == 1 {
                    kv[0].clone()
                } else {
                    let g: Vec<Vec<f32>> = toks.iter().map(|x| p.prod("comp_gate", x).unwrap()).collect();
                    (0..HD)
                        .map(|ch| {
                            let mut s = vec![g[0][ch], g[1][ch]];
                            softmax(&mut s);
                            s[0] * kv[0][ch] + s[1] * kv[1][ch]
                        })
                        .collect()
                };
                want = norm(&Norm::rms(1e-6), &want, p.opt("comp_norm"), None);
                turn(&rope(), &mut want, (j * ratio) as u32, false);
                assert_eq!(e, &want, "ratio {ratio}, entry {j}");
            }
        }
    }

    fn block(c: Comp) -> Block {
        Block { norm_in: Norm::rms(1e-6), body: Body::Mixer(Mixer::Compressed(c)), norm_out: None, residual: Residual::Add }
    }

    /// Sharing across layers (V4.1): block 0 makes the entries, their indexer keys, the picks and the candidate blocks (blocks of 2 entries, 1
    /// kept); block 1 reads its entries and picks; block 2 reads its entries and keys and picks for itself inside block 0's candidate blocks. Each
    /// query's picks are visible entries; block 1's are block 0's position by position; block 2's lie in the published blocks, which hold the
    /// newest visible entry's block; and a block reading the picks alone is refused.
    #[test]
    fn csa2s_parts_are_shared_across_layers() {
        let shares = [
            CompShare { entries: None, picks: None, candidates: None, publish: Some((2, 1)) },
            CompShare { entries: Some(0), picks: Some(0), candidates: None, publish: None },
            CompShare { entries: Some(0), picks: None, candidates: Some(0), publish: None },
        ];
        let layers: Vec<RefLayer> = shares
            .iter()
            .enumerate()
            .map(|(k, &sh)| {
                let c = kind(2, true, sh);
                RefLayer::new(block(c.clone()), D, params(k, &c, k == 0))
            })
            .collect();
        let desc = ModelDesc {
            hidden: D,
            vocab: 32,
            embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
            blocks: layers.iter().map(|l| l.block.clone()).collect(),
            final_norm: Norm::rms(1e-6),
            head: Head {
                tied: false,
                softcap: None,
                scale: 1.0,
                collapse: crate::runtime::kinds::Collapse::None,
                rounding: crate::runtime::kinds::Rounding::F32,
                correction: false,
                vocab_scale: None,
                masked: None,
            },
            mtp: Vec::new(),
            vision: None,
            rope: None,
        };
        let mut m = RefModel {
            desc,
            embed: crate::runtime::reference::Held::new(vec![32, D], fill("csa2.embed", 32 * D, -1.0, 1.0)),
            final_norm: fill("csa2.fn", D, 0.5, 1.5),
            head: Some(crate::runtime::reference::Held::new(vec![32, D], fill("csa2.head", 32 * D, -0.5, 0.5))),
            layers,
            p: Params::new(),
            record: None,
            rounds: false,
            before: Vec::new(),
            slot: Default::default(),
            order: Vec::new(),
        };
        let tokens: Vec<u32> = (0..14).map(|t| (t * 7 + 3) % 32).collect();
        let logits = m.forward(&tokens, 0).unwrap();
        assert!(logits.iter().flatten().all(|v| v.is_finite()));
        let st = |b: usize| match m.layers[b].seqs.get(&0) {
            Some(SeqState::Comp(c)) => c,
            _ => panic!("block {b}"),
        };
        for pos in 0..14u32 {
            let visible = (pos as usize + 1) / 2;
            let (p0, p2) = (&st(0).picks[&pos], &st(2).picks[&pos]);
            assert!(p0.iter().chain(p2).all(|&j| j < visible) && p0.len() == visible.min(2), "{pos}: {p0:?} {p2:?}");
            assert_eq!(&st(1).picks[&pos], p0, "{pos}");
            if visible > 0 {
                let (b, blocks) = &st(0).cands[&pos];
                assert!(blocks.contains(&((visible - 1) / b)) && blocks.len() == 1, "{pos}: {blocks:?}");
                assert!(p2.iter().all(|j| blocks.contains(&(j / b))), "{pos}: {p2:?} outside {blocks:?}");
            }
        }
        // (block 0's own entries, read by blocks 1 and 2 as theirs)
        assert_eq!(st(1).comp.entries, st(0).comp.entries);
        let mut alone = RefLayer::new(block(kind(2, true, shares[1])), D, params(1, &kind(2, true, shares[1]), false));
        assert!(alone.body(0, 3, 0, &fill("csa2.h", D, -1.0, 1.0)).is_err(), "picks of another block, which a layer alone has not");
    }

    /// A compressed attention whose every part is its own (ratio 2, no indexer), its second output product the identity on the grouped output's 8 values:
    /// a step's first 8 outputs are the grouped low-rank output after the kind's gate.
    fn own_grouped(tag: usize) -> (Comp, Params) {
        let c = kind(2, false, CompShare { entries: None, picks: None, candidates: None, publish: None });
        let mut p = params(tag, &c, false);
        p.put("o_b", &[D, 8], (0..D * 8).map(|i| (i / 8 == i % 8) as u32 as f32).collect());
        p.put("g", &[8, 12], fill(&format!("csa2.{tag}.g"), 8 * 12, -0.6, 0.6));
        (c, p)
    }

    fn steps(c: &Comp, p: &Params, n: usize) -> Vec<Vec<f32>> {
        let mut st = CompState::default();
        (0..n).map(|t| step(c, p, &mut st, &fill(&format!("csa2.gx{t}"), D, -1.0, 1.0), t as u32).unwrap()).collect()
    }

    /// An output gate from the query latent on the compressed attention (`Comp::gate`, ERNIE's): the grouped low-rank output, after `o_a`, times
    /// sigmoid of `g`'s product of the normed query latent, then `o_b`; by hand from the gate-less layer's grouped output. A `g` of zero halves, to the
    /// bit; a gate of another source or with a norm is no gate of this attention.
    #[test]
    fn a_gate_from_the_query_latent_between_the_two_output_products() {
        use crate::runtime::kinds::{Act, OutGate};
        use crate::runtime::reference::sigmoid;
        let (bare, p) = own_grouped(31);
        let gate = OutGate { act: Act::Sigmoid, from: GateFrom::Latent, norm: None };
        let c = Comp { gate: Some(gate), ..bare.clone() };
        let (grouped, gated) = (steps(&bare, &p, 7), steps(&c, &p, 7));
        for t in 0..7 {
            let (qr, _) = queries(&c, &p, &fill(&format!("csa2.gx{t}"), D, -1.0, 1.0), t as u32).unwrap();
            let gv = p.prod("g", &qr).unwrap();
            for i in 0..8 {
                assert_eq!(gated[t][i], grouped[t][i] * sigmoid(gv[i]), "token {t}, value {i}");
            }
            assert!(gated[t][8..].iter().all(|&v| v == 0.0));
        }
        assert_ne!(gated[6], grouped[6]);
        let mut zero = p.clone();
        zero.put("g", &[8, 12], vec![0.0; 96]);
        let half: Vec<Vec<f32>> = grouped.iter().map(|r| r.iter().map(|x| 0.5 * x).collect()).collect();
        assert_eq!(steps(&c, &zero, 7), half);
        let mut st = CompState::default();
        let x = fill("csa2.gx0", D, -1.0, 1.0);
        for other in [OutGate { from: GateFrom::Own, ..gate }, OutGate { norm: Some(Norm::rms_bare(1e-6)), ..gate }] {
            assert!(step(&Comp { gate: Some(other), ..bare.clone() }, &p, &mut st, &x, 0).unwrap_err().msg.contains("is of the query latent"));
        }
        // (said in a description's text only where there is one)
        assert!(!format!("{bare:?}").contains("gate") && format!("{c:?}").ends_with("gate: OutGate { act: Sigmoid, from: Latent, norm: None } }"));
    }

    /// The low-rank mix of the heads' outputs on the compressed attention (`Comp::head_mix`, ERNIE's), before the heads are rotated back and grouped. A
    /// mix that is the two heads exchanged (I + v u^T with v = [1, -1] and u = [-1, 1]) is, to the bit, the layer without it whose two output groups
    /// (a head each) are exchanged: the mix is over the heads and commutes with each head's rotation. A V of zero is the layer without the mix.
    #[test]
    fn the_heads_outputs_are_mixed_before_they_are_grouped() {
        let (bare, mut p) = own_grouped(32);
        let c = Comp { head_mix: 1, ..bare.clone() };
        p.put("mix_u", &[2, 1], vec![-1.0, 1.0]);
        p.put("mix_v", &[2, 1], vec![1.0, -1.0]);
        let mixed = steps(&c, &p, 7);
        // (the layer without the mix, group 0's rows of o_a reading head 1 and group 1's head 0: its two groups' outputs are the mixed layer's, exchanged)
        let mut swapped = p.clone();
        let oa = p.vec("o_a").unwrap().to_vec();
        swapped.put("o_a", &[8, HD], oa[4 * HD..].iter().chain(&oa[..4 * HD]).copied().collect());
        let plain = steps(&bare, &swapped, 7);
        for t in 0..7 {
            assert_eq!((&mixed[t][..4], &mixed[t][4..8]), (&plain[t][4..8], &plain[t][..4]), "token {t}");
        }
        assert_ne!(mixed, steps(&bare, &p, 7));
        let mut zero = p.clone();
        zero.put("mix_v", &[2, 1], vec![0.0, 0.0]);
        assert_eq!(steps(&c, &zero, 7), steps(&bare, &p, 7));
        let mut st = CompState::default();
        assert!(step(&Comp { head_mix: 2, ..bare.clone() }, &p, &mut st, &fill("csa2.gx0", D, -1.0, 1.0), 0).is_err(), "U and V of another rank");
        assert!(!format!("{bare:?}").contains("head_mix") && format!("{c:?}").ends_with("head_mix: 1 }"));
    }
}
