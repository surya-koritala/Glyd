//! A multi-token-prediction draft head (`kinds::MtpHead`), DeepSeek-V3's form that GLM-5.3, DeepSeek-V4 and Qwen3.8 share: for the
//! model's final normed hidden state `h` at position j and the token `t` after it, x = eh_proj([norm_embed(embedding(t)),
//! norm_hidden(h)]) (the embedding first), then the head's blocks on a plain residual stream with a cache of their own, then
//! final_norm; the model's LM head turns the result into the draft, and the result is the next draft's `h`.
//!
//! Roles: `eh_proj` [hidden, 2 hidden], `norm_embed`, `norm_hidden`, `final_norm` [hidden]; each block's roles as a block of the model.
//!
//! The head of the model's streams (`MtpInput::Streams`, Qwen3.8-Flash-Next's): for the model's last streams S (n of hidden, before its collapse) at
//! position j and the token t after it, each stream x_s = `fc_hidden` (norm_hidden(S) as one vector of n hidden)_s + `fc_embedding`
//! norm_embed(embedding(t)); the head's blocks on those streams by the model's residual rule, with caches of their own; the streams after them are
//! the next draft's S; the head's input to the model's head is its own final mixer of them (`gated_mix` with `final_norm` on each stream,
//! `out_mix_down`, `out_mix_up`). Roles `norm_embed` [hidden], `norm_hidden` [n hidden], `fc_embedding`, `fc_hidden` [hidden, hidden],
//! `final_norm` [n hidden], `out_mix_down` [rank, n hidden], `out_mix_up` [n hidden, rank].

use super::{attention, comp, dot, gated_mix, hc_weights, matvec, norm::norm, sigmoid, Params, RefLayer};
use crate::ffi::{err, Result};
use crate::runtime::describe::Described;
use crate::runtime::drafter::Drafter;
use crate::runtime::kinds::{Attn, BlockConv, Body, Collapse, Mixer, MtpHead, MtpInput, PairPick, Residual};

pub struct RefMtp {
    pub head: MtpHead,
    pub hidden: usize,
    pub p: Params,
    pub blocks: Vec<RefLayer>,
}

impl RefMtp {
    /// `blocks`: the head's blocks with their weights, in order.
    pub fn new(head: MtpHead, hidden: usize, p: Params, blocks: Vec<RefLayer>) -> Result<RefMtp> {
        if blocks.len() != head.blocks.len() || blocks.iter().zip(&head.blocks).any(|(l, b)| l.block != *b) {
            return err("an MTP head's layers are not its blocks");
        }
        Ok(RefMtp { head, hidden, p, blocks })
    }

    /// Draft head `i` of the description `d` with its weights from `src` (its blocks' roles and its own, `Described::mtp`).
    pub fn load(d: &Described, i: usize, src: super::model::Tensors) -> Result<RefMtp> {
        let (Some(head), Some((blocks, own))) = (d.desc.mtp.get(i), d.mtp.get(i)) else {
            return err(format!("no draft head {i} named in the description ({} heads, {} named)", d.desc.mtp.len(), d.mtp.len()));
        };
        let params = |roles: &[(String, crate::runtime::describe::Source)]| -> Result<Params> {
            let mut p = Params::new();
            for (role, s) in roles {
                let (shape, v) = super::model::load(src, role, s)?;
                p.put(role, &shape, v);
            }
            Ok(p)
        };
        let layers = head.blocks.iter().zip(blocks).map(|(b, r)| Ok(RefLayer::new(b.clone(), d.desc.hidden, params(r)?))).collect::<Result<Vec<_>>>()?;
        RefMtp::new(head.clone(), d.desc.hidden, params(own)?, layers)
    }

    /// One row of a head of the model's streams (`MtpInput::Streams`): the next token `token` and its embedding row, the streams the row continues
    /// ([n hidden]: the model's last streams at the position, or the head's own after its draft before), at `pos` of sequence `seq`. The head's streams
    /// after its blocks (the next draft's input) and its input to the model's head (its final mixer of them). A row at a position the head's caches
    /// hold already takes its place and the later ones' (a draft's rows are run again on the model's own streams once the model has checked them).
    pub fn step_streams(&mut self, seq: u32, pos: u32, token: u32, embedding: &[f32], streams: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = self.hidden;
        let n = streams.len() / d.max(1);
        if self.head.input != MtpInput::Streams || embedding.len() != d || n == 0 || n * d != streams.len() {
            return err(format!(
                "a draft head of {:?} on an embedding of {} and streams of {} values for width {d}",
                self.head.input,
                embedding.len(),
                streams.len()
            ));
        }
        let o = self.p.prod("fc_embedding", &norm(&self.head.norm_embed, embedding, self.p.opt("norm_embed"), None))?;
        let hn = norm(&self.head.norm_hidden, streams, self.p.opt("norm_hidden"), None);
        let mut x = Vec::with_capacity(n * d);
        for s in hn.chunks(d) {
            x.extend(self.p.prod("fc_hidden", s)?.iter().zip(&o).map(|(a, b)| a + b));
        }
        for b in &mut self.blocks {
            b.forget_from(seq, pos);
            b.forward(&[pos], &[seq], &[token], &mut x)?;
        }
        let h = gated_mix(n, &self.head.final_norm, self.p.vec("final_norm")?, self.p.vec("out_mix_down")?, self.p.vec("out_mix_up")?, None, &x)?.0;
        Ok((x, h))
    }

    /// One row: the next token `token` and its embedding row, the model's hidden state before it (its final normed one, or the head's output after
    /// its draft before), at `pos` of sequence `seq`; the head's normed hidden state out (the model's head's input and the next draft's state). A row
    /// at a position the head's caches hold already takes its place and the later ones' (as `step_streams`).
    pub fn step(&mut self, seq: u32, pos: u32, token: u32, embedding: &[f32], hidden: &[f32]) -> Result<Vec<f32>> {
        let d = self.hidden;
        if self.head.input != MtpInput::Joined || embedding.len() != d || hidden.len() != d {
            return err(format!("a draft head of {:?} on an MTP row of {} and {} values for width {d}", self.head.input, embedding.len(), hidden.len()));
        }
        let mut cat = norm(&self.head.norm_embed, embedding, self.p.opt("norm_embed"), None);
        cat.extend(norm(&self.head.norm_hidden, hidden, self.p.opt("norm_hidden"), None));
        let mut x = self.p.prod("eh_proj", &cat)?;
        for b in &mut self.blocks {
            b.forget_from(seq, pos);
            b.forward(&[pos], &[seq], &[token], &mut x)?;
        }
        Ok(norm(&self.head.final_norm, &x, self.p.opt("final_norm"), None))
    }
}

/// A DSpark draft head (`kinds::DSpark`) on the reference: its blocks (window-only compressed attention and the model's feed-forward on its residual
/// streams), the head's roles in `p`: `main_proj`, `main_norm` (its kind the head's `norm_hidden`), `markov_embed`, `markov_head`, `confidence`,
/// `final_norm`, and a hyper-head's `out_hc_fn`, `out_hc_base`, `out_hc_scale` where the head's collapse is `Collapse::Weighted`.
pub struct RefDSpark {
    pub head: MtpHead,
    pub hidden: usize,
    pub p: Params,
    pub blocks: Vec<RefLayer>,
    pub collapse: Collapse,
    /// The model's head's arithmetic on the base logits (its rounding, and its four-part correction where it has one: `model::Logits`), before the
    /// Markov bias; None: the product as it is.
    pub logits: Option<super::model::Logits>,
}

/// One drafted block: each guess's base logits (the blocks' and the model's head), the logits its token is chosen by (with the Markov bias; or the scores of
/// its candidates after the token before it, the other tokens' minus infinity: `kinds::PairPick`), the chosen token and, with a confidence head, the
/// estimate of its acceptance.
pub struct Drafted {
    pub base: Vec<Vec<f32>>,
    pub logits: Vec<Vec<f32>>,
    pub tokens: Vec<u32>,
    pub confidence: Vec<f32>,
}

impl RefDSpark {
    /// The description `d`'s DSpark drafter (its first draft head, `kinds::DSpark`) with its weights from `src` (its blocks' roles and its own,
    /// `Described::mtp`), its collapse the model's (`Head::collapse`: a hyper-head of the head's own roles, or lagged mHC's last weights).
    pub fn load(d: &Described, src: super::model::Tensors) -> Result<RefDSpark> {
        let (Some(head), Some((blocks, own))) = (d.desc.mtp.first(), d.mtp.first()) else {
            return err(format!("no draft head named in the description ({} heads, {} named)", d.desc.mtp.len(), d.mtp.len()));
        };
        if head.dspark.is_none() {
            return err("a draft head of no DSpark form");
        }
        let params = |roles: &[(String, crate::runtime::describe::Source)]| -> Result<Params> {
            let mut p = Params::new();
            for (role, s) in roles {
                let (shape, v) = super::model::load(src, role, s)?;
                p.put(role, &shape, v);
            }
            Ok(p)
        };
        if blocks.len() != head.blocks.len() {
            return err("a DSpark head's layers are not its blocks");
        }
        let layers = head.blocks.iter().zip(blocks).map(|(b, r)| Ok(RefLayer::new(b.clone(), d.desc.hidden, params(r)?))).collect::<Result<Vec<_>>>()?;
        // (the model's head on the draft's logits: the correction's two roles are the model's own, read where the head has the correction and only they, so
        // that a drafter's checkpoint without the model's other roles loads as it did)
        let fix: Vec<_> = d.extra.iter().filter(|(r, _)| d.desc.head.correction && r.starts_with("logit_")).cloned().collect();
        let logits = super::model::Logits::of(&d.desc.head, &params(&fix)?)?;
        Ok(RefDSpark { head: head.clone(), hidden: d.desc.hidden, p: params(own)?, blocks: layers, collapse: d.desc.head.collapse, logits: Some(logits) })
    }

    /// A draft model of its own checkpoint (`drafter::Drafter`, DFlash's) with its weights from `src`: its blocks and its own roles, the logits' arithmetic
    /// its own (`kinds::DFlash`).
    pub fn apart(d: &Drafter, src: super::model::Tensors) -> Result<RefDSpark> {
        let params = |roles: &[(String, crate::runtime::describe::Source)]| -> Result<Params> {
            let mut p = Params::new();
            for (role, s) in roles {
                let (shape, v) = super::model::load(src, role, s)?;
                p.put(role, &shape, v);
            }
            Ok(p)
        };
        let blocks = d.head.blocks.iter().zip(&d.blocks).map(|(b, r)| Ok(RefLayer::new(b.clone(), d.hidden, params(r)?))).collect::<Result<Vec<_>>>()?;
        Ok(RefDSpark { head: d.head.clone(), hidden: d.hidden, p: params(&d.own)?, blocks, collapse: Collapse::None, logits: None })
    }

    /// The block after the context `ctx` (for each position before the anchor, the target's attention inputs at the head's target layers (its layers'
    /// outputs where the drafter reads its targets after them), concatenated), the anchor `anchor` at position ctx.len(); `embed` and `head` the model's [vocab, hidden]. Greedy: each position's token the
    /// largest of its logits (the first of equals).
    pub fn draft(&mut self, ctx: &[Vec<f32>], anchor: u32, embed: &[f32], head: &[f32]) -> Result<Drafted> {
        self.draft_taking(ctx, anchor, embed, head, &[])
    }

    /// `draft`, the tokens of the block's first positions `take` in the place of its own choices (a check's, which holds an engine to the reference on the
    /// engine's own choices: each later position's Markov bias is then of the engine's token before it); a MoE block's experts as its `take` gives them.
    pub fn draft_taking(&mut self, ctx: &[Vec<f32>], anchor: u32, embed: &[f32], head: &[f32], take: &[u32]) -> Result<Drafted> {
        let Some(ds) = self.head.dspark.clone() else { return err("a draft head without DSpark's form") };
        let (d, p0) = (self.hidden, ctx.len() as u32);
        let main: Vec<Vec<f32>> =
            ctx.iter().map(|c| Ok(norm(&self.head.norm_hidden, &self.p.prod("main_proj", c)?, self.p.opt("main_norm"), None))).collect::<Result<_>>()?;
        let n = match self.blocks.first().map(|b| &b.block.residual) {
            Some(Residual::Streams(s)) => s.streams,
            _ => 1,
        };
        let toks: Vec<u32> = std::iter::once(anchor).chain(std::iter::repeat_n(ds.noise, ds.block - 1)).collect();
        let flash = ds.flash.clone();
        let scale = flash.as_ref().map_or(1.0, |f| f.embed_scale);
        let row = |t: u32| {
            let r = embed.get(t as usize * d..(t as usize + 1) * d).ok_or_else(|| crate::ffi::Error(format!("token {t} past the embedding")))?;
            Ok(r.iter().map(|v| v * scale).collect::<Vec<f32>>().repeat(n))
        };
        let mut xs: Vec<Vec<f32>> = toks.iter().map(|&t| row(t)).collect::<Result<_>>()?;
        let mut lag: Vec<Vec<f32>> = vec![(0..n).map(|j| (j == 0) as u32 as f32).collect(); toks.len()];
        for (i, l) in self.blocks.iter_mut().enumerate() {
            // (each position's input: mHC's weighted streams, lagged where the block says, or the residual itself)
            let mut post = Vec::new();
            let mut hs = Vec::new();
            for (j, x) in xs.iter().enumerate() {
                let input = match l.block.residual {
                    Residual::Streams(s) => {
                        let (pre, po, comb) = hc_weights(&s, &l.p, x)?;
                        let w = if s.lagged { std::mem::replace(&mut lag[j], pre) } else { pre };
                        post.push(Some((po, comb)));
                        super::collapse(&s, &w, x, d)
                    }
                    _ => {
                        post.push(None);
                        x.clone()
                    }
                };
                hs.push(l.norm_in(&input));
            }
            // (a block between its two convolutions: both sides' weights from the normed input, the first side's over it)
            let conv = flash.as_ref().and_then(|f| f.conv);
            let sides = conv.map(|cv| conv_weights(&cv, &l.p, &hs)).transpose()?;
            if let (Some(cv), Some(w)) = (&conv, &sides) {
                hs = block_conv(cv, l.p.vec("conv_base")?, 0, w, &hs)?;
            }
            let outs: Vec<Vec<f32>> = match &l.block.body {
                // (a plain attention: the context's keys and values from main_x, then every row of the block over them and over the block's own, those
                // after the row too but in a causal layer)
                Body::Mixer(Mixer::Attention(a)) => {
                    let ahead = !flash.as_ref().is_some_and(|f| f.causal.contains(&(i / 2)));
                    both_ways(a, &l.p, &main, &hs, ahead)?
                }
                // (the window's keys of the context from main_x, and every token of the block: not causal inside it)
                Body::Mixer(Mixer::Compressed(c)) if c.ratio == 0 => {
                    let ctx_keys: Vec<Vec<f32>> = main.iter().enumerate().map(|(t, m)| comp::key(c, &l.p, m, t as u32)).collect::<Result<_>>()?;
                    let blk: Vec<Vec<f32>> = hs.iter().enumerate().map(|(j, h)| comp::key(c, &l.p, h, p0 + j as u32)).collect::<Result<_>>()?;
                    (0..hs.len())
                        .map(|j| {
                            let pos = p0 + j as u32;
                            let (qr, q) = comp::queries(c, &l.p, &hs[j], pos)?;
                            let from = (pos + 1).saturating_sub(c.window as u32) as usize;
                            let keys: Vec<&[f32]> = ctx_keys[from.min(ctx_keys.len())..].iter().chain(&blk).map(|k| &k[..]).collect();
                            comp::attend(c, &l.p, &qr, &q, &keys, pos)
                        })
                        .collect::<Result<_>>()?
                }
                Body::Ffn(_) => hs.iter().enumerate().map(|(j, h)| l.body(0, p0 + j as u32, toks[j], h)).collect::<Result<_>>()?,
                b => return err(format!("a DSpark block of {b:?}: its blocks are the window's attention and the feed-forward")),
            };
            let outs = match (&conv, &sides) {
                (Some(cv), Some(w)) => block_conv(cv, l.p.vec("conv_base")?, 1, w, &outs)?,
                _ => outs,
            };
            for ((x, o), po) in xs.iter_mut().zip(outs).zip(post) {
                l.post(x, &l.norm_out(o), po)?;
            }
        }
        let (rank, mut prev) = (ds.markov_rank, anchor);
        let (w1, w2) = if rank == 0 { (&[][..], &[][..]) } else { (self.p.vec("markov_embed")?, self.p.vec("markov_head")?) };
        let mut out = Drafted { base: Vec::new(), logits: Vec::new(), tokens: Vec::new(), confidence: Vec::new() };
        // (the head's collapse rounds as its blocks' streams do)
        let sp = self.blocks.iter().find_map(|b| if let Residual::Streams(s) = b.block.residual { Some(s) } else { None });
        let fold = |w: &[f32], x: &[f32]| match &sp {
            Some(s) => super::collapse(s, w, x, d),
            None => (0..d).map(|i| (0..n).map(|k| w[k] * x[k * d + i]).sum()).collect(),
        };
        // (the anchor's row guesses nothing where the noise rows fill in their own places)
        let first = ds.block - ds.guesses();
        for (j, x) in xs.iter().enumerate().skip(first) {
            let h: Vec<f32> = match self.collapse {
                Collapse::LastPre => fold(&lag[j], x),
                Collapse::Weighted { eps, norm_eps } => {
                    let (f, base, sc) = (self.p.vec("out_hc_fn")?, self.p.vec("out_hc_base")?, self.p.vec("out_hc_scale")?[0]);
                    let r = match sp {
                        Some(s) => crate::runtime::kinds::StreamsP { norm_eps, ..s }.norm_factor(x),
                        None => 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + norm_eps).sqrt(),
                    };
                    // (over streams that keep apart, the product first and the norm's factor after: `StreamsP::apart`)
                    let mixes: Vec<f32> = if sp.is_some_and(|s| s.apart.is_some()) {
                        matvec(f, x.len(), x).into_iter().map(|v| v * r).collect()
                    } else {
                        matvec(f, x.len(), &x.iter().map(|v| v * r).collect::<Vec<_>>())
                    };
                    let w: Vec<f32> = (0..n).map(|k| sigmoid(mixes[k] * sc + base[k]) + eps).collect();
                    fold(&w, x)
                }
                Collapse::None if n == 1 => x.clone(),
                c => return err(format!("a DSpark head's collapse {c:?}")),
            };
            let normed = norm(&self.head.final_norm, &h, self.p.opt("final_norm"), None);
            let mut base = matvec(head, d, &normed);
            if let Some(l) = &self.logits {
                base.iter_mut().for_each(|z| *z = l.one(*z));
            }
            if let Some(f) = &flash {
                base.iter_mut().for_each(|z| {
                    *z *= f.logit_scale;
                    *z = f.logit_cap.map_or(*z, |c| c * (*z / c).tanh());
                });
            }
            let largest = |z: &[f32]| (0..z.len()).fold(0, |best, t| if z[t] > z[best] { t } else { best }) as u32;
            // (a drafter without a Markov head: the row's largest logit, or the best pair of a candidate and the token before it)
            if rank == 0 {
                let logits = match flash.as_ref().and_then(|f| f.pairs) {
                    Some(pp) => pair_scores(&pp, &self.p, &normed, prev, &base)?,
                    None => base.clone(),
                };
                prev = take.get(j - first).copied().unwrap_or_else(|| largest(&logits));
                out.base.push(base);
                out.logits.push(logits);
                out.tokens.push(prev);
                continue;
            }
            let e =
                w1.get(prev as usize * rank..(prev as usize + 1) * rank).ok_or_else(|| crate::ffi::Error(format!("token {prev} past the Markov embedding")))?;
            let logits: Vec<f32> = base.iter().zip(matvec(w2, rank, e)).map(|(a, b)| a + b).collect();
            let tok = take.get(j - first).copied().unwrap_or_else(|| largest(&logits));
            if ds.confidence {
                let cat: Vec<f32> = h.iter().chain(e).copied().collect();
                out.confidence.push(sigmoid(dot(self.p.vec("confidence")?, &cat)));
            }
            prev = tok;
            out.base.push(base);
            out.logits.push(logits);
            out.tokens.push(tok);
        }
        Ok(out)
    }
}

/// The outputs of the attention `a` for the drafted block's normed inputs `x`, after the context `main` (one normed row a position from 0): the
/// context's keys and values are `a`'s own products of `main`; each row of the block reads them and the block's (`ahead`: the rows after it too).
fn both_ways(a: &Attn, p: &Params, main: &[Vec<f32>], x: &[Vec<f32>], ahead: bool) -> Result<Vec<Vec<f32>>> {
    let from = main.len();
    // (a row's key and value, normed and rotated at its position: a step on a cache of its own, whose output is dropped)
    let entry = |h: &[f32], pos: usize| -> Result<(u32, Vec<f32>, Vec<f32>)> {
        let mut c = attention::KvCache::default();
        attention::step(a, p, &mut c, h, pos as u32)?;
        match (c.pos.pop(), c.k.pop(), c.v.pop()) {
            (Some(at), Some(k), Some(v)) if c.pos.is_empty() => Ok((at, k, v)),
            _ => err("a drafted block's attention that does not hold one key and value a row"),
        }
    };
    let context = main.iter().enumerate().map(|(t, h)| entry(h, t)).collect::<Result<Vec<_>>>()?;
    let block = x.iter().enumerate().map(|(j, h)| entry(h, from + j)).collect::<Result<Vec<_>>>()?;
    (0..x.len())
        .map(|j| {
            // (the step makes the row's own key and value and adds them last)
            let mut c = attention::KvCache { both: ahead, ..Default::default() };
            let others = block.iter().enumerate().filter(|&(i, _)| if ahead { i != j } else { i < j }).map(|(_, e)| e);
            for (at, k, v) in context.iter().chain(others) {
                c.pos.push(*at);
                c.k.push(k.clone());
                c.v.push(v.clone());
            }
            attention::step(a, p, &mut c, &x[j], (from + j) as u32)
        })
        .collect()
}

/// The weights of a block's two convolutions (`kinds::BlockConv`) for its rows' normed inputs `x`: a row's [2, taps, hidden / group].
pub fn conv_weights(cv: &BlockConv, p: &Params, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    x.iter().map(|h| p.prod("conv_proj", h)).collect::<Result<Vec<_>>>().and_then(|w| {
        let want = 2 * cv.taps * x.first().map_or(0, |h| h.len() / cv.group);
        match w.iter().find(|r| r.len() != want) {
            Some(r) => err(format!("a block's convolutions: {} weights a row, where {} taps in groups of {} take {want}", r.len(), cv.taps, cv.group)),
            None => Ok(w),
        }
    })
}

/// One side of a block's convolutions over the drafted block's rows `x`, the weights as `conv_weights` gives them.
pub fn block_conv(cv: &BlockConv, base: &[f32], side: usize, w: &[Vec<f32>], x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let d = x.first().map_or(0, Vec::len);
    if base.len() != 2 * cv.taps * d || w.len() != x.len() {
        return err(format!("a block's convolutions: {} base values and {} rows of weights for {} rows of {d}", base.len(), w.len(), x.len()));
    }
    let groups = d / cv.group;
    Ok((0..x.len())
        .map(|row| {
            (0..d)
                .map(|c| {
                    (0..cv.taps.min(row + 1))
                        .map(|t| (base[(side * cv.taps + t) * d + c] + w[row][(side * cv.taps + t) * groups + c / cv.group]) * x[row - t][c])
                        .sum()
                })
                .collect()
        })
        .collect())
}

/// The scores a DFlash2 row chooses its token by (`kinds::PairPick`): its candidates' after the token `before` chosen before it, minus infinity for every
/// other token. `h`: the row's final normed state; `logits`: its logits, whose first entries are the drafter's vocabulary. Of equal logits the earlier
/// token is the candidate.
pub fn pair_scores(pp: &PairPick, p: &Params, h: &[f32], before: u32, logits: &[f32]) -> Result<Vec<f32>> {
    let (prev, next) = (p.vec("pair_before")?, p.vec("pair_after")?);
    let vocab = (next.len() / pp.rank).min(logits.len());
    if vocab == 0 || prev.len() != next.len() {
        return err(format!("the choice among pairs: tables of {} and {} values of rank {}", prev.len(), next.len(), pp.rank));
    }
    // (a token past the drafter's vocabulary takes its last row, as the reference reads it: the guesses after such a token are poor, and checked)
    let at = (before as usize).min(prev.len() / pp.rank - 1);
    let prev = &prev[at * pp.rank..][..pp.rank];
    let m: Vec<f32> = match pp.state {
        true => p.prod("pair_hidden", h)?.iter().zip(prev).map(|(a, b)| a * b).collect(),
        false => prev.to_vec(),
    };
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let mut out = vec![f32::NEG_INFINITY; logits.len()];
    for &c in order.iter().take(pp.top) {
        out[c] = logits[c] + dot(&m, &next[c * pp.rank..][..pp.rank]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::kinds::{Act, Attn, Block, Comp, DSpark, Ffn, Mlp, Norm, Rope, RopeScaling, RopeStyle, Rounding, StreamsP};
    use crate::runtime::reference::testing::fill;
    use crate::runtime::reference::Libm;

    const D: usize = 16;
    const V: usize = 24;

    /// A DSpark head of one draft layer (the window's attention of 2 heads of 8 over a window of 4, a gated MLP) on 2 lagged mHC streams, drafting
    /// `block` tokens from main_x of 2 target layers; a Markov rank of 4, and a confidence head.
    fn head(block: usize) -> RefDSpark {
        let s = StreamsP { streams: 2, sinkhorn_iters: 20, eps: 1e-6, norm_eps: 1e-6, rounding: Rounding::F32, lagged: true, eps_outside: false, apart: None };
        let rope =
            Rope { theta: 10000.0, dim: 4, freqs: 2, freq_dim: 4, style: RopeStyle::Interleaved, scaling: RopeScaling::None, mrope: None, alternate: false };
        let c = Comp {
            heads: 2,
            head_dim: 8,
            q_lora: 12,
            o_groups: 2,
            o_lora: 4,
            window: 4,
            ratio: 0,
            overlap: false,
            rope,
            indexer: None,
            norm_eps: 1e-6,
            ape: false,
            q_head_norm: false,
            share: None,
            gate: None,
            head_mix: 0,
            mix_whole: false,
            kept: false,
        };
        let mlp = Mlp {
            act: Act::Silu,
            gated: true,
            bias: false,
            clamp: Some(crate::runtime::kinds::Clamp::Gate(10.0)),
            scales: None,
            norm: None,
            out_scale: false,
            conv: None,
        };
        let blk = |body: Body| Block { norm_in: Norm::rms(1e-6), body, norm_out: None, residual: Residual::Streams(s) };
        let blocks = vec![blk(Body::Mixer(Mixer::Compressed(c))), blk(Body::Ffn(Ffn::Mlp(mlp)))];
        let mut layers = Vec::new();
        for (k, b) in blocks.iter().enumerate() {
            let mut p = Params::new();
            let mut put = |role: &str, shape: &[usize], lo: f32, hi: f32| p.put(role, shape, fill(&format!("ds{k}.{role}"), shape.iter().product(), lo, hi));
            put("norm_in", &[D], 0.5, 1.5);
            put("hc_fn", &[8, 2 * D], -0.5, 0.5);
            put("hc_base", &[8], -0.5, 0.5);
            put("hc_scale", &[3], 0.5, 1.5);
            if k == 0 {
                for (role, shape) in [("q_a", [12, D]), ("q_b", [16, 12]), ("kv", [8, D]), ("o_a", [8, 8]), ("o_b", [D, 8])] {
                    put(role, &shape, -0.4, 0.4);
                }
                put("q_a_norm", &[12], 0.5, 1.5);
                put("kv_norm", &[8], 0.5, 1.5);
                put("sinks", &[2], -0.5, 0.5);
            } else {
                put("gate", &[6, D], -0.4, 0.4);
                put("up", &[6, D], -0.4, 0.4);
                put("down", &[D, 6], -0.4, 0.4);
            }
            layers.push(RefLayer::new(b.clone(), D, p));
        }
        let mut p = Params::new();
        for (role, shape) in [("main_proj", [D, 2 * D]), ("markov_embed", [V, 4]), ("markov_head", [V, 4]), ("confidence", [1, D + 4])] {
            p.put(role, &shape, fill(&format!("ds.{role}"), shape[0] * shape[1], -0.5, 0.5));
        }
        p.put("main_norm", &[D], fill("ds.main_norm", D, 0.5, 1.5));
        p.put("final_norm", &[D], fill("ds.final_norm", D, 0.5, 1.5));
        let dspark = DSpark { block, noise: 23, targets: vec![5, 6], markov_rank: 4, confidence: true, after: false, flash: None };
        let h = MtpHead {
            blocks,
            norm_embed: Norm::rms(1e-6),
            norm_hidden: Norm::rms(1e-6),
            final_norm: Norm::rms(1e-6),
            dspark: Some(dspark),
            input: MtpInput::Joined,
        };
        RefDSpark { head: h, hidden: D, p, blocks: layers, collapse: Collapse::LastPre, logits: None }
    }

    /// A head of `n` streams of `D` (`MtpInput::Streams`) of `blocks` (each a gated-residual attention of 2 heads of 8 over 1 key head, no rotary),
    /// its own front and final mixer of rank 3.
    fn streams_head(n: usize, blocks: usize) -> RefMtp {
        use crate::runtime::kinds::{AttnRounding, GatedStreamsP};
        let w = n * D;
        let a = Attn {
            heads: 2,
            kv_heads: 1,
            head_dim: 8,
            v_head_dim: 8,
            window: None,
            sinks: false,
            rope: None,
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: 8f32.lpowf(-0.5),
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
        let block = Block {
            norm_in: Norm::rms_plus_one(1e-6),
            body: Body::Mixer(Mixer::Attention(a)),
            norm_out: None,
            residual: Residual::GatedStreams(GatedStreamsP { streams: n, lowrank: 3 }),
        };
        let layers: Vec<RefLayer> = (0..blocks)
            .map(|k| {
                let mut p = Params::new();
                for (role, shape) in
                    [("q", [16, D]), ("k", [8, D]), ("v", [8, D]), ("o", [D, 16]), ("mix_down", [3, w]), ("mix_up", [w, 3]), ("inject", [n, w])]
                {
                    p.put(role, &shape, fill(&format!("st{k}.{role}"), shape[0] * shape[1], -0.4, 0.4));
                }
                p.put("norm_in", &[w], fill(&format!("st{k}.norm_in"), w, -0.5, 0.5));
                RefLayer::new(block.clone(), D, p)
            })
            .collect();
        let mut p = Params::new();
        for (role, shape) in [("fc_embedding", [D, D]), ("fc_hidden", [D, D]), ("out_mix_down", [3, w]), ("out_mix_up", [w, 3])] {
            p.put(role, &shape, fill(&format!("st.{role}"), shape[0] * shape[1], -0.4, 0.4));
        }
        for (role, k) in [("norm_embed", D), ("norm_hidden", w), ("final_norm", w)] {
            p.put(role, &[k], fill(&format!("st.{role}"), k, -0.5, 0.5));
        }
        let pn = Norm::rms_plus_one(1e-6);
        let head = MtpHead { blocks: vec![block; blocks], norm_embed: pn, norm_hidden: pn, final_norm: pn, dspark: None, input: MtpInput::Streams };
        RefMtp::new(head, D, p, layers).unwrap()
    }

    /// A drafter of a model whose head corrects its logits: each position's base logits are the head's product through the model's head (its
    /// rounding, then the four-part correction), and the Markov bias is added after it; the blocks' rows are the uncorrected drafter's.
    #[test]
    fn a_drafters_base_logits_take_the_models_correction() {
        use crate::runtime::kinds::{Head, Rounding};
        use crate::runtime::reference::model::{correct, Logits};
        let embed = fill("fix.embed", V * D, -1.0, 1.0);
        let lm = fill("fix.head", V * D, -0.5, 0.5);
        let ctx: Vec<Vec<f32>> = (0..5).map(|t| fill(&format!("fix.ctx{t}"), 2 * D, -1.0, 1.0)).collect();
        let plain = head(4).draft(&ctx, 3, &embed, &lm).unwrap();
        let hd = Head {
            tied: false,
            softcap: None,
            scale: 1.0,
            collapse: Collapse::LastPre,
            rounding: Rounding::Twice,
            correction: true,
            vocab_scale: None,
            masked: None,
        };
        let (r, t) = (vec![-0.25f32, 0.25, -0.5, 0.5], vec![0.25f32, -0.125, 0.0625, -0.03125]);
        let mut fixed = head(4);
        fixed.logits = Some(Logits { head: hd, fix: Some((r.clone(), t.clone())), chan: None });
        // (the plain drafter's tokens taken, so that each position's Markov bias is of the same token before it)
        let got = fixed.draft_taking(&ctx, 3, &embed, &lm, &plain.tokens).unwrap();
        let (w1, w2) = (fixed.p.vec("markov_embed").unwrap(), fixed.p.vec("markov_head").unwrap());
        let mut prev = 3usize;
        for j in 0..4 {
            let bias = matvec(w2, 4, &w1[prev * 4..][..4]);
            for v in 0..V {
                let x = crate::runtime::reference::bf16(plain.base[j][v]);
                assert_eq!(got.base[j][v], correct(&hd, &r, &t, x), "position {j}, token {v}");
                assert_eq!(got.logits[j][v], got.base[j][v] + bias[v], "position {j}, token {v}");
            }
            prev = plain.tokens[j] as usize;
        }
        assert!(got.base != plain.base && got.confidence == plain.confidence);
    }

    /// The head of the model's streams by its parts: each stream fc_hidden of its part of the streams normed as one vector, plus fc_embedding of the
    /// normed embedding (with no blocks, that is the head's streams), and its input to the model's head its own final mixer of them.
    #[test]
    fn a_streams_head_projects_each_stream_and_adds_the_embedding() {
        let n = 3;
        let (e, st) = (fill("st.e", D, -1.0, 1.0), fill("st.s", n * D, -1.0, 1.0));
        let mut h = streams_head(n, 0);
        let (x, y) = h.step_streams(0, 0, 5, &e, &st).unwrap();
        let p = &h.p;
        let pn = Norm::rms_plus_one(1e-6);
        let o = matvec(p.vec("fc_embedding").unwrap(), D, &norm(&pn, &e, p.opt("norm_embed"), None));
        let hn = norm(&pn, &st, p.opt("norm_hidden"), None);
        let want: Vec<f32> =
            (0..n).flat_map(|s| matvec(p.vec("fc_hidden").unwrap(), D, &hn[s * D..][..D]).into_iter().zip(o.clone()).map(|(a, b)| a + b)).collect();
        assert_eq!(x, want);
        let mixed = gated_mix(n, &pn, p.vec("final_norm").unwrap(), p.vec("out_mix_down").unwrap(), p.vec("out_mix_up").unwrap(), None, &x).unwrap().0;
        assert_eq!((y.len(), y), (D, mixed));
        // (the hidden norm is over all the streams at once: scaling one stream moves the others' share)
        let mut st2 = st.clone();
        st2[..D].iter_mut().for_each(|v| *v *= 3.0);
        assert_ne!(h.step_streams(0, 1, 5, &e, &st2).unwrap().0[D..], x[D..]);
    }

    /// A row run at a position the head's cache holds takes its place and drops the later ones: after rows at 0, 1 and 2, the row at 1 again (other
    /// streams) and then 2 give what a fresh head gives for 0, the new 1 and 2.
    #[test]
    fn a_row_run_again_takes_its_place_in_the_heads_cache() {
        let n = 2;
        let e: Vec<Vec<f32>> = (0..4).map(|i| fill(&format!("st.e{i}"), D, -1.0, 1.0)).collect();
        let st: Vec<Vec<f32>> = (0..4).map(|i| fill(&format!("st.s{i}"), n * D, -1.0, 1.0)).collect();
        let mut a = streams_head(n, 1);
        for i in 0..3 {
            a.step_streams(0, i, 1, &e[i as usize], &st[i as usize]).unwrap();
        }
        a.step_streams(0, 1, 1, &e[3], &st[3]).unwrap();
        let again = a.step_streams(0, 2, 1, &e[2], &st[2]).unwrap();
        let mut b = streams_head(n, 1);
        b.step_streams(0, 0, 1, &e[0], &st[0]).unwrap();
        b.step_streams(0, 1, 1, &e[3], &st[3]).unwrap();
        assert_eq!(again, b.step_streams(0, 2, 1, &e[2], &st[2]).unwrap());
        // (and the row at 1 matters to the row at 2)
        let mut c = streams_head(n, 1);
        for i in 0..3 {
            c.step_streams(0, i, 1, &e[i as usize], &st[i as usize]).unwrap();
        }
        assert_ne!(again, c.step_streams(0, 2, 1, &e[2], &st[2]).unwrap());
    }

    fn ctx(t: usize) -> Vec<Vec<f32>> {
        (0..t).map(|i| fill(&format!("ds.ctx{i}"), 2 * D, -1.0, 1.0)).collect()
    }

    /// DSpark's block by its parts: the anchor and the noise tokens in one pass, every position a prediction; the Markov stage left to right (each
    /// position's logits its base plus markov_head of the Markov embedding of the token before it, the anchor first), the confidence sigmoid of
    /// [hidden, Markov embedding]; the attention not causal inside the block (the anchor's logits change with the block's length) and reading the
    /// context in its window alone (main_x of a position out of the window changes nothing, one in it does).
    #[test]
    fn dspark_drafts_a_block_in_one_pass() {
        let (embed, out) = (fill("ds.embed", V * D, -1.0, 1.0), fill("ds.head", V * D, -0.5, 0.5));
        let c = ctx(8);
        let d = head(5).draft(&c, 3, &embed, &out).unwrap();
        assert_eq!((d.tokens.len(), d.confidence.len()), (5, 5));
        assert!(d.confidence.iter().all(|&x| x > 0.0 && x < 1.0));
        let p = &head(5).p;
        let (w1, w2) = (p.vec("markov_embed").unwrap(), p.vec("markov_head").unwrap());
        let mut prev = 3u32;
        for j in 0..5 {
            let e = &w1[prev as usize * 4..][..4];
            let want: Vec<f32> = d.base[j].iter().zip(matvec(w2, 4, e)).map(|(a, b)| a + b).collect();
            assert_eq!(d.logits[j], want, "position {j}");
            prev = d.tokens[j];
        }
        // (the block's later positions are keys of its first)
        let shorter = head(3).draft(&c, 3, &embed, &out).unwrap();
        assert_ne!(shorter.base[0], d.base[0]);
        // (the window of 4 at positions 8 to 12 reads the context from position 5 on)
        let mut far = c.clone();
        far[2] = vec![0.3; 2 * D];
        assert_eq!(head(5).draft(&far, 3, &embed, &out).unwrap().base, d.base);
        let mut near = c.clone();
        near[7] = vec![0.3; 2 * D];
        assert_ne!(head(5).draft(&near, 3, &embed, &out).unwrap().base, d.base);
    }
}
