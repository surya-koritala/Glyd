//! The launches of `pools.metal`: a sparse attention's index keys, the keys of their pools, the pools' scores and the choice among them. Each launcher holds
//! every buffer to the bytes its kernel's loops reach and every number to what the kernel divides by or indexes with, before the kernel runs.
use super::gpu::{below, need, sz, u, Arg, Buf, Pass, Three, LANES};
use super::launch::NormShape;
use crate::ffi::{err, Result};
use std::ops::Range;

/// How a pool's key is made of its positions' keys (`kind_pool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolForm {
    Mean,
    /// Their sum weighed by the softmax of their gates, a channel at a time, `ape` where the pool's places have terms of their own.
    Gated,
    /// The same as the released regions' summaries are held: the largest gate of any channel taken off, the sum rounded to bf16 and that to E4M3.
    Region,
    /// As `Gated`, over the pool before it too: keys, gates and terms of two halves, the first of that pool's positions beside the second of its own.
    Overlapped,
    /// Its last position's key.
    Last,
}

/// The pools of `block` positions of a key of `d` values, and the rotary of a pool's key at its first position: `dim` values from the `at`th on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolShape {
    pub d: usize,
    pub block: usize,
    pub form: PoolForm,
    pub dim: usize,
    pub at: usize,
    pub style: u32,
    pub af: f32,
}

/// The index queries' scores (`kind_score`): `heads` queries of `d` values in `lists` lists, over the pools of `block` positions; `best`: a pool's score is
/// its best position's product, the keys a position's each; else the sum over the list's heads of the products over 0, `by` times it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreShape {
    pub heads: usize,
    pub d: usize,
    pub lists: usize,
    pub pools: usize,
    pub block: usize,
    pub best: bool,
    pub by: f32,
}

/// Which pools a query keeps (`kind_pick`): the `keep` best of those before (pos + open) / block - near, and every one from there on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickShape {
    pub lists: usize,
    pub pools: usize,
    pub block: usize,
    pub open: usize,
    pub near: usize,
    pub keep: usize,
}

/// An attention over a window's keys and the closed pools' of `block` positions (0: none), each its own value (`kind_attend_closed`): `heads` of `d` values,
/// the scores times `scale`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosedShape {
    pub heads: usize,
    pub d: usize,
    pub window: usize,
    pub block: usize,
    pub scale: f32,
}

impl Pass<'_> {
    /// The rows `rows` of x [tokens, w] into `cache` [ctx, w] at their positions, as they are.
    pub fn keep_rows(&mut self, x: &Buf, cache: &Buf, pos: &Buf, w: usize, rows: Range<usize>, ctx: usize) -> Result<()> {
        if w == 0 || ctx == 0 {
            return err(format!("Metal kind_keep: rows of {w} for a context of {ctx}"));
        }
        let (n, xa, pa) = (rows.len(), sz(&[4, rows.start, w]), sz(&[4, rows.start]));
        need("kind_keep", &[(x, xa, sz(&[4, n, w]), "rows"), (cache, 0, sz(&[4, ctx, w]), "cache"), (pos, pa, sz(&[4, n]), "positions")])?;
        below(pos, rows, ctx, "kind_keep")?;
        self.run("kind_keep", &[Arg::At(x, xa), Arg::B(cache), Arg::At(pos, pa), Arg::U32(u(w)?), Arg::U32(u(ctx)?)], (n, 1, 1))
    }

    /// The keys of the pools `which`, out [pools, d], of the positions' keys (and gates, with the places' terms `ape` [block, d]) in their caches of `ctx`
    /// positions; normed by `norm` (its numbers, its weight and bias), then turned by the frequencies `inv`, by the three positions of its first place where
    /// the sequence has pictures.
    #[allow(clippy::too_many_arguments)]
    pub fn pool(
        &mut self,
        s: &PoolShape,
        keys: &Buf,
        gates: Option<(&Buf, Option<&Buf>)>,
        norm: Option<(&NormShape, Option<&Buf>, Option<&Buf>)>,
        inv: Option<(&Buf, Option<Three>)>,
        out: &Buf,
        which: Range<usize>,
        ctx: usize,
    ) -> Result<()> {
        let n = which.len();
        let turned = s.dim % 2 == 0 && s.at.checked_add(s.dim).is_some_and(|e| e <= s.d) && (s.dim == 0) == inv.is_none();
        let inside = s.block > 0 && which.end.checked_mul(s.block).is_some_and(|e| e <= ctx);
        let plain = norm.is_none_or(|n| n.0.kind <= 2 && n.0.mode <= 2 && n.0.dim == s.d && (n.0.mode != 0) == n.1.is_some());
        if s.d == 0 || !inside || !turned || !plain || matches!(s.form, PoolForm::Mean | PoolForm::Last) != gates.is_none() {
            return err(format!("Metal kind_pool: the pools {which:?} of {s:?} over {ctx} positions, normed by {:?}", norm.map(|n| n.0)));
        }
        if n == 0 {
            return Ok(());
        }
        let wide = if s.form == PoolForm::Overlapped { sz(&[2, s.d]) } else { s.d };
        let (held, own) = (sz(&[4, which.end, s.block, wide]), sz(&[4, s.d]));
        need("kind_pool", &[(keys, 0, held, "keys"), (out, 0, sz(&[4, which.end, s.d]), "pools")])?;
        let (inv, three) = (inv.map(|i| i.0), inv.and_then(|i| i.1));
        if let Some(t) = three {
            t.held(s.dim)?;
            if t.ctx < ctx {
                return err(format!("Metal kind_pool: the three positions of {} places of {ctx}", t.ctx));
            }
        }
        let none = |b: Option<&Buf>, bytes: usize| if b.is_some() { bytes } else { 0 };
        let (g, ape) = (gates.map(|g| g.0), gates.and_then(|g| g.1));
        let (w, b) = (norm.and_then(|n| n.1), norm.and_then(|n| n.2));
        need(
            "kind_pool",
            &[
                (g.unwrap_or(keys), 0, none(g, held), "gates"),
                (ape.unwrap_or(keys), 0, none(ape, sz(&[4, s.block, wide])), "places' terms"),
                (w.unwrap_or(keys), 0, none(w, own), "norm's weight"),
                (b.unwrap_or(keys), 0, none(b, own), "norm's bias"),
                (inv.unwrap_or(keys), 0, none(inv, 2 * s.dim), "frequencies"),
            ],
        )?;
        let form = match s.form {
            PoolForm::Mean => 0,
            PoolForm::Gated => 1,
            PoolForm::Region => 2,
            PoolForm::Overlapped => 3,
            PoolForm::Last => 4,
        };
        let (kind, mode, eps) = norm.map_or((3, 0, 0.0), |n| (n.0.kind, n.0.mode, n.0.eps));
        let mut words = vec![u(s.d)?, u(s.block)?, u(which.start)?, form, ape.is_some() as u32, kind, mode, b.is_some() as u32];
        words.extend([u(s.dim)?, u(s.at)?, s.style, three.is_some() as u32, eps.to_bits(), s.af.to_bits()]);
        let a = [g, ape, w, b, inv].map(|o| Arg::B(o.unwrap_or(keys)));
        let [g, ape, w, b, inv] = a;
        let (turns, axis) = three.map_or((keys, keys), |t| (t.turns, t.axis));
        self.run("kind_pool", &[Arg::B(keys), g, ape, w, b, inv, Arg::B(out), Arg::Words(&words), Arg::B(turns), Arg::B(axis)], (n, 1, 1))
    }

    /// out [tokens, lists, pools]: the scores, by the run's rows `rows`, of the pools each token may choose among (`ScoreShape`); q the batch's index queries
    /// [tokens, heads, d], w its heads' weights where it has them; `keys` the pools' keys, or the positions' where a pool's best is taken.
    #[allow(clippy::too_many_arguments)]
    pub fn score(&mut self, s: &ScoreShape, q: &Buf, keys: &Buf, w: Option<&Buf>, pos: &Buf, out: &Buf, rows: Range<usize>, ctx: usize) -> Result<()> {
        let ScoreShape { heads, d, lists, pools, block, best, by } = *s;
        if heads == 0 || d == 0 || lists == 0 || heads % lists != 0 || block == 0 || pools != ctx.div_ceil(block) || (best && w.is_some()) {
            return err(format!("Metal kind_score: {s:?} over {ctx} positions"));
        }
        let (n, at) = (rows.len(), rows.start);
        let (qa, wa, pa, oa) = (sz(&[4, at, heads, d]), sz(&[4, at, heads]), sz(&[4, at]), sz(&[4, at, lists, pools]));
        need(
            "kind_score",
            &[
                (q, qa, sz(&[4, n, heads, d]), "queries"),
                (keys, 0, sz(&[4, if best { ctx } else { ctx / block }, d]), "keys"),
                (pos, pa, sz(&[4, n]), "positions"),
                (out, oa, sz(&[4, n, lists, pools]), "scores"),
            ],
        )?;
        need("kind_score", &[(w.unwrap_or(q), wa, if w.is_some() { sz(&[4, n, heads]) } else { 0 }, "weights")])?;
        below(pos, rows, ctx, "kind_score")?;
        let words = [u(heads)?, u(d)?, u(lists)?, u(pools)?, u(block)?, best as u32, w.is_some() as u32, by.to_bits()];
        let w = w.map_or(Arg::B(q), |w| Arg::At(w, wa));
        self.run("kind_score", &[Arg::At(q, qa), Arg::B(keys), w, Arg::At(pos, pa), Arg::At(out, oa), Arg::Words(&words)], (lists, n, 1))
    }

    /// The scores of `tokens` tokens [tokens, lists, pools] made addends in place: 0 for the pools each keeps (`PickShape`), the lowest number for the others.
    pub fn pick(&mut self, s: &PickShape, scores: &Buf, pos: &Buf, tokens: usize) -> Result<()> {
        if s.lists == 0 || s.pools == 0 || s.block == 0 || s.open > s.block {
            return err(format!("Metal kind_pick: {s:?}"));
        }
        need("kind_pick", &[(scores, 0, sz(&[4, tokens, s.lists, s.pools]), "scores"), (pos, 0, sz(&[4, tokens]), "positions")])?;
        let words = [u(s.lists)?, u(s.pools)?, u(s.block)?, u(s.open)?, u(s.near)?, u(s.keep)?];
        self.run("kind_pick", &[Arg::B(scores), Arg::B(pos), Arg::Words(&words)], (s.lists, tokens, 1))
    }
    /// out [tokens, d]: the key of the pool of `block` positions that each token closes, of `pools`; 0 for a token that closes none.
    pub fn closed(&mut self, pools: &Buf, out: &Buf, pos: &Buf, d: usize, block: usize, rows: Range<usize>, ctx: usize) -> Result<()> {
        if d == 0 || block == 0 {
            return err(format!("Metal kind_closed: keys of {d}, pools of {block}"));
        }
        let (n, oa, pa) = (rows.len(), sz(&[4, rows.start, d]), sz(&[4, rows.start]));
        need("kind_closed", &[(pools, 0, sz(&[4, ctx / block, d]), "pools"), (out, oa, sz(&[4, n, d]), "output"), (pos, pa, sz(&[4, n]), "positions")])?;
        below(pos, rows, ctx, "kind_closed")?;
        self.run("kind_closed", &[Arg::B(pools), Arg::At(out, oa), Arg::At(pos, pa), Arg::U32(u(d)?), Arg::U32(u(block)?)], (n, 1, 1))
    }

    /// The runs of `each` pools of `block` positions: `tell`, the scores [tokens, pools] of the pools outside the runs kept in `best` [tokens, runs] made the
    /// lowest number; else `best` made of the scores, each run's largest, the newest run's over them all.
    pub fn runs(&mut self, scores: &Buf, best: &Buf, pos: &Buf, (pools, block, each): (usize, usize, usize), tell: bool, tokens: usize) -> Result<()> {
        if pools == 0 || block == 0 || each == 0 {
            return err(format!("Metal kind_runs: runs of {each} of {pools} pools of {block}"));
        }
        let runs = sz(&[4, tokens, pools.div_ceil(each)]);
        need("kind_runs", &[(scores, 0, sz(&[4, tokens, pools]), "scores"), (best, 0, runs, "runs"), (pos, 0, sz(&[4, tokens]), "positions")])?;
        self.run("kind_runs", &[Arg::B(scores), Arg::B(best), Arg::B(pos), Arg::Words(&[u(pools)?, u(block)?, u(each)?, tell as u32])], (tokens, 1, 1))
    }

    /// out [tokens, heads, d]: the attention `a` of the run's rows `rows` over its sequence's window of keys and its closed pools (`ClosedShape`).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_closed(
        &mut self,
        a: &ClosedShape,
        q: &Buf,
        keys: &Buf,
        pools: Option<&Buf>,
        adds: Option<&Buf>,
        sinks: &Buf,
        out: &Buf,
        pos: &Buf,
        rows: Range<usize>,
        ctx: usize,
    ) -> Result<()> {
        let ClosedShape { heads, d, window, block, scale, .. } = *a;
        let many = if block == 0 { 0 } else { ctx.div_ceil(block) };
        if heads == 0 || d == 0 || d > 32 * LANES || window == 0 || ctx == 0 || (block == 0) != pools.is_none() || (adds.is_some() && block == 0) {
            return err(format!("Metal kind_attend_closed: {a:?} over a context of {ctx}"));
        }
        let (n, at) = (rows.len(), rows.start);
        let (qa, pa, aa, made) = (sz(&[4, at, heads, d]), sz(&[4, at]), sz(&[4, at, many]), sz(&[4, n, heads, d]));
        need(
            "kind_attend_closed",
            &[
                (q, qa, made, "queries"),
                (out, qa, made, "output"),
                (keys, 0, sz(&[2, ctx, d]), "keys"),
                (pools.unwrap_or(q), 0, if block == 0 { 0 } else { sz(&[4, ctx / block, d]) }, "pools"),
                (sinks, 0, sz(&[4, heads]), "sinks"),
                (pos, pa, sz(&[4, n]), "positions"),
            ],
        )?;
        need("kind_attend_closed", &[(adds.unwrap_or(q), aa, if adds.is_some() { sz(&[4, n, many]) } else { 0 }, "addends")])?;
        below(pos, rows, ctx, "kind_attend_closed")?;
        let words = [u(heads)?, u(d)?, u(window)?, u(block)?, u(many)?, adds.is_some() as u32, u(ctx)?, scale.to_bits()];
        let args = [
            Arg::At(q, qa),
            Arg::B(keys),
            Arg::B(pools.unwrap_or(q)),
            Arg::At(out, qa),
            Arg::At(pos, pa),
            Arg::B(sinks),
            adds.map_or(Arg::B(q), |x| Arg::At(x, aa)),
            Arg::Words(&words),
        ];
        self.run("kind_attend_closed", &args, (heads, n, 1))
    }
}
