//! The launches of `forms.metal`: attention's other forms, and what is made for them. Each launcher holds every buffer to the bytes its kernel's loops reach
//! and every number to what the kernel divides by or indexes with, before the kernel runs, as `launch`'s do.
use super::gpu::{below, need, sz, u, Arg, Buf, Pass, LANES};
use super::seam::Mat;
use crate::ffi::{err, Result};
use std::ops::Range;

/// What an attention of another form (`kind_attend`) attends with: the query heads over the key heads, a key's and a value's width, the values a position's
/// keys and values take in their caches, the window (0: every position), the scores' factor and cap, the relative bias (its values a head and its distances; the
/// temperature's factor and floor, no temperature where the factor is 0), and the positions a block of its addends has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttendShape {
    pub heads: usize,
    pub kv: usize,
    pub hd: usize,
    pub vd: usize,
    pub kw: usize,
    pub vw: usize,
    pub window: usize,
    pub scale: f32,
    pub cap: Option<f32>,
    pub rel: Option<(usize, usize)>,
    pub tau: Option<(f32, f32)>,
    pub block: usize,
}

/// What an attention of another form reads beside its queries, keys and values: a sink a head or a token's own a head (`true`), the relative states and their
/// table, the addends a block of positions with how many lists of them a token has (one, or one a key head).
#[derive(Clone, Copy, Default)]
pub struct Beside<'a> {
    pub sinks: Option<(&'a Buf, bool)>,
    pub rel: Option<(&'a Buf, &'a Buf)>,
    pub adds: Option<(&'a Buf, usize)>,
}

/// The run of one sequence's tokens an attention launches: their rows of the batch, each one's position, the positions its caches hold, and the tokens of its
/// prompt where its window keeps them (0: it does not).
pub struct Asked<'a> {
    pub rows: Range<usize>,
    pub pos: &'a Buf,
    pub ctx: usize,
    pub prompt: usize,
}

/// A matrix a head (`kind_heads`): of `rows` rows a head, the `take` from `at` on; turned: its transpose. A head's input and output lie `from` and `to` values
/// after the head's before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadsShape {
    pub heads: usize,
    pub rows: usize,
    pub at: usize,
    pub take: usize,
    pub turned: bool,
    pub from: usize,
    pub to: usize,
}

/// A factor of the queries by their position p (`kind_by_pos`).
pub enum ByPos {
    /// (1 + (p + 1) / base)^power
    Power { base: f32, power: f32 },
    /// 1 + alpha ln(max(1, (p + 1) / floor))
    Log { alpha: f32, floor: f32 },
    /// s[h] ln(p + 1) + s[heads + h]
    Heads(Buf),
}

impl Pass<'_> {
    /// out [tokens, heads, vd]: the attention `a` of the run `s` over its sequence's keys and values.
    pub fn attend(&mut self, a: &AttendShape, q: &Buf, kc: &Buf, vc: &Buf, out: &Buf, b: &Beside, s: &Asked) -> Result<()> {
        let AttendShape { heads, kv, hd, vd, kw, vw, .. } = *a;
        let whole = heads > 0 && kv > 0 && heads % kv == 0 && hd > 0 && vd > 0 && kv.checked_mul(hd).is_some_and(|w| w <= kw);
        if !whole || kv.checked_mul(vd).is_none_or(|w| w > vw) || vd > 32 * LANES || a.block == 0 || s.ctx == 0 || a.cap.is_some_and(|c| c <= 0.0) {
            return err(format!("Metal kind_attend: {a:?} over a context of {}", s.ctx));
        }
        if a.rel.is_some() != b.rel.is_some() || a.tau.is_some_and(|t| t.1 <= 0.0) {
            return err(format!("Metal kind_attend: {a:?} with relative states: {}", b.rel.is_some()));
        }
        let (n, at) = (s.rows.len(), s.rows.start);
        let (qa, oa, pa) = (sz(&[4, at, heads, hd]), sz(&[4, at, heads, vd]), sz(&[4, at]));
        need(
            "kind_attend",
            &[
                (q, qa, sz(&[4, n, heads, hd]), "queries"),
                (kc, 0, sz(&[2, s.ctx, kw]), "keys"),
                (vc, 0, sz(&[2, s.ctx, vw]), "values"),
                (out, oa, sz(&[4, n, heads, vd]), "output"),
                (s.pos, pa, sz(&[4, n]), "positions"),
            ],
        )?;
        below(s.pos, s.rows.clone(), s.ctx, "kind_attend")?;
        let (sinks, sink) = match b.sinks {
            None => (Arg::B(q), 0),
            Some((k, false)) => (Arg::B(k), 1),
            Some((k, true)) => (Arg::At(k, sz(&[4, at, heads])), 2),
        };
        if let Some((k, own)) = b.sinks {
            let (from, len) = if own { (sz(&[4, at, heads]), sz(&[4, n, heads])) } else { (0, sz(&[4, heads])) };
            need("kind_attend", &[(k, from, len, "sinks")])?;
        }
        let (dim, extent) = a.rel.unwrap_or((0, 0));
        let ra = sz(&[4, at, heads, dim]);
        if let Some((r, table)) = b.rel {
            need("kind_attend", &[(r, ra, sz(&[4, n, heads, dim]), "relative states"), (table, 0, sz(&[4, dim, extent]), "biases by distance")])?;
        }
        let lists = b.adds.map_or(0, |x| x.1);
        let blocks = s.ctx.div_ceil(a.block);
        let aa = sz(&[4, at, lists, blocks]);
        if let Some((adds, lists)) = b.adds {
            if lists != 1 && lists != kv {
                return err(format!("Metal kind_attend: {lists} lists of addends for {kv} key heads"));
            }
            need("kind_attend", &[(adds, aa, sz(&[4, n, lists, blocks]), "addends")])?;
        }
        let (alpha, floor) = a.tau.unwrap_or((0.0, 1.0));
        let mut words = Vec::with_capacity(18);
        for v in [heads, kv, hd, vd, kw, vw, s.ctx, a.window, s.prompt] {
            words.push(u(v)?);
        }
        words.extend([sink, u(dim)?, u(extent)?, u(lists)?, u(a.block)?]);
        words.extend([a.scale, a.cap.unwrap_or(0.0), alpha, floor].map(f32::to_bits));
        let args = [
            Arg::At(q, qa),
            Arg::B(kc),
            Arg::B(vc),
            Arg::At(out, oa),
            Arg::At(s.pos, pa),
            sinks,
            b.rel.map_or(Arg::B(q), |r| Arg::At(r.0, ra)),
            b.rel.map_or(Arg::B(q), |r| Arg::B(r.1)),
            b.adds.map_or(Arg::B(q), |x| Arg::At(x.0, aa)),
            Arg::Words(&words),
        ];
        self.run("kind_attend", &args, (heads, n, 1))
    }

    /// y = each head's own matrix (or its transpose) times its part of a token's row of x, `tokens` rows of each, the first output `into` values into y's rows.
    pub fn heads(&mut self, h: &HeadsShape, m: &Mat, x: &Buf, y: &Buf, tokens: usize) -> Result<()> {
        let k = m.cols;
        let (read, made) = if h.turned { (h.take, k) } else { (k, h.take) };
        let held = h.at.checked_add(h.take).is_some_and(|e| e <= h.rows) && h.heads.checked_mul(h.rows) == Some(m.rows);
        if h.heads == 0 || h.take == 0 || k == 0 || !held || read > h.from || made > h.to {
            return err(format!("Metal kind_heads: {h:?} of a matrix of [{}, {k}]", m.rows));
        }
        let size = if m.bf16 { 2 } else { 4 };
        need(
            "kind_heads",
            &[
                (x, 0, sz(&[4, tokens, h.heads, h.from]), "input"),
                (&m.buf, 0, sz(&[size, m.rows, k]), "matrix"),
                (y, 0, sz(&[4, tokens, h.heads, h.to]), "output"),
            ],
        )?;
        let words = [u(h.heads)?, u(h.rows)?, u(h.at)?, u(h.take)?, u(k)?, h.turned as u32, !m.bf16 as u32, u(h.from)?, u(h.to)?];
        let a = [Arg::B(x), Arg::B(&m.buf), Arg::B(&m.buf), Arg::B(y), Arg::Words(&words)];
        self.run("kind_heads", &a, (made.div_ceil(LANES), h.heads, tokens))
    }

    /// y [tokens, heads, d] = the heads of x mixed by m [heads, heads].
    pub fn mix_heads(&mut self, x: &Buf, m: &Buf, y: &Buf, heads: usize, d: usize, tokens: usize) -> Result<()> {
        if heads == 0 || d == 0 || std::ptr::eq(x, y) {
            return err(format!("Metal kind_mix_heads: {heads} heads of {d} (into their own rows: {})", std::ptr::eq(x, y)));
        }
        let n = sz(&[4, tokens, heads, d]);
        need("kind_mix_heads", &[(x, 0, n, "input"), (m, 0, sz(&[4, heads, heads]), "mix"), (y, 0, n, "output")])?;
        let a = [Arg::B(x), Arg::B(m), Arg::B(y), Arg::U32(u(heads)?), Arg::U32(u(d)?)];
        self.run("kind_mix_heads", &a, (sz(&[heads, d]).div_ceil(LANES), tokens, 1))
    }

    /// x [tokens, heads, hd] times `by` of each token's position.
    pub fn by_pos(&mut self, x: &Buf, pos: &Buf, by: &ByPos, heads: usize, hd: usize, tokens: usize) -> Result<()> {
        let (form, a, b, s) = match by {
            ByPos::Power { base, power } => (0, *base, *power, None),
            ByPos::Log { alpha, floor } => (1, *alpha, *floor, None),
            ByPos::Heads(s) => (2, 0.0, 0.0, Some(s)),
        };
        if heads == 0 || hd == 0 || (form == 0 && a <= 0.0) || (form == 1 && b <= 0.0) {
            return err(format!("Metal kind_by_pos: form {form} of {a} and {b} on {heads} heads of {hd}"));
        }
        need("kind_by_pos", &[(x, 0, sz(&[4, tokens, heads, hd]), "input"), (pos, 0, sz(&[4, tokens]), "positions")])?;
        need("kind_by_pos", &[(s.unwrap_or(x), 0, if s.is_some() { sz(&[8, heads]) } else { 0 }, "factors")])?;
        let words = [u(heads)?, u(hd)?, form, a.to_bits(), b.to_bits()];
        let args = [Arg::B(x), Arg::B(pos), Arg::B(s.unwrap_or(x)), Arg::Words(&words)];
        self.run("kind_by_pos", &args, (sz(&[heads, hd]).div_ceil(LANES), tokens, 1))
    }
}
