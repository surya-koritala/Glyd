//! The launches of `streams.metal`: a residual of several rows a token, what a block reads of them and what it gives back, and an n-gram memory's read. Each
//! launcher holds every buffer to the bytes its kernel's loops reach and every number to what the kernel divides by or indexes with, before the kernel runs.
use super::gpu::{need, sz, u, Arg, Buf, Pass, LANES};
use crate::ffi::{err, Result};

/// The most streams a token's residual has (`kind_onto`, `kind_stream_weights`: a thread holds them), and the most sums of earlier layers (`kind_depth`).
pub const STREAMS: usize = 16;
pub const SUMS: usize = 1024;

/// The rows of a token that are weighed into one (`Pass::into_one`): the first `rows` of `d` values of each token's `from` values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rows {
    pub d: usize,
    pub rows: usize,
    pub from: usize,
}

/// How a block's output goes back to a token's `rows` streams of `d` values: the weights a token has (`each`), where the output's begin, one a stream, and
/// where the streams' mixing does (None: each stays as it is).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Onto {
    pub d: usize,
    pub rows: usize,
    pub each: usize,
    pub post: usize,
    pub comb: Option<usize>,
}

/// The weights of a token's streams from their products (`kind_stream_weights`): the rounds that make the mixing's rows and columns sum to one (None: the
/// streams keep apart), the epsilon and the output weights' factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeighShape {
    pub streams: usize,
    pub rounds: Option<usize>,
    pub eps: f32,
    pub most: f32,
}

impl WeighShape {
    /// The products, and the weights, a token has.
    pub fn each(&self) -> usize {
        self.streams * (2 + if self.rounds.is_some() { self.streams } else { 0 })
    }
}

/// The weights of a token's first `sums` of `room` rows of `d` values by a query (`kind_depth`): whether the rows are weighed normed, the norm's epsilon and
/// the scores' factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthShape {
    pub d: usize,
    pub sums: usize,
    pub room: usize,
    pub normed: bool,
    pub eps: f32,
    pub by: f32,
}

impl Pass<'_> {
    /// y [tokens, d] = `by` times the sum of each token's rows of x, each times its weight: w `each` weights a token, its first the `at`th (None: every one 1).
    pub fn into_one(&mut self, x: &Buf, r: &Rows, w: Option<(&Buf, usize, usize)>, y: &Buf, by: f32, tokens: usize) -> Result<()> {
        let Rows { d, rows, from } = *r;
        let (each, at) = w.map_or((0, 0), |w| (w.1, w.2));
        let inside = rows.checked_mul(d).is_some_and(|n| n <= from) && (w.is_none() || at.checked_add(rows).is_some_and(|e| e <= each));
        if d == 0 || rows == 0 || !inside || std::ptr::eq(x, y) {
            return err(format!("Metal kind_into: {r:?} by the weights from {at} on of {each} (into its own rows: {})", std::ptr::eq(x, y)));
        }
        need("kind_into", &[(x, 0, sz(&[4, tokens, from]), "rows"), (y, 0, sz(&[4, tokens, d]), "output")])?;
        need("kind_into", &[(w.map_or(x, |w| w.0), 0, sz(&[4, tokens, each]), "weights")])?;
        let words = [u(d)?, u(rows)?, u(from)?, u(each)?, u(at)?, w.is_none() as u32, by.to_bits()];
        self.run("kind_into", &[Arg::B(x), Arg::B(w.map_or(x, |w| w.0)), Arg::B(y), Arg::Words(&words)], (d.div_ceil(LANES), tokens, 1))
    }

    /// The block's output o [tokens, d] given to each token's streams x [tokens, rows, d] by the weights w (`Onto`).
    pub fn onto(&mut self, x: &Buf, o: &Buf, w: &Buf, s: &Onto, tokens: usize) -> Result<()> {
        let Onto { d, rows, each, post, comb } = *s;
        let held = |at: usize, n: usize| at.checked_add(n).is_some_and(|e| e <= each);
        if d == 0 || rows == 0 || rows > STREAMS || !held(post, rows) || comb.is_some_and(|c| !held(c, rows * rows)) || std::ptr::eq(x, o) {
            return err(format!("Metal kind_onto: {s:?} (at most {STREAMS} streams; their own rows as the output: {})", std::ptr::eq(x, o)));
        }
        need("kind_onto", &[(x, 0, sz(&[4, tokens, rows, d]), "streams"), (o, 0, sz(&[4, tokens, d]), "output"), (w, 0, sz(&[4, tokens, each]), "weights")])?;
        let words = [u(d)?, u(rows)?, u(each)?, u(post)?, u(comb.unwrap_or(0))?, comb.is_some() as u32];
        self.run("kind_onto", &[Arg::B(x), Arg::B(o), Arg::B(w), Arg::Words(&words)], (d.div_ceil(LANES), tokens, 1))
    }

    /// w [tokens, `s.each()`] = the weights of each token's streams from their products z, with the biases `base` and the factors `scale`.
    pub fn stream_weights(&mut self, s: &WeighShape, z: &Buf, base: &Buf, scale: &Buf, w: &Buf, tokens: usize) -> Result<()> {
        if s.streams == 0 || s.streams > STREAMS || s.eps < 0.0 {
            return err(format!("Metal kind_stream_weights: {s:?} (at most {STREAMS})"));
        }
        let (each, factors) = (s.each(), if s.rounds.is_some() { 3 } else { 2 });
        let all = sz(&[4, tokens, each]);
        need("kind_stream_weights", &[(z, 0, all, "products"), (w, 0, all, "weights")])?;
        need("kind_stream_weights", &[(base, 0, sz(&[4, each]), "biases"), (scale, 0, 4 * factors, "factors")])?;
        let words = [u(s.streams)?, s.rounds.is_none() as u32, u(s.rounds.unwrap_or(0))?, s.eps.to_bits(), s.most.to_bits()];
        self.run("kind_stream_weights", &[Arg::B(z), Arg::B(base), Arg::B(scale), Arg::B(w), Arg::Words(&words)], (tokens, 1, 1))
    }

    /// w [tokens, sums] = the weights of each token's sums x [tokens, room, d] by the query q [d] (`DepthShape`).
    pub fn depth(&mut self, s: &DepthShape, x: &Buf, q: &Buf, w: &Buf, tokens: usize) -> Result<()> {
        if s.d == 0 || s.sums == 0 || s.sums > s.room.min(SUMS) || s.eps < 0.0 {
            return err(format!("Metal kind_depth: {s:?} (at most {SUMS})"));
        }
        need("kind_depth", &[(x, 0, sz(&[4, tokens, s.room, s.d]), "sums"), (q, 0, sz(&[4, s.d]), "query"), (w, 0, sz(&[4, tokens, s.sums]), "weights")])?;
        let words = [u(s.d)?, u(s.sums)?, u(s.room)?, s.normed as u32, s.eps.to_bits(), s.by.to_bits()];
        self.run("kind_depth", &[Arg::B(x), Arg::B(q), Arg::B(w), Arg::Words(&words)], (tokens, 1, 1))
    }

    /// out [tokens, rows, d] = an n-gram memory's value v [tokens, d] by each stream's gate, its key k times its normed row q (`kind_recall`); `still`: no
    /// match at all gates by a half; `scale` [rows, d] added to the gate.
    #[allow(clippy::too_many_arguments)]
    pub fn recall(&mut self, (d, rows): (usize, usize), k: &Buf, q: &Buf, v: &Buf, scale: Option<&Buf>, still: bool, out: &Buf, tokens: usize) -> Result<()> {
        let own = [k, q, v].iter().any(|b| std::ptr::eq(*b, out));
        if d == 0 || rows == 0 || own {
            return err(format!("Metal kind_recall: {rows} streams of {d} (into one of its inputs: {own})"));
        }
        let all = sz(&[4, tokens, rows, d]);
        need("kind_recall", &[(k, 0, all, "keys"), (q, 0, all, "streams"), (v, 0, sz(&[4, tokens, d]), "value"), (out, 0, all, "output")])?;
        need("kind_recall", &[(scale.unwrap_or(v), 0, if scale.is_some() { sz(&[4, rows, d]) } else { 0 }, "scales")])?;
        let words = [u(d)?, u(rows)?, still as u32, scale.is_some() as u32];
        self.run("kind_recall", &[Arg::B(k), Arg::B(q), Arg::B(v), Arg::B(scale.unwrap_or(v)), Arg::B(out), Arg::Words(&words)], (rows, tokens, 1))
    }
}
