//! The launches of `pictures.metal`: what a picture's tower runs beside the products, norms and activations it shares with the text. Each launcher holds every
//! buffer to the bytes its kernel's loops reach, every row a list names to the rows there are, and every number to what the kernel divides by or indexes with,
//! before the kernel runs.
use super::gpu::{need, sz, u, Arg, Buf, Pass, LANES};
use crate::ffi::{err, Result};

/// The mark of a row that is not there (past the picture's edge) in a list of rows: zeros are read for it.
pub const NO_ROW: u32 = u32::MAX;

/// The most values a head of a tower's attention has (`picture_attend`: a thread holds eight).
pub const HEAD: usize = 256;

/// How rows are set beside one another in one (`Pass::rows`): `each` rows of `wide` values, one after another or their channels in turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Beside {
    pub wide: usize,
    pub each: usize,
    pub woven: bool,
}

/// An attention with no mask (`Pass::look`): query heads, key heads and a head's values; the scores times head^-0.5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    pub heads: usize,
    pub kv: usize,
    pub hd: usize,
}

/// The most rows a side of a square whose places an attention learned (`picture_attend`: its group holds a sum for each row and each column of it).
pub const SIDE: usize = 64;

/// The learned rows an attention over squares of `side` x `side` rows adds to its scores by how far a key is from the query, down and across.
#[derive(Clone, Copy)]
pub struct Apart<'a> {
    /// [2, 2 side - 1, hd]: down, then across.
    pub rel: &'a Buf,
    /// Each query's place in its square.
    pub at: &'a Buf,
    pub side: usize,
}

/// Every row of `idx` one of the `have` there are (or none, where `none` says a list may name none).
fn held(kernel: &str, idx: &Buf, n: usize, have: usize, none: bool) -> Result<()> {
    need(kernel, &[(idx, 0, sz(&[4, n]), "list of rows")])?;
    match idx.read::<u32>()[..n].iter().find(|&&i| i as usize >= have && !(none && i == NO_ROW)) {
        Some(i) => err(format!("Metal {kernel}: row {i} of {have}")),
        None => Ok(()),
    }
}

/// The rows of `wide` values that `x` holds.
fn rows_of(x: &Buf, wide: usize) -> usize {
    x.bytes() / 4 / wide.max(1)
}

impl Pass<'_> {
    /// out [rows, each wide] = the rows of x that `idx` [rows, each] names, set beside one another as `b` says.
    pub fn rows(&mut self, x: &Buf, idx: &Buf, out: &Buf, rows: usize, b: Beside) -> Result<()> {
        let Beside { wide, each, woven } = b;
        if wide == 0 || each == 0 || std::ptr::eq(x, out) {
            return err(format!("Metal picture_rows: {b:?} (into its own rows: {})", std::ptr::eq(x, out)));
        }
        held("picture_rows", idx, sz(&[rows, each]), rows_of(x, wide), true)?;
        need("picture_rows", &[(out, 0, sz(&[4, rows, each, wide]), "output")])?;
        let words = [u(rows)?, u(wide)?, u(each)?, woven as u32];
        self.run("picture_rows", &[Arg::B(x), Arg::B(idx), Arg::B(out), Arg::Words(&words)], (u(sz(&[each, wide]))?.div_ceil(LANES as u32) as usize, rows, 1))
    }

    /// out [rows, wide] = `each` rows of `t` a row, `idx` and their weights `w` [rows, each]; `plus`: added to what is there.
    #[allow(clippy::too_many_arguments)]
    pub fn taps(&mut self, t: &Buf, idx: &Buf, w: &Buf, out: &Buf, rows: usize, wide: usize, each: usize, plus: bool) -> Result<()> {
        if wide == 0 || each == 0 || std::ptr::eq(t, out) {
            return err(format!("Metal picture_taps: {each} rows of {wide} values (into its own rows: {})", std::ptr::eq(t, out)));
        }
        held("picture_taps", idx, sz(&[rows, each]), rows_of(t, wide), false)?;
        need("picture_taps", &[(w, 0, sz(&[4, rows, each]), "weights"), (out, 0, sz(&[4, rows, wide]), "output")])?;
        let words = [u(rows)?, u(wide)?, u(each)?, plus as u32];
        self.run("picture_taps", &[Arg::B(t), Arg::B(idx), Arg::B(w), Arg::B(out), Arg::Words(&words)], (wide.div_ceil(LANES), rows, 1))
    }

    /// x [rows, heads, hd] turned by each row's own angles, their cos and sin [rows, half]; `pairs`: a pair is two values side by side, else half apart.
    #[allow(clippy::too_many_arguments)]
    pub fn turn(&mut self, x: &Buf, cos: &Buf, sin: &Buf, rows: usize, heads: usize, hd: usize, half: usize, pairs: bool) -> Result<()> {
        if heads == 0 || half == 0 || sz(&[2, half]) > hd {
            return err(format!("Metal picture_turn: {half} angles for {heads} heads of {hd}"));
        }
        let a = sz(&[4, rows, half]);
        need("picture_turn", &[(x, 0, sz(&[4, rows, heads, hd]), "values"), (cos, 0, a, "cosines"), (sin, 0, a, "sines")])?;
        let words = [u(heads)?, u(hd)?, u(half)?, pairs as u32];
        self.run("picture_turn", &[Arg::B(x), Arg::B(cos), Arg::B(sin), Arg::Words(&words)], (heads, rows, 1))
    }

    /// out [rows, heads, hd]: each row's queries q over the keys k and values v [`have`, kv, hd] of the stretch of rows that `span` [rows, 2] gives it, the first
    /// and how many; `apart`: every stretch is a square, whose rows' distances add to the scores.
    #[allow(clippy::too_many_arguments)]
    pub fn look(&mut self, q: &Buf, k: &Buf, v: &Buf, span: &Buf, out: &Buf, rows: usize, have: usize, a: Look, apart: Option<Apart>) -> Result<()> {
        let Look { heads, kv, hd } = a;
        if kv == 0 || heads == 0 || heads % kv != 0 || hd == 0 || hd > HEAD {
            return err(format!("Metal picture_attend: {a:?}, where a head has at most {HEAD} values"));
        }
        need("picture_attend", &[(span, 0, sz(&[8, rows]), "stretches of rows")])?;
        let past = |s: &&[u32]| s[1] == 0 || s[0] as usize + s[1] as usize > have;
        if let Some(s) = span.read::<u32>()[..2 * rows].chunks(2).find(past) {
            return err(format!("Metal picture_attend: {} rows from the {}th on of {have}", s[1], s[0]));
        }
        let (own, keys) = (sz(&[4, rows, heads, hd]), sz(&[4, have, kv, hd]));
        need("picture_attend", &[(q, 0, own, "queries"), (k, 0, keys, "keys"), (v, 0, keys, "values"), (out, 0, own, "output")])?;
        let side = match &apart {
            None => 0,
            Some(x) => {
                let area = x.side * x.side;
                if x.side == 0 || x.side > SIDE || span.read::<u32>()[..2 * rows].chunks(2).any(|s| s[1] as usize != area) {
                    return err(format!("Metal picture_attend: stretches that are not squares of {} rows a side, at most {SIDE}", x.side));
                }
                need("picture_attend", &[(x.rel, 0, sz(&[8, 2 * x.side - 1, hd]), "learned rows")])?;
                held("picture_attend", x.at, rows, area, false)?;
                x.side
            }
        };
        let words = [u(heads)?, u(kv)?, u(hd)?, (hd as f32).powf(-0.5).to_bits(), u(side)?];
        let (rel, at) = apart.map_or((q, span), |x| (x.rel, x.at));
        let args = [Arg::B(q), Arg::B(k), Arg::B(v), Arg::B(span), Arg::B(out), Arg::Words(&words), Arg::B(rel), Arg::B(at)];
        self.run("picture_attend", &args, (heads, rows, 1))
    }

    /// out [rows, wide] = each channel's own `each` taps [wide, each] over the rows of x that `near` [rows, each] names.
    #[allow(clippy::too_many_arguments)]
    pub fn near(&mut self, x: &Buf, taps: &Buf, near: &Buf, out: &Buf, rows: usize, wide: usize, each: usize) -> Result<()> {
        if wide == 0 || each == 0 || std::ptr::eq(x, out) {
            return err(format!("Metal picture_conv: {each} taps of {wide} channels (into its own rows: {})", std::ptr::eq(x, out)));
        }
        held("picture_conv", near, sz(&[rows, each]), rows_of(x, wide), true)?;
        need("picture_conv", &[(taps, 0, sz(&[4, wide, each]), "taps"), (out, 0, sz(&[4, rows, wide]), "output")])?;
        let words = [u(rows)?, u(wide)?, u(each)?];
        self.run("picture_conv", &[Arg::B(x), Arg::B(taps), Arg::B(near), Arg::B(out), Arg::Words(&words)], (wide.div_ceil(LANES), rows, 1))
    }

    /// y[idx[r]] += w[r] x[r] for the `rows` rows of x, `wide` values each; `idx` names no row twice.
    pub fn give(&mut self, y: &Buf, x: &Buf, idx: &Buf, w: &Buf, rows: usize, wide: usize) -> Result<()> {
        if wide == 0 || std::ptr::eq(x, y) {
            return err(format!("Metal picture_give: rows of {wide} values (into its own rows: {})", std::ptr::eq(x, y)));
        }
        held("picture_give", idx, rows, rows_of(y, wide), false)?;
        let mut named = idx.read::<u32>()[..rows].to_vec();
        named.sort_unstable();
        if let Some(two) = named.windows(2).find(|p| p[0] == p[1]) {
            return err(format!("Metal picture_give: row {} twice", two[0]));
        }
        need("picture_give", &[(x, 0, sz(&[4, rows, wide]), "input"), (w, 0, sz(&[4, rows]), "weights")])?;
        self.run("picture_give", &[Arg::B(y), Arg::B(x), Arg::B(idx), Arg::B(w), Arg::Words(&[u(rows)?, u(wide)?])], (wide.div_ceil(LANES), rows, 1))
    }
}
