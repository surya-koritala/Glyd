//! Unlimited OCR's two towers in a row (`kinds::DeepStem`, `kinds::Beside`; vLLM's `ImageEncoderViT`, `DeepCLIPVisionEmbeddings` and
//! `DeepseekOCRForCausalLM`) on the CPU, written for clarity, its rounding points a bf16 reader's as the tower's.

use super::super::{act, bf16, dot, softmax, Libm};
use super::routes::Get;
use super::{layer_norm, product, rows, RefTower, TowerRows, Wb};
use crate::ffi::{err, Error, Result};
use crate::runtime::kinds::{conv_taps_by, Act, DeepStem, Rounding};

/// A layer of the first tower.
struct Block {
    norm_in: Wb,
    qkv: Wb,
    o: Wb,
    rel_h: Vec<f32>,
    rel_w: Vec<f32>,
    norm_ffn: Wb,
    up: Wb,
    down: Wb,
}

/// The weights `DeepStem` names, and the last product's (`Beside`).
pub struct DeepWeights {
    stem: DeepStem,
    patch: Wb,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    neck: Vec<f32>,
    neck_norm: Wb,
    mix: Vec<f32>,
    mix_norm: Wb,
    half: Vec<f32>,
    quarter: Vec<f32>,
    class: Vec<f32>,
    class_pos: Vec<f32>,
    pre: Wb,
    out: Wb,
}

/// A learned table of `side` x `side` rows of `width` values resized to `to` x `to`, as torch does it (`nn.functional.interpolate`, bicubic, corners not
/// aligned, antialiased): the columns first, then the rows, in f32; the table as it is where `to` is its side. Not rounded.
pub fn square_table(table: &[f32], side: usize, to: usize, width: usize) -> Vec<f32> {
    if side == to {
        return table.to_vec();
    }
    let taps = crate::vision::taps_f32(side, to, crate::vision::Resample::Bicubic);
    // (`lines` lines of `side` rows, each value `width` apart: a line's rows made `to`)
    let mut wide = vec![0f32; side * to * width];
    for r in 0..side {
        for (c, (from, w)) in taps.iter().enumerate() {
            for (k, w) in w.iter().enumerate() {
                let src = &table[(r * side + from + k) * width..][..width];
                wide[(r * to + c) * width..][..width].iter_mut().zip(src).for_each(|(d, s)| *d += s * w);
            }
        }
    }
    let mut out = vec![0f32; to * to * width];
    for (r, (from, w)) in taps.iter().enumerate() {
        for (k, w) in w.iter().enumerate() {
            let src = &wide[(from + k) * to * width..][..to * width];
            out[r * to * width..][..to * width].iter_mut().zip(src).for_each(|(d, s)| *d += s * w);
        }
    }
    out
}

/// A table of rows of `width` values made `to` rows, as torch does it (`nn.functional.interpolate`, linear, corners not aligned, no antialiasing), in f32; the
/// table as it is where it has `to` rows. Not rounded.
pub fn line_table(table: &[f32], to: usize, width: usize) -> Vec<f32> {
    let n = table.len() / width.max(1);
    if n == to {
        return table.to_vec();
    }
    (0..to)
        .flat_map(|i| {
            let at = ((i as f32 + 0.5) * (n as f32 / to as f32) - 0.5).max(0.0);
            let lo = (at as usize).min(n - 1);
            let (hi, w) = ((lo + 1).min(n - 1), (at - lo as f32).clamp(0.0, 1.0));
            (0..width).map(move |c| table[lo * width + c] * (1.0 - w) + table[hi * width + c] * w)
        })
        .collect()
}

impl DeepWeights {
    /// The weights of the stem `s` before a tower `hidden` wide and of the last product into `out`, read by `get`; a patch is `pixels` values.
    pub(super) fn load(s: &DeepStem, pixels: usize, hidden: usize, out: usize, get: Get) -> Result<DeepWeights> {
        let (h, hd) = (s.hidden, s.hidden / s.heads);
        let wb = |r: &str, rows: usize, cols: usize| -> Result<Wb> { Ok((get(r, rows * cols)?, get(&format!("{r}_bias"), rows)?)) };
        let blocks = (0..s.layers)
            .map(|i| {
                let of = |r: &str| format!("stem.{i}.{r}");
                let span = 2 * if s.whole(i) { s.side } else { s.window } - 1;
                Ok(Block {
                    norm_in: wb(&of("norm_in"), h, 1)?,
                    qkv: wb(&of("qkv"), 3 * h, h)?,
                    o: wb(&of("o"), h, h)?,
                    rel_h: get(&of("rel_h"), span * hd)?,
                    rel_w: get(&of("rel_w"), span * hd)?,
                    norm_ffn: wb(&of("norm_ffn"), h, 1)?,
                    up: wb(&of("up"), s.inter, h)?,
                    down: wb(&of("down"), h, s.inter)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(DeepWeights {
            stem: *s,
            patch: wb("patch", h, pixels)?,
            pos: get("pos", s.side * s.side * h)?,
            blocks,
            neck: get("neck", s.neck * h)?,
            neck_norm: wb("neck_norm", s.neck, 1)?,
            mix: get("neck_mix", s.neck * s.neck * 9)?,
            mix_norm: wb("neck_mix_norm", s.neck, 1)?,
            half: get("half", s.mid * s.neck * 9)?,
            quarter: get("quarter", hidden * s.mid * 9)?,
            class: get("class", hidden)?,
            class_pos: get("class_pos", (s.table * s.table + 1) * hidden)?,
            pre: wb("embed_norm", hidden, 1)?,
            out: wb("proj_down", out, 2 * hidden)?,
        })
    }

    /// The first tower's stage `k` on one square of `g` x `g` patches: 0 the patch stage on their pixels; i + 1 its layer i; past its layers the neck,
    /// whose rows are the second tower's patches.
    fn stage(&self, k: usize, x: &[f32], g: usize, r: Rounding) -> Vec<f32> {
        let (s, h) = (&self.stem, self.stem.hidden);
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let n = g * g;
        if k == 0 {
            let table: Vec<f32> = square_table(&self.pos, s.side, g, h).into_iter().map(rd).collect();
            let wide = x.len() / n;
            return rows(n, |i| {
                let e = product(&self.patch.0, Some(&self.patch.1), &x[i * wide..(i + 1) * wide], r);
                e.iter().zip(&table[i * h..]).map(|(&e, &p)| rd(e + p)).collect()
            })
            .concat();
        }
        let Some(b) = self.blocks.get(k - 1) else { return self.neck(x, g, r) };
        let sums = self.attend(b, x, g, s.whole(k - 1), r);
        rows(n, |i| {
            let mid: Vec<f32> = x[i * h..(i + 1) * h].iter().zip(&sums[i]).map(|(&x, &o)| rd(x + o)).collect();
            let up: Vec<f32> = product(&b.up.0, Some(&b.up.1), &layer_norm(&mid, &b.norm_ffn, s.eps, r), r).iter().map(|&u| rd(act(Act::Gelu, u))).collect();
            product(&b.down.0, Some(&b.down.1), &up, r).iter().zip(&mid).map(|(&d, &x)| rd(x + d)).collect()
        })
        .concat()
    }

    /// A layer's attention (`DeepStem`): each patch's output row, through its product.
    fn attend(&self, b: &Block, x: &[f32], g: usize, whole: bool, r: Rounding) -> Vec<Vec<f32>> {
        let (s, h, n) = (&self.stem, self.stem.hidden, g * g);
        let (hd, side) = (h / s.heads, if whole { g } else { s.window });
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        // (each window's patches, a square whole one window; the row of zeros past the edges the last)
        let windows: Vec<usize> = match whole {
            true => (0..n).collect(),
            false => s.windows(g).into_iter().map(|p| p.unwrap_or(n)).collect(),
        };
        let qkv = rows(n + 1, |i| {
            let row = if i == n { vec![0.0; h] } else { layer_norm(&x[i * h..(i + 1) * h], &b.norm_in, s.eps, r) };
            product(&b.qkv.0, Some(&b.qkv.1), &row, r)
        });
        let table = |t: &[f32]| -> Vec<f32> { line_table(t, 2 * side - 1, hd).into_iter().map(rd).collect() };
        let (rel_h, rel_w) = (table(&b.rel_h), table(&b.rel_w));
        let scale = (hd as f32).lpowf(-0.5);
        let area = side * side;
        let mut place = vec![0usize; n + 1];
        windows.iter().enumerate().for_each(|(at, &p)| place[p] = at);
        rows(n, |i| {
            let (from, at) = (place[i] / area * area, place[i] % area);
            let mut out = vec![0f32; h];
            for hh in 0..s.heads {
                let part = |which: usize| (which * s.heads + hh) * hd..(which * s.heads + hh + 1) * hd;
                let q = &qkv[i][part(0)];
                let near = |t: &[f32], at: usize| -> Vec<f32> { (0..side).map(|k| rd(dot(q, &t[(at + side - 1 - k) * hd..][..hd]))).collect() };
                let (down, across) = (near(&rel_h, at / side), near(&rel_w, at % side));
                let keys = &windows[from..from + area];
                // (within windows the two dots' sum is a mask of its own, rounded)
                let score = |j: usize, a: f32| {
                    let (y, x) = (down[j / side], across[j % side]);
                    if whole {
                        a + y + x
                    } else {
                        a + rd(y + x)
                    }
                };
                let mut p: Vec<f32> = keys.iter().enumerate().map(|(j, &u)| score(j, dot(q, &qkv[u][part(1)]) * scale)).collect();
                let total = if r == Rounding::F32 {
                    softmax(&mut p);
                    1.0
                } else {
                    // (the probabilities unnormalized against the row's largest score, rounded for the values, the sum divided in f32: as a plain layer's)
                    let mx = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    p.iter_mut().for_each(|x| *x = (*x - mx).lexp());
                    p.iter().sum::<f32>()
                };
                let mut acc = vec![0f64; hd];
                for (&u, &p) in keys.iter().zip(&p) {
                    acc.iter_mut().zip(&qkv[u][part(2)]).for_each(|(a, &v)| *a += rd(p) as f64 * v as f64);
                }
                out[hh * hd..(hh + 1) * hd].iter_mut().zip(&acc).for_each(|(o, &a)| *o = rd(a as f32 / total));
            }
            product(&b.o.0, Some(&b.o.1), &out, r)
        })
    }

    /// The neck and the two convolutions after it on a square's rows.
    fn neck(&self, x: &[f32], g: usize, r: Rounding) -> Vec<f32> {
        let (s, h) = (&self.stem, self.stem.hidden);
        let conv = |w: &[f32], x: &[f32], g: usize, by: usize, norm: Option<&Wb>| -> Vec<f32> {
            let (taps, inp) = (conv_taps_by(g, g, by), x.len() / (g * g));
            rows(taps.len(), |i| {
                let row: Vec<f32> = (0..inp * 9).map(|j| taps[i][j % 9].map_or(0.0, |(y, c)| x[(y * g + c) * inp + j / 9])).collect();
                let y = product(w, None, &row, r);
                norm.map_or_else(|| y.clone(), |n| layer_norm(&y, n, s.eps, r))
            })
            .concat()
        };
        let first = rows(g * g, |i| layer_norm(&product(&self.neck, None, &x[i * h..(i + 1) * h], r), &self.neck_norm, s.eps, r)).concat();
        let mixed = conv(&self.mix, &first, g, 1, Some(&self.mix_norm));
        conv(&self.quarter, &conv(&self.half, &mixed, g, 2, None), g / 2, 2, None)
    }

    /// The second tower's patch stage on a square's rows (`side` x `side` of them): the class's row and theirs, each with its place, through the LayerNorm.
    fn embed(&self, x: &[f32], side: usize, r: Rounding) -> Vec<f32> {
        let (s, h) = (&self.stem, self.class.len());
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let table: Vec<f32> = square_table(&self.class_pos[h..], s.table, side, h).into_iter().map(rd).collect();
        rows(side * side + 1, |i| {
            let (row, at) = match i.checked_sub(1) {
                Some(p) => (&x[p * h..(p + 1) * h], &table[p * h..(p + 1) * h]),
                None => (&self.class[..], &self.class_pos[..h]),
            };
            let sum: Vec<f32> = row.iter().zip(at).map(|(&x, &p)| rd(x + p)).collect();
            layer_norm(&sum, &self.pre, s.pre_eps, r)
        })
        .concat()
    }
}

impl RefTower {
    fn stem(&self) -> Result<&DeepWeights> {
        self.deep.as_deref().ok_or_else(|| Error("the tower has no tower before it".into()))
    }

    /// The stages of the tower before the layers (`stem_at`): its patch stage, its layers, its neck; 0 where there is none.
    pub fn stem_stages(&self) -> usize {
        self.deep.as_ref().map_or(0, |d| d.stem.layers + 2)
    }

    /// Stage `k` of the tower before the layers on the squares of `crops` one after another (their pixels where `k` is 0, else the stage before's rows),
    /// rounded at `r`'s points.
    pub fn stem_at(&self, k: usize, x: &[f32], crops: &[(usize, usize)], r: Rounding) -> Result<Vec<f32>> {
        let d = self.stem()?;
        let wide = if k == 0 { self.t.patches.dim() } else { d.stem.hidden };
        if crops.iter().any(|&(gh, gw)| gh != gw || gh == 0 || gh % DeepStem::CELL != 0) {
            return err(format!("crops of {crops:?} patches, where the tower takes squares of blocks of {0} x {0}", DeepStem::CELL));
        }
        self.each(crops, x, wide, |part, g, _| Ok(d.stage(k, part, g, r)))
    }

    /// The layers' patches of the squares `crops`: a side each.
    fn cells(crops: &[(usize, usize)]) -> Vec<(usize, usize)> {
        crops.iter().map(|&(g, _)| (g / DeepStem::CELL, g / DeepStem::CELL)).collect()
    }

    /// The rows the layers read (the class's before each square's) of the first tower's rows `x`.
    pub fn deep_embed(&self, x: &[f32], crops: &[(usize, usize)], r: Rounding) -> Result<Vec<f32>> {
        let d = self.stem()?;
        self.each(&Self::cells(crops), x, self.t.hidden, |part, side, _| Ok(d.embed(part, side, r)))
    }

    /// The rows for the text of the last layer's rows `x` and the first tower's `first`: a square after a square, each in its row order.
    pub fn deep_project(&self, x: &[f32], first: &[f32], crops: &[(usize, usize)], r: Rounding) -> Result<Vec<f32>> {
        let (d, h) = (self.stem()?, self.t.hidden);
        let cells = Self::cells(crops);
        let n: usize = cells.iter().map(|&(a, b)| a * b).sum();
        if first.len() != n * h || x.len() != (n + crops.len()) * h {
            return err(format!("{} and {} values for crops of {crops:?} patches", x.len(), first.len()));
        }
        // (each patch's row of `x`: one class row a square before it)
        let at: Vec<usize> = cells.iter().enumerate().flat_map(|(k, &(a, b))| std::iter::repeat_n(k + 1, a * b)).enumerate().map(|(i, k)| i + k).collect();
        Ok(rows(n, |i| product(&d.out.0, Some(&d.out.1), &[&x[at[i] * h..][..h], &first[i * h..][..h]].concat(), r)).concat())
    }

    /// `run_crops` of a tower with a tower before its layers.
    pub(super) fn run_deep(&self, patches: &[f32], crops: &[(usize, usize)], r: Rounding) -> Result<TowerRows> {
        let mut first = patches.to_vec();
        for k in 0..self.stem_stages() {
            first = self.stem_at(k, &first, crops, r)?;
        }
        let embedded = self.deep_embed(&first, crops, r)?;
        let (mut x, mut after) = (embedded.clone(), Vec::with_capacity(self.layers.len()));
        for l in 0..self.layers.len() {
            x = self.layer_at_crops(l, &x, crops, r)?;
            after.push(x.clone());
        }
        Ok(TowerRows { out: self.deep_project(&x, &first, crops, r)?, embedded, after })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 2e-6, "value {i}: {g}, torch's {w}");
        }
    }

    /// The learned tables resized as torch 2.13 resizes them (`interpolate`, bicubic and antialiased, a square of 4 made 2, 3 and 6 a side; linear, 7 rows of
    /// two values made 3, 5 and 11), and left as they are at their own size.
    #[test]
    fn the_tables_are_resized_as_torch_does() {
        let t: Vec<f32> = (0..16).map(|i| ((i * 7) % 11 - 5) as f32 / 4.0).collect();
        assert_eq!(square_table(&t, 4, 4, 1), t);
        near(&square_table(&t, 4, 2, 1), &[-0.2738073, 0.2816022, 0.023056, 0.0486007]);
        near(&square_table(&t, 4, 3, 1), &[-0.5728037, 0.0182035, 0.7387286, -0.3037757, 0.2393092, -0.4292867, -0.0347477, 0.3807204, 0.1071536]);
        let six = square_table(&t, 4, 6, 1);
        near(&six[..6], &[-1.4757179, -0.3705496, 0.5294832, -0.5459307, 0.3541022, 1.4592711]);
        near(&six[30..], &[0.6763764, -0.0706269, -0.4065775, 1.1604612, 0.9328563, 0.2828948]);
        // (two values a place: each by itself)
        let two: Vec<f32> = t.iter().flat_map(|&x| [x, -2.0 * x]).collect();
        near(&square_table(&two, 4, 2, 2), &[-0.2738073, 0.5476146, 0.2816022, -0.5632044, 0.023056, -0.046112, 0.0486007, -0.0972014]);

        let l: Vec<f32> = (0..14).map(|i| ((i * 5) % 7 - 3) as f32 / 2.0).collect();
        assert_eq!(line_table(&l, 7, 2), l);
        near(&line_table(&l, 3, 2), &[-0.5, -0.3333333, -0.5, -1.5, -0.5, 0.833334]);
        near(&line_table(&l, 5, 2), &[-1.2, 0.6, 0.9, -0.1, -0.5, -1.5, 0.2, 0.6, 0.2, -0.1]);
        near(&line_table(&l, 11, 2)[..8], &[-1.5, 1.0, -0.8181819, 0.0909091, 0.1363635, -0.8636365, 1.0909091, 0.0909091]);
        near(&line_table(&l, 11, 2)[18..], &[-0.1818182, 0.409091, 0.5, -0.5]);
    }

    /// A square of 5 patches a side in windows of 2: nine windows of four rows, the ones past an edge none of the square's, every patch in one window.
    #[test]
    fn the_windows_cover_a_square_once() {
        let s = DeepStem { hidden: 8, layers: 4, heads: 2, inter: 16, window: 2, every: 2, neck: 4, mid: 4, side: 8, eps: 1e-6, table: 2, pre_eps: 1e-5 };
        let w = s.windows(5);
        assert_eq!(w.len(), 9 * 4);
        assert_eq!(&w[..8], &[Some(0), Some(1), Some(5), Some(6), Some(2), Some(3), Some(7), Some(8)]);
        assert_eq!((&w[8..12], &w[32..]), (&[Some(4), None, Some(9), None][..], &[Some(24), None, None, None][..]));
        let mut all: Vec<usize> = w.into_iter().flatten().collect();
        all.sort_unstable();
        assert_eq!(all, (0..25).collect::<Vec<_>>());
        // (the layers that attend over the whole square: every second)
        assert_eq!((0..4).map(|i| s.whole(i)).collect::<Vec<_>>(), [false, true, false, true]);
    }
}
