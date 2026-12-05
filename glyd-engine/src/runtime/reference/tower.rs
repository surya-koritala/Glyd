//! A vision tower of described stages (`kinds::TowerDesc`) on the CPU, written for clarity: an image's patches through the patch stage, the layers and
//! the projector, as the description says each. Its rounding points are a bf16 reader's (each tensor a release's own code makes is bf16), `Rounding::Once`:
//! each product (the f64 sum, a bias where there is one in f32, one rounding); an RMS norm's normed row and then its weight's product; a LayerNorm's
//! output; a gate's product; the convolution's sum; the rotary's output (in f32 from the bf16 q and k); the attention's probabilities for the values
//! (unnormalized, against the row's largest score; the sum that divides them f32) and its output; each activation; each residual sum.
//! `Rounding::F32`: none of them (the tower in f32 on the same weights: its noise floor).
//!
//! The image's patches are in its blocks' order (`kinds::Patches`), each patch's pixels as the patch product reads them (channel, frame, row, column);
//! the output is a row of the projector's `out` for each block, in the same order.

use super::Libm;
use super::{act, bf16, dot, matvec, silu, softmax};
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{PatchEmbed, Rounding, TowerDesc, TowerMixer};

/// A layer's mixer's weights (f32 values of the checkpoint's bf16).
enum Mix {
    Attention { q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, o: Vec<f32>, q_norm: Vec<f32>, k_norm: Vec<f32> },
    Conv { inp: Vec<f32>, taps: Vec<f32>, out: Vec<f32> },
}

struct Layer {
    norm_in: Vec<f32>,
    norm_ffn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    mix: Mix,
}

/// The tower's weights by its description's roles.
pub struct RefTower {
    pub t: TowerDesc,
    patch: Vec<f32>,
    embed_norm: Vec<f32>,
    layers: Vec<Layer>,
    proj_norm: (Vec<f32>, Vec<f32>),
    proj_up: (Vec<f32>, Option<Vec<f32>>),
    proj_down: (Vec<f32>, Option<Vec<f32>>),
}

/// What `RefTower::run` gives: the rows of the image's tokens (f32 values, bf16 where the rounding is), and the patches' rows after the patch stage and
/// after each layer (a check holds each stage of an engine to the reference on the engine's own input: `RefTower::layer_at`, `project_at`).
pub struct TowerRows {
    pub out: Vec<f32>,
    pub embedded: Vec<f32>,
    pub after: Vec<Vec<f32>>,
}

impl RefTower {
    /// The tower `t` whose tensors `roles` names, read by `src` (a name to its shape and f32 values); each at the size the kind says.
    pub fn load(t: &TowerDesc, roles: &VisionRoles, src: &dyn Fn(&str) -> Option<(Vec<usize>, Vec<f32>)>) -> Result<RefTower> {
        let h = t.hidden;
        let get = |layer: Option<usize>, r: &str, size: usize| -> Result<Vec<f32>> {
            let n = roles.tensor(layer, r)?;
            let (s, x) = src(n).ok_or_else(|| Error(format!("the vision tower's {n}: not in the checkpoint")))?;
            if s.iter().product::<usize>() != size || x.len() != size {
                return err(format!("the vision tower's {n}: {s:?}, where {size} values are wanted"));
            }
            Ok(x)
        };
        let layers = t
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                let at = Some(l);
                let mix = match layer.mixer {
                    TowerMixer::Attention { heads, kv_heads, .. } => {
                        let (hd, kvw) = (h / heads, kv_heads * (h / heads));
                        Mix::Attention {
                            q: get(at, "q", h * h)?,
                            k: get(at, "k", kvw * h)?,
                            v: get(at, "v", kvw * h)?,
                            o: get(at, "o", h * h)?,
                            q_norm: get(at, "q_norm", hd)?,
                            k_norm: get(at, "k_norm", hd)?,
                        }
                    }
                    TowerMixer::GatedConv { kernel } => {
                        Mix::Conv { inp: get(at, "conv_in", 3 * h * h)?, taps: get(at, "conv", h * kernel * kernel)?, out: get(at, "conv_out", h * h)? }
                    }
                };
                Ok(Layer {
                    norm_in: get(at, "norm_in", h)?,
                    norm_ffn: get(at, "norm_ffn", h)?,
                    gate: get(at, "gate", layer.inter * h)?,
                    up: get(at, "up", layer.inter * h)?,
                    down: get(at, "down", h * layer.inter)?,
                    mix,
                })
            })
            .collect::<Result<_>>()?;
        let p = &t.projector;
        let m = h * t.patches.merge * t.patches.merge;
        let bias = |r: &str, size: usize| -> Result<Option<Vec<f32>>> {
            if p.bias {
                get(None, r, size).map(Some)
            } else {
                Ok(None)
            }
        };
        Ok(RefTower {
            t: t.clone(),
            patch: get(None, "patch", h * t.patches.dim())?,
            embed_norm: get(None, "embed_norm", h)?,
            layers,
            proj_norm: (get(None, "proj_norm", h)?, get(None, "proj_norm_bias", h)?),
            proj_up: (get(None, "proj_up", p.hidden * m)?, bias("proj_up_bias", p.hidden)?),
            proj_down: (get(None, "proj_down", p.out * p.hidden)?, bias("proj_down_bias", p.out)?),
        })
    }

    /// The image of `gh` x `gw` patches (`patches`: bf16 values [gh gw, patch dim] in its blocks' order) through the tower, rounded at `r`'s points.
    pub fn run(&self, patches: &[f32], gh: usize, gw: usize, r: Rounding) -> Result<TowerRows> {
        let t = &self.t;
        let (n, pd, mg) = (gh * gw, t.patches.dim(), t.patches.merge);
        if gh % mg != 0 || gw % mg != 0 || patches.len() != n * pd || n == 0 {
            return err(format!("an image of {gh} x {gw} patches and {} values, where the tower takes whole blocks of {mg} x {mg}", patches.len()));
        }
        let PatchEmbed::LinearRms { eps } = t.embed;
        let mut x: Vec<f32> = rows(n, |i| rms(&product(&self.patch, None, &patches[i * pd..(i + 1) * pd], r), &self.embed_norm, eps, r)).concat();
        let embedded = x.clone();
        let mut after = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            x = self.layer_at(l, &x, gh, gw, r)?;
            after.push(x.clone());
        }
        let out = self.project_at(&x, r);
        Ok(TowerRows { out, embedded, after })
    }

    /// Layer `l` on the patches' rows `x` ([gh gw, hidden], in the blocks' order), rounded at `r`'s points: its rows after it.
    pub fn layer_at(&self, l: usize, x: &[f32], gh: usize, gw: usize, r: Rounding) -> Result<Vec<f32>> {
        let (t, h) = (&self.t, self.t.hidden);
        let layer = self.layers.get(l).ok_or_else(|| Error(format!("the tower has no layer {l}")))?;
        let (kind, n) = (t.layers[l], gh * gw);
        if x.len() != n * h {
            return err(format!("{} values for {gh} x {gw} patches of {h}", x.len()));
        }
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let normed = rows(n, |i| rms(&x[i * h..(i + 1) * h], &layer.norm_in, kind.eps, r));
        let rc = places(gh, gw, t.patches.merge);
        let mixed: Vec<Vec<f32>> = match (&layer.mix, kind.mixer) {
            (Mix::Attention { q, k, v, o, q_norm, k_norm }, TowerMixer::Attention { heads, kv_heads, theta }) => {
                let (hd, group) = (h / heads, heads / kv_heads);
                // the rotary's cos and sin of each patch: a quarter of a head's channels by its row, a quarter by its column, twice over
                let q4 = hd / 4;
                let inv: Vec<f32> = (0..q4).map(|j| 1.0f32 / (theta as f32).lpowf((2 * j) as f32 / (hd / 2) as f32)).collect();
                let rot: Vec<(Vec<f32>, Vec<f32>)> = rc
                    .iter()
                    .map(|&(row, col)| {
                        let a: Vec<f32> = (0..hd / 2).map(|j| if j < q4 { row as f32 * inv[j] } else { col as f32 * inv[j - q4] }).collect();
                        (a.iter().map(|a| a.lcos()).collect(), a.iter().map(|a| a.lsin()).collect())
                    })
                    .collect();
                // each head normed by its own weight, then turned (rotate_half over the head), rounded once
                let turned = |w: &[f32], norm: &[f32], i: usize| -> Vec<f32> {
                    let (c, s) = &rot[i];
                    product(w, None, &normed[i], r)
                        .chunks(hd)
                        .flat_map(|head| {
                            let y = rms(head, norm, kind.eps, r);
                            (0..hd)
                                .map(|d| {
                                    let j = d % (hd / 2);
                                    let other = if d < hd / 2 { -y[d + hd / 2] } else { y[d - hd / 2] };
                                    rd(y[d] * c[j] + other * s[j])
                                })
                                .collect::<Vec<f32>>()
                        })
                        .collect()
                };
                let qs = rows(n, |i| turned(q, q_norm, i));
                let ks = rows(n, |i| turned(k, k_norm, i));
                let vs = rows(n, |i| product(v, None, &normed[i], r));
                let scale = (hd as f32).lpowf(-0.5);
                let att = rows(n, |i| {
                    let mut out = vec![0f32; h];
                    for hh in 0..heads {
                        let (qh, kv) = (&qs[i][hh * hd..(hh + 1) * hd], hh / group);
                        let mut s: Vec<f32> = (0..n).map(|u| dot(qh, &ks[u][kv * hd..(kv + 1) * hd]) * scale).collect();
                        if r == Rounding::F32 {
                            softmax(&mut s);
                            for (u, p) in s.iter().enumerate() {
                                for d in 0..hd {
                                    out[hh * hd + d] += p * vs[u][kv * hd + d];
                                }
                            }
                        } else {
                            let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let p: Vec<f32> = s.iter().map(|&x| (x - mx).lexp()).collect();
                            let total: f32 = p.iter().sum();
                            let mut acc = vec![0f64; hd];
                            for (u, &p) in p.iter().enumerate() {
                                let p = bf16(p) as f64;
                                for (d, a) in acc.iter_mut().enumerate() {
                                    *a += p * vs[u][kv * hd + d] as f64;
                                }
                            }
                            for (d, a) in acc.iter().enumerate() {
                                out[hh * hd + d] = bf16((*a as f32) / total);
                            }
                        }
                    }
                    out
                });
                rows(n, |i| product(o, None, &att[i], r))
            }
            (Mix::Conv { inp, taps, out }, TowerMixer::GatedConv { kernel }) => {
                // the three rows of the input product: the input gate, the output gate, the input
                let z = rows(n, |i| product(inp, None, &normed[i], r));
                let gated: Vec<Vec<f32>> = z.iter().map(|z| (0..h).map(|c| rd(z[c] * z[2 * h + c])).collect()).collect();
                let at = index(gh, gw, t.patches.merge);
                let half = (kernel / 2) as isize;
                rows(n, |i| {
                    let (row, col) = rc[i];
                    let y: Vec<f32> = (0..h)
                        .map(|c| {
                            let mut acc = 0f32;
                            for dy in 0..kernel {
                                for dx in 0..kernel {
                                    let (y, x) = (row as isize + dy as isize - half, col as isize + dx as isize - half);
                                    if y >= 0 && x >= 0 && (y as usize) < gh && (x as usize) < gw {
                                        acc += taps[(c * kernel + dy) * kernel + dx] * gated[at[y as usize * gw + x as usize]][c];
                                    }
                                }
                            }
                            rd(z[i][h + c] * rd(acc))
                        })
                        .collect();
                    product(out, None, &y, r)
                })
            }
            _ => return err(format!("the tower's layer {l}: its weights are not its mixer's")),
        };
        let x1: Vec<Vec<f32>> = (0..n).map(|i| mixed[i].iter().zip(&x[i * h..(i + 1) * h]).map(|(&m, &x)| rd(x + m)).collect()).collect();
        Ok(rows(n, |i| {
            let xn = rms(&x1[i], &layer.norm_ffn, kind.eps, r);
            let (g, u) = (product(&layer.gate, None, &xn, r), product(&layer.up, None, &xn, r));
            let m: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| rd(rd(silu(g)) * u)).collect();
            product(&layer.down, None, &m, r).iter().zip(&x1[i]).map(|(&d, &x)| rd(x + d)).collect()
        })
        .concat())
    }

    /// The projector on the patches' rows `x` ([n, hidden], n whole blocks in order): a LayerNorm, a block of patches as one row, its two products with
    /// the activation between; rounded at `r`'s points.
    pub fn project_at(&self, x: &[f32], r: Rounding) -> Vec<f32> {
        let (t, h) = (&self.t, self.t.hidden);
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let m = t.patches.merge * t.patches.merge;
        let normed: Vec<f32> = x.chunks(h).flat_map(|row| layer_norm(row, &self.proj_norm, t.projector.norm_eps, r)).collect();
        rows(x.len() / h / m, |i| {
            let row = &normed[i * m * h..(i + 1) * m * h];
            let up: Vec<f32> = product(&self.proj_up.0, self.proj_up.1.as_deref(), row, r).iter().map(|&u| rd(act(t.projector.act, u))).collect();
            product(&self.proj_down.0, self.proj_down.1.as_deref(), &up, r)
        })
        .concat()
    }
}

/// Each patch's (row, column) of an image of `gh` x `gw` patches, in its `merge` x `merge` blocks' order.
pub fn places(gh: usize, gw: usize, merge: usize) -> Vec<(usize, usize)> {
    let mut rc = Vec::with_capacity(gh * gw);
    for br in 0..gh / merge {
        for bc in 0..gw / merge {
            for ir in 0..merge {
                for ic in 0..merge {
                    rc.push((br * merge + ir, bc * merge + ic));
                }
            }
        }
    }
    rc
}

/// The place in the blocks' order of the patch at each (row, column): `places` turned round, [gh gw] by row * gw + column.
pub fn index(gh: usize, gw: usize, merge: usize) -> Vec<usize> {
    let mut at = vec![0; gh * gw];
    for (i, (r, c)) in places(gh, gw, merge).into_iter().enumerate() {
        at[r * gw + c] = i;
    }
    at
}

/// An RMS norm with a weight: the square mean in f32 (`eps` inside the root), the normed row rounded, then the weight's product rounded (`r`'s points).
fn rms(x: &[f32], w: &[f32], eps: f32, r: Rounding) -> Vec<f32> {
    let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
    let rs = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &w)| rd(w * rd(v * rs))).collect()
}

/// LayerNorm (mean and the biased variance in f32, `eps` inside the root) with its weight and bias, rounded once at `r`'s points.
fn layer_norm(x: &[f32], wb: &(Vec<f32>, Vec<f32>), eps: f32, r: Rounding) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let rs = 1.0 / (var + eps).sqrt();
    x.iter().zip(&wb.0).zip(&wb.1).map(|((&v, &w), &b)| (v - mean) * rs * w + b).map(|y| if r == Rounding::F32 { y } else { bf16(y) }).collect()
}

/// W x (each sum in f64, then f32) plus the bias where there is one (in f32), rounded once at `r`'s points.
fn product(w: &[f32], bias: Option<&[f32]>, x: &[f32], r: Rounding) -> Vec<f32> {
    let y = matvec(w, x.len(), x);
    let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
    match bias {
        Some(b) => y.iter().zip(b).map(|(&y, &b)| rd(y + b)).collect(),
        None => y.into_iter().map(rd).collect(),
    }
}

/// `f` of each of `n` rows, on the computer's cores.
fn rows<F: Fn(usize) -> Vec<f32> + Sync>(n: usize, f: F) -> Vec<Vec<f32>> {
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(n.max(1));
    let step = n.div_ceil(threads).max(1);
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); n];
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(step).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, o) in part.iter_mut().enumerate() {
                    *o = f(k * step + i);
                }
            });
        }
    });
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::runtime::kinds::{Act, ImagePositions, Patches, Projector, Splice, TowerLayer};

    /// A small tower of the kind (two convolution layers and an attention layer between them, patches of 2 x 2 pixels two frames deep) and its roles.
    pub(crate) fn tiny() -> (TowerDesc, VisionRoles) {
        use crate::runtime::names::{part, roles};
        let conv = TowerLayer { mixer: TowerMixer::GatedConv { kernel: 3 }, inter: 40, eps: 1e-5 };
        let attn = TowerLayer { mixer: TowerMixer::Attention { heads: 4, kv_heads: 2, theta: 1e6 }, inter: 40, eps: 1e-5 };
        let t = TowerDesc {
            patches: Patches { channels: 3, patch: 2, frames: 2, merge: 2 },
            hidden: 32,
            embed: PatchEmbed::LinearRms { eps: 1e-5 },
            layers: vec![conv, attn, conv],
            projector: Projector { norm_eps: 1e-6, hidden: 48, act: Act::Gelu, out: 24, bias: true },
            splice: Splice { image_token: 9, place: "<i>", positions: ImagePositions::Sequence },
        };
        let mut own = roles(part::TOWER, "t", 0, |_| true);
        own.extend(roles(part::TOWER_PROJECTOR, "p", 0, |_| true));
        let blocks = t
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                let at = format!("t.layers.{l}");
                let mut r = roles(part::TOWER_LAYER, &at, 0, |_| true);
                r.extend(roles(if matches!(layer.mixer, TowerMixer::Attention { .. }) { part::TOWER_ATTENTION } else { part::TOWER_CONV }, &at, 0, |_| true));
                r
            })
            .collect();
        (t, VisionRoles { own, blocks })
    }

    /// The size of each tensor of `tiny`'s tower, by its name.
    fn size(n: &str) -> usize {
        let (h, i, hd) = (32, 40, 8);
        match () {
            _ if n.ends_with("patchifier.weight") => h * 24,
            _ if n.ends_with("linear_1.weight") => 48 * 4 * h,
            _ if n.ends_with("linear_1.bias") => 48,
            _ if n.ends_with("linear_2.weight") => 24 * 48,
            _ if n.ends_with("linear_2.bias") => 24,
            _ if n.ends_with("w1.weight") || n.ends_with("w3.weight") || n.ends_with("w2.weight") => i * h,
            _ if n.ends_with("q_proj.weight") || n.ends_with("out_proj.weight") => h * h,
            _ if n.ends_with("k_proj.weight") || n.ends_with("v_proj.weight") => 2 * hd * h,
            _ if n.ends_with("layernorm.weight") => hd,
            _ if n.ends_with("in_proj.weight") => 3 * h * h,
            _ if n.ends_with("spatial_conv.weight") => h * 9,
            _ => h,
        }
    }

    /// `tiny`'s tower with weights drawn from `seed`.
    pub(crate) fn tiny_tower(seed: u64) -> RefTower {
        let (t, roles) = tiny();
        let mut s = seed;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let mut w = std::collections::HashMap::new();
        for (_, src) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(n) = src else { unreachable!() };
            let norm = n.contains("norm") && n.ends_with("weight");
            let vals: Vec<f32> = (0..size(n))
                .map(|_| {
                    bf16(if norm {
                        1.0 + u() * 0.2
                    } else if n.ends_with("bias") {
                        u() * 0.2
                    } else {
                        u() * 0.6
                    })
                })
                .collect();
            w.insert(n.clone(), vals);
        }
        RefTower::load(&t, &roles, &|n: &str| w.get(n).map(|x| (vec![x.len()], x.clone()))).unwrap()
    }

    /// The blocks' order and its index are each other's inverse, a block's patches together.
    #[test]
    fn places_and_their_index() {
        let rc = places(4, 6, 2);
        assert_eq!(&rc[..8], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
        let at = index(4, 6, 2);
        for (i, &(r, c)) in rc.iter().enumerate() {
            assert_eq!(at[r * 6 + c], i);
        }
    }

    /// The tower on a tiny random checkpoint: rounded at the bf16 reader's points it is within bf16's rounding of itself in f32, a layer alone on its
    /// input is the tower's own step, the projector alone its last, and other pixels are other rows.
    #[test]
    fn a_tiny_tower() {
        let t = tiny_tower(11);
        let (gh, gw) = (4, 6);
        let mut s = 5u64;
        let px: Vec<f32> = (0..gh * gw * 24)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                bf16((s >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0)
            })
            .collect();
        let a = t.run(&px, gh, gw, Rounding::Once).unwrap();
        let f = t.run(&px, gh, gw, Rounding::F32).unwrap();
        assert_eq!((a.out.len(), a.after.len()), (6 * 24, 3));
        let scale = f.out.iter().fold(0f32, |m, x| m.max(x.abs()));
        let far = a.out.iter().zip(&f.out).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        assert!(far < 3e-2 && far > 0.0, "{far}");
        assert_eq!(t.layer_at(1, &a.after[0], gh, gw, Rounding::Once).unwrap(), a.after[1]);
        assert_eq!(t.layer_at(2, &a.after[1], gh, gw, Rounding::Once).unwrap(), a.after[2]);
        assert_eq!(t.project_at(&a.after[2], Rounding::Once), a.out);
        let other: Vec<f32> = px.iter().map(|x| -x).collect();
        assert_ne!(t.run(&other, gh, gw, Rounding::F32).unwrap().out, f.out);
    }

    /// The convolution reads a patch's neighbours in the grid, not in the blocks' order: a tower whose first layer's taps are the centre alone gives a
    /// patch's row from its own pixels, and with the tap to the right alone, from the patch on its right (zeros past the image's edge).
    #[test]
    fn the_convolution_is_over_the_grid() {
        let mut t = tiny_tower(3);
        let (gh, gw, h) = (2, 4, 32);
        let x: Vec<f32> = (0..gh * gw * h).map(|i| bf16(((i * 7 + 3) % 23) as f32 / 23.0 - 0.4)).collect();
        let set = |t: &mut RefTower, tap: usize| {
            let Mix::Conv { taps, .. } = &mut t.layers[0].mix else { unreachable!() };
            taps.iter_mut().enumerate().for_each(|(i, w)| *w = if i % 9 == tap { 1.0 } else { 0.0 });
        };
        // (the centre alone: a patch's output is of its own row, so two images that differ in another patch agree at this one)
        set(&mut t, 4);
        let a = t.layer_at(0, &x, gh, gw, Rounding::F32).unwrap();
        let mut y = x.clone();
        // (another row, not its negative: a gate times its input is the same for a row and its negative)
        y[..h].reverse();
        let b = t.layer_at(0, &y, gh, gw, Rounding::F32).unwrap();
        assert_ne!(a[..h], b[..h]);
        assert_eq!(a[h..], b[h..]);
        // (the tap to the right alone: patch (0, 1), second in the blocks' order, reads (0, 2), fifth; patch (0, 0)'s change reaches no one)
        set(&mut t, 5);
        let a = t.layer_at(0, &x, gh, gw, Rounding::F32).unwrap();
        let mut y = x.clone();
        y[4 * h..5 * h].reverse();
        let b = t.layer_at(0, &y, gh, gw, Rounding::F32).unwrap();
        let differ: Vec<usize> = (0..gh * gw).filter(|&i| a[i * h..(i + 1) * h] != b[i * h..(i + 1) * h]).collect();
        // (the changed patch itself, through the residual, and its left neighbour, through the tap)
        assert_eq!(differ, [1, 4]);
    }
}
