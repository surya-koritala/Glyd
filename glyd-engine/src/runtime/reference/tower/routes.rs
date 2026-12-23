//! The way into the text of a page of tiles (`kinds::Routes`: Granite Docling's connector and density router, transformers'
//! `GraniteDoclingConnector` and `GraniteDoclingDensityRouter`) on the CPU, written for clarity, its rounding points a bf16 reader's as the tower's.

use super::super::{act, bf16, softmax, Libm};
use super::{layer_norm, product, rows, RefTower, Wb};
use crate::ffi::{err, Error, Result};
use crate::runtime::kinds::{sincos_rows, Act, PageRouter, PatchEmbed, Rounding, RouteTap, Routes};

/// A tap's merger of one route: the LayerNorm of a block's row, its two products.
struct Merger {
    norm: Wb,
    up: Wb,
    down: Wb,
}

/// One route's own weights: the patches a block's side, its product, its taps' mergers.
struct Path {
    block: usize,
    up: Vec<f32>,
    taps: Vec<Merger>,
}

/// The connector's weights (`kinds::Routes`' roles) and the router's.
pub struct RouteWeights {
    last: Wb,
    norm_in: Wb,
    mid: Wb,
    down: Vec<f32>,
    out: Wb,
    coarse: Path,
    fine: Option<Path>,
    pub router: Option<RouterWeights>,
}

/// The router's weights (`kinds::PageRouter`).
pub struct RouterWeights {
    kind: PageRouter,
    eps: f32,
    att: Wb,
    norm: Wb,
    up: Wb,
    down: Wb,
}

/// How a weight is read: a role and its size to its values.
pub type Get<'a> = &'a dyn Fn(&str, usize) -> Result<Vec<f32>>;

impl RouterWeights {
    /// The router `kind` over rows of `hidden`, its LayerNorm's eps `eps`, its tensors read by `get`.
    pub fn load(kind: PageRouter, eps: f32, hidden: usize, get: Get) -> Result<RouterWeights> {
        let wb = |r: &str, out: usize, inp: usize| -> Result<Wb> { Ok((get(&format!("router.{r}"), out * inp)?, get(&format!("router.{r}_bias"), out)?)) };
        Ok(RouterWeights {
            kind,
            eps,
            att: wb("att", 1, hidden)?,
            norm: wb("norm", hidden, 1)?,
            up: wb("up", kind.hidden, hidden)?,
            down: wb("down", 1, kind.hidden)?,
        })
    }

    /// A tile's row for the router: its patches' rows `x` ([patches, hidden], after the tower's last norm) weighed by the softmax of their scores.
    pub fn pool(&self, x: &[f32], r: Rounding) -> Vec<f32> {
        let rd = |v: f32| if r == Rounding::F32 { v } else { bf16(v) };
        let h = self.att.0.len();
        let mut w: Vec<f32> = x.chunks(h).map(|row| product(&self.att.0, Some(&self.att.1), row, r)[0]).collect();
        softmax(&mut w);
        let mut sum = vec![0f32; h];
        for (row, &w) in x.chunks(h).zip(&w) {
            let w = rd(w);
            sum.iter_mut().zip(row).for_each(|(s, &v)| *s += rd(v * w));
        }
        sum.into_iter().map(rd).collect()
    }

    /// The page's score of its tiles' rows (`pool`, in the tiles' order): the sigmoid of what the router makes of their mean.
    pub fn score(&self, tiles: &[Vec<f32>], r: Rounding) -> f32 {
        let rd = |v: f32| if r == Rounding::F32 { v } else { bf16(v) };
        let mut mean = vec![0f32; self.att.0.len()];
        for t in tiles {
            mean.iter_mut().zip(t).for_each(|(m, &v)| *m = rd(*m + v));
        }
        let mean: Vec<f32> = mean.iter().map(|&m| rd(m / tiles.len().max(1) as f32)).collect();
        let up = product(&self.up.0, Some(&self.up.1), &layer_norm(&mean, &self.norm, self.eps, r), r);
        let y = product(&self.down.0, Some(&self.down.1), &up.iter().map(|&u| rd(act(Act::Gelu, u))).collect::<Vec<_>>(), r)[0];
        rd((1.0 / (1.0 + (-y as f64).lexp())) as f32)
    }

    /// Whether a page of `score` takes the fine route: at least the threshold, a value of the scores' own type.
    pub fn fine(&self, score: f32) -> bool {
        score >= bf16(self.kind.threshold as f32)
    }
}

impl RouteWeights {
    pub(super) fn load(g: &Routes, hidden: usize, get: Get) -> Result<RouteWeights> {
        let wb = |r: &str, out: usize, inp: usize| -> Result<Wb> { Ok((get(r, out * inp)?, get(&format!("{r}_bias"), out)?)) };
        let path = |name: &str, block: usize| -> Result<Path> {
            let wide = hidden * block * block;
            let taps = (0..g.taps.len()).map(|k| {
                let of = |r: &str, out: usize, inp: usize| wb(&format!("{name}.{k}.{r}"), out, inp);
                Ok(Merger { norm: of("norm", wide, 1)?, up: of("up", g.out, wide)?, down: of("down", g.out, g.out)? })
            });
            Ok(Path { block, up: get(&format!("{name}.up"), g.out * wide)?, taps: taps.collect::<Result<_>>()? })
        };
        Ok(RouteWeights {
            last: wb("proj_norm", hidden, 1)?,
            norm_in: wb("route_in", hidden, 1)?,
            mid: wb("route_mid", g.out, 1)?,
            down: get("route_down", g.out * g.out)?,
            out: wb("route_out", g.out, 1)?,
            coarse: path("coarse", g.block)?,
            fine: g.fine.map(|b| path("fine", b)).transpose()?,
            router: g.router.map(|k| RouterWeights::load(k, g.eps, hidden, get)).transpose()?,
        })
    }
}

/// The blocks of `block` x `block` patches of tiles of `side` x `side`, each its patches' rows (`x`: [tiles side side, hidden], a tile in row order) side by
/// side in the block's row order: a row a block, a tile's in row order, a tile after a tile.
fn blocks(x: &[f32], hidden: usize, side: usize, block: usize) -> Vec<Vec<f32>> {
    let per = side / block;
    (0..x.len() / (hidden * block * block))
        .map(|i| {
            let (tile, r, c) = (i / (per * per), i / per % per, i % per);
            let row = |j: usize| (tile * side * side + (r * block + j / block) * side + c * block + j % block) * hidden;
            (0..block * block).flat_map(|j| x[row(j)..row(j) + hidden].iter().copied()).collect()
        })
        .collect()
}

impl RefTower {
    fn routes(&self) -> Result<(&Routes, &RouteWeights)> {
        match (self.t.projector.routes(), &self.routes) {
            (Some(g), Some(w)) => Ok((g, w)),
            _ => err("the tower has no connector of routes"),
        }
    }

    fn path(&self, fine: bool) -> Result<&Path> {
        let (_, w) = self.routes()?;
        match fine {
            false => Ok(&w.coarse),
            true => w.fine.as_ref().ok_or_else(|| Error("the tower has no fine route".into())),
        }
    }

    /// The patches a side of a tile.
    fn tile_side(&self) -> usize {
        match self.t.embed {
            PatchEmbed::BiasPositions { side } => side,
            _ => 1,
        }
    }

    /// The tower's last norm of the patches' rows `x` as its last layer leaves them.
    pub fn last_at(&self, x: &[f32], r: Rounding) -> Result<Vec<f32>> {
        let (g, w) = self.routes()?;
        Ok(x.chunks(self.t.hidden).flat_map(|row| layer_norm(row, &w.last, g.norm_eps, r)).collect())
    }

    /// The main set's rows by a route, of the patches' rows `x` after the tower's last norm (`last_at`), before the text's scale: [tokens, out].
    pub fn main_at(&self, x: &[f32], fine: bool, r: Rounding) -> Result<Vec<f32>> {
        let rd = |v: f32| if r == Rounding::F32 { v } else { bf16(v) };
        let ((g, w), p, side) = (self.routes()?, self.path(fine)?, self.tile_side());
        let normed: Vec<f32> = x.chunks(self.t.hidden).flat_map(|row| layer_norm(row, &w.norm_in, g.eps, r)).collect();
        let (cells, places) = (blocks(&normed, self.t.hidden, side, p.block), sincos_rows(side / p.block, g.out));
        Ok(rows(cells.len(), |i| {
            let at = i % (places.len() / g.out) * g.out;
            let placed: Vec<f32> = product(&p.up, None, &cells[i], r).iter().zip(&places[at..at + g.out]).map(|(&v, &s)| rd(v + rd(s))).collect();
            let mid: Vec<f32> = layer_norm(&placed, &w.mid, g.eps, r).iter().map(|&u| rd(act(Act::Gelu, u))).collect();
            layer_norm(&product(&w.down, None, &mid, r), &w.out, g.eps, r)
        })
        .concat())
    }

    /// Tap `k`'s set's rows by a route, of the patches' rows `x` as the tap's layer leaves them: [tokens, out].
    pub fn tap_at(&self, k: usize, x: &[f32], fine: bool, r: Rounding) -> Result<Vec<f32>> {
        let rd = |v: f32| if r == Rounding::F32 { v } else { bf16(v) };
        let ((g, _), p) = (self.routes()?, self.path(fine)?);
        let m = p.taps.get(k).ok_or_else(|| Error(format!("the tower has no tap {k}")))?;
        let cells = blocks(x, self.t.hidden, self.tile_side(), p.block);
        Ok(rows(cells.len(), |i| {
            let up = product(&m.up.0, Some(&m.up.1), &layer_norm(&cells[i], &m.norm, g.eps, r), r);
            product(&m.down.0, Some(&m.down.1), &up.iter().map(|&u| rd(act(Act::Gelu, u))).collect::<Vec<_>>(), r)
        })
        .concat())
    }

    /// The router's score of a page whose patches' rows after the tower's last norm are `x`, and whether it takes the fine route; None with no router.
    pub fn route_at(&self, x: &[f32], r: Rounding) -> Result<Option<(f32, bool)>> {
        let ((_, w), tile) = (self.routes()?, self.tile_side() * self.tile_side() * self.t.hidden);
        Ok(w.router.as_ref().map(|g| {
            let s = g.score(&x.chunks(tile).map(|t| g.pool(t, r)).collect::<Vec<_>>(), r);
            (s, g.fine(s))
        }))
    }

    /// The page's sets of rows by the route `fine` (None: the router's, or the coarse one), of the patches' rows after each layer (`after`): the main one
    /// times the text's scale, then each tap's.
    pub fn routed(&self, after: &[Vec<f32>], embedded: &[f32], fine: Option<bool>, r: Rounding) -> Result<Vec<f32>> {
        let rd = |v: f32| if r == Rounding::F32 { v } else { bf16(v) };
        let (g, _) = self.routes()?;
        let of = |n: usize| if n == 0 { embedded } else { &after[n - 1] };
        let last = self.last_at(of(after.len()), r)?;
        let fine = match fine {
            Some(f) => f,
            None => self.route_at(&last, r)?.is_some_and(|(_, fine)| fine),
        };
        let mut out: Vec<f32> = self.main_at(&last, fine, r)?.into_iter().map(|v| rd(v * g.scale)).collect();
        for (k, &RouteTap { after, .. }) in g.taps.iter().enumerate() {
            out.extend(self.tap_at(k, of(after), fine, r)?);
        }
        Ok(out)
    }
}
