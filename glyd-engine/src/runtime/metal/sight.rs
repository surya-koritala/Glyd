//! The pictures of the model's sequences on the Metal backend: each read by the vision tower (`tower`) when a pass first reaches its rows, its rows for the text
//! written over its tokens' embedding rows, or added before the layers their sets go to; and the positions a sequence with pictures turns its rows by
//! (`vision::laid`): one token's row, column and time where the text's rotary has three (M-RoPE).
use super::gpu::{Buf, Gpu, Pass};
use super::tower::Tower;
use crate::ffi::{err, Error, Result};
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::Described;
use crate::runtime::kinds::{Body, ImagePositions, Mixer, Residual, Rope};
use crate::vision::{Image, Prep};
use std::path::Path;
use std::sync::Arc;

/// A model's eyes: its tower on the GPU, how a picture is read, and where its rows go.
pub struct Sight {
    pub tower: Tower,
    pub prep: Prep,
    /// The rows turn by three positions a token (`kinds::Rope::mrope`); else by their places, as text.
    turned: bool,
    /// The layers a tower's sets of rows are added before, the pictures' tokens' embeddings zero; None: the one set is written over the embeddings.
    before: Option<Vec<usize>>,
    hidden: usize,
}

/// The pictures of one sequence.
#[derive(Default)]
pub struct Pictures {
    seen: Vec<Seen>,
    /// The positions its rows turn by, [context, 3] of i32: a row's time, row and column.
    pub turns: Option<Buf>,
}

/// A picture of a sequence: the runs of the prompt its rows go to (each its first position and its length), and its rows once the tower has read it.
struct Seen {
    runs: Vec<(usize, usize)>,
    img: Arc<Image>,
    rows: Option<Buf>,
}

/// What a pass writes of the pictures: a picture's rows, all of them of how many values, from which value on, to which value of the residual, how many.
pub struct Laid<'a> {
    rows: &'a Buf,
    held: usize,
    from: usize,
    to: usize,
    len: usize,
}

/// Every rotary of the text's attentions.
fn ropes(d: &Described) -> Vec<&Rope> {
    d.desc
        .blocks
        .iter()
        .filter_map(|b| match &b.body {
            Body::Mixer(Mixer::Attention(a)) => a.rope.as_ref(),
            Body::Mixer(Mixer::Mla(m)) => m.rope.as_ref(),
            _ => None,
        })
        .collect()
}

/// Whether the pictures of the model `d` are ones the backend reads: its tower's parts (`towers::runs`), its rows' positions, and the layers they go before;
/// whether its rows turn by three positions, and those layers. None: a model with no tower.
#[allow(clippy::type_complexity)]
pub fn takes(d: &Described) -> Result<Option<(bool, Option<Vec<usize>>)>> {
    let (turned, before, out) = match (&d.tower, &d.desc.vision) {
        (Some(t), _) => {
            super::towers::runs(&super::towers::parts(t))?;
            let turned = match t.splice.positions {
                ImagePositions::Sequence | ImagePositions::Lines => false,
                ImagePositions::Canvas | ImagePositions::Rows | ImagePositions::Grid => true,
                ImagePositions::Pages { .. } => return err("a Mac's GPU does not read this model's pictures yet: they are pages, whose rows turn by a place in a page"),
            };
            (turned, t.set_layers(), t.projector.out())
        }
        (None, Some(v)) => {
            super::towers::runs(&super::towers::vit_parts(v))?;
            (true, (!v.deep.is_empty()).then(|| (0..v.sets()).collect()), v.out)
        }
        (None, None) => return Ok(None),
    };
    if out != d.desc.hidden {
        return err(format!("a vision tower whose rows are {out} wide, where the text's are {}", d.desc.hidden));
    }
    let ropes = ropes(d);
    if turned && (ropes.is_empty() || ropes.iter().any(|r| r.mrope.is_none())) {
        return err("a Mac's GPU does not read this model's pictures yet: their rows turn by three positions, and a rotary of its text has one");
    }
    // (rows added before a later layer: the residual is then one row a token)
    let plain = |b: &crate::runtime::kinds::Block| !matches!(b.residual, Residual::Streams(_) | Residual::GatedStreams(_) | Residual::DepthMix(_));
    if before.as_ref().is_some_and(|l| l.iter().any(|&l| l > 0)) && !(d.desc.embed.streams <= 1 && d.desc.blocks.iter().all(plain)) {
        return err("a Mac's GPU does not read this model's pictures yet: their rows go in before later layers of a residual of several rows");
    }
    Ok(Some((turned, before)))
}

impl Sight {
    /// The eyes of the model `d` in `dir`, whose tensors `src` gives by name; None where it has no tower.
    pub fn open(gpu: &Gpu, dir: &Path, c: &ModelConfig, d: &Described, src: super::tower::Tensors) -> Result<Option<Sight>> {
        let Some((turned, before)) = c.has_vision().then(|| takes(d)).transpose()?.flatten() else { return Ok(None) };
        let roles = d.vision.as_ref().ok_or_else(|| Error("a vision tower with no names of its tensors".into()))?;
        let most = Some(crate::dynamic::images::MAX_PIXELS.get().copied().unwrap_or(1 << 20));
        let (tower, prep) = match (&d.tower, &d.desc.vision) {
            (Some(t), _) => (Tower::of_stages(gpu, t, roles, src)?, Prep::load_stages(dir, t, most)?),
            (None, Some(v)) => (Tower::of_vit(gpu, v, roles, src)?, Prep::load(dir, v, most)?),
            (None, None) => return Ok(None),
        };
        Ok(Some(Sight { tower, prep, turned, before, hidden: d.desc.hidden }))
    }

    /// Eyes made of parts at hand (a check's).
    #[cfg(test)]
    pub fn of(tower: Tower, prep: Prep, d: &Described) -> Result<Sight> {
        let (turned, before) = takes(d)?.ok_or_else(|| Error("a model with no tower".into()))?;
        Ok(Sight { tower, prep, turned, before, hidden: d.desc.hidden })
    }

    /// The pictures `images` of the sequence that begins with `prompt`, of up to `ctx` positions.
    pub fn sequence(&self, gpu: &Gpu, prompt: &[u32], images: &[Arc<Image>], ctx: usize) -> Result<Pictures> {
        if images.is_empty() {
            return Ok(Pictures::default());
        }
        if images.iter().any(|i| i.clip.is_some()) {
            return err("a Mac's GPU does not read this model's clips: it has no audio tower there");
        }
        let laid = crate::vision::laid(&self.prep, self.turned, None, prompt, images)?;
        let turns = match self.turned {
            false => None,
            true => {
                let own = |p: usize| laid.pos.get(p).copied().unwrap_or([laid.next + p.saturating_sub(laid.pos.len()) as i32; 3]);
                Some(gpu.upload(&(0..ctx).flat_map(own).collect::<Vec<i32>>())?)
            }
        };
        let seen = images.iter().zip(laid.runs).map(|(img, runs)| Seen { runs, img: img.clone(), rows: None }).collect();
        Ok(Pictures { seen, turns })
    }

    /// Every picture of `p` that the positions `start..end` reach read by the tower, where it is not yet; those whose last row is before `start` let go.
    pub fn read(&self, gpu: &Gpu, p: &mut Pictures, start: usize, end: usize) -> Result<()> {
        for s in &mut p.seen {
            if s.rows.is_none() && s.runs.iter().any(|&(at, len)| start.max(at) < end.min(at + len)) {
                let t0 = std::time::Instant::now();
                let rows = self.tower.run(gpu, &s.img)?;
                if rows.len() != self.tower.sets() * s.img.tokens() * self.hidden {
                    return err(format!("the vision tower made {} rows for a picture of {} tokens", rows.len() / self.hidden.max(1), s.img.tokens()));
                }
                let rows: Vec<f32> = rows.iter().map(|&v| f32::from_bits((v as u32) << 16)).collect();
                s.rows = Some(gpu.upload(&rows)?);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                eprintln!("an image of {} x {} patches, {} tokens: the vision tower {ms:.0} ms", s.img.gh, s.img.gw, s.img.tokens());
            }
            if s.runs.last().is_none_or(|&(at, len)| at + len <= start) {
                s.rows = None;
            }
        }
        Ok(())
    }

    /// The layers the rows go before, a set each; the first alone, over the embeddings, where None.
    pub fn sets(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let one = self.before.is_none().then_some((0, 0));
        one.into_iter().chain(self.before.iter().flatten().copied().enumerate())
    }

    /// Whether the first set stands for the embeddings before their norm (else after it: `kinds::Splice::after_norm`, and a tower of several sets).
    pub fn over_embeddings(&self) -> bool {
        self.before.is_none()
    }

    /// Set `set`'s rows of the positions `start..start + n` of a sequence with the pictures `p`, whose first row is `row0` of the pass.
    pub fn laid<'a>(&self, p: &'a Pictures, set: usize, start: usize, n: usize, row0: usize) -> Result<Vec<Laid<'a>>> {
        let (mut out, d) = (Vec::new(), self.hidden);
        for s in &p.seen {
            let (tokens, mut off) = (s.img.tokens(), 0);
            for &(at, len) in &s.runs {
                let (lo, hi) = (start.max(at), (start + n).min(at + len));
                if lo < hi {
                    let rows = s.rows.as_ref().ok_or_else(|| Error("a picture's rows before it is read".into()))?;
                    let from = (set * tokens + off + lo - at) * d;
                    out.push(Laid { rows, held: self.tower.sets() * tokens * d, from, to: (row0 + lo - start) * d, len: (hi - lo) * d });
                }
                off += len;
            }
        }
        Ok(out)
    }
}

impl Laid<'_> {
    /// Written to the residual x of `values` values, or (`plus`) added to it.
    pub fn launch(&self, p: &mut Pass, x: &Buf, values: usize, plus: bool) -> Result<()> {
        p.part(self.rows, (self.held, self.from), x, (values, self.to), 1, self.len, plus)
    }
}
