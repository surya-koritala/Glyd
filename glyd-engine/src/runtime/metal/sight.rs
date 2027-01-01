//! The pictures of the model's sequences on the Metal backend: each read by the vision tower (`tower`) when a pass first reaches its rows, its rows for the text
//! written over its tokens' embedding rows, or added before the layers their sets go to; and the positions a sequence with pictures turns its rows by
//! (`vision::laid`): one token's row, column and time where the text's rotary has three (M-RoPE).
use super::gpu::{Buf, Gpu, Pass};
use super::tower::Tower;
use super::towers::{way, Way};
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::Described;
use crate::vision::{Image, Prep};
use std::path::Path;
use std::sync::Arc;

/// A model's eyes: its tower on the GPU, how a picture is read, and where its rows go.
pub struct Sight {
    pub tower: Tower,
    pub prep: Prep,
    way: Way,
    /// The blocks its sets of rows go before, by `way.before`'s layers.
    blocks: Vec<usize>,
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

impl Sight {
    /// The eyes of the model `d` in `dir`, whose tensors `src` gives by name; None where it has no tower.
    pub fn open(gpu: &Gpu, dir: &Path, d: &Described, src: super::tower::Tensors) -> Result<Option<Sight>> {
        let Some(way) = way(d)? else { return Ok(None) };
        let roles = d.vision.as_ref().ok_or_else(|| Error("a vision tower with no names of its tensors".into()))?;
        let most = Some(crate::dynamic::images::MAX_PIXELS.get().copied().unwrap_or(1 << 20));
        let (tower, prep) = match (&d.tower, &d.desc.vision) {
            (Some(t), _) => (Tower::of_stages(gpu, t, roles, src)?, Prep::load_stages(dir, t, most)?),
            (None, Some(v)) => (Tower::of_vit(gpu, v, roles, src)?, Prep::load(dir, v, most)?),
            (None, None) => return Ok(None),
        };
        Self::of(tower, prep, way, d).map(Some)
    }

    /// Eyes made of parts at hand.
    pub fn of(tower: Tower, prep: Prep, way: Way, d: &Described) -> Result<Sight> {
        let blocks = match way.before.as_deref() {
            None | Some([0]) => vec![0],
            Some(at) => {
                let of = super::model::block_layers(d)?;
                let first =
                    |l: &usize| of.iter().position(|b| b == l).ok_or_else(|| Error(format!("a picture's rows before layer {l}, which the text does not have")));
                at.iter().map(first).collect::<Result<_>>()?
            }
        };
        if tower.sets() != blocks.len() {
            return err(format!("a tower of {} sets of rows for {} layers", tower.sets(), blocks.len()));
        }
        Ok(Sight { tower, prep, way, blocks, hidden: d.desc.hidden })
    }

    /// Where a prompt's pictures lie, for the names of its blocks (no picture is a page here: `towers::way`).
    pub fn places(&self) -> crate::vision::Places {
        crate::vision::Places { prep: self.prep.clone(), heard: None, by_all: false }
    }

    /// The pictures `images` of the sequence that begins with `prompt`, of up to `ctx` positions.
    pub fn sequence(&self, gpu: &Gpu, prompt: &[u32], images: &[Arc<Image>], ctx: usize) -> Result<Pictures> {
        if images.is_empty() {
            return Ok(Pictures::default());
        }
        if images.iter().any(|i| i.clip.is_some()) {
            return err("a Mac's GPU does not read this model's clips: it has no audio tower there");
        }
        let laid = crate::vision::laid(&self.prep, self.way.turned, None, prompt, images)?;
        let turns = match self.way.turned {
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

    /// The block each set of rows goes before, and the width of a row.
    #[cfg(test)]
    pub fn blocks(&self) -> &[usize] {
        &self.blocks
    }

    #[cfg(test)]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The sets of rows that go before block `block`, past the first set, which is written at the embedding.
    pub fn before(&self, block: usize) -> impl Iterator<Item = usize> + '_ {
        self.blocks.iter().enumerate().skip(1).filter(move |s| *s.1 == block).map(|s| s.0)
    }

    /// Whether the first set stands in the embeddings' place before their norm; else after it.
    pub fn over_embeddings(&self) -> bool {
        self.way.before.is_none()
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
