//! The executor's input stage of images, for a description with a vision tower (`runtime::kinds::VisionDesc`; src/vision.rs, whatever the family): each
//! sequence's images (`set`) run through the tower when a pass first reads their rows, the tower's rows written over their tokens' embedding rows in X
//! (`Dyn::stage_images`), and every row of the sequence turned by its M-RoPE position (`vision::positions`, transformers' `get_rope_index`): text from position p
//! takes (p, p, p), an image's tokens (p, p + row, p + column), the text after it p + the larger of the image's rows and columns (or Ling 3's, about the
//! image's own position: `kinds::VisionDesc::centred`), the rows past the prompt going on from its last position. A pass's rows' positions are given to the kernels that turn rows by their position (the attention's preparation, the
//! mean-pooled indexer's queries and pools: `Dyn::rope3`): [rows, 6] i32, a row's (t, h, w) and its pool's first token's (the pool's key turns by it), each
//! rotary angle taking its row of the plain table from the position its section turns by (`kinds::Rope::mrope_axis`): the release's engine's own rows
//! (`vision::rope_rows`, which it wrote into per-sequence tables), bit for bit. A tower of stages (`kinds::TowerDesc`, src/tower.rs) whose rows take their
//! places in the sequence (`kinds::ImagePositions::Sequence`, LFM3-VL's) is staged the same way and turns no row otherwise than the text's own; one whose
//! rows take canvas positions (`kinds::ImagePositions::Canvas`, MiniCPM-V 4.7's) turns its rows by them (`vision::canvas_positions`), each image's rows
//! written over the runs of its crops' tokens in order, the marks between them the text's. A Qwen-VL tower with deepstack mergers (`VisionDesc::deep`,
//! North's) gives its rows in sets, as Granite Vision's window projectors and Granite Docling's connector do (`Deep`): the image's tokens' embeddings zero, the merger's set added before
//! the first layer and each merger's before the layer its set says (`Op::Deep`). A model with an audio tower beside its vision tower (`kinds::AudioDesc`,
//! Muse Spark's: src/audio.rs) reads clips the same way: a clip is a media item of the sequence (`vision::Image::clip`), its place a run of the audio
//! token, its rows the audio tower's, at their places in the sequence.

use super::{Dyn, ModelDesc, Op, Part, Slot};
use crate::dev::{copy_h2d_async, Buf};
use crate::ffi::{err, Error, Result};
use crate::vision::walk::Walk;
use crate::vision::{Image, Prep, Tower};
use std::collections::HashMap;
use std::sync::Arc;

/// The most rotary angles the kernels' map takes (its sections' limits, 16 bits each: kernels/attn.cu `mrope_ax`).
const MOST_ANGLES: usize = 0xffff / 3;

/// The images of a model with a vision tower: the tower (on the stage that stages the rows: a model's first, where it is split across GPUs; the stages after it
/// turn their rows by the same positions), how images are read, the M-RoPE map, each sequence's positions and images, and the pass's rows' positions.
pub struct Images {
    pub tower: Option<AnyTower>,
    pub prep: Prep,
    /// The rows turn by M-RoPE positions (the Qwen-VL tower's); else each by its place in the sequence, as with no image.
    mrope: bool,
    /// The sections of the rotary for the kernels (`mrope_axes`): the position (0 t, 1 h, 2 w) each angle turns by.
    axes: u64,
    /// The images are pages (`kinds::ImagePositions::Pages`): the token before each and the number a rotary folds the page by; a row's positions are then
    /// its sequence's walk's (`vision::walk`).
    paged: Option<(u32, usize)>,
    /// The mean-pooled indexer's pools' tokens (1: no such indexer): a pool's key turns by its first token's position.
    block: usize,
    /// The pass's rows' positions and their pools' first tokens' ([rows, 6] i32), and the rows it holds.
    rpos: Buf,
    rows: usize,
    /// GPU bytes the tower takes for an image of the most pixels (kept free beside the sequences' memory; none where the stage has no tower).
    pub reserve: usize,
    /// Each sequence's (by slot): its prompt's positions and the position after them, and its images not yet read whole: the row each begins at, the image, and
    /// its rows once the tower has run (bf16 [tokens, out]).
    seqs: HashMap<usize, SeqImages>,
    /// The images of the next reply that is not the scheduler's (`conv::Gen::see`, `Dyn::reply`).
    pub next: Vec<Arc<Image>>,
    /// A check's: every row turned at its own position, the M-RoPE positions off (`Dyn::plain_positions`).
    plain: std::cell::Cell<bool>,
    /// The rows a tower adds before layers of the text model (`kinds::TowerDesc::set_layers`, `Op::Deep`): None where an image's rows are
    /// written over its tokens' embeddings.
    pub(super) deep: Option<Deep>,
    /// The audio tower of a model that reads clips too, where this engine runs it: None where the model reads images alone.
    pub audio: Option<Audio>,
}

/// A model's audio tower (`kinds::AudioDesc`) on the stage that stages the rows (None on a stage after it), and how its clips are read.
pub struct Audio {
    pub tower: Option<crate::audio::AudioTower>,
    pub hearing: crate::audio::Hearing,
    /// GPU bytes the tower takes for a clip of the most samples (`audio::bytes`; none where the stage has no tower).
    pub reserve: usize,
}

/// A pass's rows of the images' sets (deepstack): `rows` bf16 [sets, cap, hidden], set k's row for each row of the pass; `flags` i32 [cap], a row of
/// the pass marked where it is an image's token (zero otherwise: every set's operation leaves the row, and the last clears the marks it met).
pub(super) struct Deep {
    pub(super) sets: usize,
    pub(super) cap: usize,
    pub(super) rows: Buf,
    pub(super) flags: Buf,
    pub(super) k: crate::kt::tw_deep,
}

struct SeqImages {
    pos: Vec<[i32; 3]>,
    next: i32,
    /// The walk of a sequence of pages (`Images::paged`).
    walk: Option<Walk>,
    images: Vec<Seen>,
}

/// An image of a sequence: the runs of the prompt its rows are written over (each its first row and its length; one run, or one a crop of an image of
/// slices: its rows in order are the runs' in order), the image, and its rows once the tower has run (bf16 [tokens, out]).
struct Seen {
    runs: Vec<(usize, usize)>,
    img: Arc<Image>,
    rows: Option<Vec<u16>>,
}

impl Seen {
    /// The row after its last run's last.
    fn end(&self) -> usize {
        self.runs.last().map_or(0, |&(at, len)| at + len)
    }
}

/// A model's vision tower on the GPU: the Qwen-VL vision transformer (`kinds::VisionDesc`), or a tower of stages (`kinds::TowerDesc`).
pub enum AnyTower {
    Vit(Tower),
    Stages(crate::tower::Stages),
}

impl AnyTower {
    /// The image's rows for the text: bf16 [tokens, the text's width], its blocks in order.
    pub fn run(&self, dev: &crate::dev::Dev, kern: &crate::kern::Kern, img: &Image) -> Result<Vec<u16>> {
        match self {
            AnyTower::Vit(t) => t.run(dev, kern, img),
            AnyTower::Stages(t) => t.run(dev, kern, img),
        }
    }
}

/// The most pixels an image is resized to (the processor's top lowered: `--image-pixels`, 1,048,576 by default: up to 1,024 tokens an image of the release's tower),
/// set before a model is loaded.
pub static MAX_PIXELS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// The map's bit under its top one: two runs, a row's place within its page for the angles below the low 16 bits and its page for those from there on
/// (kernels/attn.cu `mrope_ax`; `vision::walk`).
const PAGED: u64 = 1 << 62;

/// The map's top bit: the sections alternate (`kinds::Rope::alternate`, Ling 3's), its low 16 bits then the angles that turn by a row or a column.
const ALTERNATE: u64 = 1 << 63;

/// The M-RoPE map of the text's rotary for the kernels (its sections' limits, 16 bits each, or `ALTERNATE`'s), for a model whose images' tokens
/// take three positions: every attention's rotary the same M-RoPE of at most `MOST_ANGLES` angles, the executor's tables of as many; else refused
/// in words. Positions about the image's own (`kinds::VisionDesc::centred`) are below 0 near a prompt's start, which the latent attention's rotary
/// alone turns by (kernels/mla.cu `mla_rope`): any other beside them is refused.
fn mrope_axes(k: &crate::runtime::describe::Described, d: &ModelDesc, label: &str) -> Result<u64> {
    let ropes: Vec<&crate::runtime::kinds::Rope> = k
        .desc
        .blocks
        .iter()
        .filter_map(|b| match &b.body {
            crate::runtime::kinds::Body::Mixer(crate::runtime::kinds::Mixer::Attention(a)) => a.rope.as_ref(),
            // (a latent attention's rope part, Hy4's: its queries' and shared key's rotary, and its indexer's, which turn by the same table)
            crate::runtime::kinds::Body::Mixer(crate::runtime::kinds::Mixer::Mla(m)) => m.rope.as_ref(),
            _ => None,
        })
        .collect();
    let rope = ropes.first().copied().ok_or_else(|| Error(format!("{label}: a vision tower and no attention whose rotary turns its tokens")))?;
    let pairs = rope.freqs;
    if ropes.iter().any(|r| *r != rope) || rope.mrope.is_none() || pairs > MOST_ANGLES || d.ropes.iter().any(|r| r.pairs != pairs) {
        return err(format!("{label}: a vision tower with rotaries of {ropes:?}: the executor's images take one M-RoPE of at most {MOST_ANGLES} angles"));
    }
    let latent = |b: &crate::runtime::kinds::Block| !matches!(&b.body, crate::runtime::kinds::Body::Mixer(crate::runtime::kinds::Mixer::Attention(_)));
    if k.desc.vision.as_ref().is_some_and(|v| v.centred) && !k.desc.blocks.iter().all(latent) {
        return err(format!("{label}: a vision tower whose tokens' positions are about the image's own beside an attention that is not a latent one"));
    }
    let map = sections_map(rope);
    debug_assert!((0..pairs).all(|i| rope.mrope_axis(i) == mrope_ax(map, i)));
    Ok(map)
}

/// The map of a rotary of a place within a page and a page (`kinds::PageAxis`), and the number the page is folded by, for a model whose images are pages:
/// every attention DASH's, of one rotary and one page axis; else refused in words.
fn page_axes(k: &crate::runtime::describe::Described, d: &ModelDesc, label: &str) -> Result<(u64, usize)> {
    use crate::runtime::kinds::{Body, IndexForm, Mixer};
    let attns = k.desc.blocks.iter().filter_map(|b| if let Body::Mixer(Mixer::Attention(a)) = &b.body { Some(a) } else { None });
    let axes: Vec<_> = attns
        .map(|a| match (&a.rope, a.indexer.as_ref().map(|ix| &ix.form)) {
            (Some(r), Some(IndexForm::Dash(x))) => Some((r.freqs, r.dim / 2, x.pages)),
            _ => None,
        })
        .collect();
    match axes.first().copied().flatten() {
        Some(one @ (turned, pairs, pages))
            if axes.iter().all(|x| *x == Some(one)) && pairs <= 0xffff && d.ropes.iter().all(|r| r.pairs == pairs) && turned + pages.pairs == pairs =>
        {
            Ok((PAGED | turned as u64, pages.modulo))
        }
        _ => err(format!("{label}: images that are pages beside attentions that are not all DASH's of one rotary with a page's axis")),
    }
}

/// The map of `rope`'s sections (`mrope_axes`): the limits that give each angle's position as `kinds::Rope::mrope_axis` does.
fn sections_map(rope: &crate::runtime::kinds::Rope) -> u64 {
    let [_, h, w] = rope.mrope.unwrap_or_default();
    match rope.alternate {
        true => ALTERNATE | ((h + w) as u64).min(0xffff),
        false => (3 * h as u64).min(0xffff) | ((3 * w as u64).min(0xffff) << 16),
    }
}

/// The position angle `k` turns by under the map `mrope_axes` makes (kernels/attn.cu `mrope_ax`, the kernels' reading of it).
fn mrope_ax(map: u64, k: usize) -> usize {
    if map & ALTERNATE != 0 {
        return if (k as u64) < (map & 0xffff) { 1 + k % 2 } else { 0 };
    }
    match k % 3 {
        1 if (k as u64) < (map & 0xffff) => 1,
        2 if (k as u64) < ((map >> 16) & 0xffff) => 2,
        _ => 0,
    }
}

impl Images {
    /// The images of the model in `dir` (`m`: its config.json, parsed once) whose executor's description is `d` (its rotary tables and operations), for passes of up
    /// to `rows` rows, its tower on `dev` where `tower` (the stage that stages the image rows): None where its description has no vision tower. A tower this engine
    /// cannot run, or a model whose rows the M-RoPE map does not reach, is refused in words.
    pub fn open(
        dir: &std::path::Path,
        m: &crate::runtime::config::ModelConfig,
        d: &ModelDesc,
        rows: usize,
        dev: &crate::dev::Dev,
        tower: bool,
    ) -> Result<Option<Images>> {
        // (a config.json that names no tower: nothing more read)
        if !m.has_vision() {
            return Ok(None);
        }
        let (k, label) = crate::runtime::describe::describe_dir_of(dir, m)?;
        // (a vision part with keys the description does not know: the text model alone, its images refused with the keys named)
        if let Some(why) = &k.blind {
            eprintln!("images: off ({why}): text is served, a request with an image is refused");
            super::rows::set_media_off(format!(" ({why})"));
        }
        let Some(mut v) = Images::open_images(dir, &k, &label, d, rows, dev, tower)? else { return Ok(None) };
        // (an audio tower beside it, Muse Spark's: its clips read too; one this engine cannot run, or whose settings it does not read, leaves the model
        // reading images alone, the reason said)
        if let Some((a, roles)) = k.audio.as_ref() {
            let opened = match v.mrope || v.deep.is_some() {
                true => err("clips are read where the images' rows are written over their tokens at their places in the sequence"),
                false => Images::open_audio(dir, a, roles, d, dev, tower),
            };
            match opened.map_err(|e| e.context(&label)) {
                Ok(au) => {
                    // (the towers run one at a time: the room of the larger)
                    v.reserve = v.reserve.max(au.reserve);
                    v.audio = Some(au);
                }
                Err(e) => eprintln!("audio is off: {}", e.msg),
            }
        }
        Ok(Some(v))
    }

    /// The audio tower `a` (its tensors `roles`) of the model in `dir`, on `dev` where `tower` (the stage that stages the rows), and how its clips are
    /// read (`audio::Hearing`). A tower whose rows are not the text's width, or whose kernels the engine does not have, is refused in words.
    fn open_audio(
        dir: &std::path::Path,
        a: &crate::runtime::kinds::AudioDesc,
        roles: &crate::runtime::describe::VisionRoles,
        d: &ModelDesc,
        dev: &crate::dev::Dev,
        tower: bool,
    ) -> Result<Audio> {
        if a.out != d.hidden {
            return err(format!("an audio tower whose rows are {} wide, where the text's are {}", a.out, d.hidden));
        }
        crate::audio::takes(a)?;
        let hearing = crate::audio::Hearing::load(dir, a)?;
        let (tower, reserve) = match tower {
            true => (Some(crate::audio::AudioTower::open(dir, a, roles, dev)?), crate::audio::bytes(a, hearing.most_samples())),
            false => (None, 0),
        };
        Ok(Audio { tower, hearing, reserve })
    }

    /// The images of the model in `dir` described as `k` (`label`): `open`'s, its audio tower apart.
    fn open_images(
        dir: &std::path::Path,
        k: &crate::runtime::describe::Described,
        label: &str,
        d: &ModelDesc,
        rows: usize,
        dev: &crate::dev::Dev,
        tower: bool,
    ) -> Result<Option<Images>> {
        let (k, label) = (k, label.to_string());
        let most = Some(MAX_PIXELS.get().copied().unwrap_or(1 << 20));
        // (a tower of stages: its rows at their places in the sequence, no row turned otherwise than the text's; or at canvas positions of the text's
        // M-RoPE, MiniCPM-V 4.7's)
        if let (Some(t), Some(roles)) = (k.tower.as_ref(), k.vision.as_ref()) {
            let paged = match t.splice.positions {
                crate::runtime::kinds::ImagePositions::Pages { marker } => Some((marker, page_axes(k, d, &label)?)),
                _ => None,
            };
            let (mrope, axes) = match t.splice.positions {
                crate::runtime::kinds::ImagePositions::Pages { .. } => (true, paged.map_or(0, |(_, (axes, _))| axes)),
                crate::runtime::kinds::ImagePositions::Sequence | crate::runtime::kinds::ImagePositions::Lines => (false, 0),
                crate::runtime::kinds::ImagePositions::Canvas | crate::runtime::kinds::ImagePositions::Rows | crate::runtime::kinds::ImagePositions::Grid => {
                    (true, mrope_axes(k, d, &label)?)
                }
            };
            if t.projector.out() != d.hidden {
                return err(format!("{label}: a vision tower whose rows are {} wide, where the text's are {}", t.projector.out(), d.hidden));
            }
            crate::tower::takes(t).map_err(|e| e.context(&label))?;
            let prep = Prep::load_stages(dir, t, most)?;
            // (deepstack: every set's operation is among this stage's, so the model is whole on this GPU; its rows' room)
            let deep = match t.set_layers() {
                None => None,
                // (rows that go in before the text's first layer alone, after its embedding's norm: a later stage has none to add)
                Some(at) if !tower && at.iter().all(|&l| l == 0) => None,
                Some(at) => {
                    let ops = d.layers.iter().flatten().filter(|op| matches!(op, Op::Deep { .. })).count();
                    if ops != at.len() || !tower {
                        return err(format!(
                            "{label}: its images' rows are added before {} layers of the text model, of which this GPU's part of the model has {ops}: images are read where the model is whole on one GPU",
                            at.len()
                        ));
                    }
                    let cap = rows.max(1);
                    Some(Deep { sets: at.len(), cap, rows: Buf::zeroed(at.len() * cap * d.hidden * 2)?, flags: Buf::zeroed(cap * 4)?, k: dev.typed()? })
                }
            };
            let tower =
                if tower { Some(AnyTower::Stages(crate::tower::Stages::open(dir, t, roles, &k.shapes, dev).map_err(|e| e.context(&label))?)) } else { None };
            let reserve = if tower.is_some() { crate::tower::Stages::bytes(t, prep.max_pixels / (t.patches.patch * t.patches.patch)) } else { 0 };
            let rows = if mrope { rows.max(1) } else { 1 };
            return Ok(Some(Images {
                audio: None,
                deep,
                tower,
                prep,
                mrope,
                axes,
                paged: paged.map(|(marker, (_, modulo))| (marker, modulo)),
                block: 1,
                rpos: Buf::zeroed(rows * 24)?,
                rows,
                reserve,
                seqs: HashMap::new(),
                next: Vec::new(),
                plain: std::cell::Cell::new(false),
            }));
        }
        let (Some(v), Some(roles)) = (k.desc.vision.as_ref(), k.vision.as_ref()) else { return Ok(None) };
        let axes = mrope_axes(k, d, &label)?;
        let blocks: Vec<usize> = d.layers.iter().flatten().filter_map(|op| if let Op::IdxMean { block, .. } = op { Some(*block) } else { None }).collect();
        if blocks.windows(2).any(|w| w[0] != w[1]) {
            return err(format!("{label}: indexers of pools of {blocks:?} tokens"));
        }
        let prep = Prep::load(dir, v, most)?;
        // (deepstack mergers, North's: the merger's set and each merger's added before the text's layers, every set's operation among this stage's)
        let deep = match v.deep.is_empty() {
            true => None,
            false => {
                let ops = d.layers.iter().flatten().filter(|op| matches!(op, Op::Deep { .. })).count();
                if ops != v.sets() || !tower {
                    return err(format!(
                        "{label}: its images' rows are added before {} layers of the text model, of which this GPU's part of the model has {ops}: images are read where the model is whole on one GPU",
                        v.sets()
                    ));
                }
                let cap = rows.max(1);
                Some(Deep { sets: v.sets(), cap, rows: Buf::zeroed(v.sets() * cap * d.hidden * 2)?, flags: Buf::zeroed(cap * 4)?, k: dev.typed()? })
            }
        };
        let tower = if tower { Some(AnyTower::Vit(Tower::open(dir, v, roles, dev).map_err(|e| e.context(&label))?)) } else { None };
        let reserve = if tower.is_some() { Tower::bytes(v, prep.max_pixels / (v.patch * v.patch)) } else { 0 };
        Ok(Some(Images {
            tower,
            prep,
            mrope: true,
            axes,
            paged: None,
            block: blocks.first().copied().unwrap_or(1),
            rpos: Buf::zeroed(rows.max(1) * 24)?,
            rows: rows.max(1),
            reserve,
            seqs: HashMap::new(),
            next: Vec::new(),
            plain: std::cell::Cell::new(false),
            deep,
            audio: None,
        }))
    }

    /// The sequence in `slot` begins with `prompt`, whose images are `images` in order (each one's place in it as many image tokens as its rows): its rows'
    /// positions, its images read when a pass reaches their rows. No image: its rows at their own positions.
    pub fn set(&mut self, slot: usize, prompt: &[u32], images: &[Arc<Image>]) -> Result<()> {
        if images.is_empty() {
            self.seqs.remove(&slot);
            return Ok(());
        }
        let t = self.prep.image_token;
        let heard = self.audio.as_ref().map(|a| a.hearing.token);
        let clips = images.iter().filter(|i| i.clip.is_some()).count();
        if clips > 0 && (heard.is_none() || self.mrope || self.deep.is_some()) {
            return err("this model reads no audio (its description has no audio tower this engine runs)");
        }
        let grids: Vec<(usize, usize)> = images.iter().filter(|i| i.clip.is_none()).map(|i| i.grid()).collect();
        // (the image token's places, an image's or a crop's of an image of slices, and the audio token's, a clip's; each as long as its rows)
        let wanted: Vec<(usize, u32)> =
            images.iter().flat_map(|i| i.runs().into_iter().map(|n| (n, if i.clip.is_some() { heard.unwrap_or(t) } else { t }))).collect();
        let found = crate::vision::places_of(prompt, |x| x == t || Some(x) == heard, &wanted);
        if found.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>() != wanted {
            return err(format!(
                "{} images and clips of {:?} tokens and places of {:?} tokens for them in the prompt",
                images.len(),
                wanted.iter().map(|w| w.0).collect::<Vec<_>>(),
                found.iter().map(|r| r.1).collect::<Vec<_>>()
            ));
        }
        let found: Vec<(usize, usize)> = found.into_iter().map(|r| (r.0, r.1)).collect();
        let walk = self.paged.map(|(marker, modulo)| Walk::new(prompt, t, marker, modulo)).transpose()?;
        let (pos, next) = match (self.mrope && walk.is_none(), &self.prep.slices) {
            (true, Some((s, _))) => {
                let crops: Vec<(usize, usize)> = images.iter().flat_map(|i| i.slices.as_ref().map(|g| g.crops.clone()).unwrap_or_default()).collect();
                let (pos, next) = crate::vision::canvas_positions(prompt, t, s, &crops)?;
                (pos.into_iter().map(|p| p.map(|x| x as i32)).collect(), next as i32)
            }
            (true, None) => crate::vision::positions(prompt, t, &grids, self.prep.centred)?,
            (false, _) => (Vec::new(), 0),
        };
        let mut runs = found.into_iter();
        let images = images.iter().map(|img| Seen { runs: runs.by_ref().take(img.runs().len()).collect(), img: img.clone(), rows: None }).collect();
        self.seqs.insert(slot, SeqImages { pos, next, walk, images });
        Ok(())
    }

    /// `tokens` of the sequence in `slot` about to run from position `at` on: a sequence of pages reads them, each marker the reply writes turning its page.
    pub(super) fn told(&mut self, slot: usize, at: usize, tokens: &[u32]) -> Result<()> {
        match self.seqs.get_mut(&slot).and_then(|s| s.walk.as_mut()) {
            Some(w) => w.told(at, tokens),
            None => Ok(()),
        }
    }

    /// Whether the images are pages: a row's positions then follow from its token, which is told before the pass that runs it (`Images::told`).
    pub(super) fn reads_pages(&self) -> bool {
        self.paged.is_some()
    }

    /// The route of a page whose rows a router picks the tokens of (`tower::Stages::look`), before its place in the prompt is made; any other image is
    /// left as it is.
    pub(super) fn look(&self, dev: &crate::dev::Dev, kern: &crate::kern::Kern, img: &Image) -> Result<()> {
        match &self.tower {
            Some(AnyTower::Stages(t)) => t.look(dev, kern, img),
            _ => Ok(()),
        }
    }

    /// The images' rows are written over their tokens' embedding rows alone: no position of their own turns a row, and none goes in after a later layer.
    pub(super) fn in_place(&self) -> bool {
        !self.mrope && self.deep.is_none()
    }

    /// The sequence in `slot` gone: its images forgotten.
    pub fn forget(&mut self, slot: usize) {
        self.seqs.remove(&slot);
    }

    /// The position (t, h, w) row `p` of the sequence in `slot` turns by.
    fn at(&self, slot: usize, p: usize) -> [i32; 3] {
        match self.seqs.get(&slot) {
            Some(s) if p < s.pos.len() => s.pos[p],
            Some(s) => [s.next + (p - s.pos.len()) as i32; 3],
            None => [p as i32; 3],
        }
    }
}

/// A check's: the keys of one layer that turn by their positions (`Dyn::turned_rows`).
#[cfg(feature = "dev")]
pub struct Turned {
    pub what: String,
    /// A row's channels, a head's among them, and the first turned channel of a head.
    pub width: usize,
    pub head: usize,
    pub at: usize,
    /// The channels the rotary's frequencies are made over, the pairs turned, and whether a pair is two channels side by side (else `span` / 2 apart).
    pub span: usize,
    pub pairs: usize,
    pub interleaved: bool,
    pub theta: f64,
    /// The tokens a row covers.
    pub covers: usize,
    /// The rows, bf16.
    pub rows: Vec<u16>,
}

impl Dyn {
    /// The pass's rows' positions for the kernels (`Images`), each row (sequence, position) in the pass's order (a negative position: a padding row, none), queued
    /// on the stream before the pass's work. Nothing where the model reads no images.
    pub(super) fn rope_write(&self, rows: &[(usize, i64)]) -> Result<()> {
        let Some(v) = self.vis.as_ref().filter(|v| v.mrope) else { return Ok(()) };
        if rows.len() > v.rows {
            return err(format!("a pass of {} rows, where the images' positions hold {}", rows.len(), v.rows));
        }
        let mut w: Vec<i32> = Vec::with_capacity(rows.len() * 6);
        for &(slot, p) in rows {
            if p < 0 {
                w.extend([0; 6]);
                continue;
            }
            let p = p as usize;
            if v.paged.is_some() {
                let row = match v.seqs.get(&slot).and_then(|s| s.walk.as_ref()) {
                    Some(k) => k.row(p).ok_or_else(|| Error(format!("a row at {p} of a sequence of pages whose token was not told")))?,
                    None => Walk::text(p),
                };
                w.extend(row);
                continue;
            }
            let (own, first) = (v.at(slot, p), v.at(slot, p - p % v.block));
            w.extend(own.iter().chain(&first));
        }
        // SAFETY: the buffer holds `v.rows` rows of 6 (checked above); the pageable vector is copied before the call returns, and the copy is ordered before the
        // pass's work on the stream (and after the passes before it, which read the buffer).
        unsafe { copy_h2d_async(v.rpos.ptr, w.as_ptr() as *const _, w.len() * 4, self.dev.stream) }
    }

    /// `tokens` of the sequence in `slot` about to run from position `at` on (`Images::told`; its rings are written so far, whether or not the pass comes to its end).
    pub(super) fn pages_told(&mut self, slot: usize, at: usize, tokens: &[u32]) -> Result<()> {
        self.written.to(slot, at + tokens.len());
        self.vis.as_mut().map_or(Ok(()), |v| v.told(slot, at, tokens))
    }

    /// The rotary positions the kernels of part `p` read for the operation running now (the rows of the sequence it runs on in a pass of several), and the angles'
    /// map: (0, 0) where the model reads no images or the part is not the model's (a draft's rows turn by their own positions).
    pub(super) fn rope3(&self, p: &Part) -> (u64, u64) {
        match &self.vis {
            Some(v) if v.mrope && std::ptr::eq(p, &self.big) && !v.plain.get() => (v.rpos.ptr + self.rows_before(12), v.axes),
            _ => (0, 0),
        }
    }

    /// A check's: the keys the selected sequence's first `n` positions left that turn by their positions, each layer's in order: an attention's keys ([n, kv
    /// heads, head], its pairs (i, i + span / 2) of i < `pairs` turned), a mean-pooled indexer's pools' keys ([n / block, dim], the first 2 `pairs` channels
    /// turned) and a latent attention's rows ([n, latent + shared key part], the shared key part's interleaved pairs turned). The sequence's own rooms (a
    /// paged engine's pools are not read here).
    #[cfg(feature = "dev")]
    pub fn turned_rows(&self, n: usize) -> Result<Vec<Turned>> {
        if self.paged.is_some() {
            return err("turned_rows: a paged engine's keys are in its pools");
        }
        let mut out = Vec::new();
        for (l, op) in self.big.d.layers.iter().enumerate() {
            for op in op {
                let (what, ring, width, head, at, span, pairs, theta, covers) = match op {
                    Op::Attn(a) => match a.rope {
                        Some(r) => (format!("layer {l}'s attention keys"), a.ring, a.nk * a.d, a.d, 0, r.span, r.pairs, self.big.d.ropes[r.table].theta, 1),
                        None => continue,
                    },
                    Op::Mla(a) => match a.rot {
                        Some(r) => {
                            let w = a.kv_rank + a.rope;
                            (format!("layer {l}'s shared key part"), a.ring, w, w, a.kv_rank, a.rope, a.rope / 2, self.big.d.ropes[r.table].theta, 1)
                        }
                        None => continue,
                    },
                    Op::IdxMean { dim, block, rope, pools, .. } => {
                        let r = &self.big.d.ropes[*rope];
                        (format!("layer {l}'s indexer pools"), *pools, *dim, *dim, 0, 2 * r.pairs, r.pairs, r.theta, *block)
                    }
                    _ => continue,
                };
                let rows = n / covers;
                if rows > self.ring_cap[ring] {
                    return err(format!("{rows} rows of a ring of {}", self.ring_cap[ring]));
                }
                let mut v = vec![0u16; rows * width];
                // SAFETY: the ring's first `rows` rows (a room of its own: row p at p), read after the stream is synchronized.
                unsafe { crate::dev::copy_d2h_async(v.as_mut_ptr() as *mut _, self.cache(ring).0, v.len() * 2, self.dev.stream)? };
                self.dev.sync()?;
                out.push(Turned { what, width, head, at, span, pairs, interleaved: matches!(op, Op::Mla(_)), theta, covers, rows: v });
            }
        }
        Ok(out)
    }

    /// A check's: every row of the model's passes turned at its own position (true), the M-RoPE positions off; the step graph captured again with it.
    #[cfg(feature = "dev")]
    pub fn plain_positions(&mut self, on: bool) {
        if let Some(v) = &self.vis {
            v.plain.set(on);
        }
        if self.graph.is_some() {
            let _ = self.capture_graph();
        }
    }

    /// The rows of the images among a pass's prompt rows written over their tokens' embedding rows in X: `spans` each a sequence's rows of the pass (its slot, its
    /// first row in the pass, its first position, its rows). An image's rows are made by the tower the first time a pass reaches them, and let go once the pass
    /// that reads its last row is queued.
    pub(super) fn stage_images(&mut self, spans: &[(usize, usize, usize, usize)]) -> Result<()> {
        let Some(v) = self.vis.as_mut() else { return Ok(()) };
        let (dev, kern, s) = (&self.dev, &self.kern, self.dev.stream);
        let hid = self.big.d.hidden;
        let x = self.big.slot(Slot::X);
        // (deepstack: the pass's rows marked where they are an image's tokens, each set's rows for them beside)
        let sets = v.deep.as_ref().map_or(1, |d| d.sets);
        let mut marks: Vec<i32> = Vec::new();
        for &(slot, row0, start, n) in spans {
            let Some(seq) = v.seqs.get_mut(&slot) else { continue };
            for seen in seq.images.iter_mut() {
                let Seen { runs, img, rows } = seen;
                if !runs.iter().any(|&(at, len)| start.max(at) < (start + n).min(at + len)) {
                    continue;
                }
                if let (None, Some(c)) = (rows.as_ref(), img.clip.as_ref()) {
                    // (a clip: the audio tower's rows, at their places in the sequence)
                    let t0 = std::time::Instant::now();
                    let tower = v.audio.as_ref().and_then(|a| a.tower.as_ref()).ok_or_else(|| Error("a clip's rows on a stage with no audio tower".into()))?;
                    let r = tower.run_seen(dev, kern, &c.samples, None)?;
                    if r.len() != c.tokens * hid {
                        return err(format!("the audio tower made {} rows of {hid} for a clip of {} tokens", r.len() / hid, c.tokens));
                    }
                    eprintln!("a clip of {:.1} s, {} tokens: the audio tower {:.0} ms", c.seconds, c.tokens, t0.elapsed().as_secs_f64() * 1e3);
                    *rows = Some(r);
                }
                if rows.is_none() {
                    // (a page's, made and timed as its route was picked: `Images::look`)
                    let kept = img.page.as_ref().and_then(|p| p.kept());
                    let (made, t0) = (kept.is_none(), std::time::Instant::now());
                    let r = match kept {
                        Some(r) => r,
                        None => v.tower.as_ref().ok_or_else(|| Error("an image's rows on a stage with no vision tower".into()))?.run(dev, kern, img)?,
                    };
                    if r.len() != sets * img.tokens() * hid {
                        return err(format!("the vision tower made {} rows of {hid} for an image of {} tokens in {sets} sets", r.len() / hid, img.tokens()));
                    }
                    if made {
                        eprintln!(
                            "an image of {} x {} patches, {} tokens: the vision tower {:.0} ms",
                            img.gh,
                            img.gw,
                            img.tokens(),
                            t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    *rows = Some(r);
                }
                let r = rows.as_ref().expect("made above");
                // (each run of the image's place this pass reaches: its rows from the image's row `off`, the runs' rows in order)
                let mut off = 0;
                for &(at, len) in runs.iter() {
                    let (lo, hi) = (start.max(at), (start + n).min(at + len));
                    let from_row = off + lo.saturating_sub(at);
                    off += len;
                    if lo >= hi {
                        continue;
                    }
                    let (first, bytes) = (row0 + lo - start, (hi - lo) * hid * 2);
                    if let Some(dp) = v.deep.as_ref() {
                        if first + (hi - lo) > dp.cap {
                            return err(format!("a pass's rows to {}, where the images' rows hold {}", first + hi - lo, dp.cap));
                        }
                        // SAFETY: X holds the pass's rows and the sets' room `cap` rows a set (checked above); the image's rows lo..hi of set k are
                        // its rows from_row.. of that set; the pageable rows are copied before each call returns, ordered after the embedding's rows
                        // on the stream and before the pass's work.
                        unsafe {
                            // (the image's tokens' embeddings are zero: every set is added to them)
                            crate::dev::memset_async(x + (first * hid * 2) as u64, 0, bytes, s)?;
                            for k in 0..sets {
                                let from = r[(k * img.tokens() + from_row) * hid..].as_ptr();
                                copy_h2d_async(dp.rows.ptr + ((k * dp.cap + first) * hid * 2) as u64, from as *const _, bytes, s)?;
                            }
                        }
                        if marks.len() < first + (hi - lo) {
                            marks.resize(first + (hi - lo), 0);
                        }
                        marks[first..first + (hi - lo)].fill(1);
                        continue;
                    }
                    // SAFETY: X holds the pass's rows (row0 + n at most, a chunk's); the image's rows lo..hi are its rows from_row..; the pageable
                    // rows are copied before the call returns, ordered after the embedding's rows on the stream.
                    unsafe {
                        copy_h2d_async(x + (first * hid * 2) as u64, r[from_row * hid..].as_ptr() as *const _, bytes, s)?;
                    }
                }
            }
            // (an image whose last row this pass reads: its rows not wanted again)
            seq.images.retain(|seen| seen.end() > start + n);
        }
        if let (Some(dp), false) = (v.deep.as_ref(), marks.is_empty()) {
            // SAFETY: the marks are within the room's `cap` rows (checked as each was set); the pageable vector is copied before the call returns,
            // ordered before the pass's work. The rows past them keep their zero.
            unsafe { copy_h2d_async(dp.flags.ptr, marks.as_ptr() as *const _, marks.len() * 4, s)? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels' map of the M-RoPE's sections gives every angle the position `kinds::Rope::mrope_axis` gives it, past 32 angles too: North's heads of
    /// 128 (64 angles, sections 24, 20 and 20) and Qwen3.8-Flash-Next's 32 angles (sections 11, 11 and 10); and Ling 3's, which alternate (8, 12 and 12).
    #[test]
    fn the_sections_map_gives_each_angle_its_position() {
        for (pairs, sections, alternate) in [(64usize, [24usize, 20, 20], false), (32, [11, 11, 10], false), (32, [8, 12, 12], true)] {
            let rope = crate::runtime::kinds::Rope { mrope: Some(sections), alternate, ..crate::runtime::kinds::Rope::plain(10_000.0, 2 * pairs) };
            let map = sections_map(&rope);
            assert!((0..pairs).all(|i| rope.mrope_axis(i) == mrope_ax(map, i)), "{sections:?}");
            // (each section's angles: as many as it says)
            assert_eq!([0, 1, 2].map(|x| (0..pairs).filter(|&i| mrope_ax(map, i) == x).count()), sections, "{sections:?}");
        }
    }
}
