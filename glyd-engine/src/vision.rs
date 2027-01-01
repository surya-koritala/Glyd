//! Images for a model whose description has a vision tower (`runtime::kinds::VisionDesc`, the Qwen-VL vision transformer: Qwen3.8-Flash-Next's, North's): the processor's
//! preprocessing (transformers' Qwen2VLImageProcessor as the checkpoint's preprocessor_config.json sets it) and the tower on the GPU, our own implementation of
//! their math. An image (PNG or JPEG, from a data: URL or http(s)) is decoded to RGB (src/pixels.rs: PIL's pixels), resized so that each side is a multiple of a
//! block of patches and its pixels within the bounds (bicubic, antialiased, a pass a side in 8-bit steps, as torchvision resizes uint8 images), normalized
//! ((x - 127.5) / 127.5) and cut into patches, a block of merge x merge of them in order (each patch as many frames deep as the tower's patches are: the same
//! pixels again). The tower (`Tower`, by the description): the patches' product (the 3D convolution) and bias, the learned position table resampled (bilinear,
//! corners aligned) to the image's grid; its blocks of LayerNorm, attention (a 2D rotary of the patch's row and column, over every patch of the image) and an
//! MLP; the merger (LayerNorm, a block's patches as one row, two products with a GELU between) into one row of the text's width a block: the image's tokens in
//! the text (kernels/vision.cu beside the engine's dense products); with deepstack mergers (North's), each one's rows besides, from the rows after a block of
//! its own (a block's patches as one row, its LayerNorm, two products). In the text the image's tokens take M-RoPE positions (`positions`). The CPU reference of the
//! tower is src/runtime/reference/vision.rs. The preprocessing of the towers of stages (`kinds::TowerDesc`, src/tower.rs) is here too: the whole image in
//! blocks (LFM3-VL's), tiles (Granite Vision's: `TileGrid`), a thumbnail and slices (MiniCPM-V 4.7's: `SliceGrid`, its places in the text with their
//! marks, its canvas positions `canvas_positions`).

use crate::dev::{copy_h2d_async, memset_async, Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::kern::{Kern, RowKern, Rows};
use crate::launch;
use crate::mapped::Mapping;
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{Act, VisionDesc};
use glyd_gpu::json::{self, Value};
use glyd_gpu::safetensors::Checkpoint;
use std::collections::HashMap;
use std::net::{IpAddr, ToSocketAddrs};
use std::path::Path;
use std::sync::{Arc, OnceLock};

mod crops;
mod navit;
mod pages;
mod views;
pub(crate) mod walk;
pub use crops::{CropCut, CropPlan};
pub use navit::{NavitCut, Words};
pub use pages::{nearest_grid, Dense, Marks, Page, PageCut};

/// The widest head the tower's attention kernel takes (kernels/vision.cu VHD: a head's channels padded to it).
const MAX_HEAD: usize = 80;
/// Bytes an image's file may be (its pixels: `pixels::MAX_PIXELS`).
const MAX_BYTES: usize = 64 << 20;

/// What the operator lets an image URL fetch (`--allowed-media-domains`, `--media-allow-private-urls`, `--image-fetch-timeout`, `--max-image-fetch-size`) and how
/// many images a prompt may carry (`--limit-mm-per-prompt`): the safe side where nothing is set (any public host, no address of this computer or its network,
/// 30 s, 64 MiB, 16 images).
#[derive(Clone, Debug, PartialEq)]
pub struct Media {
    /// The hosts an image URL may name, lower case (vLLM's `--allowed-media-domains`); empty: any public host.
    pub domains: Vec<String>,
    /// Hosts on this computer or its network are fetched too (llama.cpp's `--media-allow-private-urls`).
    pub allow_private: bool,
    pub timeout: std::time::Duration,
    pub max_bytes: usize,
    /// The most images a prompt may carry (vLLM's `--limit-mm-per-prompt`).
    pub per_prompt: usize,
    /// The most clips of audio a prompt may carry (`--limit-mm-per-prompt '{"audio": N}'`).
    pub per_prompt_audio: usize,
    /// The most bytes the server's decoding of media holds at once (`--media-memory`; src/server/media.rs); None: its default.
    pub memory: Option<usize>,
}

impl Default for Media {
    fn default() -> Media {
        Media {
            domains: Vec::new(),
            allow_private: false,
            timeout: std::time::Duration::from_secs(30),
            max_bytes: MAX_BYTES,
            per_prompt: 16,
            per_prompt_audio: 16,
            memory: None,
        }
    }
}

static MEDIA: OnceLock<Media> = OnceLock::new();

/// The operator's media settings for this process (`Media`): set once, at the start.
pub fn set_media(m: Media) {
    let _ = MEDIA.set(m);
}

/// This process's media settings: the operator's, else the defaults.
pub fn media() -> Media {
    MEDIA.get().cloned().unwrap_or_default()
}

/// A prompt's images within the operator's cap (`Media::per_prompt`), else refused in vLLM's words.
pub fn within(images: usize, m: &Media) -> Result<()> {
    if images > m.per_prompt {
        return err(format!("At most {} image(s) may be provided in one prompt.", m.per_prompt));
    }
    Ok(())
}

/// A prompt's clips within the operator's cap (`Media::per_prompt_audio`), else refused in vLLM's words.
pub fn within_clips(clips: usize, m: &Media) -> Result<()> {
    if clips > m.per_prompt_audio {
        return err(format!("At most {} audio(s) may be provided in one prompt.", m.per_prompt_audio));
    }
    Ok(())
}

/// How images are read (preprocessor_config.json's bounds, `--image-pixels` lowering the top) and the text's image token; set by a server whose model has a vision tower.
pub static PREP: OnceLock<Prep> = OnceLock::new();

#[derive(Clone, Debug)]
pub struct Prep {
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// The token an image's places in the text are (`<|image_pad|>`), one a row of the tower's output.
    pub image_token: u32,
    /// A patch's side in pixels, the patches a block's side, the frames a patch is deep (the tower's: `VisionDesc`).
    pub patch: usize,
    pub merge: usize,
    pub frames: usize,
    /// The text an image part of a chat is written as before the template runs: the image token between its markers (`tools::IMAGE_PLACE`, Qwen's; a
    /// tower of stages says its own, `kinds::Splice::place`).
    pub place: &'static str,
    /// The image read as tiles (`kinds::Tiles`, a tower of tiles') and the rows a side a tile gives the text; None: the whole image resized.
    pub tiles: Option<(crate::runtime::kinds::Tiles, usize)>,
    /// The image read as a thumbnail and slices (`kinds::Slices`, a tower of slices'), and the tokens of its number in the prompt where the
    /// processor writes one; None: as `tiles` says.
    pub slices: Option<(crate::runtime::kinds::Slices, Option<Numbered>)>,
    /// The image sized by its count of tokens (`TokenCut`: Muse Spark's processor); None: as `tiles` and `slices` say, else by `min_pixels` and
    /// `max_pixels`.
    pub tokens: Option<TokenCut>,
    /// Each row of the image's blocks ends with a token of its own (`kinds::Merger`'s line ends, Hy4's): an image of rows x columns blocks is rows x
    /// (columns + 1) tokens.
    pub newline: bool,
    /// The image read as Pixtral's processor reads it (`PixCut`, a tower whose splice is `kinds::ImagePositions::Lines`); None: as the fields above say.
    pub pixtral: Option<PixCut>,
    /// The image sized by its count of patches (`GridCut`, a tower whose patch stage is `kinds::PatchEmbed::LinearCropTable`); None: as the fields
    /// above say.
    pub grid: Option<GridCut>,
    /// The image sized by GLM-5.3's processor (`GlmCut`, a tower whose patch stage is `kinds::PatchEmbed::LinearBias`); None: as the fields above say.
    pub glm: Option<GlmCut>,
    /// A mean and a deviation a channel, of an image sized by `min_pixels` and `max_pixels` (Ling 3's processor and dots3.note's: the image resized as Pillow does, x / 255
    /// as an f32, then (x - mean) / deviation in f32); None: torchvision's resize, 0.5 and 0.5.
    pub norm: Option<([f32; 3], [f32; 3])>,
    /// The tokens' positions are about the image's own (`kinds::VisionDesc::centred`).
    pub centred: bool,
    /// The image read as a page of tiles (`PageCut`, a tower whose way into the text is `kinds::Routes`); None: as the fields above say.
    pub pages: Option<PageCut>,
    /// Cosmos3-Edge's processor's (`kinds::Patches::channel_last`), of an image sized by `min_pixels` and `max_pixels`: one with a side under a block is
    /// first taken as grown to it (`grown`), and a patch's pixels are each its channels in turn.
    pub channel_last: bool,
    /// Inkling 2's processor's: the image as it is, not resized, padded on the right and the bottom to whole blocks (`Prep::image_padded`), a
    /// transparent one laid on gray squares first; one whose blocks are past `max_pixels` is shrunk to them. False: as the fields above say.
    pub padded: bool,
    /// Kimi-K3's processor's (`NavitCut`: the image at its own size within bounds, padded with black, its size written before it in the prompt); None: as
    /// the fields above say.
    pub navit: Option<NavitCut>,
    /// MiniMax-M3.1's processor's mean and deviation a channel, of an image sized by `min_pixels` and `max_pixels` and resized as torchvision does: both times
    /// 255 (the processor's rescale and normalization fused), each value (x - mean) / deviation in f32. None: as `norm` says.
    pub fused: Option<([f32; 3], [f32; 3])>,
    /// The image read as crops and an overview (`CropCut`, a tower of `kinds::Crops`); None: as the fields above say.
    pub crops: Option<CropCut>,
    /// The image read as crops and an overview laid out as lines (`ViewCut`, a tower of `kinds::Views`); None: as the fields above say.
    pub views: Option<ViewCut>,
}

/// An image as GLM-5.3's processor reads it (transformers' `Glm5NextImageProcessor`): the canvas its `smart_resize` gives (`glm_canvas`: sides whole
/// blocks, within `least` and `most` tokens), the image resized keeping its shape to fit the canvas (bicubic, antialiased, on the 8-bit pixels; not
/// grown where it is already within the budget) and padded with black on the right and the bottom; each value (x - 255 mean) / (255 std) in f32 by its
/// channel's `mean` and `std` (stored times 255: the processor's rescale and normalization fused, as torchvision computes them), then bf16; each patch its
/// channels' pixels, each the frame twice (the patch's two frames). Its tokens a block each, between the marks the chat template writes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlmCut {
    pub least: usize,
    pub most: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// GLM-5.3's processor's canvas (`glm_canvas`) for an image of `h` x `w` and the size the image is resized to on it (its `resize`): the scale to the
/// canvas, not past 1 where the image holds the least; each side floored, a pixel at least and the canvas's at most.
pub fn glm_fit(h: usize, w: usize, block: usize, frames: usize, least: usize, most: usize) -> Option<((usize, usize), (usize, usize))> {
    let (nh, nw) = glm_canvas(h, w, block, frames, least, most)?;
    let mut scale = (nh as f64 / h as f64).min(nw as f64 / w as f64);
    if frames * h * w >= frames * block * block * least {
        scale = scale.min(1.0);
    }
    Some(((nh, nw), (((h as f64 * scale).floor() as usize).clamp(1, nh), ((w as f64 * scale).floor() as usize).clamp(1, nw))))
}

/// GLM-5.3's processor's canvas (height, width in pixels) for an image of `h` x `w` (its `smart_resize` with `num_frames` and `temporal_factor` the
/// patch's `frames`, `factor` a block's side `block`, the budget in tokens `least` to `most`, a token `frames` x `block`^2 pixels): each side up to whole
/// blocks; under the least, both sides scaled up by the root of the least over the image's area (`frames` x h x w), each up to whole blocks; past the
/// most, the tallest canvas whose width is the image's in proportion (floored) that fits, found by halving over the content's height. None where the
/// most is under one block.
pub fn glm_canvas(h: usize, w: usize, block: usize, frames: usize, least: usize, most: usize) -> Option<(usize, usize)> {
    if h == 0 || w == 0 || block == 0 || frames == 0 {
        return None;
    }
    let per = frames * block * block;
    let (lo, hi) = (least * per, most * per);
    let align = |v: usize| v.div_ceil(block) * block;
    if hi < frames * block * block {
        return None;
    }
    let (mut ah, mut aw) = (align(h), align(w));
    if frames * ah * aw < lo {
        let scale = (lo as f64 / (frames * h * w) as f64).sqrt();
        ah = align(((h as f64 * scale).ceil() as usize).max(1));
        aw = align(((w as f64 * scale).ceil() as usize).max(1));
    }
    if frames * ah * aw > hi {
        let (mut low, mut high) = (1usize, h);
        (ah, aw) = (block, block);
        while low <= high {
            let ch = (low + high) / 2;
            let cw = (w * ch / h).max(1);
            let (th, tw) = (align(ch), align(cw));
            if frames * th * tw <= hi {
                (ah, aw) = (th, tw);
                low = ch + 1;
            } else {
                high = ch - 1;
            }
        }
    }
    Some((ah, aw))
}

/// An image as Nemotron 3.5's processor reads it (the release's `NemotronH_Omni_Reasoning_V3ImageProcessor`, as vLLM's reads it too): resized whole to
/// a grid of patches near its own of at least `least` and at most `most` patches, each side whole blocks (`patch_grid`), bicubic and antialiased on
/// the pixels as f32 values (no rounding to 8 bits: `resize_f32`); each value (x / 255 - mean) / std in f32 by its channel's `mean` and `std`, then
/// bf16. Its tokens a block each between `marks` (`<img>`, `</img>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridCut {
    pub least: usize,
    pub most: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub marks: [u32; 2],
}

/// The grid of patches (rows, columns) the release's processor resizes an image of `h` x `w` pixels to (its `_compute_target_patches`, its
/// arithmetic in f64): each side's patches round(side / patch + 0.5) (Python's round, half to even), scaled down to at most `most` patches; scaled
/// up to at least `least` (where `most` is more); then each side to a whole number of `merge`, up where the grid stays within `most`, else down (a
/// block at least). The release's rounding can leave a grid past `most` where a side is under a block (a long thin picture raised to a block, its
/// other side kept): here the grid is never past `most`, the other side then lowered to the whole blocks that fit. None where a side has no patch,
/// or no grid of a block a side fits in `most`.
pub fn patch_grid(h: usize, w: usize, patch: usize, merge: usize, least: usize, most: usize) -> Option<(usize, usize)> {
    if patch == 0 || merge == 0 || most < merge * merge {
        return None;
    }
    let near = |side: usize| (side as f64 / patch as f64 + 0.5).round_ties_even();
    let (ch, cw) = (near(h), near(w));
    let factor = (most as f64 / (ch * cw)).sqrt().min(1.0);
    // (f64 to usize saturates: an absurd side is a huge count, held below)
    let (mut th, mut tw) = ((factor * ch).floor() as usize, (factor * cw).floor() as usize);
    if th == 0 || tw == 0 {
        return None;
    }
    let over = |a: usize, b: usize| a.checked_mul(b).is_none_or(|n| n > most);
    let area = |a: usize, b: usize| a.saturating_mul(b);
    if most > least && area(th, tw) < least {
        let up = (least as f64 / (th * tw) as f64).sqrt();
        th = (up * th as f64).ceil() as usize;
        tw = (up * tw as f64).ceil() as usize;
    }
    let rem = th % merge;
    if rem != 0 {
        th = if !over(th + merge - rem, tw) { th + merge - rem } else { merge.max(th - rem) };
    }
    let rem = tw % merge;
    if rem != 0 {
        tw = if !over(th, tw + merge - rem) { tw + merge - rem } else { merge.max(tw - rem) };
    }
    // (the cap: the longer side lowered to the whole blocks that fit beside the other, `capped` in blocks of merge x merge patches)
    let (bh, bw) = capped(th / merge, tw / merge, most / (merge * merge))?;
    Some((bh * merge, bw * merge))
}

/// An image as Pixtral's processor reads it (transformers' `PixtralImageProcessor` with its torchvision resize, the class transformers loads by default):
/// shrunk where a side is past `longest` (both sides divided by the larger of the two over `longest`, each floored), then each side up to whole blocks
/// of patches (bicubic, antialiased, on the 8-bit pixels); each value (x - 255 mean) / (255 std) in f32 by its channel's `mean` and `std` (the
/// processor's rescale and normalization fused, as torchvision computes them), then bf16. Its tokens a row of blocks at a time, each row ended by
/// `marks[0]` (`[IMG_BREAK]`) and the last by `marks[1]` (`[IMG_END]`).
#[derive(Clone, Copy, Debug)]
pub struct PixCut {
    pub longest: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub marks: [u32; 2],
}

/// An image sized by its count of tokens (Muse Glimmer's and Muse Spark's processor, transformers' `MuseGlimmerImageProcessor`): resized whole to the grid
/// of blocks of `merge` x `merge` patches nearest its shape of at most `most` blocks (`token_grid`), Lanczos, antialiased; each patch its frames' pixels
/// in turn, a frame's channels in turn (`kinds::Patches::frame_major`); its tokens between the `marks` (the tokenizer's ids of `kinds::Splice::marks`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenCut {
    pub most: usize,
    pub marks: Option<[u32; 2]>,
}

/// An image read as crops and an overview laid out as lines (`kinds::Views`, src/vision/views.rs): the squares' sides, the most crops, whether every
/// image of a prompt has them, and the token before each image where each is a page (`kinds::ImagePositions::Pages`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewCut {
    pub whole: usize,
    pub side: usize,
    pub most: usize,
    pub each: bool,
    pub marker: Option<u32>,
}

/// The tokens an image's number in its prompt is written with (MiniCPM-V's `<image_id>N</image_id>`, the processor's `use_image_id`): the two marks
/// and each digit's token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Numbered {
    pub marks: [u32; 2],
    pub digits: [u32; 10],
}

/// An image read as a thumbnail and slices (`kinds::Slices`), or as crops and an overview (`kinds::Crops`): each crop's patches (rows, columns) in the
/// order the text has them, the thumbnail first and then the slices in row order, or the crops in row order and then the overview; the grid of slices (rows, columns; (0, 0) for the thumbnail alone); the image's tokens as the text has them (its marks and its tokens), and its
/// number's tokens where the processor writes one.
#[derive(Clone, Debug, PartialEq)]
pub struct SliceGrid {
    pub crops: Vec<(usize, usize)>,
    pub grid: (usize, usize),
    pub text: Vec<u32>,
    pub numbered: Option<Numbered>,
    /// A token's patches a side (`kinds::Slices::cell`).
    pub cell: usize,
    /// Its tokens one run laid out as lines (`kinds::Views`): the crops' as one picture of the grid, a row more after each of its rows, then the overview's
    /// likewise, then one that closes the image.
    pub lined: bool,
}

impl SliceGrid {
    /// The tokens a crop of `rows` x `cols` patches is in the text: its blocks of `cell` x `cell` patches (the window merge's and the projector's, or
    /// the projector's alone).
    pub fn crop_tokens(&self, rows: usize, cols: usize) -> usize {
        rows * cols / (self.cell * self.cell)
    }

    /// Its tokens: each crop's, and where it is laid out as lines the rows of their ends and of its own.
    pub fn tokens(&self) -> usize {
        let own: usize = self.crops.iter().map(|&(r, c)| self.crop_tokens(r, c)).sum();
        match (self.lined, self.crops.last()) {
            (true, Some(whole)) => own + self.grid.0 * self.crops[0].0 / self.cell + whole.0 / self.cell + 1,
            _ => own,
        }
    }

    /// The rows for the text of the crops' rows (`rows`: each crop's tokens' in its row order, a crop after a crop) of an image laid out as lines:
    /// `newline` the row after each line, `closing` the image's last.
    pub fn lay<T: Copy>(&self, rows: &[T], newline: &[T], closing: &[T]) -> Result<Vec<T>> {
        let w = newline.len();
        let (all, (down, across)) = (self.crops.len(), self.grid);
        let own: usize = self.crops.iter().map(|&(r, c)| self.crop_tokens(r, c)).sum();
        if !self.lined || closing.len() != w || all != down * across + 1 || rows.len() != own * w {
            return err(format!("{} values of rows of {w} for {all} squares, {down} x {across} of them crops", rows.len()));
        }
        let mut out = Vec::with_capacity(self.tokens() * w);
        // (the crops' rows across the grid, a line at a time)
        let side = self.crops[0].0 / self.cell;
        for line in 0..down * side {
            for c in 0..across {
                let at = ((line / side * across + c) * side * side + line % side * side) * w;
                out.extend_from_slice(&rows[at..at + side * w]);
            }
            out.extend_from_slice(newline);
        }
        let whole = &rows[down * across * side * side * w..];
        for line in whole.chunks(self.crops[all - 1].1 / self.cell * w) {
            out.extend_from_slice(line);
            out.extend_from_slice(newline);
        }
        out.extend_from_slice(closing);
        Ok(out)
    }

    /// The image's place in the text as image `k` of its prompt: its number (where it has one), its marks and its tokens.
    pub fn ids(&self, k: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.text.len() + 4);
        if let Some(n) = &self.numbered {
            out.push(n.marks[0]);
            out.extend(k.to_string().bytes().map(|b| n.digits[(b - b'0') as usize]));
            out.push(n.marks[1]);
        }
        out.extend_from_slice(&self.text);
        out
    }
}

/// The key of an image or a clip (`Image::key`): the SHA-256 of what is hashed into it, its bytes and all that they are read by. A key is what tells one's keys and values from another's in the
/// cache, whoever sent it, so it is made by a hash for which nobody finds two of the same.
#[derive(Default)]
pub struct KeyOf(sha2::Sha256);

impl std::hash::Hasher for KeyOf {
    fn write(&mut self, bytes: &[u8]) {
        sha2::Digest::update(&mut self.0, bytes);
    }
    /// (the first bytes alone: `key` is the whole)
    fn finish(&self) -> u64 {
        let d: [u8; 32] = sha2::Digest::finalize(self.0.clone()).into();
        u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
    }
}

impl KeyOf {
    pub fn key(self) -> [u8; 32] {
        sha2::Digest::finalize(self.0).into()
    }
}

/// What a prompt shows whose images are told by nothing but themselves: all of them, in order, before its first token. So it finds in the cache, and leaves there, only what prompts with the same
/// images do.
pub fn shown_whole(images: &[Arc<Image>]) -> Option<crate::kv::Shown> {
    use std::hash::Hash;
    let mut k = KeyOf::default();
    images.iter().for_each(|i| i.seen_key().hash(&mut k));
    (!images.is_empty()).then(|| crate::kv::Shown { at: 0, n: 1, key: k.key(), run: u32::MAX })
}

/// Where the images of a model's prompts lie, for whoever names a prompt's blocks (`shown`).
#[derive(Clone, Debug)]
pub struct Places {
    pub prep: Prep,
    /// The token of a clip, where the model hears any.
    pub heard: Option<u32>,
    /// A token's row turns on the images after it (`kinds::ImagePositions::Pages`, vision/walk.rs: the tokens after the last page are the reply's).
    pub by_all: bool,
}

impl Places {
    /// What `prompt` shows beside its token ids: each of `images` in the runs of its tokens (`laid`), in the order of their places; and before its first token all of them, where a row turns on
    /// the images after it.
    pub fn shown(&self, prompt: &[u32], images: &[Arc<Image>]) -> Result<Vec<crate::kv::Shown>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let runs = laid(&self.prep, false, self.heard, prompt, images)?.runs;
        let of = |(img, runs): (&Arc<Image>, Vec<(usize, usize)>)| {
            let key = img.seen_key();
            runs.into_iter().zip(0..).map(move |((at, n), run)| crate::kv::Shown { at, n, key, run }).collect::<Vec<_>>()
        };
        let all = shown_whole(images).filter(|_| self.by_all);
        Ok(all.into_iter().chain(images.iter().zip(runs).flat_map(of)).collect())
    }
}

/// An image as the tower reads it: its grid of patches (rows, columns: whole blocks), the patches (bf16 [rows cols, 3 x frames x patch x patch], in its blocks), the
/// blocks' side in patches, and a key of the bytes it came from. An image read as tiles (`tiles`): the tiles' patches one tile after another, the base
/// tile first, each tile's in row order (`gh` the rows of all of them, `gw` a tile's columns).
pub struct Image {
    pub gh: usize,
    pub gw: usize,
    pub patches: Vec<u16>,
    pub merge: usize,
    /// The SHA-256 of the bytes it came from and of how they are read (`KeyOf`).
    pub key: [u8; 32],
    pub tiles: Option<TileGrid>,
    /// An image read as a thumbnail and slices: its crops (their patches one crop after another, each in the cut `kinds::Slices` says; `gh` the
    /// patches of all of them, `gw` 1).
    pub slices: Option<SliceGrid>,
    /// The tokens its tokens are put between in the text (`TokenCut::marks`; a clip's, `audio::Hearing::marks`), where it has them.
    pub marks: Option<[u32; 2]>,
    /// Each row of its blocks ends with a token of its own (`Prep::newline`).
    pub newline: bool,
    /// Its tokens a run a row of blocks, each ended by a mark of its own (`PixCut`: `marks` the two ids, the break's then the end's).
    pub lines: bool,
    /// A clip of audio in an image's stead (`audio::Hearing::clip`): its samples for the audio tower and its tokens; `gh`, `gw` and `patches` none.
    /// A prompt's media are images and clips alike from here on (each its place in the prompt, its rows written over its tokens' embeddings).
    pub clip: Option<crate::audio::Clip>,
    /// An image read as a page of tiles: its grid, its marks and its route (`gh` the patches' rows of all the tiles, `gw` a tile's columns).
    pub page: Option<Page>,
    /// The tokens its tokens are put between in the text where they are its own (`NavitCut::words`: a mark, its size in words, a mark; and after it a mark).
    pub named: Option<[Vec<u32>; 2]>,
}

#[cfg(test)]
impl Image {
    /// A made-up image of `gh` x `gw` patches in blocks of 2 x 2, its key `key`, with no patches: what a test of the text's side of an image needs.
    pub fn made_up(key: u64, gh: usize, gw: usize) -> Image {
        Image {
            gh,
            gw,
            patches: Vec::new(),
            merge: 2,
            key: std::array::from_fn(|i| key.to_le_bytes()[i % 8]),
            tiles: None,
            slices: None,
            marks: None,
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named: None,
        }
    }
}

/// The tiles of an image read as tiles (`kinds::Tiles`), beside its base tile: the grid's `rows` x `cols` tiles, the rows of the text a side a tile
/// gives (`per`), and the part of the grid's rows x cols x per x per rows that is the image and not its black padding (`keep`: rows [0]..[1],
/// columns [2]..[3]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileGrid {
    pub rows: usize,
    pub cols: usize,
    pub per: usize,
    pub keep: [usize; 4],
}

impl TileGrid {
    /// The image's tokens in the text: the base tile's, then each kept row of the grid and the newline that ends it.
    pub fn tokens(&self) -> usize {
        self.per * self.per + (self.keep[1] - self.keep[0]) * (self.keep[3] - self.keep[2] + 1)
    }

    /// A set of the image's rows for the text from the tiles' rows (`rows`: [tiles, per x per, `width`], the base tile first, a tile's in row
    /// order): the base tile's, then the kept part of the grid row by row, each ended by `newline`.
    pub fn pack(&self, rows: &[u16], width: usize, newline: &[u16]) -> Result<Vec<u16>> {
        let (per, tile) = (self.per, self.per * self.per * width);
        if rows.len() != (1 + self.rows * self.cols) * tile || newline.len() != width {
            return err(format!("{} values of tiles' rows, where {} tiles of {per} x {per} rows of {width} are", rows.len(), 1 + self.rows * self.cols));
        }
        let mut out = Vec::with_capacity(self.tokens() * width);
        out.extend_from_slice(&rows[..tile]);
        for r in self.keep[0]..self.keep[1] {
            for c in self.keep[2]..self.keep[3] {
                let t = 1 + (r / per) * self.cols + c / per;
                let at = t * tile + ((r % per) * per + c % per) * width;
                out.extend_from_slice(&rows[at..at + width]);
            }
            out.extend_from_slice(newline);
        }
        Ok(out)
    }
}

/// Of `grids` (each a height and a width), the one an image of `h` x `w` pixels is fitted into: the one that keeps the most of its pixels when it is
/// scaled to fit, and of those the one with the fewest pixels over (the LLaVA-NeXT processors' select_best_resolution, its arithmetic).
pub fn best_grid(h: usize, w: usize, grids: &[(usize, usize)]) -> Option<(usize, usize)> {
    let (mut best, mut most, mut least) = (None, 0usize, usize::MAX);
    for &(gh, gw) in grids {
        let scale = (gw as f64 / w as f64).min(gh as f64 / h as f64);
        let (dw, dh) = ((w as f64 * scale) as usize, (h as f64 * scale) as usize);
        let kept = (dw * dh).min(w * h);
        let over = (gw * gh).saturating_sub(kept);
        if kept > most || (kept == most && over < least) {
            (best, most, least) = (Some((gh, gw)), kept, over);
        }
    }
    best
}

/// The size an image of `h` x `w` pixels is resized to within `grid` (height, width), keeping its shape: the side that reaches the grid's first is the
/// grid's, the other rounded up (the processors' get_patch_output_size).
pub fn fitted(h: usize, w: usize, grid: (usize, usize)) -> (usize, usize) {
    let (sw, sh) = (grid.1 as f64 / w as f64, grid.0 as f64 / h as f64);
    if sw < sh {
        (((h as f64 * sw).ceil() as usize).min(grid.0), grid.1)
    } else {
        (grid.0, ((w as f64 * sh).ceil() as usize).min(grid.1))
    }
}

/// The part of a grid of `ch` x `cw` rows that an image of `h` x `w` pixels fitted in it covers (rows [0]..[1], columns [2]..[3]): the padding of the
/// side the image does not fill cut off both ends alike (the release's unpad_image, its arithmetic: the covered length rounded at seven decimals,
/// then down).
pub fn kept(h: usize, w: usize, ch: usize, cw: usize) -> [usize; 4] {
    let whole = |x: f64| format!("{x:.7}").parse::<f64>().map_or(0, |v| v as usize);
    if w as f64 / h as f64 > cw as f64 / ch as f64 {
        let pad = ch.saturating_sub(whole(h as f64 * (cw as f64 / w as f64))) / 2;
        [pad, ch - pad, 0, cw]
    } else {
        let pad = cw.saturating_sub(whole(w as f64 * (ch as f64 / h as f64))) / 2;
        [0, ch, pad, cw - pad]
    }
}

/// A length rounded to a whole number of `d` (half to even, as Python's `round`), `d` at least: MiniCPM-V's processor's ensure_divide.
fn ensure_divide(len: f64, d: usize) -> usize {
    (((len / d as f64).round_ties_even() as usize) * d).max(d)
}

/// The size (height, width) a crop of `h` x `w` pixels is resized to (MiniCPM-V's processor's find_best_resize, its arithmetic): where it is more
/// than `scale` x `scale` pixels, or `upscale`, the height `scale` over the root of its shape and the width that height times its shape (each cut
/// to a whole number); each side then a whole number of `block`.
pub fn best_resize(h: f64, w: f64, scale: usize, block: usize, upscale: bool) -> (usize, usize) {
    let (mut h, mut w) = (h, w);
    if h * w > (scale * scale) as f64 || upscale {
        let shape = w / h;
        h = (scale as f64 / shape.sqrt()).trunc();
        w = (h * shape).trunc();
    }
    (ensure_divide(h, block), ensure_divide(w, block))
}

/// The size an image of `h` x `w` pixels is resized to before it is cut into `grid` (rows, columns) of slices, each a crop of `best_resize`'s (the
/// processor's get_refine_size).
pub fn refine_size(h: usize, w: usize, grid: (usize, usize), scale: usize, block: usize) -> (usize, usize) {
    let (rh, rw) = (ensure_divide(h as f64, grid.0), ensure_divide(w as f64, grid.1));
    let (bh, bw) = best_resize(rh as f64 / grid.0 as f64, rw as f64 / grid.1 as f64, scale, block, true);
    (bh * grid.0, bw * grid.1)
}

/// The grid (rows, columns) of slices an image of `h` x `w` pixels is cut into, None where it is not sliced (the processor's get_sliced_grid): of
/// the counts one less, as many as and one more than its area over `scale` squared (rounded up, at most `most`, not one), the grid whose shape is
/// nearest the image's by the logarithm, the one of more rows where two are as near.
pub fn sliced_grid(h: usize, w: usize, most: usize, scale: usize) -> Option<(usize, usize)> {
    let log = (w as f64 / h as f64).ln();
    let ratio = (w * h) as f64 / (scale * scale) as f64;
    let multiple = (ratio.ceil() as usize).min(most);
    if multiple <= 1 {
        return None;
    }
    let (mut best, mut least) = ((1, 1), f64::INFINITY);
    for n in [multiple - 1, multiple, multiple + 1] {
        if n == 1 || n > most {
            continue;
        }
        for rows in (1..=n).filter(|r| n % r == 0) {
            let cols = n / rows;
            let e = (log - (cols as f64 / rows as f64).ln()).abs();
            if e < least || (e == least && rows > best.0) {
                (best, least) = ((rows, cols), e);
            }
        }
    }
    Some(best)
}

/// Each patch's (row, column) of a crop of `gh` x `gw` patches in the cut of `kinds::Slices`, its blocks of `cell` x `cell` patches in row order:
/// of 4 x 4 (a window merge's), a block's quarters of 2 x 2 in row order, a quarter's patches in theirs; of 2 x 2 (the projector's alone), a block's
/// patches in their row order.
pub fn slice_places(gh: usize, gw: usize, cell: usize) -> Vec<(usize, usize)> {
    let mut rc = Vec::with_capacity(gh * gw);
    for br in 0..gh / cell {
        for bc in 0..gw / cell {
            if cell == 4 {
                for q in 0..4 {
                    for i in 0..4 {
                        rc.push((br * 4 + q / 2 * 2 + i / 2, bc * 4 + q % 2 * 2 + i % 2));
                    }
                }
            } else {
                rc.extend((0..cell * cell).map(|i| (br * cell + i / cell, bc * cell + i % cell)));
            }
        }
    }
    rc
}

/// The id of the added token `name` of the tokenizer of the model in `dir` (tokenizer.json), else an error that names it.
pub(crate) fn added_token(dir: &Path, name: &str) -> Result<u32> {
    let path = dir.join("tokenizer.json");
    let text = std::fs::read_to_string(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let t = json::parse(&text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    t.get("added_tokens")
        .and_then(Value::as_array)
        .and_then(|a| a.iter().find(|x| x.get("content").and_then(Value::as_str) == Some(name)))
        .and_then(|x| x.get("id"))
        .and_then(Value::as_u64)
        .map(|x| x as u32)
        .ok_or_else(|| Error(format!("{}: no token {name}, where the processor puts an image's or a clip's tokens between it and its pair", path.display())))
}

/// The marks of an image of slices as the tokenizer of the model in `dir` has them (MiniCPM-OCR's, whose config says none: the processor takes them
/// from the tokenizer): the tokens tokenizer_config.json's `extra_special_tokens` names `image_start_token`, `image_end_token`, `slice_start_token`
/// and `slice_end_token` (unsaid, the class's `<image>`, `</image>`, `<slice>`, `</slice>`), each an added token of tokenizer.json; the newline the
/// one token the tokenizer makes of "\n".
fn slice_marks(dir: &Path) -> Result<crate::runtime::kinds::SliceMarks> {
    let path = dir.join("tokenizer_config.json");
    let tc = match std::fs::read_to_string(&path) {
        Ok(t) => json::parse(&t).map_err(|e| Error(format!("{}: {e}", path.display())))?,
        Err(_) => Value::Null,
    };
    let name = |key: &str, default: &'static str| -> String {
        tc.get("extra_special_tokens").and_then(|x| x.get(key)).and_then(Value::as_str).unwrap_or(default).to_string()
    };
    let mark = |key: &str, default: &'static str| added_token(dir, &name(key, default));
    let newline = match crate::tok::Tok::load(dir)?.encode_with("\n", false)?.as_slice() {
        &[n] => n,
        other => return err(format!("{}: a newline is {} tokens, where an image's rows of slices are apart by one", dir.display(), other.len())),
    };
    Ok(crate::runtime::kinds::SliceMarks {
        image: [mark("image_start_token", "<image>")?, mark("image_end_token", "</image>")?],
        slice: [mark("slice_start_token", "<slice>")?, mark("slice_end_token", "</slice>")?],
        newline,
    })
}

/// The tokenizer's image id marks (`<image_id>`, `</image_id>`) and each digit's token (tokenizer.json of the model in `dir`).
fn numbered(dir: &Path) -> Result<Numbered> {
    let path = dir.join("tokenizer.json");
    let text = std::fs::read_to_string(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let t = json::parse(&text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let added = |name: &str| -> Option<u32> {
        t.get("added_tokens")?.as_array()?.iter().find(|a| a.get("content").and_then(Value::as_str) == Some(name))?.get("id")?.as_u64().map(|x| x as u32)
    };
    let vocab = |name: &str| -> Option<u32> { t.get("model")?.get("vocab")?.get(name)?.as_u64().map(|x| x as u32) };
    let mut digits = [0u32; 10];
    for (d, slot) in digits.iter_mut().enumerate() {
        *slot = vocab(&d.to_string()).ok_or_else(|| Error(format!("{}: no token of the digit {d}", path.display())))?;
    }
    match (added("<image_id>"), added("</image_id>")) {
        (Some(a), Some(b)) => Ok(Numbered { marks: [a, b], digits }),
        _ => err(format!("{}: no <image_id> and </image_id> tokens, where the processor numbers an image (use_image_id)", path.display())),
    }
}

impl Image {
    /// Its tokens in the text: a block of patches each; an image of tiles', its tiles' kept rows and their newlines; an image of slices', its crops'.
    pub fn tokens(&self) -> usize {
        if let Some(c) = &self.clip {
            return c.tokens;
        }
        if let Some(p) = &self.page {
            return p.tiles() * p.side() * p.side();
        }
        if let Some(s) = &self.slices {
            return s.tokens();
        }
        match &self.tiles {
            Some(t) => t.tokens(),
            None => {
                let (r, c) = self.grid();
                r * c
            }
        }
    }

    /// The runs of image tokens its place in the text is, in order: one, or one a crop of an image of slices, or one a tile of a page.
    pub fn runs(&self) -> Vec<usize> {
        if let Some(p) = &self.page {
            return vec![p.side() * p.side(); p.tiles()];
        }
        match &self.slices {
            Some(s) if s.lined => vec![s.tokens()],
            Some(s) => s.crops.iter().map(|&(r, c)| s.crop_tokens(r, c)).collect(),
            // (a run a row of blocks, the marks between them)
            None if self.lines => vec![self.gw / self.merge; self.gh / self.merge],
            None => vec![self.tokens()],
        }
    }

    /// What tells its rows from another image's for the prompt cache: the key of its bytes and how they are read, a page's by its route.
    pub fn seen_key(&self) -> [u8; 32] {
        match &self.page {
            Some(p) if p.is_fine() => self.key.map(|b| !b),
            _ => self.key,
        }
    }

    /// Its tokens' grid (rows, columns): its blocks', a column more where each row ends with a token of its own (`newline`).
    pub fn grid(&self) -> (usize, usize) {
        (self.gh / self.merge, self.gw / self.merge + usize::from(self.newline))
    }
}

impl Prep {
    /// The image bounds of the model in `dir` whose tower is `v` (preprocessor_config.json: its patches the tower's, its mean and deviation 0.5); `max_pixels`
    /// lowers the top bound (the processor's 16.8 M pixels are 16,384 tokens an image).
    pub fn load(dir: &Path, v: &VisionDesc, max_pixels: Option<usize>) -> Result<Prep> {
        let cut =
            crate::runtime::kinds::Patches { channels: v.channels, patch: v.patch, frames: v.frames, merge: v.merge, frame_major: false, channel_last: false };
        Ok(Prep { centred: v.centred, ..Prep::load_cut(dir, &cut, v.image_token, v.place, max_pixels)? })
    }

    /// `load` for a tower of stages: its patches' cut and its splice's token and place.
    pub fn load_stages(dir: &Path, t: &crate::runtime::kinds::TowerDesc, max_pixels: Option<usize>) -> Result<Prep> {
        if t.patches.frame_major {
            return Prep::load_tokens(dir, t, max_pixels);
        }
        if let Some(s) = &t.slices {
            return Prep::load_slices(dir, t, s);
        }
        if let Some(c) = &t.crops {
            return Prep::load_crops(dir, t, c);
        }
        if let Some(v) = &t.views {
            return Prep::load_views(dir, t, v);
        }
        if let (Some(tiles), Some(r)) = (&t.tiles, t.projector.routes()) {
            return Prep::load_pages(dir, t, tiles.side, r);
        }
        if let (Some(tiles), Some((_, per))) = (&t.tiles, t.tile_rows()) {
            return Prep::load_tiles(dir, t, tiles, per);
        }
        if t.tiles.is_some() {
            return err("a vision tower of tiles with no window projectors: its rows a tile are not said");
        }
        if t.splice.positions == crate::runtime::kinds::ImagePositions::Lines {
            return Prep::load_pixtral(dir, t, max_pixels);
        }
        if let crate::runtime::kinds::PatchEmbed::LinearCropTable { .. } = t.embed {
            return Prep::load_grid(dir, t, max_pixels);
        }
        if t.embed == crate::runtime::kinds::PatchEmbed::LinearBias {
            return Prep::load_glm(dir, t, max_pixels);
        }
        if let crate::runtime::kinds::PatchEmbed::LinearEdgeTable { eps, .. } = t.embed {
            // (the table's two towers: Kimi-K3's has no norm after it, Inkling 2's has)
            return if eps.is_none() { Prep::load_navit(dir, t, max_pixels) } else { Prep::load_padded(dir, t, max_pixels) };
        }
        if let crate::runtime::kinds::PatchEmbed::LinearNorm { .. } = t.embed {
            return Prep::load_fused(dir, t, max_pixels);
        }
        let mut p = Prep::load_cut(dir, &t.patches, t.splice.image_token, t.splice.place, max_pixels)?;
        p.newline = t.projector.merger().is_some();
        p.channel_last = t.patches.channel_last;
        Ok(p)
    }

    /// The settings of a tower `t` read by none of the processors below: every field its own processor sets is still to be said.
    fn bare(t: &crate::runtime::kinds::TowerDesc) -> Prep {
        Prep {
            min_pixels: 1,
            max_pixels: 1,
            image_token: t.splice.image_token,
            patch: t.patches.patch,
            merge: t.patches.merge,
            frames: t.patches.frames,
            place: t.splice.place,
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        }
    }

    /// How MiniMax-M3.1's tower reads an image (the release's `MiniMaxM3VLImageProcessor`): resized whole to blocks by Qwen's `smart_resize` within 3,136
    /// pixels and `max_pixels` (451,584 where the settings say none; `max_pixels` here at most), bicubic as torchvision does, a mean and a deviation a
    /// channel (`Prep::fused`; CLIP's where unsaid), the frame repeated for a patch's frames. The settings' `size` and pinpoints are read by no code of
    /// the release. Refused in words: another processor, another patch, block or frames, a step turned off.
    fn load_fused(dir: &Path, t: &crate::runtime::kinds::TowerDesc, max_pixels: Option<usize>) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let cut = &t.patches;
        let float = |x: &Value| match x {
            Value::Number(n) => n.parse::<f64>().ok(),
            _ => None,
        };
        let three = |k: &str, unsaid: [f32; 3]| -> Option<[f32; 3]> {
            let Some(a) = pc.get(k) else { return Some(unsaid) };
            match a.as_array()?.iter().map(|x| float(x).map(|v| v as f32)).collect::<Option<Vec<f32>>>()?.as_slice() {
                &[a, b, c] => Some([a, b, c]),
                _ => None,
            }
        };
        let int = |k: &str| pc.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let block = |k: &str| pc.get("img_token_compression_config").and_then(|c| c.get(k)).and_then(Value::as_u64).map(|x| x as usize);
        let class = pc.get("image_processor_type").and_then(Value::as_str);
        let rescale: f64 = pc.get("rescale_factor").and_then(float).unwrap_or(1.0 / 255.0);
        let off = ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"].iter().any(|k| pc.get(k).and_then(Value::as_bool) == Some(false));
        let (mean, std) = (three("image_mean", [0.481_454_66, 0.457_827_5, 0.408_210_73]), three("image_std", [0.268_629_54, 0.261_302_58, 0.275_777_11]));
        let side = cut.patch * cut.merge;
        let (Some(mean), Some(std)) = (mean, std.filter(|s| s.iter().all(|&d| d > 0.0))) else {
            return err(format!("{}: image_mean and image_std must be three numbers each, the deviations above 0", p.display()));
        };
        if class.is_some_and(|c| !matches!(c, "MiniMaxM3VLImageProcessor" | "MiniMaxM3VLImageProcessorFast"))
            || int("patch_size").is_some_and(|x| x != cut.patch)
            || int("merge_size").or(block("spatial_merge_size")).is_some_and(|x| x != cut.merge)
            || int("temporal_patch_size").or(block("temporal_patch_size")).is_some_and(|x| x != cut.frames)
            || pc.get("process_image_mode").and_then(Value::as_str).is_some_and(|m| m != "dynamic_res")
            || int("resample").is_some_and(|r| r != 3)
            || (rescale - 1.0 / 255.0).abs() > 1e-12
            || off
            || cut.channels != 3
        {
            return err(format!(
                "{}: not the processor of this tower (MiniMax-M3.1's: patches of {} in blocks of {} and {} frames, bicubic, a rescale of 1 / 255, a mean and deviation a channel, every step on): not supported",
                p.display(),
                cut.patch,
                cut.merge,
                cut.frames
            ));
        }
        let least = 4 * side * side;
        let said = int("max_pixels").unwrap_or(451_584);
        let most = max_pixels.map_or(said, |m| said.min(m)).max(least);
        Ok(Prep { min_pixels: least, max_pixels: most, fused: Some((mean.map(|m| m * 255.0), std.map(|d| d * 255.0))), ..Prep::bare(t) })
    }

    /// How Inkling 2's tower reads an image (`Prep::padded`): its processor's settings (processor_config.json's `image_processor`, else
    /// preprocessor_config.json): a block of the tower's patches a side (`size`), the rescale 1 / 255, a mean and a deviation of 0.5, every step on; the
    /// blocks of `max_pixels` at most (the processor itself has no bound: an image's file may be of `pixels::MAX_PIXELS`). Anything else is refused in
    /// words.
    fn load_padded(dir: &Path, t: &crate::runtime::kinds::TowerDesc, max_pixels: Option<usize>) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let cut = &t.patches;
        let side = cut.patch * cut.merge;
        let float = |x: &Value| match x {
            Value::Number(n) => n.parse::<f64>().ok(),
            _ => None,
        };
        let half = |k: &str| pc.get(k).is_none_or(|a| a.as_array().is_some_and(|a| a.len() == 3 && a.iter().all(|x| float(x) == Some(0.5))));
        let square = |k: &str| pc.get("size").and_then(|s| s.get(k)).and_then(Value::as_u64).map_or(40, |x| x as usize);
        let class = pc.get("image_processor_type").and_then(Value::as_str);
        let rescale: f64 = pc.get("rescale_factor").and_then(float).unwrap_or(1.0 / 255.0);
        if class.is_some_and(|c| c != "Inkling2ImageProcessor")
            || (square("height"), square("width")) != (side, side)
            || !half("image_mean")
            || !half("image_std")
            || (rescale - 1.0 / 255.0).abs() > 1e-12
            || ["do_rescale", "do_normalize", "do_convert_rgb"].iter().any(|k| pc.get(k).and_then(Value::as_bool) == Some(false))
            || !cut.channel_last
            || cut.channels != 3
            || cut.frames != 1
        {
            return err(format!(
                "{}: not the processor of this tower (Inkling 2's: squares of {side} pixels, a rescale of 1 / 255, a mean and a deviation of 0.5, every step on): not supported",
                p.display()
            ));
        }
        let most = max_pixels.unwrap_or(crate::pixels::MAX_PIXELS).min(crate::pixels::MAX_PIXELS).max(side * side);
        Ok(Prep {
            min_pixels: 1,
            max_pixels: most,
            image_token: t.splice.image_token,
            patch: cut.patch,
            merge: cut.merge,
            frames: 1,
            place: t.splice.place,
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: true,
            padded: true,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// An image's bytes as Inkling 2's processor reads them (`Prep::padded`; transformers' `Inkling2ImageProcessor`): decoded, laid on gray squares
    /// where it has transparency (`on_squares`); shrunk, keeping its shape, where its blocks are past `max_pixels` (`padded_fit`; bicubic, antialiased:
    /// the engine's own bound, the processor resizes nothing); padded on the right and the bottom to whole blocks with -1 on the pixels' scale; each
    /// value (x - 127.5) / 127.5, then bf16; the blocks in row order, a block's patches in row order, a patch's pixels each its channels in turn.
    fn image_padded(&self, bytes: &[u8]) -> Result<Image> {
        let (w, h, mut rgb, alpha) = crate::pixels::rgb_alpha(bytes).map_err(Error)?;
        let (p, m) = (self.patch, self.merge);
        let side = p * m;
        if let Some(a) = &alpha {
            on_squares(&mut rgb, a, w);
        }
        let (nh, nw) = padded_fit(h, w, side, self.max_pixels / (side * side));
        if (nh, nw) != (h, w) {
            rgb = resize(&rgb, w, h, nw, nh);
        }
        let (gh, gw) = (nh.div_ceil(side) * m, nw.div_ceil(side) * m);
        let value = |v: f32| bf16((v - 127.5) / 127.5);
        let (of, outside): (Vec<u16>, u16) = ((0..=255u8).map(|v| value(v as f32)).collect(), value(-1.0));
        let mut patches = Vec::with_capacity(gh * gw * 3 * p * p);
        for br in 0..gh / m {
            for bc in 0..gw / m {
                for ir in 0..m {
                    for ic in 0..m {
                        let (r, c) = ((br * m + ir) * p, (bc * m + ic) * p);
                        for y in r..r + p {
                            for x in c..c + p {
                                match y < nh && x < nw {
                                    true => patches.extend(rgb[(y * nw + x) * 3..][..3].iter().map(|&v| of[v as usize])),
                                    false => patches.extend([outside; 3]),
                                }
                            }
                        }
                    }
                }
            }
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, self.max_pixels, "padded").hash(&mut k);
        Ok(Image {
            gh,
            gw,
            patches,
            merge: m,
            key: k.key(),
            tiles: None,
            slices: None,
            marks: None,
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named: None,
        })
    }

    /// How a tower whose splice is `kinds::ImagePositions::Lines` reads an image (`PixCut`): Pixtral's processor's settings (processor_config.json's
    /// `image_processor`, else preprocessor_config.json): the tower's patches, a resize that is bicubic, the rescale 1 / 255, a mean and a deviation a
    /// channel, the longest side `size.longest_edge` (lowered to the side of a square of `max_pixels`), every step on; the marks the tokenizer's tokens of
    /// the splice's (tokenizer.json). Anything else is refused in words.
    fn load_pixtral(dir: &Path, t: &crate::runtime::kinds::TowerDesc, max_pixels: Option<usize>) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let int = |k: &str| pc.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let cut = &t.patches;
        let class = pc.get("image_processor_type").and_then(Value::as_str);
        let off = ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"].iter().any(|k| pc.get(k).and_then(Value::as_bool) == Some(false));
        let float = |x: &Value| match x {
            Value::Number(n) => n.parse::<f64>().ok(),
            _ => None,
        };
        let three = |k: &str| -> Option<[f32; 3]> {
            let a = pc.get(k)?.as_array()?;
            match a.iter().map(|x| float(x).map(|v| v as f32)).collect::<Option<Vec<f32>>>()?.as_slice() {
                &[a, b, c] => Some([a, b, c]),
                _ => None,
            }
        };
        let rescale: f64 = pc.get("rescale_factor").and_then(float).unwrap_or(1.0 / 255.0);
        let longest = pc.get("size").and_then(|s| s.get("longest_edge")).and_then(Value::as_u64).map(|x| x as usize);
        let (Some(mean), Some(std), Some(longest)) = (three("image_mean"), three("image_std"), longest) else {
            return err(format!("{}: no mean, deviation or longest edge a channel, where Pixtral's processor has them", p.display()));
        };
        if class.is_some_and(|c| !["PixtralImageProcessor", "PixtralImageProcessorFast"].contains(&c))
            || int("patch_size").is_some_and(|x| x != cut.patch)
            || int("resample").is_some_and(|r| r != 3)
            || (rescale - 1.0 / 255.0).abs() > 1e-12
            || std.iter().any(|&d| !(d > 0.0))
            || off
            || cut.channels != 3
            || cut.frames != 1
            || longest == 0
        {
            return err(format!(
                "{}: not the processor of this tower (Pixtral's: patches of {}, bicubic, a rescale of 1 / 255, every step on, a longest side): not supported",
                p.display(),
                cut.patch
            ));
        }
        // (the rescale and the normalization fused as torchvision's processor fuses them: the mean and the deviation each times 1 / the rescale, in f32)
        let k = (1.0 / rescale) as f32;
        let (mean, std) = (mean.map(|m| m * k), std.map(|d| d * k));
        let longest = max_pixels.map_or(longest, |m| longest.min((m as f64).sqrt() as usize)).max(cut.patch * cut.merge);
        let Some([a, b]) = t.splice.marks else { return err("a tower of lines whose splice has no marks") };
        let marks = [added_token(dir, a)?, added_token(dir, b)?];
        Ok(Prep {
            min_pixels: 1,
            max_pixels: longest * longest,
            image_token: t.splice.image_token,
            patch: cut.patch,
            merge: cut.merge,
            frames: 1,
            place: t.splice.place,
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: Some(PixCut { longest, mean, std, marks }),
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// How GLM-5.3's tower reads an image (`GlmCut`): its processor's settings (processor_config.json's `image_processor`, else
    /// preprocessor_config.json): the tower's patches, blocks and frames, the rescale 1 / 255, a mean and a deviation a channel, `min_image_tokens` and
    /// `max_image_tokens` (the most lowered to the tokens of `max_pixels`, the least then at most the most), `patch_expand_factor` 1, every step on.
    /// Anything else is refused in words.
    fn load_glm(dir: &Path, t: &crate::runtime::kinds::TowerDesc, max_pixels: Option<usize>) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let int = |k: &str| pc.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let cut = &t.patches;
        let float = |x: &Value| match x {
            Value::Number(n) => n.parse::<f64>().ok(),
            _ => None,
        };
        let three = |k: &str| -> Option<[f32; 3]> {
            let a = pc.get(k)?.as_array()?;
            match a.iter().map(|x| float(x).map(|v| v as f32)).collect::<Option<Vec<f32>>>()?.as_slice() {
                &[a, b, c] => Some([a, b, c]),
                _ => None,
            }
        };
        let class = pc.get("image_processor_type").and_then(Value::as_str);
        let rescale: f64 = pc.get("rescale_factor").and_then(float).unwrap_or(1.0 / 255.0);
        let off = ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"].iter().any(|k| pc.get(k).and_then(Value::as_bool) == Some(false));
        // (the class's mean and deviation, CLIP's, where the file says none)
        let mean = three("image_mean").unwrap_or([0.481_454_66, 0.457_827_5, 0.408_210_73]);
        let std = three("image_std").unwrap_or([0.268_629_54, 0.261_302_58, 0.275_777_11]);
        let (least, said) = (int("min_image_tokens").unwrap_or(16), int("max_image_tokens").unwrap_or(8000));
        if class.is_some_and(|c| c != "Glm5NextImageProcessor")
            || int("patch_size").is_some_and(|x| x != cut.patch)
            || int("merge_size").is_some_and(|x| x != cut.merge)
            || int("temporal_patch_size").is_some_and(|x| x != cut.frames)
            || int("patch_expand_factor").is_some_and(|x| x != 1)
            || int("resample").is_some_and(|r| r != 3)
            || (rescale - 1.0 / 255.0).abs() > 1e-12
            || std.iter().any(|&d| !(d > 0.0))
            || off
            || cut.channels != 3
            || least == 0
            || said == 0
        {
            return err(format!(
                "{}: not the processor of this tower (GLM-5.3's: patches of {} in blocks of {} and {} frames, bicubic, a rescale of 1 / 255, a mean and deviation a channel, a least and most count of tokens, every step on): not supported",
                p.display(),
                cut.patch,
                cut.merge,
                cut.frames
            ));
        }
        let block = cut.patch * cut.merge;
        let most = max_pixels.map_or(said, |m| said.min(m / (block * block))).max(1);
        let least = least.min(most);
        Ok(Prep {
            min_pixels: least * block * block,
            max_pixels: most * block * block,
            image_token: t.splice.image_token,
            patch: cut.patch,
            merge: cut.merge,
            frames: cut.frames,
            place: t.splice.place,
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: Some(GlmCut { least, most, mean: mean.map(|m| m * 255.0), std: std.map(|d| d * 255.0) }),
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// An image's bytes as GLM-5.3's processor reads them (`GlmCut`): decoded, resized to fit its canvas keeping its shape, padded with black, normalized,
    /// cut into patches in its blocks' order, each patch's frames the same pixels.
    fn image_glm(&self, bytes: &[u8], cut: GlmCut) -> Result<Image> {
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        let (p, m, f) = (self.patch, self.merge, self.frames);
        let block = p * m;
        let ((nh, nw), (ch, cw)) =
            glm_fit(h, w, block, f, cut.least, cut.most).ok_or_else(|| Error(format!("an image of {w} x {h}: no canvas within {} tokens", cut.most)))?;
        let content = if (ch, cw) != (h, w) { resize(&rgb, w, h, cw, ch) } else { rgb };
        let (gh, gw) = (nh / p, nw / p);
        let mut patches = Vec::with_capacity(gh * gw * 3 * f * p * p);
        let px = |c: usize, y: usize, x: usize| {
            let v = if y < ch && x < cw { content[(y * cw + x) * 3 + c] as f32 } else { 0.0 };
            bf16((v - cut.mean[c]) / cut.std[c])
        };
        for br in 0..gh / m {
            for bc in 0..gw / m {
                for ir in 0..m {
                    for ic in 0..m {
                        let (r, c) = ((br * m + ir) * p, (bc * m + ic) * p);
                        for ch in 0..3 {
                            for _ in 0..f {
                                for y in 0..p {
                                    patches.extend((0..p).map(|x| px(ch, r + y, c + x)));
                                }
                            }
                        }
                    }
                }
            }
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, cut.least, cut.most, "glm").hash(&mut k);
        Ok(Image {
            gh,
            gw,
            patches,
            merge: m,
            key: k.key(),
            tiles: None,
            slices: None,
            marks: None,
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named: None,
        })
    }

    /// How a tower of RADIO's patch stage reads an image (`GridCut`): Nemotron 3.5's processor's settings (preprocessor_config.json, else
    /// processor_config.json's `image_processor`): the tower's patches, its blocks (1 / `downsample_ratio`), the rescale 1 / 255, a mean and a deviation a
    /// channel (`norm_mean`, `norm_std`), `min_num_patches` and `max_num_patches` (the top lowered to the patches of `max_pixels`, the least then at most
    /// the top); the marks the tokenizer's tokens of the splice's. Anything else is refused in words.
    fn load_grid(dir: &Path, t: &crate::runtime::kinds::TowerDesc, max_pixels: Option<usize>) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let int = |k: &str| pc.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let cut = &t.patches;
        let float = |x: &Value| match x {
            Value::Number(n) => n.parse::<f64>().ok(),
            _ => None,
        };
        let three = |k: &str| -> Option<[f32; 3]> {
            let a = pc.get(k)?.as_array()?;
            match a.iter().map(|x| float(x).map(|v| v as f32)).collect::<Option<Vec<f32>>>()?.as_slice() {
                &[a, b, c] => Some([a, b, c]),
                _ => None,
            }
        };
        let class = pc.get("image_processor_type").and_then(Value::as_str);
        let rescale: f64 = pc.get("rescale_factor").and_then(float).unwrap_or(1.0 / 255.0);
        let ratio = pc.get("downsample_ratio").and_then(float).unwrap_or(0.5);
        let (Some(mean), Some(std)) = (three("norm_mean").or(three("image_mean")), three("norm_std").or(three("image_std"))) else {
            return err(format!("{}: no mean or deviation a channel, where Nemotron 3.5's processor has them", p.display()));
        };
        let (least, said) = (int("min_num_patches").unwrap_or(1024), int("max_num_patches").unwrap_or(13312));
        if class.is_some_and(|c| c != "NemotronH_Omni_Reasoning_V3ImageProcessor")
            || int("patch_size").is_some_and(|x| x != cut.patch)
            || ((1.0 / ratio).round() as usize) != cut.merge
            || (rescale - 1.0 / 255.0).abs() > 1e-12
            || std.iter().any(|&d| !(d > 0.0))
            || cut.channels != 3
            || cut.frames != 1
            || least == 0
            || said == 0
        {
            return err(format!(
                "{}: not the processor of this tower (Nemotron 3.5's: patches of {} in blocks of {}, a rescale of 1 / 255, a mean and deviation a channel, a least and most count of patches): not supported",
                p.display(),
                cut.patch,
                cut.merge
            ));
        }
        let most = max_pixels.map_or(said, |m| said.min(m / (cut.patch * cut.patch))).max(cut.merge * cut.merge);
        let least = least.min(most);
        let Some([a, b]) = t.splice.marks else { return err("a tower of a grid of patches whose splice has no marks") };
        let marks = [added_token(dir, a)?, added_token(dir, b)?];
        Ok(Prep {
            min_pixels: least * cut.patch * cut.patch,
            max_pixels: most * cut.patch * cut.patch,
            image_token: t.splice.image_token,
            patch: cut.patch,
            merge: cut.merge,
            frames: 1,
            place: t.splice.place,
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: Some(GridCut { least, most, mean, std, marks }),
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// An image's bytes as Nemotron 3.5's processor reads them (`GridCut`): decoded, resized in f32, normalized, cut into patches in its blocks' order.
    fn image_grid(&self, bytes: &[u8], cut: GridCut) -> Result<Image> {
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        let (p, m) = (self.patch, self.merge);
        let (gh, gw) =
            patch_grid(h, w, p, m, cut.least, cut.most).ok_or_else(|| Error(format!("an image of {w} x {h}: a side of no patch once it is sized")))?;
        let (nh, nw) = (gh * p, gw * p);
        let px = resize_f32(&rgb, w, h, nw, nh);
        let mut patches = Vec::with_capacity(gh * gw * 3 * p * p);
        let at = |c: usize, y: usize, x: usize| bf16((px[(y * nw + x) * 3 + c] / 255.0 - cut.mean[c]) / cut.std[c]);
        for br in 0..gh / m {
            for bc in 0..gw / m {
                for ir in 0..m {
                    for ic in 0..m {
                        let (r, c) = ((br * m + ir) * p, (bc * m + ic) * p);
                        for ch in 0..3 {
                            for y in 0..p {
                                patches.extend((0..p).map(|x| at(ch, r + y, c + x)));
                            }
                        }
                    }
                }
            }
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, cut.least, cut.most, "grid").hash(&mut k);
        Ok(Image {
            gh,
            gw,
            patches,
            merge: m,
            key: k.key(),
            tiles: None,
            slices: None,
            marks: Some(cut.marks),
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named: None,
        })
    }

    /// An image's bytes as Pixtral's processor reads them (`PixCut`): decoded, resized, normalized, cut into patches in its blocks' order.
    fn image_pixtral(&self, bytes: &[u8], cut: PixCut) -> Result<Image> {
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        let (p, m) = (self.patch, self.merge);
        let block = p * m;
        // (the processor's arithmetic: the ratio of each side to the longest in f64, both sides divided by the larger and floored where it is past 1)
        let ratio = (h as f64 / cut.longest as f64).max(w as f64 / cut.longest as f64);
        let (sh, sw) = if ratio > 1.0 { ((h as f64 / ratio).floor() as usize, (w as f64 / ratio).floor() as usize) } else { (h, w) };
        if sh == 0 || sw == 0 {
            return err(format!("an image of {w} x {h}: a side of no pixels once its longest side is {}", cut.longest));
        }
        let (nh, nw) = (sh.div_ceil(block) * block, sw.div_ceil(block) * block);
        let rgb = resize(&rgb, w, h, nw, nh);
        let (gh, gw) = (nh / p, nw / p);
        let mut patches = Vec::with_capacity(gh * gw * 3 * p * p);
        let px = |c: usize, y: usize, x: usize| bf16((rgb[(y * nw + x) * 3 + c] as f32 - cut.mean[c]) / cut.std[c]);
        for br in 0..gh / m {
            for bc in 0..gw / m {
                for ir in 0..m {
                    for ic in 0..m {
                        let (r, c) = ((br * m + ir) * p, (bc * m + ic) * p);
                        for ch in 0..3 {
                            for y in 0..p {
                                patches.extend((0..p).map(|x| px(ch, r + y, c + x)));
                            }
                        }
                    }
                }
            }
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, cut.longest, "pixtral").hash(&mut k);
        Ok(Image {
            gh,
            gw,
            patches,
            merge: m,
            key: k.key(),
            tiles: None,
            slices: None,
            marks: Some(cut.marks),
            clip: None,
            newline: false,
            lines: true,
            page: None,
            named: None,
        })
    }

    /// The image bounds of the model in `dir` whose tower cuts an image as `cut`: the image processor's settings (preprocessor_config.json, else
    /// processor_config.json's `image_processor`: LFM3-VL's release has the one file), which must be the Qwen-VL processors' (the patches the tower's,
    /// the mean and deviation 0.5, bicubic; Cosmos3-Edge's file says the same), or Ling 3's (`BailingMM2ImageProcessor`: the same resize between its own `min_pixels` and `max_pixels`, which
    /// its constructor reads and its `size` not, then a mean and a deviation a channel: `Prep::norm`) or dots3.note's (the same, by its own keys);
    /// `max_pixels` lowers the top bound.
    fn load_cut(dir: &Path, cut: &crate::runtime::kinds::Patches, image_token: u32, place: &'static str, max_pixels: Option<usize>) -> Result<Prep> {
        let (p, mut pc) = settings(dir)?;
        // (dots3.note's file keeps its image processor's settings under `vision_config`, beside its audio's; its processor is Ling 3's kind, one resize
        // between `min_pixels` and `max_pixels` as Pillow does it, then a mean and a deviation a channel)
        let nested = pc.get("vision_config").filter(|v| v.as_object().is_some()).cloned();
        let dots = nested.is_some();
        if let Some(v) = nested {
            pc = v;
        }
        let num = |k: &str| pc.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let size = |k: &str| pc.get("size").and_then(|s| s.get(k)).and_then(Value::as_u64).map(|x| x as usize);
        if num("patch_size") != Some(cut.patch)
            || num("merge_size") != Some(cut.merge)
            || num("temporal_patch_size").is_some_and(|t| t != cut.frames)
            || cut.channels != 3
        {
            return err(format!(
                "{}: patches other than the tower's ({} x {} in blocks of {} x {}, {} frames, RGB): not supported",
                p.display(),
                cut.patch,
                cut.patch,
                cut.merge,
                cut.merge,
                cut.frames
            ));
        }
        let class = pc.get("image_processor_type").and_then(Value::as_str);
        let ling = dots || class == Some("BailingMM2ImageProcessor");
        if dots && (class.is_some_and(|c| c != "Qwen2VLImageProcessor") || pc.get("pre_pixel_shuffle").and_then(Value::as_bool) == Some(false)) {
            return err(format!("{}: vision_config: a processor other than Qwen2-VL's with a block's patches one after another: not supported", p.display()));
        }
        let three = |k: &str| -> Option<[f64; 3]> {
            let a = pc.get(k)?.as_array()?;
            let v = a.iter().map(|x| if let Value::Number(n) = x { n.parse::<f64>().ok() } else { None }).collect::<Option<Vec<f64>>>()?;
            <[f64; 3]>::try_from(v).ok()
        };
        let norm = match (three("image_mean"), three("image_std")) {
            (Some(m), Some(d)) if m == [0.5; 3] && d == [0.5; 3] && !ling => None,
            (Some(m), Some(d)) if ling && d.iter().all(|&x| x > 0.0) => Some((m.map(|x| x as f32), d.map(|x| x as f32))),
            _ => return err(format!("{}: a mean or deviation other than 0.5: not supported", p.display())),
        };
        if pc.get("rescale_factor").is_some_and(|x| !matches!(x, Value::Number(n) if n.parse::<f64>().is_ok_and(|x| (x - 1.0 / 255.0).abs() < 1e-12))) && ling {
            return err(format!("{}: a rescale other than 1 / 255: not supported", p.display()));
        }
        // (the resize is bicubic, PIL's 3, where the file says one; a rescale other than 1 / 255 is not the normalization here. Hy4's processor resizes
        // bicubic whatever its file says, as its reference did)
        let bicubic_always = class == Some("HYV4VLImageProcessor");
        if num("resample").is_some_and(|r| r != 3 && !bicubic_always)
            || ["do_resize", "do_rescale", "do_normalize"].iter().any(|k| pc.get(k).and_then(Value::as_bool) == Some(false))
        {
            return err(format!("{}: a resize that is not bicubic, or a step of the processor turned off: not supported", p.display()));
        }
        let (lo, hi) = match ling {
            // (its processor has no bounds of its own)
            true if dots => match (num("min_pixels"), num("max_pixels")) {
                (Some(lo), Some(hi)) => (lo, hi),
                _ => return err(format!("{}: vision_config: no min_pixels and max_pixels", p.display())),
            },
            true => (num("min_pixels").unwrap_or(4096), num("max_pixels").unwrap_or(1_310_720)),
            false => (size("shortest_edge").unwrap_or(65536), size("longest_edge").unwrap_or(16_777_216)),
        };
        let hi = max_pixels.map_or(hi, |m| m.min(hi)).max(lo);
        Ok(Prep {
            min_pixels: lo,
            max_pixels: hi,
            image_token,
            patch: cut.patch,
            merge: cut.merge,
            frames: cut.frames,
            place,
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// `load_stages` for a tower of tiles (`kinds::Tiles`): the image processor's settings must be the LLaVA-NeXT processor's with the tower's tiles
    /// (its grids the description's, its size and its crop a tile, the mean and deviation 0.5, bicubic, no step turned off). An image's pixels are
    /// bounded by the grids, not by a count asked: `max_pixels` is the most a grid and the base tile hold.
    fn load_tiles(dir: &Path, t: &crate::runtime::kinds::TowerDesc, tiles: &crate::runtime::kinds::Tiles, per: usize) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let pair = |v: &Value| -> Option<(usize, usize)> {
            let a = v.as_array().filter(|a| a.len() == 2)?;
            Some((a[0].as_u64()? as usize, a[1].as_u64()? as usize))
        };
        let grids: Option<Vec<(usize, usize)>> = pc.get("image_grid_pinpoints").and_then(Value::as_array).and_then(|a| a.iter().map(pair).collect());
        let square = |k: &str| {
            let s = pc.get(k)?;
            let side = |d: &str| s.get(d).and_then(Value::as_u64).map(|x| x as usize);
            (side("height") == side("width")).then(|| side("height")).flatten()
        };
        let halves = |k: &str| {
            pc.get(k)
                .and_then(Value::as_array)
                .is_some_and(|a| a.len() == 3 && a.iter().all(|x| matches!(x, Value::Number(n) if n.parse::<f64>().ok() == Some(0.5))))
        };
        let off = ["do_resize", "do_rescale", "do_normalize", "do_pad", "do_convert_rgb"].iter().any(|k| pc.get(k).and_then(Value::as_bool) == Some(false));
        let class = pc.get("image_processor_type").and_then(Value::as_str);
        if class.is_some_and(|c| c != "LlavaNextImageProcessor")
            || grids.as_ref() != Some(&tiles.grids)
            || square("size") != Some(tiles.side)
            || square("crop_size").is_some_and(|c| c != tiles.side)
            || !halves("image_mean")
            || !halves("image_std")
            || pc.get("resample").and_then(Value::as_u64).is_some_and(|r| r != 3)
            || off
            || t.patches.channels != 3
            || t.patches.frames != 1
            || t.patches.merge != 1
        {
            return err(format!(
                "{}: not the tile processor of this tower (tiles of {} pixels in the description's {} grids, a mean and deviation of 0.5, bicubic, every step on): not supported",
                p.display(),
                tiles.side,
                tiles.grids.len()
            ));
        }
        let most = tiles.grids.iter().map(|g| g.0 * g.1).max().unwrap_or(0) + tiles.side * tiles.side;
        Ok(Prep {
            min_pixels: tiles.side * tiles.side,
            max_pixels: most,
            image_token: t.splice.image_token,
            patch: t.patches.patch,
            merge: 1,
            frames: 1,
            place: t.splice.place,
            tiles: Some((tiles.clone(), per)),
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// `load_stages` for a tower of slices (`kinds::Slices`): the image processor's settings (preprocessor_config.json) must be MiniCPM-V's with the
    /// description's slices (its `max_slice_nums` and `scale_resolution`, patches of the tower's size, a mean and deviation of 0.5, bicubic, the
    /// tower's mode: "16x" where it has a window merge, "4x" where it has none (unsaid, the processor class's default: MiniCPM-OCR's "4x", MiniCPM-V's
    /// "16x"), a small image grown to its crop (MiniCPM-OCR's `small_image_upsize` "always"), slicing and every step on); where `use_image_id` is not
    /// turned off, the tokenizer's image id marks and digits (tokenizer.json); where the description has no marks, the tokenizer's (`slice_marks`). An
    /// image's pixels are bounded by its crops (`max_pixels`: room for each of the most crops at twice the area a crop is fitted to).
    fn load_slices(dir: &Path, t: &crate::runtime::kinds::TowerDesc, s: &crate::runtime::kinds::Slices) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let num = |k: &str| pc.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let halves = |k: &str| {
            pc.get(k).is_none_or(|v| {
                v.as_array().is_some_and(|a| a.len() == 3 && a.iter().all(|x| matches!(x, Value::Number(n) if n.parse::<f64>().ok() == Some(0.5))))
            })
        };
        let off = ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb", "slice_mode"].iter().any(|k| pc.get(k).and_then(Value::as_bool) == Some(false));
        let cell = s.cell(t.patches.patch);
        let window = t.layers.iter().any(|l| matches!(l.mixer, crate::runtime::kinds::TowerMixer::WindowMerge { .. }));
        let ocr = pc.get("image_processor_type").and_then(Value::as_str) == Some("MiniCPMOcrImageProcessor");
        let mode = pc.get("downsample_mode").and_then(Value::as_str).unwrap_or(if ocr { "4x" } else { "16x" });
        let mode_ok = if window { mode == "16x" && cell == 4 } else { mode == "4x" && cell == 2 };
        if num("max_slice_nums").is_some_and(|m| m != s.most)
            || num("scale_resolution").is_some_and(|r| r != s.scale)
            || num("patch_size").is_some_and(|x| x != t.patches.patch)
            || !mode_ok
            || pc.get("small_image_upsize").is_some_and(|m| m.as_str() != Some("always"))
            || pc.get("resample").and_then(Value::as_u64).is_some_and(|r| r != 3)
            || !halves("image_mean")
            || !halves("image_std")
            || off
            || t.patches.channels != 3
            || t.patches.frames != 1
            || s.block != t.patches.patch * cell
        {
            return err(format!(
                "{}: not the slicing processor of this tower (crops of about {} x {} pixels, up to {} slices, patches of {}, a mean and deviation of 0.5, bicubic, the \"{}\" mode, small images grown, every step on): not supported",
                p.display(),
                s.scale,
                s.scale,
                s.most,
                t.patches.patch,
                if window { "16x" } else { "4x" }
            ));
        }
        let numbered = match pc.get("use_image_id").and_then(Value::as_bool) {
            Some(false) => None,
            _ => Some(numbered(dir)?),
        };
        let mut s = s.clone();
        if s.marks.is_none() {
            s.marks = Some(slice_marks(dir)?);
        }
        Ok(Prep {
            min_pixels: s.block * s.block,
            max_pixels: (s.most + 1) * 2 * s.scale * s.scale,
            image_token: t.splice.image_token,
            patch: t.patches.patch,
            merge: cell,
            frames: 1,
            place: t.splice.place,
            tiles: None,
            slices: Some((s, numbered)),
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// `load_stages` for a tower whose patches are a frame's channels in turn (`kinds::Patches::frame_major`: Muse Spark's): the image processor's settings
    /// (processor_config.json's `image_processor`, else preprocessor_config.json) must be Muse Glimmer's processor's with the tower's patches (its
    /// `patch_size`, `merge_size` and `temporal_patch_size`), a mean and deviation of 0.5, Lanczos (PIL's 1) and every step on; an image is at most
    /// `max_image_tokens` tokens (4,096 where unsaid), fewer where `max_pixels` (pixels of whole blocks) says so; the marks around its tokens are the
    /// tokenizer's tokens of the splice's (tokenizer.json).
    fn load_tokens(dir: &Path, t: &crate::runtime::kinds::TowerDesc, max_pixels: Option<usize>) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let num = |k: &str| pc.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let halves = |k: &str| {
            pc.get(k)
                .and_then(Value::as_array)
                .is_some_and(|a| a.len() == 3 && a.iter().all(|x| matches!(x, Value::Number(n) if n.parse::<f64>().ok() == Some(0.5))))
        };
        let off = ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"].iter().any(|k| pc.get(k).and_then(Value::as_bool) == Some(false));
        let class = pc.get("image_processor_type").and_then(Value::as_str);
        let cut = &t.patches;
        if class.is_some_and(|c| c != "MuseGlimmerImageProcessor")
            || num("patch_size").is_some_and(|x| x != cut.patch)
            || num("merge_size").is_some_and(|x| x != cut.merge)
            || num("temporal_patch_size").is_some_and(|x| x != cut.frames)
            || pc.get("resample").and_then(Value::as_u64).is_some_and(|r| r != 1)
            || !halves("image_mean")
            || !halves("image_std")
            || off
            || cut.channels != 3
        {
            return err(format!(
                "{}: not the processor of this tower (Muse Glimmer's: patches of {} in blocks of {}, {} frames, a mean and deviation of 0.5, Lanczos, every step on): not supported",
                p.display(),
                cut.patch,
                cut.merge,
                cut.frames
            ));
        }
        let block = cut.patch * cut.merge;
        let said = num("max_image_tokens").unwrap_or(4096);
        let most = max_pixels.map_or(said, |m| said.min(m / (block * block))).max(1);
        let marks = match t.splice.marks {
            None => None,
            Some([a, b]) => {
                let (ta, tb) = (added_token(dir, a)?, added_token(dir, b)?);
                Some([ta, tb])
            }
        };
        Ok(Prep {
            min_pixels: block * block,
            max_pixels: most * block * block,
            image_token: t.splice.image_token,
            patch: cut.patch,
            merge: cut.merge,
            frames: cut.frames,
            place: t.splice.place,
            tiles: None,
            slices: None,
            tokens: Some(TokenCut { most, marks }),
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// An image's bytes as a tower sized by tokens reads them (`TokenCut`): decoded, resized whole to its grid of blocks (`token_grid`, Lanczos), normalized,
    /// cut into patches in its blocks, each patch's frames in turn and a frame's channels in turn.
    fn image_tokens(&self, bytes: &[u8], cut: TokenCut) -> Result<Image> {
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        let (p, m) = (self.patch, self.merge);
        if w == 0 || h == 0 {
            return err(format!("an image of {w} x {h}"));
        }
        let (bh, bw) = token_grid(h, w, p * m, cut.most)
            .ok_or_else(|| Error(format!("an image of {w} x {h}: no grid of blocks fits the {} an image may have here", cut.most)))?;
        let (nh, nw) = (bh * p * m, bw * p * m);
        let rgb = resize_with(&rgb, w, h, nw, nh, Resample::Lanczos);
        let (gh, gw) = (nh / p, nw / p);
        let mut patches = Vec::with_capacity(gh * gw * 3 * self.frames * p * p);
        let px = |c: usize, y: usize, x: usize| bf16((rgb[(y * nw + x) * 3 + c] as f32 - 127.5) / 127.5);
        for br in 0..gh / m {
            for bc in 0..gw / m {
                for ir in 0..m {
                    for ic in 0..m {
                        let (r, c) = ((br * m + ir) * p, (bc * m + ic) * p);
                        for _ in 0..self.frames {
                            for ch in 0..3 {
                                for y in 0..p {
                                    patches.extend((0..p).map(|x| px(ch, r + y, c + x)));
                                }
                            }
                        }
                    }
                }
            }
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, cut.most, "tokens").hash(&mut k);
        Ok(Image {
            gh,
            gw,
            patches,
            merge: m,
            key: k.key(),
            tiles: None,
            slices: None,
            marks: cut.marks,
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named: None,
        })
    }

    /// How the images are read, in words for the lines a loading model writes.
    pub fn said(&self) -> String {
        let most = self.most_tokens();
        match (&self.tiles, &self.slices) {
            _ if self.views.is_some() => {
                let c = self.views.expect("matched");
                let alone = if c.each { "" } else { " of an image alone in its prompt" };
                format!("as an overview of {0} x {0} pixels and up to {1} crops of {2} x {2}{alone}, up to {most} tokens an image", c.whole, c.most, c.side)
            }
            _ if self.crops.is_some() => {
                let c = self.crops.expect("matched");
                format!("as an overview of {0} x {0} pixels and crops of {1} x {1}, up to {most} tokens an image", c.whole, c.side)
            }
            _ if self.pages.is_some() => {
                let cut = self.pages.as_ref().expect("matched");
                format!("as pages of up to {} tiles of {1} x {1} pixels, up to {most} tokens each", cut.most_tiles(), cut.side)
            }
            (Some((t, _)), _) => format!("as tiles of {0} x {0} pixels, up to {most} tokens each", t.side),
            (_, Some((s, _))) => {
                format!("as a thumbnail and up to {} slices of about {1} x {1} pixels each, up to {most} tokens an image", s.most, s.scale)
            }
            (None, None) => format!("up to {} pixels each ({most} tokens)", self.max_pixels),
        }
    }

    /// The most tokens an image is in the text.
    pub fn most_tokens(&self) -> usize {
        if let Some(c) = &self.tokens {
            return c.most;
        }
        if let Some(c) = &self.glm {
            return c.most;
        }
        if let Some(c) = &self.grid {
            return c.most / (self.merge * self.merge);
        }
        if let Some(c) = &self.views {
            return c.most_tokens(self.patch * crate::runtime::kinds::DeepStem::CELL);
        }
        if let Some(c) = &self.pages {
            let side = c.fine.unwrap_or(c.per).max(c.per);
            return c.most_tiles() * side * side;
        }
        // (Pixtral's: the most blocks a side, a row's mark beside its blocks)
        if let Some(c) = &self.pixtral {
            let side = c.longest.div_ceil(self.patch * self.merge);
            return side * (side + 1);
        }
        if let Some((s, _)) = &self.slices {
            let cell = s.cell(self.patch);
            return self.max_pixels / (self.patch * self.patch * cell * cell);
        }
        match &self.tiles {
            // (a grid's rows whole, each with its newline, and the base tile's)
            Some((t, per)) => {
                let side = t.side / per;
                per * per + t.grids.iter().map(|g| (g.0 / side) * (g.1 / side + 1)).max().unwrap_or(0)
            }
            None => self.max_pixels / (self.patch * self.patch * self.merge * self.merge),
        }
    }

    /// An image's bytes as a tower of tiles reads them: the base tile and the grid's tiles (`kinds::Tiles`), each normalized and cut into patches in
    /// row order.
    fn image_tiles(&self, bytes: &[u8], tiles: &crate::runtime::kinds::Tiles, per: usize) -> Result<Image> {
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        let (side, p) = (tiles.side, self.patch);
        shaped(w, h)?;
        if side % p != 0 {
            return err(format!("an image of {w} x {h} for tiles of {side} pixels in patches of {p}"));
        }
        let grid = best_grid(h, w, &tiles.grids).ok_or_else(|| Error(format!("an image of {w} x {h}: no grid of tiles takes it")))?;
        if grid.0 % side != 0 || grid.1 % side != 0 {
            return err(format!("a grid of {} x {} pixels, where a tile is {side}", grid.0, grid.1));
        }
        let (nh, nw) = fitted(h, w, grid);
        let fit = resize(&rgb, w, h, nw, nh);
        let (top, left) = ((grid.0 - nh) / 2, (grid.1 - nw) / 2);
        // (the grid's canvas: black, the fitted image centred, the odd pixel of a padding after it)
        let mut canvas = vec![0u8; grid.0 * grid.1 * 3];
        for y in 0..nh {
            let to = ((top + y) * grid.1 + left) * 3;
            canvas[to..to + nw * 3].copy_from_slice(&fit[y * nw * 3..(y + 1) * nw * 3]);
        }
        let base = resize(&rgb, w, h, side, side);
        let (tr, tc, g) = (grid.0 / side, grid.1 / side, side / p);
        let mut patches = Vec::with_capacity((1 + tr * tc) * g * g * 3 * p * p);
        let mut cut = |src: &[u8], stride: usize, y0: usize, x0: usize| {
            for pr in 0..g {
                for pc in 0..g {
                    for ch in 0..3 {
                        for y in 0..p {
                            let row = ((y0 + pr * p + y) * stride + x0 + pc * p) * 3 + ch;
                            patches.extend((0..p).map(|x| bf16((src[row + x * 3] as f32 - 127.5) / 127.5)));
                        }
                    }
                }
            }
        };
        cut(&base, side, 0, 0);
        for r in 0..tr {
            for c in 0..tc {
                cut(&canvas, grid.1, r * side, c * side);
            }
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, side, tiles.grids.len()).hash(&mut k);
        let keep = kept(h, w, tr * per, tc * per);
        Ok(Image {
            gh: (1 + tr * tc) * g,
            gw: g,
            patches,
            merge: 1,
            key: k.key(),
            tiles: Some(TileGrid { rows: tr, cols: tc, per, keep }),
            slices: None,
            marks: None,
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named: None,
        })
    }

    /// An image's bytes as a tower of slices reads them (`kinds::Slices`): the thumbnail and the slices, each normalized and cut into patches in the
    /// blocks' order the description says; its place in the text.
    fn image_slices(&self, bytes: &[u8], s: &crate::runtime::kinds::Slices, numbered: Option<Numbered>) -> Result<Image> {
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        let (p, cell, marks) = (self.patch, s.cell(self.patch), s.marks()?);
        shaped(w, h)?;
        if s.block != cell * p || !matches!(cell, 2 | 4) {
            return err(format!("an image of {w} x {h} for crops in blocks of {} pixels in patches of {p}", s.block));
        }
        let grid = sliced_grid(h, w, s.most, s.scale);
        let (th, tw) = best_resize(h as f64, w as f64, s.scale, s.block, grid.is_none());
        let mut crops: Vec<(Vec<u8>, usize, usize)> = vec![(resize(&rgb, w, h, tw, th), th, tw)];
        if let Some((gy, gx)) = grid {
            let (rh, rw) = refine_size(h, w, (gy, gx), s.scale, s.block);
            let whole = resize(&rgb, w, h, rw, rh);
            let (ph, pw) = (rh / gy, rw / gx);
            for i in 0..gy {
                for j in 0..gx {
                    let mut c = Vec::with_capacity(ph * pw * 3);
                    for y in 0..ph {
                        let at = ((i * ph + y) * rw + j * pw) * 3;
                        c.extend_from_slice(&whole[at..at + pw * 3]);
                    }
                    crops.push((c, ph, pw));
                }
            }
        }
        let pixels: usize = crops.iter().map(|(_, ch, cw)| ch * cw).sum();
        if pixels > self.max_pixels {
            return err(format!("an image of {w} x {h}: its crops are {pixels} pixels, more than the {} an image may be here", self.max_pixels));
        }
        let mut patches = Vec::with_capacity(pixels * 3);
        let mut grids = Vec::with_capacity(crops.len());
        for (c, ch, cw) in &crops {
            let (gh, gw) = (ch / p, cw / p);
            for (r, col) in slice_places(gh, gw, cell) {
                for k in 0..3 {
                    for y in 0..p {
                        let row = ((r * p + y) * cw + col * p) * 3 + k;
                        patches.extend((0..p).map(|x| bf16((c[row + x * 3] as f32 - 127.5) / 127.5)));
                    }
                }
            }
            grids.push((gh, gw));
        }
        // (its place in the text: the thumbnail between the image's marks, then each row of slices, rows apart by the newline)
        let run = |n: usize| std::iter::repeat_n(self.image_token, n);
        let tokens = |(r, c): (usize, usize)| r * c / (cell * cell);
        let mut text = vec![marks.image[0]];
        text.extend(run(tokens(grids[0])));
        text.push(marks.image[1]);
        let (gy, gx) = grid.unwrap_or((0, 0));
        for i in 0..gy {
            if i > 0 {
                text.push(marks.newline);
            }
            for &(r, c) in &grids[1 + i * gx..1 + (i + 1) * gx] {
                text.push(marks.slice[0]);
                text.extend(run(tokens((r, c))));
                text.push(marks.slice[1]);
            }
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, s.scale, s.most, cell).hash(&mut k);
        let n = grids.iter().map(|g| g.0 * g.1).sum();
        Ok(Image {
            gh: n,
            gw: 1,
            patches,
            merge: cell,
            key: k.key(),
            tiles: None,
            slices: Some(SliceGrid { crops: grids, grid: (gy, gx), text, numbered, cell, lined: false }),
            marks: None,
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named: None,
        })
    }

    /// An image's bytes as the tower reads them: decoded, resized, normalized, cut into patches.
    pub fn image(&self, bytes: &[u8]) -> Result<Image> {
        self.image_among(bytes, 1)
    }

    /// `image` of one of a prompt's `count` images, which some processors read otherwise (`kinds::Views::each`).
    pub fn image_among(&self, bytes: &[u8], count: usize) -> Result<Image> {
        if let Some(cut) = self.views {
            return self.image_views(bytes, cut, count);
        }
        if let Some(cut) = &self.pages {
            return self.image_page(bytes, cut);
        }
        if let Some(cut) = self.crops {
            return self.image_crops(bytes, cut);
        }
        if let Some(cut) = &self.navit {
            return self.image_navit(bytes, cut);
        }
        if self.padded {
            return self.image_padded(bytes);
        }
        if let Some(cut) = self.glm {
            return self.image_glm(bytes, cut);
        }
        if let Some(cut) = self.pixtral {
            return self.image_pixtral(bytes, cut);
        }
        if let Some(cut) = self.grid {
            return self.image_grid(bytes, cut);
        }
        if let Some(cut) = self.tokens {
            return self.image_tokens(bytes, cut);
        }
        if let Some((s, numbered)) = &self.slices {
            return self.image_slices(bytes, s, *numbered);
        }
        if let Some((tiles, per)) = &self.tiles {
            return self.image_tiles(bytes, tiles, *per);
        }
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        let (p, m) = (self.patch, self.merge);
        shaped(w, h)?;
        let (lh, lw) = if self.channel_last { grown(h, w, p * m) } else { (h, w) };
        let (nh, nw) = smart_resize(lh, lw, self.min_pixels, self.max_pixels, p * m)?;
        let rgb = if self.norm.is_some() { resize_pillow(&rgb, w, h, nw, nh) } else { resize(&rgb, w, h, nw, nh) };
        let (gh, gw) = (nh / p, nw / p);
        let mut patches = Vec::with_capacity(gh * gw * 3 * self.frames * p * p);
        let px = |c: usize, y: usize, x: usize| {
            let v = rgb[(y * nw + x) * 3 + c];
            bf16(match (&self.norm, &self.fused) {
                (Some((mean, std)), _) => ((v as f64 * (1.0 / 255.0)) as f32 - mean[c]) / std[c],
                (None, Some((mean, std))) => (v as f32 - mean[c]) / std[c],
                (None, None) => (v as f32 - 127.5) / 127.5,
            })
        };
        for br in 0..gh / m {
            for bc in 0..gw / m {
                for ir in 0..m {
                    for ic in 0..m {
                        let (r, c) = ((br * m + ir) * p, (bc * m + ic) * p);
                        if self.channel_last {
                            patches.extend((0..p * p * 3).map(|i| px(i % 3, r + i / 3 / p, c + i / 3 % p)));
                            continue;
                        }
                        for ch in 0..3 {
                            for _ in 0..self.frames {
                                for y in 0..p {
                                    patches.extend((0..p).map(|x| px(ch, r + y, c + x)));
                                }
                            }
                        }
                    }
                }
            }
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, self.min_pixels, self.max_pixels).hash(&mut k);
        Ok(Image {
            gh,
            gw,
            patches,
            merge: m,
            key: k.key(),
            tiles: None,
            slices: None,
            marks: None,
            clip: None,
            newline: self.newline,
            lines: false,
            page: None,
            named: None,
        })
    }
}

/// The most pixels a longest side `size.longest_edge` lets an image have, as the image processor of the release in `dir` says it (Pixtral's): None where
/// there is no processor or it bounds an image another way.
pub fn longest_edge_pixels(dir: &Path) -> Option<usize> {
    let edge = settings(dir).ok()?.1.get("size")?.get("longest_edge")?.as_u64()? as usize;
    edge.checked_mul(edge).filter(|&n| n > 0).map(|n| n.min(crate::pixels::MAX_PIXELS))
}

/// The image processor's settings of the model in `dir`: preprocessor_config.json, else processor_config.json's `image_processor` (LFM3-VL's and
/// Granite Vision's releases have the one file); the file they came from.
fn settings(dir: &Path) -> Result<(std::path::PathBuf, Value)> {
    let (p, q) = (dir.join("preprocessor_config.json"), dir.join("processor_config.json"));
    match (std::fs::read_to_string(&p), std::fs::read_to_string(&q)) {
        (Ok(t), _) => {
            let v = json::parse(&t).map_err(|e| Error(format!("{}: {e}", p.display())))?;
            Ok((p, v))
        }
        (Err(_), Ok(t)) => {
            let all = json::parse(&t).map_err(|e| Error(format!("{}: {e}", q.display())))?;
            match all.get("image_processor") {
                Some(ip @ Value::Object(_)) => Ok((q, ip.clone())),
                _ => err(format!("{}: no image_processor, where the checkpoint has a vision tower", q.display())),
            }
        }
        (Err(_), Err(_)) => err(format!("{}: missing, where the checkpoint has a vision tower", p.display())),
    }
}

/// f32 to bf16, round to nearest even.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
}

// ---- the bytes of an image ------------------------------------------------------------------------------------------------------------------------------------------------------------

/// The bytes an image URL names: a data: URL's (base64), or an http(s) URL's body (up to 5 redirects), as the operator's media settings let it (`media`). Other
/// schemes (a file on this computer) are refused, and so is any host that is not a public address (this computer, the LAN, link-local, a cloud's metadata
/// service) unless the operator lets them in: any client of the API names the URL, and the server must not fetch on its behalf what the client could not reach
/// itself.
pub fn fetch(url: &str) -> Result<Vec<u8>> {
    fetch_with(url, &media())
}

/// `fetch` with the media settings `m`: its hosts (each hop's), its private addresses, its time for the whole fetch and its bytes.
pub fn fetch_with(url: &str, m: &Media) -> Result<Vec<u8>> {
    fetch_routed(url, m, &crate::net::route)
}

/// The bytes a clip's URL names (an `audio_url` part's, an `input_audio` part's data URL), as `fetch_with` fetches an image's: the same hosts, private
/// addresses and time, its bytes within the operator's bound and a clip's (`audio::MAX_BYTES`), whichever is less.
pub fn fetch_clip(url: &str, m: &Media) -> Result<Vec<u8>> {
    let m = Media { max_bytes: m.max_bytes.min(crate::audio::MAX_BYTES), ..m.clone() };
    fetch_kind(url, &m, &crate::net::route, "clip")
}

/// `fetch_with`, each hop's address through the proxy `route` gives it (the environment's, `net::route`; a test's).
fn fetch_routed(url: &str, m: &Media, route: &dyn Fn(&str) -> std::result::Result<Option<crate::net::Via>, String>) -> Result<Vec<u8>> {
    fetch_kind(url, m, route, "image")
}

/// `fetch_routed` of an image or a clip (`what`), said so in its errors.
fn fetch_kind(url: &str, m: &Media, route: &dyn Fn(&str) -> std::result::Result<Option<crate::net::Via>, String>, what: &str) -> Result<Vec<u8>> {
    let (size, a_what) = if what == "image" { ("Image size", "an image") } else { ("Audio size", "a clip") };
    let url = url.trim();
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or_else(|| Error("a data URL with no data".into()))?;
        if !meta.ends_with(";base64") {
            return err("a data URL that is not base64");
        }
        let b = base64_within(data, MAX_BYTES, a_what)?;
        if b.len() > m.max_bytes {
            return err(format!("{size} {} bytes exceeds maximum allowed size of {} bytes", b.len(), m.max_bytes));
        }
        return Ok(b);
    }
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        let shown: String = url.chars().take(40).collect();
        return err(format!("{a_what} URL that is neither data: nor http(s): {shown}"));
    }
    // (redirects followed here, one at a time, so that every hop's host is checked)
    // (the addresses a name resolves to are checked where the connection is made, not in an earlier lookup: a name whose DNS answers a public address to the check and a private one to the connection (DNS rebinding) is not let through)
    // (through the environment's proxy for each hop's address, src/net.rs: the proxy then looks the name up, so the check where the connection is made
    // (`PublicOnly`) is of a direct connection alone, and through a proxy the check is `public_host`'s, before the request: the name is looked up here, every
    // address must be public, and a name this computer cannot look up is refused unless the operator's list of hosts names it. What stays open through a
    // proxy: the proxy looks the name up again, and a DNS that answers it otherwise than it answered here is not seen)
    // (one deadline for the whole of the fetch, every hop and the body: `m.timeout` from now, or what is left of the time its request's media have
    // together where that is less, `server::media::fetch_until`; each hop's call is given what is left of it)
    let until = crate::server::media::fetch_until(m.timeout);
    let agent_to = |via: Option<&crate::net::Via>, left: std::time::Duration| -> ureq::Agent {
        let config = crate::net::base(via).timeout_global(Some(left)).max_redirects(0).build();
        let connector = ureq::unversioned::transport::DefaultConnector::new();
        let resolver = ureq::unversioned::resolver::DefaultResolver::default();
        if m.allow_private || via.is_some() {
            ureq::Agent::with_parts(config, connector, resolver)
        } else {
            ureq::Agent::with_parts(config, connector, PublicOnly(resolver))
        }
    };
    let late = || {
        Error(format!(
            "the {what} at {}: not fetched within its time ({} s for a URL, its redirects and its body with it; a request's media together have twice that)",
            url.chars().take(80).collect::<String>(),
            m.timeout.as_secs()
        ))
    };
    let mut at = url.to_string();
    for _ in 0..=MAX_REDIRECTS {
        // (a request given up, its client gone, fetches no further)
        if crate::server::media::stop_asked() {
            return err(crate::server::media::GONE);
        }
        let left = until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return Err(late());
        }
        let via = route(&at).map_err(Error)?;
        let host = host_of(&at)?.0.to_ascii_lowercase();
        // (vLLM's allow-list of hosts, in its words: each hop's, so that a redirect does not leave it)
        if !m.domains.is_empty() && !m.domains.contains(&host) {
            return err(format!("The URL must be from one of the allowed domains: {:?}. Input URL domain: {host}", m.domains));
        }
        if !m.allow_private {
            public_host(&at, via.is_some(), !m.domains.is_empty())?;
        }
        let agent = agent_to(via.as_ref(), left);
        let timed_out = |e: &ureq::Error| matches!(e, ureq::Error::Timeout(_));
        let mut r = agent.get(&at).call().map_err(|e| if timed_out(&e) { late() } else { Error(format!("the {what} at {at}: {e}")) })?;
        if matches!(r.status().as_u16(), 301 | 302 | 303 | 307 | 308) {
            let to = r.headers().get("location").and_then(|v| v.to_str().ok()).unwrap_or("");
            if !(to.starts_with("http://") || to.starts_with("https://")) {
                return err(format!("the {what} at {at}: a redirect to {}", to.chars().take(40).collect::<String>()));
            }
            at = to.to_string();
            continue;
        }
        // (one byte past the bound read, so that an image past it is said as such; a piece at a time, so that a request given up stops here too)
        let (mut b, mut piece) = (Vec::new(), vec![0u8; 64 << 10]);
        let mut body = r.body_mut().with_config().limit((m.max_bytes + piece.len()) as u64 + 1).reader();
        while b.len() <= m.max_bytes {
            if crate::server::media::stop_asked() {
                return err(crate::server::media::GONE);
            }
            match std::io::Read::read(&mut body, &mut piece) {
                Ok(0) => break,
                Ok(n) => b.extend_from_slice(&piece[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) if std::time::Instant::now() >= until || e.kind() == std::io::ErrorKind::TimedOut => return Err(late()),
                Err(e) => return err(format!("the {what} at {at}: {e}")),
            }
        }
        if b.len() > m.max_bytes {
            return err(format!("the {what} at {at}: {size} exceeds maximum allowed size of {} bytes", m.max_bytes));
        }
        return Ok(b);
    }
    err(format!("the {what} at {url}: more than {MAX_REDIRECTS} redirects"))
}

/// The redirects a media URL's fetch follows, each hop's host checked (curl's and requests' are 50 and 30; vLLM's client, aiohttp's, 10).
pub const MAX_REDIRECTS: usize = 5;

/// A resolver that answers with the addresses of `R` only where all of them are public (`public_ip`): the connection goes to an address that was checked, since the connection takes its address from here.
#[derive(Debug)]
struct PublicOnly<R>(R);

impl<R: ureq::unversioned::resolver::Resolver> ureq::unversioned::resolver::Resolver for PublicOnly<R> {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: ureq::unversioned::transport::NextTimeout,
    ) -> std::result::Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
        let addrs = self.0.resolve(uri, config, timeout)?;
        match addrs.iter().find(|a| !public_ip(a.ip())) {
            Some(a) => Err(ureq::Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!("{} resolves to {}, an address on this computer or its network (only public addresses are fetched)", uri.host().unwrap_or(""), a.ip()),
            ))),
            None => Ok(addrs),
        }
    }
}

/// The host of an http(s) URL (an IPv6 address without its brackets) and its port (the scheme's where it names none); an error in words where it has none.
fn host_of(url: &str) -> Result<(&str, u16)> {
    let https = url.starts_with("https://");
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let hostport = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = hostport.rsplit_once('@').map_or(hostport, |(_, h)| h);
    let default = if https { 443 } else { 80 };
    let (host, port) = if let Some(h) = hostport.strip_prefix('[') {
        let (h, p) = h.split_once(']').ok_or_else(|| Error(format!("a bad host in {url}")))?;
        (h, p.strip_prefix(':').map_or(Ok(default), |p| p.parse::<u16>()).map_err(|_| Error(format!("a bad port in {url}")))?)
    } else if let Some((h, p)) = hostport.rsplit_once(':') {
        (h, p.parse::<u16>().map_err(|_| Error(format!("a bad port in {url}")))?)
    } else {
        (hostport, default)
    };
    if host.is_empty() {
        return err(format!("no host in {url}"));
    }
    Ok((host, port))
}

/// Refuses an http(s) URL unless every address its host resolves to is public (`public_ip`). `proxied`: the request goes through a proxy. A name this computer
/// cannot look up is refused there too, since nothing would have checked where it leads, unless `listed`: the operator's list of hosts (--allowed-media-domains)
/// names it, and the proxy looks it up.
fn public_host(url: &str, proxied: bool, listed: bool) -> Result<()> {
    let (host, port) = host_of(url)?;
    let addrs: Vec<IpAddr> = match (host, port).to_socket_addrs() {
        Ok(a) => a.map(|a| a.ip()).collect(),
        Err(_) if proxied && listed && host.parse::<IpAddr>().is_err() => return Ok(()),
        Err(_) if proxied => {
            return err(format!(
                "the image at {url}: this computer cannot look up its host, and through a proxy an image is fetched only from a host that was checked here \
                 (--allowed-media-domains names the hosts the proxy may look up itself; --media-allow-private-urls fetches from any)"
            ))
        }
        Err(e) => return err(format!("the host of {url}: {e}")),
    };
    if addrs.is_empty() || addrs.iter().any(|&ip| !public_ip(ip)) {
        return err(format!("the image at {url}: a host on this computer or its network (only public addresses are fetched)"));
    }
    Ok(())
}

/// A public unicast address: not loopback, private, link-local, carrier-grade NAT, multicast, broadcast, reserved, documentation or unspecified. Of IPv6 only what
/// is given out as global unicast (2000::/3), without the ranges in it that stand for something else: 6to4 (2002::/16), Teredo and the other protocol
/// assignments (2001::/23) and documentation. An address that holds an IPv4 one is judged by that: IPv4-mapped, NAT64's (64:ff9b::/96, how a network with
/// IPv6 alone reaches every IPv4 host, so it is not refused as a whole) and ISATAP's.
pub fn public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            !(v.is_unspecified()
                || v.is_loopback()
                || v.is_private()
                || v.is_link_local()
                || v.is_broadcast()
                || v.is_multicast()
                || v.is_documentation()
                || (o[0] == 100 && (o[1] & 0xC0) == 64)
                || o[0] == 0
                || o[0] >= 240
                || (o[0] == 192 && o[1] == 0 && o[2] == 0)
                || (o[0] == 192 && o[1] == 88 && o[2] == 99)
                || (o[0] == 198 && (o[1] & 0xFE) == 18))
        }
        IpAddr::V6(v) => {
            let s = v.segments();
            let inside = std::net::Ipv4Addr::from((u32::from(s[6]) << 16) | u32::from(s[7]));
            if v.to_ipv4_mapped().is_some() || s[..6] == [0x64, 0xFF9B, 0, 0, 0, 0] {
                return public_ip(IpAddr::V4(inside));
            }
            (s[0] & 0xE000) == 0x2000
                && s[0] != 0x2002
                && !(s[0] == 0x2001 && (s[1] < 0x0200 || s[1] == 0x0DB8))
                && !(s[0] == 0x3FFF && s[1] < 0x1000)
                && !((s[4] & 0xFDFF) == 0 && s[5] == 0x5EFE && !public_ip(IpAddr::V4(inside)))
        }
    }
}

/// What the fuzz target `image_grid` reaches (fuzz/fuzz_targets/image_grid.rs): the grids a picture of any size is given, which a tower is sized for.
pub mod fuzzing {
    /// `smart_resize` (the Qwen-VL-style towers' resize): the picture's size in pixels, a multiple of `factor` a side, or why it is refused.
    pub fn smart_resize(h: usize, w: usize, min_pixels: usize, max_pixels: usize, factor: usize) -> Result<(usize, usize), String> {
        super::smart_resize(h, w, min_pixels, max_pixels, factor).map_err(|e| e.msg)
    }
}

/// Standard base64 (padding and white space allowed), an image's: at most `MAX_BYTES`.
#[cfg(test)]
fn base64(s: &str) -> Result<Vec<u8>> {
    base64_within(s, MAX_BYTES, "an image")
}

/// Standard base64 (padding and white space allowed) of at most `most` bytes, `what` ("an image", "a clip") said where it is not.
pub(crate) fn base64_within(s: &str, most: usize, what: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((s.len() / 4 * 3).min(most + 3));
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return err(format!("{what}'s base64 with a character outside it")),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
        if out.len() > most {
            return err(format!("{what} of more than {} MB", most >> 20));
        }
    }
    Ok(out)
}

/// An image of `w` x `h` pixels of a shape the readers take: its longer side at most 200 times its shorter (the bound Qwen's processor has, `smart_resize`).
/// A strip a pixel wide resized to a tile's width would hold hundreds of times its own pixels.
fn shaped(w: usize, h: usize) -> Result<()> {
    if w == 0 || h == 0 || h.max(w) as f64 / h.min(w) as f64 > 200.0 {
        return err(format!("an image of {w} x {h}: its sides may differ 200 times at most"));
    }
    Ok(())
}

/// The RGB rows `rgb`, `w` pixels wide, with the alpha a pixel `alpha` laid on squares of 8 pixels of two grays, 204 where the square's row and column
/// are even together and 153 elsewhere (Inkling 2's processor's `convert_to_rgb`), each value to the nearest whole one.
fn on_squares(rgb: &mut [u8], alpha: &[u8], w: usize) {
    for (i, (px, &a)) in rgb.chunks_exact_mut(3).zip(alpha).enumerate() {
        let (a, back) = (u32::from(a), if (i / w / 8 + i % w / 8) % 2 == 0 { 204 } else { 153 });
        for v in px {
            *v = ((u32::from(*v) * a + back * (255 - a) + 127) / 255) as u8;
        }
    }
}

/// The size an image of `h` x `w` is taken at where it may be of `most` blocks of `block` pixels a side, a part of one counted whole: its own where it is
/// within them, else the largest of its shape that is (its longer side the most whole pixels, the other in proportion, a pixel at least).
fn padded_fit(h: usize, w: usize, block: usize, most: usize) -> (usize, usize) {
    let holds = |(h, w): (usize, usize)| h.div_ceil(block) * w.div_ceil(block) <= most;
    if holds((h, w)) {
        return (h, w);
    }
    let long = h.max(w);
    let at = |l: usize| (((h * l + long / 2) / long).max(1), ((w * l + long / 2) / long).max(1));
    let (mut lo, mut hi) = (1, long);
    // (`at(lo)` is within them, `at(hi)` is not; a pixel is a block, which is always within)
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if holds(at(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    at(lo)
}

/// The size Cosmos3-Edge's processor sizes an image of `h` x `w` by (GLM-4V's smart_resize's first step): the image's own, or where a side is under
/// `factor` both sides scaled by the larger of the two that bring a side to it, each cut to whole pixels.
fn grown(h: usize, w: usize, factor: usize) -> (usize, usize) {
    if h == 0 || w == 0 || (h >= factor && w >= factor) {
        return (h, w);
    }
    let scale = (factor as f64 / h as f64).max(factor as f64 / w as f64);
    ((h as f64 * scale) as usize, (w as f64 * scale) as usize)
}

/// The processor's smart_resize: each side rounded (half to even) to a multiple of `factor` (a block of patches: 32), then scaled down or up, keeping the aspect,
/// where the pixels are past the bounds. The processor's rounding can leave a grid past `max_pixels` where a side is under a block (a long thin picture's
/// short side raised to a block beside its long one): here the blocks are never more than the `max_pixels` / `factor`² a tower is sized for
/// (`Prep::most_tokens`), the longer side then lowered to the blocks that fit beside the other. Refused where no grid of a block a side fits.
fn smart_resize(h: usize, w: usize, min_pixels: usize, max_pixels: usize, factor: usize) -> Result<(usize, usize)> {
    shaped(w, h)?;
    let f = factor as f64;
    let (hf, wf) = (h as f64, w as f64);
    let (mut hb, mut wb) = ((hf / f).round_ties_even() * f, (wf / f).round_ties_even() * f);
    if hb * wb > max_pixels as f64 {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        hb = f.max((hf / beta / f).floor() * f);
        wb = f.max((wf / beta / f).floor() * f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    // (f64 to usize saturates: an absurd side is a huge count, held to the cap below)
    let most = max_pixels.checked_div(factor.saturating_mul(factor)).unwrap_or(0);
    let (bh, bw) = capped(hb as usize / factor.max(1), wb as usize / factor.max(1), most)
        .ok_or_else(|| Error(format!("an image of {w} x {h}: no grid of blocks of {factor} pixels fits the {max_pixels} pixels an image may be here")))?;
    Ok((bh * factor, bw * factor))
}

/// A grid of `a` x `b` blocks held to at most `most` blocks (`smart_resize`, `token_grid`, `patch_grid`): as it is where it fits, else its longer side lowered to the blocks that fit beside the
/// other (checked: a product past `usize` is past `most`). None where a side has no block, or a block a side does not fit.
fn capped(a: usize, b: usize, most: usize) -> Option<(usize, usize)> {
    let (a, b) = match a.checked_mul(b) {
        Some(n) if n <= most => (a, b),
        _ if a >= b => (most.checked_div(b).unwrap_or(0), b),
        _ => (a, most.checked_div(a).unwrap_or(0)),
    };
    (a >= 1 && b >= 1 && a.checked_mul(b).is_some_and(|n| n <= most)).then_some((a, b))
}

/// Muse Glimmer's processor's `smart_resize` (transformers' image_processing_muse_glimmer.py), its grid of blocks: an image of `h` x `w` pixels in blocks of
/// `block` pixels is h / block by w / block blocks, brought down keeping its shape to `most` blocks where it is more; of that size's whole numbers of
/// blocks above and below each side (none of them 0, no more than `most` blocks in all), the one whose shape is nearest the image's, the first of
/// those as near in the order Python's set of them gives (`py_set_order`); none: each side rounded (half to even), 1 at least. That last can be past
/// `most` (a long thin picture: its short side under a block raised to one beside its long side): the grid is then held to `most` blocks, its longer
/// side lowered to the blocks that fit beside the other (`capped`). None where no grid of a block fits (`most` 0).
pub fn token_grid(h: usize, w: usize, block: usize, most: usize) -> Option<(usize, usize)> {
    let (mut ih, mut iw) = (h as f64 / block as f64, w as f64 / block as f64);
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > most as f64 {
        ih = (most as f64 / ratio).powf(0.5);
        iw = ih * ratio;
    }
    let (fh, ch, fw, cw) = (ih.floor() as i64, ih.ceil() as i64, iw.floor() as i64, iw.ceil() as i64);
    let found: Vec<(i64, i64)> = py_set_order(&[(fh, fw), (fh, cw), (ch, fw), (ch, cw)])
        .into_iter()
        .filter(|&(a, b)| a >= 1 && b >= 1 && a.checked_mul(b).is_some_and(|n| n <= most as i64))
        .collect();
    let near = |&(a, b): &(i64, i64)| (a as f64 / b as f64 - h as f64 / w as f64).abs();
    let best = found.iter().fold(None, |best: Option<(i64, i64)>, g| match best {
        Some(b) if near(&b) <= near(g) => Some(b),
        _ => Some(*g),
    });
    let (a, b) = best.unwrap_or(((ih.round_ties_even() as i64).max(1), (iw.round_ties_even() as i64).max(1)));
    capped(a as usize, b as usize, most)
}

/// Pairs of small non-negative numbers in the order CPython's `list(set(pairs))` gives them (the processor's candidates' order, which picks among
/// those as near): each pair's tuple hash (CPython's xxHash-based `tuplehash`, a small number's hash itself), put in order in a table of 8 slots at
/// hash & 7 or, where that slot is taken, at the next place of CPython's probe (i = 5 i + 1 + perturb, perturb shifted 5 down each time), a pair
/// already there not again; the slots then read in order.
pub fn py_set_order(pairs: &[(i64, i64)]) -> Vec<(i64, i64)> {
    const P1: u64 = 11_400_714_785_074_694_791;
    const P2: u64 = 14_029_467_366_897_019_727;
    const P5: u64 = 2_870_177_450_012_600_261;
    let hash = |&(a, b): &(i64, i64)| -> u64 {
        let mut acc = P5;
        for lane in [a as u64, b as u64] {
            acc = acc.wrapping_add(lane.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        }
        let acc = acc.wrapping_add(2 ^ (P5 ^ 3_527_539));
        if acc == u64::MAX {
            1_546_275_796
        } else {
            acc
        }
    };
    let mut table: [Option<(i64, i64)>; 8] = [None; 8];
    for p in pairs {
        let h = hash(p);
        let (mut i, mut perturb) = ((h & 7) as usize, h);
        loop {
            match table[i] {
                None => {
                    table[i] = Some(*p);
                    break;
                }
                Some(q) if q == *p => break,
                Some(_) => {
                    perturb >>= 5;
                    i = ((i as u64).wrapping_mul(5).wrapping_add(1).wrapping_add(perturb) & 7) as usize;
                }
            }
        }
    }
    table.into_iter().flatten().collect()
}

/// A resize's filter: bicubic (a = -0.5, two pixels either side), Lanczos (a = 3, three either side) or bilinear (a triangle, one either side), each
/// widened by the scale where it shrinks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Resample {
    Bilinear,
    Bicubic,
    Lanczos,
}

/// The taps of each output pixel of an axis `inp` long resized to `out` by the filter `f` (bicubic, a = -0.5; Lanczos, sinc(x) sinc(x / 3) within 3,
/// sinc(x) = sin(pi x) / (pi x), PIL's; widened by the scale where it shrinks, as torchvision's antialiased resize has them): the first input pixel and
/// the weights, in int16 at the precision (bits) the largest weight allows.
fn taps_with(inp: usize, out: usize, f: Resample) -> (Vec<(usize, Vec<i16>)>, u32) {
    let rows = taps_f64(inp, out, f);
    let top = rows.iter().flat_map(|(_, w)| w).cloned().fold(0.0f64, f64::max);
    let mut prec = 0u32;
    while prec < 22 && ((0.5 + top * (1u64 << (prec + 1)) as f64) as i64) < (1 << 15) {
        prec += 1;
    }
    (rows.into_iter().map(|(x0, w)| (x0, w.iter().map(|&v| fixed(v, prec) as i16).collect())).collect(), prec)
}

/// A weight in fixed point of `prec` bits, half away from zero.
fn fixed(v: f64, prec: u32) -> i32 {
    let v = v * (1u64 << prec) as f64;
    (if v < 0.0 { -0.5 + v } else { 0.5 + v }) as i32
}

/// `taps_with` before the weights are rounded.
fn taps_f64(inp: usize, out: usize, f: Resample) -> Vec<(usize, Vec<f64>)> {
    let cubic = |x: f64| -> f64 {
        let (a, x) = (-0.5, x.abs());
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
        } else {
            0.0
        }
    };
    let sinc = |x: f64| -> f64 {
        if x == 0.0 {
            1.0
        } else {
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
    };
    let lanczos = |x: f64| -> f64 {
        if (-3.0..3.0).contains(&x) {
            sinc(x) * sinc(x / 3.0)
        } else {
            0.0
        }
    };
    let (half, filter): (f64, &dyn Fn(f64) -> f64) = match f {
        Resample::Bicubic => (2.0, &cubic),
        Resample::Lanczos => (3.0, &lanczos),
        Resample::Bilinear => (1.0, &|x: f64| (1.0 - x.abs()).max(0.0)),
    };
    let scale = inp as f64 / out as f64;
    let support = if scale >= 1.0 { half * scale } else { half };
    let most = (support as f32).ceil() as i64 * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut rows = Vec::with_capacity(out);
    for i in 0..out {
        let center = scale * (i as f64 + 0.5);
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xsize = (((center + support + 0.5) as i64).min(inp as i64) - xmin).clamp(0, most);
        let mut w: Vec<f64> = (0..xsize).map(|j| filter((j as f64 + xmin as f64 - center + 0.5) * invscale)).collect();
        let total: f64 = w.iter().sum();
        if total != 0.0 {
            w.iter_mut().for_each(|x| *x /= total);
        }
        rows.push((xmin as usize, w));
    }
    rows
}

/// RGB8 rows (w x h) resized to nw x nh: the width first, then the height, each a pass of `taps` rounded to 8 bits (a side that keeps its length is not resampled), as torchvision resizes
/// a uint8 image (bicubic, antialiased: the processor's).
fn resize(rgb: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    resize_with(rgb, w, h, nw, nh, Resample::Bicubic)
}

/// RGB8 rows (w x h) resized to nw x nh as f32 values, as torch resizes an f32 image (`interpolate`, bicubic, antialiased, corners not aligned): the
/// width first, then the height, each a pass of its taps in f32 (`taps_f32`), the f32 sum of each tap's value times its weight in order; a side that
/// keeps its length is not resampled. No rounding to 8 bits (the release's processor resizes the image as f32 values).
pub(crate) fn resize_f32(rgb: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    resize_f32_by(|i| rgb[i] as f32, w, h, nw, nh, Resample::Bicubic)
}

/// `resize_f32` of an image whose f32 values [h, w, 3] `at` gives by their place, by the filter `f` (bicubic or bilinear): no copy of them is held.
fn resize_f32_by(at: impl Fn(usize) -> f32, w: usize, h: usize, nw: usize, nh: usize, f: Resample) -> Vec<f32> {
    fn pass<S: Fn(usize) -> f32>(src: S, taps: &[(usize, Vec<f32>)], lines: usize, (si, ti): (usize, usize), (so, to): (usize, usize)) -> Vec<f32> {
        let out = taps.len();
        let mut dst = vec![0f32; lines * out * 3];
        for line in 0..lines {
            for (o, (x0, wt)) in taps.iter().enumerate() {
                for c in 0..3 {
                    let v = |j: usize| src(line * si + (x0 + j) * ti + c);
                    let acc = (1..wt.len()).fold(v(0) * wt[0], |a, j| a + v(j) * wt[j]);
                    dst[line * so + o * to + c] = acc;
                }
            }
        }
        dst
    }
    let cur = match nw != w {
        true => pass(at, &taps_f32(w, nw, f), h, (w * 3, 3), (nw * 3, 3)),
        false => (0..w * h * 3).map(at).collect(),
    };
    match nh != h {
        true => pass(|i| cur[i], &taps_f32(h, nh, f), nw, (3, nw * 3), (3, nw * 3)),
        false => cur,
    }
}

/// The taps of each output pixel of an axis `inp` long resized to `out` (`resize_f32`), torch's antialiased bicubic's (a = -0.5, two pixels either
/// side) or bilinear's (one either side), widened by the scale where it shrinks, in f32: the scale inp / out; a pixel's centre the scale times its index + 0.5; its first input pixel
/// and count from the centre and the support; each weight the filter of the distance times 1 / the scale where it shrinks, the weights over their sum.
pub(crate) fn taps_f32(inp: usize, out: usize, f: Resample) -> Vec<(usize, Vec<f32>)> {
    let cubic = |x: f32| -> f32 {
        let (a, x) = (-0.5f32, x.abs());
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
        } else {
            0.0
        }
    };
    let scale = inp as f32 / out as f32;
    let linear = |x: f32| (1.0 - x.abs()).max(0.0);
    let (half, filter): (f32, &dyn Fn(f32) -> f32) = if f == Resample::Bilinear { (1.0, &linear) } else { (2.0, &cubic) };
    let support = if scale >= 1.0 { half * scale } else { half };
    let most = support.ceil() as i64 * 2 + 1;
    let invscale = if scale >= 1.0 { (1.0f64 / scale as f64) as f32 } else { 1.0 };
    (0..out)
        .map(|i| {
            let center = (scale as f64 * (i as f64 + 0.5)) as f32;
            let xmin = (((center - support) as f64 + 0.5) as i64).max(0);
            let xsize = ((((center + support) as f64 + 0.5) as i64).min(inp as i64) - xmin).clamp(0, most);
            let mut wt: Vec<f32> = (0..xsize).map(|j| filter(((((j + xmin) as f32 - center) as f64 + 0.5) * invscale as f64) as f32)).collect();
            let total: f32 = wt.iter().fold(0f32, |a, &x| a + x);
            if total != 0.0 {
                wt.iter_mut().for_each(|x| *x /= total);
            }
            (xmin as usize, wt)
        })
        .collect()
}

/// `resize` with the filter `f`.
fn resize_with(rgb: &[u8], w: usize, h: usize, nw: usize, nh: usize, f: Resample) -> Vec<u8> {
    resize_taps(rgb, w, h, nw, nh, |inp, out| taps_with(inp, out, f))
}

/// `resize` as Pillow resizes an RGB image (bicubic): the same taps, their weights in fixed point of 22 bits whatever the largest is.
fn resize_pillow(rgb: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    resize_pillow_by(rgb, w, h, nw, nh, Resample::Bicubic)
}

/// `resize_pillow` by the filter `f`.
fn resize_pillow_by(rgb: &[u8], w: usize, h: usize, nw: usize, nh: usize, f: Resample) -> Vec<u8> {
    resize_taps(rgb, w, h, nw, nh, |inp, out| (taps_f64(inp, out, f).into_iter().map(|(x0, w)| (x0, w.iter().map(|&v| fixed(v, 22)).collect())).collect(), 22))
}

/// RGB8 rows (w x h) resized to nw x nh by the taps of each axis (`taps(input, output)`: each output pixel's first input pixel and weights in fixed point,
/// and the point's bits): the width first, then the height, each pass's sum rounded to 8 bits; a side that keeps its length is not resampled.
fn resize_taps<W: Copy + Into<i64>>(
    rgb: &[u8],
    w: usize,
    h: usize,
    nw: usize,
    nh: usize,
    taps: impl Fn(usize, usize) -> (Vec<(usize, Vec<W>)>, u32),
) -> Vec<u8> {
    // (a pass along an axis of `inp` pixels to `out`: `lines` lines, (the lines' stride, the pixels' step) in bytes in and out)
    let pass = |src: &[u8], inp: usize, out: usize, lines: usize, (si, ti): (usize, usize), (so, to): (usize, usize)| -> Vec<u8> {
        let (taps, prec) = taps(inp, out);
        let mut dst = vec![0u8; lines * out * 3];
        for line in 0..lines {
            for (o, (x0, wt)) in taps.iter().enumerate() {
                for c in 0..3 {
                    let acc = wt.iter().enumerate().fold(1i64 << (prec - 1), |a, (j, &k)| a + src[line * si + (x0 + j) * ti + c] as i64 * k.into());
                    dst[line * so + o * to + c] = (acc >> prec).clamp(0, 255) as u8;
                }
            }
        }
        dst
    };
    let mut cur = std::borrow::Cow::Borrowed(rgb);
    if nw != w {
        cur = pass(&cur, w, nw, h, (w * 3, 3), (nw * 3, 3)).into();
    }
    if nh != h {
        cur = pass(&cur, h, nh, nw, (3, nw * 3), (3, nw * 3)).into();
    }
    cur.into_owned()
}

// ---- positions in the text ------------------------------------------------------------------------------------------------------------------------------------------------------------

/// The places in `prompt` of the tokens `media` says stand for an image or a clip: each run of one of them, as (its start, its tokens, the token), one that
/// holds more than the next of `wanted` (tokens, the token) cut after it: images right after one another, with no mark between them (Unlimited OCR's), are one
/// run of the image's token.
pub fn places_of(prompt: &[u32], media: impl Fn(u32) -> bool, wanted: &[(usize, u32)]) -> Vec<(usize, usize, u32)> {
    let (mut out, mut at): (Vec<(usize, usize, u32)>, usize) = (Vec::new(), 0);
    while at < prompt.len() {
        let token = prompt[at];
        if !media(token) {
            at += 1;
            continue;
        }
        let run = prompt[at..].iter().take_while(|&&t| t == token).count();
        let n = wanted.get(out.len()).filter(|w| w.1 == token && w.0 > 0).map_or(run, |w| w.0.min(run));
        out.push((at, n, token));
        at += n;
    }
    out
}

/// `ids` with each image's place (the one `image` token a chat template writes for it, in order) made as long as the image's tokens; the places and the images as many.
pub fn expand(ids: &[u32], image: u32, imgs: &[Arc<Image>]) -> Result<Vec<u32>> {
    let places = ids.iter().filter(|&&t| t == image).count();
    if places != imgs.len() {
        return err(format!("{} images and {places} places for them in the prompt (the model's own image marker in its text?)", imgs.len()));
    }
    Ok(expand_media(ids, image, None, imgs, &[])?.0)
}

/// `ids` with each image's place (the `image` token a chat template writes for it) and each clip's (the `audio` token: `audio::Hearing::place`) made as
/// long as its tokens, between its marks where it has them (an image of slices: its number, its crops and their marks); the images taken in the order of
/// their places, the clips in the order of theirs. A kind with items has as many places as items. Also the media in the order of their places in the
/// prompt, the order a sequence reads them in (src/dynamic/images.rs `Images::set`).
pub fn expand_media(ids: &[u32], image: u32, audio: Option<u32>, imgs: &[Arc<Image>], clips: &[Arc<Image>]) -> Result<(Vec<u32>, Vec<Arc<Image>>)> {
    let places = |t: u32| ids.iter().filter(|&&x| x == t).count();
    if !imgs.is_empty() && places(image) != imgs.len() {
        return err(format!("{} images and {} places for them in the prompt (the model's own image marker in its text?)", imgs.len(), places(image)));
    }
    let audio = audio.filter(|_| !clips.is_empty());
    if let Some(a) = audio.filter(|&a| places(a) != clips.len()) {
        return err(format!("{} clips and {} places for them in the prompt (an <|audio|> in its text?)", clips.len(), places(a)));
    }
    let more: usize = imgs.iter().chain(clips).map(|i| i.tokens() + 2).sum();
    let (mut out, mut order) = (Vec::with_capacity(ids.len() + more), Vec::with_capacity(imgs.len() + clips.len()));
    let (mut ki, mut kc) = (0, 0);
    for &t in ids {
        let (item, token, k) = if !imgs.is_empty() && t == image {
            ki += 1;
            (&imgs[ki - 1], image, ki - 1)
        } else if Some(t) == audio {
            kc += 1;
            (&clips[kc - 1], t, kc - 1)
        } else {
            out.push(t);
            continue;
        };
        // (a page of tiles: each tile's marks and its tokens)
        if let Some(p) = &item.page {
            out.extend(p.ids(token));
            order.push(item.clone());
            continue;
        }
        // (an image between tokens of its own, Kimi-K3's: its size in words before it)
        if let Some([before, after]) = &item.named {
            out.extend_from_slice(before);
            out.extend(std::iter::repeat_n(token, item.tokens()));
            out.extend_from_slice(after);
            order.push(item.clone());
            continue;
        }
        match (&item.slices, item.marks) {
            // (an image of lines, Pixtral's: a row of blocks' tokens, then the break's mark; the last row's the end's)
            (None, Some([brk, end])) if item.lines => {
                let (rows, cols) = (item.gh / item.merge, item.gw / item.merge);
                for r in 0..rows {
                    out.extend(std::iter::repeat_n(token, cols));
                    out.push(if r + 1 == rows { end } else { brk });
                }
            }
            // (an image of slices: its number in the prompt, its marks and its tokens)
            (Some(s), _) => out.extend(s.ids(k)),
            // (its tokens between its marks, as the processor puts them)
            (None, Some([a, b])) => {
                out.push(a);
                out.extend(std::iter::repeat_n(token, item.tokens()));
                out.push(b);
            }
            (None, None) => out.extend(std::iter::repeat_n(token, item.tokens())),
        }
        order.push(item.clone());
    }
    Ok((out, order))
}

/// Where a prompt's images and clips lie: each one's runs of the prompt (its first token and its length, one after another its rows in order), and where the rows
/// turn by three positions a token, the prompt's tokens' and the one after them.
pub struct Laid {
    pub runs: Vec<Vec<(usize, usize)>>,
    pub pos: Vec<[i32; 3]>,
    pub next: i32,
}

/// `images` in `prompt` (each one's place in it as many image tokens as its rows; a clip's the token `heard`), read as `prep` says; `turned`: their rows turn by
/// three positions a token.
pub fn laid(prep: &Prep, turned: bool, heard: Option<u32>, prompt: &[u32], images: &[Arc<Image>]) -> Result<Laid> {
    let t = prep.image_token;
    let grids: Vec<(usize, usize)> = images.iter().filter(|i| i.clip.is_none()).map(|i| i.grid()).collect();
    // (the image token's places, an image's or a crop's of an image of slices, and the audio token's, a clip's; each as long as its rows)
    let wanted: Vec<(usize, u32)> =
        images.iter().flat_map(|i| i.runs().into_iter().map(|n| (n, if i.clip.is_some() { heard.unwrap_or(t) } else { t }))).collect();
    let found = places_of(prompt, |x| x == t || Some(x) == heard, &wanted);
    if found.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>() != wanted {
        return err(format!(
            "{} images and clips of {:?} tokens and places of {:?} tokens for them in the prompt",
            images.len(),
            wanted.iter().map(|w| w.0).collect::<Vec<_>>(),
            found.iter().map(|r| r.1).collect::<Vec<_>>()
        ));
    }
    let (pos, next) = match (turned, &prep.slices) {
        (true, Some((s, _))) => {
            let crops: Vec<(usize, usize)> = images.iter().flat_map(|i| i.slices.as_ref().map(|g| g.crops.clone()).unwrap_or_default()).collect();
            let (pos, next) = canvas_positions(prompt, t, s, &crops)?;
            (pos.into_iter().map(|p| p.map(|x| x as i32)).collect(), next as i32)
        }
        (true, None) => positions(prompt, t, &grids, prep.centred)?,
        (false, _) => (Vec::new(), 0),
    };
    let mut found = found.into_iter().map(|r| (r.0, r.1));
    let runs = images.iter().map(|img| found.by_ref().take(img.runs().len()).collect()).collect();
    Ok(Laid { runs, pos, next })
}

/// The M-RoPE position (t, h, w) of each row of `ids` and the position after the last: a run of text from position p takes (p, p, p), (p + 1, ..) and so on; a run of `image` tokens (an image
/// of `grids`, in order: its tokens' rows and columns) from p takes (p, p + row, p + col) in the image's row order, and the text after it starts at p + the larger of rows and columns (the
/// reference's get_rope_index). Text alone: every row (p, p, p). `centred` (`kinds::VisionDesc::centred`, Ling 3's get_rope_index): an image's tokens from p take
/// (p, p + row - (rows - 1) / 2, p + col - (columns - 1) / 2), below 0 where the image is near the prompt's start, and the text after it starts at p + 1.
pub fn positions(ids: &[u32], image: u32, grids: &[(usize, usize)], centred: bool) -> Result<(Vec<[i32; 3]>, i32)> {
    let mut out = Vec::with_capacity(ids.len());
    let (mut p, mut i, mut g) = (0i32, 0usize, 0usize);
    while i < ids.len() {
        if ids[i] != image {
            out.push([p; 3]);
            p += 1;
            i += 1;
            continue;
        }
        let run = ids[i..].iter().take_while(|&&t| t == image).count();
        let &(rows, cols) = grids.get(g).ok_or_else(|| Error(format!("the prompt has more image places than its {} images", grids.len())))?;
        if run != rows * cols {
            return err(format!("image {}'s place in the prompt is {run} tokens, where it has {}", g + 1, rows * cols));
        }
        let (up, left) = if centred { ((rows as i32 - 1) / 2, (cols as i32 - 1) / 2) } else { (0, 0) };
        for r in 0..rows as i32 {
            for c in 0..cols as i32 {
                out.push([p, p + r - up, p + c - left]);
            }
        }
        p += if centred { 1 } else { rows.max(cols) as i32 };
        i += run;
        g += 1;
    }
    if g != grids.len() {
        return err(format!("{} images and {g} places for them in the prompt", grids.len()));
    }
    Ok((out, p))
}

/// `torch.linspace(0, end, steps).round()` (f32, as a GPU's linspace makes it: from the start up to half the steps, from the end after; the
/// rounding half to even).
fn spread(end: usize, steps: usize) -> Vec<u32> {
    if steps <= 1 {
        return vec![0; steps];
    }
    let (e, n) = (end as f32, steps as i64);
    let step = e / (n - 1) as f32;
    (0..n).map(|i| if i < n / 2 { step * i as f32 } else { e - step * (n - i - 1) as f32 }.round_ties_even().max(0.0) as u32).collect()
}

/// MiniCPM-V 4.7's canvas M-RoPE positions (t, h, w) of each row of `ids` and the position after the largest (transformers'
/// `MiniCPMV4_7Model.get_rope_index` of one sequence, its arithmetic): `image` the image token, `s` the marks (`kinds::Slices`), `crops` every crop's
/// patches (rows, columns) in the prompt's order, a crop's tokens its patches over 16. A run of image tokens is a crop: a slice where `<slice>` is
/// before it, else a thumbnail that opens a frame; frames with nothing but marks between them are one group. Text takes (p, p, p) and goes on by
/// one; a frame's canvas begins at the position p it reaches: its marks and tokens p, but `<image>` (p - 1) a side, `</image>` the canvas's far
/// corner, the thumbnail's tokens stretched over the canvas (a GPU's linspace, rounded), each slice's at its place, its marks at its corners, a newline
/// between rows of slices past the row's right edge; the text after it from p + the larger side of the canvas + 1.
pub fn canvas_positions(ids: &[u32], image: u32, s: &crate::runtime::kinds::Slices, crops: &[(usize, usize)]) -> Result<(Vec<[u32; 3]>, u32)> {
    const MERGE: usize = 4;
    let m = s.marks()?;
    let marks = [m.slice[0], m.slice[1], m.image[0], m.image[1], m.newline];
    let n = ids.len();
    // (each run of image tokens, a crop)
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        if ids[i] != image {
            i += 1;
            continue;
        }
        let a = i;
        while i < n && ids[i] == image {
            i += 1;
        }
        if a == 0 {
            return err("an image's tokens at the prompt's start, with no mark before them");
        }
        runs.push((a, i));
    }
    // (the groups of frames: each frame its thumbnail, its slices and the end of the marks that close it)
    struct Frame {
        thumb: (usize, usize),
        slices: Vec<(usize, usize)>,
        end: usize,
    }
    let mut groups: Vec<(usize, Vec<Frame>)> = Vec::new();
    let mut prev_end = 0;
    for &(a, b) in &runs {
        let open = groups.last().and_then(|g| g.1.last()).is_some();
        if open && ids[a - 1] == m.slice[0] {
            groups.last_mut().and_then(|g| g.1.last_mut()).expect("open").slices.push((a, b));
        } else {
            let adjacent = !groups.is_empty() && ids[prev_end..a - 1].iter().all(|t| marks.contains(t));
            let f = Frame { thumb: (a, b), slices: Vec::new(), end: 0 };
            match groups.last_mut() {
                Some(g) if adjacent => g.1.push(f),
                _ => groups.push((a - 1, vec![f])),
            }
        }
        prev_end = b;
    }
    for g in groups.iter_mut() {
        for f in g.1.iter_mut() {
            let mut e = f.slices.last().map_or(f.thumb.1, |x| x.1);
            while e < n && marks.contains(&ids[e]) {
                e += 1;
            }
            f.end = e;
        }
    }
    let mut pos: Vec<[u32; 3]> = (0..n as u32).map(|p| [p; 3]).collect();
    let mut sizes = crops.iter();
    let mut next_crop = |what: &str| -> Result<(usize, usize)> {
        sizes.next().copied().ok_or_else(|| Error(format!("the prompt has more crops of images than its images' {} ({what})", crops.len())))
    };
    let (mut cur, mut at) = (0u32, 0usize);
    let line = |pos: &mut Vec<[u32; 3]>, from: usize, to: usize, p: u32| {
        for (j, x) in pos[from..to].iter_mut().enumerate() {
            *x = [p + j as u32; 3];
        }
    };
    for (start, frames) in &groups {
        let group_end = frames.last().map_or(*start, |f| f.end);
        if *start > at {
            line(&mut pos, at, *start, cur);
            cur += (*start - at) as u32;
        }
        let mut cursor = *start;
        for f in frames {
            let thumb = next_crop("a thumbnail")?;
            let frame_start = f.thumb.0 - 1;
            if frame_start > cursor {
                line(&mut pos, cursor, frame_start, cur);
                cur += (frame_start - cursor) as u32 + 1;
            }
            let frame_end = f.end.min(group_end);
            let origin = cur;
            let halo = origin.saturating_sub(1);
            let (mut ch, mut cw) = (thumb.0 / MERGE, thumb.1 / MERGE);
            let (mut sh, mut sw, mut cols) = (0usize, 0usize, 0usize);
            let mut slice_sizes = Vec::with_capacity(f.slices.len());
            if !f.slices.is_empty() {
                cols = f.slices.len();
                for k in 0..f.slices.len() - 1 {
                    if f.slices[k + 1].0 - f.slices[k].1 > 2 {
                        cols = k + 1;
                        break;
                    }
                }
                let mut rows = f.slices.len() / cols;
                if rows * cols != f.slices.len() {
                    (rows, cols) = (1, f.slices.len());
                }
                for _ in &f.slices {
                    slice_sizes.push(next_crop("a slice")?);
                }
                (sh, sw) = (slice_sizes[0].0 / MERGE, slice_sizes[0].1 / MERGE);
                (ch, cw) = (rows * sh, cols * sw);
            }
            for x in pos[frame_start..frame_end].iter_mut() {
                *x = [origin; 3];
            }
            pos[frame_start][1] = halo;
            pos[frame_start][2] = halo;
            if f.thumb.1 < frame_end {
                pos[f.thumb.1][1] = origin + ch as u32;
                pos[f.thumb.1][2] = origin + cw as u32;
            }
            // (the thumbnail stretched over the canvas: its own grid where it has no slices)
            let (th, tw) = (thumb.0 / MERGE, thumb.1 / MERGE);
            if th * tw != f.thumb.1 - f.thumb.0 {
                return err(format!("a thumbnail of {} tokens, where its crop of {} x {} patches is {}", f.thumb.1 - f.thumb.0, thumb.0, thumb.1, th * tw));
            }
            let (hs, ws) = (spread(ch.max(1) - 1, th), spread(cw.max(1) - 1, tw));
            for r in 0..th {
                for c in 0..tw {
                    pos[f.thumb.0 + r * tw + c] = [origin, origin + hs[r], origin + ws[c]];
                }
            }
            for (k, (&(a, b), &size)) in f.slices.iter().zip(&slice_sizes).enumerate() {
                let (ho, wo) = ((k / cols * sh) as u32, (k % cols * sw) as u32);
                let (h, w) = (size.0 / MERGE, size.1 / MERGE);
                if h * w != b - a {
                    return err(format!("a slice of {} tokens, where its crop of {} x {} patches is {}", b - a, size.0, size.1, h * w));
                }
                if a - 1 >= frame_start {
                    pos[a - 1][1] = origin + ho;
                    pos[a - 1][2] = origin + wo;
                }
                if b < frame_end {
                    pos[b][1] = origin + ho + h as u32 - 1;
                    pos[b][2] = origin + wo + w as u32 - 1;
                }
                for r in 0..h {
                    for c in 0..w {
                        pos[a + r * w + c] = [origin, origin + ho + r as u32, origin + wo + c as u32];
                    }
                }
            }
            // (the newline that ends a row of slices: past the row's right edge, on its last row)
            for k in 0..f.slices.len().saturating_sub(1) {
                let (g0, g1) = (f.slices[k].1, f.slices[k + 1].0);
                if g1 - g0 <= 2 {
                    continue;
                }
                let (bh, right) = (((k / cols + 1) * sh - 1) as u32, (cols * sw) as u32);
                for x in pos[g0 + 1..g1 - 1].iter_mut() {
                    (x[1], x[2]) = (origin + bh, origin + right);
                }
            }
            cur = origin + ch.max(cw) as u32 + 1;
            cursor = frame_end;
        }
        if cursor < group_end {
            line(&mut pos, cursor, group_end, cur);
            cur += (group_end - cursor) as u32;
        }
        at = group_end;
    }
    if at < n {
        line(&mut pos, at, n, cur);
    }
    if sizes.next().is_some() {
        return err(format!("{} crops of images and fewer places for them in the prompt", crops.len()));
    }
    let next = pos.iter().flatten().copied().max().map_or(0, |m| m + 1);
    Ok((pos, next))
}

/// The rotary's cos and sin (bf16, `half` of each a row) of M-RoPE positions: frequency i (theta^(-2i / (2 half))) turns by the position's t, h or w as i mod 3 is 0, 1 or 2 (the checkpoint's
/// interleaved sections of 11, 11 and 10); a row (p, p, p) is the plain rotary's row p, bit for bit (`weights::rope_tables`).
pub fn rope_rows(theta: f64, half: usize, rows: &[[i32; 3]]) -> (Vec<u16>, Vec<u16>) {
    let inv: Vec<f32> = (0..half).map(|i| 1.0f32 / (theta as f32).powf((2 * i) as f32 / (2 * half) as f32)).collect();
    let (mut cos, mut sin) = (Vec::with_capacity(rows.len() * half), Vec::with_capacity(rows.len() * half));
    for r in rows {
        for (i, &f) in inv.iter().enumerate() {
            let a = r[i % 3] as f32 * f;
            cos.push(bf16(a.cos()));
            sin.push(bf16(a.sin()));
        }
    }
    (cos, sin)
}

// ---- the tower ------------------------------------------------------------------------------------------------------------------------------------------------------------------------

struct KernVis {
    rows: RowKern,
    bias: crate::kt::vis_bias,
    embed: crate::kt::vis_embed,
    rope: crate::kt::vis_rope,
    attn: crate::kt::vis_attn,
    pad: crate::kt::vis_pad,
}

/// vis_attn's dynamic shared memory: 320 rows of 88 bf16.
const ATTN_SMEM: u32 = 320 * 88 * 2;

/// The products' step: every width the tower's products take is a multiple of it (the MLP's neurons padded to it with zero rows, and the second product's
/// columns).
const STEP: usize = 128;

/// The vision tower of a description (`VisionDesc`) on the GPU: its tensors read from the checkpoint's mapped files for each image (no GPU memory between
/// images), its kernels.
pub struct Tower {
    pub v: VisionDesc,
    /// Each role's tensor (the tower's own by its role, a block's as `l.role`): its file mapped, its offset and bytes.
    src: HashMap<String, (Arc<Mapping>, usize, usize)>,
    k: KernVis,
}

/// The widths a tower's buffers hold: the MLP's neurons padded to the products' step, a merged block's row, the widest product's output a patch (a
/// merger's rows between its products are a block of patches each: `VisionDesc::mid` over the block).
fn widths(v: &VisionDesc) -> (usize, usize, usize) {
    let pad = v.inter.next_multiple_of(STEP);
    let m = v.hidden * v.merge * v.merge;
    (pad, m, pad.max(v.patch_dim()).max(3 * v.hidden).max(v.mid.div_ceil(v.merge * v.merge)))
}

/// Elements of the weights' buffer for each set copied in at once: a block's matrices (the second MLP product's columns padded, its rows as read beside), the
/// merger's, and the patch product's with the position table.
fn weight_elems(v: &VisionDesc) -> (usize, usize, usize) {
    let (h, i) = (v.hidden, v.inter);
    let (pad, m, _) = widths(v);
    let block = 4 * h + 3 * h * h + 3 * h + h * h + h + 2 * pad * h + pad + h + h * i;
    let merger = 2 * h + v.mid * m + v.mid + v.out * v.mid + v.out;
    let embed = h * v.patch_dim() + h + v.table * v.table * h;
    (block, merger, embed)
}

/// The weights' buffer: the largest set, and room for each tensor's start at a multiple of 256 bytes.
fn weight_bytes(v: &VisionDesc) -> usize {
    let (b, m, e) = weight_elems(v);
    2 * b.max(m).max(e) + (64 << 10)
}

/// A deepstack merger's weights' buffer (`VisionDesc::deep`; none where the tower has no such merger): its norm of a block's row and its two products, each
/// tensor's start at a multiple of 256 bytes.
fn deep_weight_bytes(v: &VisionDesc) -> usize {
    let (_, m, _) = widths(v);
    match v.deep.is_empty() {
        true => 0,
        false => 2 * (3 * m + m * m + v.out * m + v.out) + (64 << 10),
    }
}

impl Tower {
    /// Whether this engine's tower runs `v`: heads of up to 80 channels (a multiple of 8), every product's widths multiples of 128, an MLP of GELU (tanh or erf),
    /// RGB patches; else why not, in words.
    pub fn takes(v: &VisionDesc) -> Result<()> {
        let (hd, (pad, m, _)) = (v.head_dim(), widths(v));
        let products = [v.hidden, 3 * v.hidden, pad, v.patch_dim(), m, v.mid, v.out];
        if hd > MAX_HEAD || hd % 8 != 0 || v.heads * hd != v.hidden {
            return err(format!("a vision tower of {} heads of {hd}: the kernels take heads of up to {MAX_HEAD} channels, a multiple of 8", v.heads));
        }
        if products.iter().any(|&x| x % STEP != 0) {
            return err(format!("a vision tower whose products are {products:?} wide: the engine's products take multiples of {STEP}"));
        }
        if !matches!(v.act, Act::GeluTanh | Act::Gelu) || v.channels != 3 || v.table < 2 {
            return err(format!("a vision tower of {:?} over {} channels with a position table of {} a side: not this engine's", v.act, v.channels, v.table));
        }
        Ok(())
    }

    /// The tower `v` of the checkpoint at `dir`, its tensors (`roles`) mapped, each checked for its type and shape.
    pub fn open(dir: &Path, v: &VisionDesc, roles: &VisionRoles, dev: &Dev) -> Result<Tower> {
        Tower::takes(v)?;
        let ck = Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
        let mut maps = crate::mapped::Maps::new();
        let mut src = HashMap::new();
        let (h, i, m, mid) = (v.hidden as u64, v.inter as u64, (v.hidden * v.merge * v.merge) as u64, v.mid as u64);
        let p = v.patch as u64;
        let mut want: Vec<(String, String, Vec<u64>)> = [
            ("patch", vec![h, v.channels as u64, v.frames as u64, p, p]),
            ("patch_bias", vec![h]),
            ("pos", vec![(v.table * v.table) as u64, h]),
            ("merge_norm", vec![h]),
            ("merge_norm_bias", vec![h]),
            ("merge_up", vec![mid, m]),
            ("merge_up_bias", vec![mid]),
            ("merge_down", vec![v.out as u64, mid]),
            ("merge_down_bias", vec![v.out as u64]),
        ]
        .into_iter()
        .map(|(r, s)| Ok((r.to_string(), roles.tensor(None, r)?.to_string(), s)))
        .collect::<Result<_>>()?;
        // (each deepstack merger's: its norm of a block's row, its two products)
        for k in 0..v.deep.len() {
            for (r, s) in [
                ("norm", vec![m]),
                ("norm_bias", vec![m]),
                ("up", vec![m, m]),
                ("up_bias", vec![m]),
                ("down", vec![v.out as u64, m]),
                ("down_bias", vec![v.out as u64]),
            ] {
                let role = format!("deep{k}_{r}");
                want.push((role.clone(), roles.tensor(None, &role)?.to_string(), s));
            }
        }
        for l in 0..v.blocks {
            for (r, s) in [
                ("norm1", vec![h]),
                ("norm1_bias", vec![h]),
                ("norm2", vec![h]),
                ("norm2_bias", vec![h]),
                ("qkv", vec![3 * h, h]),
                ("qkv_bias", vec![3 * h]),
                ("o", vec![h, h]),
                ("o_bias", vec![h]),
                ("up", vec![i, h]),
                ("up_bias", vec![i]),
                ("down", vec![h, i]),
                ("down_bias", vec![h]),
            ] {
                want.push((format!("{l}.{r}"), roles.tensor(Some(l), r)?.to_string(), s));
            }
        }
        for (key, name, shape) in want {
            let (f, t) = ck.get(&name).ok_or_else(|| Error(format!("{}: no tensor {name} (the vision tower's)", dir.display())))?;
            // (the patch product's [hidden, channels, frames, patch, patch] may be saved as the matrix it is)
            let flat = shape.len() == 5 && t.shape == [shape[0], shape[1..].iter().product::<u64>()];
            if t.dtype != "BF16" || (t.shape != shape && !flat) {
                return err(format!("{name}: {} {:?}, where BF16 {shape:?} is wanted", t.dtype, t.shape));
            }
            src.insert(key, Mapping::tensor(&mut maps, f, t).map_err(|e| Error(format!("{name}: {}", e.msg)))?);
        }
        let attn = dev.typed::<crate::kt::vis_attn>()?;
        attn.allow_smem(ATTN_SMEM)?;
        let k = KernVis { rows: RowKern::load(dev)?, bias: dev.typed()?, embed: dev.typed()?, rope: dev.typed()?, attn, pad: dev.typed()? };
        Ok(Tower { v: v.clone(), src, k })
    }

    /// GPU memory an image of `patches` patches takes while the tower `v` runs: the weights' buffer and the activations.
    pub fn bytes(v: &VisionDesc, patches: usize) -> usize {
        let (pad, _, wide) = widths(v);
        let _ = pad;
        // (a deepstack merger's rows: a row of the text's width a block of patches, each merger's)
        let deep = v.deep.len() * patches.div_ceil(v.merge * v.merge) * v.out * 2;
        weight_bytes(v) + deep_weight_bytes(v) + deep + patches * (2 * (2 * v.hidden.max(v.out) + wide + 3 * v.heads * MAX_HEAD) + 40) + (1 << 20)
    }

    /// Tensor `n`'s bytes copied to `dst` on the stream (from the mapped file: the copy has read them when it returns).
    unsafe fn put(&self, dev: &Dev, dst: u64, n: &str) -> Result<()> {
        let (m, off, bytes) = self.src.get(n).ok_or_else(|| Error(format!("no tensor {n}")))?;
        copy_h2d_async(dst, (m.ptr as *const u8).add(*off) as *const _, *bytes, dev.stream)
    }

    /// The image's rows for the text: bf16 [sets, tokens, out] (`VisionDesc::sets`: the merger's, then each deepstack merger's), its blocks in order.
    pub fn run(&self, dev: &Dev, kern: &Kern, img: &Image) -> Result<Vec<u16>> {
        self.run_seen(dev, kern, img, None)
    }

    /// `run`, with `seen` (a check's) given the patches' rows (bf16 [patches, hidden]) after the embedding (stage 0) and after each block (stage l + 1).
    pub fn run_seen(&self, dev: &Dev, kern: &Kern, img: &Image, mut seen: Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>) -> Result<Vec<u16>> {
        let v = &self.v;
        let (hid, heads, hd, side, mg) = (v.hidden, v.heads, v.head_dim(), v.table, v.merge);
        let (pad, mw, wide) = widths(v);
        let n = img.gh * img.gw;
        if img.merge != mg || img.patches.len() != n * v.patch_dim() || n == 0 || img.gh % mg != 0 || img.gw % mg != 0 {
            return err("an image whose patches are not its grid's, or not this tower's");
        }
        let s = dev.stream;
        let be = weight_elems(v).0;
        let wb = Buf::new(weight_bytes(v))?;
        let (x, h) = (Buf::new(n * hid.max(v.out) * 2)?, Buf::new(n * hid * 2)?);
        let big = Buf::new(n * wide * 2)?;
        let qkv: Vec<Buf> = (0..3).map(|_| Buf::new(heads * n * MAX_HEAD * 2)).collect::<Result<_>>()?;
        // (the deepstack mergers' weights, one merger's at a time, and their rows: a set a merger)
        let tokens = n / (mg * mg);
        let (dwb, dout) = match v.deep.is_empty() {
            true => (None, None),
            false => (Some(Buf::new(deep_weight_bytes(v))?), Some(Buf::new(v.deep.len() * tokens * v.out * 2)?)),
        };
        // the patches' grid: each patch's (row, column) for the rotary, its 4 taps into the position table and their weights (the reference's, in fp32)
        let axis = |i: usize, size: usize| -> ([usize; 2], [f32; 2]) {
            let src = i as f32 * (side - 1) as f32 / (size - 1).max(1) as f32;
            let fl = src.floor();
            let t = |o: f32| ((fl + o) as i64).clamp(0, side as i64 - 1) as usize;
            let w = |o: f32| (1.0 - (src - fl - o).abs()).max(0.0);
            ([t(0.0), t(1.0)], [w(0.0), w(1.0)])
        };
        let (mut pos, mut idx, mut wt) = (Vec::with_capacity(2 * n), Vec::with_capacity(4 * n), Vec::with_capacity(4 * n));
        for br in 0..img.gh / mg {
            for bc in 0..img.gw / mg {
                for ir in 0..mg {
                    for ic in 0..mg {
                        let (r, c) = (br * mg + ir, bc * mg + ic);
                        pos.extend([r as i32, c as i32]);
                        let ((hi, hw), (wi, ww)) = (axis(r, img.gh), axis(c, img.gw));
                        for a in 0..2 {
                            for b in 0..2 {
                                idx.push((hi[a] * side + wi[b]) as i32);
                                wt.push(hw[a] * ww[b]);
                            }
                        }
                    }
                }
            }
        }
        // the rotary's cos and sin of each row or column position on each of its head / 4 frequencies (theta over head / 2 channels), fp32 as the reference makes them
        let q4 = hd / 4;
        let inv: Vec<f32> = (0..q4).map(|j| 1.0f32 / (v.theta as f32).powf((2 * j) as f32 / (hd / 2) as f32)).collect();
        let rot: Vec<f32> = (0..img.gh.max(img.gw))
            .flat_map(|p| {
                inv.iter().flat_map(move |&f| {
                    let a = p as f32 * f;
                    [a.cos(), a.sin()]
                })
            })
            .collect();
        let (pos_b, idx_b, wt_b, rot_b) = (Buf::new(pos.len() * 4)?, Buf::new(idx.len() * 4)?, Buf::new(wt.len() * 4)?, Buf::new(rot.len() * 4)?);
        let (ni, ci, hi, inter) = (n as i32, hid as i32, hid as i64, pad as i64);
        let elems = |rows: usize, cols: usize| (rows * cols) as i64;
        let grid = |total: i64| [(total as u64).div_ceil(256).min(8192) as u32, 1, 1];
        let act = if v.act == Act::GeluTanh { 1i32 } else { 2i32 };
        let mut look = |stage: usize| -> Result<()> {
            let Some(f) = seen.as_mut() else { return Ok(()) };
            let mut rows = vec![0u16; n * hid];
            dev.sync()?;
            x.read(0, &mut rows)?;
            f(stage, rows)
        };
        // SAFETY: the buffers above, of the sizes the kernels and products read and write; the host's vectors are read by the copies before they return; synchronized before the read.
        unsafe {
            copy_h2d_async(pos_b.ptr, pos.as_ptr() as *const _, pos.len() * 4, s)?;
            copy_h2d_async(idx_b.ptr, idx.as_ptr() as *const _, idx.len() * 4, s)?;
            copy_h2d_async(wt_b.ptr, wt.as_ptr() as *const _, wt.len() * 4, s)?;
            copy_h2d_async(rot_b.ptr, rot.as_ptr() as *const _, rot.len() * 4, s)?;
            copy_h2d_async(big.ptr, img.patches.as_ptr() as *const _, img.patches.len() * 2, s)?;
            // the patches' product, its bias and the positions
            let (pw, pb, table) = (wb.ptr, wb.ptr + (hid * v.patch_dim() * 2) as u64, wb.ptr + ((hid * v.patch_dim() + hid) * 2) as u64);
            self.put(dev, pw, "patch")?;
            self.put(dev, pb, "patch_bias")?;
            self.put(dev, table, "pos")?;
            kern.gemm_fill(s, big.ptr, pw, h.ptr, ni, ci, v.patch_dim() as i32)?;
            launch!(self.k.embed, [n as u32, 1, 1], [256, 1, 1], s; h.ptr, pb, table, idx_b.ptr, wt_b.ptr, x.ptr, ci, 4i32)?;
            look(0)?;
            // the blocks: a block's weights at fixed places in the buffer (the MLP's padding rows and columns zero), copied in turn
            memset_async(wb.ptr, 0, 2 * be, s)?;
            let mut at = 0u64;
            let mut take = |elems: usize| {
                let p = wb.ptr + at;
                at += (elems * 2).next_multiple_of(256) as u64;
                p
            };
            let (n1w, n1b, n2w, n2b) = (take(hid), take(hid), take(hid), take(hid));
            let (qw, qb, ow, ob) = (take(3 * hid * hid), take(3 * hid), take(hid * hid), take(hid));
            let (f1w, f1b, f2w, f2b, f2raw) = (take(pad * hid), take(pad), take(hid * pad), take(hid), take(hid * v.inter));
            if at as usize > wb.bytes {
                return err("the vision weights' buffer is too small");
            }
            let sl2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
            for l in 0..v.blocks {
                let p = |t: &str| format!("{l}.{t}");
                for (dst, t) in [
                    (n1w, "norm1"),
                    (n1b, "norm1_bias"),
                    (n2w, "norm2"),
                    (n2b, "norm2_bias"),
                    (qw, "qkv"),
                    (qb, "qkv_bias"),
                    (ow, "o"),
                    (ob, "o_bias"),
                    (f1w, "up"),
                    (f1b, "up_bias"),
                    (f2raw, "down"),
                    (f2b, "down_bias"),
                ] {
                    self.put(dev, dst, &p(t))?;
                }
                launch!(self.k.pad, grid(elems(hid, pad)), [256, 1, 1], s; f2raw, f2w, v.inter as i32, pad as i32, elems(hid, pad))?;
                // attention: x += proj(attn(rotary(qkv(ln1(x)))))
                self.k.rows.run(s, &Rows::layer_norm((x.ptr, ci), (n1w, n1b), (h.ptr, ci), n as u32, ci, v.eps))?;
                kern.gemm_fill(s, h.ptr, qw, big.ptr, ni, 3 * ci, ci)?;
                launch!(self.k.bias, grid(elems(n, 3 * hid)), [256, 1, 1], s; big.ptr, qb, 0u64, 3 * ci, 0i32, elems(n, 3 * hid))?;
                launch!(self.k.rope, [n as u32, 1, 1], [256, 1, 1], s; big.ptr, pos_b.ptr, rot_b.ptr, qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, ni, heads as i32, hd as i32)?;
                launch!(self.k.attn, [(n as u32).div_ceil(64), heads as u32, 1], [128, 1, 1], smem ATTN_SMEM, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, h.ptr, ni, sl2, hd as i32)?;
                kern.gemm_fill(s, h.ptr, ow, big.ptr, ni, ci, ci)?;
                launch!(self.k.bias, grid(elems(n, hid)), [256, 1, 1], s; big.ptr, ob, x.ptr, ci, 0i32, n as i64 * hi)?;
                // the MLP: x += fc2(act(fc1(ln2(x))))
                self.k.rows.run(s, &Rows::layer_norm((x.ptr, ci), (n2w, n2b), (h.ptr, ci), n as u32, ci, v.eps))?;
                kern.gemm_fill(s, h.ptr, f1w, big.ptr, ni, pad as i32, ci)?;
                launch!(self.k.bias, grid(elems(n, pad)), [256, 1, 1], s; big.ptr, f1b, 0u64, pad as i32, act, n as i64 * inter)?;
                kern.gemm_fill(s, big.ptr, f2w, h.ptr, ni, ci, pad as i32)?;
                launch!(self.k.bias, grid(elems(n, hid)), [256, 1, 1], s; h.ptr, f2b, x.ptr, ci, 0i32, n as i64 * hi)?;
                look(l + 1)?;
                // (a deepstack merger after this block: each block of patches' rows as one row, its LayerNorm, fc1, GELU (erf), fc2, into its set)
                if let (Some(k), Some(dw), Some(dout)) = (v.deep.iter().position(|&at| at == l), dwb.as_ref(), dout.as_ref()) {
                    let mut at = 0u64;
                    let mut take = |elems: usize| {
                        let p = dw.ptr + at;
                        at += (elems * 2).next_multiple_of(256) as u64;
                        p
                    };
                    let (nw_, nb_, w1, b1, w2, b2) = (take(mw), take(mw), take(mw * mw), take(mw), take(v.out * mw), take(v.out));
                    if at as usize > dw.bytes {
                        return err("the deepstack merger's weights' buffer is too small");
                    }
                    for (dst, t) in [(nw_, "norm"), (nb_, "norm_bias"), (w1, "up"), (b1, "up_bias"), (w2, "down"), (b2, "down_bias")] {
                        self.put(dev, dst, &format!("deep{k}_{t}"))?;
                    }
                    let (mwi, oi, y) = (mw as i32, v.out as i32, dout.ptr + (k * tokens * v.out * 2) as u64);
                    self.k.rows.run(s, &Rows::layer_norm((x.ptr, mwi), (nw_, nb_), (h.ptr, mwi), tokens as u32, mwi, v.eps))?;
                    kern.gemm_fill(s, h.ptr, w1, big.ptr, tokens as i32, mwi, mwi)?;
                    launch!(self.k.bias, grid(elems(tokens, mw)), [256, 1, 1], s; big.ptr, b1, 0u64, mwi, 2i32, elems(tokens, mw))?;
                    kern.gemm_fill(s, big.ptr, w2, y, tokens as i32, oi, mwi)?;
                    launch!(self.k.bias, grid(elems(tokens, v.out)), [256, 1, 1], s; y, b2, 0u64, oi, 0i32, elems(tokens, v.out))?;
                }
            }
            // the merger: ln, a block's patches as one row, fc1, GELU (erf), fc2
            let m = n / (mg * mg);
            let mut at = 0u64;
            let mut take = |elems: usize| {
                let p = wb.ptr + at;
                at += (elems * 2).next_multiple_of(256) as u64;
                p
            };
            let (nw_, nb_, w1, b1, w2, b2) = (take(hid), take(hid), take(v.mid * mw), take(v.mid), take(v.out * v.mid), take(v.out));
            if at as usize > wb.bytes {
                return err("the vision weights' buffer is too small");
            }
            for (dst, t) in
                [(nw_, "merge_norm"), (nb_, "merge_norm_bias"), (w1, "merge_up"), (b1, "merge_up_bias"), (w2, "merge_down"), (b2, "merge_down_bias")]
            {
                self.put(dev, dst, t)?;
            }
            let (mwi, mi, oi) = (mw as i32, v.mid as i32, v.out as i32);
            self.k.rows.run(s, &Rows::layer_norm((x.ptr, ci), (nw_, nb_), (h.ptr, ci), n as u32, ci, v.eps))?;
            kern.gemm_fill(s, h.ptr, w1, big.ptr, m as i32, mi, mwi)?;
            launch!(self.k.bias, grid(elems(m, v.mid)), [256, 1, 1], s; big.ptr, b1, 0u64, mi, 2i32, elems(m, v.mid))?;
            kern.gemm_fill(s, big.ptr, w2, x.ptr, m as i32, oi, mi)?;
            launch!(self.k.bias, grid(elems(m, v.out)), [256, 1, 1], s; x.ptr, b2, 0u64, oi, 0i32, elems(m, v.out))?;
        }
        dev.sync()?;
        let mut out = vec![0u16; v.sets() * img.tokens() * v.out];
        let (main, deep) = out.split_at_mut(img.tokens() * v.out);
        x.read(0, main)?;
        if let Some(d) = dout.as_ref() {
            d.read(0, deep)?;
        }
        Ok(out)
    }
}

/// The vision tower of the model in `dir` from its description (`kinds::VisionDesc`): its kind, its roles; None where the description has none.
pub fn described(dir: &Path) -> Result<Option<(VisionDesc, VisionRoles)>> {
    let (d, _) = crate::runtime::describe::describe_dir(dir)?;
    Ok(d.desc.vision.clone().zip(d.vision.clone()))
}

/// `qxvision MODEL IMAGE... [--pixels N] [--out DIR] [--rgb=1]` (a development check): each image through the preprocessing and the tower alone, its patches (DIR/NAME.patches.bf16, [patches,
/// patch]), its grid (DIR/NAME.json) and its rows (DIR/NAME.rows.bf16, [tokens, out]) written (the release's engine's command of the same name writes the same files, to set them side
/// by side); the tower's time. --rgb=1: the decoded pixels alone (DIR/NAME.WxH.rgb, no GPU), to set beside PIL's.
#[cfg(feature = "dev")]
pub fn check(a: &crate::args::Args) -> Result<()> {
    let dir = Path::new(a.need(1, "MODEL")?);
    let pixels = a.flag("pixels").map(|v| v.parse::<usize>().map_err(|_| Error(format!("--pixels {v}: a number")))).transpose()?;
    let (v, roles) = described(dir)?.ok_or_else(|| Error(format!("{}: no vision tower", dir.display())))?;
    let prep = Prep::load(dir, &v, pixels)?;
    let gpu = if a.has("rgb") {
        None
    } else {
        let dev = Dev::new(0)?;
        let kern = Kern::load(&dev)?;
        let tower = Tower::open(dir, &v, &roles, &dev)?;
        Some((dev, kern, tower))
    };
    let out = Path::new(a.flag("out").unwrap_or("."));
    std::fs::create_dir_all(out).map_err(|e| Error(format!("{}: {e}", out.display())))?;
    for path in a.pos.iter().skip(2) {
        let bytes =
            if path.contains("://") || path.starts_with("data:") { fetch(path)? } else { std::fs::read(path).map_err(|e| Error(format!("{path}: {e}")))? };
        let name = Path::new(path).file_stem().map_or("image".into(), |s| s.to_string_lossy().to_string());
        let Some((dev, kern, tower)) = gpu.as_ref() else {
            let t = std::time::Instant::now();
            match crate::pixels::rgb(&bytes) {
                Ok((w, h, px)) => {
                    eprintln!("{path}: {w} x {h} decoded in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
                    std::fs::write(out.join(format!("{name}.{w}x{h}.rgb")), px).map_err(|e| Error(e.to_string()))?;
                }
                Err(e) => eprintln!("{path}: {e}"),
            }
            continue;
        };
        let t0 = std::time::Instant::now();
        let img = prep.image(&bytes)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let free0 = dev.mem_info()?.0;
        let t1 = std::time::Instant::now();
        let rows = tower.run(dev, kern, &img)?;
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let bytes_of = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(out.join(format!("{name}.patches.bf16")), bytes_of(&img.patches)).map_err(|e| Error(e.to_string()))?;
        std::fs::write(out.join(format!("{name}.rows.bf16")), bytes_of(&rows)).map_err(|e| Error(e.to_string()))?;
        std::fs::write(out.join(format!("{name}.json")), format!("{{\"grid_thw\":[1,{},{}],\"tokens\":{}}}\n", img.gh, img.gw, img.tokens()))
            .map_err(|e| Error(e.to_string()))?;
        eprintln!(
            "{path}: {} x {} patches, {} tokens; preprocessing {prep_ms:.1} ms, the tower {ms:.1} ms; {:.0} MB of GPU memory wanted ({:.0} MB free before)",
            img.gh,
            img.gw,
            img.tokens(),
            Tower::bytes(&v, img.gh * img.gw) as f64 / 1e6,
            free0 as f64 / 1e6
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The places of a prompt's images and clips: a run each, and images with nothing between them cut by their own tokens; one of another length is a place
    /// of the length it has.
    #[test]
    fn images_right_after_one_another_are_places_of_their_own() {
        let places = |prompt: &[u32], wanted: &[(usize, u32)]| -> Vec<(usize, usize, u32)> { places_of(prompt, |t| t == 9 || t == 8, wanted) };
        assert_eq!(places(&[1, 9, 9, 2, 9, 3], &[(2, 9), (1, 9)]), [(1, 2, 9), (4, 1, 9)]);
        assert_eq!(places(&[9, 9, 9, 9, 9, 1], &[(2, 9), (3, 9)]), [(0, 2, 9), (2, 3, 9)]);
        assert_eq!(places(&[9, 9, 8, 8, 8], &[(2, 9), (1, 8), (2, 8)]), [(0, 2, 9), (2, 1, 8), (3, 2, 8)]);
        // (fewer tokens than the image has, more than all have, and none)
        assert_eq!(places(&[1, 9, 9], &[(3, 9)]), [(1, 2, 9)]);
        assert_eq!(places(&[9, 9, 9, 9], &[(3, 9)]), [(0, 3, 9), (3, 1, 9)]);
        assert_eq!(places(&[1, 2], &[(3, 9)]), []);
    }

    /// Nemotron 3.5's processor's grid (`patch_grid`) as its `_compute_target_patches` computes it, on the sizes of the checks' pictures and a few
    /// more: shrunk to its most, grown to its least, each side to whole blocks, Python's rounding of halves to even (a side of 32 pixels: 2 patches + 0.5,
    /// rounded to 2; of 48: 3.5, to 4).
    #[test]
    fn nemotrons_grid_is_its_processors() {
        let g = |h, w| super::patch_grid(h, w, 16, 2, 1024, 13312).unwrap();
        assert_eq!([g(230, 320), g(420, 150), g(400, 720), g(1500, 701)], [(28, 38), (54, 20), (26, 46), (94, 44)]);
        assert_eq!(super::patch_grid(32, 48, 16, 2, 4, 100), Some((2, 4)));
        assert_eq!(super::patch_grid(4000, 4000, 16, 2, 1024, 4096), Some((64, 64)));
    }

    /// `patch_grid` never gives a grid past its most, both sides whole blocks: long thin pictures (whose release's rounding raises a side of a patch
    /// to a block beside a long one), sizes about each rounding's edge, absurd sizes; a picture no grid of a block a side fits is refused.
    #[test]
    fn nemotrons_grid_is_never_past_its_most() {
        let mut sides: Vec<usize> = vec![1, 2, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 100, 1000, 10_000, 100_000, 1 << 24, usize::MAX / 4];
        sides.extend((1..40).map(|k| 16 * k + 8));
        for (least, most) in [(1024, 13312), (1024, 4096), (256, 1024), (4, 100), (4, 4), (1024, 1024)] {
            for &h in &sides {
                for &w in &sides {
                    if let Some((th, tw)) = super::patch_grid(h, w, 16, 2, least, most) {
                        assert!(th * tw <= most && th % 2 == 0 && tw % 2 == 0 && th >= 2 && tw >= 2, "{h} x {w} in {least}..{most}: {th} x {tw}");
                    }
                }
            }
        }
        // (a picture 16 pixels high and 120,000 wide: the release's rounding gives 2 x 6,656 patches past 13,312's half; here the long side is cut)
        assert_eq!(super::patch_grid(16, 120_000, 16, 2, 1024, 13312), Some((2, 6656)));
        assert_eq!(super::patch_grid(1, 10_000, 16, 2, 1024, 4096), Some((2, 802)));
        assert_eq!(super::patch_grid(10_000, 1, 16, 2, 1024, 4096), Some((802, 2)));
        assert_eq!(super::patch_grid(64, 64, 16, 2, 1, 3), None);
    }

    use super::*;

    /// A resolver that answers what it was given: the lookup of a name whose DNS changes its answer between the check and the connection.
    #[derive(Debug)]
    struct Fixed(Vec<&'static str>);

    impl ureq::unversioned::resolver::Resolver for Fixed {
        fn resolve(
            &self,
            _: &ureq::http::Uri,
            _: &ureq::config::Config,
            _: ureq::unversioned::transport::NextTimeout,
        ) -> std::result::Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
            let mut v = ureq::unversioned::resolver::ArrayVec::from_fn(|_| "0.0.0.0:1".parse().unwrap());
            for a in &self.0 {
                v.push(format!("{a}:80").parse().unwrap());
            }
            Ok(v)
        }
    }

    /// The connection takes its addresses from the resolver that checks them: a name that resolves to a private address (the answer a rebinding DNS gives the second time), or to a public one and a private one together,
    /// is refused where the connection is made; a public one is let through as it came.
    #[test]
    fn the_address_that_is_connected_to_is_the_address_that_was_checked() {
        use ureq::unversioned::resolver::Resolver;
        let uri: ureq::http::Uri = "http://rebind.example/x.png".parse().unwrap();
        let cfg = ureq::config::Config::default();
        let ask = |ips: Vec<&'static str>| PublicOnly(Fixed(ips)).resolve(&uri, &cfg, ureq::unversioned::transport::NextTimeout::default());
        for ips in [vec!["127.0.0.1"], vec!["169.254.169.254"], vec!["10.0.0.5"], vec!["93.184.216.34", "192.168.1.1"], vec!["192.168.1.1", "93.184.216.34"]] {
            let e = ask(ips.clone()).map(|_| ()).unwrap_err().to_string();
            assert!(e.contains("only public addresses"), "{ips:?}: {e}");
        }
        let ok = ask(vec!["93.184.216.34", "8.8.8.8"]).unwrap();
        assert_eq!(ok.iter().map(|a| a.to_string()).collect::<Vec<_>>(), ["93.184.216.34:80", "8.8.8.8:80"]);
        // and a URL of an address that is this computer's own is refused by `fetch` itself
        for url in
            ["http://127.0.0.1:1/a.png", "http://[::1]:1/a.png", "http://169.254.169.254/latest/meta-data", "http://localhost:9/a.png", "file:///etc/passwd"]
        {
            assert!(fetch(url).is_err(), "{url}");
        }
    }

    /// The operator's media settings (`Media`): a host off the allow-list is refused in vLLM's words before anything is fetched; a host on this computer is refused
    /// unless the operator lets it in, and then fetched within the bytes and the time set; a data: URL past the bytes is refused; a prompt's images within the cap.
    #[test]
    fn the_operators_media_settings_hold_a_fetch() {
        use std::io::{Read as _, Write as _};
        use std::time::{Duration, Instant};
        // (a server on this computer's own address that answers `body`, or holds the request and says nothing)
        let serve = |body: &'static [u8], answer: bool| -> String {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let at = format!("http://127.0.0.1:{}/a.png", l.local_addr().unwrap().port());
            std::thread::spawn(move || {
                if let Ok((mut c, _)) = l.accept() {
                    let _ = c.read(&mut [0u8; 4096]);
                    if answer {
                        let _ = c.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes());
                        let _ = c.write_all(body);
                    } else {
                        std::thread::sleep(Duration::from_secs(5));
                    }
                }
            });
            at
        };
        let m = Media::default();
        assert!(fetch_with("http://127.0.0.1:9/a.png", &m).unwrap_err().to_string().contains("only public addresses"));
        let open = Media { allow_private: true, ..Media::default() };
        assert_eq!(fetch_with(&serve(b"png", true), &open).unwrap(), b"png");
        let small = Media { allow_private: true, max_bytes: 2, ..Media::default() };
        assert!(fetch_with(&serve(b"png", true), &small).unwrap_err().to_string().contains("maximum allowed size of 2 bytes"));
        let quick = Media { allow_private: true, timeout: Duration::from_secs(1), ..Media::default() };
        let t0 = Instant::now();
        assert!(fetch_with(&serve(b"", false), &quick).is_err() && t0.elapsed() < Duration::from_secs(4));
        let listed = Media { domains: vec!["images.example.org".into()], ..Media::default() };
        let e = fetch_with("https://example.com/a.png", &listed).unwrap_err().to_string();
        assert!(e.contains("The URL must be from one of the allowed domains: [\"images.example.org\"]. Input URL domain: example.com"), "{e}");
        assert!(fetch_with("data:image/png;base64,aGVsbG8=", &small).unwrap_err().to_string().contains("exceeds maximum allowed size of 2 bytes"));
        assert!(within(16, &m).is_ok() && within(17, &m).unwrap_err().to_string().contains("At most 16 image(s) may be provided in one prompt."));
    }

    /// A made-up slow server on this computer's own address: `/rN` waits `delay` and redirects to `/r(N+1)` until N is `hops`, which answers `body`, a
    /// byte every `trickle` where that is not zero. The URL of its first hop.
    fn slow_redirects(hops: usize, delay: std::time::Duration, body: &'static [u8], trickle: std::time::Duration) -> String {
        use std::io::{Read as _, Write as _};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for c in l.incoming() {
                let Ok(mut c) = c else { continue };
                std::thread::spawn(move || {
                    let mut head = Vec::new();
                    let mut b = [0u8; 1024];
                    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                        match c.read(&mut b) {
                            Ok(0) | Err(_) => return,
                            Ok(n) => head.extend_from_slice(&b[..n]),
                        }
                    }
                    let path = String::from_utf8_lossy(&head).split(' ').nth(1).unwrap_or("").to_string();
                    let n: usize = path.trim_start_matches("/r").parse().unwrap_or(0);
                    std::thread::sleep(delay);
                    if n < hops {
                        let to = format!("http://127.0.0.1:{port}/r{}", n + 1);
                        let _ = c.write_all(format!("HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes());
                        return;
                    }
                    let _ = c.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes());
                    for piece in body.chunks(if trickle.is_zero() { body.len().max(1) } else { 1 }) {
                        if c.write_all(piece).and_then(|_| c.flush()).is_err() {
                            return;
                        }
                        std::thread::sleep(trickle);
                    }
                });
            }
        });
        format!("http://127.0.0.1:{port}/r0")
    }

    /// The time a media URL has is the whole fetch's, its redirects and its body with it (five slow redirects took 10.8 s of a 2 s limit before); a
    /// request's fetches together have twice it; a request whose client went fetches no further; the redirects a fetch follows are `MAX_REDIRECTS`.
    #[test]
    fn a_fetch_has_one_deadline_across_its_redirects_and_its_request() {
        use std::time::{Duration, Instant};
        let ms = Duration::from_millis;
        let m = Media { allow_private: true, timeout: Duration::from_secs(2), ..Media::default() };
        // five redirects of 0.8 s each and the file: 4.8 s, cut at the 2 s of the whole
        let t = Instant::now();
        let e = fetch_with(&slow_redirects(5, ms(800), b"ok", Duration::ZERO), &m).unwrap_err().to_string();
        assert!(e.contains("not fetched within its time (2 s"), "{e}");
        assert!(t.elapsed() >= ms(1900) && t.elapsed() < ms(3000), "{:?}", t.elapsed());
        // a body sent a byte every 0.25 s for 5 s: cut at the 2 s too
        let t = Instant::now();
        let e = fetch_clip(&slow_redirects(0, Duration::ZERO, b"RIFF....WAVEfmt data", ms(250)), &m).unwrap_err().to_string();
        assert!(e.contains("not fetched within its time"), "{e}");
        assert!(t.elapsed() < ms(3000), "{:?}", t.elapsed());
        // quick hops are followed to the file, five of them and no more
        assert_eq!(fetch_with(&slow_redirects(MAX_REDIRECTS, Duration::ZERO, b"ok", Duration::ZERO), &m).unwrap(), b"ok");
        let e = fetch_with(&slow_redirects(MAX_REDIRECTS + 1, Duration::ZERO, b"ok", Duration::ZERO), &m).unwrap_err().to_string();
        assert!(e.contains("more than 5 redirects"), "{e}");
        // a request's URLs, each 1.2 s (three hops of 0.4 s): within the 4 s its fetches have together the first ones are fetched, and the one that
        // would pass it is cut there; five of them took 6 s before
        let t = Instant::now();
        let got: Vec<std::result::Result<Vec<u8>, String>> = crate::server::media::within(1, None, || {
            (0..5).map(|_| fetch_with(&slow_redirects(2, ms(400), b"ok", Duration::ZERO), &m).map_err(|e| e.to_string())).collect()
        });
        assert!(t.elapsed() < ms(4800), "{:?}", t.elapsed());
        assert_eq!(got[0].as_deref(), Ok(&b"ok"[..]));
        assert!(got[4].as_ref().is_err_and(|e| e.contains("not fetched within its time")), "{:?}", got[4]);
        // the client gone: the fetch ends at its next hop, not after six of 0.5 s
        let gone = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let g = gone.clone();
        std::thread::spawn(move || {
            std::thread::sleep(ms(600));
            g.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        let slow = Media { timeout: Duration::from_secs(30), ..m.clone() };
        let t = Instant::now();
        let e = crate::server::media::within(1, Some(gone), || fetch_with(&slow_redirects(5, ms(500), b"ok", Duration::ZERO), &slow)).unwrap_err();
        assert_eq!(e.msg, crate::server::media::GONE);
        assert!(t.elapsed() < ms(2200), "{:?}", t.elapsed());
    }

    /// Behind a proxy an image URL is fetched only from a host that was checked here: one that names this computer or its network, or that this computer cannot
    /// look up, is refused and the proxy is never asked; a host of the operator's list that cannot be looked up here is the proxy's to look up.
    #[test]
    fn behind_a_proxy_an_image_is_fetched_only_from_a_checked_host() {
        use std::io::{Read as _, Write as _};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy = format!("http://127.0.0.1:{}", l.local_addr().unwrap().port());
        let asked = std::sync::Arc::new(AtomicUsize::new(0));
        let n = asked.clone();
        std::thread::spawn(move || {
            for mut c in l.incoming().flatten() {
                n.fetch_add(1, Ordering::SeqCst);
                let _ = c.read(&mut [0u8; 4096]);
                let _ = c.write_all(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        });
        let route = move |url: &str| crate::net::route_with(url, &|k| matches!(k, "HTTP_PROXY" | "HTTPS_PROXY").then(|| proxy.clone()));
        let m = Media { timeout: std::time::Duration::from_secs(5), ..Media::default() };
        for url in [
            "http://127.0.0.1:9/a.png",
            "http://localhost/a.png",
            "http://10.0.0.5/a.png",
            "https://192.168.1.1/a.png",
            "http://169.254.169.254/latest/meta-data",
            "http://[fd00::1]/a.png",
            "https://no-such-host.invalid/a.png",
        ] {
            let e = fetch_routed(url, &m, &route).unwrap_err().to_string();
            assert!(e.contains("only public addresses") || e.contains("cannot look up its host"), "{url}: {e}");
        }
        assert_eq!(asked.load(Ordering::SeqCst), 0, "the proxy was asked for a host that was not checked");
        // (the operator's list names a host this computer cannot look up: the proxy is asked, and here it refuses)
        let listed = Media { domains: vec!["no-such-host.invalid".into()], ..m.clone() };
        assert!(fetch_routed("http://no-such-host.invalid/a.png", &listed, &route).is_err());
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        // (a private address is refused whatever the list says)
        let listed = Media { domains: vec!["10.0.0.5".into()], ..m };
        assert!(fetch_routed("http://10.0.0.5/a.png", &listed, &route).unwrap_err().to_string().contains("only public addresses"));
        assert_eq!(asked.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn only_public_hosts_are_fetched() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.5.5",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "240.0.0.1",
            "192.0.0.1",
            "198.18.0.1",
            "::1",
            "::",
            "fe80::1",
            "fc00::1",
            "fd12::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "2001:db8::1",
            "0.1.2.3",
            "192.88.99.1",
            // (an IPv4 address of this computer or its network inside an IPv6 one: NAT64, NAT64's local range, 6to4, Teredo, SIIT, ISATAP)
            "64:ff9b::a9fe:a9fe",
            "64:ff9b::7f00:1",
            "64:ff9b::a00:5",
            "64:ff9b:1:a9fe:0:a9fe::",
            "2002:a9fe:a9fe::1",
            "2002:7f00:1::1",
            "2001:0:4136:e378:8000:63bf:5601:5601",
            "::ffff:0:a9fe:a9fe",
            "2606:4700::5efe:a00:5",
            // (not global unicast)
            "fec0::1",
            "100::1",
            "2001:2::1",
            "3fff::1",
            "5f00::1",
            "4000::1",
        ] {
            assert!(!public_ip(ip.parse().unwrap()), "{ip}");
        }
        for ip in
            ["8.8.8.8", "93.184.216.34", "2606:4700::1111", "2a00:1450:4001::1", "2001:4860:4860::8888", "2001:200::1", "::ffff:8.8.8.8", "64:ff9b::808:808"]
        {
            assert!(public_ip(ip.parse().unwrap()), "{ip}");
        }
        assert!(public_host("http://localhost/a.png", false, false).is_err());
        assert!(public_host("http://127.0.0.1:8080/a.png", false, false).is_err());
        assert!(public_host("http://[::1]/a.png", false, false).is_err());
        assert!(public_host("http://[64:ff9b::a9fe:a9fe]/latest/meta-data", false, false).is_err());
        assert!(public_host("http://user@169.254.169.254/latest/meta-data", false, false).is_err());
        assert!(public_host("http://10.0.0.1:99999/x", false, false).is_err());
        assert!(public_host("http:///x", false, false).is_err());
        // (through a proxy: an address is checked all the same, and so is a name this computer can look up; one it cannot is the proxy's to answer)
        for listed in [false, true] {
            assert!(public_host("http://10.0.0.1/x", true, listed).is_err());
            assert!(public_host("http://localhost/a.png", true, listed).is_err());
            assert!(public_host("http://[::1]/a.png", true, listed).is_err());
        }
        // (a name this computer cannot look up: refused, in words that say what lets it through; the operator's list of hosts does)
        let e = public_host("http://no-such-host.invalid/a.png", true, false).unwrap_err().to_string();
        assert!(e.contains("cannot look up its host") && e.contains("--allowed-media-domains"), "{e}");
        assert!(public_host("http://no-such-host.invalid/a.png", true, true).is_ok());
        assert!(public_host("http://no-such-host.invalid/a.png", false, false).is_err());
        assert!(public_host("http://no-such-host.invalid/a.png", false, true).is_err());
        assert!(fetch("file:///etc/passwd").is_err());
    }

    #[test]
    fn base64_as_the_standard_has_it() {
        assert_eq!(base64("aGVsbG8gd29ybGQ=").unwrap(), b"hello world");
        assert_eq!(base64("aGVs\nbG8").unwrap(), b"hello");
        assert!(base64("a*b").is_err());
    }

    /// A tower of stages reads the image processor's settings where a release has them: preprocessor_config.json, else processor_config.json's
    /// `image_processor` (LFM3-VL's one file); the top bound lowered to the pixels asked; the tower's token and place. Patches other than the tower's,
    /// another mean, another resize or no file at all are refused in words.
    #[test]
    fn a_tower_of_stages_reads_the_processors_settings() {
        use crate::runtime::kinds::{Act, ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerDesc, TowerOut};
        let t = TowerDesc {
            patches: Patches { channels: 3, patch: 16, frames: 2, merge: 2, frame_major: false, channel_last: false },
            hidden: 128,
            embed: PatchEmbed::LinearRms { eps: 1e-5 },
            layers: Vec::new(),
            projector: TowerOut::Mlp(Projector {
                norm_eps: 1e-6,
                hidden: 256,
                act: Act::Gelu,
                out: 512,
                bias: true,
                merged_norm: None,
                merging: false,
                post_norm: None,
                post_rms: None,
                bare: false,
                out_rms: None,
            }),
            splice: Splice { image_token: 7, place: "<s><i><e>", positions: ImagePositions::Sequence, marks: None, after_norm: false },
            tiles: None,
            slices: None,
            crops: None,
            views: None,
        };
        let dir = std::env::temp_dir().join(format!("glyd-prep-stages-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(Prep::load_stages(&dir, &t, None).unwrap_err().msg.contains("missing, where the checkpoint has a vision tower"));
        let ip = |more: &str| {
            format!(
                r#"{{"image_processor": {{"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "merge_size": 2, "patch_size": 16, "resample": 3,
                "temporal_patch_size": 2, "do_resize": true, "size": {{"longest_edge": 16777216, "shortest_edge": 65536}}{more}}}, "processor_class": "X"}}"#
            )
        };
        let write = |text: &str| std::fs::write(dir.join("processor_config.json"), text).unwrap();
        write(&ip(""));
        let p = Prep::load_stages(&dir, &t, Some(1 << 20)).unwrap();
        assert_eq!((p.min_pixels, p.max_pixels, p.image_token, p.place, p.patch, p.merge, p.frames), (65536, 1 << 20, 7, "<s><i><e>", 16, 2, 2));
        assert_eq!(Prep::load_stages(&dir, &t, None).unwrap().max_pixels, 16_777_216);
        for (edit, word) in [
            (ip("").replace(r#""patch_size": 16"#, r#""patch_size": 14"#), "patches other than the tower's"),
            (ip("").replace("[0.5, 0.5, 0.5], \"image_std\"", "[0.48, 0.45, 0.4], \"image_std\""), "a mean or deviation other than 0.5"),
            (ip("").replace(r#""resample": 3"#, r#""resample": 2"#), "a resize that is not bicubic"),
            (ip(r#", "do_normalize": false"#), "a step of the processor turned off"),
            (r#"{"processor_class": "X"}"#.to_string(), "no image_processor"),
        ] {
            write(&edit);
            let e = Prep::load_stages(&dir, &t, None).unwrap_err().msg;
            assert!(e.contains(word), "{word}: {e}");
        }
        // (preprocessor_config.json where a release has it is the one read)
        write(r#"{"processor_class": "X"}"#);
        std::fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "merge_size": 2, "patch_size": 16, "size": {"shortest_edge": 4096}}"#,
        )
        .unwrap();
        assert_eq!(Prep::load_stages(&dir, &t, Some(1 << 16)).unwrap().min_pixels, 4096);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An image read as tiles (Granite Vision's grids, tiles of 384 pixels, 12 rows of the text a side a tile): its grid, the size it is fitted to,
    /// the part of the grid's rows kept and its tokens are the release's processor's (transformers 5.18.0's Granite4VisionProcessor counts these
    /// tokens for images of these sizes); the patches are every tile's, the base tile first, and a set's rows are packed base first, then the kept
    /// rows of the grid, a newline after each.
    #[test]
    fn an_image_of_tiles_as_the_processor_has_it() {
        use crate::runtime::kinds::Tiles;
        let mut grids: Vec<(usize, usize)> = (1..=10).map(|c| (384, 384 * c)).collect();
        grids.extend([(768, 384), (768, 768), (768, 1152), (768, 1536), (768, 1920), (1152, 384), (1152, 768), (1152, 1152), (1536, 384), (1536, 768)]);
        grids.extend([(1920, 384), (1920, 768), (2304, 384), (2688, 384), (3072, 384), (3456, 384), (3840, 384)]);
        assert_eq!(grids.len(), 27);
        // ((width, height) of the image: its grid, its fitted size, its kept rows and columns, its tokens)
        for ((w, h), grid, fit, keep, tokens) in [
            ((500, 375), (384, 768), (384, 512), [0, 12, 4, 20], 348),
            ((800, 600), (768, 1152), (768, 1024), [0, 24, 2, 34], 936),
            ((1500, 1125), (1152, 1152), (864, 1152), [4, 32, 0, 36], 1180),
            ((300, 900), (1152, 384), (1152, 384), [0, 36, 0, 12], 612),
            ((2000, 300), (384, 2304), (346, 2304), [1, 11, 0, 72], 874),
            ((1024, 683), (768, 1152), (768, 1152), [0, 24, 0, 36], 1032),
        ] {
            let g = best_grid(h, w, &grids).unwrap();
            assert_eq!((g, fitted(h, w, g)), (grid, fit), "{w} x {h}");
            let k = kept(h, w, g.0 / 32, g.1 / 32);
            let tg = TileGrid { rows: g.0 / 384, cols: g.1 / 384, per: 12, keep: k };
            assert_eq!((k, tg.tokens()), (keep, tokens), "{w} x {h}");
        }
        // a small tower's: tiles of 4 pixels in patches of 2, one row of the text a side a tile; a picture of 6 x 4 pixels, each pixel its own grey
        let tiles = Tiles { side: 4, grids: vec![(4, 4), (4, 8), (8, 4)] };
        let prep = Prep {
            min_pixels: 16,
            max_pixels: 48,
            image_token: 7,
            patch: 2,
            merge: 1,
            frames: 1,
            place: "<i>",
            tiles: Some((tiles, 1)),
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        };
        assert_eq!(prep.most_tokens(), 1 + 2 * 2);
        let mut png = vec![0u8; 0];
        {
            // (a 6 x 4 RGB picture, written as the smallest PNG: stored blocks)
            let raw: Vec<u8> = (0..4u8).flat_map(|y| std::iter::once(0).chain((0..6u8).flat_map(move |x| [10 * (y * 6 + x); 3]))).collect();
            let adler = raw.iter().fold((1u32, 0u32), |(a, b), &v| ((a + v as u32) % 65521, (b + (a + v as u32) % 65521) % 65521));
            let mut z = vec![0x78, 0x01, 0x01];
            z.extend((raw.len() as u16).to_le_bytes());
            z.extend((!(raw.len() as u16)).to_le_bytes());
            z.extend(&raw);
            z.extend(((adler.1 << 16) | adler.0).to_be_bytes());
            let crc = |d: &[u8]| {
                !d.iter().fold(!0u32, |mut c, &b| {
                    c ^= b as u32;
                    for _ in 0..8 {
                        c = (c >> 1) ^ (0xEDB8_8320 & (!(c & 1)).wrapping_add(1));
                    }
                    c
                })
            };
            png.extend(b"\x89PNG\r\n\x1a\n");
            let mut chunk = |tag: &[u8; 4], data: &[u8]| {
                png.extend((data.len() as u32).to_be_bytes());
                let body: Vec<u8> = tag.iter().chain(data).copied().collect();
                png.extend(&body);
                png.extend(crc(&body).to_be_bytes());
            };
            chunk(b"IHDR", &[0, 0, 0, 6, 0, 0, 0, 4, 8, 2, 0, 0, 0]);
            chunk(b"IDAT", &z);
            chunk(b"IEND", &[]);
        }
        let img = prep.image(&png).unwrap_or_else(|e| panic!("{}", e.msg));
        // (6 x 4 fits the grid of 4 x 8 at 8 x 5.33, rounded up to 6 rows, cut to the grid's 4: the grid is filled, nothing black)
        let g = img.tiles.expect("its tiles");
        assert_eq!((img.gh, img.gw, img.merge, g), (6, 2, 1, TileGrid { rows: 1, cols: 2, per: 1, keep: [0, 1, 0, 2] }));
        assert_eq!((img.tokens(), img.patches.len()), (1 + 3, 3 * 4 * 12));
        // (a patch's values are its pixels' channel by channel, a row after a row: the grid's first tile's first patch is the picture's top left
        // corner resized, whose first pixel is the darkest of the tile)
        let v = |x: u16| f32::from_bits((x as u32) << 16);
        let tile1 = &img.patches[4 * 12..2 * 4 * 12];
        assert!(v(tile1[0]) < v(tile1[3]) && v(tile1[0]) < v(tile1[12]) && tile1[0] == tile1[4], "{:?}", &tile1[..16]);
        // a set of its rows packed: the base tile's, then the grid's two side by side and the newline
        let rows: Vec<u16> = (1..=3u16).flat_map(|t| [t, t + 10]).collect();
        assert_eq!(g.pack(&rows, 2, &[90, 91]).unwrap(), [1, 11, 2, 12, 3, 13, 90, 91]);
        assert!(g.pack(&rows[..4], 2, &[90, 91]).is_err());
        // a grid of 2 x 1 tiles of two rows a side a tile whose first and last rows are padding: the kept rows in order, each with its newline
        let tall = TileGrid { rows: 2, cols: 1, per: 2, keep: [1, 3, 0, 2] };
        let rows: Vec<u16> = (0..3u16).flat_map(|t| (0..4).map(move |i| 10 * t + i)).collect();
        assert_eq!(tall.pack(&rows, 1, &[99]).unwrap(), [0, 1, 2, 3, 12, 13, 99, 20, 21, 99]);
        assert_eq!(tall.tokens(), 4 + 2 * 3);
    }

    /// A tower of tiles reads the tile processor's settings (processor_config.json's `image_processor`, the LLaVA-NeXT processor's): its grids must be
    /// the description's and a tile its size; another class, other grids, another mean or a step turned off are refused in words.
    #[test]
    fn a_tower_of_tiles_reads_the_processors_settings() {
        use crate::runtime::kinds::{Act, ImagePositions, PatchEmbed, Patches, Pick, Splice, Tap, Tiles, TowerDesc, TowerOut, Windows};
        let taps = vec![Tap { after: 1, pick: Pick::Mean, layer: 0 }];
        let t = TowerDesc {
            patches: Patches { channels: 3, patch: 16, frames: 1, merge: 1, frame_major: false, channel_last: false },
            hidden: 128,
            embed: PatchEmbed::BiasPositions { side: 4 },
            layers: Vec::new(),
            projector: TowerOut::Windows(Windows { norm_eps: 1e-6, window: 2, queries: 1, heads: 2, inter: 256, act: Act::Gelu, eps: 1e-12, out: 512, taps }),
            splice: Splice { image_token: 7, place: "<image>\n", positions: ImagePositions::Sequence, marks: None, after_norm: false },
            tiles: Some(Tiles { side: 64, grids: vec![(64, 64), (64, 128)] }),
            slices: None,
            crops: None,
            views: None,
        };
        let dir = std::env::temp_dir().join(format!("glyd-prep-tiles-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ip = r#"{"image_processor": {"crop_size": {"height": 64, "width": 64}, "do_pad": true, "image_grid_pinpoints": [[64, 64], [64, 128]],
            "image_mean": [0.5, 0.5, 0.5], "image_processor_type": "LlavaNextImageProcessor", "image_std": [0.5, 0.5, 0.5], "resample": 3,
            "size": {"height": 64, "width": 64}}, "processor_class": "X"}"#;
        let write = |text: &str| std::fs::write(dir.join("processor_config.json"), text).unwrap();
        write(ip);
        let p = Prep::load_stages(&dir, &t, Some(1 << 10)).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((p.max_pixels, p.image_token, p.place, p.patch, p.merge, p.frames), (64 * 128 + 64 * 64, 7, "<image>\n", 16, 1, 1));
        assert_eq!((p.tiles.as_ref().map(|x| x.1), p.most_tokens()), (Some(2), 4 + 2 * 5));
        for (edit, word) in [
            (ip.replace("LlavaNextImageProcessor", "Qwen2VLImageProcessor"), "not the tile processor"),
            (ip.replace("[64, 128]]", "[128, 64]]"), "not the tile processor"),
            (ip.replace(r#""size": {"height": 64"#, r#""size": {"height": 32"#), "not the tile processor"),
            (ip.replace("[0.5, 0.5, 0.5], \"image_processor_type\"", "[0.48, 0.45, 0.4], \"image_processor_type\""), "not the tile processor"),
            (ip.replace(r#""do_pad": true"#, r#""do_pad": false"#), "not the tile processor"),
            (r#"{"processor_class": "X"}"#.to_string(), "no image_processor"),
        ] {
            write(&edit);
            let e = Prep::load_stages(&dir, &t, None).unwrap_err().msg;
            assert!(e.contains(word), "{word}: {e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn smart_resize_as_the_processor_has_it() {
        // (values from transformers' smart_resize at factor 32, 65536 to 16777216 pixels; and with the top at 1048576)
        assert_eq!(smart_resize(480, 640, 65536, 16_777_216, 32).unwrap(), (480, 640));
        assert_eq!(smart_resize(100, 100, 65536, 16_777_216, 32).unwrap(), (256, 256));
        assert_eq!(smart_resize(48, 80, 65536, 16_777_216, 32).unwrap(), (224, 352));
        assert_eq!(smart_resize(3000, 4000, 65536, 1_048_576, 32).unwrap(), (864, 1152));
        assert_eq!(smart_resize(1080, 1920, 65536, 16_777_216, 32).unwrap(), (1088, 1920));
        assert!(smart_resize(1, 300, 65536, 16_777_216, 32).is_err());
    }

    /// #1218: the grids of `smart_resize` (the Qwen-VL-style towers) and `token_grid` (Muse Spark's) are never past the blocks their tower is sized
    /// for, whatever the picture's shape: long thin pictures (whose processors' rounding raises the short side to a block beside the long one),
    /// sizes about each rounding's edge, absurd sizes; a picture no grid fits is refused, and the pictures of the processors' own checks keep
    /// their grids (`smart_resize_as_the_processor_has_it`, `muse_grids_are_the_processors`).
    #[test]
    fn image_grids_are_never_past_their_most() {
        let mut sides: Vec<usize> = vec![1, 2, 13, 14, 15, 16, 17, 27, 28, 29, 31, 32, 33, 47, 48, 49, 63, 64, 65, 100, 1000, 10_000, 100_000];
        sides.extend((1..40).map(|k| 28 * k + 14));
        sides.extend((1..40).map(|k| 32 * k + 16));
        sides.extend([1 << 24, usize::MAX / 4]);
        for (lo, hi, f) in [(65536, 16_777_216, 32), (65536, 65536, 32), (65536, 200_000, 32), (3136, 12_845_056, 28), (784, 784, 28)] {
            for &h in &sides {
                for &w in &sides {
                    if let Ok((nh, nw)) = smart_resize(h, w, lo, hi, f) {
                        let (bh, bw) = (nh / f, nw / f);
                        assert!(nh % f == 0 && nw % f == 0 && bh >= 1 && bw >= 1 && bh * bw <= hi / (f * f), "{h} x {w} in {lo}..{hi}: {nh} x {nw}");
                    }
                }
            }
        }
        for (block, most) in [(28, 4096), (28, 256), (32, 4096), (28, 16), (28, 1)] {
            for &h in &sides {
                for &w in &sides {
                    let (a, b) = token_grid(h, w, block, most).unwrap_or_else(|| panic!("{h} x {w}: no grid in {most}"));
                    assert!(a >= 1 && b >= 1 && a * b <= most, "{h} x {w} in {most} blocks of {block}: {a} x {b}");
                }
            }
        }
        // (the shapes that passed the cap before: a picture of 1 x 63 pixels where the least and the most are one, raised to 2 x 64 blocks of a cap of
        // 64; a picture of 1 x 50,000,000 pixels, 1 x 452,548 blocks of a cap of 4,096)
        assert_eq!(smart_resize(1, 63, 65536, 65536, 32).unwrap(), (64, 1024));
        assert_eq!(token_grid(1, 50_000_000, 28, 4096), Some((1, 4096)));
        assert_eq!(token_grid(50_000_000, 1, 28, 4096), Some((4096, 1)));
        assert_eq!(token_grid(1, 10_000, 28, 16), Some((1, 16)));
        assert_eq!(token_grid(28, 28, 28, 0), None);
        assert!(smart_resize(64, 64, 0, 512, 32).is_err(), "no block of 32 x 32 pixels fits 512");
    }

    /// A grey picture of `w` x `h` pixels as the smallest PNG (stored blocks, at most 65,535 bytes each).
    pub(super) fn grey_png(w: usize, h: usize) -> Vec<u8> {
        let raw: Vec<u8> = (0..h).flat_map(|y| std::iter::once(0).chain((0..3 * w).map(move |x| ((x + y) % 251) as u8))).collect();
        let adler = raw.iter().fold((1u32, 0u32), |(a, b), &v| ((a + v as u32) % 65521, (b + (a + v as u32) % 65521) % 65521));
        let mut z = vec![0x78, 0x01];
        let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
        for (i, b) in blocks.iter().enumerate() {
            z.push(u8::from(i + 1 == blocks.len()));
            z.extend((b.len() as u16).to_le_bytes());
            z.extend((!(b.len() as u16)).to_le_bytes());
            z.extend(*b);
        }
        z.extend(((adler.1 << 16) | adler.0).to_be_bytes());
        let crc = |d: &[u8]| {
            !d.iter().fold(!0u32, |mut c, &b| {
                c ^= b as u32;
                for _ in 0..8 {
                    c = (c >> 1) ^ (0xEDB8_8320 & (!(c & 1)).wrapping_add(1));
                }
                c
            })
        };
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |tag: &[u8; 4], data: &[u8]| {
            png.extend((data.len() as u32).to_be_bytes());
            let body: Vec<u8> = tag.iter().chain(data).copied().collect();
            png.extend(&body);
            png.extend(crc(&body).to_be_bytes());
        };
        let mut head = (w as u32).to_be_bytes().to_vec();
        head.extend((h as u32).to_be_bytes());
        head.extend([8, 2, 0, 0, 0]);
        chunk(b"IHDR", &head);
        chunk(b"IDAT", &z);
        chunk(b"IEND", &[]);
        png
    }

    /// #1218: every way a tower reads an image (the Qwen-VL processors' resize, Muse Spark's grid of tokens, Pixtral's longest side, tiles, MiniCPM-V's
    /// slices, Nemotron 3.5's grid of patches) gives a picture of an extreme shape no more tokens than the tower is sized for (`Prep::most_tokens`), or refuses it: 1 x 10,000,
    /// 10,000 x 1, and sizes about each rounding's edge.
    #[test]
    fn an_extreme_picture_has_no_more_tokens_than_its_tower_is_sized_for() {
        let plain = |lo: usize, hi: usize| Prep {
            min_pixels: lo,
            max_pixels: hi,
            image_token: 7,
            patch: 16,
            merge: 2,
            frames: 2,
            place: "<i>",
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        };
        let tokens = Prep { min_pixels: 28 * 28, max_pixels: 16 * 28 * 28, patch: 14, tokens: Some(TokenCut { most: 16, marks: Some([5, 6]) }), ..plain(0, 0) };
        let pixtral = Prep {
            min_pixels: 1,
            max_pixels: 256 * 256,
            frames: 1,
            pixtral: Some(PixCut { longest: 256, mean: [0.5; 3], std: [0.5; 3], marks: [5, 6] }),
            ..plain(0, 0)
        };
        let tiles = Prep {
            min_pixels: 16,
            max_pixels: 48,
            patch: 2,
            merge: 1,
            frames: 1,
            tiles: Some((crate::runtime::kinds::Tiles { side: 4, grids: vec![(4, 4), (4, 8), (8, 4)] }, 1)),
            ..plain(0, 0)
        };
        let nemotron = Prep {
            min_pixels: 1,
            max_pixels: 1024 * 16 * 16,
            frames: 1,
            grid: Some(GridCut { least: 64, most: 1024, mean: [0.5; 3], std: [0.5; 3], marks: [5, 6] }),
            ..plain(0, 0)
        };
        let preps = [
            ("qwen", plain(65536, 16_777_216)),
            ("qwen at its least", plain(65536, 65536)),
            ("muse", tokens),
            ("pixtral", pixtral),
            ("tiles", tiles),
            ("slices", minicpm_slices(448)),
            ("nemotron", nemotron),
        ];
        let shapes = [(1, 10_000), (10_000, 1), (1, 63), (63, 1), (2, 400), (1, 449), (17, 3365), (31, 6200), (33, 6600), (1, 1)];
        for (name, prep) in &preps {
            for &(h, w) in &shapes {
                if let Ok(img) = prep.image(&grey_png(w, h)) {
                    assert!(img.tokens() <= prep.most_tokens(), "{name}: {w} x {h}: {} tokens, the tower sized for {}", img.tokens(), prep.most_tokens());
                }
            }
        }
    }

    #[test]
    fn a_resize_that_keeps_a_flat_image_flat() {
        let rgb: Vec<u8> = (0..37 * 23).flat_map(|_| [200u8, 10, 99]).collect();
        for (nw, nh) in [(64, 32), (16, 64), (37, 96)] {
            let out = resize(&rgb, 37, 23, nw, nh);
            assert_eq!(out.len(), nw * nh * 3);
            assert!(out.chunks(3).all(|p| p == [200, 10, 99]), "{nw} x {nh}");
        }
    }

    #[test]
    fn positions_of_text_and_an_image() {
        // text 0..3, an image of 2 x 3 tokens from position 3 (its rows and columns from there), then text from 3 + 3
        let ids = [1, 2, 3, 9, 9, 9, 9, 9, 9, 4, 5];
        let (p, next) = positions(&ids, 9, &[(2, 3)], false).unwrap();
        assert_eq!(&p[..3], &[[0; 3], [1; 3], [2; 3]]);
        assert_eq!(&p[3..9], &[[3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 4, 3], [3, 4, 4], [3, 4, 5]]);
        assert_eq!(&p[9..], &[[6; 3], [7; 3]]);
        assert_eq!(next, 8);
        assert!(positions(&ids, 9, &[(2, 2)], false).is_err());
        assert!(positions(&ids, 9, &[], false).is_err());
        assert_eq!(positions(&[5, 6], 9, &[], false).unwrap(), (vec![[0; 3], [1; 3]], 2));
        // Ling 3's positions, about the image's own: a row's offset is r - (rows - 1) / 2, a column's c - (columns - 1) / 2, and the text goes on from
        // the image's position + 1 (4 rows of 3 at position 1: the first row at 0; at position 0 it would be below 0)
        let ids = [1, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 4, 5];
        let (p, next) = positions(&ids, 9, &[(4, 3)], true).unwrap();
        assert_eq!(&p[..5], &[[0; 3], [1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 1, 0]]);
        assert_eq!((&p[12], &p[13..], next), (&[1, 3, 2], &[[2; 3], [3; 3]][..], 4));
        let (p, next) = positions(&ids[1..], 9, &[(4, 3)], true).unwrap();
        assert_eq!((p[0], p[11], p[12], next), ([0, -1, -1], [0, 2, 1], [1; 3], 3));
        // the template's one place an image, made as long as its tokens
        let img = |gh, gw| {
            Arc::new(Image {
                gh,
                gw,
                patches: Vec::new(),
                merge: 2,
                key: [0; 32],
                tiles: None,
                slices: None,
                marks: None,
                clip: None,
                newline: false,
                lines: false,
                page: None,
                named: None,
            })
        };
        assert_eq!(expand(&[1, 9, 2, 9, 3], 9, &[img(2, 4), img(4, 2)]).unwrap(), [1, 9, 9, 2, 9, 9, 3]);
        assert!(expand(&[1, 9, 9], 9, &[img(2, 2)]).is_err());
    }

    #[test]
    fn rope_rows_of_text_are_the_plain_tables() {
        let (c0, s0) = crate::weights::rope_tables(1e7, 64, 40);
        let rows: Vec<[i32; 3]> = (0..40).map(|p| [p; 3]).collect();
        let (c, s) = rope_rows(1e7, 32, &rows);
        assert_eq!((c, s), (c0, s0));
    }

    /// The executor's M-RoPE (each angle of a row from the plain table's row of the position its section takes: `Rope::mrope_axis`, kernels/attn.cu `at_rot`)
    /// is the release's rows (`rope_rows`, which the release's engine wrote into its tables) bit for bit, for a prompt with two images at the release's rotary
    /// (theta 1e7, 64 channels turned, sections 11, 11 and 10).
    #[test]
    fn the_executors_mrope_is_the_releases_rows() {
        use crate::runtime::kinds::Rope;
        let mut r = Rope::plain(1e7, 64);
        r.mrope = Some([11, 11, 10]);
        let ids: Vec<u32> = [1, 2].into_iter().chain(std::iter::repeat_n(9, 6)).chain([3]).chain(std::iter::repeat_n(9, 12)).chain([4, 5]).collect();
        let (pos, next) = positions(&ids, 9, &[(2, 3), (4, 3)], false).unwrap();
        assert_eq!(next, 2 + 3 + 1 + 4 + 2);
        let (cos, sin) = rope_rows(1e7, 32, &pos);
        let (tc, ts) = crate::gemma4::rotary(1e7, 64, 32, 64);
        for (row, p) in pos.iter().enumerate() {
            for k in 0..32 {
                let at = p[r.mrope_axis(k)] as usize * 32 + k;
                assert_eq!((cos[row * 32 + k], sin[row * 32 + k]), (tc[at], ts[at]), "row {row} angle {k}");
            }
        }
    }

    /// The size a padded image is taken at (`padded_fit`): its own within the most blocks; past them the largest of its shape that is within, a pixel at
    /// least a side.
    #[test]
    fn a_padded_image_keeps_its_size_or_its_shape() {
        assert_eq!(padded_fit(375, 500, 40, 655), (375, 500));
        assert_eq!(padded_fit(1, 1, 40, 1), (1, 1));
        for (h, w) in [(3000, 4000), (4000, 3000), (9, 40_000), (1100, 1000)] {
            let (nh, nw) = padded_fit(h, w, 40, 655);
            let blocks = |h: usize, w: usize| h.div_ceil(40) * w.div_ceil(40);
            assert!(blocks(nh, nw) <= 655 && nh >= 1 && nw >= 1, "{h} x {w}: {nh} x {nw}");
            let long = nh.max(nw) + 1;
            assert!(blocks((h * long).div_ceil(h.max(w)), (w * long).div_ceil(h.max(w))) > 655, "{h} x {w}: {nh} x {nw} is not the largest");
            assert!((nh as f64 * w as f64 / h as f64 - nw as f64).abs() <= w as f64 / h as f64, "{h} x {w}: {nh} x {nw}");
        }
    }

    /// A transparent image over the gray squares (`on_squares`): 8 pixels a side, the light one at the top left, a half-clear pixel between its color and
    /// the square's.
    #[test]
    fn a_clear_image_is_laid_on_gray_squares() {
        let (w, h) = (17, 9);
        let mut rgb = [10u8, 20, 30].repeat(w * h);
        let mut alpha = vec![0u8; w * h];
        (alpha[1], alpha[2]) = (255, 128);
        on_squares(&mut rgb, &alpha, w);
        let at = |x: usize, y: usize| [0, 1, 2].map(|c| rgb[(y * w + x) * 3 + c]);
        assert_eq!((at(0, 0), at(7, 7), at(8, 0), at(0, 8), at(8, 8), at(16, 0)), ([204; 3], [204; 3], [153; 3], [153; 3], [204; 3], [204; 3]));
        assert_eq!((at(1, 0), at(2, 0)), ([10, 20, 30], [107, 112, 117]));
    }

    /// The fixture's picture (tests/fixtures/shapes.png: 500 x 375 pixels, neither side a whole number of blocks, so it is resized).
    const SHAPES: &[u8] = include_bytes!("../tests/fixtures/shapes.png");

    /// A digest of an image's patches as the tower reads them (sha256 of the bf16 values, little-endian, in the image's own order).
    fn digest(img: &Image) -> String {
        use sha2::{Digest, Sha256};
        let bytes: Vec<u8> = img.patches.iter().flat_map(|x| x.to_le_bytes()).collect();
        Sha256::digest(&bytes).iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Muse Spark's preprocessing on any machine: the fixture's picture at the release's settings (patches of 14 in blocks of 2, two frames, up to 4,096
    /// tokens) is resized to 26 x 34 patches (221 tokens) and its pixel tensor is, value for value, the one transformers 5.18.0's
    /// `MuseGlimmerImageProcessor` makes with those settings (torchvision 0.28.0, Lanczos on the CPU), rounded to bf16, its patches put in the blocks'
    /// order: the digest is of the processor's tensor, taken apart from this code. The decode, the grid, the Lanczos resize, the normalization and a
    /// patch's frames before its channels are held by it; and its tokens are put between its marks.
    #[test]
    fn a_muse_images_pixels_are_the_processors() {
        let cut = TokenCut { most: 4096, marks: Some([5, 6]) };
        let prep = Prep {
            min_pixels: 28 * 28,
            max_pixels: 4096 * 28 * 28,
            image_token: 7,
            patch: 14,
            merge: 2,
            frames: 2,
            place: "<i>",
            tiles: None,
            slices: None,
            tokens: Some(cut),
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        };
        let img = prep.image(SHAPES).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((img.gh, img.gw, img.merge, img.tokens(), img.patches.len()), (26, 34, 2, 221, 26 * 34 * 1176));
        assert_eq!(digest(&img), "4c44489b9a9b7909a9c72172dde40cd915d4fee5ec04aae893aa12ba3d50d533");
        assert_eq!(expand(&[1, 7, 2], 7, &[Arc::new(img)]).unwrap(), [vec![1, 5], vec![7; 221], vec![6, 2]].concat());
    }

    /// Ling 3's and Intern-S2-Mobius's preprocessing on any machine, from the release's own preprocessor_config.json and its recorded config: the fixture's
    /// picture as 24 x 32 patches (192 tokens), its values the ones transformers 5.18.0 makes at those settings, rounded to bf16 (the digests are of its
    /// tensors, taken apart from this code). Ling 3's class is its repository's, whose arithmetic is transformers' `Qwen2VLImageProcessorPil`'s: Pillow's
    /// resize, 1 / 255, CLIP's mean and deviation; Intern-S2-Mobius's is `Qwen2VLImageProcessor` (torchvision's resize, 0.5 and 0.5). A Ling 3 file with no
    /// bounds has the class's own; one with a rescale of its own is refused.
    #[test]
    fn ling_and_intern_images_pixels_are_the_processors() {
        let ling = r#"{"min_pixels": 4096, "max_pixels": 4194304, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711], "image_token": "<|image_pad|>",
            "video_token": "<|video_pad|>", "use_interleaved_frame_timestamp": true, "image_processor_type": "BailingMM2ImageProcessor",
            "processor_class": "BailingMM2Processor"}"#;
        let intern = r#"{"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "processor_class": "Qwen3VLProcessor", "image_processor_type":
            "Qwen2VLImageProcessorFast"}"#;
        let dir = std::env::temp_dir().join(format!("glyd-ling-pixels-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let load = |text: &str, header: &str| {
            let h: serde_json::Value = serde_json::from_str(header).unwrap();
            let d = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
            std::fs::write(dir.join("preprocessor_config.json"), text).unwrap();
            Prep::load(&dir, d.desc.vision.as_ref().unwrap(), Some(1 << 20))
        };
        let (lh, ih) = (include_str!("../tests/fixtures/headers/Ling-3.2-air.json"), include_str!("../tests/fixtures/headers/Intern-S2-Mobius.json"));
        for (what, text, header, bounds, centred, want) in [
            ("Ling 3", ling, lh, (4096, 1 << 20), true, "f4353de96eddb506b4111bfaa6cc05afc8fcde1a5bcdae9cdd5ec9d5f21d1fb9"),
            ("Intern-S2-Mobius", intern, ih, (65536, 1 << 20), false, "b9b175f6a8b307e83da776c1ce498fa2e01921354b2d506cd820d86bf5250b5c"),
        ] {
            let prep = load(text, header).unwrap_or_else(|e| panic!("{what}: {}", e.msg));
            assert_eq!(((prep.min_pixels, prep.max_pixels), prep.centred, prep.norm.is_some()), (bounds, centred, centred), "{what}");
            let img = prep.image(SHAPES).unwrap_or_else(|e| panic!("{what}: {}", e.msg));
            assert_eq!((img.gh, img.gw, img.merge, img.tokens(), img.patches.len()), (24, 32, 2, 192, 24 * 32 * 1536), "{what}");
            assert_eq!(digest(&img), want, "{what}");
        }
        let bare = ling.replace("\"min_pixels\": 4096, \"max_pixels\": 4194304, ", "");
        let prep = load(&bare, lh).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((prep.min_pixels, prep.max_pixels), (4096, 1 << 20));
        assert!(load(&ling.replace("\"merge_size\": 2,", "\"merge_size\": 2, \"rescale_factor\": 0.5,"), lh).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Muse Spark's processor's grids of blocks (28 pixels, at most 4,096 or 256 tokens) are transformers 5.18.0's `smart_resize`'s
    /// (image_processing_muse_glimmer.py), taken apart from this code: square (where two grids are as near and the order of Python's set of them
    /// picks), wide, tall, past the cap, tiny, very wide; and the order of a set of pairs is CPython's (`list(set(itertools.product(..)))`).
    #[test]
    fn muse_grids_are_the_processors() {
        let sizes = [
            (1000, 1000),
            (230, 320),
            (420, 150),
            (400, 720),
            (3000, 4000),
            (4000, 3000),
            (10, 10),
            (28, 28),
            (100, 5000),
            (1080, 1920),
            (512, 512),
            (777, 333),
        ];
        let most = [(36, 36), (8, 11), (15, 5), (14, 25), (55, 73), (73, 55), (1, 1), (1, 1), (4, 179), (39, 69), (19, 19), (28, 12)];
        let few = [(16, 16), (8, 11), (15, 5), (12, 21), (14, 18), (18, 14), (1, 1), (1, 1), (2, 113), (12, 21), (16, 16), (24, 10)];
        for ((&(h, w), &a), &b) in sizes.iter().zip(&most).zip(&few) {
            assert_eq!((token_grid(h, w, 28, 4096), token_grid(h, w, 28, 256)), (Some(a), Some(b)), "{h} x {w}");
        }
        let product = |a: [i64; 2], b: [i64; 2]| [(a[0], b[0]), (a[0], b[1]), (a[1], b[0]), (a[1], b[1])];
        for (a, b, want) in [
            ([35, 36], [35, 36], vec![(35, 36), (36, 35), (36, 36), (35, 35)]),
            ([8, 9], [11, 12], vec![(9, 11), (9, 12), (8, 11), (8, 12)]),
            ([5, 6], [15, 15], vec![(5, 15), (6, 15)]),
            ([0, 1], [3, 4], vec![(1, 3), (0, 3), (0, 4), (1, 4)]),
            ([63, 64], [63, 64], vec![(64, 63), (63, 63), (63, 64), (64, 64)]),
            ([10, 11], [10, 11], vec![(10, 10), (10, 11), (11, 10), (11, 11)]),
            ([2, 3], [2, 3], vec![(2, 3), (3, 2), (3, 3), (2, 2)]),
        ] {
            assert_eq!(py_set_order(&product(a, b)), want, "{a:?} {b:?}");
        }
    }

    /// LFM3-VL's preprocessing on any machine: the fixture's picture at the release's settings (patches of 16 in blocks of 2, two frames, the bounds
    /// 65,536 to 1,048,576 pixels) is resized to 512 x 384 and its pixel tensor is, value for value, the one transformers 5.18.0's
    /// `Qwen2VLImageProcessor` makes with those settings, rounded to bf16: the digest is of the processor's tensor, taken apart from this code.
    /// The decode, the bicubic resize, the normalization and the order of the patches are held by it.
    #[test]
    fn a_whole_images_pixels_are_the_processors() {
        let prep = Prep {
            min_pixels: 65536,
            max_pixels: 1 << 20,
            image_token: 7,
            patch: 16,
            merge: 2,
            frames: 2,
            place: "<i>",
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        };
        let img = prep.image(SHAPES).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((img.gh, img.gw, img.merge, img.tokens(), img.patches.len()), (24, 32, 2, 192, 1_179_648));
        assert!(img.tiles.is_none());
        assert_eq!(digest(&img), "b9b175f6a8b307e83da776c1ce498fa2e01921354b2d506cd820d86bf5250b5c");
        // (the same bytes are the same image; another top bound is another: the key an image's rows are kept by)
        let smaller = Prep { max_pixels: 1 << 17, ..prep.clone() }.image(SHAPES).unwrap();
        assert_eq!((smaller.gh, smaller.gw, smaller.tokens()), (18, 26, 117));
        assert!(prep.image(SHAPES).unwrap().key == img.key && smaller.key != img.key);
    }

    /// Granite Vision's preprocessing on any machine: the fixture's picture at the release's settings (tiles of 384 pixels in patches of 16, the
    /// release's 27 grids, 12 rows of the text a side a tile) is the base tile and a grid of 1 x 2 tiles, 348 tokens, and its pixel tensor is, value
    /// for value, the one transformers 5.18.0's `LlavaNextImageProcessor` makes with those settings, rounded to bf16, its tiles' patches in row
    /// order: the digest is of the processor's tensor, taken apart from this code. The choice of the grid, the fit, the black padding, the base
    /// tile's resize and the order of the tiles are held by it.
    #[test]
    fn an_image_of_tiles_pixels_are_the_processors() {
        use crate::runtime::kinds::Tiles;
        let mut grids: Vec<(usize, usize)> = (1..=10).map(|c| (384, 384 * c)).collect();
        grids.extend([(768, 384), (768, 768), (768, 1152), (768, 1536), (768, 1920), (1152, 384), (1152, 768), (1152, 1152), (1536, 384), (1536, 768)]);
        grids.extend([(1920, 384), (1920, 768), (2304, 384), (2688, 384), (3072, 384), (3456, 384), (3840, 384)]);
        let tiles = Tiles { side: 384, grids };
        let prep = Prep {
            min_pixels: 384 * 384,
            max_pixels: 384 * 3840 + 384 * 384,
            image_token: 7,
            patch: 16,
            merge: 1,
            frames: 1,
            place: "<i>",
            tiles: Some((tiles, 12)),
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        };
        let img = prep.image(SHAPES).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((img.gh, img.gw, img.merge, img.patches.len()), (72, 24, 1, 1_327_104));
        assert_eq!((img.tiles, img.tokens()), (Some(TileGrid { rows: 1, cols: 2, per: 12, keep: [0, 12, 4, 20] }), 348));
        assert_eq!(digest(&img), "c311ce853cae856b23a0b920c3c3ce5d9b22c3a2a27fb96767a8b3df58a3c456");
    }

    /// MiniCPM-V 4.7's marks (the release's config.json) and its tokenizer's image id marks and digits.
    fn minicpm_slices(scale: usize) -> Prep {
        use crate::runtime::kinds::{SliceMarks, Slices};
        let marks = SliceMarks { image: [248_078, 248_079], slice: [248_088, 248_089], newline: 198 };
        let s = Slices { scale, most: 9, block: 56, marks: Some(marks) };
        let numbered = Numbered { marks: [248_090, 248_091], digits: [15, 16, 17, 18, 19, 20, 21, 22, 23, 24] };
        Prep {
            min_pixels: 56 * 56,
            max_pixels: 10 * 2 * scale * scale,
            image_token: 248_056,
            patch: 14,
            merge: 4,
            frames: 1,
            place: "<|image_pad|>\n",
            tiles: None,
            slices: Some((s, Some(numbered))),
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        }
    }

    /// MiniCPM-V 4.7's slicing arithmetic is its processor's: for each size, the grid of slices and every crop's patches (thumbnail first) that
    /// transformers 5.18.0's `MiniCPMV4_6ImageProcessor` gives at the release's settings (448 a side, up to 9 slices), taken apart from this code. Small,
    /// square, wide, tall, past the bounds and at them.
    #[test]
    fn slices_are_the_processors() {
        let want: &[((usize, usize), (usize, usize), &[(usize, usize)])] = &[
            ((500, 375), (0, 0), &[(28, 36)]),
            ((800, 600), (2, 2), &[(28, 36); 5]),
            ((448, 448), (0, 0), &[(32, 32)]),
            ((449, 449), (2, 1), &[(32, 32), (24, 44), (24, 44)]),
            ((1500, 1125), (3, 3), &[(28, 36); 10]),
            ((300, 900), (3, 1), &[(56, 20), (32, 32), (32, 32), (32, 32)]),
            ((2000, 300), (1, 4), &[(12, 84), (24, 40), (24, 40), (24, 40), (24, 40)]),
            ((1024, 683), (2, 2), &[(28, 40); 5]),
            ((100, 2000), (0, 0), &[(144, 8)]),
            ((3000, 40), (0, 0), &[(4, 272)]),
            ((60, 60), (0, 0), &[(32, 32)]),
            ((640, 480), (1, 2), &[(28, 36), (40, 28), (40, 28)]),
            ((1280, 720), (2, 3), &[(24, 44), (28, 36), (28, 36), (28, 36), (28, 36), (28, 36), (28, 36)]),
            ((720, 400), (1, 2), &[(24, 44), (32, 32), (32, 32)]),
        ];
        for &((w, h), grid, crops) in want {
            let g = sliced_grid(h, w, 9, 448);
            assert_eq!(g.unwrap_or((0, 0)), grid, "{w} x {h}");
            let (th, tw) = best_resize(h as f64, w as f64, 448, 56, g.is_none());
            let mut got = vec![(th / 14, tw / 14)];
            if let Some((gy, gx)) = g {
                let (rh, rw) = refine_size(h, w, (gy, gx), 448, 56);
                got.extend(std::iter::repeat_n((rh / gy / 14, rw / gx / 14), gy * gx));
            }
            assert_eq!(got, crops, "{w} x {h}");
        }
    }

    /// The bucketed places of a crop (`kinds::bucket`) are the ones a GPU gives a crop of 25, 49 and 100 patches a side over a table of 70 (torch's
    /// bucketize over arange on CUDA; on the CPU, where the boundaries are each rounded from f64, these three differ at some places).
    /// GLM-5.3's canvas and the size an image is resized to on it are its processor's (transformers 5.27.1's `smart_resize` and `Glm5NextImageProcessor`'s
    /// resize, run on these sizes), at the release's most of 8,000 tokens and at the server's 1,337 (1,048,576 pixels): small images grown to the least,
    /// thin ones a block wide, large ones fitted within the most by the halving over their height.
    #[test]
    fn glm_canvases_are_the_processors() {
        let sizes =
            [(375, 500), (1, 1), (10, 2000), (2000, 10), (1400, 1000), (683, 1024), (1125, 1500), (900, 300), (4000, 3000), (28, 28), (100, 100), (3000, 8000)];
        let want: [(usize, [(usize, usize, usize, usize); 12]); 2] = [
            (
                8000,
                [
                    (392, 504, 375, 500),
                    (112, 112, 112, 112),
                    (28, 2016, 10, 2000),
                    (2016, 28, 2000, 10),
                    (1400, 1008, 1400, 1000),
                    (700, 1036, 683, 1024),
                    (1148, 1512, 1125, 1500),
                    (924, 308, 900, 300),
                    (2884, 2156, 2874, 2156),
                    (112, 112, 112, 112),
                    (112, 112, 112, 112),
                    (1540, 4060, 1522, 4059),
                ],
            ),
            (
                1337,
                [
                    (392, 504, 375, 500),
                    (112, 112, 112, 112),
                    (28, 2016, 10, 2000),
                    (2016, 28, 2000, 10),
                    (1204, 868, 1204, 860),
                    (700, 1036, 683, 1024),
                    (868, 1176, 868, 1157),
                    (924, 308, 900, 300),
                    (1176, 868, 1157, 868),
                    (112, 112, 112, 112),
                    (112, 112, 112, 112),
                    (616, 1652, 616, 1642),
                ],
            ),
        ];
        for (most, rows) in want {
            for (&(h, w), &(th, tw, ch, cw)) in sizes.iter().zip(&rows) {
                assert_eq!(glm_fit(h, w, 28, 2, 16, most), Some(((th, tw), (ch, cw))), "{h} x {w} at {most}");
            }
        }
        assert_eq!(glm_canvas(10, 10, 28, 2, 16, 0), None);
    }

    #[test]
    fn a_crops_places_are_bucketed_as_a_gpu_buckets_them() {
        use crate::runtime::kinds::bucket;
        let of = |n: usize| (0..n).map(|i| bucket(i, n, 70)).collect::<Vec<_>>();
        let s25 = [0, 2, 5, 8, 11, 13, 16, 19, 22, 25, 27, 30, 33, 36, 39, 41, 44, 47, 50, 53, 55, 58, 61, 64, 67];
        assert_eq!(of(25), s25);
        let s49 = [
            0, 1, 2, 4, 5, 7, 8, 9, 11, 12, 14, 15, 17, 18, 19, 21, 22, 24, 25, 27, 28, 30, 31, 32, 34, 35, 37, 38, 39, 41, 42, 44, 45, 47, 48, 49, 51, 52, 54,
            55, 57, 58, 60, 61, 62, 64, 65, 67, 68,
        ];
        assert_eq!(of(49), s49);
        let s100 = [
            0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11, 11, 12, 13, 13, 14, 15, 16, 16, 17, 18, 18, 19, 20, 20, 21, 22, 23, 23, 24, 25, 25, 26, 27,
            27, 28, 29, 30, 30, 31, 32, 32, 33, 34, 35, 35, 36, 37, 37, 38, 39, 39, 40, 41, 41, 42, 43, 44, 44, 45, 46, 46, 47, 48, 49, 49, 50, 51, 51, 52, 53,
            53, 54, 55, 55, 56, 57, 58, 58, 59, 60, 60, 61, 62, 63, 63, 64, 65, 65, 66, 67, 67, 68, 69,
        ];
        assert_eq!(of(100), s100);
        // (a crop as wide as the table is its places one for one)
        assert_eq!(of(70), (0..70).collect::<Vec<_>>());
    }

    /// MiniCPM-V 4.7's preprocessing on any machine: the fixture's picture at the release's settings is one thumbnail of 28 x 36 patches (63 tokens),
    /// and at 224 a side a thumbnail and a grid of 2 x 2 slices of 12 x 20 patches (15 tokens each); each pixel tensor is, value for value, the one
    /// transformers 5.18.0's `MiniCPMV4_6ImageProcessor` makes, rounded to bf16 and put in the cut of `kinds::Slices`: the digests are of the
    /// processor's tensors, taken apart from this code. Its place in the text: its number, the thumbnail between its marks, the rows of slices.
    #[test]
    fn an_image_of_slices_pixels_are_the_processors() {
        let prep = minicpm_slices(448);
        let img = prep.image(SHAPES).unwrap_or_else(|e| panic!("{}", e.msg));
        let g = img.slices.as_ref().expect("slices");
        assert_eq!((&g.crops[..], g.grid, img.tokens(), img.runs(), img.patches.len()), (&[(28, 36)][..], (0, 0), 63, vec![63], 1008 * 588));
        assert_eq!(digest(&img), "68293784f05d817e58815abe34fed9b58270b4f9fe123b371974b021b19c0725");
        let small = minicpm_slices(224).image(SHAPES).unwrap_or_else(|e| panic!("{}", e.msg));
        let g = small.slices.as_ref().expect("slices");
        assert_eq!((&g.crops[..], g.grid, small.tokens(), small.runs()), (&[(12, 20); 5][..], (2, 2), 75, vec![15; 5]));
        assert_eq!(digest(&small), "eac0c7db4c02425aff046b96d5a1599db962cf3cd39faf69516735479e4cc6be");
        let pad = |n: usize| std::iter::repeat_n(248_056u32, n);
        let mut want: Vec<u32> = vec![248_090, 16, 17, 248_091, 248_078];
        want.extend(pad(15));
        want.push(248_079);
        for row in 0..2 {
            if row > 0 {
                want.push(198);
            }
            for _ in 0..2 {
                want.push(248_088);
                want.extend(pad(15));
                want.push(248_089);
            }
        }
        assert_eq!(g.ids(12), want);
        // (the template's place for each image made its number, its marks and its tokens; the first image 0)
        let ids = expand(&[5, 248_056, 198, 248_056, 7], 248_056, &[Arc::new(small), Arc::new(img)]).unwrap();
        assert_eq!((&ids[..5], ids[want.len()], ids.len()), (&[5, 248_090, 15, 248_091, 248_078][..], 198, 3 + (want.len() - 1) + 3 + 2 + 63));
    }

    /// Two prompts that begin with the same tokens and images turn those by the same positions, whatever follows: what `Places` says of a model whose rows turn by three positions, so that a prompt's
    /// start is good for one with more images after it. By the rows and columns of an image, by its middle (`centred`), and on the canvas of an image of slices, next to another or after text.
    #[test]
    fn prompts_that_begin_alike_are_placed_alike() {
        const IMG: u32 = 248_056;
        let slices = minicpm_slices(448).slices.expect("slices").0;
        let m = slices.marks().unwrap();
        // (a piece of a prompt: its tokens, and its images' or crops' sizes; `kind` tells two images of the same tokens apart)
        type Piece = (Vec<u32>, Vec<(usize, usize)>, u32);
        let crop = |marks: [u32; 2]| [&[marks[0]][..], &[IMG; 16], &[marks[1]]].concat();
        let sliced = |rows: usize, cols: usize| -> Vec<u32> {
            let line = vec![crop(m.slice); cols].concat();
            [crop(m.image), vec![line; rows].join(&m.newline)].concat()
        };
        let text: Vec<Piece> = vec![(vec![5, 6, 7], vec![], 0), (vec![9], vec![], 0)];
        let grids: Vec<Piece> = [(4, 4), (2, 8), (1, 16)].iter().zip(1..).map(|(&g, k)| (vec![IMG; 16], vec![g], k)).collect();
        let canvases: Vec<Piece> = [(0, 0), (2, 2), (1, 3)].iter().zip(1..).map(|(&(r, c), k)| (sliced(r, c), vec![(16, 16); 1 + r * c], k)).collect();
        let place = |way: usize, of: &[&Piece]| -> Vec<[i64; 3]> {
            let ids: Vec<u32> = of.iter().flat_map(|p| p.0.clone()).collect();
            let sizes: Vec<(usize, usize)> = of.iter().flat_map(|p| p.1.clone()).collect();
            match way {
                2 => canvas_positions(&ids, IMG, &slices, &sizes).unwrap().0.into_iter().map(|p| p.map(i64::from)).collect(),
                _ => positions(&ids, IMG, &sizes, way == 1).unwrap().0.into_iter().map(|p| p.map(i64::from)).collect(),
            }
        };
        for (way, images) in [(0, &grids), (1, &grids), (2, &canvases)] {
            let pieces: Vec<&Piece> = text.iter().chain(images).collect();
            // (four pieces each, text before the first: every two prompts, compared as far as they are the same)
            let n = pieces.len();
            let prompts: Vec<Vec<&Piece>> = (0..n * n * n).map(|k| vec![&text[0], pieces[k % n], pieces[k / n % n], pieces[k / n / n]]).collect();
            // (two runs of the image token with nothing between them are one place: `expand_media` puts marks there, or the prompt has none)
            let apart = |p: &&Vec<&Piece>| way == 2 || p.windows(2).all(|w| w[0].1.is_empty() || w[1].1.is_empty());
            let prompts: Vec<_> = prompts.iter().filter(apart).map(|p| (p, place(way, p))).collect();
            for (a, x) in &prompts {
                for (b, y) in &prompts {
                    let mut same = 0;
                    for (p, q) in a.iter().zip(b.iter()) {
                        if p.2 != q.2 {
                            // (the marks before the first token that shows something else)
                            same += p.0.iter().zip(&q.0).take_while(|(t, u)| t == u && **t != IMG).count();
                            break;
                        }
                        let n = p.0.iter().zip(&q.0).take_while(|(t, u)| t == u).count();
                        same += n;
                        if n < p.0.len().max(q.0.len()) {
                            break;
                        }
                    }
                    let at = x.iter().zip(y).take_while(|(p, q)| p == q).count();
                    assert!(at >= same, "way {way}: {:?} and {:?} are the same for {same} tokens, and placed alike for {at}", kinds_of(a), kinds_of(b));
                }
            }
        }
        fn kinds_of(p: &[&Piece]) -> Vec<(usize, u32)> {
            p.iter().map(|x| (x.0.len(), x.2)).collect()
        }
    }

    /// MiniCPM-V 4.7's canvas positions are transformers 5.18.0's `MiniCPMV4_7Model.get_rope_index` of the release's own prompts (made by its processor
    /// and chat template: one image of 2 x 2 slices; two images in a message, one of 3 x 3 slices; an image after text in a later turn, a tall one of 3 x
    /// 1 slices; a wide one of 1 x 4), on the CPU and on the GPU alike: the digests are of its positions, the next position its rope deltas'.
    #[test]
    fn canvas_positions_are_the_releases() {
        let s = minicpm_slices(448).slices.expect("slices").0;
        let one: &[(u32, usize)] = &[
            (248045, 1),
            (846, 1),
            (198, 1),
            (248090, 1),
            (15, 1),
            (248091, 1),
            (248078, 1),
            (248056, 63),
            (248079, 1),
            (248088, 1),
            (248056, 63),
            (248089, 1),
            (248088, 1),
            (248056, 63),
            (248089, 1),
            (198, 1),
            (248088, 1),
            (248056, 63),
            (248089, 1),
            (248088, 1),
            (248056, 63),
            (248089, 1),
            (198, 1),
            (72240, 1),
            (424, 1),
            (13, 1),
            (248046, 1),
            (198, 1),
            (248045, 1),
            (74455, 1),
            (198, 1),
            (248068, 1),
            (271, 1),
            (248069, 1),
            (271, 1),
        ];
        let mut two: Vec<(u32, usize)> = vec![(248045, 1), (846, 1), (198, 1), (248090, 1), (15, 1), (248091, 1), (248078, 1), (248056, 63), (248079, 1)];
        for row in 0..3 {
            if row > 0 {
                two.push((198, 1));
            }
            for _ in 0..3 {
                two.extend([(248088, 1), (248056, 63), (248089, 1)]);
            }
        }
        two.extend([(198, 1), (248090, 1), (16, 1), (248091, 1), (248078, 1), (248056, 63), (248079, 1), (198, 1), (22365, 1), (30, 1), (248046, 1)]);
        two.extend([(198, 1), (248045, 1), (74455, 1), (198, 1), (248068, 1), (271, 1), (248069, 1), (271, 1)]);
        let later: &[(u32, usize)] = &[
            (248045, 1),
            (846, 1),
            (198, 1),
            (12675, 1),
            (13, 1),
            (248046, 1),
            (198, 1),
            (248045, 1),
            (74455, 1),
            (198, 1),
            (248068, 1),
            (271, 1),
            (248069, 1),
            (271, 1),
            (9419, 1),
            (13, 1),
            (248046, 1),
            (198, 1),
            (248045, 1),
            (846, 1),
            (198, 1),
            (2939, 1),
            (411, 1),
            (30, 1),
            (198, 1),
            (248090, 1),
            (15, 1),
            (248091, 1),
            (248078, 1),
            (248056, 70),
            (248079, 1),
            (248088, 1),
            (248056, 64),
            (248089, 1),
            (198, 1),
            (248088, 1),
            (248056, 64),
            (248089, 1),
            (198, 1),
            (248088, 1),
            (248056, 64),
            (248089, 1),
            (248046, 1),
            (198, 1),
            (248045, 1),
            (74455, 1),
            (198, 1),
            (248068, 1),
            (271, 1),
            (248069, 1),
            (271, 1),
        ];
        let wide: &[(u32, usize)] = &[
            (248045, 1),
            (846, 1),
            (198, 1),
            (248090, 1),
            (15, 1),
            (248091, 1),
            (248078, 1),
            (248056, 63),
            (248079, 1),
            (248088, 1),
            (248056, 60),
            (248089, 1),
            (248088, 1),
            (248056, 60),
            (248089, 1),
            (248088, 1),
            (248056, 60),
            (248089, 1),
            (248088, 1),
            (248056, 60),
            (248089, 1),
            (198, 1),
            (4274, 1),
            (13, 1),
            (248046, 1),
            (198, 1),
            (248045, 1),
            (74455, 1),
            (198, 1),
            (248068, 1),
            (271, 1),
            (248069, 1),
            (271, 1),
        ];
        let cases: [(&[(u32, usize)], Vec<(usize, usize)>, &str, u32); 4] = [
            (one, vec![(28, 36); 5], "70d1ed06eac46c105fd431d807d34614600513a6a2ada280f831cb37cdc694bb", 37),
            (&two, vec![(28, 36); 11], "70ad55e6e5811cc9ca9604de1ea6e4a90c7bb23c8114b0126fd91c82b353d9f6", 58),
            (later, vec![(56, 20), (32, 32), (32, 32), (32, 32)], "e80ccc774ba87938ee0708c553f07363bf4a0cd68b93568988d510210299d5dc", 62),
            (wide, vec![(12, 84), (24, 40), (24, 40), (24, 40), (24, 40)], "b9717de0739eeb88c30aff53c181810e49ccd24b096fdd51809eb2dc37853c70", 58),
        ];
        for (k, (rle, crops, want, next)) in cases.into_iter().enumerate() {
            let ids: Vec<u32> = rle.iter().flat_map(|&(t, n)| std::iter::repeat_n(t, n)).collect();
            let (pos, after) = canvas_positions(&ids, 248_056, &s, &crops).unwrap_or_else(|e| panic!("case {k}: {}", e.msg));
            let text: Vec<String> = pos.iter().map(|p| format!("{},{},{}", p[0], p[1], p[2])).collect();
            use sha2::{Digest, Sha256};
            let got: String = Sha256::digest(text.join(";").as_bytes()).iter().map(|x| format!("{x:02x}")).collect();
            assert_eq!((got.as_str(), after), (want, next), "case {k}");
        }
        // (crops that do not fit the prompt's places are refused in words)
        let ids: Vec<u32> = one.iter().flat_map(|&(t, n)| std::iter::repeat_n(t, n)).collect();
        assert!(canvas_positions(&ids, 248_056, &s, &[(28, 36); 4]).is_err() && canvas_positions(&ids, 248_056, &s, &[(28, 36); 6]).is_err());
        assert!(canvas_positions(&ids, 248_056, &s, &[(28, 32); 5]).is_err());
    }

    /// Cosmos3-Edge's processor's sizes and its patches: a side under a block of 32 pixels is first scaled up to it with the other, each cut to whole
    /// pixels (transformers 5.23.0's `Cosmos3EdgeImageProcessor`: 20 x 300 pixels as 32 x 480), and a patch's pixels are each its three channels in
    /// turn: the same picture's patches by the same settings of channels first hold the same values, channel by channel.
    #[test]
    fn a_patch_of_channels_last_is_the_same_pixels_in_turn() {
        assert_eq!((grown(20, 300, 32), grown(300, 20, 32), grown(32, 33, 32), grown(7, 9, 32)), ((32, 480), (480, 32), (32, 33), (32, 41)));
        let first = Prep {
            min_pixels: 65536,
            max_pixels: 1 << 20,
            image_token: 19,
            patch: 16,
            merge: 2,
            frames: 1,
            place: "<|vision_start|><|image_pad|><|vision_end|>",
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: None,
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        };
        let last = Prep { channel_last: true, ..first.clone() };
        let (a, b) = (first.image(SHAPES).unwrap(), last.image(SHAPES).unwrap());
        assert_eq!((a.gh, a.gw, a.patches.len()), (b.gh, b.gw, b.patches.len()));
        assert!(a.patches != b.patches);
        for (x, y) in a.patches.chunks(768).zip(b.patches.chunks(768)) {
            assert!((0..768).all(|i| y[i] == x[i % 3 * 256 + i / 3]));
        }
    }

    /// The small random models that read images, as `logitsmodel CASE DIR --servable` makes them for the GPU job's image checks: the description
    /// has the tower, the image processor's settings written beside it are read, the tokenizer has the image's place with the image token at the
    /// id config.json names, the release's chat template writes an image part as that place, and the fixture's picture is as many tokens as the
    /// family's arithmetic says for the small tower (LFM3-VL's: 512 x 384 pixels in blocks of 32; Granite Vision's: tiles of 64 pixels, two rows a
    /// side a tile, the base tile and the kept part of a grid of 1 x 2 tiles with a newline a row; MiniCPM-V 4.7's: the release's thumbnail of 28 x
    /// 36 patches; MiniCPM-OCR's: the same thumbnail, a token a block of 2 x 2 patches; GLM-5.3's: the canvas of 392 x 504 pixels, a token a block of 28; Ling 3's, Intern-S2-Mobius's and Cosmos3-Edge's: blocks of 32; Granite Docling's: a page of 6 x 8 tiles
    /// of 64 pixels and the whole page as one more, four tokens each by the coarse route; Step 5's: 5 x 4 crops of 112 pixels, four tokens each, and the
    /// overview's 16; dots3.note's and MiniMax-M3.1's: blocks of 28; Kimi-K3's: the image as it is, padded to 19 x 14 blocks of 28; Muse Spark's: 26 x 34 patches in blocks of 2 x 2, within its 256 tokens, between two marks).
    #[cfg(feature = "dev")]
    #[test]
    fn the_small_models_that_read_images_are_servable() {
        for (case, place, tokens) in [
            ("lfm3-vl", "<|vision_start|><|image|><|vision_end|>", 192),
            ("granite-vision", "<image>\n", 4 + 2 * 3),
            ("minicpm-v", "<|image_pad|>\n", 63),
            ("minicpm-ocr", "<|image_pad|>\n", 252),
            ("glm-vl", "<|begin_of_image|><|image|><|end_of_image|>", 252),
            ("ling-vl", "<|vision_start|><|image_pad|><|vision_end|>", 192),
            ("intern-vl", "<|vision_start|><|image_pad|><|vision_end|>", 192),
            ("docling-vl", "<image>", (6 * 8 + 1) * 4),
            ("cosmos-vl", "<|vision_start|><|image_pad|><|vision_end|>", 192),
            ("inkling2-vl", "<|message_user|><|content_image|><|unused_200054|><|end_message|>", 130),
            ("step5-vl", "<im_patch>", 5 * 4 * 4 + 16),
            ("dots-vl", "<|img|><|imgpad|><|endofimg|>", 13 * 18),
            ("kimi-vl", "<|media_pad|>", 14 * 18),
            ("minimax-vl", "]<]start of image[>[]<]image[>[]<]end of image[>[", 13 * 18),
            ("unlimited-vl", "<image>", 16 * 17 + 1),
            ("unlimited2-vl", "<PAGE><image>", 16 * 17 + 1),
            ("retrieval-vl", "[IMG]", 8 * 6),
            ("muse", "<|patch|>", 221),
        ] {
            let dir = std::env::temp_dir().join(format!("glyd-seeing-{}-{case}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            match case {
                "lfm3-vl" => crate::logits::lfm3_vl_random(&dir),
                "minicpm-v" => crate::logits::minicpm_v_random(&dir),
                "minicpm-ocr" => crate::logits::minicpm_ocr_random(&dir),
                "glm-vl" => crate::logits::glm_vl_random(&dir),
                "ling-vl" => crate::logits::ling_vl_random(&dir),
                "intern-vl" => crate::logits::intern_vl_random(&dir),
                "docling-vl" => crate::logits::docling_vl_random(&dir),
                "cosmos-vl" => crate::logits::cosmos_vl_random(&dir),
                "inkling2-vl" => crate::logits::inkling2_vl_random(&dir),
                "step5-vl" => crate::logits::step5_vl_random(&dir),
                "dots-vl" => crate::logits::dots_vl_random(&dir),
                "kimi-vl" => crate::logits::kimi_vl_random(&dir),
                "minimax-vl" => crate::logits::minimax_vl_random(&dir),
                "unlimited-vl" => crate::logits::unlimited_vl_random(&dir),
                "unlimited2-vl" => crate::logits::unlimited2_vl_random(&dir),
                "retrieval-vl" => crate::logits::retrieval_vl_random(&dir),
                "muse" => crate::muse_ref::random(&dir),
                _ => crate::logits::granite_vision_random(&dir),
            }
            .unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            crate::logits::write_seeing_files(&dir, case).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let (d, _) = crate::runtime::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            // (a tower the GPU's kernels take: a small model they refuse is one no check runs)
            if let Some(t) = &d.tower {
                crate::tower::takes(t).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            }
            let prep = match (&d.tower, &d.desc.vision) {
                (Some(t), _) => Prep::load_stages(&dir, t, Some(1 << 20)),
                (None, Some(v)) => Prep::load(&dir, v, Some(1 << 20)),
                (None, None) => panic!("{case}: no tower"),
            }
            .unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            assert_eq!(prep.place, place, "{case}");
            let img = prep.image(SHAPES).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            assert_eq!(img.tokens(), tokens, "{case}");
            assert!(img.tokens() <= prep.most_tokens(), "{case}");
            // (the place is tokens of its own, one of them the image's; an image's place is then as long as its tokens)
            let tok = crate::tok::Tok::load(&dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let ids = tok.encode_with(&format!("a{place}b"), false).unwrap();
            assert_eq!(ids.iter().filter(|&&i| i == prep.image_token).count(), 1, "{case}: {ids:?}");
            assert!(!ids.contains(&0), "{case}: {ids:?}");
            // (an image of slices' place has its marks too: its number's three and the thumbnail's two; Muse Spark's its two; a page's each tile's two, a
            // newline a row of tiles, the last mark; an image of crops' each square's two and one after each row of crops but the last; an image of lines' one a row)
            let marks = if let Some([before, after]) = &img.named {
                before.len() + after.len()
            } else if let Some(p) = &img.page {
                2 * p.tiles() + p.rows + 1
            } else if let (Some(_), Some(g)) = (&prep.crops, &img.slices) {
                2 * g.crops.len() + g.grid.0 - 1
            } else if img.slices.is_some() && prep.views.is_none() {
                5
            } else if img.lines {
                img.gh / img.merge
            } else if img.marks.is_some() {
                2
            } else {
                0
            };
            assert_eq!(expand(&ids, prep.image_token, &[Arc::new(img)]).unwrap().len(), ids.len() + tokens + marks - 1, "{case}");
            let chat = crate::chat::Chat::load(&dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg)).unwrap_or_else(|| panic!("{case}: no chat template"));
            // (the embedding model's template puts a space after an image's place)
            let written = if case == "retrieval-vl" { "[IMG] " } else { place };
            // (Kimi-K3's template, MiniMax-M3.1's turns here and Unlimited OCR's read a message's content as a text: the place is written in it)
            let text = matches!(case, "kimi-vl" | "minimax-vl" | "unlimited-vl" | "unlimited2-vl");
            assert_eq!(chat.writes_image_as(written), !text, "{case}: {:?}", chat.image_part());
            assert_eq!(chat.image_part().is_none(), text || case == "inkling2-vl", "{case}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}
