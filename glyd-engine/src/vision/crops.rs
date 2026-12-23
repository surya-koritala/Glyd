//! An image read as crops and an overview (`CropCut`, `kinds::Crops`: Step 5's processor, vLLM's `Step3VLImageProcessor` and `ImagePatcher`). The
//! release has no image processor's settings of its own: the sizes are its config's (the overview's side, the tokens a square is), the rest is the
//! processor's arithmetic, written here from it.

use super::{added_token, bf16, resize_f32_by, resize_pillow_by, shaped, Image, Prep, Resample, SliceGrid};
use crate::ffi::{err, Error, Result};
use crate::runtime::kinds::TowerDesc;
use std::path::Path;

/// The longest side an image is read at: a longer one is shrunk to it first.
const LONGEST: usize = 3024;
/// The most crops an image is read as here (the processor has no bound: a strip a few pixels high would be hundreds). A strip 32 pixels high at the
/// longest side is 95.
const MOST: usize = 96;
/// The mean and the deviation of each channel (CLIP's).
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// How an image is read as an overview of `whole` pixels a side and crops of `side`: the marks of a crop and of an image, and the one after a row of crops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropCut {
    pub whole: usize,
    pub side: usize,
    pub crop: [u32; 2],
    pub image: [u32; 2],
    pub line: u32,
}

/// Where an image's crops are (`CropCut::plan`): the size it is first resized to, the size it is resized to again for its crops, a crop's window (square,
/// laid from the top left, side by side) and the grid of them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropPlan {
    pub first: (usize, usize),
    pub sized: (usize, usize),
    pub window: usize,
    pub grid: (usize, usize),
}

impl CropCut {
    /// The side of the window an image of a longest side of `long` pixels and a shortest of `short` is cropped by; 0: it has no crops. An image under the
    /// overview's side has crops only where it is over 1.5 times as long as it is wide, of its short side; a larger one of `side`, or of its short side
    /// where that is under it and the image over 4 times as long.
    fn window(&self, long: usize, short: usize) -> usize {
        let shape = long as f64 / short as f64;
        match (long < self.whole, shape) {
            (true, s) if s > 1.5 => short,
            (true, _) => 0,
            (false, s) if s > 4.0 => short.min(self.side),
            (false, _) => self.side,
        }
    }

    /// The crops of an image of `h` x `w` pixels: the image shrunk where its longest side is past `LONGEST` (each side times 3024 / the longest, cut to a
    /// whole number), then each side that holds a window made whole windows, one more where over a fifth of one is left; a side under a window is left as it
    /// is (its crops are black past it). None where a side would be nothing.
    pub fn plan(&self, h: usize, w: usize) -> Option<CropPlan> {
        let long = h.max(w);
        let first = if long > LONGEST {
            let by = LONGEST as f64 / long as f64;
            ((h as f64 * by) as usize, (w as f64 * by) as usize)
        } else {
            (h, w)
        };
        if first.0 == 0 || first.1 == 0 {
            return None;
        }
        let window = self.window(first.0.max(first.1), first.0.min(first.1));
        if window == 0 {
            return Some(CropPlan { first, sized: first, window, grid: (0, 0) });
        }
        let fit = |side: usize| match side / window {
            0 => (side, 1),
            whole => {
                let n = whole + usize::from(side as f64 / window as f64 - whole as f64 > 0.2);
                (n * window, n)
            }
        };
        let ((sh, rows), (sw, cols)) = (fit(first.0), fit(first.1));
        Some(CropPlan { first, sized: (sh, sw), window, grid: (rows, cols) })
    }

    /// The sides an image of `h` x `w` pixels is read at: its own, or the square of its longest side where a side is under 32 pixels and the other over 4
    /// times it.
    fn laid(h: usize, w: usize) -> (usize, usize) {
        let shape = w as f64 / h as f64;
        if h.min(w) < 32 && !(0.25..=4.0).contains(&shape) {
            (h.max(w), h.max(w))
        } else {
            (h, w)
        }
    }

    /// The bytes reading an image of `h` x `w` pixels holds beside its decoder's and its RGB rows' (`server::media`'s budget): the square it is laid on, its
    /// rows resized (each resize's rows of the new width at the old height, then its own), the f32 rows of the overview's resize, and the patches. An
    /// image that is refused holds none of them.
    pub fn room(&self, h: usize, w: usize) -> usize {
        let (sh, sw) = Self::laid(h, w);
        let Some(p) = self.plan(sh, sw).filter(|p| p.grid.0 * p.grid.1 <= MOST) else { return 0 };
        let of = |a: usize, b: usize, bytes: usize| a.saturating_mul(b).saturating_mul(3 * bytes);
        let square = if (sh, sw) == (h, w) { 0 } else { of(sh, sw, 1) };
        let resized = of(sh, p.first.1, 1) + of(p.first.0, p.first.1, 1) + of(p.first.0, p.sized.1, 1) + of(p.sized.0, p.sized.1, 1);
        let floats = of(p.first.0.max(p.window), self.whole, 4) + of(self.whole, self.whole, 4);
        let patches = of(p.grid.0 * p.grid.1 * self.side, self.side, 2) + of(self.whole, self.whole, 2);
        square.saturating_add(resized).saturating_add(floats).saturating_add(patches)
    }
}

/// Value `i` of an RGB image's bytes [h, w, 3] by its channel's mean and deviation: x / 255, less the mean, over the deviation, each in f32.
fn normed(rgb: &[u8], i: usize) -> f32 {
    (rgb[i] as f32 / 255.0 - MEAN[i % 3]) / STD[i % 3]
}

/// The `side` x `side` window of the RGB image `rgb` (`w` x `h`) whose top left is (`y0`, `x0`), black past the image.
fn window_of(rgb: &[u8], (h, w): (usize, usize), (y0, x0): (usize, usize), side: usize) -> Vec<u8> {
    let mut out = vec![0u8; side * side * 3];
    let cols = w.saturating_sub(x0).min(side);
    if cols == 0 {
        return out;
    }
    for y in 0..h.saturating_sub(y0).min(side) {
        let from = ((y0 + y) * w + x0) * 3;
        out[y * side * 3..(y * side + cols) * 3].copy_from_slice(&rgb[from..from + cols * 3]);
    }
    out
}

impl Prep {
    /// How the tower of crops `t` reads an image (`CropCut`): its two squares' sides, and the marks as the tokenizer has them (`<patch_start>`,
    /// `<patch_end>`, `<patch_newline>`, `<im_start>`, `<im_end>`: tokenizer.json's added tokens).
    pub(super) fn load_crops(dir: &Path, t: &TowerDesc, c: &crate::runtime::kinds::Crops) -> Result<Prep> {
        let cut = &t.patches;
        let block = cut.patch * cut.merge;
        let whole = |side: usize| side > 0 && side % block == 0;
        if !whole(c.whole) || !whole(c.side) || cut.channels != 3 || cut.frames != 1 || cut.frame_major || cut.channel_last {
            return err(format!("{}: squares of {} and {} pixels over patches of {cut:?}: not the processor of this tower", dir.display(), c.whole, c.side));
        }
        let mark = |name: &str| added_token(dir, name);
        let crops = CropCut {
            whole: c.whole,
            side: c.side,
            crop: [mark("<patch_start>")?, mark("<patch_end>")?],
            image: [mark("<im_start>")?, mark("<im_end>")?],
            line: mark("<patch_newline>")?,
        };
        Ok(Prep {
            min_pixels: block * block,
            max_pixels: MOST * c.side * c.side + c.whole * c.whole,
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
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: Some(crops),
            views: None,
        })
    }

    /// An image's bytes as a tower of crops reads them: one with a side under 32 pixels that is over 4 times as long the other way first laid at the top
    /// left of a black square of its longest side; resized (Pillow's bilinear) as `CropCut::plan` says; each crop, then the whole image, made f32 values
    /// (`normed`) and resized to its square in f32 (torch's bilinear, antialiased), rounded to bf16 and cut into patches, each its channels in turn, in the
    /// blocks' order. Its place in the text beside them.
    pub(super) fn image_crops(&self, bytes: &[u8], c: CropCut) -> Result<Image> {
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        shaped(w, h)?;
        let (lh, lw) = CropCut::laid(h, w);
        let plan = c.plan(lh, lw).ok_or_else(|| Error(format!("an image of {w} x {h}: a side of it is nothing at {LONGEST} pixels the other way")))?;
        let (rows, cols) = plan.grid;
        if rows * cols > MOST {
            return err(format!("an image of {w} x {h}: it would be read as {} crops, more than the {MOST} an image may be here", rows * cols));
        }
        let rgb = if (lh, lw) == (h, w) { rgb } else { window_of(&rgb, (h, w), (0, 0), lh) };
        let first = resize_pillow_by(&rgb, lw, lh, plan.first.1, plan.first.0, Resample::Bilinear);
        drop(rgb);
        let mut patches = Vec::with_capacity((rows * cols * c.side * c.side + c.whole * c.whole) * 3);
        let mut grids = Vec::with_capacity(rows * cols + 1);
        let (p, m) = (self.patch, self.merge);
        let mut cut = |rgb: &[u8], (h, w): (usize, usize), side: usize| {
            let sq = resize_f32_by(|i| normed(rgb, i), w, h, side, side, Resample::Bilinear);
            let g = side / p;
            for (r, col) in crate::runtime::reference::tower::places(g, g, m) {
                for ch in 0..3 {
                    for y in 0..p {
                        let row = ((r * p + y) * side + col * p) * 3 + ch;
                        patches.extend((0..p).map(|x| bf16(sq[row + x * 3])));
                    }
                }
            }
            grids.push((g, g));
        };
        let run = |side: usize| std::iter::repeat_n(self.image_token, (side / (p * m)).pow(2));
        let mut text = Vec::new();
        if rows * cols > 0 {
            let sized = resize_pillow_by(&first, plan.first.1, plan.first.0, plan.sized.1, plan.sized.0, Resample::Bilinear);
            for r in 0..rows {
                if r > 0 {
                    text.push(c.line);
                }
                for col in 0..cols {
                    let crop = window_of(&sized, plan.sized, (r * plan.window, col * plan.window), plan.window);
                    cut(&crop, (plan.window, plan.window), c.side);
                    text.push(c.crop[0]);
                    text.extend(run(c.side));
                    text.push(c.crop[1]);
                }
            }
        }
        cut(&first, plan.first, c.whole);
        text.push(c.image[0]);
        text.extend(run(c.whole));
        text.push(c.image[1]);
        use std::hash::{Hash, Hasher};
        let mut k = std::collections::hash_map::DefaultHasher::new();
        (bytes, c.whole, c.side).hash(&mut k);
        Ok(Image {
            gh: grids.iter().map(|g| g.0 * g.1).sum(),
            gw: 1,
            patches,
            merge: m,
            key: k.finish(),
            tiles: None,
            slices: Some(SliceGrid { crops: grids, grid: (rows, cols), text, numbered: None, cell: m, lined: false }),
            marks: None,
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUT: CropCut = CropCut { whole: 728, side: 504, crop: [1, 2], image: [3, 4], line: 5 };

    /// The crops of images of many shapes as vLLM's `ImagePatcher` gives them (`get_num_patches` and the sizes on the way, run for these).
    #[test]
    fn the_crops_are_the_processors() {
        let at = |w: usize, h: usize| CUT.plan(h, w).map(|p| ((p.sized.1, p.sized.0), p.window, (p.grid.1, p.grid.0)));
        for ((w, h), sized, window, grid) in CROPS {
            assert_eq!(at(w, h), Some((sized, window, grid)), "{w} x {h}");
        }
        // (a side that is nothing once the other is 3,024)
        assert_eq!(CUT.plan(1, 12_000), None);
    }

    /// A window of an image, black past its edges; a value by its channel's mean and deviation.
    #[test]
    fn a_window_past_the_edge_is_black() {
        let rgb: Vec<u8> = (1..=2 * 3 * 3).collect();
        assert_eq!(window_of(&rgb, (2, 3), (1, 1), 2), [13, 14, 15, 16, 17, 18, 0, 0, 0, 0, 0, 0]);
        assert_eq!(window_of(&rgb, (2, 3), (0, 3), 1), [0, 0, 0]);
        assert_eq!((normed(&[255, 0], 0), normed(&[255, 0], 1)), ((1.0 - MEAN[0]) / STD[0], -MEAN[1] / STD[1]));
    }

    /// An image over 4 times as long as it is wide with a side under 32 pixels is read as a black square of its longest side with it at the top left;
    /// one whose crops would be more than an image's may be is refused in words.
    #[test]
    fn a_thin_image_is_a_square_and_a_strip_is_refused() {
        let prep = Prep {
            min_pixels: 56 * 56,
            max_pixels: MOST * 504 * 504 + 728 * 728,
            image_token: 9,
            patch: 14,
            merge: 4,
            frames: 1,
            place: "<im_patch>",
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
            crops: Some(CUT),
            views: None,
        };
        let png = |w: usize, h: usize| crate::pixels::tests::png_rgb(w, h, &vec![200u8; w * h * 3]);
        // (120 x 25: a square of 120, no crops: the overview's 169 tokens between its marks)
        let img = prep.image(&png(120, 25)).unwrap_or_else(|e| panic!("{}", e.msg));
        let g = img.slices.as_ref().unwrap();
        assert_eq!((img.gh, img.gw, img.tokens(), g.grid, g.crops.as_slice()), (52 * 52, 1, 169, (0, 0), &[(52, 52)][..]));
        assert_eq!(g.text, [vec![3], vec![9; 169], vec![4]].concat());
        assert_eq!((img.runs(), img.patches.len()), (vec![169], 52 * 52 * 588));
        // (640 x 400: two crops, then the overview; the tokens as vLLM counts them, 81 + 2 a crop and 169 + 2)
        let img = prep.image(&png(640, 400)).unwrap_or_else(|e| panic!("{}", e.msg));
        let g = img.slices.as_ref().unwrap();
        assert_eq!((g.grid, img.runs(), g.text.len()), ((1, 2), vec![81, 81, 169], 2 * 83 + 171));
        assert_eq!(g.crops, [(36, 36), (36, 36), (52, 52)]);
        // (400 x 640: a mark after the first row of crops)
        let img = prep.image(&png(400, 640)).unwrap_or_else(|e| panic!("{}", e.msg));
        let text = &img.slices.as_ref().unwrap().text;
        assert_eq!((text.len(), text[83], text.iter().filter(|&&x| x == 5).count()), (2 * 83 + 171 + 1, 5, 1));
        assert!(img.tokens() <= prep.most_tokens());
        // (6,000 x 40: 3,024 x 20 once shrunk, 151 crops of 20 pixels)
        let e = prep.image(&png(6_000, 40)).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("crops, more than the 96"), "{e}");
    }

    /// What reading an image holds is counted from its size: the square a thin one is laid on, the rows at the size it is read at, the patches; nothing for
    /// one that is refused.
    #[test]
    fn what_a_reading_holds() {
        // (500 x 375: read at its own size, no crops: four copies at most of its rows, the overview's f32 rows and its patches)
        let own = 3 * 500 * 375;
        assert_eq!(CUT.room(375, 500), 4 * own + 12 * 728 * (375 + 728) + 6 * 728 * 728);
        // (a strip 30 pixels high: the square of its longer side is counted, past a hundred times its own pixels)
        assert!(CUT.room(30, 6_000) > 3 * 6_000 * 6_000 && CUT.room(6_000, 30) == CUT.room(30, 6_000));
        assert!(CUT.room(3_000, 4_000) > 6 * (30 * 504 * 504 + 728 * 728));
        assert_eq!((CUT.room(40, 6_000), CUT.room(1, 12_000)), (0, 3 * 12_000 * 12_000 + CUT.room(12_000, 12_000)));
    }

    /// (width, height), the size cropped (width, height), the window, the grid (columns, rows).
    type Case = ((usize, usize), (usize, usize), usize, (usize, usize));
    const CROPS: [Case; 18] = [
        ((500, 375), (500, 375), 0, (0, 0)),
        ((640, 400), (800, 400), 400, (2, 1)),
        ((400, 640), (400, 800), 400, (1, 2)),
        ((727, 485), (727, 485), 0, (0, 0)),
        ((727, 484), (968, 484), 484, (2, 1)),
        ((728, 728), (1008, 1008), 504, (2, 2)),
        ((729, 300), (1008, 300), 504, (2, 1)),
        ((1024, 768), (1008, 1008), 504, (2, 2)),
        ((1110, 604), (1512, 504), 504, (3, 1)),
        ((1109, 605), (1512, 1008), 504, (3, 2)),
        ((2000, 400), (2000, 400), 400, (5, 1)),
        ((2600, 600), (2520, 504), 504, (5, 1)),
        ((3024, 3024), (3024, 3024), 504, (6, 6)),
        ((4000, 3000), (3024, 2520), 504, (6, 5)),
        ((12000, 32), (3024, 8), 8, (378, 1)),
        ((90, 30), (90, 30), 30, (3, 1)),
        ((32, 32), (32, 32), 0, (0, 0)),
        ((3025, 757), (3024, 1008), 504, (6, 2)),
    ];
}
