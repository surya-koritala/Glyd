//! An image read as crops and an overview laid out as lines (`ViewCut`, `kinds::Views`: Unlimited OCR's processor, vLLM's `DeepseekOCRProcessor`,
//! `count_tiles`, `dynamic_preprocess` and `tokenize_with_images`). The sizes are the release's config's and the processor's; the arithmetic is written here
//! from the processor's.

use super::{bf16, resize_pillow_by, shaped, Image, Prep, Resample, SliceGrid, ViewCut};
use crate::ffi::{err, Error, Result};
use crate::runtime::kinds::{DeepStem, ImagePositions, TowerDesc, Views};
use std::path::Path;

/// The gray the overview's square is filled with past the image (the processor's mean of 0.5 as a byte).
const GRAY: u8 = 127;

/// `a * by / over` rounded half to even, as Python rounds the f64 quotient times the number (`round(a / over * by)`).
fn scaled(a: usize, over: usize, by: usize) -> usize {
    (a as f64 / over as f64 * by as f64).round_ties_even() as usize
}

impl ViewCut {
    /// The grid of crops (rows, columns) of an image of `h` x `w` pixels alone in its prompt; (0, 0): none, both sides within a crop's. Else, of every
    /// grid of 2 to `most` crops, the one whose width over its height is nearest the image's; of two as near, the later (more crops) where the image has over
    /// half its pixels.
    pub fn grid(&self, h: usize, w: usize) -> (usize, usize) {
        if h <= self.side && w <= self.side {
            return (0, 0);
        }
        let shape = w as f64 / h as f64;
        let mut grids: Vec<(usize, usize)> = (1..=self.most).flat_map(|i| (1..=self.most / i).map(move |j| (i, j))).filter(|&(i, j)| i * j > 1).collect();
        grids.sort_by_key(|&(i, j)| i * j);
        let (mut best, mut near) = ((1, 1), f64::INFINITY);
        for (i, j) in grids {
            let far = (shape - i as f64 / j as f64).abs();
            if far < near || far == near && (w * h) as f64 > 0.5 * (self.side * self.side * i * j) as f64 {
                (best, near) = ((i, j), far);
            }
        }
        (best.1, best.0)
    }

    /// The sides (height, width) an image of `h` x `w` is resized to within the overview's square: its longer side the square's, the other in its shape.
    fn fitted(&self, h: usize, w: usize) -> (usize, usize) {
        match w.cmp(&h) {
            std::cmp::Ordering::Equal => (self.whole, self.whole),
            std::cmp::Ordering::Greater => (scaled(h, w, self.whole), self.whole),
            std::cmp::Ordering::Less => (self.whole, scaled(w, h, self.whole)),
        }
    }

    /// The most tokens an image is, a token `cell` pixels a side.
    pub fn most_tokens(&self, cell: usize) -> usize {
        let line = |side: usize, rows: usize, cols: usize| (side / cell * rows) * (side / cell * cols + 1);
        (1..=self.most).map(|rows| line(self.side, rows, self.most / rows)).max().unwrap_or(0) + line(self.whole, 1, 1) + 1
    }

    /// The bytes reading an image of `h` x `w` pixels holds beside its decoder's and its RGB rows' (`server::media`'s budget): each resize's rows of the new
    /// width at the old height, then its own; the overview's square; the patches.
    pub fn room(&self, h: usize, w: usize) -> usize {
        let of = |a: usize, b: usize, bytes: usize| a.saturating_mul(b).saturating_mul(3 * bytes);
        let (rows, cols) = self.grid(h, w);
        let (rh, rw) = (rows * self.side, cols * self.side);
        let (alone, all) = (of(h, rw, 1).saturating_add(of(rh, rw, 3)), of(h, self.whole, 1).saturating_add(of(self.whole, self.whole, 4)));
        // (one of several in its prompt: its square of a crop's side first)
        let first = if self.each { 0 } else { of(h, self.side, 1).saturating_add(of(self.side, self.side, 1)) };
        alone.saturating_add(all).saturating_add(first)
    }
}

impl Prep {
    /// How the tower of squares `t` reads an image (`ViewCut`).
    pub(super) fn load_views(dir: &Path, t: &TowerDesc, v: &Views) -> Result<Prep> {
        let cut = &t.patches;
        let marker = match t.splice.positions {
            ImagePositions::Pages { marker } => Some(marker),
            _ => None,
        };
        let block = cut.patch * DeepStem::CELL;
        let whole = |side: usize| side > 0 && block > 0 && side % block == 0;
        if !whole(v.whole) || !whole(v.side) || v.most < 2 || cut.channels != 3 || cut.frames != 1 || cut.merge != 1 || cut.frame_major || cut.channel_last {
            return err(format!("{}: {v:?} over patches of {cut:?}: not the processor of this tower", dir.display()));
        }
        Ok(Prep {
            min_pixels: 1,
            max_pixels: v.most * v.side * v.side + v.whole * v.whole,
            views: Some(ViewCut { whole: v.whole, side: v.side, most: v.most, each: v.each, marker }),
            ..Prep::bare(t)
        })
    }

    /// Whether a prompt `ids`, its images' tokens in place, is one this model reads: where each image is a page, each right behind its marker
    /// (`walk::Walk`). Any prompt, where none is.
    pub fn pages_marked(&self, ids: &[u32]) -> Result<()> {
        match self.views.and_then(|v| v.marker) {
            Some(m) => super::walk::Walk::new(ids, self.image_token, m, 0).map(drop),
            None => Ok(()),
        }
    }

    /// An image's bytes as a tower of squares reads them, one of `count` images of its prompt: its crops, the image resized (Pillow's bicubic) to the grid's
    /// size with no regard for its shape; then the overview, the image resized in its shape and laid in the middle of the gray square. Where the images of
    /// a prompt are not each cut and there are several, no crops, and the image made a square of a crop's side first. Each square's pixels (x / 255 - 0.5) /
    /// 0.5 in f32, rounded to bf16, in patches of the row order, each its channels in turn.
    pub(super) fn image_views(&self, bytes: &[u8], c: ViewCut, count: usize) -> Result<Image> {
        let (mut w, mut h, mut rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        shaped(w, h)?;
        let cropped = c.each || count <= 1;
        let (rows, cols) = if cropped { c.grid(h, w) } else { (0, 0) };
        if !cropped {
            rgb = resize_pillow_by(&rgb, w, h, c.side, c.side, Resample::Bicubic);
            (w, h) = (c.side, c.side);
        }
        let p = self.patch;
        let mut patches: Vec<u16> = Vec::with_capacity((rows * cols * c.side * c.side + c.whole * c.whole) * 3);
        let mut crops = Vec::with_capacity(rows * cols + 1);
        let value: Vec<u16> = (0..=255u8).map(|v| bf16((v as f32 / 255.0 - 0.5) / 0.5)).collect();
        // (the square of `side` pixels at (y0, x0) of rows `wide` pixels wide)
        let mut cut = |rgb: &[u8], wide: usize, (y0, x0): (usize, usize), side: usize| {
            let g = side / p;
            for at in 0..g * g {
                for ch in 0..3 {
                    for y in 0..p {
                        let row = ((y0 + at / g * p + y) * wide + x0 + at % g * p) * 3 + ch;
                        patches.extend((0..p).map(|x| value[rgb[row + x * 3] as usize]));
                    }
                }
            }
            crops.push((g, g));
        };
        if rows * cols > 0 {
            let sized = resize_pillow_by(&rgb, w, h, cols * c.side, rows * c.side, Resample::Bicubic);
            for at in 0..rows * cols {
                cut(&sized, cols * c.side, (at / cols * c.side, at % cols * c.side), c.side);
            }
        }
        let (fh, fw) = c.fitted(h, w);
        if fh == 0 || fw == 0 {
            return err(format!("an image of {w} x {h}: a side of it is nothing at {} pixels the other way", c.whole));
        }
        let fit = resize_pillow_by(&rgb, w, h, fw, fh, Resample::Bicubic);
        drop(rgb);
        let mut square = vec![GRAY; c.whole * c.whole * 3];
        let middle = |side: usize| ((c.whole - side) as f64 * 0.5).round_ties_even() as usize;
        let (top, left) = (middle(fh), middle(fw));
        for (y, line) in fit.chunks_exact(fw * 3).enumerate() {
            square[((top + y) * c.whole + left) * 3..][..fw * 3].copy_from_slice(line);
        }
        cut(&square, c.whole, (0, 0), c.whole);
        use std::hash::{Hash, Hasher};
        let mut k = std::collections::hash_map::DefaultHasher::new();
        (bytes, c.whole, c.side, cropped).hash(&mut k);
        let mut slices = SliceGrid { crops, grid: (rows, cols), text: Vec::new(), numbered: None, cell: DeepStem::CELL, lined: true };
        slices.text = vec![self.image_token; slices.tokens()];
        Ok(Image {
            gh: slices.crops.iter().map(|g| g.0 * g.1).sum(),
            gw: 1,
            patches,
            merge: 1,
            key: k.finish(),
            tiles: None,
            slices: Some(slices),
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

    const CUT: ViewCut = ViewCut { whole: 1024, side: 640, most: 32, each: false, marker: None };

    /// The grids of crops (width, height -> columns, rows) as the processor gives them (vLLM's `count_tiles`, run for these).
    #[test]
    fn the_grids_are_the_processors() {
        let at = |w: usize, h: usize, most: usize| {
            let (rows, cols) = ViewCut { most, ..CUT }.grid(h, w);
            (cols, rows)
        };
        for ((w, h), first, second) in GRIDS {
            assert_eq!((at(w, h, 32), at(w, h, 16)), (first, second), "{w} x {h}");
        }
    }

    /// The overview keeps the image's shape, its other side rounded half to even.
    #[test]
    fn the_overview_keeps_the_shape() {
        assert_eq!([CUT.fitted(375, 500), CUT.fitted(500, 375), CUT.fitted(9, 9), CUT.fitted(1, 4096)], [(768, 1024), (1024, 768), (1024, 1024), (0, 1024)]);
        // (3 x 2048 pixels: 1.5 of the square's rows, two of them)
        assert_eq!(CUT.fitted(3, 2048), (2, 1024));
    }

    #[cfg(feature = "dev")]
    fn prep(each: bool, most: usize) -> Prep {
        let t = crate::runtime::describe::describe(&config(each)).unwrap_or_else(|e| panic!("{}", e.msg)).tower.expect("its tower");
        let p = Prep::load_stages(Path::new("."), &t, None).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(p.views, Some(ViewCut { whole: 1024, side: 640, most, each, marker: each.then_some(4001) }));
        // (a page's marker before each image, where each is one)
        let (image, bare) = (p.image_token, [0, p.image_token, p.image_token, 0]);
        assert!(p.pages_marked(&[4001, image, image, 0]).is_ok() && p.pages_marked(&bare).is_err() == each);
        p
    }

    /// The config of one of the two releases' small models.
    #[cfg(feature = "dev")]
    fn config(each: bool) -> serde_json::Value {
        crate::logits::unlimited_vl_config(each)
    }

    /// An image's place in the text: a run of image tokens, the crops' lines, the overview's and one more; its rows laid out so.
    #[cfg(feature = "dev")]
    #[test]
    fn an_image_is_lines_of_its_crops_then_its_overview() {
        let (one, two) = (prep(false, 32), prep(true, 16));
        let png = |w: usize, h: usize| crate::pixels::tests::png_rgb(w, h, &vec![200u8; w * h * 3]);
        let read = |p: &Prep, bytes: &[u8], count: usize| p.image_among(bytes, count).unwrap_or_else(|e| panic!("{}", e.msg));
        // (within a crop's side: the overview alone, 16 lines of 16 and a line's end, and the image's)
        let img = read(&one, &png(640, 400), 1);
        let g = img.slices.as_ref().unwrap();
        assert_eq!((g.grid, img.tokens(), img.runs(), g.crops.as_slice()), ((0, 0), 273, vec![273], &[(64, 64)][..]));
        assert_eq!((g.ids(0), img.patches.len()), (vec![one.image_token; 273], 4096 * 768));
        // (its rows of gray above it: 192 of them, whole rows of patches)
        let (gray, own) = (bf16((127.0f32 / 255.0 - 0.5) / 0.5), bf16((200.0f32 / 255.0 - 0.5) / 0.5));
        assert_eq!((img.patches[11 * 64 * 768 + 5], img.patches[12 * 64 * 768 + 5], img.patches[52 * 64 * 768]), (gray, own, gray));
        // (800 x 400: a grid of two crops side by side, then the overview)
        let img = read(&one, &png(800, 400), 1);
        let g = img.slices.as_ref().unwrap();
        assert_eq!((g.grid, img.tokens(), g.crops.as_slice()), ((1, 2), 10 * 21 + 273, &[(40, 40), (40, 40), (64, 64)][..]));
        // (its rows: a crop's tokens numbered from 0, another's from 100, the overview's from 200; the ends 1000 and 2000)
        let rows: Vec<usize> = (0..456).collect();
        let laid = g.lay(&rows, &[1000], &[2000]).unwrap();
        assert_eq!((laid.len(), &laid[8..14], laid[20], laid[21]), (img.tokens(), &[8, 9, 100, 101, 102, 103][..], 1000, 10));
        assert_eq!((&laid[208..212], laid[226], laid[227], *laid.last().unwrap()), (&[199, 1000, 200, 201][..], 1000, 216, 2000));
        assert!(g.lay(&rows[1..], &[1000], &[2000]).is_err());
        // (one of two images of a prompt: no crops in the first release, its own in the second)
        assert_eq!((read(&one, &png(800, 400), 2).tokens(), read(&two, &png(800, 400), 2).tokens()), (273, 483));
        assert_ne!(read(&one, &png(800, 400), 2).key, img.key);
        assert!(one.most_tokens() == 32 * 10 * 11 + 273 && two.most_tokens() == 16 * 10 * 11 + 273);
        // (a strip past the shape every image is held to, whose overview would be a few pixels high)
        let e = one.image(&png(4096, 1)).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("its sides may differ 200 times"), "{e}");
    }

    /// (width, height), the grid (columns, rows) of at most 32 crops, and of at most 16.
    type Case = ((usize, usize), (usize, usize), (usize, usize));
    const GRIDS: [Case; 18] = [
        ((641, 640), (2, 2), (2, 2)),
        ((800, 400), (2, 1), (2, 1)),
        ((1280, 1280), (2, 2), (2, 2)),
        ((1280, 1024), (5, 4), (4, 3)),
        ((1000, 1414), (2, 3), (2, 3)),
        ((1700, 2200), (3, 4), (3, 4)),
        ((2480, 3508), (4, 6), (2, 3)),
        ((3508, 2480), (4, 3), (4, 3)),
        ((5000, 700), (7, 1), (7, 1)),
        ((700, 5000), (1, 7), (1, 7)),
        ((641, 20), (32, 1), (16, 1)),
        ((20, 641), (1, 32), (1, 16)),
        ((960, 640), (3, 2), (3, 2)),
        ((1920, 1080), (7, 4), (5, 3)),
        ((4032, 3024), (4, 3), (4, 3)),
        ((3000, 3000), (5, 5), (4, 4)),
        ((12000, 400), (30, 1), (16, 1)),
        ((1024, 768), (4, 3), (4, 3)),
    ];
}
