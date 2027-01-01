//! A page read as tiles (`PageCut`: Granite Docling's processor, transformers' `GraniteDoclingImageProcessor` and `GraniteDoclingProcessor`), for a tower
//! whose way into the text is `kinds::Routes`: the grid of tiles nearest the page's shape, the page resized to it whole with no regard for its shape, its
//! tiles in row order, then the whole page as one tile where the grid is more than one. A tile is its place's marks and its tokens in the text, 64 of them
//! by the coarse route or 256 by the fine one; the route is the request's (`mm_processor_kwargs`'s `fine_route`), else the release's density router's, which
//! reads the page's rows after the tower's last layer: the tower runs before the prompt is made as long as the page's tokens (`Page::decide`,
//! src/server.rs `Job::Look`), and its rows are kept for the pass that reads them (`Page::keep`).

use super::{bf16, resize, settings, shaped, Image, Prep};
use crate::ffi::{err, Error, Result};
use crate::runtime::kinds::{Routes, TowerDesc};
use glyd_gpu::json::{self, Value};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

/// The most tiles a side of a page's grid has: the tokenizer's places (`<row_1_col_1>` to `<row_16_col_16>`).
const SIDE: usize = 16;

/// How a page is read as tiles of `side` pixels: a grid of `least` to `most` tiles, or up to `dense`'s where its rule takes the page (`grid`); bicubic,
/// antialiased, on the 8-bit pixels; each value (x - 255 mean) / (255 std) in f32 by its channel's (`mean` and `std` stored times 255: the processor's
/// rescale and normalization fused, as torchvision computes them), then bf16. `per`: the rows of tokens a side a tile is by the coarse route, `fine` by
/// the fine one, where the tower has one; `said`: the processor's own route (`fine_route`); `routed`: the release has a router; `row`: the bytes of a
/// token's rows for the text, every set's.
#[derive(Clone, Debug, PartialEq)]
pub struct PageCut {
    pub side: usize,
    pub least: usize,
    pub most: usize,
    pub dense: Option<Dense>,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub per: usize,
    pub fine: Option<usize>,
    pub said: bool,
    pub routed: bool,
    pub row: usize,
    pub marks: Arc<Marks>,
}

/// The rule that gives a wide page more tiles (the processor's `dense_*`): up to `most` where the page's width over its height is past `above` and at most
/// `up_to`, and the grid it has of `PageCut::most` tiles is narrower than `scale` of the page's width; a bound of 0 tests nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dense {
    pub most: usize,
    pub scale: f64,
    pub above: f64,
    pub up_to: f64,
}

/// The tokens a page's tiles are put between in the text: the one before each tile and after the last (`<fake_token_around_image>`), the whole page's
/// (`<global-img>`), each place's (`<row_R_col_C>`, `SIDE` to a row), a newline and two.
#[derive(Clone, Debug, PartialEq)]
pub struct Marks {
    pub around: u32,
    pub whole: u32,
    pub places: Vec<u32>,
    pub line: u32,
    pub lines: u32,
}

/// The tiles of a page (`Image::page`): the grid's rows and columns, the rows of tokens a side a tile is by each route, its marks, its route once it is
/// decided, and its rows for the text where the tower has run already.
pub struct Page {
    pub rows: usize,
    pub cols: usize,
    pub per: usize,
    pub fine: Option<usize>,
    marks: Arc<Marks>,
    said: bool,
    routed: bool,
    row: usize,
    route: OnceLock<bool>,
    made: Mutex<Option<Vec<u16>>>,
}

impl Page {
    /// A page of `rows` x `cols` tiles of `per` rows of tokens a side, `fine` by its fine route, with a router to pick between the two (`routed`): what a
    /// check of a tower needs of one.
    #[cfg(test)]
    pub fn of_tiles(rows: usize, cols: usize, per: usize, fine: Option<usize>, routed: bool) -> Page {
        let marks = Arc::new(Marks { around: 0, whole: 0, places: Vec::new(), line: 0, lines: 0 });
        Page { rows, cols, per, fine, marks, said: false, routed, row: 0, route: OnceLock::new(), made: Mutex::new(None) }
    }

    /// The tiles the tower reads: the grid's, and the whole page's where the grid is more than one.
    pub fn tiles(&self) -> usize {
        match self.rows * self.cols {
            1 => 1,
            n => n + 1,
        }
    }

    /// The least tokens the page is, by its coarse route.
    pub fn least_tokens(&self) -> usize {
        self.tiles() * self.per * self.per
    }

    /// The bytes of the rows a router's word leaves with the page (`keep`) at the most: none where it has no router to ask.
    pub fn rows_most(&self) -> usize {
        let side = self.fine.unwrap_or(self.per).max(self.per);
        if self.routed {
            self.tiles() * side * side * self.row
        } else {
            0
        }
    }

    /// Whether the page's route is still the router's to pick: nothing has said one, and the release has a router.
    pub fn open(&self) -> bool {
        self.routed && self.route.get().is_none()
    }

    /// The page's route from here on is the fine one (true) or the coarse one: the first word stands, a fine route the tower does not have refused.
    pub fn decide(&self, fine: bool) -> Result<bool> {
        if fine && self.fine.is_none() {
            return err("fine_route: this model reads every page by one route (its vision tower has no fine one)");
        }
        Ok(*self.route.get_or_init(|| fine))
    }

    /// Whether the page takes the fine route: as decided, else (from here on) the processor's own word.
    pub fn is_fine(&self) -> bool {
        *self.route.get_or_init(|| self.said && self.fine.is_some())
    }

    /// The rows of tokens a side a tile is, by the page's route.
    pub fn side(&self) -> usize {
        self.fine.filter(|_| self.is_fine()).unwrap_or(self.per)
    }

    /// The page's rows for the text, which the tower has made as its route was decided: kept for the pass that reads them.
    pub fn keep(&self, rows: Vec<u16>) {
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(rows);
    }

    /// The rows kept (`keep`), theirs who asks first.
    pub fn kept(&self) -> Option<Vec<u16>> {
        self.made.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// The page's place in the text: each tile between its marks, `image` its tokens; a newline after each row of tiles; then, where the grid is more than
    /// one tile, a newline more (the tokenizer's one token of two) and the whole page between its own.
    pub fn ids(&self, image: u32) -> Vec<u32> {
        self.ids_by(image, self.side())
    }

    /// `ids` of tiles of `side` x `side` tokens.
    pub(crate) fn ids_by(&self, image: u32, side: usize) -> Vec<u32> {
        let (m, n) = (&self.marks, side * side);
        let mut out = Vec::with_capacity(self.tiles() * (n + 3) + self.rows + 2);
        let tile = |out: &mut Vec<u32>, place: u32| {
            out.extend([m.around, place]);
            out.extend(std::iter::repeat_n(image, n));
        };
        for r in 0..self.rows {
            (0..self.cols).for_each(|c| tile(&mut out, m.places[r * SIDE + c]));
            out.push(if r + 1 == self.rows && self.tiles() > 1 { m.lines } else { m.line });
        }
        if self.tiles() > 1 {
            tile(&mut out, m.whole);
            out.push(m.around);
        }
        out
    }
}

impl PageCut {
    /// The most tiles the tower reads of one page: the largest grid's, and the whole page's.
    pub fn most_tiles(&self) -> usize {
        match self.dense.map_or(self.most, |d| d.most.max(self.most)).min(SIDE * SIDE) {
            0 | 1 => 1,
            n => n + 1,
        }
    }

    /// The grid (rows, columns) of a page of `h` x `w` pixels (the processor's `get_page_tile_grid`).
    pub fn grid(&self, h: usize, w: usize) -> (usize, usize) {
        if self.most <= 1 {
            return (1, 1);
        }
        let most = match &self.dense {
            Some(d) if self.wide(d, h, w) => d.most,
            _ => self.most,
        };
        if most <= 1 {
            return (1, 1);
        }
        nearest_grid(h, w, self.side, self.least, most)
    }

    /// The bytes reading a page of `h` x `w` pixels as tiles holds beside its decoder's and its RGB rows' (`server::media`'s budget): the resize's rows of the
    /// tiles' width at the page's height, the page at its tiles' size, its patches, and the rows a router's word leaves with it.
    pub fn room(&self, h: usize, w: usize) -> usize {
        let (rows, cols) = self.grid(h, w);
        let tiles = if rows * cols > 1 { rows * cols + 1 } else { 1 };
        let tokens = self.fine.unwrap_or(self.per).max(self.per).pow(2);
        let pixels = tiles.saturating_mul(self.side * self.side * 3);
        let rows_kept = if self.routed { tiles.saturating_mul(tokens * self.row) } else { 0 };
        h.saturating_mul(cols * self.side * 3).saturating_add(pixels.saturating_mul(3)).saturating_add(rows_kept)
    }

    /// Whether `d`'s rule takes a page of `h` x `w` pixels (the processor's `get_tile_budget`).
    fn wide(&self, d: &Dense, h: usize, w: usize) -> bool {
        let shape = w as f64 / h as f64;
        if d.most == 0 || (d.scale <= 0.0 && d.above <= 0.0) || (d.above > 0.0 && shape <= d.above) || (d.up_to > 0.0 && shape > d.up_to) {
            return false;
        }
        d.scale <= 0.0 || (nearest_grid(h, w, self.side, self.least, self.most).1 * self.side) as f64 / (w as f64) < d.scale
    }
}

/// Of the grids of `least` to `most` tiles of `side` pixels, at most `SIDE` a side, the one (rows, columns) whose shape is nearest that of a page of `h` x `w`
/// pixels; of two as near, the later in order of their tiles (then of their columns) while the page has more than half of its pixels (the processor's
/// `get_optimal_tiled_canvas`, its arithmetic in f64).
pub fn nearest_grid(h: usize, w: usize, side: usize, least: usize, most: usize) -> (usize, usize) {
    let (shape, area) = (w as f64 / h as f64, (w * h) as f64);
    let (mut best, mut near) = ((1, 1), f64::INFINITY);
    let longest = most.min(SIDE);
    for tiles in least.max(1)..=most.min(SIDE * SIDE) {
        for cols in (1..=longest).filter(|c| tiles % c == 0 && tiles / c <= longest) {
            let rows = tiles / cols;
            let off = (shape - cols as f64 / rows as f64).abs();
            if off < near || (off == near && area > 0.5 * (side * side * tiles) as f64) {
                (best, near) = ((rows, cols), off);
            }
        }
    }
    best
}

/// The marks of a page's tiles as the tokenizer of the model in `dir` has them (`Marks`): each an added token of tokenizer.json, a newline and two of them
/// one token each.
fn marks(dir: &Path) -> Result<Marks> {
    let path = dir.join("tokenizer.json");
    let text = std::fs::read_to_string(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let t = json::parse(&text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let added: std::collections::HashMap<&str, u32> = t
        .get("added_tokens")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|x| Some((x.get("content")?.as_str()?, x.get("id")?.as_u64()? as u32)))
        .collect();
    let mark =
        |name: &str| added.get(name).copied().ok_or_else(|| Error(format!("{}: no token {name}, which marks a page's tiles in the text", path.display())));
    let tok = crate::tok::Tok::load(dir)?;
    let one = |s: &str| -> Result<u32> {
        match tok.encode_with(s, false)?.as_slice() {
            &[t] => Ok(t),
            other => err(format!("{}: {} newlines are {} tokens, where a page's rows of tiles are apart by one", dir.display(), s.len(), other.len())),
        }
    };
    Ok(Marks {
        around: mark("<fake_token_around_image>")?,
        whole: mark("<global-img>")?,
        places: (0..SIDE * SIDE).map(|i| mark(&format!("<row_{}_col_{}>", i / SIDE + 1, i % SIDE + 1))).collect::<Result<_>>()?,
        line: one("\n")?,
        lines: one("\n\n")?,
    })
}

impl Prep {
    /// `load_stages` for a tower of pages (`kinds::Routes`, `r`): the image processor's settings must be Granite Docling's with the tower's tiles (its size
    /// a tile, bicubic, the rescale 1 / 255, a mean and a deviation a channel, no step turned off); what a grid may be is theirs. A page's pixels are
    /// bounded by its tiles, not by a count asked.
    pub(super) fn load_pages(dir: &Path, t: &TowerDesc, side: usize, r: &Routes) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let int = |k: &str| pc.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let number = |x: &Value| match x {
            Value::Number(n) => n.parse::<f64>().ok(),
            _ => None,
        };
        let float = |k: &str| pc.get(k).and_then(number);
        let yes = |k: &str, default: bool| pc.get(k).and_then(Value::as_bool).unwrap_or(default);
        let three = |k: &str, default: [f32; 3]| -> Option<[f32; 3]> {
            let Some(a) = pc.get(k) else { return Some(default) };
            let v: Vec<f32> = a.as_array()?.iter().map(|x| number(x).map(|v| v as f32)).collect::<Option<_>>()?;
            v.try_into().ok()
        };
        let square = pc.get("size").is_none_or(|s| ["height", "width"].iter().all(|d| s.get(d).and_then(Value::as_u64) == Some(side as u64)));
        let mean = three("image_mean", [0.481_454_66, 0.457_827_5, 0.408_210_73]);
        let std = three("image_std", [0.268_629_54, 0.261_302_58, 0.275_777_11]).filter(|s| s.iter().all(|&d| d > 0.0));
        let (least, most) = (int("min_patches").unwrap_or(1), int("max_patches").unwrap_or(32));
        let dense = Dense {
            most: int("dense_max_patches").unwrap_or(0),
            scale: float("dense_max_scale").unwrap_or(0.0),
            above: float("dense_min_aspect").unwrap_or(0.0),
            up_to: float("dense_max_aspect").unwrap_or(0.0),
        };
        let on = ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"].iter().all(|k| yes(k, true));
        let known = pc.get("image_processor_type").and_then(Value::as_str).is_none_or(|c| c == "GraniteDoclingImageProcessor");
        let (true, Some(mean), Some(std)) = (
            known
                && square
                && on
                && int("resample").is_none_or(|r| r == 3)
                && float("rescale_factor").is_none_or(|x| (x - 1.0 / 255.0).abs() < 1e-12)
                && t.patches.channels == 3
                && t.patches.frames == 1
                && t.patches.merge == 1
                && least <= most,
            mean,
            std,
        ) else {
            return err(format!(
                "{}: not the page processor of this tower (tiles of {side} pixels, bicubic, a rescale of 1 / 255, a mean and deviation a channel, every step on): not supported",
                p.display()
            ));
        };
        let grid = side / t.patches.patch;
        let cut = PageCut {
            side,
            least,
            most: if yes("crop_to_patches", true) { most } else { 1 },
            dense: (dense.most > 0 && yes("crop_to_patches", true)).then_some(dense),
            mean: mean.map(|m| m * 255.0),
            std: std.map(|d| d * 255.0),
            per: grid / r.block,
            fine: r.fine.map(|b| grid / b),
            said: yes("fine_route", false),
            routed: r.router.is_some(),
            row: (1 + r.taps.len()) * r.out * 2,
            marks: Arc::new(marks(dir)?),
        };
        Ok(Prep {
            min_pixels: side * side,
            max_pixels: cut.most_tiles() * side * side,
            image_token: t.splice.image_token,
            patch: t.patches.patch,
            merge: 1,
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
            pages: Some(cut),
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        })
    }

    /// An image's bytes as a tower of pages reads them (`PageCut`): the grid's tiles in row order, then the whole page's where the grid is more than one,
    /// each normalized and cut into patches in row order.
    pub(super) fn image_page(&self, bytes: &[u8], cut: &PageCut) -> Result<Image> {
        let (w, h, rgb) = crate::pixels::rgb(bytes).map_err(Error)?;
        let (side, p) = (cut.side, self.patch);
        shaped(w, h)?;
        let (rows, cols) = cut.grid(h, w);
        let g = side / p;
        let page = Page {
            rows,
            cols,
            per: cut.per,
            fine: cut.fine,
            marks: cut.marks.clone(),
            said: cut.said,
            routed: cut.routed,
            row: cut.row,
            route: OnceLock::new(),
            made: Mutex::new(None),
        };
        let mut patches = Vec::with_capacity(page.tiles() * side * side * 3);
        let mut take = |src: &[u8], stride: usize, y0: usize, x0: usize| {
            for (pr, pc) in (0..g * g).map(|i| (i / g, i % g)) {
                for ch in 0..3 {
                    for y in 0..p {
                        let row = ((y0 + pr * p + y) * stride + x0 + pc * p) * 3 + ch;
                        patches.extend((0..p).map(|x| bf16((src[row + x * 3] as f32 - cut.mean[ch]) / cut.std[ch])));
                    }
                }
            }
        };
        let sized = |nw: usize, nh: usize| resize(&rgb, w, h, nw, nh);
        let canvas = sized(cols * side, rows * side);
        for (r, c) in (0..rows * cols).map(|i| (i / cols, i % cols)) {
            take(&canvas, cols * side, r * side, c * side);
        }
        drop(canvas);
        if page.tiles() > 1 {
            take(&sized(side, side), side, 0, 0);
        }
        use std::hash::Hash;
        let mut k = crate::vision::KeyOf::default();
        (bytes, side, cut.least, cut.most, cut.dense.map(|d| d.most), "page").hash(&mut k);
        Ok(Image {
            gh: page.tiles() * g,
            gw: g,
            patches,
            merge: 1,
            key: k.key(),
            tiles: None,
            slices: None,
            marks: None,
            clip: None,
            newline: false,
            lines: false,
            page: Some(page),
            named: None,
        })
    }
}

/// Granite Docling's processor's settings as released, `side` pixels a tile, its places numbered from 1000, its other marks 1 to 4.
#[cfg(test)]
fn cut(side: usize) -> PageCut {
    let marks = Marks { around: 1, whole: 2, places: (1000..1256).collect(), line: 3, lines: 4 };
    let g = side / 16;
    PageCut {
        side,
        least: 1,
        most: 32,
        dense: Some(Dense { most: 54, scale: 0.75, above: 1.2, up_to: 2.5 }),
        mean: [0.481_454_66, 0.457_827_5, 0.408_210_73].map(|m: f32| m * 255.0),
        std: [0.268_629_54, 0.261_302_58, 0.275_777_11].map(|d: f32| d * 255.0),
        per: g / 4,
        fine: Some(g / 2),
        said: false,
        routed: true,
        row: 4 * 1024 * 2,
        marks: Arc::new(marks),
    }
}

#[cfg(test)]
impl Prep {
    /// A reader of pages of 512-pixel tiles, with the fine route and its router or without.
    pub(crate) fn of_pages(two: bool) -> Prep {
        Prep::pages_of(PageCut { fine: two.then_some(16), routed: two, ..cut(512) })
    }

    /// A reader of `cut`'s pages.
    fn pages_of(cut: PageCut) -> Prep {
        Prep {
            min_pixels: cut.side * cut.side,
            max_pixels: cut.most_tiles() * cut.side * cut.side,
            image_token: 9,
            patch: 16,
            merge: 1,
            frames: 1,
            place: "<image>",
            tiles: None,
            slices: None,
            tokens: None,
            newline: false,
            pixtral: None,
            grid: None,
            glm: None,
            norm: None,
            centred: false,
            pages: Some(cut),
            channel_last: false,
            padded: false,
            navit: None,
            fused: None,
            crops: None,
            views: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::tests::grey_png;

    /// A page's grid of tiles is the one transformers 5.23.0's `GraniteDoclingImageProcessor.get_tile_grid` gives at the release's settings, taken apart from
    /// this code: pages of paper upright and on their side at several scales, slides, a square, strips past sixteen tiles, a pixel. With no tiles for
    /// a wide page (`dense_max_patches` 0) such a page has the plain rule's.
    #[test]
    fn a_pages_grid_is_its_processors() {
        let c = cut(512);
        for ((h, w), grid) in [
            ((1, 1), (1, 1)),
            ((100, 100), (1, 1)),
            ((512, 512), (1, 1)),
            ((1000, 800), (5, 4)),
            ((1700, 2200), (3, 4)),
            ((2200, 1700), (4, 3)),
            ((3300, 2550), (4, 3)),
            ((2550, 3300), (6, 8)),
            ((300, 900), (1, 3)),
            ((900, 300), (3, 1)),
            ((1080, 1920), (4, 7)),
            ((1920, 1080), (7, 4)),
            ((2000, 2000), (5, 5)),
            ((4000, 3000), (4, 3)),
            ((800, 6000), (2, 15)),
            ((6000, 800), (15, 2)),
            ((3508, 2480), (6, 4)),
            ((2480, 3508), (5, 7)),
            ((1200, 2999), (2, 5)),
            ((1200, 3001), (2, 5)),
            ((500, 601), (5, 6)),
            ((500, 599), (5, 6)),
            ((1500, 3600), (3, 7)),
            ((200, 40000), (1, 16)),
            ((40000, 200), (16, 1)),
            ((683, 1024), (2, 3)),
            ((1125, 1500), (3, 4)),
        ] {
            assert_eq!(c.grid(h, w), grid, "a page of {w} x {h}");
        }
        let plain = PageCut { dense: None, ..cut(512) };
        assert_eq!((plain.grid(2550, 3300), c.most_tiles(), plain.most_tiles()), ((3, 4), 55, 33));
        assert_eq!(PageCut { most: 1, dense: None, ..cut(512) }.grid(2550, 3300), (1, 1));
    }

    /// A page of `rows` x `cols` tiles of `c`.
    fn page(c: &PageCut, rows: usize, cols: usize) -> Page {
        Page {
            rows,
            cols,
            per: c.per,
            fine: c.fine,
            marks: c.marks.clone(),
            said: c.said,
            routed: c.routed,
            row: c.row,
            route: OnceLock::new(),
            made: Mutex::new(None),
        }
    }

    /// A page's place in the text is the processor's (`GraniteDoclingProcessor.replace_image_token`): each tile's marks and its tokens, a newline after a row
    /// of tiles, the last one and the newline before the whole page one token of two; one tile alone has no page after it.
    #[test]
    fn a_pages_place_in_the_text_is_its_processors() {
        let c = PageCut { per: 1, fine: Some(2), ..cut(64) };
        let two = page(&c, 2, 1);
        assert_eq!((two.tiles(), two.least_tokens(), two.ids_by(9, 1)), (3, 3, vec![1, 1000, 9, 3, 1, 1016, 9, 4, 1, 2, 9, 1]));
        assert_eq!(two.ids_by(9, 2).iter().filter(|&&t| t == 9).count(), 12);
        assert_eq!(page(&c, 1, 1).ids_by(9, 2), [1, 1000, 9, 9, 9, 9, 3]);
    }

    /// A page's route: the router's until it is decided; the first word stands; with nothing said it is the processor's own; a fine route a tower does not
    /// have is refused. The rows kept go to the one who asks first.
    #[test]
    fn a_pages_route_is_decided_once() {
        let c = cut(512);
        let p = page(&c, 1, 1);
        assert!(p.open() && p.decide(true).unwrap() && !p.open() && p.decide(false).unwrap());
        assert_eq!((p.is_fine(), p.side()), (true, 16));
        let p = page(&c, 1, 1);
        assert_eq!((p.is_fine(), p.side(), p.open()), (false, 8, false));
        let one = PageCut { fine: None, routed: false, ..cut(512) };
        let p = page(&one, 1, 1);
        assert!(!p.open() && p.decide(true).unwrap_err().msg.contains("one route") && !p.is_fine());
        // (the same page by each route is two images to the cache: their tokens are other rows)
        let key = |fine: bool| {
            let p = page(&c, 1, 1);
            p.decide(fine).unwrap();
            Image { page: Some(p), ..Image::made_up(5, 2, 2) }.seen_key()
        };
        assert_ne!(key(true), key(false));
        assert_eq!((p.rows_most(), page(&c, 2, 1).rows_most()), (0, 3 * 256 * 4 * 1024 * 2));
        p.keep(vec![7]);
        assert_eq!((p.kept(), p.kept()), (Some(vec![7]), None));
    }

    /// What a page is read as holds no more than the budget counts for it before its pixels are read (`PageCut::room`), and a picture whose sides differ
    /// more than 200 times, whose resize would hold hundreds of times its own pixels, is refused in words.
    #[test]
    fn a_page_is_no_larger_than_its_budget_and_a_strip_is_refused() {
        let c = PageCut { row: 64, ..cut(64) };
        let p = Prep::pages_of(c.clone());
        for (w, h) in [(100, 100), (90, 640), (700, 500), (2, 400)] {
            let img = p.image_page(&grey_png(w, h), &c).unwrap_or_else(|e| panic!("{w} x {h}: {}", e.msg));
            let page = img.page.as_ref().unwrap();
            assert_eq!((img.gh, img.gw, img.patches.len()), (page.tiles() * 4, 4, page.tiles() * 64 * 64 * 3), "{w} x {h}");
            assert!(img.patches.len() * 2 + page.rows_most() <= c.room(h, w), "{w} x {h}");
            assert!(img.gh * img.gw * 256 <= p.max_pixels, "{w} x {h}");
        }
        for (w, h) in [(1, 201), (201, 1)] {
            let e = p.image_page(&grey_png(w, h), &c).err().unwrap_or_else(|| panic!("{w} x {h} was read"));
            assert!(e.msg.contains("200 times at most"), "{}", e.msg);
        }
    }
}
