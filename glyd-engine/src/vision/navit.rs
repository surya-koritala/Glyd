//! An image as Kimi-K3's processor reads it (`NavitCut`: the release's `KimiK3VisionProcessor`): at its own size where the bounds hold it, laid on a
//! chessboard after the resize where it is transparent, padded with black to whole blocks; and its size, in words, before its tokens in the prompt.
//! Written here from the release's settings file and its processor's arithmetic.

use super::{bf16, resize_pillow, settings, Image, Prep};
use crate::ffi::{err, Error, Result};
use crate::runtime::kinds::TowerDesc;
use glyd_gpu::json::Value;
use std::path::Path;
use std::sync::Arc;

/// How an image is read by Kimi-K3's processor (`media_proc_cfg` of preprocessor_config.json): at most `limit` patches of its own (whole ones, before the
/// padding) and `side` of them a side, the image shrunk to them keeping its shape, never grown (Pillow's bicubic); a transparent one laid, after the
/// resize, on squares of `square` pixels in turn `white` and `gray`; padded with black on the right and the bottom to whole blocks; each value
/// (x / 255 - 0.5) x 2 in f32, then bf16.
#[derive(Clone, Debug)]
pub struct NavitCut {
    pub limit: usize,
    pub side: usize,
    pub square: usize,
    pub white: u8,
    pub gray: u8,
    /// What the processor writes in the prompt around an image's tokens.
    pub words: Arc<Words>,
}

/// The text around an image's tokens in the prompt: `<|media_begin|>image WxH<|media_content|>` before them, W and H the image's own size in pixels (as
/// it was sent, not as it is read), and `<|media_end|>` after them.
pub struct Words {
    tok: crate::tok::Tok,
    begin: u32,
    content: u32,
    end: u32,
}

impl std::fmt::Debug for Words {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Words").field("begin", &self.begin).field("content", &self.content).field("end", &self.end).finish_non_exhaustive()
    }
}

impl Words {
    /// The marks as the tokenizer of the model in `dir` has them, whose image token must be `image_token`.
    fn load(dir: &Path, image_token: u32) -> Result<Words> {
        let tok = crate::tok::Tok::load(dir)?;
        let named = |name: &str| {
            let at = tok.special_tokens().iter().find(|(n, _)| n == name).map(|x| x.1);
            at.ok_or_else(|| Error(format!("{}: the tokenizer has no special token {name}, which is written around an image", dir.display())))
        };
        let (begin, content, end, pad) = (named("<|media_begin|>")?, named("<|media_content|>")?, named("<|media_end|>")?, named("<|media_pad|>")?);
        if pad != image_token {
            return err(format!("{}: <|media_pad|> is token {pad}, where the config's image token is {image_token}", dir.display()));
        }
        Ok(Words { tok, begin, content, end })
    }

    /// The tokens before and after those of an image sent as `w` x `h` pixels.
    pub fn around(&self, w: usize, h: usize) -> Result<[Vec<u32>; 2]> {
        let mut before = vec![self.begin];
        before.extend(self.tok.encode_with(&format!("image {w}x{h}"), false)?);
        before.push(self.content);
        Ok([before, vec![self.end]])
    }
}

impl NavitCut {
    /// The size (height, width) an image of `h` x `w` pixels is resized to for patches of `patch` pixels: its own times the least of 1, the root of
    /// `limit` over its whole patches (a side under a patch counted one) and `side` patches over each side; each side cut to a whole number, one pixel at
    /// least and `side` patches at most.
    pub fn fit(&self, h: usize, w: usize, patch: usize) -> (usize, usize) {
        let most = self.side * patch;
        let whole = |v: usize| (v / patch).max(1) as f64;
        let scale = (self.limit as f64 / (whole(w) * whole(h))).sqrt().min(1.0).min(most as f64 / w as f64).min(most as f64 / h as f64);
        let at = |v: usize| ((v as f64 * scale) as usize).clamp(1, most);
        (at(h), at(w))
    }

    /// The most patches an image can be once padded to blocks of 2 x 2: a side is under a whole patch longer than its counted ones, and its padding
    /// under two more, so the padded sides are each under three patches past the counted ones, whose product `limit` holds and each of which `side` does.
    fn most(&self) -> usize {
        (self.limit + 3 * (self.side + self.limit / self.side + 1) + 9).min(self.side * self.side)
    }
}

/// RGB rows with the alpha a pixel, `w` x `h`, resized to `nw` x `nh` as Pillow resizes an RGBA image: each color times its alpha (over 255, rounded), the
/// colors and the alpha resized alike, each color over its alpha again (cut, 255 at most; as it is where the alpha is 0 or 255).
fn resize_alpha(mut rgb: Vec<u8>, alpha: Vec<u8>, w: usize, h: usize, nw: usize, nh: usize) -> (Vec<u8>, Vec<u8>) {
    if (nw, nh) == (w, h) {
        return (rgb, alpha);
    }
    for (px, &a) in rgb.chunks_exact_mut(3).zip(&alpha) {
        for v in px {
            let t = u32::from(*v) * u32::from(a) + 128;
            *v = (((t >> 8) + t) >> 8) as u8;
        }
    }
    let three: Vec<u8> = alpha.iter().flat_map(|&a| [a; 3]).collect();
    let (mut rgb, three) = (resize_pillow(&rgb, w, h, nw, nh), resize_pillow(&three, w, h, nw, nh));
    let alpha: Vec<u8> = three.chunks_exact(3).map(|a| a[0]).collect();
    for (px, &a) in rgb.chunks_exact_mut(3).zip(&alpha) {
        if a != 0 && a != 255 {
            for v in px {
                *v = (255 * u32::from(*v) / u32::from(a)).min(255) as u8;
            }
        }
    }
    (rgb, alpha)
}

/// The rows `rgb`, `w` pixels wide, laid by their `alpha` on the chessboard of `cut`: the top left square white; each value a c + (1 - a) b in f32, cut to
/// a whole one.
fn on_board(rgb: &mut [u8], alpha: &[u8], w: usize, cut: &NavitCut) {
    for (i, (px, &a)) in rgb.chunks_exact_mut(3).zip(alpha).enumerate() {
        let back = if (i / w / cut.square + i % w / cut.square) % 2 == 0 { cut.white } else { cut.gray };
        let a = f32::from(a) / 255.0;
        for v in px {
            *v = (a * f32::from(*v) + (1.0 - a) * f32::from(back)) as u8;
        }
    }
}

impl Prep {
    /// How Kimi-K3's tower reads an image (`Prep::navit`): the settings of its processor (preprocessor_config.json's `media_proc_cfg`), the patches at
    /// most those of `max_pixels`. Refused in words: a processor of other parts (a fixed count of tokens, another background or its place before the
    /// resize, another mean or deviation).
    pub(super) fn load_navit(dir: &Path, t: &TowerDesc, max_pixels: Option<usize>) -> Result<Prep> {
        let (p, pc) = settings(dir)?;
        let cut = &t.patches;
        let Some(m) = pc.get("media_proc_cfg") else { return err(format!("{}: no media_proc_cfg, the settings of this tower's processor", p.display())) };
        let int = |v: &Value, k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let half = |k: &str| {
            m.get(k)
                .and_then(Value::as_array)
                .is_some_and(|a| a.len() == 3 && a.iter().all(|x| matches!(x, Value::Number(n) if n.parse::<f64>().ok() == Some(0.5))))
        };
        let board = m.get("transparent_bg_config");
        let of = |k: &str| board.and_then(|b| int(b, k));
        let (limit, side) = (int(m, "in_patch_limit").unwrap_or(0), int(m, "patch_limit_on_one_side").unwrap_or(0));
        let (square, white, gray) =
            (of("chessboard_square_size").unwrap_or(16), of("chessboard_white_value").unwrap_or(255), of("chessboard_gray_value").unwrap_or(200));
        if int(m, "patch_size") != Some(cut.patch)
            || int(m, "merge_kernel_size") != Some(cut.merge)
            || cut.merge != 2
            || cut.frames != 1
            || cut.channels != 3
            || !half("image_mean")
            || !half("image_std")
            || m.get("fixed_output_tokens").is_some_and(|x| !matches!(x, Value::Null))
            || m.get("transparent_bg_fill_stage").and_then(Value::as_str) != Some("after_resize")
            || board.and_then(|b| b.get("pattern")).and_then(Value::as_str) != Some("chessboard")
            || board.and_then(|b| b.get("chessboard_square_on_top_left")).is_some_and(|x| x.as_bool() != Some(true))
            || white > 255
            || gray > 255
            || square == 0
            || limit == 0
            || side == 0
            || side % cut.merge != 0
        {
            return err(format!(
                "{}: not the processor of this tower (Kimi-K3's: patches of {} in blocks of {}, bounds of patches in all and a side, a mean and a deviation of 0.5, a transparent image laid on a chessboard after its resize): not supported",
                p.display(),
                cut.patch,
                cut.merge
            ));
        }
        let area = cut.patch * cut.patch;
        let limit = max_pixels.map_or(limit, |x| limit.min(x / area)).max(cut.merge * cut.merge);
        let words = Arc::new(Words::load(dir, t.splice.image_token)?);
        let navit = NavitCut { limit, side, square, white: white as u8, gray: gray as u8, words };
        Ok(Prep { min_pixels: 1, max_pixels: navit.most() * area, navit: Some(navit), ..Prep::bare(t) })
    }

    /// An image's bytes as Kimi-K3's processor reads them (`NavitCut`), its patches in the engine's blocks (in row order, a block's patches in row order; the
    /// release has all of them in row order), a patch its channels' pixels in turn; between its words in the prompt. A PNG of colors with one named
    /// clear is read as opaque, as the release's code leaves it. Two rare kinds differ from the release's where they are also shrunk: a PNG of a
    /// palette, which Pillow resizes by the nearest pixel, and one of grays with one named clear, which is then looked for in the resized picture.
    pub(super) fn image_navit(&self, bytes: &[u8], cut: &NavitCut) -> Result<Image> {
        let (w, h, rgb, alpha) = crate::pixels::rgb_alpha(bytes).map_err(Error)?;
        // (the kind of a PNG's pixels, in its header: 2 is colors with no alpha)
        let alpha = alpha.filter(|_| bytes.get(25) != Some(&2));
        let (p, m) = (self.patch, self.merge);
        let (nh, nw) = cut.fit(h, w, p);
        let rgb = match alpha {
            None if (nh, nw) == (h, w) => rgb,
            None => resize_pillow(&rgb, w, h, nw, nh),
            Some(a) => {
                let (mut rgb, a) = resize_alpha(rgb, a, w, h, nw, nh);
                on_board(&mut rgb, &a, nw, cut);
                rgb
            }
        };
        let block = p * m;
        let (gh, gw) = (nh.div_ceil(block) * m, nw.div_ceil(block) * m);
        let of: Vec<u16> = (0..=255u8).map(|v| bf16(((f64::from(v) / 255.0) as f32 - 0.5) * 2.0)).collect();
        let mut patches = Vec::with_capacity(gh * gw * 3 * p * p);
        for at in 0..gh * gw {
            // (patch `at` in the order of blocks: its block, then its place in it)
            let (b, i) = (at / (m * m), at % (m * m));
            let (r, c) = ((b / (gw / m) * m + i / m) * p, (b % (gw / m) * m + i % m) * p);
            for ch in 0..3 {
                for y in r..r + p {
                    patches.extend((c..c + p).map(|x| of[if y < nh && x < nw { rgb[(y * nw + x) * 3 + ch] as usize } else { 0 }]));
                }
            }
        }
        use std::hash::{Hash, Hasher};
        let mut k = std::collections::hash_map::DefaultHasher::new();
        (bytes, cut.limit, cut.side, "navit").hash(&mut k);
        let named = Some(cut.words.around(w, h)?);
        Ok(Image {
            gh,
            gw,
            patches,
            merge: m,
            key: k.finish(),
            tiles: None,
            slices: None,
            marks: None,
            clip: None,
            newline: false,
            lines: false,
            page: None,
            named,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tokenizer of the characters a size is written in (17 tokens), with the release's marks after them.
    fn words() -> Arc<Words> {
        static NTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let nth = NTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("glyd-navit-{}-{nth}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let marks = ["<|media_begin|>", "<|media_content|>", "<|media_end|>", "<|media_pad|>"];
        let vocab: serde_json::Map<String, serde_json::Value> =
            "image 0123456789x".chars().enumerate().map(|(i, c)| (if c == ' ' { "\u{120}".into() } else { c.to_string() }, i.into())).collect();
        let added: Vec<_> = marks
            .iter()
            .enumerate()
            .map(|(i, m)| serde_json::json!({"id": 17 + i, "content": m, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}))
            .collect();
        let t = serde_json::json!({
            "version": "1.0", "added_tokens": added,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        });
        std::fs::write(dir.join("tokenizer.json"), t.to_string()).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        let w = Words::load(&dir, 20).unwrap_or_else(|e| panic!("{}", e.msg));
        let other = Words::load(&dir, 7).expect_err("another image token's config").msg;
        assert!(other.contains("<|media_pad|> is token 20"), "{other}");
        std::fs::remove_dir_all(&dir).unwrap();
        Arc::new(w)
    }

    fn cut() -> NavitCut {
        NavitCut { limit: 65536, side: 512, square: 8, white: 255, gray: 180, words: words() }
    }

    /// The sizes are the release's `navit_resize_image`'s (its arithmetic run for these sides): its own size within the bounds, shrunk by the patches in
    /// all, by a side's.
    #[test]
    fn an_image_keeps_its_size_within_the_bounds_and_is_shrunk_past_them() {
        let c = cut();
        assert_eq!(c.fit(480, 640, 14), (480, 640));
        assert_eq!(c.fit(1, 1, 14), (1, 1));
        // (5000 x 4000 pixels: 357 x 285 whole patches, the scale the root of 65536 / 101745)
        let s = (65536f64 / 101_745.0).sqrt();
        assert_eq!(c.fit(4000, 5000, 14), ((4000.0 * s) as usize, (5000.0 * s) as usize));
        // (a strip past 512 patches a side: 7168 pixels, the other side in proportion, a pixel at least)
        assert_eq!(c.fit(20, 14336, 14), (10, 7168));
        assert_eq!(c.fit(1, 14336, 14), (1, 7168));
    }

    /// No image is of more patches than the tower is sized for, whatever its sides and the bound.
    #[test]
    fn no_image_is_of_more_patches_than_the_tower_is_sized_for() {
        let words = words();
        for limit in [4, 7, 100, 1000, 65536] {
            let c = NavitCut { limit, words: words.clone(), ..cut() };
            for h in (1..9000).step_by(97).chain([13, 27, 28, 29, 1791, 1799, 7168, 7181]) {
                for w in (1..9000).step_by(89).chain([13, 27, 28, 29, 1791, 1799, 7168, 7181]) {
                    let (nh, nw) = c.fit(h, w, 14);
                    let (gh, gw) = (nh.div_ceil(28) * 2, nw.div_ceil(28) * 2);
                    assert!(gh <= 512 && gw <= 512 && gh * gw <= c.most(), "{h} x {w} at {limit}: {gh} x {gw}, sized for {}", c.most());
                }
            }
        }
    }

    /// The size of an image as it was sent is written before its tokens, between the marks.
    #[test]
    fn the_size_of_an_image_is_written_before_its_tokens() {
        let [before, after] = words().around(640, 48).unwrap();
        // ("image 640x48" by the test tokenizer's characters)
        assert_eq!(before, [17, 0, 1, 2, 3, 4, 5, 12, 10, 6, 16, 10, 14, 18]);
        assert_eq!(after, [19]);
    }

    /// A transparent picture is laid on the chessboard: a clear pixel shows it, white at the top left and gray a square on, one half clear is half of
    /// each, cut; one that is not resized keeps its own colors.
    #[test]
    fn a_transparent_picture_is_laid_on_a_chessboard() {
        let c = cut();
        let (w, h) = (16, 9);
        let mut rgb = vec![10u8; w * h * 3];
        let mut alpha = vec![0u8; w * h];
        (alpha[1], alpha[2]) = (255, 128);
        (rgb, alpha) = resize_alpha(rgb, alpha, w, h, w, h);
        on_board(&mut rgb, &alpha, w, &c);
        assert_eq!((rgb[0], rgb[3], rgb[8 * 3], rgb[8 * w * 3], rgb[(8 * w + 8) * 3]), (255, 10, 180, 180, 255));
        // (128 / 255 of 10 and 127 / 255 of 255: 5.02 + 127.0)
        assert_eq!(rgb[6], 132);
    }

    /// A transparent picture is shrunk by its colors times its alpha: a clear pixel's own color does not reach its neighbours.
    #[test]
    fn a_clear_pixels_color_does_not_reach_its_neighbours() {
        let (w, h) = (8, 4);
        let clear = |i: usize| i % w < w / 2;
        let rgb: Vec<u8> = (0..w * h).flat_map(|i| if clear(i) { [255, 0, 0] } else { [0, 200, 0] }).collect();
        let alpha: Vec<u8> = (0..w * h).map(|i| if clear(i) { 0 } else { 255 }).collect();
        let (out, a) = resize_alpha(rgb, alpha, w, h, 4, 2);
        assert_eq!((out.len(), a.len()), (24, 8));
        assert!(out.chunks_exact(3).zip(&a).all(|(p, &a)| a == 0 || p[0] == 0), "{out:?} {a:?}");
        assert!(a[0] < 20 && a[3] > 235, "{a:?}");
    }
}
