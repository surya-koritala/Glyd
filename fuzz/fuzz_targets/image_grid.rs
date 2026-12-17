#![no_main]
use glyd_engine::vision::{fuzzing::smart_resize, token_grid};
use libfuzzer_sys::fuzz_target;

// A picture's size as a request's image gives it (any width and height, the decoder's bounds aside): the grid each tower gives it, at the release's
// settings and at the least an operator may set, is never more blocks than the tower is sized for, and every side is whole blocks of at least one.
// The input: the height and the width, eight bytes each, little-endian (shorter input is padded with zeros).
fuzz_target!(|data: &[u8]| {
    let mut b = [0u8; 16];
    let n = data.len().min(16);
    b[..n].copy_from_slice(&data[..n]);
    let h = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let w = u64::from_le_bytes(b[8..].try_into().unwrap()) as usize;
    // (the Qwen-VL-style resize: blocks of 32 or 28 pixels, the release's bounds and the processor's least)
    for (min, max, factor) in [(65_536, 16_777_216, 32), (65_536, 65_536, 32), (3_136, 12_845_056, 28), (3_136, 3_136, 28), (65_536, 1_003_520, 32)] {
        if let Ok((gh, gw)) = smart_resize(h, w, min, max, factor) {
            assert!(gh >= factor && gw >= factor && gh % factor == 0 && gw % factor == 0, "{h} x {w}: {gh} x {gw}");
            assert!((gh / factor) * (gw / factor) <= max / (factor * factor), "{h} x {w}: {gh} x {gw} past {max}");
        }
    }
    // (Muse Spark's and Muse Glimmer's grid of blocks)
    for (block, most) in [(28, 4096), (28, 256), (32, 1024), (14, 1)] {
        if let Some((a, c)) = token_grid(h, w, block, most) {
            assert!(a >= 1 && c >= 1 && a.checked_mul(c).is_some_and(|x| x <= most), "{h} x {w}: {a} x {c} past {most}");
        }
    }
});
