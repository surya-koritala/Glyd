//! The icon drawn at whatever size the system asks for: Glyd's mark (docs/img/glyd-mark.svg, its one path written out here), and a dot beside it for what the
//! service is doing. macOS takes it as a template (its alpha alone, tinted with the menu bar's own colour); Linux and Windows take it white on a dark tile, which
//! reads on a light bar and a dark one.

use crate::state::Mark;

/// The mark's path, and the box it is in: x, y, width, height.
const PATH: &str = "M 780.4 383.3 C 703.2 690.3 501.1 859.3 664.1 1187.1 C 733.2 1210 767.8 738.1 886.8 852.1 C 864.7 972.4 896 1127.3 905.6 1244.3 C 917.2 1383.8 685 1346.1 529.9 1476.9 C 764.5 1394.6 930.8 1400 1192 1434.7 C 991.2 1379.7 979.1 1314.8 982.4 1296.4 C 1113.8 554.6 789.6 468.7 814.3 386.7 C 833.5 322.7 927.8 265.1 1111 217.1 C 1084.6 186.6 1029.2 170.4 944.8 168.3 C 805.4 23.1 534.3 93 499.5 378 C 632.6 227.7 817.7 234.6 780.4 383.3 Z M 804 150.8 C 818.6 150.8 830.5 162.7 830.5 177.3 C 830.5 191.9 818.6 203.7 804 203.7 C 789.4 203.7 777.6 191.9 777.6 177.3 C 777.7 162.7 789.5 150.8 804 150.8 Z M 444.9 1240.9 C 336.4 1229.6 307.9 1120.9 359.7 914.7 C 378.9 1014 406.5 1101.8 442.3 1177.8 C 450.3 1206.3 451.2 1227.3 444.9 1240.9 Z";
const BOX: [f32; 4] = [323.6, 83.6, 873.4, 1404.0];

/// The path's outline as straight pieces, in the box's own units from its corner.
fn outline() -> Vec<[f32; 4]> {
    let mut words = PATH.split(' ');
    let (mut lines, mut at, mut first) = (Vec::new(), [0f32; 2], [0f32; 2]);
    while let Some(w) = words.next() {
        let mut point = || [words.next(), words.next()].map(|v| v.and_then(|v| v.parse::<f32>().ok()).unwrap_or_default());
        match w {
            "M" => {
                let p = point();
                (at, first) = ([p[0] - BOX[0], p[1] - BOX[1]], [p[0] - BOX[0], p[1] - BOX[1]]);
            }
            "C" => {
                let p = [point(), point(), point()].map(|p| [p[0] - BOX[0], p[1] - BOX[1]]);
                let from = at;
                for i in 1..=24 {
                    let (t, u) = (i as f32 / 24.0, 1.0 - i as f32 / 24.0);
                    let on = |k: usize| u * u * u * from[k] + 3.0 * u * u * t * p[0][k] + 3.0 * u * t * t * p[1][k] + t * t * t * p[2][k];
                    let to = [on(0), on(1)];
                    lines.push([at[0], at[1], to[0], to[1]]);
                    at = to;
                }
            }
            _ => {
                lines.push([at[0], at[1], first[0], first[1]]);
                at = first;
            }
        }
    }
    lines
}

/// How much of each pixel of a `size` square the mark covers, 0 to 1, the mark `tall` pixels high with its middle at `middle` (even-odd, 8 by 8 samples a pixel).
fn cover(size: usize, tall: f32, middle: [f32; 2]) -> Vec<f32> {
    const N: usize = 8;
    let scale = tall / BOX[3];
    let corner = [middle[0] - BOX[2] * scale / 2.0, middle[1] - tall / 2.0];
    let lines: Vec<[f32; 4]> =
        outline().iter().map(|l| [l[0] * scale + corner[0], l[1] * scale + corner[1], l[2] * scale + corner[0], l[3] * scale + corner[1]]).collect();
    let mut out = vec![0f32; size * size];
    for row in 0..size * N {
        let y = (row as f32 + 0.5) / N as f32;
        let mut cuts: Vec<f32> = lines.iter().filter(|l| (l[1] <= y) != (l[3] <= y)).map(|l| l[0] + (y - l[1]) / (l[3] - l[1]) * (l[2] - l[0])).collect();
        cuts.sort_by(f32::total_cmp);
        for c in cuts.chunks_exact(2) {
            for (x, p) in out[row / N * size..][..size].iter_mut().enumerate() {
                *p += (c[1].min(x as f32 + 1.0) - c[0].max(x as f32)).max(0.0) / N as f32;
            }
        }
    }
    out
}

/// How much of the pixel at (`x`, `y`) a disc covers, its edge a pixel wide.
fn disc(x: usize, y: usize, at: [f32; 2], r: f32) -> f32 {
    let d = ((x as f32 + 0.5 - at[0]).powi(2) + (y as f32 + 0.5 - at[1]).powi(2)).sqrt();
    (r + 0.5 - d).clamp(0.0, 1.0)
}

/// The dot's place and size on a `size` square.
fn dot(size: usize) -> ([f32; 2], f32) {
    let s = size as f32;
    ([s * 0.80, s * 0.80], s * 0.15)
}

/// The alpha of the template macOS tints, a `size` square: the mark (dim where the service does not run), with a dot where a model is loaded and a ring where
/// something is under way, each with a clear edge around it.
#[cfg(any(target_os = "macos", test))]
pub fn template(size: usize, mark: Mark) -> Vec<u8> {
    let s = size as f32;
    let ink = cover(size, s * 0.92, [s * 0.46, s / 2.0]);
    let (at, r) = dot(size);
    let gap = (s * 0.06).max(1.0);
    ink.iter()
        .enumerate()
        .map(|(i, &a)| {
            let (x, y) = (i % size, i / size);
            let a = match mark {
                Mark::Down => a * 0.4,
                Mark::Up => a,
                Mark::Loaded => (a * (1.0 - disc(x, y, at, r + gap))).max(disc(x, y, at, r)),
                Mark::Busy => (a * (1.0 - disc(x, y, at, r + gap))).max(disc(x, y, at, r) * (1.0 - disc(x, y, at, r - (s * 0.07).max(1.0)))),
            };
            (a.clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect()
}

/// The icon in colour, a `size` square of red, green, blue and alpha: the mark white on a dark tile with round corners, and the dot green where a model is
/// loaded, amber where something is under way.
#[cfg(any(not(target_os = "macos"), test))]
pub fn tile(size: usize, mark: Mark) -> Vec<[u8; 4]> {
    let s = size as f32;
    let ink = cover(size, s * 0.84, [s * 0.5, s * 0.5]);
    let (at, r) = dot(size);
    let corner = s * 0.22;
    ink.iter()
        .enumerate()
        .map(|(i, &a)| {
            let (x, y) = (i % size, i / size);
            // (a square with round corners: the distance from the square that is `corner` smaller on each side)
            let out = |v: usize| ((v as f32 + 0.5 - s / 2.0).abs() - (s / 2.0 - corner)).max(0.0);
            let shape = (corner + 0.5 - (out(x).powi(2) + out(y).powi(2)).sqrt()).clamp(0.0, 1.0);
            let ink = a.clamp(0.0, 1.0) * if mark == Mark::Down { 0.45 } else { 1.0 };
            let mut c = [0x16 as f32, 0x18 as f32, 0x1d as f32].map(|t| t + (255.0 - t) * ink);
            let over = |c: [f32; 3], with: [f32; 3], by: f32| std::array::from_fn(|k| c[k] + (with[k] - c[k]) * by);
            if let Some(colour) = match mark {
                Mark::Loaded => Some([0x3d as f32, 0xd6 as f32, 0x8c as f32]),
                Mark::Busy => Some([0xff as f32, 0xb4 as f32, 0x2e as f32]),
                Mark::Down | Mark::Up => None,
            } {
                c = over(c, [0x16 as f32, 0x18 as f32, 0x1d as f32], disc(x, y, at, r + (s * 0.05).max(1.0)));
                c = over(c, colour, disc(x, y, at, r));
            }
            [c[0].round() as u8, c[1].round() as u8, c[2].round() as u8, (shape * 255.0).round() as u8]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_path_is_the_marks_and_is_drawn_inside_its_box() {
        let svg = include_str!("../../docs/img/glyd-mark.svg");
        assert!(svg.contains(PATH), "docs/img/glyd-mark.svg has another path");
        assert!(svg.contains("viewBox=\"323.6 83.6 873.4 1404\""));
        let all = cover(64, 64.0, [32.0, 32.0]);
        let ink: f32 = all.iter().sum::<f32>() / (64.0 * 64.0);
        assert!((0.1..0.4).contains(&ink), "{ink}");
        assert!(all.iter().all(|a| (0.0..=1.001).contains(a)));
        // (the eye is a hole of the path)
        let big = cover(512, 512.0, [256.0, 256.0]);
        let scale = 512.0 / BOX[3];
        let eye = [((804.0 - BOX[0] - BOX[2] / 2.0) * scale + 256.0) as usize, ((177.3 - BOX[1]) * scale) as usize];
        assert!(big[eye[1] * 512 + eye[0]] < 0.01 && big[eye[1] * 512 + eye[0] - 24] > 0.99);
    }

    #[test]
    fn each_state_of_the_service_looks_different() {
        let marks = [Mark::Down, Mark::Up, Mark::Loaded, Mark::Busy];
        for size in [16, 22, 36] {
            for (i, a) in marks.iter().enumerate() {
                for b in &marks[i + 1..] {
                    assert_ne!(template(size, *a), template(size, *b), "{size} {a:?} {b:?}");
                    assert_ne!(tile(size, *a), tile(size, *b), "{size} {a:?} {b:?}");
                }
            }
        }
        // (a tile's corner is clear and its side is not)
        let t = tile(32, Mark::Up);
        assert_eq!((t[0][3], t[16][3]), (0, 255));
    }
}
