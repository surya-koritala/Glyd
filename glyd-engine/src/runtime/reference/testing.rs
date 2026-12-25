//! Test helpers: weights both this crate and `tests/runtime/record.py` generate from a tensor's name, and the transformers fixtures.
//!
//! A tensor's values are xorshift64 from the FNV-1a hash of its name (or'd with 1), each lo + (hi - lo) u with u = (r >> 40) / 2^24, in
//! f32 arithmetic; the recorder does the same in numpy float32, so a fixture holds only each tensor's name, shape and range.

// (a development build reads the generator and `rel` alone: the spikes' check, runtime::seam)
#![cfg_attr(not(test), allow(dead_code))]

use std::path::PathBuf;

pub fn seed(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)) | 1
}

pub fn fill(name: &str, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut r = seed(name);
    (0..n)
        .map(|_| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            lo + (hi - lo) * ((r >> 40) as f32 / (1u64 << 24) as f32)
        })
        .collect()
}

/// The largest difference over the largest magnitude of `want`.
pub fn rel(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()), "a value that is not finite");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
}

/// How far apart the f32 values of two engines may lie that sum the same products in another order: a sum of `terms` terms is off by about the root of
/// their number of roundings, each 2^-24 of its size, once for each of the `products` a value has gone through; of a row whose largest is `largest`.
pub fn f32_sums_apart(products: usize, terms: usize, largest: f32) -> f32 {
    products as f32 * (terms as f32).sqrt() * 2f32.powi(-24) * largest
}

/// Whether `kept`, a bf16 value another engine keeps, is a right rounding of `made`, the reference's own f32 value, where the two engines' f32 values lie
/// within `near` of each other: the rounding, to nearest and ties to even, of an f32 no further than `near` from `made`. So it is the rounding of `made`,
/// or, where `made` lies within `near` of the middle of two bf16, the other of the two; and nothing else, but close to 0, where bf16's own steps are
/// smaller than `near`. (Rounding keeps the order, so the two ends say it.)
pub fn rounds_to(kept: f32, made: f32, near: f32) -> bool {
    super::bf16(made - near) <= kept && kept <= super::bf16(made + near)
}

#[test]
fn a_kept_value_is_a_right_rounding_or_it_is_refused() {
    let step = 2f32.powi(-7);
    let near = 1e-5;
    // (1.0 and its neighbours: the value itself; not one a step off, where the f32 value is no middle)
    assert!(rounds_to(1.0, 1.0, near) && !rounds_to(1.0 + step, 1.0, near) && !rounds_to(1.0 - step / 2.0, 1.0, near));
    // (within `near` of the middle of 1 and its neighbour above, on either side: both, and none further; outside it: the nearest alone)
    for (made, up) in [(1.0 + step / 2.0 - 0.9 * near, true), (1.0 + step / 2.0 + 0.9 * near, true), (1.0 + step / 2.0 - 1.2 * near, false)] {
        assert!(rounds_to(1.0, made, near), "{made}");
        assert_eq!(rounds_to(1.0 + step, made, near), up, "{made}");
        assert!(!rounds_to(1.0 + 2.0 * step, made, near) && !rounds_to(1.0 - step / 2.0, made, near), "{made}");
        assert_eq!(rounds_to(-1.0 - step, -made, near), up, "-{made}");
    }
    // (close to 0, where bf16's steps are smaller than `near`: what lies within it)
    assert!(rounds_to(super::bf16(-3e-6), 1e-7, near) && !rounds_to(super::bf16(2e-5), 1e-7, near));
    assert!(!rounds_to(f32::NAN, 1.0, near) && !rounds_to(1.0, f32::NAN, near) && !rounds_to(f32::INFINITY, 1.0, near));
    // (keys turned by their positions' angles: rounded once, after the turn, every one is right; rounded before it too, many are not)
    let (n, near) = (4096, f32_sums_apart(16, 256, 1.0));
    let (a, b, angle) = (fill("a", n, -1.0, 1.0), fill("b", n, -1.0, 1.0), fill("angle", n, 0.0, 6.0));
    let turned = |x: f32, y: f32, t: f32| x * t.cos() - y * t.sin();
    let (mut once, mut twice) = (0, 0);
    for ((&x, &y), &t) in a.iter().zip(&b).zip(&angle) {
        let made = turned(x, y, t);
        once += rounds_to(super::bf16(made), made, near) as usize;
        twice += rounds_to(super::bf16(turned(super::bf16(x), super::bf16(y), t)), made, near) as usize;
    }
    assert!(once == n && twice < n * 9 / 10, "{once} and {twice} of {n}");
}

pub fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    let r = rel(got, want);
    assert!(r <= tol, "{what}: off by {r:.3e} of the scale (tolerance {tol:.0e})");
}

/// A transformers fixture (`tests/runtime/NAME.json`, written by `tests/runtime/record.py`).
pub struct Fixture {
    pub j: serde_json::Value,
}

impl Fixture {
    pub fn load(name: &str) -> Fixture {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/runtime").join(format!("{name}.json"));
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        Fixture { j: serde_json::from_str(&text).unwrap() }
    }

    pub fn usize(&self, key: &str) -> usize {
        self.j[key].as_u64().unwrap_or_else(|| panic!("no {key}")) as usize
    }

    pub fn f32s(&self, key: &str) -> Vec<f32> {
        self.j[key].as_array().unwrap_or_else(|| panic!("no {key}")).iter().map(|v| v.as_f64().unwrap() as f32).collect()
    }

    pub fn positions(&self) -> Vec<u32> {
        self.j["positions"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
    }

    /// A generated tensor by its transformers name: (shape, values).
    pub fn tensor(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let t = &self.j["tensors"][name];
        assert!(t.is_object(), "the fixture has no tensor {name}");
        let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let n = shape.iter().product();
        if let Some(ints) = t["ints"].as_array() {
            return (shape, ints.iter().map(|v| v.as_f64().unwrap() as f32).collect());
        }
        (shape, fill(name, n, t["lo"].as_f64().unwrap() as f32, t["hi"].as_f64().unwrap() as f32))
    }

    pub fn input(&self) -> Vec<f32> {
        let t = &self.j["input"];
        fill("input", self.usize("tokens") * self.usize("hidden"), t["lo"].as_f64().unwrap() as f32, t["hi"].as_f64().unwrap() as f32)
    }
}

#[test]
fn the_generator_is_stable() {
    // (the recorder checks the same values)
    assert_eq!(seed("input"), 0x1ebb_ae8f_5810_b65b);
    let v = fill("input", 3, -1.0, 1.0);
    assert!(v.iter().all(|x| (-1.0..1.0).contains(x)) && v[0] != v[1]);
}
