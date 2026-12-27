//! Rotary position embedding, as transformers computes it: inverse frequencies in f32, angles pos x inv_freq in f32, cos and sin times
//! the scaling's attention factor.

use super::Libm;
use crate::runtime::kinds::{Rope, RopeScaling, RopeStyle};

/// The `dim / 2` inverse frequencies (the angles past `freqs` are 0) and the attention factor that multiplies cos and sin, for a
/// sequence of `seq_len` tokens (only dynamic NTK and longrope depend on it; the reference passes position + 1, the decode step's view).
/// transformers' `ROPE_INIT_FUNCTIONS`, in f64 where it uses Python floats.
pub fn inv_freq_at(r: &Rope, seq_len: u32) -> (Vec<f32>, f32) {
    let (dim, fd) = (r.dim, r.freq_dim as f64);
    let pos_freq = |i: usize, base: f64| base.lpowf((2 * i) as f64 / fd);
    let plain = |base: f64| -> Vec<f64> { (0..dim / 2).map(|i| if i < r.freqs { 1.0 / pos_freq(i, base) } else { 0.0 }).collect() };
    let (f, af): (Vec<f64>, f64) = match &r.scaling {
        RopeScaling::None => (plain(r.theta), 1.0),
        RopeScaling::Linear { factor } => (plain(r.theta).into_iter().map(|v| v / factor).collect(), 1.0),
        RopeScaling::DynamicNtk { factor, max_positions } => {
            let (seq, max) = (seq_len.max(*max_positions) as f64, *max_positions as f64);
            let base = r.theta * ((factor * seq / max) - (factor - 1.0)).lpowf(fd / (fd - 2.0));
            (plain(base), 1.0)
        }
        RopeScaling::Yarn { factor, original_max, beta_fast, beta_slow, mscale, mscale_all_dim, attention_factor, truncate } => {
            let get = |s: f64, m: f64| if s <= 1.0 { 1.0 } else { 0.1 * m * s.lln() + 1.0 };
            let af = attention_factor.unwrap_or(match (mscale, mscale_all_dim) {
                (Some(m), Some(a)) if *m != 0.0 && *a != 0.0 => get(*factor, *m) / get(*factor, *a),
                _ => get(*factor, 1.0),
            });
            let corr = |rot: f64| (fd * (*original_max as f64 / (rot * 2.0 * std::f64::consts::PI)).lln()) / (2.0 * r.theta.lln());
            let (mut lo, mut hi) = (corr(*beta_fast), corr(*beta_slow));
            if *truncate {
                (lo, hi) = (lo.floor(), hi.ceil());
            }
            let (lo, mut hi) = (lo.max(0.0), hi.min(fd - 1.0));
            if lo == hi {
                hi += 0.001;
            }
            let f = (0..dim / 2)
                .map(|i| {
                    let pf = pos_freq(i, r.theta);
                    let extra = 1.0 - ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
                    (1.0 / (factor * pf)) * (1.0 - extra) + (1.0 / pf) * extra
                })
                .collect();
            (f, af)
        }
        RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max } => {
            let old = *original_max as f64;
            let (low_wl, high_wl) = (old / low_freq_factor, old / high_freq_factor);
            let f = plain(r.theta)
                .into_iter()
                .map(|inv| {
                    let wl = 2.0 * std::f64::consts::PI / inv;
                    if wl < high_wl {
                        inv
                    } else if wl > low_wl {
                        inv / factor
                    } else {
                        let smooth = (old / wl - low_freq_factor) / (high_freq_factor - low_freq_factor);
                        (1.0 - smooth) * inv / factor + smooth * inv
                    }
                })
                .collect();
            (f, 1.0)
        }
        RopeScaling::LongRope { short, long, original_max, max_positions, attention_factor } => {
            let factor = *max_positions as f64 / *original_max as f64;
            let af = attention_factor.unwrap_or(if factor <= 1.0 { 1.0 } else { (1.0 + factor.lln() / (*original_max as f64).lln()).sqrt() });
            let ext = if seq_len > *original_max { long } else { short };
            ((0..dim / 2).map(|i| 1.0 / (ext[i] * pos_freq(i, r.theta))).collect(), af)
        }
    };
    (f.into_iter().map(|v| v as f32).collect(), af as f32)
}

/// The frequencies at a sequence length that changes none of them.
pub fn inv_freq(r: &Rope) -> (Vec<f32>, f32) {
    inv_freq_at(r, 0)
}

/// Rotates one head `x` (its first `r.dim` values) to position `pos`.
pub fn apply(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: u32) {
    turn(r, inv, af, x, |_| pos, |v| v)
}

/// `apply` in bf16 arithmetic, as transformers' eager rope of bf16 tensors: cos and sin rounded to bf16, each product rounded and their
/// sum rounded.
pub fn apply_bf16(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: u32) {
    turn(r, inv, af, x, |_| pos, super::bf16)
}

/// `apply` from a bf16 table: cos and sin rounded to bf16, the products and their sum in f32 and not rounded (Step5's indexer's rotary, whose table
/// its release holds in bf16; the caller rounds what it stores).
pub fn apply_bf16_table(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: u32) {
    turn_with(r, inv, af, x, |_| pos, super::bf16, |v| v)
}

/// Rotates one head `x` to the three positions of M-RoPE (`pos`: the temporal one, the row's and the column's; `Rope::mrope`), each angle i by the one its
/// section takes (`Rope::mrope_axis`), as transformers' `apply_interleaved_mrope` lays the angles out before their cos and sin (Qwen3-VL's rotary, which
/// Cosmos3-Edge's text model keeps), or as Ling 3's do (`Rope::alternate`). A text token's three positions are one, and then this is `apply` at it. An
/// image's may be below 0 (`kinds::VisionDesc::centred`).
pub fn apply_mrope(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: [i32; 3]) {
    turn_at(r, inv, af, x, |i| pos[r.mrope_axis(i)], |v| v)
}

/// `apply_mrope` in bf16 arithmetic, as `apply_bf16`.
pub fn apply_mrope_bf16(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: [i32; 3]) {
    turn_at(r, inv, af, x, |i| pos[r.mrope_axis(i)], super::bf16)
}

/// The three positions of a sequence's tokens while a check runs the reference on a prompt with pictures (`within`): a rotary of M-RoPE turns the token at place
/// p by them, as `apply_mrope` does, and any other by p.
#[cfg(test)]
pub mod places {
    use super::Rope;
    use std::cell::RefCell;
    thread_local!(static AT: RefCell<Vec<[i32; 3]>> = const { RefCell::new(Vec::new()) });

    /// `f` with the tokens at the positions `at`, in this thread.
    pub fn within<T>(at: &[[i32; 3]], f: impl FnOnce() -> T) -> T {
        // (put back where `f` stops with a panic that a check catches too)
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                AT.take();
            }
        }
        let _back = Back;
        AT.set(at.to_vec());
        f()
    }

    pub fn of(r: &Rope, p: u32) -> Option<[i32; 3]> {
        r.mrope?;
        AT.with_borrow(|at| match at.is_empty() {
            true => None,
            false => Some(*at.get(p as usize).unwrap_or_else(|| panic!("no positions are given for the token at {p}"))),
        })
    }
}

/// The rotation of a head, angle i at the position `pos(i)`.
fn turn(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: impl Fn(usize) -> u32, rd: impl Fn(f32) -> f32) {
    turn_with(r, inv, af, x, pos, &rd, &rd)
}

/// `turn` at positions that may be below 0.
fn turn_at(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: impl Fn(usize) -> i32, rd: impl Fn(f32) -> f32) {
    turned(r, inv, af, x, |i| pos(i) as f32, &rd, &rd)
}

/// `turn` with the cos and sin rounded by `rt` and each product and sum by `rd`.
fn turn_with(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: impl Fn(usize) -> u32, rt: impl Fn(f32) -> f32, rd: impl Fn(f32) -> f32) {
    #[cfg(test)]
    if let Some(three) = places::of(r, pos(0)) {
        return turned(r, inv, af, x, |i| three[r.mrope_axis(i)] as f32, rt, rd);
    }
    turned(r, inv, af, x, |i| pos(i) as f32, rt, rd)
}

/// `turn_with`, each position the f32 value the angle is made of.
fn turned(r: &Rope, inv: &[f32], af: f32, x: &mut [f32], pos: impl Fn(usize) -> f32, rt: impl Fn(f32) -> f32, rd: impl Fn(f32) -> f32) {
    let half = r.dim / 2;
    let cs: Vec<(f32, f32)> = inv
        .iter()
        .enumerate()
        .map(|(i, &f)| {
            let a = pos(i) * f;
            (rt(((a as f64).lcos() as f32) * af), rt(((a as f64).lsin() as f32) * af))
        })
        .collect();
    let pair = |i: usize, j: usize| -> (usize, usize) {
        match r.style {
            RopeStyle::Half => (i, i + j),
            RopeStyle::Interleaved => (2 * i, 2 * i + 1),
        }
    };
    for (i, &(c, s)) in cs.iter().enumerate().take(half) {
        let (ia, ib) = pair(i, half);
        let (a, b) = (x[ia], x[ib]);
        x[ia] = rd(rd(a * c) - rd(b * s));
        x[ib] = rd(rd(b * c) + rd(a * s));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Position 0 is the identity; a rotation keeps each pair's length; the score of a rotated query and key depends only on the
    /// positions' difference.
    #[test]
    fn rotations() {
        for r in [Rope::plain(10_000.0, 8), Rope::proportional(1e6, 8, 0.5), Rope { style: RopeStyle::Interleaved, ..Rope::plain(100.0, 8) }] {
            let (inv, af) = inv_freq(&r);
            let x: Vec<f32> = (0..10).map(|i| (i as f32 * 0.7).lsin()).collect();
            let mut y = x.clone();
            apply(&r, &inv, af, &mut y, 0);
            assert_eq!(x, y);
            apply(&r, &inv, af, &mut y, 37);
            assert_eq!(&x[8..], &y[8..]);
            let len = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
            assert!((len(&x[..8]) - len(&y[..8])).abs() < 1e-5);
            let score = |pq: u32, pk: u32| {
                let (mut q, mut k) = (x.clone(), x.iter().rev().cloned().collect::<Vec<_>>());
                apply(&r, &inv, af, &mut q, pq);
                apply(&r, &inv, af, &mut k, pk);
                q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>()
            };
            assert!((score(5, 2) - score(103, 100)).abs() < 1e-4);
        }
        // proportional rope: a quarter of the angles turn, the pairs of the rest stay
        let r = Rope::proportional(1e6, 16, 0.25);
        let (inv, _) = inv_freq(&r);
        assert_eq!((inv.len(), inv.iter().filter(|&&f| f != 0.0).count()), (8, 2));
        assert_eq!(inv[1], 1.0 / 1e6f32.lpowf(2.0 / 16.0));
    }

    /// M-RoPE whose three positions are one is the plain rotary over the whole head, bit for bit, in f32 and in bf16 arithmetic: Cosmos3-Edge's rotary
    /// (base 1e8, heads of 128, sections 24, 20 and 20 interleaved) at every position of a text, a token's (p, p, p). Where the row's and the column's
    /// positions differ from the temporal one (an image's token), the angles of their sections turn by them and the rest as the plain rotary at the
    /// temporal one: the head differs from the plain rotary's on those angles' pairs alone, and is the plain rotary's on the others.
    #[test]
    fn mrope_of_one_position_is_the_plain_rotary() {
        use crate::runtime::reference::bf16;
        let r = Rope { mrope: Some([24, 20, 20]), ..Rope::plain(1e8, 128) };
        let (inv, af) = inv_freq(&r);
        assert_eq!(inv, inv_freq(&Rope::plain(1e8, 128)).0);
        let x: Vec<f32> = (0..128).map(|i| bf16((i as f32 * 0.37).lsin() * 2.0)).collect();
        for p in [0u32, 1, 2, 7, 100, 4095, 131_071] {
            let (mut plain, mut m) = (x.clone(), x.clone());
            apply(&r, &inv, af, &mut plain, p);
            apply_mrope(&r, &inv, af, &mut m, [p as i32; 3]);
            assert_eq!(plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "f32 at {p}");
            let (mut plain, mut m) = (x.clone(), x.clone());
            apply_bf16(&r, &inv, af, &mut plain, p);
            apply_mrope_bf16(&r, &inv, af, &mut m, [p as i32; 3]);
            assert_eq!(plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "bf16 at {p}");
        }
        // (Ling 3's sections, in interleaved pairs: angles 0, 2, ..., 22 turn by the row, 1, 3, ..., 23 by the column, 24 to 31 by the temporal position; a
        // position below 0 turns the other way)
        let ling = Rope { mrope: Some([8, 12, 12]), alternate: true, style: RopeStyle::Interleaved, ..Rope::plain(6e6, 64) };
        let (li, la) = inv_freq(&ling);
        let turned = |p: u32| {
            let mut y = x[..64].to_vec();
            apply(&ling, &li, la, &mut y, p);
            y
        };
        let mut m = x[..64].to_vec();
        apply_mrope(&ling, &li, la, &mut m, [5, 9, -2]);
        let (t, h, w) = (turned(5), turned(9), turned(2));
        for i in 0..32 {
            let (a, b) = (2 * i, 2 * i + 1);
            match i {
                24.. => assert_eq!((m[a], m[b]), (t[a], t[b]), "angle {i}"),
                _ if i % 2 == 0 => assert_eq!((m[a], m[b]), (h[a], h[b]), "angle {i}"),
                // (the turn by -2 of a pair is the turn by 2 with its second value's sign changed before and after)
                _ => {
                    let mut y = x[..64].to_vec();
                    y[b] = -y[b];
                    apply(&ling, &li, la, &mut y, 2);
                    assert_eq!((m[a], m[b]), (y[a], -y[b]), "angle {i}");
                    assert_ne!((m[a], m[b]), (w[a], w[b]), "angle {i}");
                }
            }
        }
        // (an image's token: (5, 9, 2). Angles 1, 4, ..., 58 turn by the row, 2, 5, ..., 59 by the column, the rest by the temporal position)
        let (mut plain, mut m) = (x.clone(), x.clone());
        apply(&r, &inv, af, &mut plain, 5);
        apply_mrope(&r, &inv, af, &mut m, [5, 9, 2]);
        for i in 0..64 {
            let axis = if i % 3 == 1 && i < 60 {
                1
            } else if i % 3 == 2 && i < 60 {
                2
            } else {
                0
            };
            assert_eq!(r.mrope_axis(i), axis, "angle {i}");
            let same = (plain[i], plain[i + 64]) == (m[i], m[i + 64]);
            // (an angle of the row's or the column's differs where its turn is past f32's last place: every one of the faster ones)
            assert!(if axis == 0 { same } else { !same || i >= 24 }, "angle {i}");
        }
        // (a token at place 1 of a sequence whose places are given turns as `apply_mrope` at them, a rotary of one position as ever, and nothing is left after)
        let at = [[0; 3], [5, 9, 2]];
        let (mut given, mut one) = (x.clone(), x.clone());
        places::within(&at, || {
            apply(&r, &inv, af, &mut given, 1);
            apply(&Rope::plain(1e8, 128), &inv, af, &mut one, 1);
        });
        let (mut after, mut own) = (x.clone(), x.clone());
        apply(&r, &inv, af, &mut after, 1);
        apply(&Rope::plain(1e8, 128), &inv, af, &mut own, 1);
        assert!(given == m && given != after && after == own && one == own);
        assert!(std::panic::catch_unwind(|| places::within(&at[..1], || places::of(&Rope { mrope: Some([24, 20, 20]), ..Rope::plain(1e8, 128) }, 1))).is_err());
        assert_eq!(places::of(&r, 1), None, "the places of a check that stopped");
    }

    /// The bf16 form: each pair as bf16(bf16(a c) - bf16(b s)) and bf16(bf16(b c) + bf16(a s)) with bf16 cos and sin, by hand; and not the
    /// f32 rotation rounded once, on some pair.
    #[test]
    fn the_bf16_rotation() {
        use crate::runtime::reference::bf16;
        let r = Rope::plain(10_000.0, 8);
        let (inv, af) = inv_freq(&r);
        let x: Vec<f32> = (0..8).map(|i| bf16((i as f32 * 0.7).lsin() * 3.0)).collect();
        let (mut y, mut z) = (x.clone(), x.clone());
        apply_bf16(&r, &inv, af, &mut y, 1234);
        apply(&r, &inv, af, &mut z, 1234);
        for i in 0..4 {
            let a = 1234f32 * inv[i];
            let (c, s) = (bf16((a as f64).lcos() as f32), bf16((a as f64).lsin() as f32));
            assert_eq!(y[i], bf16(bf16(x[i] * c) - bf16(x[i + 4] * s)));
            assert_eq!(y[i + 4], bf16(bf16(x[i + 4] * c) + bf16(x[i] * s)));
        }
        assert!(y.iter().zip(&z).any(|(a, b)| *a != bf16(*b)));
    }
}
