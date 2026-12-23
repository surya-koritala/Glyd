//! Kimi-K3's experts on the host, read where the expert cache's host tier holds them (GLY-330): MXFP4 matrices in the GPU's exact FP4 block layouts
//! (glyd_gpu::pack's Fp4 and Fp4R: Int4's steps of 64 rows x 16 columns of codes, a row's scale for each run of 32 columns, as released or packed). A weight is
//! its E2M1 code times its run's power of two (exact in fp32); the sums are fp32, rounded where the GPU's are: the first product to bf16, the activation (situ)
//! to bf16, and the second product's fp32 sum times the pair's weight, as the GPU's weighted second product writes a pair's row (src/moe.rs `rows_sum`), not rounded
//! first. The activations' exp and tanh are the GPU kernels' own (`exp_one`, `tanh_one`: kernels/moe.cu's moe_exp and moe_tanh), so a pair is the GPU's to the bit
//! where the products' sums are. They are: beside a GPU whose tensor cores' sums the host knows (`gpu_order`: sm86's, sm89's and sm120's, asked of the GPU itself),
//! each product's terms are added in the GPU's order and with its tensor cores' arithmetic (`rows_gpu`, `Sums`); beside any other, in the host's own order (`rows`),
//! within a bf16 last place of the GPU's.

use crate::cpu_experts::Kernel;
use crate::ffi::{err, Result};
use glyd_gpu::pack::{fp4_block_scale, INT4_STEP_BYTES};

/// An exact FP4 matrix [rows, cols] where the host tier holds it: its steps (`data`) and scales (`blocks`); `packed` the Fp4R layout's scales.
#[derive(Clone, Copy)]
pub struct Fp4View<'a> {
    pub data: &'a [u8],
    pub blocks: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    pub packed: bool,
}

impl Fp4View<'_> {
    pub fn is_valid(&self) -> bool {
        let (rbs, ks) = (self.rows / 64, self.cols / 16);
        let scales = if self.packed { rbs * (64 + ks * 8) } else { rbs * ks / 2 * 64 };
        self.rows > 0
            && self.rows % 64 == 0
            && self.cols > 0
            && self.cols % 32 == 0
            && self.data.len() >= rbs * ks * INT4_STEP_BYTES
            && self.blocks.len() >= scales
    }

    /// Row r's scale for step k: 2^(e - 127) of its E8M0 byte.
    fn scale(&self, r: usize, k: usize) -> f32 {
        f32::from_bits((fp4_block_scale(self.blocks, self.cols, self.packed, r, k) as u32) << 23)
    }
}

const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// y[r - r0] = row r of W times x (fp32), for the rows r0..r1 (whole blocks of 64).
pub fn rows(kernel: Kernel, w: &Fp4View, x: &[f32], r0: usize, r1: usize, y: &mut [f32]) {
    assert!(r0 % 64 == 0 && r1 % 64 == 0 && r1 <= w.rows && x.len() >= w.cols && y.len() >= r1 - r0);
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel, Kernel::Avx2 | Kernel::Avx512) {
        // SAFETY: the kernel runs here (the caller's `Kernel` is one `runs_here` allowed); the slices are checked above and by `is_valid`.
        unsafe {
            let xv = x_vectors(x, w.cols / 16);
            for rb in r0 / 64..r1 / 64 {
                block_avx2(w, &xv, rb, &mut y[rb * 64 - r0..][..64]);
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if kernel == Kernel::Neon {
        // SAFETY: NEON is in every aarch64 target Rust builds for; the slices are checked above and by `is_valid`.
        unsafe {
            let xv = x_vectors_neon(x, w.cols / 16);
            for rb in r0 / 64..r1 / 64 {
                block_neon(w, &xv, rb, &mut y[rb * 64 - r0..][..64]);
            }
        }
        return;
    }
    let _ = kernel;
    for rb in r0 / 64..r1 / 64 {
        block_scalar(w, x, rb, &mut y[rb * 64 - r0..][..64]);
    }
}

/// Row block rb of W times x. A step's lane l (4 g + t) holds, in its four words q, the codes of rows 8 n + g and columns 8 jh + 2 t + h, where the code's
/// place in the word is 4 (pr % 4) + 16 h and pr = 4 q + (its place's quarter) = 2 n + jh (glyd_gpu::pack's lane_place and int4_steps).
fn block_scalar(w: &Fp4View, x: &[f32], rb: usize, out: &mut [f32]) {
    let ks = w.cols / 16;
    let mut acc = [0f32; 64];
    for k in 0..ks {
        let d = &w.data[(rb * ks + k) * INT4_STEP_BYTES..][..INT4_STEP_BYTES];
        let xs = &x[16 * k..16 * k + 16];
        let mut st = [0f32; 64];
        for l in 0..32 {
            let (g, t) = (l / 4, l % 4);
            for q in 0..4 {
                let at = 8 * (l + 32 * (q / 2)) + 4 * (q % 2);
                let word = u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]);
                for p4 in 0..4 {
                    let pr = 4 * q + p4;
                    let (n, jh) = (pr / 2, pr % 2);
                    for h in 0..2 {
                        let c = (word >> (4 * p4 + 16 * h)) & 15;
                        st[8 * n + g] += E2M1[c as usize] * xs[8 * jh + 2 * t + h];
                    }
                }
            }
        }
        for (r, a) in acc.iter_mut().enumerate() {
            *a += st[r] * w.scale(rb * 64 + r, k);
        }
    }
    out.copy_from_slice(&acc);
}

/// `block_scalar` eight lanes at a time: a step's words for lanes 8 lg .. 8 lg + 8 (two of them a lane, interleaved) loaded and split, each code's value
/// (a lookup of its size and its sign) times the columns' x for those lanes (`xv`: the step's four vectors of them, made once a call), summed a run of two
/// steps at a time and then times the run's scale for each lane's row; the lanes of a row (four: t) added at the block's end. A pass a (qq, lg), its four
/// accumulators held in registers over the run's steps: every accumulator's sums in the order a pass over the steps had made them (the same bits), where
/// 32 accumulators at once had spilled, each product a load and a store (about 4 cycles a weight on a Zen 3).
///
/// # Safety
/// AVX2 and FMA must be present; the slices are as `rows` checks, `xv` holds `cols / 16` steps' four vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn block_avx2(w: &Fp4View, xv: &[[std::arch::x86_64::__m256; 4]], rb: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let ks = w.cols / 16;
    let mag = _mm256_setr_ps(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
    let (seven, eight) = (_mm256_set1_epi32(7), _mm256_set1_epi32(8));
    let split = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    // (total[n * 4 + lg]: rows 8 n + 2 lg and 8 n + 2 lg + 1, each over its four lanes t)
    let mut total = [_mm256_setzero_ps(); 32];
    for run in 0..ks / 2 {
        for qq in 0..2 {
            for lg in 0..4 {
                // (acc[j]: n = 4 qq + j)
                let mut acc = [_mm256_setzero_ps(); 4];
                for k in 2 * run..2 * run + 2 {
                    let d = w.data.as_ptr().add((rb * ks + k) * INT4_STEP_BYTES) as *const __m256i;
                    let x4 = &xv[k];
                    // (u32 64 qq + 16 lg on: lanes 8 lg .. 8 lg + 8, their words q = 2 qq and 2 qq + 1 interleaved)
                    let a = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(d.add(8 * qq + 2 * lg)), split);
                    let b = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(d.add(8 * qq + 2 * lg + 1)), split);
                    let words = [_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31)];
                    for (qm, &word) in words.iter().enumerate() {
                        for p4 in 0..4 {
                            let (j, jh) = ((4 * qm + p4) / 2, p4 % 2);
                            for h in 0..2 {
                                let c = _mm256_srlv_epi32(word, _mm256_set1_epi32((4 * p4 + 16 * h) as i32));
                                let size = _mm256_permutevar8x32_ps(mag, _mm256_and_si256(c, seven));
                                let sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(c, eight), 28));
                                let v = _mm256_xor_ps(size, sign);
                                acc[j] = _mm256_fmadd_ps(v, x4[2 * jh + h], acc[j]);
                            }
                        }
                    }
                }
                // the run's scale of each lane's row (8 n + 2 lg + i / 4)
                for (j, a) in acc.iter().enumerate() {
                    let n = 4 * qq + j;
                    let (r0, r1) = (rb * 64 + 8 * n + 2 * lg, rb * 64 + 8 * n + 2 * lg + 1);
                    let (s0, s1) = (w.scale(r0, 2 * run), w.scale(r1, 2 * run));
                    let sc = _mm256_setr_ps(s0, s0, s0, s0, s1, s1, s1, s1);
                    let i = n * 4 + lg;
                    total[i] = _mm256_fmadd_ps(*a, sc, total[i]);
                }
            }
        }
    }
    for n in 0..8 {
        for lg in 0..4 {
            let mut v = [0f32; 8];
            _mm256_storeu_ps(v.as_mut_ptr(), total[n * 4 + lg]);
            out[8 * n + 2 * lg] = (v[0] + v[1]) + (v[2] + v[3]);
            out[8 * n + 2 * lg + 1] = (v[4] + v[5]) + (v[6] + v[7]);
        }
    }
}

/// The columns' x of every step for `block_avx2`, for each lane of eight (t = i % 4) and each (jh, h) at 2 jh + h.
///
/// # Safety
/// AVX must be present; x holds 16 a step.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn x_vectors(x: &[f32], ks: usize) -> Vec<[std::arch::x86_64::__m256; 4]> {
    use std::arch::x86_64::*;
    (0..ks)
        .map(|k| {
            let xs = &x[16 * k..16 * k + 16];
            let xp = |jh: usize, h: usize| {
                _mm256_setr_ps(
                    xs[8 * jh + h],
                    xs[8 * jh + 2 + h],
                    xs[8 * jh + 4 + h],
                    xs[8 * jh + 6 + h],
                    xs[8 * jh + h],
                    xs[8 * jh + 2 + h],
                    xs[8 * jh + 4 + h],
                    xs[8 * jh + 6 + h],
                )
            };
            [xp(0, 0), xp(0, 1), xp(1, 0), xp(1, 1)]
        })
        .collect()
}

/// The top two bytes of each E2M1 code's fp32 value (the other two are 0), for NEON's table lookups.
#[cfg(target_arch = "aarch64")]
const E2M1_TOP: [[u8; 16]; 2] = {
    let mut t = [[0u8; 16]; 2];
    let mut c = 0;
    while c < 16 {
        let bits = E2M1_BITS[c];
        t[0][c] = (bits >> 24) as u8;
        t[1][c] = (bits >> 16) as u8;
        c += 1;
    }
    t
};

/// The E2M1 values' fp32 bits (E2M1's, as a constant expression).
#[cfg(target_arch = "aarch64")]
const E2M1_BITS: [u32; 16] = [
    0x0000_0000,
    0x3F00_0000,
    0x3F80_0000,
    0x3FC0_0000,
    0x4000_0000,
    0x4040_0000,
    0x4080_0000,
    0x40C0_0000,
    0x8000_0000,
    0xBF00_0000,
    0xBF80_0000,
    0xBFC0_0000,
    0xC000_0000,
    0xC040_0000,
    0xC080_0000,
    0xC0C0_0000,
];

/// `block_scalar` four lanes at a time on NEON: lanes 4 g .. 4 g + 3 (t = 0 .. 3, rows 8 n + g) of a step, their two words of a half (q = 2 qh and 2 qh + 1) split apart by one
/// de-interleaving load, each code's value by two table lookups (its float's top bytes) times the columns' x for those lanes (`xv`), summed over a run of two steps in four
/// accumulators (n = 4 qh .. 4 qh + 3) held in registers, then times the run's scale of each row; a row's four lanes added at the block's end. Arm's server and desktop cores
/// (Neoverse V2 in Grace, N2, the GB10's) run SVE2 at 128 bits, NEON's width, so NEON is the kernel there too.
///
/// # Safety
/// The slices are as `rows` checks, `xv` holds `cols / 16` steps' four vectors.
#[cfg(target_arch = "aarch64")]
unsafe fn block_neon(w: &Fp4View, xv: &[[std::arch::aarch64::float32x4_t; 4]], rb: usize, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let ks = w.cols / 16;
    let (t3, t2) = (vld1q_u8(E2M1_TOP[0].as_ptr()), vld1q_u8(E2M1_TOP[1].as_ptr()));
    let fifteen = vdupq_n_u32(15);
    // (a code in the low byte of each 32-bit lane: the value's top bytes looked up there, the lane's other bytes look up code 0's, which are 0)
    let value = |c: uint32x4_t| -> float32x4_t {
        let i = vreinterpretq_u8_u32(c);
        let hi = vshlq_n_u32::<24>(vreinterpretq_u32_u8(vqtbl1q_u8(t3, i)));
        let lo = vshlq_n_u32::<16>(vreinterpretq_u32_u8(vqtbl1q_u8(t2, i)));
        vreinterpretq_f32_u32(vorrq_u32(hi, lo))
    };
    let mut total = [vdupq_n_f32(0.0); 64];
    for run in 0..ks / 2 {
        for qh in 0..2 {
            for g in 0..8 {
                let mut acc = [vdupq_n_f32(0.0); 4];
                for k in 2 * run..2 * run + 2 {
                    let d = w.data.as_ptr().add((rb * ks + k) * INT4_STEP_BYTES + 8 * (4 * g + 32 * qh)) as *const u32;
                    let words = vld2q_u32(d);
                    let x4 = &xv[k];
                    for (qm, word) in [words.0, words.1].into_iter().enumerate() {
                        for p4 in 0..4 {
                            let (j, jh) = ((4 * qm + p4) / 2, p4 % 2);
                            for h in 0..2 {
                                let c = vandq_u32(vshlq_u32(word, vdupq_n_s32(-((4 * p4 + 16 * h) as i32))), fifteen);
                                acc[j] = vfmaq_f32(acc[j], value(c), x4[2 * jh + h]);
                            }
                        }
                    }
                }
                for (j, a) in acc.iter().enumerate() {
                    let r = 8 * (4 * qh + j) + g;
                    total[r] = vfmaq_n_f32(total[r], *a, w.scale(rb * 64 + r, 2 * run));
                }
            }
        }
    }
    for (o, t) in out.iter_mut().zip(&total) {
        let v = [vgetq_lane_f32::<0>(*t), vgetq_lane_f32::<1>(*t), vgetq_lane_f32::<2>(*t), vgetq_lane_f32::<3>(*t)];
        *o = (v[0] + v[1]) + (v[2] + v[3]);
    }
}

/// The columns' x of every step for `block_neon`: for each (jh, h) at 2 jh + h, lane t holds column 8 jh + 2 t + h.
///
/// # Safety
/// x holds 16 a step.
#[cfg(target_arch = "aarch64")]
unsafe fn x_vectors_neon(x: &[f32], ks: usize) -> Vec<[std::arch::aarch64::float32x4_t; 4]> {
    use std::arch::aarch64::*;
    (0..ks)
        .map(|k| {
            let xs = &x[16 * k..16 * k + 16];
            let xp = |jh: usize, h: usize| {
                let v = [xs[8 * jh + h], xs[8 * jh + 2 + h], xs[8 * jh + 4 + h], xs[8 * jh + 6 + h]];
                vld1q_f32(v.as_ptr())
            };
            [xp(0, 0), xp(0, 1), xp(1, 0), xp(1, 1)]
        })
        .collect()
}

/// An FP4 expert where the host tier holds it (Kimi-K3's, DeepSeek-V4's): its first matrix [2 inter, latent] (gate then up) and its second [latent, inter].
#[derive(Clone, Copy)]
pub struct Fp4Expert<'a> {
    pub up: Fp4View<'a>,
    pub down: Fp4View<'a>,
}

impl Fp4Expert<'_> {
    /// The expert's bytes in the host tier (both matrices' steps and scales): what a call reads of it.
    pub fn bytes(&self) -> usize {
        self.up.data.len() + self.up.blocks.len() + self.down.data.len() + self.down.blocks.len()
    }
}

/// A pair of the router's choices the host computes: its expert, its token's row of z, its weight.
pub struct Fp4Pair<'a> {
    pub expert: Fp4Expert<'a>,
    pub token: usize,
    pub weight: f32,
}

/// The activation between a pair's two products and where its weight goes, as the GPU's kernel of the layer computes them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// Kimi-K3's situ (moe.cu's MOE_SITU): the first product rounded to bf16, situ(gate, up) rounded to bf16, the second product's fp32 sum times the weight, as the
    /// GPU's weighted second product writes a pair's row (unrounded: the layer's sum rounds a token's pairs once).
    Situ { beta: f32, linear: f32 },
    /// DeepSeek-V4's release (kernels/dsv4.cu's v4_moe_act): bf16(weight silu(min(gate, lim)) clamp(up, -lim, lim)) of the first product as bf16, each block of `fp8`
    /// (the release's activations' block, `Sim::block`; 0: none) rounded to E4M3 at its power-of-two scale; the second product (fp32) is the pair's output, its weight already in it.
    Release { lim: f32, fp8: usize },
}

pub(crate) fn bf16(v: f32) -> f32 {
    f32::from_bits((((v.to_bits() as u64 + 0x7FFF + ((v.to_bits() >> 16) & 1) as u64) as u32) >> 16) << 16)
}

/// Cephes' expf and tanhf constants as the f32 they round to, by their bits (kernels/moe.cu's moe_exp and moe_tanh write the same bits): the exponent's bounds (where e^x
/// leaves the normal numbers), log2 e, ln 2 in two parts (high exact; ln 2 = high - low), the exp polynomial's and the tanh polynomial's coefficients from the highest power down,
/// and where tanh is 1.
const EXP_MAX: f32 = f32::from_bits(0x42b1_7218);
const EXP_MIN: f32 = f32::from_bits(0xc2ae_ac50);
const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b);
const LN2_HI: f32 = f32::from_bits(0x3f31_8000);
const LN2_LO: f32 = f32::from_bits(0x395e_8083);
const EXP_P: [u32; 6] = [0x3950_6967, 0x3ab7_43ce, 0x3c08_8908, 0x3d2a_a9c1, 0x3e2a_aaaa, 0x3f00_0000];
const TANH_MAX: f32 = f32::from_bits(0x4231_7218);
const TANH_P: [u32; 5] = [0xbbba_f0ea, 0x3ca9_134e, 0xbd5c_1e2d, 0x3e08_8393, 0xbeaa_aa99];

/// e^x as kernels/moe.cu's moe_exp computes it, to the bit: Cephes' expf (n = x log2 e rounded to an integer, x - n ln 2 in two parts by fused multiply-adds, a degree-6
/// polynomial by Horner's rule in fused multiply-adds, times 2^n in two exact halves), every step an IEEE operation rounded to nearest. Its relative error is about 1e-7, as the
/// CUDA library's expf (2 last places at most), which the release's activations are computed with and which the host cannot reproduce. Past `EXP_MAX`: infinite; below
/// `EXP_MIN` (under the least normal number): 0.
pub(crate) fn exp_one(x: f32) -> f32 {
    if x > EXP_MAX {
        return f32::INFINITY;
    }
    if x < EXP_MIN {
        return 0.0;
    }
    let n = (x * LOG2E).round_ties_even();
    let r = n.mul_add(LN2_LO, n.mul_add(-LN2_HI, x));
    let p = EXP_P[1..].iter().fold(f32::from_bits(EXP_P[0]), |p, &c| p.mul_add(r, f32::from_bits(c)));
    let y = p.mul_add(r * r, r) + 1.0;
    let n = n as i32;
    y * f32::from_bits(((n / 2 + 127) as u32) << 23) * f32::from_bits(((n - n / 2 + 127) as u32) << 23)
}

/// tanh(x) as kernels/moe.cu's moe_tanh computes it, to the bit: Cephes' tanhf (an odd polynomial below 0.625 in size, 1 - 2 / (e^2|x| + 1) by `exp_one` from there, 1 past
/// `TANH_MAX`), every step an IEEE operation rounded to nearest; its relative error is about 1e-7, as the CUDA library's tanhf.
pub(crate) fn tanh_one(x: f32) -> f32 {
    let z = x.abs();
    if z > TANH_MAX {
        return 1f32.copysign(x);
    }
    if z >= 0.625 {
        return (1.0 - 2.0 / (exp_one(z + z) + 1.0)).copysign(x);
    }
    let s = x * x;
    let p = TANH_P[1..].iter().fold(f32::from_bits(TANH_P[0]), |p, &c| p.mul_add(s, f32::from_bits(c)));
    (p * s).mul_add(x, x)
}

/// situ(a, b) = beta tanh(a / beta) sigmoid(a) x linear tanh(b / linear) in fp32, unrounded, as kernels/moe.cu's moe_situ computes it to the bit: its operations in that
/// order (the sigmoid a division), its tanh and exp the GPU's own (`tanh_one`, `exp_one`).
pub(crate) fn situ_f32(a: f32, b: f32, beta: f32, linear: f32) -> f32 {
    beta * tanh_one(a / beta) / (1.0 + exp_one(-a)) * linear * tanh_one(b / linear)
}

/// `situ_f32` rounded to bf16 (moe.cu's MOE_SITU).
fn situ(a: f32, b: f32, (beta, linear): (f32, f32)) -> f32 {
    bf16(situ_f32(a, b, beta, linear))
}

/// The release's weighted activation of a pair's gate and up (bf16 values; kernels/dsv4.cu's v4_moe_act, to the bit): bf16(w silu(min(g, lim)) clamp(u, -lim, lim)), its exp the
/// GPU's own (`exp_one`).
pub(crate) fn release(g: f32, u: f32, w: f32, lim: f32) -> f32 {
    let (g, u) = (g.min(lim), u.clamp(-lim, lim));
    bf16(w * (g / (1.0 + exp_one(-g)) * u))
}

/// kernel.py's power-of-two scale: 2^ceil(log2(amax / max)), from the f32 bits.
pub(crate) fn pow2_scale(amax: f32, inv_max: f32) -> f32 {
    let b = (amax * inv_max).to_bits();
    let e = ((b >> 23) & 0xFF) as i32 - 127 + ((b & 0x7F_FFFF) != 0) as i32;
    f32::from_bits(((e + 127) as u32) << 23)
}

/// v (at most 448 in size) rounded to E4M3, to nearest and ties to even.
pub fn e4m3_round(v: f32) -> f32 {
    let a = v.abs();
    let e = (((a.to_bits() >> 23) & 0xFF) as i32 - 127).max(-6);
    let q = f32::from_bits(((e - 3 + 127) as u32) << 23);
    ((a / q).round_ties_even() * q).copysign(v)
}

/// kernel.py's act_quant in place (FP8, blocks of `block`, power-of-two scales): each value rounded to E4M3 at its block's scale, back as bf16.
pub fn fp8_sim(x: &mut [f32], block: usize) {
    for b in x.chunks_mut(block) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-4);
        let s = pow2_scale(amax, 1.0 / 448.0);
        for v in b {
            *v = bf16(e4m3_round((*v / s).clamp(-448.0, 448.0)) * s);
        }
    }
}

/// v (at most 6 in size) rounded to E2M1, to nearest and ties to even.
pub fn e2m1_round(v: f32) -> f32 {
    let a = v.abs();
    let q = if a < 2.0 {
        0.5
    } else if a < 4.0 {
        1.0
    } else {
        2.0
    };
    ((a / q).round_ties_even() * q).copysign(v)
}

/// kernel.py's fp4_act_quant in place with power-of-two scales (E8M0): E2M1 in blocks of `block`, each at 2^ceil(log2(amax / 6)) (amax at least 6 2^-126, so
/// that the scale is a normal number's), back as bf16 values.
pub fn fp4_sim(x: &mut [f32], block: usize) {
    for b in x.chunks_mut(block) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(6.0 * f32::MIN_POSITIVE);
        let s = pow2_scale(amax, 1.0 / 6.0);
        for v in b {
            *v = bf16(e2m1_round((*v / s).clamp(-6.0, 6.0)) * s);
        }
    }
}

/// kernel.py's fp4_act_quant in place with E4M3 scales: E2M1 in blocks of `block`, each over the E4M3 nearest amax / 6 (amax at least 6 2^-9, so that the scale is
/// at least E4M3's least, 2^-9; at most 448, E4M3's largest, which a larger one saturates to), each value over it clamped to 6, back as bf16 values.
pub fn fp4_e4m3_sim(x: &mut [f32], block: usize) {
    for b in x.chunks_mut(block) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(6.0 / 512.0);
        let s = e4m3_round((amax / 6.0).min(448.0));
        for v in b {
            *v = bf16(e2m1_round((*v / s).clamp(-6.0, 6.0)) * s);
        }
    }
}

/// The release's simulated quantizations of its activations (kernels/dsv4.cu's `sim`, the compressed attention executor's `V4Dims::sim`), by the form of a release
/// whose quantization_config's FP8 blocks are of 128 or 32 (`Described::fp8_block`: its inference quantizes its activations in the same blocks). Every quantized
/// product's input to E4M3 in blocks of `block()` at power-of-two scales (act_quant), and the compressed attention's caches and indexer as that release keeps them:
/// `B128` (DeepSeek-V4's inference/model.py): the window's key and the compressed entries E4M3 in 64s on their channels before the rotary's, the indexer's queries and
/// keys E2M1 in 32s (`fp4_sim`) after a Hadamard rotation; `B32` (V4.1's): the window's key E4M3 in 32s and the entries E2M1 in 16s at E4M3 scales (`fp4_e4m3_sim`),
/// each over the whole row after its rotary, the indexer's queries and keys E2M1 in 32s unrotated, and the attention's output E4M3 in 32s before its grouped low
/// rank. `Off`: none (a check's arithmetic without them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Sim {
    Off = 0,
    B128 = 1,
    B32 = 2,
}

impl Sim {
    /// The form of a release whose FP8 blocks are `block` (none: of 128, the form's), simulated where `on`; a release of other blocks has none to simulate.
    pub fn of(block: Option<usize>, on: bool) -> Sim {
        match (on, block) {
            (true, None | Some(128)) => Sim::B128,
            (true, Some(32)) => Sim::B32,
            _ => Sim::Off,
        }
    }

    /// The block of the products' inputs' E4M3 (0: none).
    pub fn block(self) -> usize {
        match self {
            Sim::Off => 0,
            Sim::B128 => 128,
            Sim::B32 => 32,
        }
    }
}

/// The pairs' numbers by expert (an expert is the address of its first matrix's bytes), each expert's in the pairs' order, the experts in the order they first appear: the host reads each expert's bytes once a
/// call for all of its pairs.
pub fn by_expert(pairs: &[Fp4Pair]) -> Vec<Vec<usize>> {
    let mut at: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (p, pair) in pairs.iter().enumerate() {
        let g = *at.entry(pair.expert.up.data.as_ptr() as usize).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push(p);
    }
    groups
}

/// A raw pointer the crew's items write disjoint parts of.
#[derive(Clone, Copy)]
struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// `len` values from `at` on (a method: a closure that calls it holds the whole `Out`, which is Sync, and not its pointer alone).
    ///
    /// # Safety
    /// The caller writes a part of the buffer no other item writes, while it is live.
    unsafe fn part(self, at: usize, len: usize) -> &'static mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(at), len)
    }
}

/// out[p latent ..] = pair p's output with its weight (`act`), fp32 as the GPU's weighted second product keeps a pair's row: the second matrix times the activation of [gate | up], the first matrix times its token's row of z (bf16),
/// on `threads` threads (the crew of src/cpu_experts.rs; `pin`: its threads each kept to a core). An item of work is a block of 64 rows of an expert's matrix for every pair of
/// that expert (`by_expert`), so a call reads each expert's bytes from memory once whatever its pairs (the block stays in the core's cache between them); each pair's sums are
/// the ones it has alone, to the bit. `order`: the GPU's beside it (`gpu_order`), whose order and arithmetic each product's sums take (`rows_gpu`: a pair the GPU's to the
/// bit); None: the host's own (`rows`, by `kernel`).
#[allow(clippy::too_many_arguments)]
pub fn experts(kernel: Kernel, z: &[u16], pairs: &[Fp4Pair], out: &mut [f32], act: Act, threads: usize, pin: bool, order: Option<GpuOrder>) -> Result<()> {
    let product = |w: &Fp4View, x: &[f32], r0: usize, r1: usize, y: &mut [f32]| match order {
        Some(o) => rows_gpu(w, x, r0, r1, o, y),
        None => rows(kernel, w, x, r0, r1, y),
    };
    let Some(first) = pairs.first() else { return Ok(()) };
    let (two, latent) = (first.expert.up.rows, first.expert.up.cols);
    let inter = two / 2;
    for (p, pair) in pairs.iter().enumerate() {
        let e = pair.expert;
        if !e.up.is_valid()
            || !e.down.is_valid()
            || (e.up.rows, e.up.cols, e.down.rows, e.down.cols) != (two, latent, latent, inter)
            || inter % 64 != 0
            || (pair.token + 1) * latent > z.len()
        {
            return err(format!(
                "pair {p}: an expert of {} x {} and {} x {} for token {}, where {two} x {latent}, {latent} x {inter} and rows of z are wanted",
                e.up.rows, e.up.cols, e.down.rows, e.down.cols, pair.token
            ));
        }
    }
    if out.len() != pairs.len() * latent {
        return err(format!("{} values for the host's sums, where {} pairs of {latent} are wanted", out.len(), pairs.len()));
    }
    if let Act::Release { fp8: b @ 1.., .. } = act {
        if inter % b != 0 {
            return err(format!("experts of {inter} neurons, where the activation's blocks of {b} are rounded to E4M3"));
        }
    }
    let zf: Vec<Vec<f32>> =
        pairs.iter().map(|p| z[p.token * latent..(p.token + 1) * latent].iter().map(|&h| f32::from_bits((h as u32) << 16)).collect()).collect();
    let groups = by_expert(pairs);
    // the first products: an expert's rows in blocks of 64, each block for every pair of the expert
    let mut gu = vec![0f32; pairs.len() * two];
    let (gp, ub) = (Out(gu.as_mut_ptr()), two / 64);
    crate::cpu_experts::run(threads, pin, groups.len() * ub, &|item| {
        let (g, b) = (item / ub, item % ub);
        for &p in &groups[g] {
            // SAFETY: item (g, b) writes rows 64 b .. 64 b + 64 of the parts of gu of its expert's pairs alone, which are live for the call.
            let y = unsafe { gp.part(p * two + 64 * b, 64) };
            product(&pairs[p].expert.up, &zf[p], 64 * b, 64 * b + 64, y);
        }
    });
    let mut a = vec![0f32; pairs.len() * inter];
    for (p, h) in a.chunks_exact_mut(inter).enumerate() {
        let (g, u) = (&gu[p * two..p * two + inter], &gu[p * two + inter..(p + 1) * two]);
        match act {
            Act::Situ { beta, linear } => h.iter_mut().enumerate().for_each(|(i, v)| *v = situ(bf16(g[i]), bf16(u[i]), (beta, linear))),
            Act::Release { lim, fp8 } => {
                let w = pairs[p].weight;
                for (i, v) in h.iter_mut().enumerate() {
                    *v = release(bf16(g[i]), bf16(u[i]), w, lim);
                }
                if fp8 > 0 {
                    fp8_sim(h, fp8);
                }
            }
        }
    }
    // the second products, an expert's blocks for every pair of it again
    let (op, db) = (Out(out.as_mut_ptr()), latent / 64);
    crate::cpu_experts::run(threads, pin, groups.len() * db, &|item| {
        let (g, b) = (item / db, item % db);
        for &p in &groups[g] {
            // SAFETY: item (g, b) writes rows 64 b .. 64 b + 64 of the parts of out of its expert's pairs alone, which are live for the call.
            let y = unsafe { op.part(p * latent + 64 * b, 64) };
            product(&pairs[p].expert.down, &a[p * inter..(p + 1) * inter], 64 * b, 64 * b + 64, y);
            if let Act::Situ { .. } = act {
                let w = pairs[p].weight;
                y.iter_mut().for_each(|v| *v *= w);
            }
        }
    });
    Ok(())
}

/// The order a GPU's step products add a row's terms in, which the host replays for its pairs (`rows_gpu`) so that a pair it computes is the GPU's to the bit and a
/// reply does not turn on which pairs the host took: glyd-gpu's mma_moe_body as every call of the resident layer and of an expert cache's places takes it (its
/// variants load steps ahead or skip empty tiles; none changes a sum's order), K split over blocks by the layer's shape alone (moe_splits: `experts` the layer's,
/// `slots` the blocks the GPU holds at once, `fold::moe_slots`), each block's steps in eight runs (its warps), each run's steps one after another through the tensor
/// cores (`sums`), the runs added as warp_sums adds them and the blocks in order. Made only beside a GPU whose tensor cores' sums are one of `Sums`' (`gpu_order`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuOrder {
    pub experts: usize,
    pub slots: usize,
    pub sums: Sums,
}

/// How a GPU's tensor cores add the sixteen products of an mma.sync.m16n8k16 (bf16 inputs, fp32 accumulator) to the accumulator, as the rules measured so far:
/// a block of products at a time, each term aligned to the largest of the block's exponents (a product's the sum of its two factors' exponents, the accumulator's its
/// own), some bits kept below that exponent and those under them dropped toward zero, the terms added exactly, and the sum rounded to fp32 toward zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sums {
    /// Two blocks of eight, 24 bits kept: sm86's and sm89's (an A10: a probe of 2,560,000 random outputs, 2026-11-26; an L4: 2,560,000 sums by `mma_probe`,
    /// 2026-12-10; every one to the bit).
    Eights,
    /// One block of all sixteen, 25 bits kept: sm120's (an RTX PRO 4500 Blackwell, 2026-12-23: fitted on 400 sums of `mma_probe`'s, 51,200 to the bit).
    Sixteens,
}

impl Sums {
    pub const ALL: [Sums; 2] = [Sums::Eights, Sums::Sixteens];

    /// The products of a block, and the bits kept below the largest exponent.
    const fn rule(self) -> (usize, i32) {
        match self {
            Sums::Eights => (8, 24),
            Sums::Sixteens => (16, 25),
        }
    }

    /// The rule in words, for the checks' lines.
    pub fn words(self) -> &'static str {
        match self {
            Sums::Eights => "two blocks of eight products fused with the accumulator, 24 bits below the largest exponent, toward zero",
            Sums::Sixteens => "one block of sixteen products fused with the accumulator, 25 bits below the largest exponent, toward zero",
        }
    }

    /// The accumulator `c` after a step's sixteen products `p`: (the product, exact in fp32; its factors' exponents' sum), a zero one left out.
    #[inline]
    pub(crate) fn step(self, c: f32, p: &[(f32, i32); 16]) -> f32 {
        match self {
            Sums::Eights => block_sum::<24>(block_sum::<24>(c, &p[..8]), &p[8..]),
            Sums::Sixteens => block_sum::<25>(c, p),
        }
    }
}

impl GpuOrder {
    /// The blocks glyd-gpu's step products split a product's K over (moe_splits: by the layer's shape, `rows` an expert, and the slots alone).
    fn splits(&self, rows: usize, k: usize) -> usize {
        let units = (rows / 64 * self.experts).max(1);
        (self.slots / units).min(k / 256).max(1)
    }
}

/// A value's exponent as the tensor cores align it: a normal number's own, a subnormal's and zero's the least normal one's (-126).
fn exponent(v: f32) -> i32 {
    ((v.to_bits() >> 23) & 0xFF).max(1) as i32 - 127
}

/// 2^e, for e within f64's normal exponents.
fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// The sum of a block of products with the accumulator `c`, `KEPT` bits kept below the largest of their exponents (`Sums`). `p`: as `Sums::step`'s.
#[inline]
fn block_sum<const KEPT: i32>(c: f32, p: &[(f32, i32)]) -> f32 {
    let mut top = if c != 0.0 { exponent(c) } else { i32::MIN };
    for &(v, e) in p {
        if v != 0.0 {
            top = top.max(e);
        }
    }
    if top == i32::MIN {
        return 0.0;
    }
    // (each term's bits from 2^(top - KEPT) up, toward zero: `as` truncates; a zero term adds nothing)
    let s = pow2(KEPT - top);
    let mut sum = (c as f64 * s) as i64;
    for &(v, _) in p {
        sum += (v as f64 * s) as i64;
    }
    let (sign, mut m) = (if sum < 0 { -1.0 } else { 1.0 }, sum.unsigned_abs());
    let drop = (64 - m.leading_zeros() as i32 - 24).max(0);
    m = m >> drop << drop;
    (sign * m as f64 * pow2(top - KEPT)) as f32
}

/// Rows r0..r1 of W x (whole blocks of 64) as a GPU's step products make them (`GpuOrder`; x the input row's bf16 values): a block's weights decoded as `block_scalar`
/// reads them, each times its run's scale (exact), then for each row the blocks of K in order, each block's eight runs of steps through the tensor cores
/// (`Sums::step`), the runs added ((w0 + w4) + (w1 + w5)) + (w2 + w6)) + (w3 + w7), the blocks from 0 on (0 + the first, where K is split), and the bias's 0 added, as
/// mma_moe_body writes a row. One thread; 17 to 23 times slower than `rows`' SIMD sums on an L4 machine's 8 threads (`fp4bench`, 2026-12-10).
fn rows_gpu(w: &Fp4View, x: &[f32], r0: usize, r1: usize, order: GpuOrder, y: &mut [f32]) {
    assert!(r0 % 64 == 0 && r1 % 64 == 0 && r1 <= w.rows && x.len() >= w.cols && y.len() >= r1 - r0);
    let ks = w.cols / 16;
    let splits = order.splits(w.rows, w.cols);
    let xe: Vec<i32> = x[..w.cols].iter().map(|&v| exponent(v)).collect();
    // (a block's weights row after row: row r's step s at 16 (r ks + s))
    let mut wt = vec![0f32; 64 * ks * 16];
    for rb in r0 / 64..r1 / 64 {
        for k in 0..ks {
            let d = &w.data[(rb * ks + k) * INT4_STEP_BYTES..][..INT4_STEP_BYTES];
            for l in 0..32 {
                let (g, t) = (l / 4, l % 4);
                for q in 0..4 {
                    let at = 8 * (l + 32 * (q / 2)) + 4 * (q % 2);
                    let word = u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]);
                    for p4 in 0..4 {
                        let (n, jh) = ((4 * q + p4) / 2, (4 * q + p4) % 2);
                        for h in 0..2 {
                            wt[((8 * n + g) * ks + k) * 16 + 8 * jh + 2 * t + h] = E2M1[((word >> (4 * p4 + 16 * h)) & 15) as usize];
                        }
                    }
                }
            }
            for r in 0..64 {
                let sc = w.scale(rb * 64 + r, k);
                wt[(r * ks + k) * 16..][..16].iter_mut().for_each(|v| *v *= sc);
            }
        }
        for r in 0..64 {
            let row = &wt[r * ks * 16..(r + 1) * ks * 16];
            let mut a = 0f32;
            for z in 0..splits {
                let (k0, k1) = (z * ks / splits, (z + 1) * ks / splits);
                let per = (k1 - k0).div_ceil(8);
                let mut runs = [0f32; 8];
                for (c, acc) in runs.iter_mut().enumerate() {
                    let s0 = (k0 + c * per).min(k1);
                    for col in (16 * s0..16 * (s0 + per).min(k1)).step_by(16) {
                        let mut p = [(0f32, 0i32); 16];
                        for (j, t) in p.iter_mut().enumerate() {
                            let wv = row[col + j];
                            *t = (wv * x[col + j], exponent(wv) + xe[col + j]);
                        }
                        *acc = order.sums.step(*acc, &p);
                    }
                }
                let part = (((runs[0] + runs[4]) + (runs[1] + runs[5])) + (runs[2] + runs[6])) + (runs[3] + runs[7]);
                a = if splits == 1 { part } else { a + part };
            }
            y[rb * 64 + r - r0] = a + 0.0;
        }
    }
}

/// What `mma_probe` found: the sums compared, those apart from each of the host's rules (`Sums::ALL`) and the first of them, in words, and those a chain of fused
/// multiply-adds in the columns' order would have made otherwise (where the probe tells a rule from plain fp32 sums).
#[derive(Debug, Default)]
pub struct Probe {
    pub outputs: usize,
    pub apart: [usize; Sums::ALL.len()],
    pub fma_apart: usize,
    pub first: [Option<String>; Sums::ALL.len()],
}

impl Probe {
    /// The rule every sum is of; None: of none of them.
    pub fn sums(&self) -> Option<Sums> {
        (self.outputs > 0).then(|| Sums::ALL.into_iter().zip(self.apart).find(|r| r.1 == 0).map(|r| r.0)).flatten()
    }

    /// The rule fewest sums are apart from, those sums, and the first of them.
    pub fn nearest(&self) -> (Sums, usize, Option<&String>) {
        let i = (0..self.apart.len()).min_by_key(|&i| self.apart[i]).unwrap_or(0);
        (Sums::ALL[i], self.apart[i], self.first[i].as_ref())
    }
}

/// The tensor cores' sums of the GPU current on this thread against the host's rules (`Sums`): `tiles` warps' mma.sync.m16n8k16 of random
/// fragments (kernels/fold.cu fold_mma_probe, the step products' own mma16816), 128 sums a tile, read back and compared to the bit. The inputs (`seed`): bf16
/// activations of exponents -8 to 7, and weights as the experts' products take them (an E2M1 code at a power of two from 2^-12 to 2^-1) in even tiles and bf16 of
/// exponents -10 to 2 in odd ones, every tenth input zero; accumulators of 0, of the products' size, far under it, and near the negated sum (cancellations), so that
/// the alignment, the truncation and the rounding toward zero each show.
pub fn mma_probe(tiles: usize, seed: u64) -> Result<Probe> {
    use crate::dev::{here, sync_stream, Buf};
    use crate::ffi::Stream;
    use crate::{kt, launch};
    let mut s = seed | 1;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let bf = |b: u16| f32::from_bits((b as u32) << 16);
    // (a tile's A [16][16], B [16][8] (k, n) as bf16 words and C [16][8] as f32)
    let mut tiles_in: Vec<([[u16; 16]; 16], [[u16; 8]; 16], [[f32; 8]; 16])> = Vec::with_capacity(tiles);
    for tile in 0..tiles {
        let mut a = [[0u16; 16]; 16];
        let mut b = [[0u16; 8]; 16];
        let word = |lo: i32, span: u64, r: u64| -> u16 {
            if r % 10 == 0 {
                return 0;
            }
            let e = (lo + ((r >> 8) % span) as i32 + 127) as u16;
            (((r >> 4) & 1) as u16) << 15 | e << 7 | ((r >> 16) & 0x7F) as u16
        };
        for v in a.iter_mut().flatten() {
            *v = word(-8, 16, rnd());
        }
        for v in b.iter_mut().flatten() {
            let r = rnd();
            *v = if tile % 2 == 1 {
                word(-10, 13, r)
            } else if r % 10 == 0 {
                0
            } else {
                // (an E2M1 code's value, 0.5 to 6 of either sign, at 2^-12 to 2^-1: exact in bf16)
                let e2 = [0.5f32, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(r >> 8) as usize % 7] * pow2(-12 + ((r >> 16) % 12) as i32) as f32;
                (bf16(if (r >> 4) & 1 == 1 { -e2 } else { e2 }).to_bits() >> 16) as u16
            };
        }
        let mut c = [[0f32; 8]; 16];
        for (i, row) in c.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                let r = rnd();
                let sum: f64 = (0..16).map(|k| bf(a[i][k]) as f64 * bf(b[k][j]) as f64).sum();
                let mant = 1.0 + ((r >> 20) & 0x7F_FFFF) as f32 / (1u32 << 23) as f32;
                let sign = if (r >> 4) & 1 == 1 { -1.0 } else { 1.0 };
                *v = match r % 4 {
                    0 => 0.0,
                    1 => sign * mant * pow2((sum.abs().max(1e-30).log2().floor() as i32).clamp(-60, 60) + ((r >> 8) % 5) as i32 - 2) as f32,
                    2 => sign * mant * pow2((sum.abs().max(1e-30).log2().floor() as i32).clamp(-60, 60) - 12 - ((r >> 8) % 10) as i32) as f32,
                    _ => f32::from_bits((-sum as f32).to_bits() ^ ((r >> 8) & 0xF) as u32),
                };
            }
        }
        tiles_in.push((a, b, c));
    }
    // (lane l = 4 g + t of a tile: a's rows g and g + 8 at columns 2t, 2t + 1 and 2t + 8, 2t + 9; b's column g at rows 2t, 2t + 1 and 2t + 8, 2t + 9; c's rows g
    // and g + 8 at columns 2t and 2t + 1: the fragments mma.sync.m16n8k16 takes, a word two bf16, the first in its low half)
    let pair = |lo: u16, hi: u16| lo as u32 | (hi as u32) << 16;
    let (mut aw, mut bw, mut cw) = (Vec::with_capacity(tiles * 128), Vec::with_capacity(tiles * 64), Vec::with_capacity(tiles * 128));
    for (a, b, c) in &tiles_in {
        for l in 0..32 {
            let (g, t) = (l / 4, l % 4);
            aw.extend([
                pair(a[g][2 * t], a[g][2 * t + 1]),
                pair(a[g + 8][2 * t], a[g + 8][2 * t + 1]),
                pair(a[g][2 * t + 8], a[g][2 * t + 9]),
                pair(a[g + 8][2 * t + 8], a[g + 8][2 * t + 9]),
            ]);
            bw.extend([pair(b[2 * t][g], b[2 * t + 1][g]), pair(b[2 * t + 8][g], b[2 * t + 9][g])]);
            cw.extend([c[g][2 * t], c[g][2 * t + 1], c[g + 8][2 * t], c[g + 8][2 * t + 1]]);
        }
    }
    let (da, db, dc) = (Buf::new(aw.len() * 4)?, Buf::new(bw.len() * 4)?, Buf::new(cw.len() * 4)?);
    da.write(0, &aw)?;
    db.write(0, &bw)?;
    dc.write(0, &cw)?;
    // SAFETY: the buffers hold `tiles` tiles' fragments, as the kernel reads them; the context's legacy stream, waited for below.
    unsafe { launch!(here::<kt::fold_mma_probe>()?, [tiles.div_ceil(4) as u32, 1, 1], [128, 1, 1], Stream::DEFAULT; da.ptr, db.ptr, dc.ptr, tiles as i32)? };
    sync_stream(Stream::DEFAULT)?;
    let mut got = vec![0f32; cw.len()];
    dc.read(0, &mut got)?;
    let mut out = Probe::default();
    for (n, (a, b, c)) in tiles_in.iter().enumerate() {
        for l in 0..32 {
            let (g, t) = (l / 4, l % 4);
            for (q, (i, j)) in [(g, 2 * t), (g, 2 * t + 1), (g + 8, 2 * t), (g + 8, 2 * t + 1)].into_iter().enumerate() {
                let p: [(f32, i32); 16] = std::array::from_fn(|k| {
                    let (x, y) = (bf(a[i][k]), bf(b[k][j]));
                    (x * y, exponent(x) + exponent(y))
                });
                let fma = (0..16).fold(c[i][j], |v, k| bf(a[i][k]).mul_add(bf(b[k][j]), v));
                let gpu = got[(n * 32 + l) * 4 + q];
                out.outputs += 1;
                out.fma_apart += (fma.to_bits() != gpu.to_bits()) as usize;
                for (r, sums) in Sums::ALL.into_iter().enumerate() {
                    let want = sums.step(c[i][j], &p);
                    if want.to_bits() != gpu.to_bits() {
                        out.apart[r] += 1;
                        out.first[r].get_or_insert_with(|| {
                            format!("tile {n}, row {i}, column {j}: the GPU {gpu:e} ({:#010x}), the rule {want:e} ({:#010x})", gpu.to_bits(), want.to_bits())
                        });
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The tiles of the probe a process makes of each GPU before the host replays its order (`gpu_order`): 8,192 sums, a few milliseconds.
const PROBE_TILES: usize = 64;

/// Each GPU the process asked `gpu_order` of (its number in the driver's list) and its tensor cores' sums (None: none of the host's rules).
static PROBED: std::sync::Mutex<Vec<(i32, Option<Sums>)>> = std::sync::Mutex::new(Vec::new());

/// The order the GPU current on this thread adds a layer's expert products in (`GpuOrder`, the layer's `experts`), where its tensor cores' sums are one of `Sums`': a
/// probe of `PROBE_TILES` the first time the process asks of a GPU (`mma_probe`). Where they are not (a GPU class whose rule is another, or AMD's, whose mma is
/// fused multiply-adds; measured on an A10, an L4 and an RTX PRO 4500 Blackwell alone) or the probe fails: None, said once a GPU; the host then adds its products in its own order (`rows`), within a bf16
/// last place of the GPU's, and a reply in a mode where the host computes pairs (cpu, split, auto) can change from one run to the next.
pub fn gpu_order(experts: usize) -> Result<Option<GpuOrder>> {
    use crate::device::{Attr, CudaDevice, Device};
    // (a development build's GLYD_ENGINE_HOST_ORDER=own: the host's own order beside any GPU, as before it replayed the GPU's; for measuring the two)
    if crate::tune!("GLYD_ENGINE_HOST_ORDER").is_some_and(|v| v == "own") {
        return Ok(None);
    }
    let dev = CudaDevice::current_device()?;
    let known = PROBED.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|p| p.0 == dev).map(|p| p.1);
    let sums = match known {
        Some(s) => s,
        None => {
            let p = mma_probe(PROBE_TILES, 0x6c79_6467_5f70_7262);
            let sums = p.as_ref().ok().and_then(Probe::sums);
            if sums.is_none() {
                let cc = (CudaDevice::attribute(dev, Attr::CcMajor).unwrap_or(0), CudaDevice::attribute(dev, Attr::CcMinor).unwrap_or(0));
                let why = match &p {
                    Ok(p) => format!("{} of {} sums apart", p.nearest().1, p.outputs),
                    Err(e) => format!("the probe failed: {e}"),
                };
                eprintln!(
                    "glyd: GPU {dev} ({}, compute capability {}.{}): its tensor cores' sums are not the ones the host replays ({why}); the host adds the experts it computes in its own order, within a bf16 last place of the GPU's, and a reply where the host computes experts can change from one run to the next",
                    CudaDevice::name(dev).unwrap_or_default(),
                    cc.0,
                    cc.1
                );
            }
            PROBED.lock().unwrap_or_else(|e| e.into_inner()).push((dev, sums));
            sums
        }
    };
    sums.map(|sums| crate::fold::moe_slots().map(|slots| GpuOrder { experts, slots: slots as usize, sums })).transpose()
}

/// `mmacheck [--tiles 20000] [--seed S]` (development): the tensor cores' sums of GPU 0 against the host's rules (`mma_probe`, 128 sums a tile), as `gpu_order` asks
/// before the host replays a GPU's order: the sums apart, and those a plain chain of fused multiply-adds makes otherwise. An error where any is apart.
#[cfg(feature = "dev")]
pub fn mma_check(a: &crate::args::Args) -> Result<()> {
    let dev = crate::dev::Dev::new(0)?;
    let (tiles, seed) = (a.num("tiles", 20_000usize)?, a.num("seed", 0x2026_1210u64)?);
    let p = mma_probe(tiles, seed)?;
    let (rule, apart, first) = p.nearest();
    println!(
        "{} (sm_{}{}): the tensor cores' sums (mma.sync m16n8k16, bf16, fp32) against the nearest of the host's rules ({}): {} of {} sums apart; a chain of fused multiply-adds is apart at {} of them{}",
        dev.name,
        dev.cc.0,
        dev.cc.1,
        rule.words(),
        apart,
        p.outputs,
        p.fma_apart,
        first.map_or(String::new(), |f| format!("; the first: {f}"))
    );
    if apart > 0 {
        return err(format!("{apart} of {} of the tensor cores' sums are not the host's rule's", p.outputs));
    }
    Ok(())
}

/// `actcheck` (development): the activations the expert cache's host computes beside the GPU, each as the GPU's kernel computes it and as the host does (`experts`), on the same bf16
/// inputs: Kimi-K3's situ (kernels/moe.cu's moe_act) and the release's weighted SiLU of DeepSeek-V4 (kernels/dsv4.cu's v4_moe_act, a weight of one, no E4M3 step). The inputs: every
/// gate bf16 holds from -64 to 64 against ups of each size, and every such up against gates of each size; the outputs (bf16) that differ, the most last places apart, and the first.
#[cfg(feature = "dev")]
pub fn act_check(_a: &crate::args::Args) -> Result<()> {
    use crate::dev::Buf;
    let dev = crate::dev::Dev::new(0)?;
    let k = crate::moe::MoeKern::load(&dev)?;
    let release_k: crate::kt::v4_moe_act = dev.typed()?;
    let s = dev.stream;
    let f = |b: u16| f32::from_bits((b as u32) << 16);
    // (every bf16 of size at most 64, both signs; a spread of the other input)
    let all: Vec<u16> = (0..=u16::MAX).filter(|&b| f(b).is_finite() && f(b).abs() <= 64.0).collect();
    let spread: Vec<u16> =
        [-40.0f32, -17.0, -3.0, -0.75, -0.0625, 0.0078125, 0.5, 1.0, 2.5, 6.0, 23.0, 50.0].iter().map(|&v| (bf16(v).to_bits() >> 16) as u16).collect();
    let mut pairs: Vec<(u16, u16)> = all.iter().flat_map(|&g| spread.iter().map(move |&u| (g, u))).collect();
    pairs.extend(all.iter().flat_map(|&u| spread.iter().map(move |&g| (g, u))));
    const I: usize = 1024;
    let rows = pairs.len().div_ceil(I);
    pairs.resize(rows * I, (0, 0));
    let mut gu = vec![0u16; rows * 2 * I];
    for (n, &(g, u)) in pairs.iter().enumerate() {
        (gu[n / I * 2 * I + n % I], gu[n / I * 2 * I + I + n % I]) = (g, u);
    }
    let (din, dout) = (Buf::new(gu.len() * 2)?, Buf::new(rows * I * 2)?);
    din.write(0, &gu)?;
    let ord = |b: u16| if b & 0x8000 != 0 { -((b & 0x7fff) as i32) } else { b as i32 };
    let mut out = vec![0u16; rows * I];
    for name in ["situ", "the release's SiLU"] {
        // SAFETY: the buffers hold `rows` rows of [2 I] and [I] bf16; the stream is the Dev's.
        unsafe {
            if name == "situ" {
                k.act(s, din.ptr, dout.ptr, rows, I, &crate::moe::Act::Situ { beta: 4.0, linear: 25.0 })?;
            } else {
                crate::launch!(release_k, [rows as u32, (I / 512) as u32, 1], [128, 1, 1], s; din.ptr, dout.ptr, 0u64, 0u64, 0i32, I as i32, f32::INFINITY, 0i32)?;
            }
        }
        dev.sync()?;
        dout.read(0, &mut out)?;
        let (mut differ, mut most, mut first) = (0usize, 0u32, None);
        for (n, &(g, u)) in pairs.iter().enumerate() {
            let host = if name == "situ" { situ(f(g), f(u), (4.0, 25.0)) } else { release(f(g), f(u), 1.0, f32::INFINITY) };
            let h = (host.to_bits() >> 16) as u16;
            let d = (ord(h) - ord(out[n])).unsigned_abs();
            if d > 0 {
                differ += 1;
                most = most.max(d);
                first.get_or_insert((f(g), f(u), f(out[n]), host));
            }
        }
        println!(
            "{name}: {} inputs, the GPU's kernel against the host's: {differ} outputs differ, the most {most} last places apart{}",
            pairs.len(),
            first.map_or(String::new(), |(g, u, a, b)| format!("; the first: gate {g:e}, up {u:e}: the GPU {a:e}, the host {b:e}"))
        );
    }
    Ok(())
}

/// `fp4bench [--pairs 1,3,16] [--threads 8,32,64,0] [--pin] [--reps 20]` (development): Kimi-K3-sized experts (6144 x 3584 and 3584 x 3072, the packed-scale
/// layout, random) through `experts` on this computer: each call's time for each number of pairs and of threads, the median of `reps` calls one after another
/// (0 threads: all of them), in the host's own order (`rows`) and in a GPU's (`rows_gpu`: Kimi-K3's 896 experts beside a GPU of 58 slots, an L4's; the median of
/// at most 3 calls).
#[cfg(feature = "dev")]
pub fn bench(a: &crate::args::Args) -> Result<()> {
    let list = |k: &str, d: &str| -> Result<Vec<usize>> {
        a.flag(k).unwrap_or(d).split(',').map(|x| x.trim().parse::<usize>().map_err(|_| crate::ffi::Error(format!("--{k} {x}: not a number")))).collect()
    };
    let (pairs_l, threads_l, reps, pin) = (list("pairs", "1,3,16")?, list("threads", "8,32,64,0")?, a.num("reps", 20usize)?, a.has("pin"));
    let (latent, inter) = (3584, 3072);
    let most = pairs_l.iter().copied().max().unwrap_or(1);
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut pack = |rows: usize, cols: usize| {
        let q: Vec<u8> = (0..rows * cols / 2).map(|_| rnd() as u8).collect();
        let e: Vec<u8> = (0..rows * cols / 32).map(|_| 120 + (rnd() % 4) as u8).collect();
        glyd_gpu::pack::pack_fp4r_checked(&q, &e, rows, cols).ok_or_else(|| crate::ffi::Error("a pack".into()))
    };
    let ups: Vec<_> = (0..most).map(|_| pack(2 * inter, latent)).collect::<Result<_>>()?;
    let downs: Vec<_> = (0..most).map(|_| pack(latent, inter)).collect::<Result<_>>()?;
    fn view(p: &glyd_gpu::pack::Tiered, r: usize, c: usize) -> Fp4View<'_> {
        Fp4View { data: &p.data, blocks: &p.blocks, rows: r, cols: c, packed: true }
    }
    let z: Vec<u16> = (0..latent).map(|i| (bf16(((i * 13 % 29) as f32 - 14.0) / 64.0).to_bits() >> 16) as u16).collect();
    let kernel = crate::cpu_experts::checked_kernel();
    let bytes = ups[0].data.len() + ups[0].blocks.len() + downs[0].data.len() + downs[0].blocks.len();
    println!("{:?} kernel, {} threads here, an expert {:.1} MB", kernel, std::thread::available_parallelism().map_or(1, |n| n.get()), bytes as f64 / 1e6);
    for &t in &threads_l {
        for &np in &pairs_l {
            let pairs: Vec<Fp4Pair> = (0..np)
                .map(|i| Fp4Pair { expert: Fp4Expert { up: view(&ups[i], 2 * inter, latent), down: view(&downs[i], latent, inter) }, token: 0, weight: 0.1 })
                .collect();
            let mut out = vec![0f32; np * latent];
            let mut median = |n: usize, order: Option<GpuOrder>| -> Result<f64> {
                let mut us: Vec<f64> = (0..n.max(1))
                    .map(|_| {
                        let t0 = std::time::Instant::now();
                        experts(kernel, &z, &pairs, &mut out, Act::Situ { beta: 4.0, linear: 25.0 }, t, pin, order).map(|_| t0.elapsed().as_secs_f64() * 1e6)
                    })
                    .collect::<Result<_>>()?;
                us.sort_by(f64::total_cmp);
                Ok(us[us.len() / 2])
            };
            let (m, g) = (median(reps, None)?, median(reps.min(3), Some(GpuOrder { experts: 896, slots: 58, sums: Sums::Eights }))?);
            println!(
                "threads {t:>3} pin {pin}: {np:>2} pairs {m:>8.0} us a call ({:.0} us a pair, {:.1} GB/s); in a GPU's order {g:>9.0} us ({:.0} us a pair, {:.1}x)",
                m / np as f64,
                (bytes * np) as f64 / m / 1e3,
                g / np as f64,
                g / m
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_pack(rows: usize, cols: usize, packed: bool, seed: u64) -> glyd_gpu::pack::Tiered {
        let mut s = seed;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let q: Vec<u8> = (0..rows * cols / 2).map(|_| rnd() as u8).collect();
        // (scales within 4 of each row's smallest where packed, else anywhere from 100 to 127)
        let e: Vec<u8> = (0..rows * cols / 32).map(|_| if packed { 120 + (rnd() % 4) as u8 } else { 100 + (rnd() % 28) as u8 }).collect();
        if packed { glyd_gpu::pack::pack_fp4r_checked(&q, &e, rows, cols) } else { glyd_gpu::pack::pack_fp4_checked(&q, &e, rows, cols) }.expect("a pack")
    }

    /// Each kernel's rows of W x are the dense product of the pack as the GPU decodes it (`unpack_fp4`), within fp32 rounding, in both layouts.
    #[test]
    fn rows_are_the_decoded_matrix_times_x() {
        let (nr, nc) = (192, 128);
        for packed in [true, false] {
            let p = random_pack(nr, nc, packed, 0x1234_5678_9abc_def1 + packed as u64);
            let mut dense = vec![0u16; nr * nc];
            assert!(glyd_gpu::pack::unpack_fp4(&p, &mut dense));
            let x: Vec<f32> = (0..nc).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
            let want: Vec<f64> = (0..nr).map(|r| (0..nc).map(|c| f32::from_bits((dense[r * nc + c] as u32) << 16) as f64 * x[c] as f64).sum()).collect();
            let v = Fp4View { data: &p.data, blocks: &p.blocks, rows: nr, cols: nc, packed };
            assert!(v.is_valid());
            for k in Kernel::ALL.into_iter().filter(|k| k.runs_here()) {
                let mut y = vec![0f32; 128];
                rows(k, &v, &x, 64, 192, &mut y);
                for (i, &got) in y.iter().enumerate() {
                    let w = want[64 + i];
                    assert!((got as f64 - w).abs() <= 1e-5 * w.abs().max(1.0), "{k:?} packed {packed} row {}: {got} against {w}", 64 + i);
                }
            }
        }
    }

    /// `Sums::Eights` makes an A10's tensor cores' outputs to the bit: 24 outputs of mma.sync.m16n8k16 (bf16, fp32) read
    /// back from an A10 (a probe of 2026-11-26), each one that a chain of fused multiply-adds in the columns' order does not make.
    #[test]
    fn an_a10s_tensor_core_sums_are_two_blocks_of_eight() {
        const A10: [([u16; 16], [u16; 16], u32, u32); 24] = [
            (
                [0xbfb5, 0x4060, 0x3f8f, 0x40ec, 0xbfe9, 0x3e0e, 0xc05c, 0x0000, 0x4093, 0xbf69, 0xc0b6, 0x3e69, 0x3ec6, 0xc0bb, 0x3e54, 0x0000],
                [0x3da1, 0xbc10, 0xbe80, 0xbe3a, 0xbeba, 0x3c0e, 0x3dd1, 0xbc47, 0xbc3b, 0x3d44, 0xbc70, 0x3de1, 0xbe2e, 0xbefc, 0xbc77, 0x8000],
                0x3c8e5516,
                0x3fb1a885,
            ),
            (
                [0xbfb5, 0x4060, 0x3f8f, 0x40ec, 0xbfe9, 0x3e0e, 0xc05c, 0x0000, 0x4093, 0xbf69, 0xc0b6, 0x3e69, 0x3ec6, 0xc0bb, 0x3e54, 0x0000],
                [0x3c18, 0xbca3, 0x8000, 0x3bea, 0xbe30, 0x3c3d, 0xbe43, 0x3e9b, 0x3eb5, 0x0000, 0xbcdd, 0x3e7f, 0xbd48, 0x3e16, 0xbc1d, 0x3e68],
                0x00000000,
                0x3ff2b501,
            ),
            (
                [0xbfb5, 0x4060, 0x3f8f, 0x40ec, 0xbfe9, 0x3e0e, 0xc05c, 0x0000, 0x4093, 0xbf69, 0xc0b6, 0x3e69, 0x3ec6, 0xc0bb, 0x3e54, 0x0000],
                [0xbd77, 0x3d76, 0xbbb0, 0xbc7d, 0x8000, 0xbec4, 0xbc77, 0x3ef6, 0x0000, 0x0000, 0xbe77, 0xbb8a, 0xbbef, 0x0000, 0x3ec0, 0x3e0e],
                0x00000000,
                0x3fcf5e9c,
            ),
            (
                [0xbfb5, 0x4060, 0x3f8f, 0x40ec, 0xbfe9, 0x3e0e, 0xc05c, 0x0000, 0x4093, 0xbf69, 0xc0b6, 0x3e69, 0x3ec6, 0xc0bb, 0x3e54, 0x0000],
                [0x3ebb, 0x3e96, 0xbe6e, 0x3e69, 0xbd67, 0xbe6b, 0x3e72, 0x3e36, 0xbd4c, 0xbcdb, 0x3b8d, 0xbece, 0x3da0, 0xbd1b, 0xbdc5, 0x3bc0],
                0xbdae74a4,
                0x3f817c01,
            ),
            (
                [0x8000, 0xbe57, 0x3f43, 0x404f, 0xbebd, 0xbe7a, 0x8000, 0xc087, 0xc00a, 0xc074, 0xbe4a, 0xbea9, 0x3f96, 0x3eed, 0x3f43, 0xbec6],
                [0x3da1, 0xbc10, 0xbe80, 0xbe3a, 0xbeba, 0x3c0e, 0x3dd1, 0xbc47, 0xbc3b, 0x3d44, 0xbc70, 0x3de1, 0xbe2e, 0xbefc, 0xbc77, 0x8000],
                0x39b25440,
                0xbf9c6f5a,
            ),
            (
                [0x8000, 0xbe57, 0x3f43, 0x404f, 0xbebd, 0xbe7a, 0x8000, 0xc087, 0xc00a, 0xc074, 0xbe4a, 0xbea9, 0x3f96, 0x3eed, 0x3f43, 0xbec6],
                [0x3ebb, 0x3e96, 0xbe6e, 0x3e69, 0xbd67, 0xbe6b, 0x3e72, 0x3e36, 0xbd4c, 0xbcdb, 0x3b8d, 0xbece, 0x3da0, 0xbd1b, 0xbdc5, 0x3bc0],
                0x3d03ed17,
                0x3e491d40,
            ),
            (
                [0x3e2e, 0x3e3b, 0x4081, 0x0000, 0xbfa6, 0xbffc, 0xbfcd, 0xbf93, 0xbe07, 0x400e, 0x3fee, 0xbfa9, 0x3e34, 0x40cd, 0x3ff8, 0x3f8f],
                [0x3e3a, 0x3c83, 0x3e3e, 0x3e3d, 0xbd03, 0x0000, 0xbcbf, 0x3e88, 0x3e03, 0xbe0e, 0xbc5d, 0xbc06, 0x3d20, 0x8000, 0xbe62, 0x3e5c],
                0x3ec3a51b,
                0x3ed6119e,
            ),
            (
                [0x40e9, 0xbe16, 0x8000, 0xbf12, 0xc09c, 0xbe3a, 0x3f76, 0x3ff4, 0x3e1c, 0x3f40, 0x8000, 0xc03d, 0x3f87, 0xc0cf, 0x0000, 0x3fdb],
                [0x3cf8, 0xbd57, 0xbe70, 0x3d1c, 0xbdbc, 0x3c81, 0xbef6, 0xbda0, 0x3c9e, 0xbdac, 0x3df6, 0x3deb, 0x3ce7, 0x3d56, 0xbcbe, 0x3c98],
                0x3c5ed128,
                0xbf1f1227,
            ),
            (
                [0x40e9, 0xbe16, 0x8000, 0xbf12, 0xc09c, 0xbe3a, 0x3f76, 0x3ff4, 0x3e1c, 0x3f40, 0x8000, 0xc03d, 0x3f87, 0xc0cf, 0x0000, 0x3fdb],
                [0x3e3a, 0x3c83, 0x3e3e, 0x3e3d, 0xbd03, 0x0000, 0xbcbf, 0x3e88, 0x3e03, 0xbe0e, 0xbc5d, 0xbc06, 0x3d20, 0x8000, 0xbe62, 0x3e5c],
                0xbd24d94c,
                0x400a6e8d,
            ),
            (
                [0x40e9, 0xbe16, 0x8000, 0xbf12, 0xc09c, 0xbe3a, 0x3f76, 0x3ff4, 0x3e1c, 0x3f40, 0x8000, 0xc03d, 0x3f87, 0xc0cf, 0x0000, 0x3fdb],
                [0x3ebb, 0x3e96, 0xbe6e, 0x3e69, 0xbd67, 0xbe6b, 0x3e72, 0x3e36, 0xbd4c, 0xbcdb, 0x3b8d, 0xbece, 0x3da0, 0xbd1b, 0xbdc5, 0x3bc0],
                0xbd6bb722,
                0x4099e695,
            ),
            (
                [0x40e9, 0xbe16, 0x8000, 0xbf12, 0xc09c, 0xbe3a, 0x3f76, 0x3ff4, 0x3e1c, 0x3f40, 0x8000, 0xc03d, 0x3f87, 0xc0cf, 0x0000, 0x3fdb],
                [0x3c4d, 0xbb83, 0x8000, 0x3edd, 0x3e9f, 0x3dc6, 0x8000, 0x3c12, 0x3d5a, 0x3eae, 0x3ce1, 0xbb81, 0xbdb9, 0xbdb7, 0x3e04, 0xbe59],
                0x00000000,
                0xbfa3184b,
            ),
            (
                [0xbf3d, 0xc064, 0x3fee, 0x40f6, 0x3e59, 0x3faa, 0xbfc4, 0xbe92, 0xbe54, 0xc03e, 0xbe8a, 0xc00f, 0x3e67, 0xbe07, 0xbfa5, 0xbee8],
                [0x3cf8, 0xbd57, 0xbe70, 0x3d1c, 0xbdbc, 0x3c81, 0xbef6, 0xbda0, 0x3c9e, 0xbdac, 0x3df6, 0x3deb, 0x3ce7, 0x3d56, 0xbcbe, 0x3c98],
                0x3c2a2366,
                0x3f44de77,
            ),
            (
                [0xbf3d, 0xc064, 0x3fee, 0x40f6, 0x3e59, 0x3faa, 0xbfc4, 0xbe92, 0xbe54, 0xc03e, 0xbe8a, 0xc00f, 0x3e67, 0xbe07, 0xbfa5, 0xbee8],
                [0x3ebb, 0x3e96, 0xbe6e, 0x3e69, 0xbd67, 0xbe6b, 0x3e72, 0x3e36, 0xbd4c, 0xbcdb, 0x3b8d, 0xbece, 0x3da0, 0xbd1b, 0xbdc5, 0x3bc0],
                0xbd7226b3,
                0x3eb18716,
            ),
            (
                [0x0000, 0xc035, 0x40b2, 0xbe2d, 0xc079, 0xbeba, 0xbed2, 0x3f17, 0xbeff, 0x3e10, 0xbea0, 0xc0d6, 0x0000, 0xbf20, 0x408a, 0x3e8b],
                [0x3da1, 0xbc10, 0xbe80, 0xbe3a, 0xbeba, 0x3c0e, 0x3dd1, 0xbc47, 0xbc3b, 0x3d44, 0xbc70, 0x3de1, 0xbe2e, 0xbefc, 0xbc77, 0x8000],
                0xbc1587d8,
                0xbeea8c62,
            ),
            (
                [0x0000, 0xc035, 0x40b2, 0xbe2d, 0xc079, 0xbeba, 0xbed2, 0x3f17, 0xbeff, 0x3e10, 0xbea0, 0xc0d6, 0x0000, 0xbf20, 0x408a, 0x3e8b],
                [0x3e3a, 0x3c83, 0x3e3e, 0x3e3d, 0xbd03, 0x0000, 0xbcbf, 0x3e88, 0x3e03, 0xbe0e, 0xbc5d, 0xbc06, 0x3d20, 0x8000, 0xbe62, 0x3e5c],
                0x3c4a87b6,
                0x3eae938c,
            ),
            (
                [0x0000, 0xc035, 0x40b2, 0xbe2d, 0xc079, 0xbeba, 0xbed2, 0x3f17, 0xbeff, 0x3e10, 0xbea0, 0xc0d6, 0x0000, 0xbf20, 0x408a, 0x3e8b],
                [0x3ebb, 0x3e96, 0xbe6e, 0x3e69, 0xbd67, 0xbe6b, 0x3e72, 0x3e36, 0xbd4c, 0xbcdb, 0x3b8d, 0xbece, 0x3da0, 0xbd1b, 0xbdc5, 0x3bc0],
                0x3c451438,
                0x3ef7a3c4,
            ),
            (
                [0x3fde, 0xbf77, 0xc0f3, 0x0000, 0x0000, 0x3ff9, 0xbfd9, 0x3fba, 0xc0a1, 0x3f72, 0xbefd, 0xc05b, 0x3fcc, 0x3f37, 0x3fac, 0x3e16],
                [0x3da1, 0xbc10, 0xbe80, 0xbe3a, 0xbeba, 0x3c0e, 0x3dd1, 0xbc47, 0xbc3b, 0x3d44, 0xbc70, 0x3de1, 0xbe2e, 0xbefc, 0xbc77, 0x8000],
                0x3dcaa198,
                0x3f879c49,
            ),
            (
                [0x3fde, 0xbf77, 0xc0f3, 0x0000, 0x0000, 0x3ff9, 0xbfd9, 0x3fba, 0xc0a1, 0x3f72, 0xbefd, 0xc05b, 0x3fcc, 0x3f37, 0x3fac, 0x3e16],
                [0x3ebb, 0x3e96, 0xbe6e, 0x3e69, 0xbd67, 0xbe6b, 0x3e72, 0x3e36, 0xbd4c, 0xbcdb, 0x3b8d, 0xbece, 0x3da0, 0xbd1b, 0xbdc5, 0x3bc0],
                0x3e413e35,
                0x405237bc,
            ),
            (
                [0x0000, 0x3fdc, 0xbf98, 0x0000, 0x3f2c, 0xbf26, 0xbed2, 0x3fc6, 0x3f99, 0x40b8, 0xbe20, 0x3e4c, 0x8000, 0x4089, 0x3fd0, 0x40cc],
                [0x3e3a, 0x3c83, 0x3e3e, 0x3e3d, 0xbd03, 0x0000, 0xbcbf, 0x3e88, 0x3e03, 0xbe0e, 0xbc5d, 0xbc06, 0x3d20, 0x8000, 0xbe62, 0x3e5c],
                0xbe5ee576,
                0x3eb5fe65,
            ),
            (
                [0x0000, 0x3fdc, 0xbf98, 0x0000, 0x3f2c, 0xbf26, 0xbed2, 0x3fc6, 0x3f99, 0x40b8, 0xbe20, 0x3e4c, 0x8000, 0x4089, 0x3fd0, 0x40cc],
                [0x3c4d, 0xbb83, 0x8000, 0x3edd, 0x3e9f, 0x3dc6, 0x8000, 0x3c12, 0x3d5a, 0x3eae, 0x3ce1, 0xbb81, 0xbdb9, 0xbdb7, 0x3e04, 0xbe59],
                0x00000000,
                0x3f24382a,
            ),
            (
                [0xc0d4, 0xc016, 0xbeae, 0x3fa7, 0x406e, 0x0000, 0x8000, 0xbe3e, 0xbff0, 0xbf07, 0xbfac, 0xc0a6, 0x3f47, 0xc090, 0x4091, 0x3fbc],
                [0x3da1, 0xbc10, 0xbe80, 0xbe3a, 0xbeba, 0x3c0e, 0x3dd1, 0xbc47, 0xbc3b, 0x3d44, 0xbc70, 0x3de1, 0xbe2e, 0xbefc, 0xbc77, 0x8000],
                0xbcc0f5d8,
                0xbf10699c,
            ),
            (
                [0xc0d4, 0xc016, 0xbeae, 0x3fa7, 0x406e, 0x0000, 0x8000, 0xbe3e, 0xbff0, 0xbf07, 0xbfac, 0xc0a6, 0x3f47, 0xc090, 0x4091, 0x3fbc],
                [0x3cf8, 0xbd57, 0xbe70, 0x3d1c, 0xbdbc, 0x3c81, 0xbef6, 0xbda0, 0x3c9e, 0xbdac, 0x3df6, 0x3deb, 0x3ce7, 0x3d56, 0xbcbe, 0x3c98],
                0xbf25844b,
                0xbffb07e1,
            ),
            (
                [0xc0d4, 0xc016, 0xbeae, 0x3fa7, 0x406e, 0x0000, 0x8000, 0xbe3e, 0xbff0, 0xbf07, 0xbfac, 0xc0a6, 0x3f47, 0xc090, 0x4091, 0x3fbc],
                [0xbd77, 0x3d76, 0xbbb0, 0xbc7d, 0x8000, 0xbec4, 0xbc77, 0x3ef6, 0x0000, 0x0000, 0xbe77, 0xbb8a, 0xbbef, 0x0000, 0x3ec0, 0x3e0e],
                0x00000000,
                0x40193efd,
            ),
            (
                [0xc0d4, 0xc016, 0xbeae, 0x3fa7, 0x406e, 0x0000, 0x8000, 0xbe3e, 0xbff0, 0xbf07, 0xbfac, 0xc0a6, 0x3f47, 0xc090, 0x4091, 0x3fbc],
                [0x3e3a, 0x3c83, 0x3e3e, 0x3e3d, 0xbd03, 0x0000, 0xbcbf, 0x3e88, 0x3e03, 0xbe0e, 0xbc5d, 0xbc06, 0x3d20, 0x8000, 0xbe62, 0x3e5c],
                0xbbd115c0,
                0xbfffbf85,
            ),
        ];
        recorded(&A10, Sums::Eights);
    }

    /// A tile's outputs as a GPU made them, each a row of A, a column of B (bf16), the accumulator, and the output: `sums` makes every one to the bit, another rule
    /// not all of them, and a chain of fused multiply-adds in the columns' order none.
    fn recorded(outputs: &[([u16; 16], [u16; 16], u32, u32)], sums: Sums) {
        let f = |b: u16| f32::from_bits((b as u32) << 16);
        let mut apart = [0usize; Sums::ALL.len()];
        for (i, (a, b, c, d)) in outputs.iter().enumerate() {
            let p: [(f32, i32); 16] = std::array::from_fn(|k| (f(a[k]) * f(b[k]), exponent(f(a[k])) + exponent(f(b[k]))));
            for (n, s) in apart.iter_mut().zip(Sums::ALL) {
                *n += (s.step(f32::from_bits(*c), &p).to_bits() != *d) as usize;
            }
            let fma = (0..16).fold(f32::from_bits(*c), |v, k| f(a[k]).mul_add(f(b[k]), v));
            assert_ne!(fma.to_bits(), *d, "output {i}");
        }
        for (n, s) in apart.into_iter().zip(Sums::ALL) {
            assert_eq!(n == 0, s == sums, "{s:?}: {n} of {} outputs apart", outputs.len());
        }
    }

    /// `Sums::Sixteens` makes a Blackwell GPU's: 16 outputs read back from an RTX PRO 4500 Blackwell (`mma_probe`'s, 2026-12-23).
    #[test]
    fn a_blackwells_tensor_core_sums_are_one_block_of_sixteen() {
        const PRO_4500: [([u16; 16], [u16; 16], u32, u32); 16] = [
            (
                [0x3fed, 0xbc9c, 0xbf4f, 0xbdf7, 0xc25e, 0x424b, 0xbfd7, 0x3cee, 0x3f38, 0x4362, 0xbbe9, 0xc2e5, 0x3bca, 0x42c1, 0xbf4b, 0xc251],
                [0xbaa3, 0x3ad5, 0x3f16, 0x3be3, 0x3a99, 0xbe59, 0xbd16, 0xbb5e, 0x0000, 0x3dfd, 0x3b2a, 0x3db7, 0xbdda, 0x3c1f, 0xc06c, 0xbca6],
                0x00000000,
                0x4135f173,
            ),
            (
                [0xbd9a, 0xc366, 0x0000, 0x400b, 0x0000, 0xc0d6, 0x3bae, 0x432e, 0xbc19, 0x0000, 0xc237, 0x4264, 0xc18c, 0x0000, 0xc07e, 0x3c41],
                [0x3d71, 0xbfc0, 0x40a3, 0x0000, 0x3ea6, 0xbcbe, 0x3c08, 0x0000, 0x3d85, 0x4053, 0xbb98, 0xbbd9, 0xbed5, 0xbe87, 0xbdc3, 0xc0cf],
                0xc3b0488e,
                0x00000000,
            ),
            (
                [0xc325, 0x3fba, 0xc33b, 0x3f21, 0x41da, 0xc15f, 0x3b93, 0x4329, 0xbd96, 0xbf39, 0xc029, 0x41ce, 0xbd04, 0xc357, 0x421f, 0xbc2a],
                [0x3ac4, 0xc018, 0x3ae1, 0xbe59, 0x3e52, 0xbda9, 0x40b3, 0xbaca, 0xbc0c, 0x3f0a, 0xc03a, 0x0000, 0x3d8e, 0x40aa, 0xbcd6, 0x3f37],
                0x448db324,
                0xba880000,
            ),
            (
                [0xc325, 0x3fba, 0xc33b, 0x3f21, 0x41da, 0xc15f, 0x3b93, 0x4329, 0xbd96, 0xbf39, 0xc029, 0x41ce, 0xbd04, 0xc357, 0x421f, 0xbc2a],
                [0xbd35, 0x0000, 0x3c12, 0x0000, 0xbbeb, 0x3f75, 0x4065, 0x3eaa, 0xbfd0, 0x0000, 0x3ecb, 0xbada, 0x3fe7, 0xbd40, 0x0000, 0x0000],
                0xc26513dd,
                0xb8440000,
            ),
            (
                [0xbc4c, 0xbe04, 0xbb9a, 0xbd0f, 0xc089, 0x4329, 0xbf7d, 0xc001, 0x3e57, 0x406e, 0xbd9c, 0xbbdf, 0xbfe4, 0x437c, 0xc202, 0x41bc],
                [0xbf69, 0x0000, 0x0000, 0x3b0d, 0x3ea7, 0xbd2e, 0x0000, 0x0000, 0x3eb3, 0xbf06, 0x0000, 0x4052, 0xbde8, 0x4052, 0xbad2, 0x0000],
                0xc44c2ad1,
                0x37800000,
            ),
            (
                [0x3eeb, 0x4097, 0xbe5b, 0xbf54, 0xbbe9, 0xc2e9, 0x3fd3, 0xbd80, 0xbd12, 0xc085, 0x3e46, 0x3c51, 0x3f80, 0xbc87, 0xc082, 0x3fa5],
                [0x3b80, 0x3d00, 0x3b40, 0x3ec0, 0x3bc0, 0xc040, 0x3ec0, 0x3cc0, 0x0000, 0x3b80, 0xbe00, 0x3ac0, 0xbd40, 0xbec0, 0xbc80, 0x3ac0],
                0xc3aef830,
                0x38600000,
            ),
            (
                [0x4028, 0xc0a4, 0x0000, 0x416c, 0xc13f, 0x3b84, 0x3bb9, 0x0000, 0xc18f, 0x3f41, 0x3f1f, 0x3c63, 0x3e7d, 0x3e43, 0x3d6c, 0x4067],
                [0xc048, 0x0000, 0x4036, 0xbcb9, 0x0000, 0x3c2b, 0xbd52, 0x3e60, 0xc0f1, 0xba8d, 0x3b15, 0xbf2c, 0xbf02, 0x3b09, 0xbf39, 0xbd46],
                0xc2fb782d,
                0x37800000,
            ),
            (
                [0xbff9, 0x3da7, 0x3c0c, 0x3b83, 0x4352, 0xbc97, 0x0000, 0xc226, 0x4289, 0xc1de, 0x434c, 0xc364, 0x3bd0, 0x3c59, 0x3d7e, 0x3ed2],
                [0x3c12, 0x0000, 0x0000, 0x3b24, 0x3e25, 0x3d86, 0xbb5b, 0x3f43, 0xc061, 0x3cc9, 0xbe1b, 0xbc65, 0xc05a, 0x3d72, 0xbe7f, 0x3ff9],
                0x43851ca2,
                0xb7000000,
            ),
            (
                [0x40dc, 0xbbcd, 0xbe69, 0xbf82, 0x0000, 0x3d6a, 0x42ee, 0xbd40, 0xbe51, 0xc06b, 0x0000, 0xc1f7, 0x3f37, 0x40f0, 0x0000, 0x0000],
                [0xbb6c, 0x0000, 0xbb14, 0x0000, 0xbe82, 0x404f, 0x3cfa, 0x0000, 0x3e11, 0xbd7c, 0x4067, 0xbecf, 0xbdd6, 0xbb6e, 0xbde6, 0xba92],
                0xc182f57f,
                0xb7080000,
            ),
            (
                [0x42e5, 0xbe5a, 0xc2e7, 0x3d81, 0x425c, 0xc26f, 0x420f, 0x0000, 0x3c83, 0x0000, 0x42d0, 0xbe9d, 0xbd60, 0xbf2c, 0xc0b9, 0x42dc],
                [0x3c62, 0xba9c, 0xbf19, 0x3f02, 0x0000, 0xc005, 0x3e1d, 0xbdae, 0xbea0, 0xbb14, 0x3f54, 0x3ea0, 0xbb69, 0xbcbe, 0x0000, 0x3acd],
                0xc38f4047,
                0xb8900000,
            ),
            (
                [0xbde8, 0xbbee, 0xbca4, 0xc1ff, 0x3e34, 0x3e13, 0x3c3b, 0x430e, 0xbd0e, 0xbc64, 0xbee9, 0xc0b8, 0x3f33, 0x0000, 0xc076, 0x40bf],
                [0x3cce, 0xbc00, 0x3e96, 0xbeb3, 0x40d1, 0xbfa8, 0x3d9f, 0x0000, 0xbe74, 0x3ddd, 0xbc65, 0x3e8c, 0x3f37, 0xc0d7, 0xbab7, 0x4023],
                0xc1d1f272,
                0x37780000,
            ),
            (
                [0x3e8e, 0x3c5c, 0x3ba5, 0x413d, 0xbc6f, 0xbcba, 0xc096, 0x40da, 0x0000, 0x4133, 0xbe88, 0xbc50, 0xbe7e, 0xc1e2, 0x42f7, 0xbc17],
                [0x3e80, 0xbe40, 0x3d40, 0xbb00, 0xb980, 0x3e00, 0xba00, 0x3b80, 0x3ec0, 0xc000, 0x3ec0, 0xbb00, 0xba80, 0x3e80, 0xbfc0, 0xbcc0],
                0x4356b77e,
                0x39380000,
            ),
            (
                [0xbe75, 0xc12e, 0x3fdf, 0xc23c, 0x40b1, 0xbb9b, 0xbd13, 0xbf85, 0x4336, 0xbd75, 0xbe8f, 0xbeda, 0xc30e, 0x4273, 0xc0c3, 0x3cf2],
                [0xbf00, 0xbf80, 0x3bc0, 0x3d40, 0xbd80, 0x3b00, 0x3dc0, 0x0000, 0x39c0, 0xbfc0, 0xc000, 0xbf00, 0x3d80, 0xba00, 0xbdc0, 0xbd40],
                0xb65599e0,
                0x3f85da7a,
            ),
            (
                [0xc095, 0x4347, 0xbcc4, 0xbf07, 0xc27b, 0x3def, 0x3ca2, 0x3e43, 0x3b91, 0x3d68, 0x3d3c, 0x4135, 0xbc0e, 0xbff2, 0x0000, 0x4015],
                [0x3e71, 0x3d0c, 0x3aa8, 0xc003, 0x0000, 0x0000, 0xbb12, 0xbb1e, 0x3ae1, 0x0000, 0x3bb8, 0x3b6e, 0xbd6c, 0xc087, 0xbf42, 0x3cd1],
                0xc16cbf32,
                0x3d85f820,
            ),
            (
                [0xc0c8, 0x42d0, 0xbf3e, 0xc198, 0x3c22, 0x3f72, 0x3bca, 0x3e38, 0x420e, 0xc171, 0x4210, 0xc199, 0x3f81, 0xbd6c, 0xc322, 0x4308],
                [0xbc90, 0x3f1d, 0x0000, 0xbacf, 0xbac1, 0x3e1c, 0x0000, 0x3f64, 0xbb13, 0x0000, 0xbae2, 0xbcd7, 0xbc35, 0x3ceb, 0x3c62, 0xbc80],
                0xc270da19,
                0xb6000000,
            ),
            (
                [0xc184, 0x3c3e, 0x435c, 0xbdbd, 0xbd1f, 0xbc9d, 0xc353, 0x3f71, 0x4184, 0xbf20, 0xc08a, 0x403e, 0xbf08, 0xc02c, 0x425f, 0xbcb7],
                [0x3b00, 0xbcc0, 0xbd80, 0x0000, 0xba00, 0x3d00, 0x3c00, 0x3e00, 0x3ac0, 0xbbc0, 0xc000, 0x3d00, 0xc000, 0xba80, 0x3d00, 0x0000],
                0x4070b2f0,
                0xb5a00000,
            ),
        ];
        recorded(&PRO_4500, Sums::Sixteens);
    }

    /// A row of W x as glyd-gpu's mma_moe_body makes it (ACT 0, no bias, its plan's one hit), written as the kernel is: W as the GPU decodes it (`unpack_fp4`, bf16),
    /// gridDim.z blocks of K steps (`splits`), a warp's run of `per` steps from k0 + warp per, each step one mma.sync (`Sums::step`), warp_sums
    /// (warps 4-7 put theirs in red, 0-3 add theirs to them) and the four added in order, the parts of a split K added from 0 by the last block, the bias's 0 added.
    fn kernel_row(w: &[u16], cols: usize, r: usize, x: &[f32], splits: usize, sums: Sums) -> f32 {
        let wf = |c: usize| f32::from_bits((w[r * cols + c] as u32) << 16);
        let ks = cols / 16;
        let mut parts = Vec::new();
        for z in 0..splits {
            let (k0, k1) = (z * ks / splits, (z + 1) * ks / splits);
            let per = (k1 - k0 + 7) / 8;
            let acc: Vec<f32> = (0..8)
                .map(|warp| {
                    let s0 = (k0 + warp * per).min(k1);
                    let mut c = 0f32;
                    for s in s0..(s0 + per).min(k1) {
                        let p = std::array::from_fn(|j| {
                            let col = 16 * s + j;
                            (wf(col) * x[col], exponent(wf(col)) + exponent(x[col]))
                        });
                        c = sums.step(c, &p);
                    }
                    c
                })
                .collect();
            let red: Vec<f32> = (0..4).map(|w| acc[w] + acc[w + 4]).collect();
            parts.push(red[0] + red[1] + red[2] + red[3]);
        }
        let a = if splits == 1 { parts[0] } else { parts.iter().fold(0f32, |a, &p| a + p) };
        a + 0.0
    }

    /// The host's pair in a GPU's order (`experts` with a `GpuOrder`) is the pair as the GPU's kernels make it, to the bit: the first product's rows (`kernel_row`, K split
    /// over three blocks of uneven warps' runs) rounded to bf16, situ, the second product's rows (K in one block, half the warps idle) times the weight; in both FP4 layouts,
    /// beside a GPU of each rule (`Sums`), on 1 and 4 threads. The host's own order (`rows`) is another pair's bits.
    #[test]
    fn a_pair_in_the_gpus_order_is_the_step_products_bits() {
        let (latent, inter, experts_n) = (768, 64, 2);
        let order = GpuOrder { experts: experts_n, slots: 58, sums: Sums::Eights };
        // (58 slots over 2 experts' 2 row blocks: 14 a unit; the first product's 48 steps (K / 256 = 3 blocks); the second's 4 steps, one block)
        assert_eq!((order.splits(2 * inter, latent), order.splits(latent, inter)), (3, 1));
        for (packed, sums) in [(true, Sums::Eights), (false, Sums::Eights), (true, Sums::Sixteens), (false, Sums::Sixteens)] {
            let order = GpuOrder { sums, ..order };
            let (up, down) = (random_pack(2 * inter, latent, packed, 0x51 + packed as u64), random_pack(latent, inter, packed, 0x73 + packed as u64));
            let ex = Fp4Expert {
                up: Fp4View { data: &up.data, blocks: &up.blocks, rows: 2 * inter, cols: latent, packed },
                down: Fp4View { data: &down.data, blocks: &down.blocks, rows: latent, cols: inter, packed },
            };
            let (mut wu, mut wd) = (vec![0u16; 2 * inter * latent], vec![0u16; latent * inter]);
            assert!(glyd_gpu::pack::unpack_fp4(&up, &mut wu) && glyd_gpu::pack::unpack_fp4(&down, &mut wd));
            // (bf16 inputs of exponents -10 to 3 and every mantissa: sums of more bits than fp32 keeps, whose order shows)
            let mut r = 0x9e37_79b9_7f4a_7c15u64;
            let z: Vec<u16> = (0..2 * latent)
                .map(|_| {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    (((r >> 4) & 1) << 15 | ((117 + (r >> 8) % 14) << 7) | ((r >> 16) & 0x7F)) as u16
                })
                .collect();
            let pairs = [Fp4Pair { expert: ex, token: 1, weight: 0.3125 }, Fp4Pair { expert: ex, token: 0, weight: 0.6875 }];
            let act = Act::Situ { beta: 4.0, linear: 25.0 };
            let mut want = vec![0f32; 2 * latent];
            for (p, pair) in pairs.iter().enumerate() {
                let x: Vec<f32> = z[pair.token * latent..(pair.token + 1) * latent].iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
                let gu: Vec<f32> = (0..2 * inter).map(|r| bf16(kernel_row(&wu, latent, r, &x, 3, sums))).collect();
                let h: Vec<f32> = (0..inter).map(|i| situ(gu[i], gu[inter + i], (4.0, 25.0))).collect();
                for r in 0..latent {
                    want[p * latent + r] = kernel_row(&wd, inter, r, &h, 1, sums) * pair.weight;
                }
            }
            for threads in [1, 4] {
                let mut got = vec![0f32; 2 * latent];
                experts(Kernel::Scalar, &z, &pairs, &mut got, act, threads, false, Some(order)).unwrap();
                let apart = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(apart, 0, "packed {packed}, {threads} threads: {apart} of {} values apart", got.len());
            }
            let mut own = vec![0f32; 2 * latent];
            experts(Kernel::Scalar, &z, &pairs, &mut own, act, 1, false, None).unwrap();
            assert!(own.iter().zip(&want).any(|(a, b)| a.to_bits() != b.to_bits()), "packed {packed}: the host's own order made the GPU's bits");
        }
    }

    /// The time of Kimi-K3's expert (6144 x 3584 and 3584 x 3072) a kernel and a crew take, 16 pairs (`cargo test --release -- --ignored fp4_expert_time --nocapture`).
    #[test]
    #[ignore]
    fn fp4_expert_time() {
        let (latent, inter) = (3584, 3072);
        let ups: Vec<_> = (0..16).map(|i| random_pack(2 * inter, latent, true, 100 + i)).collect();
        let downs: Vec<_> = (0..16).map(|i| random_pack(latent, inter, true, 200 + i)).collect();
        fn view(p: &glyd_gpu::pack::Tiered, r: usize, c: usize) -> Fp4View<'_> {
            Fp4View { data: &p.data, blocks: &p.blocks, rows: r, cols: c, packed: true }
        }
        let z: Vec<u16> = (0..latent).map(|i| (bf16(((i * 13 % 29) as f32 - 14.0) / 64.0).to_bits() >> 16) as u16).collect();
        let pairs: Vec<Fp4Pair> = (0..16)
            .map(|i| Fp4Pair { expert: Fp4Expert { up: view(&ups[i], 2 * inter, latent), down: view(&downs[i], latent, inter) }, token: 0, weight: 0.1 })
            .collect();
        let bytes = 16 * (ups[0].data.len() + ups[0].blocks.len() + downs[0].data.len() + downs[0].blocks.len());
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        for k in Kernel::ALL.into_iter().filter(|k| k.runs_here()) {
            for t in [1, threads] {
                let mut out = vec![0f32; 16 * latent];
                let t0 = std::time::Instant::now();
                experts(
                    k,
                    &z,
                    &pairs[..if t == 1 { 2 } else { 16 }],
                    &mut out[..if t == 1 { 2 } else { 16 } * latent],
                    Act::Situ { beta: 4.0, linear: 25.0 },
                    t,
                    false,
                    None,
                )
                .unwrap();
                let s = t0.elapsed().as_secs_f64();
                let n = if t == 1 { 2 } else { 16 };
                println!(
                    "{k:?} on {t} threads: {n} experts in {:.2} ms, {:.2} ms an expert, {:.1} GB/s",
                    s * 1e3,
                    s * 1e3 / n as f64,
                    (bytes / 16 * n) as f64 / s / 1e9
                );
            }
        }
    }

    /// The activations' exp and tanh (`exp_one`, `tanh_one`: the GPU kernels' own) against the true values (f64) over every 1,021st f32 up to 88 in size (exp where its result
    /// is a normal number: from `EXP_MIN`; tanh to 50): the most last places apart of each, within the CUDA library's expf's and tanhf's documented 2.
    #[test]
    fn the_activations_exp_and_tanh_are_as_close_as_the_cuda_librarys() {
        let ulps = |got: f32, want: f64| {
            let w = (want as f32).abs();
            (got as f64 - want).abs() / (f32::from_bits(w.to_bits() + 1) - w) as f64
        };
        let (mut e, mut t) = ((0f64, 0f32), (0f64, 0f32));
        for b in (0..0x42b0_0000u32).step_by(1021) {
            for x in [f32::from_bits(b), -f32::from_bits(b)] {
                let u = if x >= EXP_MIN { ulps(exp_one(x), (x as f64).exp()) } else { 0.0 };
                if u > e.0 {
                    e = (u, x);
                }
                if x.abs() <= 50.0 && x != 0.0 {
                    let u = ulps(tanh_one(x), (x as f64).tanh());
                    if u > t.0 {
                        t = (u, x);
                    }
                }
            }
        }
        eprintln!("exp_one: the most {:.3} last places apart (at {:e}); tanh_one: {:.3} (at {:e})", e.0, e.1, t.0, t.1);
        assert!(e.0 <= 2.0 && t.0 <= 2.0, "exp {e:?}, tanh {t:?}");
        assert_eq!((exp_one(0.0), exp_one(-200.0), exp_one(100.0), tanh_one(0.0), tanh_one(-60.0)), (1.0, 0.0, f32::INFINITY, 0.0, -1.0));
    }

    /// A pair's output is the second matrix times situ of the first's halves, its fp32 sum times its weight with no rounding between (the GPU's weighted second
    /// product's row); the threads change nothing.
    #[test]
    fn a_pair_is_its_two_products_and_situ() {
        let (latent, inter) = (128, 64);
        let (up, down) = (random_pack(2 * inter, latent, true, 7), random_pack(latent, inter, true, 9));
        let ex = Fp4Expert {
            up: Fp4View { data: &up.data, blocks: &up.blocks, rows: 2 * inter, cols: latent, packed: true },
            down: Fp4View { data: &down.data, blocks: &down.blocks, rows: latent, cols: inter, packed: true },
        };
        let z: Vec<u16> = (0..2 * latent).map(|i| (bf16(((i * 13 % 29) as f32 - 14.0) / 64.0).to_bits() >> 16) as u16).collect();
        let pairs = [Fp4Pair { expert: ex, token: 1, weight: 0.25 }, Fp4Pair { expert: ex, token: 0, weight: 0.5 }];
        let act = Act::Situ { beta: 4.0, linear: 25.0 };
        let mut one = vec![0f32; 2 * latent];
        experts(Kernel::Scalar, &z, &pairs, &mut one, act, 1, false, None).unwrap();
        // (by hand, for the first pair: scalar rows of each matrix)
        let zt: Vec<f32> = z[latent..2 * latent].iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        let mut gu = vec![0f32; 2 * inter];
        rows(Kernel::Scalar, &ex.up, &zt, 0, 2 * inter, &mut gu);
        let a: Vec<f32> = (0..inter).map(|i| situ(bf16(gu[i]), bf16(gu[inter + i]), (4.0, 25.0))).collect();
        let mut d = vec![0f32; latent];
        rows(Kernel::Scalar, &ex.down, &a, 0, latent, &mut d);
        let want: Vec<f32> = d.iter().map(|&v| v * 0.25).collect();
        assert_eq!(&one[..latent], &want[..]);
        // (a sum rounded before its weight is another row: the host's pair is the GPU's only where it rounds where the GPU does)
        assert!(d.iter().any(|&v| bf16(v) * 0.25 != v * 0.25));
        let mut four = vec![0f32; 2 * latent];
        experts(Kernel::Scalar, &z, &pairs, &mut four, act, 4, false, None).unwrap();
        assert_eq!(one, four);
    }

    /// A call of eight rows whose pairs share three experts: the pairs are grouped by expert (each expert's bytes read once for its rows, `by_expert`), and every pair's output is the one it has in a call of
    /// its own, to the bit, with each kernel, in the GPU's order, and with the situ and the release's activations.
    #[test]
    fn pairs_of_one_expert_are_computed_together_and_as_alone() {
        let (latent, inter, rows_n) = (128, 128, 8);
        let ups: Vec<_> = (0..3).map(|i| random_pack(2 * inter, latent, true, 40 + i)).collect();
        let downs: Vec<_> = (0..3).map(|i| random_pack(latent, inter, true, 50 + i)).collect();
        let ex = |e: usize| Fp4Expert {
            up: Fp4View { data: &ups[e].data, blocks: &ups[e].blocks, rows: 2 * inter, cols: latent, packed: true },
            down: Fp4View { data: &downs[e].data, blocks: &downs[e].blocks, rows: latent, cols: inter, packed: true },
        };
        let z: Vec<u16> = (0..rows_n * latent).map(|i| (bf16(((i * 13 % 31) as f32 - 15.0) / 32.0).to_bits() >> 16) as u16).collect();
        // (two choices a row among three experts: expert 0 by every row, 1 and 2 by turns)
        let pairs: Vec<Fp4Pair> =
            (0..rows_n).flat_map(|t| [(0, t), (1 + t % 2, t)]).map(|(e, t)| Fp4Pair { expert: ex(e), token: t, weight: 0.125 * (1 + t) as f32 }).collect();
        let groups = by_expert(&pairs);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0], (0..rows_n).map(|t| 2 * t).collect::<Vec<_>>());
        assert_eq!(groups.iter().map(Vec::len).sum::<usize>(), pairs.len());
        assert_eq!(ex(0).bytes(), ups[0].data.len() + ups[0].blocks.len() + downs[0].data.len() + downs[0].blocks.len());
        for act in [
            Act::Situ { beta: 4.0, linear: 25.0 },
            Act::Release { lim: 10.0, fp8: 128 },
            Act::Release { lim: 10.0, fp8: 32 },
            Act::Release { lim: 10.0, fp8: 0 },
        ] {
            // (each kernel in the host's order, and the GPU's order, which takes none)
            let ways = Kernel::ALL
                .into_iter()
                .filter(|k| k.runs_here())
                .map(|k| (k, None))
                .chain([(Kernel::Scalar, Some(GpuOrder { experts: 3, slots: 58, sums: Sums::Eights }))]);
            for (k, order) in ways {
                let mut together = vec![0f32; pairs.len() * latent];
                experts(k, &z, &pairs, &mut together, act, 3, false, order).unwrap();
                for (p, pair) in pairs.iter().enumerate() {
                    let mut alone = vec![0f32; latent];
                    experts(k, &z, std::slice::from_ref(pair), &mut alone, act, 1, false, order).unwrap();
                    assert_eq!(&together[p * latent..(p + 1) * latent], &alone[..], "{act:?} {k:?} {order:?} pair {p}");
                }
            }
        }
    }

    /// The quantizers of a release of blocks of 32 (inference/kernel.py's act_quant and fp4_act_quant) on blocks worked by hand from its formulas: the scale's floor,
    /// the power of two rounded up, the E4M3 scale rounded to nearest (ties to even) and saturated at 448, the values over it clamped to 6.
    #[test]
    fn the_quantizers_of_blocks_of_32_by_hand() {
        assert_eq!(
            [Sim::of(None, true), Sim::of(Some(128), true), Sim::of(Some(32), true), Sim::of(Some(32), false), Sim::of(Some(64), true)],
            [Sim::B128, Sim::B128, Sim::B32, Sim::Off, Sim::Off]
        );
        assert_eq!([Sim::Off.block(), Sim::B128.block(), Sim::B32.block()], [0, 128, 32]);
        let block = |head: &[f32], n: usize| -> Vec<f32> { head.iter().copied().chain(std::iter::repeat(0.0)).take(n).collect() };
        // E4M3 at 2^ceil(log2(amax / 448)): amax 3 takes 2^-7 (rounded up from 2^-7.2: 2^-8 would put 3 at 768, past 448), so 1.296875 is 166 = 10.375 x 16
        // there, 10 x 16 back: 1.25; the next block's amax 3.5 is 448 2^-7 exactly and keeps 2^-7
        let mut x = [block(&[3.0, 1.296875, -0.0078125], 32), block(&[3.5, 1.296875], 32)].concat();
        fp8_sim(&mut x, Sim::B32.block());
        assert_eq!((&x[..3], &x[32..34]), (&[3.0, 1.25, -0.0078125][..], &[3.5, 1.25][..]));
        // the floor: a block whose largest is 3 2^-32 takes 1e-4's scale, 2^-22 (1e-4 / 448 is 2^-22.1), where 3 2^-32 is 1.5 2^-9, E4M3's least step
        // twice: 2 (ties to even), 2^-30 back; without the floor it would be exact
        let mut x = block(&[3.0 * 2f32.powi(-32)], 32);
        fp8_sim(&mut x, 32);
        assert_eq!(x[0], 2f32.powi(-30));
        // E2M1 at 2^ceil(log2(amax / 6)) (the indexer's): amax 5 takes 1, where 5 -> 4, 2.5 -> 2, 0.25 -> 0 (ties to even), 1.75 -> 2, -0.75 -> -1; amax 7
        // takes 2 (rounded up from 2^0.2), where 7 is 3.5 -> 4: 8, 3 is 1.5: 3; amax 6 is 6 x 1 exactly; a block under the floor (6 2^-126) takes its scale, 2^-126
        let mut x = [block(&[5.0, 2.5, 0.25, 1.75, -0.75], 32), block(&[7.0, 3.0], 32), block(&[6.0, 5.0], 32), block(&[2f32.powi(-130)], 32)].concat();
        fp4_sim(&mut x, 32);
        assert_eq!((&x[..5], &x[32..34], &x[64..66], x[96]), (&[4.0, 2.0, 0.0, 2.0, -1.0][..], &[8.0, 3.0][..], &[6.0, 4.0][..], 0.0));
        // E2M1 over the E4M3 nearest amax / 6 (the compressed entries', blocks of 16): amax 6.375 is 1.0625 x 6, a tie of E4M3's 1 and 1.125: 1, where 6.375
        // clamps to 6 and 3.296875 is 3; amax 4.5 is 0.75 x 6, where 1 / 0.75 = 1.33 -> 1.5: 1.125, -2 -> -3: -2.25, 0.25 -> 0.5: 0.375; amax 0.03 (as bf16,
        // 0.030029296875) over 6 is 2.5625 2^-9, E4M3's subnormal steps of 2^-9: 3 2^-9, where 0.030029296875 is 5.125 -> 6 and 0.0029296875 is 0.5
        let mut x = [block(&[6.375, 3.296875], 16), block(&[4.5, 1.0, -2.0, 0.25], 16), block(&[0.030029296875, 0.0029296875], 16)].concat();
        fp4_e4m3_sim(&mut x, 16);
        let s = 3.0 * 2f32.powi(-9);
        assert_eq!((&x[..2], &x[16..20], &x[32..34]), (&[6.0, 3.0][..], &[4.5, 1.125, -2.25, 0.375][..], &[6.0 * s, 0.5 * s][..]));
        // the floor: a block whose largest is 0.00099945 takes 6 2^-9's scale, 2^-9, where 0.00099945 is 0.5117 -> 0.5: 2^-10; a scale past 448 saturates:
        // amax 3008 over 448 is 6.7, clamped to 6: 2688, and 1000 / 448 = 2.23 -> 2: 896
        let mut x = [block(&[0.00099945068359375], 16), block(&[3008.0, 1000.0], 16)].concat();
        fp4_e4m3_sim(&mut x, 16);
        assert_eq!((x[0], x[16], x[17]), (2f32.powi(-10), 2688.0, 896.0));
    }

    /// The release's activation: the weight inside bf16(w silu(min(g, lim)) clamp(u, +-lim)), each block of 128 rounded to E4M3 at its power-of-two scale, and the second product's fp32 the output.
    #[test]
    fn the_release_activation_has_the_weight_inside() {
        let (latent, inter) = (64, 128);
        let (up, down) = (random_pack(2 * inter, latent, true, 3), random_pack(latent, inter, true, 5));
        let ex = Fp4Expert {
            up: Fp4View { data: &up.data, blocks: &up.blocks, rows: 2 * inter, cols: latent, packed: true },
            down: Fp4View { data: &down.data, blocks: &down.blocks, rows: latent, cols: inter, packed: true },
        };
        let z: Vec<u16> = (0..latent).map(|i| (bf16(((i * 7 % 23) as f32 - 11.0) / 8.0).to_bits() >> 16) as u16).collect();
        let (lim, w) = (10.0f32, 0.375f32);
        let mut got = vec![0f32; latent];
        experts(Kernel::Scalar, &z, &[Fp4Pair { expert: ex, token: 0, weight: w }], &mut got, Act::Release { lim, fp8: 128 }, 1, false, None).unwrap();
        let zf: Vec<f32> = z.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        let mut gu = vec![0f32; 2 * inter];
        rows(Kernel::Scalar, &ex.up, &zf, 0, 2 * inter, &mut gu);
        let mut h: Vec<f32> = (0..inter)
            .map(|i| {
                let (g, u) = (bf16(gu[i]).min(lim), bf16(gu[inter + i]).clamp(-lim, lim));
                bf16(w * (g / (1.0 + exp_one(-g)) * u))
            })
            .collect();
        fp8_sim(&mut h, 128);
        assert!(h.iter().all(|&v| v == bf16(v)));
        let mut want = vec![0f32; latent];
        rows(Kernel::Scalar, &ex.down, &h, 0, latent, &mut want);
        assert_eq!(got, want);
        assert_eq!((e4m3_round(1.0625), e4m3_round(1.1875), pow2_scale(449.0, 1.0 / 448.0)), (1.0, 1.25, 2.0));
    }
}
