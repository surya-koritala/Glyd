//! llama.cpp's quantized tensor types, decoded: a tensor's blocks to the f32 values llama.cpp computes from them (its dequantization, operation for
//! operation in f32, so the values are its bit for bit). `gguf::materialize` stores them as bf16; nothing here runs on the GPU.
//!
//! A block holds 32 values (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL), 64 (Q2_0), 128 (Q1_0) or 256 (the k-quants and the other IQ types), every value an integer code times a
//! scale, some less an offset, or a level of a point of a grid times a scale:
//!
//! | type | bytes | a block, in the file's order | value `i` |
//! |------|-------|------------------------------|-----------|
//! | Q4_0 | 18 | f16 `d`, 16 bytes of codes | `(c - 8) * d` |
//! | Q4_1 | 20 | f16 `d`, f16 `m`, 16 bytes | `c * d + m` |
//! | Q5_0 | 22 | f16 `d`, 32 fifth bits, 16 bytes | `(c - 16) * d` |
//! | Q5_1 | 24 | f16 `d`, f16 `m`, 32 fifth bits, 16 bytes | `c * d + m` |
//! | Q8_0 | 34 | f16 `d`, 32 signed bytes | `c * d` |
//! | Q2_K | 84 | 16 bytes (a 4-bit scale and a 4-bit offset for each 16 values), 64 bytes of 2-bit codes, f16 `d`, f16 `dmin` | `(d * scale) * c - dmin * offset` |
//! | Q3_K | 110 | 32 bytes of third bits, 64 bytes of 2-bit codes, 12 bytes of sixteen 6-bit scales, f16 `d` | `(d * (scale - 32)) * (c - 4)`, c of 3 bits |
//! | Q4_K | 144 | f16 `d`, f16 `dmin`, 12 bytes of eight 6-bit scales and eight 6-bit offsets (one a 32 values), 128 bytes | `(d * scale) * c - dmin * offset` |
//! | Q5_K | 176 | as Q4_K, with 32 bytes of fifth bits before the 128 | the same, c of 5 bits |
//! | Q6_K | 210 | 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 signed scales (one a 16 values), f16 `d` | `(d * scale) * (c - 32)` |
//! | Q1_0 | 18 | f16 `d`, 16 bytes of 1-bit codes (128 values) | `d`, or `-d` where the bit is 0 |
//! | Q2_0 | 18 | f16 `d`, 16 bytes of 2-bit codes (64 values) | `(c - 1) * d` |
//! | IQ4_NL | 18 | f16 `d`, 16 bytes of codes | `d * LEVELS[c]` |
//! | IQ4_XS | 136 | f16 `d`, 2 bytes of high scale bits, 4 bytes of low ones (eight 6-bit scales, one a 32 values), 128 bytes of codes | `(d * (scale - 32)) * LEVELS[c]` |
//! | IQ3_XXS | 98 | f16 `d`, 64 bytes of point indexes (two a group of 8 values), eight 32-bit numbers (one a 32 values: a 4-bit scale and four 7-bit sign fields) | `((d * (0.5 + scale)) * 0.5) * level * sign` |
//! | IQ3_S | 110 | f16 `d`, 64 bytes of point indexes' low 8 bits, 8 bytes of their ninth bits, 32 bytes of signs, 4 bytes of 4-bit scales | `(d * (1 + 2 * scale)) * level * sign` |
//! | IQ2_XXS | 66 | f16 `d`, eight bytes a 32 values: four point indexes, a 32-bit number of a 4-bit scale and four 7-bit sign fields | `((d * (0.5 + scale)) * 0.25) * level * sign` |
//! | IQ2_XS | 74 | f16 `d`, 32 16-bit numbers (a 9-bit point index and a 7-bit sign field a group of 8), 8 bytes of two 4-bit scales | the same, a scale a 16 values |
//! | IQ2_S | 82 | f16 `d`, 32 bytes of point indexes' low 8 bits, 32 bytes of signs, 8 bytes of their high 2 bits, 8 bytes of two 4-bit scales | the same |
//! | IQ1_S | 50 | f16 `d`, 32 bytes of point indexes' low 8 bits, eight 16-bit numbers (high 3 bits of four indexes, a 3-bit scale, the shift's sign) | `(d * (2 * scale + 1)) * (level + shift)`, the shift 1/8 or -1/8 |
//! | IQ1_M | 56 | 32 bytes of point indexes' low 8 bits, 16 bytes of their high 3 bits and shifts' signs, 8 bytes of 3-bit scales holding `d`'s 16 bits | the same, a scale a 16 values |
//! | MXFP4 | 17 | a byte `e` (an E8M0 power of two), 16 bytes of codes | `E2M1[c] * 2^(e - 127)`, as ggml writes it: `2 * E2M1[c]` times half that power |
//!
//! In the 32-value types byte `j`'s low four bits are value `j` and its high four value `j + 16`; IQ4_XS's codes are eight such runs of 16 bytes. Where a
//! k-quant's codes lie is said at each type's function below. The two IQ4 types' four-bit codes are not a level each but an index into the format's 16
//! levels (`LEVELS`), spaced more closely near zero. The IQ3 types' indexes name a point of a grid (`gguf_iq_grids`: four values, each one of eight
//! levels), and every value carries its own sign; IQ3_XXS and the IQ2 types keep only even patterns of signs (`signs`). The IQ2 types' points are of
//! eight values of three levels each, and the IQ1 types' of eight values of -1, 0 and 1, each value shifted an eighth up or down by its group's sign.

use crate::gguf::f16_to_f32;
use crate::gguf_iq_grids as grids;

/// The types decoded here, by ggml's ids.
pub const Q4_0: u32 = 2;
pub const Q4_1: u32 = 3;
pub const Q5_0: u32 = 6;
pub const Q5_1: u32 = 7;
pub const Q8_0: u32 = 8;
pub const Q2_K: u32 = 10;
pub const Q3_K: u32 = 11;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ2_XXS: u32 = 16;
pub const IQ2_XS: u32 = 17;
pub const IQ3_XXS: u32 = 18;
pub const IQ1_S: u32 = 19;
pub const IQ4_NL: u32 = 20;
pub const IQ3_S: u32 = 21;
pub const IQ2_S: u32 = 22;
pub const IQ4_XS: u32 = 23;
pub const IQ1_M: u32 = 29;
pub const MXFP4: u32 = 39;
pub const Q1_0: u32 = 41;
pub const Q2_0: u32 = 42;

/// The names of the types decoded, as a refusal lists them.
pub const NAMES: &str =
    "Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, MXFP4, Q1_0 and Q2_0";

/// The 16 levels an IQ4_NL or IQ4_XS code stands for, each times the block's or the run's scale: the format's, the same in every file (llama.cpp's
/// `kvalues_iq4nl`, ggml/src/ggml-common.h).
pub(crate) const LEVELS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The values and the bytes of a block of type `ty`, where it is one decoded here.
pub fn block(ty: u32) -> Option<(usize, usize)> {
    Some(match ty {
        Q4_0 => (32, 18),
        Q4_1 => (32, 20),
        Q5_0 => (32, 22),
        Q5_1 => (32, 24),
        Q8_0 => (32, 34),
        Q2_K => (256, 84),
        Q3_K => (256, 110),
        Q4_K => (256, 144),
        Q5_K => (256, 176),
        Q6_K => (256, 210),
        IQ4_NL => (32, 18),
        IQ4_XS => (256, 136),
        IQ3_XXS => (256, 98),
        IQ3_S => (256, 110),
        IQ2_XXS => (256, 66),
        IQ2_XS => (256, 74),
        IQ2_S => (256, 82),
        IQ1_S => (256, 50),
        IQ1_M => (256, 56),
        MXFP4 => (32, 17),
        Q1_0 => (128, 18),
        Q2_0 => (64, 18),
        _ => return None,
    })
}

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// Value `i`'s four bits of a 32-value block's 16 bytes `q`: byte `i`'s low bits for the first 16 values, byte `i - 16`'s high bits for the others.
pub(crate) fn nibble(q: &[u8], i: usize) -> u8 {
    if i < 16 {
        q[i] & 15
    } else {
        q[i - 16] >> 4
    }
}

fn q4_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (i, o) in out.iter_mut().enumerate() {
        *o = (nibble(&b[2..], i) as i32 - 8) as f32 * d;
    }
}

fn q4_1(b: &[u8], out: &mut [f32]) {
    let (d, m) = (half(b, 0), half(b, 2));
    for (i, o) in out.iter_mut().enumerate() {
        *o = nibble(&b[4..], i) as f32 * d + m;
    }
}

/// A 5-bit code: the nibble, and bit `i` of the 32 fifth bits at `high` as its sixteen.
fn five(b: &[u8], high: usize, i: usize) -> u8 {
    nibble(&b[high + 4..], i) | ((b[high + i / 8] >> (i % 8)) & 1) << 4
}

fn q5_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (i, o) in out.iter_mut().enumerate() {
        *o = (five(b, 2, i) as i32 - 16) as f32 * d;
    }
}

fn q5_1(b: &[u8], out: &mut [f32]) {
    let (d, m) = (half(b, 0), half(b, 2));
    for (i, o) in out.iter_mut().enumerate() {
        *o = five(b, 4, i) as f32 * d + m;
    }
}

fn q8_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (o, c) in out.iter_mut().zip(&b[2..34]) {
        *o = (*c as i8) as f32 * d;
    }
}

/// Q1_0: value `i`'s bit is bit `i % 8` of byte `i / 8`.
fn q1_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (i, o) in out.iter_mut().enumerate() {
        *o = if (b[2 + i / 8] >> (i % 8)) & 1 == 1 { d } else { -d };
    }
}

/// Q2_0: value `i`'s code is two bits of byte `i / 4`, from the low ones.
fn q2_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (i, o) in out.iter_mut().enumerate() {
        *o = (((b[2 + i / 4] >> (2 * (i % 4))) & 3) as i32 - 1) as f32 * d;
    }
}

/// A 2-bit code of the 64 bytes `q` of a Q2_K or Q3_K block: the 256 values are two halves of 128, a half's 32 bytes each holding four values of it
/// (value `32 * k + l` of the half in bits `2k` and `2k + 1` of byte `l`).
pub(crate) fn two(q: &[u8], i: usize) -> u8 {
    let (h, r) = (i / 128, i % 128);
    (q[h * 32 + r % 32] >> (2 * (r / 32))) & 3
}

/// Q2_K: byte `i / 16` of the first 16 holds the scale (low four bits) and the offset (high four) of value `i`.
fn q2_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(b, 80), half(b, 82));
    for (j, run) in out.chunks_exact_mut(16).enumerate() {
        let (scale, offset) = (d * (b[j] & 15) as f32, dmin * (b[j] >> 4) as f32);
        for (i, o) in run.iter_mut().enumerate() {
            *o = scale * two(&b[16..80], 16 * j + i) as f32 - offset;
        }
    }
}

/// Q3_K's scale `j` of the sixteen (one a 16 values), -32 to 31, from its 12 bytes `s`: its low four bits are in the low (j < 8) or high half of byte
/// `j % 8`, and its high two in byte `8 + j % 4` at bits `2 * (j / 4)`.
pub(crate) fn scale_q3(s: &[u8], j: usize) -> i8 {
    let low = if j < 8 { s[j] & 15 } else { s[j - 8] >> 4 };
    (low | ((s[8 + j % 4] >> (2 * (j / 4))) & 3) << 4) as i8 - 32
}

/// Q3_K: a value's third bit is bit `i / 32` of byte `i % 32` of the first 32: set, the code is the two bits; clear, four less.
fn q3_k(b: &[u8], out: &mut [f32]) {
    let d = half(b, 108);
    for (j, run) in out.chunks_exact_mut(16).enumerate() {
        let scale = d * scale_q3(&b[96..108], j) as f32;
        for (i, o) in run.iter_mut().enumerate() {
            let i = 16 * j + i;
            let third = (b[i % 32] >> (i / 32)) & 1;
            *o = scale * (two(&b[32..96], i) as i32 - if third == 1 { 0 } else { 4 }) as f32;
        }
    }
}

/// The 6-bit scale and offset of the 32 values `j` (of eight) of a Q4_K or Q5_K block, from its 12 bytes `s`: the first four have theirs whole in bytes
/// `j` and `j + 4`; the others have their low four bits in byte `j + 4` (the scale's low, the offset's high) and their high two in the two bits bytes
/// `j - 4` and `j` have left.
pub(crate) fn scale_offset(s: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 15) | (s[j - 4] >> 6) << 4, (s[j + 4] >> 4) | (s[j] >> 6) << 4)
    }
}

/// The four bits of value `i` in the 128 bytes `q` of a Q4_K or Q5_K block: each 64 values are 32 bytes, the first 32 values their low bits and the next
/// 32 their high bits.
pub(crate) fn paired(q: &[u8], i: usize) -> u8 {
    let byte = q[i / 64 * 32 + i % 32];
    if i / 32 % 2 == 0 {
        byte & 15
    } else {
        byte >> 4
    }
}

fn q4_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(b, 0), half(b, 2));
    // (32 values of a scale and an offset: the low bits of 32 bytes, and the next 32 the high bits of the same)
    for (j, run) in out.chunks_exact_mut(32).enumerate() {
        let (scale, offset) = scale_offset(&b[4..16], j);
        let (scale, offset, shift) = (d * scale as f32, dmin * offset as f32, 4 * (j % 2));
        for (o, c) in run.iter_mut().zip(&b[16 + 32 * (j / 2)..][..32]) {
            *o = scale * ((c >> shift) & 15) as f32 - offset;
        }
    }
}

/// Q5_K: a value's fifth bit is bit `i / 32` of byte `i % 32` of the 32 before the codes.
fn q5_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(b, 0), half(b, 2));
    for (j, run) in out.chunks_exact_mut(32).enumerate() {
        let (scale, offset) = scale_offset(&b[4..16], j);
        let (scale, offset, shift) = (d * scale as f32, dmin * offset as f32, 4 * (j % 2));
        for ((o, c), fifth) in run.iter_mut().zip(&b[48 + 32 * (j / 2)..][..32]).zip(&b[16..48]) {
            *o = scale * (((c >> shift) & 15) | ((fifth >> j) & 1) << 4) as f32 - offset;
        }
    }
}

/// The six bits of value `i` of a Q6_K block `b`: each half of 128 values has 64 bytes of low bits (values 0..32 and 64..96 in the low and high bits of the
/// first 32 bytes, 32..64 and 96..128 in those of the next 32) and 32 bytes of high bits (value `32 * k + l` of the half in bits `2k` and `2k + 1` of byte
/// `l`).
pub(crate) fn six(b: &[u8], i: usize) -> u8 {
    let (h, r) = (i / 128, i % 128);
    let (k, l) = (r / 32, r % 32);
    let byte = b[h * 64 + (k % 2) * 32 + l];
    let low = if k < 2 { byte & 15 } else { byte >> 4 };
    low | ((b[128 + h * 32 + l] >> (2 * k)) & 3) << 4
}

/// Q6_K: scale `i / 16` is value `i`'s, its code `six`.
fn q6_k(b: &[u8], out: &mut [f32]) {
    let d = half(b, 208);
    for (j, run) in out.chunks_exact_mut(16).enumerate() {
        let scale = d * (b[192 + j] as i8) as f32;
        for (i, o) in run.iter_mut().enumerate() {
            *o = scale * (six(b, 16 * j + i) as i32 - 32) as f32;
        }
    }
}

/// The 16 values an MXFP4 code stands for, doubled (ggml's `kvalues_mxfp4`): the E2M1 values 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives, times two
/// so that each is an integer; the block's power of two is halved to match (`e8m0_half`).
const MXFP4_LEVELS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Half the power of two an E8M0 byte stands for, 2^(e - 128), as ggml computes it (`GGML_E8M0_TO_FP32_HALF`): its bits made directly, a subnormal for
/// e 0 and 1 (2^-128 and 2^-127), and 2^127 for e 255 (ggml gives that byte no NaN).
fn e8m0_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000 << e)
    } else {
        f32::from_bits((e as u32 - 1) << 23)
    }
}

/// MXFP4: the scale byte first, then the 32 values' codes as the 32-value types lay theirs (`nibble`). Every value is an integer up to 12 times a power of
/// two, so the product is exact (a subnormal one too) and the same however it is computed.
fn mxfp4(b: &[u8], out: &mut [f32]) {
    let d = e8m0_half(b[0]);
    for (i, o) in out.iter_mut().enumerate() {
        *o = MXFP4_LEVELS[nibble(&b[1..], i) as usize] as f32 * d;
    }
}

fn iq4_nl(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (i, o) in out.iter_mut().enumerate() {
        *o = d * LEVELS[nibble(&b[2..], i) as usize] as f32;
    }
}

/// IQ4_XS's 6-bit scale of the 32 values `j` (of eight) of a block, -32 to 31: its low four bits are in the low (even `j`) or high half of byte `j / 2` of
/// the four after the two bytes of high bits, and its high two at bits `2 * j` of those two (little-endian).
pub(crate) fn scale_xs(b: &[u8], j: usize) -> i8 {
    let high = u16::from_le_bytes([b[2], b[3]]);
    let low = (b[4 + j / 2] >> (4 * (j % 2))) & 15;
    (low as u16 | ((high >> (2 * j)) & 3) << 4) as i8 - 32
}

/// IQ4_XS: the 32 values `j`'s codes are the 16 bytes from `8 + 16 * j`, as a 32-value block's, their scale `scale_xs`.
fn iq4_xs(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (j, run) in out.chunks_exact_mut(32).enumerate() {
        let dl = d * scale_xs(b, j) as f32;
        for (i, o) in run.iter_mut().enumerate() {
            *o = dl * LEVELS[nibble(&b[8 + 16 * j..], i) as usize] as f32;
        }
    }
}

/// The eight signs a 7-bit field of an IQ3_XXS or IQ2 block stands for, bit `j` value `j`'s (set: minus): the field's seven, and an eighth that makes
/// the number of minus signs even (the format keeps only such patterns).
pub(crate) fn signs(field: u32) -> u8 {
    let s = (field & 127) as u8;
    s | ((s.count_ones() & 1) as u8) << 7
}

/// The factor sign bit `j` of `signs` stands for.
fn sign(signs: u8, j: usize) -> f32 {
    if (signs >> j) & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// Level `j` of a point of four values, three bits a value.
fn level3(point: u16, j: usize, levels: &[u8; 8]) -> f32 {
    levels[((point >> (3 * j)) & 7) as usize] as f32
}

/// IQ3_XXS: each 32 values have two bytes of point indexes a group of 8 (at `2 + 8 * run`) and a 32-bit number in the last 32 bytes, whose top four
/// bits are the run's scale and whose four 7-bit fields from its lowest bit are the groups' signs.
fn iq3_xxs(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (r, run) in out.chunks_exact_mut(32).enumerate() {
        let w = u32::from_le_bytes([b[66 + 4 * r], b[67 + 4 * r], b[68 + 4 * r], b[69 + 4 * r]]);
        let db = d * (0.5 + (w >> 28) as f32) * 0.5;
        for (i, o) in run.iter_mut().enumerate() {
            let (g, j) = (i / 8, i % 8);
            let point = grids::IQ3XXS[b[2 + 8 * r + 2 * g + j / 4] as usize];
            *o = db * level3(point, j % 4, &grids::IQ3XXS_LEVELS) * sign(signs(w >> (7 * g)), j);
        }
    }
}

/// IQ3_S: each 32 values have eight bytes of point indexes' low bits (at `2 + 8 * run`), a byte of their ninth bits (at `66 + run`, bit `k` index
/// `k`'s), a byte of signs a group of 8 (at `74 + 4 * run`, bit `j` value `j`'s) and a 4-bit scale (byte `106 + run / 2`, the low half the even run's).
fn iq3_s(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (r, run) in out.chunks_exact_mut(32).enumerate() {
        let scale = (b[106 + r / 2] >> (4 * (r % 2))) & 15;
        let db = d * (1 + 2 * scale as i32) as f32;
        for (i, o) in run.iter_mut().enumerate() {
            let (g, j) = (i / 8, i % 8);
            let k = 2 * g + j / 4;
            let point = grids::IQ3S[b[2 + 8 * r + k] as usize | (((b[66 + r] >> k) & 1) as usize) << 8];
            *o = db * level3(point, j % 4, &grids::IQ3S_LEVELS) * sign(b[74 + 4 * r + g], j);
        }
    }
}

/// Level `j` of a point of eight values, two bits a value.
fn level2<T: Copy + Into<f32>>(point: u16, j: usize, levels: &[T; 3]) -> f32 {
    levels[((point >> (2 * j)) & 3) as usize].into()
}

/// The 4-bit scale `s` of an IQ2 type's 16 values as a factor of `d`.
fn quarter(d: f32, s: u8) -> f32 {
    d * (0.5 + s as f32) * 0.25
}

/// IQ2_XXS: each 32 values are eight bytes at `2 + 8 * run`: four point indexes (a group of 8 each), then a 32-bit number whose top four bits are the
/// run's scale and whose four 7-bit fields from its lowest bit are the groups' signs.
fn iq2_xxs(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (r, run) in out.chunks_exact_mut(32).enumerate() {
        let at = 2 + 8 * r;
        let w = u32::from_le_bytes([b[at + 4], b[at + 5], b[at + 6], b[at + 7]]);
        let db = quarter(d, (w >> 28) as u8);
        for (i, o) in run.iter_mut().enumerate() {
            let (g, j) = (i / 8, i % 8);
            *o = db * level2(grids::IQ2XXS[b[at + g] as usize], j, &grids::IQ2_LEVELS) * sign(signs(w >> (7 * g)), j);
        }
    }
}

/// IQ2_XS: a 16-bit number a group of 8 values (at `2 + 2 * group`): its low 9 bits the point's index, its top 7 the signs' field; then a byte a 32
/// values (at `66 + run`) of two 4-bit scales, the low one the run's first 16 values'.
fn iq2_xs(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (r, run) in out.chunks_exact_mut(32).enumerate() {
        let s = b[66 + r];
        let db = [quarter(d, s & 15), quarter(d, s >> 4)];
        for (i, o) in run.iter_mut().enumerate() {
            let (g, j) = (i / 8, i % 8);
            let q = u16::from_le_bytes([b[2 + 2 * (4 * r + g)], b[3 + 2 * (4 * r + g)]]);
            *o = db[g / 2] * level2(grids::IQ2XS[(q & 511) as usize], j, &grids::IQ2_LEVELS) * sign(signs((q >> 9) as u32), j);
        }
    }
}

/// IQ2_S: 32 bytes of point indexes' low 8 bits (a group of 8 values each, at `2 + 4 * run + group`), 32 bytes of signs (at `34 + ...`, bit `j` value
/// `j`'s), a byte a 32 values of the indexes' high two bits (at `66 + run`, bits `2 * group`), and the scales as IQ2_XS's (at `74 + run`).
fn iq2_s(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (r, run) in out.chunks_exact_mut(32).enumerate() {
        let s = b[74 + r];
        let db = [quarter(d, s & 15), quarter(d, s >> 4)];
        for (i, o) in run.iter_mut().enumerate() {
            let (g, j) = (i / 8, i % 8);
            let index = b[2 + 4 * r + g] as usize | (((b[66 + r] >> (2 * g)) & 3) as usize) << 8;
            *o = db[g / 2] * level2(grids::IQ2S[index], j, &grids::IQ2_LEVELS) * sign(b[34 + 4 * r + g], j);
        }
    }
}

/// The shift every IQ1 value has from its point's level: plus or minus an eighth.
const IQ1_DELTA: f32 = 0.125;

/// IQ1_S: 32 bytes of point indexes' low 8 bits (a group of 8 values each, at `2 + 4 * run + group`), then a 16-bit number a 32 values (at
/// `34 + 2 * run`): three high bits of each group's index (bits `3 * group`), the run's 3-bit scale (bits 12..15, standing for `2 s + 1`) and the
/// shift's sign (bit 15).
fn iq1_s(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (r, run) in out.chunks_exact_mut(32).enumerate() {
        let h = u16::from_le_bytes([b[34 + 2 * r], b[35 + 2 * r]]);
        let dl = d * (2 * ((h >> 12) & 7) as i32 + 1) as f32;
        let delta = if h & 0x8000 != 0 { -IQ1_DELTA } else { IQ1_DELTA };
        for (i, o) in run.iter_mut().enumerate() {
            let (g, j) = (i / 8, i % 8);
            let index = b[2 + 4 * r + g] as usize | (((h >> (3 * g)) & 7) as usize) << 8;
            *o = dl * (level2(grids::IQ1S[index], j, &grids::IQ1_LEVELS) + delta);
        }
    }
}

/// IQ1_M: no f16 of its own: 32 bytes of point indexes' low 8 bits (at `4 * run + group`), 16 bytes holding, for each group of 8, three high bits of its
/// index and its shift's sign (a byte two groups, at `32 + 2 * run + group / 2`: the even group's bits 0..3, the odd one's 4..7), and 8 bytes read as
/// four 16-bit numbers: the 3-bit scales (number `run / 2`, bits `6 * (run % 2)` for the run's first 16 values, 3 more for its second) and, in the top
/// four bits of the four numbers, the f16 `d` (the first number's its lowest four bits).
fn iq1_m(b: &[u8], out: &mut [f32]) {
    let sc: [u16; 4] = std::array::from_fn(|k| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]]));
    let d = f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    for (r, run) in out.chunks_exact_mut(32).enumerate() {
        let s = sc[r / 2] >> (6 * (r % 2));
        let dl = [d * (2 * (s & 7) as i32 + 1) as f32, d * (2 * ((s >> 3) & 7) as i32 + 1) as f32];
        for (i, o) in run.iter_mut().enumerate() {
            let (g, j) = (i / 8, i % 8);
            let h = b[32 + 2 * r + g / 2] >> (4 * (g % 2));
            let index = b[4 * r + g] as usize | ((h & 7) as usize) << 8;
            let delta = if h & 8 != 0 { -IQ1_DELTA } else { IQ1_DELTA };
            *o = dl[g / 2] * (level2(grids::IQ1S[index], j, &grids::IQ1_LEVELS) + delta);
        }
    }
}

/// The values of the whole blocks `bytes` of type `ty`, added to `out`. False (and nothing added) for a type not decoded here or bytes that are not
/// whole blocks.
pub fn dequantize(ty: u32, bytes: &[u8], out: &mut Vec<f32>) -> bool {
    let Some((values, size)) = block(ty) else { return false };
    if bytes.len() % size != 0 {
        return false;
    }
    let one: fn(&[u8], &mut [f32]) = match ty {
        Q4_0 => q4_0,
        Q4_1 => q4_1,
        Q5_0 => q5_0,
        Q5_1 => q5_1,
        Q8_0 => q8_0,
        Q2_K => q2_k,
        Q3_K => q3_k,
        Q4_K => q4_k,
        Q5_K => q5_k,
        Q6_K => q6_k,
        IQ4_NL => iq4_nl,
        IQ4_XS => iq4_xs,
        IQ3_XXS => iq3_xxs,
        IQ3_S => iq3_s,
        IQ2_XXS => iq2_xxs,
        IQ2_XS => iq2_xs,
        IQ2_S => iq2_s,
        IQ1_S => iq1_s,
        MXFP4 => mxfp4,
        Q1_0 => q1_0,
        Q2_0 => q2_0,
        _ => iq1_m,
    };
    let start = out.len();
    out.resize(start + bytes.len() / size * values, 0.0);
    for (b, o) in bytes.chunks_exact(size).zip(out[start..].chunks_exact_mut(values)) {
        one(b, o);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The blocks that are decoded a run of one scale at a time are the values that each has by itself, bit for bit, whatever their bytes: scales past every range, zeros and NaNs among them.
    #[test]
    fn a_run_of_one_scale_is_its_values_one_by_one() {
        fn plain_q2_k(b: &[u8], out: &mut [f32]) {
            let (d, dmin) = (half(b, 80), half(b, 82));
            for (i, o) in out.iter_mut().enumerate() {
                let s = b[i / 16];
                *o = (d * (s & 15) as f32) * two(&b[16..80], i) as f32 - dmin * (s >> 4) as f32;
            }
        }

        fn plain_q3_k(b: &[u8], out: &mut [f32]) {
            let d = half(b, 108);
            let s = &b[96..108];
            for (i, o) in out.iter_mut().enumerate() {
                let j = i / 16;
                let low = if j < 8 { s[j] & 15 } else { s[j - 8] >> 4 };
                let scale = (low | ((s[8 + j % 4] >> (2 * (j / 4))) & 3) << 4) as i32 - 32;
                let third = (b[i % 32] >> (i / 32)) & 1;
                *o = (d * scale as f32) * (two(&b[32..96], i) as i32 - if third == 1 { 0 } else { 4 }) as f32;
            }
        }

        fn plain_q4_k(b: &[u8], out: &mut [f32]) {
            let (d, dmin) = (half(b, 0), half(b, 2));
            for (i, o) in out.iter_mut().enumerate() {
                let (scale, offset) = scale_offset(&b[4..16], i / 32);
                *o = (d * scale as f32) * paired(&b[16..144], i) as f32 - dmin * offset as f32;
            }
        }

        fn plain_q5_k(b: &[u8], out: &mut [f32]) {
            let (d, dmin) = (half(b, 0), half(b, 2));
            for (i, o) in out.iter_mut().enumerate() {
                let (scale, offset) = scale_offset(&b[4..16], i / 32);
                let c = paired(&b[48..176], i) | ((b[16 + i % 32] >> (i / 32)) & 1) << 4;
                *o = (d * scale as f32) * c as f32 - dmin * offset as f32;
            }
        }

        fn plain_q6_k(b: &[u8], out: &mut [f32]) {
            let d = half(b, 208);
            for (i, o) in out.iter_mut().enumerate() {
                let scale = b[192 + i / 16] as i8;
                *o = (d * scale as f32) * (six(b, i) as i32 - 32) as f32;
            }
        }

        fn plain_q8_0(b: &[u8], out: &mut [f32]) {
            let d = half(b, 0);
            for (i, o) in out.iter_mut().enumerate() {
                *o = (b[2 + i] as i8) as f32 * d;
            }
        }
        type One = fn(&[u8], &mut [f32]);
        let all: [(u32, One); 6] = [(Q2_K, plain_q2_k), (Q3_K, plain_q3_k), (Q4_K, plain_q4_k), (Q5_K, plain_q5_k), (Q6_K, plain_q6_k), (Q8_0, plain_q8_0)];
        let mut seed = 77u64;
        for (ty, one) in all {
            let (values, size) = block(ty).unwrap();
            for k in 0..2000 {
                let mut b: Vec<u8> = (0..size)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 40) as u8
                    })
                    .collect();
                if k % 50 == 0 {
                    b.fill([0, 0xff, 0x7f, 0x80][k / 50 % 4]);
                }
                let (mut got, mut want) = (Vec::new(), vec![0f32; values]);
                assert!(dequantize(ty, &b, &mut got));
                one(&b, &mut want);
                let bits = |v: &[f32]| v.iter().map(|x| if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() }).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "type {ty}, block {k}");
            }
        }
    }

    /// Q1_0's and Q2_0's codes from the low bits up: a bit's two signs, and the four levels -1, 0, 1 and 2, times the block's scale 0.5.
    #[test]
    fn the_one_and_two_bit_blocks_are_their_codes_times_the_scale() {
        let made = |ty: u32, first: u8| {
            let mut b = vec![0u8; 18];
            (b[1], b[2]) = (0x38, first);
            let mut out = Vec::new();
            assert!(dequantize(ty, &b, &mut out));
            out
        };
        let (one, two) = (made(Q1_0, 0b0000_0101), made(Q2_0, 0b11_10_01_00));
        assert_eq!((one.len(), &one[..4], one[127]), (128, &[0.5, -0.5, 0.5, -0.5][..], -0.5));
        assert_eq!((two.len(), &two[..5], two[63]), (64, &[-0.5, 0.0, 0.5, 1.0, -0.5][..], -0.5));
    }

    /// Numbers for a test's codes and scales: a fixed sequence.
    struct Seq(u64);
    impl Seq {
        fn next(&mut self, below: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as u32) % below
        }
        fn codes(&mut self, n: usize, below: u32) -> Vec<u32> {
            (0..n).map(|_| self.next(below)).collect()
        }
        /// A half float's bits: finite, of either sign.
        fn half(&mut self) -> u16 {
            (self.next(2) << 15 | (1 + self.next(29)) << 10 | self.next(1024)) as u16
        }
    }

    fn h(bits: u16) -> f32 {
        f16_to_f32(bits)
    }

    fn decoded(ty: u32, b: &[u8]) -> Vec<f32> {
        let mut v = Vec::new();
        assert!(dequantize(ty, b, &mut v), "type {ty}, {} bytes", b.len());
        v
    }

    fn same(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{what}: value {i}: {g:e}, not {w:e}");
        }
    }

    /// Sets `bits` bits of `to` at bit `at` (from the first byte's lowest bit).
    fn put(to: &mut [u8], at: usize, bits: usize, v: u32) {
        for k in 0..bits {
            to[(at + k) / 8] |= (((v >> k) & 1) as u8) << ((at + k) % 8);
        }
    }

    /// The 16 bytes of 32 four-bit codes: code `i` and code `i + 16` share byte `i`.
    fn nibbles(c: &[u32]) -> Vec<u8> {
        (0..16).map(|j| (c[j] & 15) as u8 | ((c[j + 16] & 15) as u8) << 4).collect()
    }

    /// The 32-value types: blocks packed from codes by the format's definition, and the values the definition gives the codes.
    #[test]
    fn the_blocks_of_32_decode_to_their_definition() {
        let mut s = Seq(1);
        for round in 0..64 {
            let (d, m) = (s.half(), s.half());
            // Q4_0: d, then the codes' nibbles
            let c = s.codes(32, 16);
            let mut b = d.to_le_bytes().to_vec();
            b.extend(nibbles(&c));
            let want: Vec<f32> = c.iter().map(|&c| (c as i32 - 8) as f32 * h(d)).collect();
            same(&decoded(Q4_0, &b), &want, &format!("Q4_0 block {round}"));
            // Q4_1: d, m, nibbles
            let mut b = [d.to_le_bytes(), m.to_le_bytes()].concat();
            b.extend(nibbles(&c));
            let want: Vec<f32> = c.iter().map(|&c| c as f32 * h(d) + h(m)).collect();
            same(&decoded(Q4_1, &b), &want, &format!("Q4_1 block {round}"));
            // Q5_0 and Q5_1: the fifth bits as one 32-bit number, bit i value i's
            let c = s.codes(32, 32);
            let fifth: u32 = c.iter().enumerate().map(|(i, &c)| (c >> 4) << i).sum();
            let mut b = d.to_le_bytes().to_vec();
            b.extend(fifth.to_le_bytes());
            b.extend(nibbles(&c));
            let want: Vec<f32> = c.iter().map(|&c| (c as i32 - 16) as f32 * h(d)).collect();
            same(&decoded(Q5_0, &b), &want, &format!("Q5_0 block {round}"));
            let mut b = [d.to_le_bytes(), m.to_le_bytes()].concat();
            b.extend(fifth.to_le_bytes());
            b.extend(nibbles(&c));
            let want: Vec<f32> = c.iter().map(|&c| c as f32 * h(d) + h(m)).collect();
            same(&decoded(Q5_1, &b), &want, &format!("Q5_1 block {round}"));
            // Q8_0: d, 32 signed bytes
            let c = s.codes(32, 256);
            let mut b = d.to_le_bytes().to_vec();
            b.extend(c.iter().map(|&c| c as u8));
            let want: Vec<f32> = c.iter().map(|&c| (c as u8 as i8) as f32 * h(d)).collect();
            same(&decoded(Q8_0, &b), &want, &format!("Q8_0 block {round}"));
        }
    }

    /// The 12 bytes of eight 6-bit scales and eight 6-bit offsets, packed as llama.cpp's quantizer packs them: the first four of each whole in bytes 0..8,
    /// the others' low four bits in bytes 8..12 and their high two in the top of bytes 0..8.
    fn scales12(scale: &[u32], offset: &[u32]) -> [u8; 12] {
        let mut s = [0u8; 12];
        for j in 0..8 {
            if j < 4 {
                s[j] = scale[j] as u8;
                s[j + 4] = offset[j] as u8;
            } else {
                s[j + 4] = (scale[j] & 15) as u8 | ((offset[j] & 15) as u8) << 4;
                s[j - 4] |= ((scale[j] >> 4) as u8) << 6;
                s[j] |= ((offset[j] >> 4) as u8) << 6;
            }
        }
        s
    }

    /// The codes of 256 values in runs of 64, as Q4_K and Q5_K hold their low four bits: 32 bytes a run, a byte's low bits a value of the run's first 32
    /// and its high bits the value 32 after it.
    fn pairs(c: &[u32]) -> Vec<u8> {
        let mut q = vec![0u8; 128];
        for (i, &c) in c.iter().enumerate() {
            q[i / 64 * 32 + i % 32] |= ((c & 15) as u8) << if i % 64 < 32 { 0 } else { 4 };
        }
        q
    }

    #[test]
    fn q4_k_and_q5_k_decode_to_their_definition() {
        let mut s = Seq(2);
        for round in 0..64 {
            let (d, dmin) = (s.half(), s.half());
            let (scale, offset) = (s.codes(8, 64), s.codes(8, 64));
            let head = [d.to_le_bytes().to_vec(), dmin.to_le_bytes().to_vec(), scales12(&scale, &offset).to_vec()].concat();
            let value = |i: usize, c: u32| (h(d) * scale[i / 32] as f32) * c as f32 - h(dmin) * offset[i / 32] as f32;
            let c = s.codes(256, 16);
            let b = [head.clone(), pairs(&c)].concat();
            assert_eq!(b.len(), 144);
            let want: Vec<f32> = c.iter().enumerate().map(|(i, &c)| value(i, c)).collect();
            same(&decoded(Q4_K, &b), &want, &format!("Q4_K block {round}"));
            // Q5_K: the fifth bits in 32 bytes, value i's at bit i / 32 of byte i % 32
            let c = s.codes(256, 32);
            let mut fifth = vec![0u8; 32];
            for (i, &c) in c.iter().enumerate() {
                fifth[i % 32] |= ((c >> 4) as u8) << (i / 32);
            }
            let b = [head, fifth, pairs(&c)].concat();
            assert_eq!(b.len(), 176);
            let want: Vec<f32> = c.iter().enumerate().map(|(i, &c)| value(i, c)).collect();
            same(&decoded(Q5_K, &b), &want, &format!("Q5_K block {round}"));
        }
    }

    #[test]
    fn q6_k_decodes_to_its_definition() {
        let mut s = Seq(3);
        for round in 0..64 {
            let d = s.half();
            let scale = s.codes(16, 256);
            let c = s.codes(256, 64);
            let (mut low, mut high) = (vec![0u8; 128], vec![0u8; 64]);
            for (i, &c) in c.iter().enumerate() {
                // (a half of 128 values: its quarters 0 and 2 share the first 32 bytes of low bits, 1 and 3 the next 32; a byte of high bits holds one value of each quarter)
                let (half, quarter, l) = (i / 128, i % 128 / 32, i % 32);
                low[half * 64 + (quarter % 2) * 32 + l] |= ((c & 15) as u8) << (4 * (quarter / 2));
                high[half * 32 + l] |= ((c >> 4) as u8) << (2 * quarter);
            }
            let b = [low, high, scale.iter().map(|&x| x as u8).collect(), d.to_le_bytes().to_vec()].concat();
            assert_eq!(b.len(), 210);
            let want: Vec<f32> = c.iter().enumerate().map(|(i, &c)| (h(d) * (scale[i / 16] as u8 as i8) as f32) * (c as i32 - 32) as f32).collect();
            same(&decoded(Q6_K, &b), &want, &format!("Q6_K block {round}"));
        }
    }

    #[test]
    fn q2_k_and_q3_k_decode_to_their_definition() {
        let mut s = Seq(4);
        // (2-bit codes: a half of 128 values in 32 bytes, value 32k + l of the half at bits 2k of byte l)
        let twos = |c: &[u32]| {
            let mut q = vec![0u8; 64];
            for (i, &c) in c.iter().enumerate() {
                q[i / 128 * 32 + i % 32] |= ((c & 3) as u8) << (2 * (i % 128 / 32));
            }
            q
        };
        for round in 0..64 {
            let (d, dmin) = (s.half(), s.half());
            let (scale, offset) = (s.codes(16, 16), s.codes(16, 16));
            let c = s.codes(256, 4);
            let b =
                [(0..16).map(|j| scale[j] as u8 | (offset[j] as u8) << 4).collect(), twos(&c), d.to_le_bytes().to_vec(), dmin.to_le_bytes().to_vec()].concat();
            assert_eq!(b.len(), 84);
            let want: Vec<f32> = c.iter().enumerate().map(|(i, &c)| (h(d) * scale[i / 16] as f32) * c as f32 - h(dmin) * offset[i / 16] as f32).collect();
            same(&decoded(Q2_K, &b), &want, &format!("Q2_K block {round}"));
            // Q3_K: 3-bit codes 0..8 standing for -4..4, their third bit apart; sixteen 6-bit scales standing for -32..32
            let c = s.codes(256, 8);
            let scale = s.codes(16, 64);
            let mut third = vec![0u8; 32];
            for (i, &c) in c.iter().enumerate() {
                third[i % 32] |= ((c >> 2) as u8) << (i / 32);
            }
            let mut s12 = [0u8; 12];
            for (j, &x) in scale.iter().enumerate() {
                // (the low four bits: scales 0..8 in the low halves of bytes 0..8, scales 8..16 in their high halves; the high two: four scales a byte of the last four)
                s12[j % 8] |= ((x & 15) as u8) << (4 * (j / 8));
                put(&mut s12[8..], (j % 4) * 8 + 2 * (j / 4), 2, x >> 4);
            }
            let b = [third, twos(&c), s12.to_vec(), d.to_le_bytes().to_vec()].concat();
            assert_eq!(b.len(), 110);
            let want: Vec<f32> = c.iter().enumerate().map(|(i, &c)| (h(d) * (scale[i / 16] as i32 - 32) as f32) * (c as i32 - 4) as f32).collect();
            same(&decoded(Q3_K, &b), &want, &format!("Q3_K block {round}"));
        }
    }

    /// One block of each IQ4 type worked by hand: the values written out, not computed by the test.
    #[test]
    fn iq4_blocks_worked_by_hand() {
        // IQ4_NL: d = 0.5 (f16 0x3800); byte 0 = 0x80 (value 0 code 0: -127, value 16 code 8: 1), byte 1 = 0xf7 (value 1 code 7: -10, value 17 code 15:
        // 113), the other bytes 0 (code 0 for both of their values)
        let mut b = vec![0x00, 0x38, 0x80, 0xf7];
        b.resize(18, 0);
        let v = decoded(IQ4_NL, &b);
        assert_eq!((v[0], v[16], v[1], v[17], v[2], v[31]), (-63.5, 0.5, -5.0, 56.5, -63.5, -63.5));
        // IQ4_XS: d = 0.25 (0x3400); run 0's scale 33 (low four bits 1 in byte 4's low half, high two 0b10 in bits 0..2 of the two high bytes) stands
        // for 1, run 1's 31 (low 15 in byte 4's high half, high 0b01 at bits 2..4) for -1, the other runs' 0 for -32
        let mut b = vec![0x00, 0x34, 0x06, 0x00, 0xf1, 0x00, 0x00, 0x00];
        b.resize(136, 0);
        b[8] = 0x8f; // run 0: value 0 code 15 (113), value 16 code 8 (1)
        b[8 + 16] = 0x09; // run 1: value 32 code 9 (13), value 48 code 0 (-127)
        let v = decoded(IQ4_XS, &b);
        assert_eq!((v[0], v[16], v[1], v[32], v[48], v[33], v[64], v[255]), (28.25, 0.25, -31.75, -3.25, 31.75, 31.75, 1016.0, 1016.0));
    }

    /// IQ4_NL and IQ4_XS: codes and scales packed by the format's definition, and the values the definition gives them (a code a level of the 16; an
    /// IQ4_XS run's 6-bit scale standing for -32..32).
    #[test]
    fn iq4_nl_and_iq4_xs_decode_to_their_definition() {
        let mut s = Seq(5);
        let level = |c: u32| LEVELS[c as usize] as f32;
        for round in 0..64 {
            let d = s.half();
            let c = s.codes(32, 16);
            let b = [d.to_le_bytes().to_vec(), nibbles(&c)].concat();
            assert_eq!(b.len(), 18);
            let want: Vec<f32> = c.iter().map(|&c| h(d) * level(c)).collect();
            same(&decoded(IQ4_NL, &b), &want, &format!("IQ4_NL block {round}"));
            // IQ4_XS: eight runs of 32 values, each its 6-bit scale: the high two bits of all eight in two bytes, the low four two a byte in four
            let (scale, c) = (s.codes(8, 64), s.codes(256, 16));
            let mut b = d.to_le_bytes().to_vec();
            let high: u32 = scale.iter().enumerate().map(|(j, x)| (x >> 4) << (2 * j)).sum();
            b.extend((high as u16).to_le_bytes());
            b.extend((0..4).map(|k| (scale[2 * k] & 15) as u8 | ((scale[2 * k + 1] & 15) as u8) << 4));
            for run in c.chunks(32) {
                b.extend(nibbles(run));
            }
            assert_eq!(b.len(), 136);
            let want: Vec<f32> = c.iter().enumerate().map(|(i, &c)| (h(d) * (scale[i / 32] as i32 - 32) as f32) * level(c)).collect();
            same(&decoded(IQ4_XS, &b), &want, &format!("IQ4_XS block {round}"));
        }
        // (the levels: 16 distinct, rising, none zero)
        assert!(LEVELS.windows(2).all(|w| w[0] < w[1]) && !LEVELS.contains(&0));
    }

    /// The grids: points distinct (each grid in rising order), every value's field one of the levels, and the sign patterns of a 7-bit field even.
    #[test]
    fn the_grids_are_points_of_their_levels() {
        for (name, grid) in [("IQ3_XXS", &grids::IQ3XXS[..]), ("IQ3_S", &grids::IQ3S[..])] {
            assert!(grid.windows(2).all(|w| w[0] < w[1]), "{name}");
            assert!(grid.iter().all(|&p| p < 1 << 12), "{name}: four values of three bits");
        }
        for (name, grid) in [("IQ2_XXS", &grids::IQ2XXS[..]), ("IQ2_XS", &grids::IQ2XS[..]), ("IQ2_S", &grids::IQ2S[..]), ("IQ1", &grids::IQ1S[..])] {
            assert!(grid.windows(2).all(|w| w[0] < w[1]), "{name}");
            assert!(grid.iter().all(|&p| (0..8).all(|j| (p >> (2 * j)) & 3 < 3)), "{name}: eight values of three levels");
        }
        assert!(grids::IQ3XXS_LEVELS.windows(2).all(|w| w[0] < w[1]) && grids::IQ3S_LEVELS.windows(2).all(|w| w[0] < w[1]));
        for field in 0..128 {
            let s = signs(field);
            assert_eq!((s & 127) as u32, field);
            assert_eq!(s.count_ones() % 2, 0, "{field}");
        }
    }

    /// One block of each IQ3 type worked by hand: the values written out, not computed by the test.
    #[test]
    fn iq3_blocks_worked_by_hand() {
        // IQ3_XXS: d = 1 (0x3c00); group 0's indexes 0 (point 0: levels 4, 4, 4, 4) and 1 (point 1: 20, 4, 4, 4); run 0's number has the scale 1 in its
        // top bits (1 * (0.5 + 1) * 0.5 = 0.75) and group 0's sign field 1 (value 0 minus, and value 7 to make the minus signs even); run 1's is 0 (0.25)
        let mut b = vec![0x00, 0x3c, 0x00, 0x01];
        b.resize(98, 0);
        b[66..70].copy_from_slice(&0x1000_0001u32.to_le_bytes());
        let v = decoded(IQ3_XXS, &b);
        assert_eq!((v[0], v[1], v[4], v[5], v[7], v[8], v[32], v[255]), (-3.0, 3.0, 15.0, 3.0, -3.0, 3.0, 1.0, 1.0));
        // IQ3_S: d = 0.5 (0x3800); run 0: index 0 with its ninth bit set (point 256: levels 7, 5, 9, 5), index 1 (point 1: 3, 1, 1, 1), group 0's signs
        // 0x01 (value 0 minus), scale 1 (0.5 * 3 = 1.5); run 1's scale 2 (2.5), its indexes 0 (point 0: 1, 1, 1, 1); the other runs' scale 0 (0.5)
        let mut b = vec![0x00, 0x38, 0x00, 0x01];
        b.resize(110, 0);
        (b[66], b[74], b[106]) = (0x01, 0x01, 0x21);
        let v = decoded(IQ3_S, &b);
        assert_eq!((v[0], v[1], v[2], v[3], v[4], v[5], v[32], v[64]), (-10.5, 7.5, 13.5, 7.5, 4.5, 1.5, 2.5, 0.5));
    }

    /// IQ3_XXS and IQ3_S: indexes, scales and signs packed by the format's definition, and the values the definition gives them.
    #[test]
    fn iq3_xxs_and_iq3_s_decode_to_their_definition() {
        let mut s = Seq(6);
        let point = |grid: &[u16], levels: &[u8; 8], index: u32, j: usize| levels[((grid[index as usize] >> (3 * j)) & 7) as usize] as f32;
        let minus = |signs: u32, j: usize| if (signs >> j) & 1 == 1 { -1.0 } else { 1.0 };
        for round in 0..64 {
            let d = s.half();
            // IQ3_XXS: 64 indexes, then a number a run: its sign fields in bits 0..28, its scale above
            let (index, scale, field) = (s.codes(64, 256), s.codes(8, 16), s.codes(32, 128));
            let mut b = d.to_le_bytes().to_vec();
            b.extend(index.iter().map(|&x| x as u8));
            for r in 0..8 {
                let w = (0..4).map(|g| field[4 * r + g] << (7 * g)).sum::<u32>() | scale[r] << 28;
                b.extend(w.to_le_bytes());
            }
            assert_eq!(b.len(), 98);
            let want: Vec<f32> = (0..256)
                .map(|i| {
                    let (r, g, j) = (i / 32, i % 32 / 8, i % 8);
                    let even = field[4 * r + g] | (field[4 * r + g].count_ones() % 2) << 7;
                    h(d) * (0.5 + scale[r] as f32) * 0.5 * point(&grids::IQ3XXS, &grids::IQ3XXS_LEVELS, index[8 * r + 2 * g + j / 4], j % 4) * minus(even, j)
                })
                .collect();
            same(&decoded(IQ3_XXS, &b), &want, &format!("IQ3_XXS block {round}"));
            // IQ3_S: 9-bit indexes (the low 8 in 64 bytes, the ninth bits in 8), a byte of signs a group, 4-bit scales two a byte
            let (index, sign_bytes, scale) = (s.codes(64, 512), s.codes(32, 256), s.codes(8, 16));
            let mut b = d.to_le_bytes().to_vec();
            b.extend(index.iter().map(|&x| x as u8));
            b.extend((0..8).map(|r| (0..8).map(|k| ((index[8 * r + k] >> 8) as u8) << k).sum::<u8>()));
            b.extend(sign_bytes.iter().map(|&x| x as u8));
            b.extend((0..4).map(|k| (scale[2 * k] | scale[2 * k + 1] << 4) as u8));
            assert_eq!(b.len(), 110);
            let want: Vec<f32> = (0..256)
                .map(|i| {
                    let (r, g, j) = (i / 32, i % 32 / 8, i % 8);
                    h(d) * (1 + 2 * scale[r]) as f32
                        * point(&grids::IQ3S, &grids::IQ3S_LEVELS, index[8 * r + 2 * g + j / 4], j % 4)
                        * minus(sign_bytes[4 * r + g], j)
                })
                .collect();
            same(&decoded(IQ3_S, &b), &want, &format!("IQ3_S block {round}"));
        }
    }

    /// One block of each IQ2 and IQ1 type worked by hand: the values written out, not computed by the test.
    #[test]
    fn iq2_and_iq1_blocks_worked_by_hand() {
        // IQ2_XXS: d = 1 (0x3c00); run 0's indexes 0 (point 0: eight levels 8) and 1 (point 1: 43, then 8), its number's scale 3 (1 * 3.5 * 0.25 =
        // 0.875) and group 0's sign field 3 (values 0 and 1 minus: even); run 1 all 0 (0.125)
        let mut b = vec![0x00, 0x3c, 0x00, 0x01, 0x00, 0x00];
        b.extend(0x3000_0003u32.to_le_bytes());
        b.resize(66, 0);
        let v = decoded(IQ2_XXS, &b);
        assert_eq!((v[0], v[1], v[2], v[8], v[9], v[32]), (-7.0, -7.0, 7.0, 37.625, 7.0, 1.0));
        // IQ2_XS: d = 1; group 0's number 0x0201 (point 1, sign field 1: value 0 minus and value 7 to make it even); run 0's scales 1 (groups 0 and 1:
        // 1.5 * 0.25 = 0.375) and 2 (groups 2 and 3: 0.625)
        let mut b = vec![0x00, 0x3c, 0x01, 0x02];
        b.resize(74, 0);
        b[66] = 0x21;
        let v = decoded(IQ2_XS, &b);
        assert_eq!((v[0], v[1], v[7], v[8], v[16], v[32]), (-16.125, 3.0, -3.0, 3.0, 5.0, 1.0));
        // IQ2_S: d = 1; group 0's index 1 (point 1), group 1's 0 with high bits 1 (point 256: 25, 25, 25, 25, 25, 8, 25, 8), group 0's signs 0x01;
        // run 0's scales as IQ2_XS's
        let mut b = vec![0x00, 0x3c, 0x01];
        b.resize(82, 0);
        (b[34], b[66], b[74]) = (0x01, 0x04, 0x21);
        let v = decoded(IQ2_S, &b);
        assert_eq!((v[0], v[1], v[8], v[13], v[14], v[16]), (-16.125, 3.0, 9.375, 3.0, 9.375, 5.0));
        // IQ1_S: d = 1; group 1's index 1 (point 1: 1, then -1); run 0's number 0x9000: scale 1 (3), the shift minus; run 1's 0 (1, the shift plus)
        let mut b = vec![0x00, 0x3c, 0x00, 0x01];
        b.resize(50, 0);
        (b[34], b[35]) = (0x00, 0x90);
        let v = decoded(IQ1_S, &b);
        assert_eq!((v[0], v[8], v[9], v[32]), (-3.375, 2.625, -3.375, -0.875));
        // IQ1_M: d = 1 (0x3c00: its four 4-bit parts at the top of the four 16-bit numbers of scales, lowest first); run 0's scales 1 (3, its first 16
        // values) and 2 (5, the next 16); group 1's index 1; group 0's shift minus (bit 3 of byte 32), the others plus; runs 1 to 7 scale 0 (1)
        let mut b = vec![0x00, 0x01];
        b.resize(56, 0);
        b[32] = 0x08;
        b[48..56].copy_from_slice(&[0x11, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x30]);
        let v = decoded(IQ1_M, &b);
        assert_eq!((v[0], v[8], v[9], v[16], v[32], v[64]), (-3.375, 3.375, -2.625, -4.375, -0.875, -0.875));
    }

    /// The IQ2 and IQ1 types: indexes, scales, signs and shifts packed by the format's definition, and the values the definition gives them.
    #[test]
    fn iq2_and_iq1_decode_to_their_definition() {
        let mut s = Seq(7);
        let point = |grid: &[u16], index: u32, j: usize| ((grid[index as usize] >> (2 * j)) & 3) as usize;
        let minus = |signs: u32, j: usize| if (signs >> j) & 1 == 1 { -1.0 } else { 1.0 };
        let even = |field: u32| field | (field.count_ones() % 2) << 7;
        let quarter = |d: u16, s: u32| h(d) * (0.5 + s as f32) * 0.25;
        let level2 = |grid: &[u16], index: u32, j: usize| grids::IQ2_LEVELS[point(grid, index, j)] as f32;
        let level1 = |index: u32, j: usize| grids::IQ1_LEVELS[point(&grids::IQ1S, index, j)] as f32;
        let shift = |neg: u32| if neg == 1 { -0.125 } else { 0.125 };
        for round in 0..64 {
            let d = s.half();
            // IQ2_XXS: a run's four indexes, then its number (sign fields in bits 0..28, the scale above)
            let (index, field, scale) = (s.codes(32, 256), s.codes(32, 128), s.codes(8, 16));
            let mut b = d.to_le_bytes().to_vec();
            for r in 0..8 {
                b.extend(index[4 * r..4 * r + 4].iter().map(|&x| x as u8));
                b.extend(((0..4).map(|g| field[4 * r + g] << (7 * g)).sum::<u32>() | scale[r] << 28).to_le_bytes());
            }
            assert_eq!(b.len(), 66);
            let want: Vec<f32> = (0..256)
                .map(|i| {
                    let (r, g, j) = (i / 32, i % 32 / 8, i % 8);
                    quarter(d, scale[r]) * level2(&grids::IQ2XXS, index[4 * r + g], j) * minus(even(field[4 * r + g]), j)
                })
                .collect();
            same(&decoded(IQ2_XXS, &b), &want, &format!("IQ2_XXS block {round}"));
            // IQ2_XS: a 16-bit number a group (index below, sign field above bit 9), a byte of two scales a run
            let (index, field, scales) = (s.codes(32, 512), s.codes(32, 128), s.codes(8, 256));
            let mut b = d.to_le_bytes().to_vec();
            b.extend((0..32).flat_map(|k| ((index[k] | field[k] << 9) as u16).to_le_bytes()));
            b.extend(scales.iter().map(|&x| x as u8));
            assert_eq!(b.len(), 74);
            let want: Vec<f32> = (0..256)
                .map(|i| {
                    let (r, g, j) = (i / 32, i % 32 / 8, i % 8);
                    let k = 4 * r + g;
                    quarter(d, (scales[r] >> (4 * (g / 2))) & 15) * level2(&grids::IQ2XS, index[k], j) * minus(even(field[k]), j)
                })
                .collect();
            same(&decoded(IQ2_XS, &b), &want, &format!("IQ2_XS block {round}"));
            // IQ2_S: indexes' low bytes, sign bytes, the indexes' high two bits four a byte, scales
            let (index, sign_bytes, scales) = (s.codes(32, 1024), s.codes(32, 256), s.codes(8, 256));
            let mut b = d.to_le_bytes().to_vec();
            b.extend(index.iter().map(|&x| x as u8));
            b.extend(sign_bytes.iter().map(|&x| x as u8));
            b.extend((0..8).map(|r| (0..4).map(|g| ((index[4 * r + g] >> 8) as u8) << (2 * g)).sum::<u8>()));
            b.extend(scales.iter().map(|&x| x as u8));
            assert_eq!(b.len(), 82);
            let want: Vec<f32> = (0..256)
                .map(|i| {
                    let (r, g, j) = (i / 32, i % 32 / 8, i % 8);
                    let k = 4 * r + g;
                    quarter(d, (scales[r] >> (4 * (g / 2))) & 15) * level2(&grids::IQ2S, index[k], j) * minus(sign_bytes[k], j)
                })
                .collect();
            same(&decoded(IQ2_S, &b), &want, &format!("IQ2_S block {round}"));
            // IQ1_S: indexes' low bytes, then a 16-bit number a run (the indexes' high three bits, the scale at bit 12, the shift's sign at 15)
            let (index, scale, neg) = (s.codes(32, 2048), s.codes(8, 8), s.codes(8, 2));
            let mut b = d.to_le_bytes().to_vec();
            b.extend(index.iter().map(|&x| x as u8));
            b.extend(
                (0..8).flat_map(|r| (((0..4).map(|g| (index[4 * r + g] >> 8) << (3 * g)).sum::<u32>() | scale[r] << 12 | neg[r] << 15) as u16).to_le_bytes()),
            );
            assert_eq!(b.len(), 50);
            let want: Vec<f32> = (0..256)
                .map(|i| {
                    let (r, g, j) = (i / 32, i % 32 / 8, i % 8);
                    h(d) * (2 * scale[r] + 1) as f32 * (level1(index[4 * r + g], j) + shift(neg[r]))
                })
                .collect();
            same(&decoded(IQ1_S, &b), &want, &format!("IQ1_S block {round}"));
            // IQ1_M: indexes' low bytes; a byte two groups (each half: the index's high three bits, the shift's sign); four 16-bit numbers of two runs'
            // four 3-bit scales each, d's four bits at the top of each
            let (index, neg, scale) = (s.codes(32, 2048), s.codes(32, 2), s.codes(16, 8));
            let mut b: Vec<u8> = index.iter().map(|&x| x as u8).collect();
            b.extend((0..16).map(|k| (((index[2 * k] >> 8) | neg[2 * k] << 3) | ((index[2 * k + 1] >> 8) | neg[2 * k + 1] << 3) << 4) as u8));
            b.extend((0..4).flat_map(|k| {
                let runs = (0..4).map(|n| scale[4 * k + n] << (3 * n)).sum::<u32>();
                ((runs | ((d as u32 >> (4 * k)) & 15) << 12) as u16).to_le_bytes()
            }));
            assert_eq!(b.len(), 56);
            let want: Vec<f32> = (0..256)
                .map(|i| {
                    let (r, g, j) = (i / 32, i % 32 / 8, i % 8);
                    h(d) * (2 * scale[2 * r + g / 2] + 1) as f32 * (level1(index[4 * r + g], j) + shift(neg[4 * r + g]))
                })
                .collect();
            same(&decoded(IQ1_M, &b), &want, &format!("IQ1_M block {round}"));
        }
    }

    /// Blocks cut from the middle of tensors of released quantized files (LFM3-1.7B's Q4_K_M, Q5_K_M, Q8_0 and Q4_0 files; Granite 4.2 3B's Q2_K, Q3_K_M,
    /// Q4_1, Q5_0 and Q5_1 files; A.X-K2's IQ4_XS file, its IQ4_XS and IQ4_NL tensors; Qwen4-35B-A3B's UD-IQ3_XXS file, its IQ3_XXS and IQ3_S
    /// tensors, its UD-IQ2_XXS file's IQ2_XXS, IQ2_XS and IQ2_S and its UD-IQ1_S file's IQ1_S and IQ1_M), each with the values llama.cpp's own dequantization gave it (the same file rewritten in F32 by llama-quantize,
    /// benchmarks/gpu/rtx4080s-gguf-quantized-2026-12-06 and benchmarks/gpu/m3-verification-2026-12-10/gguf; for the IQ types ggml's `dequantize_row_*`
    /// of the tensor's bytes, read whole; for MXFP4, blocks of ggml-org's Ergo file, its routed experts, each with the values of the same expert's row
    /// in the MXFP4 release the file was converted from, its E2M1 codes times its E8M0 scales by the format's definition, range-read from both: the
    /// converter repacks the codes, so the two are one set of values): the same bits, for every type decoded.
    #[test]
    fn blocks_of_released_files_decode_to_llama_cpps_values() {
        let mut seen: Vec<String> = Vec::new();
        for line in include_str!("../tests/fixtures/gguf/quantized-blocks.jsonl").lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let text = |k: &str| v[k].as_str().unwrap().to_string();
            let bytes =
                |k: &str| -> Vec<u8> { text(k).as_bytes().chunks_exact(2).map(|x| u8::from_str_radix(std::str::from_utf8(x).unwrap(), 16).unwrap()).collect() };
            let ty = (0..40).find(|&t| crate::gguf::type_info(t).is_some_and(|i| i.0 == text("type"))).unwrap();
            let want: Vec<f32> = bytes("values").chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            assert!(want.iter().any(|x| *x != 0.0), "{line}");
            same(&decoded(ty, &bytes("blocks")), &want, &format!("{} of {}, {} from value {}", text("type"), text("file"), text("tensor"), v["first"]));
            seen.push(text("type"));
        }
        for ty in [
            "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS",
            "IQ2_S", "IQ1_S", "IQ1_M", "MXFP4",
        ] {
            assert!(seen.iter().any(|s| s == ty), "no block of {ty}");
        }
    }

    #[test]
    fn what_is_not_whole_blocks_or_not_a_type_decoded_is_left() {
        let mut v = vec![1.0];
        assert!(
            !dequantize(Q4_K, &[0; 143], &mut v)
                && !dequantize(35, &[0; 66], &mut v)
                && !dequantize(MXFP4, &[0; 16], &mut v)
                && !dequantize(0, &[0; 4], &mut v)
        );
        assert_eq!(v, [1.0]);
        assert!(dequantize(Q8_0, &[], &mut v) && v == [1.0]);
        // every type's block is the table's (src/gguf.rs)
        for ty in [Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, MXFP4] {
            let (values, size) = block(ty).unwrap();
            let (name, v, s) = crate::gguf::type_info(ty).unwrap();
            assert_eq!((values as u64, size as u64), (v, s), "{name}");
            assert!(NAMES.contains(name), "{name}");
            let mut out = Vec::new();
            assert!(dequantize(ty, &vec![0x5a; 3 * size], &mut out) && out.len() == 3 * values, "{name}");
        }
    }
}
