//! llama.cpp's quantized tensor types, decoded: a tensor's blocks to the f32 values llama.cpp computes from them (its dequantization, operation for
//! operation in f32, so the values are its bit for bit). `gguf::materialize` stores them as bf16; nothing here runs on the GPU.
//!
//! A block holds 32 values (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL) or 256 (the k-quants and the other IQ types), every value an integer code times a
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
//! | IQ4_NL | 18 | f16 `d`, 16 bytes of codes | `d * LEVELS[c]` |
//! | IQ4_XS | 136 | f16 `d`, 2 bytes of high scale bits, 4 bytes of low ones (eight 6-bit scales, one a 32 values), 128 bytes of codes | `(d * (scale - 32)) * LEVELS[c]` |
//! | IQ3_XXS | 98 | f16 `d`, 64 bytes of point indexes (two a group of 8 values), eight 32-bit numbers (one a 32 values: a 4-bit scale and four 7-bit sign fields) | `((d * (0.5 + scale)) * 0.5) * level * sign` |
//! | IQ3_S | 110 | f16 `d`, 64 bytes of point indexes' low 8 bits, 8 bytes of their ninth bits, 32 bytes of signs, 4 bytes of 4-bit scales | `(d * (1 + 2 * scale)) * level * sign` |
//!
//! In the 32-value types byte `j`'s low four bits are value `j` and its high four value `j + 16`; IQ4_XS's codes are eight such runs of 16 bytes. Where a
//! k-quant's codes lie is said at each type's function below. The two IQ4 types' four-bit codes are not a level each but an index into the format's 16
//! levels (`LEVELS`), spaced more closely near zero. The IQ3 types' indexes name a point of a grid (`gguf_iq_grids`: four values, each one of eight
//! levels), and every value carries its own sign; IQ3_XXS keeps only even patterns of signs (`signs`). The IQ2 and IQ1 types are not decoded here.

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
pub const IQ3_XXS: u32 = 18;
pub const IQ4_NL: u32 = 20;
pub const IQ3_S: u32 = 21;
pub const IQ4_XS: u32 = 23;

/// The names of the types decoded, as a refusal lists them.
pub const NAMES: &str = "Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS and IQ3_S";

/// The 16 levels an IQ4_NL or IQ4_XS code stands for, each times the block's or the run's scale: the format's, the same in every file (llama.cpp's
/// `kvalues_iq4nl`, ggml/src/ggml-common.h).
const LEVELS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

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
        _ => return None,
    })
}

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// Value `i`'s four bits of a 32-value block's 16 bytes `q`: byte `i`'s low bits for the first 16 values, byte `i - 16`'s high bits for the others.
fn nibble(q: &[u8], i: usize) -> u8 {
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
    for (i, o) in out.iter_mut().enumerate() {
        *o = (b[2 + i] as i8) as f32 * d;
    }
}

/// A 2-bit code of the 64 bytes `q` of a Q2_K or Q3_K block: the 256 values are two halves of 128, a half's 32 bytes each holding four values of it
/// (value `32 * k + l` of the half in bits `2k` and `2k + 1` of byte `l`).
fn two(q: &[u8], i: usize) -> u8 {
    let (h, r) = (i / 128, i % 128);
    (q[h * 32 + r % 32] >> (2 * (r / 32))) & 3
}

/// Q2_K: byte `i / 16` of the first 16 holds the scale (low four bits) and the offset (high four) of value `i`.
fn q2_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(b, 80), half(b, 82));
    for (i, o) in out.iter_mut().enumerate() {
        let s = b[i / 16];
        *o = (d * (s & 15) as f32) * two(&b[16..80], i) as f32 - dmin * (s >> 4) as f32;
    }
}

/// Q3_K: scale `j` of the sixteen (one a 16 values) has its low four bits in the low (j < 8) or high half of byte `j % 8` of the twelve, and its high
/// two in byte `8 + j % 4` at bits `2 * (j / 4)`. A value's third bit is bit `i / 32` of byte `i % 32` of the first 32: set, the code is the two bits;
/// clear, four less.
fn q3_k(b: &[u8], out: &mut [f32]) {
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

/// The 6-bit scale and offset of the 32 values `j` (of eight) of a Q4_K or Q5_K block, from its 12 bytes `s`: the first four have theirs whole in bytes
/// `j` and `j + 4`; the others have their low four bits in byte `j + 4` (the scale's low, the offset's high) and their high two in the two bits bytes
/// `j - 4` and `j` have left.
fn scale_offset(s: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 15) | (s[j - 4] >> 6) << 4, (s[j + 4] >> 4) | (s[j] >> 6) << 4)
    }
}

/// The four bits of value `i` in the 128 bytes `q` of a Q4_K or Q5_K block: each 64 values are 32 bytes, the first 32 values their low bits and the next
/// 32 their high bits.
fn paired(q: &[u8], i: usize) -> u8 {
    let byte = q[i / 64 * 32 + i % 32];
    if i / 32 % 2 == 0 {
        byte & 15
    } else {
        byte >> 4
    }
}

fn q4_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(b, 0), half(b, 2));
    for (i, o) in out.iter_mut().enumerate() {
        let (scale, offset) = scale_offset(&b[4..16], i / 32);
        *o = (d * scale as f32) * paired(&b[16..144], i) as f32 - dmin * offset as f32;
    }
}

/// Q5_K: a value's fifth bit is bit `i / 32` of byte `i % 32` of the 32 before the codes.
fn q5_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(b, 0), half(b, 2));
    for (i, o) in out.iter_mut().enumerate() {
        let (scale, offset) = scale_offset(&b[4..16], i / 32);
        let c = paired(&b[48..176], i) | ((b[16 + i % 32] >> (i / 32)) & 1) << 4;
        *o = (d * scale as f32) * c as f32 - dmin * offset as f32;
    }
}

/// Q6_K: each half of 128 values has 64 bytes of low bits (values 0..32 and 64..96 in the low and high bits of the first 32 bytes, 32..64 and 96..128
/// in those of the next 32) and 32 bytes of high bits (value `32 * k + l` of the half in bits `2k` and `2k + 1` of byte `l`); scale `i / 16` is value
/// `i`'s.
fn q6_k(b: &[u8], out: &mut [f32]) {
    let d = half(b, 208);
    for (i, o) in out.iter_mut().enumerate() {
        let (h, r) = (i / 128, i % 128);
        let (k, l) = (r / 32, r % 32);
        let byte = b[h * 64 + (k % 2) * 32 + l];
        let low = if k < 2 { byte & 15 } else { byte >> 4 };
        let high = (b[128 + h * 32 + l] >> (2 * k)) & 3;
        let scale = b[192 + i / 16] as i8;
        *o = (d * scale as f32) * ((low | high << 4) as i32 - 32) as f32;
    }
}

fn iq4_nl(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (i, o) in out.iter_mut().enumerate() {
        *o = d * LEVELS[nibble(&b[2..], i) as usize] as f32;
    }
}

/// IQ4_XS: the 6-bit scale of the 32 values `j` (of eight) has its low four bits in the low (even `j`) or high half of byte `j / 2` of the four after
/// the two bytes of high bits, and its high two at bits `2 * j` of those two (little-endian); the 32 values' codes are the 16 bytes from `8 + 16 * j`, as a
/// 32-value block's.
fn iq4_xs(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    let high = u16::from_le_bytes([b[2], b[3]]);
    for (j, run) in out.chunks_exact_mut(32).enumerate() {
        let low = (b[4 + j / 2] >> (4 * (j % 2))) & 15;
        let scale = (low as u16 | ((high >> (2 * j)) & 3) << 4) as i32 - 32;
        let dl = d * scale as f32;
        for (i, o) in run.iter_mut().enumerate() {
            *o = dl * LEVELS[nibble(&b[8 + 16 * j..], i) as usize] as f32;
        }
    }
}

/// The eight signs a 7-bit field of an IQ3_XXS or IQ2 block stands for, bit `j` value `j`'s (set: minus): the field's seven, and an eighth that makes
/// the number of minus signs even (the format keeps only such patterns).
fn signs(field: u32) -> u8 {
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
        _ => iq3_s,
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

    /// Blocks cut from the middle of tensors of released quantized files (LFM3-1.7B's Q4_K_M, Q5_K_M, Q8_0 and Q4_0 files; Granite 4.2 3B's Q2_K, Q3_K_M,
    /// Q4_1, Q5_0 and Q5_1 files; A.X-K2's IQ4_XS file, its IQ4_XS and IQ4_NL tensors; Qwen4-35B-A3B's UD-IQ3_XXS file, its IQ3_XXS and IQ3_S
    /// tensors), each with the values llama.cpp's own dequantization gave it (the same file rewritten in F32 by llama-quantize,
    /// benchmarks/gpu/rtx4080s-gguf-quantized-2026-12-06 and benchmarks/gpu/m3-verification-2026-12-10/gguf; for the IQ types ggml's `dequantize_row_*`
    /// of the tensor's bytes, read whole): the same bits, for every type decoded.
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
        for ty in ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS", "IQ3_XXS", "IQ3_S"] {
            assert!(seen.iter().any(|s| s == ty), "no block of {ty}");
        }
    }

    #[test]
    fn what_is_not_whole_blocks_or_not_a_type_decoded_is_left() {
        let mut v = vec![1.0];
        assert!(
            !dequantize(Q4_K, &[0; 143], &mut v) && !dequantize(16, &[0; 66], &mut v) && !dequantize(39, &[0; 17], &mut v) && !dequantize(0, &[0; 4], &mut v)
        );
        assert_eq!(v, [1.0]);
        assert!(dequantize(Q8_0, &[], &mut v) && v == [1.0]);
        // every type's block is the table's (src/gguf.rs)
        for ty in [Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S] {
            let (values, size) = block(ty).unwrap();
            let (name, v, s) = crate::gguf::type_info(ty).unwrap();
            assert_eq!((values as u64, size as u64), (v, s), "{name}");
            assert!(NAMES.contains(name), "{name}");
            let mut out = Vec::new();
            assert!(dequantize(ty, &vec![0x5a; 3 * size], &mut out) && out.len() == 3 * values, "{name}");
        }
    }
}
