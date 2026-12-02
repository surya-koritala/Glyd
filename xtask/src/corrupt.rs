//! One mutation of a file, for the round trip's corruption checks (scripts/verify_roundtrip.sh): a bit flipped, a byte overwritten, the file cut short,
//! or up to 63 bytes from some point replaced; which, and where, chosen by the seed.
//!
//!     cargo xtask corrupt IN OUT SEED
//!
//! The choices are those of the Python that verify_roundtrip.sh held (through v0.35.1), `random.Random(SEED)`: CPython's Mersenne Twister, seeded and
//! drawn from the way CPython does it, so a seed corrupts a file the same way it did.

use crate::{fail, usage, Res};

const N: usize = 624;

/// CPython's random.Random: MT19937, seeded from an integer by init_by_array.
pub struct Mt {
    mt: [u32; N],
    i: usize,
}

impl Mt {
    pub fn new(seed: u64) -> Mt {
        let mut mt = [0u32; N];
        mt[0] = 19650218;
        for i in 1..N {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        // (the seed's magnitude as 32-bit words, the low one first; 0 is one word)
        let mut key: Vec<u32> = Vec::new();
        let mut s = seed;
        while s > 0 {
            key.push(s as u32);
            s >>= 32;
        }
        if key.is_empty() {
            key.push(0);
        }
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..N.max(key.len()) {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525)).wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        mt[0] = 0x8000_0000;
        Mt { mt, i: N }
    }

    fn next_u32(&mut self) -> u32 {
        if self.i >= N {
            for k in 0..N {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % N] & 0x7fff_ffff);
                self.mt[k] = self.mt[(k + 397) % N] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.mt[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// getrandbits(k), k at most 32.
    fn bits(&mut self, k: u32) -> u64 {
        if k == 0 {
            0
        } else {
            u64::from(self.next_u32() >> (32 - k))
        }
    }

    /// randrange(n): `_randbelow_with_getrandbits`, n from 1 to 2^32.
    pub fn below(&mut self, n: u64) -> u64 {
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.bits(k);
            if r < n {
                return r;
            }
        }
    }
}

/// The mutation of `d` for this seed.
pub fn mutate(mut d: Vec<u8>, seed: u64) -> Res<Vec<u8>> {
    let mut r = Mt::new(seed);
    let len = d.len() as u64;
    if len == 0 || len > 1 << 32 {
        return Err(fail("corrupt: the file is empty or 4 GiB or more"));
    }
    match r.below(4) {
        0 => {
            let i = r.below(len) as usize;
            d[i] ^= 1 << r.below(8);
        }
        1 => {
            let i = r.below(len) as usize;
            d[i] = r.below(256) as u8;
        }
        2 => d.truncate(r.below(len) as usize),
        _ => {
            let i = r.below(len) as usize;
            let n = 1 + r.below(63) as usize;
            let new: Vec<u8> = (0..n).map(|_| r.below(256) as u8).collect();
            let end = (i + n).min(d.len());
            d.splice(i..end, new);
        }
    }
    Ok(d)
}

pub fn main(args: &[String]) -> Res<()> {
    let [src, dst, seed] = args else { return Err(usage("usage: cargo xtask corrupt IN OUT SEED")) };
    let seed: u64 = seed.parse().map_err(|_| usage(format!("corrupt: {seed} is not a seed (a whole number)")))?;
    let d = std::fs::read(src).map_err(|e| fail(format!("{src}: {e}")))?;
    std::fs::write(dst, mutate(d, seed)?).map_err(|e| fail(format!("{dst}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// random.Random(seed)'s first draws, as CPython gives them (getrandbits(32) five times; run once).
    #[test]
    fn draws_as_cpython() {
        let firsts = |seed: u64| {
            let mut m = Mt::new(seed);
            [0; 5].map(|_| m.bits(32))
        };
        assert_eq!(firsts(1), [577090037, 2444712010, 3639700191, 3445702192, 3280387012]);
        assert_eq!(firsts(0), [3626764237, 1654615998, 3255389356, 3823568514, 1806341205]);
        assert_eq!(firsts(1 << 40), [445128065, 1517081360, 2880015531, 282029048, 1832466665]);
        let mut m = Mt::new(8);
        assert_eq!([0; 8].map(|_| m.below(1000)), [232, 379, 985, 384, 129, 197, 721, 44]);
    }

    /// Every seed of 1 to 64 on files of several lengths: the bytes the script's Python wrote (their lengths and digests here, recorded from it once).
    #[test]
    fn mutates_as_the_script_did() {
        let data = |n: usize| -> Vec<u8> { (0..n).map(|i| (i * 7 + i / 13) as u8).collect() };
        let mut got = String::new();
        for n in [1usize, 2, 63, 1000, 70_000] {
            for seed in 1..=64u64 {
                let m = mutate(data(n), seed).unwrap();
                got += &format!("{n} {seed} {} {}\n", m.len(), &crate::sha256::hex(&m)[..16]);
            }
        }
        let want = crate::record::read(&crate::record::folder("corrupt").join("mutations.txt"));
        assert_eq!(got, want.one("OUT"));
    }
}
