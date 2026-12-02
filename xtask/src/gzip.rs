//! gzip read as Python's gzip module reads it (RFC 1950-1952: the members one after another, zero padding after the last, each member's CRC-32 and
//! length checked), with DEFLATE's errors where zlib has them; and gzip written with stored blocks, for the tests.

/// Why a gzip stream was not read: the compressed data is not DEFLATE (zlib.error), or the file is not gzip, is cut short or fails its check
/// (Python's BadGzipFile, EOFError).
#[derive(Debug, PartialEq)]
pub enum Bad {
    Deflate(&'static str),
    Gzip(&'static str),
}

struct Bits<'a> {
    s: &'a [u8],
    at: usize,
    bit: u32,
    nbits: u32,
}

impl Bits<'_> {
    fn need(&mut self, n: u32) -> Result<(), Bad> {
        while self.nbits < n {
            let b = *self.s.get(self.at).ok_or(Bad::Gzip("Compressed file ended before the end-of-stream marker was reached"))?;
            self.at += 1;
            self.bit |= u32::from(b) << self.nbits;
            self.nbits += 8;
        }
        Ok(())
    }

    fn take(&mut self, n: u32) -> Result<u32, Bad> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = self.bit & ((1u32 << n) - 1);
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }

    /// To the next byte: the bits left in this one dropped.
    fn align(&mut self) {
        let drop = self.nbits % 8;
        self.bit >>= drop;
        self.nbits -= drop;
    }
}

/// A canonical Huffman code: the count of codes of each length and the symbols in code order.
struct Huff {
    count: [u16; 16],
    symbol: Vec<u16>,
}

impl Huff {
    /// The code of these lengths, as zlib's inflate_table takes it: over-subscribed refused; incomplete refused but where the code is a single one of
    /// length 1 (`one_ok`: lengths and distances, not the code lengths' code).
    fn new(lengths: &[u8], one_ok: bool) -> Result<Huff, Bad> {
        let mut count = [0u16; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        let max = (1..16).rev().find(|&l| count[l] > 0).unwrap_or(0);
        let mut symbol = vec![0u16; lengths.len()];
        if max == 0 {
            // (no symbols at all: a table that decodes nothing, which zlib allows)
            return Ok(Huff { count, symbol: Vec::new() });
        }
        let mut left: i32 = 1;
        for &c in &count[1..16] {
            left <<= 1;
            left -= i32::from(c);
            if left < 0 {
                return Err(Bad::Deflate("invalid code lengths set"));
            }
        }
        if left > 0 && (!one_ok || max != 1) {
            return Err(Bad::Deflate("invalid code lengths set"));
        }
        let mut offs = [0u16; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + count[l];
        }
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Huff { count, symbol })
    }

    fn decode(&self, b: &mut Bits, what: &'static str) -> Result<u16, Bad> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.take(1)? as i32;
            let count = i32::from(self.count[len]);
            if code - count < first {
                return self.symbol.get((index + (code - first)) as usize).copied().ok_or(Bad::Deflate(what));
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(Bad::Deflate(what))
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] =
    [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// One raw DEFLATE stream from `b` into `out` (which may hold earlier members' bytes: a distance reaches back into this stream alone), stopping
/// once `out` holds more than `limit` bytes.
fn inflate(b: &mut Bits, out: &mut Vec<u8>, limit: usize) -> Result<(), Bad> {
    let start = out.len();
    loop {
        let last = b.take(1)?;
        match b.take(2)? {
            0 => {
                b.align();
                let len = b.take(16)?;
                let nlen = b.take(16)?;
                if len != !nlen & 0xffff {
                    return Err(Bad::Deflate("invalid stored block lengths"));
                }
                for _ in 0..len {
                    out.push(b.take(8)? as u8);
                }
            }
            t @ (1 | 2) => {
                let (lit, dist) = if t == 1 {
                    let mut l = [8u8; 288];
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    (Huff::new(&l, true)?, Huff::new(&[5u8; 32], true)?)
                } else {
                    let (nlen, ndist, ncode) = (b.take(5)? as usize + 257, b.take(5)? as usize + 1, b.take(4)? as usize + 4);
                    if nlen > 286 || ndist > 30 {
                        return Err(Bad::Deflate("too many length or distance symbols"));
                    }
                    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in &ORDER[..ncode] {
                        cl[o] = b.take(3)? as u8;
                    }
                    let code = Huff::new(&cl, false)?;
                    let mut lengths = vec![0u8; nlen + ndist];
                    let mut i = 0;
                    while i < nlen + ndist {
                        let sym = code.decode(b, "invalid code lengths set")?;
                        let (val, rep) = match sym {
                            0..=15 => (sym as u8, 1),
                            16 => {
                                let prev = *lengths[..i].last().ok_or(Bad::Deflate("invalid bit length repeat"))?;
                                (prev, 3 + b.take(2)? as usize)
                            }
                            17 => (0, 3 + b.take(3)? as usize),
                            _ => (0, 11 + b.take(7)? as usize),
                        };
                        if i + rep > nlen + ndist {
                            return Err(Bad::Deflate("invalid bit length repeat"));
                        }
                        lengths[i..i + rep].fill(val);
                        i += rep;
                    }
                    if lengths[256] == 0 {
                        return Err(Bad::Deflate("invalid code -- missing end-of-block"));
                    }
                    (Huff::new(&lengths[..nlen], true)?, Huff::new(&lengths[nlen..], true)?)
                };
                loop {
                    let sym = lit.decode(b, "invalid literal/lengths set")?;
                    match sym {
                        0..=255 => out.push(sym as u8),
                        256 => break,
                        257..=285 => {
                            let s = (sym - 257) as usize;
                            let len = LBASE[s] as usize + b.take(u32::from(LEXT[s]))? as usize;
                            let d = dist.decode(b, "invalid distances set")? as usize;
                            if d >= 30 {
                                return Err(Bad::Deflate("invalid distance code"));
                            }
                            let back = DBASE[d] as usize + b.take(u32::from(DEXT[d]))? as usize;
                            if back > out.len() - start {
                                return Err(Bad::Deflate("invalid distance too far back"));
                            }
                            for _ in 0..len {
                                out.push(out[out.len() - back]);
                            }
                        }
                        _ => return Err(Bad::Deflate("invalid literal/length code")),
                    }
                    if out.len() > limit {
                        return Ok(());
                    }
                }
            }
            _ => return Err(Bad::Deflate("invalid block type")),
        }
        if out.len() > limit || last == 1 {
            return Ok(());
        }
    }
}

/// gzip.GzipFile(fileobj=...).read(limit + 1): the members' data, at most `limit + 1` bytes of it (a member cut there is not checked further).
pub fn read(data: &[u8], limit: usize) -> Result<Vec<u8>, Bad> {
    let (mut out, mut at) = (Vec::new(), 0usize);
    loop {
        // (after a member: zero bytes may pad the file; then the end, or another member)
        if at > 0 {
            while data.get(at) == Some(&0) {
                at += 1;
            }
        }
        if at == data.len() {
            return Ok(out);
        }
        let h = &data[at..];
        if h.len() < 2 {
            return Err(Bad::Gzip("Not a gzipped file"));
        }
        if h[..2] != [0x1f, 0x8b] {
            return Err(Bad::Gzip("Not a gzipped file"));
        }
        if h.len() < 10 {
            return Err(Bad::Gzip("Compressed file ended before the end-of-stream marker was reached"));
        }
        if h[2] != 8 {
            return Err(Bad::Gzip("Unknown compression method"));
        }
        let flags = h[3];
        let mut p = 10;
        let short = Bad::Gzip("Compressed file ended before the end-of-stream marker was reached");
        if flags & 4 != 0 {
            let n = h.get(p..p + 2).ok_or(Bad::Gzip("Compressed file ended before the end-of-stream marker was reached"))?;
            p += 2 + usize::from(u16::from_le_bytes([n[0], n[1]]));
        }
        for flag in [8, 16] {
            if flags & flag != 0 {
                p += 1 + h
                    .get(p..)
                    .and_then(|r| r.iter().position(|&c| c == 0))
                    .ok_or(Bad::Gzip("Compressed file ended before the end-of-stream marker was reached"))?;
            }
        }
        if flags & 2 != 0 {
            p += 2;
        }
        if p > h.len() {
            return Err(short);
        }
        let mut b = Bits { s: h, at: p, bit: 0, nbits: 0 };
        let begin = out.len();
        inflate(&mut b, &mut out, limit)?;
        if out.len() > limit {
            out.truncate(limit + 1);
            return Ok(out);
        }
        let tail = h.get(b.at..b.at + 8).ok_or(Bad::Gzip("Compressed file ended before the end-of-stream marker was reached"))?;
        let crc = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        let size = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
        if crc != crate::wheel::crc32(&out[begin..]) {
            return Err(Bad::Gzip("CRC check failed"));
        }
        if size != (out.len() - begin) as u32 {
            return Err(Bad::Gzip("Incorrect length of data produced"));
        }
        at += b.at + 8;
    }
}

/// A gzip member of `data` in stored blocks (no compression), with no name and time 0.
#[cfg(test)]
pub fn write(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
    let chunks: Vec<&[u8]> = if data.is_empty() { vec![&[][..]] } else { data.chunks(65535).collect() };
    for (i, c) in chunks.iter().enumerate() {
        out.push(u8::from(i + 1 == chunks.len()));
        out.extend((c.len() as u16).to_le_bytes());
        out.extend((!(c.len() as u16)).to_le_bytes());
        out.extend(*c);
    }
    out.extend(crate::wheel::crc32(data).to_le_bytes());
    out.extend((data.len() as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stored members read back, several members and their padding, and the errors Python's gzip and zlib have.
    #[test]
    fn reads_what_gzip_writes() {
        let text: Vec<u8> = (0..200_000u32).flat_map(|i| format!("line {} of {}\n", i % 977, i / 3).into_bytes()).collect();
        for data in [&text[..], b"", b"a"] {
            assert_eq!(read(&write(data), usize::MAX - 1).unwrap(), data);
        }
        // (two members and zero padding)
        let two = [write(b"one "), write(b"two"), vec![0; 7]].concat();
        assert_eq!(read(&two, 100).unwrap(), b"one two");
        assert_eq!(read(&two, 3).unwrap(), b"one ");
        assert_eq!(read(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x07", 100), Err(Bad::Deflate("invalid block type")));
        assert_eq!(read(b"PK\x03\x04", 100), Err(Bad::Gzip("Not a gzipped file")));
        let mut bad = write(b"hello");
        let n = bad.len();
        bad[n - 8] ^= 1;
        assert_eq!(read(&bad, 100), Err(Bad::Gzip("CRC check failed")));
        assert_eq!(read(&write(b"hello")[..12], 100), Err(Bad::Gzip("Compressed file ended before the end-of-stream marker was reached")));
        assert_eq!(read(&[write(b"x"), b"junk".to_vec()].concat(), 100), Err(Bad::Gzip("Not a gzipped file")));
    }

    /// Streams the system's gzip made (fixed and dynamic Huffman blocks, distances across the window), read as `gzip -dc` reads them.
    #[test]
    fn reads_the_systems_gzip() {
        let Ok(gzip) = std::process::Command::new("gzip").arg("--version").output() else { return };
        if !gzip.status.success() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("xtask-gzip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let samples: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"a".to_vec(),
            (0..100_000).map(|i| b"abcabcabd"[i % 9]).collect(),
            (0..300_000).map(|_| rnd()).collect(),
            (0..400_000u32).flat_map(|i| format!("{} {}\n", i % 31, i % 4093).into_bytes()).collect(),
            std::fs::read(crate::repo().join("Cargo.lock")).unwrap(),
        ];
        for (i, s) in samples.iter().enumerate() {
            for level in ["-1", "-6", "-9"] {
                let p = dir.join(format!("s{i}"));
                std::fs::write(&p, s).unwrap();
                let out = std::process::Command::new("gzip").args([level, "-c", "-n"]).arg(&p).output().unwrap();
                assert!(out.status.success());
                assert_eq!(&read(&out.stdout, usize::MAX - 1).unwrap(), s, "sample {i} at gzip {level}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
