//! A request's body sent in chunks (`Transfer-Encoding: chunked`, RFC 9112 7.1), read as it comes: what a proxy sends that rewrites a body on its way or passes
//! one on as it reads it (Envoy, which llm-d's router and the Gateway API's inference gateways are built on), and a client that streams its own.
//!
//! The end of such a body is where its last chunk is, so a reader that is lenient about a line and one in front of it that is not take two requests for one
//! (request smuggling). Every line is therefore read as the grammar has it and no other way: a size of hexadecimal digits alone, CRLF at the end of each line and
//! of each chunk, no CR, LF or NUL inside a line; the rest is refused, and the connection with it.

use super::Rejected;

/// The longest line of a size, its extensions with it (they are read past: no client of a model sends one, and the RFC has a reader pass over those it does not know).
const MAX_LINE: usize = 256;
/// The bytes the trailers after the last chunk may be, together: they are read past too.
const MAX_TRAILERS: usize = 8 << 10;

/// Where in a body the next byte is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum At {
    /// The line of a chunk's size.
    Size,
    /// Inside a chunk, with so many bytes of it to come.
    Data(usize),
    /// The CRLF after a chunk.
    Close,
    /// The lines after the last chunk, with so many bytes left to them.
    Trailers(usize),
    End,
}

/// The reader of one body.
pub struct Chunked {
    at: At,
}

fn bad(why: &str) -> Rejected {
    (400, format!("the request's chunked body is not one: {why}"))
}

/// The first line of `b`, without its CRLF, where all of it is there: refused past `most` bytes, and where a CR, LF or NUL is in it that does not end it.
fn line(b: &[u8], most: usize) -> Result<Option<&[u8]>, Rejected> {
    match b.iter().position(|&c| matches!(c, b'\r' | b'\n' | 0)) {
        Some(p) if p > most => Err(bad("a line is too long")),
        Some(p) if b[p] == b'\r' && p + 1 == b.len() => Ok(None),
        Some(p) if b[p] == b'\r' && b[p + 1] == b'\n' => Ok(Some(&b[..p])),
        Some(_) => Err(bad("a line does not end in CRLF, or holds a CR, LF or NUL")),
        None if b.len() > most => Err(bad("a line is too long")),
        None => Ok(None),
    }
}

/// A chunk's size from its line: hexadecimal digits alone, then nothing or its extensions.
fn size(l: &[u8]) -> Result<usize, Rejected> {
    let digits = &l[..l.iter().position(|&c| c == b';').unwrap_or(l.len())];
    if digits.is_empty() || digits.len() > 15 || !digits.iter().all(u8::is_ascii_hexdigit) {
        return Err(bad("a chunk's size is hexadecimal digits"));
    }
    std::str::from_utf8(digits).ok().and_then(|t| usize::from_str_radix(t, 16).ok()).ok_or_else(|| bad("a chunk's size is too large"))
}

impl Chunked {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Chunked { at: At::Size }
    }

    /// The next of the body: what `raw` holds of it taken out of it and put to `body`, which holds `most` bytes at the largest (a chunk that would pass it is
    /// refused by its size, before a byte of it is held). Whether the body is at its end: what is left in `raw` then is the next request's.
    pub fn take(&mut self, raw: &mut Vec<u8>, body: &mut Vec<u8>, most: usize) -> Result<bool, Rejected> {
        let mut used = 0;
        let out = loop {
            let b = &raw[used..];
            match self.at {
                At::Size => match line(b, MAX_LINE) {
                    Err(e) => break Err(e),
                    Ok(None) => break Ok(false),
                    Ok(Some(l)) => match size(l) {
                        Err(e) => break Err(e),
                        Ok(n) if n > most.saturating_sub(body.len()) => {
                            break Err((413, format!("the request's body is over {}", super::body_bound(most))));
                        }
                        Ok(n) => {
                            used += l.len() + 2;
                            self.at = if n == 0 { At::Trailers(MAX_TRAILERS) } else { At::Data(n) };
                        }
                    },
                },
                At::Data(n) => {
                    let k = n.min(b.len());
                    body.extend_from_slice(&b[..k]);
                    used += k;
                    if k < n {
                        self.at = At::Data(n - k);
                        break Ok(false);
                    }
                    self.at = At::Close;
                }
                At::Close => match b {
                    [b'\r', b'\n', ..] => {
                        used += 2;
                        self.at = At::Size;
                    }
                    [] | [b'\r'] => break Ok(false),
                    _ => break Err(bad("a chunk is longer than its size says")),
                },
                At::Trailers(left) => match line(b, left) {
                    Err(e) => break Err(e),
                    Ok(None) => break Ok(false),
                    Ok(Some(l)) => {
                        used += l.len() + 2;
                        self.at = if l.is_empty() { At::End } else { At::Trailers(left - l.len()) };
                    }
                },
                At::End => break Ok(true),
            }
        };
        raw.drain(..used);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `raw` read in pieces of `by` bytes, the body bounded by `most`: the body, and what was left after its end.
    fn read(raw: &[u8], by: usize, most: usize) -> Result<Option<(Vec<u8>, Vec<u8>)>, u16> {
        let (mut c, mut held, mut body) = (Chunked::new(), Vec::new(), Vec::new());
        for (i, piece) in raw.chunks(by).enumerate() {
            held.extend_from_slice(piece);
            if c.take(&mut held, &mut body, most).map_err(|e| e.0)? {
                held.extend_from_slice(&raw[((i + 1) * by).min(raw.len())..]);
                return Ok(Some((body, held)));
            }
        }
        Ok(None)
    }

    /// A body is the same however its bytes come, the chunk extensions and the trailers read past, and what follows it is left for the next request.
    #[test]
    fn a_chunked_body_is_read_however_its_bytes_come() {
        let raw = b"5\r\nhello\r\n00A;name=\"v\"\r\n, wor\r\nld!\r\n0\r\nX-Sum: 1\r\n\r\nGET / HTTP/1.1\r\n";
        for by in 1..=raw.len() {
            let (body, rest) = read(raw, by, 64).unwrap().unwrap();
            assert_eq!((&body[..], &rest[..]), (&b"hello, wor\r\nld!"[..], &b"GET / HTTP/1.1\r\n"[..]), "in pieces of {by}");
        }
        assert_eq!(read(b"0\r\n\r\n", 1, 0), Ok(Some((vec![], vec![]))), "an empty body");
        for cut in ["", "5", "5\r", "5\r\nhel", "5\r\nhello", "5\r\nhello\r", "5\r\nhello\r\n", "0\r\n", "0\r\nX: 1\r\n", "0\r\n\r"] {
            assert_eq!(read(cut.as_bytes(), 1, 64), Ok(None), "{cut:?} is not whole");
        }
    }

    /// What another reader could take another way is refused, in one piece or a byte at a time; and a body past the bound by the size its chunk says.
    #[test]
    fn a_chunked_body_that_is_not_one_is_refused() {
        let long = format!("5;{}\r\nhello\r\n0\r\n\r\n", "x".repeat(MAX_LINE));
        let trailers = format!("0\r\n{}\r\n", "X: 1\r\n".repeat(MAX_TRAILERS));
        for raw in [
            "5\nhello\r\n0\r\n\r\n",
            "5\r\nhello\n0\r\n\r\n",
            "5\r\nhello0\r\n\r\n",
            "5\r\nhelloo\r\n0\r\n\r\n",
            "5;a\nb\r\nhello\r\n0\r\n\r\n",
            "5;a\rb\r\nhello\r\n0\r\n\r\n",
            "5\0\r\nhello\r\n0\r\n\r\n",
            "0x5\r\nhello\r\n0\r\n\r\n",
            "+5\r\nhello\r\n0\r\n\r\n",
            "-5\r\nhello\r\n0\r\n\r\n",
            " 5\r\nhello\r\n0\r\n\r\n",
            "5 \r\nhello\r\n0\r\n\r\n",
            "\r\nhello\r\n0\r\n\r\n",
            ";a\r\nhello\r\n0\r\n\r\n",
            "00000000000000005\r\nhello\r\n0\r\n\r\n",
            "0\r\nX: 1\nY: 2\r\n\r\n",
            "0\r\n\n",
            &long,
            &trailers,
        ] {
            for by in [1, 7, raw.len()] {
                assert_eq!(read(raw.as_bytes(), by, 64), Err(400), "{:?} in pieces of {by}", &raw[..raw.len().min(40)]);
            }
        }
        for raw in ["41\r\n", "40\r\n0123456789012345678901234567890123456789012345678901234567890123\r\n1\r\n", "fffffffffffffff\r\n"] {
            assert_eq!(read(raw.as_bytes(), raw.len(), 64), Err(413), "{raw:?}");
        }
    }
}
