//! A conversation's KV blocks sent from one engine to another (#201): the transport a second machine takes a prompt's blocks over instead of running the
//! prompt again. What crosses is what a KV file holds (src/server/kvfile.rs: the header that says whose blocks they are, the tokens, then each block as the
//! host tier holds it, lossless 12-bit pages as they are, so a transfer is bit for bit), cut into frames so that a receiver checks the header before it
//! takes a block, places each block as it comes and never holds the whole transfer, and the sender learns that every block was placed.
//!
//! `KvTransport` is the sender's side, the same for every way of carrying the bytes: `register` a transfer (the header and the tokens: the peer accepts
//! it, or refuses it and says why), `post` each block by its name, `complete` (the peer's word that it holds them all, the bytes' checksum compared).
//! `Wire` carries it over any stream: a TCP socket (`dial`), or TLS over one (`dial` with the authorities of `--tls-ca`, the certificate checked for the
//! name asked; the receiving side is the server's own TLS, `tls::Tls::blocking`). A transport over RDMA is another implementation of the trait.
//!
//! The frames, all numbers little-endian:
//!
//! ```text
//! sender    "GLYDKW\r\n", version u32 (1), header length u32 and header (the KV file's JSON), token count u32 and tokens (u32 each)
//! receiver  answer: status u8 (0 accepted, 1 refused), words' length u16 and words (why, where refused)
//! sender    for each block: 1 (u8), name u128, bytes' length u32 and bytes, states' length u32 (0xFFFFFFFF: none) and states
//! sender    2 (u8), block count u32, SHA-256 (32 bytes) of every byte sent before this frame
//! receiver  answer: status u8, words; accepted: the blocks placed (u32) follow
//! ```
//!
//! `receive` takes no length from the stream past its bounds (`Limits`), allocates a block only after its length is within them, and refuses anything
//! else in words; a refusal is sent to the peer where the stream still takes it.

use super::kvfile::{Block, Header, MAX_TOKENS};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

pub const MAGIC: &[u8; 8] = b"GLYDKW\r\n";
pub const VERSION: u32 = 1;
const MAX_HEADER: usize = 64 << 10;
const NO_STATES: u32 = u32::MAX;
const BLOCK: u8 = 1;
const DONE: u8 = 2;
const ACCEPTED: u8 = 0;
const REFUSED: u8 = 1;
/// The most bytes of a refusal's words on the wire.
const MAX_WORDS: usize = 1024;

/// What a receiver takes of one transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The most bytes of one block's pages, and of its states.
    pub block_bytes: usize,
    /// The most bytes of a whole transfer's blocks.
    pub total_bytes: u64,
}

impl Default for Limits {
    /// A block of 16 tokens of the largest models this engine serves is a few megabytes: 64 MiB a block, 64 GiB a transfer.
    fn default() -> Self {
        Limits { block_bytes: 64 << 20, total_bytes: 64 << 30 }
    }
}

/// What a finished transfer moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub blocks: u32,
    /// The bytes of the blocks' pages and states.
    pub bytes: u64,
}

/// The sender's side of a transfer of KV blocks, whatever carries the bytes.
pub trait KvTransport {
    /// Registers a transfer with the peer: whose blocks they are (`header`) and the tokens they hold (a multiple of the header's `block_tokens`). Err: the
    /// peer's refusal in its words (another model, revision, level or form), or the stream's failure.
    fn register(&mut self, header: &Header, tokens: &[u32]) -> Result<(), String>;
    /// Posts one block by its name, in the chain's order. At most as many as the registered tokens' blocks.
    fn post(&mut self, block: &Block) -> Result<(), String>;
    /// Ends the transfer and waits for the peer's word: every registered block placed and the bytes' checksum the peer's own.
    fn complete(&mut self) -> Result<Receipt, String>;
}

/// `KvTransport` over a stream: a TCP socket, TLS over one, or anything read and written in order.
pub struct Wire<S: Read + Write> {
    s: S,
    sum: Sha256,
    /// The blocks the registered tokens make; None before `register`.
    want: Option<u32>,
    sent: u32,
    bytes: u64,
}

fn io(what: &str, e: std::io::Error) -> String {
    format!("{what}: {e}")
}

impl<S: Read + Write> Wire<S> {
    pub fn new(s: S) -> Self {
        Wire { s, sum: Sha256::new(), want: None, sent: 0, bytes: 0 }
    }

    /// The stream, for what follows the transfer.
    pub fn into_inner(self) -> S {
        self.s
    }

    fn send(&mut self, b: &[u8]) -> Result<(), String> {
        self.sum.update(b);
        self.s.write_all(b).map_err(|e| io("the transfer's stream", e))
    }

    /// The peer's answer: Ok where it accepted, its words where it refused.
    fn answer(&mut self) -> Result<(), String> {
        self.s.flush().map_err(|e| io("the transfer's stream", e))?;
        let mut head = [0u8; 3];
        self.s.read_exact(&mut head).map_err(|e| io("the peer's answer", e))?;
        let n = u16::from_le_bytes([head[1], head[2]]) as usize;
        if n > MAX_WORDS {
            return Err(format!("the peer's answer is {n} bytes of words, past {MAX_WORDS}"));
        }
        let mut words = vec![0u8; n];
        self.s.read_exact(&mut words).map_err(|e| io("the peer's answer", e))?;
        match head[0] {
            ACCEPTED => Ok(()),
            REFUSED => Err(format!("the peer refused the transfer: {}", String::from_utf8_lossy(&words))),
            other => Err(format!("the peer's answer has status {other}, which is none of this transport's")),
        }
    }
}

impl<S: Read + Write> KvTransport for Wire<S> {
    fn register(&mut self, header: &Header, tokens: &[u32]) -> Result<(), String> {
        if self.want.is_some() {
            return Err("a transfer is registered on this stream already".into());
        }
        let per = header.block_tokens as usize;
        if per == 0 || tokens.len() % per != 0 || tokens.len() > MAX_TOKENS {
            return Err(format!("{} tokens are not whole blocks of {per}, or are past {MAX_TOKENS}", tokens.len()));
        }
        let json = header.json();
        if json.len() > MAX_HEADER {
            return Err(format!("the header is {} bytes, past {MAX_HEADER}", json.len()));
        }
        let mut o = Vec::with_capacity(24 + json.len() + 4 * tokens.len());
        o.extend_from_slice(MAGIC);
        o.extend_from_slice(&VERSION.to_le_bytes());
        o.extend_from_slice(&(json.len() as u32).to_le_bytes());
        o.extend_from_slice(json.as_bytes());
        o.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        for t in tokens {
            o.extend_from_slice(&t.to_le_bytes());
        }
        self.send(&o)?;
        self.answer()?;
        self.want = Some((tokens.len() / per) as u32);
        Ok(())
    }

    fn post(&mut self, block: &Block) -> Result<(), String> {
        let want = self.want.ok_or("no transfer is registered on this stream")?;
        if self.sent >= want {
            return Err(format!("the registered tokens make {want} blocks, and all are posted"));
        }
        let states = block.states.as_deref();
        if block.bytes.len() >= NO_STATES as usize || states.is_some_and(|s| s.len() >= NO_STATES as usize) {
            return Err("a block's bytes are past 32 bits of length".into());
        }
        let mut head = Vec::with_capacity(21);
        head.push(BLOCK);
        head.extend_from_slice(&block.key.to_le_bytes());
        head.extend_from_slice(&(block.bytes.len() as u32).to_le_bytes());
        self.send(&head)?;
        self.send(&block.bytes)?;
        match states {
            Some(s) => {
                self.send(&(s.len() as u32).to_le_bytes())?;
                self.send(s)?;
            }
            None => self.send(&NO_STATES.to_le_bytes())?,
        }
        self.sent += 1;
        self.bytes += (block.bytes.len() + states.map_or(0, <[u8]>::len)) as u64;
        Ok(())
    }

    fn complete(&mut self) -> Result<Receipt, String> {
        let want = self.want.ok_or("no transfer is registered on this stream")?;
        if self.sent != want {
            return Err(format!("{} of the transfer's {want} blocks are posted", self.sent));
        }
        let sum: [u8; 32] = self.sum.clone().finalize().into();
        let mut o = Vec::with_capacity(37);
        o.push(DONE);
        o.extend_from_slice(&self.sent.to_le_bytes());
        o.extend_from_slice(&sum);
        self.s.write_all(&o).map_err(|e| io("the transfer's stream", e))?;
        self.answer()?;
        let mut placed = [0u8; 4];
        self.s.read_exact(&mut placed).map_err(|e| io("the peer's answer", e))?;
        let placed = u32::from_le_bytes(placed);
        if placed != self.sent {
            return Err(format!("the peer placed {placed} of the transfer's {} blocks", self.sent));
        }
        self.want = None;
        Ok(Receipt { blocks: self.sent, bytes: self.bytes })
    }
}

/// The receiving side's reads, each one into the checksum.
struct In<'a, S: Read + Write> {
    s: &'a mut S,
    sum: Sha256,
}

impl<S: Read + Write> In<'_, S> {
    fn take(&mut self, n: usize, what: &str) -> Result<Vec<u8>, String> {
        let mut b = vec![0u8; n];
        self.s.read_exact(&mut b).map_err(|e| format!("the transfer ends inside {what}: {e}"))?;
        self.sum.update(&b);
        Ok(b)
    }

    fn u32(&mut self, what: &str) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().expect("4 bytes")))
    }

    fn say(&mut self, status: u8, words: &str) -> std::io::Result<()> {
        // (cut at a character's start, within the bound)
        let mut end = words.len().min(MAX_WORDS);
        while !words.is_char_boundary(end) {
            end -= 1;
        }
        let mut o = vec![status];
        o.extend_from_slice(&(end as u16).to_le_bytes());
        o.extend_from_slice(&words.as_bytes()[..end]);
        self.s.write_all(&o)?;
        self.s.flush()
    }
}

/// One transfer read from `s`: its header and tokens given to `accept` (Err: the transfer is refused with those words, which the sender is told), then
/// each block given to `place` as it comes, then the sender told that all were placed. Err: why the transfer is not whole (the words also sent to the
/// peer where the stream takes them); blocks placed before a failure stay where `place` put them, each a block of the registered chain under its own name.
pub fn receive<S: Read + Write>(
    s: &mut S,
    limits: Limits,
    accept: impl FnOnce(&Header, &[u32]) -> Result<(), String>,
    mut place: impl FnMut(Block) -> Result<(), String>,
) -> Result<Receipt, String> {
    let mut r = In { s, sum: Sha256::new() };
    let out = (|| {
        let mark = r.take(MAGIC.len(), "the mark")?;
        if mark != MAGIC {
            return Err("not a KV transfer of this engine's (no GLYDKW mark)".to_string());
        }
        let version = r.u32("the version")?;
        if version != VERSION {
            return Err(format!("the transfer is of version {version}; this engine reads version {VERSION}"));
        }
        let hlen = r.u32("the header's length")? as usize;
        if hlen > MAX_HEADER {
            return Err(format!("the header is {hlen} bytes, past {MAX_HEADER}"));
        }
        let header = Header::of(&String::from_utf8(r.take(hlen, "the header")?).map_err(|_| "the header is not UTF-8".to_string())?)?;
        if header.block_tokens == 0 {
            return Err("the header's block_tokens is 0".into());
        }
        let n = r.u32("the token count")? as usize;
        if n > MAX_TOKENS || n % header.block_tokens as usize != 0 {
            return Err(format!("{n} tokens are not whole blocks of {}, or are past {MAX_TOKENS}", header.block_tokens));
        }
        let tokens: Vec<u32> = r.take(4 * n, "the tokens")?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect();
        accept(&header, &tokens)?;
        r.say(ACCEPTED, "").map_err(|e| io("the transfer's stream", e))?;
        let want = (n / header.block_tokens as usize) as u32;
        let (mut blocks, mut bytes) = (0u32, 0u64);
        loop {
            // (the done frame's tag and what follows it are not in the checksum: read past `r`'s sum)
            let mut tag = [0u8; 1];
            r.s.read_exact(&mut tag).map_err(|e| format!("the transfer ends before it is done: {e}"))?;
            match tag[0] {
                BLOCK => {
                    r.sum.update(tag);
                    if blocks == want {
                        return Err(format!("a block past the {want} the tokens make"));
                    }
                    let key = u128::from_le_bytes(r.take(16, "a block's name")?.try_into().expect("16 bytes"));
                    let len = r.u32("a block's length")? as usize;
                    let within = |len: usize, bytes: u64| len <= limits.block_bytes && bytes + len as u64 <= limits.total_bytes;
                    if !within(len, bytes) {
                        return Err(format!("block {blocks} is {len} bytes: past what this engine takes of a transfer"));
                    }
                    let page = r.take(len, "a block")?;
                    bytes += len as u64;
                    let states = match r.u32("a block's states' length")? {
                        NO_STATES => None,
                        len if within(len as usize, bytes) => {
                            bytes += u64::from(len);
                            Some(r.take(len as usize, "a block's states")?)
                        }
                        len => return Err(format!("block {blocks}'s states are {len} bytes: past what this engine takes of a transfer")),
                    };
                    place(Block { key, bytes: page, states })?;
                    blocks += 1;
                }
                DONE => {
                    let mut tail = [0u8; 36];
                    r.s.read_exact(&mut tail).map_err(|e| format!("the transfer ends inside its last frame: {e}"))?;
                    let said = u32::from_le_bytes(tail[..4].try_into().expect("4 bytes"));
                    if said != blocks || blocks != want {
                        return Err(format!("the transfer ends at {blocks} blocks (its sender says {said}) of the {want} the tokens make"));
                    }
                    let sum: [u8; 32] = r.sum.clone().finalize().into();
                    if sum != tail[4..] {
                        return Err("the transfer's checksum does not match its bytes: it was damaged on the way".into());
                    }
                    return Ok(Receipt { blocks, bytes });
                }
                other => return Err(format!("a frame of kind {other}, which is none of this transport's")),
            }
        }
    })();
    match &out {
        Ok(receipt) => {
            r.say(ACCEPTED, "")
                .and_then(|()| r.s.write_all(&receipt.blocks.to_le_bytes()))
                .and_then(|()| r.s.flush())
                .map_err(|e| io("the transfer's stream", e))?;
        }
        Err(words) => {
            let _ = r.say(REFUSED, words);
        }
    }
    out
}

/// A header a receiver takes blocks under: the sender's is refused where it differs from `mine` in what makes a block's bytes mean the same thing here
/// (the model, its revision, its level, the engine's fingerprint of its blocks' form, the form, a block's tokens), each difference named. The scope and
/// the time are the sender's own.
pub fn same_blocks(mine: &Header, theirs: &Header) -> Result<(), String> {
    let pairs = [
        ("model", &mine.model, &theirs.model),
        ("revision", &mine.revision, &theirs.revision),
        ("level", &mine.level, &theirs.level),
        ("engine", &mine.engine, &theirs.engine),
        ("form", &mine.form, &theirs.form),
    ];
    let mut differ: Vec<String> = pairs.iter().filter(|(_, a, b)| a != b).map(|(k, a, b)| format!("{k} (here {a}, sent {b})")).collect();
    if mine.block_tokens != theirs.block_tokens {
        differ.push(format!("block_tokens (here {}, sent {})", mine.block_tokens, theirs.block_tokens));
    }
    if differ.is_empty() {
        Ok(())
    } else {
        Err(format!("these blocks are another engine's: {}", differ.join(", ")))
    }
}

/// A stream a transfer is read and written through.
pub trait Stream: Read + Write + Send {}
impl<T: Read + Write + Send> Stream for T {}

/// A transport to the engine at `addr`: over TCP, or over TLS where `tls` is given (the authorities of `--tls-ca`; the peer's certificate is checked for
/// `name`, never less). Each read and write is given `wait`.
#[cfg(not(target_arch = "wasm32"))]
pub fn dial(
    addr: std::net::SocketAddr,
    name: &str,
    tls: Option<&crate::connect::TlsClient>,
    wait: std::time::Duration,
) -> Result<Wire<Box<dyn Stream>>, String> {
    let tcp = std::net::TcpStream::connect_timeout(&addr, wait).map_err(|e| format!("{addr}: {e}"))?;
    tcp.set_read_timeout(Some(wait))
        .and_then(|()| tcp.set_write_timeout(Some(wait)))
        .and_then(|()| tcp.set_nodelay(true))
        .map_err(|e| format!("{addr}: {e}"))?;
    let s: Box<dyn Stream> = match tls {
        None => Box::new(tcp),
        Some(cfg) => {
            let name = rustls::pki_types::ServerName::try_from(name.to_string()).map_err(|_| format!("{name}: not a name a certificate is checked for"))?;
            let conn = rustls::ClientConnection::new(cfg.clone(), name).map_err(|e| format!("{addr}: {e}"))?;
            Box::new(rustls::StreamOwned::new(conn, tcp))
        }
    };
    Ok(Wire::new(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn header() -> Header {
        Header {
            model: "m".into(),
            revision: "r1".into(),
            level: "penguin".into(),
            engine: "0123456789abcdef0123456789abcdef".into(),
            form: "lossless12".into(),
            block_tokens: 16,
            scope: "ffffffffffffffffffffffffffffffff".into(),
            saved_at: 7,
        }
    }

    fn blocks(n: usize) -> (Vec<u32>, Vec<Block>) {
        let tokens = (0..16 * n as u32).collect();
        let blocks = (0..n).map(|i| Block { key: 1000 + i as u128, bytes: vec![i as u8; 300 + i], states: (i % 2 == 1).then(|| vec![9; 5 + i]) }).collect();
        (tokens, blocks)
    }

    /// Both ends over a real socket: the sender on this thread, the receiver on another.
    fn over_tcp(limits: Limits, mine: Header, n: usize) -> (Result<Receipt, String>, Result<(Receipt, Vec<Block>), String>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let there = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut got = Vec::new();
            receive(
                &mut s,
                limits,
                |h, _| same_blocks(&mine, h),
                |b| {
                    got.push(b);
                    Ok(())
                },
            )
            .map(|r| (r, got))
        });
        let (tokens, sent) = blocks(n);
        let mut w = dial(addr, "localhost", None, std::time::Duration::from_secs(20)).unwrap();
        let here = w.register(&header(), &tokens).and_then(|()| sent.iter().try_for_each(|b| w.post(b))).and_then(|()| w.complete());
        (here, there.join().unwrap())
    }

    #[test]
    fn blocks_cross_a_socket_bit_for_bit_and_the_sender_is_told() {
        let (here, there) = over_tcp(Limits::default(), header(), 5);
        let (receipt, got) = there.unwrap();
        assert_eq!(got, blocks(5).1);
        assert_eq!(here.unwrap(), receipt);
        assert_eq!(receipt.blocks, 5);
        assert_eq!(receipt.bytes, blocks(5).1.iter().map(|b| (b.bytes.len() + b.states.as_ref().map_or(0, Vec::len)) as u64).sum::<u64>());
        // (no blocks: a transfer of an empty chain is whole too)
        let (here, there) = over_tcp(Limits::default(), header(), 0);
        assert_eq!((here.unwrap().blocks, there.unwrap().0.blocks), (0, 0));
    }

    #[test]
    fn another_engines_blocks_are_refused_before_one_is_sent_with_the_difference_named() {
        let mut mine = header();
        mine.revision = "r2".into();
        mine.level = "kestrel".into();
        let (here, there) = over_tcp(Limits::default(), mine, 3);
        let said = here.unwrap_err();
        assert!(said.contains("refused") && said.contains("revision (here r2, sent r1)") && said.contains("level (here kestrel, sent penguin)"), "{said}");
        assert!(there.unwrap_err().contains("another engine's"));
    }

    #[test]
    fn a_block_past_the_bounds_is_refused_before_it_is_read() {
        let (here, there) = over_tcp(Limits { block_bytes: 301, total_bytes: 1 << 20 }, header(), 3);
        assert!(there.unwrap_err().contains("past what this engine takes"));
        assert!(here.is_err());
        let (here, there) = over_tcp(Limits { block_bytes: 1 << 20, total_bytes: 700 }, header(), 3);
        assert!(there.unwrap_err().contains("past what this engine takes"));
        assert!(here.is_err());
    }

    /// The sender's bytes of a whole transfer, as a receiver that accepts would be sent them.
    fn sent_bytes(n: usize) -> Vec<u8> {
        struct Tape {
            out: Vec<u8>,
            answers: Cursor<Vec<u8>>,
        }
        impl Read for Tape {
            fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
                self.answers.read(b)
            }
        }
        impl Write for Tape {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.out.extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut answers = vec![ACCEPTED, 0, 0, ACCEPTED, 0, 0];
        answers.extend_from_slice(&(n as u32).to_le_bytes());
        let mut w = Wire::new(Tape { out: Vec::new(), answers: Cursor::new(answers) });
        let (tokens, sent) = blocks(n);
        w.register(&header(), &tokens).unwrap();
        sent.iter().for_each(|b| w.post(b).unwrap());
        w.complete().unwrap();
        w.into_inner().out
    }

    /// A receiver reading `bytes`, its answers dropped.
    fn read_back(bytes: &[u8]) -> Result<usize, String> {
        struct Tape<'a>(Cursor<&'a [u8]>);
        impl Read for Tape<'_> {
            fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
                self.0.read(b)
            }
        }
        impl Write for Tape<'_> {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut got = 0;
        receive(
            &mut Tape(Cursor::new(bytes)),
            Limits::default(),
            |_, _| Ok(()),
            |_| {
                got += 1;
                Ok(())
            },
        )
        .map(|_| got)
    }

    #[test]
    fn damage_a_cut_and_a_miscount_are_each_refused_in_words() {
        let whole = sent_bytes(4);
        assert_eq!(read_back(&whole), Ok(4));
        // every cut short of the whole is refused, never read as a transfer
        for cut in 0..whole.len() {
            assert!(read_back(&whole[..cut]).is_err(), "a transfer cut at {cut} was taken");
        }
        // a flipped bit anywhere before the checksum is refused: by the checksum, or by what the bit made of a length or a mark
        for at in (0..whole.len() - 32).step_by(7) {
            let mut b = whole.clone();
            b[at] ^= 0x10;
            assert!(read_back(&b).is_err(), "a transfer with byte {at} changed was taken");
        }
        // fewer blocks than the tokens make
        let mut short = sent_bytes(4);
        let done = short.len() - 37;
        let three = {
            let (_, bl) = blocks(4);
            25 + bl[3].bytes.len() + bl[3].states.as_ref().map_or(0, Vec::len)
        };
        short.drain(done - three..done);
        assert!(read_back(&short).unwrap_err().contains("3 blocks"));
        // a frame of no kind
        let mut odd = sent_bytes(1);
        let at = odd.len() - 37;
        odd[at] = 9;
        assert!(read_back(&odd).unwrap_err().contains("kind 9"));
    }

    #[test]
    fn the_sender_keeps_to_what_it_registered() {
        let mut w = Wire::new(Cursor::new(Vec::new()));
        let (tokens, sent) = blocks(2);
        assert!(w.post(&sent[0]).unwrap_err().contains("no transfer"));
        assert!(w.complete().unwrap_err().contains("no transfer"));
        assert!(w.register(&header(), &tokens[..17]).unwrap_err().contains("whole blocks"));
    }

    /// TLS: the receiving side is the server's own TLS, the sender checks its certificate against the authority given, and one it does not trust is not
    /// sent a byte of the transfer.
    #[test]
    fn blocks_cross_tls_and_an_untrusted_peer_is_sent_nothing() {
        use crate::server::tls::tests::{client, files, Authority, Dir};
        let ca = Authority::new("kv wire");
        let dir = Dir::new("kvwire");
        let leaf = ca.leaf(&["localhost"], 2020, 2099, false);
        let tls = std::sync::Arc::new(crate::server::tls::Tls::new(files(&dir, &leaf, None, crate::server::tls::ClientAuth::Off)).unwrap());
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mine = header();
        let there = std::thread::spawn(move || {
            let mut results = Vec::new();
            for _ in 0..2 {
                let (sock, _) = listener.accept().unwrap();
                let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
                results.push(tls.blocking(sock, until).map_err(|e| e.to_string()).and_then(|mut s| {
                    let mut got = Vec::new();
                    receive(
                        &mut s,
                        Limits::default(),
                        |h, _| same_blocks(&mine, h),
                        |b| {
                            got.push(b);
                            Ok(())
                        },
                    )
                    .map(|_| got)
                }));
            }
            results
        });
        let wait = std::time::Duration::from_secs(20);
        let (tokens, sent) = blocks(3);
        let mut w = dial(addr, "localhost", Some(&client(&ca, None)), wait).unwrap();
        w.register(&header(), &tokens).unwrap();
        sent.iter().for_each(|b| w.post(b).unwrap());
        assert_eq!(w.complete().unwrap().blocks, 3);
        // another authority: the handshake fails, and nothing of the transfer is taken
        let mut w = dial(addr, "localhost", Some(&client(&Authority::new("another"), None)), wait).unwrap();
        assert!(w.register(&header(), &tokens).is_err());
        drop(w);
        let results = there.join().unwrap();
        assert_eq!(results[0].as_ref().unwrap(), &sent);
        assert!(results[1].is_err());
    }
}
