//! A request's media (its images and clips of audio) read within the server's bounds. Decoding a picture or a clip holds many times its file's bytes (a
//! 389 KB PNG of 7,071 x 7,071 16-bit pixels inflates to 400 MB of scanlines and 150 MB of RGB), so each item takes its share of one budget of the
//! process before it is decoded (`Budget`): the bytes its decoding will hold at its peak, read from its header alone (`pixels::cost`, `audio::cost`),
//! and one of a few places to decode at once. A caller (its address: `client_of`) holds at most a quarter of the bytes and half the places; an item past
//! a caller's share is refused 413 at once, and one that finds no room within `WAIT` is refused 429. Once an item is decoded its share is what it keeps
//! (its patches, its samples), held until its request has been answered. The request's handler runs in a `within` scope: its caller, the flag its
//! connection sets when the client goes (each wait and each decoder's long loops stop on it: `stop_asked`), what it holds, and the items it has read,
//! so that a prompt made again (its oldest turns dropped to fit) reads none of them twice.

use crate::ffi::{Error, Kind, Result};
use crate::vision::{Image, Media, Prep};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::{Duration, Instant};

/// The words of an item's decoding stopped because its request's client went.
pub(crate) const GONE: &str = "the request's client went away while its media were read";

/// How long an item waits for its room in the budget before it is refused 429.
pub(crate) const WAIT: Duration = Duration::from_secs(10);

/// The budget's bytes where the operator gives none (`--media-memory`): a quarter of the computer's memory, at most 4 GiB (vLLM's processor cache's
/// default size), 4 GiB where the system does not say its memory.
pub(crate) fn default_memory() -> usize {
    let total = crate::os::meminfo()
        .and_then(|t| t.lines().find_map(|l| l.strip_prefix("MemTotal:").and_then(|r| r.trim().trim_end_matches("kB").trim().parse::<usize>().ok())));
    total.map_or(4 << 30, |kb| (kb.saturating_mul(1024) / 4).clamp(256 << 20, 4 << 30))
}

/// The places to decode at once: half the computer's cores, 1 to 8 (vLLM's media threads are 8).
fn default_places() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 8)
}

/// One budget of the bytes and the places media decoding may take at once, each caller's share within it.
pub struct Budget {
    total: usize,
    share: usize,
    places: usize,
    own_places: usize,
    state: Mutex<State>,
    room: Condvar,
}

#[derive(Default)]
struct State {
    held: usize,
    decoding: usize,
    /// Each caller's bytes and places held.
    by: HashMap<u128, (usize, usize)>,
    /// The most bytes held at once so far.
    most: usize,
}

/// An item's hold on the budget: its bytes and, while it decodes, a place; given back when it is dropped.
pub struct Permit {
    budget: Arc<Budget>,
    client: u128,
    bytes: usize,
    decoding: bool,
}

impl Budget {
    /// A budget of `total` bytes and `places` decodes at once: a caller's share a quarter of the bytes and half the places (at least one).
    pub fn new(total: usize, places: usize) -> Budget {
        let places = places.max(1);
        Budget { total, share: total / 4, places, own_places: (places / 2).max(1), state: Mutex::new(State::default()), room: Condvar::new() }
    }

    /// The bytes a caller may hold at once.
    #[cfg(test)]
    pub fn share(&self) -> usize {
        self.share
    }

    /// The most bytes held at once so far, and the bytes held now.
    #[cfg(test)]
    pub fn held(&self) -> (usize, usize) {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (s.most, s.held)
    }

    /// Room for `client`'s item of `bytes` and a place to decode it, `mine` the bytes the item's own request holds already: refused 413 at once where
    /// the item and its request's others are past a caller's share (it could never be had), else waited for until `until` and refused 429 after it.
    /// `stop`: the request has been given up (its client went), looked at while it waits.
    pub fn take(self: &Arc<Self>, client: u128, bytes: usize, mine: usize, until: Instant, stop: &dyn Fn() -> bool) -> Result<Permit> {
        let mib = |b: usize| b.div_ceil(1 << 20);
        if bytes.saturating_add(mine) > self.share {
            let why = if mine == 0 {
                format!("a media item that decodes to {} MiB, more than the {} MiB a caller's media may hold at once here", mib(bytes), mib(self.share))
            } else {
                format!("this request's media decode to more than the {} MiB a caller's media may hold at once here", mib(self.share))
            };
            return Err(Error::of(
                Kind::Refused(413),
                format!("{why} (a quarter of --media-memory, {} MiB): send smaller images or clips, or fewer", mib(self.total)),
            ));
        }
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if stop() {
                return Err(Error::of(Kind::Request, GONE));
            }
            let (own, places) = s.by.get(&client).copied().unwrap_or((0, 0));
            let fits_mine = own + bytes <= self.share && places < self.own_places;
            if fits_mine && s.held + bytes <= self.total && s.decoding < self.places {
                s.held += bytes;
                s.decoding += 1;
                s.most = s.most.max(s.held);
                let e = s.by.entry(client).or_default();
                (e.0, e.1) = (e.0 + bytes, e.1 + 1);
                return Ok(Permit { budget: self.clone(), client, bytes, decoding: true });
            }
            let now = Instant::now();
            if now >= until {
                let why = if fits_mine {
                    format!("the server's memory for decoding media ({} MiB, --media-memory) is taken by other requests: try again", mib(self.total))
                } else {
                    format!("this caller's other requests hold its share of the server's memory for decoding media ({} MiB): try again", mib(self.share))
                };
                return Err(Error::of(Kind::Refused(429), why));
            }
            // (woken by each item given back, and every so often to look at `stop`)
            s = self.room.wait_timeout(s, (until - now).min(Duration::from_millis(100))).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

impl Permit {
    /// The item is decoded: its place is given back, and its hold is what the item keeps, `kept` bytes (more than it took is taken all the same: the
    /// budget says what is held).
    fn decoded(&mut self, kept: usize) {
        let b = self.budget.clone();
        let mut s = b.state.lock().unwrap_or_else(|e| e.into_inner());
        s.held = s.held - self.bytes + kept;
        s.most = s.most.max(s.held);
        let was = self.decoding as usize;
        s.decoding -= was;
        let e = s.by.entry(self.client).or_default();
        (e.0, e.1) = (e.0 - self.bytes + kept, e.1 - was);
        self.decoding = false;
        self.bytes = kept;
        drop(s);
        b.room.notify_all();
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut s = self.budget.state.lock().unwrap_or_else(|e| e.into_inner());
        s.held -= self.bytes;
        if self.decoding {
            s.decoding -= 1;
        }
        if let Some(e) = s.by.get_mut(&self.client) {
            e.0 -= self.bytes;
            e.1 -= self.decoding as usize;
            if *e == (0, 0) {
                s.by.remove(&self.client);
            }
        }
        drop(s);
        self.budget.room.notify_all();
    }
}

/// The process's budget, sized by the operator's `--media-memory` (`vision::Media::memory`) or `default_memory`, at the first item read.
static BUDGET: LazyLock<Arc<Budget>> = LazyLock::new(|| Arc::new(Budget::new(crate::vision::media().memory.unwrap_or_else(default_memory), default_places())));

/// What a request's handler reads its media under (`within`).
struct Scope {
    client: u128,
    gone: Option<Arc<AtomicBool>>,
    /// When the request's fetches of media end, all of them together (`fetch_until`): set by its first.
    fetches_end: Option<Instant>,
    held: Vec<Permit>,
    read: HashMap<[u8; 32], Arc<Image>>,
}

thread_local! {
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

/// A caller as the budget tells callers apart: the address its connection came from, which the server has seen, or the caller `glyd service` verified
/// for a request it passed on (`Req::caller`, #1130), read as the listener's shares read an address (`conns::address_of`: an IPv6 one by the operator's
/// prefix, a /64 unless said; an IPv4 one mapped into IPv6 as the IPv4 one), and nothing the request says. Not its bearer token: where the server has
/// no key that token is whatever the client writes, and a new one with each request would be a new share each time; where it has one, every caller
/// sends the same, so it tells none apart. Behind another proxy every request is the proxy's address, one share (`--media-memory` sizes it). 0: no
/// address (a test's connection).
pub(crate) fn client_of(peer: Option<std::net::IpAddr>) -> u128 {
    match peer.map(super::conns::address_of) {
        Some(std::net::IpAddr::V6(v)) => u128::from(v),
        Some(std::net::IpAddr::V4(v)) => u128::from(v.to_ipv6_mapped()),
        None => 0,
    }
}

/// The caller that the request this thread answers is counted as (`client_of`); 0 outside of one.
pub(crate) fn client() -> u128 {
    SCOPE.with(|s| s.borrow().as_ref().map_or(0, |s| s.client))
}

/// `f`, a request's handler, run as `client`'s, `gone` the flag its connection sets when the client goes: what its media hold is given back when it
/// returns (or unwinds).
pub(crate) fn within<T>(client: u128, gone: Option<Arc<AtomicBool>>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Scope>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let before = self.0.take();
            // (the scope's holds dropped here, outside the cell's borrow)
            let _mine = SCOPE.with(|s| s.replace(before));
        }
    }
    let before = SCOPE.with(|s| s.replace(Some(Scope { client, gone, fetches_end: None, held: Vec::new(), read: HashMap::new() })));
    let _restore = Restore(before);
    f()
}

/// When the fetch of a media URL that starts now ends, every redirect and the body with it: `timeout` from now, and no later than the end of the time
/// the request's fetches have together, twice `timeout` from its first (so a prompt of 32 URLs that each take just under `timeout` is cut there, and
/// a URL that redirects again and again too). Outside a request, `timeout` from now.
pub(crate) fn fetch_until(timeout: Duration) -> Instant {
    let now = Instant::now();
    SCOPE.with(|s| match s.borrow_mut().as_mut() {
        Some(s) => (*s.fetches_end.get_or_insert(now + 2 * timeout)).min(now + timeout),
        None => now + timeout,
    })
}

/// Whether the request this thread answers has been given up: its client went.
pub(crate) fn stop_asked() -> bool {
    SCOPE.with(|s| s.borrow().as_ref().and_then(|s| s.gone.as_ref()).is_some_and(|g| g.load(Ordering::Relaxed)))
}

/// An image part's picture, as the tower reads it (`Prep::image`), within the budget: its URL fetched (`vision::fetch_with`), its cost read from its
/// header (`pixels::cost`: the decoder's peak, the resize's two copies of its RGB rows, the most patches the processor makes; a page's by its own grid of
/// tiles, `vision::PageCut::room`; crops' by their own sizes, `vision::CropCut::room`, `vision::ViewCut::room`), then decoded as one of its prompt's
/// `count` images.
pub(crate) fn image(prep: &Prep, url: &str, count: usize, m: &Media) -> Result<Arc<Image>> {
    read(&BUDGET, ("image", url), || crate::vision::fetch_with(url, m), |b| image_cost(prep, b), |b| prep.image_among(b, count))
}

/// The bytes decoding the picture `b` for `prep` holds at its peak (`image`).
pub(crate) fn image_cost(prep: &Prep, b: &[u8]) -> Result<usize> {
    let (w, h, peak) = crate::pixels::cost(b).map_err(Error)?;
    // (a page's tiles, resized to a shape of their own: what its own grid holds)
    if let Some(cut) = &prep.pages {
        return Ok(peak.saturating_add(6usize.saturating_mul(w).saturating_mul(h)).saturating_add(cut.room(h, w)));
    }
    // (crops and an overview: what its own sizes hold)
    if let Some(cut) = &prep.crops {
        return Ok(peak.saturating_add(6usize.saturating_mul(w).saturating_mul(h)).saturating_add(cut.room(h, w)));
    }
    if let Some(cut) = &prep.views {
        return Ok(peak.saturating_add(6usize.saturating_mul(w).saturating_mul(h)).saturating_add(cut.room(h, w)));
    }
    // (an image that is not resized, but padded: its alpha beside its rows, and its own blocks at most)
    if prep.padded {
        let side = prep.patch * prep.merge;
        let blocks = w.div_ceil(side).saturating_mul(h.div_ceil(side)).saturating_mul(side * side).min(prep.max_pixels);
        return Ok(peak.saturating_add(7usize.saturating_mul(w).saturating_mul(h)).saturating_add(6 * blocks));
    }
    // (an image shrunk with its alpha beside it: the rows, the alpha as rows and their two copies, and its own blocks at most)
    if prep.navit.is_some() {
        let side = prep.patch * prep.merge;
        let blocks = w.div_ceil(side).saturating_mul(h.div_ceil(side)).saturating_mul(side * side).min(prep.max_pixels);
        return Ok(peak.saturating_add(16usize.saturating_mul(w).saturating_mul(h)).saturating_add(6 * blocks));
    }
    Ok(peak + 6 * w * h + prep.max_pixels * 3 * prep.frames.max(1) * 2)
}

/// A clip part's clip, as the audio tower reads it (`audio::Hearing::clip`), within the budget: its bytes (base64, or its URL fetched:
/// `vision::fetch_clip`), its cost read from its header (`audio::cost`), then decoded.
pub(crate) fn clip(h: &crate::audio::Hearing, s: &crate::tools::Sound, m: &Media) -> Result<Arc<Image>> {
    let (kind, key) = match s {
        crate::tools::Sound::Data(b) => ("clip data", b.as_str()),
        crate::tools::Sound::Url(u) => ("clip", u.as_str()),
    };
    let bytes = || match s {
        crate::tools::Sound::Data(b) => crate::vision::base64_within(b, crate::audio::MAX_BYTES, "a clip"),
        crate::tools::Sound::Url(u) => crate::vision::fetch_clip(u, m),
    };
    let cost = |b: &[u8]| -> Result<usize> {
        if b.len() > crate::audio::MAX_BYTES || crate::audio::sniff(b) != Some("wav") {
            // (refused by the reader in its words, before anything is held)
            return Ok(0);
        }
        Ok(crate::audio::cost(b, h.rate, h.per_token)?.0)
    };
    read(&BUDGET, (kind, key), bytes, cost, |b| h.clip(b))
}

/// Room in the server's budget for a file that is decoded outside an item of a prompt (a transcription's upload: `listen::decode`).
pub(crate) struct Room(Permit);

/// Room for `bytes`, as an item of the request this thread answers.
pub(crate) fn room(bytes: usize) -> Result<Room> {
    let (client, mine) = SCOPE.with(|s| s.borrow().as_ref().map_or((0, 0), |s| (s.client, s.held.iter().map(|p| p.bytes).sum::<usize>())));
    BUDGET.take(client, bytes, mine, Instant::now() + WAIT, &stop_asked).map(Room)
}

impl Room {
    /// The file is decoded, and `kept` bytes of it are held until the request has been answered.
    pub(crate) fn keep(mut self, kept: usize) {
        self.0.decoded(kept);
        SCOPE.with(|s| {
            if let Some(s) = s.borrow_mut().as_mut() {
                s.held.push(self.0);
            }
        });
    }
}

/// A media item read once for its request: the one its request read already where it has (the same kind and URL or data), else its bytes from
/// `bytes`, its room in `budget` for what `cost` says its decoding holds, and `decode`d; what it keeps is held until the request's scope ends (at once
/// outside one).
fn read(
    budget: &Arc<Budget>,
    (kind, key): (&str, &str),
    bytes: impl FnOnce() -> Result<Vec<u8>>,
    cost: impl FnOnce(&[u8]) -> Result<usize>,
    decode: impl FnOnce(&[u8]) -> Result<Image>,
) -> Result<Arc<Image>> {
    use sha2::{Digest, Sha256};
    let digest: [u8; 32] = Sha256::new().chain_update(kind).chain_update([0]).chain_update(key).finalize().into();
    // (the request's own: read already, or its caller and what its media hold)
    let (known, client, mine) = SCOPE.with(|s| match s.borrow().as_ref() {
        Some(s) => (s.read.get(&digest).cloned(), s.client, s.held.iter().map(|p| p.bytes).sum::<usize>()),
        None => (None, 0, 0),
    });
    if let Some(img) = known {
        return Ok(img);
    }
    if stop_asked() {
        return Err(Error::of(Kind::Request, GONE));
    }
    let b = bytes()?;
    let need = cost(&b)?;
    let mut permit = budget.take(client, need, mine, Instant::now() + WAIT, &stop_asked)?;
    let img = Arc::new(decode(&b)?);
    drop(b);
    // (a page's rows too, which its model's router leaves with it before its prompt is made: `vision::Page::keep`)
    permit.decoded(img.patches.len() * 2 + img.clip.as_ref().map_or(0, |c| c.samples.len() * 2) + img.page.as_ref().map_or(0, |p| p.rows_most()));
    SCOPE.with(|s| {
        if let Some(s) = s.borrow_mut().as_mut() {
            s.held.push(permit);
            s.read.insert(digest, img.clone());
        }
    });
    Ok(img)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    /// A PNG of `w` x `h` at `depth` bits and color type `color` whose scanlines are `z` (zlib; unchecked: `pixels::cost` reads none of it).
    fn png(w: u32, h: u32, depth: u8, color: u8, z: &[u8]) -> Vec<u8> {
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |tag: &[u8; 4], data: &[u8]| {
            out.extend((data.len() as u32).to_be_bytes());
            out.extend(tag);
            out.extend(data);
            out.extend([0; 4]);
        };
        let mut ihdr = w.to_be_bytes().to_vec();
        ihdr.extend(h.to_be_bytes());
        ihdr.extend([depth, color, 0, 0, 0]);
        chunk(b"IHDR", &ihdr);
        chunk(b"IDAT", z);
        chunk(b"IEND", &[]);
        out
    }

    /// The issue's PNG: 7,071 x 7,071 pixels of 16-bit RGBA, every one zero (389 KB).
    fn the_big_png() -> Vec<u8> {
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
        let line = vec![0u8; 1 + 7071 * 8];
        for _ in 0..7071 {
            z.write_all(&line).unwrap();
        }
        png(7071, 7071, 16, 6, &z.finish().unwrap())
    }

    /// A WAV file of 8-bit mono PCM at `rate`, `n` samples of silence.
    fn wav8(rate: u32, n: usize) -> Vec<u8> {
        let mut b = b"RIFF".to_vec();
        b.extend(((36 + n) as u32).to_le_bytes());
        b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(8u16.to_le_bytes());
        b.extend(b"data");
        b.extend((n as u32).to_le_bytes());
        b.extend(std::iter::repeat_n(128u8, n));
        b
    }

    fn never() -> bool {
        false
    }

    #[test]
    fn an_image_is_charged_by_its_header_before_anything_is_inflated() {
        // the issue's PNG: what its decoding holds read from 25 bytes of header (the scanlines inflated whole, 400 MB, and the RGB rows, 150 MB)
        let (w, h, peak) = crate::pixels::cost(&png(7071, 7071, 16, 6, &[])).unwrap();
        assert_eq!((w, h), (7071, 7071));
        assert_eq!(peak, 7071 * (1 + 7071 * 8) + 7071 * 7071 * 3 + 2 * 7071 * 8);
        // past the pixels an image may have, a kind not read, and no image: refused by the header in `rgb`'s words
        assert!(crate::pixels::cost(&png(8000, 8000, 8, 2, &[])).unwrap_err().contains("at most 50 M pixels"));
        assert!(crate::pixels::cost(&png(10, 10, 16, 3, &[])).unwrap_err().contains("color type 3 at depth 16"));
        assert!(crate::pixels::cost(b"GIF89a").unwrap_err().contains("neither PNG nor JPEG"));
        // a JPEG: its frame header (4:2:0, 3 components) read past the markers before it; the coefficients of its blocks, a component's samples, the planes, the RGB rows
        let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 4, 0, 0, 0xFF, 0xC0, 0, 17, 8];
        jpg.extend([0x0F, 0xA0, 0x17, 0x70, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        let (w, h, peak) = crate::pixels::cost(&jpg).unwrap();
        let (mx, my) = (6000usize.div_ceil(16), 4000usize.div_ceil(16));
        assert_eq!((w, h), (6000, 4000));
        assert_eq!(peak, (mx * my * 4 + 2 * mx * my) * 128 + mx * my * 4 * 64 + 3 * w * h + 3 * w * h);
        // a scan before any frame, and a kind not read
        assert!(crate::pixels::cost(&[0xFF, 0xD8, 0xFF, 0xDA, 0, 2]).is_err());
        assert!(crate::pixels::cost(&[0xFF, 0xD8, 0xFF, 0xC3, 0, 2]).unwrap_err().contains("lossless"));
    }

    #[test]
    fn a_clip_is_bounded_by_its_header_before_it_is_decoded() {
        // the issue's clip: 25 MiB of 8-bit audio at 437,200 a second (59.96 s): to 16 kHz its resampling is 1,425 taps over 959,268 samples, past the
        // bound of work; to 24 kHz its rates' ratio is of numbers too large. Each refused from the header, before a sample is read
        let big = wav8(437_200, (25 << 20) - 44);
        let t = Instant::now();
        let e = crate::audio::cost(&big, 16_000, 1920).unwrap_err().to_string();
        assert!(e.contains("multiplications"), "{e}");
        let h16 = crate::audio::Hearing { rate: 16_000, per_token: 1920, token: 7, marks: [5, 6], place: "<|audio|>" };
        assert!(h16.clip(&big).is_err_and(|e| e.msg.contains("multiplications")));
        assert!(crate::audio::cost(&big, 24_000, 1920).unwrap_err().to_string().contains("ratio to it is of small numbers"));
        assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
        // past a minute by the samples it has
        assert!(crate::audio::cost(&wav8(8000, 8000 * 61), 24_000, 1920).unwrap_err().to_string().contains("60 seconds at most"));
        // a usual clip: 60 s at 44,100 a second, its peak and what it keeps (24,000 a second, whole tokens of 1,920, as bf16)
        let (peak, kept) = crate::audio::cost(&wav8(44_100, 44_100 * 60), 24_000, 1920).unwrap();
        assert_eq!(kept, 1_440_000usize.div_ceil(1920) * 1920 * 2);
        assert_eq!(peak, 44_100 * 60 * 4 + 80 * 171 * 4 + 1_440_000 * 4 + kept);
        assert!(crate::audio::cost(&wav8(8000, 0), 24_000, 1920).unwrap_err().to_string().contains("no samples"));
    }

    #[test]
    fn an_item_past_a_callers_share_is_refused_at_once() {
        let b = Arc::new(Budget::new(1 << 30, 4));
        assert_eq!(b.share(), 256 << 20);
        let t = Instant::now();
        let e = b.take(1, 300 << 20, 0, Instant::now() + Duration::from_secs(5), &never).err().unwrap();
        assert_eq!(e.kind, Kind::Refused(413));
        assert!(e.msg.contains("300 MiB, more than the 256 MiB"), "{}", e.msg);
        // the request's own items count: what it holds and the next past the share
        let e = b.take(1, 100 << 20, 200 << 20, Instant::now() + Duration::from_secs(5), &never).err().unwrap();
        assert_eq!(e.kind, Kind::Refused(413));
        assert!(e.msg.contains("this request's media"), "{}", e.msg);
        assert!(t.elapsed() < Duration::from_millis(500));
        assert_eq!(b.held(), (0, 0));
    }

    #[test]
    fn an_item_waits_for_room_and_is_refused_429_where_none_comes() {
        let b = Arc::new(Budget::new(1 << 30, 4));
        // four callers hold 250 MiB each, decoding: a fifth's 250 MiB finds no room in the 1 GiB beside them
        let mut held: Vec<Permit> = (1..=4).map(|c| b.take(c, 250 << 20, 0, Instant::now(), &never).unwrap()).collect();
        let e = b.take(5, 250 << 20, 0, Instant::now() + Duration::from_millis(200), &never).err().unwrap();
        assert_eq!(e.kind, Kind::Refused(429));
        assert!(e.msg.contains("taken by other requests"), "{}", e.msg);
        // a caller's own share held by its other requests: 429 in its own words
        let e = b.take(1, 100 << 20, 0, Instant::now() + Duration::from_millis(200), &never).err().unwrap();
        assert!(e.kind == Kind::Refused(429) && e.msg.contains("this caller's other requests"), "{}", e.msg);
        // an item decoded keeps only what it keeps: room and a place come back, and the one waiting is let in
        let b2 = b.clone();
        let waiter = std::thread::spawn(move || b2.take(5, 250 << 20, 0, Instant::now() + Duration::from_secs(10), &never).map(|_| ()));
        std::thread::sleep(Duration::from_millis(100));
        held[1].decoded(1 << 20);
        assert!(waiter.join().unwrap().is_ok());
        assert_eq!(b.held().1, 3 * (250 << 20) + (1 << 20));
        drop(held);
        assert_eq!(b.held().1, 0);
    }

    #[test]
    fn decodes_at_once_are_bounded_and_a_callers_places_too() {
        // 4 places, a caller 2 of them
        let b = Arc::new(Budget::new(1 << 30, 4));
        let mine: Vec<Permit> = (0..2).map(|_| b.take(1, 1, 0, Instant::now(), &never).unwrap()).collect();
        assert!(b.take(1, 1, 0, Instant::now() + Duration::from_millis(100), &never).is_err_and(|e| e.kind == Kind::Refused(429)));
        let others: Vec<Permit> = (2..4).map(|c| b.take(c, 1, 0, Instant::now(), &never).unwrap()).collect();
        assert!(b.take(9, 1, 0, Instant::now() + Duration::from_millis(100), &never).is_err_and(|e| e.kind == Kind::Refused(429)));
        drop(others);
        let _again = b.take(9, 1, 0, Instant::now(), &never).unwrap();
        drop(mine);
    }

    #[test]
    fn a_client_that_goes_ends_the_wait() {
        let b = Arc::new(Budget::new(1 << 30, 1));
        let _held = b.take(1, 1, 0, Instant::now(), &never).unwrap();
        let gone = Arc::new(AtomicBool::new(false));
        let (b2, g2) = (b.clone(), gone.clone());
        let t = Instant::now();
        let waiter =
            std::thread::spawn(move || b2.take(2, 1, 0, Instant::now() + Duration::from_secs(30), &|| g2.load(Ordering::Relaxed)).err().map(|e| e.msg));
        std::thread::sleep(Duration::from_millis(150));
        gone.store(true, Ordering::Relaxed);
        assert_eq!(waiter.join().unwrap().as_deref(), Some(GONE));
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
        // and a decoder's long loop: the issue's PNG given up before its first piece is inflated
        let flag = Arc::new(AtomicBool::new(true));
        let e = within(7, Some(flag), || crate::pixels::rgb(&png(4000, 4000, 8, 2, &[0x78, 0x9c, 3, 0, 0, 0, 0, 1])).err());
        assert_eq!(e.as_deref(), Some(GONE));
    }

    #[test]
    fn a_caller_is_its_address_whatever_its_token_says() {
        // eight requests from one address, each with a token of its own making (a server with no key takes any): one caller, one share of 256 MiB
        let head = |token: &str| {
            let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {token}\r\nContent-Length: 0\r\n\r\n");
            let mut r = super::super::req_of(super::super::read_head(&mut std::io::Cursor::new(raw.as_bytes())).ok().flatten().unwrap(), Vec::new());
            r.peer = Some("203.0.113.7".parse().unwrap());
            r
        };
        let callers: Vec<u128> = (0..8).map(|i| super::super::media_client(&head(&format!("made-up-{i}")))).collect();
        assert!(callers.iter().all(|&c| c == callers[0]));
        let b = Arc::new(Budget::new(1 << 30, 8));
        let got: Vec<Result<Permit>> = callers.iter().map(|&c| b.take(c, 100 << 20, 0, Instant::now() + Duration::from_millis(50), &never)).collect();
        assert_eq!(got.iter().filter(|p| p.is_ok()).count(), 2, "two items of 100 MiB in the share of 256 MiB, the other six 429");
        assert!(got.iter().filter_map(|p| p.as_ref().err()).all(|e| e.kind == Kind::Refused(429)));
        // another address is another caller; an IPv6 one by its /64, an IPv4-mapped one as its IPv4 one
        let at = |a: &str| client_of(Some(a.parse().unwrap()));
        assert_ne!(at("203.0.113.8"), callers[0]);
        assert_eq!(at("::ffff:203.0.113.7"), callers[0]);
        assert_eq!(at("2001:db8:1:2:aaaa::1"), at("2001:db8:1:2:ffff:1:2:3"));
        assert_ne!(at("2001:db8:1:2::1"), at("2001:db8:1:3::1"));
        assert_eq!(client_of(None), 0);
    }

    #[test]
    fn many_callers_at_once_stay_within_the_budget_and_their_shares() {
        // 32 callers, 8 requests each, items of 10 to 250 MiB that hold their room a moment: never more than the budget, nor a caller past its share
        let b = Arc::new(Budget::new(1 << 30, 8));
        let worst = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::new();
        for c in 0..32u128 {
            for r in 0..8u128 {
                let (b, worst) = (b.clone(), worst.clone());
                threads.push(std::thread::spawn(move || {
                    let bytes = (10 + (c * 37 + r * 11) % 241) as usize * (1 << 20);
                    if let Ok(mut p) = b.take(c, bytes, 0, Instant::now() + Duration::from_secs(20), &never) {
                        let own = b.state.lock().unwrap().by.get(&c).map_or(0, |x| x.0);
                        worst.fetch_max(own, Ordering::Relaxed);
                        std::thread::sleep(Duration::from_millis(2));
                        p.decoded(bytes / 10);
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }));
            }
        }
        for t in threads {
            t.join().unwrap();
        }
        let (most, now) = b.held();
        assert!(most <= 1 << 30 && most > 0, "{most}");
        assert!(worst.load(Ordering::Relaxed) <= b.share());
        assert_eq!(now, 0);
        assert!(b.state.lock().unwrap().by.is_empty());
    }

    #[test]
    fn a_request_reads_an_item_once_and_gives_its_hold_back_when_answered() {
        let b = Arc::new(Budget::new(1 << 30, 2));
        let fetched = AtomicUsize::new(0);
        let item = || Image {
            gh: 0,
            gw: 0,
            patches: vec![0; 1000],
            merge: 1,
            key: [1; 32],
            tiles: None,
            slices: None,
            marks: None,
            clip: None,
            lines: false,
            newline: false,
            page: None,
            named: None,
        };
        let one = |key: &str| {
            read(
                &b,
                ("image", key),
                || {
                    fetched.fetch_add(1, Ordering::Relaxed);
                    Ok(vec![1, 2, 3])
                },
                |_| Ok(5 << 20),
                |_| Ok(item()),
            )
        };
        within(3, None, || {
            let a = one("data:a").unwrap();
            assert!(Arc::ptr_eq(&a, &one("data:a").unwrap()));
            one("data:b").unwrap();
            // (two items held, each what it keeps: 1,000 patches of 2 bytes)
            assert_eq!((fetched.load(Ordering::Relaxed), b.held().1), (2, 4000));
        });
        assert_eq!(b.held().1, 0);
        // outside a request: held only while decoding, and read again
        one("data:a").unwrap();
        assert_eq!((fetched.load(Ordering::Relaxed), b.held().1), (3, 0));
        // a decoding that fails gives its room back
        within(3, None, || assert!(read(&b, ("image", "x"), || Ok(vec![]), |_| Ok(1 << 20), |_| crate::ffi::err("bad")).is_err()));
        assert_eq!(b.held().1, 0);
    }

    /// The issue's reproduction, measured: 120 requests at once from 8 callers, each with the 389 KB PNG (7,071 x 7,071 16-bit RGBA, 528 MB decoded
    /// alone), decoded within a budget of 4 GiB (a caller 1 GiB). Run with `--ignored --nocapture` alone in its process: the peak memory of the
    /// process is printed.
    #[test]
    #[ignore]
    fn the_issues_png_many_at_once_measured() {
        let big = Arc::new(the_big_png());
        let b = Arc::new(Budget::new(4 << 30, 8));
        let t = Instant::now();
        let mut threads = Vec::new();
        for i in 0..120u128 {
            let (b, big) = (b.clone(), big.clone());
            threads.push(std::thread::spawn(move || {
                within(i % 8, None, || {
                    read(
                        &b,
                        ("image", &format!("data:{i}")),
                        || Ok(big.to_vec()),
                        |x| {
                            let (w, h, peak) = crate::pixels::cost(x).map_err(crate::ffi::Error)?;
                            Ok(peak + 6 * w * h)
                        },
                        |x| {
                            let (_, _, rgb) = crate::pixels::rgb(x).map_err(crate::ffi::Error)?;
                            Ok(Image {
                                gh: 0,
                                gw: 0,
                                patches: vec![0; rgb.len() / 1000],
                                merge: 1,
                                key: [0; 32],
                                tiles: None,
                                slices: None,
                                marks: None,
                                clip: None,
                                newline: false,
                                lines: false,
                                page: None,
                                named: None,
                            })
                        },
                    )
                    .map(|_| ())
                    .map_err(|e| e.kind)
                })
            }));
        }
        let outcomes: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        let ok = outcomes.iter().filter(|o| o.is_ok()).count();
        let refused = outcomes.iter().filter(|o| **o == Err(Kind::Refused(429))).count();
        let peak = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(str::to_string));
        println!(
            "{} bytes a PNG; 120 at once: {ok} decoded, {refused} refused 429, in {:?}; held at most {} MiB; {peak:?}",
            big.len(),
            t.elapsed(),
            b.held().0 >> 20
        );
        assert_eq!(ok + refused, 120);
        assert!(ok > 0 && b.held().0 <= 4 << 30);
    }
}
