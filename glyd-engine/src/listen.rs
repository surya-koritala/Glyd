//! A file of speech as a transcription's route is given it (src/server/speech.rs): its bytes read as a waveform whatever file they are in, the waveform cut
//! into pieces that a model's clip may be, and a piece written as the WAV file that the clip path reads (`audio::Hearing::clip`).
//!
//! What a file is, its first bytes say, never its name. WAV is read by the engine's own reader (`audio::wav`), Opus by the opus-decoder crate, and FLAC, MP3,
//! Vorbis and AAC, with the Ogg and MP4 files they come in, by symphonia: all of it Rust. The file is an upload, so nothing of it is believed: its length is
//! read from its header where that says it, its bytes' room is asked for before a sample is decoded (`decode`'s `room`), and the decoding stops where the
//! samples pass what was asked for. A decoder that panics on a file is a file that cannot be read.
//!
//! The cut at the quietest tenth of a second is vLLM's `split_audio` and `find_split_point` (vllm/multimodal/audio.py, Apache-2.0).

use crate::audio::{sniff, Wave};
use crate::ffi::{err, Error, Kind, Result};
use crate::server::media::{stop_asked, GONE};
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::common::Limit;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// The longest audio a file may hold, in seconds (vLLM's bound of a decoded upload, `VLLM_MAX_AUDIO_DECODE_DURATION_S`).
pub const MOST_SECONDS: usize = 600;
/// The rates a file's audio may have, in samples a second.
pub const RATES: std::ops::RangeInclusive<usize> = 8_000..=192_000;
/// The most channels a file's audio may have.
pub const MOST_CHANNELS: usize = 8;
/// The files that are read, as an answer names them.
pub const FILES: [&str; 6] = ["wav", "flac", "mp3", "ogg", "m4a", "aac"];
/// The longest piece that a file's audio is cut into, in seconds (vLLM's `max_audio_clip_s`).
pub const PIECE_SECONDS: usize = 30;
/// The end of a piece in which its cut is looked for, in seconds.
const LOOK_SECONDS: usize = 1;
/// The windows whose quietest is cut at: this many a second.
const WINDOWS: usize = 10;
/// The least bytes a second of MP3 takes (8 kbit/s, the format's lowest rate).
const MP3_LEAST: usize = 1_000;
/// The rate that Opus is decoded at, whatever its file was made from.
const OPUS_RATE: usize = 48_000;

/// What a file is, by its first bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum File {
    Wav,
    Flac,
    Mp3,
    Ogg,
    Mp4,
    Adts,
}

/// The kind of file `b` is. Err: what it is where that can be told, and what is read.
fn kind(b: &[u8]) -> Result<File> {
    if b.starts_with(b"fLaC") {
        return Ok(File::Flac);
    }
    if b.starts_with(b"OggS") {
        return Ok(File::Ogg);
    }
    if b.get(4..8) == Some(b"ftyp") {
        return Ok(File::Mp4);
    }
    // (AAC in ADTS frames begins with MPEG audio's sync and says layer 0, which MPEG audio itself has not)
    if b.len() >= 2 && b[0] == 0xff && b[1] & 0xf6 == 0xf0 {
        return Ok(File::Adts);
    }
    match sniff(b) {
        Some("wav") => return Ok(File::Wav),
        Some("mp3") => return Ok(File::Mp3),
        _ => {}
    }
    let what = match b {
        [] => "an empty file",
        [0x1a, 0x45, 0xdf, 0xa3, ..] => "a WebM or Matroska file",
        [b'F', b'O', b'R', b'M', ..] => "an AIFF file",
        [b'c', b'a', b'f', b'f', ..] => "a CAF file",
        [b'#', b'!', b'A', b'M', b'R', ..] => "an AMR file",
        _ => "a file of no kind known here",
    };
    err(format!("the audio is {what}: WAV, FLAC, MP3, Ogg (Vorbis or Opus), M4A and AAC are read"))
}

/// `b` without the ID3v2 tag it begins with (its length is 28 bits, seven a byte; a footer of ten bytes where the flag says so).
fn untagged(b: &[u8]) -> &[u8] {
    if b.len() < 10 || !b.starts_with(b"ID3") {
        return b;
    }
    let len = b[6..10].iter().fold(0usize, |n, x| n << 7 | (*x & 0x7f) as usize);
    let end = 10 + len + if b[5] & 0x10 != 0 { 10 } else { 0 };
    b.get(end..).unwrap_or(&[])
}

/// Whether a file's rate and channels are within the bounds, in words where they are not.
fn bounded(rate: usize, channels: usize) -> Result<()> {
    if !RATES.contains(&rate) {
        return err(format!("audio at {rate} samples a second: {} to {} are read", RATES.start(), RATES.end()));
    }
    if channels == 0 || channels > MOST_CHANNELS {
        return err(format!("audio of {channels} channels: 1 to {MOST_CHANNELS} are read"));
    }
    Ok(())
}

fn too_long(seconds: f64) -> Error {
    Error::of(Kind::Refused(413), format!("the audio is {seconds:.0} seconds long: {MOST_SECONDS} seconds at most are read, so send it in parts"))
}

/// The waveform of the file `bytes`, its channels averaged into one, at the file's own rate; `room` is asked for the bytes that its decoding holds, before a
/// sample is decoded, and what it gives is given back with the waveform. Refused in words: a kind of file that is not read, audio past the bounds (its
/// length, its rate, its channels), a file with no audio in it, one that its decoder cannot read.
pub fn decode<H>(bytes: &[u8], room: impl FnOnce(usize) -> Result<H>) -> Result<(Wave, H)> {
    let kind = kind(bytes)?;
    catch_unwind(AssertUnwindSafe(|| {
        crate::crash::expected(|| match kind {
            File::Wav => {
                let (rate, channels, frames) = crate::audio::extent(bytes)?;
                bounded(rate, channels)?;
                if frames > MOST_SECONDS * rate {
                    return Err(too_long(frames as f64 / rate as f64));
                }
                let held = room(frames * 4)?;
                Ok((crate::audio::wav(bytes)?, held))
            }
            _ => coded(kind, bytes, room),
        })
    }))
    .unwrap_or_else(|_| err("the audio cannot be decoded: its file is damaged"))
    .and_then(|(w, held)| if w.samples.is_empty() { err("the file has no audio in it") } else { Ok((w, held)) })
}

/// A decoder's error in the words a request is refused with.
fn unread(e: symphonia::core::errors::Error) -> Error {
    Error(format!("the audio cannot be read: {e}"))
}

/// `decode` for a file whose audio is compressed.
fn coded<H>(kind: File, bytes: &[u8], room: impl FnOnce(usize) -> Result<H>) -> Result<(Wave, H)> {
    let bytes = if matches!(kind, File::Mp3 | File::Adts) { untagged(bytes) } else { bytes };
    let source = MediaSourceStream::new(Box::new(std::io::Cursor::new(bytes)), Default::default());
    let meta = MetadataOptions::default().limit_tag_bytes(Limit::Maximum(1 << 16)).limit_visual_bytes(Limit::Maximum(1 << 16));
    let mut file = symphonia::default::get_probe().probe(&Hint::new(), source, FormatOptions::default(), meta).map_err(unread)?;
    let Some(track) = file.default_track(TrackType::Audio) else { return err("the file has no audio in it") };
    let id = track.id;
    let Some(params) = track.codec_params.as_ref().and_then(|p| p.audio()).cloned() else { return err("the file does not say how its audio is coded") };
    let opus = params.codec == CODEC_ID_OPUS;
    let rate = if opus { OPUS_RATE } else { params.sample_rate.map_or(0, |r| r as usize) };
    bounded(rate, params.channels.as_ref().map_or(1, |c| c.count()))?;
    // (how long the header says it is: an MP3's may be a guess from its first frame, so its bytes say the most it can be; one that says nothing is taken at
    // the most a file may be)
    let said = track.duration.zip(track.time_base).map(|(d, t)| t.calc_duration_saturating(d).as_secs_f64()).filter(|_| kind != File::Mp3);
    if let Some(s) = said.filter(|s| *s > MOST_SECONDS as f64) {
        return Err(too_long(s));
    }
    let most = match kind {
        File::Mp3 => (bytes.len() / MP3_LEAST + 1).min(MOST_SECONDS),
        _ => said.map_or(MOST_SECONDS, |s| s as usize + 2).min(MOST_SECONDS),
    };
    let held = room(bytes.len() + most * rate * 4)?;
    let mut out = Out { rate: 0, channels: 0, samples: Vec::with_capacity(most * rate), most, packets: 0, bad: 0 };
    if opus {
        out.opus(&mut *file, id, params.extra_data.as_deref())?;
    } else {
        out.others(&mut *file, id, &params)?;
    }
    // (a frame or two that cannot be read are a file cut out of a longer one; more is speech that would be missing from the answer without a word)
    if out.bad * 10 > out.packets {
        return err(format!("the audio cannot be read: {} of its {} packets are damaged", out.bad, out.packets));
    }
    out.samples.shrink_to_fit();
    Ok((Wave { rate: out.rate, channels: out.channels, samples: out.samples }, held))
}

/// A waveform as its packets are decoded.
struct Out {
    rate: usize,
    channels: usize,
    samples: Vec<f32>,
    /// The seconds that room was asked for.
    most: usize,
    packets: usize,
    bad: usize,
}

impl Out {
    /// The track's next packet; None at the end of the file, or where the rest of it is missing.
    fn next(&mut self, file: &mut dyn FormatReader, id: u32) -> Result<Option<symphonia::core::packet::Packet>> {
        use symphonia::core::errors::Error as E;
        loop {
            if stop_asked() {
                return Err(Error::of(Kind::Request, GONE));
            }
            match file.next_packet() {
                Ok(Some(p)) if p.track_id == id => {
                    self.packets += 1;
                    return Ok(Some(p));
                }
                Ok(Some(_)) => {}
                Ok(None) => return Ok(None),
                Err(E::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(unread(e)),
            }
        }
    }

    /// `pcm`, frames of `channels` samples at `rate`, averaged into one channel after the others.
    fn put(&mut self, pcm: &[f32], rate: usize, channels: usize) -> Result<()> {
        if self.rate == 0 {
            bounded(rate, channels)?;
            (self.rate, self.channels) = (rate, channels);
        }
        if (rate, channels) != (self.rate, self.channels) {
            return err("the audio changes its rate or its channels on the way: send each part as a file of its own");
        }
        if self.samples.len() + pcm.len() / channels > self.most * rate {
            return Err(if self.most == MOST_SECONDS { too_long(MOST_SECONDS as f64 + 1.0) } else { Error("the audio is longer than its file says".into()) });
        }
        for f in pcm.chunks_exact(channels) {
            let v = f.iter().sum::<f32>() / channels as f32;
            self.samples.push(if v.is_finite() { v } else { 0.0 });
        }
        Ok(())
    }

    fn others(&mut self, file: &mut dyn FormatReader, id: u32, params: &symphonia::core::codecs::audio::AudioCodecParameters) -> Result<()> {
        use symphonia::core::errors::Error as E;
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|_| Error("the file's audio is of a codec that is not read here: PCM, FLAC, MP3, Vorbis, Opus and AAC are".into()))?;
        let mut pcm: Vec<f32> = Vec::new();
        while let Some(p) = self.next(file, id)? {
            match decoder.decode(&p) {
                Ok(b) => {
                    let (rate, channels) = (b.spec().rate() as usize, b.spec().channels().count());
                    b.copy_to_vec_interleaved(&mut pcm);
                    if !pcm.is_empty() {
                        self.put(&pcm, rate, channels)?;
                    }
                }
                Err(E::DecodeError(_) | E::IoError(_)) => self.bad += 1,
                Err(e) => return Err(unread(e)),
            }
        }
        Ok(())
    }

    /// Opus's packets, by the head that its file has for it (RFC 7845: its channels, and how they are mapped).
    fn opus(&mut self, file: &mut dyn FormatReader, id: u32, head: Option<&[u8]>) -> Result<()> {
        let channels = match head {
            Some(h) if h.len() >= 19 && h[18] == 0 && matches!(h[9], 1 | 2) => h[9] as usize,
            _ => return err("the file's Opus audio is not of one or two channels: send it mono or stereo"),
        };
        let mut decoder = opus_decoder::OpusDecoder::new(OPUS_RATE as u32, channels).map_err(|e| Error(format!("the audio cannot be read: {e}")))?;
        let mut pcm = vec![0f32; decoder.max_frame_size_per_channel() * channels];
        while let Some(p) = self.next(file, id)? {
            match decoder.decode_float(&p.data, &mut pcm, false) {
                Ok(n) => {
                    // (what the file says is not of the audio: the codec's run-in at the start, the last packet's end)
                    let (from, less) = (p.trim_start.get() as usize, p.trim_end.get() as usize);
                    let to = n.saturating_sub(less);
                    if from < to {
                        self.put(&pcm[from * channels..to * channels], OPUS_RATE, channels)?;
                    }
                }
                Err(_) => self.bad += 1,
            }
        }
        Ok(())
    }
}

/// Where `samples` at `rate` a second are cut into pieces of at most `PIECE_SECONDS`: each piece ends at the start of the quietest tenth of a second of its
/// last second, and the next one begins there, so that no sample is lost or read twice.
pub fn pieces(samples: &[f32], rate: usize) -> Vec<Range<usize>> {
    let (most, look, window) = (PIECE_SECONDS * rate, LOOK_SECONDS * rate, (rate / WINDOWS).max(1));
    let (mut out, mut at) = (Vec::new(), 0);
    while samples.len() - at > most {
        let from = at + most - look;
        let cut = from + quietest(&samples[from..at + most], window);
        out.push(at..cut);
        at = cut;
    }
    out.push(at..samples.len());
    out
}

/// Where the window of the least energy begins in `s`, the first of equal ones.
fn quietest(s: &[f32], window: usize) -> usize {
    let energy = |w: &[f32]| w.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>();
    let mut best = (f64::INFINITY, 0);
    for (i, w) in s.chunks_exact(window).enumerate() {
        let e = energy(w);
        if e < best.0 {
            best = (e, i * window);
        }
    }
    best.1
}

/// `samples` as a WAV file of 32-bit floats, one channel at `rate`: the values themselves, as the clip's reader takes them.
pub fn wav_file(samples: &[f32], rate: usize) -> Vec<u8> {
    let len = samples.len() * 4;
    let mut b = Vec::with_capacity(44 + len);
    b.extend(b"RIFF");
    b.extend(((36 + len) as u32).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(3u16.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend((rate as u32).to_le_bytes());
    b.extend((rate as u32 * 4).to_le_bytes());
    b.extend(4u16.to_le_bytes());
    b.extend(32u16.to_le_bytes());
    b.extend(b"data");
    b.extend((len as u32).to_le_bytes());
    b.extend(samples.iter().flat_map(|x| x.to_le_bytes()));
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(b: &[u8]) -> Result<Wave> {
        decode(b, |_| Ok(())).map(|x| x.0)
    }

    #[test]
    fn a_file_is_what_its_first_bytes_say() {
        assert_eq!(kind(b"fLaC....").unwrap(), File::Flac);
        assert_eq!(kind(b"OggS....").unwrap(), File::Ogg);
        assert_eq!(kind(b"\0\0\0\x20ftypM4A ").unwrap(), File::Mp4);
        assert_eq!(kind(&[0xff, 0xf1, 0x50, 0x80]).unwrap(), File::Adts);
        assert_eq!(kind(&[0xff, 0xfb, 0x90, 0x00]).unwrap(), File::Mp3);
        assert_eq!(kind(b"ID3\x04\0\0\0\0\0\0").unwrap(), File::Mp3);
        for (b, what) in [(&b""[..], "an empty file"), (&b"\x1a\x45\xdf\xa3"[..], "WebM"), (&b"\x89PNG"[..], "no kind known")] {
            let e = all(b).unwrap_err().to_string();
            assert!(e.contains(what) && e.contains("WAV, FLAC, MP3"), "{e}");
        }
    }

    #[test]
    fn a_wav_file_is_read_back_and_its_room_is_asked_for() {
        let s: Vec<f32> = (0..1000).map(|i| (i as f32 / 50.0).sin()).collect();
        let mut asked = 0;
        let (w, held) = decode(&wav_file(&s, 16_000), |n| {
            asked = n;
            Ok("held")
        })
        .unwrap();
        assert_eq!((w.rate, w.channels, held, asked), (16_000, 1, "held", 4000));
        assert_eq!(w.samples, s);
        // (no room: nothing is decoded, and the refusal is the room's own)
        let e = decode::<()>(&wav_file(&s, 16_000), |_| Err(Error::of(Kind::Refused(429), "none"))).unwrap_err();
        assert_eq!(e.kind, Kind::Refused(429));
    }

    #[test]
    fn audio_past_the_bounds_is_refused_before_it_is_decoded() {
        let never = |_: usize| -> Result<()> { panic!("room was asked for") };
        let e = decode(&wav_file(&[0.0; 10], 1000), never).unwrap_err().to_string();
        assert!(e.contains("1000 samples a second"), "{e}");
        let e = decode(&wav_file(&[], 16_000), |_| Ok(())).unwrap_err().to_string();
        assert!(e.contains("no audio"), "{e}");
        let e = decode(&wav_file(&vec![0.0; 8_000 * (MOST_SECONDS + 1)], 8_000), never).unwrap_err();
        assert!(e.kind == Kind::Refused(413) && e.msg.contains("601 seconds"), "{e}");
    }

    #[test]
    fn a_damaged_file_is_an_error_in_words() {
        for head in [&b"fLaC"[..], b"OggS", b"\0\0\0\x20ftypM4A ", b"\xff\xfb\x90\x00", b"\xff\xf1\x50\x80", b"ID3\x04\0\0\x7f\x7f\x7f\x7f"] {
            for fill in [0u8, 0x55, 0xff] {
                let mut b = head.to_vec();
                b.extend(std::iter::repeat_n(fill, 5000));
                assert!(all(&b).is_err(), "{head:?} {fill}");
            }
        }
    }

    #[test]
    fn a_tag_is_passed_over() {
        let mut b = b"ID3\x04\0\0\0\0\x01\x02".to_vec();
        b.extend([9; 130]);
        b.extend(b"rest");
        assert_eq!(untagged(&b), b"rest");
        assert_eq!(untagged(b"ID3\x04\0\0\x7f\x7f\x7f\x7f..."), b"");
        assert_eq!(untagged(b"none"), b"none");
    }

    #[test]
    fn long_audio_is_cut_where_it_is_quietest() {
        let rate = 1000;
        // 70 seconds of a loud sound, silent for two tenths of a second at 29.4 and at 58.9
        let mut s = vec![0.5f32; 70 * rate];
        s[29_400..29_600].fill(0.0);
        s[58_900..59_100].fill(0.0);
        let p = pieces(&s, rate);
        assert_eq!(p, [0..29_400, 29_400..58_900, 58_900..70_000]);
        assert!(p.iter().all(|r| r.len() <= PIECE_SECONDS * rate));
        // (within one piece: whole)
        assert_eq!(pieces(&s[..30 * rate], rate), vec![0..30 * rate]);
    }
}
