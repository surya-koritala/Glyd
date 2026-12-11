#![no_main]
use glyd_engine::audio::{resample, sniff, wav, Hearing};
use libfuzzer_sys::fuzz_target;

// A clip's bytes as a request sends them: what they are (`sniff`), the WAV reader, the resampler from the file's rate to the audio tower's on a short piece,
// and the clip as the server reads it (`Hearing::clip`: within its bounds, resampled, padded to whole tokens).
fuzz_target!(|data: &[u8]| {
    let _ = sniff(data);
    if let Ok(w) = wav(data) {
        assert!(w.rate > 0 && w.channels > 0 && w.samples.iter().all(|v| v.is_finite()));
        // (a piece whose resampled length is small: the reader of a request bounds a clip's seconds before it resamples)
        let piece = &w.samples[..w.samples.len().min(4096)];
        if (piece.len() as u64) * 24_000 / (w.rate as u64) < 1 << 16 {
            if let Ok(r) = resample(piece, w.rate, 24_000) {
                assert!(r.len() as u64 <= (piece.len() as u64 * 24_000).div_ceil(w.rate as u64) + 1);
            }
        }
    }
    let h = Hearing { rate: 24_000, per_token: 1920, token: 7, marks: [5, 6], place: "<|audio|>" };
    if let Ok(img) = h.clip(data) {
        let c = img.clip.as_ref().expect("a clip");
        assert!(c.tokens >= 1 && c.samples.len() == c.tokens * 1920 && img.tokens() == c.tokens);
    }
});
