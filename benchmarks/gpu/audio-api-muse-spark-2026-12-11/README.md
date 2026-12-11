# Audio input through the API: Muse Spark's clips read as the release's processor reads them, its tower on an L4, the small model through `serve` (2026-12-11)

The release: `meta-models/Muse-Spark-Open-816B-A42B` (Hugging Face repository created 2026-09-15). Its files were read from
`unsloth/Muse-Spark-Open-816B-A42B`, whose files are the release's byte for byte, because the build machines carry no Hub credentials and the release
is gated (as for the vision and audio tower records of 2026-12-09).

**Result. A chat request's clip (an `input_audio` part, a WAV file in base64) is read as the release's processor reads it: on two clips at the tower's
24 kHz (mono 16-bit, and stereo 16-bit averaged into one) the prompt's ids are the processor's, 170 of 170 and 228 of 228, and the samples the tower
reads are the feature extractor's to the bit, in f32 and in bf16 (32,640 and 144,000 values). Two clips at other rates (16 kHz mono, 44.1 kHz stereo)
are resampled by the engine's own resampler within 1.4e-6 of torchaudio's `resample` (vLLM's resampler), with the processor's ids. The release's own
audio tower passes `towercheck` on all four clips on an L4 (the two resampled ones too), every step within its bound, the nearest at 0.55 of it. The
family's small random model answers clips on the OpenAI and Ollama APIs of `serve` in every check of the GPU job's image script. The release itself
never answered about a clip: its text model is 1.6 TB and needs a cluster.**

Machines: one NVIDIA L4 (sm_89, 24 GB), the engine built in CI's image as CI's GPU job builds it, every run on the card under the machine's GPU lock;
the processor's side on the CPU of the RTX 4080 SUPER machine (transformers 5.18.0, torch 2.13.0, torchaudio 2.11.0). Nothing here is a timing.

## (a) The release's reading of a clip, beside the engine's (CPU)

`glyd-engine towercheck DIR CLIP.wav --samples=1 --out D` reads each clip as a request's clip is read (`audio::Hearing::clip`) and makes the prompt of a
chat whose user's message is the clip and a question as the server makes it (`server::messages_for`, the release's chat template with `current_date`
2026-12-11, its tokenizer, the clip's place made long): `out/samples.txt`. `scripts/processor_ref.py` does the release's processor's steps with
transformers 5.18.0's own parts (5.18.0 has no class of Muse Spark's processor): the release's tokenizer and template, the feature extractor's padding
(`SequenceFeatureExtractor.pad` with the release's `processor_config.json`), and the place of a clip as `MuseSparkProcessor.replace_audio_token`
writes it: `<|soft_audio_start|>`, ceil(samples / 1,920) `<|audio|>`, `<|soft_audio_end|>` (`out/processor.txt`).

| clip (`scripts/clips.py`) | as sent | tokens | prompt ids the processor's | samples the extractor's, f32 / bf16 |
| :--- | :--- | ---: | ---: | :--- |
| `tone.wav`, a rising tone | 24 kHz, mono, 1.3 s | 17 | 170 of 170 | 32,640 of 32,640 / 32,640 of 32,640 |
| `stereo.wav`, a chord and a sweep with noise | 24 kHz, stereo, 6 s | 75 | 228 of 228 | 144,000 of 144,000 / 144,000 of 144,000 |
| `low.wav`, a fading tone | 16 kHz, mono, 1 s | 13 | 166 of 166 | resampled: within 1.5e-7 of torchaudio's (mean 1.6e-8); bf16 24,949 of 24,960 |
| `cd.wav`, two tones and a high one | 44.1 kHz, stereo, 2 s | 25 | 178 of 178 | resampled: within 1.4e-6 of torchaudio's (mean 1.7e-7); bf16 47,949 of 48,000 |

The processor takes 24 kHz alone; a clip at another rate is resampled before it, by the server (vLLM: torchaudio's `resample` by default). The engine's
resampler is the same filter, written in Rust: a windowed sinc (Hann, 6 zero crossings, the cut-off at 0.99 of the lower rate's half), its table made as
torchaudio makes it. Its sums are f32 in another order than torch's convolution, so it is not the same to the bit.

## (b) The release's audio tower on the four clips (L4)

`glyd-engine towercheck DIR tone.wav stereo.wav low.wav cd.wav` (`out/release-tower.txt`; DIR made as in the record of 2026-12-09:
`benchmarks/gpu/audio-muse-spark-2026-12-09/scripts/audiodir.py`, the tower's 72 tensors read by range). Each step on the engine's own input
against the CPU reference; the clips at other rates are resampled by the reader first. The tower's buffers are now sized by the step that writes the
most (a stage's rows times its widest), not by the first stage's rows times the widest of all: a 60-second clip of the release's tower takes 0.9 GB
beside its weights, where it took 7.4 GB.

| clip | samples at 24 kHz | tokens | the nearest step to its bound |
| :--- | ---: | ---: | :--- |
| `tone.wav` | 31,200 | 17 | 0.29 (the projection) |
| `stereo.wav` | 144,000 | 75 | 0.55 (stage 3's patch stage) |
| `low.wav` | 24,000 | 13 | 0.50 (stage 1's patch stage) |
| `cd.wav` | 48,000 | 25 | 0.47 (the projection) |

## (c) The small random model through `serve` (L4)

`scripts/ci_serve_images.sh` (`out/ci-serve-images.txt`), as the GPU job runs it: the five families' image checks as before, and for the `muse` case,
whose small model has an audio tower of the release's kind, `towercheck` on a clip at 24 kHz and one at 16 kHz, then `tests/clients/image_check.py`'s
clips: `/v1/glyd/info` and `/api/show` say the model reads audio; a clip's place is its tokens between its two marks, as many as the processor's
arithmetic says (17, 13 at 16 kHz, 7 at 44.1 kHz in two channels), and the usage counts them; the same clip twice is the same reply and another clip of
the same length another (its rows reach the text); two clips and an image in one message; an `audio_url` data URL is the same prompt as `input_audio`;
a stream; Ollama's `images` carrying a WAV file; MP3, bytes that are no WAV file, a clip of 61 s and a system message's clip refused in words. A model
of text alone refuses an `input_audio` part. Every check passes.

## Not shown

- The release answering about a clip: its text model was never run (no machine here holds it).
- MP3: refused. `nanomp3` (MIT or Apache-2.0, no `unsafe`, one dependency) is a small decoder the dependency policy allows, but no machine here has an
  MP3 encoder to make a clip to test it with.
- A clip fetched over http(s) (`audio_url` with a URL: the image fetch's code, not run here); a clip near the 60-second bound on the release's tower.
- `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/realtime`, video.
