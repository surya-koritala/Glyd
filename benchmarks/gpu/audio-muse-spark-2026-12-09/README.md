# meta-models/Muse-Spark-Open-816B-A42B's audio tower: described, its CPU reference, the release's tower on an L4 (2026-12-09)

The release: `meta-models/Muse-Spark-Open-816B-A42B` (Hugging Face repository created 2026-09-15). Its audio tower is 72 tensors, 235,680,768 bytes in
bf16, spread over six of its 65 shards. Before this change the description left it by name.

**Result. The tower is described (`kinds::AudioDesc`), has a CPU reference and runs on the GPU, and `towercheck` holds it step by step. The release's own
audio tower, read alone by range from its shards, passes on an L4 on two clips (17 and 75 tokens), every step within its bound, the nearest at 0.47 of
it. Set beside the same tower assembled from transformers 5.18.0's own modules on the CPU, the engine's rows are within cosine 0.99995 of them in f32 a
row (the least 0.99978), as near as the modules' own bf16 run. No request carries audio yet: the server's audio input is the work left (below). The
release itself was never run.**

Machine: one NVIDIA L4 (sm_89), the engine built in CI's image as CI's GPU job builds it; every run on the card under the machine's GPU lock. The
modules' run (`scripts/audio_ref.py`) ran on the CPU of the RTX 4080 SUPER machine (transformers 5.18.0, torch 2.13.0). Nothing here is a timing.

The tower's tensors were read from `unsloth/Muse-Spark-Open-816B-A42B`, whose files are the release's byte for byte (the same git objects), because the
build machines carry no Hub credentials and the release is gated.

## The tower

A causal convolutional pyramid over the raw waveform, mono at 24,000 samples a second; no attention and no spectrogram (transformers' `MuseSparkAudioModel`,
its main branch; llama.cpp's `muse-spark-audio.cpp` reads it the same way):

| step | the release |
| :--- | :--- |
| a stage's patch stage (4 stages) | 16, 6, 5 and 4 consecutive rows folded into one (1,920 samples a token: 80 ms); a product with a bias into 256, 512, 1,024 and 2,048; an RMS norm with a weight |
| a stage's blocks (2 each) | x += fc2(GELU(fc1(rms(conv(x))))): a depthwise causal convolution of 7 taps with a bias (zeros before the start), an RMS norm with a weight, an MLP of four times the width |
| the end | an RMS norm, a product with a bias into the text's 8,192, an RMS norm |

Every RMS norm takes 1e-6 and rounds once. The release then norms each row with no weight, as its embedding norms a token's row: the text model's own
embedding norm, which reads a clip's rows in its tokens' place. The waveform is cast to bf16 as the model reads it, and padded with zeros to whole tokens.
A clip is `<|soft_audio_start|>`, as many `<|audio|>` as its tokens, `<|soft_audio_end|>`.

The executor (`src/audio.rs`) puts the tower's 236 MB on the GPU when it is opened. A product is the engine's dense kernel with its bias rounded once.
The norm and the convolution are two new kernels (`au_rms`, `au_conv`), and the first stage's 16 values a row are padded to the products' step. The
CPU reference is `runtime/reference/audio.rs`.

## (a) The release's tower, step by step (L4)

`glyd-engine towercheck DIR CLIP.wav --out D` (`out/audio-*.txt`; `scripts/audiodir.py` made DIR: the release's config, processor settings and index,
the 72 tensors read by range from their shards, a one-value stand-in for every other tensor, which no check reads). Each step is run by the executor
and set beside the CPU reference on the engine's own input.

| clip | samples | tokens | the nearest step to its bound | the whole tower from the reference | its noise floor |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `tone.wav` (1.3 s, a rising tone) | 31,200 | 17 | 0.29 (the projection) | 5.9e-3 | 1.4e-2 |
| `mix.wav` (6 s, two tones and noise) | 144,000 | 75 | 0.47 (stage 1's patch stage) | 6.1e-3 | 7.1e-3 |

## (b) Against transformers' modules (CPU)

transformers 5.18.0 has no class of this tower (Muse Spark's audio model came after it). `scripts/audio_ref.py` assembles it from 5.18.0's own modules as
`MuseSparkAudioModel` builds them: the causal convolution (`VoxtralRealtimeCausalConv1d`), the RMS norm (Muse Glimmer's), the activation. It loads the
release's 72 tensors into them and runs the engine's own samples (`--out`) in bf16 and in f32 (`out/audio-modules.txt`):

| clip | the engine's rows to the modules' f32: mean cosine | least | the modules' bf16 to their f32: mean | least |
| :--- | ---: | ---: | ---: | ---: |
| `tone.wav` | 0.999948 | 0.999783 | 0.999947 | 0.999802 |
| `mix.wav` | 0.999975 | 0.999958 | 0.999973 | 0.999958 |

The structure (the fold of rows, the taps' order, where each norm stands) is read from the release's code in both; the convolution, the norms and the
products here are torch's.

## (c) The small random model (L4)

The family's small model has a small audio tower of the release's kind (four stages folding 16, 6, 5 and 4 rows, widths 128 to 256, a block each).
`towercheck` on `tone.wav` passes (`out/small-model-tone.txt`), and the GPU job's image script runs it (`scripts/ci_serve_images.sh`).

## Not shown

- Audio through `serve`: no API reads audio yet.
- The release itself, its text model with a clip's rows: never run.
- Clips at other rates than 24,000 a second: refused (the engine resamples nothing).
