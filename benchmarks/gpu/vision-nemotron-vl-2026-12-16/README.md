# Nemotron 3.5 reads images: its RADIO tower and projector on the RTX 4080 SUPER (2026-12-16)

The release: `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` (revision fb0ee0bc), 63 files. Its vision tower and projector are 396 tensors
(about 1.7 GB) in four of them. Before this change the engine ran its text model alone and left the tower by name.

**Result. The release's tower and projector, run alone on their own weights on the RTX 4080 SUPER: `towercheck` passes on three pictures, every
stage of the 32 layers and the projector within its bound (the nearest at 0.38 of it). Beside transformers' RADIO and Nemotron omni classes on the CPU,
the engine's rows are as near the class run in f32 as the class run in bf16 is (mean cosine a row 0.9998, 0.9999 and 0.9999, where the class's bf16 is
at 0.9999 on each). The pixel tensor is the release's processor's in bf16 to the bit but for 35 of 2,565,120 values (each one bf16 step apart: the
resize's f32 sums in another order). The family's small random model answers images through `serve` on the OpenAI, Anthropic and Ollama APIs. The
whole release was not run with an image: its text model does not fit 16 GB.**

Machine: the RTX 4080 SUPER (16 GB, sm_89), the engine built in CI's image, every GPU run through the machine's queue. The class runs used
transformers 5.18.0 and torch 2.13.0 on the same machine's CPU. Nothing here is a timing.

## What the release's tower is

| part | the release |
| :--- | :--- |
| pixels | the release's processor (`NemotronH_Omni_Reasoning_V3ImageProcessor`, as vLLM's reads it too): the grid of 16-pixel patches near the picture's own, at least 1,024 and at most 13,312 patches (the engine's top of 1,048,576 pixels lowers the most to 4,096), each side whole blocks of 2 x 2; bicubic, antialiased, on the pixels as f32 values; (x / 255 - mean) / std a channel in f32, the CLIP mean and deviation |
| patch stage | a product with no bias of a patch's 768 values; plus the learned table of 128 x 128 rows resized bilinearly to a square of the grid's longer side and cut to the grid from its top left; then 10 learned rows (3 class tokens, 7 registers) before the patches (`PatchEmbed::LinearCropTable`) |
| 32 layers | LayerNorms with biases (eps 1e-6); attention of 16 heads of 80 over every row of the image and the 10 rows, no rotary, q, k and v one product with a bias; an MLP of 5,120 with GELU (`TowerMixer::Windowed` at theta 0) |
| projector | the 10 rows dropped; the tower's final LayerNorm (the release's text model has a draft layer); each block of 2 x 2 patches' rows side by side (pixel shuffle v2); an RMS norm of 5,120 rounded once; a product into 20,480, relu2, a product into the text's 4,096, no biases (`kinds::Shuffle`) |
| splice | `<img>`, `<image>` a block, `</img>`; the rows written over the `<image>` tokens in order; plain positions (the text model has none) |

No new kernel; the windowed tower's executor runs it, its relu2 a new activation code of the product's bias kernel.

## (a) The release's tower, stage by stage (RTX 4080 SUPER)

`scripts/towerdir.py` made the directory: the release's config, processor settings and tokenizer, the tower's and projector's tensors read by range
from the four files that hold them into one file, a one-value stand-in for each other tensor. `glyd-engine towercheck DIR wide.png tall.png large.png
--out D` (`out/towercheck.txt`; the pictures are `tests/clients/image_check.py make`'s).

| picture | patches | tokens | the nearest stage to its bound |
| :--- | ---: | ---: | :--- |
| `wide.png`, 320 x 230 | 28 x 38 | 266 | 0.38 (layer 0) |
| `tall.png`, 150 x 420 | 54 x 20 | 270 | 0.22 (the projector) |
| `large.png`, 720 x 400 | 26 x 46 | 299 | 0.34 (layer 1) |

Each picture is grown to the processor's least of 1,024 patches.

## (b) Against the release's processor and transformers' classes (CPU)

`scripts/rows_ref.py` (`out/rows.txt`).

The pixel tensor: the release's own processor (its `image_processing_nemotron_h_omni.py`, which vLLM's reads the same way) and transformers' (its
rescale and normalization fused) against the engine's (`towercheck --out`), each cast to bf16 as the model casts it:

| picture | values | the release's processor: the engine's bits | transformers' processor |
| :--- | ---: | ---: | ---: |
| `wide.png` | 817,152 | all but 3 | all but 3 |
| `tall.png` | 829,440 | all but 1 | all but 1 |
| `large.png` | 918,528 | all but 31 | all but 47 |

Each value that differs is one bf16 step apart: torch's antialiased resize of f32 pixels sums its taps in another order than the engine's (about a
third of the f32 values after the resize are torch's to the bit, the rest within 3e-4 on pixels of 0 to 255), and a few land on the other side of a bf16 rounding.

The rows: the release's tower by `RadioModel` (q, k and v split as transformers' conversion splits them, its normalization made external as the class
makes it), the final LayerNorm, the class's pixel shuffle and `NemotronH_Omni_Reasoning_V3MultiModalProjector`, in bf16 and in f32, on the engine's
own pixels:

| picture | rows, mean cosine to the class in f32: the engine | the class in bf16 | the least row: the engine | the class in bf16 |
| :--- | ---: | ---: | ---: | ---: |
| `wide.png` | 0.9998 | 0.9999 | 0.979 | 0.992 |
| `tall.png` | 0.9999 | 0.9999 | 0.999 | 0.999 |
| `large.png` | 0.9999 | 0.9999 | 0.992 | 0.990 |

The engine to the class in bf16: mean 0.9999 or more, least row 0.986 (`wide.png`).

## (c) The small random model (RTX 4080 SUPER)

`logitsmodel nemotron-vl DIR --servable` (the family's small text model, four layers "M*ME" 2,688 wide, under the omni wrapper, beside a tower of two
layers 256 wide of four heads of 64, the final LayerNorm and the projector), then `scripts/ci_serve_images.sh`'s checks for it
(`out/ci-serve-images.txt`).

`towercheck` on two pictures (PASS), then `serve` and `tests/clients/image_check.py`: an image's tokens in the prompt between its two marks, the same
request twice, a large image, two images, an image in a later turn, a stream, the Anthropic image block and Ollama's `images`, bytes that are no image
refused; `serve --exact-replies` with the towers off, and the text-only model's refusal. Every check passes (24).

## Not shown

- The whole release with an image (its text model is 120B parameters, past 16 GB): no greedy tokens on an image prompt, no outside engine compared.
- Images past 4,096 patches (about 1,024 pixels a side) as the release reads them (up to 13,312): the engine's top of pixels lowers the most.
- Several images in one prompt: the release's template labels each "<image N>"; the server writes an image part as its tokens alone.
- Video; levels other than penguin with an image; Bolt's tower (the same kind with no final LayerNorm) was not run on its own tensors.
