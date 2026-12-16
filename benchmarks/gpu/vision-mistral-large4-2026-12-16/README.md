# Mistral Large reads images: its Pixtral tower and projector on the RTX 4080 SUPER (2026-12-16)

The release: `mistralai/Mistral-Large-4-1T-A52B` (revision 6c0166e1), Mistral's consolidated checkpoint, 54 files. Its vision tower and projector are
276 bf16 tensors (about 3.5 GB) in one of them. Before this change the engine ran its text model alone and left the tower by name.

**Result. The release's tower and projector, run alone on their own weights on the RTX 4080 SUPER: `towercheck` passes on three pictures, every stage of
the 30 layers and the projector within its bound (the nearest at 0.35 of it). The pixel tensor is transformers' processor's to the bit on four pictures
(one shrunk to the longest side). Beside transformers' Pixtral and Mistral 3 classes on the CPU, the engine's rows are as near the class run in f32 as the
class run in bf16 is (mean cosine a row 0.982, 0.963 and 0.965, where the class's bf16 is at 0.982, 0.958 and 0.959). The family's small random model
answers images through `serve` on the OpenAI, Anthropic and Ollama APIs. The whole release was not run with an image: its text model needs a cluster.**

Machine: the RTX 4080 SUPER (16 GB, sm_89), the engine built in CI's image, every GPU run through the machine's queue. The class runs used
transformers 5.18.0 and torch 2.13.0 on the same machine's CPU. Nothing here is a timing.

## What the release's tower is

| part | the release |
| :--- | :--- |
| pixels | Pixtral's processor: the longest side at most 1,540 (the engine's top of 1,048,576 pixels lowers it to 1,024), both sides divided by the larger ratio and floored, then each up to whole blocks of 2 x 2 patches of 14 pixels; bicubic, antialiased, on the 8-bit pixels; (x - 255 mean) / (255 std) a channel in f32, the CLIP mean and deviation |
| patch stage | a product with no bias of a patch's 588 values (padded to 640 for the products), an RMS norm (`PatchEmbed::LinearRms`) |
| 30 layers | RMS norms; attention of 16 heads of 128 over the whole image, no biases, turned by Pixtral's 2-D rotary (the row on the even frequencies of 10000^(-2i/128), the column on the odd ones, cos and sin rounded to bf16), q and k kept in Mistral's interleaved pairs and turned so (`TowerMixer::Axial`); a gated SiLU MLP of 6,144 |
| projector | an RMS norm, each block of 2 x 2 patches as one row of their channels interleaved (torch's unfold) through the merging product, then two products into the text's 6,144 with a GELU between, no biases (`Projector::merging`) |
| splice | `[IMG]` a block, each row of blocks ended by `[IMG_BREAK]` and the last by `[IMG_END]`; the rows written over the runs of `[IMG]` in order; plain positions (`ImagePositions::Lines`) |

New kernels: the heads' preparation takes no norm, a table of each half's angles and interleaved pairs; an attention for heads of up to 128.

## (a) The release's tower, stage by stage (RTX 4080 SUPER)

`scripts/towerdir.py` made the directory: the release's config, processor settings and tokenizer, the tower's and projector's tensors read by range
from the one shard that holds them (2 requests) into one file, a one-value stand-in for each other tensor. `glyd-engine towercheck DIR wide.png tall.png
large.png --out D` (`out/towercheck.txt`; the pictures are `tests/clients/image_check.py make`'s).

| picture | patches | tokens | the nearest stage to its bound |
| :--- | ---: | ---: | :--- |
| `wide.png`, 320 x 230 | 18 x 24 | 108 | 0.35 (layer 2) |
| `tall.png`, 150 x 420 | 30 x 12 | 90 | 0.26 (layer 8) |
| `large.png`, 720 x 400 | 30 x 52 | 390 | 0.33 (layer 2) |

## (b) Against transformers' classes (CPU)

`scripts/pixels.py` (`out/pixels.txt`): the processor's pixel tensor (`PixtralImageProcessor`, its default torchvision backend) against the engine's
(`towercheck --patches=1`): 254,016, 211,680, 917,280 and 1,566,432 values, every one the same bits (the fourth a 1,500 x 701 picture shrunk to 1,024).

`scripts/rows_ref.py` (`out/rows.txt`): the release's tower by `PixtralVisionModel` and its projector by `Mistral3MultiModalProjector` (Mistral Large's
own class is Mistral 3's; its module came after 5.18.0), the release's q and k permuted for the class's `rotate_half` as transformers' conversion
permutes them, in bf16 and in f32.

| picture | rows, mean cosine to the class in f32: the engine | the class in bf16 | the least row: the engine | the class in bf16 |
| :--- | ---: | ---: | ---: | ---: |
| `wide.png` | 0.9820 | 0.9819 | 0.628 | 0.509 |
| `tall.png` | 0.9631 | 0.9580 | 0.262 | 0.327 |
| `large.png` | 0.9651 | 0.9594 | 0.222 | 0.072 |

The tower is deep and its bf16 drift large: the class's own bf16 run is at 0.96 to 0.98 of its f32 run. The engine is as near f32 as that, or nearer.

## (c) The small random model (RTX 4080 SUPER)

`logitsmodel mistral-vl DIR --servable` (the family's small text model under the wrapper, beside a tower of two layers 640 wide of five heads of 128),
then `scripts/ci_serve_images.sh`'s checks for it (`out/ci-serve-images.txt`): `towercheck` on two pictures (PASS), then `serve` and
`tests/clients/image_check.py`: an image's tokens in the prompt with a mark a row, the same request twice, a large image, two images, an image in a
later turn, a stream, the Anthropic image block and Ollama's `images`, bytes that are no image refused; `serve --exact-replies` with the towers off.
Every check passes (18). The script's other families' cases pass on the same build (160 checks in all).

## Not shown

- The whole release with an image (its text model is 1T parameters): no greedy tokens on an image prompt, no outside engine compared.
- Images past 1,024 pixels a side as the release reads them (up to 1,540): the engine's top of pixels lowers the longest side.
- Video; levels other than penguin with an image.
