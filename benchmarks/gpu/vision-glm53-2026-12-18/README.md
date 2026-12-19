# zai-org/GLM-5.3-Flash reads images: its vision tower and merger on an L4 (2026-12-18)

The release: `zai-org/GLM-5.3-Flash` (Hugging Face repository created 2026-08-25), revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`, 62 safetensors
files. Its vision tower and merger are 347 tensors in bf16 (1,127,254,016 bytes), all in its last shard, `model-00062-of-00062.safetensors` (1.26 GB,
with four of the text model's tensors). Before this change the engine ran its text model alone and left `model.visual.` by name. The text model
(321 GB as released, FP8) does not fit the machines here, so this record holds the tower alone: the release's tower against its processor and its
own class, and the family's small random model through `serve`.

**Result. The pixel tensor is the release's processor's to the bit on four pictures (the canvas, the black padding and both frames of every patch),
and the image's tokens the same count. On the L4 the release's tower passes the layer check stage by stage on two pictures (every one of its 26
stages within its bound, the nearest at 0.67), and its rows for the text are as near transformers' class in f32 as that class's own bf16 is
(mean cosine 0.98112 and 0.93728, where the class's bf16 is at 0.98139 and 0.93760). The family's small random model answers images through
`serve` on the OpenAI, Anthropic and Ollama APIs in the GPU job's image checks.** What is not shown is at the end.

Machine: one NVIDIA L4 (23,034 MiB, sm_89); the engine built in CI's image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`, `scripts/ci_gpu_build.sh`),
every run that used the card through the machine's GPU queue (`gpu-run`). transformers 5.27.1 and torch 2.16.0 (CPU) in a container beside it, for
the references. Nothing here is a timing.

## What was built

| stage | the release |
| :--- | :--- |
| the image (`vision::GlmCut`, `glm_fit`) | the processor's `smart_resize` canvas: each side up to whole blocks of 28 pixels, grown to at least 16 tokens, fitted to at most 8,000 (lowered here to the server's 1,048,576 pixels, 1,337 tokens) by halving over the height; the image resized keeping its shape onto the canvas (bicubic, antialiased, on the 8-bit pixels; not grown where it holds the least) and padded black on the right and the bottom; CLIP's mean and deviation (the rescale fused, as torchvision computes it); each patch 3 x 2 x 14 x 14, its two frames the same pixels, in blocks of 2 x 2 |
| patch stage (`PatchEmbed::LinearBias`) | one product with a bias, 1,176 to 1,024 |
| 24 layers (`TowerMixer::Clamped`) | an RMS norm; q, k and v one product with a bias; each head of 64 through its RMS norm and turned by the 2-D axial rotary (a quarter of a head by the row, a quarter by the column, twice over, theta 10,000); the output's product with a bias; an RMS norm; the MLP's gate, up and down with biases, the gate clamped above at 10 and the up to +-10, silu(gate) times up |
| merger (`TowerOut::Downsample`) | the tower's last RMS norm; each block of 2 x 2 patches' channels interleaved through the 2 x 2 convolution (a product with a bias, 4,096 to 4,096); the merger's product; a LayerNorm with a bias; GELU (erf); the gate and the up (10,240) clamped as the layers' are; the last product into the text's 4,096 |
| splice | `<|image|>` a block between `<|begin_of_image|>` and `<|end_of_image|>` (the release's chat template), at their places in the sequence: the text model has no M-RoPE |

The executor runs it with the engine's dense products, every product with a bias from its f32 sums and its bias rounded once (`tw_bias32`), the
Qwen-VL tower's attention kernels and one new kernel for the clamped gate (`tw_gate_clamp`); the CPU reference is `runtime/reference/tower.rs`. A
checkpoint that holds no tensor of the tower (a GGUF, a conversion of the text model alone) reads text alone, as before.

## (a) Preprocessing against the release's processor

`glyd-engine towercheck DIR IMAGE --patches=1 --out D` (no GPU) beside transformers 5.27.1's `Glm5NextProcessor` from the release's own files
(`scripts/pixels_ref.py`, `out/pixels.txt`):

| picture | grid of patches | values | the same as the processor's, rounded to bf16 | image tokens |
| :--- | :--- | ---: | ---: | ---: |
| `shapes.png`, 500 x 375 | 28 x 36 | 1,185,408 | 1,185,408 | 252 |
| `photo.jpg`, 1024 x 683 (JPEG) | 50 x 74 | 4,351,200 | 4,351,200 | 925 |
| `tall.png`, 300 x 900 | 66 x 22 | 1,707,552 | 1,707,552 | 363 |
| `shapes-photo.jpg`, 1500 x 1125 (JPEG), at 1,337 tokens | 62 x 84 | 6,124,608 | 6,124,608 | 1,302 |

The last is larger than the server's 1,048,576 pixels at the release's 8,000 tokens: the engine sizes it within 1,337, and the processor run with
`max_image_tokens` 1,337 gives the same tensor. The canvas and the resized size are held on any machine for twelve sizes at both bounds
(`vision::tests::glm_canvases_are_the_processors`, the processor's values).

## (b) The release's tower, stage by stage, on the L4

`scripts/towerdir.sh` fetched the release's config, processor settings, chat template, tokenizer and its last shard; `scripts/standins.py` gave
every other tensor of the release a one-value stand-in so that the release's config is read as it is (no check reads one). `glyd-engine towercheck`
on two pictures (`out/towercheck.txt`). Both PASS.

| picture | patches, tokens | the nearest a stage comes to its bound | the whole tower against the reference; against it in f32; the reference's own floor |
| :--- | :--- | :--- | :--- |
| `shapes.png` | 1,008, 252 | 0.56 (the projector, 5.6e-3 of 1e-2) | 6.93e-1; 7.93e-1; 7.98e-1 |
| `tall.png` | 1,452, 363 | 0.67 (the projector, 6.7e-3 of 1e-2) | 2.00e-1; 3.66e-1; 3.93e-1 |

The whole tower's largest difference is large against its rows' largest magnitude in every run, the reference's own bf16 against its f32 as much:
the merger's rows are small (the largest 0.17) and a few values carry most of a row's change; the cosines below say how near the rows are.

## (c) The rows against transformers' class

`scripts/features_ref.py`: `Glm5NextVisionModel` built from the release's `vision_config` (its rotary `axial`, theta 10,000), its weights the
release's `model.visual.` tensors, on the CPU in bf16 and in f32, on the processor's pixels; `scripts/compare_rows.py` against the engine's rows for
the text (`out/rows.txt`):

| picture | engine vs the class in f32: cosine of the rows, least and mean | the class's bf16 vs its f32 (its own floor) | engine vs the class in bf16 |
| :--- | :--- | :--- | :--- |
| `shapes.png` | 0.5652, 0.98112 | 0.7657, 0.98139 | 0.5758, 0.98529 |
| `tall.png` | 0.4601, 0.93728 | 0.4482, 0.93760 | 0.7867, 0.98558 |

The class's own bf16 is far from its f32 on some rows (least 0.45): the release's tower is that sensitive to its rounding. The engine's rows are as
near the f32 class as the class's own bf16 is, in the mean, on both pictures.

## (d) The family's small random model in the GPU job's image checks

`scripts/ci_serve_images.sh` with the engine of this change (`out/ci-serve-images.txt`): `logitsmodel glm-vl DIR --servable` makes a small model
(`glm::random`'s text model, a model of streams with Kimi delta and latent attention, under the release's wrapper; a tower of two layers 128 wide, the
merger into the text's 256; the release's chat template and processor settings). `towercheck` holds each stage to the CPU reference on two pictures
(nearest 0.50 and 0.54 of its bound); then every check of `tests/clients/image_check.py` passes through `serve`: an image's tokens against the
processor's arithmetic of its size, the same request twice, a large image, two images, an image in a later turn, a stream, the Anthropic image block
and Ollama's `images`, bytes that are no image refused in words; `serve --exact-replies` serves text and refuses an image in words. 196 checks pass
in the run, the nine other families' too.

## Not shown

- The whole release with an image: its text model does not fit these machines (321 GB), so no greedy tokens on an image prompt and no outside engine
  beside it.
- The 4-bit MLX conversion (`mlx-community/GLM-5.3-Flash-4bit`) keeps the tower in bf16 under the same names (its recorded header); it was not run with an image.
- Video (refused), several users with images, a model split across GPUs.
