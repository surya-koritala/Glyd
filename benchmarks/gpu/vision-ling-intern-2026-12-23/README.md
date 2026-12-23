# inclusionAI/Ling-3.2-air and Intern-S2-Mobius read images: their vision towers on an RTX 4080 SUPER (2026-12-23)

The releases: `inclusionAI/Ling-3.2-air` (Hugging Face repository created 2026-11-23, revision `d2c0f18ceafe47b3f7e5a894cc26ddc975f6668b`) and
`internlm/Intern-S2-Mobius` (created 2026-07-29, revision `1b23c974ac860b182c61732299ae4fc432a8cf54`). Each holds a vision tower of 333 tensors in bf16
under `model.visual.` (27 layers, 1,152 wide, 16 heads, a table of 48 x 48 places), Ling 3 with the projector's two products beside it
(`model.linear_proj.`). Before this change the engine ran their text models alone and left those tensors by name. The releases whole (129 GB and 73 GB)
do not fit the machine here, so this record holds the towers alone: each against its processor and its class, and the families' small random models
through `serve`.

**Result. The pixel tensor is the release's processor's, rounded to bf16, at every value of four pictures for both releases, and the image's tokens the
same count. On the RTX 4080 SUPER every one of a tower's 29 stages is within its bound (Ling 3 on two pictures, the nearest at 0.69; Intern-S2-Mobius on
four, the nearest at 0.60), and the rows for the text are as near transformers' class in f32 as that class's own bf16 is. Small random models of both
families answer images through `serve` in the image checks.** What is not shown is at the end.

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, sm_89, driver 595.112.07), in `nvidia/cuda:13.0.3-devel-ubuntu24.04`; transformers 5.18.0 and
torch 2.13.0 on the CPU for the references. No code of either repository was run. Nothing here is a timing.

## What was built

| stage | the releases |
| :--- | :--- |
| the image (`vision::Prep::load`) | each side to whole blocks of 32 pixels, the pixels between the release's bounds (lowered here to the server's 1,048,576); Intern-S2-Mobius's resize torchvision's, mean and deviation 0.5; Ling 3's resize Pillow's (`resize_pillow`: its fixed-point weights), CLIP's mean and deviation; two frames of 16 x 16 a patch, in blocks of 2 x 2 |
| patch stage, 27 layers | the Qwen-VL tower's (the executor's own kernels, as before), with no deepstack merger |
| merger | the tower's LayerNorm, each block of 2 x 2 patches one row of 4,608; Intern-S2-Mobius's two products inside the tower, into the text's 2,048; Ling 3's (`disable_merger_proj`) the projector's, 4,608 to 2,560 to 2,560 (`names::part::LING_PROJECTOR`) |
| splice | the image's tokens between the two marks the chat template writes |
| positions | Intern-S2-Mobius: Qwen3-VL's interleaved M-RoPE sections. Ling 3: an image's tokens about its own position (a row's offset r - (rows - 1) / 2, a column's the same), the text going on from the position after it, and the sections laid as its own code lays them (`Rope::alternate`), in the rotary of a latent attention (kernels/mla.cu `mla_rope`) |

A copy that holds no tensor of the tower (a GGUF, a conversion of the text model alone) reads text alone, as before.

## (a) Preprocessing against the release's processor

`glyd-engine towercheck DIR IMAGE --patches=1 --out D` (no GPU) beside transformers' processor at the release's own settings (`scripts/pixels_ref.py`,
`out/pixels.txt`). Intern-S2-Mobius names transformers' class; Ling 3 names one of its repository whose arithmetic is transformers'
`Qwen2VLImageProcessorPil`'s with other settings.

| picture | grid of patches | values | the same as the processor's, rounded to bf16 (both releases) | image tokens |
| :--- | :--- | ---: | ---: | ---: |
| `shapes.png`, 500 x 375 | 24 x 32 | 1,179,648 | 1,179,648 | 192 |
| `tall.png`, 300 x 900 | 56 x 18 | 1,548,288 | 1,548,288 | 252 |
| `photo.jpg`, 1024 x 683 (JPEG) | 42 x 64 | 4,128,768 | 4,128,768 | 672 |
| `shapes-photo.jpg`, 1500 x 1125 (JPEG) | 54 x 72 | 5,971,968 | 5,971,968 | 972 |

## (b) The release's tower, stage by stage

`scripts/towerdir.py` fetched each release's config, processor settings, chat template and tokenizer and the tower's tensors by their byte ranges, with a
one-value stand-in for every other tensor (no check reads one). `glyd-engine towercheck` (`out/towercheck.txt`): each stage of the tower on the GPU
against the CPU reference on the engine's own input. PASS on all.

| release, picture | tokens | the nearest a stage comes to its bound | the whole tower against the reference; the reference's own floor (bf16 against f32) |
| :--- | ---: | :--- | :--- |
| Ling 3, `shapes.png` | 192 | 0.69 (the merger, 6.9e-3 of 1e-2) | 6.90e-2; 1.83e-1 |
| Ling 3, `tall.png` | 252 | 0.69 (the merger, 6.9e-3 of 1e-2) | 9.66e-2; 1.36e-1 |
| Intern-S2-Mobius, `shapes.png` | 192 | 0.54 (layer 0, 1.08e-2 of 2e-2) | 5.50e-2; 5.40e-2 |
| Intern-S2-Mobius, `tall.png` | 252 | 0.60 (the merger, 6.0e-3 of 1e-2) | 9.94e-2; 1.95e-1 |
| Intern-S2-Mobius, `photo.jpg` | 672 | 0.48 (layer 0, 9.6e-3 of 2e-2) | 8.30e-2; 1.06e-1 |
| Intern-S2-Mobius, `shapes-photo.jpg` | 972 | 0.53 (layer 0, 1.05e-2 of 2e-2) | 1.82e-1; 2.54e-1 |

## (c) The rows against transformers' class

`scripts/features_ref.py`: `Qwen3VLVisionModel` built from the release's `vision_config`, its weights the release's (Ling 3's merger products its
projector's), on the CPU in bf16 and in f32, on the processor's pixels; `scripts/compare_rows.py` against the engine's rows for the text
(`out/rows.txt`). The cosine of the rows, least and mean:

| release, picture | engine vs the class in f32 | the class's bf16 vs its f32 (its own floor) | engine vs the class in bf16 |
| :--- | :--- | :--- | :--- |
| Ling 3, `shapes.png` | 0.98010, 0.99897 | 0.97760, 0.99929 | 0.97045, 0.99910 |
| Ling 3, `tall.png` | 0.90002, 0.99600 | 0.78600, 0.99492 | 0.87766, 0.99648 |
| Intern-S2-Mobius, `shapes.png` | 0.99281, 0.99948 | 0.99136, 0.99955 | 0.98504, 0.99925 |
| Intern-S2-Mobius, `tall.png` | 0.89984, 0.99640 | 0.76605, 0.99438 | 0.91065, 0.99767 |

## (d) The families' small random models through `serve`

`scripts/ci_serve_images.sh` on two random models of the engine's own checks, one of each family (`ling-vl`: a latent attention whose rotary takes an
image's positions, a tower of 2 blocks, 128 wide; `intern-vl`: experts in banks, the same tower), on the RTX 4080 SUPER (`out/ci-serve-images.txt`; the
GPU job of CI runs the same two on every change of the engine; the binary of this run also held the image towers of other families that follow this
change). For each:

| check | `ling-vl` | `intern-vl` |
| :--- | :--- | :--- |
| `towercheck`, a wide and a tall picture: the nearest a stage comes to its bound | 0.61, 0.47 | 0.55, 0.52 |
| `visioncheck rope`: an image's keys turned by its positions' angles from the keys at a text's positions (bound 2e-2) | 4.0e-3; by no positions 1.51, by the first alone 1.24 | 3.7e-3; by none 1.21, by the first alone 0.88 |
| `serve`: an image's tokens in the prompt, two in a message, one in a later turn, a stream, the three APIs' image parts, a file that is no image refused | 11 of 11 | 11 of 11 |
| `serve --exact-replies`: text served, images and clips refused in words | 7 of 7 | 7 of 7 |

`ling-vl`'s second layer of the kind is not compared by `visioncheck rope`: its keys differ before any turn, the layers under it having read the positions.

## Not shown

- Either release whole with an image: 129 GB and 73 GB do not fit this machine, so no greedy tokens on an image prompt and no outside engine beside them.
- Ling 3's image positions against its own code run: they are held to the values its code gives, worked out by hand
  (`vision::tests::positions_of_text_and_an_image`), and the engine's keys to those positions (`visioncheck rope`).
- Video (refused), several users with images, a model split across GPUs.
