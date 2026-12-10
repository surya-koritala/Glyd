# meta-models/Muse-Spark-Open-816B-A42B reads images: its vision tower of windowed layers, the release's tower on an L4 (2026-12-09)

The release: `meta-models/Muse-Spark-Open-816B-A42B` (Hugging Face repository created 2026-09-15), 65 safetensors files, 1,644,333,137,920 bytes
in bf16. Its vision tower, adapter and projection are 809 tensors (shard 65 holds the tower and the adapter, 3,789,261,240 bytes; the projection is
in shard 1). Before this change the engine ran its text model alone and left the towers by name.

**Result. The release itself was never run: its text model is 1.6 TB and needs a cluster. Its vision tower was run alone, on its own release
weights, on one L4: `towercheck` passes on three pictures, every stage of the 50 layers within its bound (the nearest at 0.56 of it). Set beside
transformers' own class on the CPU, the engine's rows for the text are as near the class run in f32 as the class run in bf16 is (mean cosine a row
0.9955, 0.9968 and 0.9939 on the three pictures, where the class's bf16 is at 0.9966, 0.9947 and 0.9940), and the pixel tensor is the processor's to
the bit after bf16 rounding. The family's small random model, with a small tower of this kind, answers images on the OpenAI, Anthropic and Ollama
APIs of `serve` in every check of the GPU job's image script. What is not shown is listed at the end.**

Machine: one NVIDIA L4 (23,034 MiB, sm_89), 8 vCPUs, the engine built in CI's image as CI's GPU job builds it. Every run that used the card took the
machine's GPU lock. The class runs (scripts `rows_ref.py`, `stages_ref.py`, `prep_ref.py`) ran on the CPU of the RTX 4080 SUPER machine, which has
transformers 5.18.0, torch 2.13.0 and torchvision 0.28.0 installed. Nothing here is a timing.

The release's tower was read from `unsloth/Muse-Spark-Open-816B-A42B`, whose files are the release's byte for byte (the same git object of every
safetensors and JSON file as `meta-models/Muse-Spark-Open-816B-A42B`; shard 65's sha256 `477a9caa...eaef` is the release's LFS object), because the
build machines carry no Hub credentials and the release is gated. The test fixture `tests/fixtures/headers/Muse-Spark-Open-816B-A42B.json` is
recorded from it the same way.

## What was built

A fourth tower of described stages (`kinds::TowerDesc`), with three new stage kinds:

| part | the release |
| :--- | :--- |
| patches | 14 x 14 pixels, two frames deep, a frame's channels in turn (`Patches::frame_major`), in blocks of 2 x 2; the image resized whole (Lanczos, antialiased) to the grid of blocks of 28 pixels nearest its shape within 4,096 blocks (the processor's `smart_resize`, its ties in the order Python's set gives), normalized by 0.5 |
| patch stage (new) | a product of 1,176 to 1,536 with no bias, plus a learned table of 32 x 32 rows resampled bilinearly (half-pixel centres, zeros outside) with the grid's sides crossed, then `ln_pre` (`PatchEmbed::LinearTable`) |
| 50 layers (new) | the plain vision transformer's layer (LayerNorms, products with biases, an MLP of 8,960 with the GELU) whose 16 heads of 96 are turned by a 2-D rotary (the first quarter of a head by the column + 1, the second by the row + 1, base 10,000, the cos and sin rounded to bf16), each layer over windows of 32 x 32 patches, every fourth and the last over the image (`TowerMixer::Windowed`) |
| adapter (new) | `ln_post`, each block of 2 x 2 patches as one row of 6,144 with its patches' channels interleaved (the pixel shuffle), two products of 4,096 with no bias and a GELU after each, the projection into the text's 8,192 (`kinds::Adapter`) |
| splice | the template's `<|patch|>`, made `<|image_start|>`, as many `<|patch|>` as the image's blocks, `<|image_end|>`; the rows written over the patches' embeddings, at their places in the sequence. The release's perception norm of the rows (no weight, the text's `rms_norm_eps`) is the text model's own norm of its embedding, which reads them |

The executor (`tower.rs`, `run_windowed`) gathers a windowed layer's rows window by window for its attention and puts the output back in the blocks'
order; the attention and the rotary of heads of 96 are templated forms of the Qwen-VL tower's kernels (`vis_attn96` over segments, `vis_rope96`),
and a block's rows are interleaved by `tw_shuffle`. Every product with a bias is rounded once from its f32 sums. The CPU reference is
`runtime/reference/tower.rs` (`embed_grid`, `windowed_at`, the adapter in `project_at`).

The learned table: transformers 5.18.0 reads it with the grid's sides as they are; its main branch since (2026-11-22), vLLM 0.30.0 and SGLang
read it with the sides crossed, "as the trainer's reference does" (`meshgrid(pos_h, pos_w, indexing="xy")` fed to `grid_sample`). The engine
crosses them; the class runs below have that one change made to transformers 5.18.0's class (in the scripts). Without it the class and the engine
part at the patch stage on rows of a non-square picture (cosine 0.972 on the last row of `wide.png`).

## (a) The release's tower, stage by stage (L4)

`glyd-engine towercheck DIR IMAGE --out D` (`out/tower-*.txt`; `scripts/towerdir.py` made DIR: the release's config, processor settings,
tokenizer and index, shard 65, the projection read by range from shard 1, and a one-value stand-in for each tensor of the text model, which no check
reads). Each stage is run by the executor and set beside the CPU reference on the engine's own input.

| picture | patches | tokens | the nearest stage to its bound | the tower | the reference |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `wide.png`, 320 x 230 | 16 x 22 | 88 | 0.34 (layer 27, over the image) | 465 ms | 186 s |
| `tall.png`, 150 x 420 | 30 x 10 | 75 | 0.56 (the patch stage) | 457 ms | 158 s |
| `shapes.png`, 500 x 375 | 26 x 34 | 221 | 0.48 (the adapter) | 514 ms | 495 s |

The tower's time includes reading its 3.8 GB of weights from the mapped files for the image.

## (b) Against transformers' class (CPU)

`scripts/rows_ref.py` runs the release's tower, adapter and projection by transformers 5.18.0's own classes (Muse Glimmer's, which Muse Spark's are)
in bf16 and in f32 on each picture as its processor reads it, beside the engine's rows (`out/rows.txt`); `scripts/stages_ref.py` sets the class in
f32 beside the engine's rows after the patch stage and after layers 1 to 50 (`out/stages-wide.txt`).

| picture | patches the same bits | rows, mean cosine to the class in f32: the engine | the class in bf16 | the least row: the engine | the class in bf16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `wide.png` | 413,952 of 413,952 | 0.9955 | 0.9966 | 0.837 | 0.865 |
| `tall.png` | 352,800 of 352,800 | 0.9968 | 0.9947 | 0.936 | 0.867 |
| `shapes.png` | 1,039,584 of 1,039,584 | 0.9939 | 0.9940 | 0.818 | 0.830 |

The rows are compared normed as the text reads them. Stage by stage on `wide.png` the engine stays within cosine 0.99997 of the class through layer
16 (the largest difference 1.4e-2 of the largest magnitude) and parts more after it (0.99967 at layer 32, 0.99889 at layer 50), as the class's own
bf16 parts from its f32: the later layers' rows hold a few very large values, and bf16's rounding of them moves the rest.

The grids of the processor (`smart_resize`) on twelve sizes at 4,096 and at 256 tokens, the order of Python's set of candidates, the table's taps
on three grids and the pixel tensor of `shapes.png` are held in unit tests to the values `scripts/prep_ref.py` printed from transformers 5.18.0
(`vision.rs`, `runtime/reference/tower.rs`).

## (c) The small random model (L4)

`scripts/ci_serve_images.sh` (`out/ci-serve-images.txt`, the `muse` case): `logitsmodel muse DIR --servable` (the release's chat template, the
image's marks, the processor's settings at 256 tokens an image, a tower of three layers of 4 heads of 96 over windows of 4 x 4 patches),
`towercheck` on two pictures, then `serve` and `tests/clients/image_check.py`: an image's tokens in the prompt as the processor's arithmetic says,
the same request twice, a large image (252 tokens), two images, an image in a later turn, a stream, the Anthropic image block and Ollama's
`images`. Every check passes, and LFM3-VL's, Granite Vision's, MiniCPM-V 4.7's and North's in the same run.

## Not shown

- The release itself: no machine here holds its text model, so no image prompt of the release was answered, and no outside engine was compared on one.
- A level other than penguin with an image on this family (a level's save keeps the tower's tensors; not run).
- Video and audio (the processor's video frames, the audio tower): not read.
- The time an image takes on a GPU that holds the text model; several users at once with images; a model split across GPUs with images.
