# meta-models/Muse-Glimmer-30B reads images: the release's vision tower on an RTX 4080 SUPER (2026-12-15)

The release: `meta-models/Muse-Glimmer-30B` (Hugging Face repository created 2026-08-09, revision 1297fd7d), two safetensors files, 59.6 GB in
bf16. Its vision tower, adapter and projection are 809 tensors (3,843,691,520 bytes: 806 at the end of shard 1, 3 in shard 2). Before this change
the engine ran its text model alone and left the tower by name. The tower is Muse Spark's class (transformers' `MuseSparkVisionModel` is
`MuseGlimmerVisionModel`), so the description is Muse Spark's tower read from Glimmer's own config: no new kind and no new kernel.

**Result. The release's tower, run alone on its own weights on the RTX 4080 SUPER: `towercheck` passes on three pictures, every stage of the 50 layers
within its bound (the nearest at 0.56 of it). Beside transformers' own classes on the CPU, the engine's rows for the text are as near the class run
in f32 as the class run in bf16 is (mean cosine a row 0.9975 and 0.9984, where the class's bf16 is at 0.9982 and 0.9979), and the pixel tensor is the
processor's to the bit after bf16 rounding (413,952 of 413,952 and 352,800 of 352,800 values). The family's small random model, now with a small tower
of this kind, answers images through `serve` on the OpenAI, Anthropic and Ollama APIs in every check of the GPU job's image script. The whole model
was not run with an image (see the end).**

Machine: the RTX 4080 SUPER (16 GB, sm_89), the engine built in CI's image as CI's GPU job builds it, every GPU run through the machine's queue.
The class runs used transformers 5.18.0, torch 2.13.0 and torchvision 0.28.0 on the same machine's CPU. Nothing here is a timing.

## What changed

| part | |
| :--- | :--- |
| description | Muse Glimmer's builder adds the tower Muse Spark's builder reads (`describe::muse_tower`) from its `vision_config`, `out_hidden_size`, `projector_hidden_size`, `projector_hidden_act` and `image_token_id` |
| the rotary's type | the release's config says `rope_type: "default"` (Muse Spark's says `axial`). The class's configuration has `default_rope_type = "axial"` and transformers' rope standardisation turns a `default` into it, so the engine reads `default` as `axial`; any other type is refused in words |
| splice | `<|image_start|>`, as many `<|patch|>` (200,092) as the image's blocks, `<|image_end|>` (200,080 and 200,081 in the release's tokenizer), at their places in the sequence; the release's perception norm (no weight, the text's `rms_norm_eps`) is the text model's own norm of its embedding, which reads the rows |
| processor | the release's `processor_config.json` is Muse Spark's processor (`MuseGlimmerImageProcessor`, 4,096 tokens, Lanczos, mean and deviation 0.5), which the engine already reads |
| small model | `logitsmodel muse-glimmer` draws, after its text model's tensors (unchanged), a tower of three layers 384 wide, its config's rotary type `default`; `--servable` writes the release's template and the image's marks |

## (a) The release's tower, stage by stage (RTX 4080 SUPER)

`scripts/towerdir.py` made the directory: the release's config, processor settings and tokenizer, the tower's two byte spans read by range from the
two shards into one file, and a one-value stand-in for each text tensor, which no check reads. `glyd-engine towercheck DIR wide.png tall.png
large.png --out D` (`out/towercheck.txt`; the pictures are `tests/clients/image_check.py make`'s).

| picture | patches | tokens | the nearest stage to its bound | the tower | the reference |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `wide.png`, 320 x 230 | 16 x 22 | 88 | 0.34 (layer 27, over the image) | 219 ms | 78 s |
| `tall.png`, 150 x 420 | 30 x 10 | 75 | 0.56 (the patch stage) | 228 ms | 70 s |
| `large.png`, 720 x 400 | 28 x 50 | 350 | 0.33 (layer 7, over the image) | 296 ms | 379 s |

Over the whole tower (each stage fed the engine's own previous output), the largest difference from the CPU reference is 7.6e-2, 5.6e-2 and 3.9e-1
of the largest magnitude, where the reference's own rounding against f32 is 6.7e-2, 8.7e-2 and 2.5e-1: on `large.png` the engine is about 1.6 times
the reference's own noise (its largest values are few and large, as Muse Spark's record says of the same tower; the rows below are the closer check).

## (b) Against transformers' class (CPU)

`scripts/rows_ref.py` runs the release's tower, adapter and projection by transformers 5.18.0's classes in bf16 and in f32 on each picture as its
processor reads it, beside the engine's rows (`out/rows.txt`). The class reads the release's `default` rotary as `axial` (its first line). As for
Muse Spark, the class is given the learned table's sides crossed (the one change, made in the script: 5.18.0 reads them uncrossed; its main branch
since, vLLM and SGLang cross them).

| picture | patches the same bits | rows, mean cosine to the class in f32: the engine | the class in bf16 | the least row: the engine | the class in bf16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `wide.png` | 413,952 of 413,952 | 0.9975 | 0.9982 | 0.912 | 0.932 |
| `tall.png` | 352,800 of 352,800 | 0.9984 | 0.9979 | 0.967 | 0.969 |

The rows are compared normed as the text reads them. The engine to the class's own bf16: mean 0.9983 and 0.9988.

## (c) The small random model (RTX 4080 SUPER)

`scripts/ci_serve_images.sh` with its loop cut to `muse muse-glimmer` (`out/ci-serve-images.txt`, the `muse-glimmer` part): `logitsmodel
muse-glimmer DIR --servable`, `towercheck` on two pictures (PASS), then `serve` and `tests/clients/image_check.py`: an image's tokens in the prompt
as the processor's arithmetic says (88, 75, 88, 252), the same request twice, a large image, two images, an image in a later turn, a stream, the
Anthropic image block and Ollama's `images`, bytes that are no image refused; then `serve --exact-replies` (towers off, images refused in words).
Every check passes, and Muse Spark's in the same run.

## Not shown

- The whole release with an image: at penguin its text model does not fit the 16 GB card, its block levels are lossy (wren holds its last layers'
  matrices in the computer's memory), and a reference run of the class needs about 60 GB of memory, which the machine does not have beside the
  engine. So no greedy tokens were compared with an outside engine on an image prompt.
- Levels other than penguin with an image (a level's save keeps the tower's tensors; not run on this family).
- Video (the processor's video frames): not read.
