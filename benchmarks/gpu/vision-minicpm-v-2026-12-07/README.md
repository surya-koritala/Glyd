# openbmb/MiniCPM-V-4.7-1B reads images: a thumbnail and slices, the window merge and canvas positions on the executor, RTX 4080 SUPER (2026-12-07)

The release: `openbmb/MiniCPM-V-4.7-1B` (Hugging Face repository created 2026-10-06), commit `ad9bf379feb71204c888b22923d63322452407f9`, one
safetensors file of 3,109,054,480 bytes in bf16 (780 tensors: 321 of the text model, 459 of the SigLIP tower, its window merge and the merger,
1,096,532,832 bytes). Before this change the engine ran its text model alone (the Qwen3.5 layout: Gated DeltaNet and gated attention) and left the
rest by name. It is the third release whose images the engine reads through a tower of described stages; the first two are in
`benchmarks/gpu/vision-lfm3-vl-2026-12-05` and `benchmarks/gpu/vision-granite-2026-12-05`.

**Result. The release answers image requests through `serve` on the OpenAI chat API at penguin: one image a thumbnail alone, one cut into 2 x 2
or 3 x 3 slices, a tall one of 3 x 1 beside another image, an image in a later turn, a picture with a photograph's statistics; every prompt's
token ids are the ones the release's own chat template and processor make (9 of 9), and the answers are right about what the pictures hold. The
image's pixel tensor is the release's processor's to the bit and its tokens and their ids the same, on six images; its canvas positions are
`get_rope_index`'s on four of the release's own prompts. The family's small random model passes the layer check on every stage and every image
check of the GPU job. Not yet run on the release: the layer check of its tower, a lossy level, and an outside engine's tokens on the same
prompts (vLLM 0.30.0 has no class for 4.7; llama.cpp's server with the release's GGUF is the one to set beside it). What is not shown is listed at
the end.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), 60 GiB of RAM, Ubuntu 26.04. Every run that used the card took the
machine's GPU lock and waited for the card to hold no other process; each run's log says the card's memory and the machine's load at its start.
Nothing here is a timing.

## What was built

The tower is described as stages (`runtime::kinds::TowerDesc`), of a third sort beside LFM3-VL's and Granite Vision's:

| stage | this release |
| :--- | :--- |
| slices (`kinds::Slices`) | the image resized whole to the thumbnail, about 448 x 448 pixels keeping its shape, each side a whole number of blocks of 56 (rounded half to even); an image of more than 448 x 448 pixels also cut into a grid of up to 9 slices (of the counts about its area over 448 squared, the grid whose shape is nearest the image's), the image resized so that each slice is such a crop, the slices in row order. Bicubic, antialiased, as torchvision resizes an 8-bit image |
| patch stage (`PatchEmbed::BiasBuckets`) | patches of 14 x 14 pixels: one product with a bias (1,152 from 588), plus the learned row of the patch's place bucketed over a table of 70 x 70 (the row r of a crop of h rows takes the count of the boundaries k / 70 at or below r / h, in f32 as a GPU computes them) |
| 27 plain layers | SigLIP's: a LayerNorm, attention of a crop's patches over that crop's (16 heads of 72, every product with a bias), a LayerNorm, an MLP of 4,304 with a GELU (tanh) |
| window merge (`TowerMixer::WindowMerge`), after layer 7 of 27 | the attention within each window of 2 x 2 patches (the same heads, a LayerNorm before it), then each window's four rows side by side through a LayerNorm and an MLP of 17,216 with a GELU (tanh), added to the window's mean: a quarter as many rows |
| projector (`Projector` with `merged_norm`) | the tower's last LayerNorm of each row, each block of 2 x 2 rows as one row (4,608), its own LayerNorm, two products with a GELU (erf) between, into the text's 1,024: a crop's tokens are its patches over 16 |
| splice (`ImagePositions::Canvas`) | an image is `<image_id>N</image_id>`, `<image>`, the thumbnail's tokens, `</image>`, then each row of slices (`<slice>`, its tokens, `</slice>` a slice), rows apart by a newline; its tokens' embeddings are the tower's rows; every token turns by canvas M-RoPE positions (transformers' `MiniCPMV4_7Model.get_rope_index`): the thumbnail stretched over the canvas of its slices, each slice at its place, the marks at the corners they open or close |

The patches of a crop are cut in blocks of 4 x 4 patches in row order, a block's quarters of 2 x 2 in row order, a quarter's patches in theirs:
every stage then reads consecutive rows (a window of the merge is four, a block of the projector four of the merge's rows). The description is
lowered to steps (`tower::lower`, 139 for this release) that the executor runs on every crop's patches at once, with the engine's dense products,
the Qwen-VL tower's kernels (the LayerNorm, the bias, the attention over a crop's patches) and Granite Vision's (a pick of rows: the windows'
means; attention within windows). The text model's attention takes the canvas positions as the Qwen-VL tower's prompts' M-RoPE positions are
taken (`Dyn::rope3`), so no other family's lowering changed. The CPU reference is `runtime/reference/tower.rs`. The tower's 459 tensors are read
from the save for each image and held by no GPU between images; a level's save keeps them in bf16.

## (a) Preprocessing: the pixel tensor and the tokens against the release's processor

`glyd-engine towercheck MODEL IMAGE... --patches=1 --out D` writes each crop's patches, the crops, the grid of slices and the image's place in
the text (as the first image of its prompt) on no GPU; `scripts/pixels_ref.py` sets them beside `pixel_values`, `target_sizes` and `input_ids`
of transformers 5.18.0's `MiniCPMV4_7Processor` (its `MiniCPMV4_6ImageProcessor`, the torchvision one) loaded from the release's own files, the
text `<|image_pad|>` as the release's chat template writes an image. No code of the repository runs. `out/pixels.txt`:

| image | grid of slices | crops' patches (the thumbnail first) | values | the same as the processor's, rounded to bf16 | image tokens | the place's ids the same |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `shapes.png`, 500 x 375 | none | 28 x 36 | 592,704 | 592,704 | 63 | yes (68 tokens) |
| the picture at 800 x 600 (PNG) | 2 x 2 | 5 x (28 x 36) | 2,963,520 | 2,963,520 | 315 | yes (329) |
| `shapes-photo.jpg`, 1500 x 1125 (JPEG) | 3 x 3 | 10 x (28 x 36) | 5,927,040 | 5,927,040 | 630 | yes (655) |
| `tall.png`, 300 x 900 | 3 x 1 | 56 x 20, 3 x (32 x 32) | 2,464,896 | 2,464,896 | 262 | yes (275) |
| a wide one, 2000 x 300 (PNG) | 1 x 4 | 12 x 84, 4 x (24 x 40) | 2,850,624 | 2,850,624 | 303 | yes (316) |
| `photo.jpg`, 1024 x 683 (JPEG) | 2 x 2 | 5 x (28 x 40) | 3,292,800 | 3,292,800 | 350 | yes (364) |

The engine holds the pixels in bf16, as the tower reads them; the processor's are f32, each (level - 127.5) / 127.5 of an 8-bit level exactly.

The slicing arithmetic is held on any machine (`vision::tests::slices_are_the_processors`: fourteen sizes, the processor's grids and crops), and
so are two pixel tensors (`an_image_of_slices_pixels_are_the_processors`: the digest of the processor's tensor of `tests/fixtures/shapes.png` at
the release's settings, and at 224 a side, where it is cut into 2 x 2 slices). The canvas positions of four of the release's own prompts (one
image of 2 x 2 slices; two images in a message, one of 3 x 3; an image after text in a later turn, a tall one of 3 x 1; a wide one of 1 x 4) are
`get_rope_index`'s on the CPU and on the GPU alike, to the digest (`canvas_positions_are_the_releases`; `scripts/truth.py`, `out/truth.txt`).
The bucketed places are a GPU's (`a_crops_places_are_bucketed_as_a_gpu_buckets_them`): torch's CPU and GPU part at 55 crop sides of 1 to 400
patches, among them 100 (an image of more than about 10 to 1), and the engine follows the GPU's, as transformers on a GPU and vLLM compute them.

## (b) The family's small random model on the GPU

`scripts/ci_serve_images.sh` on this machine with the engine of this change (`out/ci-serve-images.txt`): `logitsmodel minicpm-v DIR --servable`
makes the family's small model (`minicpm_random`'s text model under the 4.7 wrapper, a tower of three plain layers 128 wide with the window merge
after the second, a table of 70 x 70 places, patches of 14 pixels, the merger into the text's 1,024; the release's chat template and processor
settings). `towercheck` holds each stage to the CPU reference on three pictures (320 x 230 and 150 x 420, each a thumbnail alone; 720 x 400, a
thumbnail and 1 x 2 slices): the nearest any stage comes to its bound is 0.48 to 0.53 of it (the first plain layer, 9.6e-3 to 1.05e-2 of 2e-2);
the patch stage 1.2e-6 to 5.7e-4 and the projector 1.9e-3 to 4.5e-3 of 1e-2, the window merge 7.9e-3 to 8.7e-3 of 2e-2. Then through `serve`
every check of `tests/clients/image_check.py` passes: an image's tokens against the arithmetic of its size (63, 65 and 194), the usage, the same
request twice, a large image, two images, an image in a later turn, a stream, the Anthropic image block and Ollama's `images`, bytes that are no
image refused in words; and `serve --exact-replies` is refused at the start. LFM3-VL's and Granite Vision's checks and the text-alone model's
refusals pass in the same run.

The patch stage and the projector of a tower of slices take the f32 sums of their products and round each product with its bias once (kernels
`tw_embed32`, `tw_bias32`), as the reference and a bf16 reader's product with a bias do: with the bf16 product and then its bias, the small
model's patch stage came to 0.91 to 1.00 of its bound.

## (c) Through `serve` at penguin

`glyd-engine serve MODEL:penguin --users 1 --ctx 8192 --no-draft`, then `POST /v1/chat/completions` with `image_url` parts (a `data:` URL of each
image) and a text part, temperature 0, up to 96 new tokens, the five likeliest tokens' log-probabilities and the token ids,
`repetition_penalty: 1.0` (`scripts/serve_ask.sh`, `scripts/ask.sh`, the prompts made by `scripts/mkprompts.sh` from the pictures of
`benchmarks/gpu/vision-granite-2026-12-05` and two more made by its `make_image.py`). The release's `generation_config.json` sets no penalty.
1.4 GiB of weights on the GPU, 2,497 MiB in use with the model loaded; the tower 74 to 149 ms an image after the first (`out/serve-glyd-penguin.txt`).

| prompt | images (slices) | prompt tokens | the same ids as the release's processor | answer (`out/glyd-penguin.text.jsonl`) |
| :--- | :--- | ---: | :--- | :--- |
| image-describe | `shapes.png` (none) | 99 | yes | "There is a red circle, a blue square, and a green triangle, each in different colors." |
| image-count | `shapes.png` | 98 | yes | the green triangle furthest right (96 tokens, cut off) |
| text-only | none | 28 | yes | red, blue and yellow; a triangle |
| image-large | `shapes-photo.jpg` (3 x 3) | 686 | yes | as image-describe |
| photo | `photo.jpg` (2 x 2) | 384 | yes | calm water reflecting distant mountains, a bright sun in a blue sky, a green field in the foreground |
| two-images | `shapes.png`, `tall.png` (none; 3 x 1) | 371 | yes | the shapes of the first, a grey gradient in the second (96 tokens, cut off) |
| later-turn | `shapes.png` in the third message | 123 | yes | red on the circle, blue on the square, green on the triangle |
| sliced | the picture at 800 x 600 (2 x 2) | 354 | yes | the red circle on the left, the blue square right of it, the green triangle lower right (96 tokens, cut off) |
| text-string | none | 28 | yes | as text-only, the content a plain string |

The ids the engine fed (`out/glyd-penguin.ids.jsonl`) against transformers 5.18.0's: the release's chat template rendered with each image a
`{"type": "image"}` part, then `MiniCPMV4_7Processor` with the images (`scripts/prompt_ids_ref.py`, `out/prompt-ids.txt`): 9 of 9 the same,
the images' numbers, marks, slices and newlines included. An image part reaches the template as a typed part (the template writes it as
`<|image_pad|>` and joins a message's parts with a new line), as the release's processor has it; flattened to a string the new line after it
would be lost.

## Not shown

- The layer check of the release's own tower, and its rows against the release's class (`scripts/features_ref.py`, `scripts/compare_rows.py`
  are written for it): not run yet, for want of the GPU.
- Another engine's tokens on these prompts. vLLM 0.30.0 as installed has a class for MiniCPM-V 4.6 and none for 4.7; llama.cpp at the commit of
  CI's cache reads 4.7's GGUF and mmproj: not run yet.
- The lossy levels (kestrel, linnet, wren).
- MiniCPM-V 4.7 35B-A3B (its text model with experts): described with the same tower; not loaded (about 70 GB in bf16).
- MiniCPM-V 4.6 (released 2026-04-13, before the window) and MiniCPM-OCR 1.0 (the "4x" mode without the window merge, and a slicing of its own
  that measures text in the picture with OpenCV): still read as text alone, their towers left by name.
- Images with more than one user at once, a model split across GPUs, video (refused), the Responses API.
- A camera's photograph: `photo.jpg` is made by a script.
- The bucketed places of crops of the sides where torch's CPU and GPU part (25, 49, 50, 55, 100, ...): the engine follows the GPU's; such a crop
  needs an image more than about 10 times as wide as tall, or the reverse.

## Files

`scripts/` (the prompts, the servers and their askers, the comparison, the processor's pixels and prompt ids, the release class's rows, the ground
truth of the unit tests), `out/` (every log and table named above; `*.gen.jsonl` the tokens made and the likeliest tokens at each place, their log-probabilities to five decimals).
