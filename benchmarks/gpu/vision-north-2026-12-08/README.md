# CohereLabs/North-Micro-Vision-Instruct reads images: the Qwen-VL tower with deepstack mergers, M-RoPE in the dense lowering, L4 (2026-12-08)

The release: `CohereLabs/North-Micro-Vision-Instruct` (Hugging Face repository created 2026-08-10), commit
`fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40`, one safetensors file of 4,969,765,248 bytes in bf16 (577 tensors: 226 of the text model, 351 of the
vision tower, 18 of them its three deepstack mergers). Before this change the engine ran its text model alone and refused an image.

**Result. The release answers image requests through `serve` at penguin, on the OpenAI chat API, the Anthropic Messages API and Ollama's chat
API alike: one image, two images in a message, an image in a later turn, a photograph; the answers name the pictures' shapes and colours and
describe the photograph rightly. Every prompt's token ids are the release's own chat template and processor's (7 of 7), and the image's pixel
tensor is the release's processor's to the bit after bf16 rounding, on four images. On an L4 the release's tower passes the layer check stage by
stage on three pictures, its three deepstack mergers among the stages, the nearest at 0.77 of its bound. The family's small random model passes
every image check of the GPU job. No outside engine was run on these prompts. What is not shown is listed at the end.**

Machine: one NVIDIA L4 (23,034 MiB, sm_89 as the RTX 4080 SUPER), 8 vCPUs, 32 GiB of RAM, the engine built in CI's image as CI's GPU job builds
it. Every run that used the card took the machine's GPU lock and found no other process on the card; each log says the card's memory and the
machine's load at its start. Section (a) ran on the CPU of the RTX 4080 SUPER machine, which has transformers 5.18.0 installed. Nothing here
is a timing.

## What was built

The tower is the Qwen-VL tower kind the engine already ran for Qwen3.8-Flash-Next (`runtime::kinds::VisionDesc`), with two things it lacked:

| part | this release |
| :--- | :--- |
| patches | 16 x 16 pixels, two frames deep, in blocks of 2 x 2; the image resized (bicubic, antialiased) to whole blocks within the processor's bounds, normalized by 0.5 |
| patch stage | a 3-D convolution of a patch's stride (1,536 to 1,152) with a bias, plus a learned table of 48 x 48 places resampled bilinearly (corners aligned) to the image's grid |
| 27 blocks | a LayerNorm, attention of every patch over the image's patches (16 heads of 72, q, k and v one product with a bias, a 2-D axial rotary), a LayerNorm, an MLP of 4,304 with the GELU (tanh) |
| merger | a LayerNorm of each patch's row, a block of 2 x 2 rows as one row (4,608), two products with a GELU (erf) between, into the text's 2,048: an image's tokens |
| three deepstack mergers (new) | after blocks 8, 16 and 24: a block of 2 x 2 rows as one row, its LayerNorm of 4,608, the same two products, into 2,048 (`VisionDesc::deep`) |
| splice | the template's `<|VISION_START|><|IMAGE_PAD|><|VISION_END|>`, the pad made as many tokens as the image's blocks; their embeddings are the merger's rows, and merger k's rows are added to the residual at the same tokens after the text model's layer k (k = 0, 1, 2), as transformers' and vLLM's `_deepstack_process` do |
| positions (new in this lowering) | M-RoPE of sections 24, 20 and 20, interleaved: text at (p, p, p), an image's tokens at (p, p + row, p + column), the text after it from p + the larger side; the sliding layers turn by them, the full ones have no positions |

The deepstack sets are added by the operation Granite Vision's window projectors use (`Op::Deep`): the dense lowering of parallel blocks on
LayerNorms places the merger's set before the first layer (the layer norms the residual again after it) and each merger's at the end of layers
0, 1 and 2, before the next layer's norm. The text model's attention turns each row by its three positions on the plain table of the rotary
(`Dyn::rope3`, as the Qwen-VL tower's prompts did); the kernels' map of which position an angle turns by was two bits an angle in 64 bits (32
angles), and the release's heads of 128 have 64: it is now the interleaved sections' two limits (kernels/attn.cu `mrope_ax`), the same angles for
Qwen3.8-Flash-Next's 32. The CPU reference of the tower is `runtime/reference/vision.rs`; the tower reads its 351 tensors from the checkpoint for
each image, and a level's save keeps them in bf16.

## (a) Preprocessing and prompts against the release's own processor

`glyd-engine towercheck MODEL IMAGE... --patches=1 --out D` writes each image's patches and grid on no GPU; `scripts/pixels_ref.py` sets them
beside `pixel_values` and `image_grid_thw` of transformers 5.18.0's `CohereCompassImageProcessor`, loaded from the release's own
`preprocessor_config.json`, its top lowered to the engine's 1,048,576 pixels (`out/pixels.txt`). `scripts/prompt_ids_ref.py` renders each
prompt of section (c) with the release's chat template and `CohereCompassProcessor` and sets its ids beside the ids the engine fed
(`out/prompt-ids.txt`). No code of the repository runs in either.

| image | grid (patches) | values | the same as the processor's, rounded to bf16 |
| :--- | :--- | ---: | ---: |
| `shapes.png`, 500 x 375 | 24 x 32 | 1,179,648 | 1,179,648 |
| `photo.jpg`, 1024 x 683 (JPEG) | 42 x 64 | 4,128,768 | 4,128,768 |
| `tall.png`, 300 x 900 | 56 x 18 | 1,548,288 | 1,548,288 |
| `shapes-photo.jpg`, 1500 x 1125 (JPEG), scaled down to the top | 54 x 72 | 5,971,968 | 5,971,968 |

The prompts' ids: 7 of 7 the same, two images in a message and an image in a later turn among them (218, 216, 22, 687, 468, 234 and 22 tokens).

## (b) The release's tower, stage by stage

`glyd-engine towercheck MODEL IMAGE` (`out/tower-*.txt`): the patch stage, each of the 27 blocks, the merger and each deepstack merger run by the
executor on its own input and set beside the CPU reference on the same input, rounded where a bf16 reader rounds (bounds: a product 1e-2, a
block 2e-2; a figure is the largest difference over the reference's largest magnitude). All three PASS.

| picture | patches, tokens | the stage nearest its bound | the whole tower (4 sets) from the reference | the reference's own noise floor |
| :--- | :--- | :--- | ---: | ---: |
| `shapes.png` | 768, 192 | the merger, 7.14e-3 of 1e-2 | 3.61e-2 | 3.04e-2 |
| `photo.jpg` | 2,688, 672 | deepstack merger 0 (after block 8), 7.69e-3 of 1e-2 | 7.04e-2 | 9.91e-2 |
| `tall.png` | 1,008, 252 | deepstack merger 2 (after block 24), 5.56e-3 of 1e-2 | 4.27e-2 | 2.89e-2 |

On `shapes.png` the final build's run prints each stage's figure: the patch stage 6.1e-4, the 27 blocks 3.3e-5 to 6.85e-3 (block 7), the merger
7.14e-3, the deepstack mergers after blocks 8, 16 and 24 3.95e-3, 5.52e-3 and 5.88e-3; the run before the merge with main gave the same
figures for the image. The whole tower is not held to a bound: it is within 1.5 times the reference's own floor (its rounding points against f32), below it on the
photograph.

## (c) Through `serve` at penguin

`glyd-engine serve MODEL:penguin --users 1 --ctx 8192 --no-draft`, then `POST /v1/chat/completions` with `image_url` parts (a `data:` URL of each
picture of `benchmarks/gpu/vision-granite-2026-12-05`) and a text part, temperature 0, up to 96 new tokens, the five likeliest tokens'
log-probabilities and the token ids (`scripts/serve_ask.sh`, `scripts/ask.sh`, the prompts made by `scripts/mkprompts.sh`). The release's
`generation_config.json` sets no penalty. 3,754 MiB of the card in use with the model loaded; the tower 106 to 161 ms an image after the
first, which took 22.4 s in the recorded run and 107 ms in an earlier run of the same prompts (`out/serve-glyd-penguin.txt`; the two
`docker: command not found` lines are the script's listing of containers, which the image has no client for). The recorded run is of this
change merged with main; the earlier run, before the merge, made the same tokens for all seven prompts.

| prompt | images | prompt tokens | answer (`out/glyd-penguin.text.jsonl`) |
| :--- | :--- | ---: | :--- |
| image-describe | `shapes.png` | 218 | "The picture contains a red circle, a blue square, and a green triangle." |
| image-count | `shapes.png` | 216 | the red circle left, the blue square middle, the green triangle right and furthest right (96 tokens, cut off) |
| text-only | none | 22 | red, blue and yellow; a triangle |
| photo | `photo.jpg` | 687 | a clear sky with the sun, mountains and greenery reflected in water, a grassy foreground |
| two-images | `shapes.png`, `tall.png` | 468 | says the pictures differ in their backgrounds |
| later-turn | `shapes.png` in the third message | 234 | red on the circle, blue on the square, green on the triangle |
| text-string | none | 22 | as text-only, the content a plain string |

The same picture and question through the three APIs (`scripts/routes.sh`, `out/routes-penguin.jsonl`): the OpenAI chat API's `image_url`
part, the Anthropic Messages API's image block and Ollama's `images` each counted 218 prompt tokens and answered "The picture contains a red
circle, a blue square, and a green triangle."

## (d) The family's small random model in the GPU job's checks

`scripts/ci_serve_images.sh` on this machine with the engine of this change (`out/ci-serve-images.txt`): `logitsmodel north DIR --servable`
makes the family's small model (its text model of four parallel layers 512 wide, a tower of three blocks 128 wide, two deepstack mergers after
the first two, the release's chat template). `towercheck` holds each stage to the CPU reference on two pictures: the nearest any stage comes to its
bound is 0.59 and 0.62 of it (the first block, 1.0e-2 and 1.05e-2 of 2e-2; the deepstack mergers 5.7e-3 to 6.3e-3 of 1e-2). Then through `serve` every check of `tests/clients/image_check.py` passes (an image's tokens against the arithmetic
of its size, the usage, the same request twice, a large image, two images, an image in a later turn, a stream, the Anthropic image block and
Ollama's `images`, bytes that are no image refused in words), and `serve --exact-replies` is refused at the start. LFM3-VL's, Granite Vision's
and MiniCPM-V 4.7's checks and the text-alone model's refusals pass in the same run.

## What is not shown

- An outside engine's tokens on the same prompts. The L4 machine has no outside engine installed; vLLM 0.30.0, which has a class for the family,
  is installed on the RTX 4080 SUPER machine, whose card CI's GPU jobs held throughout these runs. llama.cpp has no class for the family.
- Levels below penguin with images: a level's save keeps the tower's tensors in bf16 (the dense loader's save test holds it on the small model);
  kestrel, linnet and wren were not run on the release.
- The release's processor allows images of up to 16,777,216 pixels; the engine's default top stays 1,048,576 (`--image-pixels`), and section (a)
  lowered the processor's to it.
- Several users at once with images, a model split across GPUs (images are refused there, as Granite Vision's are), video (refused), the
  Responses API.
- An RTX 4080 SUPER: these runs are on an L4 (sm_89, the same kernels); the release took 3,754 MiB of the card at penguin.
