# LiquidAI/LFM3-VL-2B reads images: its vision tower on the executor, RTX 4080 SUPER (2026-12-05)

The release: `LiquidAI/LFM3-VL-2B` (Hugging Face repository created 2026-10-19), commit `2c4698d322e04fd09df81e41d9a21dbe88b438ea`, one
safetensors file of 3,836,417,920 bytes in bf16 (424 tensors: 286 of the text model, 132 of the vision tower, 6 of the projector). Before this
change the engine ran its text model alone and left the tower by name.

**Result. The release answers image requests through `serve` on the OpenAI chat API, at penguin and at kestrel. With the repetition penalty off
in both engines, its tokens at penguin are llama.cpp's on the same image and prompt: all 160 tokens asked on one image prompt and the first 138 on
the other (160 of 160 and 138 of 139 likeliest tokens the same; the largest difference of a listed log-probability 0.44 and 0.48 nat), where a
prompt of text alone is 160 of 160 and 0.21 nat. On a second, larger picture both engines write the same answer to its end, "The image shows a red
circle, a blue square, and a green triangle." (104 of 104 tokens), and the same 160 tokens on the other prompt. The prompts' token ids are the
same in both engines. The image's pixel tensor is transformers' own processor's to the bit, for four images (scaled up, scaled down, a JPEG).
Each of the tower's 16 stages is within its bound of the CPU reference on the release's own tensors, on two images. What is not shown is listed at
the end.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), 60 GiB of RAM, Ubuntu 26.04. Runs 2026-12-05 12:05 to 12:25 UTC. Every
run that used the card took the machine's GPU lock. Another container (a CI job's) was running throughout and held 250 to 550 MiB of the card; the
machine's one-minute load average was 7 to 39 as logged in `out/run-*.log`. Nothing here is a timing.

## What was built

The tower is described as stages (`runtime::kinds::TowerDesc`): the patches' cut, the patch stage, the layers, the projector and the splice into
the text. The description is lowered to a list of steps (`tower::lower`, 72 for this release) that the executor runs with the engine's dense
products and five kernels of its own (`kernels/tower.cu`), beside the LayerNorm, the bias and the attention kernel of the tower the engine already
had. The CPU reference is `runtime/reference/tower.rs`.

| stage | this release |
| :--- | :--- |
| patches | 16 x 16 pixels, two frames deep, in blocks of 2 x 2; the image resized (bicubic, antialiased) to whole blocks within the processor's bounds, normalized by 0.5 |
| patch stage | one product with no bias (1536 to 1024), an RMS norm |
| 8 layers | a gated depthwise convolution of 3 x 3 taps over the grid of patches, then a gated MLP of 2560 |
| 6 layers | attention over the image's patches, 16 heads to 8 key and value heads, each query and key head normed, a 2-D axial rotary (theta 1e6), then the gated MLP |
| projector | a LayerNorm, a block's four rows as one, 4096 to 4096 with a bias, GELU, 4096 to 2048 with a bias |
| splice | the template's one image token made as many as the image's blocks, each replaced by a row; the rows keep their places in the sequence (the text's rotary turns by one position) |

A save of the model (a level's pack) keeps the tower's 138 tensors as they are, in bf16: at kestrel the text model is lossy and the tower is not.

## (a) The tower against the CPU reference, on the release's own tensors

`glyd-engine towercheck SNAPSHOT IMAGE`: each stage on the engine's own input, against the reference rounded where a bf16 reader rounds.

| image | patches | tokens | patch stage (bound 1e-2) | worst layer of 14 (bound 2e-2) | projector (bound 1e-2) | whole tower from the reference | from the reference in f32 | the reference's own noise floor |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shapes.png` (500 x 375, scaled up to 512 x 384) | 24 x 32 | 192 | 1.54e-3 | 5.53e-3 (layer 3, a convolution) | 6.71e-3 | 4.68e-2 | 5.83e-2 | 6.50e-2 |
| the same picture at 800 x 600 (to 800 x 608) | 38 x 50 | 475 | 4.10e-3 | 8.33e-3 (layer 11, a convolution) | 3.80e-3 | 1.87e-1 | 3.79e-2 | 1.55e-1 |

A figure is the largest difference of any value over the largest magnitude of the reference's values. Both runs print PASS; every row is in
`out/tower-lfm3vl.txt` and `out/tower-lfm3vl-mid.txt`. The whole tower is not held to a bound: its distance from the reference is under the
reference's own noise floor (the same arithmetic with and without the bf16 rounding) in the first run and 1.2 times it in the second, where the
engine is nearer the reference in f32 (3.8e-2) than the reference rounded is.

## (b) End to end through `serve`

`glyd-engine serve LiquidAI/LFM3-VL-2B:LEVEL --users 1 --ctx 4096 --no-draft`, then `POST /v1/chat/completions` with an `image_url` part (a
`data:` URL of the image) and a text part, temperature 0, 160 new tokens, the five likeliest tokens' log-probabilities and the token ids
(`scripts/ask.sh`, the prompts made by `scripts/mkprompts.sh`). Three prompts: two with `shapes.png`, one of text alone.

| level | GPU memory with the model loaded | image prompts' tokens | of which the image | answered |
| :--- | ---: | ---: | ---: | :--- |
| penguin | 3,795 MiB | 222 and 220 | 192 | 3 of 3, HTTP 200 |
| kestrel | 2,656 MiB | 222 and 220 | 192 | 3 of 3, HTTP 200 |

The model thinks before it answers and 160 tokens end inside its thinking; what it wrote is in `out/*.text.jsonl`. At both levels it names a red
circle on the left, a blue square in the middle, a green triangle at the lower right and a bar along the bottom that runs from black to white,
which is the picture (`shapes.png`, made by `make_image.py`). Penguin and kestrel make the same tokens for 89 and 60 places of the two image
prompts and 25 of the text prompt (`out/compare.tsv`, its third table), with the model's own repetition penalty; the same prompts with the penalty off are in section (c).

## (c) Against llama.cpp, the same image and prompts

llama.cpp at commit `0b51bb2f` (the build in CI's cache), `llama-server -m LFM3-VL-2B-BF16.gguf --mmproj mmproj-LFM3-VL-2B-BF16.gguf -ngl 99
-c 4096 --jinja -np 1`, the GGUF files from `LiquidAI/LFM3-VL-2B-GGUF` (3,466,626,336 and 378,996,032 bytes, both bf16). vLLM 0.30.0 as
installed on the machine has no class for this model type and its transformers (5.18.0) has none either; it was not started, and no remote code
was run.

The prompts' tokens (`out/prompt-ids.txt`): both engines count 222, 220 and 26. The engine's ids with the image's 192 tokens and its two markers
taken out are llama.cpp's `/tokenize` of its `/apply-template` text, id for id, for all three prompts.

Tokens and log-probabilities, the repetition penalty off in both engines (`out/compare-nopen.tsv`; a place is compared while both engines had
made the same tokens before it). The release's `generation_config.json` sets a repetition penalty of 1.1 and the GGUF file carries it; these runs
turn it off (`repetition_penalty: 1.0` in each request to the engine; `--repeat-penalty 1.0` and `repeat_penalty: 1.0` for llama.cpp), so that a
token made is the model's likeliest:

| prompt | llama.cpp against | tokens the same before the first that differs, of 160 | likeliest token the same | largest difference of a listed log-probability |
| :--- | :--- | ---: | ---: | ---: |
| image, describe | penguin | 160 (none differs) | 160 of 160 | 0.436 |
| image, which is rightmost | penguin | 138 | 138 of 139 | 0.476 |
| text alone | penguin | 160 (none differs) | 160 of 160 | 0.208 |
| image, describe | kestrel | 160 (none differs) | 160 of 160 | 1.597 |
| image, which is rightmost | kestrel | 155 | 155 of 156 | 1.236 |
| text alone | kestrel | 25 | 25 of 26 | 0.570 |

At the one place penguin and llama.cpp differ, llama.cpp's two likeliest tokens are 0.084 nat apart and the engine gives them the same
log-probability. The engine's log-probabilities move in steps of 1/8 nat near the top (its logits are bf16), which is most of the differences.
Penguin against kestrel is the third table of the file: the same 160 tokens on the first image prompt, 138 on the second, 25 on the text.

With the penalty the model's own (nothing set in the request; `out/compare.tsv`) the engines part earlier, on the text prompt as on the image
prompts: penguin and llama.cpp make the same 79, 61 and 86 tokens (80 of 80, 62 of 62 and 87 of 87 likeliest tokens the same, since the
log-probabilities listed are of the model's rows before the penalty). How the two engines apply the penalty was not looked into here.

**The image's size made the engines differ, and it is a setting.** A second picture, a JPEG of 1500 x 1125 pixels (`shapes-photo.jpg`): llama.cpp
reads it at the processor's own top bound (16,777,216 pixels) as 1,645 tokens; the engine's default top bound is 1,048,576 pixels
(`--image-pixels`), which makes it 972 tokens, and with the model's own penalty the answers part at the fifth and third token
(`out/compare-large.tsv`). With `--image-pixels 16777216` the engine makes 1,645 tokens and both prompts count 1,675 and 1,673 in both engines.
Then, the penalty off (`out/compare-nopen.tsv`, its last table): the first answer is the same to its end in both engines (104 of 104 tokens,
`finish_reason: stop`, 0.79 nat), the second for all 160 tokens asked (0.33 nat). With the model's own penalty: 96 of 96 and 48 of 96
(`out/compare-large-full.tsv`, 96 tokens asked).

The pixel tensor, apart from any model (`scripts/pixels_ref.py`, `out/pixels-lfm3vl.txt`, `out/pixels-more.txt`): the engine's patches against
those of transformers 5.18.0's `Qwen2VLImageProcessor` given the release's settings (`processor_config.json`'s `image_processor`), both with a top
bound of 1,048,576 pixels.

| image | resized | values | the same as the processor's, rounded to bf16 |
| :--- | :--- | ---: | ---: |
| `shapes.png`, 500 x 375 | up, to 512 x 384 | 1,179,648 | 1,179,648 |
| the picture at 800 x 600 | to 800 x 608 | 2,918,400 | 2,918,400 |
| the picture at 1500 x 1125, PNG | down, to 1152 x 864 | 5,971,968 | 5,971,968 |
| `shapes-photo.jpg`, 1500 x 1125, JPEG | down, to 1152 x 864 | 5,971,968 | 5,971,968 |

The release names a processor class of its own, which is code in its repository and was not run. Its file says the steps of transformers' class
(the same `smart_resize`, the same resize, rescale, normalization and cut); that the two classes agree was read, not run.

## Not shown

- Video. The release takes video frames two a patch with timestamps in the text; the engine reads images alone, and a video part is refused.
- More than one image in a prompt, an image in a later turn, and an image through the scheduler beside other requests: built on the path the engine's
  first tower uses, not run here on this release.
- The Anthropic, Responses and Ollama APIs with an image for this release: they share the chat path's image reading; only the OpenAI chat API was
  asked.
- The lossy levels linnet and wren, and any level against anything but penguin and llama.cpp's bf16 files.
- Why the two engines part earlier with the release's own repetition penalty of 1.1 than with none: seen on text and image prompts alike, not looked into.
- Photographs. Both pictures are flat shapes made by a script; nothing was measured about what the model reads in a photograph.
- The whole tower against a bound: each stage is bounded, the whole is reported beside the reference's noise floor.
- llama.cpp's pixel tensor: its server does not give it out. Its count of image tokens is the engine's at the same bound, and its tokens are, as
  far as the table says.
- An image over 1,048,576 pixels is read smaller than the release's processor reads it unless `--image-pixels` is raised: the default was left
  as it is.
- A check in CI. The family's small random model now has a tower of this kind, and on this machine its 6 stages pass `towercheck` on both
  pictures (`out/tower-small-model.txt`, the release's `processor_config.json` copied beside it) and its text cases pass as before
  (`out/kindcheck-small-model.txt`, `out/logitscheck-small-model.txt`); no job of CI runs `towercheck`.

## Files

`shapes.png`, `shapes-photo.jpg`, `make_image.py` (the pictures; `make_image.py OUT 1500 1125` and `800 600` make the larger PNGs),
`scripts/` (the prompts, the two askers, the comparison, the processor's pixels), `out/` (every log and table named above; `*.gen.jsonl` the
tokens made and the likeliest tokens at each place (their log-probabilities to five decimals here; the tables were made from the servers' own digits), `*.ids.jsonl` the prompts' ids, `*.text.jsonl` what was written).
