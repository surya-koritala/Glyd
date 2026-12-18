# openbmb/MiniCPM-OCR-1.0 reads images: MiniCPM-V's tower of slices in the "4x" mode, on an L4 (2026-12-18)

The release: `openbmb/MiniCPM-OCR-1.0` (Hugging Face repository created 2026-10-21), commit `883ca368d17335b9ce5aa6fef4d000ef0684fcaa`, one
safetensors file of 2,600,969,816 bytes in bf16 (779 tensors). Before this change the engine ran its text model alone (the Qwen3.5 layout) and
left the SigLIP tower and its merger by name. Its class is MiniCPM-V 4.6's (transformers' `MiniCPMOcrForConditionalGeneration` is
`MiniCPMV4_6ForConditionalGeneration`) in the "4x" mode: the window merge after the tower's seventh layer is skipped, so a token is a block of
2 x 2 patches, not 4 x 4 as in MiniCPM-V 4.7's "16x" mode; an image's tokens take their places in the sequence on the text's plain rotary (no
canvas M-RoPE); the config names no marks of an image, which the processor takes from the tokenizer.

**Result. The release answers image requests through `serve` on the OpenAI chat API at penguin and reads the text in them: a note of six lines,
a page of forty lines cut into 3 x 2 slices, a picture and a photograph of the fixed set, two images in a message, an image in a later turn.
Every prompt's token ids are the ones the release's own chat template and processor make (7 of 7). The pixel tensor is the release's processor's
to the bit and the image's place in the text the same, on six pictures. On the L4 the release's tower passes the layer check stage by stage on two
pictures, and its rows are as near transformers' class in f32 as that class's own bf16 is. Greedy tokens against transformers' class in bf16:
the same tokens on 7 of 7 prompts, 231 of 231, to each reply's end or its 64th token. The family's small random model passes the layer check on every stage and every image check of the GPU job.** What is not shown is
listed at the end.

Machine: one NVIDIA L4 (23,034 MiB, driver 620.70.06, sm_89), 8 vCPUs, 31 GiB of RAM; the engine built in CI's image
(`nvidia/cuda:13.0.3-devel-ubuntu24.04`, `scripts/ci_gpu_build.sh`), every run that used the card through the machine's GPU queue (`gpu-run`),
the card holding no other process at its start. transformers 5.27.1 and torch 2.16.0 (CPU) in a container beside it, for the references. Nothing
here is a timing.

## What was built

MiniCPM-V 4.7's tower of slices (`benchmarks/gpu/vision-minicpm-v-2026-12-07`) with what the "4x" mode changes:

| stage | MiniCPM-V 4.7 ("16x") | MiniCPM-OCR ("4x") |
| :--- | :--- | :--- |
| slices (`kinds::Slices`) | crops of about 448 x 448 pixels, sides whole blocks of 56 | the same, sides whole blocks of 28 (`Slices::block`; the processor's `find_best_resize` with its merge factor 2) |
| patch cut | blocks of 4 x 4 patches, a block's quarters of 2 x 2, a quarter's patches | blocks of 2 x 2 patches, a block's patches in row order (`vision::slice_places`) |
| layers | 27 plain layers and the window merge after the seventh | 27 plain layers; the window merge's 16 tensors in the release are left by name |
| projector | blocks of 2 x 2 rows of the window merge's quarter as many | blocks of 2 x 2 rows of the patches: a crop's tokens are its patches over 4 |
| marks | the config's `image_start_id` and the rest | the tokenizer's `<image>`, `</image>`, `<slice>`, `</slice>` (tokenizer_config.json's `extra_special_tokens`), the newline the one token of "\n" |
| positions | canvas M-RoPE (`ImagePositions::Canvas`) | the sequence's (`ImagePositions::Sequence`), the text's plain rotary |

The executor and the CPU reference run the tower of slices as they did, a crop's tokens counted from its blocks (`SliceGrid::cell`); the
projector's rows for the text now have room in the buffers for a block of 2 x 2 patches (`tower::slice_row`, `tower::sums`; the room a 4.7
release is planned with does not change). A "4x" mode beside canvas positions (a 4.7 config saying "4x") is refused in words.

## (a) Preprocessing: the pixel tensor and the tokens against the release's processor

`glyd-engine towercheck ocr IMAGE --patches=1 --out D` (no GPU) beside transformers 5.27.1's `MiniCPMOcrProcessor` loaded from the release's own
files, the text `<|image_pad|>` as the release's chat template writes an image (`scripts/pixels_ref.py`, `out/pixels.txt`):

| picture | grid of slices | crops' patches (the thumbnail first) | values | the same as the processor's, rounded to bf16 | image tokens | the place's ids the same |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `note.png`, 800 x 360 (PNG) | 1 x 2 | 22 x 48, 2 x (30 x 34) | 1,820,448 | 1,820,448 | 774 | yes (783 tokens) |
| `page.png`, 1000 x 1400 (PNG) | 3 x 2 | 38 x 28, 6 x (30 x 32) | 4,012,512 | 4,012,512 | 1,706 | yes (1,725) |
| `shapes.png`, 500 x 375 | none | 28 x 36 | 592,704 | 592,704 | 252 | yes (257) |
| `photo.jpg`, 1024 x 683 (JPEG) | 2 x 2 | 5 x (26 x 40) | 3,057,600 | 3,057,600 | 1,300 | yes (1,314) |
| `tall.png`, 300 x 900 | 3 x 1 | 56 x 18, 3 x (32 x 32) | 2,399,040 | 2,399,040 | 1,020 | yes (1,033) |
| `shapes-photo.jpg`, 1500 x 1125 (JPEG) | 3 x 3 | 10 x (28 x 36) | 5,927,040 | 5,927,040 | 2,520 | yes (2,545) |

`note.png` and `page.png` are made by `scripts/make_text.py` (Pillow's own font); the other four are the fixed set of
`benchmarks/gpu/vision-granite-2026-12-05`. The place's ids are the image's number (`<image_id>0</image_id>`), the thumbnail between `<image>` and
`</image>`, and each row of slices, rows apart by a newline: the tokenizer's marks the engine read are the processor's.

## (b) The release's tower, stage by stage, on the L4

`glyd-engine towercheck ocr note.png` and `... shapes.png` (`out/towercheck.txt`): each of the 29 stages (the patch stage, 27 layers, the
projector) run by the executor on its own input and set beside the CPU reference on the same input. Both PASS.

| picture | patches, tokens | the nearest a stage comes to its bound | the whole tower against the reference; against it in f32; the reference's own floor |
| :--- | :--- | :--- | :--- |
| `note.png` (a thumbnail and 1 x 2 slices) | 3,096, 774 | 0.54 (the projector, 5.4e-3 of 1e-2) | 1.89e-2; 4.94e-2; 6.04e-2 |
| `shapes.png` (a thumbnail alone) | 1,008, 252 | 0.37 (the projector, 3.7e-3 of 1e-2) | 2.78e-2; 2.04e-2; 1.74e-2 |

`page.png` (6,824 patches) was started and stopped: the CPU reference of a stage takes about 11 minutes for 3,096 patches on this machine.

## (c) The rows against transformers' class

`scripts/features_ref.py`: `MiniCPMOcrForConditionalGeneration.model.get_image_features` on the CPU with the release's weights in bf16 and in
f32, on the processor's pixels; `scripts/compare_rows.py` against the engine's rows for the text (`towercheck --out`; `out/rows.txt`):

| picture | engine vs the class in f32: largest difference (of the largest magnitude); cosine of the rows, least and mean | the class's bf16 vs its f32 (its own floor) |
| :--- | :--- | :--- |
| `note.png` | 4.88e-2; 0.99471, 0.99985 | 4.07e-2; 0.99670, 0.99987 |
| `shapes.png` | 2.05e-2; 0.99466, 0.99983 | 2.03e-2; 0.99664, 0.99986 |

## (d) Through `serve` at penguin

`glyd-engine serve DIR:penguin --users 1 --ctx 8192 --no-draft`, then `POST /v1/chat/completions` with `image_url` parts (a `data:` URL of each
picture) and a text part, temperature 0, up to 64 new tokens, the five likeliest tokens' log-probabilities and the token ids,
`repetition_penalty: 1.0` (`scripts/serve_ask.sh`, `scripts/ask.sh`, the prompts made by `scripts/mkprompts.sh`). 1,802 MiB in use on the card
with the model loaded; the tower 94 to 228 ms an image (`out/serve-glyd-penguin.log`). The server says at its start: "images: as a thumbnail and
up to 9 slices of about 448 x 448 pixels each, up to 5120 tokens an image".

| prompt | images (slices) | prompt tokens | the same ids as the release's processor | answer (`out/glyd-penguin.raw.jsonl`) |
| :--- | :--- | ---: | :--- | :--- |
| note: "Read the text in this image." | `note.png` (1 x 2) | 803 | yes | the six lines as drawn, cut at 64 tokens in the last ("Total 1") |
| page: the same | `page.png` (3 x 2) | 1,745 | yes | lines 1 to 5 as drawn, word for word, cut at 64 tokens |
| shapes: "Describe this image in one sentence." | `shapes.png` (none) | 277 | yes | a red circle, a blue square and a green triangle on a white background, a black and grey bar at the bottom |
| photo: the same | `photo.jpg` (2 x 2) | 1,334 | yes | a green field, a calm blue lake, distant mountains, a bright yellow sun in a clear sky |
| two-images: "What is the total on the first image?" | `note.png`, `shapes.png` | 1,063 | yes | "14.85" |
| later-turn: "What is the date on it?" | `note.png` in the third message | 828 | yes | "18 December 2026" |
| text-only | none | 21 | yes | a sentence on OCR |

The ids the engine fed (`out/glyd-penguin.ids.jsonl`) against transformers 5.27.1's: the release's chat template rendered with each image a
`{"type": "image"}` part, then `MiniCPMOcrProcessor` with the images (`scripts/prompt_ids_ref.py`, `out/prompt-ids.txt`): 7 of 7 the same.

## (e) Greedy tokens against transformers' class

`scripts/gen_ref.py`: each prompt through `MiniCPMOcrForConditionalGeneration` with the release's weights in bf16 on the CPU (sdpa), greedy, 64
new tokens at most, beside the engine's tokens of (d) (`out/transformers-bf16.gen.jsonl`, `out/gen-compare.txt`):

| prompt | prompt tokens | tokens the class made | the engine's | the same |
| :--- | ---: | ---: | ---: | :--- |
| note | 803 | 64 | 64 | all 64 |
| page | 1,745 | 64 | 64 | all 64 |
| shapes | 277 | 37 (its end token) | 37 | all 37 |
| photo | 1,334 | 34 (its end token) | 34 | all 34 |
| two-images | 1,063 | 6 (its end token) | 6 | all 6 |
| later-turn | 828 | 9 (its end token) | 9 | all 9 |
| text-only | 21 | 17 (its end token) | 17 | all 17 |

The class ran in a container beside the engine (transformers 5.27.1, torch 2.16.0 on the CPU); `gen_ref.py` was run in three parts (the machine
was taken back once between them, a spot machine), each a new process with the same script and files.

## (f) The family's small random model in the GPU job's image checks

`scripts/ci_serve_images.sh` with the engine of this change (`out/ci-serve-images.txt`): `logitsmodel minicpm-ocr DIR --servable` makes the
family's small model in the OCR wrapper (`minicpm_v_random`'s tower of three plain layers 128 wide, the "4x" mode so its window merge's tensors
are left by name, the text's plain rotary, the marks tokens of its tokenizer). `towercheck` holds each stage to the CPU reference on three
pictures (320 x 230 and 150 x 420, each a thumbnail alone; 720 x 400, a thumbnail and slices): the nearest any stage comes to its bound is 0.52 to
0.72 of it. Then through `serve` every check of `tests/clients/image_check.py` passes for it, as for the nine other families' small models in the
same run (196 checks pass): an image's tokens against the arithmetic of its size (a token a block of 2 x 2 patches), the same request twice, a
large image, two images, an image in a later turn, a stream, the Anthropic image block and Ollama's `images`, bytes that are no image refused in
words, and `serve --exact-replies` serving text and refusing an image in words.

## Not shown

- `towercheck` on a picture of more than about 3,100 patches (`page.png`'s 6,824 was stopped: the CPU reference is slow, not the tower).
- Kestrel, linnet and wren with an image; more than one user with images; a model split across GPUs; video (refused).
- Another engine beside it (vLLM, SGLang, llama.cpp): none was run; the reference is transformers' class.
- The processor's `small_image_upsize` "adaptive" (glyph counting with OpenCV) and "never": refused in words at load; the release says neither
  ("always", the class's default).
- MiniCPM-V 4.6's own releases (the same class in the "16x" mode): their configs are not read with a tower here (older than the six months the
  project works to).
