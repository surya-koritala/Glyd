# ibm-granite/granite-vision-5.0-4b reads images: its tower of tiles and its deepstack rows on the executor, RTX 4080 SUPER (2026-12-05)

The release: `ibm-granite/granite-vision-5.0-4b` (Hugging Face repository created 2026-10-14), commit
`3f336654d2c97e104c69039dbaa86aad50754069`, two safetensors files of 7,994,560,328 bytes in bf16 (1,083 tensors: 362 of the text model, 448 of
the SigLIP tower, the newline row, 272 of the eight window projectors). Before this change the engine ran its text model alone and left the rest
by name. It is the second release whose images the engine reads through a tower of described stages; the first is in
`benchmarks/gpu/vision-lfm3-vl-2026-12-05`.

**Result. The release answers image requests through `serve` on the OpenAI chat API, at penguin and at kestrel: one image, two images in one
prompt, an image in a later turn, and a picture with a photograph's statistics. With the repetition penalty off in both engines, its tokens at
penguin are vLLM 0.30.0's on the same images and prompts, whose token ids are the same in both engines: the whole answer on six of seven prompts
(17, 38, 22, 20, 22 and 44 tokens, each ended by the model) and the first 82 of 96 tokens asked on the seventh, the two-image prompt, where
vLLM's own two likeliest tokens are tied; the largest difference of a listed log-probability is 0.25 to 0.50 nat. The image's pixel tensor is
the release's own processor's to the bit, for six images (scaled up, scaled down, a JPEG, a tall and a wide one). Each of the tower's 27 layers
and each of its 8 projectors is within its bound of the CPU reference on the release's own tensors, on two images. What is not shown is listed
at the end.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), 60 GiB of RAM, Ubuntu 26.04. Runs 2026-12-05 14:33 to 15:20 UTC.
Every run that used the card took the machine's GPU lock and waited for the card to hold under 2,000 MiB; a CI job's container ran beside some
of them (each run's log says which, and the load). Nothing here is a timing.

## What was built

The tower is described as stages (`runtime::kinds::TowerDesc`), of a second sort beside LFM3-VL's:

| stage | this release |
| :--- | :--- |
| tiles | the image resized whole to one tile of 384 x 384 pixels (the base tile); then, of the release's 27 grids, the one that keeps the most of the image: the image resized into it keeping its shape (bicubic, antialiased), centred, the rest black, cut into tiles in row order |
| patch stage | patches of 16 x 16 pixels: one product with a bias (1,152 from 768), plus a learned row for each of a tile's 576 places |
| 27 layers | the plain vision transformer's: a LayerNorm, attention of a tile's patches over that tile's (16 heads of 72, every product with a bias), a LayerNorm, an MLP of 4,304 with a GELU (tanh) |
| 8 window projectors | each reads the tower's rows after one layer: a LayerNorm; windows of 8 x 8 patches, each with 4 x 4 queries (a learned row plus the window's rows brought down, by their mean or by one corner of each block of four); one layer of the BLIP-2 Q-Former (attention among a window's queries, attention over its 64 keys, an MLP of 3,072; 18 heads of 64); a product into the text's 2,560 |
| an image's rows | a set a projector: the base tile's 144 rows, then the grid's rows side by side as the tiles lie with the rows and columns that were padding cut off, each row of that grid ended by the model's newline row |
| splice (deepstack) | an image's tokens' embeddings are zero; each set is added to the residual at those tokens before one layer of the text model: the mean's sets after tower layers 9, 15, 21 and 27 before text layers 9, 6, 3 and 0, the four corners' sets (after layer 27) before text layers 12, 15, 18 and 21 |

The description is lowered to steps (`tower::lower`, 144 for this release) that the executor runs on every tile at once, with the engine's dense
products, the Qwen-VL tower's kernels and two of its own (`kernels/tower.cu`: a pick of rows, attention within windows). The text model's
lowering has one more operation (`Op::Deep`, `tw_deep`) before each of those eight layers' norms: it adds a set's row at each row of the pass
that is an image's token and leaves every other row as it is. The CPU reference is `runtime/reference/tower.rs`. The tower's 708 tensors
(1,158,253,536 bytes) are read from the save for each image and held by no GPU between images; a level's save keeps them in bf16.

## (a) Preprocessing: the pixel tensor against the release's processor

`glyd-engine towercheck MODEL IMAGE... --patches=1 --out D` writes the tiles' patches on no GPU; `scripts/pixels_ref.py` sets them beside
`pixel_values` of transformers 5.18.0's `Granite4VisionProcessor` (its `LlavaNextImageProcessor`) loaded from the release's own
`processor_config.json`. No code of the repository runs: the class is transformers' own. `out/pixels.txt`:

| image | grid of tiles beside the base | values | the same as the processor's, rounded to bf16 | image tokens, the processor's and the engine's |
| :--- | :--- | ---: | ---: | ---: |
| `shapes.png`, 500 x 375 | 1 x 2 | 1,327,104 | 1,327,104 | 348 |
| the picture at 800 x 600 (PNG) | 2 x 3 | 3,096,576 | 3,096,576 | 936 |
| `shapes-photo.jpg`, 1500 x 1125 (JPEG) | 3 x 3 | 4,423,680 | 4,423,680 | 1,180 |
| `tall.png`, 300 x 900 | 3 x 1 | 1,769,472 | 1,769,472 | 612 |
| a wide one, 2000 x 300 (PNG) | 1 x 6 | 3,096,576 | 3,096,576 | 874 |
| `photo.jpg`, 1024 x 683 (JPEG) | 2 x 3 | 3,096,576 | 3,096,576 | 1,032 |

The engine holds the pixels in bf16, as the tower reads them; the processor's are f32. Every f32 value of the processor's is (level - 127.5) /
127.5 of an 8-bit level exactly (largest difference 0), and the engine's bf16 value is that value rounded: the 8-bit pictures after the resize
and the padding are the same picture. The largest difference of a bf16 value from the f32 one is 0.0019, a quarter of a pixel level, which is
the rounding.

## (b) The tower against the CPU reference, on the release's own tensors

`glyd-engine towercheck MODEL IMAGE`: each stage on the engine's own input against the reference rounded where a bf16 reader rounds
(`out/tower-shapes.txt`, `out/tower-tall.txt`; both print PASS).

| image | tiles | tokens | patch stage (bound 1e-2) | worst layer of 27 (bound 2e-2) | worst projector of 8 (bound 2e-2) | whole tower from the reference | from the reference in f32 | the reference's own noise floor |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shapes.png` | 3 | 348 | 1.31e-3 | 1.33e-2 (layer 0) | 7.75e-3 (the mean after layer 27) | 6.34e-2 | 5.35e-2 | 4.65e-2 |
| `tall.png` | 4 | 612 | 1.32e-3 | 7.46e-3 (layer 1) | 8.44e-3 (the mean after layer 15, and a corner) | 3.65e-2 | 3.35e-2 | 2.57e-2 |

A figure is the largest difference of any value over the largest magnitude of the reference's values. The whole tower is the eight projectors'
rows before they are packed; it is not held to a bound: its distance from the reference is 1.4 times the reference's own noise floor (the same
arithmetic with and without the bf16 rounding) on both images. The packing of a set (the base tile, the kept rows, the newlines) is the same
host code for the engine and has no reference of its own here; its count of tokens is the processor's (a), and the answers of (c) depend on
its order.

## (c) End to end through `serve`, against vLLM 0.30.0

`glyd-engine serve ibm-granite/granite-vision-5.0-4b:LEVEL --users 1 --ctx 8192 --no-draft`, then `POST /v1/chat/completions` with
`image_url` parts (a `data:` URL of each image) and a text part, temperature 0, up to 96 new tokens, the five likeliest tokens'
log-probabilities and the token ids, `repetition_penalty: 1.0` in every request to every engine (`scripts/serve_ask.sh`, `scripts/ask.sh`, the
prompts made by `scripts/mkprompts.sh`). The release's `generation_config.json` sets no penalty.

vLLM 0.30.0 as installed on the machine (`vllm serve MODEL --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85
--limit-mm-per-prompt '{"image":2}'`, no remote code: its own `granite4_vision.py`). As installed it does not start on this model: its module
imports two names of transformers' Pixtral model that transformers 5.18.0 has renamed or dropped. It was run with
`vllm_shim_sitecustomize.py` on its Python path, which gives the renamed class its old name and the dropped function a stand-in that refuses
to run; nothing was installed and no file of the environment was changed.

| level | GPU memory with the model loaded | weights planned and loaded | answered |
| :--- | ---: | ---: | :--- |
| penguin | 6,095 MiB | 4.3 GiB | 8 of 8, HTTP 200 |
| kestrel | 4,756 MiB | 2.6 GiB | 8 of 8, HTTP 200 |
| vLLM | 13,671 MiB | 7.55 GiB | 8 of 8 |

The eight prompts and what penguin wrote (`out/glyd-penguin.text.jsonl`):

| prompt | images | prompt tokens | answer |
| :--- | :--- | ---: | :--- |
| image-describe | `shapes.png` | 397 | "The picture contains a red circle, a blue square, and a green triangle." |
| image-count | `shapes.png` | 396 | the green triangle is furthest right; a gradient from black to white along the bottom edge |
| text-only | none | 46 | red, blue and yellow; a triangle |
| image-large | `shapes-photo.jpg` | 1,229 | "The shapes in this picture are a red circle, a blue square, and a green triangle." |
| photo | `photo.jpg` | 1,070 | "In this image we can see a painting of a mountain, water, grass and the sky with clouds." |
| two-images | `shapes.png`, `tall.png` | 1,006 | names the shapes of the first and their places, and a gradient background in the second (96 tokens, cut off) |
| later-turn | `shapes.png` in the third message | 417 | red on the circle, blue on the square, green on the triangle |
| text-string | none | 47 | as text-only, the content a plain string |

The pictures are right about what is in them (`shapes.png` and `tall.png` are made by `make_image.py`, `photo.jpg` by `make_photo.py`: a sky
with clouds and a sun, hills, a lake that mirrors them, grass, grain over all). The two-image answer says the backgrounds differ, which they do
not; vLLM writes the same sentences.

Tokens and log-probabilities (`out/compare.tsv`; a place is compared while both engines had made the same tokens before it):

| prompt | prompt ids the same | vLLM against penguin: tokens the same before the first that differs | likeliest token the same | largest difference of a listed log-probability | vLLM against kestrel: tokens the same | likeliest the same | largest difference |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| image-describe | yes | 17 of 17 (none differs) | 17 of 17 | 0.374 | 17 of 17 | 17 of 17 | 0.750 |
| image-count | yes | 38 of 38 | 38 of 38 | 0.375 | 7 | 7 of 8 | 1.250 |
| text-only | yes | 22 of 22 | 22 of 22 | 0.500 | 22 of 22 | 22 of 22 | 1.250 |
| image-large | yes | 20 of 20 | 20 of 20 | 0.500 | 20 of 20 | 20 of 20 | 1.250 |
| photo | yes | 22 of 22 | 22 of 22 | 0.245 | 8 | 8 of 9 | 0.270 |
| two-images | yes | 82 of 96 | 82 of 83 | 0.500 | 20 | 20 of 21 | 1.999 |
| later-turn | yes | 44 of 44 | 44 of 44 | 0.250 | 44 of 44 | 44 of 44 | 1.242 |
| text-string | no, from place 25 | (other prompts) | | | | | |

At the one place penguin and vLLM differ (two-images, token 82), vLLM's two likeliest tokens have the same log-probability and the engine's
are 0.25 nat apart; each engine lists the other's choice. Both engines' log-probabilities move in steps of an eighth to a quarter of a nat near
the top (their logits are bf16, and this model divides them by 10), which is most of the differences. Where kestrel parts from vLLM (three prompts) its own two
likeliest are tied and vLLM's are 0.25 to 0.5 nat apart. Penguin against kestrel is the file's third table.

**A plain string is another prompt in vLLM, by the template.** The release's chat template writes a message whose content is a string after
eight spaces (the indentation of its own line, which Jinja keeps before a `{{ }}`), and a list's parts with none. transformers 5.18.0 does the
same with this template (`apply_chat_template` of a string: `<|end_of_role|>        Name three.`). vLLM hands this template every content as
a list, a string too. So `text-string` is 47 tokens here and in llama.cpp and 46 in vLLM, the ids differing from place 25; every other prompt
above gives its text as a list, and those are the same ids in both. A message with an image reaches the template as a list here (the image a
`{"type": "image"}` part, the template's own `<image>` and new line), as the release's processor gives it one: flattened to a string it would
follow the eight spaces.

## (d) Against llama.cpp

llama.cpp at commit `0b51bb2f` (the build in CI's cache, run in the CUDA 13 container), `llama-server -m granite-vision-5.0-4b-bf16.gguf
--mmproj mmproj-model-bf16.gguf -ngl 99 -c 8192 --jinja -np 1 --repeat-penalty 1.0`, the files of `ibm-granite/granite-vision-5.0-4b-GGUF`
(commit `ece35908`, 6,809,663,040 and 1,164,118,464 bytes, both bf16), `repeat_penalty: 1.0` in each request (`scripts/ask_llama.sh`).

Its server does not give a prompt's ids with an image in it. Its counts are 398, 397, 1,230, 1,071, 1,007 and 418 tokens for the six image
prompts, one more than the engine and vLLM on each (one more with two images too), and 46 and 47 for the two text prompts, the same. Which
token the one is was not found. Its answers: the same tokens as penguin for the whole answer on `image-large` (20), `photo` (22) and
`later-turn` (44) and on `text-string` (23); on the other four it parts from penguin at tokens 1, 7, 11 and 90, and from vLLM at 1, 7, 11
and 82, each time where its own two likeliest tokens are 0.0009 to 0.074 nat apart (`out/compare.tsv`, its fourth and fifth tables). The
largest difference of a listed log-probability over the places compared is 0.22 to 0.57 nat against penguin (1.26 on two-images), 0.27 to
0.88 against vLLM.

## (e) The family's small model on the GPU

The family's small random model now has a small tower of the kind (tiles of 64 pixels, four plain layers 128 wide, four window projectors of
one query a window of 2 x 2: two of the mean, two of a corner, one for each of its four text layers) after its text tensors, which are the ones
they were. On this machine its text kinds and logits pass as before with the new operation in its layers (`out/kindcheck-small-model.txt`,
`out/logitscheck-small-model.txt`, each run with LFM3-VL's case beside it), and its 5 tower stages and 4 projectors pass `towercheck` on two
pictures (`out/tower-small-model.txt`, a `processor_config.json` of its tiles written beside it by hand). No job of CI runs `towercheck`.

## Not shown

- Images through the scheduler beside other requests (`--users` above 1), and a prompt whose image's rows fall in more than one pass of a
  batch: the image stage marks rows a pass, by the same code, not run here with several sequences.
- The model split across GPUs: the rows of every set are kept on the GPU that stages the prompt, so images are refused there in words and the
  model is served for text. Not run (one GPU here).
- The Anthropic, Responses and Ollama APIs with an image: they share the chat path's image reading; only the OpenAI chat API was asked.
- The lossy levels linnet and wren. Kestrel's answers were asked twice from one build (once packing, once from the save) and were the same
  both times.
- The release's task tags (`<chart2csv>` and the others its template expands) with an image, tool calls with an image, documents: text
  features of the template, not asked here.
- A photograph. `photo.jpg` is made by a script, with noise, gradients and texture; nothing was measured about a camera's picture.
- More than two images in a prompt, and an image of the most tiles (ten and the base: 1,704 tokens). The largest here is nine tiles and the
  base (1,180 tokens).
- The whole tower against a bound: each stage is bounded, the whole is reported beside the reference's noise floor. The packing has no
  reference of its own.
- llama.cpp's one more token on an image prompt: not explained. Its pixel tensor: its server does not give it out.
- vLLM without the two-name shim: it does not start on this model beside transformers 5.18.0.
- Video: the release takes none.
- A check in CI of an image: the small model's text cases run there; `towercheck` and an image request do not.

## Files

`shapes.png`, `tall.png`, `shapes-photo.jpg`, `photo.jpg`, `make_image.py` (`make_image.py OUT W H` makes the PNGs: 500 x 375, 300 x 900,
800 x 600, 2000 x 300), `make_photo.py` (the picture `photo.jpg` is, saved as a JPEG at quality 90), `vllm_shim_sitecustomize.py`, `scripts/`
(the prompts, the server and its askers, the comparison, the processor's pixels), `out/` (every log and table named above; `*.gen.jsonl` the
tokens made and the likeliest tokens at each place (their log-probabilities to five decimals here; the tables were made from the servers' own
digits), `*.ids.jsonl` the prompts' ids, `*.text.jsonl` what was written).
