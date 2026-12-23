# Six more releases read images: Granite Docling, Cosmos3-Edge, Inkling 2, Step 5, dots3.note and Nemotron 3.5 Embed on an RTX 4080 SUPER (2026-12-23)

| release | created | revision | its image tower here |
| :--- | :--- | :--- | :--- |
| `ibm-granite/granite-docling-v2-500m` | 2026-07-24 | `5c755096c2bda47ca448794fb842f758dd959a58` | tiles of 512 pixels through 12 layers, 768 wide; the main rows and three taps, by a coarse or a fine route a learned router picks |
| `nvidia/Cosmos3-Edge` | 2026-07-01 | `09e9b1216e26fbd0e7e3e8472b0b5e5953335c81` | 27 layers at the picture's own grid; Alpamayo 2 Edge's is the same |
| `thinkingmachines/Inkling-2-Small-MXFP8` | 2026-11-04 | `14f2cb29a5d0f4c1fda8f645fa339e936c2147a2` | 23 layers, 1,024 wide, patches of 20; Inkling-2-Mini's is the same but its projector's width |
| `stepfun-ai/Step-5-Preview` | 2026-09-20 | `364b3b03fed2477aa0953fe855a2c4c8c48ee3cc` | an overview of 728 pixels and crops of 504 through 47 layers, two convolutions after them |
| `dots-studio/dots3-note-prev` | 2026-08-09 | `1e1e7b0cd37a3a48a6c8d7fa55d5f9d14377006b` | an encoder of 42 layers, 1,536 wide, with routed experts: 13.7 GB of it |
| `nvidia/Nemotron-3.5-Embed-1B-BF16` | 2026-10-07 | `ab4d88adee8bd90a9435da5cc3c44088d9e9faa1` | Pixtral's tower, 24 layers, 1,024 wide, in a retrieval model |

Before this change the engine ran these releases' text models alone and left the towers' tensors by name.

**Result. The pixels are the releases' processors' (Step 5's all but 1 to 11 of millions), every stage of the six towers is within its bound on the releases' own weights, and the
rows for the text are as near the releases' classes in f32 as bf16 brings the class itself, to within 0.0017 of the mean cosine. Cosmos3-Edge whole replies to
two pictures token for token as its class does, Granite Docling 500M's page parts from its class's at a tie, and Nemotron 3.5 Embed's vectors of ten inputs
are at a cosine of 0.9999 to its class's.** What is not shown is at the end.

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, sm_89, driver 595.112.07), in `nvidia/cuda:13.0.3-devel-ubuntu24.04`; transformers 5.18.0 and
5.23.0 and torch 2.13.0 on the CPU for the references. No code of a release's repository was run. Nothing here is a timing.

## (a) Preprocessing against the releases' processors

`glyd-engine towercheck DIR IMAGE --patches=1 --out D` (no GPU) beside the reference at the release's own settings: values the same as the processor's
rounded to bf16, of all of them (`out/*-pixels.txt`).

| release, reference | `shapes.png` 500 x 375 | `tall.png` 300 x 900 | `photo.jpg` 1024 x 683 | `one.png` 500 x 500 |
| :--- | :--- | :--- | :--- | :--- |
| Granite Docling, `GraniteDoclingImageProcessor` | not run | 3,145,728, all | 5,505,024, all | 786,432, all |
| Cosmos3-Edge, `Cosmos3EdgeImageProcessor` | 589,824, all | 774,144, all | 2,064,384, all | 786,432, all |
| Inkling 2, `Inkling2ImageProcessor` | 624,000, all | 883,200, all | 2,246,400, all | 811,200, all |
| Step 5, vLLM's processor for the family | 1,589,952, all but 1 | 3,114,048, all | 4,638,144, all but 11 | 1,589,952, all |
| dots3.note, `Qwen2VLImageProcessorPil` | 550,368, all | 827,904, all | 2,088,576, all | 762,048, all |

- Granite Docling: five more pages, `letter.png`, `dense.png`, `dense2.png`, `strip.png` and page 1 of its technical report, every value the same, and
  the page's place in the text the same tokens by both routes (8 pages of 8).
- Inkling 2: a transparent PNG (431 x 287) too, all 422,400 values. A picture past the server's own pixel limit (1500 x 1125) is resized smaller than the
  release's processor would and was not compared.
- Cosmos3-Edge and Step 5: `shapes-photo.jpg` (1500 x 1125) too: 2,985,984, all; 8,448,384, all but 1. Step 5's text ids were the same on all five.
- dots3.note: vLLM resizes with Pillow, which the engine follows. transformers' default class resizes with torchvision and differs from both in up to 0.5%
  of the values (`photo.jpg`), by 0.032 at most.

## (b) The releases' towers, stage by stage

`scripts/towerdir.py` fetched each release's config, settings and tokenizer and the tower's tensors by their byte ranges, with a one-value stand-in for
every other tensor (no check reads one); Granite Docling, Cosmos3-Edge and Nemotron 3.5 Embed are whole. `glyd-engine towercheck`
(`out/towercheck.txt`): each stage on the GPU against the CPU reference on the engine's own input.

| release, picture | tokens | the nearest a stage comes to its bound | the whole tower against the reference in bf16; in f32 |
| :--- | ---: | :--- | :--- |
| Granite Docling 500M, `one.png` | 64 | 0.60 (layer 0, 1.190e-2) | 1.429e-2; 2.796e-2 (the reference's own noise 2.214e-2) |
| Granite Docling 500M, `tall.png` | 256 | 0.51 (layer 5, 1.010e-2) | 7.576e-3; 7.293e-3 (the reference's own noise 5.820e-3) |
| Granite Docling 500M, `dense2.png` | 3,328 | 0.82 (layer 0, 1.648e-2) | 4.183e-2; 4.445e-2 (the reference's own noise 4.685e-2) |
| Cosmos3-Edge, `shapes.png` | 192 | 0.42 (the projector, 4.237e-3) | 2.113e-1; 1.171e-1 (the reference's own noise 2.237e-1) |
| Cosmos3-Edge, `tall.png` | 252 | 0.26 (the projector, 2.591e-3) | 1.321e-1; 1.610e-1 (the reference's own noise 1.742e-1) |
| Inkling 2 (Small), `shapes.png` | 130 | 0.25 (the projector, 2.538e-3) | 1.015e-2; 2.874e-2 (the reference's own noise 2.874e-2) |
| Inkling 2 (Small), `tall.png` | 184 | 0.23 (the projector, 2.347e-3) | 1.174e-2; 1.883e-2 (the reference's own noise 2.350e-2) |
| Step 5, `one.png` | 169 | 0.51 (layer 27, 1.020e-2) | 4.651e-2; 1.611e-1 (the reference's own noise 1.881e-1) |
| dots3.note, `one.png` | 324 | 0.43 (the projector, 4.255e-3) | 1.713e-1; 1.462e-1 (the reference's own noise 1.567e-1) |
| dots3.note, `shapes.png` | 234 | 0.48 (the projector, 4.762e-3) | 3.910e-2; 1.029e-1 (the reference's own noise 7.809e-2) |
| Nemotron 3.5 Embed, `shapes.png` | 252 | 0.36 (layer 1, 7.143e-3) | 2.232e-2; 5.608e-2 (the reference's own noise 6.713e-2) |
| Nemotron 3.5 Embed, `tall.png` | 363 | 0.39 (layer 1, 7.843e-3) | 8.293e-2; 6.248e-2 (the reference's own noise 7.761e-2) |
| Nemotron 3.5 Embed, `nemo.png` | 700 | 0.38 (the projector, 3.817e-3) | 4.545e-2; 1.375e-1 (the reference's own noise 1.337e-1) |

## (c) The rows against the release's class

The class built from the release's config with the release's weights, on the CPU in bf16 and in f32 (`scripts/*_ref.py`); the cosine of the rows for the
text, least and mean (`out/*-rows.txt`):

| release, picture | engine vs the class in f32 | the class's bf16 vs its f32 (its own floor) | engine vs the class in bf16 |
| :--- | :--- | :--- | :--- |
| Cosmos3-Edge, `shapes.png` | 0.973827, 0.997682 | 0.770385, 0.996284 | 0.819448, 0.998010 |
| Cosmos3-Edge, `tall.png` | 0.846020, 0.988892 | 0.839189, 0.988046 | 0.945221, 0.997455 |
| Inkling 2, `shapes.png` | 0.982422, 0.998786 | 0.987240, 0.998780 | 0.996344, 0.999669 |
| Inkling 2, `tall.png` | 0.986938, 0.998591 | 0.989201, 0.998586 | 0.996387, 0.999508 |
| dots3.note, `one.png` | 0.661394, 0.987190 | 0.526040, 0.986234 | 0.536481, 0.988593 |
| dots3.note, `shapes.png` | 0.832379, 0.996045 | 0.806882, 0.995373 | 0.852240, 0.997503 |

Granite Docling's rows go to the text in four sets (the main rows and three taps), 64 a page by the coarse route on `one.png`, 256 on `tall.png` and 3,328
by the fine route on `dense2.png`:

| page, set | engine vs the class in f32 | the class's bf16 vs its f32 |
| :--- | :--- | :--- |
| `one.png`: main; tap 3 (taps 1 and 2 the same) | 0.996754, 0.999767; 0.923677, 0.997733 | 0.998435, 0.999883; 0.993412, 0.999373 |
| `tall.png`: main; taps 2, 3 (tap 1 the same) | 0.996563, 0.999790; 0.795168, 0.998399; 0.748208, 0.998334 | 0.997250, 0.999808; 0.788080, 0.998344; 0.836339, 0.998598 |
| `dense2.png`: main; taps 1, 2, 3 | 0.747208, 0.998900; 0.994909, 0.999978; 0.769857, 0.999799; 0.636228, 0.999835 | 0.805137, 0.998996; 0.997549, 0.999985; 0.922706, 0.999838; 0.932511, 0.999937 |

A run before this one, with the patch stage's product and its bias rounded one after the other, was further off; the release's convolution rounds their sum
once, and the engine now does. The means above are within 0.0017 of the class's own bf16 run's, most of them a little further from f32 than it; the least
row of tap 3 is further from f32 than the class's on all three pages (on `dense2.png` 0.636 against 0.933).

## (d) Whole releases

Three of the six fit the card, and were run whole at penguin.

**Granite Docling 500M and Cosmos3-Edge**, a greedy reply to an image through `serve` beside the class's (`scripts/gen_ref.py`, `out/served.txt`), each token's scores
beside the class's scores of the same tokens in f32 and in bf16 (`scripts/steps_ref.py`, `scripts/steps_vs.py`, `out/steps.txt`). The prompts have the same
count of tokens as the class's, all four.

| release, picture | prompt | the reply's tokens the same as the class's in f32 | log-probabilities from f32, the engine's; the class's bf16's (mean, largest) |
| :--- | ---: | :--- | :--- |
| Cosmos3-Edge, `shapes.png` | 219 | 105 of 105, the whole reply | 0.0904, 1.0726; 0.0933, 0.8002 |
| Cosmos3-Edge, `photo.jpg` | 699 | 111 of 111, the whole reply | 0.0614, 0.2887; 0.0713, 0.4742 |
| Granite Docling, page 1 of its technical report | 872 | 43 of 200 | 0.0633, 0.5660; 0.0595, 0.2877 |
| Granite Docling, `dense2.png` by the fine route | 3,368 | 22 of 200 | 0.4335, 5.3866; 0.3698, 3.9347 |

- The report's page parts at a coordinate, 145 or 146: 0.031 apart in the class's f32 and equal in its bf16; the engine takes the other.
- `dense2.png` is a page of words drawn at random, and its replies part where the next word is a guess: the class's f32 gives " south" -0.501 and " six" -1.538, its
  bf16 -0.679 and -1.304, the engine -1.057 and -0.869. The class's own f32 and bf16 replies part later, after 279 characters where the engine's parts after
  204: on this page the engine is further from f32 than the class's bf16 is.
- `served.txt` compares the replies' text, from which the server leaves Cosmos3-Edge's `</think>` out: its replies part there in that file and are the same in `steps.txt`.

**Nemotron 3.5 Embed 1B** (`scripts/n35_ref.py`, `scripts/n35_vs.py`, `out/embed.txt`): ten inputs, three texts, three images, three images each beside a text, and two
images in one input. The same count of tokens for each (11 to 1,008), and the least cosine of a vector to the class's in f32 0.999905, where the class's own bf16
has 0.999907 for the same input.

## (e) The families' small random models through `serve`

`scripts/ci_serve_images.sh` on five random models of the engine's own checks, on the RTX 4080 SUPER (`out/ci-serve-images.txt`; CI's GPU job runs the same
on every change of the engine). For each: `towercheck` on a wide and a tall picture; `serve` with an image's tokens in the prompt, two in a message, one
in a later turn, a stream, the three APIs' image parts, a page's route where a request says one, and a file that is no image refused; then
`serve --exact-replies`, which serves text and refuses images in words. All passed.

| small model | the nearest a stage comes to its bound, wide and tall |
| :--- | :--- |
| `docling-vl` | 0.46, 0.42 |
| `cosmos-vl` | 0.34, 0.34; its keys turned by its positions within 4.2e-3 (bound 2e-2; by none 1.37) |
| `inkling2-vl` | 0.29, 0.20 |
| `step5-vl` | 0.37, 0.35 |
| `dots-vl` | 0.71, 0.70 |
| `retrieval-vl` (`scripts/ci_serve_embed.sh`: pictures alone, in a batch, beside a text and as a chat) | 0.66, 0.29 |

## Not shown

- Inkling 2, Step 5 and dots3.note whole with an image: none fits this machine, so no replies on an image prompt from the releases' own text models.
- Step 5's rows against another reader of it: its stages were held to the engine's own CPU reference alone, on one picture.
- Alpamayo 2 and Cosmos3-Nano with images: their towers are the kinds the engine runs, and no release of theirs was run.
- Granite Docling 2B: its tower is described and planned from its config; only the 500M's was run.
- Step 5 against vLLM and SGLang at a longest side of exactly 728 pixels, where the two differ: the engine follows vLLM.
- Video (refused), and a model split across GPUs.
