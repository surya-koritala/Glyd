# Kimi, MiniMax and Unlimited OCR read images: K3.1-Pro, M3.1-Flash and both Unlimited OCR releases on an RTX 4080 SUPER (2026-12-23)

| release | created | revision | its image tower here |
| :--- | :--- | :--- | :--- |
| `moonshotai/Kimi-K3.1-Pro` | 2026-11-02 | `c51ef0766d2cef8b78c972f97710245f9866c939` | the picture's own size, its size in pixels written before its tokens; Kimi-K3's is the same |
| `MiniMaxAI/MiniMax-M3.1-Flash` | 2026-10-17 | `ce7f4df87d2e05262f5775f373dac4772f134041` | the picture within 451,584 pixels, turned by three axes |
| `baidu/Unlimited-OCR` | 2026-06-22 | `17613a82366d5139300f00cf8984aef90dbfe57f` | crops of 640 pixels (32 at most) and an overview of 1,024 through two encoders in a row, SAM's and CLIP's |
| `baidu/Unlimited-OCR-2` | 2026-10-26 | `cb16b920ec2249c4b280f3aa67942e00b5099122` | the same (16 crops at most); its prompt's images are pages, each behind its marker |

Before this change the engine ran these releases' text models alone and left the towers' tensors by name.

**Result.** An image is made as each release's processor makes it, value for value. Every stage of the four towers is within its bound of the CPU reference
with the release's own weights, and the rows for the text are about as near the release's class in f32 as its own bf16 is. Both Unlimited OCR releases read
pages whole: of 2,880 tokens in nine greedy replies, 2,856 are the f32 reference's own choice (its bf16: 2,860). Kimi's and MiniMax's text models were not run
with an image. What is not shown is at the end.

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, sm_89, driver 595.112.07), in `nvidia/cuda:13.0.3-devel-ubuntu24.04`; transformers 5.23.0,
torch 2.13.0 and vLLM's image and attention functions on the CPU for the references. No code of a release's repository was run. Nothing here is a timing.

## (a) Preprocessing against the releases' processors

`glyd-engine towercheck DIR IMAGE --patches=1 --out D` (no GPU) beside the reference at the release's own settings: values the same as the processor's
rounded to bf16, of all of them (`out/*-pixels.txt`).

| release | pictures | values |
| :--- | :--- | :--- |
| Kimi-K3.1-Pro | six: 500 x 375, 300 x 900, 1024 x 683, 1500 x 1125, 500 x 500, a transparent one of 431 x 287 | 413,952 to 5,207,328 a picture, all |
| MiniMax-M3.1-Flash | the same six | 705,600 to 2,591,904 a picture, all |
| Unlimited OCR, both releases | eight: the first five, and three pages (1224 x 1584, two of 1700 x 2200) | 3,145,728 to 17,891,328 a picture, all |

## (b) The releases' towers, stage by stage

`scripts/towerdir.py` fetched Kimi's and MiniMax's config, settings and tokenizer and the tower's tensors by their byte ranges, with a one-value stand-in
for every other tensor (no check reads one); Unlimited OCR is whole. `glyd-engine towercheck` (`out/towercheck.txt`): each stage on the GPU against the CPU
reference on the engine's own input.

| release, picture | tokens | the nearest a stage comes to its bound | the whole tower against the reference in bf16; in f32 |
| :--- | ---: | :--- | :--- |
| Kimi-K3.1-Pro, `shapes.png` | 252 | 0.32 (layer 0, 6.369e-3) | 1.936e-1; 2.037e-1 (the reference's own noise 1.312e-1) |
| Kimi-K3.1-Pro, `one.png` | 324 | 0.32 (the projector, 3.165e-3) | 5.696e-2; 8.993e-2 (the reference's own noise 8.448e-2) |
| MiniMax-M3.1-Flash, `shapes.png` | 234 | 0.38 (the patch stage, 3.759e-3) | 2.976e-2; 3.760e-2 (the reference's own noise 6.749e-2) |
| MiniMax-M3.1-Flash, `one.png` | 324 | 0.43 (layer 0, 8.511e-3) | 9.296e-2; 1.054e-1 (the reference's own noise 1.514e-1) |
| Unlimited OCR, `one.png` | 273 | 0.53 (the first tower's layer 5, 1.064e-2) | 6.933e-2; 7.156e-2 (the reference's own noise 4.070e-2) |
| Unlimited OCR, `letter.png` | 1,513 | 0.40 (the first tower's layer 0, 7.937e-3) | 4.459e-2; 3.614e-2 (the reference's own noise 4.450e-2) |
| Unlimited OCR 2, `one.png` | 273 | 0.53 (the first tower's layer 5, 1.064e-2) | 6.933e-2; 7.156e-2 (the reference's own noise 4.070e-2) |
| Unlimited OCR 2, `tall.png` | 603 | 0.47 (the first tower's layer 6, 9.346e-3) | 1.496e-1; 1.727e-1 (the reference's own noise 1.727e-1) |

The two Unlimited OCR releases' towers hold the same weights: 476 tensors, byte for byte. So their figures on one picture are the same.

## (c) The rows against the release's class

The class built from the release's config with the release's weights, on the CPU in bf16 and in f32 (`scripts/*_ref.py`); the cosine of the rows for the
text, least and mean (`out/*-rows.txt`):

| release, picture | engine vs the class in f32 | the class's bf16 vs its f32 (its own floor) | engine vs the class in bf16 |
| :--- | :--- | :--- | :--- |
| Kimi-K3.1-Pro, `shapes.png` | 0.969856, 0.999346 | 0.978893, 0.999415 | 0.985189, 0.999645 |
| Kimi-K3.1-Pro, `one.png` | 0.978113, 0.999078 | 0.983132, 0.998935 | 0.993660, 0.999572 |
| MiniMax-M3.1-Flash, `shapes.png` | 0.782965, 0.995547 | 0.883104, 0.996418 | 0.949346, 0.998229 |
| MiniMax-M3.1-Flash, `one.png` | 0.552742, 0.995159 | 0.491807, 0.993395 | 0.628320, 0.996393 |
| Unlimited OCR, `one.png` | 0.983922, 0.999746 | 0.998156, 0.999867 | 0.988855, 0.999773 |
| Unlimited OCR, `letter.png` | 0.978542, 0.999784 | 0.898289, 0.999615 | 0.926695, 0.999673 |
| Unlimited OCR 2, `one.png` | 0.983922, 0.999746 | 0.998156, 0.999867 | 0.988855, 0.999773 |
| Unlimited OCR 2, `tall.png` | 0.753836, 0.998735 | 0.785952, 0.998713 | 0.954985, 0.999324 |

transformers has a class for Unlimited OCR's first release alone. For the second it is that class (the same towers and layers), each attention of its text model
vLLM's own functions of the release's sparse attention (`scripts/uocr_ref.py`).

## (d) Unlimited OCR whole

Both releases at penguin, 3.7 GiB of weights on the card, served with 32,768 tokens of context. `scripts/say.py` asks `serve` for a greedy reply with the asks
their cards give (`out/unlimited-ocr-served.txt`), and `scripts/uocr_ref.py` reads each prompt and reply back in one pass, in f32 and in bf16: at each token of the reply,
whether it is the reference's own choice after the same text, and how far the five likeliest tokens' log-probabilities are (`out/unlimited-ocr-scores.txt`).
`letter.png` is the report's first page enlarged to 1700 x 2200, `dense2.png` a page of words drawn at random.

| release, ask, images | prompt | the reply's tokens that are the f32 reference's choice; its bf16's that are | log-probabilities from f32, the engine's; the reference's bf16's (mean, largest) |
| :--- | ---: | :--- | :--- |
| 1, "document parsing.", the report's page | 1,517 | 397 of 400; 398 | 0.1197, 2.2471; 0.1272, 2.2471 |
| 1, the same, `letter.png` | 1,517 | 397 of 400; 399 | 0.1231, 5.3120; 0.1202, 1.5630 |
| 1, the same, `shapes.png` | 277 | 61 of 64; 59 | 0.2116, 1.2302; 0.1339, 0.9885 |
| 1, "Multi page parsing.", both pages | 551 | 397 of 400; 398 | 0.1644, 4.4799; 0.1523, 3.7299 |
| 2, "document parsing.", the report's page | 1,518 | 397 of 400; 397 | 0.1175, 2.3820; 0.1148, 3.2126 |
| 2, the same, `letter.png` | 1,518 | 397 of 400; 397 | 0.1934, 5.3233; 0.2122, 8.5077 |
| 2, the same, `shapes.png` | 278 | 16 of 16; 16 | 0.1035, 1.3896; 0.0489, 0.2511 |
| 2, "Multi page parsing.", both pages | 3,033 | 399 of 400; 398 | 0.1093, 2.5664; 0.1097, 4.9703 |
| 2, the same, `letter.png` and `dense2.png` | 3,033 | 395 of 400; 398 | 0.1136, 2.8337; 0.1079, 2.7712 |

Where the engine's token is another, it and the next likeliest are a tie in the engine's own bf16 scores in 19 of the 24 places. The second release reads `letter.png` wrongly, as another paper's first
page: the reference makes the same choices, so this is the release's own reply.

## (e) The families' small random models through `serve`

`scripts/ci_serve_images.sh` on four random models of the engine's own checks, on the RTX 4080 SUPER (`out/ci-serve-images.txt`; CI's GPU job runs the same
on every change of the engine): `towercheck` on a wide and a tall picture, and `serve` with an image's tokens in the prompt, two in a message, one in a
later turn, a stream and the three APIs' image parts. All passed.

| small model | the nearest a stage comes to its bound, wide and tall |
| :--- | :--- |
| `kimi-vl` | 0.37, 0.45 |
| `minimax-vl` | 0.56, 0.45 |
| `unlimited-vl` | 0.47, 0.47 |
| `unlimited2-vl` | 0.48, 0.36 |

### A nearly empty page

`sparse-page.png` holds a title and three lines of text on a white page of 1200 x 1200. Asked `document parsing.`, the second release writes the title and then
blocks with a place and no text, over and over: 199 of the reply's first 200 tokens are the f32 reference's own choice (its bf16's: 198), the other a tie, so this is the
release's own reply. Asked `Multi page parsing.`, it reads the page whole: 77 of 78, the other a tie (`out/unlimited-ocr-2-sparse-page.txt`; run with v0.43.0's program).

## Not shown

- Kimi-K3.1-Pro and MiniMax-M3.1-Flash whole with an image: neither fits this machine, so no replies on an image prompt from the releases' text models.
- Kimi-K3: its tower is described from its header and is K3.1's.
- Unlimited OCR's `no_repeat_ngram_size`, which its readers apply on request: the engine has no such setting.
- Video (refused), and a model split across GPUs.
