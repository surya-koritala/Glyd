# tencent/Hy4 reads images: its vision tower and merger on the RTX 4080 SUPER (2026-12-16)

The release: `tencent/Hy4` (Hugging Face repository created 2026-10-29, revision d5189e50), 245 safetensors files, 1.4 TiB in bf16. Its vision tower
and merger are 649 tensors under `vit.` (about 2.5 GB), spread over 8 of the shards. Before this change the engine ran its text model alone and left
the tower by name.

**Result. The release's tower and merger, run alone on their own weights on the RTX 4080 SUPER: `towercheck` passes on three pictures, every stage of
the 40 layers and the merger within its bound (the nearest at 0.68 of it). Beside transformers' HunYuan-VL classes on the CPU (with the two parts
Hy4's module changes, see (b)), the pixel tensor is the processor's to the bit and the engine's rows are about as near the class run in f32 as the
class run in bf16 is (mean cosine a row 0.9935 and 0.9905, where the class's bf16 is at 0.9943 and 0.9924). The family's small random model of the
layout, with a tower of this kind beside its latent attention on four streams, answers images through `serve` on the OpenAI, Anthropic and Ollama
APIs. The whole release was not run with an image: its text model needs a cluster.**

Machine: the RTX 4080 SUPER (16 GB, sm_89), the engine built in CI's image as CI's GPU job builds it, every GPU run through the machine's queue.
The class runs used transformers 5.18.0, torch 2.13.0 and torchvision 0.28.0 on the same machine's CPU. Nothing here is a timing.

## What the release's readers do with the tower

The release's config carries `rope_2d_theta` and `rope_2d_percent` but no `use_2d_rope`, which transformers' class, vLLM and SGLang all read as off:
the tower has no rotary. Its positions are a learned table of 128 x 128 rows (after a first row the class drops), resized to the image's grid by
`interpolate` with `scale_factor` (size + 0.1) / 128, bilinear, corners not aligned (a grid of the table's own size is the table: torch copies).

| part | the release |
| :--- | :--- |
| patches | 16 x 16 pixels, one frame, a channel after a channel; the image resized whole (bicubic, whatever the file's `resample` says, as the processor does) so each side is a whole number of blocks of 2 x 2 patches, between 4,096 and the engine's top of pixels |
| patch stage (new) | a product of 768 to 1,536 with a bias, plus the resized table (`PatchEmbed::BiasTable`); no norm after it |
| 40 layers | the plain vision transformer's layer (LayerNorms, products with biases, an MLP of 6,144 with the GELU), 16 heads of 96 over the whole image, no rotary (`TowerMixer::Windowed` at theta 0) |
| merger (new) | an RMS norm with a weight, each block of 2 x 2 patches as one row of their channels interleaved (the 2 x 2 convolution read as a product), a product with a bias into 6,144, the GELU, a product with a bias (the 1 x 1 convolution), and the learned line-end row after each row of blocks (`kinds::Merger`) |
| splice | the template's start, pad and end tokens, the pad made as many as the image's rows of blocks x (columns + 1); M-RoPE positions (p, p + row, p + column) over that grid, the text after from p + the larger of rows and columns + 1 (`ImagePositions::Rows`) |
| text | the latent attention's rotary, and its indexer's, turned by the M-RoPE positions (the release's interleaved sections 12, 10, 10): kernels/mla.cu `mla_rope` takes the rows' positions |

## (a) The release's tower, stage by stage (RTX 4080 SUPER)

`scripts/towerdir.py` made the directory: the release's config, processor settings and tokenizer, the tower's tensors read by range from the 8 shards
that hold them (13 requests) into one file, and a one-value stand-in for each other tensor, which no check reads. `glyd-engine towercheck DIR
wide.png tall.png large.png --out D` (`out/towercheck.txt`; the pictures are `tests/clients/image_check.py make`'s).

| picture | patches | tokens | the nearest stage to its bound |
| :--- | ---: | ---: | :--- |
| `wide.png`, 320 x 230 | 14 x 20 | 77 | 0.68 (layer 0, within twice the reference's own noise there) |
| `tall.png`, 150 x 420 | 26 x 10 | 78 | 0.64 (layer 0) |
| `large.png`, 720 x 400 | 24 x 44 | 276 | 0.34 (layer 0) |

The patch product and its bias are rounded once from the f32 sums, as the release's convolution is (a first run that rounded the product before
adding the bias came to 0.81 of the patch stage's bound on the release, and past it on the small random model).

## (b) Against transformers' classes (CPU)

transformers 5.18.0 has HunYuan-VL's tower but not Hy4's module (added after it). `scripts/rows_ref.py` runs the release's tower by
`HunYuanVLVisionTransformer` with the two parts Hy4's module changes made in the script as that module states them: the table's resize by `scale_factor`
(size + 0.1) / edge, and Hy4's merger (no MLP after the convolutions, no begin, end or separator rows). The pixels are Qwen2-VL's processor's with Hy4's
settings (the same resize arithmetic and bicubic resize, the same pixels a patch), set beside the engine's in the blocks' order (`out/rows.txt`).

| picture | patches the same bits | rows, mean cosine to the class in f32: the engine | the class in bf16 | the least row: the engine | the class in bf16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `wide.png` | 215,040 of 215,040 | 0.9935 | 0.9943 | 0.894 | 0.903 |
| `tall.png` | 199,680 of 199,680 | 0.9905 | 0.9924 | 0.605 | 0.730 |

The engine's rows to the class's own bf16: mean cosine 0.9992 and 0.9991. On `tall.png` the engine's least row (0.605) is further from the class in
f32 than the class's own bf16 run's least row (0.730); the mean is within 0.002 of it.

## (c) The small random model (RTX 4080 SUPER)

`logitsmodel hy4-vl DIR --servable` (Hy4's first release's small text model under the wrapper's `text_config` with the release's M-RoPE, and a tower
of two layers 384 wide), then `scripts/ci_serve_images.sh`'s checks for it (`out/ci-serve-images.txt`): `towercheck` on two pictures (PASS), then
`serve` and `tests/clients/image_check.py`: an image's tokens in the prompt as the processor's arithmetic says with a line end a row (77, 78, 77,
276), the same request twice, a large image, two images, an image in a later turn, a stream, the Anthropic image block and Ollama's `images`, bytes
that are no image refused; `serve --exact-replies` with the towers off. Every check passes (24).

## Not shown

- The whole release with an image (its text model is 1.4 TiB): no outside engine was compared on an image prompt, and no greedy tokens.
- Levels other than penguin with an image; video (the processor's frames); the template's "Picture N: " label before an image, which the server's
  place for an image does not write (the release's template writes it where it renders the image item itself).
