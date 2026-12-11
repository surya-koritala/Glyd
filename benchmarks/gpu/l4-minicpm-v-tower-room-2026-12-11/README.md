# MiniCPM-V 4.7's tower of slices: the plan's room for an image against an image's peak, L4 (2026-12-11)

Since #1032 a plan keeps room on the GPU for a vision tower while it reads an image (`sizing::tower_room`): for a tower of slices, the
memory `tower::Stages::bytes` gives at the most pixels the processor's reading takes, a thumbnail and nine slices at twice the area a crop
is fitted to, (9 + 1) x 2 x 448 x 448 = 4,014,080 pixels, 20,480 patches of 14 x 14. That lowered the plans of MiniCPM-V 4.7: the 35B-A3B
at wren on an RTX 4090 went from 32,768 tokens to 13,722. Qwen4's room was measured against an image (163.3 MB reserved, 154.9 MB over
rest at the peak); this tower's was not. Here it is.

**Result. The room is right: it is what the engine takes for the largest image it reads, to within 1 MiB. MiniCPM-V-4.7-1B's room is
1,082,232,320 bytes; the largest image the engine takes (one 35,826 x 1 pixels: a crop of 56 x 71,680, the bound exactly) took
1,081,183,904 bytes over the bytes at rest. A 4:3 picture cut in 2 x 2 slices took 423.4 MB (39% of the room), the most patches nine
slices make of an ordinary picture 637.8 MB (59%). No plan changes: the RTX 4090's wren plan of the 35B-A3B stays at 13,722 tokens.**

The room is also the executor's own: `Images::open` (src/dynamic/images.rs) sets `reserve` to `Stages::bytes` at the processor's bound
(`Prep::load_slices`, the same 4,014,080 pixels), and the pools are made of what the GPU has free less that reserve (src/dynamic/rows.rs
`page`), so a plan that left it out would be refused at its load where the GPU is full ("the plan holds more than the GPU"). An image
whose crops are more pixels than the bound is refused in words (src/vision.rs `image_slices`).

## Machine and release

One NVIDIA L4 (23,034 MiB; 21.9 GiB free), 16 cores, 60.5 GiB of RAM; the engine of main at `aa86e93d1` (`glyd-engine 0.40.0`), built
for sm_89 in CI's image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`, release profile). Every run took the machine's GPU lock with no other
process on the card (`out/measure*.txt` say the card's memory at the start).

The release: `openbmb/MiniCPM-V-4.7-1B` (Hugging Face repository created 2026-10-06), commit `ad9bf379feb71204c888b22923d63322452407f9`, at
penguin (lossless). It is the 4.7 release that fits the L4 whole. Its tower is the 35B-A3B's: the same SigLIP of 27 layers 1,152 wide
with the window merge after layer 7, the same slicing (`max_slice_nums` 9, `scale_resolution` 448); only the merger's output differs
(1,024 wide here, 2,048 there), which no step's buffer is set by, so the plan's room is 1,082,232,320 bytes for both (`sizing::tower_room`
of each release's recorded headers).

## What was run

`scripts/measure.sh` (under the GPU lock): `glyd-engine fit MODEL:penguin` on this machine, then `glyd-engine serve MODEL:penguin --yes`
with its plan (4 users of 32,768 tokens), `/v1/glyd/info`'s `memory` at rest, then each image as one chat request (`scripts/ask.py`: the
image as a `data:` URL and "Describe this picture in one sentence.", temperature 0, 48 tokens) and the memory read after it. `peak_bytes`
is the most the engine has held since it started and is never reset, so the images went from the fewest patches to the most; the last
image ran in a server of its own. The pictures are made by `scripts/make_png.py` (a gradient, a red disc, a blue square, a green bar);
`scripts/slices.py` is the slicing's arithmetic (`out/slices.txt`), whose patches are the engine's to the patch on all four
(`out/serve*.txt`).

## The plan beside what the GPU held

The plan on this machine (`out/fit-l4.json`, `fit --users 4`): 1,486,952,530 bytes of weights, 2,080,505,856 of keys and values,
4,673,719,808 for the engine's work, of which the tower's room is 1,082,232,320; 9,046,484,562 bytes in all of 23,511,367,680 free.

At rest (`/v1/glyd/info`): 3,502,748,963 bytes held by the engine (weights 1,361,070,087, keys and values 1,611,595,776, states
78,151,680, scratch 451,931,420); nvidia-smi 3,704 MiB, the same after every image (an image's buffers are given back when it is read).

| image | slices | patches | image tokens (prompt) | the tower | `peak_bytes` | over the bytes at rest | `Stages::bytes` at its patches | of the plan's room |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 x 768 (a 4:3 picture) | 2 x 2 | 5,040 | 315 (349) | 172 ms | 3,926,194,371 | 423,445,408 | 455,491,840 | 39.1% |
| 1265 x 1112: the most patches 3 x 3 slices make of an ordinary picture | 3 x 3 | 11,520 | 720 (765) | 228 ms | 4,140,519,363 | 637,770,400 | 718,528,000 | 58.9% |
| 30000 x 15 (a strip) | 1 x 4 | 17,168 | 1,073 (1,106) | 348 ms | 4,361,418,435 | 858,669,472 | 947,791,616 | 79.3% |
| 35826 x 1: the bound, one crop of 56 x 71,680 | none | 20,480 | 1,280 (1,305) | 756 ms | 4,583,932,867 | 1,081,183,904 | 1,082,232,320 | 99.9% |

The plan's room, 1,082,232,320 bytes, is the last row's `Stages::bytes`: the image at the bound took it less 1,048,416 bytes (the bound
adds 1 MiB of its own). Below the bound an image takes 89% to 93% of `Stages::bytes` at its own patches: the bound counts the attention's
buffers for every patch of the image (3 x 16 heads x 80 x 2 bytes a patch), the executor makes them for its largest crop. Each answer
describes the picture it was sent (`out/measure*.txt`; the 4:3 one: "A red circle and a blue square sit on a light green background
above a green horizontal bar.").

Of the shapes: at nine slices, a picture 100 to 2,000 pixels tall and up to twice as wide makes at most 11,520 patches (the second row);
a picture of nine slices in a row (39,999 x 36) makes 16,800; one pixel tall, the thumbnail alone reaches the bound (`out/slices.txt`).

## The plan this leaves

`glyd-engine fit openbmb/MiniCPM-V-4.7-35B-A3B:wren --machine rtx4090` (from the release's headers on the Hub; `out/fit-35b-a3b-wren-rtx4090.*`):
wren, 13,722 tokens, 21,120,913,574 bytes of weights, 345,415,680 of keys and values, 2,424,409,600 for the engine's work (the one-GPU
lossy route's 1,342,177,280 and the tower's room), 24,696,045,222 bytes of the card's 24,696,061,952 free. Unchanged.

What would give the context back is a smaller bound on the images the engine takes (the processor of the release takes every shape; a
bound at, say, twice the area of nine ordinary slices would refuse strips like the last two rows), or a tower that reads a strip's crops
in parts. Neither is a measurement question, and neither is done here.

## Not shown

- The 35B-A3B on a GPU (70.4 GB of files; its tower and its room are the 1B's, above) and the RTX 4090 itself.
- Granite Vision's tower of tiles (counted by the same rule, its own bound: not measured against an image).
- The engine's work beside the room: the plan holds 3,591,487,488 bytes of it on this route, where the engine's scratch at rest was
  451,931,420 bytes; prompts as long as the context were not sent.
- More than one image a request, or images of several users at once.

## Files

`scripts/` (the measurement, the request, the pictures, the slicing's arithmetic), `out/measure.txt` and `out/measure-line.txt` (the
runs: the memory at rest and after each image, the answers), `out/serve.txt` and `out/serve-line.txt` (the servers' lines: the plan, each
image's patches and the tower's time), `out/fit-l4.*` (the plan on this machine), `out/fit-35b-a3b-wren-rtx4090.*`, `out/slices.txt`.
