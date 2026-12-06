# The experts' prompt kernel, with the step products' bits, RTX 4080 SUPER (2026-12-06)

Follow-up to `rtx4080s-long-prompts-2026-12-06`, whose design note this builds. Before is main at cb984edc4; after is this change. Both built on
the machine with that record's command and flags; its client, prompts' method and session script. Every figure is the median of five runs, the
before and after of a configuration one after the other, the card with no other process before each session (`runs.txt`).

| Model and level | | 6,000-token prompt: first token, s | prompt, tokens/s | 2,000-token prompt: first token, ms | prompt, tokens/s | 100-token prompt: first token, ms | decode, tokens/s | 16 users: all users' decode, tokens/s | first token p50, ms | p95, ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite Swash 3B, penguin | before | 0.202 | 29710 | 66.6 | 30012 | 13.3 | 352.9 | 2470 | 58.5 | 82.4 |
|  | after | 0.160 | 37463 | 50.6 | 39510 | 13.4 | 353.0 | 2470 | 58.5 | 82.2 |
| | change | -21% | +26% | -24% | +32% | level | level | level | level | level |
| Granite Swash 3B, kestrel | before | 0.171 | 35170 | 54.9 | 36417 | 11.2 | 465.7 | 3634 | 50.0 | 70.0 |
|  | after | 0.145 | 41448 | 45.2 | 44238 | 11.2 | 465.9 | 3633 | 49.8 | 70.5 |
| | change | -15% | +18% | -18% | +21% | level | level | level | level | level |
| Mellum 2.1 12B, kestrel | before | 0.580 | 10344 | 184.3 | 10852 | 25.4 | 265.9 | 1390 | 135.2 | 192.7 |
|  | after | 0.527 | 11395 | 165.8 | 12066 | 25.4 | 265.7 | 1378 | 136.5 | 193.3 |
| | change | -9% | +10% | -10% | +11% | level | level | level (the rounds spread 8%) | level | level |
| Granite 4.2 3B, penguin (dense) | before | 0.568 | 10562 | 167.6 | 11936 | 14.0 | 125.9 | 1562 | 95.3 | 143.1 |
|  | after | 0.568 | 10560 | 167.6 | 11932 | 14.0 | 125.8 | 1562 | 95.1 | 136.5 |
| | change | level | level | level | level | level | level | level | level | level (the first pass's catch: the record before this one) |

Against vLLM's bf16 on the 6,000-token prompt (the speed table's figure, not measured again: 0.115 s): Swash at penguin was 1.75 times later
and is 1.39 times later. The long-prompt record expected about 0.13 s; 0.160 s is what the kernel gives (why: below).

CI's Gemma 4 12B at wren (dense; the bench job's command, CI's cached copy read only; four sessions of each build in alternating order, a
session's figure its median of five, here the median of the four with the smallest and largest; `gemma.tsv`): 4,000-token prompt 3436.6
tokens a second before (3433.7 to 3441.3), 3455.1 after (3440.9 to 3462.1): not slower (0.5% faster, which nothing in this change explains: no
kernel of a dense model was touched); 1,000-token prompt 3588.8 and 3582.0 (the ranges overlap); decode after the 4,000-token prompt 85.67 and
85.68 tokens a second.

## The same bits

`glyd-engine moecheck --kernels` runs each grouped product twice on the same pairs, once by the step products and once by the prompt kernel
(the process told which; a count of the prompt kernel's launches proves which ran), and compares every bf16 value of the output and every fp32
value of a weighted product's rows: at 1, 16, 64, 65, 200, 512 and 2,048 rows, the first experts given 0, 1, 63, 64, 65 and 300 pairs and the
rest an uneven share, the first product with the layer's fused activation and without, the second with its weighted sum and without
(`bits.txt`, the final build):

| | products by both kernels | values compared | differ |
| :--- | ---: | ---: | ---: |
| Small random models of four families (Granite's experts, the Qwen3.5 layout's, Cohere2 MoE's, Mellum's) at penguin, kestrel, linnet and wren, K in one block | 1,568 of 1,568 | 1,592,023,040 | 0 |
| The same as their layers run (the first products of these small layers split K over blocks and keep the step products) | 1,092 of 1,568 | 1,592,023,040 | 0 |
| Granite Swash 3B, penguin, all 28 layers | 784 of 784 | 1,437,284,352 | 0 |
| Granite Swash 3B, kestrel | 784 of 784 | 1,437,284,352 | 0 |
| Mellum 2.1 12B, kestrel, all 28 layers | 784 of 784 | 4,936,759,296 | 0 |

The GPU job runs the first two rows. Nothing was recorded again: `logitscheck --fixtures` 77 held to a reference, 4 pinned, 0 not held;
`kindcheck`, `usercheck --users 4` on the nine cases, `keepcheck --kv-host` (and `--kv12`), the exact-replies step's commands (experts still
refused there) and `moecheck` all pass with the final build (`checks.txt`: 32 commands, each exit 0).

## The kernel

`mma_moe_prompt_body` (gpu/glyd_gpu_kernels.h; the engine's instances in glyd-engine/kernels/fold.cu, its launch in src/fold.rs). A block is
128 pairs of an expert by two row blocks (the gate's and the up's, or two of the second matrix's), 256 threads; a stage is four steps of both
row blocks: every thread copies its part of the inputs' tile into shared memory, each warp decodes one (row block, step), then every warp
multiplies its 64 pairs by half a row block. The order of the step products is kept as the design note said: the stages are cut where a warp's
range of K ends, the ranges taken c, c + half, c + 1, ...; the first range of a pair is summed in one set of registers and the second in
another, the two added as the step kernel's warps add theirs, and that added to a running sum in shared memory (not a workspace on the GPU: no
buffer of the engine grew, so no memory plan moved); the epilogue is the step kernel's own expressions (the IEEE division of SiLU).

Selection (src/fold.rs `moe_prompt_tiles`): from 96 pairs an expert on average for the first product and 64 for the second, on sm_89. The step
products stay for: fewer pairs (a decode step, 16 users of 100-token prompts on Swash: 43 pairs an expert a pass); a layer whose step products
split K over blocks (few experts of few rows: the prompt kernel has no such split); an expert cache's places; every other GPU class, AMD's
build and the 64 KiB mode.

## The crossover (`crossover.txt`)

Milliseconds of one layer's product by each kernel, the experts drawn evenly (`moecheck --kernels --time`), prompt kernel over step products:

| pairs an expert | Swash penguin, first | second | Swash kestrel, first | second | Mellum kestrel, first | second |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 to 48 | 1.62 | 1.08 | 1.81 | 1.03 | 1.78 | 1.24 |
| 64 | 1.06 | 0.77 | 1.23 | 0.78 | 1.34 | 0.96 |
| 80 to 96 | 0.86 | 0.62 | 1.00 | 0.64 | 0.97 to 1.02 | 0.72 to 0.76 |
| 128 | 0.90 | 0.65 | 1.09 | 0.65 | 1.13 | 0.78 |
| 171 to 256 | 1.07 | 0.68 | 1.27 | 0.67 | 1.08 to 1.13 | 0.74 to 0.78 |

With experts drawn evenly the second product is the faster from about 55 pairs an expert, and the first product is no faster at all at
kestrel. A real router's choices are uneven, and there the first product gains too: with the prompt kernel for the second product alone a
2,000-token prompt's first token on Swash at penguin is 59.6 ms, for the first alone 57.6 ms, for both 50.4 ms (66.4 before); at kestrel 49.4,
51.0 and 45.5 ms (55.0 before); on Mellum 168.3, 181.9 and 165.8 ms (184.4 before). So both are taken, the first from 96 pairs. A model whose
router spreads its tokens evenly could find its first product up to a quarter slower at long prompts: no such release was measured.

## Why 0.160 s and not 0.13 s

The design note expected the wrong-order tiled kernel's gain (24 ms a 2,000-token pass on Swash, 39 ms on Mellum) less a few percent. Kept in
order the gain is 16 ms on Swash and 18.5 ms on Mellum. What was measured on the way (one layer's first product of Swash at penguin, 2,048
rows drawn evenly; the step products 0.57 ms):

- With the decode and the weights' loads switched off the kernel still took 0.51 ms of its 0.62: the decode is under a fifth of a product's
  time, not most of it, so decoding a weight once for 128 pairs and not 64 is a small part of what a tiled kernel can give.
- With the inputs' copies switched off as well: the same. What is left is the products themselves and the barriers a stage.
- Three forms took the same time to 5%: four producer and eight consumer warps with named barriers and stages of two steps; eight warps
  that all decode and multiply, stages of two steps in two buffers with one barrier; the same with stages of four steps and two barriers
  (the one kept: the simplest).
- Stages of twelve steps with the running sum in registers too (192 sums a thread; all bits still the same) took 0.95 ms: slower by half.

Options not built: a split of K over blocks in the prompt kernel (for layers of few experts); a tile of 256 pairs by one row block; the
running sum in the weighted product's fp32 rows.

## What is not proven

- One machine, one day. Granite Swash 3B and Mellum 2.1 12B are the releases with experts measured; penguin and kestrel on Swash, kestrel on
  Mellum (linnet and wren on the small random models' bits only, no release's speed).
- Other GPU classes: the kernel compiles for sm_80 and sm_89 (nvcc 13; the compile for sm_86, 90a, 100 and 120 was started and stopped before
  it ended) and is selected on sm_89 alone. AMD: its instances are left out of the HIP build; that build was not compiled here.
- The full lib suite on the Mac was stopped before its end: 1,886 of its 1,912 tests had passed and one had failed,
  `args::tests::every_flag_read_with_has_alone_is_a_switch` (the check's `--kernels`, `--verbose` and `--time` are named for `moecheck` in
  `BY_COMMAND` and the test wants them in `SWITCHES`); not fixed here.
- The GPU job's image step and its serve of small random models were not run (the container used here has no python3); nor `tiercheck`.
- The final build differs from the one the table was measured with in one line of selection (an expert cache's places keep the step products)
  and the kernel's instances for those places removed; the table was not run again with it. The bit checks and `checks.txt` are the final
  build's.
- A `glyd` process of another session was on the card at 16:43 UTC when a first bit check of this work began (not a timing; run again later).
  No run of this record fell in 16:34 to 16:41 UTC.

## Files

`results.tsv` (the table with each figure's smallest and largest), `requests/` (a line a request), `runs.txt` (each session's card, load and
processes before and after), `gemma.tsv`, `crossover.txt`, `bits.txt`, `checks.txt`, `scripts/` (`table.sh`: the sessions' loop; `gpu.sh`: a
check under the GPU lock; the build, the session, the client, the summary, the checks and the Gemma bench are the long-prompt record's
scripts). Builds: sha256 of the binaries, before e2c9f0f68b8b7120..., the table's after 2349d646c6af9218..., the final 621eb442f2759318....
Downloads: the three releases by `glyd-engine pull` into the record's own directory (37.7 GB), deleted with the builds when the record was
done; free on the disk 263 GB before, 213 GB at the least seen. CI's caches were read only.
