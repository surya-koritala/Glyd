# GGUF: a tolerance for quantized files, the five block types left, and a second family from a quantized file (#842, from #177)

Three lines of #842, all left of #177 (record of that work: `../../rtx4080s-gguf-quantized-2026-12-06`): logits against llama.cpp within a tolerance
written down; Q2_K, Q3_K, Q4_1, Q5_0 and Q5_1 decoded bit for bit on blocks of released files; a family other than LFM3 run from a quantized file.

**Result. All three ran. (1) A tolerance is proposed, built only from llama.cpp's own spread on each file (its quantized run against its run of the
same file rewritten in F32), and Glyd is within it on LFM3-1.7B's Q4_K_M and Q8_0 files: the likeliest token the same at 272 of 277 and 389 of 391
places, every miss a near tie (llama.cpp's own gap between its choice and Glyd's at most 0.18 nat), and Glyd nearer to llama.cpp's F32 run (mean
0.060 and 0.069 nat) than llama.cpp's quantized run is (0.065 and 0.085). The rule is proposed, not agreed: agreeing it is the owner's call.
(2) Granite 4.2 3B's own GGUF repository has a file of each of the five types; blocks cut from them decode in Glyd to llama.cpp's values bit for
bit (10 cuts, 28 blocks, 1,792 values), now in the engine's fixture: PR #988. No decoder change was needed. (3) Granite 4.2 3B's Q4_K_M and Q8_0
files, run in Glyd and in llama.cpp, hold to the same rule: the likeliest token the same at 156 of 160 places (Q4_K_M) and 205 of 209
(Q8_0), every miss a near tie (llama.cpp's gap at most 0.17 nat), and Glyd again nearer to llama.cpp's F32 run (mean 0.078 and 0.072) than
llama.cpp's quantized run is (0.103 and 0.076).**

Machines: the GPU PC (one NVIDIA GeForce RTX 4080 SUPER, 16 GB) for LFM3, the card the earlier record used; the L4 test machine (AWS g6.2xlarge, one
NVIDIA L4 23,034 MiB, sm_89, 8 vCPU, 30 GiB) for Granite and for the F32 rewrites of the block cuts. Each server ran in a container under the machine's
GPU queue (one turn a file: Glyd, llama.cpp, llama.cpp on the F32 rewrite, one after another). Date: 2026-12-10, 07:25 to 08:40 UTC; the
servers ran 08:10 to 08:14 (PC) and 08:16 to 08:37 (L4).

- Glyd: main at 4d754dad (v0.39.0 and what merged after it), built in the GPU job's image for sm_89 (sha256 of `glyd-engine` f2303671...); the
  same binary on both machines. `glyd-engine serve FILE.gguf:penguin --users 1 --ctx 8192 --no-draft`.
- llama.cpp: its official image `ghcr.io/ggml-org/llama.cpp:full-cuda` (digest sha256:4a4b0472..., build 13151, commit f7c9e791e), the same on
  both machines: `llama-server -m FILE.gguf -ngl 99 -c 8192 -np 1 --jinja --repeat-penalty 1.0`; `llama-quantize --allow-requantize FILE OUT F32`
  for the F32 rewrites, run on the CPU in a container given no GPU. The earlier record's llama.cpp was the CI cache's build 12637.
- Models (both public, no token; sizes and sha256 in `lfm3-1.7b/pull.log` and `pull-l4.log`, each held against the Hub's):
  - `LiquidAI/LFM3-1.7B-GGUF` at cd0c74c5: `LFM3-1.7B-Q4_K_M.gguf`, `LFM3-1.7B-Q8_0.gguf`. The model was released 2026-10-23 (the GGUF
    repository 2026-10-24).
  - `ibm-granite/granite-4.2-3b-GGUF` at c40945d7 (the maker's own GGUF repository, created 2026-08-12; the model was released 2026-08-07):
    `granite-4.2-3b-Q4_K_M.gguf`, `-Q8_0`, `-Q2_K`, `-Q3_K_M`, `-Q4_1`, `-Q5_0`, `-Q5_1`.
- Prompts and requests: the earlier records' (`../../rtx4080s-gguf-quantized-2026-12-06/prompts.jsonl`, byte for byte the Granite record's too):
  four completions and four chats, `temperature: 0`, 64 new tokens, five log-probabilities a place, the chats with the template's thinking off;
  the repetition penalty off in both engines (Glyd now takes a GGUF's sampling defaults, LFM3's `repetition_penalty` 1.1 among them, and a
  request's own values come first: every request sets 1.0). `scripts/ask.sh`, `scripts/ask_llama.sh`, `scripts/compare.sh`, `scripts/stats.sh`
  are the earlier record's, unchanged.

## The proposed tolerance

Proposed, not agreed. The rule was written before any run of this pass; its form follows what the earlier record measured.

For a quantized GGUF file, three runs of the same prompts: **Q**, llama.cpp on the file; **R**, llama.cpp on its own F32 rewrite of the file (the
file's decoded weights computed in floats); **G**, Glyd on the file. **S**, llama.cpp's own spread on the file, is Q against R. Every bound is taken
from S of the same file, machine and prompts; none is a constant chosen for Glyd.

1. G feeds Q's prompt ids on every prompt.
2. G is no farther from R than Q is: the mean and the 99th percentile of the absolute log-probability differences, G against R, are at most Q
   against R's.
3. G against Q: mean and 99th percentile at most twice S's (G within S of R and Q at S from R put G within 2 S of Q).
4. Every place where G's likeliest token is not Q's is a near tie: llama.cpp's log-probability of its own choice less its log-probability of
   Glyd's choice is at most S's 99th percentile. A choice llama.cpp does not list among its five is not a near tie.

The largest difference is reported, not bounded: it falls on tokens far down a row and moves between two runs of one engine (llama.cpp's own
quantized run against its F32 run: 0.58 and 0.85 nat here, 0.60 and 0.88 in the earlier record). Places and differences are counted as
`stats.sh` counts them: every place both runs reached with the same tokens before it, up to and including the first place they make differently,
and a difference for each token both list there. `scripts/rule.py` applies the four bounds (its counts equal `stats.sh`'s, `compare.txt`).

Why this form: the 16-bit file was held to llama.cpp at 0.050 nat (2026-12-05), and a quantized file cannot be held to the same figure, because
llama.cpp computes a quantized tensor's products on 8-bit activations and so moves away from its own float run of the same weights. Bound 2 asks
that Glyd's arithmetic be no worse than llama.cpp's on the file's own weights; bounds 3 and 4 then say what that allows against llama.cpp's
quantized run. The earlier record's figures (2026-12-06) meet bounds 1 to 3, and llama.cpp's margins at its misses there (0.03 to 0.15 nat) are
under bound 4's figure (its gaps to Glyd's choice were not kept).

## LFM3-1.7B against llama.cpp on the same file (RTX 4080 SUPER)

`lfm3-1.7b/rule.txt`, `lfm3-1.7b/compare.txt` (the pairs prompt by prompt). Differences in nats.

| File | A against B | Prompt ids | All made tokens | Likeliest same / places | Mean | Median | 99th pct. | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | S: llama.cpp F32 against llama.cpp | 8/8 | 4/8 | 311/315 | 0.0646 | 0.0444 | 0.3229 | 0.5845 |
| Q4_K_M | Glyd against llama.cpp F32 | 8/8 | 6/8 | 384/386 | 0.0597 | 0.0403 | 0.3200 | 1.0442 |
| Q4_K_M | **Glyd against llama.cpp** | 8/8 | 3/8 | **272/277** | 0.0835 | 0.0574 | 0.3709 | 0.6396 |
| Q8_0 | S: llama.cpp F32 against llama.cpp | 8/8 | 6/8 | 376/378 | 0.0847 | 0.0539 | 0.4323 | 0.8491 |
| Q8_0 | Glyd against llama.cpp F32 | 8/8 | 6/8 | 373/375 | 0.0687 | 0.0423 | 0.4081 | 0.6470 |
| Q8_0 | **Glyd against llama.cpp** | 8/8 | 6/8 | **389/391** | 0.0902 | 0.0635 | 0.4278 | 0.9061 |

| Bound | Q4_K_M | Q8_0 |
| :--- | :--- | :--- |
| 1. prompt ids | 8 of 8: holds | 8 of 8: holds |
| 2. G vs R no farther than Q vs R | mean 0.0597 <= 0.0646, 99th 0.3200 <= 0.3229: holds | mean 0.0687 <= 0.0847, 99th 0.4081 <= 0.4323: holds |
| 3. G vs Q within 2 S | mean 0.0835 <= 0.1293, 99th 0.3709 <= 0.6458: holds | mean 0.0902 <= 0.1695, 99th 0.4278 <= 0.8646: holds |
| 4. misses near ties | 5 of 5, llama.cpp's gaps 0.001 to 0.184 (bound 0.323): holds | 2 of 2, gaps 0.014 and 0.011 (bound 0.432): holds |

- Against the earlier record (same card, Glyd at 44b883ae9 and llama.cpp build 12637): Glyd against llama.cpp's F32 run hardly moved (384/386
  both times, mean 0.0596 then and 0.0597 now; 373/375 both times, mean 0.0687 both). What moved is llama.cpp's quantized run against Glyd:
  293/297 and 376/378 then, 272/277 and 389/391 now; its distance from its own F32 run went from 0.0661 to 0.0646 (Q4_K_M) and from 0.0868 to
  0.0847 (Q8_0).
- Glyd's misses: llama.cpp's gap at them 0.001 to 0.184 nat, Glyd's own gap 0 to 0.25 (Glyd's log-probabilities there move in steps of an eighth
  of a nat: bf16 logits). At five of the seven, llama.cpp's own F32 run parts from its quantized run at the same place and makes Glyd's token
  (`c-short` 49, `c-code` 13, `c-list` 29, `chat-system` 16 on Q4_K_M; `c-code` 50 on Q8_0).

## Granite 4.2 3B from its quantized files (L4)

`granite-4.2-3b/rule.txt`, `granite-4.2-3b/compare.txt`. The architecture key is `granite` (the row added on 2026-12-04, when this release's bf16
GGUF in Glyd was shown to equal its safetensors release token for token). Glyd's start decoded each file to 7.3 GB of bf16 and packed it (112 and
128 s from the container's start to the first answer, on the machine's network disk); llama.cpp's F32 run holds 13,922 MiB of the L4.

| File | A against B | Prompt ids | All made tokens | Likeliest same / places | Mean | Median | 99th pct. | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | S: llama.cpp F32 against llama.cpp | 8/8 | 5/8 | 250/253 | 0.1026 | 0.0572 | 0.6846 | 0.8968 |
| Q4_K_M | Glyd against llama.cpp F32 | 8/8 | 4/8 | 168/172 | 0.0782 | 0.0516 | 0.3881 | 0.8580 |
| Q4_K_M | **Glyd against llama.cpp** | 8/8 | 4/8 | **156/160** | 0.1370 | 0.0805 | 0.8110 | 1.3198 |
| Q8_0 | S: llama.cpp F32 against llama.cpp | 8/8 | 5/8 | 279/282 | 0.0757 | 0.0500 | 0.4317 | 1.1095 |
| Q8_0 | Glyd against llama.cpp F32 | 8/8 | 6/8 | 280/282 | 0.0716 | 0.0486 | 0.3470 | 1.4758 |
| Q8_0 | **Glyd against llama.cpp** | 8/8 | 4/8 | **205/209** | 0.1018 | 0.0690 | 0.5304 | 1.1694 |

| Bound | Q4_K_M | Q8_0 |
| :--- | :--- | :--- |
| 1. prompt ids | 8 of 8: holds | 8 of 8: holds |
| 2. G vs R no farther than Q vs R | mean 0.0782 <= 0.1026, 99th 0.3881 <= 0.6846: holds | mean 0.0716 <= 0.0757, 99th 0.3470 <= 0.4317: holds |
| 3. G vs Q within 2 S | mean 0.1370 <= 0.2053, 99th 0.8110 <= 1.3692: holds | mean 0.1018 <= 0.1514, 99th 0.5304 <= 0.8635: holds |
| 4. misses near ties | 4 of 4, llama.cpp's gaps 0.058 to 0.167 (bound 0.685): holds | 4 of 4, gaps 0.021 to 0.074 (bound 0.432): holds |

- On Q4_K_M llama.cpp's quantized run is farther from its own F32 run than on LFM3 (mean 0.103, 99th percentile 0.68), so the bounds are wider; Glyd
  against the F32 run (0.078, 0.39) is well inside them. The completions part early against llama.cpp on that file (at places 3, 4 and 7), so fewer
  places are compared (160).
- At `c-short` on Q8_0, place 21, llama.cpp on the file is at a near tie (0.021 nat) and its own F32 run prefers the other token by 1.08 nat; Glyd
  prefers that same token by 1.375 and makes the F32 run's 64 tokens. Over both families, of Glyd's 15 misses against llama.cpp on the file, 8 are
  places where llama.cpp's F32 run makes Glyd's token; at the other 7 llama.cpp's two runs agree and Glyd parts from both, at llama.cpp gaps of
  0.014 to 0.184 nat.
- The largest differences (1.32 and 1.17 against llama.cpp, 1.48 against its F32 run) are again on tokens far down a row.

## Q2_K, Q3_K, Q4_1, Q5_0 and Q5_1 on blocks of released files

Searched: the Hub's file lists of the makers' GGUF repositories of releases after 2026-06-10 already on record (LiquidAI/LFM3-1.7B-GGUF: BF16, F16,
NVFP4, Q4_K_M, Q5_K_M, Q6_K, Q8_0, QAD-Q4_0; none of the five) and ibm-granite/granite-4.2-3b-GGUF, which has a file of each: Q2_K, Q3_K_S/M/L,
Q4_0, Q4_1, Q4_K_S/M, Q5_0, Q5_1, Q5_K_S/M, Q6_K, Q8_0 and bf16. Each file's tensor types, read from its header (`scripts/types.py`,
`blocks/types.txt`):

| File | Tensors by type |
| :--- | :--- |
| `granite-4.2-3b-Q2_K.gguf` | Q2_K 161, Q3_K 80, Q4_K 40, Q6_K 1 (`output.weight`), F32 81 |
| `granite-4.2-3b-Q3_K_M.gguf` | Q3_K 161, Q4_K 116, Q5_K 4, Q6_K 1, F32 81 |
| `granite-4.2-3b-Q4_1.gguf` | Q4_1 281, Q6_K 1, F32 81 |
| `granite-4.2-3b-Q5_0.gguf` | Q5_0 281, Q6_K 1, F32 81 |
| `granite-4.2-3b-Q5_1.gguf` | Q5_1 281, Q6_K 1, F32 81 |

Every row of this model divides by 256 (width 2,560), so no K-quant file holds a fallback type. `scripts/blocks.sh`: each file rewritten in F32 by
llama.cpp's `llama-quantize` (`blocks/f32.txt`), then `scripts/cut_blocks.py` (the earlier record's, with the types to cut and the blocks a cut takes
as arguments) took, for the file's own type, blocks from the middle of the first and the last tensor of that type (`token_embd.weight` and
`blk.39.ffn_up.weight`): one block of a 256-value type, four of a 32-value type (`blocks/blocks.txt`). The F32 rewrites were deleted after each cut.

The ten cuts were added to `glyd-engine/tests/fixtures/gguf/quantized-blocks.jsonl` (now 21 cuts, 57,664 bytes) and
`blocks_of_released_files_decode_to_llama_cpps_values` now requires a released block of every type Glyd decodes: PR #988 ("Part of #842"). On the
build machine the six `gguf_quant` tests pass: Glyd's values are llama.cpp's bit for bit on all 1,792 new values. With one value of the Q5_1 cut
changed the test fails, naming the type, file, tensor and value.

## What it does not say

- The tolerance is proposed, not agreed. It is measured on two families, two files each, eight prompts, one card each. It bounds Glyd by
  llama.cpp's own spread on the same file; a file where llama.cpp's quantized run were nearly its float run would make bounds 2 to 4 tight.
- Speed was not measured: Glyd decodes a quantized file to bf16 at load and runs it as a 16-bit model (#840 holds the kernels that would compute
  from the blocks, and the speed against llama.cpp). The start times in `runs.log` are single samples on a busy machine.
- Q5_K_M, Q6_K and Q4_0 files were not run again in this pass (the earlier record ran each once).
- One block of each 256-value cut (the earlier record's cuts took two), to keep the fixture small.
- The IQ types, TQ1_0, TQ2_0, MXFP4 and NVFP4 are still refused by name (#557).
- The PC's card had other work's processes on it during the LFM3 runs (750 to 1,250 MiB at the starts, below the queue's 2 GiB); tokens and
  log-probabilities do not depend on that.

## Files

`lfm3-1.7b/` and `granite-4.2-3b/`: `rule.txt` (the four bounds), `compare.txt` (`scripts/summary_pairs.sh`: the pairs' totals, then prompt by
prompt), `runs.log` (each server's start, memory and end), `serve.txt` (Glyd's start lines), `info-*.json` (`/v1/glyd/info`: `model.gguf_quantized`,
`level.lossless` false), `f32.txt`, `pull.log`. `blocks/`: `blocks.txt`, `types.txt`, `f32.txt`. `pull-l4.log`: the downloads on the L4 machine (the
LFM3 files there were not run: the L4's GPU queue was long and LFM3 moved to the PC). `scripts/`: `pull.sh`, `types.py`, `f32.sh`, `blocks.sh`,
`cut_blocks.py`, `all.sh` (per file: the F32 rewrite, then `file.sh`: the three servers of `session.sh` in one turn of the GPU queue), `ask.sh`,
`ask_llama.sh`, `compare.sh`, `stats.sh`, `summary_pairs.sh`, `rule.py`. Every model file, rewrite and cache was deleted when the runs were done.
