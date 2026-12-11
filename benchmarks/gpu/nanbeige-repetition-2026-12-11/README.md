# Nanbeige 4.2: the two places of a long repetition, layer by layer (#991; 2026-12-11)

#991: on Nanbeige/Nanbeige4.2-3B (b82e54bd) at penguin, Glyd's next token at two places of the `c-long` completion's repetition (K = 53 and
K = 62 of its made tokens, `../m3-verification-2026-12-10/references`) was 0.5 to 2.4 nats from SGLang and llama.cpp, which agreed with each other.

**No fault of the engine was found, and the places are not a fair test of one. Every layer of Glyd, both passes of the loop, given its own input,
is as close to a float32 run of the release's layers as a bfloat16 run of them is, at every one of the 1,871 rows. The place K = 62 is one where
bfloat16's rounding alone decides the token: bfloat16 runs whose only difference is how each layer's output is rounded (less than a bf16 run's own
difference from float32) give " models" from -3.68 to -0.01 nats, and 13 of 24 make it the likeliest token, as Glyd does (Glyd: -0.26 to -0.33);
at K = 53 they give " GPU" from -1.67 to -0.47 (Glyd: -0.38 to -1.07). The references agree with each other because two of the three are
llama.cpp's, which keeps its activations in float32, and the one bfloat16 run among them, SGLang's, is one draw. Nothing in the engine was
changed.**

## What ran

- glyd-gpu2: one NVIDIA L4 (sm_89, driver 620.70.06), the GPU job's image `nvidia/cuda:13.0.3-devel-ubuntu24.04`.
- Glyd: main at 6bf4b988, built as the GPU job builds it (`scripts/build.sh`, its own target directory), served by `scripts/gsession.sh` as the
  earlier record served it (`serve Nanbeige/Nanbeige4.2-3B:penguin --users 1 --ctx 4096 --no-draft`, `/v1/completions` with the ids as `prompt`,
  one token, five log-probabilities). For the layers, the same build with `scripts/dump.patch`, a few lines that append the residual (slots X and
  D: after the attention's add, and the MLP's output) after each layer of a pass of 64 rows or more to `GLYD_NB991_DUMP`, its last
  `GLYD_NB991_ROWS` rows (8 unsaid): a debugging build only, not on main. `GLYD_ENGINE_PIECES=0` beside it, so that the pass is run layer by layer;
  its answer at K = 62 is the plain build's within 0.03 (" models" -0.276).
- The reference: transformers 5.27.0's own Llama layers (`LlamaDecoderLayer`, `LlamaRotaryEmbedding`, eager attention), torch 2.15.0, run as the
  release's modeling code runs them (read, not run: `num_loops` 2 passes over the 22 layers, the model's final norm after each pass, the next
  pass reading the normed residual, keys and values a pass), in float32 (TF32 off) and in bfloat16 (`scripts/ref.py`). transformers has no class of
  its own for Nanbeige, and no code of the repository was run: its config, tokenizer and safetensors only. The parts of the release's class that
  its config leaves off (n-gram embeddings, hyper-connections, depth attention, q/k norms, the loop split) are off here too.
- The ids: `c-long` of the earlier record (1,809 tokens) and Glyd's first 53 or 62 made tokens (`nanb-c-long-made.json` there): 1,862 and 1,871
  ids, the next token asked at the last.

## 1. The two places

The last row's log-probabilities (`results/ref-top5.txt`, `results/force-glyd-l4.txt`; the 4080 and reference columns are the earlier record's):

| K | transformers float32 | transformers bf16 | Glyd, L4 | Glyd, RTX 4080 SUPER | SGLang bf16 | llama.cpp float32 |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 53 | " GPU" -1.345 | " GPU" -1.171 | " GPU" -1.068 | " GPU" -0.839 | " GPU" -1.249 | " GPU" -1.317 |
| 62 | " section" -0.943, "s" -1.048, " models" -2.485 | " section" -0.903, "s" -1.403, " models" -2.028 | " models" -0.300, " section" -1.925 | " models" -0.330, " section" -1.830 | " section" -0.740, "s" -1.240, " models" -2.740 | " section" -0.923, "s" -1.061, " models" -2.511 |

transformers in float32 agrees with llama.cpp in float32 to 0.03 at both places: the float32 answer is settled. At K = 62 it is itself near a tie
(" section" and "s" 0.1 apart). The question is whether Glyd's distance from it is a fault or bfloat16.

## 2. Layer by layer, every row

Glyd's residual after each of its 44 layers as they run (`results/cmp-all-62.txt`; per row, ||a - float32|| / ||float32||), against transformers'
bfloat16 run's:

- Over the 1,871 rows Glyd's median is below bf16's at every layer: 0.0035 against 0.0042 after the first layer, 0.0122 against 0.0153 after the
  first pass's norm, 0.0128 against 0.0152 after the last layer.
- Rows where Glyd's distance is more than twice bf16's and above 0.03: none in the first ten layers, then 1 to 18 of the 1,871 rows a layer, not
  the same rows from layer to layer (the first at the first pass's layer 11, row 1242, " its"). At the last row (1870) the two are equal through the
  first pass (0.0285 and 0.0284 after its norm) and Glyd's is about twice bf16's in the second (0.1345 and 0.0671 after the last layer;
  `results/cmp-last8-62.txt`). Such rows are where the run is most sensitive: bf16's own largest distances are 0.70 to 1.00 (rows 906, 928).

## 3. Each layer on its own input

Each of Glyd's layers given Glyd's residual before it, all 1,871 rows, its attention and its MLP each against transformers' float32 and bf16
layers on the same input (`scripts/local.py`, `results/local-62.txt`; the attention's output as Glyd's X minus its input, bf16's measured the
same way, its sum rounded as Glyd's is):

- Attention: Glyd's median 0.0030 to 0.0157 by layer, bf16's 0.0038 to 0.0169; MLP: 0.0026 to 0.0046 against 0.0026 to 0.0050.
- No row of any layer of either pass where Glyd's distance is more than three times bf16's and above 0.02.

So the suspects are each held at every position of this prompt, in a prompt's pass: the looped depth (the first pass's final norm in place and the
second pass's own keys and values: the second pass's 22 layers are within bf16 as the first's are), the rotary at positions up to 1,870 (base 7e7,
128 dims, the engine's table), the keys and values read through the 16-token pages, and no sink or window (the release has none). The page size is
fixed in the kernels and was not varied; every row reading every earlier key as transformers does covers what a page boundary could break.

## 4. Where Glyd's lead for " models" comes from

transformers' float32 run started from another run's residual after layer k (all rows) and run to the head (`scripts/hybrid.py`,
`results/hybrid-62.txt`), " models" at K = 62:

| k (layer as run) | 0 | 4 | 8 | 11 | 14 | 17 | 21 (first pass's norm) | 26 | 32 | 38 | 43 (last) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| from Glyd's | -2.949 | -2.087 | -2.051 | -1.107 | -0.254 | -0.178 | -0.216 | -0.281 | -0.258 | -0.271 | -0.271 |
| from transformers bf16's | -2.820 | -2.041 | -2.138 | -2.255 | -2.273 | -2.300 | -2.209 | -2.022 | -2.006 | -2.037 | -2.036 |

What Glyd's run gives " models" is in its residual by the first pass's layer 14, and the second pass only keeps it. It is not one row: from the
float32 residual after layer 14 with only some rows Glyd's (`scripts/rowswap.py`, `results/rowswap-62.txt`), row 1242 alone gives -2.482, the 62
made rows -2.171, prompt rows 0 to 899 -2.326, prompt rows 900 to 1,808 -0.776, all 1,809 prompt rows -0.412. Small differences spread over
nine hundred rows of the document the repetition copies from.

## 5. What bfloat16's rounding alone does here

transformers' bf16 run again, twelve times a size, each layer's output rounded the other way at random (one bf16 step up or down, seeded) on a
quarter of its values (about 0.002 of the residual's size a layer) or on half of them (about 0.0028): both less than the 0.0042 a bf16 run differs
from float32 by after one layer (`scripts/rowswap.py`; `results/rowswap-62.txt` and `results/jitter-53.txt` the quarter, `results/jitter-half.txt`
the half):

| K | token | bf16, plain | twelve seeds, a quarter moved | twelve seeds, half moved | Glyd |
| ---: | :--- | ---: | :--- | :--- | :--- |
| 62 | " models" | -2.028 | -1.619 -2.127 -2.537 -2.670 -2.259 -1.678 -0.097 -3.682 -0.231 -1.661 -0.614 -0.655 | -0.183 -0.171 -0.017 -1.836 -1.571 -3.240 -1.246 -0.807 -0.008 -0.696 -0.940 -0.518 | -0.262 to -0.330 |
| 53 | " GPU" | -1.171 | -1.166 -1.111 -1.199 -1.478 -1.072 -0.819 -1.139 -0.923 -1.536 -1.252 -1.674 -1.264 | -1.504 -1.641 -0.582 -0.470 -1.417 -0.635 -1.040 -0.519 -0.923 -0.988 -1.541 -0.913 | -0.380 to -1.068 |

At K = 62, " models" is the likeliest token in 4 runs of the first twelve and 9 of the second, as it is in Glyd's. Glyd's results at both places are
draws of what bfloat16 arithmetic gives there. Glyd's draws agree with each other more than the seeds do (on two cards, and in a prompt's pass and
step by step at K = 62) because its arithmetic is the same each time (its kernels' order of sums) and the decision is made in the prompt's rows,
which both paths compute alike; at K = 53 its prompt's pass and its steps part by 0.46 (-0.839 and -0.380 on the RTX 4080 SUPER), as two seeds do.

## What it does not say

- Only the prompt's pass was taken apart: the decode step's attention (the parts kernel) was not dumped; its result at K = 62 (-0.262, the earlier
  record) is the prompt's pass's within 0.07.
- Nanbeige 4.3 was not run (nothing changed); nor SGLang or llama.cpp again; nor the release's own Python code (transformers' Llama layers with
  the release's loop stand for it, read from its code).
- A float32 run of Glyd does not exist; the comparison of a whole run with float32 is bounded by what bf16 does, measured above.
- Twenty-four seeds give the spread's extent, not its distribution's tails; the jitter stands for a bf16 engine's other order of sums, which it
  is not.

## Files

- `scripts/`: `build.sh` (the engine in the GPU job's image), `gsession.sh` (one server, the prompts, stopped), `dump.patch` (the debugging dump),
  `ref.py` (the reference in float32 or bf16), `cmp.py` and `cmp_all.py` (Glyd's layers against it, the last 8 rows and every row), `rows.py`
  (named rows), `local.py` (each layer on its own input), `hybrid.py` (float32 from another run's layer), `rowswap.py` (some rows swapped; the bf16
  runs with their rounding jittered). Each Python script runs with `python -I` in a virtual environment of torch, transformers, safetensors and
  tokenizers on the GPU machine (a measuring tool, deleted after), on the snapshot directory the Hub's client fetched (JSON, safetensors and the
  tokenizer: no Python file of the repository).
- `results/`: the outputs named above, and `versions.txt`. The dumps (1 GB) and the reference's tensors (2.3 GB a run) were deleted.
