# Quantized GGUF files: LFM3-1.7B's Q4_K_M, Q8_0, Q5_K_M, Q6_K and Q4_0 files in Glyd and in llama.cpp, RTX 4080 SUPER (2026-12-06)

Issue #177. Glyd now reads a quantized GGUF file: each quantized tensor is decoded to the values llama.cpp computes from its blocks and held as
bf16 (rounded to the nearest); the model then loads and runs as a 16-bit one does. Nothing runs from the quantized blocks on the GPU.

**What was found.** Every file loads and answers through `serve`. Blocks cut from the files decode to llama.cpp's own values bit for bit. On the
same file, same prompt ids, greedy, repetition penalty off, Glyd's likeliest token is llama.cpp's at 293 of 297 places (Q4_K_M) and 376 of 378
(Q8_0), every miss a near tie; the largest difference of a log-probability is 0.78 and 0.83 nat, the mean 0.087 and 0.090. That is farther
than the 16-bit file's comparison of 2026-12-05 (403 of 404, largest 0.36, mean 0.050), and the reason is on llama.cpp's side: it computes a
quantized tensor's products on 8-bit activations. Against llama.cpp computing the same decoded weights in floats (its own F32 rewrite of each
file) Glyd is at 384 of 386 and 373 of 375, mean 0.060 and 0.069; llama.cpp on the quantized file is as far from that run of itself (300 of
303 and 372 of 375, mean 0.066 and 0.087) as Glyd is.

## What ran

- GPU: one NVIDIA GeForce RTX 4080 SUPER (16 GB), under the machine's GPU lock, no other job on the card.
- Glyd: the branch's engine at `origin/main` 44b883ae9 plus this change, built in the GPU job's image (`scripts/build.sh`);
  `serve FILE.gguf:penguin --users 1 --ctx 8192 --no-draft`.
- llama.cpp with CUDA, as built in the CI cache: `llama-server -m FILE.gguf -ngl 99 -c 8192 -np 1 --jinja --repeat-penalty 1.0`.
- Files (`pull.log`: sizes and SHA-256), of `LiquidAI/LFM3-1.7B-GGUF` (the model was released 2026-10-23), public, no token:

| File | Bytes | Quantized tensors, as Glyd lists them |
| :--- | ---: | :--- |
| `LFM3-1.7B-Q4_K_M.gguf` | 1,099,627,808 | Q4_K (136), Q6_K (18) |
| `LFM3-1.7B-Q8_0.gguf` | 1,846,238,496 | Q8_0 (154) |
| `LFM3-1.7B-Q5_K_M.gguf` | 1,258,663,200 | Q5_K (136), Q6_K (18) |
| `LFM3-1.7B-Q6_K.gguf` | 1,427,638,304 | Q6_K (154) |
| `LFM3-1.7B-QAD-Q4_0.gguf` | 1,049,615,680 | Q4_0 (153), Q6_K (1: the token embedding) |

  The other tensors of each file (norms and other vectors) are F32 and are kept as they are.
- Prompts and requests: the earlier record's (`prompts.jsonl`, `scripts/ask.sh`, `scripts/ask_llama.sh`): four completions and four chats,
  `temperature: 0`, 64 new tokens, five log-probabilities a place, the chats with the template's thinking off. The file's own repetition
  penalty is 1.1; it is turned off in both engines (`repetition_penalty: 1.0` for Glyd; `--repeat-penalty 1.0` and `repeat_penalty: 1.0` for
  llama.cpp).
- Compared (`scripts/compare.sh`, `scripts/stats.sh`; `compare.txt`): the prompt's ids; the made tokens; and at every place both runs reached
  with the same tokens before it, the likeliest token and the log-probabilities of the tokens both list.

## The decoded values are llama.cpp's

`scripts/f32.sh` has llama.cpp's own `llama-quantize --allow-requantize FILE F32` rewrite each file with every tensor in F32: its dequantization
of every block (`f32.txt`). `scripts/cut_blocks.py` cuts, for each quantized type of each file, blocks from the middle of the first and the last
tensor of that type, with the F32 file's values at the same places. They are the engine's fixture
`glyd-engine/tests/fixtures/gguf/quantized-blocks.jsonl` (11 cuts: Q4_K, Q5_K, Q6_K, Q8_0, Q4_0; 4,096 values), and the test
`blocks_of_released_files_decode_to_llama_cpps_values` holds Glyd's decoder to them: the same bits. Q4_1, Q5_0, Q5_1, Q2_K and Q3_K are in no
file here: they are held to their format's definition on made blocks alone.

## Glyd against llama.cpp

Over all eight prompts (`compare.txt`; differences are absolute, in nats):

| llama.cpp on | Glyd on | Prompt ids the same | All tokens the same | Likeliest the same / places | Mean | Median | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | Q4_K_M | 8/8 | 4/8 | 293/297 | 0.0872 | 0.0596 | 0.4109 | 0.7844 |
| Q8_0 | Q8_0 | 8/8 | 6/8 | 376/378 | 0.0895 | 0.0622 | 0.4451 | 0.8288 |
| Q5_K_M | Q5_K_M | 8/8 | 5/8 | 243/246 | 0.1152 | 0.0768 | 0.5838 | 1.3202 |
| Q6_K | Q6_K | 8/8 | 6/8 | 369/371 | 0.0963 | 0.0616 | 0.4860 | 0.9980 |
| QAD-Q4_0 | QAD-Q4_0 | 8/8 | 3/8 | 199/204 | 0.1004 | 0.0654 | 0.4927 | 0.8574 |
| its F32 rewrite of Q4_K_M | Q4_K_M | 8/8 | 6/8 | 384/386 | 0.0596 | 0.0399 | 0.3195 | 1.0445 |
| its F32 rewrite of Q8_0 | Q8_0 | 8/8 | 6/8 | 373/375 | 0.0687 | 0.0426 | 0.4087 | 0.6477 |
| its F32 rewrite of Q4_K_M | llama.cpp on Q4_K_M | 8/8 | 5/8 | 300/303 | 0.0661 | 0.0437 | 0.3435 | 0.6024 |
| its F32 rewrite of Q8_0 | llama.cpp on Q8_0 | 8/8 | 5/8 | 372/375 | 0.0868 | 0.0562 | 0.4502 | 0.8804 |

- Places are counted up to the first token the two runs make differently, so a run that parts early has fewer.
- Every place where the likeliest token differs is a near tie: on the same file llama.cpp's margin between its two likeliest is 0.01 to 0.30 nat
  there and Glyd's 0, 0.125 or 0.375 (`compare.txt`, the columns at the first differing place; Glyd's rows move in steps of an eighth of a nat
  at these places).
- The largest differences are of tokens far down the row: the 1.04 nat of the third-last line is at a place where the likeliest token has
  probability 0.99999 in both and the token in question a log-probability of -11.8 in llama.cpp and -10.75 in Glyd.
- The last four lines separate the two causes. llama.cpp on its F32 rewrite computes the file's decoded weights in floats; Glyd computes the same
  weights rounded to bf16. Glyd is then nearer (mean 0.060 and 0.069) than against the quantized file (0.087 and 0.090), and llama.cpp's
  quantized run is as far from its own float run as Glyd's is. The 16-bit file's comparison (403 of 404, mean 0.050, largest 0.36) is not
  reached on either: what is left over it was not looked into (the rounding of the decoded values to bf16 is one candidate).
- The Q5_K_M, Q6_K and Q4_0 files were run once each as the two above were, for the types those two do not hold; they were not compared with
  an F32 rewrite's run.

## What `fit`, the run and the server say

- `fit.txt`: `fit` of the Q4_K_M and the Q8_0 file, and of the directory of the five (`/w/gguf` takes the Q8_0 file, the nearest to the release;
  `/w/gguf:Q5_K_M` the one named). Each says first what the file holds and that the model is as lossy as the file; the plan is the 16-bit
  model's (penguin, 2.2 GiB of weights on the GPU, where the Q4_K_M file is 1.0 GiB); and the quality line of penguin is "every weight is the
  quantized GGUF file's ..., not the release's weights" in place of "lossless".
- `info.txt`: `/v1/glyd/info` of both servers (`model.gguf_quantized` lists the types, `level.lossless` is false, `precision.weights` says whose
  weights they are) and the Ollama list's name (`lfm3-1.7b:q4_k_m`, `lfm3-1.7b:q8_0`).
- `runs.log`: every session. The first start of a file, from the start of the container to the first answer, took 8.6 to 12.7 s (the file
  decoded into the cache, 3.5 GB of bf16, packed for the GPU in 2 to 4 s, loaded in 3 to 6 s); llama.cpp's took 1.3 to 1.4 s. The card's memory in use
  with the model loaded was 3,283 to 3,337 MiB for Glyd and 1,769 MiB (Q4_0) to 2,529 MiB (Q8_0) for llama.cpp.

## Not measured, and open

- Tokens a second were not measured here: the loaded model is a 16-bit one's at its level, as in the record of 2026-12-05.
- A second start of the same file (the directory found in the cache) was not timed.
- Running from the quantized blocks on the GPU (the file's memory in place of a 16-bit model's) is not done: #177's kernels.
- No file with Q2_K, Q3_K, Q4_1, Q5_0 or Q5_1 tensors was run. The IQ types, the ternary types, MXFP4 and NVFP4 are refused by name.
- One model family (LFM) on one card. The other families read from GGUF take the same path and were not run from a quantized file.

## Files

`compare.txt` (the table above, then each pair prompt by prompt), `runs.log`, `fit.txt`, `info.txt`, `f32.txt`, `pull.log`, `prompts.jsonl`;
`scripts/`: `build.sh`, `all.sh` (the sessions: `fit.sh`, `session.sh` with `ask.sh` and `ask_llama.sh`), `f32.sh`, `f32_llama.sh`,
`cut_blocks.py`, `compare.sh`, `stats.sh`, `summary_pairs.sh`. The runs' names: `glyd-QUANT`, `llama-QUANT`, `llama-f32-QUANT`. The work
directory on the machine, with the files, was deleted when the record was done.
