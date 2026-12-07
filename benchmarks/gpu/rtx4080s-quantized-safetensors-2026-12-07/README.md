# Quantized safetensors checkpoints: an AWQ and a compressed-tensors release in Glyd and in vLLM, RTX 4080 SUPER (2026-12-07)

Issue #178. Glyd now reads a quantized safetensors checkpoint as released: each quantized matrix is decoded to the values the format's readers
compute from its codes, scales and zero points and held as bf16 (rounded to the nearest); the model then loads and runs as a 16-bit one does.
Nothing runs from the packed integers on the GPU.

**What was found.** Both releases download, decode and answer through `serve`, and say everywhere that they are as lossy as the checkpoint. On
the same repo, the same prompt ids, greedy, repetition penalty off, Glyd's likeliest token is vLLM's at 255 of 257 places (AWQ) and 304 of 306
(compressed-tensors); every miss is a tie or near tie in one of the two engines (margins 0 to 0.25 nat). The log-probabilities of the tokens both
list are 0.078 and 0.082 nat apart on average, 0.75 at most; vLLM reports its log-probabilities in steps of 0.125 to 0.25 nat here (bf16 logits),
which bounds how close the two can look.

## What ran

- GPU: one NVIDIA GeForce RTX 4080 SUPER (16 GB), under the machine's GPU lock; two of CI's CPU test processes held about 250 MiB of the card
  each during the runs (`run-*.log`: the memory at the start).
- Glyd: `origin/main` a27aa845c plus this change, built in the GPU job's image (`scripts/build.sh`);
  `serve REPO:penguin --users 1 --ctx 8192 --no-draft`. The first start downloads the repo with Glyd's own downloader and decodes it.
- vLLM 0.30.0 on the same snapshot, no `trust_remote_code`: `--dtype bfloat16 --max-model-len 8192 --max-logprobs 20` (it multiplies the packed
  weights with its Marlin kernel).
- Releases (`files.txt`: SHA-256 of each `model.safetensors`), public, no token:

| Repo | Published | Base model | Stored form, as Glyd lists it | Bytes |
| :--- | :--- | :--- | :--- | ---: |
| `openbmb/MiniCPM5-2B-GPTQ` (first party; GPTQModel 7.3.5, re-encoded into AWQ's layout) | 2026-09-07 | MiniCPM5-2B, 2026-09-06 (Llama layout) | AWQ INT4 (294 matrices), groups of 128 | 2,099,615,880 |
| `amir79esmaeili/granite-4.2-3b-AWQ` (third party; llm-compressor) | 2026-10-21 | Granite 4.2 3B, 2026-08-25 | compressed-tensors pack-quantized INT4 (280 matrices), groups of 128, zero points | 2,662,466,688 |

- Prompts and requests: the Granite record's (`prompts.jsonl`, `scripts/ask.sh`): four completions and four chats, `temperature: 0`, 64 new
  tokens, five log-probabilities a place, the chats with the template's thinking off, repetition penalty 1.0 in both engines.
- Compared (`scripts/compare.sh`, `scripts/stats.sh`; `compare.txt`): the prompt's ids; the made tokens; and at every place both runs reached
  with the same tokens before it, the likeliest token and the log-probabilities of the tokens both list.

## Glyd against vLLM

| Release | Prompt ids the same | Replies the same | Likeliest token the same | Log-probabilities compared | Mean | Median | p99 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5-2B, AWQ INT4 | 8/8 | 6/8 | 255/257 | 1,262 | 0.078 | 0.053 | 0.375 | 0.747 |
| Granite 4.2 3B, compressed-tensors INT4 | 8/8 | 6/8 | 304/306 | 1,506 | 0.082 | 0.056 | 0.499 | 0.750 |

Differences are absolute, in nats. Where the replies part (`compare.txt`, `first_diff`), one engine's two likeliest tokens were within 0 to 0.25
nat of each other. Glyd's second start of the Granite release (offline, the decoded directory found) answered exactly as its first.

## What the commands say

- `fit` from the Hub reads the headers alone (nothing of the weights is downloaded) and says, before the plan, `holds quantized weights: AWQ INT4
  (294 matrices) ... as lossy as the checkpoint is, not the release's weights`; its quality line of penguin says the same (`fit-*.txt`).
- `/v1/glyd/info` (`info-*.json`): `info_version` 15, `model.checkpoint_quantized` the stored form, `level.lossless` false at penguin,
  `precision.weights` naming the checkpoint's weights as lossy.
- Memory is a 16-bit model's: penguin plans 3.2 GiB of weights for MiniCPM5-2B (2.1 GB on disk) and 4.6 GiB for Granite 4.2 3B (2.7 GB).
- Times (`run-*.log`): the Granite release's first start, its 2.7 GB download and the decoding of 7.3 GB of bf16 weights included, answered
  after 40.4 s; a later start finds the decoded directory and answered after 2.4 s.

## Found on the way

The MiniCPM5 release was saved by transformers 5, which writes the rotary base inside `rope_parameters`; the plain dense reader read only a
top-level `rope_theta` and refused the model (`config.json: no rope_theta`). It now reads the base there where the rotary is the plain one.
