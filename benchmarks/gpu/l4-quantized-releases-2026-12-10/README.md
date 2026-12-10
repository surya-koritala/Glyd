# Quantized releases against their bf16 releases, NVIDIA L4 (2026-12-10)

Issue #178. Each quantized release below is read as released: given by its repo, downloaded by Glyd's own downloader, each quantized matrix
decoded at load to the values its format's readers compute and held as bf16 (`glyd-engine/src/quantized.rs`), then served as a 16-bit
model is. Each is compared, in Glyd, with its family's bf16 release on the same prompts. A quantized model is not its 16-bit release: the
figures say how far apart the two are, which is the quantization's own error once the reading is right. Where the reading were wrong (a
nibble order, a block, a scale's scale) the tokens would be noise; and two decoded matrices were held to the release's directly.

## What ran

- GPU: one NVIDIA L4 (24 GB, sm_89), one server on the card at a time (the machine's GPU queue).
- Glyd: the branch of this record, built in the GPU job's image (`scripts/build.sh`); `serve REPO:penguin --users 1 --ctx 8192 --no-draft`.
  bitsandbytes (the first pair) ran from #976's build, the rest from this branch's (`target2`, `scripts/session2.sh`).
- The quantized repos of the second set were fetched by `glyd pull`, outside the GPU queue: downloaded and decoded into the cache
  (`out/pull-*.log`, each `pull rc=0`), so their servers started from the decoded directory.
- Prompts (`prompts.jsonl`, the Granite record's): four completions and four chats, `temperature: 0`, 64 new tokens, five log-probabilities
  a place, the chats with the template's thinking off, repetition penalty 1.0 (`scripts/ask.sh`).
- Compared (`scripts/compare.sh`, `scripts/stats.sh`): the prompt's ids; the tokens made; and at every place both runs reached with the
  same tokens before it, the likeliest token and the log-probabilities of the tokens both list (`out/compare-*.txt`, `out/stats.txt`).

## The releases

| Quantized release | Published | Stored form, as Glyd lists it | Its family's bf16 release |
| :--- | :--- | :--- | :--- |
| `ubr-physical-ai/Cosmos3-Edge-NF4-bnb` | 2026-09-11 | bitsandbytes NF4, double quantization (169 matrices) | `nvidia/Cosmos3-Edge` (2026-07-01) |
| `PureTensorAI/Aion-1.0-Instruct-2.3B-NVFP4A16` | 2026-11-20 | compressed-tensors NVFP4 (196 matrices) | `microsoft/Aion-1.0-Instruct-2.3B` (2026-11-18) |
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4` (first party) | 2026-10-16 | ModelOpt NVFP4, W4A16 (288 matrices) | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (2026-10-16) |
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8` (first party) | 2026-10-16 | compressed-tensors MXFP8 (288 matrices) | the same |
| `quark75/granite-4.2-3b-MXFP4A16-GPTQ` | 2026-09-24 | compressed-tensors MXFP4 (280 matrices) | `ibm-granite/granite-4.2-3b` (2026-08-07) |
| `UntrainedExperts/granite-docling-v2-2b-FP8` | 2026-12-05 | compressed-tensors FP8, a scale a channel (168 matrices) | `ibm-granite/granite-docling-v2-2b` |
| `Beling86/granite-docling-v2-2b-W8A8-INT8` | 2026-12-09 | compressed-tensors 8-bit integers, activations quantized too, not applied (330 matrices) | the same |

## Each against its bf16 release

| Quantized release | Prompt ids the same | Replies the same | Likeliest token the same | Log-probabilities compared | Mean | Median | p99 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmos3-Edge, bitsandbytes NF4 | 8/8 | 2/8 | 86/92 | 393 | 0.876 | 0.498 | 4.906 | 6.475 |
| Aion 2.3B, compressed-tensors NVFP4 | 8/8 | 5/8 | 216/219 | 1,002 | 0.290 | 0.187 | 1.250 | 2.244 |
| Dory 4B, ModelOpt NVFP4 | 8/8 | 3/8 | 131/136 | 612 | 0.435 | 0.311 | 2.473 | 5.536 |
| Dory 4B, compressed-tensors MXFP8 | 8/8 | 4/8 | 187/191 | 905 | 0.183 | 0.125 | 1.000 | 1.743 |
| Granite 4.2 3B, compressed-tensors MXFP4 | 8/8 | 2/8 | 119/125 | 538 | 0.563 | 0.342 | 3.125 | 3.750 |
| Granite Docling 2B, compressed-tensors FP8 | 8/8 | 4/8 | 87/91 | 427 | 0.184 | 0.144 | 0.662 | 0.858 |
| Granite Docling 2B, compressed-tensors INT8 | 8/8 | 4/8 | 122/126 | 586 | 0.146 | 0.115 | 0.601 | 1.039 |

Differences of the log-probabilities are absolute, in nats. The order follows the formats' own error: 8-bit forms (FP8, MXFP8, INT8) closest,
then NVFP4, then MXFP4 and NF4 (4-bit codes with coarser scales). Where replies part, it is at a place where one of the two runs' two
likeliest tokens are close (`out/compare-*.txt`: the margins at the first differing place).

**The decoded matrices against the release's**, one or two of each, cosine and RMS error relative to the release's: NF4 (Cosmos3-Edge,
`layers.0.self_attn.to_k`, `layers.27.mlp.down_proj`) 0.9942 / 0.108 and 0.9956 / 0.094; NVFP4 (Aion, `model.layers.0.self_attn.q_proj`)
0.9938 / 0.112; ModelOpt NVFP4 (Dory, `backbone.layers.0.mixer.q_proj`) 0.9967 / 0.082; MXFP8 (Dory, the same) 0.99965 / 0.027; MXFP4
(Granite, `model.layers.0.self_attn.q_proj`) 0.9859 / 0.169. Each is the size of its format's rounding; a reading wrong in its order or its
scales would leave no likeness at all.

**Load:** each server answered `/v1/models` 5.7 to 117 s after its container started (the bitsandbytes one 103.6 s, its download and decoding
included); `glyd pull` of each of the other six took 83 to 200 s, download and decoding (`out/pull-*.log`). On the card the decoded models
take a 16-bit model's memory (3,162 to 6,872 MiB of the card here).

## Not run

- GPTQ held to a reference: no release in the `gptq` method of a recent family fits 24 GB once decoded.
- Inkling 2 Mini's release (NVFP4 and MXFP8 stacks of experts): about 53 GB decoded, larger than the card.
- No other engine was run: the comparison is with the bf16 release in Glyd, not with a quantized engine's arithmetic.

## What the commands say

- `glyd pull REPO` of a quantized repo says what it holds and that it is as lossy as the checkpoint, decodes it, and names the directory
  a run reads (`out/pull-*.log`).
- `/v1/glyd/info` (`out/info-*.json`): `model.checkpoint_quantized` the stored form and its count of matrices, `level.lossless` false at
  penguin, `precision.weights` naming the checkpoint's weights as lossy.

## Found on the way

- This is the first GPU load of Cosmos3-Edge's release (`nvidia/Cosmos3-Edge`) in Glyd. Its chats answer sensibly; its plain completions
  repeat (`the the the`, `3333...`), in the bf16 release and in the NF4 one alike. Not looked into here.
