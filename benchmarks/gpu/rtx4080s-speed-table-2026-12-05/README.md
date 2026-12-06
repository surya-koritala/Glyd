# Glyd against vLLM and llama.cpp on four recent releases: one speed table, RTX 4080 SUPER (2026-12-05)

Measuring only: nothing in the engine was changed. Every figure is the median of five runs on a machine nothing else was using; the same token ids
and the same count of new tokens went to every engine. Read a model's rows side by side: penguin is the release's weights bit for bit and stands
against the 16-bit rows; where a row says "lossy" the weights are not the release's, and a model's two lossy rows (Glyd's kestrel, llama.cpp's
Q6_K) are of about the same bits but not the same weights. Higher is better for tokens a second, lower for everything else.

| Model | Engine and weights | 1 user, 100-token prompt: first token, ms | decode, tokens/s | 1 user, 6,000-token prompt: first token, s | prompt, tokens/s | decode, tokens/s | 4 users: all users' decode, tokens/s | first token p50 / p95, ms | 16 users: all users' decode, tokens/s | first token p50 / p95, ms | Load, s | Card in use, 1 / 4 / 16 users, MiB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite 4.2 3B | Glyd penguin (lossless) | 13.9 | 125.9 | 0.569 | 10546 | 112.2 | 474 | 34.2 / 54.3 | 1518 | 115.4 / 219.3 | 2.1 | 6352 / 8298 / 14442 |
|  | vLLM bf16 | 16.6 | 91.8 | 0.503 | 11930 | 85.7 | 359 | 40.2 / 48.4 | 1354 | 128.2 / 128.8 | 27.8 | 14914 / 14914 / 14914 |
|  | llama.cpp bf16 GGUF | 22.9 | 91.5 | 0.747 | 8028 | 85.8 | 330 | 76.3 / 79.2 | 1109 (4,096 tokens a user) | 284.1 / 298.7 | 1.5 | 7826 / 9746 / 12302 (4,096 tokens a user) |
|  | Glyd kestrel (6.5 bits, lossy) | 13.2 | 189.5 | 0.566 | 10606 | 159.8 | 700 | 32.3 / 51.6 | 2169 | 109.4 / 207.7 | 1.6 | 4592 / 6538 / 14290 |
|  | llama.cpp Q6_K GGUF (6.6 bits, lossy) | 20.3 | 184.1 | 0.635 | 9454 | 162.0 | 611 | 64.8 / 69.9 | 1752 | 253.1 / 262.7 | 1.1 | 3986 / 5906 / 13586 |
| LFM3-1.7B | Glyd penguin (lossless) | 8.7 | 231.4 | 0.332 | 18053 | 223.8 | 872 | 20.6 / 32.5 | 2844 | 68.7 / 128.0 | 2.0 | 3342 / 3708 / 5190 |
|  | llama.cpp BF16 GGUF | 17.9 | 173.7 | 0.270 | 22222 | 169.5 | 621 | 38.1 / 41.4 | 1794 | 129.3 / 134.9 | 1.3 | 4090 / 4404 / 5652 |
|  | Glyd kestrel (lossy) | 7.9 | 359.0 | 0.327 | 18349 | 341.0 | 1350 | 18.8 / 29.8 | 4394 | 62.5 / 116.8 | 1.4 | 2452 / 2822 / 4304 |
|  | llama.cpp Q6_K GGUF (lossy) | 14.2 | 341.0 | 0.236 | 25452 | 324.9 | 1068 | 32.7 / 35.0 | 2601 | 118.5 / 123.6 | 0.9 | 2134 / 2446 / 3694 |
| Granite Swash 3B | Glyd penguin (lossless) | 13.2 | 350.2 | 0.413 | 14539 | 329.3 | 1014 | 31.5 / 51.3 | 2303 | 107.0 / 200.5 | 17.8 | 4871 / 5215 / 6569 |
|  | vLLM bf16 | 14.3 | 375.1 | 0.115 | 52124 | 343.8 | 884 | 27.9 / 28.8 | 2261 | 43.2 / 45.1 | 21.0 | 14997 / 14998 / 14998 |
|  | Glyd kestrel (lossy) | 11.2 | 461.7 | 0.380 | 15773 | 422.8 | 1375 | 27.1 / 43.5 | 3349 | 91.0 / 169.6 | 2.0 | 3363 / 3705 / 5061 |
| Mellum 2.1 12B Instruct | Glyd kestrel (lossy) | 25.4 | 265.8 | 0.648 | 9258 | 247.5 | 578 | 64.0 / 103.1 | 1288 | 212.9 / 397.8 | 5.8 | 10760 / 11500 / 14438 |
|  | llama.cpp Q6_K GGUF (lossy) | 36.1 | 231.4 | 0.590 | 10164 | 211.8 | 482 | 80.6 / 87.8 | 1034 | 281.9 / 285.4 | 1.9 | 11094 / 11618 / 13718 |

Not in the table because they did not run (`not-run.txt` has each one's own words):

| Model | Engine | Why |
| :--- | :--- | :--- |
| LFM3-1.7B | vLLM 0.30.0 | asks for `trust_remote_code` (the repository's own code run on the machine), which was not given |
| Granite Swash 3B | llama.cpp | the publisher has no GGUF; the one GGUF on the Hub (a third party's bf16 conversion, `emredeveloper/granite-swash-3b-a600m-GGUF`) is refused by this build: `tensor 'blk.0.ffn_up_shexp.weight' has wrong shape`. So Swash has no lossy row for llama.cpp either |
| Mellum 2.1 12B | Glyd penguin | 17.5 GiB at 8,192 tokens, the card has 15.0 GiB free: refused in words. Its lossless level is not on this card |
| Mellum 2.1 12B | vLLM bf16 | 24.3 GB of bf16 on a 16 GB card: `CUDA out of memory` at load. No vLLM row, and so no 16-bit row at all for this model |
| Granite 4.2 3B | llama.cpp bf16, 16 users of 8,192 tokens | `-c 131072 -np 16`: the 10,240 MiB of keys and values did not fit beside the weights. Its 16-user figures are at 4,096 tokens a user (`-c 65536 -np 16`), marked in the table; Glyd held 16 users of 8,192 in 14,442 MiB |

The spread of each figure's five runs, (largest - smallest) / median, and the three starts' load times:

| Model | Engine and weights | 100-token prompt: first token | decode | 6,000-token prompt: first token | decode | 4 users: decode in all | 16 users: decode in all | Load, s, the three starts |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Granite 4.2 3B | Glyd penguin (lossless) | 0.5% | 0.1% | 0.2% | 0.0% | 0.1% | 0.1% | 2.0 to 2.1 |
|  | vLLM bf16 | 1.4% | 0.0% | 0.2% | 0.0% | 0.8% | 0.1% | 25.0 to 34.3 |
|  | llama.cpp bf16 GGUF | 562.2% | 0.2% | 17.7% | 0.4% | 0.3% | 0.8% | 1.5 to 1.5 |
|  | Glyd kestrel (6.5 bits, lossy) | 0.6% | 0.1% | 0.1% | 0.0% | 0.0% | 0.1% | 1.5 to 1.6 |
|  | llama.cpp Q6_K GGUF (6.6 bits, lossy) | 632.4% | 0.3% | 21.0% | 0.2% | 0.9% | 9.1% | 1.1 to 1.1 |
| LFM3-1.7B | Glyd penguin (lossless) | 11.0% | 0.0% | 4.1% | 0.0% | 0.0% | 0.2% | 2.0 to 2.0 |
|  | llama.cpp BF16 GGUF | 124.8% | 0.3% | 8.1% | 0.1% | 0.6% | 3.8% | 1.3 to 1.3 |
|  | Glyd kestrel (lossy) | 4.3% | 0.0% | 4.1% | 0.1% | 0.1% | 0.3% | 1.4 to 1.4 |
|  | llama.cpp Q6_K GGUF (lossy) | 159.1% | 0.1% | 8.4% | 0.5% | 0.6% | 4.6% | 0.9 to 1.0 |
| Granite Swash 3B | Glyd penguin (lossless) | 6.5% | 0.1% | 1.6% | 0.2% | 1.1% | 4.4% | 17.8 to 17.8 |
|  | vLLM bf16 | 6.2% | 0.2% | 1.0% | 0.2% | 1.2% | 6.2% | 20.7 to 21.4 |
|  | Glyd kestrel (lossy) | 8.4% | 0.3% | 1.3% | 1.1% | 1.9% | 4.2% | 2.0 to 2.0 |
| Mellum 2.1 12B Instruct | Glyd kestrel (lossy) | 8.0% | 0.1% | 1.0% | 0.2% | 3.0% | 7.0% | 5.8 to 5.8 |
|  | llama.cpp Q6_K GGUF (lossy) | 87.7% | 0.1% | 6.2% | 0.1% | 2.5% | 4.9% | 1.9 to 1.9 |

llama.cpp's first token at one user has one slow run in five (about 150 ms on Granite): the first short prompt after a long one. Its server was
left at its defaults; the median is not moved by it. `results.tsv` has every figure with its smallest and largest.

## The models

Four releases after 2026-06-05, chosen to differ in shape and to fit the card at 16 bits in as many engines as possible. Dates and sizes are the
Hub's (the repository's creation date; the bytes of the release's files).

| Model | Repository, revision | Created | Size | Shape |
| :--- | :--- | :--- | ---: | :--- |
| Granite 4.2 3B | `ibm-granite/granite-4.2-3b`, 4e9c275e | 2026-08-07 (the record of 2026-12-04 gave 2026-08-25, corrected there since: the Hub's repository was created on 2026-08-07) | 7.33 GB | dense, 3.7B parameters |
| LFM3-1.7B | `LiquidAI/LFM3-1.7B`, f382538c | 2026-10-23 | 3.48 GB | short convolutions and attention |
| Granite Swash 3B | `ibm-granite/granite-swash-3b-a600m`, 568a94fc | 2026-07-01 | 6.05 GB | 48 experts, 4 a token, and a shared one; full and sliding-window attention layers |
| Mellum 2.1 12B Instruct | `JetBrains/Mellum2.1-12B-A2.5B-Instruct`, f9626ec6 | 2026-11-13 | 24.31 GB | 64 experts, 8 a token; larger than the card at 16 bits |

GGUF files (llama.cpp's rows), each the publisher's own: `granite-4.2-3b-bf16.gguf` and `granite-4.2-3b-Q6_K.gguf` of
`ibm-granite/granite-4.2-3b-GGUF` (c40945d7); `LFM3-1.7B-BF16.gguf` and `LFM3-1.7B-Q6_K.gguf` of `LiquidAI/LFM3-1.7B-GGUF` (cd0c74c5);
`Mellum2.1-12B-A2.5B-Instruct-Q6_K.gguf` of `JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF` (a7b59537). Sizes and sha256 sums: `pull.txt`.

Like with like: penguin is the release's weights bit for bit, so its fair partners are vLLM in bf16 and a bf16 GGUF. Kestrel (6.5 bits a weight)
is put beside Q6_K (6.6 bits) as `docs/quality.md` pairs them; they are two different quantizers and no quality was measured here, so those rows
compare speed at about equal bits, not equal output. Mellum has only that pair. Swash has no partner for kestrel.

## Where Glyd is behind

Against the fair partner of each row (penguin against 16-bit, kestrel against Q6_K); "ahead" rows are in the table and not repeated here.

| Model | Measure | Glyd | The other | Behind by |
| :--- | :--- | ---: | ---: | :--- |
| Granite 4.2 3B, penguin | 6,000-token prompt: first token / prompt tokens a second | 0.569 s / 10,546 | vLLM 0.503 s / 11,930 | 13% later; 12% fewer a second |
| | 16 users: first token p95 | 219 ms | vLLM 129 ms | 1.7 times |
| | 4 users: first token p95 | 54.3 ms | vLLM 48.4 ms | 12% |
| | load | 2.1 s | llama.cpp 1.5 s | 0.6 s |
| Granite 4.2 3B, kestrel | decode after the 6,000-token prompt | 159.8 | Q6_K 162.0 | 1.4% |
| | load; card in use at 1 user | 1.6 s; 4,592 MiB | Q6_K 1.1 s; 3,986 MiB | 0.5 s; 606 MiB |
| LFM3-1.7B, penguin | 6,000-token prompt | 0.332 s / 18,053 | llama.cpp 0.270 s / 22,222 | 23% later; 19% fewer |
| | load | 2.0 s | llama.cpp 1.3 s | 0.7 s |
| LFM3-1.7B, kestrel | 6,000-token prompt | 0.327 s / 18,349 | Q6_K 0.236 s / 25,452 | 39% later; 28% fewer |
| | load; card in use at 1 user | 1.4 s; 2,452 MiB | Q6_K 0.9 s; 2,134 MiB | 0.5 s; 318 MiB |
| Granite Swash 3B, penguin | 6,000-token prompt | 0.413 s / 14,539 | vLLM 0.115 s / 52,124 | 3.6 times later |
| | 16 users: first token p50 / p95 | 107 / 200 ms | vLLM 43 / 45 ms | 2.5 and 4.4 times |
| | 4 users: first token p50 / p95 | 31.5 / 51.3 ms | vLLM 27.9 / 28.8 ms | 13% and 1.8 times |
| | decode, one user (100-token / 6,000-token prompt) | 350.2 / 329.3 | vLLM 375.1 / 343.8 | 6.6% / 4.2% |
| | 16 users: decode in all | 2,303 | vLLM 2,261 | level (inside the runs' spread) |
| Mellum 2.1 12B, kestrel | 6,000-token prompt | 0.648 s / 9,258 | Q6_K 0.590 s / 10,164 | 10% later; 9% fewer |
| | 16 users: first token p95 | 398 ms | Q6_K 285 ms | 39% |
| | 4 users: first token p95 | 103 ms | Q6_K 88 ms | 17% |
| | load | 5.8 s | Q6_K 1.9 s | 3 times |

Everywhere else Glyd is ahead: decode for one user on Granite, LFM3 and Mellum (37%, 33% and 15% over the fair partner; kestrel 3% and 5% over
Q6_K on the two small models), all users' decode at 4 and at 16 users on every model but Swash at 16 (12% to 69% ahead), the first token of a
short prompt at one user on every model, and the median first token at 4 and 16 users on Granite, LFM3 and Mellum.

## The three largest gaps, and what is known of each

What Glyd's own timing of its passes showed is in `profile.txt` (a server started with `GLYD_PROF=1`, `docs/bench.md`; one more session a
model, not the table's). "Measured" below is from that or from the table; "believed" is from reading the code and was not tested.

1. **Long prompts, worst on models with experts.** Swash reads 6,000 tokens at 14.5 thousand a second where vLLM reads 52.1 thousand; the dense
   and convolution models are 12% to 28% under the faster reference; Mellum 9%.
   - Measured: a prompt is run in passes of 2,000 tokens (three for this prompt). On Swash a pass is 138 ms of wall time, 103 ms of it on the
     GPU: the experts 48.9 ms (47%), the full-attention layers 38.3 ms (37%), and 35 ms (25% of the wall time) not on the GPU at all. The three
     passes' experts alone (147 ms) are longer than vLLM's whole prompt (115 ms). On Mellum the experts are 69% of a pass's GPU time. On Granite
     a pass is the MLP's products 53%, attention 21%, and decoding matrices to bf16 7%; on LFM3 the MLP 52%, the convolutions 23%, decoding 6%.
   - Measured: kestrel reads a prompt no faster than penguin (Granite 10,606 against 10,546; LFM3 18,349 against 18,053), where llama.cpp's
     Q6_K is 15% to 18% faster than its bf16 file.
   - Believed: the dense products of a pass of more than 64 rows unpack each packed matrix to bf16 and then multiply dense
     (`Dyn::lin_whole`, `decoded_way`, glyd-engine/src/dynamic/mod.rs), at every level, which is why a lossy level buys no prompt speed and why
     the decoding shows as its own 6% to 7%. The experts have no such way: their two products are the grouped kernel over the packed stacks at
     one row and at thousands (glyd-engine/src/moe.rs, the module's first lines), and that kernel at thousands of rows is believed to be what
     costs. What the 35 ms a pass off the GPU is on Swash was not looked for.
2. **The first token when several prompts arrive at once.** At 16 users Glyd's 95th percentile is 4.4 times vLLM's on Swash, 1.7 times on
   Granite and 1.4 times llama.cpp's on Mellum, although its median is ahead on three of the four models.
   - Measured: the first tokens of 16 prompts sent together come one prompt's pass apart (Granite: 14, 27, 41, ... 219 ms, a step of 13.7 ms),
     and the profile shows sixteen passes of one prompt each, the k-th carrying the k rows already decoding. vLLM's sixteen come together
     (Swash: one at 24 ms, fifteen at 44 to 45 ms). A pass of 100 prompt tokens costs Glyd nearly what a pass of one row costs on a dense
     model (Granite 13.5 ms against 9.1 ms), so running them together would cost little more than running one.
   - In the code, not a belief: the scheduler runs a prompt chunk with others only if it is at most 64 tokens, and a longer one alone
     (`prefill_step` in glyd-engine/src/sched.rs: `FUSED_ROWS`, "too long to run with others: alone"). These prompts are 100 tokens.
   - On Swash the gap is larger because a 100-token pass is itself slow there (12.5 ms, 78% of it the experts: gap 1).
3. **Load time.** Glyd is behind llama.cpp on every row (1.4 to 5.8 s against 0.9 to 1.9 s; three times on Mellum), and Swash at penguin takes
   17.8 s at every start against 2.0 s at kestrel. Glyd is far ahead of vLLM (21 to 34 s).
   - Measured: the server's own "Ready in" for Swash at penguin is 17 s, and it says why: the release "is the release's own files, read as
     stored: nothing is packed, and every start reads them". A lossy level of the same model, packed once, is ready in 1 s.
   - Not looked into: where Mellum's 5 s go (9.2 GiB of packed weights), and the second or so around the server's own figure on every
     row, which every engine's row has (the container's start is inside each load time).

Smaller, for the list after these: Swash decodes 4% to 7% slower than vLLM for one user (the experts are half of a decode step, measured);
at kestrel Glyd holds 15% more of the card than Q6_K at one user on the two small models; Granite's kestrel loses more speed at a long
context than Q6_K does (189.5 to 159.8 against 184.1 to 162.0).

## Method

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D (32 threads), 60.9 GiB of RAM, Ubuntu 26.04.1,
kernel 7.0.0-44, Docker 29.1.3. Every engine ran in the same image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`), one at a time under the machine's
GPU lock, and was stopped before the next began. The table's sessions: 2026-12-05, 20:37 to 21:05 UTC.

Engines, and each one's command line (`scripts/session.sh`, `scripts/all.sh`; N is 1, 4 or 16, and each N is a new server):

- Glyd: main at 811d1485e, built on the machine (`scripts/build.sh`: `cargo build --release --locked --offline -p glyd-engine`,
  `GLYD_ENGINE_ARCHS=89`, no LTO; sha256 of the binary ecc28117ed66458d...; it calls itself `glyd-0.36.1-acdd2694`).
  `glyd-engine serve REPO:LEVEL --port 8393 --users N --ctx 8192 --no-draft`
- vLLM 0.30.0 with torch 2.13.0 and transformers 5.18.0, as installed on the machine (read only; `VLLM_USE_FLASHINFER_SAMPLER=0`,
  `VLLM_PLUGINS=none`, `HF_HUB_OFFLINE=1`; no `trust_remote_code`). Its default batching; one command for every N:
  `python -m vllm.entrypoints.openai.api_server --model SNAPSHOT --served-model-name ref --port 8393 --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192`
- llama.cpp at commit 0b51bb2f with CUDA, as built in the CI cache.
  `llama-server -m FILE.gguf --port 8393 --host 127.0.0.1 -ngl 99 -c (8192 x N) -np N --repeat-penalty 1.0`

Nothing was installed or upgraded. The context is 8,192 tokens a user in every engine (but the one marked row).

The client is this record's own, `scripts/load.py` (Python's standard library, on the same machine), because `glyd-engine bench` could not give
what was asked: it sends chats through each engine's own template (Swash has none, and two engines' templates and tokenizers are then in the
comparison), lets each model stop where it will, and keeps one first-token figure a round. What it does:

- The prompts are token ids (`scripts/mkprompts.py`, `prompts.txt`): stretches of this repository's documentation at the commit, tokenized once
  with the release's own `tokenizer.json`, cut to exactly 100 and exactly 6,000 ids, every prompt a different stretch so that no engine finds a
  prompt it has seen. Each engine is sent the same ids on `/v1/completions`, so no engine's tokenizer or template is measured. None of the four
  tokenizers puts a token before a bare text, so no prompt begins with a begin-of-sequence token.
- Every request: `temperature: 0`, `seed: 0`, the repetition penalty 1 (`repetition_penalty`, llama.cpp's `repeat_penalty`), `ignore_eos: true`
  and streamed with the usage. Every measured request of every engine answered 200 with the prompt's count of ids and exactly the new tokens
  asked: 128 for one user, 256 a user for 4 and 16 (`requests/`: a line a request).
- One user: a warm-up of one short and one long prompt, then five short and five long prompts one after another. First token: from the
  request's first byte to the first streamed token. Decode: (tokens - 1) over the time from the first token to the last. Prompt tokens a
  second: 6,000 over the first-token time, so it holds one decode step and the HTTP round.
- 4 and 16 users: a warm-up round, then five rounds of N prompts begun at the same moment on N open connections. Decode in all: every user's
  tokens after the first over the span from the earliest first token to the last token, a round (so a server that reads the prompts one after
  another has that counted). First token p50 and p95: over all 20 and all 80 requests of the five rounds, interpolated between ranks.
- Load: seconds from the start of the container to the end of a first request of one new token, at one user, the files in the page cache.
  Glyd and llama.cpp: three more starts after the measured sessions. vLLM: its three measured sessions' starts (one configuration). The median
  is in the table. First-time work is not in it: Glyd's packing of a lossy level (6 to 25 s once: 25 s for Mellum's 9.9 GB) and vLLM's
  compile (its first start of Swash took 47.8 s, the later ones 21 s).
- Card in use: `nvidia-smi`'s memory in use with the model loaded and one request answered; 306 MiB were in use with nothing loaded. vLLM's
  figure is what it reserves (0.9 of the card), not what the model needs. The most seen during the requests is in the run logs.

Two passes. The first (`results-pass1.tsv`, `runs-pass1-*.txt`) ran while CI's jobs used the machine: before 37 of its 87 starts another
process held 255 to 512 MiB of the card, and the one-minute load average reached 21 (32 threads). So every configuration was measured again
(`scripts/again.sh`), each session first waiting until nothing else held the card and under 6% of the threads were busy: before every one of the
second pass's 87 starts the card had 305 or 306 MiB in use, no other process on it, and at most 6% of the threads busy. The table is the second pass. One of its sessions (vLLM,
Granite, 16 users) had a CI job start during it (71% of the threads busy) and was run a third time on a quiet machine; the table has that
run, and the loaded one is kept as `granite-vllm-bf16-loaded` (1,356 against 1,354 tokens a second). Between the passes the median figure
moved 0.5%; no figure of Glyd's moved more than 5%; 16 of llama.cpp's and vLLM's did, all first-token or many-user figures and the largest
llama.cpp's LFM3 Q6_K at 16 users (1,975 in the first pass, 2,601 in the second). The loaded pass was the kinder one to Glyd.

## Caveats

- One machine, one build of each engine, one day. The spread given is of five runs inside one session of one server.
- The lossy rows are not the same weights, and nobody's output quality is in this record. Kestrel against Q6_K is speed at about equal bits.
- `ignore_eos` makes every engine write the same count of tokens; what is written after a model's own end is not text anyone wants. A model with
  experts routes those tokens too, so its speed past the end may differ a little from its speed on wanted text.
- The prompts are English and Markdown from one repository. 100 and 6,000 tokens are two points; nothing between or beyond was measured.
- Sixteen users here is sixteen prompts in the same instant, the hardest case for a server that reads prompts one at a time. Arrivals spread
  over time were not measured.
- llama.cpp's server was left at its defaults apart from the flags above (its prompt cache in host memory among them); vLLM likewise.
- Each N is a server started for N users. Glyd and llama.cpp set aside keys and values for N users of 8,192 tokens at the start, so their
  memory grows with N; vLLM's does not show its use.
- The first-token times at one user are 8 to 36 ms; the client and the HTTP round are inside them for every engine alike.
- Glyd and llama.cpp send one more chunk after the last token, vLLM does not; the last chunk's time is used for all. It moves a rate by less
  than 0.1%.
- The profile's sessions carry the timing's own cost (Granite's one-row step is 9.1 ms profiled, 7.9 ms not), so only shares and kinds are
  read from them, and the passes' wall times only where they agree with the unprofiled first-token time (Swash: 3 x 138 ms against 413 ms).

## What was not measured, and why

- vLLM on LFM3 and on Mellum, llama.cpp on Swash, Glyd's lossless level on Mellum, llama.cpp bf16 at 16 users of 8,192 tokens on Granite: the
  table under the first one.
- A lossy vLLM row: vLLM has no partner for kestrel among what was on the machine (an FP8 checkpoint is about 8 bits; none was fetched).
- Quality of any lossy row; time to pack; a cold page cache; more than 16 users; arrivals over time; prompts past 6,000 tokens; images.
- The cause of gaps 1 and 3 beyond what the profile and the server's own lines say: no experiment changed the engine.

## Downloads and disk

Public repositories, no token, into the record's own directory (`scripts/pull.sh`, `pull.txt`): the four releases by `glyd-engine pull`
(41.2 GB) and six GGUF files by the Hub's file URLs (32.1 GB; one of them the third party's Swash file that did not load). Free on the disk:
263 GB before, 171 GB at the least, 265 GB after everything of the record (downloads, packs, the build) was deleted (others use the disk too). CI's caches were not
touched.

## Files

- `results.tsv`: the table's figures with each one's smallest and largest (`scripts/summarize.py`; `scripts/table.py` makes the tables above
  from it). `results-pass1.tsv`: the first pass.
- `requests/`: a line a request of the second pass, one file a session (`-prof-`: the profiled sessions, not the table's; `-loaded-`: above).
- `runs-MODEL.txt`, `runs-pass1-MODEL.txt`: each session's command, the card, the load and the other processes on the card before and after,
  the start's seconds, the memory. `steps.txt`, `steps-pass1.txt`: the order and the times.
- `profile.txt` (`scripts/profile.py`), `fit-MODEL.txt` (`glyd-engine fit` at 1 and 16 users), `not-run.txt`, `prompts.txt`, `pull.txt`.
- `scripts/`: `build.sh`, `pull.sh`, `mkprompts.py`, `session.sh` (as the second pass ran it, but the lock file's path is `GPU_LOCK` here; the
  first pass ran it before it had the wait for a clean machine, the busy figure and the list of the card's processes), `load.py`, `all.sh` (the
  first pass; a trial of the three engines' one-user sessions on Granite came before it), `again.sh` (the second pass, the 4,096-token run and
  the profiled sessions; the one session run a third time was started by hand with the same command), `summarize.py`, `table.py`, `profile.py`.
- Not in the tree: the servers' own logs and llama.cpp's per-request timings.
