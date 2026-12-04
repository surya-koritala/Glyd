# Glyd against vLLM on released weights: the same prompts, greedy, token by token, RTX 4080 SUPER (2026-12-03)

**Note added 2026-12-03, after this record was written.** The fault it records for baidu/Unlimited-OCR-2 at penguin (finding 2: it packs, then the
loader does not find the pack it made) was fixed afterwards, in pull request 772: penguin of a release whose routed experts are a tensor each is
read as stored, and nothing is packed. That pull request's description reports a run of the release at penguin after the fix; no changelog entry
and no record gives its figures, so none are repeated here, and this record still holds no penguin run of the release. The same pull request
changed what findings 1, 3 and 4 describe and the speed `fit` gives this model. The record below is as it was written: its numbers and text are
unchanged.

Until this record every family was checked on small random models against Glyd's own CPU reference. Here the releases that were on the machine, and one
fetched for it, are run by Glyd and by vLLM with the same requests: the token ids each engine feeds, the tokens each makes at temperature 0, and the five
likeliest tokens' log-probabilities at every place. Nothing in the engine was changed for it; what differs is written down as found.

**Result. At the lossless level Glyd makes the reference's tokens on three releases (Qwen3-0.6B, Qwen3.5-0.8B, Qwen3-8B): the prompt's token ids are the
same on 24 of 24 prompts, the likeliest token is the same at 1,113 of 1,121 places compared against vLLM in bf16, and each of the 8 places where it is not
is a tie or one step of the bf16 logits (margins of 0 to 0.25 nat in the reference). Against vLLM in float32, which only Qwen3-0.6B could be given, Glyd's
log-probabilities are as far from it as vLLM's own bf16 run is (mean 0.050 against 0.048 nat, largest 0.3132 against 0.3117: 0.0015 over the tolerance
fixed beforehand). Four things were found that are not numeric noise: (1) Qwen3.5-0.8B's chats run two tokens past the end of the turn; (2)
baidu/Unlimited-OCR-2 does not load at penguin (it packs, then the loader does not find the pack it made), while it loads and serves at kestrel, linnet and
wren; (3) a Gemma 4 chat with a system message is fed one token fewer than vLLM feeds; (4) `fit` of a pack repository by its own name plans levels of the
pack as if it were a release. No lossless comparison was possible for gemma-4-12B-it (penguin does not fit 16 GB) or for Unlimited-OCR-2 (penguin does not
load, and the vLLM on the machine cannot read its config).**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Ubuntu 26.04.1, kernel 7.0.0-44. Date:
2026-12-03, 20:38 to 21:17 UTC. Every start took the machine's GPU lock; no other container ran during any of them and the GPU had 305 MiB in use before
each (`runs.log`).

Engines:

- Glyd: main at 8f706cf69, built on the machine in the GPU job's image (`scripts/build.sh`: `cargo build --release --locked --offline -p glyd-engine`,
  `GLYD_ENGINE_ARCHS=89`, no LTO; sha256 of the binary 5a45ce3838fdeb69...). `glyd-engine serve MODEL:LEVEL --users 1 --ctx N --no-draft`.
- vLLM 0.30.0 with torch 2.13.0, transformers 5.18.0, tokenizers 0.23.2, as installed on the machine (its Python environment, used read only, in the same
  image; `VLLM_USE_FLASHINFER_SAMPLER=0` because the host has no nvcc; `VLLM_PLUGINS=none` so that the old Glyd plugin installed beside it is not loaded).
  `--dtype bfloat16` (the checkpoints' own type) and, where the model took it, `--dtype float32`.
- Also on the machine and not used: llama.cpp build 12637 (0b51bb2f, CUDA) with three GGUF files of other quantizations (Q4_K_M, Q6_K, Q4_0): no GGUF of
  a release's own bf16 weights is there, so it has nothing lossless to compare with.

## What is on the machine

Hub caches: the GPU job's (`/cache/hf` of the CI volume) and two older ones under the home. `fit`: `fit.txt` (`scripts/fit.sh`).

| Repository | Revision | Size | Family; released | Glyd `fit` on this card | vLLM 0.30.0 on this card |
| :--- | :--- | ---: | :--- | :--- | :--- |
| Qwen/Qwen3-0.6B | c1899de2 | 1.5 GB | Qwen3; 2025-04 | penguin 0.8 GiB, kestrel, linnet, wren | loads (bf16 and float32) |
| Qwen/Qwen3.5-0.8B | 2fc06364 | 1.7 GB | Qwen3.5; 2026-02 | penguin 1.0 GiB, kestrel, linnet, wren | loads in bf16; float32 refused by its own kernel (below) |
| Qwen/Qwen3-8B (two caches) | b968826d | 16 GB | Qwen3; 2025-04 | penguin 10.3 GiB, kestrel, linnet, wren | 16.4 GB of bf16 is over the card: loads with `--cpu-offload-gb 6` |
| google/gemma-4-12B-it | 43c9d014 | 23 GB | Gemma 4; 2026-05-23 | penguin does not fit (18.1 GiB at 4,096 tokens); kestrel 9.1, linnet 7.7, wren 6.3 GiB | loads with `--cpu-offload-gb 12` (about 1 token a second) |
| glyd/gemma-4-12B-kestrel, glyd/gemma-4-12B-wren (wren in two caches) | a51ee066, 3fd0b764 | 10 GB, 7.2 GB | packs of the above | what `serve google/gemma-4-12B-it:LEVEL` loads | not a format vLLM reads |
| glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren | c9478826 | 18 GB | Nemotron-H; date not in our notes | the release itself is not in the cache, so `fit` has only the pack's name: "none fits" (see finding 4) | not a format vLLM reads; the release is not there |
| a Qwen3.5-9B pack of a level name since retired (an October cache) | 073a2132 | 5.8 GB | Qwen3.5; 2026-02 | not run | not a format vLLM reads |
| baidu/Unlimited-OCR-2 (fetched for this record, below) | cb16b920 | 6.7 GB | Unlimited OCR; date not in our notes | penguin 3.7 GiB, kestrel 2.2, linnet 1.9, wren 1.6 GiB | its config does not parse (below) |
| Glyd's own packed copies under the home (`~/.cache/glyd/engine`): Qwen3-0.6B and Qwen3-8B at penguin, gemma-4-12B-it at linnet and kestrel | | 1.5 to 10 GB | made by earlier runs from the releases above | not used: each start here packed into its own directory | not a format vLLM reads |
| GGUF: Nemotron-3.5-Lightning Q4_K_M, gemma-4-12B-it Q6_K, gemma-4-12B-it-qat Q4_0 | | 25, 9.8, 7.0 GB | llama.cpp's quantizations | not run | llama.cpp's files |

None of the releases that were on the machine is under six months old today (the newest, gemma-4-12B-it, is eleven days past it), so the three lossless
comparisons are of older families: they check the engine's kernels and its tokenizer on real weights, not a family in scope.

## Method

- Prompts: `prompts.jsonl` (`scripts/mkprompts.sh`), eight: four plain completions (5, 13 to 18 and about 1,700 tokens; the long one is the first 6,000
  bytes of `docs/quality.md` at the commit) and four chats through the model's own template (one turn, a system message, three turns, and a document of
  about 1,700 tokens to summarise). Each engine is sent the same JSON (`scripts/ask.sh`): `temperature: 0`, `max_tokens: 64`, `seed: 0`, five
  log-probabilities a place, `return_token_ids`, `return_tokens_as_token_ids`. Nothing else is set: thinking, stops and templates are each engine's default.
- Compared (`scripts/compare.sh`, `scripts/stats.sh`, both jq): the prompt's token ids; the made tokens place by place; and at every place both engines
  reached with the same tokens before it (up to and including the first place they differ) the likeliest token and the log-probabilities of the tokens both
  list. After the first differing place the engines read different text, so nothing after it is compared: "places compared" is less than 512 a pair.
- Tolerance, fixed before any Glyd figure was looked at: vLLM runs these checkpoints in bf16, so its own distance from exact arithmetic is measured by
  running it again in float32 on the same prompts, and Glyd at penguin is held to that: against the float32 run, no log-probability further off than
  vLLM's bf16 run's largest. That figure came out at 0.3117 nat (Qwen3-0.6B, the only model vLLM ran in float32). A different best token is expected
  where the reference's two likeliest are within the noise, and is shown with both margins.
- Set only after the figures were seen, so not a bar: two bf16 runs (Glyd and vLLM in bf16) can each be 0.3117 from exact, so up to 0.6234 from each
  other. It is given beside the figures below and nothing is called a pass by it.
- Both engines' logits come out in bf16: the log-probabilities of a place differ between tokens by multiples of 0.125 on the small models and of 0.25 on
  Qwen3-8B (the spacing of bf16 at logits of 16 to 32 and of 32 to 64), in Glyd's replies as in vLLM's. A margin of 0 is two logits equal in bf16.

## Lossless: Glyd at penguin against vLLM

`compare-q3.txt`, `compare-q35.txt`, `compare-q8.txt` (each prompt's line; the first lines are these totals). Differences in nats, absolute.

| Model | A | B | Prompt ids the same | All 64 tokens the same | Likeliest the same / places | Mean | 99th percentile | Largest |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | vLLM float32 | vLLM bf16 | 8/8 | 4/8 | 326/330 | 0.0481 | 0.2221 | 0.3117 |
| Qwen3-0.6B | vLLM float32 | Glyd penguin | 8/8 | 3/8 | 344/349 | 0.0504 | 0.2260 | **0.3132** |
| Qwen3-0.6B | vLLM bf16 | Glyd penguin | 8/8 | 4/8 | 382/386 | 0.0608 | 0.2500 | 0.3750 |
| Qwen3.5-0.8B | vLLM bf16 | Glyd penguin | 8/8 | 4/8 (finding 1) | 318/319 | 0.0413 | 0.2496 | 0.3749 |
| Qwen3-8B | vLLM bf16, 6 GB of it on the host | Glyd penguin | 8/8 | 5/8 | 413/416 | 0.0800 | 0.5000 | **0.7500** |

- Against float32 Glyd's largest difference is 0.3132, over the 0.3117 fixed beforehand by 0.0015 nat (two prompts: `chat-system` 0.3120, `chat-long`
  0.3132; the other six are under it). The tolerance is the largest of 1,632 differences of one run, and the two distributions are otherwise the same
  (mean 0.0504 against 0.0481, 99th percentile 0.2260 against 0.2221). Recorded as over; the tolerance is not moved.
- Qwen3-8B against vLLM in bf16: the largest difference is 0.75 (`c-long`, place 41) and three prompts are over 0.6234 or at it (`c-code` 0.6250, `c-long`
  0.7500, `chat-long` 0.6250). There is no float32 run of this model to say what vLLM's own noise is at this size (32 GB), and its logits are spaced
  0.25 where the small models' are 0.125: in steps of the logits the largest is 3, as on the small models (0.375 of 0.125). Not judged here.
- Where the largest differences are: on tokens far below the best. Qwen3-8B `c-long` place 41: the best token has log-probability 0.0 in both and the
  next four -19.0 to -20.125 (vLLM) against -19.625 to -20.875 (Glyd). Qwen3-8B `c-code` place 22: best -0.00004 against -0.00006, the next -10.25
  against -9.75. Qwen3-0.6B `chat-long` place 43: best -0.0025 (float32), -0.0025 (vLLM bf16), -0.0032 (Glyd); the next -6.44, -6.50, -6.13.
- Every place where the best token differs, lossless (reference's margin between its two likeliest; Glyd's; all in nats):

| Model, reference | Prompt | Place | Reference's margin | Glyd's margin |
| :--- | :--- | ---: | ---: | ---: |
| Qwen3-0.6B, vLLM float32 | c-short | 5 | 0.0215 | 0 |
| | c-list | 48 | 0.0651 | 0 |
| | c-long | 54 | 0.0066 | 0 |
| | chat-short | 39 | 0.0375 | 0.125 |
| | chat-system | 6 | 0.0113 | 0 |
| Qwen3-0.6B, vLLM bf16 | c-list | 48 | 0.125 | 0 |
| | c-long | 39 | 0 | 0.125 |
| | chat-short | 20 | 0 | 0.125 |
| | chat-system | 19 | 0.25 | 0.125 |
| Qwen3.5-0.8B, vLLM bf16 | c-long | 3 | 0 | 0.125 |
| Qwen3-8B, vLLM bf16 | chat-short | 29 | 0.25 | 0 |
| | chat-system | 14 | 0.25 | 0 |
| | chat-long | 50 | 0.25 | 0.25 |

  vLLM in bf16 leaves its own float32 run at four places of the same kind (float32 margins 0.0215, 0.0529, 0.0518, 0.0113). The largest reference margin
  at a Glyd divergence is 0.25 nat: one or two steps of the bf16 logits (Qwen3-0.6B `chat-system` place 19, two steps of 0.125; Qwen3-8B, one step of
  0.25). No divergence has a margin beyond that.

## The lossy levels (reported, not judged)

Against Glyd's own penguin run and against vLLM in bf16, the same prompts. The lossy levels change the weights by design; the bar for publishing a level is
`docs/quality.md`'s suite, not this table. Fewer places are compared because the runs part earlier.

| Model | Level | Against | All tokens the same | Likeliest the same / places | Mean | Median | Largest |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | kestrel | penguin | 1/8 | 164/171 | 0.263 | 0.187 | 1.869 |
| | | vLLM bf16 | 1/8 | 145/152 | 0.251 | 0.182 | 1.750 |
| | linnet | penguin | 0/8 | 125/133 | 0.482 | 0.250 | 4.125 |
| | | vLLM bf16 | 0/8 | 141/149 | 0.485 | 0.266 | 4.312 |
| | wren | penguin | 0/8 | 139/147 | 0.958 | 0.625 | 8.562 |
| | | vLLM bf16 | 0/8 | 139/147 | 0.941 | 0.625 | 8.562 |
| Qwen3.5-0.8B | kestrel | penguin | 3/8 | 192/197 | 0.173 | 0.124 | 1.250 |
| | | vLLM bf16 | 2/8 | 204/209 | 0.163 | 0.123 | 1.138 |
| | linnet | penguin | 2/8 | 126/132 | 0.291 | 0.187 | 2.562 |
| | | vLLM bf16 | 1/8 | 134/140 | 0.272 | 0.187 | 2.000 |
| | wren | penguin | 1/8 | 112/119 | 0.777 | 0.537 | 5.242 |
| | | vLLM bf16 | 1/8 | 108/115 | 0.798 | 0.598 | 5.242 |
| Qwen3-8B | kestrel | penguin | 1/8 | 294/301 | 0.275 | 0.167 | 2.375 |
| | | vLLM bf16 | 2/8 | 324/330 | 0.260 | 0.129 | 2.125 |
| | linnet | penguin | 0/8 | 206/214 | 0.514 | 0.373 | 4.375 |
| | | vLLM bf16 | 0/8 | 207/215 | 0.534 | 0.375 | 4.688 |
| | wren | penguin | 0/8 | 216/224 | 0.904 | 0.503 | 9.720 |
| | | vLLM bf16 | 0/8 | 241/249 | 0.896 | 0.503 | 9.470 |
| gemma-4-12B-it (7 prompts: finding 3) | kestrel | vLLM bf16, 12 GB of it on the host | 4/7 | 146/149 | 0.716 | 0.407 | 4.864 |
| | linnet | vLLM bf16 | 3/7 | 83/87 | 0.708 | 0.500 | 5.896 |
| | wren | vLLM bf16 | 3/7 | 130/134 | 1.475 | 0.830 | 6.775 |

gemma-4-12B-it has no penguin run on this card, so its levels have only the reference to stand against (`compare-g12.txt`; kestrel and wren are the
published packs, linnet was packed here). Its kestrel is further from the reference than Qwen3-8B's kestrel is (mean 0.716 against 0.260), and three of its
seven prompts part from the reference at the first token, where the reference's margin is 1.875 (`c-short`), 1.4375 (`c-long`) and 0.375 (`chat-long`).
Reported as measured: whether that is the level's cost on this model or something else cannot be told without a lossless run of it.

## Findings

1. **Qwen3.5-0.8B: a chat's reply runs past the end of its turn.** vLLM stops the three short chats at `<|im_end|>` (248046): 4, 41 and 14 tokens. Glyd
   makes the same tokens up to and including it, then two more, a line feed (198) and `<|endoftext|>` (248044), and stops there: 6, 43 and 16 tokens,
   `usage.completion_tokens` two higher, and the reply's content ends in a line feed (`"361\n"` where vLLM answers `"361"`). The release at this revision
   has no `generation_config.json`; its `config.json` has `eos_token_id: 248044` and its `tokenizer_config.json` has `eos_token: "<|im_end|>"`. vLLM ends at
   the tokenizer's end token as well as the config's; Glyd at the config's only. Qwen3-0.6B, whose `generation_config.json` lists both, is not affected.
2. **baidu/Unlimited-OCR-2 does not load at penguin** (next section).
3. **Gemma 4, a chat with a system message: Glyd feeds one token fewer than vLLM.** `chat-system` is 36 tokens in vLLM and 35 in Glyd: vLLM has token 236743 (a space) between the system message's last token and `<turn|>`
   (vLLM: `... 13315, 236761, 236743, 106, 107, 105, 2364 ...`; Glyd: `... 13315, 236761, 106, 107, 105, 2364 ...`).
   The release's template writes `content | trim` for a system message that is a string and `text | trim + ' '` for each part of one that is a list of
   parts; vLLM's log says it hands this template messages as parts ("content format ... 'openai'"), Glyd hands it the string. The other seven prompts' ids
   are the same, the other three chats among them. Which of the two a client should get is a question for the template's authors; the engines differ.
4. **`fit` of a pack repository by its own name treats the pack as a release.** `fit glyd/gemma-4-12B-wren` answers "Plan: kestrel (23.1 bits)" with
   penguin, kestrel, linnet and wren lines for the wren pack, and `fit glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren` answers that it "needs about
   17.4 GiB of GPU memory at penguin" (`fit.txt`). With the release's own name and only the pack in the cache, offline, `fit` says the model is not found.
5. vLLM 0.30.0 refuses `--dtype float32` for Qwen3.5-0.8B ("ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16."), so that
   model's reference is bf16 only. Not a Glyd finding; it is why its row has no float32 line.

## baidu/Unlimited-OCR-2, text prompts

Fetched for this record with the owner's approval, the one download made: `scripts/pull.sh` (`glyd-engine pull baidu/Unlimited-OCR-2`, no token, into the
GPU job's Hub cache): 6,698,713,229 bytes in 46 s, 273 GB free on the disk before and 266 GB after (`pull.log`). Revision cb16b920.

`fit` plans it at every level (penguin 3.7 GiB of weights, 7.8 GiB in all at 32,768 tokens of context; `fit.txt`). Prompts: `prompts-doc.jsonl`
(`scripts/mkprompts_doc.sh`), three plain texts of 213, 2,250 and 10,124 tokens, the first bytes of three of the repository's documents. The release reads
a local window of 128 positions and 12 remote blocks of 32, so the two longer prompts have remote blocks chosen and dropped (2,250 tokens are 70 blocks,
10,124 are 316). Images were not tried: they are refused by design.

- **Penguin does not load.** `serve baidu/Unlimited-OCR-2:penguin` packs the release ("Packed in 3s (4.3 GB)"), prints its plan and then ends with
  `no tensor model.layers.1.mlp.experts.0.gate_proj.weight and no pack model.layers.1.mlp.experts.0.gate_proj.` (`doc-load.txt`). The release has that
  tensor, and the pack Glyd wrote has a pack entry of that name holding it (`glyd.json`: pack `model.layers.1.mlp.experts.0.gate_proj`, layout `mma`,
  tensors `...gate_proj.weight` and `...up_proj.weight`; the file has `...gate_proj.glyd_data`, `glyd_blocks`, `glyd_block_base`). A second start says the
  packed copy "is of a format this glyd does not read", packs it again and ends the same way. So the lossless level of this release has not run; the
  small-model checks of the family did not go through a pack.
- **Kestrel, linnet and wren load and serve; no request was refused** (27 timed requests, all HTTP 200, and 9 with log-probabilities, all answered). `doc-time.txt`
  (`scripts/time.sh`: streamed, 128 new tokens, three runs each; first token from the request's start, tokens a second after the first token):

| Level | GPU memory in use, model loaded (305 MiB before) | The plan's sum at 32,768 tokens | 213 tokens: first token, tokens/s | 2,250 tokens | 10,124 tokens |
| :--- | ---: | ---: | :--- | :--- | :--- |
| kestrel | 5,497 MiB | 2.2 + 2.1 + 1.2 = 5.5 GiB (5,632 MiB) | 0.0133 to 0.0141 s, 433 | 0.0784 to 0.0790 s, 352 | 0.6015 to 0.6027 s, 222 |
| linnet | 5,139 MiB | 1.9 + 2.1 + 1.2 = 5.2 GiB (5,325 MiB) | 0.0131 to 0.0136 s, 452 | 0.0770 to 0.0777 s, 364 | 0.5966 to 0.5973 s, 227 |
| wren | 4,805 MiB | 1.6 + 2.1 + 1.2 = 4.9 GiB (5,018 MiB) | 0.0130 to 0.0138 s, 584 (58 tokens, then it ended) | 0.0771 to 0.0774 s, 377 | 0.5958 to 0.5969 s, 232 |

  The memory in use is under the plan's sum at each level, counting the 305 MiB that was in use before. `fit` predicted 827, 907 and 1,004 tokens a second
  "at about 1,000 positions"; measured at 213 positions 433 to 584 and at 2,250 positions 352 to 377.
- The levels against each other (there is no penguin run to stand against; `compare-doc.txt`): the three runs part within the first nine tokens on every
  prompt (kestrel and linnet at places 8, 3 and 5; kestrel and wren at 1, 3 and 3). Mean difference of the log-probabilities up to there: 0.308
  (kestrel, linnet; 74 values), 0.510 (kestrel, wren; 33).
- Tokenizer: the prompt ids Glyd feeds are the `tokenizers` library's own for the release's `tokenizer.json` (0.23.2, `encode(text,
  add_special_tokens=True)`) on all three prompts, 213, 2,250 and 10,124 ids.
- **The reference cannot load it.** vLLM 0.30.0 has the model class (`UnlimitedOCRForCausalLM`) but ends while reading the config, with or without
  `--trust-remote-code` and with `--hf-overrides '{"max_position_embeddings": 131072}'`: `'UnlimitedOCRConfig' object has no attribute
  'max_position_embeddings'`, raised from transformers 5.18.0's `standardize_rope_params` (`doc-load.txt`). The release's config was written with
  transformers 4.52.1. A pair of vLLM and transformers in which vLLM's own config class for this model loads is what is needed; which pair that is cannot
  be told from this machine, and nothing was installed or upgraded.
- **Glyd's GPU kinds against Glyd's CPU reference on the real weights**: `glyd-engine kindcheck unlimited-ocr-2 --dir SNAPSHOT` reads the release's
  own tensors (no pack) and holds each block's GPU result to the CPU reference's (`scripts/dev.sh`; `doc-kindcheck-*.txt`). It takes a prompt of at most
  64 tokens (a prompt of 1,024 is refused: "a chunk of 64 and a cache of 256"), which is inside the local window of 128: **no remote block is read in this
  check, so the release's block size with its real weights is still not covered where blocks are chosen and dropped.**

| Run | Seconds | Result | Worst of each kind (bound) |
| :--- | ---: | :--- | :--- |
| 48 random tokens, 4 steps (the default) | 19.6 | **FAIL**: 60 of 61 comparisons within bounds; `L1 B3` (MoE) has 4 of its 52 rows past the bound near a tie (margins 1.4e-4 to 2.6e-3), more than the one in sixteen the check allows | attention 6.16e-3 (2e-2), MLP 3.96e-3 (1e-2), MoE 1.24e-2 (2e-2), residual 6.51e-3 (2e-2) |
| 64 random tokens, 4 steps | 19.9 | PASS, 61 of 61; 11 MoE rows past the bound near a tie and not compared | attention 7.59e-3, MLP 3.14e-3, MoE 1.72e-2, residual 6.71e-3 |
| the first 64 tokens of the 213-token prompt, the next 4 as the steps (`--sequence --tokens`) | 31.5 | PASS, 61 of 61; 3 MoE rows near a tie | attention 6.70e-3, MLP 3.04e-3, MoE 6.17e-3, residual 5.49e-3 |

  The check prints differences over the reference's largest magnitude a block, not a KL of the logits; the head's line is 2.70e-3 to 2.92e-3 against a
  bound of 1e-2 in the default run.

## What was not compared, and what would allow it

- gemma-4-12B-it at penguin: does not fit 16 GB (18.1 GiB at 4,096 tokens). No download changes that on this card.
- Unlimited-OCR-2 against a reference: needs a vLLM and transformers pair that reads its config (above); the version is not known here. Its penguin level
  needs the loading failure fixed first.
- Any family released in the last six months, lossless, on this card: none is on the machine but Unlimited-OCR-2. Nothing further was fetched.
- Nemotron-3.5-Lightning: only Glyd's wren pack (18 GB) and a Q4_K_M GGUF are there, not the release (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`,
  huggingface.co; its size is not in the cache's records). With the release Glyd could be planned for it and vLLM tried with part of it on the host;
  without it there is no pair of runs on the same weights.
- A float32 reference for Qwen3.5-0.8B (vLLM's kernel refuses it) and for Qwen3-8B (32 GB).

## Files

- `prompts.jsonl`, `prompts-doc.jsonl`: the prompts.
- `compare-q3.txt` (Qwen3-0.6B), `compare-q35.txt` (Qwen3.5-0.8B), `compare-q8.txt` (Qwen3-8B), `compare-g12.txt` (gemma-4-12B-it), `compare-doc.txt`
  (Unlimited-OCR-2): every pair's totals and each prompt's line (`scripts/summary.sh`).
- Not in the tree (raw outputs go with the pull request, `benchmarks/README.md`): each run's token ids, made tokens with their five log-probabilities
  (`ask.sh`'s `RUN.ids.jsonl` and `RUN.gen.jsonl`, what `compare.sh` reads) and raw replies. Every run of a model fed the same prompt ids as the others,
  but gemma's (finding 3).
- `runs.log`: each start's time, the containers and GPU memory before it, the memory with the model loaded and after. `fit.txt`. `pull.log`.
  `doc-time.txt`, `doc-load.txt`, `doc-kindcheck-48.txt`, `-64.txt`, `-seq64.txt`, `-1024.txt`.
- `scripts/`: `build.sh`; `session.sh` (one server under the lock, the prompts, the server stopped) with `ask.sh`; `small_all.sh`, `big_all.sh`,
  `gemma_all.sh`, `doc_all.sh` (the runs of this record in order); `compare.sh`, `stats.sh`, `summary.sh`; `fit.sh`, `pull.sh`, `time.sh`, `dev.sh`.

Discarded: nothing that ran to its end. The first build did not compile, because the copy of the source to the machine had left a directory out; the source
was copied again and built. Each run is one pass of each prompt: at temperature 0 with one user a second pass gives the same tokens, which the three timed passes of
the document prompts also show in their token counts.
