# ibm-granite/granite-4.2-3b: Glyd against vLLM and llama.cpp on the release's own weights, RTX 4080 SUPER (2026-12-04)

The first comparison of a release under six months old (2026-08-07, Apache-2.0) between Glyd and two independent engines, and the first time a real GGUF
file was given to Glyd. The method is the record of 2026-12-03's (`../rtx4080s-real-models-vs-vllm-2026-12-03`): the same eight prompts, greedy, 64 new
tokens, five log-probabilities a place. Nothing in the engine was changed; what differs is written down as found.

Corrected 2026-12-06: this record gave the release's date as 2026-08-25. The Hub's repository was created on 2026-08-07 (its API's `createdAt`,
2026-08-07T16:26:43Z), the date the speed table of 2026-12-05 and the model survey give; nothing measured here depends on it.

**Result. The release loads and serves at penguin, kestrel, linnet and wren; no request was refused. At penguin Glyd feeds the same token ids as vLLM and
as llama.cpp on 8 of 8 prompts, ends the three short chats at the same token, and makes the same 64 tokens on 5 of 8 prompts against each; the likeliest
token is the same at 224 of 227 places against vLLM in bf16 and at 253 of 256 against llama.cpp on the bf16 GGUF, and every place where it is not is a
tie or within 0.19 nat in the reference (the logits' own spacing is 0.125). The two references agree with each other no better (4 of 8, 200 of 204).
The largest difference of a log-probability is 0.75 nat against vLLM and 0.73 against llama.cpp, over the 0.3117 taken from the earlier record; the
references are 0.86 from each other. Three things were found: (1) the GGUF file is refused, so Glyd on the GGUF was not compared; (2) the layer check on
the real weights with 800 real tokens fails, five attention blocks' decode steps past the bound (up to 3.39e-2 against 2e-2), while 800 random rows pass;
(3) `fit` predicts 94 tokens a second (85 to 104) at penguin and 126 were measured. vLLM in float32 does not fit this card, so the tolerance is not
this model's own.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Ubuntu 26.04.1, kernel 7.0.0-44. Date:
2026-12-04, 14:53 to 15:13 UTC. Every start took the machine's GPU lock, one engine on the card at a time.

Load, as recorded at each start and end (`runs.log`): no container but the session's own ran during any session. From 14:56 to some time between 14:59:56
and 15:06:32 a test binary of a CI job on one of the machine's CPU runners held 252 MiB of the card (565 MiB in use before each start in place of 305),
and the one-minute load average was 4.97 to 10.91; that covers every session of `scripts/all.sh` and the start of the first layer check. The penguin, vLLM
and llama.cpp sessions were therefore run once more after it had ended (`scripts/again.sh`: 305 MiB before, load 1.84 to 2.57): the same tokens and
log-probabilities to the last digit, and the same speeds (below).

Engines:

- Glyd: main at 839abe3a6, built on the machine in the GPU job's image (`scripts/build.sh`: `cargo build --release --locked --offline -p glyd-engine`,
  `GLYD_ENGINE_ARCHS=89`, no LTO; sha256 of the binary 225aabb08752a397...). `glyd-engine serve ibm-granite/granite-4.2-3b:LEVEL --users 1 --ctx 8192 --no-draft`.
- vLLM 0.30.0 with torch 2.13.0, transformers 5.18.0, as installed on the machine (its Python environment, read only, in the same image;
  `VLLM_USE_FLASHINFER_SAMPLER=0`, `VLLM_PLUGINS=none`). `--dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20` (the
  config's length is 131,072).
- llama.cpp build 12637 with CUDA, as built in the CI cache: `llama-server -m granite-4.2-3b-bf16.gguf -ngl 99 -c 8192 -np 1 --jinja`.

Nothing was installed or upgraded on the machine.

## The downloads

`scripts/pull.sh`, `pull.log`; both public, no token, into the work directory's own Hub cache and GGUF directory (not the CI job's cache):

| What | How | Bytes | Seconds |
| :--- | :--- | ---: | ---: |
| `ibm-granite/granite-4.2-3b`, revision 4e9c275e (two bf16 safetensors shards, tokenizer, config, `chat_template.jinja`) | `glyd-engine pull` | 7,329,258,792 | 52 |
| `granite-4.2-3b-bf16.gguf` of `ibm-granite/granite-4.2-3b-GGUF` (sha256 8aad15f3...) | curl, the Hub's file URL | 7,323,461,152 | 48 |

Free on the disk: 270 GB before the work, 267 GB after the build's copy of the toolchain, 256 GB after the two downloads, 245 GB at the end of the runs
(the four packs, the build, the layer check's scratch), 273 GB after the work directory was deleted: both downloads, the four packs made from the release,
the build and the toolchain's copy. Nothing of the CI cache was written or removed.

The release's config: `GraniteForCausalLM`, 40 layers, width 2,560, 40 heads over 8 key-value heads, vocabulary 100,352, `attention_multiplier` 0.015625,
`embedding_multiplier`, `residual_multiplier` and `logits_scaling` all 1.0: of Granite's four multipliers only the attention's is exercised by this
release. Its `generation_config.json` has `do_sample: true`, temperature 1.0, top-p 0.95; every request here sets `temperature: 0`.

## Method

- Prompts: `prompts.jsonl`, the earlier record's file byte for byte: four plain completions (5, 17, 15 and 1,742 tokens with this tokenizer) and four
  chats through the model's own template (29, 32, 46 and 1,749 tokens: one turn, a system message, three turns, a document to summarise).
- Requests (`scripts/ask.sh`; `scripts/ask_llama.sh` for llama.cpp): `temperature: 0`, `max_tokens: 64`, `seed: 0`, five log-probabilities a place.
  The template thinks unless told not to (`enable_thinking`, default true): every chat is sent `chat_template_kwargs: {"enable_thinking": false}` in
  all three engines. Nothing else is set.
- Prompt token ids: Glyd and vLLM return them (`return_token_ids`). llama.cpp renders the template itself and does not return them: the chat's text is
  taken from its `/apply-template` and its ids from `/tokenize` (special tokens added and parsed), and the count is held against the reply's
  `usage.prompt_tokens` (the same on 8 of 8).
- Compared (`scripts/compare.sh`, `scripts/stats.sh`, `scripts/summary.sh`, all jq; `compare.txt`): the prompt's ids; the made tokens place by place; and
  at every place both engines reached with the same tokens before it, up to and including the first place they differ, the likeliest token and the
  log-probabilities of the tokens both list.
- Tolerance, fixed before any Glyd figure was looked at. The earlier record's is the reference's own bf16 run against its own float32 run. Here vLLM in
  float32 does not fit the card (`vllm-float32.txt`: the weights load at 13.74 GiB and its start then ends out of memory at 15.25 GiB of the card's 15.57,
  at `--gpu-memory-utilization` 0.945 and 0.92 with `--max-model-len 2048`; two earlier starts asked for more than was free). So there is no float32 run
  of this model, and the earlier record's figure is used as it stands: **0.3117 nat**, measured there on Qwen3-0.6B, another model, against a float32
  reference. Here it is set against bf16 references, which is stricter than it was measured for: two bf16 runs can each be that far from exact. It is
  not moved.
- Both Glyd's and vLLM's log-probabilities of a place differ between tokens by multiples of 0.125 (bf16 logits of 16 to 32); llama.cpp's are not on that
  grid. A margin of 0 is two logits equal in bf16.

## Glyd on the release

`fit.txt` (`scripts/fit.sh`): the plan is penguin at 32,768 tokens of context, 9.1 GiB of the card's 14.8 GiB free; every level is planned.
`serve` at 8,192 tokens, one user (`runs.log`, `time.txt`; `scripts/time.sh`: the four completion prompts streamed, 128 new tokens, three runs each;
tokens a second after the first token):

| Level | First start: seconds to the first answer (packing) | A later start | GPU memory with the model loaded, less what was in use before | The plan's sum at 8,192 tokens | Tokens/s at 5 to 17 tokens | At 1,742 tokens | `fit`'s prediction "at about 1,000 positions" |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| penguin | 7.5 (packed in 5 s, 5.4 GB) | 2.3, 2.3 | 6,043 MiB (6,046 on the quiet card) | 4.6 + 0.6 + 1.2 = 6.4 GiB (6,554 MiB) | 126.1 to 126.3 | 120.8 to 121.0 | 94 (85 to 104) |
| kestrel | 8.6 (6 s, 3.0 GB) | not run | 4,283 MiB | 2.8 + 0.6 + 1.2 = 4.6 GiB (4,710 MiB) | 190.2 to 190.3 | 178.1 to 178.2 | 180 (162 to 198) |
| linnet | 10.6 (8 s, 2.5 GB) | not run | 3,823 MiB | 2.4 + 0.6 + 1.2 = 4.2 GiB (4,301 MiB) | 215.3 to 215.5 | 200.9 | 201 (181 to 222) |
| wren | 12.7 (11 s, 2.1 GB) | not run | 3,363 MiB | 1.9 + 0.6 + 1.2 = 3.7 GiB (3,789 MiB) | 247.1 to 247.5 | 228.4 | 229 (206 to 252) |

- The memory in use is under the plan's sum at each level (by 426 to 511 MiB).
- The first token of the 1,742-token prompt came 0.157 to 0.160 s after the request at every level (about 11,000 prompt tokens a second; `fit` says about
  9,033), and 0.010 to 0.014 s on the second and third runs, whose prompt was already read.
- The references, the same timing: vLLM in bf16 91.7 to 91.8 tokens a second at the short prompts and 90.6 to 90.7 at 1,742 tokens, ready 45.1 s and
  24.0 s after its container started, 14,764 MiB in use (it takes its fraction of the card whole); llama.cpp 91.4 to 92.0 and 89.5 to 89.8, ready in 2.4 and
  3.4 s, 7,499 MiB. Reported as measured, one user; not a speed comparison under load.
- The three short chats end where the references end them: 2, 26 and 11 tokens, the last 100257, `finish_reason: stop`; the replies' texts are the same
  (`"391"` to 17 times 23).

## Lossless: Glyd at penguin against vLLM in bf16 and against llama.cpp on the bf16 GGUF

`compare.txt`. Differences in nats, absolute.

| A | B | Prompt ids the same | All tokens the same | Likeliest the same / places | Mean | Median | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM bf16 | llama.cpp bf16 GGUF | 8/8 | 4/8 | 200/204 | 0.0639 | 0.0455 | 0.3300 | 0.8597 |
| vLLM bf16 | Glyd penguin | 8/8 | 5/8 | 224/227 | 0.0804 | 0.0624 | 0.3750 | **0.7500** |
| llama.cpp bf16 GGUF | Glyd penguin | 8/8 | 5/8 | 253/256 | 0.0661 | 0.0445 | 0.3322 | **0.7347** |
| Glyd penguin | Glyd penguin, a second and a third start | 8/8 | 8/8 | 359/359 | 0 | 0 | 0 | 0 |
| vLLM bf16 | vLLM bf16, a second start | 8/8 | 8/8 | 359/359 | 0 | 0 | 0 | 0 |
| llama.cpp | llama.cpp, a second start | 8/8 | 8/8 | 359/359 | 0 | 0 | 0 | 0 |

- **Over the tolerance.** Glyd's largest difference is 0.7500 against vLLM (`c-list`, place 62) and 0.7347 against llama.cpp (`c-code`, place 38), both
  over 0.3117; against vLLM six of the eight prompts have a place over it (0.3125 to 0.7500; `c-long` 0.2002 and `chat-short` 0.2500 are under), against
  llama.cpp six (0.3064 and 0.2907 are under). Recorded as over; the figure is not moved. What stands beside it, set after the figures were seen and so
  not a bar: the two references are 0.8597 from each other on the same weights (`c-code`, place 38), and Glyd's mean and 99th percentile against
  llama.cpp (0.0661, 0.3322) are the two references' own against each other (0.0639, 0.3300).
- Where the largest are: on tokens far below the best. `c-list` place 62: the best token (1591) has log-probability 0 in vLLM and in Glyd, the next four
  -11.75, -13.25, -14.25, -15.25 in vLLM and -12.5, -13.875, -14.875, -15.625 in Glyd. `c-code` place 38: the best (16) is 0 in all three; the next two
  are -13.5 and -13.5 in vLLM, -12.64 and -13.43 in llama.cpp, -13.25 and -13.375 in Glyd.
- Every place where the best token differs (the reference's margin between its two likeliest; Glyd's; nats):

| Reference | Prompt | Place | Reference's margin | Glyd's margin | What the other reference does there |
| :--- | :--- | ---: | ---: | ---: | :--- |
| vLLM bf16 | c-short | 18 | 0 | 0.125 | llama.cpp makes Glyd's token (margin 0.137) |
| | c-long | 9 | 0 | 0.125 | llama.cpp makes a third token (margin 0.012) |
| | chat-long | 30 | 0 | 0.125 | llama.cpp makes Glyd's token (margin 0.137) |
| llama.cpp | c-list | 40 | 0.0183 | 0 | vLLM has the same tie (margin 0) and makes Glyd's token |
| | c-long | 9 | 0.0117 | 0.125 | vLLM makes a third token (margin 0) |
| | chat-long | 37 | 0.1837 | 0 | vLLM had parted from both at place 30 |

  Against vLLM every one is a tie in the reference. Against llama.cpp the widest is 0.1837 nat (`chat-long` place 37: llama.cpp gives its choice -0.722
  and Glyd's -0.906; Glyd gives both -0.820, a tie), one and a half steps of the logits' spacing. No divergence has a margin beyond that. The two references
  part from each other at four places of the same kind (`c-short` 18, `c-list` 40, `c-long` 9, `chat-long` 30; vLLM's margin 0 at each).

## The lossy levels (reported, not judged)

The lossy levels change the weights by design; the bar for publishing a level is `docs/quality.md`'s suite, not this table. All fed the same prompt ids.

| Level | Against | All tokens the same | Likeliest the same / places | Mean | Median | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| kestrel | penguin | 3/8 | 170/175 | 0.270 | 0.132 | 2.250 |
| | vLLM bf16 | 3/8 | 164/169 | 0.243 | 0.125 | 2.375 |
| linnet | penguin | 3/8 | 164/169 | 0.480 | 0.312 | 4.873 |
| | vLLM bf16 | 3/8 | 168/173 | 0.473 | 0.282 | 4.873 |
| wren | penguin | 2/8 | 50/56 | 1.036 | 0.750 | 5.677 |
| | vLLM bf16 | 2/8 | 50/56 | 1.034 | 0.748 | 5.500 |

## The GGUF file in Glyd

**It is refused; nothing of it ran.** `fit` and `serve` of `granite-4.2-3b-bf16.gguf` both end with (`fit.txt`, `gguf.txt`; `fit` exits 3):

```
glyd: GGUF architecture granite: no family the engine runs has this GGUF form.
  Run the model's Hugging Face checkpoint (safetensors) instead
```

The file's header says `general.architecture: granite`, with the keys `granite.block_count`, `granite.context_length`, `granite.embedding_length`,
`granite.feed_forward_length`, `granite.attention.head_count`, `granite.attention.head_count_kv`, `granite.rope.freq_base`,
`granite.attention.layer_norm_rms_epsilon`, `granite.vocab_size`, `granite.rope.dimension_count`, `granite.attention.scale`, `granite.embedding_scale`,
`granite.residual_scale`, `granite.logit_scale`, and `tokenizer.ggml.pre: granite-docling`. The table of GGUF architectures
(`glyd-engine/src/gguf_arch.rs`) has two rows of the family, both for the architecture key `granite_swa` (Granite Swash, dense and with experts); none
has the key `granite`, the one this file carries. The
changelog's entry for GGUF architectures lists "Granite" among the families whose 16-bit GGUF runs. The pre-tokenizer name is one the engine knows
(`glyd-engine/src/gguf_pre.rs`), and the scale keys are the ones the Swash rows read.

So whether Glyd makes the same tokens from the GGUF as from the safetensors release is not answered here. What this record does hold on the file: llama.cpp
reading it and Glyd reading the release feed the same prompt ids on 8 of 8 prompts and are as close as vLLM and llama.cpp are (the table above), which is
what the same weights in both files would give.

## The layer check on the release's own tensors

`glyd-engine kindcheck granite --dir SNAPSHOT --ctx 1024 --chunk 800 --steps 4` (`scripts/kindcheck.sh`, `scripts/dev.sh`): each block's GPU result
against Glyd's CPU reference, reading the release's tensors (no pack).

| Run | Seconds | Result | Worst of each kind (bound) |
| :--- | ---: | :--- | :--- |
| 800 real tokens as one sequence, the next 4 as the steps (`--sequence --tokens`: the first 804 ids Glyd fed for `c-long`); `kindcheck-real800.txt` | 396.0 | **FAIL**: 5 of 201 bounded comparisons past their bound | attention **3.39e-2** (2e-2), MLP 7.64e-3 (1e-2), residual 6.62e-3 (2e-2) |
| 800 rows made at random, 4 steps; `kindcheck-random800.txt` | 179.4 | PASS, 201 of 201 | attention 1.96e-2 (2e-2), MLP 9.74e-3 (1e-2), residual 5.57e-3 (2e-2) |

- The five are attention blocks, each on its decode steps and not on its prompt rows:

| Block | Prompt rows | Steps | Bound |
| :--- | ---: | ---: | ---: |
| L4 B8 | 8.36e-3 | 3.39e-2 | 2e-2 |
| L5 B10 | 1.56e-2 | 2.79e-2 | 2e-2 |
| L12 B24 | 9.99e-3 | 2.82e-2 | 2e-2 |
| L13 B26 | 1.52e-2 | 2.96e-2 | 2e-2 |
| L15 B30 | 1.28e-2 | 2.39e-2 | 2e-2 |

- The other 35 attention blocks' steps are 1.94e-3 to 1.98e-2 (two of them, at 1.98e-2 and 1.96e-2, are just under the bound); no attention block's
  prompt rows are past it (the largest 1.65e-2). No row was left out as near a tie in either run. The head's line is 2.35e-3 (prompt) and 3.46e-3
  (steps) against 1e-2 in the real run.
- The residual after the last layer, against the reference's own run of the sequence (no bound): 5.15e-2 on the prompt rows and 1.14e-2 on the steps.
- In the random run the attention's worst is 1.96e-2, 0.04e-2 under the bound. The small random model of the family passes this check in CI; this is
  the first run of it on a Granite release.
- What this does and does not say: the check holds each block's GPU output to a float32 CPU reference on the GPU's own input, a figure over the
  reference's largest magnitude on the pass's rows; four decode steps are four rows, where the prompt's pass is 800. The served runs above, which include
  these blocks' decode steps 64 times a prompt, are as close to two outside engines as those are to each other. Whether the five are the kernel's
  decode path with this release's attention scale (1/64 where 1/sqrt(64) is the usual), or the bound on so few rows, is not settled here; nothing was
  changed to find out.

## Findings

1. **A real Granite 4.2 GGUF is refused** (the section above): the architecture key `granite` has no row in the GGUF table, while the changelog says
   Granite's 16-bit GGUF runs. The comparison of Glyd on the GGUF with Glyd on the release could not be made.
2. **The layer check fails on the release's weights with real tokens**: five attention blocks' decode steps at 2.39e-2 to 3.39e-2 of a 2e-2 bound; the
   same blocks' prompt rows, and every block on random rows, are within bounds (the random run's attention at 1.96e-2). Evidence:
   `kindcheck-real800.txt`, `kindcheck-random800.txt`.
3. **Glyd's largest log-probability difference from each reference is over the tolerance carried from the earlier record** (0.7500 and 0.7347 against
   0.3117), on tokens 12 nats and more below the best; the references differ from each other by 0.8597, and no float32 reference of this model could
   be run on this card to give the model's own tolerance. Not judged beyond that.
4. **`fit` underpredicts penguin's speed on this model**: 94 tokens a second (85 to 104) predicted, 126 measured at short prompts and 121 at 1,742
   positions, 21% and 16% over the range's top. The three lossy levels' measured speeds are inside their ranges.
5. vLLM 0.30.0 does not start this model in float32 on a 16 GB card (`vllm-float32.txt`). Not a Glyd finding; it is why there is no float32 row.

Not found, where the earlier record found something: the chats end at the turn's end token as the references' do; the chat with a system message is
fed the same 32 ids by all three engines; the first start packs and loads at every level.

## What the findings were traced to (the same day, the same machine, both files fetched again)

Runs of 15:29 to 16:34 UTC on main at 839abe3a6 with the three changes. The card had 305 MiB in use before each run and no other container ran, but
in the last proof of findings 1 and 2 (16:15 to 16:30): its two sessions and its layer check on the release's tensors ran beside a CI job's container
that held about 900 MiB of the card, and its whole `kindcheck` and `logitscheck` beside another's.

- **Finding 1, the GGUF file.** The table had no row for the architecture `granite`; it has one. `granite-4.2-3b-bf16.gguf` (sha256 8aad15f3...) at
  penguin: the prompt ids and the made tokens with their log-probabilities are the safetensors release's byte for byte on 8 of 8 prompts (`cmp` of
  `ask.sh`'s two files, and `compare.sh`: 359 of 359 places, largest difference 0), and so at kestrel, linnet and wren (each against the release at
  that level). `fit` plans the file as the release. A second family's released file, `LFM3-1.7B-BF16.gguf` of LiquidAI/LFM3-1.7B-GGUF (3,466,626,336
  bytes, sha256 39158a79...; chosen as a release of 2026-10-24 from another publisher, of another layout, whose release's header is on record), was
  read by its row as it stood: it loads and serves at penguin, feeds llama.cpp's prompt ids on 8 of 8 prompts, and has the likeliest token the same at
  129 of the 130 places compared (the one a tie in Glyd, margin 0.015 in llama.cpp; largest log-probability difference 0.32). The made tokens part
  early on every prompt because llama.cpp takes the file's `general.sampling.penalty_repeat` (1.1) as its default and Glyd reads no sampling keys of
  a GGUF: at `c-short` place 2 llama.cpp lists token 597 first and makes its second. Glyd on that file against Glyd on its release was not run (the
  release was not fetched).
- **Finding 2, the layer check.** Not the decode path. Positions 800 to 803 run as rows of a prompt of 804 are as far from the f32 reference as when
  they are decode steps (L5 B10 at 800: 2.79e-2 of its own magnitude as a step, 3.34e-2 as a prompt row; L12 B24 at 802: 5.64e-3 and 3.31e-2), and
  2,758 of the prompt's 32,000 attention rows are past 2e-2 of their own magnitude (the largest 2.20e-1): a prompt's pass is held to its largest row
  (L4 B8: 1.230 at position 1, where the steps' rows are 0.23 to 0.36) and a step is a pass of one row. With the split of 804 and one step, two other
  blocks fail (L3 B6 2.73e-2, L12 B24 5.47e-2). What differs is rounding: the reference was the f32 function, and the engine, like transformers and
  vLLM in bf16, holds the query, key and value products, the probabilities and the output in bf16, and the rotary's cos and sin as bf16 values.

| The reference's attention | 800 real tokens and 4 steps | Prompt rows past 2e-2 of their own magnitude | Worst step |
| :--- | :--- | ---: | ---: |
| f32 (as recorded above) | FAIL, 5 of 201 past the bound | 2,758 of 32,000 (largest 2.20e-1) | 3.39e-2 |
| bf16 products, probabilities and output | FAIL, 1 of 201 (L5 B10) | 569 (1.01e-1) | 2.77e-2 |
| those and the rotary's cos and sin as bf16 values | PASS, 201 of 201 | 22 (3.75e-2) | 8.21e-3 |

  With the last (the change made), no bound moved: attention 1.14e-2 (2e-2), MLP 7.64e-3 (1e-2), residual 6.62e-3 (2e-2) in 430 s; the split of 804
  and one step passes (attention 1.14e-2); 800 random rows pass with attention at 7.84e-3 where it was 1.96e-2; the whole `kindcheck` passes (1,788
  lines, attention 1.26e-2 over 195 comparisons) and the whole `logitscheck` passes (91 lines, none failed; the four Granite cases' reference
  fixtures recorded again). The engine's arithmetic was not changed, so the served tokens above stand.
- **Finding 4, `fit` at penguin.** No calibration record was of a lossless level: the lossless layout's share of the memory rate was a default, 0.72 of
  the packs'. `plancheck` of the four levels (one user, 8,192 tokens of context, the median of 3): penguin 96.3 predicted and 122.7 made at 997 prompt
  tokens, 88.3 and 109.6 at 6,811, the lossy levels within 1.4%. With the two penguin runs among the class's records `fit` says 122 tokens a second
  (110 to 135), and `plancheck` again: penguin 122.1 and 122.7, 109.3 and 109.6; kestrel 180.3 and 182.3; linnet 202.0 and 205.6; wren 229.7 and
  234.0. Still open, seen in the same runs: prompts are said at 9,061 tokens a second and made 11,036 to 11,307 at 997 tokens (9,942 to 10,067 at
  6,811), so `plancheck`'s gate still fails on the prompt rate at 997 tokens. And the first of those `plancheck` runs said 12,839 for prompts: the
  machine's kept runs had multiplied the figure, among them replies whose prompt was already read (0.014 s to the first token of 1,742 tokens).

## What is not held to anything

- The lossy levels' table, the speeds and the times to ready: reported as measured.
- Glyd from the GGUF file: not run (finding 1).
- A float32 reference: not run (finding 5). The 0.3117 is another model's.
- Thinking turned on: every chat here has `enable_thinking: false`; the template's thinking path was not compared.
- Tools, documents and the template's other options; more than one user; contexts past 1,813 tokens.
- The layer check with more than four decode steps, or with the steps of another sequence.

## Files

- `prompts.jsonl`: the prompts. `compare.txt`: every pair's totals and each prompt's line (`scripts/summary.sh`).
- `runs.log`: each start's time, the containers, GPU memory and load before it, the seconds to ready, the memory with the model loaded and after
  (the four starts of vLLM in float32 first, then `all.sh`'s sessions, then `again.sh`'s). `time.txt`. `fit.txt`. `pull.log`. `vllm-float32.txt`.
  `gguf.txt`. `kindcheck-real800.txt`, `kindcheck-random800.txt`.
- Not in the tree (raw outputs go with the pull request, `benchmarks/README.md`): each run's token ids, made tokens with their five log-probabilities
  and raw replies (`ask.sh`'s `RUN.ids.jsonl`, `RUN.gen.jsonl`, `RUN.raw.jsonl`, what `compare.sh` reads), and the servers' logs.
- `scripts/`: `build.sh`, `pull.sh`, `fit.sh`; `session.sh` (one server under the lock, the prompts, the server stopped) with `ask.sh` and
  `ask_llama.sh`; `all.sh` and `again.sh` (the runs in order); `time.sh`; `compare.sh`, `stats.sh`, `summary.sh`; `dev.sh`, `kindcheck.sh`.

Discarded: nothing that ran to its end. The first two starts of vLLM in float32 asked for 0.96 of the card while a CI job's test binary held 252 MiB of
it, and were refused before loading; the two after it, on the card with 305 MiB in use, loaded the weights and ran out of memory. Each compared run is one
pass of each prompt; the second and third starts show a pass repeats exactly in each engine.
