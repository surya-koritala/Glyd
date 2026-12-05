# ibm-granite/granite-swash-3b-a600m: Glyd on the release and against vLLM, RTX 4080 SUPER (2026-12-05)

The first run of a Granite Swash release, and the first release with experts and a sliding window that fits this card at the lossless level. Chosen
of the families in the README's table with a release under six months old that fits 16 GB at penguin (checked on the Hub's public API: this one,
2026-07-01, Apache-2.0, not gated, 6.0 GB of bf16; Dory 4B, Domyn Edge Base, Nanbeige 4.2 3B and Cosmos3-Edge also fit; Mellum 2.1, Flint and
Cosmos3-Nano do not at penguin; Kolibri's repository did not answer) because it has both: 28 layers each an attention over a window of 128 (20
heads over 4) and a mixture of 48 experts, 4 a token, with a shared expert, and all four of Granite's multipliers set (embedding 12, attention
1/64, residual 0.26, logits 5), where Granite 4.2's release exercised one. It has no chat template.

**Result. The release loads and serves at penguin, kestrel, linnet and wren and repeats exactly. Given the same token ids, Glyd at penguin and vLLM
in bf16 have the same likeliest token at 294 of 298 places (the four are ties or one logit step in both engines) and make the same 64 tokens on 4
of 8 prompts; the largest difference of a log-probability is 1.11 nat. The layer check on the release's own tensors along 800 real tokens passes
(experts 1.99e-2 of 2e-2 with 168 of 22,512 rows left out as near a router's tie, attention 6.16e-3). Found: `fit` overpredicts this release's
speed by 20 to 24% at every level; vLLM as installed tokenizes this release another way than its `tokenizer.json` says, and the model itself
finds vLLM's tokens 52 to 1,062 nats less likely; penguin reads the release as stored at every start, 17 s.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Ubuntu 26.04.1. Date: 2026-12-05,
03:50 to 04:06 UTC. Every start took the machine's GPU lock, one engine on the card at a time; 305 MiB of the card in use before every start, no
container but the record's own, the one-minute load average 1.6 to 6.5 (`runs.log`).

Engines: Glyd, main at feaaab8d4 with the branch's changes, built on the machine in the GPU job's image, `serve MODEL:LEVEL --users 1 --ctx 8192
--no-draft` (the release's most positions are 8,192); vLLM 0.30.0 with torch 2.13.0 and transformers 5.18.0 as installed, `--dtype bfloat16
--gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20`. vLLM in float32 did not start on this card (its engine core failed at
start), so the model has no tolerance of its own. No GGUF of this release is published; llama.cpp was not run. Nothing was installed.

The download (`scripts/pull_release.sh`, `pull.log`): revision 568a94fc, one bf16 safetensors file, tokenizer and config, 6,047,978,601 bytes in
38 s, public, no token. Free on the disk 246 GB before, 240 GB after; deleted with the packs and the build when the work was done.

## Glyd on the release

`fit.txt`: the plan is penguin at 8,192 tokens, 5.9 GiB of the card's 15.0 GiB free. `time.txt` (`scripts/time.sh`: the four completion prompts
streamed, 128 new tokens, three runs each; tokens a second after the first token):

| Level | First start: seconds to the first answer | GPU memory with the model loaded, less the 305 MiB before | The plan's sum | Tokens/s at 5 to 15 tokens | At 1,646 tokens | `fit`'s prediction |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| penguin | 18.3; a later start 17.8 (nothing is packed) | 4,566 MiB | 3.8 + 0.1 + 1.2 = 5.1 GiB | 352.4 to 353.2 | 343.0 to 345.3 | **463 (439 to 472)** |
| kestrel | 9.6 (packed in 7 s, 2.5 GB) | 3,058 MiB | 2.3 + 0.1 + 1.2 = 3.6 GiB | 466.4 to 468.4 | 450.0 to 453.5 | **586 (555 to 597)** |
| linnet | 11.1 (9 s, 2.1 GB) | 2,596 MiB | 1.9 + 0.1 + 1.2 = 3.2 GiB | 481.5 to 483.0 | 463.8 to 468.2 | **623 (590 to 635)** |
| wren | 13.7 (12 s, 1.7 GB) | 2,220 MiB | 1.6 + 0.1 + 1.2 = 2.9 GiB | 502.5 to 504.7 | 483.1 to 487.1 | **666** |

- **`fit` overpredicts at every level**: the run makes 76%, 80%, 77% and 76% of the prediction, under the range's bottom each time, where `fit`
  says its error on this GPU is -4% to +3%. The first token of the 1,646-token prompt came 0.068 s after the request at penguin (about 24,000
  prompt tokens a second; `fit` says about 31,123). The class's calibration records are all of dense models (`glyd-engine/calibration`): none is of
  a mixture of experts. Not corrected here.
- **Penguin is not packed**: the engine says so ("the release's own files, read as stored: nothing is packed, and every start reads them"), and
  each start takes 17 to 18 s, longer than a lossy level's first start with its packing. Reported; the cause of the 17 s was not looked for.
- The memory in use is under the plan's sum at every level.
- A second and a third start at penguin make the same tokens and log-probabilities to the last digit (460 of 460 places).

## The tokens: Glyd reads `tokenizer.json`, vLLM as installed does not

On the text prompts vLLM fed other token ids than Glyd on 2 of the 4 completions: `c-code` 17 tokens where Glyd fed 13 (`(n` as `(` and `n`, 7
and 77, where Glyd fed 1471), `c-long` 1,742 where Glyd fed 1,646.

- The release's `tokenizer.json` has its own pre-tokenizer: a split by the pattern of the vocabulary's tokenizer (an optional punctuation mark with
  the letters after it, digits in threes), then byte level with no pattern of its own. Its `tokenizer_config.json` names the class `GPT2Tokenizer`.
  Glyd reads the file's pipeline as written (the `tokenizers` library). transformers 5.18.0, which vLLM runs, builds a tokenizer of that class from
  the file's vocabulary and merges and gives it the class's own pre-tokenizer (GPT-2's pattern: a space and letters, digits whole), so the file's
  is not used. Granite 4.2's release has the same vocabulary and merges with the plain byte-level pre-tokenizer in its file, and there all three
  engines agreed.
- Which the model was trained with, it says itself (`likelihood.txt`, `scripts/toklik.sh`: each text's ids sent as the prompt with the
  log-probability of each prompt token asked for; the sum is the text's log-likelihood under that tokenization):

| Text | As `tokenizer.json` says (Glyd's ids): tokens, nats | As transformers 5.18.0 tokenizes (vLLM's ids): tokens, nats | Scored by |
| :--- | :--- | :--- | :--- |
| `c-code` | 13, -14.86 | 17, -67.20 | Glyd |
| | 13, -14.77 | 17, -67.38 | vLLM |
| `c-long` | 1,646, -5,141.3 | 1,742, -6,202.9 | Glyd |
| | 1,646, -5,140.6 | 1,742, -6,202.5 | vLLM |

  Both engines score the file's tokenization 52 nats likelier on the short text and 1,062 on the long one. Glyd's tokens are the model's; a client
  of vLLM 0.30.0 with transformers 5.18.0 feeds this release tokens it was not trained on. Not a Glyd fault; nothing was changed.

## Lossless: Glyd at penguin against vLLM in bf16, the same token ids to both

`scripts/swash_ids.sh`: each of the eight prompts sent to both engines as the array of ids Glyd fed for it (the chats as Glyd wrote them out, a
completion each), so the comparison does not rest on either tokenizer. `compare.txt`; differences in nats, absolute.

| A | B | Prompt ids the same | All tokens the same | Likeliest the same / places | Mean | Median | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM bf16 | Glyd penguin | 8/8 | 4/8 | 294/298 | 0.0849 | 0.0622 | 0.4718 | **1.1104** |
| vLLM bf16 | vLLM bf16, a second start | 8/8 | 8/8 | 509/509 | 0 | 0 | 0 | 0 |
| Glyd penguin | Glyd penguin, a second start (the text prompts) | 8/8 | 8/8 | 460/460 | 0 | 0 | 0 | 0 |
| vLLM bf16, its own tokens | Glyd penguin, its own tokens (the two completions fed the same ids) | 2/4 | 1/2 | 84/85 | 0.0768 | 0.0516 | 0.5000 | 0.8125 |

- Every place where the best token differs is a tie or one step of the logits' spacing in both engines:

| Prompt | Place | vLLM's margin | Glyd's margin |
| :--- | ---: | ---: | ---: |
| c-short | 20 | 0.125 | 0.125 |
| c-long | 8 | 0.125 | 0 |
| chat-system | 13 | 0.125 | 0.125 |
| chat-long | 0 | 0.0625 | 0.0625 |

- The largest difference of a log-probability, 1.1104 (`chat-short`, place 20), is over the 0.3117 the earlier records carry (another model's,
  against a float32 reference); it is recorded as over and not moved. No float32 run of this model exists to give its own.
- The same ids given as text and as an array make the same reply on 7 of 8 prompts in Glyd. On `c-long` the two part at place 10 on a tie (margin
  0 and 0.125; the largest difference before it 0.19 nat): in the text session the prompt was already in the cache from the timing runs, so only its
  last row was computed again, as a step; given as ids it was read fresh, as a prompt's pass. The two paths round a row differently, which a near
  tie of a router or of two logits shows. The three short completions, also in the cache, are equal to the last digit.

## A chat on a model with no template

The release has no chat template. vLLM refuses a chat request (HTTP 400: a template must be given). Glyd answers one: it writes the turns as
`user: ...` lines and `assistant:` and continues. The four chats ran so; `chat-system` ended at the end token after 15 tokens, the other three ran to
the 64 tokens, the model writing the next `user:` line itself (it has no token for a turn's end). Reported as found: it is Glyd's written
behaviour for a model with no template (`/apply-template` shows the text), not a fault of this release.

## The lossy levels (reported, not judged)

| Level | Against penguin: all tokens the same | Likeliest the same / places | Mean | Median | Largest |
| :--- | ---: | ---: | ---: | ---: | ---: |
| kestrel | 3/8 | 214/219 | 0.194 | 0.125 | 1.873 |
| linnet | 1/8 | 177/184 | 0.303 | 0.226 | 1.875 |
| wren | 1/8 | 137/144 | 0.608 | 0.387 | 4.225 |

## The layer check on the release's own tensors

`glyd-engine kindcheck granite-moe --dir SNAPSHOT --ctx 1024 --chunk 800 --steps 4`, the experts whole at the lossless level.

| Run | Seconds | Result | Worst of each kind (bound) | Rows left out as near a router's tie |
| :--- | ---: | :--- | :--- | :--- |
| 800 real tokens as one sequence and 4 steps (the first 804 ids Glyd fed for `c-long`); `kindcheck-real800.txt` | 163.0 | PASS | experts 1.99e-2 (2e-2), attention 6.16e-3 (2e-2), residual 8.17e-3 (2e-2), head 4.48e-3 (1e-2) | 168 of 22,512, in 20 of the 28 blocks, 29 in a block at the most (the limit is one row in sixteen) |
| 800 rows made at random, 4 steps; `kindcheck-random800.txt` | 90.5 | PASS | experts 7.42e-3, attention 6.70e-3, residual 6.97e-3, head 4.17e-3 | 271, in all 28 blocks, 18 at the most |

- On real tokens the experts' worst compared row is at the bound's edge (L7 B15: 1.99e-2 on the prompt's rows; the steps' worst 1.67e-2). A row
  left out is one past the bound whose router's fourth and fifth choices are nearer than 1e-2 (the margins printed are 2.7e-5 to 1.9e-3 on the
  first blocks, the rows off by 2.3e-2 to 3.5e-2): an expert taken the other way, not arithmetic. No row past the bound was away from a tie.

## Findings

1. **`fit` overpredicts this release by 20 to 24% at every level**, outside its own range; no calibration record is of a mixture of experts.
   Not fixed.
2. **vLLM 0.30.0 with transformers 5.18.0 does not tokenize this release as its `tokenizer.json` says**, and the model finds its tokens far less
   likely (the table above). Glyd follows the file. Not a Glyd finding; it decides how the two are compared here.
3. **Penguin of this release is read as stored at every start, 17 to 18 s**, where a lossy level starts in 10 to 14 s with its packing.
4. A chat is answered in plain turns where vLLM refuses for want of a template; the replies do not end at a turn.
5. The same ids make another reply on one long prompt when the prompt is already in the cache (a tie, 0.19 nat before it).
6. The largest log-probability difference from vLLM is over the tolerance carried from the first record (1.11 against 0.3117), on equal ids.

## What is not held to anything

The lossy levels, the speeds, the times to ready; a float32 reference (none started); llama.cpp (no GGUF of the release); more than one user;
contexts past 1,716 tokens; the release's GGUF form (the header fixture's round trip is the only check of it).

## Files

- `prompts.jsonl`; `compare.txt`; `runs.log`; `time.txt`; `fit.txt`; `pull.log`; `likelihood.txt`; `kindcheck-real800.txt`,
  `kindcheck-random800.txt`.
- The runs' names: `swash-penguin`, `swash-kestrel`, ... Glyd on the text prompts; `swash-vllm` vLLM on them (its chats refused);
  `swash-ids-glyd`, `swash-ids-vllm` both on the ids; `toklik-*` the likelihood sessions.
- Not in the tree (`benchmarks/README.md`): each run's token ids, made tokens with their log-probabilities, raw replies, and the servers' logs.
- `scripts/`: `build.sh`, `pull_release.sh`, `fit.sh`; `session.sh` with `ask.sh`; `swash_all.sh`, `swash_ids.sh`, `toklik_run.sh` with
  `toklik.sh` (the runs in order); `time.sh`; `compare.sh`, `stats.sh`, `summary_pairs.sh`; `dev.sh` (the layer check).

Discarded: nothing that ran to its end.
