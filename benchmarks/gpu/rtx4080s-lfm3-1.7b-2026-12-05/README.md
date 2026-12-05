# LiquidAI/LFM3-1.7B: Glyd on the release, on its 16-bit GGUF file and against llama.cpp, RTX 4080 SUPER (2026-12-05)

A release of 2026-10-23 (public, not gated; revision f382538c; 24 layers: 13 short convolutions of 7 taps, 6 full attentions and 5 with a window of
256, each attention with a gate a head; width 2,048, vocabulary 128,000). The method is the record of 2026-12-04's
(`../rtx4080s-granite-4.2-3b-2026-12-04`): the same eight prompts, greedy, 64 new tokens, five log-probabilities a place.

**Result. The release loads and serves at penguin, kestrel, linnet and wren; no request was refused, and the three short chats end at the turn's end.
Glyd on the release and Glyd on `LFM3-1.7B-BF16.gguf` feed the same prompt ids and make the same tokens with the same log-probabilities to the last
digit at all four levels, once the file's sampling defaults are read (before that change: 0 of 8 replies the same, the cause below). With the
repetition penalty off in both engines Glyd makes llama.cpp's tokens on 7 of 8 prompts, the likeliest token is the same at 403 of 404 places (the one
a tie in Glyd, 0.04 nat in llama.cpp), and the largest difference of a log-probability is 0.36 nat. The layer check on the release's own tensors
along 800 real tokens passes, the short convolutions at 5.5e-3 of a 3e-2 bound and the gated attentions at 5.9e-3 of 2e-2. One thing was found: a
GGUF file's sampling defaults were not read.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Ubuntu 26.04.1. Date: 2026-12-05,
03:37 to 04:15 UTC. Every start took the machine's GPU lock, one engine on the card at a time. Load (`runs.log`, each start and end): 305 MiB of the
card in use before every start and no container but the record's own; the one-minute load average 2.9 to 7.3 (CI's CPU jobs).

Engines:

- Glyd: main at feaaab8d4 with the branch's changes, built on the machine in the GPU job's image (`scripts/build.sh`).
  `glyd-engine serve MODEL:LEVEL --users 1 --ctx 8192 --no-draft`.
- llama.cpp build 12637 with CUDA, as built in the CI cache: `llama-server -m LFM3-1.7B-BF16.gguf -ngl 99 -c 8192 -np 1 --jinja`, with
  `--repeat-penalty 1.0` and `repeat_penalty: 1.0` in each request where the table says so.
- vLLM 0.30.0 as installed does not load the release: it asks for `trust_remote_code` (the repository's own code run on the machine), which was
  not given. No vLLM row.

Nothing was installed or upgraded on the machine.

## The downloads

`scripts/pull.sh`, `pull.log`; public, no token, into the work directory's own Hub cache and GGUF directory:

| What | Bytes | Seconds |
| :--- | ---: | ---: |
| `LiquidAI/LFM3-1.7B`, revision f382538c (one bf16 safetensors file, tokenizer, config, `chat_template.jinja`) | 3,475,560,083 | 24 |
| `LFM3-1.7B-BF16.gguf` of `LiquidAI/LFM3-1.7B-GGUF` (sha256 39158a79...) | 3,466,626,336 | 19 |

Free on the disk: 268 GB before, 261 GB after both. Both, the packs made from them and the build were deleted with the work directory when the
work was done.

## Method

- Prompts: `prompts.jsonl`, the earlier record's file byte for byte: four completions (5, 13, 15 and 1,687 tokens with this tokenizer) and four
  chats through the model's own template (25, 33, 42 and 1,703 tokens).
- Requests (`scripts/ask.sh`, `scripts/ask_llama.sh`): `temperature: 0`, `max_tokens: 64`, `seed: 0`, five log-probabilities a place; every chat
  with `chat_template_kwargs: {"enable_thinking": false}` (the template thinks unless told not to).
- The release's `generation_config.json` has `do_sample: true`, temperature 0.1, top-k 50 and **repetition penalty 1.1**; the GGUF file carries
  the same three as `general.sampling.temp`, `top_k` and `penalty_repeat`. A request at temperature 0 that sets no penalty is therefore the
  likeliest token after the model's own penalty, in Glyd from the release and in llama.cpp from the file. Three kinds of run are compared: the
  penalty the model's own (nothing set), the penalty off (`repetition_penalty: 1.0` for Glyd, `--repeat-penalty 1.0` and `repeat_penalty: 1.0`
  for llama.cpp), and no sampling field at all but a seed (`scripts/defaults.sh`: what the model's defaults make).
- Compared (`scripts/compare.sh`, `scripts/stats.sh`, `scripts/summary_pairs.sh`; `compare.txt`): the prompt's ids; the made tokens place by
  place; and at every place both runs reached with the same tokens before it, the likeliest token and the log-probabilities of the tokens both
  list (the log-probabilities are of the model's rows before any penalty, in both engines).

## Glyd on the release

`fit.txt`: the plan is penguin at 32,768 tokens of context, 4.6 GiB of the card's 15.0 GiB free. `serve` at 8,192 tokens, one user (`runs.log`,
`time.txt`; `scripts/time.sh`: the four completion prompts streamed, 128 new tokens, three runs each; tokens a second after the first token):

| Level | First start: seconds to the first answer (packing) | GPU memory with the model loaded, less the 305 MiB in use before | Tokens/s at 5 to 15 tokens | At 1,687 tokens | `fit`'s prediction |
| :--- | :--- | ---: | ---: | ---: | :--- |
| penguin | 4.4 (packed in 2 s, 2.9 GB); a later start 1.8 | 3,036 MiB | 222.0 to 222.3 | 218.5 to 218.8 | 239 (215 to 263) |
| kestrel | 7.5 (6 s, 1.4 GB) | 2,146 MiB | 336.9 to 337.3 | 329.0 to 329.6 | 350 (315 to 385) |
| linnet | 9.1 (7 s, 1.2 GB) | 1,924 MiB | 375.6 to 376.5 | 366.6 to 367.5 | 391 (352 to 430) |
| wren | 11.6 (10 s, 998 MB) | 1,674 MiB | 426.9 to 427.9 | 415.9 to 417.2 | 443 (398 to 487) |

- Every measured speed is inside `fit`'s range. The first token of the 1,687-token prompt came 0.082 to 0.084 s after the request (about 20,000
  prompt tokens a second; `fit` says about 15,439: under, as the Granite record found of prompts).
- llama.cpp on the GGUF, the same timing: 173.8 to 174.0 tokens a second at the short prompts, 172.0 to 172.4 at 1,687 tokens, ready in 1.3 s,
  3,768 MiB. Reported as measured, one user.
- The chats: `chat-system` ends at 34 tokens and `chat-turns` at 38 with the model's own penalty (token 124900, `finish_reason: stop`), in Glyd
  and in llama.cpp alike; with the penalty off both end `chat-turns` at 2 tokens. `chat-short` and `chat-long` run to the 64 tokens in both.

## Glyd on the release against Glyd on the GGUF file

The same weights in two files: the tokens and the log-probabilities must be equal.

| Glyd | Penalty | Prompt ids the same | All tokens the same | Likeliest the same / places | Largest difference |
| :--- | :--- | ---: | ---: | ---: | ---: |
| before the file's sampling keys were read, penguin | the model's own | 8/8 | **0/8** | 111/111 | 0 |
| after, penguin | the model's own | 8/8 | 8/8 | 451/451 | 0 |
| after, kestrel | the model's own | 8/8 | 8/8 | 415/415 | 0 |
| after, linnet | the model's own | 8/8 | 8/8 | 442/442 | 0 |
| after, wren | the model's own | 8/8 | 8/8 | 488/488 | 0 |
| after, penguin | off in the request | 8/8 | 8/8 | 420/420 | 0 |

- **The finding.** Before, the rows of the model were the same to the last digit at every place compared (111 of 111, largest difference 0) and
  no reply was: the release's reply is the likeliest token after its `generation_config.json`'s penalty of 1.1, the file's had no penalty, because
  Glyd read no `general.sampling.*` key of a GGUF. At `c-short` place 2 the row's best token is 597 (-0.951) and its second 2992 (-1.701): from
  the release Glyd makes 2992, as llama.cpp does from the file with nothing set; from the file Glyd made 597. With no sampling field and one seed
  (`defaults.txt`) two of three prompts gave other texts from the file than from the release, the file's sampled at temperature 1.
- After the change (a GGUF's sampling defaults read as a release's are), every pair above is equal byte for byte (`cmp` of `ask.sh`'s files),
  the seeded replies are the same text, and `fit` of the file says what it took (`fit-gguf-after.txt`): "the file's sampling defaults are the
  model's here: top_k 50, temperature 0.1, repetition_penalty 1.1 (a request's own values come first)".

## Glyd against llama.cpp on the GGUF file

Differences in nats, absolute.

| llama.cpp | Glyd | Prompt ids the same | All tokens the same | Likeliest the same / places | Mean | Median | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| penalty 1.0 | the release, penalty off | 8/8 | 7/8 | 403/404 | 0.0504 | 0.0357 | 0.2292 | 0.3592 |
| penalty 1.0 | the GGUF file, penalty off | 8/8 | 7/8 | 403/404 | 0.0504 | 0.0357 | 0.2292 | 0.3592 |
| nothing set (the file's 1.1) | the release, nothing set (its 1.1) | 8/8 | 5/8 | 265/265 | 0.0509 | 0.0381 | 0.1968 | 0.4294 |
| penalty 1.0 | llama.cpp, nothing set | 8/8 | 0/8 | 87/87 | 0 | 0 | 0 | 0 |
| penalty 1.0 | penalty 1.0, a second start | 8/8 | 8/8 | 420/420 | 0 | 0 | 0 | 0 |
| | Glyd penguin against a second start | 8/8 | 8/8 | 451/451 | 0 | 0 | 0 | 0 |

- With the penalty off in both, the one prompt whose tokens part is `c-short` at place 47: llama.cpp's margin between its two likeliest is
  0.041 nat, Glyd's is 0 (two bf16 logits equal). No other place differs in its best token.
- The largest difference of a log-probability, 0.3592 (`c-code`, place 58), is over the 0.3117 the earlier records carry (measured there on
  another model against a float32 reference); it is not moved, and no float32 reference of this model ran. The mean and the 99th percentile are
  0.050 and 0.229.
- With nothing set, both engines apply the model's penalty of 1.1 and agree on the best token of every row compared (265 of 265); the made
  tokens part on three prompts (`c-long` at place 0, `chat-short` at place 2, `chat-long` at place 1) because the two penalties do not look back
  over the same tokens: llama.cpp over the last 64, Glyd over the whole context, as transformers' `repetition_penalty` does. Glyd keeps the
  release's meaning for the file too (a file that gives `general.sampling.penalty_last_n` is given that many).

## The lossy levels (reported, not judged)

| Level | Against penguin: all tokens the same | Likeliest the same / places | Mean | Median | Largest |
| :--- | ---: | ---: | ---: | ---: | ---: |
| kestrel | 3/8 | 212/215 | 0.289 | 0.188 | 2.875 |
| linnet | 2/8 | 177/183 | 0.438 | 0.250 | 4.852 |
| wren | 0/8 | 28/36 | 0.981 | 0.781 | 4.125 |

## The layer check on the release's own tensors

`glyd-engine kindcheck lfm3 --dir SNAPSHOT --ctx 1024 --chunk 800 --steps 4`: each block's GPU result against Glyd's CPU reference, reading the
release's tensors. The first check of the short convolution and of the gate a head on real tensors.

| Run | Seconds | Result | Worst of each kind (bound) |
| :--- | ---: | :--- | :--- |
| 800 real tokens as one sequence, the next 4 as the steps (the first 804 ids Glyd fed for `c-long`); `kindcheck-real800.txt` | 161.3 | PASS | attention 5.89e-3 (2e-2), short convolution 5.49e-3 (3e-2), MLP 6.06e-3 (1e-2), residual 1.01e-2 (2e-2) |
| 800 rows made at random, 4 steps; `kindcheck-random800.txt` | 78.9 | PASS | attention 8.62e-3, short convolution 1.15e-2, MLP 6.05e-3, residual 8.22e-3 |

- The 13 short convolutions on real tokens: prompt rows 2.70e-3 to 5.49e-3, decode steps 2.32e-3 to 5.20e-3. The 11 attentions (16 heads over 4
  of 128, a gate a head; the windowed ones of 256): none past 5.89e-3. No row was left out. (The summary's line names the convolution's class
  `Mamba2`: the short convolution is held at that class's bound.)

## Findings

1. **A GGUF file's sampling defaults were not read**, so the same model answered differently from its GGUF file and from its release wherever a
   request left sampling to the model: 0 of 8 greedy replies the same on this file. Fixed in the same change as this record: the keys are read as
   a release's `generation_config.json` is, and a key with no equivalent is said in words; 8 of 8 after.
2. vLLM 0.30.0 as installed does not load this release without running the repository's code. Not a Glyd finding; it is why there is no vLLM row.

Not found: a refusal, a chat past its turn's end, a layer past its bound, a level that does not pack or load, a speed outside `fit`'s range.

## What is not held to anything

- The lossy levels' table, the speeds and the times to ready: reported as measured.
- A float32 reference: none ran. Thinking turned on; tools; more than one user; contexts past 1,767 tokens.

## Files

- `prompts.jsonl`; `compare.txt` (every pair's totals and each prompt's line); `runs.log` (each start's time, containers, GPU memory and load, the
  seconds to ready, the memory loaded); `time.txt`; `fit.txt`, `fit-gguf-before.txt`, `fit-gguf-after.txt`; `defaults.txt`; `pull.log`;
  `kindcheck-real800.txt`, `kindcheck-random800.txt`.
- The runs' names in `compare.txt` and `runs.log`: `lfm-penguin`, `lfm-kestrel`, ... the release; `lfm-gguf`, `lfm-gguf-kestrel`, ... the file;
  `lfm-llama` llama.cpp at penalty 1.0, `lfm-llama-default` with nothing set; `lfm-release-before` and `lfm-gguf-before` the build with the three
  files of the sampling change as on main; `-after` the change, nothing set; `-nopen` the penalty off in the request.
- Not in the tree (raw outputs go with the pull request, `benchmarks/README.md`): each run's token ids, made tokens with their log-probabilities
  and raw replies, and the servers' logs.
- `scripts/`: `build.sh`, `pull.sh`, `fit.sh`; `session.sh` with `ask.sh` and `ask_llama.sh`; `lfm3_all.sh`, `lfm3_defaults.sh` and
  `defaults.sh` (the runs in order); `time.sh`; `compare.sh`, `stats.sh`, `summary_pairs.sh`; `dev.sh` (the layer check).

Discarded: nothing that ran to its end. Each compared run is one pass of each prompt; the second starts show a pass repeats exactly in each engine.
