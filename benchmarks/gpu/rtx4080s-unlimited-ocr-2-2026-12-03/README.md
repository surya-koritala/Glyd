# baidu/Unlimited-OCR-2 at penguin and at the three lossy levels, text prompts, RTX 4080 SUPER (2026-12-03)

**Note, 2026-12-04: the engine's rounding changed after this record.** The router of the sparse attention (`runtime::kinds::Dash`) now rounds as the
family's reader does, in the CPU reference and in the GPU's kernel (`qx_ds_prep`) alike: a router query or key is a bf16 value at its product, at its
normed value and through its rotary (the cos and sin, each product and their sum), and everything after is f32. When this record was made the
reference rounded at none of those points and the kernel at the product alone, which is what the row past the bound below shows. Every figure, file
and sentence below is of the engine as it was (main at 85df9eebc) and is unchanged; the made tokens and the layer check's figures of a later engine
are not these.

The record of the same day (`../rtx4080s-real-models-vs-vllm-2026-12-03`) found that this release did not load at penguin. Pull request 772 changed
that (penguin of a described release with experts is read as stored). This is the release on main after it, started as a user starts it, and the one
row of the layer check that the pull request left unexplained.

**Result. The release loads and serves at penguin, and at kestrel, linnet and wren: nine starts, 54 streamed completions (all HTTP 200), 54 more
with log-probabilities and 9 chats, all answered. At penguin nothing is packed (the cache holds one plan file of 800 bytes after the first start and the same after the second and the
third) and the model is ready 9.0 to 12.2 s after the start with 3.7 GiB of weights and 32,768 tokens of context for each of 4 users. Every level made
the same 64 tokens on each prompt in all of its runs (four at each lossy level, six at penguin). Penguin and kestrel part at places 12, 3 and 6 of the
three prompts, where penguin's two likeliest tokens are 0.25, 0.25 and 0.0625 nat apart. The layer check on the release's own tensors is 61 of 61 with
800 real tokens and 60 of 61 with 800 rows made at random: one row (the second layer's attention, position 163) at 3.04e-2 against 2e-2. That row is
explained below: its router's prior for one of its two remote blocks lies 0.023 from the edge of the entmax's support, where the bias (a log of the
prior) moves 38 for each unit of the score's z, and the engine's router reads its two products as bf16 where the CPU reference keeps them f32; with
the reference's products rounded to bf16 the row is at 1.61e-3 and the check passes 61 of 61. The engine's own bias for the row is the reference's
arithmetic on the engine's inputs to 1.1e-5. No bound was changed and no code was changed. A chat could not be held to its template's end of turn:
the release has no chat template. Nothing here is held to anything outside Glyd: no reference engine at hand reads this release.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Ubuntu 26.04.1, kernel 7.0.0-44. Runs:
2026-12-04 04:47 to 04:58 UTC (23:47 to 23:58 on the 3rd, the machine's time). Every start took the machine's GPU lock. No other container ran at the
start, with the model loaded or at the end of any start or of any layer check (each logged, `runs.log` and the checks' files), and the GPU had
305 MiB in use before each. The machine's load average (one minute) was 1.2 to 3.6 during the starts and 2.8 to 5.1 during the layer checks, as logged;
what besides these runs made it was not looked into.

Engine: main at 85df9eebc, built on the machine in the GPU job's image (`scripts/build.sh`: `cargo build --release --locked --offline -p glyd-engine`,
`GLYD_ENGINE_ARCHS=89`, no LTO; sha256 of the binary 6509589fb2167d80...). Model: `baidu/Unlimited-OCR-2` at revision cb16b920, already in the GPU job's
Hub cache; nothing was downloaded (`HF_HUB_OFFLINE=1`, the one setting a user would not make). The home directory was empty before `fit`.

## What was run

- `glyd-engine fit baidu/Unlimited-OCR-2`, and with `:kestrel`, `:linnet`, `:wren` (`scripts/fit.sh`; `fit.txt`).
- `glyd-engine serve baidu/Unlimited-OCR-2 --port 8397` (penguin: no level in the name), twice, then once more; then `:kestrel`, `:linnet`, `:wren`, twice each
  (`scripts/all.sh`, `scripts/session.sh`). No other option: 4 users and the plan's own context, where the earlier record asked for one user.
- At each start (`scripts/session.sh`): the cache directory listed before and after; the seconds from the container's start to the first answer of
  `/v1/models`, asked every 0.25 s; the GPU memory in use; the three prompts of `prompts-doc.jsonl` (the earlier record's: 213, 2,250 and 10,124
  tokens) streamed twice each, greedy, 64 new tokens (`scripts/time.sh`: first token from the request's start, tokens a second after the first token);
  the prompts twice more, not streamed, with the prompt's token ids, the made ids and five log-probabilities a place (`scripts/ask.sh`); one chat
  request (`messages` with one user message, 256 new tokens).
- The third penguin start streamed 128 new tokens instead of 64 (`STREAMED=128`), the length pull request 772's figures turned out to be of.
- The layer check, and the diagnostic build for its one row: below.

## Loading

| Start | Ready after (the server's own line) | Packed | Cache directory before, after | GPU memory in use, model loaded | The plan's sum |
| :--- | :--- | :--- | :--- | ---: | :--- |
| penguin, first | 12.2 s ("Ready in 11s") | nothing | 190 bytes (the rates file `fit` wrote), 990 bytes (and the plan's file, 800 bytes) | 13,315 MiB | 3.7 + 8.3 + 1.2 = 13.2 GiB (13,517 MiB) |
| penguin, second | 9.0 s ("Ready in 8s") | nothing | 990 bytes, 990 bytes | 13,313 MiB | the same |
| penguin, third | 9.6 s | nothing | unchanged | 13,313 MiB | the same |
| kestrel, first | 9.6 s ("Ready in 9s") | "Packed in 7s (2.4 GB)" | 990 bytes, 2,416,338,321 | 11,873 MiB | 2.2 + 8.3 + 1.2 = 11.7 GiB (11,981 MiB) |
| kestrel, second | 2.1 s ("Ready in 1s") | nothing | unchanged | 11,871 MiB | the same |
| linnet, first | 11.0 s ("Ready in 10s") | "Packed in 9s (2.0 GB)" | 2,416,338,321, 4,465,950,036 | 11,515 MiB | 1.9 + 8.3 + 1.2 = 11.4 GiB (11,674 MiB) |
| linnet, second | 1.9 s ("Ready in 1s") | nothing | 4,465,950,036, 4,465,950,035 (a plan's file rewritten one byte shorter) | 11,513 MiB | the same |
| wren, first | 14.7 s ("Ready in 14s") | "Packed in 12s (1.7 GB)" | 4,465,950,035, 6,148,837,347 | 11,183 MiB | 1.6 + 8.3 + 1.2 = 11.1 GiB (11,366 MiB) |
| wren, second | 1.8 s ("Ready in 1s") | nothing | unchanged | 11,181 MiB | the same |

- The seconds to ready include the container's start. The memory in use counts the 305 MiB in use before, and is under the plan's sum at every level.
- Penguin: the server prints its plan and "Ready in 8s: Unlimited-OCR-2 on the NVIDIA GeForce RTX 4080 SUPER, 3.7 GiB of weights, 32768 tokens of
  context." There is no "Packing" line in any of the three logs and no file under the cache's `engine/` directory until kestrel is started. A penguin
  start is 9 to 12 s each time, where a lossy level's second start is 2 s: penguin reads the release's 5.5 GiB of bf16 at every start.
- Found, in words only: at penguin the server still prints "There is no pre-packed download of Unlimited-OCR-2 at the penguin level: downloading the
  model and packing it here, once.", and it neither downloads nor packs. At wren the plan's line says 1.6 GiB of weights and the ready line 1.5 GiB.
- `fit` plans the release at each level for one user (penguin 3.7 GiB of weights, 7.8 GiB in all at 32,768 tokens; kestrel 2.2, linnet 1.9, wren 1.6)
  and gives no speed ("no estimate": its router's picks are a time the planner has no measured figure for), as pull request 772 made it.

## Speed

`doc-time.txt`: both runs of both starts of a level (of the three, for penguin's first token). Seconds to the first token; tokens a second after it.

| Level | New tokens | 213 tokens: first token, tokens/s | 2,250 tokens | 10,124 tokens |
| :--- | ---: | :--- | :--- | :--- |
| penguin | 64 | 0.0157 to 0.0162 s, 398 to 407 | 0.0876 to 0.0885 s, 302 to 303 | 0.6399 to 0.6418 s, 202 |
| penguin (third start) | 128 | 0.0158 to 0.0162 s, 345 to 349 | 0.0882 to 0.0888 s, 294 | 0.6406 to 0.6433 s, 197 |
| kestrel | 64 | 0.0137 to 0.0146 s, 513 to 525 | 0.0782 to 0.0787 s, 364 to 365 | 0.6015 to 0.6023 s, 228 |
| linnet | 64 | 0.0128 to 0.0137 s, 539 to 552 | 0.0771 to 0.0777 s, 376 to 378 | 0.5964 to 0.5968 s, 233 |
| wren | 64 | 0.0135 to 0.0139 s, 567 to 583 (58 tokens, then the end token) | 0.0770 to 0.0774 s, 390 to 391 | 0.5947 to 0.5974 s, 238 |

Pull request 772 gave 348, 294 and 197 tokens a second for penguin from a run that was not kept. With 128 new tokens this record measures 345 to 349,
294 and 197; with 64, the length asked for here, 398 to 407, 302 to 303 and 202. The short prompt is faster over its first 64 tokens than over 128.
The earlier record's lossy figures (433, 352 and 222 at kestrel) were of 128 new tokens with one user.

## Tokens

`ids.tsv` (every run: how many ids were fed and made, why it ended, a hash of each list), `made.jsonl` (the made ids of each level), `compare.txt`.

- The prompt's ids are the same in every run of every level: 213, 2,250 and 10,124, each beginning with the release's first token (0).
- Each level's made ids are the same in all its runs: 6 at penguin (two a start, three starts), 4 at each lossy level. Every completion ran its 64 tokens
  but wren's on the short prompt, which ended at the end token after 58.
- Penguin against each lossy level, the first run of the first start. "Place" counts from 0: the tokens before it are the same. Margins in nats,
  between the two likeliest tokens at that place.

| Against | Prompt | First place the tokens part | Penguin's margin there | The level's | Likeliest the same / places compared, all prompts | Mean difference of the log-probabilities; largest |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| kestrel | 213 tokens | 12 | 0.25 | 0 | 21/24 | 0.181; 1.877 (104 values) |
| | 2,250 | 3 | 0.25 | 0.125 | | |
| | 10,124 | 6 | 0.0625 | 0.8125 | | |
| linnet | 213 | 8 | 0.25 | 0 | 19/22 | 0.316; 1.142 (84) |
| | 2,250 | 6 | 0.125 | 0 | | |
| | 10,124 | 5 | 0.375 | 0.5625 | | |
| wren | 213 | 1 | 0.8125 | 0.1875 | 7/10 | 0.601; 3.016 (31) |
| | 2,250 | 3 | 0.25 | 0.625 | | |
| | 10,124 | 3 | 0.9375 | 0.625 | | |

  Places 12, 3 and 6 against kestrel are the ones pull request 772 gave. The lossy levels change the weights by design; this table is not their bar
  (`docs/quality.md` is), and `fit` says of each "not measured".

## The chat request

`chat.txt`. The release has no chat template: its snapshot holds `config.json`, `generation_config.json`, the two weight files and their index,
`special_tokens_map.json`, `tokenizer.json` and `tokenizer_config.json`, and the last has no `chat_template`. So there is no template whose end of turn a
reply could be held to, and that check was not made on this release. What the server does with a chat, as found: it feeds lines of `role: text`, 18
ids for the one user message (`5265, 28, ... 15059, 28`), with no first token (a completion's ids begin with 0, the release's `bos_token_id`); the reply
is one token 256 times (22896, " assistant", at penguin, kestrel and linnet; 3417, " question", at wren) and ends at the length asked,
`finish_reason: "length"`. The release's end token (1) is what a reply would end at; no completion but wren's short one reached it. The model is one
that reads a page's image; what a text chat of it should answer is not known here.

## The layer check on the release's tensors

`glyd-engine kindcheck unlimited-ocr-2 --dir SNAPSHOT --ctx 1024 --chunk 800 --steps 4` (`scripts/kindcheck.sh`, `scripts/dev.sh`): each block's GPU
result held to the CPU reference's on the GPU's own input rows, no pack. A prompt of 800 is past the local window of 128, so the router reads remote
blocks of 32 (at position 799, 21 of them stand behind the window and 12 are read).

| Run | Seconds | Result | Worst of each kind (bound) |
| :--- | ---: | :--- | :--- |
| 800 real tokens and 4 steps: `--sequence --tokens` the first 804 ids fed for the 2,250-token prompt (`tokens-real800.txt`) | 110.9 | PASS, 61 of 61; 26 MoE rows past the bound near a tie and not compared | attention 1.48e-2 (2e-2), MLP 3.69e-3 (1e-2), MoE 2.00e-2 (2e-2), residual 6.69e-3 (2e-2) |
| 800 rows made at random and 4 steps: `--prompt 800` | 58.7 | **FAIL**, 60 of 61: `L1 B2` (the second layer's attention) 3.04e-2 on the prompt; 64 MoE rows near a tie and not compared | attention 3.04e-2, MLP 4.67e-3, MoE 2.00e-2, residual 7.01e-3 |

`kindcheck-real800.txt`, `kindcheck-random800.txt`. In the real run the MoE's worst is at its bound, not under it (`L10 B21`, 2.00e-2), and the
residual after the last layer is 3.96e-2 (prompt) and 7.46e-2 (steps) from the reference's own run of the sequence, a figure the check prints with
no bound. "Random" is the check's default: each layer is given a residual made at random, not tokens, so no layer's input comes from the layer before
and the two sides of a body's comparison start from the same rows.

## The row past the bound

`l1b2-rows.txt` has the 804 rows of `L1 B2` in the random run: position 163 at 3.04e-2, the other 803 at 7.79e-3 at most. The figure is the row's
largest difference over the largest magnitude of the pass (0.556, from the two figures): on its own largest value (0.168) the row is 1.69e-2 off, a tenth.

`row163.txt` is the same run from a diagnostic build (`scripts/diag.patch` on the measured source, `scripts/build_diag.sh`; its lines of results are
the measured binary's, line for line): for that row, the reference's router on its own inputs, the reference's arithmetic on the query and keys the
engine held (read back from the GPU), and the bias the engine's kernel wrote.

- **The inputs do not differ before the layer.** The check gives the reference the GPU's own input rows. What differs is inside the router: the engine
  reads the router's two products (the query's and the key's) as the bf16 values its product writes, and norms and turns them in fp32; the reference
  keeps the products f32. The row's router query differs by 5.9e-3 at most on values up to 2.65, the keys of the two blocks by 9.3e-3 and 9.8e-3 on
  values up to 4.1 and 4.9: two parts in a thousand, bf16's size. The learned vector is the same.
- **No choice is involved, and no clamp.** Position 163 is in block 5 with a local window of 4 blocks, so its remote blocks are 0 and 1, and both are
  read (12 may be). The margin is infinite. The router's values are 5 at most and its scores 0.05 and 0.22, nowhere near 1e4. The priors (5.3e-4 and
  8.1e-4) are above the floor (1e-4), so the floor is not met either.
- **The scores.** Block 0: 0.048627 (reference) and 0.048725 (the engine's inputs). Block 1: 0.221289 and 0.220407, 0.4% apart. This layer's scale is
  128, so the scores are multiplied by 128 / sqrt(128) = 11.3 and halved for the entmax: block 0's z is -0.97673 (reference) and -0.97118 (engine),
  block 1's is 0.
- **The entmax's edge.** With two blocks the lesser takes a prior above 0 only while its z is above -1, and near that edge its prior is the square of a
  small distance: ((sqrt(2 - z^2) + z) / 2)^2, with 0.02300 (reference) and 0.02842 (engine) inside the square. So the priors are 0.000529 and
  0.000808: a z that moved by 0.0055 moved the prior by half of itself.
- **The bias.** With sigma 1 and two blocks read, the biases are plus and minus half the log of the priors' ratio: 3.7716 (reference) and 3.5603 (on the
  engine's inputs), 0.211 apart. Its slope in z there is about one over that small distance, 38: 38 x 0.0055 = 0.21. The attention adds the bias to the
  score of each key of a block behind the window (32 keys of block 0 at the negative bias, the 4 keys of block 1 that are behind the window at the
  positive one), so those keys' weights differ by a factor of e^0.21 between the two sides, and the output by a tenth of the row.
- **The engine's kernel is the reference's arithmetic.** The bias the engine wrote for the row is -3.5602992 and +3.560299; the reference's functions
  on the engine's query and keys give -3.5602887 and +3.5602884.
- **The proof.** `row163-products-bf16.txt`: the same run with the reference rounding the router's two products to bf16 before its norm
  (`GLYD_REF_DASH_Q16=1` of the diagnostic build, nothing else changed). The row is at 1.61e-3, `L1 B2` is within its bound, the check passes 61 of 61
  and the attention's worst over the twelve layers falls from 3.04e-2 to 8.59e-3. The reference's z for block 0 is then -0.97144 against the engine's
  -0.97118 and the biases 3.5692 against 3.5603.

So the row is bf16 rounding of the router's products, of the usual size, made large by a function that is steep at that row: a remote block whose
score puts it just inside the entmax's support, at a position with two remote blocks, where the mean of the log priors does not spread the change
over twelve. Positions 160 to 191 are the only ones with two remote blocks. It is not random rows' magnitudes (the router norms its inputs), not the
window's edge and not a near tie of a choice. Real tokens passed because no row of that run stood there, not because real text cannot: a real row with
a block that near the edge would differ by as much, in this engine and in any reader that rounds.

What it is not: a fault of the engine's kernels. Whether it is one of the reference is a decision, not made here. The kind's description
(`runtime::kinds::Dash`) says the two readers of the family round the router's queries and keys to bf16 and that the reference keeps them f32. vLLM's
reader rounds at three points (the product, the normed value, and the rotary's cos and sin and its arithmetic); the engine rounds at the first alone
and the reference at none. A reference that rounds the products as the engine does passes this run, as shown; one that rounds as the reader does
would differ from the engine at the other two points by the same order, and the same steepness could carry it past the bound on another row; engine
and reference both rounding as the reader does would change the engine's bits. The check has no notion of a row near the entmax's edge as it has of a
choice near a tie. The bound was not moved.

## Not held to anything outside Glyd

- The penguin output of this release, and the lossy ones: no reference engine at hand reads the release (the earlier record: the vLLM on the machine
  ends while reading its config). The made tokens above are Glyd's alone. What stands behind them is Glyd's GPU kinds against Glyd's CPU reference on
  the release's tensors (above), and the earlier record's check that the prompt's ids are the `tokenizers` library's.
- The CPU reference itself for this family: it is written from the two readers' code, and has not been run beside either on this release.
- Images: refused by design; only text prompts were run. The model's purpose is reading pages.
- The first release of the family (baidu/Unlimited-OCR) is not on the machine and was not run.
- The lossy levels' quality: not measured (`fit` says so).

## Files

- `prompts-doc.jsonl`: the prompts (the earlier record's, `scripts/mkprompts_doc.sh` at its commit). `fit.txt`.
- `runs.log`: each start's log and the server's lines. The file times in the cache listings are the machine's local time under a "Z" in all but the
  third penguin start, whose listing is in UTC (the script was corrected between them; `scripts/session.sh` is the corrected one, which also takes
  `STREAMED`).
- `doc-time.txt`, `ids.tsv`, `made.jsonl`, `compare.txt`, `chat.txt` (`scripts/summary.sh`).
- `kindcheck-real800.txt` (its command line is cut at 600 characters; the tokens are `tokens-real800.txt`), `kindcheck-random800.txt`, `l1b2-rows.txt`,
  `row163.txt`, `row163-products-bf16.txt`.
- `scripts/`: `build.sh`, `fit.sh`, `session.sh`, `all.sh`, `time.sh`, `ask.sh`, `compare.sh`, `stats.sh`, `summary.sh`, `dev.sh`, `kindcheck.sh`;
  `build_diag.sh` and `diag.patch` (the diagnostic build: `GLYD_KINDCHECK_DASH=LAYER,POSITION` prints a row's router on both sides,
  `GLYD_REF_DASH_Q16=1` rounds the reference's router products; with `GLYD_KINDCHECK_ROWS=1` for each row's figure). The patch is for reading one
  row and is not in the engine.
- Not in the tree (raw outputs go with the pull request, `benchmarks/README.md`): each run's full prompt ids, the five log-probabilities a place, the
  raw replies, the servers' whole logs and the two diagnostic runs' 19,298 row lines each.

Discarded: nothing. Every start and every check that was run is here. The copy of the source, the builds and the packed copies made on the machine
were removed after the runs; the release stays in the GPU job's Hub cache.
