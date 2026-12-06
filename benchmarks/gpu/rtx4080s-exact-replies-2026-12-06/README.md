# A reply the same bits alone, under load and from the cache: `--exact-replies`, Granite 4.2 3B, RTX 4080 SUPER (2026-12-06)

The record before this one (`rtx4080s-replies-under-load-2026-12-06`) found why a reply beside other requests is not the reply alone: a
row's product kernel is picked by the pass's rows, and a request asked again goes on from keys and values another kernel wrote. It left one
switch that holds the bits, `GLYD_ENGINE_BATCH_PREFILL=0`, which gives up batching the prompts, the one-pass round and the kept sequence.
This record is of the mode that keeps them: `glyd serve MODEL --exact-replies` (issue 206), with that change.

## The answer

1. **It holds.** Granite 4.2 3B at penguin, 16 users, prompts of 10 to 6,000 tokens, 64 new tokens, greedy and drawn at temperature 0.8
   with a seed, four groups of 16 prompts: every reply of every new server was the same request's reply alone on a new server, its tokens
   and every listed log-probability (the chosen token's and the five likeliest, at each of 64 steps): **3,328 of 3,328 replies on 15 new
   servers.** 16 at once on three servers (384 of 384); arriving 20 ms and 150 ms apart (256 of 256); 8 arriving once the other 8 decode
   (128 of 128); a second server alone (128 of 128); a group asked three times on one server, at once, at once again and alone, and the
   other way round (1,152 of 1,152 on three servers: the second and third asks go on from the kept prompts); a conversation's next turn on the server that
   answered its first, against the same conversation sent whole to a new server (1,280 of 1,280 on five servers, half of them next turns). The default gives 5 to 7 of 16 at once and 5
   of 16 the second time (the record before).
2. **A row's logits are the row's own at every size.** `roundcheck dense --exact` on the release, 100,352 logits a row: the row alone
   against the row in decode steps of 2, 16, 17, 33 and 64 rows and in passes of 17, 64, 65, 200, 511, 512 and 1,000 rows beside a
   prompt's chunk; a prompt whole against the prompt in chunks of 1 to 255 tokens, beside rows that decode, and with five other prompts in
   one pass; a prompt's last token run again from the kept prompt; a next turn going on from the kept prompt against the conversation
   read whole. 0 logits differ in each of 42 comparisons.
3. **What it costs** (the table below): decoding nothing; a 6,000-token prompt's first token 28% later; at 16 users 2% of the tokens a
   second and a first token 39% (median) to 48% (95th percentile) later; a decoding user's longest wait while prompts arrive 60 ms for 42.
   A server without the flag is level with main's build.
4. **A lossy level holds too, and experts are refused.** The same release at kestrel: 1,024 of 1,024 replies on five
   new servers; its rows and the scheduler's replies at kestrel and wren, 0 logits differ. Granite Swash 3B (experts and a
   sliding window) is refused at the start, in words, and serves without the flag.
5. **It is held on every pull request** on random models (the GPU job: `roundcheck dense --exact`, `usercheck dense --exact` at 4 and 20
   users, with pools too small for 8, at each lossy level, and the refusals of five other families).

## 1. The design, and why it is exact

A reply is a function of the request alone when every row of it is computed by arithmetic that turns on nothing but the row. Three things
turned on something else, and the mode fixes each (glyd-engine/src/dynamic/rows.rs `exact`):

- **The products.** By default the kernel is picked by the pass's rows (the step product to 16, another form to 64, the prompt kernel to
  511, the decoded matrix's dense product from 512). In the mode a row is computed by what it is (`Dyn::lin_exact`): a row that decodes in
  launches of at most 16 rows of the step product, which the record before found bit-equal at 1 to 16 rows; a prompt's row in one tile of
  the prompt kernel a launch (`fold::tile_linear`, at most 128 rows). A launch of one tile has its blocks, its split of K and its
  workspace from the matrix and the GPU alone (`prompt_run` at one tile), so a row's sums do not turn on how many rows are launched with
  it or where it is among them: measured here from 1 row to 128, at every place a chunk's cut can put it. The decoded dense product is
  never taken (its tile is picked by the rows).
- **The attention.** A chunk of one token took the decode kernel, a longer one the prompt kernel, and the two sum a row's keys in other
  orders. In the mode a prompt's rows take the prompt kernel whatever the chunk's length, and a row that decodes the decode kernel
  (`Dyn::attn_read`). The prompt kernel's bits for a row are its position's alone (`attncheck` holds its rows in two calls to the one
  call's bits; section 3 here, chunks of 1 to 999), so a prompt cut into chunks anywhere is the prompt whole; the decode kernel's plan is the sequence's own.
- **The cache.** A token's keys and values are then one thing as a prompt's row and another as a decode step's, and a conversation sent
  whole has its earlier replies as prompt. So the scheduler goes on only from prompts (`Sched::exact`): a finished sequence is kept cut
  back to its prompt; blocks are named, and a running sequence's start shared, within the prompt; a next turn finds the turn before's
  prompt and reads its reply again as prompt, as the whole conversation does. A sequence sent back for room and run again reads its
  prompt as a prompt and each token it wrote a step, never drawing or sending them again.

Passes run eager or as a graph of rows that decode (pieces are captured for a pass's rows, not for which of them decode), and no step is
launched ahead of the one before. Norms, activations and sums act on a row alone, as the record before measured. The draw is the
request's own: its seed, its row's candidates.

Not one kernel was changed. What the design rests on is measured, not derived from the kernels' source alone: so a server with the mode
compares a dozen passes at its start on the GPU it is on (`Dyn::exact_self_check`) and refuses the mode in words where a bit differs.

**The other engines** (their sources, not run): vLLM's `VLLM_BATCH_INVARIANT=1` makes one arithmetic for every row (its own matmul with
a fixed order along K at every row count, a batch-invariant norm, attention with one split), so a decode step and a prompt's row are the
same and its prefix cache needs no rule. SGLang's `--enable-deterministic-inference` switches its attention backends, products and sampler to deterministic forms,
and its arguments list which attention backends keep the radix cache in that mode. Glyd's mode keeps two arithmetics, a prompt's and
a decode step's, each fixed, and gives the cache a rule; it changes no kernel.

## 2. Replies

`scripts/exact_ask.py` asks for 64 new tokens with the five likeliest tokens' log-probabilities at each step, tokens named by id; a group
is 16 prompts of 10, 23, 50, 100, 100, 150, 250, 400, 600, 900, 1,300, 1,800, 2,500, 3,500, 4,800 and 6,000 tokens of the repository's
documentation; `scripts/exact_cmp.py` holds each reply to the same request's reply alone on a new server (`replies.tsv`, a line an ask).
Greedy is temperature 0; drawn is temperature 0.8 with a seed a prompt. Every server is new and started with
`serve ibm-granite/granite-4.2-3b:penguin --users 16 --ctx 8192 --no-draft --return-tokens-as-token-ids --exact-replies`.

| Servers (each new) | How its 16 requests come | Asks of 16 | Replies | Tokens the reference's | Every listed log-probability the reference's |
| :--- | :--- | ---: | ---: | ---: | ---: |
| t1, t2, t3 | at once | 24 | 384 | 384 | 384 |
| p1, p2 | one every 20 ms; one every 150 ms | 16 | 256 | 256 | 256 |
| m1 | 8 at once, the other 8 once those have their first token | 8 | 128 | 128 | 128 |
| a3 | one after another (a second server alone) | 8 | 128 | 128 | 128 |
| w1, w3 | a group at once, at once again, then one after another | 48 | 768 | 768 | 768 |
| w2 | a group one after another, again, then at once | 24 | 384 | 384 | 384 |
| n1, n4 | a first turn one after another, then its next turn one after another | 32 | 512 | 512 | 512 |
| n2, n5 | a first turn at once, then the next turns at once | 32 | 512 | 512 | 512 |
| n3 | a first turn one after another, then the next turns arriving while others decode | 16 | 256 | 256 | 256 |
| all 15 | | 208 | 3,328 | 3,328 | 3,328 |

Half of every server's asks are greedy and half drawn; each of the four groups is asked each way. The references are two more servers:
a1 (every request alone) and a2 (every next turn alone, sent whole).

- **The cache is used.** A server does not tell a request what it found unless told every caller is one user
  (`GLYD_ENGINE_CACHED_USAGE=1`); three more servers started so count it (`cache.txt`): the same group at once a second time found 22,452 of its 22,483 prompt tokens in the
  cache and took 1.1 s for 3.6; a third time, one after another, the same 22,452; a next turn found 22,466 of its 23,987 (the first
  turn's prompt; the 64 tokens of the first reply and the 30 after them are read as prompt), one at a time and at once. w3, n4 and n5
  are those servers, and their replies are in the table.
- **The next turn.** The second turn's prompt is the first prompt, the first reply's 64 tokens as the reference server gave them, and 30
  tokens more. Sent to the server that answered the first turn it goes on from the kept prompt; the reference is the same prompt sent to a
  server that holds nothing.
- Through the scheduler in one process, every logit of every row a token was chosen from (`usercheck dense --exact --dir DIR`,
  `checks.txt`): 16 users and 40 users (decode steps of more than 16 rows), at once, 1, 2 and 5 rounds apart, a second and third time, the
  next turns one at a time and at once, greedy and drawn: 0 logits differ.

## 3. A row's logits by its pass

`roundcheck dense --exact --dir DIR --level penguin --users 64 --chunk 1024 --ctx 4096` (`checks.txt`): 42 comparisons, 0 logits differ
in each. The engine reports the form each matrix's prompt rows take: the prompt kernel's tile in 161 of the release's 161 matrices.

| What is compared with the sequence alone | Sizes | Logits that differ |
| :--- | :--- | ---: |
| a row that decodes, in a step with other sequences' rows | 2, 16, 17, 33, 64 rows | 0 of 401,408 each |
| a row that decodes, in a pass with a prompt's chunk | 17, 64, 65, 200, 511, 512, 1,000 rows; 16 rows that decode and a chunk of 48 and of 200 | 0 of 401,408 each |
| that prompt, in chunks beside the rows, against the prompt alone | chunks of 16, 63, 64, 199, 510, 511, 999, 48, 200 | 0 of 100,352 each |
| a prompt of 600, its logits and 4 steps after it, in chunks | 3, 16, 17, 64, 100, 127, 128, 129, 255 tokens; 48 tokens a token a pass | 0 of 501,760 each |
| prompts in one pass, each one's logits and 4 steps after it | 15, 56, 74 and 598 rows (prompts of 150, 7, 300, 40, 1 and 100) | 0 |
| a prompt's last token again from the kept prompt, and 4 steps | | 0 of 501,760 |
| a prompt of 200, and of 583, gone on with to 600 | | 0 of 501,760 each |
| a next turn of 625 going on from the first turn's kept prompt of 600, against the conversation whole | | 0 of 501,760 |

The first run of this check found one product the mode had missed: the gated MLP's first product took the decoded dense way from 512
rows by a path of its own, and every pass of 512 rows or more differed (19 of 66 lines failed, 84% to 93% of the logits). With that path
closed in the mode, the check passes. That is what the check is for.

## 4. What it costs

The speed table's client and method (`scripts/load.py`, `scripts/mixed.py`; medians of five; each session a new server that waited for
no other process on the card and at most 6% of the threads busy). Three servers: main's build at 8cdb3a6b9 ("before"), this build with
no flag, and this build with `--exact-replies` (`speed.tsv`, `mixed.tsv`; 16 users and the mixed round twice, the second in brackets):

| | main's build | this build, no flag | this build, `--exact-replies` |
| :--- | ---: | ---: | ---: |
| 1 user, 100-token prompt: first token, ms | 13.78 | 13.99 | 13.85 |
| decode, tokens/s | 125.8 | 125.9 | 125.9 |
| 1 user, 6,000-token prompt: first token, s | 0.5692 | 0.5697 | 0.7276 |
| the prompt, tokens/s | 10,541 | 10,532 | 8,247 |
| 4 users: all users' decode, tokens/s | 481.6 | 478.9 | 472.1 |
| first token p50 / p95, ms | 39.9 / 46.4 | 39.7 / 46.5 | 49.9 / 59.6 |
| 16 users: all users' decode, tokens/s | 1559 (1562) | 1560 (1558) | 1528 (1503) |
| first token p50 / p95, ms | 95.7 / 143.8 (95.2 / 143.6) | 95.2 / 137.0 (95.5 / 137.9) | 132.5 / 202.6 (136.7 / 210.4) |
| 8 decoding while 8 prompts arrive: tokens/s a decoding user in the 250 ms after | 80 (80) | 80 (80) | 68 (68) |
| their longest wait for a token, ms | 42.0 (42.0) | 42.1 (42.0) | 60.3 (60.3) |
| the arriving prompts' first token, median / last, ms | 43.9 / 78.0 (45.2 / 79.9) | 43.7 / 76.5 (43.6 / 76.7) | 66.4 / 112.8 (66.5 / 112.9) |

The second 16-user session with the flag ran while other work held the machine's processors (its one-minute load was 33, where the
others' was 1 to 6: `speed.tsv`'s `load1_u16`); its 1,503 is that, and the first session's 1,528 is the figure.

- **Decoding is free**: a row that decodes takes the kernel it took.
- **A prompt is read slower**: 8,250 tokens a second for 10,530 (a chunk of 512 rows is four launches of a tile where the default takes
  one product of the decoded matrix). A prompt of 65 to 128 tokens takes the launch it took; a first token under load is later because
  prompts that share a pass are launches of 128 rows where the default has one of up to 512, and a pass of rows that decode and a
  prompt's chunk reads each weight twice.
- **A next turn reads the last reply again** as part of its prompt (about 0.12 ms a token here: 60 ms for a reply of 500 tokens), where
  the default goes on from it. With `GLYD_ENGINE_BATCH_PREFILL=0` it reads the whole conversation again.
- **The default is unchanged**: this build with no flag against main's, 125.9 and 125.8 tokens a second for one user, 0.5697 and 0.5692 s
  to a 6,000-token prompt's first token, 1,560 and 1,559 tokens a second at 16 users.

Against the switch that held the bits before (the record before, same machine and client: `GLYD_ENGINE_BATCH_PREFILL=0` lost 3.8% of the
tokens a second at 16 users, first token 37% and 49% later, and the kept sequence): the mode's cost under load is of the same size, it
keeps a decoding user's tokens coming while prompts arrive (60 ms longest wait, not a prompt pass), and it keeps the cache.

## 5. A lossy level, and a model with experts

**kestrel** (about 6.5 bits a weight, packed on the machine in 12 s; another layout of the packed matrices, so other kernels of the same
two kinds). The same sessions in a shorter form, against kestrel's own references (`replies.tsv`): 16 at once (128 of 128), one every 20
ms (128 of 128), arriving while others decode (128 of 128), a group asked three times (384 of 384), first turns and next turns at once
(256 of 256): 1,024 of 1,024, tokens and every listed log-probability. And the engine's checks on the release at kestrel and at wren
(`checks.txt`): `roundcheck dense --exact` at the sizes of section 3 and `usercheck dense --exact` at 16 users, 0 logits differ. On the
random model the GPU job's lines hold kestrel, linnet and wren.

**Granite Swash 3B** (`ibm-granite/granite-swash-3b-a600m`: experts and a sliding window). `serve ... --exact-replies` stops at its
start (`refusal.txt`), having read the release, with: "exact replies (--exact-replies) are not held for this model: it has experts, whose
products group a pass's rows by expert. Without the flag it is served as before; GLYD_ENGINE_BATCH_PREFILL=0 holds every reply to the
reply alone another way, with prompts one a pass and nothing kept (docs/serve-api.md)." Without the flag the same command serves it
(two requests answered). The refusal is tested on every pull request on the random models of five families (`usercheck CASE --exact
--refuse`: muse, kimi and glm for experts, qwen35 for recurrent layers, gemma4 for its sliding window), and each said why in those words.

## 6. The check on every pull request

The GPU job (`.github/workflows/gpu-tests.yml`, the step "Exact replies") runs, on the random plain dense model: `roundcheck dense --exact
--users 64 --chunk 512 --ctx 2048`; `usercheck dense --exact` at 4 users and at 20 (more rows that decode than one launch's 16);
`GLYD_ENGINE_PAGES=24 usercheck dense --exact --users 8` (sequences sent back for room run again as they first ran: 3 were); both checks
at kestrel, linnet and wren; and `usercheck CASE --exact --refuse` for muse, qwen35, gemma4, kimi and glm, which passes where the engine
refuses the case in words. Every comparison is of every logit; none is counted. Run here by the build measured (`checks.txt`): 15 commands, 268 comparisons passed, none failed;
and the engine's standing checks by the same build: `kindcheck`, `logitscheck --fixtures`, `usercheck dense --users 4`, `usercheck gemma4
--users 4`, `roundcheck dense`, `keepcheck dense`, each passed..
The scheduler's rules are held on any computer by two unit tests (`sched::tests::exact_replies_*`), and the fingerprint's test holds
that the mode changes it.

## What the mode refuses

At the start, in words (`Dyn::exact_refusal`): experts (a product over the experts groups a pass's rows by expert); recurrent layers;
latent and compressed attention; a sliding window; images; a matrix held as released in FP8 or dense; a draft model; more than one GPU;
layers in the computer's memory; keys and values in 12-bit pages; and any GPU whose kernels fail the start's check.

## Not proven

- One GPU class. The tile's independence of its rows is measured on this card's kernels (GeForce Ada's stream-K prompt kernel); on
  another GPU the start's check decides, and it has not run on one.
- One release and its random twin. Other plain dense releases pass the same whitelist and were not run.
- Replies of 64 tokens; prompts up to 6,000 tokens in a context of 8,192. A context filled to its end, and a request cancelled
  mid-reply, were not asked.
- A sequence sent back for room: held in one process on the random model (3 sent back, 0 logits differ), not on a server under a load
  that runs its memory out.
- The chat endpoints go through the same scheduler; the requests here were plain completions of token ids.
- `glyd run` in the terminal reads the whole conversation at every turn (it did before): each turn is a prompt read alone, which the row
  check covers; it was not run here.
- Why the tile holds is argued from its plan and measured; the kernels' source was not proven to have no other dependence on the rows.

## Method

Machine, image and client are the record before's: an RTX 4080 SUPER, the GPU job's image, the engine built on the machine
(`scripts/build.sh`: a development build) at this change, and main at 8cdb3a6b9 for "before". Every session is a new server under the
machine's GPU lock (`scripts/session.sh`), and from 04:08 UTC none began while a CI GPU job was in progress on the machine.
Two of the speed sessions ended while a CI GPU job had just begun (`runs.txt`, its last lines: main's build's second mixed round, 04:35, and the
no-flag build's second mixed round, 04:54; the first overlapped the job by about 30 s with the model loaded, and that job passed); their figures are the
bracketed ones of the mixed rows, level with the first.

- `scripts/proof.sh`: the reply sessions (`ref servers again turns` at penguin, `ref lite` at kestrel); w3, n4 and n5 are `again`'s and
  `turns`' asks on servers started with `GLYD_ENGINE_CACHED_USAGE=1`.
- `scripts/cost.sh`: the costs. `scripts/chk.sh` with the lists `scripts/checks-c5.txt` to `c8` (`checks.txt`'s sections): the engine's
  checks. `scripts/collect.sh` made the files; `checks.txt` keeps every line of the release's row check and, of the others, the lines
  that are not a pass with their count.

Download: `ibm-granite/granite-4.2-3b` (4e9c275e, 7.33 GB) and `ibm-granite/granite-swash-3b-a600m` (568a94fc, 6.05 GB), public, no token, into the record's own directory (`pull.txt`); deleted with
everything else of the record when it was done. Free on the disk: 265 GB before, 223 GB at the least seen, 245 GB after, with nothing of the record
left (other work on the machine was downloading models over the same hours). CI's caches were read only.

## Files

- `replies.tsv`: a line an ask (its server, way, group, draw, turn; replies, those with the reference's tokens, those with every listed
  log-probability the reference's, steps), and the totals.
- `cache.txt`, `checks.txt`, `speed.tsv`, `mixed.tsv`, `refusal.txt`, `runs.txt`, `pull.txt`.
- Not in the tree: the replies with their log-probabilities, the servers' logs.
