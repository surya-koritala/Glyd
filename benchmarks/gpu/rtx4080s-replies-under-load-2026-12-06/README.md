# Why a reply differs beside other requests, and from run to run: Granite 4.2 3B at penguin, RTX 4080 SUPER (2026-12-06)

The prompts-together record of 2026-12-05 (`rtx4080s-prompts-together-2026-12-05`, with that change) found that 16 requests sent at once do not get the replies they get one at a time (5 of 16 the same on
Granite 4.2 3B at penguin), nor the same replies in two runs (10 of 16). This record says why, with a measurement for each part. Greedy, the
repetition penalty off, the same prompts (documentation cut at 100 tokens, 64 new tokens, `ignore_eos`), main at 2e6571b0e, nothing in the
engine changed.

## The answer

1. **No request reads another's values.** A reply's tokens and every log-probability listed are the same, bit for bit, beside other prompts'
   content as beside its own group's. What changes is which kernel computes a row's products, and that is picked by how many rows the pass
   has: the step product to 16 rows, its other form from 17 to 64, the prompt kernel from 65 to 511, the decoded matrix's dense product from
   512. The first operation whose output differs is the first product of the first layer; norms, attention and sampling follow from it.
2. **Every divergence but one place is at a tie of bf16 logits.** The logits are bf16: between 16 and 32 they sit on a grid of 0.125 nat. One
   at a time, the two likeliest tokens are the *same bf16 value* at 123 of 4,096 steps (3.0%). Of 154 first divergences, 94 were at such a
   tie, 56 at one step of the grid (0.0625 or 0.125 nat), one at 0.25. Three were one place (one prompt, step 45) where the token alone led
   by 1.0 nat: chased below, it is a place where the model's own arithmetic at bf16 is that unsteady (the same lead reads from +1.4 to -3.0
   nats over 16 ways of computing the rows before it, and -1.1 for one request alone on a server asked twice), not a row computed wrongly.
3. **Run to run is the arrival order, nothing else.** Sixteen connections begun at the same moment reach the server in another order each
   time, and a request's place decides how many of its first tokens ride in later prompts' passes. The same order sent again as one list on a
   new server gives the same 16 replies (4 of 4 servers). The request that arrives last gets the reply alone (4 of 4).
4. **A second cause needs no load at all:** the same request asked a second time on the same server goes on from the kept sequence, so its
   prompt's last token is computed in a pass of one row, not of 100. Only 5 of 16 replies are then the first time's; from the second time on
   they stay the same.
5. **It is avoidable today at a price.** `GLYD_ENGINE_BATCH_PREFILL=0` makes 16 at once the replies alone, 16 of 16, tokens and every
   listed log-probability (four groups of prompts tried), and the second time the first time. It costs 3.8% of all users' tokens a second at
   16 users, the first token 37% (median) and 49% (95th percentile) later, a decoding user's longest wait 36 ms for 15 ms while prompts
   arrive, and the kept sequence (a conversation's next turn reads its whole prompt again). One user alone loses nothing.

What Glyd can say truthfully: *lossless is a statement about the weights (every weight is the original's). A request computed the same way
gets the same reply: alone on a server just started, every time; the same arrivals, every time. Beside other requests, or going on from the
cache, a reply may differ where two candidates are within a step or two of the bf16 logits' grid, and from there on. That is what vLLM, SGLang and
llama.cpp say of themselves by default. `GLYD_ENGINE_BATCH_PREFILL=0` holds every reply to the reply alone, bit for bit, at the cost above.*

## 1. Where the first differing token comes from

`scripts/ask.py` asks for the five likeliest tokens' log-probabilities at each step (`logprobs: 5`), one request after another on one new
server, then 16 at once on others; `scripts/gaps.py` finds each reply's first step that parts and reads, in the run alone, how far the token
chosen instead was behind the one chosen alone. Four groups of 16 prompts; every server new, so nothing is found in the cache
(`divergences.tsv`, a line a divergence):

| Prompts | Servers asked 16 at once | Replies the reply alone | First divergences | the two the same bf16 logit alone | 0.0625 nat behind | 0.125 | 0.25 | 1.0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| group 0 (the earlier record's 16) | 10, and 1 as a list | 5 to 7 of 16 a server | 110 | 76 | 2 | 32 | 0 | 0 |
| group 1 | 2 | 10 and 10 | 12 | 1 | 3 | 7 | 1 | 0 |
| group 2 | 2, and 1 as a list | 10, 11 and 9 | 18 | 7 | 1 | 7 | 0 | 3 |
| group 3 | 2 | 9 and 9 | 14 | 10 | 0 | 4 | 0 | 0 |
| all | 18 (288 replies) | 134 | 154 | 94 | 6 | 50 | 1 | 3 |

- **The grid.** Every gap printed is a whole multiple of 0.0625: the logits are bf16 values, which are 0.125 apart between 16 and 32 and
  0.0625 apart between 8 and 16. Alone, the two likeliest tokens are the same bf16 value at 45, 29, 26 and 23 of each group's 1,024 steps. A
  reply of 64 tokens has two such steps on average; which of two equal logits is taken turns on a last bit of either.
- **How much the same step moves** (`moves.txt`, `scripts/noise.py`; group 0, every step with the same tokens before it, 6,329 steps over 11
  servers): the gap between the two tokens likeliest alone is unchanged at 62.3% of steps, moved by one step of the grid or less at 34.8%, by
  more at 2.8%, and by 0.875 to 2.0 nats at 14 steps. The choice changed at 110 steps (1.74%): at 78 of the 287 steps where the two were the
  same value alone (27%), at 32 of the 326 where they were one step apart (10%), nowhere else in this group.
- **The one place at a clear gap** (group 2's first prompt, step 45, after `kv_`: `bytes` alone at -0.331 with `cache` at -1.331; at once
  `cache` led). Chased (`scripts/chase.sh`, `replies.txt`):
  - it comes again: the group as one list on two new servers, the same 16 replies, the same step;
  - nothing of the other rows is in it: with the other 15 prompts replaced by another group's (twice, two groups), this prompt's tokens and
    every listed log-probability of its 64 steps are the same bits;
  - it needs no other request: asked alone twice on one server, the second time (from the kept sequence, one row computed by another
    kernel) `cache` leads by 1.125;
  - it is gone when the kernels are held: with `GLYD_ENGINE_BATCH_PREFILL=0`, and with `GLYD_ENGINE_ONE_STEP=0 GLYD_ENGINE_KEEP=0`, the list
    is the replies alone, 16 of 16, every listed log-probability the same;
  - the step is unsteady whatever is done: with the prompt sent at each of the list's 16 places (at place k its first 15 - k decode steps
    ride in later prompts' passes; the 45 tokens before the step were the same in every one), `bytes` less `cache` read

    | place | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 (none rides: alone) |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | nats | -1.625 | 1.375 | -1.875 | -3.0 | -3.0 | 1.25 | -1.625 | -0.875 | -0.5 | -1.625 | 1.25 | -1.125 | -0.875 | 0.0 | -2.125 | 1.0 |

    Twelve of the 16 choose `cache`, four `bytes`; the reply alone is one of the four. A step whose lead moves over 4.4 nats with the last bits
    of earlier rows is a place where the bf16 computation does not settle the token, not a row computed from another's state.

## 2. The logits of a row alone and in a pass of several

`glyd-engine roundcheck dense --dir DIR` on the release itself, a text's tokens (`checks.txt`; 8 steps, 100,352 logits a step):

| The row's step | Logits that differ from the row alone | Largest difference | KL, largest (mean) |
| :--- | ---: | ---: | ---: |
| 2, 8, 16 rows, other sequences' rows | 0 of 802,816 | 0 | 0 |
| 32, 48, 63, 64 rows, other sequences' rows | 665,588 of 802,816 (83%), the same at each size | 0.39 | 1.2e-3 (4.3e-4) |
| 8 and 16 rows, beside a prompt's chunk | 0 | 0 | 0 |
| 32 to 64 rows, beside a prompt's chunk | 83% | 0.39 | 1.2e-3 (4.3e-4 to 4.6e-4) |
| 128 rows, beside a prompt's chunk of 127 | 242,459 of 301,056 (81%) | 0.28 | 2.1e-4 (1.1e-4) |
| 256 rows, beside a chunk of 255 | 670,559 of 802,816 (84%) | 0.34 | 2.6e-3 (1.0e-3) |
| 512 rows, beside a chunk of 511 | 670,744 of 802,816 (84%) | 0.29 | 1.6e-3 (5.4e-4) |
| any size, another prompt's content beside it | 0 | 0 | 0 |

- A largest difference of 0.39 is three steps of the grid; most logits move by one. Four of five logits differ because the hidden values
  are bf16 too: a last bit of a product's fp32 sum that falls the other side of a rounding is a whole bf16 step in the next layer's input.
- **Which kernel.** A development build's `GLYD_OP_DUMP` hashes every row after every operation (`operations.txt`, `scripts/opdiff.py`). The
  last token of a prompt of 100, in the prompt's pass of 100 rows and in a pass of that one row (the same request again): the embedding's
  norm is the same, the first layer's first product (`Linear`, the queries, keys and values) is not, and every later operation's output
  differs. The products are the only operation chosen by the pass's rows (`Dyn::lin_whole` in glyd-engine/src/dynamic/mod.rs, the routes of
  glyd-engine/src/fold.rs): at this level on this card the step product to 64 rows (to 16 rows one form, bit for bit the row's own; 17 to
  64 another), the prompt kernel from 65 to 511, from 512 the matrix decoded to bf16 and a dense product. A pass's time shows the same
  places (`passes.txt`): 8.2 ms at 1 row, 9.5 at 16, 9.3 at 17, 12.8 at 64, 12.5 at 65.
- **The prompt's own rows are not touched by a row that rides.** A prompt of 100 alone and the same prompt beside one decode row (a pass of
  101): every output of each of the prompt's 100 rows the same after all 280 operations. So on main, where a prompt over 64 tokens has a pass of its own, 16 at once differ from
  alone only by the decode rows that ride in the 15 later prompts' passes: `passes.txt` has the steps (0 rows and a prompt, then 1 to 15 rows
  and a prompt, then 16 rows).

## 3. The same 16 at once, twice

- Ten new servers asked 16 at once: 5 to 11 of 16 replies the same between any two (`replies.txt`, each against each). Every server ran the
  same steps (`passes.txt`); what differs is which prompt was taken first, second, and so on: the request ids of four servers are in
  `replies.txt`, four different orders.
- One request whose prompt is the list of the 16 (the same arrivals every time): three new servers, 16 of 16 the same.
- The order held: a server asked 16 at once, then a new server asked the same prompts as one list in the order of the first one's request
  ids (`scripts/order.sh`): 16 of 16 the same on three of four. The fourth gave 14 of 16, the two that differed being the first two ids;
  with those two the other way round, 16 of 16 (the server numbers a request when it is read and queues it a moment later: for two requests
  the two orders were not the same; the engine's trace does not name the prompts, so this is the explanation that fits, shown only by the
  result).
- By place (`scripts/byplace.py`, four servers): the 16th request to arrive got the reply alone on 4 of 4, the others on 20 of 60. Nothing
  of its decoding rides in a prompt's pass.
- In one process, no network: `glyd-engine usercheck dense --dir DIR --users 16 --tokens 64 --prompt-tokens 100` twice gives the same
  digest of every reply's tokens and sample logits (`checks.txt`).

So there is no race in how a pass is composed: a reply is a function of the request, the row counts of the passes its tokens ran in, and
what the cache held of it.

**The cache, with no load.** One request at a time, the same 16 a second time on the same server: 5 of 16 the first time's (group 0), 7 of 16
(group 2); a third time, and 16 at once after that, the second time's (`replies.txt`, the server asked many ways). The trace shows why: the first time a prompt pass of 100 tokens, the second a pass of 1 (the
sequence is kept in its slot and the request goes on from it; the last token is computed again for its logits, by the step product). With
`GLYD_ENGINE_KEEP=0` the second time is the first, 16 of 16 (`switches.tsv`).

## 4. What the checks assert, and why they pass

- `usercheck CASE --users N` (the GPU job runs it at 4 users, three ways): each prompt replied to alone, then all at once. With prompts
  together, the default, the replies that differ are **counted, not refused**; on the job's random dense model it prints `at once: 1 of 4
  replies the reply alone (prompts together)` and passes (`checks.txt`). It refuses a difference only with `GLYD_ENGINE_BATCH_PREFILL=0`
  (4 of 4, logit for logit). What it does require by default: steps of several rows happened, a step held both decode rows and a prompt's
  chunk, graphs and pieces give the same bits as eager passes, and (`--stagger`) a reply does not change with what the other prompts hold.
- `roundcheck CASE`: a row's logits bit for bit the row's own in a step of 16 rows or fewer, and unchanged by another sequence's content at
  any size; past 16 rows the differences are printed (the table above) and held only to `--kl` where one is given.
- `logitscheck` holds one sequence alone to stored bits and to a reference; `keepcheck` a kept sequence to one that never ended. Neither
  compares a reply under load with the reply alone.
- So the checks hold what the design says (glyd-engine/src/dynamic/rows.rs, the module's note; docs/serve-api.md, "Requests" and the
  fingerprint's "What it promises"): rows never read each other, 16 rows or fewer keep their bits, and with the switch every reply is the
  reply alone. None asserts that a reply under load is the reply alone by default, and it is not. docs/serve-api.md says a reply "may depend
  in its last bits on what ran beside it"; it does not say that it also depends on what the server kept of the same request (the second
  time), nor how often a last bit turns a token (here: more than half the replies of 64 tokens).
- The rows of 16 sequences served at once, held to the CPU reference of the layer kinds on the same weights (`usercheck --ref`, tokens by a
  rule, 100-token prompts, `refcheck.txt`): it FAILS its bound on this release (KL mean 3.3e-4 for 1.0e-4, largest 3.9e-3 for 2.5e-4; the
  best token the reference's at 114 of 114 rows where its lead clears 0.1), and fails it the same with the round of two passes (3.2e-4) and
  with `GLYD_ENGINE_BATCH_PREFILL=0` (3.3e-4), where every row is its own pass's bits. Two sequences: 2.0e-4, and 1.6e-4 with the switch.
  So rows that share passes are no further from the reference than rows alone; the distance is the engine's bf16 arithmetic on this model,
  and it is of the size two of the engine's own kernels differ by (section 2: 4.3e-4). See "Bug or expected".

**The other engines, by their own words.** vLLM: "does not guarantee the reproducibility of the results by default, for the sake of
performance"; online, only `VLLM_BATCH_INVARIANT=1` makes outputs independent of batch size and order (its docs/usage/reproducibility.md and
docs/features/batch_invariance.md: its own matmul that accumulates along K in a fixed order at every row count, a batch-invariant norm,
attention with one split, "may impact performance"); its FAQ says batching changes move the logits and "once a different token is sampled,
further divergence is likely". SGLang's FAQ ("The results are not deterministic, even with a temperature of 0") names the same two causes
measured here, dynamic batching ("different batch sizes can cause PyTorch/CuBLAS to dispatch to different CUDA kernels") and prefix caching,
and offers `--disable-radix-cache` with one request at a time, or `--enable-deterministic-inference`. llama.cpp's server says of
`cache_prompt` that logits are not guaranteed bit-for-bit identical for different batch sizes (prompt processing against token generation),
so the option can cause nondeterministic results. None of them was run for this record.

## 5. Making a row's arithmetic independent of who shares its pass

Measured (`switches.tsv`; "at once = alone" is two groups of prompts, each side on a new server; "again" is the same ask a second time on
the same server):

| Switch | 16 at once = alone | alone again = alone | at once again = at once | what it does |
| :--- | ---: | ---: | ---: | :--- |
| none | 5 to 7 (ten servers), and 10 and 10, of 16 | 5 of 16 | 8 (one server) | |
| `GLYD_ENGINE_BATCH_PREFILL=0` | 16 and 16 | 16 | 16 and 16 | prompts one a pass, the round two passes, decode passes of 16 rows at most, nothing kept |
| `GLYD_ENGINE_ONE_STEP=0 GLYD_ENGINE_KEEP=0` | 16 and 16 | 16 | 16 and 16 | the round two passes, nothing kept |
| `GLYD_ENGINE_ONE_STEP=0` | 16 and 16 | 5 | 9 and 7 | the round two passes; the cache stays |
| `GLYD_ENGINE_KEEP=0` | 6 and 10 | 16 | 13 and 6 | nothing kept; rows still ride in prompts' passes |
| `GLYD_ENGINE_DECODE_FROM=1000000` | 6 and 10 | 5 | 11 and 9 | no decoded matrix (not reached at these sizes anyway) |

The two-pass round with nothing kept is exact here because main already gives a prompt over 64 tokens a pass of its own and 16 users decode
in 16 rows; `GLYD_ENGINE_BATCH_PREFILL=0` is the one that holds it for short prompts and more users too.

What it costs (`speed.tsv`, `mixed.tsv`; the speed table's client and method, medians of five, each session a new server on a machine nothing
else was using; 16 users and the mixed round run twice, the second in brackets):

| | none | `ONE_STEP=0 KEEP=0` | `BATCH_PREFILL=0` |
| :--- | ---: | ---: | ---: |
| 1 user, 100-token prompt: first token, ms | 13.97 | 13.92 | 13.92 |
| decode, tokens/s | 125.8 | 125.9 | 126.0 |
| 1 user, 6,000-token prompt: first token, s | 0.5692 | 0.5683 | 0.5685 |
| 4 users: all users' decode, tokens/s | 473.7 | 472.3 | 471.8 |
| first token p50 / p95, ms | 34.0 / 54.4 | 33.3 / 68.9 | 33.3 / 61.5 |
| 16 users: all users' decode, tokens/s | 1518 (1518) | 1462 (1461) | 1461 (1461) |
| first token p50 / p95, ms | 115.2 / 218.8 (115.3 / 219.3) | 157.7 / 325.4 (157.5 / 325.3) | 157.4 / 324.8 (157.7 / 325.0) |
| 8 decoding while 8 prompts arrive: tokens/s a decoding user in the 250 ms after | 88 (88) | 60 (60) | 60 (60) |
| their longest wait for a token, ms | 14.7 (14.7) | 36.0 (36.0) | 36.1 (36.1) |
| the arriving prompts' first token, median / last, ms | 70.9 / 119.9 (71.2 / 120.1) | 84.8 / 164.0 (84.6 / 163.5) | 85.2 / 164.5 (85.2 / 164.5) |

Not in the table, and the larger cost for a chat: with nothing kept, a conversation's next turn reads its whole prompt again (0.57 s for
6,000 tokens here, where going on from the kept sequence is a pass of the new tokens).

Not a switch away; estimates, not measurements:

- **One kernel at every row count.** The prompt kernel for a step of one row would cost its smallest pass, 12.5 ms at 65 rows where the step
  product takes 8.2 ms at one: a single user's 126 tokens a second would be about 80 (estimate from `passes.txt`; that kernel was not run
  below 65 rows). The step product for a prompt is already slower than the prompt kernel at 64 rows (12.8 ms against 12.5 at 65).
- **Two launches in a mixed step** (the rows that decode through the step product, the prompt's rows through the prompt kernel, in the one
  pass): a row's kernel would then turn on what the row is, not on who shares the pass, for up to 16 decode rows. Each weight is read twice
  in such a step, so its GPU time should be near the two-pass round's (the 3.8% above at 16 users) while a decoding user keeps a token every
  round. Not built. It would not make the second time the first: a kept sequence's rows were written by the step product where a prompt's
  are the prompt kernel's.
- **Logits kept in fp32 for the choice** would remove the exact ties, not the cause: the same step's two likeliest logits already move by a
  grid step at a third of the steps, so the hidden values' own rounding moves a logit by about 0.03 nat. From the density of gaps near zero
  (4.5% of steps within one grid cell) the choice would change at about 1.2% of steps for 1.74% now (estimate).
- **The same sums in both kernels** (one order along K whatever the rows, as vLLM's batch-invariant matmul) is the change that would keep
  batching, the one-step round and the cache and still hold the bits. It is a kernel project (the prompt kernel on this card splits a
  product's K stages over blocks by the pass's tiles), not estimated here.

## Bug or expected

- Expected by the design, and now measured: every difference is the choice of the product's kernel by the pass's rows (and, for the second
  time, by what was kept). No row read another row's state, padding or cache; no race in a pass's composition.
- Not a bug, but not said anywhere a user reads: the second time a request is asked alone on the same server it may get another reply than
  the first time (5 of 16 the same here), with nothing else running.
- Open, and reported as found: `usercheck --ref` does not pass on the Granite 4.2 3B release at penguin at its lossless bound (KL mean
  1.0e-4, largest 2.5e-4), with 2 or 16 sequences, prompts together or one a pass (mean 1.6e-4 to 4.1e-4, largest 5.7e-4 to 3.9e-3; every
  best token the reference's where its lead clears 0.1). The GPU job does not run this check on a release. Whether the bound, set on the
  fixtures, is too tight for a release on tokens made by a rule, or the engine is further from the reference here than it
  should be, was not looked into; it has nothing to do with load.

## Not proven

- One model, one level, one card, prompts of one length (100 tokens of documentation, a text that gives many near ties), 64 new tokens.
  Granite Swash (13 to 14 of 16 in the earlier record) and kestrel were not run again; a model with experts has a second source where its
  expert cache computes on the host (docs/serve-api.md).
- Greedy only. A drawn token (a seed, temperature above 0) was not measured.
- The one place at a clear gap: shown to be the step's own unsteadiness under the kernels' rounding (16 ways, one request alone among
  them), not shown against an fp32 computation of that step; which of the two tokens an exact computation would choose is not known.
- That the two requests of the fourth server were queued in the other order than numbered: inferred from the replies.
- The other engines' behaviour is their documents' and sources', not measured.
- Prompts that share a pass (the prompts-together change, and prompts of 64 tokens or fewer on main) put the prompt's own rows in a pass
  of another size too; the prompt kernel's bits were compared only between passes of 100 and 101 rows.

## Method

Machine, image, prompts and server command are the speed table's (`rtx4080s-speed-table-2026-12-05`): an RTX 4080 SUPER, the GPU job's image,
`serve ibm-granite/granite-4.2-3b:penguin --port P --users 16 --ctx 8192 --no-draft`, prompts as token ids made by `scripts/mkprompts.py` from
the documentation at 811d1485e (the earlier record's ids). The engine is main at 2e6571b0e built on the machine (`scripts/build.sh`: `cargo
build --release --locked --offline -p glyd-engine`, a development build, which reads the tuning variables used here: `GLYD_OP_DUMP`,
`GLYD_ENGINE_TRACE_SCHED`, `GLYD_ENGINE_DECODE_FROM`). Every session is a new server under the machine's GPU lock (`scripts/session.sh`).
The speed sessions waited for no other process on the card and at most 6% of the threads busy (`runs.txt` has each session's state). The reply
sessions did not wait for that: CI's GPU tests held about 500 MiB of the card during the first of them, which changes no bit (the same
replies came again later on a quiet machine).

- `scripts/replies.sh first cold dumps flags`: a server asked many ways one after another; then alone, 16 at once (six servers), as one list
  (three), three more groups, without log-probabilities;
  the operation dumps; each switch (a server asked alone, then another group at once, then both again; a server asked the other way round).
- `scripts/order.sh`: four servers asked at once, each followed by a server asked the list in that order; the fourth's swap; a dump.
- `scripts/chase.sh`: the clear gap's sessions. `scripts/speed.sh`: the costs (`load.py`, `mixed.py`) and a pass's time by rows (`lens.py`).
- `scripts/checks.sh`, `scripts/refcheck.sh`: the engine's own checks on the release and on the job's random model.
- `scripts/collect.sh` made the files below from the sessions' output.

Download: `ibm-granite/granite-4.2-3b` (4e9c275e, 7.33 GB), public, no token, into the record's own directory (`pull.txt`); deleted with
everything else of the record when it was done. Free on the disk: 265 GB before, 251 GB at the least, 265 GB after (others use the disk too). CI's caches were read only.

## Files

- `divergences.tsv`: a line a first divergence (file, prompt, step, the gap alone between the two likeliest, the same gap in the other run,
  the two tokens, whether the other's token was the second likeliest alone, how far behind it was), and a summary a comparison.
- `replies.txt`: replies the same, each new server against each; the order held; by place; the clear gap's checks.
- `moves.txt`, `switches.tsv`, `operations.txt`, `passes.txt`, `speed.tsv`, `mixed.tsv`, `checks.txt`, `refcheck.txt`, `runs.txt`, `pull.txt`.
- Not in the tree: the replies' texts and log-probabilities, the operation dumps (8 to 49 MB each), the servers' logs.
