# Prompts that arrive together are read together: before and after, RTX 4080 SUPER (2026-12-05)

Follow-up to the speed table of the same day (`rtx4080s-speed-table-2026-12-05`, its second gap: the first token when several prompts arrive at
once). Before is main at 811d1485e; after is the same tree with this change; both built on the machine with the same command and flags. The
client, the prompts and the method are the speed table's. Every figure is the median of five runs on a machine nothing else was using.
Lower is better for milliseconds, higher for tokens a second.

| Model and level | | 1 user, 100-token prompt: first token, ms | decode, tokens/s | 1 user, 6,000-token prompt: first token, s | decode, tokens/s | 4 users: all users' decode, tokens/s | first token p50 / p95, ms | 16 users: all users' decode, tokens/s | first token p50 / p95, ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite 4.2 3B, penguin | before | 13.70 | 125.8 | 0.5694 | 112.2 | 473.5 | 34.0 / 54.3 | 1518 | 115.0 / 218.4 |
| | after | 13.72 | 125.8 | 0.5695 | 112.2 | 482.0 | 39.9 / 46.1 | 1561 | 95.2 / 147.1 |
| | change | level | level | level | level | +1.8% | +17% / -15% | +2.8% | -17% / -33% |
| Granite 4.2 3B, kestrel | before | 13.21 | 189.5 | 0.5656 | 159.9 | 700.3 | 32.3 / 51.6 | 2169 | 109.4 / 207.4 |
| | after | 13.21 | 189.5 | 0.5654 | 159.8 | 718.1 | 39.2 / 44.5 | 2252 | 93.2 / 140.2 |
| | change | level | level | level | level | +2.5% | +22% / -14% | +3.8% | -15% / -32% |
| Granite Swash 3B, penguin | before | 13.14 | 350.2 | 0.4142 | 329.3 | 1013 | 31.8 / 51.4 | 2315 | 107.3 / 199.8 |
| | after | 13.33 | 349.3 | 0.4148 | 329.0 | 1046 | 20.8 / 29.5 | 2471 | 58.9 / 82.1 |
| | change | level (the five runs spread 7%) | level (see below) | level | level | +3.3% | -35% / -43% | +6.7% | -45% / -59% |

Eight users whose replies are being written while eight new prompts of 100 tokens arrive together (16 users' server; medians of five rounds):

| Model and level | | the eight that decode: tokens/s a user in the 250 ms before | in the 250 ms after the arrival | in the 250 ms after that | their longest wait for a token, ms | the eight that arrive: first token, median / last, ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Granite 4.2 3B, penguin | before | 116 | 88 | 104 | 14.6 | 71.2 / 120.3 |
| | after | 112 | 81.5 | 101.5 | 42.0 | 43.2 / 76.1 |
| Granite 4.2 3B, kestrel | before | 168 | 120 | 148 | 13.9 (26 in two rounds of five) | 63.8 / 110.6 |
| | after | 168 | 116 | 148 | 41.1 | 46.4 / 77.8 |
| Granite Swash 3B, penguin | before | 212 | 124 | 160 | 13.8 | 60.8 / 107.1 |
| | after | 211 | 140 | 160 | 23.9 | 28.1 / 46.2 |

## What it is in words

- **Better:** the slowest first tokens at 16 users come a third sooner on the dense model and at well under half the time on the model with
  experts; the median at 16 users is 15% to 45% sooner; all users' tokens a second are 2% to 7% more at 4 and at 16 users (fewer passes read the
  prompts). Swash at 16 users is now 59 / 82 ms where vLLM was 43 / 45 ms in the speed table, and Granite 95 / 147 ms where vLLM was 128 / 129 ms.
- **The same:** one user, short prompt and 6,000-token prompt, first token and decode. Swash's decode for one user read 349.3 after and 350.2
  before; two more sessions of each gave 349.4 and 350.2 before, 349.3 and 349.2 after: a tenth to three tenths of a percent, at the edge of what
  two sessions of one binary differ by (`requests/swash-penguin-*-again*`).
- **Worse, and why:** at 4 users on Granite the median first token is 6 to 7 ms later (40 ms for 34). Four prompts of 100 tokens are 400 tokens,
  one pass: the four first tokens come together at about 40 ms where they came at 14, 27, 41 and 54 ms. And a user whose reply is being written
  waits for the whole pass that reads the arriving prompts: at most 42 ms for one token on Granite where it was 15 ms, with 3% to 7% fewer
  tokens in the quarter second after the arrival (on Swash 13% more: its passes are shorter in all).

## The cause, as found

The speed table read the code right and its cost wrong. The scheduler ran a prompt chunk with others only if it had at most 64 tokens
(`FUSED_ROWS`; `Sched::prefill_step` and `Sched::plan` in glyd-engine/src/sched.rs), so each prompt of 100 tokens had a pass of its own. But
"a pass of 100 tokens costs nearly what a pass of one row costs, so running them together would cost little more than running one" does not
follow: a one-row pass is 9.1 ms because it reads the weights, a 100-token pass is 13.5 ms because it computes, and its fixed part is about
4 to 5 ms (the speed table's profile: the products of 100 rows 11.3 ms, of 2,000 rows 141 ms, 0.068 ms a row). Sixteen prompts in one pass on
Granite give every prompt its first token at 141 ms (measured below): the slowest sooner than 218 ms, the median later than 115 ms. That is
what vLLM does (128 / 129 ms). On Swash one pass of everything is 69 / 70 ms: the experts' products gain much more from rows together.

Why the limit was 64: it was set on 2026-11-20 (`rtx4080s-batched-prefill-2026-11-20`) with an 8B dense model, where a pass of up to 64 rows
was the weights read once (19 ms whatever its rows) and a pass of 2,000 was compute ("one prompt at a time is right"). Nothing between was
measured. It is not a bound of memory or of a kernel's shape: a pass already held up to a chunk's tokens of many short prompts.

## The change

A prompt chunk of more than 64 tokens now joins the prompts before it while the pass's prompt tokens stay within 512 in all
(`sched::PROMPTS_TOGETHER`, `ModelStep::prefill_shared`); chunks of at most 64 tokens each still share a pass up to what it holds, as before.
The oldest prompt is always first, and a prompt that does not fit ends the pass's prompts (no later one goes before it). A prompt alone, and a
prompt longer than the bound, are cut as they were.

What bounds it is time. A pass holds a chunk's tokens whoever they are of, so room is not the bound; but the oldest prompt's first token and
every row that decodes wait for the whole pass, and past a few hundred rows a pass costs its rows. The bound was chosen from this sweep (one
binary, a development build's `GLYD_ENGINE_PROMPTS_TOGETHER`; 0 is the rule before the change):

| Most prompt tokens together | Granite penguin, 4 users: first token p50 / p95, ms | 16 users: p50 / p95 | 16 users: tokens/s in all | 8 decoding, 8 arriving: decoding users' tokens/s in the 250 ms after | their longest wait, ms | arriving: median / last, ms | Swash penguin, 4 users: p50 / p95 | 16 users: p50 / p95 | 16 users: tokens/s in all |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (before) | 34.3 / 54.7 | 115.5 / 218.4 | 1518 | 88 | 14.6 | 70.5 / 119.9 | 32.0 / 51.2 | 106.9 / 200.6 | 2315 |
| 256 | 32.8 / 43.7 | 99.9 / 174.0 | 1537 | 84 | 22.8 | 63.5 / 97.0 | 28.3 / 31.0 | 72.3 / 119.8 | 2421 |
| 512 (taken) | 40.1 / 46.6 | 95.2 / 143.0 | 1562 | 80 | 42.0 | 44.3 / 77.6 | 20.8 / 30.8 | 58.8 / 82.4 | 2469 |
| 1,024 | 39.9 / 46.7 | 104.6 / 145.3 | 1556 | 72 | 84.2 | 90.2 / 90.6 | 20.6 / 30.7 | 53.8 / 75.1 | 2484 |
| no bound | 39.9 / 43.6 | 140.7 / 141.7 | 1558 | 72 | 84.6 | 87.8 / 88.1 | 20.9 / 31.2 | 68.5 / 70.2 | 2478 |

512 has the best median at 16 users on Granite and nearly the best 95th percentile, and a decoding user's longest wait of 42 ms; 1,024 and no
bound make that wait 84 ms and the arriving prompts' median later than before the change. 256 is the choice with no figure worse than before
but the decoding users' (4 users 32.8 / 43.7 ms, the wait 23 ms), and gives up a third of the gain at 16 users (174 ms for 143; Swash 120 for
82). The 4-user median at 512 is two cases, not one: in some rounds the four arrive in time for one pass (all at 40 ms) and in some the first
goes alone (22 and 44 ms); `requests/` has each.

## Replies

- One request at a time gives the same reply before and after: 16 of 16 prompts, 64 new tokens, on each of the three configurations
  (`replies.txt`). The change does not touch a prompt that is alone.
- Sixteen at once already did not give the replies alone before the change, nor the same replies twice: on Granite at penguin 5 of 16 were the
  reply alone and 10 of 16 the same in two servers' runs; after the change 4 of 16 and 10 of 16. Kestrel: 10 and 9 of 16 as alone before, 8 and
  8 after. Swash: 13 and 14 before, 10 and 11 after. A product's kernel is chosen by the pass's rows, so a row's logits differ in their last
  bits by what shares its pass (glyd-engine/src/dynamic/rows.rs, the module's note), and these prompts (documentation cut at 100 tokens, 64 tokens
  written with `ignore_eos`) have many near ties. The change moves which requests share a pass; it adds no new kind of difference.
  `GLYD_ENGINE_BATCH_PREFILL=0` is still every reply the reply alone, bit for bit: it reads prompts one a pass and is not changed.
- The GPU job's checks with the changed binary, 39 commands, all passed (`checks.txt`): `usercheck CASE --users 4` as it is, as a round of two
  passes and with prompts one a pass, and `roundcheck CASE`, for gemma4, qwen35, qwen35-wide, dense, muse, kimi, glm, glm-dsa and glm-dsa-f8;
  `usercheck dense --users 8`; `kindcheck`; `logitscheck --fixtures glyd-engine/tests/logits` (81 comparisons, 0 not held). usercheck's four
  prompts are 5, 34, 63 and 92 tokens, so the fourth now shares the pass of the other three.

## Not changed

- A model whose sequences the server does not run in one pass (`Dyn::batchable`: one with a draft model, a stage of a model cut over GPUs, a
  description with an operation that takes one sequence): its prompts are one a pass, as before.
- `--long-prefill-token-threshold`, `--prefill-schedule-interval`, `--batch-wait-timeout-ms` and `GLYD_ENGINE_STEP_TOKENS` act as they did.
- Long prompts: a 6,000-token prompt is three passes of its own, as it was. Several long prompts at once were not measured.

## Not proven

- Two models, three configurations, one card, one day. LFM3 and Mellum of the speed table were not run again (Mellum's 16-user 95th
  percentile, 398 ms, is the same shape and should move the same way; not measured).
- Prompts of one length (100 tokens) arriving in the same instant. Mixed lengths, arrivals spread over time, and prompts between 512 and a
  chunk's tokens were not measured; the bound of 512 was chosen on Granite and Swash at 100-token prompts.
- The decoding users' cost is one pattern (8 and 8). A steady stream of arrivals makes every round's pass up to 512 prompt tokens long while it
  lasts; that was not measured.
- No quality figure: the replies of many users at once differ from the replies alone as they did before.
- The second gap of the speed table is narrowed, not closed, on Swash (82 against vLLM's 45 ms): the rest is the cost of its prompt pass
  (the speed table's first gap).

## Method

The speed table's, with these differences. Machine, image, client (`scripts/load.py`), prompts (`scripts/mkprompts.py`: the same ids, made
again from the same commit's text) and server command (`serve REPO:LEVEL --port P --users N --ctx 8192 --no-draft`, each N a new server) are
the same. The two binaries were built one after the other in one target directory (`scripts/build.sh`: `cargo build --release --locked
--offline -p glyd-engine`, `GLYD_ENGINE_ARCHS=89`, no LTO); `runs.txt` names them `base` (before) and `new` (after), and the sweep's `sweep`
is the same build as `new`. Sessions alternate before and after for each user count (`scripts/final.sh`). Every session waited for the
machine's GPU lock, for no other process on the card and for at most 6% of the threads busy. A CI job's container was alive during the first
five of the 46 sessions (Granite at penguin, one and four users; nothing of it on the card): the requests of one began with 17% of the
threads busy (one user, before) and of four with 3%; their figures are the speed table's to the last digit but one (13.70 against 13.9 ms,
125.8 against 125.9 tokens a second). The sweep's 25 sessions ran before these by the same rule; the requests of two began with 12% and 8% of the threads busy (`runs-sweep.txt`).

- `scripts/mixed.py`: eight requests of 512 new tokens begin together; one second later eight more of 128 new tokens are sent together. The
  decoding users' tokens are counted by their arrival at the client in the 250 ms before the second eight are sent, the 250 ms after, and the
  250 ms after that; the longest wait is the longest time between two tokens of one decoding user that overlaps the first 250 ms.
- `scripts/replies.py`: the 110th to the 125th of the short prompts, 64 new tokens, not streamed: one after another on one server, and all at once
  on two more servers, for each binary; texts compared.
- `scripts/sweep.sh`, `scripts/checks.sh`, `scripts/again.sh`: the sweep, the GPU checks, the two repeats of Swash at one user.

Downloads: `ibm-granite/granite-4.2-3b` (4e9c275e, 7.33 GB) and `ibm-granite/granite-swash-3b-a600m` (568a94fc, 6.05 GB), public, no token,
into the record's own directory. Free on the disk: 265 GB before, 248 GB at the least, 263 GB after everything of the record was deleted
(others use the disk too). CI's caches were read only.

## Files

- `results.tsv`: the first table's figures with each one's smallest and largest (`scripts/summarize.py`). `sweep.tsv`: the sweep's.
- `mixed.tsv`: a line a round of every session of `mixed.py`, the sweep's too.
- `requests/`: a line a request of the before and after sessions. The sweep's request files are not in the tree.
- `replies.txt`, `checks.txt`, `runs.txt` and `runs-sweep.txt` (each session's command, the card, the load and the other processes before and after).
- Not in the tree: the servers' own logs and the replies' texts.
