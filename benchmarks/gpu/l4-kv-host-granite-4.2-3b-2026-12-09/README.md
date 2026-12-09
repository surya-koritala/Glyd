# The host tier of KV pages on a recent release: a conversation resumed from the host gives the same reply, L4, Granite 4.2 3B (2026-12-09)

#569's first acceptance criterion on a release of the last six months: a conversation whose blocks left the GPU for another and that comes back for its next
turn continues with the same tokens as one that never left. The earlier proofs were on random models (the GPU job's `keepcheck --kv-host`) and on
gemma-4-12B, which is now older than six months.

**Result. The same replies with the tier on and off, and token for token in the check that compares against a slot that never lost a block.** Served:
the second turn of the first conversation had 66 of its blocks (1,056 tokens) copied back from the host, and its reply is the tier-off reply character
for character, as are the two first turns'. Its first token came in 0.070 s with the tier on and 0.202 s with it off. `keepcheck dense --kv-host` on the
release's own weights: PASS, both turns token for token.

Machine: AWS g6.4xlarge, one NVIDIA L4 (23,034 MiB, sm_89), 64 GiB of RAM, the GPU job's image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`). Engine: main
e10e1d48d with the changes of PR 912 (the service's pull and its GPU look; nothing in the KV path), built as the GPU job builds it. Model:
`granite4.2:3b` (ibm-granite/granite-4.2-3b, released 2026-08-07, bf16, 7.33 GB), lossless (penguin). Date: 2026-12-09, 14:52 UTC.

## How

`scripts/run.sh`: in one container, `glyd-engine serve granite4.2:3b --users 1 --ctx 4096 --no-think` with `--kv-host-memory 8` and then `0`. Both runs
use `GLYD_ENGINE_PAGES=200`, a development build's variable that holds the pools to 200 blocks of 16 tokens. Without it, the L4's pools hold both
conversations, and only 10 blocks went to the host and back. `scripts/kvresume.py` sends three requests, at temperature 0 and with streaming:

1. Turn 1 of conversation A: 50 lines of made-up records and a question (1,410 prompt tokens).
2. Conversation B: 100 other lines and a question (2,782 tokens). It takes most of A's blocks.
3. Turn 2 of A: turn 1, its reply, a second question (1,463 tokens).

Then `GLYD_ENGINE_PAGES=24 glyd-engine keepcheck dense --kv-host --dir SNAPSHOT --ctx 1024` runs on the release's directory.

## The figures

| request | prompt tokens | reply, tier on against off | first token, on | first token, off |
| :--- | ---: | :--- | ---: | ---: |
| A, turn 1 | 1,410 | the same (25 tokens) | 0.327 s | 0.338 s |
| B | 2,782 | the same (40 tokens) | 0.464 s | 0.459 s |
| A, turn 2 | 1,463 | the same (26 tokens) | 0.070 s | 0.202 s |

- `/stats` `kv_host` with the tier on, before A's turn 2: 194 blocks stored, none returned. After it: 268 stored, 66 returned, 0 evicted, 0 refused,
  0 declined. Copies ran at 0.65 GB/s to the host and 2.2 GB/s back.
- `keepcheck.txt`: A's blocks left the GPU for the others' (40 stored on the host). Its second turn found 80 of its 96 prompt tokens, as it should, with 5 blocks
  copied back. Both turns' replies match the same passes run by hand in a slot that never lost a block, token for token.
- Replies: `kv-on.json`, `kv-off.json` (each request's reply, usage and time to the first token; /stats' `kv_host` before and after A's turn 2).
  `resume.txt` is the comparison as the run printed it.

## What it does not say

- One dense model, one card, one run each way. The first-token times are single samples, not a measurement of the tier's speed.
  That measurement is `../rtx4080s-kv-host-tier-after-fix-2026-12-03`.
- The pools were held small by a development variable. On this card with this model, a 4,096-token context leaves room for both conversations.
- `usage` reports no cached tokens here. The requests carry no `cache_salt`, and the server was not told its callers are one user.
- A recurrent family, 12-bit pages and swap were not run here. They are covered on random models by the GPU job's `keepcheck --kv-host` and `usercheck`.
