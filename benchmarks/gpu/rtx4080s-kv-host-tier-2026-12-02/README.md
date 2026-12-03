# The host tier of KV pages: time to the first token of a resumed conversation, RTX 4080 SUPER, gemma-4-12B at kestrel (2026-12-02)

The measurement #569 asks for: a conversation whose KV blocks left the GPU for other conversations comes back for its next turn. Its time to the first token with the
host tier on (`--kv-host-memory 8`, the default's size: the blocks are copied back from the computer's memory) against off (`--kv-host-memory 0`: the prefix is run again),
on the real server (`glyd-engine serve`) with real requests (`/v1/chat/completions`, streamed).

**Result. At a prefix of about 4,000 tokens the tier gives the first token in 0.31 to 0.74 s where running the prefix again takes 1.15 s. At about 1,000 tokens it is
slower than running the prefix again (0.40 s against 0.29 s), the server copies blocks back for the first such conversation of a start only, and every later one is still
slower than with the tier off (0.37 s against 0.29 s). With the tier on, a new prompt that takes blocks from a finished conversation pays for their copy to the host first:
its own first token comes 0.08 s (1k) to 0.34 s (4k) later than with the tier off.**

Machine: the project's GPU machine, one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D (32 threads), 60 GiB of RAM, Ubuntu 26.04.1,
kernel 7.0.0-44. Engine: main a83b52344, built on the machine in the GPU job's image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`, kernels for sm_89, no LTO: `scripts/build.sh`).
Model: `google/gemma-4-12B-it:kestrel` (the packed release `glyd/gemma-4-12B-kestrel` in the GPU job's Hub cache), no draft model. Date: 2026-12-02 (23:09 to 23:20 local,
04:09 to 04:20 UTC on the 3rd). The server ran in a container of that image under the machine's GPU lock; no other container ran during any start (`runs.log`), the GPU
held 305 MiB before each start and 11,653 MiB with the model loaded.

## How the blocks were made to leave the GPU

    glyd-engine serve google/gemma-4-12B-it:kestrel --port 8377 --users 2 --ctx 8192 --no-draft --kv-host-memory 8      # on (0: off)

- `--users 2 --ctx 8192` is a plan of 1.2 GiB of keys and values (1,291,059,200 bytes, bf16): the pools hold two sequences of 8,192 tokens, 16,384 tokens in all. No
  development setting was used (`GLYD_ENGINE_PAGES` was not set).
- `--no-draft`: a model with a draft model has no host tier (docs/serve-api.md).
- One start of the server (`scripts/kv_run.sh`, `scripts/ttft.py`): a first request that says how many words make a token; one conversation of two turns with nothing
  between them (its blocks stay on the GPU); then three conversations, each a first turn (a document of made-up words of about 1,024 or 4,096 tokens and a question, 16
  new tokens, temperature 0), then **four other conversations of about 4,250 tokens each, two at a time (17,000 tokens, more than the pools hold)**, then the second turn
  (the first turn, its reply and one more question). Every document is different, so nothing is shared between conversations.
- Five starts for each of the two lengths and the two settings, 20 starts and 80 conversations in all (`scripts/kv_all.sh 5`), the GPU lock given back between starts.
- The time to the first token is the client's: from the request's first byte to the first streamed chunk that carries text, on the same machine over loopback.

That the blocks left and came back is the server's own count: `/stats` `kv_host` before and after each part is in every record of `kv-ttft-1024.jsonl` and `kv-ttft-4096.jsonl`. With the tier on, the
four other conversations of the first measured conversation of a start (16,915 to 17,179 prompt tokens) stored 1,057 to 1,072 blocks on the host, and its second turn
was given 61 to 64 blocks back at 1k (`returned`; its first turn's 984 to 1,035 tokens are 61 to 64 whole blocks of 16); at 4k every second turn was given 245 to 250
back (first turns of 3,932 to 4,017 tokens: every whole block). With the tier
off `/stats` has no `kv_host` and the second turn takes as long as a first turn of its length, which is what running the prefix again costs.

## The second turn's first token

Median, least to most, and the count; seconds. `summary.txt` has every value (`cat kv-ttft-1024.jsonl kv-ttft-4096.jsonl > kv-ttft.jsonl`, then `scripts/summary.py kv-ttft.jsonl`).

| prefix | second turn | tier off | tier on | blocks copied back |
| :--- | :--- | ---: | ---: | ---: |
| 1k | blocks still on the GPU (nothing between the turns) | 0.036 (0.036 to 0.038, n=5) | 0.036 (0.036 to 0.036, n=5) | |
| 1k | after the others, first conversation of a start | 0.288 (0.285 to 0.296, n=5) | **0.396** (0.386 to 0.406, n=5) | 61 to 64 |
| 1k | after the others, second of a start | 0.286 (0.278 to 0.288, n=5) | 0.370 (0.367 to 0.381, n=5) | 0 |
| 1k | after the others, third of a start | 0.286 (0.277 to 0.297, n=5) | 0.367 (0.367 to 0.372, n=5) | 0 |
| 4k | blocks still on the GPU | 0.044 (0.036 to 0.044, n=5) | 0.048 (0.047 to 0.050, n=5) | |
| 4k | after the others, first conversation of a start | 1.148 (1.147 to 1.150, n=5) | **0.739** (0.733 to 0.743, n=5) | 245 to 249 |
| 4k | after the others, second of a start | 1.148 (1.125 to 1.149, n=5) | **0.487** (0.484 to 0.488, n=5) | 247 to 250 |
| 4k | after the others, third of a start | 1.150 (1.125 to 1.152, n=5) | **0.305** (0.304 to 0.309, n=5) | 245 to 248 |

Over all 15 second turns after the others: 1k off 0.286 s (0.277 to 0.297), on 0.372 s (0.367 to 0.406); 4k off 1.148 s (1.125 to 1.152), on 0.487 s (0.304 to 0.743).

## What it shows

- **4k: the tier works, and gets faster over a start.** The first copy back of a start takes the first token to 0.74 s, the second to 0.49 s, the third to 0.31 s,
  against 1.15 s to run the 4,000 tokens again; five starts agree within 10 ms at each place. Why the first copies of a start are the slow ones was not looked into.
- **1k: the copy back is slower than running the tokens again.** 0.40 s against 0.29 s, in all five starts. A block of this model on the host is 5,505,076 bytes (16
  tokens of every layer's keys and values: `held_bytes` / `blocks`, 8,587,918,560 / 1,560), so a 1,000-token prefix is about 350 MB to copy.
- **After that first copy back, a 1k conversation is never given its blocks again in that start** (`returned` stays where it was in 10 of 10 later conversations),
  and its second turn then takes 0.37 s, 0.08 s more than with the tier off. The engine copies back only where it prices the copy below running the tokens again, by
  the rate its copies have run at (`kv_host::pays`, docs/serve-api.md); a first copy slower than the prompt pass would turn it off for the start, which is what the
  counts show. That the host tier had let the blocks go is ruled out by one more start with `--kv-host-memory 16` (`larger-tier-16gib.jsonl`, `.log`): 62 blocks back
  for the first conversation (0.402 s), none for the second though nothing had been evicted from the host by then (`evicted` 0; 0.463 s), none for the third (0.431 s).
  The rule itself was not instrumented: the engine does not say why a block was not copied back.
- **The tier costs the other requests.** A block that leaves the GPU is copied to the host before the step that writes over it, inside the prompt pass of the request
  that takes it. First turns, which find nothing anywhere:

| prefix | first turn | tier off | tier on |
| :--- | :--- | ---: | ---: |
| 1k | no block displaced (0 to 5 stored on the host during it) | 0.262 (0.261 to 0.287, n=20) | 0.263 (0.261 to 0.291, n=10) |
| 1k | 62 to 65 blocks displaced | | 0.344 (0.340 to 0.376, n=10) |
| 4k | 122 to 125 blocks displaced | 1.124 (1.122 to 1.148, n=20) | 1.472 (1.442 to 1.473, n=5) |
| 4k | 246 to 251 blocks displaced, the first such of a start | | 1.820 (1.808 to 1.854, n=5) |
| 4k | 247 to 251 blocks displaced, later ones | | 1.461 (1.436 to 1.468, n=10) |

  The second turns that were not given blocks back at 1k pay the same (0.37 s where a first turn of that length with the tier off takes 0.26 to 0.29 s).
- **The default tier is small beside this model's blocks.** 8 GiB hold 1,560 blocks, 24,960 tokens of conversation; the pools on the GPU hold 16,384 tokens in 1.2 GiB,
  where a sliding layer keeps its window alone. By the third conversation of a start the host had evicted 1,765 to 2,526 blocks.
- A turn that goes on from blocks still on the GPU has its first token in 0.036 to 0.050 s, tier on or off: that is what a copy back is short of.
- `usage` said no `prompt_tokens_details.cached_tokens` in any reply of this run, also for the turns that went on from blocks on the GPU or copied back, and
  `/stats` `prefix_hit_tokens` was null; the counts above are `kv_host`'s.

## Against #569's criterion

"Measure the time to first token of a resumed long conversation with the tier and with a recompute, on an RTX 4080 SUPER with 64 GB RAM, and commit the result": this
record, on the machine named there (it reports 60 GiB). Long conversations (4k) resume 1.6 to 3.8 times sooner with the tier; short ones (1k) do not, and are slower with it on.

## What it does not say

- One model, one level, one card; five starts a figure. Lengths between 1k and 4k and past 4k were not run, nor the 12-bit lossless pages (`keepcheck --kv-host --kv12`
  holds their bits on random models; a block of them is smaller).
- Two trial starts before the run (one with six other conversations, which overfilled the 8 GiB tier; one with the final settings and two conversations) tried the
  scripts and are in no figure. Nothing of the 20 starts was discarded.
- The replies' text was not compared between the settings (`keepcheck --kv-host` holds a resumed conversation's tokens on random models in the GPU job).
- The machine's CPU runners were not stopped: the load average at the starts was 1.1 to 9.3 (`runs.log`). The spread within each figure is a few ms all the same.

## Files

- `kv-ttft-1024.jsonl`, `kv-ttft-4096.jsonl` (the run's one file, `kv-ttft.jsonl`, parted by prefix length): one record a conversation (tag `on|off-LENGTH-START`): both turns' times and usage, the other conversations' prompt tokens, `/stats` (prompt tokens,
  prompt-pass time, `kv_host`) before and after each part. `summary.txt`: the figures above from it.
- `runs.log`: each start's containers, GPU memory and load average, and the client's lines. `serve-on-4096-1.log`: one server's start (its plan).
- `larger-tier-16gib.jsonl`, `larger-tier-16gib.log`: the start with a 16 GiB tier.
- `scripts/`: `build.sh` (the engine), `kv_all.sh` (the run), `kv_run.sh` (one start), `ttft.py` (the client), `summary.py`.
