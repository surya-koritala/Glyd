# Long context past 40,960 tokens on an L4: the plain dense row, 12-bit pages, the host tier, sinks (#842, from #181)

What #181 left: a needle test past 40,960 tokens with a release of the plain dense family, with the 12-bit lossless pages, with the host tier of KV
pages, and with attention that has sinks. The earlier record of the feature is `../../rtx4080s-long-context-2026-12-07` (LFM3-1.7B, bf16 pages, one
16 GB card); its `needle.py` is the test used here, unchanged.

**Result. Three of the four parts ran; sinks did not.**

- **(a) The plain dense row past 40,960.** MiniCPM5-2B (model type `llama`, the row #811 took the 40,960 limit from) and Granite 4.2 3B (a family of
  described layers on the same dense lowering) were each served at 131,072 tokens of context. Both found the planted number at 2% and 50% of a prompt of
  about 103,000 tokens and at 2% of one of about 126,000. A prompt past the context was refused in words. The 40,960 limit was not Granite's: its row
  never had it.
- **(b) The 12-bit pages.** With `GLYD_KV=lossless`, the plan for MiniCPM5-2B at two users took the 12-bit pages (9.7 GiB of cache against bf16's 10.5).
  Served so, it found the number in every prompt, two prompts of about 103,000 tokens at once included, with the bf16 run's replies character for
  character. One user keeps bf16 because the pages' one-time cost of 1.5 GiB is more than the 1.1 GiB they save on one sequence. Granite 4.2 3B never
  takes them: its heads have 64 channels, and the pages take 128, 256 or 512.
- **(c) The host tier.** Granite 4.2 3B served one user at 131,072 tokens. A second conversation of 103,072 tokens pushed 77,328 tokens of the first one's
  keys and values to the host. The first conversation's next turn then took 75,184 of them back and gave its first token after 6.7 s, against 85.8 s with
  the tier off. Its reply, and every other reply, was the tier-off one character for character.
- **(d) Sinks past 40,960: not run, moved to #841.** Granite Swash's releases are held to 8,192 tokens by their own config. The one release of the last
  six months that has sinks and a longer limit is Flint (40B, 79.6 GB), and no level of it fits this machine.

Machine: AWS g6.2xlarge, one NVIDIA L4 (23,034 MiB, sm_89, driver 620.70.06), 30 GiB of RAM, 8 vCPU, the GPU job's image
(`nvidia/cuda:13.0.3-devel-ubuntu24.04`). Nothing else was on the card during a run (0 MiB before each start). Engine: main 4d754dad (v0.39.0 and what
merged since), built as the GPU job builds it (sm_89, no LTO). Models: `openbmb/MiniCPM5-2B` (released 2026-09-06; `LlamaForCausalLM`, 42 layers of 2,048,
2 KV heads of 128 channels, 131,072 tokens of context with no rope scaling; 5.0 GB in bf16) and `ibm-granite/granite-4.2-3b` (released 2026-08-07;
`granite`, 40 layers of 2,560, 8 KV heads of 64 channels, 131,072 tokens; 7.3 GB in bf16), both at penguin. Date: 2026-12-10, 07:50 to 09:22 UTC.

    glyd-engine serve MODEL --context 131072 --users 1                              # (a)
    GLYD_KV=lossless glyd-engine serve openbmb/MiniCPM5-2B --context 131072 --users 2  # (b)
    glyd-engine serve ibm-granite/granite-4.2-3b --context 131072 --users 1 --kv-host-memory 12   # (c), and --kv-host-memory 0
    python3 needle.py --url http://127.0.0.1:PORT --tokens N --depth D --max-tokens 600

## How

Each run is one server start and its requests, in a container of the GPU job's image, with the queue's GPU lock held (`scripts/lc.sh`). The card's memory was
read every 2 s from before the start to the end. `/v1/glyd/info` was read once the server answered, and `/stats` after the requests.
`scripts/lcdrive.sh` names every run with its flags and requests. `scripts/fits.sh` holds `glyd-engine fit` on this machine for each plan before anything
was served (`fits.txt`).

- The needle test is `../../rtx4080s-long-context-2026-12-07/needle.py`. It builds a ledger of made-up entries with one planted line ("the access number of
  the Larkspur archive is 2810238") and asks for the number at temperature 0. needle.py sizes the prompt from a first count and lands about 3% over what it
  is asked for on these two tokenizers. A first ask of 127,000 made prompts of 131,037 and 131,628 tokens, which with room for the reply are past 131,072.
  They were refused (rows below). The longest was then asked for at 122,000, in a server start of its own (the `-longest` runs).
- For two users at once (b), two needle.py run together, each with its own seed, number and depth.
- `scripts/kvneedle.py` (c) sends three requests to a server of one user:
  1. conversation A, the needle prompt of about 100,000 tokens (fact at 2%);
  2. conversation B, another ledger as long (another seed and number, fact at 50%), which takes A's pages;
  3. A's second turn: A, its reply, and the question again.

  It reads `/stats` `kv_host` before and after the last one.

Both models think before they answer; the reply's last line is the number (`*-needle.jsonl` hold every reply).

## (a) Past 40,960 tokens

Which limit #811 took: in `support.rs` before that change, the row "plain dense" (model types `llama`, `mistral`, `qwen2`, `qwen3`, `ministral3`) had
`max_ctx: Some(40960)`. The row "described layers", which `granite` is in (`describe::LAYERS`), had `max_ctx: None`. Granite 4.2 runs on the dense lowering
and loader of the plain dense kind (its own row's `Lossy { kind: Kind::Qwen3 }`: the description and the dense lowering, the dense loader the engine;
`keepcheck dense` ran on it), but its context was never held to 40,960. MiniCPM5-2B is in the row that was. Its limit is now its own: `fit` plans 131,072 and refuses 150,000 for Granite ("takes at most 131072 tokens
of context here").

| model | prompt tokens | fact at | found | first token | whole reply |
| :--- | ---: | ---: | :--- | ---: | ---: |
| MiniCPM5-2B | 103,376 | 2% | yes | 71.1 s | 74.4 s |
| MiniCPM5-2B | 103,376 | 50% | yes | 72.2 s | 77.8 s |
| MiniCPM5-2B | 126,368 | 2% | yes | 108.5 s | 112.3 s |
| MiniCPM5-2B | 131,628 | 2% | refused (400), longer than the context | | 0.20 s |
| MiniCPM5-2B | 145,260 | 2% | refused (400) | | 0.21 s |
| Granite 4.2 3B | 103,078 | 2% | yes | 93.0 s | 98.0 s |
| Granite 4.2 3B | 103,078 | 50% | yes | 95.3 s | 102.6 s |
| Granite 4.2 3B | 125,882 | 2% | yes | 137.0 s | 142.7 s |
| Granite 4.2 3B | 131,037 | 2% | refused (400): "131037 tokens and asks for up to 600 more, 131637 in all" | | 0.12 s |
| Granite 4.2 3B | 144,651 | 2% | refused (400) | | 0.15 s |

The times are what one run saw, not a measurement of the prompt rate (speed is #840).

Why few releases of the plain dense row go past 40,960: the row refuses a scaled rotary ("has rope scaling, which this engine does not run yet",
`cli::dense_lacks`). The releases of the last six months of that row that claim 131,072 tokens mostly scale theirs, and are refused before a download:
`microsoft/HARC-Llama-3.1-8B-Instruct` (2026-07-02) and `microsoft/UserLM-2.0` (2026-10-01) use Llama 3.1's `llama3` scaling, and
`kakaocorp/kanana-2-3b-instruct` (2026-07-24) uses YaRN. Its Qwen3-based releases stop at 40,960 by their own config. MiniCPM5-2B is one with a plain
rotary to 131,072.

## (b) The 12-bit pages

The plan takes the 12-bit pages where `GLYD_KV=lossless` asks for them, the attention has rings they take (heads of 128, 256 or 512 channels, or a latent),
and they reserve no more than bf16 for the plan (`plan::sizing::one_gpu_pages`). Only a server's plan takes them (`serve`, or `fit --users N`; a `fit`
without `--users` plans `run`, which keeps bf16: so the `GLYD_KV12_ALWAYS=1` line of `fits.txt`). `fit --users N --json` for MiniCPM5-2B at 131,072 tokens
on the L4 preset (`scripts/kvbytes.sh`, `kvbytes.txt`; `GLYD_KV12_ALWAYS=1`, a development build's switch, shows the 12-bit plan where it is not taken):

| users | bf16 | 12-bit pages | taken |
| ---: | ---: | ---: | :--- |
| 1 | 5,637,832,704 | 6,021,867,296 | bf16 |
| 2 | 11,274,977,280 | 10,453,411,616 | 12-bit |

A sequence in 12-bit pages is 4,431,544,320 bytes, 79% of its 5,637,144,576 in bf16. The 12-bit plan also pays 1,590,322,976 bytes once, whatever the
number of users: a raw slab for one sequence's pages and the rows a pass unpacks (`kv12::once_bytes`). At one user that is more than the 1.1 GiB the pages save.
From two users on it is less. The earlier record's LFM3-1.7B (heads of 128, one user) kept bf16 for this reason. On Granite 4.2 3B,
`GLYD_KV=lossless` changes nothing at one or two users (`fits.txt`): 64-channel heads have no 12-bit rings, and they stay bf16 (`plan::takes_twelve`).

Served at two users, the server said "Made the 12-bit KV tables of MiniCPM5-2B in 12 s (once: kept in the cache)" and `/v1/glyd/info` `precision.kv`
`12-bit`, `memory.kv_bytes` 10,411,969,452:

| request | prompt tokens | fact at | found | first token | reply against bf16's (a) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| one | 103,376 | 2% | yes | 76.4 s | the same, character for character |
| one | 103,376 | 50% | yes | 78.6 s | the same |
| two at once (seed 11) | 103,832 | 10% | yes (4216238) | 191.4 s | |
| two at once (seed 12) | 103,450 | 90% | yes (5037523) | 112.1 s | |
| one (its own start) | 126,368 | 2% | yes | 113.5 s | the same |

## (c) The host tier

Granite 4.2 3B, one user, 131,072 tokens: the pool holds one context. B's 103,072 tokens do not fit beside A's, so B takes the pages of A's last
77,328 tokens, which go to the host where the tier is on. Run once with `--kv-host-memory 12` and once with `0`:

| request | prompt tokens | found | first token, tier on | first token, tier off | reply, on against off |
| :--- | ---: | :--- | ---: | ---: | :--- |
| A, turn 1 | 103,078 | yes | 92.7 s | 92.4 s | the same, character for character |
| B | 103,072 | yes (9928454) | 95.7 s | 95.8 s | the same |
| A, turn 2 | 103,188 | yes | 6.7 s | 85.8 s | the same |

`/stats` `kv_host` with the tier on: before A's second turn 4,833 blocks stored (77,328 tokens, 6.3 GB) and none returned. After it: 9,671 stored, 4,699
returned (75,184 tokens), 0 evicted, 0 refused, 0 declined, 8 waited. Copies ran at 1.78 GB/s to the host and 2.25 GB/s back. The (a) runs had the default
tier on (8 GiB) too: Granite's second needle prompt sent 4,708 blocks of the first to the host (`runs.txt`).

## Memory: the plan against the card

| run | plan: weights | plan: keys and values | plan: work | plan on the card | card at its most | engine's own peak |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5-2B, 1 user, bf16 | 3.2 GiB | 5.3 GiB | 0.9 GiB | 9.4 GiB | 9,502 MiB (9.3 GiB) | 8.8 GiB |
| MiniCPM5-2B, 2 users, 12-bit | 3.2 GiB | 9.7 GiB | 0.9 GiB | 13.8 GiB | 14,282 MiB (13.9 GiB) | 13.3 GiB |
| Granite 4.2 3B, 1 user, bf16 | 4.6 GiB | 10.0 GiB | 1.2 GiB | 15.8 GiB | 15,610 MiB (15.2 GiB) | 14.9 GiB |

"Plan on the card" is the server's plan line without the 0.8 GiB it keeps free. "Card at its most" is `nvidia-smi`'s memory in use, read every 2 s; the
card had 0 MiB in use before each start. "Engine's own peak" is `/v1/glyd/info` `memory.peak_bytes`, which leaves out the CUDA context and cuBLAS's
workspace. The figures did not move while the prompts were read: the pools are taken at the start. The tier-on run (c) showed the same 15,610 MiB as the
tier-off run.

## (d) Sinks: why this did not run

- Granite Swash, `ibm-granite/granite-swash-2b` (dense) and `granite-swash-3b-a600m` (MoE), both released 2026-07-01, have a learned sink a head on every
  layer. Their own configs say `max_position_embeddings` 8,192, and the engine holds a model to its own limit. `fit ... --context 65536` says
  "granite-swash-2b takes at most 8192 tokens of context here" (and the same for the 3B; `fits.txt`). No Swash release can be served past 40,960.
- `RecursiveSI/flint` (released 2026-10-21; 39.8B parameters, 2.8B active, a sink a head, 262,144 tokens; 79.6 GB in bf16) is the release of the last six
  months with sinks and a longer limit that the engine runs. `fit RecursiveSI/flint --context 65536` on this machine: no level fits. Wren takes 24.9 GiB of
  GPU memory against the L4's 21.9 free. With its experts in the computer's memory it needs 27.8 GiB of that memory (19.8 GiB of experts) against 25.1 free
  (`fits.txt`). The RTX 4080 SUPER machine (16 GB, 60.9 GiB of RAM) has the memory for its experts but not the disk: 71 GB free for a 79.6 GB download.
- For #841: Flint at wren on a card of 32 GB or more (26.7 GiB at 131,072 tokens on the L4's preset). Or with its experts in the computer's memory, on a
  machine with 28 GiB or more of it free (19.8 GiB of experts, 6 GiB kept for the system) and 100 GB of free disk. Its heads have 128 channels, which the
  prompt kernel takes with a sink. It runs in bf16 pages only: an attention with sinks over 12-bit pages is refused by name ("the pages' attention has no
  sink", src/dynamic/attn.rs).

## What it does not say

- One run of each row, on one card, two models. The needle is one fact in uniform filler; a set of harder long-context tasks (a RULER subset) is #840's.
- The first-token times include reading the whole prompt once. They are single samples, not a measurement of the prompt rate at long context (#840).
- MiniCPM5-2B and Granite 4.2 3B at penguin only, and no draft model.
- The host tier: one user, bf16 pages, one dense model. The 12-bit pages with the tier on (b's /stats show 9,397 blocks stored to the host, at 0.19 GB/s,
  none asked back), a recurrent family, and swap were not run at this length.

Files: `runs.txt` (each run's start lines, plan, card memory, `/v1/glyd/info` and `/stats` excerpts), `*-needle.jsonl`, `b-minicpm-pair.jsonl`,
`c-granite-on-kv.jsonl`, `c-granite-off-kv.jsonl` (every request with its reply), `fits.txt`, `kvbytes.txt`, `scripts/` (`lc.sh`, `lcdrive.sh`,
`fits.sh`, `kvbytes.sh`, `kvneedle.py`, `summarize.py`; QW is the work directory and E the engine).
