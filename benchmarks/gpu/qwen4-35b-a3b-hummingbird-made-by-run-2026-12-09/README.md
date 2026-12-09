# Qwen/Qwen4-35B-A3B at hummingbird, the directory made by `glyd-engine serve MODEL:hummingbird` itself (2026-12-09)

The release of 2026-12-03 (revision c93e56b8, 113.7 GB of bf16), served as `glyd-engine serve Qwen/Qwen4-35B-A3B:hummingbird --yes` with no
hummingbird directory in the engine's cache: the first start counts the experts' use (the corpus pass), packs the directory into the cache, then
loads it; the second start loads it. `fit Qwen/Qwen4-35B-A3B:hummingbird` before the first start says what it will do. No Python, no other command.

**Result. On the RTX 4080 SUPER (16 GB) the first start made the directory in 6 min 5 s (the count 1 min 49 s at kestrel with 97 of each layer's 256
experts on the card, the pack 4 min 16 s; 61.1 GB) and was ready in 6 min 46 s; the second start was ready in 34 s. On an L4 (24 GB) the same took
31 min 36 s to make (8 min of it reading the release from a network disk), ready in 33 min 50 s, then 2 min 8 s. Both answered `Paris` at each start.
The directories hold 4,120 experts at 3 bits and 6,120 at 2, as the one packed by the two commands ([its record](../rtx4080s-qwen4-35b-a3b-hummingbird-2026-12-09)).**

Engine: a build of the change with the saved block-level experts beside it (merged as #915), in CI's GPU image (`scripts/build.sh`); each run under
the machine's GPU lock, the engine in a container (`scripts/start.sh`, `scripts/item1.sh`).

| | RTX 4080 SUPER (16 GB), Ryzen 9 7950X3D, 60.9 GiB, NVMe | L4 (24 GB), 16 vCPUs, 60 GiB, network disk |
| :--- | ---: | ---: |
| `fit`'s note before the first start | about 8 min: the count at kestrel, 102 places a layer (about 5 min), the pack (about 3 min), 61.1 GB | about 9 min: kestrel, 176 places (5), the pack (4), 61.1 GB |
| The count: the release loaded at kestrel | 1 min 6 s, 97 places a layer | 8 min 4 s, 176 places |
| The count: 32,768 tokens | 38 s | 2 min 12 s |
| The pack (code 10,240 experts, copy 49.2 GB) | 4 min 16 s | 21 min 14 s |
| Made | 6 min 5 s, 61.1 GB | 31 min 36 s, 61.1 GB |
| First start, ready (the server's line) / to the API answering | 6 min 46 s / 408 s | 33 min 50 s / 2,032 s |
| Second start, ready / to the API answering | 34 s / 35.6 s | 2 min 8 s / 129.8 s |
| Experts on the GPU, a layer (second start) | 124 of 256, all 11.0 GiB in the computer's memory | all 256 (14.2 GiB of weights on the GPU) |
| Reply, both starts | `Paris` | `Paris` |

The 16 GB card held 97 places at the count and 120 and 124 at the two loads, fewer than the 146 of the earlier record: CI's processes held about 1
GiB of the card during this run. `fit` after the first start plans the directory made (`fit-after.txt`: 5.3 bits a weight, 124 places).

Files: `rtx4080s/` and `l4/`: `fit.txt` (before), `h1.txt`, `h2.txt` (the script's lines: time to the API, card and memory in use, the reply),
`serve-h1.txt`, `serve-h2.txt` (the server's lines), `fit-after.txt`.

Not done: a quality figure (none was measured for this level of Qwen4); a cold-disk start; more than one user, images, MTP drafting. The release
and the directories were deleted after the runs.
