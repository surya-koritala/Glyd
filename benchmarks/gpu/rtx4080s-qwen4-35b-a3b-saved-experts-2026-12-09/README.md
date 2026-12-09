# Qwen/Qwen4-35B-A3B at kestrel on an RTX 4080 SUPER (16 GB): its experts saved once (2026-12-09)

The release of 2026-12-03 (revision c93e56b8, 113.7 GB of bf16) served at kestrel twice by `glyd-engine serve Qwen/Qwen4-35B-A3B:kestrel --yes`,
with the change that saves a block level's routed experts once into the engine's cache (`store::save_experts`, `dynamic::experts::SavedExperts`).

**Result. The first start packed the experts at kestrel once into the cache (26.2 GB in 51 s) and was ready in 1 min 30 s; the second read them from
there and was ready in 41 s. Before the change every start packed them from the release: ready in 69 to 86 s
([the earlier record](../rtx4080s-qwen4-35b-a3b-2026-12-08)). Both starts answered `Paris`.**

Machine: RTX 4080 SUPER (16,376 MiB), AMD Ryzen 9 7950X3D, 60.9 GiB of RAM, one NVMe disk; the run under the machine's GPU lock with no GPU job of CI
running; the engine in a container limited to 46 GiB. Engine: a build of this change in CI's GPU image (`scripts/build.sh`), with the two changes
beside it on that branch (`fit`'s hummingbird words, and the hummingbird directory a run makes); neither touches the block levels' load.

| | first start | second start |
| :--- | ---: | ---: |
| The command to the API answering (`scripts/start.sh`) | 91.9 s | 42.7 s |
| Ready in (the server's line) | 1 min 30 s | 41 s |
| Of it, the experts packed into the cache | 51 s (26.2 GB written) | none: read from the cache |
| Experts on the GPU, a layer | 70 of 256 | 70 of 256 |
| In the computer's memory | 24.4 GiB of experts | the same |
| Card in use, server loaded | 14,375 MiB | 14,375 MiB |
| Reply to "What is the capital of France? Answer in one word." (greedy, thinking off) | `Paris`, 1.67 s | `Paris`, 2.68 s |

The server's plan (both starts): kestrel, 32,768 tokens of context for each of 4 users, 9.0 GiB of weights on the GPU. The second start read the saved
experts with the computer's memory nearly full (the page cache did not hold them all); a start with them in the page cache was not timed apart.

Files: `start-1.txt`, `start-2.txt` (the script's lines), `serve-1.txt`, `serve-2.txt` (the server's lines; the bar's lines left out of the first).

Not done: linnet and wren (the same code path, its layout the level's); a cold-disk start; the copy's 26.2 GB was deleted after the run.
