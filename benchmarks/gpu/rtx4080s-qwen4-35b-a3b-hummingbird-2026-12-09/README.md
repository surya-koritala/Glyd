# Qwen/Qwen4-35B-A3B at the hummingbird level on an RTX 4080 SUPER (16 GB) (2026-12-09)

The release of 2026-12-03 (public; revision c93e56b8; 113.7 GB of bf16), counted, packed and served by the engine alone, with no Python: its
routed experts as codebook rows of 3 and 2 bits by their use (`glyd-hbg/1`), every other tensor the release's.

**Result. Packed once (the corpus pass 653 s on an L4, the pack 201 s on the PC), the directory is 57 GB and `glyd serve DIR` is ready in 25 s,
then 23 s at the second start, where each start of the release at kestrel or wren packs its experts again (ready in 69 to 86 s:
[the earlier record](../rtx4080s-qwen4-35b-a3b-2026-12-08)). On the 16 GB card the plan keeps 146 of each layer's 256 experts on the GPU and
all of them (11.0 GiB) in the computer's memory. It answered `Paris` at both starts, a one-sentence reply, and a tool call (`get_weather`,
`{"city": "Paris"}`, `tool_calls`).**

Machines: the corpus pass on one NVIDIA L4 (24 GB, sm_89; 8 vCPUs, 30 GiB of RAM), where the release at wren holds every expert on the card;
the pack, `fit` and `serve` on the RTX 4080 SUPER (16,376 MiB, AMD Ryzen 9 7950X3D, 60.9 GiB of RAM, Ubuntu 26.04), each GPU run under the
machine's GPU lock with no GPU job of CI running. Engine: this branch, built in the GPU job's image (`scripts/build.sh`); the runs in that image
too (`scripts/eng.sh`).

## Steps

1. `glyd-engine fetch Qwen/Qwen4-35B-A3B` on each machine: 113.7 GB.
2. The corpus pass on the L4 (`scripts/real-cal.sh`, `calibrate.txt`): `glyd-engine calibrate-experts Qwen/Qwen4-35B-A3B usage.json --level
   wren --context 4096`. 32,768 tokens of the built-in corpus through the release at wren, every expert on the card, each layer's router
   choices counted: 40 layers, each 262,144 choices (32,768 tokens of 8). 653 s, most of it the load (the experts packed at wren). The counts
   are `usage.json`: per layer, 0 to 14 of the 256 experts were never chosen; the busiest took 9,457 to 27,191 choices.
3. The pack on the PC (`scripts/real-pack.sh`, `pack.txt`): `glyd-engine pack Qwen/Qwen4-35B-A3B DIR --layout hummingbird --usage usage.json
   --threads 24`. Each layer's 256 experts read, rotated and coded in 2 to 3 s (94 s for the 40), then the other 1,386 tensors copied (49.22 GB,
   the n-gram table's 39 GiB among them) and the release's other files (the chat template in `tokenizer-compat/` with them): 201 s in all.
   4,120 experts at 3 bits and 6,120 at 2 (the recipe's 40% by use). 57 GB on the disk. The release was deleted then.
4. `fit DIR` (`fit.txt`): the hummingbird level, the experts in the computer's memory and places of them on the GPU; kestrel, linnet and wren
   refused for the directory in words.
5. `glyd-engine serve DIR --yes` twice (`scripts/serve-check.sh`, `serve.txt`, `serve-1.log`, `serve-2.log`), each the time from the command to
   the API answering, then three requests (`scripts/ask.py`, greedy, thinking off; `replies/`).

## serve

| | first start | second start |
| :--- | ---: | ---: |
| Ready in (the server's line) | 25 s | 23 s |
| The command to the API answering | 26.7 s | 24.6 s |
| Experts on the GPU, a layer | 146 of 256 | 146 of 256 |
| In the computer's memory | 11.0 GiB of experts, the n-gram table read by rows (39.1 GiB) | the same |
| Card in use, server loaded (CI's CPU runners' contexts included) | 12,725 MiB | 12,725 MiB |

Both starts read the directory from the page cache (it was written minutes before); a start from a cold disk was not timed.

Requests at the second start: "What is the capital of France? Answer in one word." `Paris`, stop (1.60 s); "In one sentence, what is a
mixture-of-experts model?" a correct sentence of 61 tokens (1.04 s, the prompt's 36 tokens with it); a tool call request with one tool
(`get_weather`): `Let me check the current weather in Paris for you.` and the call `get_weather` `{"city": "Paris"}`, `tool_calls` (0.87 s, 37
tokens). The first start answered the capital question `Paris` too. `fit` predicted about 19 tokens a second; no decode speed was measured
apart.

## The small models (`small-models.txt`)

On the L4: `levelcheck` at hummingbird holds DeepSeek-V4's, Muse Spark's, Kimi-K3's and GLM-5.3-Flash's small models as before the layer change,
and Qwen4's at 2.42e-4 / 5.62e-4 of KL from penguin (mean / max; `LEVEL_KL_HB` takes twice that). `tiercheck` of the small Qwen4's directory:
every expert on the GPU and the expert cache in copy mode give the same bits (15 places a layer, and 2). The small Qwen4's corpus pass at wren
counts the same with every expert on the GPU and with 2 places a layer in the expert cache. The first run of `levelcheck` found that a
directory of a release whose experts are stacked was described as a save (each expert a pack), which Qwen4's loader refuses; the fix is in the
same pull request.

## What was not done

- No quality figure: penguin (about 63 GiB) does not fit here, and no other engine here runs the release; the replies above are the only check
  of the codes on the release.
- The corpus pass on the 16 GB card itself (`--level wren --places N`) was not run on the release: the L4 held it whole. On the small model the
  two give the same counts.
- A cold start, more than one user, images, MTP drafting, and every machine of more than one GPU.
