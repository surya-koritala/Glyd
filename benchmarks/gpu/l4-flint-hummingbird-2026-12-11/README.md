# RecursiveSI/flint at the hummingbird level on an L4 (24 GB) (2026-12-11)

The release of 2026-10-21 (public; 39.8B parameters, 79.6 GB of bf16; a mixture of experts of the described layers: 49 layers of 2,048, the
first two with a dense MLP, then 256 experts of 512 a layer of which a token takes 6, beside a shared expert), its hummingbird level made by
the engine with no Python and served from one L4: each layer's routed experts as codebook rows of 2 or 3 bits by their use (`glyd-hbg/1` with
an `experts` record, recipe hb40, nearest rounding), every other weight as released, held lossless.

**Result. `glyd-engine serve RecursiveSI/flint:hummingbird` made the directory and served it on the L4: the count of the experts' use
13 min 38 s, the pack 10 min 23 s, 17.8 GB (13.9 GB of experts: 4,841 at 3 bits and 7,191 at 2; the rest 3.9 GB); ready in 24 min 42 s,
then in 52 s at the second start (the server's line: 47 s). 15.5 GiB of weights on the GPU, nothing in the computer's memory, 32,768 tokens for each of 4
users. It answered `Paris`, made a tool call (`get_weather`, `{"city": "Paris"}`, `tool_calls`) and wrote 512 tokens in 8.2 s (about 62
tokens a second for one user; `fit` predicted 62). No block level of the release loads whole on a 24 GB card: at wren the same L4 keeps
187 of 256 experts a layer on the GPU and 19.8 GiB of them in the computer's memory, which an L4 machine's 14 GiB (the planner's preset)
does not hold.
Its quality, against wren (the next level up, which the L4 runs with its experts in the computer's memory): KL 0.86 over 192 prefixes,
the best token wren's at 66.1% of them, reasoning 10 of 10 as wren, code 2 of 10 where wren has 7. It fails the bar the level is held to
(KL 0.12, 90%, 10 points), as the dense models' hummingbird did (Granite 4.2 30B: KL 0.64): the experts at 2 to 3 bits with nearest
rounding lose much more than the bar allows on this release. Nothing was tuned for it.**

Machine: one NVIDIA L4 (24 GB, sm_89; 8 vCPUs, 30 GiB of RAM, the release on a network disk, the engine's cache on a local one), each GPU
run in turn under the machine's GPU queue. Engine: this branch, built in the GPU job's image. The machine has 30 GiB of RAM, so every
command ran with `--host-margin 2` (the planner keeps 6 GiB for the system by default): with it the corpus pass's first level that loads
there is linnet (24.2 GiB of its experts in the computer's memory) and wren serves for the reference.

## Steps

1. `glyd-engine pull RecursiveSI/flint`: 79.6 GB.
2. `scripts/rel.sh hb`: `glyd-engine serve RecursiveSI/flint:hummingbird --host-margin 2 --yes` (`serve-hummingbird.txt`). The first run at the
   level makes the directory into the engine's cache: the corpus pass at linnet with 184 of 256 experts a layer on the GPU and the rest copied
   in from the computer's memory (the release loaded, its experts packed at linnet, in 12 min 26 s; 32,768 tokens of the built-in corpus
   counted in about 70 s), then the pack on 8 threads (each expert read from the release, rotated and coded; the other tensors copied). Then three
   requests (greedy, `replies/hb-*.json`) and `glyd-engine quality --against` the server (the next-token distributions after 192 fixed
   prefixes, 10 reasoning and 10 code tasks).
3. `scripts/rel.sh wren`: the same at wren (`serve-wren.txt`, `replies/wren-*.json`): the release packed at wren once (22.6 GB, 10 min 21 s),
   then served with its experts in the expert cache.
4. The card (`quality-card.json`): hummingbird against wren, the wren run relabelled as the reference (a card is taken against penguin, which
   does not run whole on a 24 GB card), as for Granite 4.2 30B's dense level.
5. `fit.txt`, `fit-hummingbird.txt`: `glyd-engine fit` of the release on this machine, with no level named and at hummingbird (the GPU then
   had 19.5 GiB free: another process held some). `glyd.json`: the directory's record.
6. `scripts/rel.sh hb2`: the same command again, the directory read from the cache (`serve-hummingbird-2.txt`).

## serve on the L4

| | hummingbird, first start | hummingbird, second start | wren |
| :--- | ---: | ---: | ---: |
| The command to the API answering | 24 min 42 s (the directory made first) | 52 s | 11 min 23 s (the release packed at wren first) |
| Weights on the GPU | 15.5 GiB | 15.5 GiB | 15.5 GiB |
| Experts in the computer's memory | none | none | 19.8 GiB (187 of 256 a layer on the GPU) |
| 512 tokens of one reply | 8.2 s | | 7.2 s |

## Quality (KL from wren)

| | KL mean | KL max | best token wren's | reasoning | code |
| :--- | ---: | ---: | ---: | ---: | ---: |
| prose | 0.795 | 4.48 | 62.5% | | |
| code | 0.603 | 4.61 | 81.3% | | |
| how-to | 1.331 | 8.12 | 58.3% | | |
| dialogue | 0.722 | 3.98 | 62.5% | | |
| all 192 prefixes | 0.863 | 8.12 | 66.1% | 10 of 10 (wren 10) | 2 of 10 (wren 7) |

Not shown here: the release on a 16 GB card (`fit` plans it there with 191 of 256 experts a layer on the GPU and 13.0 GiB in the computer's
memory; no 16 GB card ran it), the level against penguin (penguin does not run on this machine), and Flint's NVFP4 checkpoint.
