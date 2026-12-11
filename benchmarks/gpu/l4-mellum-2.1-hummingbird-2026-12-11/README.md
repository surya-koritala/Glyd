# JetBrains/Mellum2.1-12B-A2.5B-Instruct at the hummingbird level on an L4 (24 GB) (2026-12-11)

The release of 2026-11-13 (public; 12B parameters, 24.3 GB of bf16; a mixture of experts of the described layers: 28 layers of 2,304, each 64
experts of 896 of which a token takes 8), its hummingbird level made by the engine with no Python and served from one L4: each layer's routed
experts as codebook rows of 2 or 3 bits by their use (`glyd-hbg/1` with an `experts` record, recipe hb40, nearest rounding), every other weight
as released, held lossless.

**Result. `glyd-engine serve JetBrains/Mellum2.1-12B-A2.5B-Instruct:hummingbird` made the directory and served it on the L4: the count of the
experts' use at penguin, every expert on the GPU, 3 min 21 s; the pack 2 min 4 s; 6.2 GB (4.1 GB of experts: 728 at 3 bits and 1,064 at 2).
Ready in 5 min 32 s; 5.1 GiB of weights on the GPU (wren 6.4 GiB, penguin 15.2 GiB), 32,768 tokens for each of 4 users. It answered `Paris`,
made a tool call (`get_weather`, `{"city": "Paris"}`, `tool_calls`) and wrote a paragraph of 99 tokens in 1.0 s.
Its quality fails the level's bar (KL 0.12, 90%, 10 points), against wren (the next level up) and against penguin alike: KL 0.99 from wren
(the best token wren's at 68.8%), 0.89 from penguin (71.9%); reasoning 7 of 10 where both have 10. Wren itself is KL 0.38 from penguin
(82.3%) and fails its own bar (0.08, 86%), with code 3 of 10 where penguin has 7: this release loses much at every lossy level. Nothing was
tuned for it.**

Machine: one NVIDIA L4 (24 GB, sm_89; 8 vCPUs, 30 GiB of RAM, the release on a network disk, the engine's cache on a local one), each GPU
run in turn under the machine's GPU queue; every command with `--host-margin 2` (the machine has 30 GiB of RAM). Engine: this branch, built in
the GPU job's image.

## Steps

1. `glyd-engine pull JetBrains/Mellum2.1-12B-A2.5B-Instruct`: 24.3 GB.
2. `scripts/rel.sh hb`: `glyd-engine serve JetBrains/Mellum2.1-12B-A2.5B-Instruct:hummingbird --host-margin 2 --yes` (`serve-hummingbird.txt`):
   the first run at the level makes the directory (the corpus pass at penguin, every expert on the GPU, 32,768 tokens of the built-in corpus;
   then the pack on 8 threads), then three requests (greedy, `replies/hb-*.json`) and `glyd-engine quality --against` the server (the
   next-token distributions after 192 fixed prefixes, 10 reasoning and 10 code tasks).
3. `scripts/rel.sh wren` and `scripts/rel.sh penguin`: the same at wren (packed once, 6.9 GB in 2 min 55 s) and at penguin (`serve-wren.txt`,
   `serve-penguin.txt`, `replies/`).
4. The cards: hummingbird against wren (`quality-card.json`, the wren run relabelled as the reference: a card is taken against penguin),
   hummingbird against penguin (`quality-card-penguin.json`) and wren against penguin (`quality-card-wren-penguin.json`).
5. `fit.txt`, `fit-hummingbird.txt`: `glyd-engine fit` of the release on this machine; `glyd.json`: the directory's record.

## serve on the L4

| | hummingbird | wren | penguin |
| :--- | ---: | ---: | ---: |
| The command to the API answering | 5 min 32 s (the directory made first) | 3 min 1 s (the release packed at wren first) | 3 min 1 s |
| Weights on the GPU | 5.1 GiB | 6.4 GiB | 15.2 GiB |
| The paragraph (greedy) | 99 tokens in 1.0 s | 174 in 1.2 s | 152 in 2.2 s |

## Quality

| | KL mean | KL max | best token the reference's | reasoning | code |
| :--- | ---: | ---: | ---: | ---: | ---: |
| hummingbird from wren | 0.989 | 8.69 | 68.8% | 7 of 10 (wren 10) | 6 of 10 (wren 3) |
| hummingbird from penguin | 0.886 | 8.19 | 71.9% | 7 of 10 (penguin 10) | 6 of 10 (penguin 7) |
| wren from penguin | 0.380 | 5.59 | 82.3% | 10 of 10 (penguin 10) | 3 of 10 (penguin 7) |

Hummingbird from penguin by text: prose 1.41 (56.3%), code 0.09 (95.8%), how-to 0.51 (77.1%), dialogue 1.54 (58.3%).

Not shown here: a 16 GB card (`fit` plans every level of it whole on one), the release's Thinking model (2026-09-20), and the draft layers.
