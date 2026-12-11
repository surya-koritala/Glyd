# ibm-granite/granite-swash-3b-a600m at the hummingbird level on an L4 (24 GB) (2026-12-11)

The release of 2026-07-01 (public; 3.0B parameters, 6.0 GB of bf16; Granite Swash with experts, of the described layers: 28 layers of 1,280,
each 48 experts of 512 of which a token takes 4, stacked in one tensor a layer, beside a shared MLP), its hummingbird level made by the engine
with no Python and served from one L4: each layer's routed experts, read from the stacks an expert at a time, as codebook rows of 2 or 3 bits
by their use (`glyd-hbg/1` with an `experts` record, recipe hb40, nearest rounding), every other weight as released, held lossless. It is the
family's one release with experts, and a base model: it has no chat template.

**Result. `glyd-engine serve ibm-granite/granite-swash-3b-a600m:hummingbird` made the directory and served it on the L4: the count of the
experts' use at penguin, every expert on the GPU, 33 s; the pack 30 s; 1.8 GB (0.99 GB of experts: 560 at 3 bits and 784 at 2). Ready in
1 min 7 s, then in 3 s at the second start; 1.4 GiB of weights on the GPU (wren 1.6 GiB, penguin 3.8 GiB). Asked for the capital of France
it says `Paris` and goes on with made-up turns of the dialogue, as the release does at penguin (a base model: the chat runs as a plain
continuation). A tool call is refused at every level, penguin's too, in words: the release has no chat template to tell it of tools.
Its quality fails the level's bar (KL 0.12, 90%, 10 points): KL 0.187 from wren (the next level up; the best token wren's at 79.2%), 0.196
from penguin (79.7%); reasoning 0 of 10 where wren has 3 and penguin 5, code 0 of 10 where both have 1. Wren is KL 0.104 from penguin
(82.8%). Nothing was tuned for it.**

Machine: one NVIDIA L4 (24 GB, sm_89; 8 vCPUs, 30 GiB of RAM, the release on a network disk, the engine's cache on a local one), each GPU
run in turn under the machine's GPU queue; every command with `--host-margin 2`. Engine: this branch, built in the GPU job's image.

## Steps

1. `glyd-engine pull ibm-granite/granite-swash-3b-a600m`: 6.0 GB.
2. `scripts/rel.sh hb`, `wren`, `penguin`: `glyd-engine serve` of the release at each level (`serve-*.txt`; the first at hummingbird makes
   the directory), three requests each (greedy, `replies/`), then `glyd-engine quality --against` the server (the next-token distributions
   after 192 fixed prefixes, 10 reasoning and 10 code tasks). `scripts/rel.sh hb2`: the hummingbird level again, its directory read from the
   cache (`serve-hummingbird-2.txt`).
3. The cards: hummingbird against wren (`quality-card.json`, the wren run relabelled as the reference: a card is taken against penguin),
   hummingbird against penguin (`quality-card-penguin.json`) and wren against penguin (`quality-card-wren-penguin.json`).
4. `fit.txt`: `glyd-engine fit` of the release on this machine; `glyd.json`: the directory's record.

## Quality

| | KL mean | KL max | best token the reference's | reasoning | code |
| :--- | ---: | ---: | ---: | ---: | ---: |
| hummingbird from wren | 0.187 | 1.68 | 79.2% | 0 of 10 (wren 3) | 0 of 10 (wren 1) |
| hummingbird from penguin | 0.196 | 1.70 | 79.7% | 0 of 10 (penguin 5) | 0 of 10 (penguin 1) |
| wren from penguin | 0.104 | 0.66 | 82.8% | 3 of 10 (penguin 5) | 1 of 10 (penguin 1) |

Not shown here: a tool call (no template), a 16 GB card (`fit` plans every level whole on one).
