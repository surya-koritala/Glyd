# Hummingbird's quality, lever by lever, on an L4 (2026-12-11)

Where the hummingbird level's error comes from on the releases that fail its quality bar, and what each way of rounding the experts or of
giving them bits does to it. Every figure is the release records' method, unchanged: `glyd-engine serve` of the model on one NVIDIA L4
(24 GB, sm_89; 8 vCPUs, 30 GiB of RAM), `glyd-engine quality --against` the server (the next-token distributions after 192 fixed prefixes of
four texts, top 20 log-probabilities each, 10 reasoning and 10 code tasks, greedy), and the card of the run against wren (the next level up:
the bar the level is held to) and against penguin (the release's own weights). The bar is KL at most 0.12, the best token the reference's at
90% of the prefixes or more, and no task more than 10 points below. The machine's runs of penguin, wren and the level as made before give
the earlier records' figures again (granite-swash-3b-a600m: KL 0.187 from wren, 0.196 from penguin; Mellum 2.1: 0.989 and 0.886; wren from
penguin 0.104 and 0.380), so the figures below are on the same footing as theirs.

**Result.** The error is spread evenly over the layers, `gate_up`'s about twice `down`'s, and the experts at two bits (60% of each layer's,
by use) give most of it. GPTQ from the corpus pass's kept inputs (`calibrate-experts --inputs`, and now what a run does when it makes the
directory) is the lever that lands: at the same bits and memory, granite-swash-3b-a600m's KL from penguin falls from 0.196 to 0.163 and
Mellum 2.1's from 0.886 to 0.504. No release passes the bar. Against wren none can: the level keeps everything but the experts as released,
so at best it is penguin, and penguin's best token is wren's at 82.8% (granite-swash) and 82.3% (Mellum 2.1) of the prefixes, under the
bar's 90% (and penguin is 0.38 from wren on Mellum 2.1). Against penguin the bits are what decide: every expert at three bits with GPTQ is
0.063 on granite-swash (top-1 86.5%; its experts' bytes 21% more, 1.6 GiB of weights where the level holds 1.4) and 0.339 on Mellum 2.1;
every expert at four bits, which no kernel runs (measured here by decoding the codes back to bf16), is 0.019 (96.4%) and 0.108 (91.1%):
Mellum 2.1's card against penguin says publish, granite-swash's refuses on its code tasks alone (2 of 10 where penguin has 4).

## Granite Swash (ibm-granite/granite-swash-3b-a600m)

The release of 2026-07-01: 28 layers of 1,280, each 48 experts of 512 of which a token takes 4, beside a shared MLP of 1,280 (kept as
released). Its experts' bytes at hb40: 0.99 GB; 1.4 GiB of weights on the GPU (wren 1.6 GiB).

| | experts' bits | KL from penguin | best token penguin's | KL from wren | best token wren's |
| :--- | ---: | ---: | ---: | ---: | ---: |
| wren itself | | 0.104 | 82.8% | | |
| the level as made before (hb40, nearest) | 2.97 | 0.196 | 79.7% | 0.187 | 79.2% |
| its copy, the experts decoded to bf16 and run at penguin (the study's harness) | 2.97 | 0.196 | 78.6% | 0.186 | 78.6% |
| *where the error is (nearest)* | | | | | |
| only `gate_up` coded | | 0.118 | 79.7% | 0.133 | 76.6% |
| only `down` coded | | 0.057 | 89.1% | 0.114 | 83.9% |
| only the experts at 2 bits coded | | 0.142 | 84.9% | 0.155 | 81.2% |
| only the experts at 3 bits coded | | 0.044 | 91.1% | 0.111 | 82.3% |
| only layers 0-9 coded | | 0.058 | 89.6% | 0.107 | 82.3% |
| only layers 10-18 coded | | 0.057 | 87.0% | 0.095 | 84.4% |
| only layers 19-27 coded | | 0.053 | 92.2% | 0.140 | 81.8% |
| *a. GPTQ from the kept inputs* | | | | | |
| `down` damped 1% (GPTQ's usual) | 2.97 | 0.208 | 77.1% | 0.201 | 79.7% |
| `down` damped 100%, 256 tokens of the layer's moment | 2.97 | 0.167 | 78.1% | 0.180 | 77.1% |
| `down` damped 100%, 1,024 tokens (now the default) | 2.97 | **0.163** | 81.8% | 0.175 | 79.7% |
| the same from 131,072 tokens (the built-in corpus three times over) | 2.97 | 0.157 | 82.3% | 0.174 | 79.7% |
| *b. each row's codebook weighted by its inputs' importance (nearest)* | 2.97 | 0.193 | 80.2% | | |
| *c. the bits* | | | | | |
| 60% of each layer's experts at 3 bits (nearest) | 3.18 | 0.148 | 83.3% | 0.159 | 82.3% |
| every expert at 3 bits (nearest) | 3.60 | 0.070 | 89.1% | 0.121 | 82.3% |
| every expert at 3 bits, GPTQ | 3.60 | 0.063 | 86.5% | 0.119 | 80.7% |
| every expert at 4 bits (nearest; measured only: no kernel runs it) | 4.70 | 0.019 | 96.4% | 0.106 | 81.8% |
| *d. each input channel scaled before the rotation (AWQ's idea; s = E[x^2]^(1/4); measured only: the kernels rotate by signs alone)* | | | | | |
| nearest | 2.97 | 0.176 | 80.7% | 0.171 | 82.8% |
| GPTQ | 2.97 | 0.181 | 80.7% | 0.193 | 81.2% |

The experts' inputs are badly scaled before the rotation (granite-swash's first layer: 8 of 1,280 channels hold 61% of the inputs' energy, the
largest channel's mean square 1,517 times the median's; its middle layer 101 times; Mellum 2.1's first layer 477 times, its middle 9). The
rotation spreads them (a codebook weighted by the rotated inputs' importance changes nothing), GPTQ's moment takes the rest into account, and
scaling the channels first helps nearest rounding a little and GPTQ not at all.

Tasks (of 10; penguin 5 reasoning, 4 code; wren 1 and 1): the level as made before 0 and 0; GPTQ 0 and 2; every expert at 3 bits with GPTQ
5 and 1. At n = 10 they move by several points from run to run of the same level.

Each expert's output error on 2,048 tokens of the kept inputs held out of GPTQ's moments (`hbstudy errors`; the share of the expert's output
power, each token weighted by its router weight squared, summed over the layer's experts), all 28 layers:

| bits | rounding | `gate_up` alone | `down` alone | both |
| ---: | :--- | ---: | ---: | ---: |
| 2 | nearest | 0.144 | 0.109 | 0.237 |
| 2 | codebook weighted | 0.144 | 0.109 | 0.237 |
| 2 | GPTQ, `down` damped 1% | 0.073 | 0.105 | 0.166 |
| 2 | GPTQ, `down` damped 100% | 0.073 | 0.077 | 0.142 |
| 2 | GPTQ, damped 100%, 1,024 tokens of the layer's | 0.070 | 0.077 | 0.139 |
| 3 | nearest | 0.035 | 0.027 | 0.061 |
| 3 | GPTQ, damped 100%, 1,024 tokens of the layer's | 0.017 | 0.019 | 0.036 |

On the tokens GPTQ was fitted on (layers 0 to 3, `down` damped 1%), both matrices' error at 2 bits is 0.020 to 0.12 of the power; on the
held-out tokens 0.13 to 0.21: an expert's few thousand tokens are a poor guide, `down`'s activations most (at 1% damping its rows fit their
tokens and lose on others). More text would help most, and the built-in corpus has 45,573 tokens: past them the pass repeats it. By
layer, nearest rounding's error is 0.12 to 0.24 at 2 bits in every layer but the first two (`errors-by-layer.txt`): no few matrices dominate.

## Mellum 2.1 (JetBrains/Mellum2.1-12B-A2.5B-Instruct)

The release of 2026-11-13: 28 layers of 2,304, each 64 experts of 896 of which a token takes 8, no shared expert. Its experts' bytes at hb40:
4.1 GB; 5.1 GiB of weights on the GPU (wren 6.4 GiB).

| | experts' bits | KL from penguin | best token penguin's | KL from wren | best token wren's |
| :--- | ---: | ---: | ---: | ---: | ---: |
| wren itself | | 0.380 | 82.3% | | |
| the level as made before (hb40, nearest) | 2.94 | 0.886 | 71.9% | 0.989 | 68.8% |
| only `gate_up` coded | | 0.623 | 76.0% | 0.742 | 73.4% |
| only `down` coded | | 0.391 | 81.8% | 0.619 | 74.0% |
| only the experts at 2 bits coded | | 0.476 | 77.6% | 0.679 | 74.0% |
| GPTQ, 256 tokens of the layer's moment | 2.94 | 0.536 | 77.6% | 0.740 | 72.4% |
| GPTQ, 1,024 tokens (now the default) | 2.94 | **0.504** | 80.7% | 0.789 | 75.0% |
| every expert at 3 bits (nearest) | 3.56 | 0.606 | 78.1% | 0.730 | 72.9% |
| every expert at 3 bits, GPTQ | 3.56 | 0.339 | 83.3% | 0.607 | 76.0% |
| every expert at 4 bits (nearest; measured only) | 4.61 | 0.108 | 91.1% | 0.448 | 80.7% |

By text the level as made before is code 0.089 from penguin (top-1 95.8%) and prose 1.41, dialogue 1.54: this code model's other texts are
where it loses, at every lossy level (wren: code 0.044, dialogue 0.95). GPTQ (the default) takes prose to 0.60 and dialogue to 0.96 and
leaves code at 0.096 (with 256 tokens of the layer's moment code rose to 0.166: the built-in corpus it is fitted on is mostly not code).
Tasks: reasoning 10 of 10 and code 7 with GPTQ (penguin 10 and 6, the level as made before 8 and 6). Every expert at 3 bits takes 5.9 GiB of
weights on the GPU where the level holds 5.1 (wren 6.4).

## Qwen4 (Qwen/Qwen4-35B-A3B), re-checked

The release of 2026-12-03 (40 layers of 2,048, each 256 experts of 512 of which a token takes 8, beside a gated shared expert): its corpus
pass at wren, every expert on the L4, then the level made by nearest rounding (as before) and by GPTQ. Penguin does not fit a 24 GB card, so
the cards are against wren alone; the L4 serves wren (18.1 GiB of weights) and the level (14.2 GiB) with one user of 4,096 tokens (at four
users the server stops at its start on this machine today: its key and value pools are short of one sequence's blocks; the planner's issue).
The GPTQ directory is the nearest one's copied tensors with the expert files the GPTQ pack wrote (on the build machine, 60 minutes on its
shared cores; its copy of the release's other 49 GB, the same bytes at either rounding, was not waited for), and the nearest one's glyd.json
with each expert file's bytes and sha256 and the rounding gptq.

| | KL from wren | best token wren's | reasoning | code |
| :--- | ---: | ---: | ---: | ---: |
| the level as made before (nearest) | 0.388 | 72.4% | 10 of 10 | 9 of 10 |
| GPTQ (this change) | **0.332** | 73.4% | 10 of 10 | 8 of 10 |

Wren has 10 and 10. The level had no quality figure before; it does not pass the bar against wren either way.

## What differs between the three

Qwen4 had no quality figure before this record; by the same measure it does not pass either. What differs (the share of tokens is the corpus
pass's: the experts at three bits by hb40 take that share of the routed tokens):

| | layers x width | experts, of them a token takes | expert width | shared expert | tokens to the experts at 3 bits (hb40) |
| :--- | :--- | :--- | ---: | :--- | ---: |
| granite-swash-3b-a600m | 28 x 1,280 | 48, 4 | 512 | an MLP of 1,280 | 66% |
| Mellum 2.1 | 28 x 2,304 | 64, 8 | 896 | none | 85% |
| Qwen4-35B-A3B | 40 x 2,048 | 256, 8 | 512 | gated | 90% |

Granite Swash's use is the most even (its 3-bit experts take 66% of the tokens, a third go through 2-bit ones), and a shared MLP kept as
released stands beside its experts: its KL is the smallest (not measured here: how much of a layer's output the shared MLP gives). Mellum 2.1 has no shared
expert, so every token's feed-forward is its routed experts at 2 to 3 bits, and outside code its distributions are flat enough to move far
on small changes (wren alone is 0.38 from penguin): its KL is the largest. Qwen4 has the most experts (256) and the most skewed use (90% of the
tokens to its 3-bit experts) and is the largest model.

## Not run here

- Flint and Granite 4.2 30B. Flint's corpus pass on the L4 runs at linnet with most experts in the expert cache, and the pass keeps the inputs
  only of layers whose experts are all on the GPU: its directory would be nearest's, as its record's. Granite 4.2 30B is dense (#636): its
  products are not rounded by this change.
- A four-bit tier (no kernel runs four-bit codebook rows), and more calibration text than the built-in corpus's 45,573 tokens.

## Steps

1. `glyd-engine calibrate-experts MODEL usage.json --inputs` (granite-swash 33 s, 2.3 GB kept; Mellum 169 s, 4.0 GB; Qwen4 at wren 810 s, 5.1 GB).
2. The level made by `glyd-engine pack MODEL DIR --layout hummingbird --usage usage.json [--rounding nearest|gptq-dN-pN] [--share P]`, then
   `scripts/q.sh DIR NAME R`; the parts and the bits nobody runs by `scripts/fq.sh MODEL R NAME --rounding R [--only ..] [--bits B] ..`
   (`glyd-engine hbstudy fake`: the experts decoded to bf16 in the release's names, run at penguin); `scripts/card.sh` for each card.
3. `glyd-engine hbstudy errors MODEL usage.json --rounding nearest,gptq-d100,... --tokens 2048` for the matrices' errors.
