# The quality bar on a release: `glyd-engine quality` on Granite 4.2 3B at penguin, kestrel, linnet and wren, L4 (#842, from #235)

What #235 left: `glyd-engine quality` had run only against a stand-in server on the CPU, and `levelcheck` holds each level's KL on random models.
Here the suite runs on a release served on a GPU, at the lossless level and the three lossy ones, as a user runs it. Each lossy level's card is
taken against penguin and held to its bar: publish or refuse.

**Result. The suite ran end to end on the release at every level. Every lossy level of Granite 4.2 3B is refused by its bar.**

- **kestrel** (6.53 bits): KL 0.0192 (bar 0.02), top-1 93.2% (bar 94%). Refused on top-1 alone.
- **linnet** (5.53): KL 0.0702 (bar 0.05), top-1 88.5% (bar 91%), code 25 of 40 against penguin's 30. Refused on all three.
- **wren** (4.53): KL 0.3427 (bar 0.08), top-1 73.4% (bar 86%), code 19 of 40. Refused on all three.
- **The suite's own floor.** Penguin measured twice gave the same next-token rows (KL 0, top-1 100%), so the figures above are the levels' and not noise.
  The task answers moved: code 30 of 40, then 32, with 33 answers the same. A task's accuracy moves by 5 points between two runs of the same weights,
  which is kestrel's whole task bar.
- **llama.cpp on the release's own GGUF files**, measured by the same suite against Glyd's penguin:
  - Q6_K (6.57 bits): KL 0.0136, top-1 95.3%. It passes kestrel's bar, which Glyd's kestrel at 6.53 bits misses.
  - Q4_K_M (4.90 bits): KL 0.1422, top-1 81.2%. It is refused by wren's bar, as wren is, with less than half of wren's KL.
  - bf16, the two engines at the same weights: KL 0.0010, top-1 97.4%, and every task the same count as penguin's. Their own difference is small against
    the levels' figures.

Times on this machine: the packs took 1m07s (penguin), 2m14s (kestrel), 1m04s (linnet) and 1m07s (wren). A suite took 74 to 289 s, the server's start
included (1 to 47 s). The pull of the 7.3 GB release took 465 s.

Machine: AWS g6.2xlarge, one NVIDIA L4 (23,034 MiB, sm_89, driver 620.70.06), 30 GiB of RAM, 8 vCPU (AMD EPYC 7R13), the GPU job's image
(`nvidia/cuda:13.0.3-devel-ubuntu24.04`). Engine: main 4d754dad (v0.39.0 and what merged since), built as the GPU job builds it (sm_89, no LTO). Model:
`ibm-granite/granite-4.2-3b` (released 2026-08-07; bf16, 7.3 GB; `granite`, 40 layers of 2,560, a family of described layers on the dense lowering). Its
GGUF files: `ibm-granite/granite-4.2-3b-GGUF` (released 2026-08-12). llama.cpp: `ghcr.io/ggml-org/llama.cpp:full-cuda` (digest `sha256:4a4b0472839d`,
`llama-server` version 1.1.1-dev, build 13151, commit f7c9e791e). Date: 2026-12-10, 07:26 to 09:47 UTC.

    glyd-engine pull ibm-granite/granite-4.2-3b
    glyd-engine prepare ibm-granite/granite-4.2-3b:LEVEL                                       # the pack, once
    glyd-engine quality ibm-granite/granite-4.2-3b:LEVEL --out q-LEVEL.json                     # starts `serve` of the level and measures it
    glyd-engine quality --card q-penguin.json q-LEVEL.json --out card-LEVEL.json                # exit 0 publish, 1 refuse
    glyd-engine quality --against http://127.0.0.1:PORT --engine llama.cpp --bits B --out q.json  # llama-server -m FILE.gguf -ngl 999 -c 147456 -np 8 --jinja
    glyd-engine quality --card q-penguin.json q.json --level Q4_K_M --bar wren

## How

`scripts/run-all.sh` lists every step. Each GPU step is one locked run in a container of the GPU job's image (`scripts/quality.sh`, `scripts/llamacpp.sh`).
The suite is the one docs/quality.md describes, with its defaults: 192 next-token prefixes of four texts (top 20 log-probabilities), 40 reasoning and 40
code problems from its seed, and long-context items at 4K and 16K tokens. Its server took 8 users at 18,432 tokens each, the plan of every level in bf16
pages (`servers.txt`). The card's memory was read every 2 s, and `servers.txt` has each start's plan and the card at its most. The full results (310 KB
each, with their rows of log-probabilities) are over the record's size for a file and were not kept. `result-*.json` are the same results without the
rows, every task item kept. The cards
are as `quality --card` wrote them.

## The figures

| level | bits | KL from penguin (max) | top-1 | reasoning | code | long | verdict | why |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| penguin | 10.8 | (the reference) | | 40/40 | 30/40 | 8/8 | | |
| penguin again, held to kestrel's bar | 10.8 | 0.0000 (0) | 100.0% | 40/40 | 32/40 | 8/8 | publish | |
| kestrel | 6.53 | 0.0192 (0.60) | 93.2% | 40/40 | 29/40 | 8/8 | refuse | top-1 under 94% |
| linnet | 5.53 | 0.0702 (0.94) | 88.5% | 40/40 | 25/40 | 8/8 | refuse | KL past 0.05; top-1 under 91%; code 12.5 points under penguin, past 7.5 |
| wren | 4.53 | 0.3427 (2.81) | 73.4% | 39/40 | 19/40 | 8/8 | refuse | KL past 0.08; top-1 under 86%; code 27.5 points under, past 10 |
| llama.cpp Q6_K, held to kestrel's bar | 6.57 | 0.0136 (0.16) | 95.3% | 40/40 | 29/40 | 8/8 | publish | |
| llama.cpp Q4_K_M, held to wren's bar | 4.90 | 0.1422 (2.49) | 81.2% | 40/40 | 28/40 | 7/8 | refuse | KL past 0.08; top-1 under 86%; long 12.5 points under, past 10 |
| llama.cpp bf16, held to kestrel's bar | 16 | 0.0010 (0.013) | 97.4% | 40/40 | 30/40 | 8/8 | publish | |

By text (KL, top-1), the four texts of 48 prefixes each:

| level | prose | code | how-to | dialogue |
| :--- | ---: | ---: | ---: | ---: |
| kestrel | 0.0149, 89.6% | 0.0033, 100% | 0.0185, 87.5% | 0.0401, 95.8% |
| linnet | 0.0616, 91.7% | 0.0162, 97.9% | 0.0727, 81.2% | 0.1304, 83.3% |
| wren | 0.3740, 62.5% | 0.0675, 93.8% | 0.3804, 68.8% | 0.5489, 68.8% |
| llama.cpp Q6_K | 0.0117, 95.8% | 0.0020, 100% | 0.0149, 91.7% | 0.0259, 93.8% |
| llama.cpp Q4_K_M | 0.1450, 70.8% | 0.0190, 95.8% | 0.1360, 75.0% | 0.2690, 83.3% |
| llama.cpp bf16 | 0.0012, 95.8% | 0.0003, 100% | 0.0007, 93.8% | 0.0019, 100% |

Times: the packs' and the starts' figures are the engine's own lines. `times.txt` has each step's wall time; a `prepare` there includes its wait for the
GPU queue.

| level | pack (`prepare`) | pack size | server ready in | the suite, start to end | card at its most |
| :--- | ---: | ---: | ---: | ---: | ---: |
| penguin | 1m07s | 5.4 GB | 47 s | 289 s | 16,926 MiB |
| kestrel | 2m14s | 3.0 GB | 29 s | 164 s | 15,168 MiB |
| linnet | 1m04s | 2.5 GB | 19 s | 91 s | 14,708 MiB |
| wren | 1m07s | 2.1 GB | 1 s | 74 s | 14,248 MiB |
| penguin again | (made) | | 39 s | 146 s | 16,926 MiB |
| llama.cpp Q4_K_M / Q6_K / bf16 | | 2.2 / 3.0 / 7.3 GB (files) | | 114 / 132 / 198 s | |

The suite's time includes its container's start. On this machine other jobs held the disk (iowait 50 to 80% while the first runs started), and a
container took up to 2 minutes to start: about 115 s of penguin's 289 s. The pull's 465 s for 7.3 GB was under the same load. The GGUF files came over
plain HTTPS in 5 s (2.2 GB) and 26 s (7.3 GB) later in the morning, with less load on the disk. The pull was not measured apart from that load.

## What the cards say of the bars

docs/quality.md says the first cards the suite writes are the check of the bars against its own figures, and that a bar that does not hold is changed
in `levels.rs` with the cards that show it. These are the first on a released model. Nothing here was changed; what they show:

- The KL bars and the top-1 bars do not agree on this model. Kestrel's KL (0.0192) is under its bar, but its top-1 (93.2%) is 0.8 points under. Prose and
  how-to lose the best token at 89.6% and 87.5% with a KL of 0.015 to 0.019. The bars came from Qwen models on WikiText-2.
- The task bars are within the suite's own noise. Two runs of penguin differ by 2 of 40 code problems (5 points), as large as kestrel's bar. The next-token
  rows are deterministic: the one-token completions came back bit for bit. The tasks' replies are not: they are generated by 8 requests at once.
- At about equal bits, llama.cpp's k-quants are closer to the release than Glyd's levels on this model: Q6_K 0.0136 against kestrel's 0.0192, and Q4_K_M
  0.1422 against wren's 0.3427. Q4_K_M has 0.37 more bits than wren. The two engines' own difference at the same weights (KL 0.0010, top-1 97.4%) is in
  llama.cpp's figures and not in Glyd's.
- Wren's KL is 6.4 times the four-bit figure its bar was set from (0.0534). Kestrel's is 1.3 times the six-bit one and linnet's 1.9 times the five-bit
  one.

## What it does not say

- One model and one run of each level (two of penguin). The suite's texts and tasks are its own. The tasks check that a level did not break what the model
  could do; they do not measure the model.
- Whether wren's KL on this model is the level's layout or a fault: no other model was measured on a GPU with the suite. `levelcheck` holds wren's
  arithmetic on random models, which say nothing of a release (docs/quality.md).
- The comparisons at equal bits against llama.cpp are one each, at the release's own GGUF files, with llama.cpp's own defaults (its KV cache in f16).
  The other pairs of docs/quality.md (Q8_0, Q5_K_M, Q4_0, AWQ, FP8), and a published table, are #840's.
- A second family was not run.

Files: `card-*.json` (the cards), `result-*.json` (each measurement without its log-probability rows), `table.md` (`quality --table` of the three lossy
cards as printed: its line of alignments has one cell too many, the fault #995 fixes), `servers.txt` (each server's start and plan, the card's memory at
its most), `times.txt`, `scripts/` (`run-all.sh`, `quality.sh`, `llamacpp.sh`, `summarize.py`; QW is the work directory and E the engine).
