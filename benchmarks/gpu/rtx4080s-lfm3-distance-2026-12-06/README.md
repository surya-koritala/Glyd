# LFM3-1.7B at the lossless level: whose distance from float32 it is, RTX 4080 SUPER (2026-12-06)

The record of 2026-12-06 on the lossless bound (`../rtx4080s-lossless-bound-2026-12-06`) left LFM3-1.7B open: `usercheck --ref` holds a release
to 8 times (mean) and 100 times (largest row) the bf16 grid floor of its rows, Granite 4.2 3B and Aion 1.0 pass at 3.4 and 3.1 floors, and
LFM3-1.7B is 6.4 to 30 floors in the mean and about 200 at its worst row, with every layer inside the layer check's bounds. Either the release
magnifies bf16 rounding, or the engine's decode steps lose more than they need to.

**Verdict. The release magnifies bf16 rounding; the engine loses nothing beyond its rounding points, and its decode steps are no worse than its
prompt rows. No engine code was changed.**

- **Float32 truth has two independent readers that agree.** Glyd's CPU reference with every rounding point in f32 and llama.cpp on an F32 copy
  of the release's GGUF file are KL 3.0e-6 apart on the text's 240 rows and 8.0e-6 on the rule's 128 (0.01 and 0.2 floors). The engine is the
  same distance from either: 2.10e-3 and 2.11e-3.
- **A CPU reader that rounds exactly where the engine rounds is as far from float32 as the engine.** The CPU reference with the engine's
  rounding points added is 3.9 floors from float32 on the text (the engine: 4.5 and 6.4 in two runs) and 32 floors on the rule's rows (the
  engine: 28). Its median row is 2.8 floors; the engine's 2.8 and 2.9. Layer by layer on the far sequence its residual leaves float32's on the
  curve the engine's does (0.5% of the residual after the first layer, 2.3% after layer 7, 6.0% after layer 15, about 5% at the end).
- **The far rows are chance, in every reader.** The engine is KL 2.1e-3 from *itself* when the same prompts are fed one a pass in place of
  together, as far as it is from float32; the one row at 6.7e-2 (203 floors) is 3.0e-3 in that run. Sixteen bf16 readers of the far sequence
  (the engine's points with each subset of four more that transformers in bf16 has) are 2.6e-3 to 3.1e-2 on it, the engine 4.3e-3 to 1.3e-2,
  while all of them and the engine sit within 4.1e-4 to 8.3e-4 on a calm sequence. llama.cpp on the BF16 file, which rounds only the inputs of
  its products, has its own worst row of 240 at the same row.
- **No single rounding point makes the distance.** Lifting any one of the engine's points to f32 leaves 2.9 to 4.7 floors of 3.9; each point
  alone is 0.2 to 2.1 floors. The engine keeps the convolution's state in f32 on prompt rows and decode steps alike, which is more than
  transformers and vLLM keep (bf16).
- **The bound.** A multiple of the grid floor does not fit this release: on rows of small logits (the rule's) a reader that rounds only its
  products' inputs is already 7 floors away and one with the engine's points 32. What fits is the distance of a bf16 reader of the same
  release: section 6 proposes holding the engine's mean, median and 95th percentile to twice those of the CPU reference rounding where the
  engine rounds, and leaving single rows to the best-token rule. That is a change of the check and of the reference, larger than a fix: it is
  written up as options, not made.

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Linux. 2026-12-06, 05:00 to 05:55 UTC. Engine:
Glyd main at 53a13634c built on the machine in the GPU job's image (`scripts/build.sh`) with a measuring patch (`scripts/measure.patch`) that
changes no arithmetic unless a switch is set: `usercheck --ref` writes every row of logits and takes its sequences from a file, the CPU
reference rounds at points named in `GLYD_REF_ROUND` and writes its residual block by block (`GLYD_REF_TRACE`), and the layer check prints each
row's residual with its size. llama.cpp at 0b51bb2 as built in the CI cache (with CUDA; run here with no device visible, so in ggml's CPU
code). Nothing was installed. Downloads, all deleted afterwards (`pull.log`): LiquidAI/LFM3-1.7B (3.5 GB, revision f382538c) by Glyd's own
downloader and `LFM3-1.7B-BF16.gguf` of LiquidAI/LFM3-1.7B-GGUF (3,466,626,336 bytes, sha256 39158a79...), no token.

The GPU was used for nine runs, seven of 4 to 7 seconds and two layer checks of one and two minutes, each under the machine's GPU lock and
only when no other process was on the card (`runs.log`). Six started with no GPU workflow of the repository in progress. **The last three (`e-seq11`, `e-rev`, `e-rule`,
05:53:03 to 05:54:06 UTC) ran inside a GPU workflow run that had started at 05:50**: they were queued before it and waited only for the card to
be free of processes, which it was between that job's steps; the card showed that job's process again at the end of two of them. Their numbers
are arithmetic and are not affected; what they cost that job was not measured. The machine was shared throughout (the one-minute load 17 to 35).

## 1. Float32 truth, twice

The installed transformers does not read this release without the release's own code, which was not run. Two readers stand in its place.

- **Glyd's CPU reference with every rounding point f32** (`GLYD_REF_F32=all`): the model's description on the weights as stored, f32 with sums
  in f64. On Granite 4.2 3B it is transformers in float32 to KL 1.6e-11 (the earlier record). That equality was shown for Granite's kinds; for
  LFM3's short convolution, per-head gate and sandwich norms it rests on the next reader.
- **llama.cpp on an F32 file.** `llama-quantize FILE.gguf OUT.gguf F32` (llama.cpp's own tool, `scripts/f32.sh`) rewrites the release's BF16
  GGUF with every tensor f32: the same numbers, widened. On the CPU ggml then computes in f32 throughout. Its server gives the 4,096 likeliest
  tokens' log-probabilities of the whole softmax for the next token (`n_probs`, before any sampler); each row was asked as its own prompt of
  token ids with nothing kept between requests, and the server's count of tokens evaluated was held to the count of ids
  (`scripts/llama_rows.py`).
- **llama.cpp on the BF16 file is not a float32 reader.** ggml's CPU code takes a product with a BF16 matrix in BF16
  (`type_traits_cpu[GGML_TYPE_BF16].vec_dot_type` is BF16): the activations are rounded to bf16 before every such product. Its residual, norms
  and kept state stay f32. It is a bf16 reader with one kind of rounding point, and is used here as one.

The two float32 readers on the same token ids: KL 3.0e-6 in the mean and 6.6e-5 at the largest row on the text, 8.0e-6 and 1.1e-4 on the
rule's rows; the likeliest token the same at 238 of 240 and 128 of 128 rows. They are not the same bits, and what the 3e-6 is made of was not
traced (an f32 key-value cache in llama.cpp gives the same rows to the bit, so it is not that). It is a hundredth of the grid floor and a
seven-hundredth of the engine's distance.

## 2. The distances

Measure: the release check's own, KL(P || Q) over P's 64 likeliest tokens with the rest as one bin. Floors: over the grid floor of the same
rows (the f32 reference's logits from themselves rounded to bf16), 3.28e-4 on the text and 3.75e-5 on the rule's rows. Text: the earlier
record's 15 sequences of 50 tokens (`../rtx4080s-lossless-bound-2026-12-06/seqs-text-lfm.txt`; a prompt of 34 and 16 rows each, 240 rows).
Rule: the check's own 16 prompts of 6 to 100 tokens, 8 rows each (`seqs-rule.txt`, 128 rows). Every pair, with each sequence's mean:
`kl-text.tsv`, `kl-rule.tsv`.

Text, 240 rows:

| P | Q | KL mean | median | largest | mean, floors | median | 95th percentile | largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU reference f32 | llama.cpp, F32 file | 3.05e-6 | 1.31e-6 | 6.61e-5 | 0.01 | 0.0 | 0.0 | 0.2 |
| llama.cpp, F32 file | **the engine at penguin**, 15 prompts at once | **2.10e-3** | 9.60e-4 | 6.66e-2 | **6.4** | 2.9 | 16 | 203 |
| CPU reference f32 | **the engine**, 15 prompts at once | **2.11e-3** | 9.65e-4 | 6.67e-2 | **6.4** | 2.9 | 16 | 203 |
| CPU reference f32 | **the engine**, a prompt a pass | **1.48e-3** | 9.10e-4 | 2.69e-2 | **4.5** | 2.8 | 14 | 82 |
| the engine, at once | the engine, a prompt a pass | 2.12e-3 | 1.16e-3 | 7.28e-2 | 6.5 | 3.5 | 19 | 222 |
| CPU reference f32 | itself, logits rounded to bf16 (the floor) | 3.28e-4 | 3.04e-4 | 1.01e-3 | 1.0 | 0.9 | 2.3 | 3 |
| CPU reference f32 | the reference as described (the attention's points) | 1.13e-4 | 5.55e-5 | 1.03e-3 | 0.3 | 0.2 | 1.4 | 3 |
| CPU reference f32 | llama.cpp, BF16 file (products' inputs bf16) | 2.52e-4 | 1.15e-4 | 6.09e-3 | 0.8 | 0.3 | 2.6 | 19 |
| CPU reference f32 | **the reference rounding where the engine does** | **1.26e-3** | 9.13e-4 | 8.65e-3 | **3.9** | 2.8 | 10 | 26 |
| CPU reference f32 | the same, and one more point of a bf16 reader (four runs) | 1.47e-3 to 2.38e-3 | 7.5e-4 to 1.07e-3 | 3.5e-2 to 9.0e-2 | 4.5 to 7.3 | 2.3 to 3.3 | 11 to 23 | 107 to 274 |
| CPU reference f32 | the same, and all four | 2.73e-3 | 9.51e-4 | 9.66e-2 | 8.3 | 2.9 | 29 | 294 |
| the reference rounding where the engine does | the engine, at once | 2.10e-3 | 1.20e-3 | 5.48e-2 | 6.4 | 3.6 | 17 | 167 |

Rule, 128 rows:

| P | Q | KL mean | median | largest | mean, floors | median | 95th percentile | largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU reference f32 | llama.cpp, F32 file | 8.03e-6 | 1.05e-6 | 1.08e-4 | 0.2 | 0.0 | 1.2 | 3 |
| llama.cpp, F32 file | **the engine**, 16 prompts at once | **1.05e-3** | 5.86e-4 | 6.18e-3 | **28** | 16 | 107 | 165 |
| CPU reference f32 | **the engine**, 16 prompts at once | **1.05e-3** | 5.93e-4 | 6.11e-3 | **28** | 16 | 108 | 163 |
| CPU reference f32 | the reference as described | 1.68e-4 | 6.57e-5 | 2.50e-3 | 4.5 | 1.8 | 16 | 67 |
| CPU reference f32 | llama.cpp, BF16 file | 2.65e-4 | 1.21e-4 | 2.08e-3 | 7.1 | 3.2 | 28 | 55 |
| CPU reference f32 | **the reference rounding where the engine does** | **1.20e-3** | 5.12e-4 | 2.13e-2 | **32** | 14 | 106 | 569 |
| CPU reference f32 | the same, and four more points of a bf16 reader | 2.19e-3 | 8.21e-4 | 4.17e-2 | 59 | 22 | 189 | 1,112 |

What the tables say:

- **The engine against llama.cpp is the engine against the reference, and the reference against llama.cpp is tiny.** By that test alone the
  engine is the far one. It is far from float32; the next lines say every bf16 reader of this release is.
- **The engine's points on the CPU give the engine's distance.** "Rounding where the engine does" (E) is the reference with these added to its
  description: the residual rounded after each add, each block's norm and post-norm rounded once, every product's output, the convolution's
  gated value, the MLP's activated product, the final norm and the logits. It is another implementation (a token a call, sums in f64) with the
  same points. Mean 3.9 floors against the engine's 4.5 and 6.4 on the text; 32 against 28 on the rule's rows; medians 2.8 against 2.8 and
  2.9, and 14 against 16. Without the far sequence 11 the text's means are 1.16e-3 for E and 1.28e-3 and 1.34e-3 for the engine's two runs.
- **The same points give another function.** E is 2.1e-3 from the engine, as far as float32 is from the engine. Two readers that round at the
  same places and sum in a different order do not land together on this release: each is its own draw.
- **The engine is one of its own draws.** With `GLYD_ENGINE_BATCH_PREFILL=0` the prompts are fed one a pass. Thirteen sequences' means move by less than a
  factor of 1.5 and the last is the same bits; sequence 11 goes from 1.3e-2 to 4.3e-3 and its row 10 from 6.7e-2 to 3.0e-3. The same run twice is the
  same bits (`e-text-2`). The changed check FAILS the first run (the row at 203 floors) and PASSES the second (mean 1.68e-3 for 2.6e-3, the
  largest 2.9e-2 for 3.2e-2, the best token 216 of 218 at clear leads): `e-text.txt`, `e-text-bp0.txt`.
- **More rounding is farther, less is nearer, in order.** Products' inputs alone (llama.cpp's BF16): 0.8 and 7.1 floors. The engine's points:
  3.9 and 32. Those and the four more that transformers in bf16 has (the convolution's u and kept state in bf16, the convolution's sum, the
  activation before its product, norms rounded before their weight as well): 8.3 and 59. The engine sits with its own points, under a reader
  built as transformers in bf16 rounds.
- **The floor is the wrong unit on the rule's rows.** The rule's tokens give small logits and a floor of 3.75e-5, a ninth of the text's; the
  readers' distances do not shrink with it (1.20e-3 against 1.26e-3 for E; 2.65e-4 against 2.52e-4 for llama.cpp's BF16). What moves the
  logits is the noise carried in the residual, which does not know the logits' size.

## 3. The far sequence: chance, not a path

Sequence 11 of the text is where the earlier record found rows of 2e-2 to 7e-2. Its mean KL from float32, reader by reader:

| Reader | Sequence 11, mean | its row 10 | a calm sequence (1), mean |
| :--- | ---: | ---: | ---: |
| the engine, 15 prompts at once | 1.3e-2 | 6.7e-2 | 5.3e-4 |
| the engine, the 15 in the reverse order | 1.2e-2 | 5.9e-2 | 6.1e-4 |
| the engine, four prompts at once | 1.2e-2 | 6.1e-2 | 8.3e-4 |
| the engine, a prompt a pass; the engine, sequence 11 alone | 4.3e-3 | 3.0e-3 | 6.8e-4 |
| the reference with the engine's points (E) | 2.6e-3 | 8.7e-3 | 4.9e-4 |
| E and each subset of four more points: 15 more readers | 3.6e-3 to 3.1e-2 | up to 1.8e-1 | 4.1e-4 to 6.9e-4 |
| llama.cpp, BF16 file | 1.2e-3 | 6.1e-3 | 6.3e-5 |

(`kl-four.tsv`: the sixteen readers on sequences 11, 12, 1 and 14; `kl-engine-runs.tsv`; rows in `kl-text.tsv`.)

- The sixteen CPU readers span a factor of 12 on sequence 11 and of 1.7 on sequence 1. The order is not that of the number of points: E with
  the convolution's sum and the activation rounded is 3.1e-2, and with the norms' second rounding added to those, 4.3e-3.
- Row 10 (and row 7) of sequence 11 is the worst or among the worst rows of every reader, llama.cpp's included (6.1e-3, its largest of 240).
  The row is sensitive; which reader lands far on it is the draw.
- The engine has two draws here, not many: a prompt that shares its pass with other prompts takes one path through the prompt's kernels
  (row 10 at 5.9e-2 to 6.7e-2 whatever the other prompts are), a prompt alone another (3.0e-3). On the other fourteen sequences the two paths
  have the same mean (1.34e-3 and 1.28e-3) and the same median, so neither path is the worse one; on this sequence one of them drew badly.
- What in the tokens makes rows 7 and 10 sensitive was not traced.

## 4. Where the distance is made

**Layer by layer and row by row on the engine** (`layers-seq11-engine.tsv`, `layers-seq1-engine.tsv`: `kindcheck lfm3 --sequence` on the
release's tensors, a prompt of 34 and 16 steps, the executor's residual after each layer against the reference's own run as described; here
as the L2 size of the difference over the L2 size of the reference's residual, a row at a time, where the layer check's own figure divides
the largest difference of all rows by the largest magnitude of all rows). Every bounded comparison passes, 98 of 98 on both sequences
(`kindcheck-seq11.txt`, `kindcheck-seq1.txt`).

| After layer | 0 | 3 | 7 | 11 | 15 | 19 | 23 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| the engine, sequence 11: the prompt's rows, mean | 0.47% | 1.1% | 2.4% | 4.0% | 6.0% | 4.8% | 5.4% |
| the engine, sequence 11: the steps' rows, mean | 0.45% | 1.0% | 2.3% | 3.4% | 4.5% | 3.9% | 4.2% |
| E from the f32 reference, sequence 11: prompt rows | 0.47% | 1.0% | 2.3% | 4.0% | 6.0% | 4.8% | 5.1% |
| E from the f32 reference, sequence 11: step rows | 0.46% | 0.9% | 2.0% | 3.1% | 3.9% | 3.6% | 4.1% |
| the engine, sequence 1: prompt rows; step rows | 0.44%; 0.43% | 0.9%; 0.9% | 1.7%; 1.8% | 1.8%; 1.9% | 1.9%; 1.7% | 1.8%; 1.6% | 2.2%; 1.6% |
| E from the f32 reference, sequence 1: prompt; steps | 0.44%; 0.43% | 0.9%; 0.9% | 1.5%; 1.5% | 1.6%; 1.6% | 1.6%; 1.5% | 1.4%; 1.3% | 1.5%; 1.4% |
| E and four more points, sequence 11: prompt; steps | 0.5%; 0.5% | 1.4%; 1.3% | 4.4%; 4.6% | 8.7%; 7.6% | 12%; 10% | 10%; 10% | 11%; 10% |

(E's rows: `trace-seq11-engine-points.tsv`, `trace-seq1-engine-points.tsv`, `trace-seq11-all-points.tsv`, block by block with each block's
input, body output and post-normed output.)

- **It grows layer by layer and then holds; no kind adds a step.** About 0.4 of a percent a layer through layer 15 on the far sequence, flat
  after. In E's trace the mixers' blocks raise it, convolution and attention alike, by 0.3 to 1.2 points of a percent each (the largest where
  the block's output is as large as the residual: layers 6, 10 and 14, attention, and 13, a convolution), and the feed-forwards hold it or
  take up to 0.8 of a point back.
- **The prompt is not cleaner than the steps.** On the far sequence the prompt's rows are a little farther than the steps' (5.4% and 4.2% at
  the end). The earlier record's figure, "1.98e-2 of 2e-2 on decode steps" and steps twice the prompt at most comparisons, is the layer
  check's scale: it divides by the largest magnitude of all the rows compared, and the prompt's 34 rows include larger rows than the steps'
  16. Row by row the two are the same.
- **The engine's curve is E's curve.** The executor on the GPU against the reference as described, and the CPU reference with the engine's
  points against itself in f32, are within 15% of each other at every depth listed on the far sequence; on the calm one the engine ends 0.2
  to 0.6 of a point above E (2.2% and 1.6% against 1.5% and 1.4%). A reader with four more points is at twice both. There is little room in
  it for a loss the points do not explain, and none of the size that would explain a row at 200 floors.
- **Early rounding is carried, late rounding is not.** E's points in the first third of the depth alone (layers 0 to 7) cost 2.4 floors; in
  the middle third 0.7; in the last 0.5 (`kl-text.tsv`, `t-eng-b0-15` and the next two).
- **What the release does with a block's output** (the f32 reference's own values, sequence 11): every block's output goes through a
  post-norm before it is added, and after it is 0.23 to 1.2 times the residual's RMS (0.65 in the mean; 0.61 on sequence 1), and the sum
  comes out at 0.51 to 0.82 of the two sizes added. Each block rewrites a large part of the residual, so its error arrives undiluted; the
  residual's own RMS only goes from 0.02 to 0.24 over the 48 blocks. A conv layer's output before its post-norm has an RMS of 0.0018 to
  0.0065, at 7 of the 13 conv layers under 0.0032, the square root of the norm's epsilon (1e-5): there the post-norm multiplies by 230 to 270 before its weight.
  These are the release's numbers, the same for any reader. Granite's were not taken the same way here; the earlier record has its residual
  at 0.011 of the largest magnitude where LFM3's was 0.15.

**What each reader keeps between steps.**

| Reader | The short convolution's kept state (the last 6 values of u = B x a channel) | Norms |
| :--- | :--- | :--- |
| Glyd's engine | f32, the exact product of two bf16 values, the same kernel body for a prompt's rows and a step's (`kernels/short_conv.cu`: `sc_conv`, `sc_conv_rows`) | no state |
| transformers (`Lfm2ShortConv`, which LFM3 uses) | the activations' type: bf16 in a bf16 run, and u itself is a bf16 tensor before the convolution | no state |
| vLLM | its Mamba convolution-state pool, the model's type (bf16) unless the cache's type is set | no state |
| llama.cpp | f32 | no state |

The decode path keeps nothing in bf16 that the prompt path holds in f32. The engine keeps more here than transformers in bf16 does: with u
and the state rounded to bf16 E goes from 3.9 to 5.5 floors.

## 5. One point at a time

The CPU reference on the text, 240 rows, against itself in f32 (`kl-text.tsv`; floors):

| Points | Mean | Median | 95th percentile | Largest |
| :--- | ---: | ---: | ---: | ---: |
| the engine's (E) | 3.9 | 2.8 | 10 | 26 |
| E, the residual f32 | 3.1 | 2.2 | 8.4 | 49 |
| E, the blocks' norms f32 | 3.7 | 2.4 | 9.8 | 35 |
| E, the post-norms f32 | 3.8 | 2.1 | 11 | 120 |
| E, every product's output f32 | 3.8 | 2.0 | 12 | 75 |
| E, the convolution's gated value and the MLP's activated product f32 | 4.7 | 2.7 | 14 | 51 |
| E, the final norm and the logits f32 | 2.9 | 1.6 | 9.0 | 26 |
| E, the attention's own points f32 | 4.1 | 2.4 | 12 | 50 |
| the residual alone | 0.8 | 0.4 | 2.7 | 16 |
| the blocks' norms alone | 0.6 | 0.2 | 2.1 | 29 |
| the post-norms alone | 0.2 | 0.1 | 0.7 | 2 |
| every product's output alone | 2.1 | 0.4 | 10 | 78 |
| the attention's alone (the reference as described) | 0.3 | 0.2 | 1.4 | 3 |
| the logits alone (the grid floor) | 1.0 | 0.9 | 2.3 | 3 |
| the convolution's u and state in bf16 alone (not an engine's point) | 0.1 | 0.0 | 0.4 | 2 |

- No lift removes most of the distance: the best, the final norm and the logits in f32, takes a quarter; the residual in f32 a fifth. The
  other five leave the mean within a tenth of where it was or raise it, four of them with a larger worst row (another draw on sequence 11).
- The points alone add to about 5 floors against 3.9 together: of one order, as independent noise would be, the products' outputs the
  largest part.
- The points tried: the eight above on the engine's side; cu, cconv, act and twice on a bf16 reader's side, alone on top of E and in every
  subset; E by thirds of the depth. Not tried: single layers, single kinds of product (the convolution's input product apart from the MLP's),
  the engine itself with a point lifted.

## 6. What bound is right for this release

What a bf16 reader of LFM3-1.7B with at least the engine's points does, from the tables: the median row is 2.3 to 3.3 floors on the text
whatever the reader; the mean is 3.9 to 8.3 and turns on one or two sequences; the largest row is 26 to 294 floors and is chance. On rows of
small logits all of these are 4 to 8 times larger in floors and about the same in KL. The check's 8 and 100 floors therefore pass or fail the same engine by the draw on the text and
fail every reader with the engine's points on the rule's rows.

Three ways, the first recommended:

1. **Hold the engine to a bf16 reader of the same release, not to the grid.** The check already runs the CPU reference; let it run it twice,
   in f32 and with the engine's rounding points (E), and hold the engine's KL from the f32 run to twice E's own from the f32 run in the mean,
   the median and the 95th percentile; single rows are left to the best-token rule at clear leads, which every run here keeps (216 to 217 of
   217 to 218 on the text, 123 of 124 on the rule's rows). Here: the engine's mean over E's is 1.2 and 1.7 on the text and 0.9 on the rule's
   rows, the medians 1.0, 1.1 and 1.2, the 95th percentiles 1.4, 1.6 and 1.0 (the mean is the least steady of the three: E is one draw too). A fault that doubles the engine's noise fails; a release that
   magnifies rounding widens its own bound and no other's. On Granite and Aion E was not run: that the ratio is near 1 there too is expected
   and not shown. Cost: the reference's rounding points as a description's option (about sixty lines, in `scripts/measure.patch`, off unless
   asked, so no recorded fixture and no version of the reference moves), a second reference run (the reference's time doubles: 0.1 to 0.3 s a token
   pass on this machine, by the threads it is given), and the recorded file of `--ref --record` holding two sets of rows.
2. **Keep floors and bound a percentile.** Mean at 8 floors, the 95th percentile at 30, no bound on the largest row. LFM3 passes on the text
   (4.5 to 6.4 and 14 to 16) and still fails on the rule's rows (28 and 108), so the check's default prompts would have to change to text for
   it. Cheap, and it leaves the wrong unit in place.
3. **A wider factor for this family.** Hold LFM3 to its measured figures with a margin (say 64 floors in the mean on the rule's rows). It
   records the fact and explains nothing to the next release that does the same.

Until one is taken: `usercheck --ref` FAILS LFM3-1.7B at penguin on its default prompts and that failure is not an engine fault.

**What would bring the engine nearer float32 on this release, and is not proposed:** f32 logits (a quarter of the distance, four bytes a
logit, every recorded engine fixture's bits); an f32 residual (a fifth; twice the residual's memory and every kernel that reads it). Neither
changes what "lossless" can claim here, and both make Glyd differ from the bf16 readers where they agree.

**What "lossless" may claim for LFM3-1.7B, with these numbers:** the weights are the release's bit for bit; the engine is a bf16 reader of
them that keeps the convolution's state in f32; against float32 its median row is KL 9e-4 to 1e-3 on text, the same as a CPU reader with its
rounding points, and under a reader that rounds as transformers in bf16 does; its likeliest token is float32's at every clear lead but one or
two in 218.

## Not proven

- transformers itself on this release, in f32 or bf16: not run (the release's own code would be needed). The reader "as transformers in bf16
  rounds" is the CPU reference with rounding points read from transformers' source, not transformers.
- vLLM and SGLang were not run. llama.cpp's CUDA path (which may take products in bf16 or f32 by the size of the batch) was not run: CPU only.
- The two float32 readers differ by 3e-6 to 8e-6; the cause was not traced.
- One release, two sets of rows (240 and 128), prompts of at most 100 tokens. A long context, where a short-convolution state and a window
  have run for thousands of tokens, was not measured.
- Why sequence 11's rows 7 and 10 are sensitive. Whether the engine's two paths for a prompt (alone, or sharing its pass) differ beyond this
  one sequence: on the other fourteen they do not in the mean; the rule's rows were run only with the prompts at once.
- The proposed bound was computed from these runs' rows, not built into the check or run on Granite 4.2 3B and Aion 1.0.
- That the release's sandwich norms are the cause of the magnification is a reading of the measured sizes (a block's output as large as the
  residual, sums that cancel, an epsilon of the size of a conv layer's output), not an experiment: no description with the post-norms off was
  run, and Granite's same figures were not taken.
- Penguin only.

## Files

- `kl-text.tsv`, `kl-rule.tsv`: every pair, the check's measure, floors, each sequence's mean (and sequence 11's rows on the text).
  `kl-four.tsv`: sixteen CPU readers and the engine on four sequences. `kl-engine-runs.tsv`: sequence 11 alone and the text reversed.
- `layers-seq11-engine.tsv`, `layers-seq1-engine.tsv`: the engine's residual after each layer, a column a position (34 prompt rows, then 16
  steps). `kindcheck-seq11.txt`, `kindcheck-seq1.txt`: the layer check's own lines. `trace-seq11-engine-points.tsv`,
  `trace-seq1-engine-points.tsv`, `trace-seq11-all-points.tsv`: the CPU reference with rounding points against itself in f32, block by block.
- `e-text.txt`, `e-text-bp0.txt`, `e-trace4.txt`, `e-seq11.txt`, `e-rev.txt`, `e-rule.txt`: the check's output for the engine's runs (held to
  the rows named in each: the reference as described, or in f32). `reference-runs.txt`: the CPU reference's runs. `llama.txt`: llama.cpp's.
  `seqs-rule.txt`: the rule's token ids, a line a sequence. `runs.log` (each run's end, and for a GPU run its start, the card and the load),
  `pull.log`.
- `scripts/`: `all.sh` (the runs in order); `build.sh`, `pull.sh`, `f32.sh`; `measure.patch`; `refvar.sh` with `variants.sh`, `variants2.sh`,
  `variants3.sh` (the CPU reference's runs), `eng.sh`, `kind.sh` (the GPU's), `llama.sh` with `llama_rows.py`; `kl2.py`, `trace.py`,
  `kindrows.py`, `ruleseqs.py`, `py.sh`, `tables.sh`.
