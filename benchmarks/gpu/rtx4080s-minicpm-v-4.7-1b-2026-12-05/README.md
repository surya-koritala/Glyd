# openbmb/MiniCPM-V-4.7-1B: the release's text model in Glyd and its Gated DeltaNet held to the reference, RTX 4080 SUPER (2026-12-05)

A release of 2026-10-06 (Apache-2.0, public, not gated; revision ad9bf379; 3.1 GB of bf16). Its text model is the Qwen3.5 layout: 24 layers, 18
of them Gated DeltaNet and 6 gated attention, width 1,024, a vocabulary of 248,094 with a head of its own. Chosen as the recent release with the
delta-rule layer that fits this card at the lossless level (checked on the Hub's public API: this one and MiniCPM-OCR-1.0, 2026-10-21, 2.6 GB;
Qwen3.8-27B at 55.6 GB and Intern-S2-Mobius at 73.0 GB do not fit; no small Qwen3.8 release answered). Only text was run: no image.

**Result. Two things were found, and both are fixed in the changes this record goes with. (1) The release did not load: `serve`, `run` and the
layer check stopped at the first step with "the embedding is not packed", at every level, because its vocabulary is not a multiple of 64. With the
embedding and the head padded and the padding masked it serves at penguin, kestrel, linnet and wren, repeats exactly and ends its chats at the
turn's end. (2) With the f32 reference the layer check on the release's own tensors along 800 real tokens fails one Gated DeltaNet block's decode
steps (3.65e-2 against 3e-2). The decode path is not at fault: the reference computed in f32 where the layout's readers in bf16, and the engine,
round. With the reference rounding at the readers' points all 18 blocks pass, the worst 6.23e-3, with no bound changed.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Ubuntu 26.04.1. Date: 2026-12-05,
04:15 to 04:40 UTC. Every run took the machine's GPU lock; 305 MiB of the card in use before each, no container but the record's own
(`runs.log`, and each layer check's first line).

Engine: main at feaaab8d4 with the branch's changes, built on the machine in the GPU job's image (`scripts/build.sh`). Reference engines: vLLM
0.30.0 as installed does not start this release (`'MiniCPMV4_7Processor' object has no attribute '_get_num_multimodal_tokens'`), and no GGUF of it
was fetched for llama.cpp, so the served tokens are held to no outside engine here. Nothing was installed.

The download (`scripts/pull_release.sh`, `pull.log`): 3,129,059,007 bytes in 23 s, public, no token. Free on the disk 225 GB before, 222 GB
after; deleted with the packs and the build when the work was done.

## Finding 1: the release did not load

```
MiniCPM-V-4.7-1B (Qwen3.5): about 1.4 GiB on the GPU at the penguin level (lossless: the release's weights exactly); layers 0..24 on GPU 0
glyd: the embedding is not packed.
```

`fit` planned it; `serve` ended so after loading, and `kindcheck minicpm --dir` the same way. The library packs a matrix whose rows are a
multiple of 64 and whose columns are a multiple of 16. This release's embedding and head are 248,094 rows (64 times 3,876, and 30), so both were
held as saved, and the embedding's rows are read by an operation that takes a packed matrix or a table on the host. MiniCPM-OCR-1.0's vocabulary
(248,100) is the same shape. The layout's small models, and Qwen's own releases of it, have vocabularies that pack.

The change: the lowering pads the embedding and the head with zero rows to the next 64 (248,128) and packs them, the logits are that wide, and
the 34 entries past the vocabulary are masked, as the entries of an unpadded head already are elsewhere. With it (`runs.log`, `time.txt`,
`compare.txt`, `fit.txt`; the method and the eight prompts of `../rtx4080s-granite-4.2-3b-2026-12-04`, every chat with thinking off):

| Level | Seconds from the container's start to the first answer | GPU memory with the model loaded, less the 305 MiB before | Tokens/s at 5 to 15 tokens | At about 1,700 tokens | `fit`'s prediction |
| :--- | :--- | ---: | ---: | ---: | :--- |
| penguin | 1.8 (packed at an earlier start, in 1 s, 1.4 GB) | 2,192 MiB | 421.6 to 424.5 | 415.6 to 415.8 | 417 (375 to 458) |
| kestrel | 3.9 | 1,752 MiB | 582.2 to 588.2 | 571.5 to 571.7 | 573 (516 to 630) |
| linnet | 5.9 | 1,686 MiB | 630.7 to 638.0 | 618.5 to 618.8 | 604 (456 to 622) |
| wren | 7.5 | 1,482 MiB | 687.0 to 692.9 | 669.8 to 671.6 | 658 (497 to 677) |

- A second start at penguin makes the same tokens and log-probabilities to the last digit on the eight prompts (367 of 367 places).
- The three short chats end at the turn's end (`<|im_end|>`, 248046) after 4, 30 and 13 tokens at penguin; the reply to "What is 17 times 23?"
  is `391`. No token past the vocabulary is listed among any place's five likeliest (the largest id listed is 248083).
- Linnet's and wren's speeds at the short prompts are 1.5 to 2.6% over the top of `fit`'s range; penguin's and kestrel's are inside theirs.
- The lossy levels against penguin, reported and not judged: kestrel 4 of 8 prompts' tokens the same, 201 of 205 likeliest, mean 0.298 nat;
  linnet 1 of 8, 110 of 117, 0.484; wren 1 of 8, 92 of 99, 0.978.

## Finding 2: the layer check on the release's own tensors, and what its reference rounds

`glyd-engine kindcheck minicpm --dir SNAPSHOT --ctx 1024 --chunk 800 --steps 4 --sequence --tokens ...` (`scripts/kcdn.sh`): 800 real tokens as
one sequence (the first 804 ids Glyd fed for the long completion prompt; the last 4 the steps), each block's GPU result against the CPU reference
on the GPU's own input. `points.tsv`; the points are those of the diagnostic build (`scripts/diag.patch`, `GLYD_LIN_POINTS`), which turns each
rounding of the reference's Gated DeltaNet on by itself:

| The reference's Gated DeltaNet | Result | Worst of the 18 blocks | The block that fails (L8 B16): prompt rows, steps |
| :--- | :--- | ---: | :--- |
| f32 throughout (as on main); `kindcheck-real800-f32.txt` | **FAIL**, 1 block past the bound | 3.65e-2 (3e-2) | 8.60e-3, 3.65e-2 |
| the products' outputs bf16 | FAIL, 1 block | 3.21e-2 | 6.47e-3, 3.21e-2 |
| those and the convolution's output | PASS | 1.04e-2 | 4.05e-3, 1.04e-2 |
| those, beta, the rule's output and the gated norm's: the readers' points (the change); `kindcheck-real800.txt` | PASS | 6.23e-3 | 4.94e-3, 5.59e-3 |
| the readers' points and the state bf16 after each token, which no reader does (a control) | FAIL, 6 blocks | 1.05e-1 | 1.54e-2, 2.49e-2 |

- **It is not the decode path.** A prompt's pass is held to its largest row and a decode step is a pass of one row. Held each to its own size
  (`rows-f32.tsv`, `rows.tsv`; `scripts/rowsdn.sh` from a run that prints every row), 11 of the prompt's 14,400 delta-rule rows are past 3e-2
  with the f32 reference, the largest 4.13e-2 (L8 B16, position 729): as far as the failing step. With the readers' points one row is (3.28e-2,
  L10 B20, position 232), and the steps' worst is 6.23e-3.
- **What the readers round.** transformers' `qwen3_5` in bf16: each product's output is bf16; the convolution runs in the weights' type and its
  output after SiLU is bf16; `beta = b.sigmoid()` is bf16; the rule itself runs in float32 (the l2 norms, the decay `g` from `a.float()`, the
  state) and its output is cast back; the gated norm's output is bf16. vLLM's decode step is the same points (the engine's own notes of it,
  `src/qwen35_ref.rs`). The engine's kernels round at the same points but beta, which they hold in f32 (with beta left f32 in the reference the
  figures are of the same size). The convolution's output matters most: the rule reads bf16 queries, keys and values, and the head's norm after
  it divides by the output's size, so a last place of q or k shows where a head's sum cancels.
- The final build, the same check: PASS, 121 of 121 comparisons; attention 7.38e-3 (2e-2), Gated DeltaNet 6.23e-3 (3e-2), MLP 8.92e-3 (1e-2),
  residual 7.88e-3 (2e-2). 800 rows made at random and 4 steps pass too (`kindcheck-random800.txt`). The whole layer check on the small models
  passes (the Qwen3.5 layout's cases' Gated DeltaNet at most 6.8e-3 where the f32 reference had 1.08e-2) and the whole logits check passes (91
  lines pass and 4 are pinned, none fails) with the layout's five reference fixtures recorded again. The engine's arithmetic was not changed.

## What is not held to anything

- The served tokens against another engine (none on the machine starts this release). The layer check holds each block to the CPU reference.
- Images: the vision tower was not run. The lossy levels, the speeds, the times to ready.
- The other builders of a linear attention (AliceAI, Qwen4's experimental layout, Kimi, GLM, Ling): their reference is still the f32 function.

## Files

- `prompts.jsonl`; `compare.txt`; `runs.log`; `time.txt`; `fit.txt`; `pull.log`; `points.tsv`; `kindcheck-real800-f32.txt`,
  `kindcheck-real800.txt`, `kindcheck-random800.txt`; `rows-f32.tsv`, `rows.tsv`.
- Not in the tree (`benchmarks/README.md`): each run's token ids, made tokens with their log-probabilities, raw replies, the servers' logs, and
  the two layer checks' row-by-row outputs.
- `scripts/`: `build.sh`, `pull_release.sh`, `fit.sh`; `session.sh` with `ask.sh`; `mcpm_all.sh` (the runs in order, the diagnostic build
  between two final ones); `kcdn.sh`, `rowsdn.sh`, `diag.patch`; `time.sh`; `compare.sh`, `stats.sh`, `summary_pairs.sh`; `dev.sh`.

Discarded: the first sessions, before the change of finding 1, did not come up (the text above is their log); nothing else.
