# Four published quantized checkpoints, end to end, RTX 6000 Ada (2026-12-30)

The guide lists the stored forms Glyd decodes. Three of them had never been run from a published checkpoint on an NVIDIA GPU, or at all: GPTQ, ModelOpt's
NVFP4 with other matrices in MXFP8, and MLX. Four checkpoints were run to see whether they work for a user. Three of them did not at first.

| Checkpoint | Form | Before | Now |
| :--- | :--- | :--- | :--- |
| `openbmb/MiniCPM5-2B-MLX` | MLX, 4 bits (296 matrices) | ran | runs |
| `LiquidAI/LFM3-1.7B-MLX-8bit` | MLX, 8 bits (154 matrices) | refused: its config has an empty `vision_config` | runs |
| `drakarah/gemma-4-12B-it-GPTQ-INT4` | GPTQ, 4 bits, symmetric (329 matrices) | refused: its head is stored apart from the embedding. With that mended it loaded and answered with noise: its zero points were read one step off | runs |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | ModelOpt, 468 matrices in NVFP4 and 250 in MXFP8 | refused: `MIXED_PRECISION` was not read | runs |

The GPTQ fault: the first GPTQ format stores a zero point less one, and this file, whose config names no format, stores it as it is (8 at 4 bits, on
every one looked at). A symmetric scheme's zero point is known, so both ways of storing it are now told apart. A checkpoint that is not symmetric and names the
wrong format still cannot be told from a right one.

## What ran

One RTX 6000 Ada (48 GB, driver 595.91.07), nothing else on it, this record's branch, each at the penguin level (`scripts/four.sh`):

| | `fit` | `run` | Two turns | Tool call | Long prompt (code word found) | Server's exit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MiniCPM5 2B, MLX 4-bit | fits | right | right | `get_weather`, Paris | 8,196 tokens, yes | 0 |
| LFM3 1.7B, MLX 8-bit | fits | right | right | `get_weather`, Paris | 8,285 tokens, yes | 0 |
| Gemma 4 12B, GPTQ | fits | right | right | `get_weather`, Paris | 8,539 tokens, yes | 0 |
| Muse Glimmer 1.5 30B, NVFP4 | fits | right | right | `get_weather`, Paris | 8,088 tokens, yes | 0 |

- `run` got its two questions through a pipe, as one prompt; the chat of two turns went through the server.
- MiniCPM and Muse ran on the branch's build before the GPTQ zero points were mended, which their forms do not use; LFM and Gemma on the one after.
- The decoding, by a second program that shares no code with the engine (`scripts/dec.py`): eight outputs of every matrix, no value of 3,604,480 (LFM),
  6,225,920 (MiniCPM) or 14,891,008 (Gemma) differs. It says that both read the same rule, not that the rule is the file's: it had agreed on Gemma's noise
  as well, and only the replies showed that. Of Muse's
  250 MXFP8 matrices four outputs each were checked (`scripts/mx.py`, 3,020,800 values, none differs; the runs of 32 come out at like sizes, within a factor of
  two for the middle row, so the scales are read the right way round); its NVFP4 matrices rest on the comparison below.

## Muse against its release

The release was on the machine. Both at the penguin level, the same six texts of the repo's own docs and code (`scripts/lp.py`, `scripts/lpcmp.py`):

| Tokens | Same likeliest token | KL over the five likeliest | Mean loss: release | NVFP4 |
| ---: | ---: | ---: | ---: | ---: |
| 2,481 | 92.8% | 0.012 | 2.134 | 2.156 |
| 2,416 | 92.6% | 0.016 | 1.886 | 1.900 |
| 1,465 | 93.5% | 0.009 | 1.835 | 1.847 |
| 351 | 94.0% | 0.004 | 2.411 | 2.429 |
| 114 | 97.4% | about 0 | 4.187 | 4.180 |
| 36 | 91.7% | 0.005 | 4.721 | 4.712 |

This is the checkpoint's own loss at 4 bits, and says that it is read right.

## Not run

- The releases of the other three were not on the machine, so how close those are to their releases was not measured, nor any against another program's logits.
- Muse's MXFP8 matrices in use: they are its vision tower's, and Glyd reads this model as text only, as it does the release. A picture sent to it is refused in words
  (its config has two settings of its vision part that the engine does not know).
- Another level than penguin for MiniCPM, Gemma and Muse. LFM also answered four talks at once at penguin, kestrel, linnet and wren (`scripts/talk.py`): with
  room for 4,096 tokens every talk was answered with its own word at every level; with 1,024, one of the sixteen spent them all on its reasoning and gave no
  answer (`finish_reason` is `length`).
- GPTQ at 2 or 8 bits, `gptq_v2`, bitsandbytes 8-bit and FP4, and ModelOpt FP8: unit tests only.
