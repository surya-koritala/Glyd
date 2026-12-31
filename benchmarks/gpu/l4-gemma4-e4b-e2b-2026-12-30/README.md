# Gemma 4 E4B and E2B on the engine, one NVIDIA L4 (2026-12-30)

Machine: a cloud machine with one NVIDIA L4 (24 GB, 21.4 GiB free), driver 595.112.13, Ubuntu 22.04.
Engine: `glyd-engine` built on the machine from the change that added these two sizes, before its last edits (they changed
the GGUF reader, messages and tests). Models: `google/gemma-4-E4B-it` and `google/gemma-4-E2B-it` from the Hub, level
penguin (lossless), text only.

```bash
glyd-engine serve MODEL:penguin --port 8123 --users 4 --no-draft
python3 speed.py "e4b penguin"
```

`speed.py` asks for 384 tokens a reply, greedy and without stopping, from one user and from four at once: the best of three
rounds. Then it asks for one token after a prompt of about 27,000 tokens. The whole log is `speed.log`.

| | E4B | E2B |
| :--- | :--- | :--- |
| one user | 34.1 tokens/s | 62.6 tokens/s |
| four users, together | 131.5 tokens/s | 240.3 tokens/s |
| the first token after about 27,000 | 12.3 s | 8.8 s |
| context for each of 4 users | 32,768 tokens | 32,768 tokens |
| GPU memory by the plan | 13.6 GiB | 8.6 GiB |
| of that, the weights | 9.4 GiB | 5.8 GiB |

The memory is what the plan the server prints counts, with 0.8 GiB kept free in it; the driver's own figure was not read.
`as planned` in the log has the per-layer table on the GPU, `host` has it in the computer's memory. Guessing ahead was off.
The machine ran other work on its processors in the same hour. Pictures and sound were not run: the engine reads text only
from these two sizes.
