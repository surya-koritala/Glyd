# Where a start's time goes, and whether a snapshot would shorten it: RTX 4080 SUPER, a dense model and a mixture of experts (2026-12-29)

The measurement and the decision #601 asks for, on the one GPU at hand: the time to the first token of a cold start, a warm start and a wake from sleep, each by its
parts; what the driver's checkpoint of the loaded server takes; and what follows from them. The 8x H100 node of #601 is not measured (last section).

**Decision: a snapshot of the loaded server is not built. For the dense model its restore, reckoned at 5 s or more, is longer than the cold start of 3 s. For the
mixture it is reckoned at 10 s or more, against 12 to 13 s for a start as it is now: about 2 s saved at best, before what the reckoning leaves out, for 42 GB on the disk.
Its process half also needs rights that an ordinary account does not have. What is built instead is in our own start: the mixture's went from 21.4 s to
12.2 s cold and from 21.3 s to 12.5 s from sleep (one round each). The dense model's start is level.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16 GB, driver 595.112.07), AMD Ryzen 9 7950X3D, 60 GiB of RAM, an NVMe disk read at 5.1 to 5.6 GB/s by 16 threads.
Engine: "before" is main at 746086833 with the clock of the parts alone; "after" is that with this change. Models: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`
(dense, 5.6 GiB of packed weights, all on the GPU) and `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `wren` (mixture, 17.2 GiB, its experts in the computer's
memory with a cache of them on the GPU, `--context 16384`).

## The parts

Seconds, cold / warm / wake. The engine's own clock (`/v1/glyd/info`, `load.parts`); a part that runs beside another is counted where the load waits for it.

| part | mixture, before | mixture, after | dense, before | dense, after |
| :--- | ---: | ---: | ---: | ---: |
| `program` and launch | 0.22 / 0.23 / 0 | 0.17 / 0.16 / 0 | 0.23 / 0.22 / 0 | 0.24 / 0.23 / 0 |
| `files`, `plan`, `kernels` | 0.19 / 0.18 / 0.20 | 0.23 / 0.20 / 0.19 | 0.07 / 0.06 / 0.05 | 0.08 / 0.08 / 0.05 |
| `read` | 10.42 / 10.10 / 9.50 | 2.35 / 2.30 / 1.87 | 1.16 / 0.71 / 0.70 | 1.21 / 0.89 / 0.82 |
| `copy` (to the GPU) | 0.24 / 0.23 / 0.23 | 0.27 / 0.25 / 0.21 | 0.72 / 0.62 / 0.61 | 0.73 / 0.63 / 0.59 |
| `pin` | 6.47 / 6.79 / 6.63 | 8.74 / 9.55 / 9.45 | none | none |
| `host_rows` | 3.32 / 3.20 / 3.28 | 0.12 / 0.04 / 0.06 | none | none |
| `executor`, `first_reply` | 0.16 / 1.70 / 0.93 | 0.17 / 0.46 / 0.17 | 0.14 / 0.14 / 0.14 | 0.14 / 0.14 / 0.14 |
| `tokenizer` | 0.23 / 0.26 / 0.27 | 0 / 0 / 0 | 0.23 / 0.25 / 0.24 | 0 / 0 / 0 |
| `server` | 0.07 / 0.06 / 0.08 | 0.06 / 0.06 / 0.07 | 0.43 / 0.43 / 0.45 | 0.44 / 0.43 / 0.44 |
| the first token | 0.13 / 0.07 / 0.19 | 0.12 / 0.12 / 0.48 | 0.11 / 0.11 / 0.19 | 0.12 / 0.11 / 0.21 |
| **to the first token** | **21.45 / 22.82 / 21.31** | **12.22 / 13.15 / 12.51** | **3.10 / 2.55 / 2.37** | **2.96 / 2.51 / 2.25** |

**One round each**, on a machine that others were building on: the load average was 5 to 9 in the mixture's "before" and 14 to 19 in its "after", 5 in both of the dense
model's. The reply's eight tokens were the same in every start of a model.

The dense model was measured once more over three rounds, with the change on a later main (medians): before 3.41 / 2.95 / 2.50, after 3.55 / 2.85 / 2.53. That is
level, so the 0.1 s in the table is not a gain. The records of those three rounds were lost before they were copied here; only these totals were kept.

## A snapshot, by its parts

The driver's checkpoint moves a process's GPU memory into its own memory, and back. It was called on a server started by the same ordinary account, which the driver allows:

| | dense | mixture |
| :--- | ---: | ---: |
| GPU memory taken | 15.1 GB | 14.8 to 15.0 GB |
| checkpoint, by the driver | 3.9 to 4.3 s | 4.1 to 5.0 s |
| restore, by the driver | 1.6 to 1.7 s | 2.0 to 2.1 s |
| the process's memory with the GPU's in it | 16.3 GB | 42 GB |
| that much read back at 5 GB/s (reckoned) | 3.3 s | 8.4 s |
| **a restore from the disk, at least (reckoned)** | **5 s** | **10 s** |

After the restore the server gave the text it gave before. The rest of a snapshot, the process written to the disk and made again from it, is CRIU's. It needs
CAP_SYS_ADMIN or CAP_CHECKPOINT_RESTORE and is not on this machine, so it **was not run**: the last two rows are reckoned from the memory it would read and the disk's
speed, and leave out all else it does.

Why it saves so little: the snapshot holds the GPU's memory whole, with the room for keys and values, and the experts in each form the server keeps them in. The weight files are a
third of that for the dense model and under half for the mixture, and what a load does beside reading them is short.

Beside the time, a snapshot is tied to the build, the driver and the GPU type, holds whatever the process held, and has to be kept and guarded as the weights are.

## What was built instead

For a mixture with experts in the computer's memory:

- the next layer's experts are read while the ones before are copied and pinned, and joined by several threads;
- the layout the processor computes from is made beside the copy to pinned memory;
- a wake reads the files that the sleeping server holds in memory. It read them from the disk again.

For every model the tokenizer and the chat template are read beside the weights.

`pin` is now the longest part. The driver makes pinned memory at 2.5 to 2.8 GB/s here, and registers memory of our own in 2 MiB pages at 74 to 78 GB/s
(`pinned-memory.txt`, outside the engine). Two forms of that in the engine gave starts of 11.8 to 15.0 s and 16.0 to 22.5 s, no better than without, for a reason not found; neither is in.

## What is left for 8x H100

Not measured: the cold start from packs, the streamed load and the wake on an 8x H100 node, and any start over several GPUs. The streamed load was not timed here either.
The decision is for the machine measured; it should be looked at again if, there, a start's time less its reading is longer than the driver's restore. One script takes all three routes
and the driver's checkpoint, with no root (tried on this machine with one GPU):

    python3 scripts/start_times.py --engine glyd-engine --model MODEL --weights DIR --rounds 3 --checkpoint --out packs.jsonl -- --yes
    python3 scripts/start_times.py --engine glyd-engine --model http://HOST:PORT/v1/glyd/weights --rounds 3 --out streamed.jsonl -- --yes --load-mode stream

The second reads from another Glyd started with `--share-weights`; that form of the command has not been run.

## Files

`moe-before.jsonl`, `moe-after.jsonl`, `dense-before.jsonl`, `dense-after.jsonl`: a record a start (`made ready`: the first, not counted), and the checkpoint's. In the "before" files
and `dense-after.jsonl` the checkpoint's `token_s` is that of a server that had fallen asleep, not of the restore. `pinned-memory.txt`: the rates of pinned memory.
