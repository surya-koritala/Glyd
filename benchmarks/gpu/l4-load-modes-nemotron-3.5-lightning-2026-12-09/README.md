# Load modes on a release whose plan keeps weights in the computer's memory: Nemotron 3.5 Lightning 30B-A3B at kestrel, L4 (2026-12-09)

What #577 had left beside the owner's question: a real model with weights in host memory, loaded under `lock`. The earlier record
(`../rtx4080s-load-modes-2026-12-02`) had gemma-4-12B, whose plan keeps nothing in the computer's memory, and a small random model with mapped tables.

**Result. The plan keeps 22.2 GiB of experts in the computer's memory, pinned by the driver in every mode. They stay resident under memory pressure in
`lock` and in `mmap` alike: the kernel gave up every other file page of the container, and no process was ended. `lock` has nothing more to lock on this
model (`lockable_bytes` 0: nothing mapped for the host's reads). The system does not count the pinned experts as locked: `VmLck` and `VmPin` are 0 and
they show as the process's shared memory (`RssShmem` 22.3 GiB). The lock limit does not bound them either: under `ulimit -l` 64 KiB the server loaded the
same 22.2 GiB, said no warning, and served.**

Machine: AWS g6.4xlarge, one NVIDIA L4 (23,034 MiB, sm_89), 60.5 GiB of RAM, the GPU job's image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`), Docker with
cgroup v2. Engine: main e10e1d48d with the changes of PR 912 (the service's pull; nothing in the load), built as the GPU job builds it. Model:
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:kestrel` (released 2026-08-01; its pre-packed kestrel repo, 25.8 GB). Date: 2026-12-09, 14:52 to
15:05 UTC.

    glyd-engine serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:kestrel --port 18577 --load-mode MODE --ctx 4096 --users 1 --yes

## How

`scripts/run.sh pull`, then `plain 40`, then `pressure 34`. Each server ran in a container of its own (`scripts/lock_inner.sh`) with the GPU lock taken.
For each one the script read:

- the start's lines;
- `/v1/glyd/info`'s `load`;
- the server's `/proc/PID/status` and its smaps' `Locked:`;
- one reply of 48 tokens at temperature 0 (the model thinks: they are its reasoning).

With pressure, the container (34 GiB, no swap) was then filled through a file in `/dev/shm`, 64 MiB at a time, to within 64 MiB of its limit. At that
point the container's file pages were its shared memory alone. The script then read the same figures and asked for the reply again.

## The figures

`fit.txt`, `fit.json` (`fit --json`): kestrel at 32,768 tokens. Every layer's 128 experts are in the computer's memory (22.2 GiB, and 2.1 GiB more for the
server's own), with 102 places a layer on the GPU. `load` under `auto`: `pinned_bytes` = `locked_bytes` = 23,867,031,552, `lockable_bytes` 0,
`page_cache_bytes` 0. At `--ctx 4096` the start put 100 places a layer on the GPU.

| run (`modes.txt`, `pressure.txt`) | ready in | `load` | `VmLck` / `VmPin` | `RssShmem` | reply |
| :--- | ---: | :--- | :--- | ---: | :--- |
| `lock`, no lock limit | 33 s | `locked_bytes` 0, `pinned_bytes` 23,867,036,200, no warning | 0 / 0 | 23,403,136 kB | 1.83 s |
| `mmap` | 65 s | as above, `lock` false | 0 / 0 | 23,403,136 kB | 1.83 s |
| `lock`, `ulimit -l` 64 KiB | 36 s | as above, `lock_limit_bytes` 65,536, no warning | 0 / 0 | 23,403,136 kB | 1.83 s |
| `lock`, before / after the pressure | 40 s | as the first | 0 / 0 | 23,403,136 / 23,403,136 kB | 1.83 / 0.67 s |
| `mmap`, before / after the pressure | 77 s | as the second | 0 / 0 | 23,403,136 / 23,403,136 kB | 1.83 / 0.67 s |

- **Under pressure** the container was filled to 36,506,992,640 of 36,507,222,016 bytes. Its `memory.stat`: `file` 35.0 GB, of which `shmem` 34.95 GB, so
  the page cache's other pages (the 1.8 GiB the load left) were given up. The server's resident memory (`VmRSS` 24.8 GB) and its pinned experts did not move.
  `oom_kill` 0 in both. The reply after the pressure was the same length, and faster (0.67 s): the first reply of a start is slower.
- **The lock limit**: 64 KiB loaded and served as no limit does. The driver's pinning (`cudaHostAlloc`) is not bounded by `RLIMIT_MEMLOCK`. With nothing
  mapped to lock, the start says no warning.
- The fit's words ("22.2 GiB locked in the computer's memory (22.2 GiB of it pinned by the driver)") and `fit --json`'s `locked_bytes` count the pinned
  bytes as locked. `/v1/glyd/info`'s `locked_bytes` (0) counts only what `lock` locked.

## What it does not say

- One model, one card, one start in each row. The ready times are single samples taken while the page cache changed between runs, not a load-time
  measurement. The first row read the files from the disk, and the later rows partly from memory.
- `lock` on a release with mapped tables (the n-gram tables of Qwen4 or Qwen3.8-Flash-Next, an embedding read by rows) was not run. Their releases are
  105 GB and more. Only on such a model does the lock limit decide anything. That was seen on a random model in `../rtx4080s-load-modes-2026-12-02`:
  a limit that is too low warns and serves.
- Dense layers in RAM were not on this plan. They are pinned as the experts are (src/dense_ram.rs).
- Windows and macOS were not run.
