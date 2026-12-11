# Load modes on a real model: load time, time a token, memory and page cache, RTX 4080 SUPER, gemma-4-12B at kestrel (2026-12-02)

The measurement #577 asks for: `--load-mode auto|mmap|lock|direct` on the same real model, each mode's load time from a cold and from a warm page cache, the time a token
after the load, and what the load leaves in the computer's memory and in the page cache.

**Result. On this model, whose plan puts every weight on the GPU, two of the four modes differ and two do nothing: `direct` leaves none of the weights' 9.05 GiB in the
page cache (and drops what was there), loads 0.46 s sooner than `mmap` from a cold cache and 0.40 s later from a warm one; `auto` chooses what `mmap` does; `lock` has
nothing to lock (0 bytes) and is `mmap`. The time a token is the same in all four, 15.18 ms. What `lock` locks, that it stays under memory pressure, and what a low limit
does were seen only on a small random model with mapped tables: a limit that is too low warns and the server starts all the same, where #577's fourth criterion says refuse.**

Machine: the project's GPU machine, one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D (32 threads), 60 GiB of RAM, an NVMe disk
(ext4), Ubuntu 26.04.1, kernel 7.0.0-44, Docker 29.1.3 (cgroup v2). Engine: main a83b52344, built on the machine in the GPU job's image
(`nvidia/cuda:13.0.3-devel-ubuntu24.04`, kernels for sm_89, no LTO: `scripts/build.sh`). Model: `google/gemma-4-12B-it:kestrel` (the packed release
`glyd/gemma-4-12B-kestrel` in the GPU job's Hub cache: two safetensors files, 9,722,265,348 bytes), no draft model. Date: 2026-12-02 (23:29 to 23:36 local).

    glyd-engine serve google/gemma-4-12B-it:kestrel --port 8378 --no-draft --load-mode MODE

## How

`scripts/lm_run.sh auto,mmap,lock,direct 1`, five times, the GPU lock taken for each round and given back after it: in one idle container of the image (24 GiB, the
GPU, the Hub cache read-only), for each mode in turn a load from a cold page cache and then one from a warm one, so that every mode of a round ran in the same two
minutes. One load (`scripts/loadmode.py`, on the host):

- cold: the two files' pages dropped first (`posix_fadvise` DONTNEED, `scripts/pagecache.c --drop`; 0 of their bytes in the cache before every cold load); warm: the
  files read whole first (`--warm`; 9.05 GiB of 9.05 in the cache before every warm load);
- **ready in**: from starting `glyd-engine serve` in the container (`docker exec`) to the first answer of `/v1/models`, polled every 20 ms;
- then `/v1/glyd/info`'s `load`, the server's `/proc/PID/status`, the container's `memory.stat`, the files' bytes in the page cache (`mincore`, `pagecache.c`) and the
  machine's `/proc/meminfo`;
- then two streamed replies of 128 tokens (temperature 0): **ms a token** is the time from a reply's first text to its last over 127;
- the server stopped (SIGTERM), and the files' bytes in the page cache counted again.

40 loads, none discarded (`load-modes/`, `summary.txt` by `scripts/lm_summary.py load-modes/*.jsonl`, `runs.log`). No other container ran during a round; the machine's CPU runners
were busy in rounds 3 and 4 (load average up to 29.7), which is where each mode's slowest loads are.

## The figures

Median of five loads, least to most.

| mode | ready in, cold cache | ready in, warm cache | ms a token (n=20) | of the files' 9.05 GiB in the page cache after the load | server's VmRSS | VmLck |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `auto` | 4.92 s (4.90 to 5.84) | 4.20 s (4.08 to 4.84) | 15.185 (15.180 to 15.273) | 9.05 GiB | 1,487 to 1,563 MiB | 0 |
| `mmap` | 4.98 s (4.86 to 5.88) | 4.20 s (4.08 to 4.33) | 15.184 (15.178 to 15.192) | 9.05 GiB | 1,448 to 1,540 MiB | 0 |
| `lock` | 4.97 s (4.92 to 5.64) | 4.19 s (4.11 to 4.86) | 15.184 (15.178 to 15.235) | 9.05 GiB | 1,504 to 1,536 MiB | 0 |
| `direct` | 4.52 s (4.39 to 5.23) | 4.60 s (4.49 to 5.24) | 15.185 (15.178 to 15.245) | 0.00 GiB | 1,482 to 1,559 MiB | 0 |

By round (cold / warm, seconds), the modes of a round side by side:

| round (load average) | `auto` | `mmap` | `lock` | `direct` |
| :--- | ---: | ---: | ---: | ---: |
| 1 (5.9 to 8.1) | 4.92 / 4.15 | 4.98 / 4.08 | 4.92 / 4.16 | 4.51 / 4.69 |
| 2 (6.9 to 8.2) | 4.91 / 4.24 | 5.03 / 4.20 | 4.97 / 4.19 | 4.52 / 4.51 |
| 3 (5.3 to 27.6) | 5.00 / 4.20 | 4.97 / 4.33 | 5.64 / 4.86 | 5.23 / 5.24 |
| 4 (14.8 to 29.7) | 5.84 / 4.84 | 5.88 / 4.26 | 5.10 / 4.21 | 4.55 / 4.60 |
| 5 (6.1 to 13.9) | 4.90 / 4.08 | 4.86 / 4.09 | 4.92 / 4.11 | 4.39 / 4.49 |

- **`direct` keeps the weights out of the page cache** (#577's second criterion): after a `direct` load `mincore` finds 0 bytes of the two files in the cache, from a
  cold cache and from a warm one (the load drops the 9.05 GiB that were there: the machine's `Cached` fell by 8.99 to 9.79 GiB over each warm `direct` load), and
  the container's `memory.stat` `file` is 0.01 GiB where the other modes leave 9.07 GiB. The other three leave every byte of the files cached, still there after the
  server stops.
- **Load time.** From a cold cache `direct` is ready 0.47 to 0.52 s sooner than `mmap` in the quiet rounds (1, 2 and 5): it reads the disk once, past the cache. From
  a warm cache it is 0.31 to 0.61 s later in those rounds: it reads the disk again where the others read memory. So a second start of the same model is slower in
  `direct`, by about a tenth of the load.
- **`auto` is `mmap` here**: the plan keeps nothing in the computer's memory, and `auto` reads past the cache only where it does (`/v1/glyd/info` `load.uncached`
  false). On this machine with this model `auto` therefore leaves 9.05 GiB in the page cache.
- **`lock` does nothing on this model**: the plan has no weights mapped on the host (`fit --json` `load.lockable_bytes` 0), `locked_bytes` and `VmLck` are 0, there is
  no warning, and its figures are `mmap`'s. The same with the limit lifted (`--ulimit memlock=-1:-1`, two loads in the first run: `first-run-by-mode.jsonl`).
- **The time a token does not depend on the mode**: 15.18 ms at the median in each, the modes' medians within 0.002 ms.
- The server's resident memory is the same in every mode (1.45 to 1.56 GiB, 96 MiB of it file pages; its peak, `VmHWM`, 2.5 to 2.8 GiB): the weights are on the
  GPU, and the page cache's copy is not the process's.

## `lock` on a model that has something to lock (a random model, not a release)

No recent release on the machine has weights mapped on the host that fit this card with it: gemma-4-12B's plan has none, and the other one in the cache (a 30B
mixture at wren) was not loaded, since its plan pins its experts in the computer's memory (`fit`: 22.2 GiB, pinned by the driver in every mode, nothing beside them
for `lock`) and that is not safe beside the CI jobs of a 60 GiB machine. So what `lock` does was seen on a random model of Qwen3.8-Flash-Next's layout
(`glyd-engine logitsmodel qwen4x DIR --servable`, 64 MB), whose n-gram tables are read by rows from the mapped file: 1,589,248 bytes to lock. `scripts/lock_tiny.sh`,
whole output in `lock-random-model.txt`, one run:

| what | result |
| :--- | :--- |
| `lock`, the container's default limit (`ulimit -l` 8,192 KiB) | `VmLck` 1,560 kB; the file's mappings 1,560 kB locked |
| `lock`, a limit of 64 KiB (`--ulimit memlock=65536:65536`) | a warning at the start with the limit and how to raise it, then one line for each table the system refused; **the server starts and serves**; `VmLck` 64 kB |
| `lock`, memory pressure | the locked 1,560 kB still resident and locked after it; of the file's 64,117,456 bytes in the page cache before, 2,326,528 after |
| `mmap`, the same pressure | 0 kB of the file's mappings resident after it; 3,166,208 bytes of the file in the page cache |

- The pressure was made inside the server's own container, so that nothing else on the machine felt it: a container of 1 GiB with no swap, the model's file read into
  the page cache from inside it (its pages counted to the container), then a file in `/dev/shm` grown 16 MiB at a time to 880 MiB, until the container was within
  24 MiB of its limit and the kernel had given up its file pages (`memory.stat`: `file` less `shmem` under 8 MiB). No process was ended (`oom_kill 0`).
- **#577's first criterion** ("with lock, the host tier's weights are counted as locked by the system and stay resident under a memory-pressure test"): seen, on
  1.5 MiB of a random model's tables. Not seen on a release, and not on the pinned experts or dense layers (the driver's, not `mlock`'s).
- **#577's fourth criterion** ("a lock limit that is too low refuses with the limit and the fix"): the engine does not refuse. It says the limit and the fix, locks
  what the limit holds (64 kB here), and serves; docs/serve-api.md says so too ("a lock that does not take is a warning, never a failure"). The criterion and the code
  disagree; nothing was changed here.

## What it does not say

- One model whose weights are all on the GPU, one disk, one machine. A plan with experts or dense layers in the computer's memory, where `auto` reads past the cache
  and the page cache competes with pinned memory, was not loaded (above). Windows and macOS were not run.
- The context differed between loads (25,728, 29,776 or 32,768 tokens, by what the GPU had free at each start: a CI test process held a few hundred MiB at times). It
  changes the pools made after the weights, not the weights read; the time a token was the same at each.
- A first run, mode after mode (`first-run-by-mode.jsonl`, 26 loads; its log in `first-run-by-mode.txt`), is **not in the figures**: the machine's CPU runners
  started jobs during it (load average 2 at `auto`, 28 at the last mode), so its modes were not measured under the same load. It shows the same page-cache
  counts; one of its `lock` loads found 8.84 of 9.05 GiB cached after the load (the system had let 0.2 GiB go under that load).
- "Ready in" includes the start of the process and the plan, not the read of the weights alone; the server's own line says "Ready in 3s" or "4s".
- Dropping and reading the files' pages touched the GPU job's cache of the same model: a CI job that loaded it in those minutes may have read the disk again.

## Files

- `load-modes/r1.jsonl` to `r5.jsonl`, a file a round (one file before 2026-12-11, split as it neared the tree's 64 KB for a data file; the same
  records, in order): one record a load (tag `rROUND-MODE-STATE-1`): the load time, `/v1/glyd/info` `load`, `/proc/PID/status`, the container's `memory.stat`, the
  files' cached bytes and `/proc/meminfo` before and after, the two replies. `summary.txt`: the figures from it. `runs.log`: each round's log.
- `lock-random-model.txt`: the random model's run. `first-run-by-mode.jsonl`, `first-run-by-mode.txt`: the run left out.
- `scripts/`: `build.sh`, `lm_run.sh`, `loadmode.py`, `pagecache.c` (built in the image: `gcc -O2 -o pagecache pagecache.c`), `lm_summary.py`, `lock_tiny.sh`,
  `lock_inner.sh`.
