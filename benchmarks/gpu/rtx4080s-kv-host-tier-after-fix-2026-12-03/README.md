# The host tier of KV pages after its costs were fixed: the same measurement, RTX 4080 SUPER, gemma-4-12B at kestrel (2026-12-03)

The measurement of `../rtx4080s-kv-host-tier-2026-12-02` run again with the same model, flags, lengths, repeats, scripts and seeds, on the engine with the
tier's copies changed (commit 3a4961fac): the copies to the host made beside the steps instead of before them, the copy back priced at this GPU's own
measured rates, and the blocks handed to a copy back shared, not copied. What the first record found is in its README; why it was so, and what was changed,
is below.

**Result. A conversation that comes back after its blocks left the GPU has its first token in 0.15 s at a prefix of about 1,000 tokens (it was 0.37 s, and
0.29 s with the tier off) and in 0.18 s at about 4,000 (it was 0.49 s, 0.30 to 0.74; 1.15 s with the tier off). Every such turn had its blocks copied back,
at both lengths (at 1,000 tokens ten of fifteen had not). A first turn costs with the tier on what it costs with it off: prompt by prompt on the same
documents, its first token came 0.3 ms later at 1,000 tokens (-0.8 to +3.0 ms, 20 conversations) and 0.1 ms later at 4,000 (-7.4 to +6.2 ms), where the
first record had it 80 ms and 340 ms later; no first turn waited for a copy to the host. The first copy back of a start is still the slowest (0.20 s and
0.24 s against 0.14 s and 0.18 s): copies into memory the system has not given yet run at half the rate.**

Machine, model and server flags as the first record's: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM,
Ubuntu 26.04.1, kernel 7.0.0-44; `google/gemma-4-12B-it:kestrel`, no draft model;
`glyd-engine serve google/gemma-4-12B-it:kestrel --port 8377 --users 2 --ctx 8192 --no-draft --kv-host-memory 8` (0: off). Engine: 3a4961fac (the first
record's engine, main a83b52344, with a check command the measurements branch adds and this change), built on the machine in the GPU job's image as the
first record's was (`scripts/build.sh`; sha256 of the binary f502d0a78e6c9a8d...). Date: 2026-12-03, 01:12 to 01:31 local (06:12 to 06:31 UTC). Each start
took the machine's GPU lock. **The machine was not as quiet as for the first record**: a CI job's container ran during 13 of the 20 starts and a process of
one held 260 to 513 MiB of the GPU's memory during 16 of them (`runs.txt`: 565 to 818 MiB used before the start where the first record had 305). The figures
with the tier off are the first record's within 7 ms all the same (below), and the starts that pair the tier off with the tier on prompt by prompt
(`scripts/paired.sh`) ran with no other container and 305 MiB.

## The same run, before and after

`scripts/kv_all.sh 5`: five starts for each of the two lengths and the two settings, 80 conversations; the seeds are the first record's, so each conversation's
documents are the ones it had there. Median, least to most, count; seconds (`before-after.txt`, made by `scripts/compare.py` from the two records' files;
`summary.txt` is `scripts/summary.py`'s of this run).

About 1,000 tokens:

| turn | tier off, before | tier off, after | tier on, before | tier on, after |
| :--- | ---: | ---: | ---: | ---: |
| turn 2, blocks still on the GPU | 0.036 (0.036 to 0.038, n=5) | 0.036 (0.036 to 0.037, n=5) | 0.036 (0.036 to 0.036, n=5) | 0.036 (0.036 to 0.037, n=5) |
| turn 2 after the others, conversation 1 of a start | 0.288 (0.285 to 0.296, n=5) | 0.288 (0.286 to 0.297, n=5) | 0.396 (0.386 to 0.406, n=5) | **0.204** (0.197 to 0.220, n=5) |
| turn 2 after the others, conversation 2 of a start | 0.286 (0.278 to 0.288, n=5) | 0.286 (0.279 to 0.289, n=5) | 0.370 (0.367 to 0.381, n=5) | **0.144** (0.142 to 0.150, n=5) |
| turn 2 after the others, conversation 3 of a start | 0.286 (0.277 to 0.297, n=5) | 0.287 (0.278 to 0.298, n=5) | 0.367 (0.367 to 0.372, n=5) | **0.143** (0.123 to 0.146, n=5) |
| turn 2 after the others, all | 0.286 (0.277 to 0.297, n=15) | 0.287 (0.278 to 0.298, n=15) | 0.372 (0.367 to 0.406, n=15) | **0.146** (0.123 to 0.220, n=15) |
| turn 1, the conversation with nothing between its turns | 0.262 (0.262 to 0.263, n=5) | 0.263 (0.262 to 0.263, n=5) | 0.262 (0.261 to 0.285, n=5) | 0.262 (0.261 to 0.285, n=5) |
| turn 1, conversation 1 of a start | 0.262 (0.262 to 0.287, n=5) | 0.263 (0.262 to 0.288, n=5) | 0.265 (0.262 to 0.291, n=5) | 0.263 (0.261 to 0.286, n=5) |
| turn 1, conversation 2 of a start | 0.262 (0.261 to 0.263, n=5) | 0.262 (0.262 to 0.263, n=5) | 0.351 (0.346 to 0.376, n=5) | **0.265** (0.264 to 0.286, n=5) |
| turn 1, conversation 3 of a start | 0.262 (0.261 to 0.285, n=5) | 0.263 (0.262 to 0.286, n=5) | 0.341 (0.340 to 0.342, n=5) | **0.262** (0.261 to 0.263, n=5) |
| turn 1, all | 0.262 (0.261 to 0.287, n=20) | 0.263 (0.262 to 0.288, n=20) | 0.315 (0.261 to 0.376, n=20) | **0.263** (0.261 to 0.286, n=20) |

About 4,000 tokens:

| turn | tier off, before | tier off, after | tier on, before | tier on, after |
| :--- | ---: | ---: | ---: | ---: |
| turn 2, blocks still on the GPU | 0.044 (0.036 to 0.044, n=5) | 0.044 (0.037 to 0.045, n=5) | 0.048 (0.047 to 0.050, n=5) | 0.045 (0.044 to 0.045, n=5) |
| turn 2 after the others, conversation 1 of a start | 1.148 (1.147 to 1.150, n=5) | 1.152 (1.151 to 1.155, n=5) | 0.739 (0.733 to 0.743, n=5) | **0.238** (0.232 to 0.263, n=5) |
| turn 2 after the others, conversation 2 of a start | 1.148 (1.125 to 1.149, n=5) | 1.155 (1.132 to 1.157, n=5) | 0.487 (0.484 to 0.488, n=5) | **0.176** (0.171 to 0.180, n=5) |
| turn 2 after the others, conversation 3 of a start | 1.150 (1.125 to 1.152, n=5) | 1.156 (1.132 to 1.158, n=5) | 0.305 (0.304 to 0.309, n=5) | **0.176** (0.176 to 0.183, n=5) |
| turn 2 after the others, all | 1.148 (1.125 to 1.152, n=15) | 1.155 (1.132 to 1.158, n=15) | 0.487 (0.304 to 0.743, n=15) | **0.177** (0.171 to 0.263, n=15) |
| turn 1, the conversation with nothing between its turns | 1.146 (1.123 to 1.147, n=5) | 1.147 (1.123 to 1.149, n=5) | 1.472 (1.442 to 1.473, n=5) | **1.148** (1.124 to 1.149, n=5) |
| turn 1, conversation 1 of a start | 1.123 (1.122 to 1.148, n=5) | 1.124 (1.123 to 1.148, n=5) | 1.820 (1.808 to 1.854, n=5) | **1.128** (1.126 to 1.152, n=5) |
| turn 1, conversation 2 of a start | 1.124 (1.123 to 1.147, n=5) | 1.128 (1.124 to 1.151, n=5) | 1.462 (1.438 to 1.468, n=5) | **1.150** (1.124 to 1.151, n=5) |
| turn 1, conversation 3 of a start | 1.124 (1.123 to 1.147, n=5) | 1.130 (1.125 to 1.148, n=5) | 1.437 (1.436 to 1.462, n=5) | **1.127** (1.123 to 1.151, n=5) |
| turn 1, all | 1.124 (1.122 to 1.148, n=20) | 1.129 (1.123 to 1.151, n=20) | 1.466 (1.436 to 1.854, n=20) | **1.148** (1.123 to 1.152, n=20) |

- Every second turn after the others was given its blocks back: 61 to 64 at 1,000 tokens, 245 to 250 at 4,000, in all 30. No copy back was declined
  (`/stats` `kv_host` `declined` 0 in every start).
- A first turn's figure is of two kinds of prompt: one that ends on a pass of a few tokens takes about 24 ms longer than one that does not (0.262 and
  0.286; 1.124 and 1.148), with the tier on or off. The `on` and `off` starts of this run have different documents, so their medians differ by which
  kind the middle one is (1.148 against 1.129 above is that). What the tier costs a first turn is the next section's, on the same documents.
- The server's own counts of the first turns: with the tier on, the pools gave up to 66 blocks to the host during a first turn at 1,000 tokens and 154
  to 274 at 4,000 (`stored`), and in none of the 40 first turns did a step wait for the copy of a block it was about to write (`waited` did not move):
  all were copied beside the passes.

## The tier on against the tier off, prompt by prompt

The 20 `on` starts' seeds given to 10 starts with the tier off (`scripts/paired.sh 5`, `kv-ttft-off-same-seeds.jsonl`): each of the 40 conversations with
the tier on has the same documents with the tier off. First token, on less off, milliseconds (`paired.txt`, by `scripts/paired.py`):

| | about 1,000 tokens | about 4,000 tokens |
| :--- | ---: | ---: |
| turn 1, all 20 | +0.3 (-0.8 to +3.0) | +0.1 (-7.4 to +6.2) |
| turn 1, the conversation with nothing between its turns | +0.2 (-0.0 to +0.3) | +1.0 (+0.3 to +1.3) |
| turn 1, conversation 1 of a start | +0.5 (-0.1 to +0.8) | +2.4 (+1.7 to +6.2) |
| turn 1, conversation 2 of a start | +2.2 (+0.4 to +3.0) | -4.1 (-7.4 to -0.4) |
| turn 1, conversation 3 of a start | -0.7 (-0.8 to +0.0) | -3.0 (-4.9 to -0.0) |
| turn 2, blocks still on the GPU (5) | +0.2 (+0.0 to +1.0) | +1.1 (-0.2 to +1.4) |
| turn 2 after the others (15) | -143 (-166 to -59) | -980 (-984 to -862) |
| the 15 tokens after the first, turn 1 (20) | +0.3 (-0.1 to +5.5) | +0.9 (+0.1 to +2.3) |
| the 15 tokens after the first, turn 2 (20) | +1.5 (+0.0 to +3.5) | +1.6 (-0.1 to +3.4) |

No first turn is more than 6.2 ms later with the tier on (of 1.12 s; at 1,000 tokens none more than 3.0 ms). The tokens after the first, which the copies
are made beside, are 0.02 to 0.1 ms a token later (one reply of the 80 was 5.5 ms later over its 15 tokens).

## Why it was so (the first record's questions)

The engine of the first record with timers around the tier's copies (written to the server's log; not in the tree), one start a length with the tier on:
`before-timers-1024.log`, `before-timers-4096.log` (the `KVT` lines; the scheduler's own trace of each prompt's passes beside them).

- **A block taken was copied to the host before the request that took it went on.** Every growth copied all the named blocks it had taken, on the
  request's thread, with the GPU idle: for a 1,000-token turn that was given nothing back, `host_out blocks 66 ... total 88.9 ms` before its first pass
  (0.369 s against 0.286 s); for a 4,000-token first turn, four copies of 25 to 32 blocks between its passes, each after the pass in flight was waited
  for and then 60 to 92 ms with the GPU idle (1.47 s against 1.12 s). The blocks a long prompt displaces are in part its own: its sliding layers give
  back the blocks behind their window, named, and take them again a pass later.
- **A copy was 96 small reads and two passes over the block.** A block of this model is 5,505,024 bytes in 96 pieces (48 rings' keys and values): each was
  read into a vector of its own (1.0 ms a block) and the pieces then copied into the block's vector (0.35 ms a block into memory already used, 1.9 ms
  into memory the system had not given yet).
- **The first copy back of a start was slow because of the host's memory, not the GPU.** The copy back of 247 blocks took the same 99 ms to load in all
  three conversations of a start. What changed was before it: the store copied every block it handed out (`take 247 blocks`: 447 ms, then 165 ms, then
  75 ms) and the blocks the copies took the place of were copied to the host (183 ms, 178 ms, 83 ms). Both wrote into new memory in the first
  conversation (page faults at about 2 GB/s) and into memory the allocator had by the third, the store having evicted by then.
- **The price was a constant.** Before its first copy back the rule priced a copy at the planner's 25 GB/s of the link: 64 blocks, 352 MB, 14 ms,
  against 205 ms to run 1,024 tokens again (`pays ... rate 2.500e10 ... -> true`). The copy took 257 ms (with the copy of the blocks it displaced; the
  110 ms of the store's own copy were not counted). The rate measured on it, 1.37 GB/s, then priced every 1,000-token copy over its recompute
  (`rate 1.370e9 ... -> false`): 4.0 ms a block against 3.1. At 4,000 tokens the first copy measured 4.8 GB/s and the rule kept saying yes.
- **`cached_tokens` is told by a rule, and the run's requests did not meet it.** The usage tells a request what it found in the cache only where the
  request has a `cache_salt`, or the server was told its callers are one user (`GLYD_ENGINE_CACHED_USAGE=1`); the same holds for `/stats`
  `prefix_hit_tokens` (docs/serve-api.md, Endpoints). The scripts send no `cache_salt`. With the variable set (`cached-usage.jsonl`, one start a length):
  a turn that went on from blocks on the GPU was told `prompt_tokens_details.cached_tokens` 1,006 of 1,044 prompt tokens and 3,950 of 3,988; the
  turns whose blocks were copied back from the host 976, 1,008 and 1,008 at 1,000 tokens (61, 63 and 63 blocks of 16) and 3,952, 3,936 and 4,016 at
  4,000 (247, 246 and 251 blocks).

## What was changed

- A block taken is owed to the host, not copied at once. A step copies first only the owed blocks it is about to write; the rest are copied while a
  step's work runs on the GPU, each copy begun only where it is expected to end before the step does (the copies' rate and each step's own time are
  measured), and none beside the step that gives a prompt's first token. The blocks the pools would give out next, and the ends of the conversations
  that give theirs up next, are copied ahead beside decode steps, so that a first pass, which has nothing to run beside, takes blocks already copied.
- A block is read once, into the vector that keeps it; the store hands a copy back its own blocks, shared.
- A copy back is priced at the bytes it moves (the blocks the GPU lacks, and the blocks they displace that are not on the host yet) at the rates this
  server's copies have gone at, measured on a block when the tier is turned on and on every copy since, and is taken under four fifths of the
  recompute. `prices.txt` has the six prices of the starts of `same-prompts.jsonl` (the scheduler's trace): 0.164 s, 0.138 s and 0.122 s for the
  1,000-token copies, against 0.278 s, 0.247 s and 0.235 s to run their tokens again at the rate the prompts had run at; the turns then took 0.201 s,
  0.145 s and 0.142 s to their first token, 36 ms of which is the turn's own last pass.
- A block copied back is the host's still, and is not copied out again when it leaves.
- `/stats` `kv_host` says `declined`, `owed`, `waited` and the two rates.

## What it does not say, and what is not fixed

- The first copy back of a start is still slower than the later ones (0.204 s against 0.144 s; 0.238 s against 0.176 s): the blocks its copies displace
  go to memory the system has not given yet, at 1.7 to 1.9 GB/s where the later ones run at 2.8 to 4.2 (`prices.txt`). Nothing was done about the page faults.
- The copies are still synchronous reads and writes of pageable memory, 96 a block: 3.5 to 4.6 GB/s either way on this machine once the memory is in
  use (`/stats` at the end of each start), about a sixth of what the planner takes the link to carry.
- A first pass that takes blocks not yet copied waits for those it writes: a pass's blocks of each layer group at most. It did not happen in this run's
  first turns (`waited` 0); a run before the last change to the order of the copies ahead had it in the first turn after a copy back, about 10 ms.
- The store is small for this run: 8 GiB hold about 1,560 whole blocks, and by the third conversation of a start 1,814 to 2,749 had been evicted.
- One model, one level, one card, bf16 pages, two prefix lengths, replies of 16 tokens. The 12-bit pages are copied as they are taken, as before, and a
  model with recurrent states has its states read as a block is taken; neither was measured on a real model. The steps launched ahead of the step
  before them (`GLYD_ENGINE_OVERLAP=1`) were not measured.
- The replies' text was not compared between the settings; `keepcheck CASE --kv-host` holds a resumed conversation's tokens on random models
  (`keepcheck.txt`: the six runs of the GPU job on this engine, all PASS).
- Other containers and a process on the GPU during 16 of the 20 starts, as said above. The 20 starts were run once on this engine; nothing was discarded.
  Earlier builds of the change were measured one start a length while it was made and are in no figure.

## Files

- `kv-ttft-on-1024.jsonl`, `kv-ttft-off-1024.jsonl`, `kv-ttft-on-4096.jsonl`, `kv-ttft-off-4096.jsonl`: the 20 starts' records, as the first record's
  (one a conversation; `/stats` `kv_host` now has `declined`, `owed`, `waited`, `out_bytes_per_s`, `back_bytes_per_s`). `summary.txt`, `before-after.txt`.
- `kv-ttft-off-same-seeds.jsonl`, `paired.txt`: the tier off on the `on` starts' documents.
- `same-prompts.jsonl`: one seed for both settings, a start a length each, the tier's starts with the scheduler's trace on; `prices.txt`: the prices it wrote.
- `cached-usage.jsonl`: a start a length with `GLYD_ENGINE_CACHED_USAGE=1`.
- `before-timers-1024.log`, `before-timers-4096.log`: the first record's engine with timers.
- `keepcheck.txt`: the six `keepcheck CASE --kv-host` runs. `runs.txt`: each start's containers, GPU memory and load average.
- `scripts/`: `build.sh`, `kv_all.sh`, `kv_run.sh`, `ttft.py`, `summary.py` (the first record's; `kv_run.sh` takes the binary's name and extra
  environment), `paired.sh`, `paired.py`, `compare.py`, `extra.sh` (the starts of `same-prompts.jsonl` and `cached-usage.jsonl`, and the keepchecks),
  `keep.sh`.
