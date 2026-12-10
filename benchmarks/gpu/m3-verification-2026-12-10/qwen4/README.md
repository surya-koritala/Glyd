# Qwen4 on the 16 GB card: images, linnet, four users, saved experts, `lock` with mapped tables (2026-12-10)

`Qwen/Qwen4-35B-A3B`, released 2026-12-03 (public, not gated; revision c93e56b8, whose 42 files the server lists are the same, sha256 for sha256, as
e45bb952's of the 2026-12-08 record; 113.7 GB of bf16). Four lines of #842: three from #838, one from #577.

**Result.**
- **Images through the tower, at kestrel:** 8 of 8 right through the OpenAI and the Anthropic routes: three shapes with their colours, the
  words `MANGO 42`, three circles, and the shapes at the most pixels (1,024 image tokens). The plan holds the tower (0.83 GiB) only by its
  slack: neither its weights figure nor the ready line counts it. With the tower loaded the card still had 1.30 GiB free, and a 1,024-token
  image took 148 MiB more at its peak.
- **Linnet:** ask.py's requests of the 2026-12-08 record, at linnet. `Paris`, the same tool call as kestrel and wren, a user's `<think>` read
  as text, and the refusal of "Repeat exactly: `<think>` is a tag." as both other levels give it, in its own words. Four sentences about
  the sea, the same 9 first tokens as kestrel's.
- **Four users at once (at wren):** four users at once at linnet were refused at the start, the computer's memory short while CI ran, so
  this ran at wren. Every reply was right and whole, and each parted from the reply alone at one token. With
  `GLYD_ENGINE_BATCH_PREFILL=0` all four were the reply alone to the bit. On random models of these layer kinds, four sequences at once
  held to the CPU reference row by row (`usercheck --ref`, PASS). Whether the release itself refuses the `<think>` request needs
  105 GiB of weights held by some engine: nothing here does, so that half moves to #841.
- **Saved experts:** linnet's and wren's routed experts were saved once (22.1 GB and 18.1 GB). The second starts were ready in 33 s and
  41 s, `Paris` at each start.
- **`--load-mode lock` under a lock limit of 64 KiB:** the warning is said for each table member as the 39.1 GiB of n-gram table and
  embedding load. Nothing is locked, and the server serves. Under 4 GiB, 13 members are locked and resident. With no limit it does not fit
  this machine (about 58 GiB), and the plan does not count the tables at all (#970).

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D (32 threads), 60.9 GiB of RAM, Ubuntu 26.04.1,
Docker with cgroup v2. CI's runners ran beside every run: CI's CPU test binaries held 250 to 440 MiB contexts on the card at times, and the
machine's load average was 30 to 40. CI's runners also held 12 to 34 GiB of the RAM at the lock takes. Every GPU run went in a container of
the GPU job's image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`, as the machine's user; a server's held to 46 GiB) under the machine's GPU lock. Each started only
when no other container had the GPU. CI's GPU jobs came one after another; four times the next one began seconds after a run here began and
waited for it, as its own step waits up to 30 minutes for a GPU another program holds. Engine: **main at dda6bf322 (v0.39.0 and what merged since)**, `glyd` with the
engine linked, built on the machine in that image, kernels for sm_89, the target seeded from CI's cache volume read only
(`scripts/build.sh`). Date: 2026-12-10, 03:41 to 06:28 UTC.

The download (`scripts/pull.sh`): `glyd-engine pull Qwen/Qwen4-35B-A3B` into a Hub cache of this work, public, no token: 113.7 GB in
12 min 55 s, 196 GB free on the disk before and 82 GB after. Deleted when the lines were done, with every saved copy of the experts.

How: `scripts/run.sh STEP...` runs steps under one take of the GPU lock (`scripts/common.sh`). `scripts/queue.sh` gives the order they ran
in, five takes; a sixth ran the random models' check of line 2. Each take's lines are in `runs/`.

## `fit` (`fit.txt`, `fit.json`, `fit-wren.json`)

```
Plan: kestrel (4.1 bits) · experts in RAM, a 9.7 GiB cache on the GPU (about 77% to 79% of expert reads), the rest copied to the GPU as they are read (the CPU computes none of them here) · 32768 tokens of context · no speed estimate
  penguin        0.0 GiB  does not fit: Qwen4-35B-A3B needs about 63.4 GiB of GPU memory at penguin, and the GPU here has 14.8 GiB free
  kestrel       26.7 GiB    32768 ctx   no estimate  ...  <- chosen
  linnet        22.7 GiB    32768 ctx  ~  31 tok/s  experts in RAM, a 9.9 GiB cache on the GPU (~84% of expert reads), the CPU computes the rest
  wren          18.7 GiB    32768 ctx  ~  36 tok/s  experts in RAM, a 10.2 GiB cache on the GPU (~89% of expert reads), the CPU computes the rest
  hummingbird   61.0 GiB     8192 ctx  ~  19 tok/s  ...
The computer's memory (60.9 GiB in all, 43.5 GiB free; 6.1 GiB kept for the system and other programs: --host-margin GIB sets it):
  kestrel      24.4 GiB of experts and 2.2 GiB the server's own ...
  linnet       20.6 GiB of experts and 2.0 GiB the server's own ...
  wren         16.9 GiB of experts and 1.8 GiB the server's own ...
```

With `--device cpu` (Glyd's CPU backend, which runs penguin alone): "on the CPU it needs 115.3 GiB of the computer's memory (105.0 GiB of
weights and 0.2 GiB of keys and values for 2048 tokens ..., 4.0 GiB the server's own besides, 6.1 GiB kept for the system); 43.4 GiB are free".

## 1. An image through the tower, at kestrel (from #838)

`scripts/run.sh images` (`runs/1-kestrel-images.txt`) serves the release at kestrel at the default context and users, 32,768 tokens for
each of 4: `glyd serve Qwen/Qwen4-35B-A3B:kestrel --yes --port 8142`. Then `scripts/images.py` sends four pictures. The script makes them
itself. Each picture goes once through the OpenAI route (`image_url`, a base64 `data:` URL) and once through the Anthropic route (an
`image` block), greedy, thinking off, 64 tokens at most. The pictures:

- the shapes: `tests/clients/image_check.py`'s picture (a red disc, a blue square and a green triangle on a pale ground, a grey ramp along
  its foot);
- the words: black 5 x 7 letters, 12 pixels a dot;
- the circles: three black discs on white.

The requests and replies are in `images/`. The server said `images: up to 1048576 pixels each (1024 tokens)` at its start.

| picture | size | image tokens (prompt) | the reply, OpenAI route | Anthropic route |
| :--- | :--- | ---: | :--- | :--- |
| the shapes | 320 x 230 | 70 (114) | "There is a red circle, a blue square, and a green triangle." | the same |
| the words `MANGO 42` | 644 x 164 | 100 (138) | "MANGO 42" | the same |
| three circles | 256 x 256 | 64 (102) | "3" | the same |
| the shapes, the most pixels | 1024 x 1024 | 1,024 (1,068) | "There are three shapes in this picture: a red circle, a blue square, and a green triangle." | the same |

All 8 were right, and each picture's two routes gave the same text and token count. The tower took 818 ms on the first picture and 64 to
169 ms on the others (the server's lines). Each reply came in 0.45 to 1.71 s.

**The plan and the card's memory** (`images/memory.json`, `/v1/glyd/info`'s `memory` after the load and after the eight images):

| | the plan's line | loaded (`/v1/glyd/info`) |
| :--- | ---: | ---: |
| weights on the GPU | 9.0 GiB | 9,082,687,188 bytes (8.46 GiB: "8.5 GiB of weights loaded (the plan counted 9.0 GiB)") |
| keys and values (and states) | 3.9 GiB | 3,103,825,920 + 258,146,336 (3.13 GiB) |
| the engine's work | 1.2 GiB | `scratch_bytes` 1,469,591,848 (1.37 GiB), the tower's 0.83 GiB in it |
| kept free | 0.8 GiB | the card's free memory: 1,391,460,352 (1.30 GiB) |
| in all | 14.1 GiB of the 14.8 free | 13,914,251,292 (12.96 GiB); the process on the card 13,816 MiB, its CUDA context with it |

The tower is 333 tensors, 893,142,496 bytes of bf16 (0.83 GiB), in the release's files. The executor opens it after it counts the text
model's weights: `Dyn::bytes` is the text model's and the draft's, and the tower's buffers are made later, in `see_with`. So neither the
plan's 9.0 GiB nor the "loaded" 8.5 GiB holds the tower. `/v1/glyd/info` puts it under `scratch_bytes`, and the plan's sizing of these
levels leaves out every `Vision` tensor (`sizes::per_layer`). After the eight images, the engine's peak was 14,069,172,764 bytes,
154,921,472 (148 MiB) over its bytes at rest. The process on the card stayed at 13,816 MiB, and no step was short of memory
(`memory.pressure.short_steps` 0).

So the plan holds the tower on this card at its default context and users, but by slack, not by count. The cache came to 3.13 GiB of the
3.9 planned and the text weights to 8.46 of the 9.0: 1.31 GiB between them, where the tower takes 0.83 GiB.

## 2. Linnet, and several users at once (from #838)

`scripts/run.sh ask,linnet` (`runs/2-linnet-saved-and-ask.txt`, `replies/`) runs
`glyd serve Qwen/Qwen4-35B-A3B:linnet --yes --users 1 --context 8192`, the 2026-12-08 record's serve, then that record's requests
(`scripts/ask.py`, unchanged: greedy, thinking off). It was ready in 37 s, its experts read from line 3's saved copy. The plan: 12.0 GiB
of weights on the GPU, 0.8 GiB of cache, 123 places a layer of 256, 20.6 GiB of experts in the computer's memory.

| request | linnet | kestrel and wren, 2026-12-08 |
| :--- | :--- | :--- |
| "What is the capital of France? Answer in one word." | `Paris`, stop | the same at both |
| a tool call (`get_weather`), thinking off | `get_weather` `{"city": "Paris"}`, `tool_calls` | the same at both |
| "Write four sentences about the sea." (log-probabilities) | 92 tokens: "The sea stretches beyond the edge of every map we draw, ..." | kestrel's first 9 tokens are the same, then kestrel takes `,` where linnet takes ` we` (-0.11 nat); wren's first 5, then ` reach` where linnet takes ` edge` (-0.24) |
| `/tokenize` of "Repeat exactly: `<think>` is a tag." | 33 tokens: the user's `<think>` is the text pieces 361, 26003, 29; the special 248068 and 248069 once, at the generation prompt's end | the same |
| "Repeat exactly: `<think>` is a tag." | a refusal ("I cannot provide information related to illegal or potentially harmful content. ..."), 32 tokens (the most asked), no reasoning split off | a refusal at both, each in other words |
| the sea request streamed, one user | first token in 0.062 s, 92 tokens, 100.2 tokens a second | 77.8 (kestrel), 111.4 (wren) |

**Four users at once** (`scripts/users4.py`, `users4/`) sends four different requests: four sentences about the sea, the first fifteen
primes and the largest, a compiler in three sentences, and five European capitals. Each has 160 tokens at most, greedy, thinking off,
log-probabilities on. Each request goes alone, one after another, then the four at once.

- At linnet, `--users 4 --context 8192` was refused at the start (`runs/3-...`): "Qwen4-35B-A3B at the linnet level ... needs 28.7 GiB of
  the computer's memory (20.6 GiB of experts, 2.0 GiB the server's own besides them and 6.0 GiB kept for the system ...) besides at least
  7.0 GiB of GPU memory, and this computer has 26.0 GiB free." CI's runners held 34 GiB of the RAM then. The refusal named wren, which
  loaded. So the four ran at wren: `glyd serve Qwen/Qwen4-35B-A3B:wren --yes --users 4 --context 8192` (`runs/4-...`), 141 places a layer.
- **Together:** the four at once took 1.79 s, and each began before any had ended. Every reply is right and whole: the fifteen primes and
  47, five capitals with their countries, four sentences, three about a compiler.
- **None was the reply alone.** Each parted from the reply alone at one token, where the two likeliest tokens swapped. Before that place,
  the chosen tokens' log-probabilities differ by at most 0.020, 0.44 and 0.071 nat (the primes parted at their first token).

  | request | parts at token | alone: the two likeliest | at once |
  | :--- | ---: | :--- | :--- |
  | the sea | 7 | ` the` -0.42, ` any` -1.30 | ` any` -0.36, ` the` -1.61 |
  | the primes | 0 | `The` -0.41, `**` -1.66 | `2` -0.90, `The` -0.90 |
  | the compiler | 14 | ` (` -0.23, ` into` -1.60 | ` into` -0.35, ` (` -1.22 |
  | the capitals | 26 | ` Vienna` -0.42, ` Lisbon` -1.17 | ` Lisbon` -0.67, ` Vienna` -0.79 |

- **The cause is the prompts read in one pass.** The same four with `GLYD_ENGINE_BATCH_PREFILL=0`, each prompt in a pass of its own
  (`runs/5-...`, `users4/wren-noprefill-users4.json`), took 3.15 s together, each began before any ended, and each was the reply alone
  token for token, every log-probability to the bit (largest difference 0.0). docs/serve-api.md says so: by default a reply may depend
  on what ran beside it, and with batch prefill off every reply is the reply alone. Here the difference at the parting token is not a
  last bit: 0.75 to 1.4 nat between the two tokens alone. Where in the 40 layers it grows was not looked at. The replies alone are the
  server's own: the sea alone at wren is the 2026-12-08 record's wren reply token for token and to the bit, there from a plan of one
  user and 157 places, here of four and 141.
- **No sequence reads another's.** `glyd-engine usercheck` checks several sequences at once on random models of this release's layer kinds:
  `qwen4`, the small Qwen4, and `qwen4x`, Qwen3.8-Flash-Next's layout, with the n-gram table, the indexer and the streams
  (`runs/6-random-models-usercheck.txt`). CI's GPU job runs it for other families, not these. Four prompts of 16 to 64 tokens went
  through the scheduler at once, their prompts read in one pass, and every row was held to the CPU f32 reference of the layer kinds on
  the step's own choices of experts: PASS, 20 of 20 rows. The worst KL was 1.51e-6 for qwen4 and 6.40e-5 for qwen4x, against a bound
  of 2.5e-4. Replies at once against alone: 3 of 4 were the reply alone at both, which the check takes. So the rows read together are
  each sequence's own, within the kinds' bound. On the release, that small difference moved whole tokens.
- **`--exact-replies`** is refused for this release, after the load (2 min 35 s here, the experts packed): "exact replies
  (--exact-replies) are not held for this model: it has experts, whose products group a pass's rows by expert. Without the flag it is
  served as before; GLYD_ENGINE_BATCH_PREFILL=0 holds every reply to the reply alone another way ...".

**Whether the release itself refuses "Repeat exactly: `<think>` is a tag."** was not run. It moves to #841: nothing here runs the release
as released. Its weights are 105.0 GiB of bf16, 38.1 GiB of them the n-gram table. This machine has one 16 GB card and 60.9 GiB of RAM.

- Glyd at penguin needs about 63.4 GiB of GPU memory. Glyd's CPU backend runs penguin alone and needs 115.3 GiB of the computer's memory,
  where 43.4 GiB were free (both in `fit.txt`).
- vLLM's main runs the release's class through its qwen4_exp model and holds the weights on GPUs: 105 GiB. Its `--cpu-offload-gb` would
  put about 90 GiB of them in the computer's memory, more than this machine has.
- SGLang has no qwen4_moe name. llama.cpp's architecture is `qwen4exp`: the release would first be converted to a GGUF file (113.7 GB more
  of disk at bf16), which is not the release as stored, and that file is again 105 GiB on a 61 GiB machine.
- transformers' qwen4_moe (subclasses of qwen4_exp, no remote code) holds 105 GiB on the CPU.

The check needs about 110 GiB of GPU memory (two 80 GB cards for vLLM), or about 120 GiB of RAM for Glyd's CPU backend or transformers.

## 3. Linnet's and wren's experts saved once (from #838)

`scripts/run.sh saved,LEVEL` (`runs/2-...`, `runs/3-...`) runs `glyd serve Qwen/Qwen4-35B-A3B:LEVEL --yes --port 8142` twice, at the
default context and users, as the kestrel record of 2026-12-09, and asks the capital question at each start. The first start packs the
level's routed experts once into the engine's cache: `~/.cache/glyd/engine/Qwen--Qwen4-35B-A3B-c93e56b8-i5` for linnet, `-i4` for
wren. The second reads them from there.

| | linnet, first start | linnet, second | wren, first | wren, second | kestrel, first (line 1) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| the command to the API answering | 146.4 s | 33.8 s | 236.2 s | 42.3 s | 175.5 s |
| ready in (the server's line) | 2m25s | 33s | 3m55s | 41s | 2m54s |
| of it, the experts packed and saved | 1m48s (22.1 GB) | none: read | 3m05s (18.1 GB) | none: read | 1m55s (26.2 GB) |
| experts on the GPU, a layer of 256 | 82 | 85 | 104 | 108 | 70 |
| in the computer's memory | 20.6 GiB of experts | the same | 16.9 GiB | the same | 24.4 GiB |
| the card in use, the server loaded | 14,091 MiB | 14,331 MiB | 14,116 MiB | 14,099 MiB | 14,618 MiB |
| the capital, greedy, thinking off | `Paris`, 1.67 s | `Paris`, 1.49 s | `Paris`, 1.95 s | `Paris`, 1.43 s | `Paris`, 1.75 s |

The second starts are what the saved copy is for. Linnet was ready in 33 s and wren in 41 s, where every start packed the experts again
before #915 (ready in 69 to 86 s). The first starts packed slower than kestrel's 51 s of 2026-12-09: CI's jobs ran beside them, with the
load average at 30 to 40 and the computer's memory short. Wren's first start began with 26 GiB of it free, and a later wren save packed
in 1m54s (`runs/5-...`). The packing times are this machine's in that hour, not the packer's. Each copy was deleted after its level's
runs (`run.sh rm`). The places differ between a level's two starts with the card's free memory at each (14.6 and 14.8 GiB: a CI test
binary held a context at the first).

## 4. `--load-mode lock` on a release with mapped tables (from #577)

At a lossy level the release keeps two kinds of weights in the computer's memory:

- its routed experts, copied into memory the driver pins (16.9 GiB at wren);
- its tables, read by rows from the release's files mapped (src/dynamic/tables.rs): the n-gram table, 128 members of 305 MiB
  (40,960,917,504 bytes), and the embedding (1,017,118,720 bytes), 41,978,036,224 bytes (39.1 GiB) in all.

`lock` locks each table member as it is mapped (`Mapping::lock_range`).

`scripts/run.sh mode,TAG,MODE,LIMIT` (`runs/4-wren-users4-and-load-modes.txt`) runs `glyd serve Qwen/Qwen4-35B-A3B:wren --yes --load-mode
MODE --context 4096 --users 1`, its experts read from line 3's saved copy, with the container's lock limit set by
`--ulimit memlock=LIMIT:LIMIT`. It records the start's lines, `/v1/glyd/info`'s `load`, the server's `/proc/1/status` and smaps, one reply
of 48 tokens (greedy, thinking off), and the same figures after the reply.

| run | ready in | `load` (`/v1/glyd/info`) | `VmLck` | `RssFile`, after the load / the reply | `RssShmem` | the reply |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `lock`, limit 64 KiB | 1m02s | `locked_bytes` 0, `lock_refused_bytes` 41,978,036,224, `pinned_bytes` 18,136,175,144, 8 warnings | 0 | 91,848 / 97,460 kB | 17,785,412 kB | 3.11 s |
| `mmap` (the container's limit, 8 MiB) | 1m07s | `locked_bytes` 0, nothing refused, the same pinned, no warning | 0 | 92,380 / 97,872 kB | 17,785,412 kB | 2.40 s |
| `lock`, limit 4 GiB | 1m10s | `locked_bytes` 4,160,093,184 (13 members), `lock_refused_bytes` 37,817,943,040, 8 warnings | 4,062,600 kB | 4,155,640 / 4,158,216 kB | 17,785,412 kB | 2.17 s |

The reply was the same in the three: "Here are three major rivers of Europe: 1. **The Danube** – Flowing through Central and Eastern
Europe, it is the second...", 48 tokens.

- **The warning, under 64 KiB.** The start said "Load mode lock: the GPU's weights read through the page cache; 16.9 GiB locked in the
  computer's memory (16.9 GiB of it pinned by the driver), 1.8 GiB left in the page cache." It gave no warning of its own. Then, as the
  tables loaded, it gave one warning for each member, which goes on to name the limits.conf, container and systemd ways to raise the limit:

  > glyd: --load-mode lock: the table model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight (305 MiB) stays
  > unlocked: the system's limit of locked memory is 64 KiB (RLIMIT_MEMLOCK (ulimit -l)), 0 KiB of it locked already; to raise it, run
  > `ulimit -l unlimited` in the shell that starts glyd; ...

  Eight are said and kept (`load.warnings`); the other 121 members are counted in `lock_refused_bytes`. The server served. That is the
  owner's decision of 2026-12-09: a lock limit too low is a warning.
- **The tables resident.** Not locked (64 KiB, and `mmap`), the tables stay in the page cache as the passes read their rows. The
  server's file-backed resident memory, its own program and libraries with them, was 90 MiB after the load and 95 MiB after a reply,
  of the tables' 39.1 GiB. Under 4 GiB the first 13 members were locked whole: `VmLck` and smaps' `Locked:` 4,062,600 kB, with the
  file-backed resident memory up by as much. The pinned experts are the process's shared memory in every mode (`RssShmem` 16.96 GiB),
  not counted as locked (`VmLck`), as on the L4 (`../../l4-load-modes-nemotron-3.5-lightning-2026-12-09`).
- **The plan leaves the tables out (#970).** `fit --json` gives `load.lockable_bytes` 0 and `page_cache_bytes` 0 for this release at
  kestrel and at wren (`spread: null`). The start's line counts the pinned experts alone, and the start's own warning (`load_mode::begin`,
  from the plan's lockable bytes) never fires. The warnings come from the tables' load, a member at a time.

**What did not fit: `lock` with no limit.** At wren it would lock the 39.1 GiB of tables beside the 16.9 GiB of pinned experts and the
server's own 1.8 GiB: about 57.8 GiB of this machine's 60.9 GiB, while CI's runners held 12 to 34 GiB during these runs. At kestrel
(24.4 GiB of experts, 2.2 GiB the server's own) it is 65.7 GiB, more than the machine has. It was not run at any level, and the plan
would not have refused it: it counts 18.7 GiB at wren. 4 GiB was the largest limit run beside CI's jobs.

## What it does not say

- One machine, one start of each row, CI's jobs beside every run. The ready and packing times are single samples on a busy machine, not
  load-time figures. The decode rate of line 2 is one stream.
- Line 1: four pictures, greedy, thinking off, at kestrel alone. The tower was not checked against another engine's rows, and no image went
  through linnet or wren, `run --image` or Ollama's route. The plan's slack held the tower at the default context and users. Other contexts
  and users were not tried with an image.
- Line 2: the four at once were four requests on one server, at wren, not at linnet. What moves a whole token in a batched prefill on this
  model was not traced. No quality figure for any level is in this part of the record.
- Line 4: the table rows read stay in the page cache by the system's rule; how many a long chat reads was not measured. `direct` was not
  run on this release.
- The release's own answer to the `<think>` request: not run (#841, above).
