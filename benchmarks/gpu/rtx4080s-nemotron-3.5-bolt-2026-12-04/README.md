# Nemotron 3.5 Bolt (74B, 9.6B a token) loaded from its release for the first time, RTX 4080 SUPER (2026-12-04)

`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` is the first release of the layout in which every layer of experts has its own count and width: 88
layers (40 mamba, 40 of experts, 8 attention), the layers of experts with 240, 304, 368, 432 or 496 experts of width 1,536 to 2,560, nine a token.
Until this record that layout had run only as a small random model. Here the release is downloaded to a 16 GB card's machine, planned, packed,
loaded and served, and what happened is written down as found. Nothing in the engine was changed.

**Result. The release as downloaded does not pack: `prepare` and `serve` stop after five seconds with `config.json: no num_hidden_layers`, at every
level, although `fit` on the same files plans every level and says kestrel, linnet and wren load. With that one key added to a copy of the release's
`config.json` (and no other change) the release packs at wren, linnet and kestrel in 2.3 to 4.9 minutes, and wren and linnet load in 51 and 87
seconds and serve: the eight prompts at 21 to 40 tokens a second, two runs the same token for token and log-probability for log-probability, chats
ended by the template's end token. Kestrel was packed and not loaded (it needs 56.1 GiB of this machine's 61 GiB free); penguin does not fit. The
output is held to nothing outside Glyd: no reference engine on this machine can load the release, the layer check cannot run on it, and the lossy
levels' quality is not measured.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D (32 threads), 60.9 GiB of RAM (63,906,604 kB) and
8 GiB of swap, Ubuntu 26.04.1, kernel 7.0.0-44, Docker 29.1.3. Date: 2026-12-04, 18:01 to 19:01 UTC. The machine is shared: CI's runners and another
session's containers ran during parts of it; every run took the lock the GPU's users share and released it after, and a sampler wrote the host's
memory, the swap, the GPU's memory, the load and the other containers every five seconds (`scripts/watch.sh`; `mem.tsv` is a line a run).

Glyd: v0.36.0 (8bb4ed0e0), built on the machine in the GPU job's image (`scripts/build.sh`: `cargo build --release --locked --offline -p
glyd-engine`, `GLYD_ENGINE_ARCHS=89`, no LTO; sha256 of the binary 9bb3386603516bba...).

## The download

`glyd-engine pull nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` (`scripts/pull.sh`, `pull.log`), no token: 149,794,606,935 bytes (71 files of the
repository's 91; the Hub's API lists 149,795,738,013 bytes for all 91; revision e09a4ced) in 1,092 seconds, 137 MB/s. The repository is public and
not gated. No pack of this release is under `glyd/` on the Hub (only the Lightning release's kestrel and wren packs are).

Disk: 270 GiB free before; 130 GiB with the release; the least seen 67 GiB (the release and kestrel's pack; other users of the machine wrote to
the disk meanwhile); 270 GiB after everything of this record was deleted. One pack was on the disk at a time.

## What `fit` says on this machine

`scripts/fit.sh`; `fit.txt` (the defaults, 32,768 tokens, no container limit, 56.7 to 56.9 GiB of memory free, nothing else running),
`fit-ctx4096.txt` (the serving flags), `fit-limit56g.txt` (in a container limited to 56 GiB, another container on the GPU).

| level | weights | on the GPU | places a layer (of 496) | in the computer's memory | speed predicted | says |
|---|---:|---:|---:|---:|---|---|
| penguin | 99.7 GiB | | | | | does not fit: `needs about 99.7 GiB of GPU memory at penguin, and the 1 GPU here have 15.0 GiB free` |
| kestrel | 56.4 GiB | 12.6 GiB | 44 | 50.1 GiB | ~51 tokens/s (46-57) | chosen for the bare name; loads |
| linnet | 47.7 GiB | 12.5 GiB | 59 | 42.4 GiB | ~55 tokens/s (50-61) | loads (the step to experts in memory `asks first`) |
| wren | 41.0 GiB | 12.6 GiB | 64 | 34.7 GiB | ~60 tokens/s (54-66) | loads (the step `asks first`) |
| hummingbird | | | | | | does not fit: `mixture-of-experts layers that are not all alike ... at the hummingbird level` |

With `--users 1 --ctx 4096 --no-draft` the places are 41, 56 and 59 and the GPU's weights 12.1 GiB at each level. Every lossy line says
`experts in RAM, a ... cache on the GPU (~56% to ~62% of expert reads), the CPU computes the rest`. Kestrel fits by 0.7 GiB: it needs 56.1 GiB of
memory free (its 50.1 and the 6 GiB the planner keeps) and 56.8 were. In the container limited to 56 GiB the same command says `does not fit: ...
with its experts in the computer's memory it needs 56.1 GiB of the computer's memory besides at least 11.7 GiB of GPU memory, and this computer has
54.8 GiB free`.

## The release as downloaded: it does not pack

`scripts/run.sh` (a container of the GPU job's image, limited to 50 GiB of memory; `HF_HUB_OFFLINE=1`).

| command | file | what it said | exit |
|---|---|---|---:|
| `prepare M:wren` | `prepare-wren-no-yes.txt` | `does not load at the wren level as asked on this machine; it loads at wren with the steps above, which need your word.` | 3 |
| `prepare M:wren --yes` | not kept (the later pack wrote over it); the next row's file has the same words | `packing nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 stopped: .../config.json: config.json: no num_hidden_layers.` | 3 |
| `serve M:wren --users 1 --ctx 4096 --no-draft --yes` | `serve-wren-as-released.txt` | the same `no num_hidden_layers`, after `Packing ... for this GPU (i4), once` | 3 |
| `serve M:linnet ... --yes` | `serve-linnet-as-released.txt` | planned down to wren (46 GiB of memory were available at that second: two other containers ran), then the same | 3 |
| `serve M:kestrel ... --yes` | `serve-kestrel-as-released.txt` | planned down to wren, then the same | 3 |
| `serve M:penguin ... --yes` | `serve-penguin-as-released.txt` | planned down to linnet (49 GiB available), then the same after `Packing ... (i5)` | 3 |
| `serve M:wren ...` (no `--yes`) | `serve-wren-as-released-no-yes.txt` | `does not load at the wren level as asked ...; it loads at wren with the steps above, which need your word.` | 3 |

The release's `config.json` holds the language model under `llm_config` with `block_configs` and `layers_block_type` (88 entries each) and no
`num_hidden_layers`; the packer reads that key (`glyd-engine/src/pack.rs`, `planned`). The small random model of this layout that the GPU job makes
(`nhrandom --puzzle`) writes `"num_hidden_layers": 6` in its config, so the packer's need of the key was never met by a config without it.

## With `num_hidden_layers` added to a copy of the config

`scripts/patch_config.sh`: a second Hub cache whose snapshot links every file of the release and holds a `config.json` with
`llm_config.num_hidden_layers = 88`; nothing else differs (the script prints the difference: that one line). Packs were made from it. With a pack
made, the release as downloaded (its own config) loads and serves too (`serve-wren-as-released-pack-present.txt`: ready in 47 s): only the packer
needs the key.

### Packing

`prepare M:LEVEL --yes` (`scripts/run.sh`; `pack-LEVEL.txt`, `pack-LEVEL.mem.tsv`).

| level | time | pack on the disk | process's peak memory | other containers meanwhile | then |
|---|---:|---:|---:|---|---|
| wren | 4m56s | 44,034,221,593 bytes (41.0 GiB) | 11.6 GiB | a CI container, another session's build (load up to 38) | exit 0 |
| linnet | 3m21s | 51,322,332,123 bytes (47.8 GiB) | 13.0 GiB | a CI container | refused, exit 3 (below) |
| kestrel | 2m20s | 60,570,244,740 bytes (56.4 GiB) | 13.3 GiB | none | refused, exit 3 (below) |

After packing, `prepare` plans again and, in these containers, refused what it had said before packing that it loads: linnet (container limit 50
GiB) `with its experts in the computer's memory it needs 48.4 GiB of the computer's memory besides at least 10.0 GiB of GPU memory, and this
computer has 43.4 GiB free`; kestrel (limit 58 GiB) `needs 56.1 GiB ..., and this computer has 50.9 GiB free`. The memory counted free is the
container's limit less what the process itself still holds after packing. The pack is complete either way and the next command uses it.

### Loading and serving

`serve M:LEVEL --users 1 --ctx 4096 --no-draft --yes` (`scripts/session.sh`; `run-LEVEL.log`, `serve-LEVEL.log`, `LEVEL.mem.tsv`). Container limit
50 GiB for wren, 56 GiB for linnet.

| | wren | linnet |
|---|---:|---:|
| ready, as the server says / as the client saw | 51 s / 52.8 s (the pack just written, in the page cache) | 1m27s / 89.0 s (the pack read from the disk) |
| places a layer on the GPU (of 496) | 54 | 56 |
| GPU: the plan's weights + keys and values + work | 11.6 + 0.8 + 1.2 = 13.6 GiB | 12.1 + 0.8 + 1.2 = 14.1 GiB |
| GPU: weights loaded, as the server says | 11.4 GiB | 11.9 GiB |
| GPU: `nvidia-smi` with the model loaded, less what was in use before | 14,576 − 818 = 13,758 MiB (13.4 GiB) | 14,889 − 305 = 14,584 MiB (14.2 GiB) |
| memory: the plan's experts | 34.7 GiB | 42.4 GiB |
| memory: the process's resident size / its peak | 36.3 / 37.1 GiB | 44.7 / 45.4 GiB |
| host's available memory, start → least | 46.1 → 4.9 GiB | 57.6 → 12.0 GiB |
| swap in use, change | +192 MiB | none |
| other containers during it | a CI container (load up to 22) | none (load up to 7) |

The GPU's 818 MiB before wren's load were 565 MiB after it: other processes held 260 to 513 MiB then, so the engine's own use at wren is 13.4 to
13.7 GiB. At linnet the engine holds 0.14 GiB more than the plan's three terms, inside the 0.8 GiB the plan keeps free. Both levels print `The
computer's memory holds the experts but not the 17.3 GiB` (linnet: `21.2 GiB`) `more that the CPU needs to compute the experts that are not on the
GPU: they are copied in as the router asks for them.`

The eight prompts of `../rtx4080s-real-models-vs-vllm-2026-12-03/prompts.jsonl` (four completions, four chats; sha256 c7ec9e6ea0a0dd48...),
greedy, 64 tokens, the five likeliest tokens' log-probabilities, streamed twice each (`scripts/time.sh`; `LEVEL.time.tsv`); the first run of
`c-short` is the first request the server took.

| prompt | run | prompt tokens | wren: first token s | wren: tokens/s | linnet: first token s | linnet: tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| c-short | 1 | 5 | 0.117 | 36.97 | 0.138 | 36.34 |
| c-short | 2 | 5 | 0.094 | 37.18 | 0.140 | 36.69 |
| c-code | 1 | 15 | 0.237 | 35.88 | 0.275 | 33.18 |
| c-code | 2 | 15 | 0.208 | 35.81 | 0.245 | 33.13 |
| c-list | 1 | 15 | 0.230 | 39.84 | 0.279 | 39.76 |
| c-list | 2 | 15 | 0.214 | 39.82 | 0.229 | 39.77 |
| c-long | 1 | 1,730 | 1.738 | 33.23 | 1.975 | 32.73 |
| c-long | 2 | 1,730 | 1.728 | 32.87 | 1.968 | 32.23 |
| chat-short | 1 | 32 | 0.431 | 36.59 | 0.515 | 35.55 |
| chat-short | 2 | 32 | 0.382 | 36.06 | 0.451 | 35.08 |
| chat-system | 1 | 33 | 0.442 | 34.37 | 0.522 | 32.66 |
| chat-system | 2 | 33 | 0.380 | 33.98 | 0.443 | 32.35 |
| chat-turns | 1 | 51 | 0.510 | 36.60 | 0.603 | 33.22 |
| chat-turns | 2 | 51 | 0.490 | 36.39 | 0.575 | 32.99 |
| chat-long | 1 | 1,732 | 1.012 | 23.61 | 1.007 | 20.80 |
| chat-long | 2 | 1,732 | 1.008 | 23.64 | 1.006 | 20.73 |

Wren's figures were taken with a CI container running; linnet's with none.

**Two runs.** The same requests asked twice more without streaming (`scripts/ask.sh`, runs a and b; `scripts/stats.sh`): at both levels the prompt
ids are the same on 8 of 8 prompts, the tokens made the same on 8 of 8, the likeliest token the same at every place (512 of 512 at wren, 509 of 509
at linnet, where `c-short` ended by itself after 61 tokens), and the log-probabilities equal to the bit (2,560 and 2,545 compared, every difference
0). `LEVEL.gen.jsonl` is run a with the log-probabilities to four places.

**The expert cache** (`/stats` before the first request, after the timed pass, after the two asking runs and after the chats: `LEVEL.stats0-3.json`;
summed over the 40 layers by `scripts/cache.sh`, `LEVEL.cache.tsv`). At the end of each session:

| | wren | linnet |
|---|---:|---:|
| places a layer | 54 | 56 |
| experts read | 1,026,656 | 999,527 |
| found on the GPU (hits) | 575,545 (56.1%) | 564,651 (56.5%) |
| copied in from memory | 451,111 | 434,876 |
| computed on the CPU (`host`, `host_pairs`) | 0 | 0 |
| skipped | 0 | 0 |
| copied | 1,110.5 GiB | 1,309.4 GiB |
| time copying / waiting / planning | 47.5 s / 76.1 s / 5.0 s | 55.3 s / 81.2 s / 4.6 s |
| scheduler: steps, decode / prompts | 2,254, 63.0 s / 22.2 s | 2,178, 63.7 s / 25.7 s |

A layer's share of hits is 29% to 75% at both levels (the first layers of experts the lowest). The counters before the first request are not zero
(1,320 calls, 21,173 experts read): the load runs the model once.

**Where a chat ends** (`scripts/chat.sh`, two questions left to end by themselves, up to 1,024 tokens; `LEVEL.chat.jsonl`): all four chats ended
with `finish_reason` `stop` and token 11 last, the release's `eos_token_id`, after 73 to 124 tokens, the reasoning apart from the answer (`391`;
three colours). In the 64-token runs the chats stop at the limit inside the reasoning.

**The text.** The eight answers at both levels read as text (`LEVEL.text.jsonl`): the completions continue their prompts sensibly (the capital, a
Fibonacci function, the next primes and their sum, the document's own prose), the chats reason about the question asked. That is a reading, not a
measurement.

## Kestrel and penguin

- **Kestrel** packs (above) and was not loaded. Its plan pins 50.1 GiB and needs 56.1 GiB of memory free; the machine has 60.9 GiB and had 56.8 to
  57.4 free with nothing else running, so it fits only while every CI runner is idle, and the load would leave about 4 GiB for everything else
  (linnet's process held 2.3 GiB more than its plan's experts). It was not run with no limit on this shared machine. In the 56 GiB container:
  `fit` as quoted above; `serve M:kestrel --users 1 --ctx 4096 --no-draft` (`serve-kestrel-no-yes.txt`): `does not load at the kestrel level as
  asked on this machine; it loads at linnet with the steps above, which need your word.` With `--yes` it takes the lower level (the table of the
  release as downloaded).
- **Penguin**: `fit` `needs about 99.7 GiB of GPU memory at penguin, and the 1 GPU here have 15.0 GiB free` (99.5 at 4,096 tokens), exit 3;
  `serve M:penguin --users 1 --ctx 4096 --no-draft` (`serve-penguin-no-yes.txt`): `does not load at the penguin level as asked on this machine;
  it loads at linnet with the steps above, which need your word.`

## The layer check and the developer tools

`scripts/tools_pack.sh`, `scripts/tools_release.sh`; `toy.txt` `4 12 4`, `ids.txt` 1 to 12, as the GPU job writes them.

| command | on | result |
|---|---|---|
| `kindcheck nemotron-puzzle --dir SNAPSHOT --ctx 1024 --chunk 800 --prompt 800 --steps 4` | the release | `FAIL nemotron-puzzle: cuMemAlloc: out of memory (2)` after 36 s (`kindcheck-release.txt`) |
| `nhtoy PACK IO --expert-cache auto` | wren's pack | runs: 61 places a layer, `prefill of 4 tokens 158.2 ms, 8 steps 36.95 ms each`, 4,090 experts read, 1,723 found (42.1%), 2,367 copied, the candidates check passes (`nhtoy-wren-cache.txt`) |
| `nhtoy SNAPSHOT IO --expert-cache auto` | the release (packed in memory at 4 bits) | plans 64 places, then `cuMemAlloc: out of memory (2)` after 142 s (`nhtoy-release-cache.txt`) |
| `nhtoy PACK IO` | wren's pack | `cuMemAlloc: out of memory (2)` (`nhtoy-wren.txt`) |
| `nhoffload PACK IO --slots 3,8,14` | wren's pack | `cuMemAlloc: out of memory (2)` in its first pass (`nhoffload-wren.txt`) |

`kindcheck` loads the whole model at the lossless level on the GPU and has no way to take a few layers: on this release that is 99.5 GiB, so it
cannot run on a 16 GB card. It would need either a GPU (or GPUs) with about 100 GiB free, or a way to check a range of layers at a time. `nhtoy` without the cache and `nhoffload` put every expert on the GPU for their reference pass
(41 GiB at wren) and stop the same way; none of the three says in words what it needed.

## Findings

1. **The release does not pack as downloaded.** `config.json: no num_hidden_layers` from `prepare` and `serve` at every lossy level, five seconds in,
   after `fit` on the same files said the level loads. The key is absent from the release's `llm_config` and present in the random model CI packs.
   With the key added to a copy of the config, packing, loading and serving worked at the two levels tried.
2. **Memory on this machine.** Wren's server held 36.3 GiB and linnet's 44.7 GiB (1.6 and 2.3 GiB over the experts the plan counts). With one CI
   container running, the host's available memory fell to 4.9 GiB during wren's session and 192 MiB went to swap. Linnet was planned down to wren at
   a moment when two other containers ran (46 GiB available, 48.4 needed) and loaded when the machine was idle. Kestrel is planned as loading on the
   idle machine with 0.7 GiB to spare, where the preset expected a refusal.
3. **`fit` against what ran.** Predicted ~60 and ~55 tokens a second (ranges 54-66 and 50-61); measured 23.6 to 39.8 at wren and 20.7 to 39.8 at
   linnet. `fit` says `the CPU computes the rest`; the server computed nothing on the CPU and copied every missed expert, for the reason it prints
   at load (memory for the experts, not for the CPU's half besides). `fit` gives ~61% of expert reads found on the GPU at these flags; 56% were.
4. **`prepare` packs, then refuses what it planned.** At linnet and kestrel, in a container with a memory limit, the plan before packing said the
   level loads and the plan after packing refused for memory, the process's own use after packing counted against it. Not tried without a limit.
5. **`--yes` takes another level than the one named.** `serve M:kestrel --yes` and `serve M:linnet --yes` began packing wren, and `serve M:penguin
   --yes` began packing linnet, as the ladder printed before says; which level depends on the memory free at that second. The kestrel ladder does
   not mark its step to experts in memory `asks first`; linnet's and wren's do.
6. **The developer tools on a real release** end in a bare `cuMemAlloc: out of memory (2)` wherever they need more than the card (the table above);
   `nhtoy` through the cache runs on a pack and runs out of GPU memory on the release's own files, where it planned 64 places against 61 (260 MiB more of the GPU was in use by other processes at the run on the pack).
7. Small: the server put 54 places a layer at wren where `fit` with the same flags gave 59 (0.5 GiB of the GPU was in use by other processes at
   the load); the weights loaded are 0.2 GiB under the plan's count at both levels; `pull.log`'s first line (`tr: misaligned ...`) is
   `scripts/pull.sh`'s own.

## What is not held to anything

- No output of this model is compared with a reference: vLLM 0.30.0 on this machine needs the whole model on the card or its host offload, and
  llama.cpp would need a GGUF of the release. The tokens are held only to a second run of the same server.
- The lossy levels' distance from the lossless level is not measured (`fit`: `not measured`), and the lossless level never ran here.
- The layer check did not run on the release's tensors: the 40 layers of experts of differing counts and widths are checked against the CPU
  reference on the small random model only.
- Kestrel was packed and not loaded. The default flags (32,768 tokens, four users) were planned by `fit` and not served.
- Every level was packed from the copy whose config has the added key.

## Files

- `fit.txt`, `fit-ctx4096.txt`, `fit-limit56g.txt`; `pull.log`.
- The release as downloaded: `prepare-wren-no-yes.txt`, `serve-LEVEL-as-released.txt`, `serve-wren-as-released-no-yes.txt`,
  `serve-wren-as-released-pack-present.txt` (and its `.mem.tsv`); `serve-kestrel-no-yes.txt`, `serve-penguin-no-yes.txt`.
- Packing: `pack-LEVEL.txt`, `pack-LEVEL.mem.tsv`.
- Serving (wren, linnet): `run-LEVEL.log`, `serve-LEVEL.log`, `LEVEL.mem.tsv`, `LEVEL.time.tsv`, `LEVEL.gen.jsonl`, `LEVEL.prompt-tokens.jsonl`,
  `LEVEL.text.jsonl`, `LEVEL.chat.jsonl`, `LEVEL.stats0.json` to `LEVEL.stats3.json`, `LEVEL.cache.tsv`.
- Tools: `kindcheck-release.txt`, `nhtoy-wren-cache.txt`, `nhtoy-wren.txt`, `nhoffload-wren.txt`, `nhtoy-release-cache.txt` (and their `.mem.tsv`).
- `mem.tsv`: a line for each sampled run (`scripts/mem.sh`).
- `scripts/`: `build.sh`, `pull.sh`, `fit.sh`, `patch_config.sh`, `run.sh`, `watch.sh`, `session.sh`, `time.sh`, `ask.sh`, `chat.sh`, `stats.sh`,
  `cache.sh`, `reduce.sh`, `mem.sh`, `tools_pack.sh`, `tools_release.sh` (shell and jq; `W` is the work directory, `$W/s` the scripts, `LOCK` the
  GPU's lock file). In the files, `$W` stands for the work directory.
