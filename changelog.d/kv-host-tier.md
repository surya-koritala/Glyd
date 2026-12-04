- The host tier of KV pages (#569): the KV blocks of a finished conversation that leave the GPU for another request are kept in the computer's
  memory by their names, in the form the GPU held them (bf16 pages as their bytes, lossless 12-bit pages with their escape chunks and raw slabs, a
  recurrent model's states where the block ends a boundary whose states are kept), and copied back bit for bit when the conversation comes back,
  where the copy costs less than running its tokens again. `--kv-host-memory GIB` (`GLYD_KV_HOST_MEMORY`, `kv_host_memory` in the config file)
  bounds it: 8 GiB by default, within what the computer has free after the experts' memory; 0 turns it off. Eviction is by bytes, a chain from
  its end back and the least recently used first, so a system prompt shared by several conversations stays longest; a block is found only in its
  `cache_salt` scope, and its bytes are read whole against the model (layout, lengths, name, the engine's fingerprint) before they are used.
- It is on for the families the description executor serves, and off, with the reason said, for a model in stages over GPUs and for an engine
  that keeps no finished sequence. A block that leaves the GPU for another request's tokens is copied beside the steps the engine runs, before the
  step that writes over it, and the blocks the next prompt would take are copied ahead beside decode steps. A copy back is priced at the bytes it
  moves and the rates this server's own copies have gone at (measured on a block when the tier is turned on, then on every copy), and is taken
  where that is under four fifths of running the tokens again; one that is declined costs nothing. A block copied back is not copied out again
  when it leaves.
- `/stats` says the tier's state (`kv_host`: on with its bytes, blocks, returns and evictions, `declined`, `owed`, `waited` and the rates of the
  copies, `out_bytes_per_s` and `back_bytes_per_s`; or off with why), `/metrics` has `glyd_kv_host_*`, and the cache's events say a block's true
  tier (`medium`: `gpu` or `cpu`). `glyd fit MODEL --kv-host-memory GIB` counts the tier in the computer's memory beside the plan's weights there
  (`fit --json`'s `kv_host`).
- `usage` counts the tokens of blocks copied back from the host as `prompt_tokens_details.cached_tokens` (`cache_read_input_tokens` on the
  Anthropic endpoint), as it counts those found on the GPU, for a request with a `cache_salt` or on a server started with
  `GLYD_ENGINE_CACHED_USAGE=1`; a request with neither is told no count (seen on the GPU below: 976 to 1,008 of a 1,000-token prefix, 3,936 to
  4,016 of a 4,000-token one).
- Checked on a GPU by `glyd-engine keepcheck CASE --kv-host` (random Gemma 4, Qwen3.5-layout, dense and Kimi-K3 models, bf16 and 12-bit pages, on
  24 blocks a group; a step of CI's GPU job): the conversation's blocks go to the host and come back, and its replies are those of a run that never
  lost a block, token for token.
- Measured on an RTX 4080 SUPER with gemma-4-12B at kestrel (`serve --users 2 --ctx 8192 --no-draft --kv-host-memory 8` against `0`, the same
  prompts; benchmarks/gpu/rtx4080s-kv-host-tier-after-fix-2026-12-03). First token of a conversation's second turn after its blocks left the GPU:
  0.146 s at a prefix of about 1,000 tokens (0.123 to 0.220), where running the prefix again takes 0.287 s, and 0.177 s at about 4,000 (0.171 to
  0.263), where running it again takes 1.155 s. First token of a new prompt, tier on against off on the same documents: +0.3 ms at 1,000 tokens
  (-0.8 to +3.0 ms, 20 conversations) and +0.1 ms at 4,000 (-7.4 to +6.2 ms). A turn that goes on from blocks still on the GPU: +0.2 ms and
  +1.1 ms. The tokens after the first: 0.02 to 0.1 ms a token later. A CI job's container ran during 13 of the record's 20 starts; the starts
  that pair the tier on with the tier off ran alone.
- Not measured: other models, levels and cards; 12-bit KV pages, which are copied as they are taken; models with recurrent states on a real
  checkpoint; replies longer than 16 tokens. Not fixed: the first copy back of a server start is slower than the later ones (0.20 s and 0.24 s
  against 0.14 s and 0.18 s), its displaced blocks going to memory the system has not given yet. A first pass that takes blocks whose copy is
  still owed waits for those it writes, a pass's blocks of each layer group at most; none did in the measured run. Preemption by swap using the
  same store is still to come.
