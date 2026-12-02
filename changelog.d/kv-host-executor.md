- The host tier of KV pages is on for the families the description executor serves (#569): a finished conversation's named KV blocks that the GPU's pools
  take for other requests are copied to the computer's memory first, every layer group's copy of the block as the pools hold it (bf16 pages as their bytes,
  lossless 12-bit pages with their escape chunks and raw slabs, a recurrent model's states where the block ends a boundary whose states are kept), and a
  conversation that comes back has its start copied back, named as it was, where that costs less than running its tokens again (the idle conversations the
  engine keeps give up their blocks for the copies' room, the oldest first, as they do for a prompt's). A block's bytes are read whole
  against the model (layout, lengths, name, the engine's fingerprint) before they are used. `/stats` `kv_host` says `on` where `--kv-host-memory` was asked
  for, or why it is off (a model in stages over GPUs; an engine that keeps no finished sequence).
- `glyd fit MODEL --kv-host-memory GIB` counts the tier in the computer's memory beside the plan's weights there (`fit --json`'s `kv_host`).
- Checked on a GPU by `glyd-engine keepcheck CASE --kv-host` (random Gemma 4, Qwen3.5-layout, dense and Kimi-K3 models, bf16 and 12-bit pages, on 24 blocks
  a group): the conversation's blocks go to the host and come back, and its replies are those of a run that never lost a block, token for token. The time to
  the first token of a resumed conversation on an RTX 4080 SUPER, and preemption by swap using the same store, are still to come.
