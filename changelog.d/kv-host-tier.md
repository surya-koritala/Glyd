- The host tier of KV pages: the KV blocks of a finished conversation that leave the GPU for another request can be kept in the computer's memory by their
  names, in the form the GPU held them, and copied back bit for bit when the conversation comes back, where the copy costs less than running its tokens
  again. `--kv-host-memory GIB` (`GLYD_KV_HOST_MEMORY`, `kv_host_memory` in the config file) bounds it: 8 GiB by default, within what the computer has free
  after the experts' memory; 0 turns it off. Eviction is by bytes, a chain from its end back and the least recently used first, so a system prompt shared by
  several conversations stays longest; a block is found only in its `cache_salt` scope.
- `/stats` says the tier's state (`kv_host`: on with its bytes, blocks, returns and evictions, or off with why), `/metrics` has `glyd_kv_host_*`, and the
  cache's events say a block's true tier (`medium`: `gpu` or `cpu`).
- Not on a GPU yet: the description executor, which serves every family today, does not copy its blocks to the host, so the tier is off for it and says so;
  the scheduler's store, its bounds, its eviction and the copy back run on its own tests' model. The executor's copy, preemption by swap using the same store,
  and the time to the first token of a resumed conversation on an RTX 4080 SUPER are still to come.
