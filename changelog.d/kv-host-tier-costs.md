- The host tier of KV pages (`--kv-host-memory`, #569) no longer costs the requests it does not help. A block that leaves the GPU for another request's
  tokens is copied to the computer's memory beside the steps the engine runs, before the step that writes over it, not before the request that took it
  goes on; the blocks the next prompt would take are copied ahead beside decode steps. A copy back is priced at the bytes it moves and the rates this
  server's own copies have gone at (measured on a block when the tier is turned on, then on every copy), where it was priced at a constant of the link
  before its first copy, and is taken where that is under four fifths of running the tokens again; one that is declined costs nothing. The blocks handed
  to a copy back are the store's own, not copies of them, and a block copied back is not copied out again when it leaves.
- Measured on an RTX 4080 SUPER with gemma-4-12B at kestrel (`serve --users 2 --ctx 8192 --no-draft --kv-host-memory 8` against `0`, the same prompts
  before and after; benchmarks/gpu/rtx4080s-kv-host-tier-after-fix-2026-12-03). First token of a conversation's second turn after its blocks left the GPU:
  0.146 s at a prefix of about 1,000 tokens (0.123 to 0.220; it was 0.372 s with the tier on, where running the prefix again takes 0.287 s) and 0.177 s
  at about 4,000 (0.171 to 0.263; it was 0.487 s, 0.304 to 0.743; 1.155 s to run it again). First token of a new prompt, tier on against off on the same
  documents: +0.3 ms at 1,000 tokens (-0.8 to +3.0 ms, 20 conversations) and +0.1 ms at 4,000 (-7.4 to +6.2 ms), where a prompt that displaced blocks was
  80 ms and 340 ms later before. A turn that goes on from blocks still on the GPU: +0.2 ms and +1.1 ms. The tokens after the first: 0.02 to 0.1 ms a token later.
- `/stats` `kv_host` has `declined` (copies back not made for their price), `owed` (blocks taken whose copy to the host is still to be made), `waited`
  (blocks a step waited for the copy of before it wrote them) and the rates of the copies (`out_bytes_per_s`, `back_bytes_per_s`).
- `usage` counts the tokens of blocks copied back from the host as `prompt_tokens_details.cached_tokens` (`cache_read_input_tokens` on the Anthropic
  endpoint), as it counts those found on the GPU, for a request with a `cache_salt` or on a server started with `GLYD_ENGINE_CACHED_USAGE=1`; that
  rule is unchanged, and a request with neither is still told no count (seen on the same GPU: 976 to 1,008 of a 1,000-token prefix, 3,936 to 4,016 of a
  4,000-token one).
- Not measured: other models, levels and cards; 12-bit KV pages, which are copied as they are taken, as before; models with recurrent states on a real
  checkpoint; replies longer than 16 tokens. Not fixed: the first copy back of a server start is slower than the later ones (0.20 s and 0.24 s against
  0.14 s and 0.18 s), its displaced blocks going to memory the system has not given yet. A first pass that takes blocks whose copy is still owed waits
  for those it writes, a pass's blocks of each layer group at most; none did in the measured run.
