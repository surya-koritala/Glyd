- Hunyuan's layout runs on the engine's executor: the latent attention with a sink a head, over the tokens its compressed indexer picks (each closed
  group of tokens one key, the best groups and the query's own) or, on the sliding layers, in a window of the last tokens; four residual streams that
  do not mix, each block's output normed before the streams take it; experts in a latent of their own projections. A small random model of the layout
  is a case of `kindcheck` and of the logits checks, held to the CPU reference; no GPU has run it yet.
- Hunyuan does not run from its release yet: its n-gram memory is refused by name, and the family is in no row of what `fit`, `run` and `serve` take.
