- Hunyuan's layout runs on the engine's executor: the latent attention with a sink a head and, on the sliding layers, its window of the last tokens,
  on four residual streams that do not mix, each block's output normed before the streams take it, and experts in a latent of their own projections. A
  small random model of the layout is a case of `kindcheck` and of the logits checks, held to the CPU reference; no GPU has run it yet.
- Hunyuan does not run from its release yet: its layers with the compressed indexer and its n-gram memory are refused by name, and the family is in no
  row of what `fit`, `run` and `serve` take.
