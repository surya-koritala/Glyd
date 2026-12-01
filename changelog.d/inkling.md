- Inkling (`inkling_mm_model`: Inkling and Inkling-Small) is described from its config: every sixth layer attends over the whole context and the
  others over a window, with heads of their own; no rotary, but relative-position logits (each token's own product mixes a learned bank of biases by
  distance), queries and keys normed a head, and on the full layers a temperature that grows with the log of the position. The keys, the values and
  the attention's output each pass a short convolution with its residual, and so does each feed-forward's output (four states a sequence, a layer).
  The first layers' MLP is dense times a learned scalar; the others are experts chosen by sigmoid scores and a choice bias, beside shared experts the
  router weighs among them, times a learned scalar. Its gate and up are stored with their rows interleaved. The embedding is normed by its weight,
  and the head divides the final state by the width's multiplier. Its towers and draft layers are not read.
- `glyd fit` and `run` refuse it by the first part the executor does not run yet; the CPU reference computes every part.
