- Inkling (`inkling_mm_model`: Inkling and Inkling-Small) is a family of the described layers: `glyd fit` and `run` take it at penguin on the
  dynamic route. Every sixth layer attends over the whole context and the others over a window, with heads of their own; no rotary, but
  relative-position logits (each token's own product mixes a learned bank of biases by distance), queries and keys normed a head, and on the full
  layers a temperature that grows with the log of the position. The keys, the values and the attention's output each pass a short convolution with
  its residual, and so does each feed-forward's output (four states a sequence, a layer). The first layers' MLP is dense times a learned scalar; the
  others are experts chosen by sigmoid scores and a choice bias, beside shared experts the router weighs among them, times a learned scalar. Its gate
  and up are stored with their rows interleaved and put back as they are read. The embedding is normed by its weight, and the head divides the final
  state by the width's multiplier. Its towers and draft layers are not read.
- On the GPU, the relative bias and the temperature are added in the attention's warp kernels (such a layer takes no tensor-core prompt kernel, no
  library decode and no 12-bit pages); the convolutions are kernels of their own (`sc_res`, `sc_res_rows`), each in place over its sequence's
  state; the shared experts follow the routed ones in the experts' stacks, every token choosing them by a choice bias past any score.
- `glyd fit` sizes Inkling-Small from its header: penguin about 335.4 GiB on one GPU, which no preset machine has, so no plan is made. Its lossy
  levels are refused: the packer does not write its interleaved gate and up rows yet, and the expert cache places none of its shared experts.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`. No GPU has run it yet.
- Inkling 2 (`inkling2`: Inkling-2-Small; `inkling2_loop`: Inkling-2-Mini) is refused by name: beside Inkling's parts its layers hold queries and
  keys clipped to an L2 length, short convolutions whose taps are each token's own product, attention sinks and an output gate of the input's
  products, separate norms of the query, key and value inputs, residuals mixed by attention over blocks of layers, and (Mini) looped layers with a
  low-rank gate, which no layer kind holds yet.
