- Inkling (`inkling_mm_model`: Inkling and Inkling-Small) is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel,
  linnet and wren, on one GPU with every expert on it. Every sixth layer attends over the whole context and the others over a window, with heads of their own; no rotary, but
  relative-position logits (each token's own product mixes a learned bank of biases by distance), queries and keys normed a head, and on the full
  layers a temperature that grows with the log of the position. The keys, the values and the attention's output each pass a short convolution with
  its residual, and so does each feed-forward's output (four states a sequence, a layer). The first layers' MLP is dense times a learned scalar; the
  others are experts chosen by sigmoid scores and a choice bias, beside shared experts the router weighs among them, times a learned scalar. Its gate
  and up are stored with their rows interleaved and put back as they are read. The embedding is normed by its weight, and the head divides the final
  state by the width's multiplier. Its towers and draft layers are not read.
- On the GPU, the relative bias and the temperature are added in the attention's warp kernels (such a layer takes no tensor-core prompt kernel, no
  library decode and no 12-bit pages); the convolutions are kernels of their own (`sc_res`, `sc_res_rows`), each in place over its sequence's
  state; the shared experts follow the routed ones in the experts' stacks, every token choosing them by a choice bias past any score.
- `glyd fit` sizes Inkling-Small from its header: penguin about 335.4 GiB on one GPU, and no preset machine has a GPU that holds it at any level,
  so no plan is made. The expert cache places none of its shared experts, so none of its experts is kept in the computer's memory. Its lossy
  levels are saves of the experts a pack an expert (the entry on stacked experts).
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference), of `levelcheck` and of `kindcheck`. On a GPU its small model passes them (CI's GPU job); no release of it has been loaded on a GPU.
