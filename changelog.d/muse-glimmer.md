- A Muse Glimmer release runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on one GPU, as a family of the described
  layers. Its text model is read: Gemma's four norms times one plus their weight, those after a part at an epsilon of their own, the embedding normed
  with no weight, the queries and keys normed with no weight and the queries scaled, each channel of the attention's output gated by a product of its
  own, windowed layers with the rotary and whole-context layers without, and the logits scaled, then soft-capped. Its vision tower is left by name.
- `glyd fit` sizes a Muse Glimmer release from its description, 55.7 GB of bf16: 38.5 GB at penguin, 24.4 GB at kestrel, 21.1 GB at linnet and
  17.8 GB at wren. It plans penguin on an A100 of 80 GB and linnet on an RTX 4090; an RTX 4080 SUPER holds no level.
- The engine's dense layer takes these forms as described, on the operations it has: a norm after each block at an epsilon of its own, every block's
  norms times one plus their weight beside a final norm times its weight, an embedding normed with no weight, and an output gate a channel. A small
  random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
