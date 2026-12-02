- North's text model runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one GPU, as a family of the described layers
  loaded by the dense loader. Its layers are Cohere's parallel blocks on LayerNorms with no bias, which the executor now norms with a LayerNorm of its own
  operation; its windowed layers turn by M-RoPE, the plain rotary at a text token's one position, and its full layers have no positions. It reads no
  images: its vision tower and the features it adds to the text's layers are not read, and a prompt with an image is refused by name. Its pooling setting,
  for embeddings, is not read.
- `glyd fit` sizes North-Micro-Vision-Instruct as the text model it runs, 3.89 GB of bf16 of the 4.97 GB its file holds: 2.63 GB at penguin, 1.59 GB at
  kestrel, 1.35 GB at linnet and 1.10 GB at wren. It plans penguin over 32,768 tokens on a laptop's RTX 4060, an RTX 4080 SUPER, an RTX 4090, an L4 and an
  H100.
- A small random model of the family is a case of the logits checks and of `kindcheck` (`north`), its fixture the CPU reference's. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
