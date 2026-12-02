- Cosmos3-Edge's text model runs: `glyd fit`, `run` and `serve` take `nvidia/Cosmos3-Edge` at penguin, kestrel, linnet and wren on one GPU, as a
  family of described layers loaded by the dense loader. Its MLP of two products and no gate, relu(x)^2 between them, runs on the experts' activation
  kernel's relu-squared mode, and its M-RoPE (base 1e8, sections 24, 20 and 20) runs as the plain rotary over the head, which is what it is at a text
  token's one position. It reads no images: its SigLIP-2 vision encoder is not read, and a prompt with an image is refused by name. Its diffusion
  generator, whose tensors its text model's shards hold beside it, is not read either.
- A checkpoint whose root index names shards in folders of the repo (Cosmos3-Edge's `transformer/` and `vision_encoder/`) is read by that index: the
  reader opens each shard in a folder inside the model's directory (a path with `..`, a root or a drive is refused, and so is a folder linked out of the
  directory); `glyd-engine intake`, `fit` and the other header readers follow the index into its folders by ranges; and a download takes only the
  shards that hold a tensor the model's description reads. For Cosmos3-Edge that is the two shards of `transformer/` (6.7 GB, the generator's 2.85 GB
  in them, since a shard is fetched whole); the vision encoder's shard (0.98 GB) and the VAE are not downloaded.
- `glyd fit` sizes Cosmos3-Edge as the text model it runs, 3.89 GB in bf16 of the 7.72 GB its index's shards hold: 2.63 GB at penguin, 1.59 GB at
  kestrel, 1.35 GB at linnet and 1.10 GB at wren. It plans penguin over 32,768 tokens on an RTX 4080 SUPER, an RTX 4090, an L4 and an H100.
- A small Cosmos3-Edge model in the release's layout (its shard in a folder, named by the root index) is a case of the logits checks and of
  `kindcheck` (`cosmos`), its fixture the CPU reference's. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
