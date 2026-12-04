- Cosmos3-Nano's release (`cosmos3_omni`) runs as its text model alone, a family of the described layers: Qwen3-VL's layers (queries and keys
  normed a head, the gated MLP, M-RoPE turned as a text's one position) in the release's unified checkpoint, its attention's products and norms
  under diffusers' names, at penguin, kestrel, linnet and wren. The vision encoder and the diffusion generator's tensors are left by name, and an
  image is refused, as for any model with no tower loaded.
- A small random model of the layout in the release's folders is a case of the logits checks (`cosmos-nano`) and of kindcheck. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
