- Granite Vision's text model runs (`granite4_vision`: granite-vision-5.0-4b): it is the dense Granite layout under the release's names, so `glyd fit`, `run`
  and `serve` take it at penguin, kestrel, linnet and wren on one GPU, loaded by the dense loader, its logits divided by its `logits_scaling` as the
  release's own code divides them. What runs is the text model alone: the SigLIP vision tower, the image-newline vector and the window Q-Former
  projectors of the deepstack and spatial features are left by name, so it reads no images.
- `glyd fit` sizes it as its text model: 6.8 GB of its 8.0 GB of files, at penguin on every preset GPU (over 17,321 tokens on a laptop's RTX 4060).
- A small random model of it is a case of the logits checks (recorded on the CPU reference) and of `kindcheck` (`granite-vision`). On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
