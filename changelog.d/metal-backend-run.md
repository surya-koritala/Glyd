- On a Mac with Apple Silicon, `glyd run` and `glyd serve` run dense models on the Apple GPU through the new Metal backend (the
  engine's own kernels, compiled when it starts; nothing to install): Granite 4.2 3B decodes at about 12 to 17 tokens a second where
  the CPU backend gave 4 to 7, its logits within 0.5% of the CPU backend's and the same greedy tokens. `--device metal` asks for it,
  `--device cpu` for the CPU backend. The plan stays within the GPU's working-set limit. Models with other layer kinds, and the lossy
  levels, still run on the CPU backend.
