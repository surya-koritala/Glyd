- A sliding latent attention layer (Hunyuan's and dots3.note's sliding layers) keeps only its window and a prompt chunk of keys in memory
  when serving, as a sliding layer of plain attention does: its older pages go back to the pool, and `fit` counts it by its window. A
  sequence of dots3.note took a whole context of latents on each such layer before. Those layers' pages stay 16-bit with `GLYD_KV=lossless`.
