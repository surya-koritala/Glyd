- A Kolibri-1 release runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on one GPU, its experts in the computer's
  memory where the GPU does not hold them, as a family of the described layers: attention with its queries and keys normed, windowed layers with the
  rotary and whole-context layers without, each part between two norms, and experts chosen by their router's logits plus a choice bias and weighed by
  their sigmoid scores, beside a shared expert added in full. Its products and experts are FP8 with a scale a block of 128 as released, read as bf16.
- A router's choice bias can be added to its logits instead of its scores (the experts' selection kernel's new `MOE_LBIAS` flag), which is how
  Kolibri-1 chooses its experts.
- `glyd fit` sizes a Kolibri-1 release from its description, 156.2 GB of bf16: 105.5 GB at penguin, 63.8 GB at kestrel, 54.1 GB at linnet and 44.3 GB
  at wren. It plans kestrel on an A100 of 80 GB and an H100, and linnet on an RTX 4090 and an RTX 4080 SUPER with its experts in the computer's memory.
- A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference on its routers' choices. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
