- A Ling release runs: `glyd fit`, `run` and `serve` take it at penguin, on the engine's executor, its layers cut over a machine's GPUs and its
  experts in the computer's memory where the GPUs do not hold them. Its FP8 matrices with fp32 block scales are held as released: the delta attention's
  and the latent attention's products and the dense MLP's as the library's FP8, each latent attention's kv_b as its codes with their scales, the experts
  and the shared MLP as released, in the expert cache too. It runs without drafting: its draft layer is not read.
- `glyd fit` plans a Ling release from its files' headers: 129.3 GB of files (0.9 GB of them its vision tower and 3.1 GB its draft layer, neither of
  which it reads), 248.8 GB in bf16; the GPUs hold its FP8 matrices in a layout of 9 bits a value, more than the files' bytes (140.9 GB on eight
  H100s, every expert on the GPUs, its layers over seven of them). On one GPU of 80 GB with 200 GB of memory it plans penguin with its experts
  (112.5 GiB) in the computer's memory; a GPU of 16 or 24 GB with 56 GB of memory holds none.
- A small Ling model in the release's stored form is read as released at penguin and to the same bytes as its bf16 twin at the block levels, on the
  host, and is a case of the logits checks and of `kindcheck` (`ling-released`), held to the CPU reference on its routers' choices. No GPU has loaded
  a release yet.
