- A MiniMax M3 release runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on one GPU, its experts in the computer's
  memory where the GPU does not hold them. Its stored forms are read as released by the scales its description names, and each matrix is decoded on
  the host to bf16 as it loads, then held lossless at penguin or packed at the level: its products' FP8 with a byte's power-of-two scale a run of 32,
  its routed experts' NVFP4 (4-bit codes, an FP8 scale a run of 16 and the scales' own fp32 scale), and its fp32 routers, each weight rounded to bf16
  as the release's serving code holds them by default.
- `glyd fit` sizes a MiniMax M3 release as the bf16 model its description makes, 852.4 GB, at each level's bits: 575.5 GB at penguin, 348.2 GB at
  kestrel, 295.0 GB at linnet and 241.7 GB at wren, where the release's files are 250.1 GB. It plans kestrel on a machine of eight H100s with 1.8 TB
  of memory, its experts in the computer's memory (312.6 GiB) with places of them on one GPU, and holds no level on one GPU of 80 GB with 200 GB of
  memory or on a GPU of 16 or 24 GB.
- A small MiniMax model in the release's stored forms loads to the same bytes as its bf16 twin at every level, on the host, and is a case of the logits
  checks and of `kindcheck` (`minimax-released`), held to the CPU reference on its routers' choices and its index heads' picks. No GPU has loaded a
  release yet. Its vision tower and its draft model (a checkpoint of its own beside the release's) are not read; `glyd pack` of the release is refused
  by name (it runs as it is).
