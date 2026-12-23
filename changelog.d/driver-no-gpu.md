- Fixed: on a computer with NVIDIA's driver and no GPU, or with `CUDA_VISIBLE_DEVICES` empty, `glyd run`, `serve` and `batch` stopped with "CUDA error 100" where `glyd fit` planned
  the model on the CPU. They run it on the CPU backend and say why; `--device gpu` still refuses.
