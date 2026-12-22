- `glyd run`, `serve`, `batch` and `fit` take `--collectives nccl`: a model no one GPU holds has every layer across the GPUs of the computer, and NVIDIA's NCCL
  gathers their slices, whether or not the GPUs reach each other directly. NCCL is opened from the computer when asked for (Glyd ships none), and the start says what
  to install where it is not there. Glyd's own gathers stay the default. (#193)
