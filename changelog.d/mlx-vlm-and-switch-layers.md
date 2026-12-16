- MLX checkpoints of vision-language releases and of mixtures of experts load: mlx-vlm's names (`language_model.model.`) are read as the
  release's, a stack of experts in mlx-lm's switch layers is read an expert at a time, a depthwise convolution in MLX's channel order is read at
  the release's shape, the norms the Qwen3.5 layout's MLX conversions store as one plus the release's value are taken back to it, and a
  module's own bits are found where the block names it by its path in the text model (GLM-5.3-Flash's mixed 4, 5 and 6 bits). The text
  model runs; the vision tower of such a checkpoint is in MLX's own layout and is not read, which `run` says. Checked on an Apple M4:
  MiniCPM-V 4.7's 1B MLX release at 4 bits on the CPU backend gave MLX's own logits of the same checkpoint within 1.5% of the largest logit
  (MLX computes in bf16), the same greedy token at all 16 positions.
