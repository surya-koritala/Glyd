- Step-5-Preview's routed experts load as released at penguin. In 85 of its 88 layers of experts they are three stacks a layer in FP8 (E4M3) with an
  fp32 scale a block of 128 x 128 of each expert's matrix; a weight there is its code times a scale that bf16 does not hold exactly, so the stacks are
  never decoded to bf16. The experts' FP8 holding, which read a tensor an expert, now reads an expert's rows of each stack and its rows of the stack's
  scales by their ranges of the files (the gate's and the up's stacks one role), and holds the bytes bit for bit with the scales in the product,
  beside the bf16 shared expert, the sigmoid router with its choice bias and the limit on the activated gate. No kernel changed: the FP8 experts'
  path already ran each of these. The products take exact activations, as the engine's other FP8 matrices do. The layers the release keeps in bf16
  load as before.
- A block level of such stacks (kestrel, linnet, wren) is refused in words by `fit`, `run`, the loader and a save: the bf16 nearest each weight is
  not the release's weight, and no save of these stacks is made yet.
- `glyd fit` sizes those stacks as stored: the FP8 format's share of their bytes and their scales, not bf16 matrices. Step-5-Preview's weights at
  penguin are 554.3 GB (the bf16 sizing gave 808.3); within the 4,104 tokens of context it runs at, it takes about 519.0 GiB of GPU memory, which no
  preset machine holds (a laptop's RTX 4060, an RTX 4080 SUPER, an RTX 4090, an L4, an H100), and `fit` says so.
- The CPU reference reads a stack of experts in FP8 with its block scales, each expert with its own grid: a weight is the fp32 nearest its code's
  value times its scale, rounded once (the product is not exact in fp32 where the scale is no power of two; a test holds it to the exact product's
  rounding), and no bf16 of it.
- A small random model in the stored form is a new case of the logits checks and of `kindcheck` (`step5-released`: one sparse layer's stacks FP8
  with block scales, the other's bf16, as the release mixes them), held to that reference on its routers' choices. No GPU has run it: the GPU job is
  its first run.
