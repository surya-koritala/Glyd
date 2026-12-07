- A dense model larger than the GPU's memory runs: where no level of a Qwen3.5-layout dense model (Qwen3.5, Qwen3.6, Qwen3.8) fits
  the card, Glyd keeps the matrices of its last layers in the computer's memory and copies each layer to the GPU before it runs. The
  answers are the same as with the whole model on the GPU, bit for bit; every token is slower. `glyd fit` shows the step with its
  layers, their size and the expected cost; `glyd run` asks before it takes it, and `glyd serve` takes it with `--yes`. With no
  level named it runs at the level that keeps the fewest bytes there; a level you name is held. Where the computer's memory does
  not hold the layers beside the margin kept for the system, the refusal says how much is missing. Qwen3.8-27B, which `fit` refused
  on a 16 GB card, runs there at wren: `run` with 10 of its 64 layers in the computer's memory at about 9.6 tokens/s, `serve` for 4
  users with 20 at about 5.4. One GPU, the kestrel, linnet and wren levels; penguin and the other dense families do not have the
  step yet.
