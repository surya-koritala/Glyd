- Hunyuan's n-gram memory runs on the engine's executor: its rows read through the compressed vocabulary the checkpoint holds, each row normed, the
  keys' and the value's products with their biases, the value normed with its weight and each stream's scale beside its gate; the pad token adds
  nothing. The small random model of the layout has it on two layers, held to the CPU reference; no GPU has run it yet.
- Hunyuan's release now lowers whole on the executor (its drafter left by name), and is still in no row of what `fit`, `run` and `serve` take.
