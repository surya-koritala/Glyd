- The dense families besides the Qwen3.5 layout run larger than the GPU's memory: where no level of a dense model of the plain
  dense kind (Llama's, Mistral's and Qwen's dense decoders) or of a family of the described layers (Granite, Domyn Edge,
  Ricursive, Muse Glimmer and the others) fits the card, Glyd keeps the matrices of its last layers in the computer's memory and
  copies each layer to the GPU before it runs, as it does for the Qwen3.5 layout. The answers are the same bits as with the whole
  model on the GPU. It works at penguin too, the lossless packs copied as they are, so a named `:penguin` that does not fit loads
  with more layers there instead of being refused. `glyd fit` shows the step, `glyd run` asks first and `glyd serve` takes it with
  `--yes`; with no level named the level that keeps the fewest bytes there is taken. A model of looped depth, and penguin of a
  model released in FP8, keep every layer on the GPU and say why.
  Granite 4.2 30B (16.6 GB at wren), which `fit` refused on a 16 GB card, answers there at wren with 17 of its 64 layers in the
  computer's memory.
