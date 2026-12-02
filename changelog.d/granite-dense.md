- Granite's dense layout runs: Granite 4.2 (`granite`, GraniteForCausalLM) is a family of the described layers, so `glyd fit`, `run` and `serve` take
  it at penguin, kestrel, linnet and wren on one GPU, loaded by the dense loader. Its layers are Llama's with Granite's four multipliers: the embedding's,
  each part's output's before it is added, the scores' in the place of 1 / sqrt(head width), and a divisor of the logits.
- The text models of Granite Speech (`granite_speech`: granite-speech-5.0-2b) and Granite Docling (`granite_docling`: granite-docling-v2) are that
  layout under their releases' names and run the same way. What runs is the text model alone: the speech encoder and its projector, the encoder's
  projection onto the vocabulary in Granite Speech's second file, Granite Docling's vision encoder, its connectors and router, and its three draft
  layers are left by name, so neither reads audio or images. Granite Speech's logits are divided by its text model's `logits_scaling`, as its text
  model's own class and vLLM divide them.
- `glyd fit` sizes each as its text model: Granite 4.2 3B at penguin on every preset GPU; 8B at penguin on a 16 GB card or larger (over 14,065 tokens on
  an RTX 4080 SUPER) and at wren on a laptop's RTX 4060; 30B at penguin on an H100, linnet on an RTX 4090 and wren on an L4. Granite Speech 5.0 2B (3.7
  GB of its 5.0 GB of files) and Granite Docling v2 500M and 2B (0.8 and 3.5 GB of 1.2 and 5.4 GB) at penguin on every preset GPU.
- Granite 4.2's FP8, MXFP4 and NVFP4 releases are refused by their `quantization_config`: the dense loader does not read those formats of this layout.
- Small random models of the three are cases of the logits checks (recorded on the CPU reference) and of `kindcheck` (`granite`, `granite-speech`,
  `granite-docling`). On a GPU their small models pass the logits check and `kindcheck` (CI's GPU job); no release of them has been loaded on a GPU.
