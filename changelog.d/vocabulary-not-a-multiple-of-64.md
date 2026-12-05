- A release of the Qwen3.5 layout whose vocabulary is not a multiple of 64 loads. MiniCPM-V-4.7-1B (248,094 tokens; MiniCPM-OCR-1.0 has
  248,100) stopped at its first step, at every level, in `run`, `serve` and the layer check alike: "the embedding is not packed". The library
  packs a matrix whose rows are a multiple of 64; the embedding and the head of such a vocabulary were held as saved, and no operation reads an
  embedding held so. They are now padded with zero rows to the next 64 and packed, the logits are that wide, and the entries past the vocabulary
  are masked, so none is ever a token. The small models of the layout all had vocabularies that pack.
  - On an RTX 4080 SUPER the release (2026-10-06) serves at penguin, kestrel, linnet and wren, repeats exactly, ends its three short chats at the
    turn's end (4, 30 and 13 tokens), and lists no token past its vocabulary; the layer check on its own tensors along 800 real tokens passes.
  - Not changed: the layout with experts and the other families' lowerings were not looked at for the same shape.
