- `--exact-replies` is one mode for every model on one GPU: a reply is the same bits alone, beside other requests, asked again, as a
  next turn, or sent back to wait and run again (for room, a higher priority, or the KV cache made smaller). The plain dense family keeps
  it batched as before; every other model (experts, recurrent layers, latent and compressed attention, sliding windows, picked keys, FP8 as
  released, the hummingbird level) now takes it one a pass, where it was refused: prompts run one a pass and nothing is kept for a next
  turn, so it serves fewer tokens a second under load. The server says which way at its start. A model that reads images or clips is served for
  its text alone with the mode, a request with an image or a clip refused 400 in words. Still refused at the start, in words: a draft model,
  more than one GPU, an expert cache that has the computer compute some experts, layers in the computer's memory, 12-bit KV pages, LoRA
  adapters (docs/serve-api.md, Exact replies).
