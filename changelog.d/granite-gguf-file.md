- A 16-bit GGUF file of Granite's dense layout (Granite 4.2: `general.architecture: granite`) now runs. `glyd fit` and `serve` refused the release's own
  file ("GGUF architecture granite: no family the engine runs has this GGUF form"): the table of GGUF architectures had rows for Granite Swash
  (`granite_swa`) alone. The new row turns the file back into the release: Llama's keys and tensors, the query and key rows turned back from
  llama.cpp's rotary order, the head's width the width over the heads (the converter drops `head_dim`), and Granite's four multipliers each read from
  the file's metadata (`attention.scale`, `embedding_scale`, `residual_scale`, `logit_scale`; one the file does not give is the configuration class's).
  On an RTX 4080 SUPER, `granite-4.2-3b-bf16.gguf` at penguin fed the same prompt ids and made the same tokens with the same log-probabilities, byte
  for byte, as the safetensors release on the eight prompts of the record of 2026-12-04 (four completions, four chats through the file's own
  template), and the same again at kestrel, linnet and wren; `fit` plans the file as it plans the release.
- Two released GGUF files' headers are fixtures now (`glyd-engine/tests/fixtures/gguf`: the metadata and the tensor table as the file holds them, a
  vocabulary by its length and digest, no weights), and a test holds each to the recorded header of its release: the config its metadata makes
  describes as the release's does and its tensors are the release's, name for name at their shapes. The round-trip tests alone wrote a file by the
  engine's own idea of the converter, so a real file's architecture key with no row went unseen. The second file is LFM3-1.7B's (`lfm3`), which its row
  read as it stood. `glyd-engine intake FILE.gguf [--record DIR]` prints what a GGUF file is read as, or the refusal, and records its header.
