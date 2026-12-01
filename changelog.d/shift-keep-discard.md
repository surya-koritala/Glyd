- A reply shifted past the context's end through Ollama's API (`"shift": true`) keeps and drops what the request says, as llama.cpp's does: `options.num_keep`
  (or llama.cpp's `n_keep`) keeps the prompt's first N tokens, the BOS token beside them, -1 the whole prompt; `n_discard` drops N tokens a shift in place of
  half. A request that names neither shifts as before (its system prompt kept, half the rest dropped).
