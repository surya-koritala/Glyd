- A Llama, Mistral or Qwen3 config with `attention_bias` true has its attention's output bias (`o_proj.bias`) named in its description beside the
  biases of q, k and v: those classes put one there too, and it was left unread. Such a model still does not run (the engine refuses biases in
  the attention, in the same words as before); the CPU reference computes it. Qwen2's own form, a bias on q, k and v alone, is as it was.
- A DeepSeek-V4.1 config whose quantization block says its Engram tables are not FP8 with a power-of-two scale a block of 32 (`engram_embed_quant`
  "mxfp4" and the keys beside it) is refused by name; those keys were dropped unread.
