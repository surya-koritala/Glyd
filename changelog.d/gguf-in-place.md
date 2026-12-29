- A development build set to `GLYD_ENGINE_GGUF=held` keeps a quantized GGUF's Q4_K, Q6_K, Q4_0 and Q8_0 blocks on an NVIDIA GPU at the file's own size, instead
  of decoding them to 16 bits. It has not run on a card yet, so releases decode those files as before.
