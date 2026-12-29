- A development build set to `GLYD_ENGINE_GGUF=held` keeps a quantized GGUF's Q4_K, Q6_K, Q4_0 and Q8_0 blocks on an NVIDIA GPU at the file's own size, instead
  of decoding them to 16 bits. A held file takes less of the GPU's memory, and a reply may be worded differently from the decoded file's where two words are
  nearly as likely. Releases decode those files as before.
