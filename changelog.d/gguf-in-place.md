- A development build set to `GLYD_ENGINE_GGUF=held` keeps a quantized GGUF's blocks on an NVIDIA GPU at about the file's own size, instead of decoding them to
  16 bits: the k-quants Q2_K to Q6_K, Q4_0, Q8_0 and the IQ2, IQ3 and IQ4 types, mixed as a file mixes them, a mixture's experts among them. A held file takes
  less of the GPU's memory, and a reply may be worded differently from the decoded file's where two words are nearly as likely. Releases decode those files as
  before.
