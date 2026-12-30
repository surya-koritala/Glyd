- Gemma 4 E2B and E4B run on one NVIDIA GPU, for text and tool calls: from Google's files, from a GGUF, and from Ollama's folder (`glyd run ollama:gemma4`, whose `latest` is E4B). They were refused
  before. Each of their layers reads a table by token, of 4.7 and 5.6 GB in 16 bits, which stays at the release's own values at every level: it is on the GPU where the plan has room left for it, and
  otherwise in the computer's memory. `glyd fit` says which. Pictures and sound are refused, and so are several GPUs, a cluster and a Mac's GPU for these two sizes.
