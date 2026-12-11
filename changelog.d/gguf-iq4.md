- GGUF files of IQ4_XS and IQ4_NL tensors are read: each tensor is decoded at load to the values llama.cpp computes from its blocks and held as bf16,
  as the other quantized types are (the model is as lossy as the file; `run`, `serve`, `fit`, `glyd ls` and `/v1/glyd/info` say so). Whole tensors of
  A.X-K2's IQ4_XS file (its maker's, the only GGUF of that family on the Hub) decode to llama.cpp's values bit for bit: all 61 IQ4_NL tensors and 674
  IQ4_XS ones, three expert stacks of 3.76 billion values among them. Of several GGUF files of a model, an IQ4_NL or IQ4_XS one is taken after Q4_0
  and before Q3_K_L where no file is named. A.X-K2's GGUF is still refused, now for its form alone: it stores the release's one product of the
  queries and their gate as two tensors.
