- Ergo's and ERNIE 5.5's GGUF files are read as llama.cpp's converter wrote them, which is not the release: Ergo's converter folds each residual
  gate into the norm after its block, and ERNIE 5.5's stores each layer's mix of the attention heads as one matrix; neither can be split back into the
  release's tensors. Glyd runs the model the file holds (its outputs are the release's to a small rounding) and says so: `glyd fit`, `glyd run`,
  `glyd ls`, `glyd show` and the server's `/v1/glyd/info` call the weights the converter's merged form, not the release's, and name where the
  release's own weights are. The support table's GGUF column says the same of the two families.
- GGUF files with MXFP4 tensors are read (the format of the Hub's Ergo files): each block is decoded to the values llama.cpp computes from it.
- The ERNIE 5.5 pre-tokenizer of GGUF files (`ernie5`) is read.
- `glyd-engine ggufmap` takes `--record DIR` (a GGUF's header recorded as a test fixture, a split file's parts as one) and finds a stack of experts
  each stored turned.
