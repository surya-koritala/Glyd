- GGUF files of IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M tensors are read, decoded at load to llama.cpp's values and held as bf16 like the other
  quantized types (as lossy as the file, and said so): every IQ type is now read. Whole tensors of unsloth's Qwen4-35B-A3B UD-IQ2_XXS and UD-IQ1_S
  files decode to llama.cpp's values bit for bit: all 48 IQ2_XXS, 40 IQ2_XS, 24 IQ2_S, 48 IQ1_S and 16 IQ1_M tensors (47.2 billion values). IQ2 and
  IQ1 files are taken last where no file is named, after Q2_K. ERNIE 5.5's GGUF is still refused, for its form and its MXFP4 experts.
