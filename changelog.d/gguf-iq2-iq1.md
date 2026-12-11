- GGUF files of IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M tensors are read, decoded at load to llama.cpp's values and held as bf16 like the other
  quantized types (as lossy as the file, and said so): every IQ type is now read. Whole tensors of unsloth's Qwen4-35B-A3B UD-IQ2_XXS and UD-IQ1_S
  files decode to llama.cpp's values bit for bit: IQ2_COUNTS. IQ2 and IQ1 files are taken last where no file is named, after Q2_K.
