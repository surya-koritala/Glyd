- GGUF files of IQ3_XXS and IQ3_S tensors are read, decoded at load to llama.cpp's values and held as bf16 like the other quantized types (as
  lossy as the file, and said so). Whole tensors of unsloth's Qwen4-35B-A3B UD-IQ3_XXS file decode to llama.cpp's values bit for bit: all 48
  IQ3_XXS and 40 IQ3_S tensors (23.6 billion values). An IQ3_M, IQ3_S, IQ3_XS or IQ3_XXS file is taken after Q3_K_M where no file is named.
