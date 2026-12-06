- Quantized GGUF files load and answer (#177). `glyd run`, `serve` and `fit` take a Q4_K_M, Q5_K_M, Q6_K, Q8_0 or Q4_0 file (or a directory or a
  Hub repo of them) of every family read from GGUF; before, every quantized file was refused.
  - Each tensor is read by its own type (a Q4_K_M file mixes Q4_K and Q6_K and keeps its vectors in F32; an embedding or a head of another type
    than the rest is read as it is): Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K are decoded to the values llama.cpp computes
    from the same blocks, and held as bf16, rounded to the nearest. A file with another type (the IQ and ternary types, MXFP4, NVFP4) is
    refused, naming the types it holds.
  - The weights are then the file's quantized ones: the model is as lossy as the file, and no command calls it lossless. The commands say so
    when they read the file; `fit`'s quality line of penguin, `/v1/glyd/info` (`model.gguf_quantized`, `level.lossless` false; `info_version`
    14) and the Ollama list's name (`lfm3-1.7b:q4_k_m`) say what the file is, and `glyd ls` lists a repo of GGUF files as `gguf` with its
    files' quantizations.
  - Memory and speed are a 16-bit model's at the level it runs at, not the file's: nothing runs from the quantized blocks on the GPU yet. A
    Q4_K_M file of a 1.7B model (1.0 GiB) plans 2.2 GiB of weights on the GPU at penguin. The first run decodes the file into the cache
    (2 bytes a weight); where the release itself is on the Hub, its own weights take the same memory and are lossless.
  - Of several files the BF16 one is taken, else F32, F16, then the quantized one nearest the release (Q8_0, Q6_K, Q5_K_M, Q4_K_M ...);
    `MODEL:Q4_K_M` names one of a directory's or a repo's files by its quantization, as llama.cpp and Ollama do.
  - On an RTX 4080 SUPER, LFM3-1.7B's Q4_K_M and Q8_0 files against llama.cpp on the same file (same prompt ids, greedy, repetition penalty
    off): the likeliest token the same at 293 of 297 and 376 of 378 places, every miss a near tie, log-probabilities 0.087 and 0.090 nat apart
    on average and 0.78 and 0.83 at most. llama.cpp computes a quantized tensor on 8-bit activations; against llama.cpp computing the same
    decoded weights in floats it is 384 of 386 and 373 of 375, 0.060 and 0.069 on average, and llama.cpp's quantized run is as far from that
    run of itself. Blocks cut from the files decode to llama.cpp's own values bit for bit. The first start of a file took 9 to 13 s
    (benchmarks/gpu/rtx4080s-gguf-quantized-2026-12-06).
