- Quantized safetensors checkpoints load and answer (#178). `glyd run`, `serve` and `fit` take a Hugging Face repo or directory whose
  config.json names one of these stored forms; before, each was refused as "already quantized".
  - AWQ at 4 bits in the GEMM layout (AutoAWQ, GPTQModel), GPTQ at 2, 4 or 8 bits (AutoGPTQ and GPTQModel, the `gptq` and `gptq_v2`
    formats, with or without `g_idx`), ModelOpt NVFP4, and compressed-tensors' `pack-quantized` integer weights at 2, 4 or 8 bits (with
    or without zero points and `weight_g_idx`). Each matrix is decoded to the values the format's readers compute from its codes, scales
    and zero points and held as bf16, rounded to the nearest; the model then loads as a 16-bit one does.
  - Refused by name: AWQ at other bits, in the GEMV layout or without zero points; GPTQ at 3 bits or in the Marlin layout;
    compressed-tensors' other integer forms, quantized activations, sparsity and transforms.
  - The weights are the checkpoint's quantized ones: the model is as lossy as the checkpoint, and no command calls it lossless. The
    commands say so when they read it; `fit`'s quality line and `/v1/glyd/info` (`model.checkpoint_quantized`, `level.lossless` false;
    `info_version` 15) say it again.
  - Memory and speed are a 16-bit model's: nothing runs from the packed integers on the GPU yet. The first run decodes the checkpoint
    into the cache (`$GLYD_CACHE/quantized/`, 2 bytes a weight).
  - On an RTX 4080 SUPER, against vLLM 0.30.0 on the same repo (same prompt ids, greedy): MiniCPM5-2B's AWQ INT4 release, the likeliest token
    the same at 255 of 257 places, and a Granite 4.2 3B compressed-tensors INT4 release at 304 of 306, every miss a near tie; log-probabilities
    0.078 and 0.082 nat apart on average (benchmarks/gpu/rtx4080s-quantized-safetensors-2026-12-07).
  - A dense Llama-layout config saved by transformers 5 (the rotary base in `rope_parameters`) is read; before, it was refused for no
    `rope_theta`.
