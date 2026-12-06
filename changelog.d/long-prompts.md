- A long prompt is read faster on models with sliding-window layers, and on those whose attention has sinks. On an RTX 4080 SUPER a 6,000-token
  prompt's first token comes at 0.20 s where it came at 0.41 s on Granite Swash 3B (29,700 prompt tokens a second for 14,500; at kestrel 0.17 s
  for 0.38 s), and at 0.58 s for 0.65 s on Mellum 2.1 12B at kestrel; a 2,000-token prompt's at 67 ms for 82 ms on Swash. Short prompts,
  decoding, 16 users at once and dense models are as they were, and so is every reply.
  - The host tier of KV pages copied a prompt's own blocks to the computer's memory between its passes a ring's 8 KiB at a time, with the GPU
    idle: about 50 ms before each pass after the first on a model with sliding-window layers. The blocks of a pass are now copied together,
    out of the GPU's memory before the pass and into their place beside it. The first such copy of a server makes 64 MiB of page-locked memory.
  - An attention with sinks ran a prompt's rows one dot product at a time; with heads of 64 or 128 it now runs them on the tensor cores, as the
    other attentions do.
  - Not changed: the experts' own products, which are most of what is left (Swash still reads a long prompt 1.75 times slower than vLLM's
    bf16). `benchmarks/gpu/rtx4080s-long-prompts-2026-12-06` has every figure, where the time went, and the kernel that part needs.
