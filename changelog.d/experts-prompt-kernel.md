- A long prompt is read faster on models with a mixture of experts, with every reply as it was. On an RTX 4080 SUPER a 6,000-token prompt's
  first token comes at 0.160 s where it came at 0.202 s on Granite Swash 3B (37,500 prompt tokens a second for 29,700; at kestrel 0.145 s for
  0.171 s), and at 0.527 s for 0.580 s on Mellum 2.1 12B at kestrel; a 2,000-token prompt's at 51 ms for 67 ms on Swash and at 166 ms for 184 ms
  on Mellum. Short prompts, decoding, 16 users at once and dense models are as they were.
  - The experts' two products of a prompt now run on a tiled kernel where an expert has many of the prompt's tokens (from 96 pairs of token
    and expert an expert for the first product, 64 for the second): 128 pairs of an expert a block, a weight unpacked once for them. It adds
    every sum in the order the kernel for a few tokens does, so a token has the same bits by either, at every level: no stored reference or
    pin moved, and `glyd-engine moecheck --kernels` holds the two to the same bits (the GPU job runs it on small random models at the four
    levels; on Granite Swash 3B at penguin and kestrel and Mellum 2.1 12B at kestrel, 2,352 products and 7.8 billion values, none differs).
  - On GeForce Ada (RTX 40 series) alone, where it was measured; other GPUs, and AMD's, run the experts as before. A model whose layers have
    few experts of few rows (their products split over blocks today) keeps the kernel it had.
  - Still behind: Swash reads a 6,000-token prompt 1.4 times slower than vLLM's bf16 (1.75 times before).
    `benchmarks/gpu/rtx4080s-experts-prompt-kernel-2026-12-06` has every figure, the crossover, and what was tried and was no faster.
