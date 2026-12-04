- Step5's full layers run their sparse attention on the GPU at any length. The executor ran these layers as the attention over every key, which
  they are only while a query's closed regions number no more than it keeps (4,104 positions as released), and refused a longer context. Now each
  full layer's indexer runs: its queries by their RMS norm and a token's key by its LayerNorm, the first channels of each turned by a rotary of the
  layer's theta over those channels alone; a closed region of positions one key, its tokens' keys weighed a channel by the softmax of their gates;
  each key-value head's group of index heads keeping the best closed regions by their weighted scores (equal scores the earlier region) and the
  query's own; and the attention reads the masks of the regions kept, as it reads the block-max indexer's. With the release's roundings (bf16 values, a
  region's summary and a scored query in FP8, the scores fp32: a later entry), as the CPU reference of the kind computes it. Three new kernels (the queries, keys and gates; a region's summary; the pick); the attention
  kernels are unchanged.
- The context cap is lifted: `glyd fit` and `run` plan Step-5-Preview at its own longest context (1,048,576 tokens), and the note that it ran up to
  4,104 is gone. A token's key and gate and a region's summary are held beside a full layer's keys and values and are counted: 1,664 bytes a token a
  full layer as released (a key of 256 in fp32, its gate in bf16, a summary of 256 in fp32 over 8 positions), so the release at penguin takes about
  519.2 GiB at 4,096 tokens (519.0 before).
- These rings are paged, kept, shared and found by name as the keys and values are: a region's summary lies in the block of its own positions.
- What does not run such a layer says so in words: every lowering but the dense one; a full layer with a window, sinks or another layer's keys beside
  its indexer, a rotary whose frequencies a scaling changes, index heads that are no multiple of 32 or regions whose positions do not divide a
  block of 16. As with the block-max indexer, the masks are the bf16 attention kernels' alone: such a layer's keys and values are not held in 12-bit
  pages, and a draft model's verifying pass refuses a model with one.
- A new case of the logits checks and of `kindcheck`, `step5-sparse`: Step5's small model keeping 2 closed regions of 4 positions beside the query's
  own, so that every key-value head leaves whole regions out from the thirteenth token on. Its reference fixture is the CPU reference's own choices;
  a host test holds that they leave regions out and that the same model attending to every key is ten times past the fixture's bound. An RTX 4080
  SUPER ran it: `logitscheck` holds the engine to the reference on the engine's own choices (each pick apart judged by the reference's rule on the
  engine's own index queries, weights and summaries: every one the reference's choice there), `kindcheck` holds each full layer, `usercheck` four
  sequences at once with graphs on against off, and `keepcheck` kept, shared and found sequences; `step5` and `step5-released` pass as before, their
  masks holding every key. A deliberate fault in the pick (the region after the chosen one kept) fails both checks.
