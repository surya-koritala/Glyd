- Step5's sparse attention rounds as the model does. Its full layers keep the 512 best closed regions of 8 positions for each query by scores
  that the release's own code computes on rounded values, and says so: the rounding "is part of the semantics and not an optimization we can
  decline". Glyd computed the regions' summaries, the queries and the scores in f32, and so kept other regions than the model once a context is
  past the 4,104 positions within which every key is kept. Now, as the release's `inference/kernel.py` has it: the index products, the norms'
  weights, each normed value, the rotary's cos and sin and each turned value are bf16; a region's summary is computed in fp32 (every gate less the
  region's largest, a channel with no weight left 0), rounded to bf16 and that to FP8 (E4M3, no scale; to nearest, ties to even, held to 448), and
  held so; a query is scored as its E4M3 value; a score is fp32 (products of E4M3 values, the ReLU, the head's weight, the sum over a group's
  heads) and is not rounded. The key's LayerNorm takes its variance as the release does (the mean square less the mean's square).
- The CPU reference of the kind is that rule and the three kernels compute it (`qx_rg_prep`, `qx_rg_sum`, `qx_rg_pick`); the kind's text says what
  is rounded where, and what is not the release's (the order of an fp32 sum its file leaves to its compiler; a value past FP8's range, which the
  release does not hold to 448 and Glyd does: no normed value is that large unless a norm's weight is near thirty). `glyd_gpu::fp8` has the E4M3 value nearest an f32 beside the table the FP8 matrices are read
  by. Host tests hold the rounding of a summary, a query and a score by hand (ties, the largest value, the smallest), and that on 512 tokens the
  regions kept are not the ones f32 keeps: 16 of 64 queries, 13 of them where the f32 scores are more than a hundredth of the best apart.
- The `step5-sparse` reference fixture is recorded again (every one of its 14 rows moves: the reference keeps other regions); `step5` and
  `step5-released` are unchanged, their index heads keeping every region at the cases' lengths. An RTX 4080 SUPER ran the three cases: `logitscheck`
  and `kindcheck` pass, `usercheck step5-sparse --users 4` and `keepcheck step5-sparse` (also with the host tier) pass, and with the E4M3 rounding
  left out of the kernels alone both checks fail on `step5-sparse` (36 picks 1e-2 or more from the reference's rule on the engine's own inputs;
  two attention layers past their bound).
- What the memory figures say is unchanged: a key and a summary are held in fp32 as before, their values now bf16's and E4M3's.
