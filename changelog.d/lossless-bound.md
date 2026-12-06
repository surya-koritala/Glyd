- `glyd-engine usercheck --ref` (development builds, and the M2 gate's `logits-vs-ref` step) holds a release at the lossless level to a
  bound in the size of its own logits. Its bound was the layer kinds' (KL mean 1e-4, largest 2.5e-4), set on the random test models, whose
  logits are small. A release's largest logits are 8 to 32, where a bf16 is 1/16 or 1/8 from the next: a row of float32 logits written in
  bf16 and nothing else is KL 8e-5 to 3.3e-4 from itself in the mean and 1.1e-3 at a row, so a faultless engine failed it. The check now
  prints that grid floor of the reference's rows and holds the rows to the kinds' bound or, where it is wider, to 8 times the floor in the
  mean and 100 times at the largest row. The random models keep the kinds' bound (a test holds every fixture to it).
  - On an RTX 4080 SUPER, granite-4.2-3b at penguin against the model in transformers 5.18.0 in float32 on the same token ids (128 rows
    of tokens by a rule, 256 of a text): Glyd 4.3e-4 and 8.7e-4 in KL, transformers in bf16 4.9e-4 to 5.6e-4 and 9.2e-4 to 9.8e-4. Glyd is
    as near float32 as transformers' own bf16 runs. The CPU reference of the layer kinds in f32 is transformers in float32 to KL 1.6e-11.
  - The guide says what lossless means (Choosing a level): every weight the release's, bit for bit; bf16 arithmetic and bf16 logits, which
    no two bf16 readers make the same to the bit. "Answers exactly as before" is gone from its first page.
  - The check draws its prompts from the model's own vocabulary. On a release whose vocabulary is not a multiple of 64 (Aion 1.0's 200,029)
    it drew them from the engine's padded width: `usercheck --ref-from FILE` was refused there ("its 16 prompts are not this run's 16"), and a
    prompt could hold an entry that is no token.
  - Open: LFM3-1.7B at penguin is 6.4 to 30 floors from the reference in the mean and about 200 at its worst row, past the new bound too;
    every layer passes the layer check, the block's post-norm on decode steps nearest its bound (1.98e-2 of 2e-2). No bf16 reader of that
    release was run beside it. Aion-1.0-Instruct-2.3B is 3.3 floors in the mean and 54 at its worst row.
  - Record: `benchmarks/gpu/rtx4080s-lossless-bound-2026-12-06`.
