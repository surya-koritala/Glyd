- The layer check's CPU reference of the Qwen3.5 layout's Gated DeltaNet rounds where the layout's readers in bf16 round. Nothing served
  changes: the engine's arithmetic is the same, and what moved is what its checks are held to. The reference was the f32 function, where
  transformers and vLLM in bf16 hold as bf16 values each product's output (the queries, keys and values into the convolution, the gates'), the
  convolution's output, beta, the rule's output and the gated norm's (the l2 norms, the decay and the state stay f32), and the engine's kernels round
  at the same points but beta. On small random models the difference stays inside the bound; on a release's own tensors it does not.
  - On an RTX 4080 SUPER, the layer check on MiniCPM-V-4.7-1B's own tensors (released 2026-10-06; its text model is this layout) along 800 real
    tokens and 4 steps, no bound changed: with the f32 reference one of its 18 Gated DeltaNet blocks is past the bound on its decode steps
    (3.65e-2 against 3e-2), and 11 of the prompt's 14,400 delta-rule rows are as far from the reference by their own size (up to 4.1e-2), so it is
    not the decode path; with the readers' rounding points all 18 pass, the worst 6.23e-3, and one prompt row is past 3e-2 of its own size.
    As a control, the reference with the state rounded to bf16 as well (which no reader does) fails the check.
  - The whole layer check on the small models passes, and so does the whole logits check. The convolution's output is the point that matters most:
    the rule reads bf16 queries, keys and values on the GPU, and its normed output magnifies a last place of them where a head's sum cancels.
  - Recorded again, with no bound changed: the reference fixtures of the layout's five small models (every row; the bounds, notes and dates are the
    same), the hash of the reference's rows that holds the layout to the same bits on every computer, and the kinds' digest of the 27 recorded
    descriptions with a linear attention (no plan and no weight map moved).
  - Not changed: the other builders of a linear attention (AliceAI, Qwen4's experimental layout, Kimi, GLM, Ling) still name the f32 function.
    With these points their small models are nearer too (the worst Kimi delta attention 1.95e-2 with f32, 6.0e-3 with them), but their readers were
    not read here and no release of theirs fits this card.
  - Open: with these rounding points counted, the rounding noise of two of the layout's small models (`qwen35`, `qwen35-wide`) is just past a
    tenth of their bound (KL mean 1.02e-5 and 1.01e-5 against 1.0e-5), which their draws were not chosen under. They are listed as open, not
    passed: a new draw of each needs its engine pins recorded again on a GPU.
