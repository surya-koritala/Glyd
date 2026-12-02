- Inkling 2's release (Inkling-2-Small-MXFP8) is no longer refused: its routed experts, FP8 (E4M3) in stacks whose gate and up rows are interleaved,
  with a byte's power-of-two scale a run of 32 values of a row, are decoded to bf16 an expert at a time as they are read (each weight the release's
  own value), their halves put back, then held as bf16 experts are, at penguin. `glyd fit` sizes such stacks as the bf16 they decode to, their
  scales on no GPU: on a machine of H100s it plans the release over seven of them with 214 places of its 384 experts a layer.
  Checked on the host only, against the bf16 form of the same small model: no GPU has loaded this release.
