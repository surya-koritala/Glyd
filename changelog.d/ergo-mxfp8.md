- Ergo's MXFP8 release (Amazon-FMR/Ergo-mxfp8) is no longer refused: its routed experts, FP8 (E4M3) stacked a layer [experts, out, in] with a byte's
  power-of-two scale a run of 32 values of a row, are decoded to bf16 an expert at a time as the loader and the packer read them, each weight the
  release's own value (the E4M3 value times 2^(scale - 127), exact in bf16), then held as the bf16 release's experts are. It is planned and loaded
  at its row's levels as its bf16 release is, its lossy saves reading each expert's FP8 rows by their scales. Ergo's MXFP4 release is still refused
  by name: no loader reads stacks of FP4 codes.
  Checked on the host only, against the bf16 form of the same small model: no GPU has loaded this release.
