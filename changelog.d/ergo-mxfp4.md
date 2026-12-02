- Ergo's MXFP4 release (Amazon-FMR/Ergo) is no longer refused: its routed experts, FP4 (E2M1) codes two a byte stacked a layer ([experts, out,
  in / 2], a row's even column in its byte's low four bits) with a byte's power-of-two scale a run of 32 values of a row, are decoded to bf16 an
  expert at a time as the loader and the packer read them, each weight the release's own value (the code's value times 2^(scale - 127), exact in
  bf16), then held as the bf16 release's experts are. It is described, planned and loaded at its row's levels as its bf16 release is (`glyd fit`
  sizes it as the bf16 it decodes to, at sizes no preset machine holds), and its lossy saves read each expert's codes by their scales.
  Checked on the same small model written twice, bf16 and with its experts stored this way: on the host, every expert's weights, packs and lossy
  saves the bf16 form's to the byte; on an RTX 4080 SUPER, `glyd serve` of both forms at penguin, kestrel, linnet and wren gave the same 16 tokens
  and top-5 log-probabilities. The release's tensor names, types and shapes are those its header gave; no GPU has loaded the release itself, and
  the CPU reference does not read stacks of codes.
