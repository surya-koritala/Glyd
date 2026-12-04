- A Ling config whose quantization block says `routed_experts_quant_method` (MXFP4 routed experts) or `scale_fmt` (FP8 scales stored as a byte's
  power of two) is refused by name: neither key was read, and such a release would have been taken for the FP8 of Ling-3.2-air. The release says
  neither and loads as before.
