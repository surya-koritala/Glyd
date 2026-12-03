- Inkling 2 Mini's looped layers are no longer refused by name. Its middle layers run three times: each later pass starts again from the residual
  and the groups of layers the run was entered with, and every query, key, value and feed-forward input of its layers takes a message from the
  pass before (a mix, by a learned query, of the groups that pass closed and the residual it left) through a gate. The description, the CPU
  reference and the executor run it at penguin, one GPU, every expert on it; a looped model cut over GPUs or with its experts in the expert cache
  is refused in words. A GPU ran a small random model of the layout (an RTX 4080 SUPER): every layer kind against the CPU reference, its logits
  against the reference's, four users at once, and a conversation kept and gone on with. The release itself is still refused, by its stored form:
  its experts are stored by modelopt (NVFP4 on twenty layers, with an fp32 factor an expert that no operation of the experts applies yet, and
  MXFP8 on four), which no loader reads; a bf16 copy of it runs.
