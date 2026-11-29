- ERNIE 5.5's layout runs on the engine's executor: compressed and latent attention layers on four residual streams whose norm has its epsilon outside
  the root, each attention's heads mixed at a low rank and gated by its query latent, the latent layers' sinks and window beside their indexer's picks,
  two routers whose sigmoid scores add with a learned scale an expert, experts in a latent, the logits corrected in four parts, and the checkpoint's
  transposed matrices and scalars read as stored. A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU
  reference on its routers' and indexer's choices; an RTX 4080 SUPER held every layer of it and its logits to that reference.
