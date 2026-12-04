- The GLM layout's lowering (the latent attention on plain residuals, with its indexer and experts) runs a looped span of its layers: each later
  pass runs the span's layers again over the same weights, held once. Each pass keeps its own keys and values (the latents and the indexer's keys),
  a shared indexer takes the picks of its own pass, and the same experts are chosen again by each pass. Between passes: nothing, the final norm, or
  the final norm of the residual plus that of the span's entry. The CPU reference runs the same, and the planner counts the weights once and the
  keys and values a pass. Such a model runs whole on one GPU with every expert there: its layers cut over GPUs, its experts in the expert cache and
  a draft head are refused by name. It runs on operations the engine already had (no kernel changed); a small made-up model of the layout with a
  looped span is a case of the logits checks, recorded on the CPU reference, and of `kindcheck` (`glm-looped`). On a GPU it passes both (CI's GPU job); no
  release has a looped span of this layout.
