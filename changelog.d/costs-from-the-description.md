- `glyd preflight --costs`, `glyd-engine costs` and the `costs` field of `/v1/glyd/info` describe every model the one-GPU route loads (Gemma 4, the
  plain dense kind and the described families, besides the Qwen3.5 and Nemotron-H layouts, which had a profile alone): the profile is read from the
  model's description and its row of the support table, as the planner reads it, not from a list of two families. The Qwen3.5 and Nemotron-H
  layouts' figures are the same as before. A layer of attention over a window is `sliding_attention` (its ring of the window a sequence's state), a
  layer of a gated short convolution `short_conv`; the experts of a layer whose feed-forward is a block of experts are counted as experts whatever
  its mixer is (the Qwen3.5 layout with experts). `glyd-engine costs --load` loads each of them by its one-GPU loader.
