- `glyd-engine pack` makes its lossless saves in the tiered (`mma`, glyd-v4), 12-bit (`mma12`, glyd-v3) and compact (`a`, glyd-v6) layouts from
  the model's description, as it makes a level's, not from a table of architectures: every family of the described layers (Granite's wrappers,
  LFM, Muse Glimmer and the others whose tensors are bf16) is packed in them with no line of its own in the packer, and each such save of a dense
  model loads as its source. Of a release with routed experts the packer makes these saves too, and the row's loader does not read them: `glyd run`
  at penguin reads such a release's own files (the entry on penguin of releases whose experts are a tensor each). A save of the plain dense kind
  and of Granite is the same files as before. A family whose row of the support table does not make these saves (the Qwen3.5 and Nemotron-H
  layouts, Gemma 4, GLM-5.3-Flash, the dynamic route's families) is refused in the row's words, a release with a tensor that is not bf16 in Glyd's
  words for it. `glyd-gpu pack` without `--plan` keeps the saves the Python package of the releases before v0.36.0 made, byte for byte, for the
  architectures it lists, which are frozen.
