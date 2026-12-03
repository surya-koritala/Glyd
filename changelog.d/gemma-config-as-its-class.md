- A Gemma 4 config saved again by a newer transformers, which writes `per_layer_config` in place of `global_head_dim` and
  `num_global_key_value_heads`, loads: the family's reader took it for heads of 256 / 256 and refused it.
- A Gemma 4 config with neither key has global heads of 512, as its config class does (was the sliding layers' head).
- A Gemma 4 config whose `layer_types` does not end in a full attention is refused in words: transformers runs the last layer as a full attention
  whatever the list says.
- The CPU reference multiplies an embedding by its factor rounded to bf16, as the model and the GPU do (Gemma's sqrt(hidden): 62.0 for a width of
  3,840, where it kept 61.97). The engine's output does not move; the reference it is checked against does, for a width whose root is not exact in bf16.
