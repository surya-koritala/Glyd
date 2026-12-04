- A config that leaves a key out is read as the family's own config class reads it, where the reference engines run that default, and is refused
  in words where they differ or have none. No released config is read differently. What changed for a config written by hand:
  - GLM-5.3-Flash: an absent `routed_scaling_factor` is 2.5 (was 1.0) and an absent `swiglu_limit` 10 (was no clamp); with no `layer_types` and no
    list of layers in `linear_attn_config` the delta attention is on every layer but each fourth (was the latent attention on every layer).
  - GLM-5 and GLM-5.3: an absent `routed_scaling_factor` is 2.5 (was 1.0).
  - DeepSeek-V4.1: a config with no `routed_scaling_factor` or no `swiglu_limit` is refused (was 1.0 and no clamp).
  - Qwen2 and Qwen3: no layer is windowed where `use_sliding_window` is false, whatever `layer_types` says; with it true, a config with no
    `sliding_window`, or with neither `max_window_layers` nor `layer_types`, is refused. An absent `num_key_value_heads` is 32, a null one the
    heads' count; Qwen3's absent `head_dim` is 128.
  - Mistral: a config with no `sliding_window` key is refused (say null for no window); an absent `num_key_value_heads` is 8.
  - Granite Swash, dense: an absent `num_key_value_heads` is 4, a null one the heads' count.
  - Nemotron-H: an absent `head_dim` is 128; a `norm_eps` other than 1e-5 with no `layer_norm_epsilon` is refused.
  - Mellum and Aion: a null `num_key_value_heads` is refused.
