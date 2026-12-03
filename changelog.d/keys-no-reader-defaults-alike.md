- Keys that were given a default no reader of the family agrees on are refused where a config leaves them out, in words; every release says them
  and describes as before:
  - AliceAI: `head_dim` (was 256) and `partial_rotary_factor` (was 0.25; the family's reader takes hidden / heads and the whole head).
  - ERNIE 5.5: `compress_rope_theta` (was 160,000) and `first_k_dense_replace` (was 0); its reader stops on a config without them.
  - Beam: a `rope_parameters` that leaves a layer type out (was no rotary for that type; null still says none).
  - Cohere (`cohere2_moe`): a null `sliding_window` (was read as 4096; its class runs such layers with no window).
