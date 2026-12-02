- A Nemotron-Labs Dory release is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one
  GPU, loaded by the dense loader. Its layers are the normalized GPT's: every norm is a weightless L2 norm, and each attention's or MLP's output moves
  the residual toward it at a learned rate a channel. Its queries, its attention's gate and its MLP's gate and up are scaled a channel, and its logits
  a vocabulary entry. Its middle 20 layers run twice, each pass starting from the norm of the residual plus that of the residual the loop began with,
  with keys and values for each pass. It runs on operations the engine already had (no kernel changed).
- `glyd fit` sizes NVIDIA-Nemotron-Labs-Dory1.0-4B from its description, 7.95 GB of bf16 as released: 5.4 GB at penguin, 3.2 GB at kestrel, 2.8 GB at
  linnet and 2.3 GB at wren. A token's keys and values are 57,344 bytes over the 14 layers that attend to the whole context (its windowed layers hold
  1,024 positions each). It plans penguin over 32,768 tokens on a GPU of 16 GB or more, and kestrel over as many on a laptop's RTX 4060.
- Looped depth whose passes each start again from the loop's entry runs, in the CPU reference and on the GPU in a model of these layers. Refused by
  name: Dory's `recurrent_kv_cache_mode` "last_loop" (the earlier passes reading the last pass's keys and values) and a config whose keys its two
  readers default differently, left unsaid.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
