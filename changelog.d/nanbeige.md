- Looped depth runs: a model whose layers run more than once over the same weights, pass after pass. A description says which layers loop, how many
  passes, and what is done to the residual between them. The engine holds the looped weights once, on disk and on the GPU, and keys and values for each
  pass. It is in the CPU reference and on the GPU, where it uses kernels the engine already had (no kernel changed).
- A Nanbeige release is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one GPU, loaded
  by the dense loader. Its Llama layers run `num_loops` times, with the final norm between passes unless `skip_loop_final_norm` is set.
- `glyd fit` sizes Nanbeige4.2-3B from its description, 8.3 GB of bf16 as released: 5.6 GB at penguin, 3.4 GB at kestrel, 2.9 GB at linnet and 2.4 GB
  at wren. A token's keys and values are 180,224 bytes, twice a model of its 22 layers with no loop. It plans penguin over 32,768 tokens on a GPU of
  16 GB or more, and kestrel over 14,477 tokens on a laptop's RTX 4060.
- A description can loop a section of the layers as well as all of them. A loop runs in the layouts whose entries say so (plain pre-norm layers of
  one attention and one MLP, as here; Dory's; the GLM layout's latent attention; Inkling 2 Mini's). Refused by name: a loop in any other layout,
  passes that share the last pass's keys and values, and a loop over layers with a mixer's state.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- `glyd-engine intake` names looped depth as a kind the engine has, and says a release's passes.
