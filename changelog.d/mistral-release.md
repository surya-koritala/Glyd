- A Mistral Large release runs: `glyd fit`, `run` and `serve` take it at penguin, on the engine's executor, its layers cut over a machine's GPUs and
  its experts in the computer's memory where the GPUs do not hold them. Its FP8 matrices, whose fp32 block scales are stored under Mistral's own name
  (`X.qscale_weight`), are read by the name its description gives them and held as released: every product as the library's FP8, the indexer's query
  product as its codes with their scales, the experts and the shared MLP as released, in the expert cache too. Its files, a consolidated checkpoint
  (`consolidated.safetensors.index.json` and its `consolidated-*.safetensors` shards), are read by their index as transformers' form is.
- `glyd fit` plans a Mistral Large release from its files' headers: 1,060.5 GB of files (3.4 GB of them its vision encoder and 4.2 GB its draft
  model, neither of which it reads), 2,098.7 GB in bf16. On a machine of eight H100s with 1.8 TB of memory it plans penguin, its layers on two GPUs
  and its experts (958.7 GiB) in the computer's memory; one GPU of 80 GB with 200 GB of memory, or a GPU of 16 or 24 GB, holds none.
- A small Mistral Large model in the release's stored form is read as released at penguin and to the same bytes as its bf16 twin at the block levels,
  on the host, and is a case of the logits checks and of `kindcheck` (`mistral-released`), held to the CPU reference on its routers' choices and its
  indexers' picks. No GPU has loaded a release yet; it runs without drafting.
- `glyd fit` counts a tower's and a drafter's tensors apart from the model's layers where their names hold `layers.` (a vision tower's
  `vit.layers.N`, a drafter's `dfly_layers.N`) and where a tower's names say no `vision` (a patch merger's, Ling's projection of its tower's features).
