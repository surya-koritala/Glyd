- Nemotron 3.5 Bolt's release packs as downloaded. In 0.36.0 `glyd prepare` and `glyd serve` of `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16`
  stopped after five seconds at every lossy level with `config.json: no num_hidden_layers`, though `glyd fit` on the same files said the level
  loads: the release's `llm_config` lists its 88 layers (`layers_block_type`, `block_configs`) and does not count them, the packer asked for the
  count by its key, and the small random model the GPU job packs wrote the key. The planner, the packer and the loaders now read the count one way
  (the key, else the family's own name for it, else the length of the list of layers; `block_configs` alone gives it too), and the GPU library's
  own packer counts a list as well. A test plans the pack of the release's own config.json and tensor header, as downloaded, at kestrel, linnet
  and wren; the random model of this layout has the release's shape now (no `num_hidden_layers`), so the GPU job packs and loads a config
  without the key.
