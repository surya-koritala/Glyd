- Nemotron 3.5 Bolt's release (the omni wrapper over a puzzle text model, `nemotron_h_puzzle`) is described: each mixture-of-experts layer its own
  count of experts, their width and how many a token takes, as the config's `block_configs` say a layer, read as the family's readers apply
  them. `glyd fit` and `glyd run` refuse it in words that name the part: the loader of Mamba-2 layers holds one count and one width for every
  layer. The CPU reference computes it; no GPU path runs it yet, and no GPU has run it.
