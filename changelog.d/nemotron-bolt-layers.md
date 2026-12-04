- Nemotron 3.5 Bolt's layout is taken by the Nemotron-H path: `glyd fit` and `glyd run` take `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` (the omni
  wrapper over a puzzle text model, `nemotron_h_puzzle`) at penguin, kestrel, linnet and wren, each mixture-of-experts layer by its own count of
  experts, their width and how many a token takes, as its `block_configs` say a layer. Before, it was refused in words. The family's reader holds
  those three numbers a layer (the latent, the shared expert and the router's scale are the model's), and the loader's packs, a layer's router and the
  developer checks read them a layer. On a GPU its small model below passes its checks (an RTX 4080 SUPER, and the L4 of CI's GPU job); no release of it has been loaded on a GPU.
- The expert cache is planned a layer by its own experts where a model's layers differ: a place of a layer is an expert of that layer's bytes, a layer
  of no more experts than the cache has places holds them all on the GPU, the GPU's bytes are counted a layer, and every expert's bytes are their sum.
  A model whose layers are all alike is planned and saved as before, to the byte. In a plan's JSON `experts_per_layer` is then the most a layer has.
- The hummingbird level is refused in words for a model whose layers of experts are not all alike: its packer's export, its directory's index and its
  places hold one count and one width for every layer.
- A recorded header (`glyd-engine intake REPO --record DIR`) holds a group of tensors for each count of experts where a model's layers do not all have
  the same count; before, one group held the most, and gave a layer of fewer experts tensors it does not have. Headers recorded before read the same.
  Bolt's header is a fixture: 28,725 tensors, 139.5 GiB, every tensor its description reads there at its shape, the tower and its projector left by
  name.
- `glyd fit` sizes Bolt from its header as the text model it runs (74.0 billion parameters, 9.6 billion of them read a token): 99.3 GiB at penguin,
  56.4 GiB at kestrel, 47.7 GiB at linnet and 41.0 GiB at wren. An H100 or an A100 of 80 GB holds kestrel, linnet and wren whole over 32,768 tokens;
  eight H100s hold penguin in eight stages, and a DGX Spark holds it whole. An RTX A6000 holds wren whole and runs kestrel and linnet with 279 and 372
  places a layer; an RTX 4090 runs linnet and wren with 126 and 144 places a layer and an RTX 4080 SUPER with 61 and 65, their experts in the
  computer's memory (42.4 and 34.7 GiB), where the preset has that much free. The parameters a token reads are counted a layer, each layer's own count
  a token of its own experts.
- A small puzzle model under the omni wrapper (layers of 16, 24 and 12 experts, 1,856 and 1,280 wide, 6, 4 and 5 a token, Mamba-2 and attention layers
  between) is a case of the logits checks, of `levelcheck` at kestrel, linnet and wren and of `kindcheck` (`nemotron-puzzle`), its fixture the CPU
  reference's; `glyd-engine nhrandom OUT --puzzle` makes it, and the GPU job runs `nhtoy` and `nhoffload` (the expert cache at 3, 8 and 14 places a
  layer) on it. The case is held on its routers' choices, as the other cases with free routers are: its reference leaves choices within 1e-3 of the
  next expert, which a bf16 engine takes either way (an L4 and an RTX 4080 SUPER each did, a row 2e-3 and 8e-3 of KL from the reference's own
  choices), and the engine is within the kind's bound of the reference taking the engine's choices, each of them the reference router's own on the
  engine's input. Its kestrel threshold from penguin is its own (KL mean 6.5e-3, max 4e-2), since a lossy level takes some of those choices another
  way than penguin does.
