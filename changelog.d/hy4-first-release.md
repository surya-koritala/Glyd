- Hy4's first release (`hy_v4`, and under its vision-language wrapper `hy_v4_vl`: Hy4-preview) is described, where it was refused by name: Hunyuan's
  latent attention with a sink a head on four streams that do not mix, a dense MLP in the first layer and sigmoid-routed experts in the others, with
  no norm after a block and no latent around the experts. Its indexer is a new option of the indexer kind: a key a token and queries from the query
  latent, each with its trailing `qk_rope_head_dim` channels turned, where the kind turned a head's first channels; the best `index_topk` tokens are
  kept, and a layer whose `indexer_types` entry is "shared" holds no indexer and takes the picks of the last "full" layer before it. Every tensor of
  the release is read but its draft layer's (`model.mtp_layers.`, which holds the same indexer and which no reader runs), and every shape is the
  checkpoint's. The CPU reference computes it, and a small model of it has a reference fixture (`hy4`).
- The family's readers norm the indexer's keys at two epsilons, transformers at `rms_norm_eps` and vLLM at 1e-6. The description holds
  transformers', and where the config's epsilon is not 1e-6 (the release's is 1e-5) it names the other: the two read the same while the indexer keeps
  every key, the first `index_topk` positions (2,048 in the release), and the CPU reference refuses a position past them in words. A config whose
  epsilon is 1e-6 has no such bound.
- The executor runs it at penguin (`glyd run`, `glyd serve`): the lowering of the latent attention on streams that do not mix takes its indexer. The
  indexer's rotary turns the trailing channels of each query head and of each key by the launches that turned a head's first, at the channels'
  offset (no kernel changed); a layer whose indexer is shared holds none and attends to the picks of the last layer with one of its own, which a
  split of the layers over GPUs keeps in its stage (a cut between them is refused in words). The draft layer stays left by name.
- Where the two epsilons differ, the model runs within the positions where its indexer keeps every key and no further: the lowering makes its tables
  for those positions, the loader refuses a longer context in the words of the two epsilons, and `glyd fit` plans within them and says so (the
  release: 2,048 tokens of context).
- A GPU ran it (an RTX 4080 SUPER, the small model, whose epsilon is 1e-6 and whose indexers keep 12 tokens, so that they pick): `kindcheck` holds
  each block to the CPU reference (the latent attentions within 8.8e-3 of the reference's largest value under a bound of 2e-2, the indexers' picks the
  reference's on every row of the same input, on the layers with an indexer and those that take another's); `logitscheck` holds its logits to the
  reference's fixture on the engine's own choices; `usercheck` at four sequences gives each reply as alone, token for token. The release itself has
  not been run, nor a position past its bound.
- A config of this type that sets a key of Hy4 Flash's own (the compressed indexer, the sliding layers, the n-gram memory, the drafter, the norms
  after a block) is refused by that key. The wrapper `hy_v4_vl` is read by the same builder; no release of it has been read against it.
