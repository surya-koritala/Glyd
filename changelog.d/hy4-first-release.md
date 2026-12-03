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
- The executor does not run it yet: `glyd run` and `glyd fit` refuse the model in the indexer's name at every level. What is missing is the
  indexer's rotary on a head's trailing channels in the latent attention's indexer operations (they turn the first), a layer that takes another's
  picks in the lowering of streams that do not mix, and the positions' bound in the planner and the loader where the epsilons differ. No GPU has
  run any part of it; its logits case is the CPU reference's alone, and the GPU job skips it by name.
- A config of this type that sets a key of Hy4 Flash's own (the compressed indexer, the sliding layers, the n-gram memory, the drafter, the norms
  after a block) is refused by that key. The wrapper `hy_v4_vl` is read by the same builder; no release of it has been read against it.
