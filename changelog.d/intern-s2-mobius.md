- An Intern-S2-Mobius release is described: `glyd-engine intake internlm/Intern-S2-Mobius` reads its config and every tensor of its checkpoint, and
  the CPU reference of the layer kinds computes it. Its layers are the Qwen3.5 layout's, each with its own gated shared expert, and its routers and
  routed experts are four banks of 2,560 beside the layers, each read by every fourth layer and named once in the description. An optional scale a
  channel of each part's output (`layer_scale`, which the release does not have) is described too.
- The executor runs a bank held once: a later layer runs the bank's router and experts on its own normed input and adds its own shared expert, and its
  block holds that shared expert alone. The selection kernel takes up to 2,560 experts (it took 1,024). `glyd fit` counts each bank once and plans the
  release at penguin on one GPU that holds it whole (an H100 or an A100 of 80 GB, a DGX Spark); a bank and the layers that read it are not cut over GPUs
  nor kept in the expert cache, and are refused in those words. At kestrel, linnet and wren a save holds each bank's experts a pack an expert (the entry on
  stacked experts).
- A small random model of the layout is a case of the logits checks, of `levelcheck` and of `kindcheck` (`intern`). On a GPU it passes them (CI's
  GPU job); no release of it has been loaded on a GPU.
