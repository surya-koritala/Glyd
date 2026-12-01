- An Intern-S2-Mobius release is described: `glyd-engine intake internlm/Intern-S2-Mobius` reads its config and every tensor of its checkpoint, and
  the CPU reference of the layer kinds computes it. Its layers are the Qwen3.5 layout's, each with its own gated shared expert, and its routers and
  routed experts are four banks of 2,560 beside the layers, each read by every fourth layer and named once in the description. An optional scale a
  channel of each part's output (`layer_scale`, which the release does not have) is described too.
- No GPU runs it yet. `glyd fit`, `run` and `pack` refuse the release by name: a router and experts that several layers read are not an operation of
  the executor, whose selection kernel also takes 1,024 experts at most.
