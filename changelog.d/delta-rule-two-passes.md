- Part of #138. Faster on GeForce RTX 40, L4, L40S and Hopper (H100, H200) GPUs: prompts of the families with linear attention by the gated delta rule (Qwen 3.5, 3.6, 3.8 and 4). The part of the rule that does not depend on the state is
  computed for all of a pass's tokens at once, and the rest on the GPU's tensor cores.
- Part of #138. A model file whose linear attention has value heads that do not share its key heads evenly is refused by name before anything runs.
