- Alpamayo 2's text model runs: NVIDIA's driving policies Alpamayo 2 Edge and Super (`alpamayo2_edge`, `alpamayo2_super`) are a family of the
  described layers, so `glyd fit`, `run` and `serve` take them at penguin, kestrel, linnet and wren on one GPU, loaded by the dense loader. What runs
  is the text model of the policy's vision-language model: Edge's is Cosmos3-Edge's (an MLP of relu(x)^2 with no gate), Super's Qwen3-VL's (Qwen3's
  layers with their q and k norms); each M-RoPE runs as the plain rotary, which it is at a text token's one position. The vision tower and the action
  expert are not read: the model reads no images and writes its trajectory only as tokens. A config's text model may sit in a policy's `vlm_config`.
- `glyd fit` sizes Alpamayo 2 as that text model: Edge's 3.9 GB of bf16 (of 5.3 GB of files) at 2.65 GB at penguin, 1.60 at kestrel, 1.36 at linnet
  and 1.11 at wren, penguin over 32,768 tokens on a GPU of 16 GB or more; Super's 65.6 GB (of 71.6 GB) at penguin on an H100 and at wren on an RTX
  4090 or an L4.
- Small random models of both are cases of the logits checks (recorded on the CPU reference) and of `kindcheck` (`alpamayo-edge`, `alpamayo-super`). On a
  GPU both pass the logits check and `kindcheck` (CI's GPU job); no release of them has been loaded on a GPU.
- Alpamayo 2 Super's repository holds Qwen3-VL's tokenizer, and the model's own tokens are added in code by its readers. Glyd adds them the same
  way as it loads the tokenizer: the 4,000 trajectory tokens `<i0>` to `<i3999>` (ids 151,669 on) and the 29 special tokens after them
  (`<|traj_history_start|>`, `<|cot_start|>`, `<|question_start|>` ...), and holds the ids to the config's `traj_ids` (a tokenizer on which they
  differ is refused). Its trajectory tokens are a prompt's alone: their logits are masked, as vLLM's reader masks them, so a reply never samples
  one (`Head::masked`). A config whose trajectory range leaves the vocabulary is refused. Alpamayo 2 Edge's tokens are not added: no reader of it
  is published to take their names from.
