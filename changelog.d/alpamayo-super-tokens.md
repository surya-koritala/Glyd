- Alpamayo 2 Super: the repository holds Qwen3-VL's tokenizer, and the model's own tokens are added in code by its readers. Glyd now adds them the
  same way as it loads the tokenizer: the 4,000 trajectory tokens `<i0>` to `<i3999>` (ids 151,669 on) and the 29 special tokens after them
  (`<|traj_history_start|>`, `<|cot_start|>`, `<|question_start|>` ...), and holds the ids to the config's `traj_ids` (a tokenizer on which they
  differ is refused). Before, a prompt that wrote one of them was read as ordinary text, and a reply's id past the base vocabulary had no name.
- Alpamayo 2 Super's trajectory tokens are a prompt's alone: their logits are masked, as vLLM's reader masks them, so a reply never samples one
  (`Head::masked`). A config whose trajectory range leaves the vocabulary is refused. The small model's reference fixture is recorded anew.
- Alpamayo 2 Edge is unchanged: no reader of it is published to take its tokens' names from.
