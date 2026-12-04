- A key a config of one of the new families leaves unsaid is the family's own class's value where the engines that serve the family take it, and
  is refused in words where the family's readers disagree. No released config is read differently.
  - LongCat-Flash: `rope_theta` 10,000,000 and `zero_expert_num` 256.
  - Alpamayo 2 Super: `rope_theta` 500,000 and `head_dim` 128. Alpamayo 2 Edge and Cosmos3-Edge: `head_dim` 128 where unsaid, hidden / heads
    where null.
  - Inkling: with `dense_intermediate_size` and no `intermediate_size`, experts 24,576 wide.
  - Hunyuan: `swiglu_limit` 10 on the routed experts, the default of every reader of the family.
  - dots3.note refuses `use_dsa: false` beside layers named `indexed_attention`, a `rope_parameters` not keyed by layer type, a `rope_scaling`, and
    two keys of the shared experts' width that disagree.
  - Ricursive requires `hidden_size`, `num_hidden_layers`, `num_attention_heads` and `intermediate_size`, and refuses a `sliding_window` of 0.
  - Nanbeige requires `num_loops` and `rope_theta`, and refuses `attention_bias: true`.
