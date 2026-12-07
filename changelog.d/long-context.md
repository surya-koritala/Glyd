- A context longer than 40,960 tokens: the plain dense family (Llama, Mistral and Qwen layouts) was held to 40,960 tokens
  whatever the model's own limit, and now takes `--context N` up to the model's limit like every other family, its keys and
  values counted in the plan (`glyd fit MODEL --context N` says what it takes, or that it does not fit). A context past the
  model's own limit is still refused, with the limit in the message. Seen on an RTX 4080 SUPER (16 GB): LFM3-1.7B served at
  `--context 131072` found a fact planted at the start of a 102,789-token prompt and of a 127,534-token one (first token after
  9.5 s and 13.3 s), in 4.5 GiB of the card for one user (#181; `benchmarks/gpu/rtx4080s-long-context-2026-12-07`).
