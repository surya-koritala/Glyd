- `glyd render --engine URL[,URL...]` serves the API of `glyd serve` with the model running in other processes: it needs no GPU, holds the tokenizer, the
  chat template and the readers of tool calls and reasoning, and sends token ids to engines started with the new `glyd serve MODEL --engine-api`. Both sides must be
  the same release. Images, audio and LoRA adapters are refused there for now (#597).
