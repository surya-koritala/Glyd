- The scheduler's settings as options, each off unless set: vLLM's `--max-num-active-seqs N` (fewer sequences run at once than `--users`),
  `--long-prefill-token-threshold N` (a prompt's tokens in a step where another sequence is there), `--prefill-schedule-interval N` (prompts run in one
  round of every N while a sequence decodes), and TensorRT-LLM's `--batch-wait-timeout-ms N` (new requests start together once as many wait as there are
  places, or after N ms). Each has its `GLYD_` variable and config key, and `glyd service` passes them to each model.
