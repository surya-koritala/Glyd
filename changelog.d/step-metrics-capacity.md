- `/metrics` has each scheduler step's figures, for a fleet planner: `glyd_step_duration_seconds` and `glyd_iteration_tokens_total` (histograms),
  and the steps' prompt tokens, rows that decode and the KV tokens those rows read (`glyd_step_*_total`); a request's time by phase under vLLM's
  names (`glyd_request_queue_time_seconds`, `_prefill_`, `_decode_`, `_inference_`); sequences sent back by why
  (`glyd_sequences_sent_back_total{reason}`: room, priority, memory, taken_back); and the KV and expert caches' bytes now and as planned. `/stats`
  has the same step figures (`step`, with the last step's) and `sent_back`.
- How many more users fit now: `/v1/glyd/status` has `capacity` (`by_length`: for the longest sequence one holds and for 32,768, 8,192 and 2,048 tokens
  below it, the more sequences of that length the KV cache and the free places hold beside the running ones), and `/metrics` has
  `glyd_capacity_sequences{tokens}` and `glyd_sequences_most`.
