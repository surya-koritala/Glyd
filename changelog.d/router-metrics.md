- `/metrics` has what a router compares engines by: `glyd_queue_prompt_tokens` (prompt tokens still to run before their first tokens),
  `glyd_queue_prefill_seconds` (an estimate of their time at the rate prompts have run at) and `glyd_batch_tokens` (the tokens running sequences hold), and
  `glyd_sequences_preempted_total` and `glyd_sequences_swapped_total` (in `/stats` before, not in `/metrics`).
- `glyd_requests_refused_total` has a `reason` label beside `code`: `key`, `origin`, `secret`, `host`, `timeout`, `body_size`, `header_size`, `malformed`, and
  a 503's limit (`draining`, `in_flight`, `connections`, `bodies`, `threads`). A query that sums by `code` reads as before.
