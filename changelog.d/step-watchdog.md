- A step watchdog: a scheduler step that runs past `--watchdog-timeout SECS` (300 s, or twenty times a pass of the whole context at the rate prompts run
  here, where that is longer; 0: off) ends the server with exit status 5 for its supervisor to start it again, after `/ready` answers 503 `stuck` and the
  crash record is written. `/metrics` has `glyd_step_seconds` and `glyd_watchdog_bound_seconds`.
- An embedding, rerank, score or classify request takes at most `--max-client-batch-size` inputs (2,048) and `--max-client-batch-tokens` tokens of them
  (300,000); past either it is answered 413.
- `GET /health_generate` runs one probe at a time and keeps its answer for 5 seconds, so frequent probes add no work; it answers 503 at once, with how
  long, where a step in flight has run 20 seconds or more.
