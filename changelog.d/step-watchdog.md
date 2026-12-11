- A step watchdog: a scheduler step that runs past `--watchdog-timeout SECS` (300 s, or twenty times the plan's predicted step where that is longer; 0: off)
  ends the server with exit status 5 for its supervisor to start it again, after `/ready` answers 503 `stuck` and the crash record is written. `/metrics` has
  `glyd_step_seconds` and `glyd_watchdog_bound_seconds`.
- `GET /health_generate` runs one probe at a time and keeps its answer for 5 seconds, so frequent probes add no work; it answers 503 at once, with how
  long, where a step in flight has run 20 seconds or more.
