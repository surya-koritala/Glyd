- The operator bounds a model's requests: `--max-in-flight N` (the 8,192 requests in flight, now an option), TGI's `--max-concurrent-requests N` (429
  `Model is overloaded` at once), SGLang's `--max-queued-requests N` and vLLM's `--max-queued-tokens N` (`--max-num-queued-tokens`) (503 in their words),
  and SGLang's waiting and running bounds as `--waiting-timeout SECS` and `--running-timeout SECS` (a sequence past one is ended, 503 in SGLang's words).
  None is set by default but the requests in flight. A refusal carries `Retry-After: 1`, is in the shape of its API, and is counted in
  `glyd_requests_refused_total` by its own reason (`concurrency`, `queue_full`, `queued_tokens`, `waiting_timeout`, `running_timeout`). Each has its
  `GLYD_` variable and config key, `glyd service` passes them to each model, and `/v1/glyd/info` (`info_version` 10) says them in `limits`.
