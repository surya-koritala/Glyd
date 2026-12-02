- `--scheduling-policy fcfs|priority` (vLLM's flag; its `GLYD_` variable and config key, and `glyd service` passes it to each model). `priority` serves
  the waiting requests by each one's `priority` (vLLM's field, read on `/v1/chat/completions`, `/v1/completions` and `/v1/responses`: an int32, the lower
  first, 0 where it is not set), then as they came; where the cache runs out the least preferred running request gives its room back (the newest among
  equals), not the newest; and with `--max-queued-requests` a request that finds the queue full takes the least preferred waiting one's place where it
  is strictly more preferred (that one ends 503 `The request is aborted by a higher priority request.`, SGLang's words). `fcfs`, the default, is the order
  of before, and a `priority` other than 0 is refused 400 in words, as vLLM documents. `/v1/glyd/info` (`info_version` 11) says the policy as
  `limits.scheduling_policy`.
