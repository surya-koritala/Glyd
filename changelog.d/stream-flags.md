- vLLM's streaming flags: `--stream-interval N` (a streamed delta every N tokens where a request names no `stream_interval`, every API's streams),
  `--enable-force-include-usage` (every stream has the usage, at its end and in each chunk) and `--sse-keep-alive-interval SECS` (the seconds of a chat or
  completions stream's silence before a `: waiting` comment: 1 where not set, as before; 0 for none). And `--fingerprint-mode full | hash | custom | none`
  with `--fingerprint-value TEXT`: what a reply's `system_fingerprint` is (`full` where not set, as before; `none` writes null). Each has its `GLYD_`
  variable and config key, and `glyd service` passes them to each model.
