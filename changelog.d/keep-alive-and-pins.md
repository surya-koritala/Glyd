- `glyd service` honours a request's `keep_alive` (Ollama's field: `"10m"`, a number of seconds, 0, or a negative for no end) for the model it names, from that
  request on; a request with none gives the model its own again (its section of the config file, else `--keep-alive`). Two models told different times unload
  at their own times.
- Ollama's `/api` requests now go through `glyd service` to the model they name. A chat with no messages, or a generate with no prompt, loads the model and runs
  nothing; with `keep_alive: 0` it unloads the model and loads nothing. `GET /api/ps` on the service lists each loaded model with its own `expires_at`.
- `glyd service pin MODEL` and `glyd service unpin MODEL` pin a model while the service runs (beside `pin = true` in the config file): a pinned model is never
  unloaded when idle, nor to make room for another, nor by a request's `keep_alive: 0`; `glyd stop` still unloads it.
- `glyd ps` shows `pinned` or `never` where a model does not unload by time, and `/v1/glyd/service` gives each model's `keep_alive_secs`, `expires_at` and
  `pinned`.
