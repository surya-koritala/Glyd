- `glyd service --max-queue N` (Ollama's `OLLAMA_MAX_QUEUE`): the most requests that wait for their model, to be loaded or for room; the next is answered
  503 at once in Ollama's words. `--busy-timeout SECS` (LocalAI's watchdog): a model whose oldest request has run that long is ended and loaded again by
  the next request. Neither is set by default. Each has its `GLYD_` variable and config key.
