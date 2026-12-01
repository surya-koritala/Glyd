- Every streamed reply's head (chat and completions, Messages, Responses, Ollama's lines) says `X-Accel-Buffering: no`, so nginx and proxies like it pass
  each event on as it comes, and carries `X-Prompt-Tokens` and `X-Validation-Time` (milliseconds to make the prompt), TGI's names.
