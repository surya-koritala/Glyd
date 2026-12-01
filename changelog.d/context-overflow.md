- A chat longer than the context is answered through Ollama's API (`/api/chat`, `/api/generate`) with its oldest turns dropped, where before it was refused:
  whole turns, the oldest first, the system prompt and the newest turn always kept, a tool call never parted from its result. `"truncate": false` refuses it as
  before. The last line says what was dropped (`"truncated": {"messages": M, "tokens": N}`), and `prompt_eval_count` counts the prompt as it ran.
- The OpenAI and Anthropic APIs still refuse such a chat unless the request asks: `truncate_prompt_tokens` (vLLM's field: -1 for as much as fits, or a number of
  tokens) and, for a plain prompt, `truncation_side`, which were refused before; the Responses API takes `"truncation": "auto"`. The reply then says what was
  dropped in the same `truncated` field.
- Ollama's `"shift": true` (off unless asked for) lets a reply go on past the context's end: the oldest half of what the model has read after the system prompt
  is dropped and the rest read again. This changes what the model has read; the last line says the tokens dropped (`shifted_tokens`).
