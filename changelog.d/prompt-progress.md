- A streamed request with `"return_progress": true` (llama.cpp's field) is told how far its prompt has been read: after each chunk of a long prompt, a chunk of no
  choices with `prompt_progress` (`total`, `cache`, `processed`, `time_ms`), rising to the prompt's length before the first words; tokens found in the cache count
  as done at once. The Anthropic stream says it as a `prompt_progress` event, Ollama's as a line with no words. A request that does not ask gets the same bytes as
  before, and the `: waiting` comment stays.
- The chat page shows how much of a long prompt has been read while it waits for the answer.
