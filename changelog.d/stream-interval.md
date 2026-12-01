- `stream_interval` (vLLM's request field), refused before, is read on the chat and completions endpoints: a streamed reply sends a delta every N tokens, the
  first token's at once and the rest with the last chunk, the same text as before. Below 1 is refused in vLLM's words.
