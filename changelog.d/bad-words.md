- `bad_words` (vLLM's field), refused before, is read on the chat and completions endpoints: each word is made tokens as vLLM makes them, and its last
  token is taken out of a step's row where the reply so far ends with the rest of it. vLLM's bounds hold, in its words (128 words, 1,024 tokens).
