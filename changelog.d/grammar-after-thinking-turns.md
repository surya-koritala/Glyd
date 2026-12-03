- A reply held to a grammar (`response_format`, `structured_outputs`, `guided_*`, `grammar`) now thinks first on Kimi-K3, Gemma 4 and Muse too, as on the other
  families: no mask while it thinks, the grammar from the token after the closing mark, `reasoning_content` and an answer the grammar holds; a thinking budget
  bounds the wait. Kimi-K3 thinks by its template's default: after `<|close|>think<|sep|>` the server writes `<|open|>response<|sep|>` and the grammar holds
  from there. Muse thinks unless told not to: the prompt opens its message to itself, and after `<|eom|>` the server writes `<|start|>assistant
  to=user<|message|>`. Gemma 4 thinks where the request turns thinking on: the prompt opens its thought channel, as its own template does after a tool's answer.
  Thinking turned off, a forced tool call, and `structured_outputs.enable_in_reasoning` are as before.
- Fix: a Muse reply held to a grammar from its first token had no text (the answer followed no message head). The prompt now begins the message to the user.
- Checked on the test engine with each family's own chat template and a test tokenizer that has the family's marks as tokens of their own. Not run with a loaded
  model or the families' own tokenizers.
