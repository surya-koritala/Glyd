- A reply held to a grammar (`response_format`, `structured_outputs`, `guided_*`, `grammar`) on a model that thinks first now thinks before its answer: no
  mask while it thinks, and the grammar holds from the token after the closing mark (`</think>`), so the reply has `reasoning_content` and an answer valid
  against the schema; a thinking budget bounds the wait. Before, the thinking was closed in the prompt. Kimi-K3 thinks by its template's default: after
  `<|close|>think<|sep|>` the server writes `<|open|>response<|sep|>` and the grammar holds from there. Muse thinks unless told not to: the prompt opens
  its message to itself, and after `<|eom|>` the server writes `<|start|>assistant to=user<|message|>`. Gemma 4 thinks where the request turns thinking
  on: the prompt opens its thought channel, as its own template does after a tool's answer. Not so: thinking turned off (`enable_thinking: false`,
  `--no-think`), a forced tool call, a prompt that does not open the thinking, `structured_outputs.enable_in_reasoning`, and Inkling, whose held reply
  begins in a text block the prompt opens.
- Fix: a Muse reply held to a grammar from its first token had no text (the answer followed no message head). The prompt now begins the message to the user.
- A schema or grammar that fails to compile is kept in the grammar cache with its reason: the same one asked for again is refused without a compile.
  `/metrics` counts the compiles (`glyd_grammar_compiles_total{outcome}`) and the grammars found in the cache (`glyd_grammar_cache_hits_total`).
- Kimi-K3's, Gemma 4's and Muse's were checked on the test engine with each family's own chat template and a test tokenizer that has the family's marks as
  tokens of their own. Not run with a loaded model or the families' own tokenizers.
