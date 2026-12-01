- A reply held to a grammar (`response_format`, `structured_outputs`, `guided_*`) on a model that thinks first now thinks before its answer: no mask while it
  thinks, and the grammar holds from the token after the closing mark (`</think>`), so the reply has `reasoning_content` and an answer valid against the schema.
  Before, the thinking was closed in the prompt. Thinking turned off (`enable_thinking: false`, `--no-think`), a forced tool call, Kimi-K3, and a prompt that
  does not open the thinking are as before; a thinking budget bounds the wait.
- A schema or grammar that fails to compile is kept in the grammar cache with its reason: the same one asked for again is refused without a compile.
  `/metrics` counts the compiles (`glyd_grammar_compiles_total{outcome}`) and the grammars found in the cache (`glyd_grammar_cache_hits_total`).
