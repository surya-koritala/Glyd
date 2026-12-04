- Tool calls are held to their tools' schemas in every family's markup that has a grammar (the XML of Qwen3.8, GLM-5.3, DeepSeek-V4's DSML, Muse's
  ATEM, Kimi-K3's tags, Gemma 4's own syntax, and rows derived from a template), the calls a model makes of its own accord too: the grammar starts at a call's opening mark
  and lets go at its close, so the reply's free text is not masked, and each of several calls is held anew. Muse's and Kimi-K3's forced calls are held
  now (Kimi-K3's with each call's `index` written as 1). A held call of Kimi-K3's own accord (`tool_choice` auto) is not looked for inside its
  think channel: the tools' mark written there starts no grammar. Gemma 4's calls have an entry of their own.
- `--tool-strict off|forced|all` (`tool_strict` in the config file, `GLYD_TOOL_STRICT`) sets how strictly calls are held: `forced` (the default) holds
  the calls `tool_choice` forces, and others where a tool says `"strict": true`; `all` holds every call, but where every tool says `"strict": false`;
  `off` holds none. `/v1/glyd/info` says the level in `tool_calls.strict`.
- A forced call of GLM-5.3 with a text parameter is held to the end of its value as GLM-5.3 writes it (with no new line after it): before, the grammar
  waited for a new line that never came.
