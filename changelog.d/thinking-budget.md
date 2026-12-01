- A request can bound its reply's thinking: `thinking_token_budget` (vLLM's field; llama.cpp's `reasoning_budget_tokens` and `thinking_budget_tokens` too), and
  the Anthropic API's `thinking.budget_tokens`. After that many tokens of thinking the server puts the family's closing reasoning mark in the reply and the
  model goes on to its answer. `--reasoning-budget N` (and `reasoning_budget` in the config file, for each model) sets the server's default; 0 is no thinking.
  A model with no reasoning marks takes the field and ignores it; a request with no budget is answered as before.
- The usage of a chat reply says the thinking's share of its tokens (`completion_tokens_details.reasoning_tokens`; `output_tokens_details.reasoning_tokens`
  in the Responses API) on a model whose thinking the server follows.
