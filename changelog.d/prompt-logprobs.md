- `prompt_logprobs: N` on the completions and chat APIs: the log-probability of each of the prompt's tokens after the first and the N likeliest at its place, in
  vLLM's shape (a plain completion's in each choice, a chat's in the reply, `null` first; each token with its `logprob`, `rank` and `decoded_token`). The
  prompt is read whole, a token a step, since a cached block holds no logits; a streamed request that asks is refused.
- A plain completion's `echo` with `logprobs` no longer answers 400: its log-probabilities list the prompt's tokens first, by the same path.
- `--return-tokens-as-token-ids` (`GLYD_RETURN_TOKENS_AS_TOKEN_IDS`, `return_tokens_as_token_ids` in the config file, a model's section too) names every
  log-probability's token `token_id:N` where a request does not say otherwise; `/v1/glyd/info` says it in `defaults.return_tokens_as_token_ids`
  (`info_version` 6).
