- `glyd serve` returns a prompt's token ids: `POST /v1/glyd/tokenize` with `"return_tokens": true` answers `tokens` (the ids the engine runs for
  the request) beside the count, each token's string with `"return_token_strs": true`, and a chat's rendered prompt in `prompt`. Without it the
  answer is the count alone (`prompt_tokens`, `max_model_len`), as before.
- `POST /v1/glyd/detokenize` turns a list of token ids back into text.
- The same endpoints answer at `/tokenize` (always with the ids), `/detokenize` and `/apply-template` for programs written for vLLM and
  llama.cpp (`content`, `add_special` and `with_pieces` are read). All of them are behind the API key, as `/v1` is.
