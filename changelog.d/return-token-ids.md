- `return_token_ids` (vLLM's field), refused before, is read on the chat and completions endpoints: the reply carries its tokens' ids (`token_ids`, the end
  token that ended it last, as many as `completion_tokens`) and its prompt's (`prompt_token_ids`), whole and streamed, where vLLM places them.
