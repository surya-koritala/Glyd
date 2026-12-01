- `logprob_token_ids` (vLLM's field), refused before, is read with `logprobs` on the chat and completions endpoints: each place's log-probabilities list the
  chosen token's, then the ids asked for, in place of the likeliest. vLLM's checks hold, in its words (at most 256 ids, each in the vocabulary).
