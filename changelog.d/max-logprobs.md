- `--max-logprobs N` (vLLM's flag; `max_logprobs` in the config file, `GLYD_MAX_LOGPROBS`) sets how many likeliest tokens a request's `top_logprobs`,
  `logprobs` or `prompt_logprobs` may ask for at a place: 20 by default, as before. Past 64 a step of such a request reads the model's whole row. `-1` (the
  whole vocabulary) is refused at the start with why. `/v1/glyd/info` says the cap in `defaults.max_logprobs`.
