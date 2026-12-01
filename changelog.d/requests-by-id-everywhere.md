- Anthropic (`/v1/messages`), Responses and Ollama requests are found and cancelled by id at `/v1/glyd/requests/ID`, as completions are: the message's
  `msg_...` id, the response's `resp_...` id, and `ollama-` with an Ollama request's `request_id`. A cancel of an Ollama reply that was shifted past the context
  now stops the sequence it runs on. SGLang's `/abort_request` ends them too, by id and with no `rid` (an Ollama request by its own `request_id`).
- `POST /v1/glyd/requests/cancel` cancels every request that runs and answers the status of each; it is held as `/abort_request` with no `rid` is (this
  computer's own address and the account's secret in `X-Glyd-Auth`). vLLM's routes of a kept response (`/v1/responses/{id}`, `.../cancel`) are 501 with where
  a running one is found.
