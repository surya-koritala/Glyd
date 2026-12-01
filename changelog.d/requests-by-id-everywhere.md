- Anthropic (`/v1/messages`), Responses and Ollama requests are found and cancelled by id at `/v1/glyd/requests/ID`, as completions are: the message's
  `msg_...` id, the response's `resp_...` id, and `ollama-` with an Ollama request's `request_id`. A cancel of an Ollama reply that was shifted past the context
  now stops the sequence it runs on.
- `POST /v1/glyd/requests/cancel` cancels every request that runs and answers the status of each.
