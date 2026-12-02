- The Responses API keeps its finished responses (OpenAI's `store`, true where a request does not say): `previous_response_id` goes on from one (its
  turns, then the new input, as one chat request: the KV prefix cache finds the earlier turns' blocks), and `GET /v1/responses/{id}`,
  `GET /v1/responses/{id}/input_items` and `DELETE /v1/responses/{id}` answer in OpenAI's shapes (`POST /v1/responses/{id}/cancel` says a response that
  was not run in the background cannot be cancelled, as vLLM does). `store: false` keeps nothing. In memory only, and bounded where vLLM's store is not:
  `--responses-store N` responses (1,024; 0 keeps none), `--responses-store-bytes N` of their text (256 MiB) and `--responses-store-ttl TIME` since one
  was last used (30m), the one used longest ago going first; each has its `GLYD_` variable and config key, and `glyd service` passes them to each model.
  A response is found only with the bearer key that made it, and its id is 128 random bits. `conversation`, `background` and `item_reference` are still
  refused. `/v1/glyd/info` (`info_version` 12) says the bounds in `limits`.
