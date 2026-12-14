- The Responses API's store of responses is off unless the operator turns it on (`--responses-store N`; 0 where not given, as vLLM's and
  SGLang's are): keeping users' conversations is the operator's choice. Before, it kept 1,024 by default. With it off, `store` is false in every
  response, `previous_response_id` is 404 and `background` 400, each saying so.
- The Responses API runs a request in the background (`background: true`, as vLLM does): it is answered at once `queued`, read by its id
  as it stands (`in_progress`, then `completed`, `incomplete`, `failed` or `cancelled`), and `POST /v1/responses/ID/cancel` stops it. It
  needs the response to be stored, and is not streamed; at most 256 run at once, 64 under one key the server verified and 16 from one
  client's address (an IPv6 one by its /64), and its bytes, with the turns it goes on from and its prompt, count toward
  `--responses-store-bytes` from before it runs.
- A stored response that a bound let go is answered 404 with which bound (`--responses-store-ttl`, or the room of newer responses), to a
  read and to `previous_response_id`; another key is told nothing more than for an id never given.
- `/metrics` says what the store of responses holds and what its bounds let go: `glyd_responses_stored`, `glyd_responses_stored_bytes`,
  `glyd_responses_background`, `glyd_responses_evicted_total{why}`.
- The docs say what a continued response reuses (the earlier turns' KV blocks, through the prefix cache) and that with several replicas
  a conversation's requests must go to the replica that answered it.
- `previous_response_id` goes on from at most 32 bytes of turns a token of the context (at least 64 KiB): a longer chain is refused (400)
  before it is read. Its turns are shared with the store, not copied.
