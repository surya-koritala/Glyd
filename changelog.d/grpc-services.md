### Added

- gRPC for routers: `glyd serve MODEL --grpc-port N` also serves the gRPC services routers speak to their engines, on vLLM's published messages
  (`vllm.Inference`, `vllm.Control`: NVIDIA Dynamo's sidecar is a client of them) and Shepherd Model Gateway's (`vllm.grpc.engine.VllmEngine`), with gRPC's own
  health service. Requests take their place in the same queue as the HTTP API's, under the same key, bounds and certificate; a router reads the
  server's load, its tokenizer and its cache's events there too. What changes the server is refused there.
- `bad_words_token_ids` (words a reply may not write, as token ids) and `reasoning_ended` (what a prompt whose chat template was applied elsewhere left open of
  the thinking) on chat and completions; with `return_token_ids`, each choice's `stop_reason`, and with `logprobs` its `token_ranks`.

### Fixed

- `/inference/v1/generate`: a stream carries the log-probabilities its request asks for, and `stop_reason` says the stop string or token that ended a reply
  (it was always null).
- `--kv-events-zmq` and `--kv-events-replay`: a batch carries the data-parallel rank (0) after its events, as vLLM's does. Dynamo reads no batch without it.
- JSON given as text inside a request's strings (a schema, a tool call's arguments) is counted in the memory held for requests before it is parsed.
- `prompt_logprobs`: a token that is not among the likeliest listed has its rank among the 64 the GPU gives of a place, and past those the least it can be (65).
