- `glyd serve` answers routes other servers' clients call, in their shapes and behind the key: SageMaker's `POST /invocations` (a body with `messages` is a chat,
  one with `prompt` a completion; an embedding's `input` is 501) and `/ping` (open, as `/health`), vLLM's `GET /load` (`{"server_load": N}`, the requests in
  flight) and `GET /tokenizer_info` (the special tokens, the context, the added tokens and the chat template), SGLang's `GET /health_generate` (one token run
  through the engine: 200, or 503 when it does not come in 20 s), TGI's `POST /chat_tokenize` (the templated chat and each token's text and byte range), and
  SGLang's `POST /abort_request`.
- `POST /abort_request` with a `rid` cancels that request as `/v1/glyd/requests/ID/cancel` does; with no `rid`, or `abort_all: true`, it ends every running
  request, and is then held as `glyd stop` is: from this computer's own address, carrying the account's secret in `X-Glyd-Auth` (403 otherwise).
- `glyd service` answers `/ping` and `/load` itself, passes `/invocations` and `/chat_tokenize` to the model the body names, and passes an abort to every loaded
  model (an abort of all carries the account's secret, and the service signs it for each model's port).
