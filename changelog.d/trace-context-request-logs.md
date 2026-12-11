- A caller's `tracestate` goes on with its `traceparent` into the request's spans, which carry the request's id (`gen_ai.request.id`); `glyd service`
  passes both, and the request's id, to the model's server.
- Every answer carries `X-Request-Id`, the refusals before a request is read whole and `glyd service`'s own answers included, and the access log's line
  says the request's tokens (`tokens=412/96`) and is written for those refusals too.
- `--enable-log-requests` and `--enable-log-outputs` (vLLM's flags, off by default) write each request's and answer's body on the standard error, cut at
  `--max-log-len` characters (2,048). They hold the users' text; no header is ever written.
