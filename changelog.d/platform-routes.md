- `glyd serve --platform-routes vertex,kserve` turns on the routes managed platforms call, beside SageMaker's `/invocations` and `/ping` (on as
  before): Vertex AI's prediction route (`{"instances": [...], "parameters": {...}}` to `{"predictions": [...]}`, each instance a chat, a completion
  or TGI's form) and health route at `AIP_PREDICT_ROUTE` and `AIP_HEALTH_ROUTE`, on `AIP_HTTP_PORT` (on by themselves where Vertex sets
  `AIP_PREDICT_ROUTE`); and KServe v2's model metadata, model readiness and inference of text (`/v2/models/NAME`, `.../ready`, `.../infer`, in
  KServe's and Triton's shapes). With no flag and no platform environment the routes are as before. None of the three platforms has run it yet.
- A prediction or an inference holds at most `--platform-answer-bytes` of answers (32 MiB where not given), counted as each token's text,
  log-probabilities and ids are made: past it the request stops within a token and answers 400 naming the budget; one client's requests hold at most
  4 budgets, all of them 16. Its instances run under its X-Request-Id or 128 random bits, never the server's count of requests. `prompt_logprobs` is
  not answered on these routes.
- A prediction's `parameters` (and an inference's fields beside its texts) are at most 64 KiB (413 past it) and kept once, each instance's request made
  as it is about to run; what a platform request holds beside its body is counted in its address's share of bodies.
