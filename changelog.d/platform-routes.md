- `glyd serve --platform-routes vertex,kserve` turns on the routes managed platforms call, beside SageMaker's `/invocations` and `/ping` (on as
  before): Vertex AI's prediction route (`{"instances": [...], "parameters": {...}}` to `{"predictions": [...]}`, each instance a chat, a completion
  or TGI's form) and health route at `AIP_PREDICT_ROUTE` and `AIP_HEALTH_ROUTE`, on `AIP_HTTP_PORT` (on by themselves where Vertex sets
  `AIP_PREDICT_ROUTE`); and KServe v2's model metadata, model readiness and inference of text (`/v2/models/NAME`, `.../ready`, `.../infer`, in
  KServe's and Triton's shapes). With no flag and no platform environment the routes are as before. None of the three platforms has run it yet.
