# Vertex AI

A custom container on Vertex AI is told its port and its routes by environment variables: `AIP_HTTP_PORT`, `AIP_HEALTH_ROUTE` and `AIP_PREDICT_ROUTE`. Glyd
reads all three where `AIP_PREDICT_ROUTE` is set (or `--platform-routes vertex` is given): its prediction route takes `{"instances": [...], "parameters":
{...}}` and answers `{"predictions": [...]}`, its health route answers as `/ready` does, and it listens on `AIP_HTTP_PORT`.

**Not run on Vertex AI.** The tests send the platform's requests as its documents and its SDK shape them (`Endpoint.predict(instances=..., parameters=...)`), to a
server of a made-up model and to the real listener, with Vertex's own default routes (`/v1/endpoints/ENDPOINT/deployedModels/MODEL:predict`); no model has been
uploaded or deployed with this image.

## Upload

```bash
gcloud ai models upload --region=REGION --display-name=glyd-granite \
  --container-image-uri=REGION-docker.pkg.dev/PROJECT/REPO/glyd:0.40.0 \
  --container-args=serve,granite4.2:3b,--host,0.0.0.0,--insecure-no-auth \
  --container-ports=8080 \
  --container-predict-route=/predict --container-health-route=/health
```

(the flags as `gcloud ai models upload --help` has them; Vertex pulls from Artifact Registry, so the image is copied there first). `serve granite4.2:3b` is
`glyd serve`'s own command line, since the image's entry point is `glyd`. The routes the platform is told are the ones it sets in the container
as `AIP_PREDICT_ROUTE` and `AIP_HEALTH_ROUTE`, and the server takes: a route that is one of the server's own (`/v1/...` but `/v1/endpoints/...`, `/v2/...`,
`/api/...`, `/invocations`), or not a path, is refused at the start.

- `--insecure-no-auth`: Vertex authenticates the caller before the request reaches the container and passes no key of the server's, so the server is open on the
  platform's private network. Never publish the container's port anywhere else.
- The same image with `--host 0.0.0.0 --insecure-no-auth` run anywhere else is open on 0.0.0.0, and serves every prompt to whoever reaches its port: give them only in the
  model's upload there.
- The model is the command line's; `GLYD_MODEL` names it where the container is started with no arguments but `serve`.
- The port is `AIP_HTTP_PORT` where `--port` is not given; a value that is no port, or a port that is taken, ends the start in words.

## Calling it

```python
from google.cloud import aiplatform
ep = aiplatform.Endpoint(ENDPOINT_ID)
r = ep.predict(
    instances=[{"messages": [{"role": "user", "content": "Say hello"}]}, {"prompt": "The sky is"}],
    parameters={"max_tokens": 16, "temperature": 0},
)
print(r.predictions)
```

An instance with `messages` is a chat, one with `prompt` (or TGI's `inputs`) or a plain string a completion; each prediction is that route's answer object. The
request's `parameters` go beside each instance's own fields (the instance's win). At most 64 instances (400 past it), run one after another; the first that
fails is the answer. None is streamed. The bounds and the answer budget (`--platform-answer-bytes`) are in [the API reference](api.md), Managed
platforms.

## Readiness

The port is bound once the model is loaded, so the health route answers 200 only after the download and the load, and 503 while the server drains. Give the
deployment the time the first start takes (the model is downloaded to the container's cache), or put the model in the image's cache volume.
