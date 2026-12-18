# Amazon SageMaker

SageMaker runs the image as `docker run IMAGE serve`, sends its health checks to `GET /ping` and its requests to `POST /invocations`, both on port 8080,
and gives the container the settings of the model it was created with as environment variables. Glyd answers both routes with no flag (the routes are the
ones vLLM, SGLang and TGI answer), and its image takes everything else it needs from the environment, so no wrapper script stands between the platform and
`glyd`.

**Not run on SageMaker.** The tests send the platform's requests as its documents and its SDKs shape them, to a server of a made-up model and to the
real listener (`glyd-engine/src/server/platforms.rs`, `glyd-engine/src/cli.rs`); no endpoint has been created with this image.

## The model's settings

The container's environment (the model's `Environment` in `CreateModel`):

| Variable | Value | What |
| :--- | :--- | :--- |
| `GLYD_MODEL` | a catalog name, `ORG/NAME:LEVEL`, or a directory | the model `glyd serve` serves: the image is run with `serve` alone, so the model is a setting. A model artifact (`ModelDataUrl`) SageMaker unpacks at `/opt/ml/model` is a directory a model may be served from (`GLYD_MODEL=/opt/ml/model`; not run) |
| `GLYD_PLATFORM_ROUTES` | `sagemaker` | says the server runs on SageMaker: it listens on port 8080, or on `SAGEMAKER_BIND_TO_PORT` where the platform sets that (a container of a multi-container endpoint) |
| `GLYD_HOST` | `0.0.0.0` | the platform reaches the container from outside it |
| `GLYD_INSECURE_NO_AUTH` | `1` | SageMaker authenticates the caller (IAM, SigV4) and passes no key of the server's: the server is open on the platform's private network. Never publish the container's port anywhere else |

These four variables are for SageMaker: the same image run anywhere else with them (`GLYD_HOST=0.0.0.0` and `GLYD_INSECURE_NO_AUTH=1`) is open on 0.0.0.0, and serves every prompt to whoever reaches its port. Set them only in the model's settings there.

Any other `glyd serve` flag is the variable of its name (`GLYD_CONTEXT`, `GLYD_USERS`, ...: [the config page](config.md)).

```python
import boto3
sm = boto3.client("sagemaker")
sm.create_model(
    ModelName="glyd-granite",
    ExecutionRoleArn=ROLE,
    PrimaryContainer={
        "Image": "ghcr.io/surya-koritala/glyd:0.40.0",   # or your copy of it in ECR: SageMaker pulls from ECR
        "Environment": {
            "GLYD_MODEL": "granite4.2:3b",
            "GLYD_PLATFORM_ROUTES": "sagemaker",
            "GLYD_HOST": "0.0.0.0",
            "GLYD_INSECURE_NO_AUTH": "1",
        },
    },
)
```

## Calling it

```python
rt = boto3.client("sagemaker-runtime")
r = rt.invoke_endpoint(
    EndpointName="glyd-granite", ContentType="application/json",
    Body=b'{"messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 16}',
)
print(r["Body"].read())
```

A body with `messages` is a chat, one with `prompt` a completion, one with `input` an embedding (the model must be one); another is 400. The answer is the
route's own (`chat.completion`, `text_completion`, the vectors). A body with `"stream": true` is answered as server-sent events, which SageMaker
returns to a call of `invoke_endpoint_with_response_stream`.

## What to set on the endpoint

- The port is bound once the model is loaded, so `/ping` answers only after the download and the load. Give the endpoint's variant
  `ContainerStartupHealthCheckTimeoutInSeconds` the time they take (the first start downloads the model: up to an hour is what the platform allows), and
  the network the Hub is reached through, or put the model in the model artifact.
- The image runs as its own user (`glyd`) and keeps the model's downloads under `/home/glyd/.cache`.
- A request is held to the server's bounds (`--max-concurrent-requests`, `--max-queued-requests`, the body and answer bounds): past them the answer is 503 or 4xx
  in words, which SageMaker returns to the caller.

Where the platform sets `SAGEMAKER_BIND_TO_PORT`, the server listens there and nowhere else; a port that is taken, or a value that is no port, ends the start in
words. `--port` goes over it.
