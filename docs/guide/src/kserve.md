# KServe

KServe's v2 data plane (the Open Inference Protocol) asks a model server for `GET /v2/health/live`, `GET /v2/health/ready`, `GET /v2/models/NAME`, `GET
/v2/models/NAME/ready` and `POST /v2/models/NAME/infer`. Glyd answers all five, the first two with no flag and the model routes where `--platform-routes kserve` is
given, for the model it serves; and it listens on the port KServe's serverless mode gives a container (`PORT`, Knative's variable), else 8080.

**Not run on KServe.** The tests send the protocol's requests as its documents shape them, to a server of a made-up model and to the real listener; no
InferenceService has been created with this image, and the one deploy through [the Helm chart](kubernetes.md) with these routes (the readiness of its pods) is
not done: it needs a cluster, and none has run it.

## An InferenceService

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: granite
spec:
  predictor:
    containers:
      - name: kserve-container
        image: ghcr.io/surya-koritala/glyd:0.40.0
        args: ["serve", "granite", "--host", "0.0.0.0", "--platform-routes", "kserve"]
        env:
          - name: GLYD_API_KEY            # the key that guards the model's routes; never a value in the manifest
            valueFrom:
              secretKeyRef: {name: glyd-key, key: key}
        ports:
          - containerPort: 8080
            protocol: TCP
        resources:
          limits: {nvidia.com/gpu: 1, memory: 64Gi}
```

- The port: `PORT` where KServe's serverless mode (Knative) sets it, else 8080 (`--platform-routes kserve` says the server runs there). `--port` goes over it; a
  value that is no port, or a port that is taken, ends the start in words. Declare the same number as `containerPort`.
- **The key.** KServe's ingress does not authenticate callers by default, so the server is given a key: `kubectl create secret generic glyd-key
  --from-literal=key="$(openssl rand -hex 32)"`, read by the container from the Secret (`GLYD_API_KEY`, never `--api-key`, which `ps` shows). The key guards the
  model's routes (`/v2/models/NAME`, `/v2/models/NAME/ready`, `/v2/models/NAME/infer`, `/v1`, `/metrics`); `/v2/health/live`, `/v2/health/ready`, `/health` and `/ready` stay open for the probes. A caller sends `Authorization: Bearer KEY`.
  The open form, `--insecure-no-auth` in place of the key, is for a cluster where the ingress is set to authenticate: that takes an authentication
  and authorisation policy on the ingress or the mesh that refuses a request with no valid identity (Istio's `RequestAuthentication` with an
  `AuthorizationPolicy`, or an authenticating gateway), and a `NetworkPolicy` so that only that gateway reaches the pod's port, which anything else in the cluster
  could otherwise call directly (not run). With none of these, the open form serves every prompt to whoever can reach the pod.
- **The name.** KServe asks for `/v2/models/INFERENCESERVICE-NAME/...`, and Glyd answers to the name it was given (`glyd serve NAME`; `%2F` for a `/`, `%3A`
  for a `:` in the path), another name is 404. An InferenceService's name is a Kubernetes name (lower case, digits and `-`), which no catalog name or `ORG/NAME`
  is, so serve a variant (`glyd create granite ...`: [the models page](models.md)) whose name is that of the InferenceService, kept in the cache volume (not run). Glyd has
  no flag yet that sets the name a model is served as (vLLM's `--served-model-name`): until it has, the route a KServe deploy calls needs a variant of that name.
- The readiness: `GET /v2/health/ready` is 200 where the model is loaded and the server is not draining, and 400 (the protocol's false) while it loads or drains.
  The port is bound once the model is loaded, so give the predictor the time of the first download in its probes' `failureThreshold` and `periodSeconds`.

## Calling it

```bash
curl -s $HOST/v2/models/granite/infer -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{
  "inputs": [{"name": "text_input", "shape": [1], "datatype": "BYTES", "data": ["The sky is"]}],
  "parameters": {"max_tokens": 16}
}'
```

The answer is `{"model_name", "model_version", "id", "parameters", "outputs": [{"name": "text_output", "datatype": "BYTES", "shape": [N], "data": [texts]}]}`.
At most 64 texts are run one after another; the other inputs of one value (`max_tokens`, `temperature`, ...) and `parameters` are each text's completion fields.
The bounds are in [the API reference](api.md), Managed platforms.

Through the chart, the same flags are `server.extraArgs: ["--platform-routes", "kserve"]` ([Kubernetes](kubernetes.md)).
