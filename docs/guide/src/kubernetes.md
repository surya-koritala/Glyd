# Kubernetes: the Helm chart

The chart in `deploy/helm/glyd` runs one model as `glyd serve` in pods on GPU nodes, behind a Service. Install it once for each model you serve.
It is in the repository; no chart repository is published yet.

```bash
kubectl create namespace llm
kubectl -n llm create secret generic glyd-key --from-literal=key="$(openssl rand -hex 32)"
helm install granite deploy/helm/glyd -n llm --set model.name=granite4.2:3b --set apiKey.secretName=glyd-key
kubectl -n llm get pods -w                       # ready once the model is downloaded and loaded
helm test granite -n llm                         # a completion through the Service
```

No secret is ever a value of the chart: the API key, a Hub token (`hubToken.secretName`) and the TLS files are named by the Secret that holds them, and
the values' schema refuses a key it does not know, so a key's value pasted into the values stops the install.

## What it makes

| Object | When | What |
| :--- | :--- | :--- |
| Deployment | always (or the LeaderWorkerSet below) | `glyd serve MODEL --host 0.0.0.0` in each pod, the key from its Secret, the cache volume at `/home/glyd/.cache` |
| Service | always | the API on one port (`service.port`, 8000): OpenAI's `/v1`, Anthropic's `/v1/messages`, Ollama's `/api` |
| PersistentVolumeClaim | `cache.type: persistentVolumeClaim` (the default) | the downloads and packed copies, 200 GiB; kept when the release is uninstalled, so a model is not downloaded again |
| PodDisruptionBudget | `podDisruptionBudget.enabled` (default) | a node drained for maintenance takes one replica at a time, and each drains its requests first |
| ServiceMonitor | `metrics.serviceMonitor.enabled` | Prometheus scrapes `/metrics` with the API key from the same Secret |
| PrometheusRule | `metrics.prometheusRule.enabled` | the alerts of the runbook below |
| ConfigMap | `metrics.dashboard.enabled` | the Grafana dashboard, labelled `grafana_dashboard: "1"` for Grafana's sidecar |
| LeaderWorkerSet | `leaderWorkerSet.enabled` | the pods as groups of one (below) |
| NetworkPolicy | `llmd.enabled` | only llm-d's router reads the cache's events (below) |
| test Pod | `helm test` | a completion of 4 tokens through the Service (plain HTTP; none with TLS on) |

The settings an operator changes most:

| Value | Default | What |
| :--- | :--- | :--- |
| `model.name` | (required) | a catalog name (`granite4.2:3b`), `ORG/NAME:LEVEL`, or a directory under the cache volume |
| `model.context`, `model.users` | the server's choice | `--ctx`, `--users` |
| `model.acceptSteps` | false | `--yes`: take a lower level or a slower layout where the one asked for does not load (else the start is refused, exit 3, and the log says why) |
| `replicas` | 1 | pods; `updateStrategy` says how they are replaced |
| `gpu.count`, `gpu.resourceName` | 1, `nvidia.com/gpu` | GPUs a pod asks for; 0 runs the model on the CPU backend (`--device cpu`: correct and slow) |
| `resources` | 4 CPUs and 32 GiB asked, 64 GiB at most | the pod's CPU and memory |
| `server.hostMarginGiB` | 1 | `--host-margin`, given where the pod has a memory limit: below |
| `nodeSelector`, `tolerations`, `affinity`, `gpu.runtimeClassName` | NVIDIA's taint tolerated | which nodes; the tolerations are given only where the pod asks for a GPU |
| `server.drainTimeoutSeconds`, `server.preStopSleepSeconds` | 30, 10 | the drain on SIGTERM, and the wait before it |
| `server.extraArgs`, `server.extraEnv` | none | any other `glyd serve` flag or environment variable (`OTEL_EXPORTER_OTLP_ENDPOINT` for traces) |

`deploy/helm/glyd/values.yaml` has every setting with what it does.

## The image

`ghcr.io/surya-koritala/glyd:X.Y.Z` is glyd with the engine (Install: Docker), for linux/amd64 and linux/arm64, on NVIDIA's CUDA 12.9 base with
cuBLAS; it runs on every NVIDIA driver from 535 on, so one image serves every CUDA version a node has. The chart runs the release of its
`appVersion` unless `image.tag` names another (a digest pins it: `0.41.0@sha256:...`). The `-cpu` tags are the compression program alone and do not
serve. An image for AMD's ROCm comes when the engine runs on AMD cards.

## Memory in a pod

The server reads the pod's memory limit as the computer's memory, and by default keeps a quarter of it up to 6 GiB (or a tenth where that is more, at most 16
GiB) for the system, which in a pod lives outside the limit. The chart gives `--host-margin 1` where the pod has a memory limit, so the limit goes to the model and the server's own
memory; with no limit the server sees the node's memory and keeps its own default. A pod's limit must still hold what `glyd fit` says the model needs
in the computer's memory: a model refused for memory says so in its log, with what it needs.

## Probes, drain and upgrades

- The port is bound once the model is loaded, so the startup probe (`/health`) waits up to an hour (`probes.startup`), a first download included.
- Readiness is `/ready`: 503 while the server drains, so a draining pod takes no new requests. Liveness is `/health`: the process is up.
- The deep probe (`probes.deep.enabled`): liveness by `GET /health_generate`, one token run through the model (its answer is kept 5 s, so probes add
  little work), asked in the pod over plain HTTP with the key from the environment. It is refused with TLS on. Where the release has the step
  watchdog (`--watchdog-timeout`), a hung step ends the process with its own status and the pod is started again without the deep probe.
- A pod being removed keeps serving for `server.preStopSleepSeconds` (10 s) while the Service takes it out of its endpoints, then gets SIGTERM: the
  server answers new requests 503 with `Retry-After: 1`, lets those in flight finish within `server.drainTimeoutSeconds` (30 s) and exits. The pod's
  grace period is the sum and 15 s more.
- An upgrade (a new `image.tag`, or any change of the values) replaces the pods one at a time: a new pod is ready before an old one drains
  (`updateStrategy` maxSurge 1, maxUnavailable 0). That needs room for one more pod, a spare GPU; with none, set maxSurge 0 and maxUnavailable 1, and
  one replica is down while it is replaced. `deploy/replace_check.sh` replaces every replica of a release under a steady load and fails on any
  request that is not answered whole.
- Two releases side by side: while the pods are replaced, replicas of the release before and of the new one answer the same Service. They may
  when both say the same contract (`api` in `/version` and `/v1/glyd/info`, `glyd-serve/1`): the same request is answered in the same shape by
  both, every metric family of the older is in the newer, and the cache's events name the same blocks alike. Each release's CI run serves the
  release before it beside the new one and checks the contract, the metric families, the fields of `/v1/glyd/info` and the answers' keys (not
  the cache's events). A release whose contract changes says so in its notes; replace all of its replicas at
  once (a second release and a switch of the Service). A `glyd cluster` or Starlings group runs one release: upgrade it whole.
- A client that keeps its connection open: once a pod drains, a request sent on a connection to it is answered 503 with `Retry-After: 1`, as a
  new one is. The OpenAI and Anthropic libraries retry a 503 (twice by default); a client that does not retry sees it. (Read in the server's
  code, not run here.)

## HTTPS

`tls.secretName` names a Secret of type `kubernetes.io/tls` (as cert-manager writes one); the server serves HTTPS on its port and reads the files
again when the Secret is renewed, with no restart and no reply cut. `tls.clientCA.secretName` asks each client for a certificate that authority
signed (`tls.clientAuth`: required, optional or off). The kubelet's probes present no certificate: under required they are TCP checks, which see
that the server listens (loaded) but not that it drains. A ServiceMonitor with TLS on needs `metrics.serviceMonitor.tlsConfig` to say how Prometheus
checks the server's certificate (and its own client certificate under required): the chart turns no check off.

## Monitoring

`/metrics` (Operations in the [API reference](api.md)) is guarded by the API key; the ServiceMonitor reads it from the key's Secret. The dashboard
(`deploy/helm/glyd/files/glyd-dashboard.json`, importable into Grafana by hand too) has, for the replicas of a namespace and service: ready, draining,
in flight and the versions they run; requests by API, refusals by reason, sequences by how they ended; the time to a first token, between tokens and of
a whole request (p50, p90, p99); prompt and reply tokens a second; waiting and running sequences, prompt tokens waiting (and those the cache does not
hold), the prompt queue's estimated seconds, tokens in the KV cache, sequences sent back; the KV cache's use and pages, and GPU memory. Every metric
it and the alerts name is checked against a server's `/metrics` by the engine's tests.

Not there yet: each engine step's time (prompt and decode apart), its prompt tokens, decode rows and KV tokens, and a replica's capacity. They come with
the per-step metrics.

## Autoscaling

`autoscaling.enabled` sets the replicas by load, from the server's own signals: a replica's share of the waiting sequences (`glyd_queue_depth`), of
the waiting prompt tokens the prefix cache does not hold (`glyd_queue_uncached_prompt_tokens`), of the KV cache in use (`glyd_kv_cache_usage_ratio`)
and of the requests in flight (`glyd_requests_in_flight`), and the service's time to a first token (p90 over 2 minutes). Each signal with a target
wants `ceil(sum / target)` replicas (the time to a first token: `ceil(replicas x p90 / target)`); the largest count wins, between
`minReplicas` and `maxReplicas`. GPU utilisation is no signal: a GPU decoding for one user and one decoding for sixty both look busy.

```bash
helm upgrade granite deploy/helm/glyd -n llm --reuse-values \
  --set autoscaling.enabled=true --set autoscaling.maxReplicas=4 \
  --set autoscaling.keda.prometheus=http://prometheus-operated.monitoring.svc:9090
```

- `engine: keda` (the default) makes a KEDA ScaledObject whose Prometheus triggers read the signals (KEDA makes the HPA from it). `engine: hpa`
  makes a plain HPA over the same signals as pods metrics, for a cluster whose metrics adapter serves them under the same names (prometheus-adapter:
  a rule of `seriesQuery: '{__name__=~"glyd_(queue_depth|queue_uncached_prompt_tokens|kv_cache_usage_ratio|requests_in_flight)",namespace!="",pod!=""}'`
  with `metricsQuery: 'sum(<<.Series>>{<<.LabelMatchers>>}) by (<<.GroupBy>>)'`); it has no time-to-first-token signal and no scale to zero.
- How the count moves (`autoscaling.behavior`, the HPA's): up fast, 2 pods or twice the count a minute after a minute's look; down slow, one pod each
  5 minutes after 10 minutes below. A replica that is still loading serves nothing, so the look up should be near a replica's cold start (below), or
  each poll asks for another. `autoscaling.tolerance` is the band inside which the count does not move (the HPA's 10% where it is not set; a value
  needs Kubernetes with the HPA's configurable tolerance).
- The targets are a replica's load you will carry before adding one; they depend on the model and the GPU: raise the load on one replica and read the
  dashboard's queue and time to a first token to find where a replica stops keeping up.
- `glyd fit MODEL --fleet ... --write-values FILE` works the count out from a workload and targets, from a replica you measured or from what the planner's runs cover, and writes
  `replicas`, `minReplicas: 1`, `maxReplicas` and the targets `requestsInFlight` and `ttftP90Seconds` for `helm -f FILE`
  ([How many replicas a workload needs](first-run.md#how-many-replicas-a-workload-needs)). `autoscaling.enabled` stays yours to set.

### Scale to zero

`autoscaling.scaleToZero.enabled` (KEDA's HTTP add-on installed) lets the count reach 0 after `keda.cooldownPeriod` seconds with no load. Clients then
send their requests to the add-on's interceptor (the service `keda-add-ons-http-interceptor-proxy` in KEDA's namespace) with one of
`scaleToZero.hosts` as the Host: it passes them to the Service, and while no replica is ready it holds them and brings one up, for up to
`coldStartTimeout` (10 minutes), then refuses them. A reply that does not stream sends its headers at its end: `responseHeaderTimeout` (10 minutes)
bounds that wait.

The wait for a first request from zero is a cold start: the pod scheduled on a node with a free GPU (a new node, where the cluster adds one, takes
minutes more), the image pulled where the node has none (808 MB compressed for 0.40.0's), and the model loaded from the cache volume. What the
repository has recorded for the last part (start to ready, the model already downloaded):

| Model, level | GPU | Ready in | Record |
| :--- | :--- | :--- | :--- |
| granite-4.2-3b, kestrel / wren | RTX 4080 SUPER | 14 s / 22 s (the level packed at that start) | benchmarks/gpu/rtx4080s-ci-models-2026-12-07 |
| Qwen3-8B, penguin | RTX 4080 SUPER | 45 s (the level packed in 12 s, the KV tables 31 s) | benchmarks/gpu/rtx4080s-qwen3-8b-engine-2026-11-20 |
| Qwen4-35B-A3B, linnet / wren | L4 | 33 s / 41 s (its experts saved in the cache by an earlier start); 13 min 39 s for the start that saves them | benchmarks/gpu/m3-verification-2026-12-10 |
| Mellum 2.1, hummingbird | L4 | 5 min 32 s, the start that made the level (its experts' use counted 3 min 21 s, packed 2 min 4 s); a later start was not recorded | benchmarks/gpu/l4-mellum-2.1-hummingbird-2026-12-11 |
| granite-4.2-3b on the CPU backend | none | 11 to 15 s | benchmarks/gpu/rtx4080s-audit-2026-12-09 |

A first download is longer still (Qwen4-35B-A3B's 113.7 GB took 17 minutes there): keep the cache volume (`cache.keep`, the default) so that only
the first start of a model downloads it. A floor of one replica (`minReplicas: 1`, the default) has no cold start at all.

## Runbook

| Alert | What it means | What to do |
| :--- | :--- | :--- |
| GlydReplicaNotAnswering | a replica's `/metrics` has not answered for 30 minutes: it is still loading (the port is bound after the load), or not running | its log: a download in progress, a refusal (`does not fit`, a level that does not load: exit 3), or a crash; `kubectl describe pod` for the image or the volume |
| GlydReplicaNotReady | a replica answers but `/ready` is not 200 and it is not draining | `/ready` says why; `/v1/glyd/info` has the state and the engine's first failure (`"state":"failed"` stays failed: delete the pod) |
| GlydDrainingTooLong | a replica has drained for 10 minutes | a drain ends within `--drain-timeout`; a pod still draining was signalled outside Kubernetes, or its grace period was raised: delete it |
| GlydRefusingRequests | requests answered 429 or 503 for want of room, by reason (not the drain's) | `in_flight`, `queue_full`, `queued_tokens`, `kv_floor`, `concurrency`: more replicas, or a higher bound where the GPU has room |
| GlydSequencesFailing | sequences end in an error | the replicas' logs and `/v1/glyd/info`'s `error` |
| GlydSlowFirstToken | the time to a first token, p95, is over `ttftP95Seconds` (10 s) | the dashboard's queue and KV cache panels: more replicas, fewer users a replica, a shorter context |
| GlydKVCacheFull | a replica's KV cache is over `kvCacheUsage` (95%) full for 10 minutes | sequences wait for pages or are sent back: more replicas, a shorter context, or the host tier of KV pages (`--kv-host-memory`) |
| GlydQueueBacklog | more than `queueDepth` (16) sequences wait in a replica | more replicas; `--max-queued-requests` to refuse early rather than wait |
| GlydPreempting | a replica sends sequences back for room | its sequences do not fit the KV cache together: fewer users a replica, or more replicas |

A support bundle of a replica: `kubectl exec POD -- glyd doctor --report`.

Autoscaling (`autoscaling.enabled`) has no alert of its own; what to look at when the count does not do what you expect:

| What you see | Why it can be | What to do |
| :--- | :--- | :--- |
| The count stays at `minReplicas` under load | KEDA cannot read the signals: a wrong `autoscaling.keda.prometheus` address, a Prometheus that needs `authenticationRef`, or a `metricSelector` that picks no series | `kubectl describe scaledobject NAME -n NS` (NAME: the release's, as `kubectl get scaledobject` lists it) (its conditions say which trigger failed); run the trigger's query in Prometheus; with `engine: hpa`, `kubectl describe hpa` and the metrics adapter's rules |
| The count rises, then the new pods sit not ready | a replica's cold start (scheduling on a GPU node, the image, the model's load) is longer than `behavior.scaleUp.stabilizationWindowSeconds`, so each poll asks for another | raise the scale-up window to about a replica's cold start (the table above); keep the cache volume so a start does not download |
| The count moves up and down under steady load | the signal sits at its target, inside no band | `autoscaling.tolerance` (Kubernetes with the HPA's configurable tolerance), a longer `scaleDown.stabilizationWindowSeconds`, or a target further from the steady load |
| The count stays up long after the load ends | by design: down slow, after 10 minutes below the targets (`scaleDown.stabilizationWindowSeconds`), then one pod each 5 minutes | shorten the scale-down window and period where replicas are cheap to start again; `kubectl describe hpa` shows which signal holds the count |
| With scale to zero, a first request is refused after a while | no replica became ready within `scaleToZero.coldStartTimeout` (10 minutes), or the reply's headers took past `responseHeaderTimeout` | the new pod's events and log (no GPU node free, a download); raise the timeouts for a large model; a request that streams gets its headers at once |
| With scale to zero, requests go straight to the Service and fail at 0 | the client does not go through the interceptor, or its Host is not one of `scaleToZero.hosts` | send to `keda-add-ons-http-interceptor-proxy` in KEDA's namespace with a listed Host |

## Behind llm-d's router

[llm-d](https://llm-d.ai)'s router sends each request to the replica whose cache holds the most of its prompt, weighed against the replicas' queues and
the use of their caches: a conversation's next request, or another over the same documents, goes where its beginning is already computed, and does not
run it again. It is worth its place from two replicas on, where prompts share long beginnings.

```bash
helm install granite deploy/helm/glyd -n llm --set model.name=granite4.2:3b --set apiKey.secretName=glyd-key --set replicas=3 --set llmd.enabled=true \
  --set 'llmd.networkPolicy.from[0].podSelector.matchLabels.llm-d-router-gateway=router-epp'
kubectl apply --server-side -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/v1-manifests.yaml
helm install router oci://ghcr.io/llm-d/charts/llm-d-router-standalone --version v1.1.0 -n llm -f deploy/llm-d/router.values.yaml \
  --set 'router.modelServers.matchLabels.app\.kubernetes\.io/instance=granite' \
  --set 'router.epp.pluginsConfig.plugins[0].parameters.modelName=granite4.2:3b'
```

Clients then send their requests to the router's Service (`router-epp`, port 8081) with the same API key, and with the model's name as `GET /v1/models`
lists it, which is the name the router's index is kept by.

What `llmd.enabled` gives the pods, and what the router does with it:

- the label `llm-d.ai/engine-type: glyd`, by which the router reads Glyd's own metrics (`glyd_queue_depth`, `glyd_sequences_running`,
  `glyd_kv_cache_usage_ratio`, `glyd_cache_config_info`); `--metrics-no-auth`, since it reads them without a key;
- the cache's events in vLLM's format (`llmd.eventsPort`, 5557), and a socket that sends them again (`llmd.replayPort`, 5558): a router that starts after
  the pods, or was started again, learns from it what their caches hold;
- a NetworkPolicy that lets only `llmd.networkPolicy.from` reach those two ports. The events hold the tokens of the prompts in the cache and the
  sockets have no authentication, so the chart asks for the router's pods by name; the cluster's network must be one that keeps NetworkPolicies.

Where the cluster has a Gateway of the Gateway API that takes an InferencePool (Istio with `ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true`, for one), llm-d's
`llm-d-router-gateway` chart is the router behind it, with the same values file and `--set provider.name=istio --set httpRoute.create=true`.

The router asks a pod to render each request into tokens before it chooses (`/v1/chat/completions/render`, and the same for completions, `/v1/messages`
and `/v1/responses`), with the request's own key. `deploy/llm-d/router.values.yaml` says each setting and why; its weights (3 for the prefix, 2 for the
queue, 2 for the cache's use) are a beginning to change by your own load. `deploy/llmd_check.sh MODEL VALUES.yaml` installs both on a cluster and
checks the routing.

## Weights from pods that run

Pods with `--share-weights` in `server.extraArgs` give their model's files to other computers that load the same model, under a key of their own that is proved and never sent
(docs/serve-api.md, `--share-weights`). Make the key once, and give the Secret to the pods that share and to those that read:

```bash
kubectl -n llm create secret generic glyd-weights --from-literal=key="$(openssl rand -hex 32)"
```

```yaml
server:
  extraArgs: ["--share-weights"]
  extraEnv:
    - name: GLYD_WEIGHTS_KEY
      valueFrom:
        secretKeyRef: {name: glyd-weights, key: key}
```

A server gives its files only to one that asks for it at an address of its own. The chart sets `GLYD_WEIGHTS_ADDRESS` to the Service's names (`http://granite-glyd.llm.svc:8000`, the
shorter ones and the one that ends in `cluster.local`), so a reader inside the cluster needs nothing more. For another way in, an Ingress or a cluster of another domain, set
`GLYD_WEIGHTS_ADDRESS` in `server.extraEnv` to all the addresses, with commas between them.

## Several nodes: LeaderWorkerSet

`leaderWorkerSet.enabled` makes the pods a LeaderWorkerSet (its controller must be installed): one group a replica, restarted whole, its leader
serving. A group is one pod today: Glyd runs a model instance in one process on one node (a node's several GPUs included). A group of several nodes,
whose workers hold parts of a model, is not made by the chart yet; it refuses a size other than 1.

## What has run

- Without a cluster, on every change of `deploy/`: `deploy/check.sh` (`helm lint --strict` and `helm template` of each set of values in `ci/`, each object
  checked by kubeconform against Kubernetes 1.34's schemas and the Prometheus Operator's, and the chart's refusals), and the engine's test that holds
  every metric the chart names to a server's `/metrics`.
- On a throwaway single-node cluster (k3s 1.34, no GPU): the 0.40.0 image installed by the chart with the CPU backend and a small random model in a
  directory of the node, ready, `helm test`, a completion through a port-forward, and every metric the chart names in the pod's `/metrics`
  (`deploy/cluster_check.sh`, which runs against any cluster). The same with the key from a Secret (`/metrics` 401 without it) and the deep probe
  for 90 s (no failed probe, no restart); and as a LeaderWorkerSet of two groups (the LeaderWorkerSet controller 1.1.0). A Prometheus 3.17
  scraping the pod under load: every query of the dashboard parsed, 32 of its 35 returned data (the refusals and the GPU's memory had none to
  show), and the chart's nine alert rules loaded healthy (`promtool check rules` too).
- On a one-node cluster with an NVIDIA L4 (k3s 1.37, NVIDIA's device plugin), beside kube-prometheus-stack: the 0.40.0 image installed by the chart with a
  3B model, ready, `helm test`, the ServiceMonitor's target up, data for all 35 of the dashboard's queries, and the alert rules healthy.
- On a GPU node (kind with Kubernetes 1.37 on an AWS machine with one NVIDIA L4, offered in time slices): three replicas of MiniCPM5-2B at penguin, and
  llm-d's router 1.1.0 before them (`deploy/llmd_check.sh`). Requests of all four APIs went through it; of nine conversations' next requests nine found
  their beginning in the cache, before and after the router was started again between the two (three of nine through the Service alone, and three of nine
  after such a restart with the replay left out); and another pod reached the API but not the events. The same pods behind a Gateway (Istio 1.32) by an
  InferencePool, with llm-d's gateway chart 1.1.0 and the same values: nine of nine.
- Not run: weights shared between pods by the Service's name, replicas on GPUs or nodes of their own, a managed cloud cluster, the autoscaler and TLS on a cluster, and the dashboard looked at in a browser.
