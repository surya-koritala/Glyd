#!/usr/bin/env bash
# The Kubernetes files' checks that need no cluster (ci.yml, job Checks, where deploy/ or the workflow changes):
#   - helm lint --strict of the chart with each values file of deploy/helm/glyd/ci/ (the values' schema included: an unknown key is refused);
#   - helm template of each, every object checked by kubeconform against Kubernetes' schemas and the Prometheus Operator's (pinned commits of
#     yannh/kubernetes-json-schema and datreeio/CRDs-catalog), strict (a field the schema does not have fails); LeaderWorkerSet has no published
#     schema there and is not checked by it (the throwaway cluster's server-side dry run checks it);
#   - the chart's refusals, each in its words.
# Every metric the chart names is held to the server's /metrics by the engine's test deploy::every_metric_the_deploy_files_name_is_one_the_server_answers.
# usage: deploy/check.sh        env HELM, KUBECONFORM (default: helm and kubeconform on PATH)
set -euo pipefail
cd "$(dirname "$0")"
helm=${HELM:-helm}
kc=${KUBECONFORM:-kubeconform}
chart=helm/glyd
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
k8s=1.34.0
schemas=(
  -schema-location 'https://raw.githubusercontent.com/yannh/kubernetes-json-schema/8f3a9bddccbbf525cf0ec3580f752659011e1fa8/{{.NormalizedKubernetesVersion}}-standalone{{.StrictSuffix}}/{{.ResourceKind}}{{.KindSuffix}}.json'
  -schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/d2e317b7e8745be8edec578f8fab731be1a4a345/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'
)
fail() { printf 'deploy check: %s\n' "$*" >&2; exit 1; }

for f in "$chart"/ci/*.yaml; do
  name=$(basename "$f" .yaml)
  "$helm" lint --strict "$chart" -f "$f" --kube-version "$k8s" > "$tmp/lint" 2>&1 || { cat "$tmp/lint"; fail "helm lint with $f"; }
  "$helm" template "t-$name" "$chart" -f "$f" --namespace glyd --kube-version "$k8s" > "$tmp/$name.yaml" || fail "helm template with $f"
  "$kc" -strict -summary -kubernetes-version "$k8s" "${schemas[@]}" -skip LeaderWorkerSet "$tmp/$name.yaml" || fail "kubeconform with $f"
done

# what each values file must make
grep -q '^kind: LeaderWorkerSet$' "$tmp/lws.yaml" && ! grep -q '^kind: Deployment$' "$tmp/lws.yaml" || fail "lws.yaml: a LeaderWorkerSet and no Deployment"
grep -Eq '^ +- cpu$' "$tmp/cpu.yaml" && ! grep -q 'nvidia.com/gpu: 1' "$tmp/cpu.yaml" || fail "cpu.yaml: --device cpu and no GPU asked for"
grep -q 'nvidia.com/gpu: 1' "$tmp/gpu.yaml" && grep -q '^kind: ServiceMonitor$' "$tmp/gpu.yaml" && grep -q '^kind: PrometheusRule$' "$tmp/gpu.yaml" \
  && grep -q 'glyd-dashboard.json' "$tmp/gpu.yaml" || fail "gpu.yaml: a GPU, the ServiceMonitor, the rules and the dashboard"
grep -q 'tcpSocket' "$tmp/tls.yaml" && grep -q -- '--tls-client-auth' "$tmp/tls.yaml" || fail "tls.yaml: TCP probes where client certificates are required"
grep -q 'scheme: HTTPS' "$tmp/lws.yaml" || fail "lws.yaml: HTTPS probes with TLS on"
grep -q '^kind: ScaledObject$' "$tmp/keda.yaml" && grep -q '^kind: HTTPScaledObject$' "$tmp/keda.yaml" && grep -q 'minReplicaCount: 0' "$tmp/keda.yaml" \
  && grep -q 'type: external-push' "$tmp/keda.yaml" && grep -q 'tolerance: "0.05"' "$tmp/keda.yaml" && [ "$(grep -c 'type: prometheus' "$tmp/keda.yaml")" = 5 ] \
  || fail "keda.yaml: a ScaledObject of five signals and the interceptor's, from zero, with the band; the HTTPScaledObject"
grep -q '^kind: HorizontalPodAutoscaler$' "$tmp/hpa.yaml" && grep -q 'kind: LeaderWorkerSet' "$tmp/hpa.yaml" && [ "$(grep -c 'type: Pods$' "$tmp/hpa.yaml")" -ge 3 ] \
  || fail "hpa.yaml: an HPA of the LeaderWorkerSet over three signals"
grep -q 'llm-d.ai/engine-type: glyd' "$tmp/llmd.yaml" && grep -q '^kind: NetworkPolicy$' "$tmp/llmd.yaml" && grep -q -- '--metrics-no-auth' "$tmp/llmd.yaml" \
  && grep -q 'tcp://\*:5558' "$tmp/llmd.yaml" && ! grep -q 'kv-events' "$tmp/gpu.yaml" \
  || fail "llmd.yaml: the router's label, the events and their replay, the policy that guards them; none of it where llmd is off"
# (a server that shares its weights answers for its own addresses alone: the Service's names, in the scheme it is reached by)
grep -q 'value: "http://t-gpu-glyd.glyd.svc:8000,http://t-gpu-glyd.glyd:8000,http://t-gpu-glyd.glyd.svc.cluster.local:8000,http://t-gpu-glyd:8000"' "$tmp/gpu.yaml" \
  && grep -q 'value: "https://t-tls-glyd.glyd.svc:' "$tmp/tls.yaml" && for f in "$tmp"/*.yaml; do grep -q 'name: GLYD_WEIGHTS_ADDRESS' "$f" || exit 1; done \
  || fail "GLYD_WEIGHTS_ADDRESS: the Service's names in every pod"
# (a workload whose replicas an autoscaler sets says none of its own, so an upgrade does not reset them)
! sed -n '/^kind: Deployment$/,/^---/p' "$tmp/keda.yaml" | grep -q '^  replicas:' || fail "keda.yaml: the Deployment says its replicas"
# no secret's value in what the chart writes: the key, the Hub token and the TLS files are named by their Secrets
! grep -Eq 'GLYD_API_KEY=|--api-key|HF_TOKEN=' "$tmp"/*.yaml || fail "a secret's value in the manifests"

# the refusals
refused() {
  local want=$1; shift
  if "$helm" template t "$chart" "$@" > /dev/null 2> "$tmp/err"; then fail "rendered, and should have refused: $*"; fi
  grep -q -- "$want" "$tmp/err" || { cat "$tmp/err"; fail "refused, not in the words '$want': $*"; }
}
refused 'model.name: name the model' --set insecureNoAuth=true
refused 'apiKey.secretName: the server listens' --set model.name=m
refused 'give one of them' --set model.name=m --set apiKey.secretName=k --set insecureNoAuth=true
refused 'leaderWorkerSet.size: a group is one pod today' --set model.name=m --set insecureNoAuth=true --set leaderWorkerSet.enabled=true --set leaderWorkerSet.size=2
refused 'probes.deep.enabled' --set model.name=m --set insecureNoAuth=true --set probes.deep.enabled=true --set tls.secretName=t
refused 'client certificates need the server' --set model.name=m --set insecureNoAuth=true --set tls.clientCA.secretName=ca
refused 'cache.existingClaim: name the claim' --set model.name=m --set insecureNoAuth=true --set cache.type=existingClaim
refused 'metrics.serviceMonitor.tlsConfig' --set model.name=m --set insecureNoAuth=true --set tls.secretName=t --set metrics.serviceMonitor.enabled=true
refused 'scale to zero needs KEDA' --set model.name=m --set insecureNoAuth=true --set autoscaling.enabled=true --set autoscaling.engine=hpa --set autoscaling.scaleToZero.enabled=true
refused 'autoscaling.scaleToZero.hosts' --set model.name=m --set insecureNoAuth=true --set autoscaling.enabled=true --set autoscaling.scaleToZero.enabled=true
refused 'autoscaling.minReplicas: 1 at least' --set model.name=m --set insecureNoAuth=true --set autoscaling.enabled=true --set autoscaling.minReplicas=0
refused 'autoscaling.maxReplicas' --set model.name=m --set insecureNoAuth=true --set autoscaling.enabled=true --set autoscaling.minReplicas=3 --set autoscaling.maxReplicas=2
refused 'KEDA only' --set model.name=m --set insecureNoAuth=true --set autoscaling.enabled=true --set autoscaling.engine=hpa --set autoscaling.targets.ttftP90Seconds=3
refused 'give one signal at least' --set model.name=m --set insecureNoAuth=true --set autoscaling.enabled=true --set autoscaling.targets.queuedRequests=null \
  --set autoscaling.targets.queuedUncachedPromptTokens=null --set autoscaling.targets.kvCacheUsage=null
refused 'llmd.networkPolicy.from: name the router' --set model.name=m --set insecureNoAuth=true --set llmd.enabled=true
refused 'a port of its own for each' --set model.name=m --set insecureNoAuth=true --set llmd.enabled=true --set llmd.networkPolicy.enabled=false --set llmd.replayPort=5557
# (the values' schema: an unknown key, such as a key's value pasted into values, is refused)
refused 'additional properties' --set model.name=m --set apiKey.value=secret
echo "deploy check: the chart lints, renders, meets the schemas and refuses what it should"
