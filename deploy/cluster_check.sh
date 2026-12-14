#!/usr/bin/env bash
# The chart on a real cluster (the one KUBECONFIG names; a throwaway one: kind, k3s): install a release with the values files given, wait until its pods
# are ready, run `helm test` (a completion through the Service), then through a port-forward ask /ready, /v1/models and a completion, scrape /metrics and
# check that every metric the chart names is in it (the GPU's memory only where the pods have a GPU), and uninstall.
# usage: deploy/cluster_check.sh VALUES.yaml...      env HELM, KUBECTL (default: on PATH), NAMESPACE (glyd-check), RELEASE (check), PORT (18000),
#        KEEP=1 (leave the release installed)
set -euo pipefail
cd "$(dirname "$0")"
helm=${HELM:-helm}
kubectl=${KUBECTL:-kubectl}
ns=${NAMESPACE:-glyd-check}
rel=${RELEASE:-check}
port=${PORT:-18000}
[ $# -gt 0 ] || { echo "usage: deploy/cluster_check.sh VALUES.yaml..." >&2; exit 2; }
values=()
for f in "$@"; do values+=(-f "$f"); done
tmp=$(mktemp -d)
pf=""
cleanup() {
  [ -z "$pf" ] || kill "$pf" 2> /dev/null || true
  if [ "${KEEP:-0}" != 1 ]; then
    "$helm" uninstall "$rel" -n "$ns" --wait > /dev/null 2>&1 || true
    "$kubectl" delete namespace "$ns" --wait=false > /dev/null 2>&1 || true
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT
fail() { printf 'cluster check: %s\n' "$*" >&2; "$kubectl" -n "$ns" get pods -o wide >&2 || true; "$kubectl" -n "$ns" logs -l "app.kubernetes.io/instance=$rel" --tail 40 >&2 || true; exit 1; }
t0=$(date +%s)
"$helm" upgrade --install "$rel" helm/glyd -n "$ns" --create-namespace "${values[@]}" --wait --timeout 15m || fail "the release did not become ready"
# (helm's wait does not know a LeaderWorkerSet: the replicas' pods, each ready)
sel="app.kubernetes.io/name=glyd,app.kubernetes.io/instance=$rel"
for _ in $(seq 1 60); do [ -n "$("$kubectl" -n "$ns" get pods -l "$sel" -o name)" ] && break; sleep 2; done
"$kubectl" -n "$ns" wait --for=condition=Ready pod -l "$sel" --timeout=15m > /dev/null || fail "the replicas' pods did not become ready"
echo "cluster check: installed and ready in $(( $(date +%s) - t0 )) s"
"$kubectl" -n "$ns" get pods -o wide
# (a test pod that passed is deleted by its hook policy; one that failed stays, and its log is shown)
"$helm" test "$rel" -n "$ns" || { "$kubectl" -n "$ns" logs "$rel-glyd-test" >&2 || true; fail "helm test"; }

svc=$("$kubectl" -n "$ns" get svc -l "app.kubernetes.io/instance=$rel" -o jsonpath='{.items[0].metadata.name}')
"$kubectl" -n "$ns" port-forward "svc/$svc" "$port:$("$kubectl" -n "$ns" get svc "$svc" -o jsonpath='{.spec.ports[0].port}')" > "$tmp/pf.log" 2>&1 &
pf=$!
for _ in $(seq 1 30); do curl -sf "http://127.0.0.1:$port/health" > /dev/null && break; sleep 1; done
auth=()
[ -z "${GLYD_API_KEY:-}" ] || auth=(-H "Authorization: Bearer $GLYD_API_KEY")
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/ready")" = 200 ] || fail "/ready is not 200"
curl -sf "${auth[@]}" "http://127.0.0.1:$port/v1/models" > "$tmp/models" || fail "/v1/models"
reply=$(curl -sf "${auth[@]}" -H 'Content-Type: application/json' -d '{"prompt":"Hello","max_tokens":8,"temperature":0}' "http://127.0.0.1:$port/v1/completions") \
  || fail "a completion"
grep -q '"completion_tokens":8' <<< "$reply" || fail "the completion is not 8 tokens: $reply"
echo "cluster check: /ready 200, /v1/models, a completion of 8 tokens"
curl -sf "${auth[@]}" "http://127.0.0.1:$port/metrics" > "$tmp/metrics" || fail "/metrics"
gpus=$(grep -c '^glyd_gpu_memory_total_bytes' "$tmp/metrics" || true)
missing=""
for n in $(grep -rhoE '(^|[^a-z0-9_A-Z])glyd_[a-z0-9_]+' helm/glyd | grep -oE 'glyd_[a-z0-9_]+' | sort -u); do
  base=$(sed -E 's/_(bucket|sum|count)$//' <<< "$n")
  if grep -qE "^# TYPE ($n|$base) " "$tmp/metrics"; then continue; fi
  case "$n" in glyd_gpu_memory_*) [ "$gpus" = 0 ] && continue ;; esac
  missing="$missing $n"
done
[ -z "$missing" ] || fail "named by the chart and not in the pod's /metrics:$missing"
echo "cluster check: every metric the chart names is in the pod's /metrics ($(grep -c '^# TYPE ' "$tmp/metrics") families; GPU memory lines: $gpus)"
