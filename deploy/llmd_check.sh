#!/usr/bin/env bash
# llm-d's router before the chart's pods on a real cluster (the one KUBECONFIG names; a throwaway one: kind), whose nodes offer a GPU for each of three pods
# (one GPU in time slices will do: the CPU backend keeps no prefixes to route by). Installs a release of the chart (helm/glyd, llmd.enabled) and the router's
# standalone chart (llm-d/router.values.yaml), then checks that
#   - a request of each API goes through the router to a pod, with the pods' API key;
#   - of conversations sent one after another, each one's next request finds its start in the cache of the pod that has it;
#   - they do so too after the router was started again between the two: it reads what the caches hold from the pods' replay sockets;
#   - a pod that is not the router's cannot reach the cache's events (where the cluster's network keeps NetworkPolicies: NETPOL=0 leaves this out).
# usage: deploy/llmd_check.sh MODEL VALUES.yaml...    the values the pods need besides (the image, the cache volume, the resources)
# env HELM, KUBECTL (default: on PATH), NAMESPACE (glyd-llmd), PORT (18081), ROUTER_VALUES (one more values file of the router's), ROUTER_VERSION (v1.1.0),
#     KEEP=1 (leave both releases installed)
set -euo pipefail
cd "$(dirname "$0")"
helm=${HELM:-helm}
kubectl=${KUBECTL:-kubectl}
ns=${NAMESPACE:-glyd-llmd}
port=${PORT:-18081}
[ $# -gt 0 ] || { echo "usage: deploy/llmd_check.sh MODEL VALUES.yaml..." >&2; exit 2; }
model=$1; shift
values=()
for f in "$@"; do values+=(-f "$f"); done
routers=(-f llm-d/router.values.yaml)
[ -z "${ROUTER_VALUES:-}" ] || routers+=(-f "$ROUTER_VALUES")
tmp=$(mktemp -d)
pf=""
say() { printf 'llm-d check: %s\n' "$*"; }
cleanup() {
  [ -z "$pf" ] || kill "$pf" 2> /dev/null || true
  if [ "${KEEP:-0}" != 1 ]; then
    "$helm" uninstall router pods -n "$ns" --wait > /dev/null 2>&1 || true
    "$kubectl" delete namespace "$ns" --wait=false > /dev/null 2>&1 || true
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT
fail() { say "$*" >&2; "$kubectl" -n "$ns" get pods -o wide >&2 || true; "$kubectl" -n "$ns" logs deploy/router-epp -c epp --tail 20 >&2 || true; exit 1; }

"$kubectl" create namespace "$ns" --dry-run=client -o yaml | "$kubectl" apply -f - > /dev/null
key=$(openssl rand -hex 32)
"$kubectl" -n "$ns" create secret generic glyd-key --from-literal=key="$key" --dry-run=client -o yaml | "$kubectl" apply -f - > /dev/null
# (GLYD_ENGINE_CACHED_USAGE: a reply's usage says how much of its prompt the cache held, which is what this check reads)
cat > "$tmp/pods.yaml" << 'EOF'
replicas: 3
apiKey: { secretName: glyd-key }
server: { extraEnv: [{ name: GLYD_ENGINE_CACHED_USAGE, value: "1" }] }
llmd: { enabled: true, networkPolicy: { from: [{ podSelector: { matchLabels: { llm-d-router-gateway: router-epp } } }] } }
EOF
"$helm" upgrade --install pods helm/glyd -n "$ns" "${values[@]}" -f "$tmp/pods.yaml" --set model.name="$model" --wait --timeout 20m > /dev/null || fail "the pods did not become ready"
"$helm" upgrade --install router oci://ghcr.io/llm-d/charts/llm-d-router-standalone --version "${ROUTER_VERSION:-v1.1.0}" -n "$ns" "${routers[@]}" \
  --set 'router.modelServers.matchLabels.app\.kubernetes\.io/instance=pods' --set "router.epp.pluginsConfig.plugins[0].parameters.modelName=$model" \
  --wait --timeout 5m > /dev/null || fail "the router did not become ready"

forward() {
  [ -z "$pf" ] || { kill "$pf" 2> /dev/null || true; wait "$pf" 2> /dev/null || true; }
  "$kubectl" -n "$ns" port-forward svc/router-epp "$port:8081" > "$tmp/pf.log" 2>&1 &
  pf=$!
  for _ in $(seq 1 60); do ask /v1/completions "{\"model\":\"$model\",\"prompt\":\"a\",\"max_tokens\":1}" > /dev/null 2>&1 && return; sleep 1; done
  fail "no answer through the router"
}
ask() { curl -sf --max-time 120 -H "Authorization: Bearer $key" -H 'Content-Type: application/json' -d "$2" "http://127.0.0.1:$port$1"; }
# words CONVERSATION: the start all the requests of one conversation share, in words no other has
words() { local i; for i in $(seq 1 120); do printf 'k%s ' "$(printf '%s-%s-%s' "$1" "$i" "$key" | cksum | cut -d' ' -f1)"; done; }
chat() { ask /v1/chat/completions "{\"model\":\"$model\",\"messages\":[{\"role\":\"system\",\"content\":\"$(words "$1")\"},{\"role\":\"user\",\"content\":\"$2\"}],\"max_tokens\":2,\"temperature\":0}"; }
number() { grep -oE "\"$1\":[0-9]+" <<< "$2" | head -1 | cut -d: -f2; }
# found ROUND: of nine conversations of that round, asked again in another order, those whose start the cache held
found() {
  local c r n=0
  for c in 4 8 1 6 3 9 2 7 5; do
    r=$(chat "$1-$c" "and now?") || fail "a chat request"
    [ $(( 10 * $(number cached_tokens "$r" || echo 0) )) -lt $(( 8 * $(number prompt_tokens "$r") )) ] || n=$((n + 1))
  done
  echo "$n"
}
begin() { local c; for c in 1 2 3 4 5 6 7 8 9; do chat "$1-$c" "hello" > /dev/null || fail "a chat request"; done; sleep 2; }

forward
ask /v1/chat/completions "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":2}" > /dev/null || fail "/v1/chat/completions"
ask /v1/messages "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":2}" > /dev/null || fail "/v1/messages"
ask /v1/responses "{\"model\":\"$model\",\"input\":\"hello\",\"max_output_tokens\":2}" > /dev/null || fail "/v1/responses"
say "a request of each API was answered through the router"
[ "$(curl -s -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' -d "{\"model\":\"$model\",\"prompt\":\"a\"}" "http://127.0.0.1:$port/v1/completions")" != 200 ] || fail "a request without the key was answered"
begin a
n=$(found a)
say "$n of 9 conversations' next requests found their start in the cache"
[ "$n" = 9 ] || fail "the router did not send them where their start is"
begin b
"$kubectl" -n "$ns" rollout restart deploy/router-epp > /dev/null
"$kubectl" -n "$ns" rollout status deploy/router-epp --timeout 180s > /dev/null
forward
n=$(found b)
say "$n of 9 after the router was started again between the two"
[ "$n" = 9 ] || fail "a router that starts later does not know what the caches hold"
if [ "${NETPOL:-1}" = 1 ]; then
  ip=$("$kubectl" -n "$ns" get pods -l app.kubernetes.io/instance=pods -o jsonpath='{.items[0].status.podIP}')
  # (the pod's API port answers it, so that what it cannot reach is the policy's doing)
  out=$("$kubectl" -n "$ns" run reach --rm -i --restart=Never --image=busybox:1.38 --quiet -- sh -c "nc -w 5 $ip 8000 < /dev/null && echo api; nc -w 5 $ip 5557 < /dev/null && echo events; nc -w 5 $ip 5558 < /dev/null && echo replay; true" 2> /dev/null || true)
  [ "$(tr -d '\0\r' <<< "$out" | grep -aoE 'api|events|replay' | tr '\n' ' ')" = "api " ] || fail "another pod reaches: $(tr -cd 'a-z \n' <<< "$out")(only api should be)"
  say "another pod reaches the API and not the cache's events"
fi
