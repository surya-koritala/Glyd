#!/usr/bin/env bash
# Every replica replaced, one at a time, under a steady load, with no failed request (the cluster KUBECONFIG names; a throwaway one: kind, k3s).
# Installs a release with the values files given (two replicas or more), starts a load pod in the cluster (the release's own image, bash: WORKERS
# clients, each a streamed completion of TOKENS tokens on a new connection to the Service, one after another), restarts the workload (a rolling
# replacement: each new pod ready before an old one is told to stop), waits for it, lets the load run on, and fails on any request that was not
# answered 200 with its stream ended ([DONE]). The old pods' logs say what their drain did.
# usage: deploy/replace_check.sh VALUES.yaml...   env HELM, KUBECTL, NAMESPACE (glyd-replace), RELEASE (replace), WORKERS (4), TOKENS (128),
#        SECONDS_OF_LOAD (180)
set -euo pipefail
cd "$(dirname "$0")"
helm=${HELM:-helm}
kubectl=${KUBECTL:-kubectl}
ns=${NAMESPACE:-glyd-replace}
rel=${RELEASE:-replace}
workers=${WORKERS:-4}
tokens=${TOKENS:-128}
dur=${SECONDS_OF_LOAD:-180}
[ $# -gt 0 ] || { echo "usage: deploy/replace_check.sh VALUES.yaml..." >&2; exit 2; }
values=()
for f in "$@"; do values+=(-f "$f"); done
tmp=$(mktemp -d)
logs=()
cleanup() {
  for p in "${logs[@]}"; do kill "$p" 2> /dev/null || true; done
  if [ "${KEEP:-0}" != 1 ]; then
    "$helm" uninstall "$rel" -n "$ns" --wait > /dev/null 2>&1 || true
    "$kubectl" delete namespace "$ns" --wait=false > /dev/null 2>&1 || true
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT
fail() { printf 'replace check: %s\n' "$*" >&2; "$kubectl" -n "$ns" get pods -o wide >&2 || true; exit 1; }
"$helm" upgrade --install "$rel" helm/glyd -n "$ns" --create-namespace "${values[@]}" --wait --timeout 15m > /dev/null || fail "the release did not become ready"
sel="app.kubernetes.io/name=glyd,app.kubernetes.io/instance=$rel"
"$kubectl" -n "$ns" wait --for=condition=Ready pod -l "$sel" --timeout=15m > /dev/null || fail "the replicas did not become ready"
kind=deployment
"$kubectl" -n "$ns" get deployment -l "$sel" -o name | grep -q . || kind=leaderworkerset
workload=$("$kubectl" -n "$ns" get "$kind" -l "$sel" -o name | head -n 1)
svc=$("$kubectl" -n "$ns" get svc -l "$sel" -o jsonpath='{.items[0].metadata.name}')
port=$("$kubectl" -n "$ns" get svc "$svc" -o jsonpath='{.spec.ports[0].port}')
image=$("$kubectl" -n "$ns" get pods -l "$sel" -o jsonpath='{.items[0].spec.containers[0].image}')
old=$("$kubectl" -n "$ns" get pods -l "$sel" -o jsonpath='{.items[*].metadata.name}')
echo "replace check: $workload, pods $old, $workers clients of $tokens tokens for $dur s"

# the old pods' logs, kept as they go (a pod's log goes with the pod)
for p in $old; do
  "$kubectl" -n "$ns" logs -f "$p" > "$tmp/old-$p.log" 2>&1 &
  logs+=($!)
done

# the load: a line a request (ok, or fail and why), then each client's count
key_env=""
if [ -n "${GLYD_API_KEY_SECRET:-}" ]; then
  key_env="env: [{name: GLYD_API_KEY, valueFrom: {secretKeyRef: {name: ${GLYD_API_KEY_SECRET}, key: key}}}]"
fi
cat > "$tmp/load.yaml" <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $rel-load
  labels: {app.kubernetes.io/name: glyd-load, app.kubernetes.io/instance: $rel}
spec:
  restartPolicy: Never
  automountServiceAccountToken: false
  securityContext: {runAsNonRoot: true, runAsUser: 10001, seccompProfile: {type: RuntimeDefault}}
  containers:
    - name: load
      image: $image
      securityContext: {allowPrivilegeEscalation: false, capabilities: {drop: [ALL]}}
      $key_env
      command:
        - bash
        - -c
        - |
          end=\$(( \$(date +%s) + $dur ))
          body='{"prompt":"Hello","max_tokens":$tokens,"temperature":0,"ignore_eos":true,"stream":true}'
          a="X-Glyd-Load: 1"; [ -z "\${GLYD_API_KEY:-}" ] || a="Authorization: Bearer \$GLYD_API_KEY"
          client() {
            local ok=0 bad=0
            while [ "\$(date +%s)" -lt "\$end" ]; do
              if ! exec 3<>/dev/tcp/$svc/$port; then echo "fail \$1 connect"; bad=\$((bad+1)); sleep 0.2; continue; fi
              printf 'POST /v1/completions HTTP/1.1\r\nHost: $svc\r\n%s\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s' "\$a" "\${#body}" "\$body" >&3
              r=\$(timeout 300 cat <&3); exec 3<&-
              s=\$(head -n 1 <<< "\$r" | tr -d '\r')
              if [[ "\$s" == *" 200 "* ]] && grep -q 'data: \[DONE\]' <<< "\$r"; then ok=\$((ok+1)); else bad=\$((bad+1)); echo "fail \$1 \$(date +%s) \$s \$(tail -c 200 <<< "\$r" | tr -d '\r\n')"; fi
            done
            echo "client \$1: \$ok ok, \$bad failed"
          }
          for w in \$(seq 1 $workers); do client \$w & done
          wait
EOF
"$kubectl" -n "$ns" delete pod "$rel-load" --ignore-not-found --wait > /dev/null
"$kubectl" -n "$ns" apply -f "$tmp/load.yaml" > /dev/null
"$kubectl" -n "$ns" wait --for=condition=Ready "pod/$rel-load" --timeout=120s > /dev/null || fail "the load pod did not start"
t0=$(date +%s)
sleep 15
echo "replace check: restarting $workload under the load"
if [ "$kind" = deployment ]; then
  "$kubectl" -n "$ns" rollout restart "$workload" > /dev/null
else
  # (kubectl's rollout restart does not take a LeaderWorkerSet: the same, an annotation of the pod template)
  "$kubectl" -n "$ns" patch "$workload" --type merge \
    -p "{\"spec\":{\"leaderWorkerTemplate\":{\"workerTemplate\":{\"metadata\":{\"annotations\":{\"glyd.dev/restarted-at\":\"$(date -u +%FT%TZ)\"}}}}}}" > /dev/null
fi
if [ "$kind" = deployment ]; then
  "$kubectl" -n "$ns" rollout status "$workload" --timeout=15m > /dev/null || fail "the rollout did not end"
else
  for _ in $(seq 1 450); do
    gone=1
    for p in $old; do "$kubectl" -n "$ns" get pod "$p" > /dev/null 2>&1 && gone=0; done
    ready=$("$kubectl" -n "$ns" get pods -l "$sel" -o jsonpath='{range .items[*]}{.status.conditions[?(@.type=="Ready")].status}{"\n"}{end}' | grep -c True || true)
    [ "$gone" = 1 ] && [ "$ready" -ge 1 ] && break
    sleep 2
  done
fi
took=$(( $(date +%s) - t0 - 15 ))
new=$("$kubectl" -n "$ns" get pods -l "$sel" -o jsonpath='{.items[*].metadata.name}')
echo "replace check: replaced in $took s: $old -> $new"
[ $(( took + 15 + 20 )) -lt "$dur" ] || fail "the replacement outlasted the load ($took s): give SECONDS_OF_LOAD more"
"$kubectl" -n "$ns" wait --for=jsonpath='{.status.phase}'=Succeeded "pod/$rel-load" --timeout=$(( dur + 120 ))s > /dev/null || fail "the load pod did not end"
"$kubectl" -n "$ns" logs "$rel-load" > "$tmp/load.log"
cat "$tmp/load.log" | grep -E '^client|^fail' | head -40
for p in $old; do echo "  $p: $(grep -E 'SIGTERM|drain' "$tmp/old-$p.log" | tr '\n' ' ')"; done
ok=$(awk '/^client/ {s += $3} END {print s + 0}' "$tmp/load.log")
bad=$(awk '/^client/ {s += $5} END {print s + 0}' "$tmp/load.log")
[ "$(grep -c '^client' "$tmp/load.log")" = "$workers" ] || fail "not every client said its count"
[ "$ok" -gt 0 ] && [ "$bad" = 0 ] || fail "$bad of $(( ok + bad )) requests failed while the replicas were replaced"
echo "replace check: every replica replaced under load; $ok requests, none failed"
