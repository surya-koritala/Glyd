#!/usr/bin/env bash
# The chart's autoscaling on a real cluster (the one KUBECONFIG names; a throwaway one: kind, k3s), with KEDA, a Prometheus that scrapes the release's
# pods, and for ZERO=1 KEDA's HTTP add-on, installed. Installs a release with the values files given (autoscaling on, engine keda) and runs a load in
# the cluster in three steps, the replicas read every 5 s:
#   1. LOW clients for LOW_SECONDS: the count stays at the floor (minReplicas);
#   2. HIGH clients: the count rises to WANT within UP_SECONDS, then does not change for STEADY_SECONDS (the steady load's band);
#   3. no load: the count is back at the floor within DOWN_SECONDS.
# ZERO_VALUES=FILE (values that turn scaleToZero on, with a Host name): then the release is upgraded with them, the count reaches 0, and one request
# sent to the add-on's interceptor with that Host name is answered 200 once a replica has started, with no error to the client.
# A client is the release's own image and bash: a streamed completion of TOKENS tokens on a new connection, one after another.
# usage: deploy/scale_check.sh VALUES.yaml...   env HELM, KUBECTL, NAMESPACE (glyd-scale), RELEASE (scale), LOW (1), HIGH (6), WANT (3), TOKENS (128),
#        LOW_SECONDS (120), UP_SECONDS (240), STEADY_SECONDS (600), DOWN_SECONDS (600), ZERO_VALUES, INTERCEPTOR
#        (keda-add-ons-http-interceptor-proxy.keda:8080), ZERO_SECONDS (900)
set -euo pipefail
cd "$(dirname "$0")"
helm=${HELM:-helm}
kubectl=${KUBECTL:-kubectl}
ns=${NAMESPACE:-glyd-scale}
rel=${RELEASE:-scale}
low=${LOW:-1}
high=${HIGH:-6}
want=${WANT:-3}
tokens=${TOKENS:-128}
[ $# -gt 0 ] || { echo "usage: deploy/scale_check.sh VALUES.yaml..." >&2; exit 2; }
values=()
for f in "$@"; do values+=(-f "$f"); done
tmp=$(mktemp -d)
cleanup() {
  if [ "${KEEP:-0}" != 1 ]; then
    "$helm" uninstall "$rel" -n "$ns" --wait > /dev/null 2>&1 || true
    "$kubectl" delete namespace "$ns" --wait=false > /dev/null 2>&1 || true
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT
fail() { printf 'scale check: %s\n' "$*" >&2; "$kubectl" -n "$ns" get pods,hpa,scaledobject -o wide >&2 || true; exit 1; }
"$helm" upgrade --install "$rel" helm/glyd -n "$ns" --create-namespace "${values[@]}" --wait --timeout 15m > /dev/null || fail "the release did not install"
sel="app.kubernetes.io/name=glyd,app.kubernetes.io/instance=$rel"
dep=$("$kubectl" -n "$ns" get deployment -l "$sel" -o name | head -n 1)
[ -n "$dep" ] || fail "no Deployment (the check scales a Deployment)"
svc=$("$kubectl" -n "$ns" get svc -l "$sel" -o jsonpath='{.items[0].metadata.name}')
port=$("$kubectl" -n "$ns" get svc "$svc" -o jsonpath='{.spec.ports[0].port}')
image=$("$kubectl" -n "$ns" get "$dep" -o jsonpath='{.spec.template.spec.containers[0].image}')
floor=$("$kubectl" -n "$ns" get scaledobject -l "$sel" -o jsonpath='{.items[0].spec.minReplicaCount}' 2> /dev/null || true)
[ -n "$floor" ] || fail "no ScaledObject: the values must turn autoscaling on with engine keda"
[ "$floor" -ge 1 ] || fail "the ramp needs a floor of 1 at least (scale to zero is its own step: ZERO_VALUES)"
replicas() { "$kubectl" -n "$ns" get "$dep" -o jsonpath='{.spec.replicas}'; }
ready() { "$kubectl" -n "$ns" get "$dep" -o jsonpath='{.status.readyReplicas}'; }
t0=$(date +%s)
log() { printf '%4d s  %s\n' "$(( $(date +%s) - t0 ))" "$*"; }
# until COND holds (a shell test of $n, the replicas), within SECONDS: the time it took, or a failure
until_count() {
  local cond=$1 within=$2 what=$3 start n
  start=$(date +%s)
  while :; do
    n=$(replicas)
    if eval "$cond"; then log "$what: $n replicas ($(ready) ready) after $(( $(date +%s) - start )) s"; return 0; fi
    [ $(( $(date +%s) - start )) -lt "$within" ] || fail "$what: not within $within s (replicas $n)"
    sleep 5
  done
}
# the replicas, for SECONDS, never other than N
hold() {
  local want_n=$1 secs=$2 what=$3 end n
  end=$(( $(date +%s) + secs ))
  while [ "$(date +%s)" -lt "$end" ]; do
    n=$(replicas)
    [ "$n" = "$want_n" ] || fail "$what: the count changed to $n"
    sleep 5
  done
  log "$what: $want_n replicas for $secs s, unchanged"
}
load() {
  local name=$1 workers=$2 secs=$3
  "$kubectl" -n "$ns" delete pod "$name" --ignore-not-found --wait > /dev/null
  "$kubectl" -n "$ns" apply -f - > /dev/null <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $name
  labels: {app.kubernetes.io/name: glyd-load, app.kubernetes.io/instance: $rel}
spec:
  restartPolicy: Never
  automountServiceAccountToken: false
  securityContext: {runAsNonRoot: true, runAsUser: 10001, seccompProfile: {type: RuntimeDefault}}
  containers:
    - name: load
      image: $image
      securityContext: {allowPrivilegeEscalation: false, capabilities: {drop: [ALL]}}
      command:
        - bash
        - -c
        - |
          end=\$(( \$(date +%s) + $secs ))
          body='{"prompt":"Hello","max_tokens":$tokens,"temperature":0,"ignore_eos":true,"stream":true}'
          client() {
            local ok=0 bad=0
            while [ "\$(date +%s)" -lt "\$end" ]; do
              if ! exec 3<>/dev/tcp/$svc/$port; then bad=\$((bad+1)); sleep 0.2; continue; fi
              printf 'POST /v1/completions HTTP/1.1\r\nHost: $svc\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s' "\${#body}" "\$body" >&3
              r=\$(timeout 300 cat <&3); exec 3<&-
              if [[ "\$(head -n 1 <<< "\$r")" == *" 200 "* ]] && grep -q 'data: \[DONE\]' <<< "\$r"; then ok=\$((ok+1)); else bad=\$((bad+1)); fi
            done
            echo "client \$1: \$ok ok, \$bad failed"
          }
          for w in \$(seq 1 $workers); do client \$w & done
          wait
EOF
}
log "installed: $dep, floor $floor; $low clients for ${LOW_SECONDS:-120} s"
load "$rel-low" "$low" "${LOW_SECONDS:-120}"
hold "$floor" "${LOW_SECONDS:-120}" "light load ($low clients)"
log "$high clients"
load "$rel-high" "$high" $(( ${UP_SECONDS:-240} + ${STEADY_SECONDS:-600} + 60 ))
until_count '[ "$n" -ge '"$want"' ]' "${UP_SECONDS:-240}" "up"
# (the last replica made ready before the steady stretch is timed)
until_count '[ "$(ready)" = "$n" ]' 300 "ready"
hold "$want" "${STEADY_SECONDS:-600}" "steady load ($high clients)"
"$kubectl" -n "$ns" delete pod "$rel-high" --wait=false > /dev/null
log "no load"
until_count '[ "$n" -le '"$floor"' ]' "${DOWN_SECONDS:-600}" "down"
if [ -n "${ZERO_VALUES:-}" ]; then
  "$helm" upgrade "$rel" helm/glyd -n "$ns" "${values[@]}" -f "$ZERO_VALUES" > /dev/null || fail "the upgrade to scale to zero"
  host=$("$kubectl" -n "$ns" get httpscaledobject -l "$sel" -o jsonpath='{.items[0].spec.hosts[0]}')
  [ -n "$host" ] || fail "ZERO_VALUES made no HTTPScaledObject"
  log "scale to zero on (Host $host)"
  until_count '[ "$n" = 0 ]' "${ZERO_SECONDS:-900}" "to zero"
  ic=${INTERCEPTOR:-keda-add-ons-http-interceptor-proxy.keda:8080}
  log "a request through the interceptor ($ic, Host $host)"
  "$kubectl" -n "$ns" delete pod "$rel-first" --ignore-not-found --wait > /dev/null
  "$kubectl" -n "$ns" run "$rel-first" --restart=Never --image="$image" --overrides='{"spec":{"automountServiceAccountToken":false}}' --command -- bash -c "
    body='{\"prompt\":\"Hello\",\"max_tokens\":8,\"temperature\":0}'
    exec 3<>/dev/tcp/${ic%:*}/${ic##*:} || exit 1
    printf 'POST /v1/completions HTTP/1.1\r\nHost: $host\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s' \"\${#body}\" \"\$body\" >&3
    cat <&3" > /dev/null
  "$kubectl" -n "$ns" wait --for=jsonpath='{.status.phase}'=Succeeded "pod/$rel-first" --timeout=900s > /dev/null || fail "the first request's pod did not end"
  "$kubectl" -n "$ns" logs "$rel-first" > "$tmp/first"
  head -n 1 "$tmp/first" | grep -q ' 200 ' && grep -q '"completion_tokens":8' "$tmp/first" || fail "the first request from zero: $(head -c 400 "$tmp/first")"
  log "from zero: the first request answered 200 (8 tokens), the count now $(replicas)"
fi
for p in "$rel-low"; do "$kubectl" -n "$ns" logs "$p" 2> /dev/null | grep '^client' || true; done
echo "scale check: the floor held, up to $want under load and unchanged for ${STEADY_SECONDS:-600} s, back down$([ -n "${ZERO_VALUES:-}" ] && echo ', from zero with no client error')"
