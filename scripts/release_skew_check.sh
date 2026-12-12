#!/usr/bin/env bash
# The skew rule's check (RELEASING.md, Two releases side by side): two builds of the engine serve the same small random model on the CPU, one after the
# other, and are held to what replicas of two releases behind one gateway need of each other:
#   - the same HTTP contract: /version's `api` (glyd-serve/N) is the same;
#   - every metric family the older exports after a request, the newer exports too (a dashboard, an alert or an autoscaler on the older's names keeps
#     reading the newer);
#   - every field of the older's /v1/glyd/info to its second level, the newer has, of the same JSON kind;
#   - the same completion, chat and streamed requests answered 200 by both, each answer with the older's keys.
# usage: scripts/release_skew_check.sh OLDER NEWER [MAKER]
#        scripts/release_skew_check.sh --selftest      (the comparisons on made-up answers: each broken rule refused, in its words)
#   OLDER, NEWER: a glyd or glyd-engine program, or a release's version X.Y.Z (its Linux x86_64 engine tarball from the release page, its sha256 checked)
#   MAKER: a development build's glyd-engine that makes the model (`logitsmodel`; default NEWER, which must then be one)
#   env PORT (18471)
set -euo pipefail
command -v jq > /dev/null || { echo "release skew check: needs jq" >&2; exit 2; }
tmp=$(mktemp -d)
server=""
trap '[ -z "$server" ] || kill "$server" 2> /dev/null || true; rm -rf "$tmp"' EXIT
fail() { printf 'release skew check: %s\n' "$*" >&2; exit 1; }
port=${PORT:-18471}
# a program: a path, or a release's engine fetched
program() {
  if [ -x "$1" ]; then echo "$1"; return; fi
  [[ "$1" =~ ^[0-9]+\.[0-9]+\.[0-9]+([a-z]+[0-9]+)?$ ]] || fail "$1: neither a program nor a release's version"
  local d="$tmp/v$1" f="glyd-engine-v$1-linux-x86_64.tar.gz"
  mkdir -p "$d"
  curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "$d/$f" "https://github.com/surya-koritala/Glyd/releases/download/v$1/$f"
  curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "$d/$f.sha256" "https://github.com/surya-koritala/Glyd/releases/download/v$1/$f.sha256"
  (cd "$d" && echo "$(cut -d' ' -f1 "$f.sha256")  $f" | sha256sum --check --quiet) || fail "v$1's tarball does not match its sha256"
  tar -xzf "$d/$f" -C "$d"
  echo "$d/glyd-engine-v$1-linux-x86_64/glyd-engine"
}
# serve with one program, ask what the check compares, stop
ask() {
  local name=$1 prog=$2 out="$tmp/$1"
  mkdir -p "$out"
  "$prog" serve "$tmp/model" --device cpu --port "$port" --ctx 1024 --users 2 > "$out/serve.log" 2>&1 &
  server=$!
  for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$port/ready" > /dev/null && break; kill -0 "$server" 2> /dev/null || break; sleep 1; done
  curl -sf "http://127.0.0.1:$port/ready" > /dev/null || { tail -20 "$out/serve.log"; fail "$name ($prog) did not become ready"; }
  curl -sf "http://127.0.0.1:$port/version" > "$out/version"
  curl -sf "http://127.0.0.1:$port/v1/glyd/info" > "$out/info"
  local j='Content-Type: application/json'
  curl -s -o "$out/completion" -w '%{http_code}' -H "$j" -d '{"prompt":"Hello","max_tokens":8,"temperature":0}' "http://127.0.0.1:$port/v1/completions" > "$out/completion.status"
  curl -s -o "$out/chat" -w '%{http_code}' -H "$j" -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":8,"temperature":0}' "http://127.0.0.1:$port/v1/chat/completions" > "$out/chat.status"
  curl -s -o "$out/stream" -w '%{http_code}' -H "$j" -d '{"prompt":"Hello","max_tokens":8,"temperature":0,"stream":true}' "http://127.0.0.1:$port/v1/completions" > "$out/stream.status"
  curl -sf "http://127.0.0.1:$port/metrics" > "$out/metrics"
  kill "$server"
  wait "$server" 2> /dev/null || true
  server=""
}
# the rule, between the answers of two servers (each a directory: version, info, metrics, and each request's answer and status)
compare() {
  local vo vn ao an gone lost miss kn p k r d
  vo=$(jq -r .version "$1/version")
  vn=$(jq -r .version "$2/version")
  echo "release skew check: $vo beside $vn"

  # the contract
  ao=$(jq -r .api "$1/version")
  an=$(jq -r .api "$2/version")
  [ "$ao" = "$an" ] || fail "$vo says api $ao and $vn says $an: a release that changes the contract is not rolled beside the one before it (RELEASING.md)"
  # the metric families
  grep '^# TYPE ' "$1/metrics" | cut -d' ' -f3 | sort -u > "$1/families"
  grep '^# TYPE ' "$2/metrics" | cut -d' ' -f3 | sort -u > "$2/families"
  gone=$(comm -23 "$1/families" "$2/families" | tr '\n' ' ')
  [ -z "$gone" ] || fail "metric families of $vo that $vn does not export: $gone"
  # the info's fields, to the second level, and their kinds
  fields='[paths | select(length <= 2 and all(.[]; type == "string"))] | map(join(".")) | .[]'
  kinds() { jq -r "$fields" "$1" | sort -u | while read -r p; do printf '%s %s\n' "$p" "$(jq -r --arg p "$p" 'getpath($p | split(".")) | type' "$1")"; done; }
  kinds "$1/info" > "$1/fields"
  kinds "$2/info" > "$2/fields"
  lost=""
  while read -r p k; do
    kn=$(awk -v p="$p" '$1 == p {print $2}' "$2/fields")
    # (a value null in one and set in the other is the same field)
    [ -n "$kn" ] && { [ "$kn" = "$k" ] || [ "$k" = null ] || [ "$kn" = null ]; } || lost="$lost $p($k${kn:+ -> $kn})"
  done < "$1/fields"
  [ -z "$lost" ] || fail "fields of $vo's /v1/glyd/info that $vn lacks or gives another kind:$lost"
  # the answers
  for r in completion chat stream; do
    for d in "$1" "$2"; do [ "$(cat "$d/$r.status")" = 200 ] || fail "$(jq -r .version "$d/version")'s $r answered $(cat "$d/$r.status")"; done
  done
  for r in completion chat; do
    # (an array's members by one name, []: every key a choice has, whichever choice)
    keys() { jq -r '[paths | map(if type == "number" then "[]" else . end) | join(".")] | unique | .[]' "$1"; }
    miss=$(comm -23 <(keys "$1/$r") <(keys "$2/$r") | tr '\n' ' ')
    [ -z "$miss" ] || fail "keys of $vo's $r answer that $vn's lacks: $miss"
  done
  grep -q 'data: \[DONE\]' "$2/stream" && grep -q 'data: \[DONE\]' "$1/stream" || fail "a stream did not end with [DONE]"
  echo "release skew check: $vo and $vn: api $an; $(wc -l < "$1/families") metric families of $vo, all in $vn ($(wc -l < "$2/families")); $(wc -l < "$1/fields") info fields of $vo, all in $vn; the same requests answered with $vo's keys"
}

if [ "${1:-}" = --selftest ]; then
  # made-up answers: the same twice passes; each broken rule fails in its words
  mk() {
    local d="$tmp/st/$1" v=$2 api=$3 fams=$4 info=$5
    mkdir -p "$d"
    printf '{"version":"%s","api":"%s"}' "$v" "$api" > "$d/version"
    printf '%s' "$info" > "$d/info"
    for f in $fams; do printf '# TYPE %s gauge\n%s 1\n' "$f" "$f"; done > "$d/metrics"
    printf '{"id":"cmpl-1","choices":[{"text":"x","finish_reason":"length"}],"usage":{"completion_tokens":8}}' > "$d/completion"
    printf '{"id":"chatcmpl-1","choices":[{"message":{"role":"assistant","content":"x"}}]}' > "$d/chat"
    printf 'data: {}\n\ndata: [DONE]\n\n' > "$d/stream"
    for r in completion chat stream; do echo 200 > "$d/$r.status"; done
  }
  info='{"api":"glyd-serve/1","model":{"name":"m","level":"penguin"},"limits":{"context":1024}}'
  mk a 1.0.0 glyd-serve/1 "glyd_ready glyd_queue_depth" "$info"
  mk b 1.1.0 glyd-serve/1 "glyd_ready glyd_queue_depth glyd_new_family" '{"api":"glyd-serve/1","model":{"name":"m","level":"penguin","new":1},"limits":{"context":1024}}'
  mk api 2.0.0 glyd-serve/2 "glyd_ready glyd_queue_depth" "$info"
  mk fam 1.1.0 glyd-serve/1 "glyd_ready" "$info"
  mk field 1.1.0 glyd-serve/1 "glyd_ready glyd_queue_depth" '{"api":"glyd-serve/1","model":{"name":"m"},"limits":{"context":1024}}'
  mk kind 1.1.0 glyd-serve/1 "glyd_ready glyd_queue_depth" '{"api":"glyd-serve/1","model":{"name":"m","level":"penguin"},"limits":{"context":"1024"}}'
  mk key 1.1.0 glyd-serve/1 "glyd_ready glyd_queue_depth" "$info"
  printf '{"id":"cmpl-1","choices":[{"text":"x"}],"usage":{"completion_tokens":8}}' > "$tmp/st/key/completion"
  mk status 1.1.0 glyd-serve/1 "glyd_ready glyd_queue_depth" "$info"
  echo 503 > "$tmp/st/status/chat.status"
  ( compare "$tmp/st/a" "$tmp/st/b" ) > /dev/null || { echo "selftest: a release that adds was refused" >&2; exit 1; }
  for c in "api:changes the contract" "fam:metric families" "field:lacks or gives another kind: model.level" "kind:limits.context(number -> string)" "key:choices.[].finish_reason" "status:chat answered 503"; do
    name=${c%%:*} want=${c#*:}
    if out=$( ( compare "$tmp/st/a" "$tmp/st/$name" ) 2>&1 ); then echo "selftest: $name was not refused" >&2; exit 1; fi
    grep -qF -- "$want" <<< "$out" || { echo "selftest: $name refused in other words: $out" >&2; exit 1; }
  done
  echo "release skew check: selftest ok (an addition passes; a changed api, a lost metric family, a lost info field, a field of another kind, a lost answer key and a refused request each fail)"
  exit 0
fi
older=${1:?OLDER}
newer=${2:?NEWER}
old=$(program "$older")
new=$(program "$newer")
maker=${3:-$new}
export HOME="$tmp/home" GLYD_CACHE="$tmp/cache" HF_HUB_OFFLINE=1
mkdir -p "$HOME"
"$maker" logitsmodel qwen35 "$tmp/model" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; fail "the model was not made"; }

ask older "$old"
ask newer "$new"
compare "$tmp/older" "$tmp/newer"
