#!/usr/bin/env bash
# The gRPC routers before Glyd on one computer: two servers of MODEL with `--grpc-port`, NVIDIA Dynamo's frontend with a sidecar for each, and the Shepherd
# model gateway (SMG). Of each router it checks that
#   - a chat it answers has the text and the prompt's length Glyd's own HTTP route gives (the router renders the chat and tokenizes it itself), whole and streamed;
#   - a reply held to a JSON schema is of that schema;
#   - of nine conversations sent one after another, each one's next request finds its start in the cache of the server that has it;
#   - a client that goes away ends its request on the server;
#   - with one of the two servers stopped, the other answers.
# Needs a GPU with room for both (the CPU backend keeps no prefixes to route by), and Python with both routers: python3 -m venv V && V/bin/pip install ai-dynamo smg
# usage: PYTHON=V/bin/python deploy/routers_check.sh MODEL [FLAGS of glyd serve...]      a released model that chats, in the Hub's cache or a directory
# env GLYD (default: glyd on PATH), ROUTERS ("dynamo smg"), BASE (the first of the ports used, 18400), LOGS (a directory to keep the logs in)
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: PYTHON=V/bin/python deploy/routers_check.sh MODEL [FLAGS...]" >&2; exit 2; }
model=$1; shift
glyd=${GLYD:-glyd}
py=${PYTHON:-python3}
base=${BASE:-18400}
tmp=${LOGS:-$(mktemp -d)}
mkdir -p "$tmp"
pids=()
say() { printf 'routers check: %s\n' "$*"; }
cleanup() {
  local p
  for p in ${pids[@]+"${pids[@]}"}; do kill "$p" 2> /dev/null || true; done
  for p in ${pids[@]+"${pids[@]}"}; do wait "$p" 2> /dev/null || true; done
  [ -n "${LOGS:-}" ] || rm -rf "$tmp"
}
trap cleanup EXIT
fail() { say "$*" >&2; tail -n 5 "$tmp"/*.log >&2 || true; exit 1; }
# begin NAME COMMAND...: started in the background, its output in NAME.log, its pid in `last`
begin() { local n=$1; shift; "$@" > "$tmp/$n.log" 2>&1 < /dev/null & last=$!; pids+=("$last"); }
until_ok() { local i; for i in $(seq 1 "$1"); do "${@:3}" > /dev/null 2>&1 && return; sleep 1; done; fail "$2"; }

ask() { curl -sf --max-time 120 -H 'Content-Type: application/json' -d "$2" "$1/v1/chat/completions"; }
body() { printf '{"model":"checked","messages":[%s],"max_tokens":%s,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}%s}' "$1" "$2" "${3:-}"; }
user() { printf '{"role":"user","content":"%s"}' "$1"; }
number() { grep -oE "\"$1\": ?[0-9]+" <<< "$2" | head -1 | grep -oE '[0-9]+$'; }
# the reply's text, as it is written in the JSON
text() { grep -oE '"content": ?"([^"\\]|\\.)*"' <<< "$1" | sed -E 's/^"content": ?"//; s/"$//' | tr -d '\n'; }
words() { local i; for i in $(seq 1 120); do printf 'k%s ' "$(printf '%s-%s-%s' "$1" "$i" "$$" | cksum | cut -d' ' -f1)"; done; }
talk() { ask "$1" "$(body "{\"role\":\"system\",\"content\":\"$(words "$2")\"},$(user "$3")" 2)"; }
running() { local i n=0; for i in 1 2; do n=$((n + $(curl -s "http://127.0.0.1:$((base + i))/metrics" | awk '/^vllm:num_requests_running/ { n = int($NF) } END { print n + 0 }'))); done; echo "$n"; }

# the prompt tokens the two servers have found in their caches (a router's own answer need not say it: Dynamo 1.6's does not)
found() { local i; for i in 1 2; do curl -s "http://127.0.0.1:$((base + i))/metrics"; done | awk '/^glyd_prefix_cache_hit_tokens_total/ { n += $NF } END { print n + 0 }'; }

servers=()
serve() {
  GLYD_SERVICE=0 GLYD_ENGINE_KV_EVENTS=1 GLYD_ENGINE_CACHED_USAGE=1 begin "glyd$1" "$glyd" serve "$model" --served-model-name checked --port $((base + $1)) --grpc-port $((base + 10 + $1)) \
    --kv-events-zmq "tcp://127.0.0.1:$((base + 20 + $1))" --kv-events-replay "tcp://127.0.0.1:$((base + 30 + $1))" "${@:2}"
  servers[$1]=$last
  until_ok 900 "Glyd server $1 did not become ready" curl -sf "http://127.0.0.1:$((base + $1))/ready"
}
# (one after the other: the second is planned in the memory the first leaves)
serve 1 "$@"
serve 2 "$@"

check() {
  local name=$1 url=$2 q r want c had n=0
  q=$(user "Name three rivers of Europe and the sea each one flows into.")
  want=$(ask "http://127.0.0.1:$((base + 1))" "$(body "$q" 48)") || fail "Glyd's own answer"
  r=$(ask "$url" "$(body "$q" 48)") || fail "$name: a chat"
  [ -n "$(text "$want")" ] || fail "the model says nothing: $want"
  [ "$(text "$r")" = "$(text "$want")" ] || fail "$name: another text than Glyd's: $(text "$r") -- $(text "$want")"
  [ "$(number prompt_tokens "$r")" = "$(number prompt_tokens "$want")" ] || fail "$name: another prompt than Glyd's: $r -- $want"
  r=$(ask "$url" "$(body "$q" 48 ',"stream":true')") || fail "$name: a streamed chat"
  [ "$(text "$r")" = "$(text "$want")" ] || fail "$name, streamed: another text than Glyd's: $(text "$r")"
  say "$name: a chat has the text and the prompt Glyd's own route gives, whole and streamed"
  r=$(ask "$url" "$(body "$(user "Oslo is the capital of which country, and how many people live there?")" 80 \
    ',"response_format":{"type":"json_schema","json_schema":{"name":"a","schema":{"type":"object","properties":{"country":{"type":"string"},"people":{"type":"integer"}},"required":["country","people"],"additionalProperties":false}}}')") || fail "$name: a chat held to a schema"
  grep -qE '^\{(\\n| )*\\"country\\": ?\\".*\\",(\\n| )*\\"people\\": ?[0-9]+(\\n| )*\}$' <<< "$(text "$r")" || fail "$name: not of the schema: $(text "$r")"
  say "$name: a reply held to a JSON schema is of it"
  for c in 1 2 3 4 5 6 7 8 9; do talk "$url" "$name-$c" "hello" > /dev/null || fail "$name: a conversation's first request"; done
  sleep 2
  for c in 4 8 1 6 3 9 2 7 5; do
    had=$(found)
    r=$(talk "$url" "$name-$c" "and now?") || fail "$name: a conversation's next request"
    [ $((10 * ($(found) - had))) -lt $((8 * $(number prompt_tokens "$r"))) ] || n=$((n + 1))
  done
  say "$name: $n of 9 conversations' next requests found their start in the cache"
  [ "$n" = 9 ] || fail "$name does not send them where their start is"
  curl -s --max-time 2 -o /dev/null -H 'Content-Type: application/json' -d "$(body "$(user "Count from one to ten thousand in words.")" 3000 ',"stream":true,"ignore_eos":true')" "$url/v1/chat/completions" || true
  sleep 2
  n=$(running)
  [ "$n" = 0 ] || fail "$name: $n requests still run after their client went"
  say "$name: a client that goes away ends its request"
}

up() {
  case $1 in
    dynamo)
      mkdir -p "$tmp/found"
      export DYN_DISCOVERY_BACKEND=file DYN_FILE_KV="$tmp/found"
      # (a sidecar whose server went stays known until it stops too, as it does with their pod: a request sent there goes on to another, once)
      begin dynamo "$py" -m dynamo.frontend --router-mode kv --migration-limit 1 --http-host 127.0.0.1 --http-port $((base + 5))
      for i in 1 2; do DYN_SYSTEM_PORT=$((base + 40 + i)) begin "sidecar$i" "$py" -m dynamo.vllm.sidecar --grpc-endpoint "127.0.0.1:$((base + 10 + i))"; done
      url=http://127.0.0.1:$((base + 5)) ;;
    smg)
      begin smg "$(dirname "$(command -v "$py")")/smg" launch --host 127.0.0.1 --port $((base + 6)) --prometheus-port $((base + 7)) --policy cache_aware \
        --worker-urls "grpc://127.0.0.1:$((base + 11))" "grpc://127.0.0.1:$((base + 12))"
      url=http://127.0.0.1:$((base + 6)) ;;
    *) fail "ROUTERS: dynamo and smg are known, not $1" ;;
  esac
  until_ok 120 "$1 did not find the servers" ask "$url" "$(body "$(user hi)" 1)"
  sleep 5
}

urls=()
for r in ${ROUTERS:-dynamo smg}; do
  up "$r"
  urls+=("$r $url")
  check "$r" "$url"
done
kill "${servers[2]}"
wait "${servers[2]}" 2> /dev/null || true
for u in "${urls[@]}"; do
  until_ok 60 "${u%% *}: no answer with one of the servers stopped" ask "${u#* }" "$(body "$(user hi)" 1)"
  for c in 1 2 3 4; do talk "${u#* }" "late-$c" "hello" > /dev/null || fail "${u%% *}: a request with one of the servers stopped"; done
  say "${u%% *}: with one server stopped, the other answers"
done
say "passed"
