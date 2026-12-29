#!/usr/bin/env bash
# A gateway and the agent frameworks against small random models made here (gpu-tests.yml): LiteLLM's proxy, LangGraph and PydanticAI (tests/clients/frameworks_check.py), CrewAI (crewai_check.py) and the
# Vercel AI SDK from TypeScript (ai_sdk_check.mts), each at its newest release. Three servers: one with a key; one of a single user and a single place in its queue, for what a client says of a server that is
# too busy; and one of an embedding model. LiteLLM's proxy and CrewAI have environments of their own (CrewAI holds the OpenAI SDK at an older major release). Nothing is sent out but the packages' downloads:
# the clients' telemetry is off. Without Node 22.18 or newer (it runs TypeScript as it is) the AI SDK's check is skipped, and says so.
# usage: ci_serve_frameworks.sh ENGINE     env PORT (8361, and the two after it), DEVICE (cpu: on the CPU), WORK (a folder that keeps the environments; else a temporary one)
set -euo pipefail
E=$1
PORT=${PORT:-8361}
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
work=${WORK:-$tmp}
pids=()
cleanup() {
    for p in ${pids[@]+"${pids[@]}"}; do kill "$p" 2> /dev/null || true; done
    wait 2> /dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT
export GLYD_CACHE="$tmp/cache" PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1

# the environments, side by side: NAME PACKAGES...
environment() {
    local name=$1
    shift
    [ -x "$work/$name/bin/python" ] || python3 -m venv "$work/$name"
    "$work/$name/bin/pip" install -q --upgrade "$@"
}
environment main openai httpx langgraph langchain-openai 'pydantic-ai-slim[openai]' > "$tmp/main.pip" 2>&1 & a=$!
environment litellm 'litellm[proxy]' > "$tmp/litellm.pip" 2>&1 & b=$!
environment crewai crewai > "$tmp/crewai.pip" 2>&1 & c=$!
wait "$a" || { cat "$tmp/main.pip"; exit 1; }
wait "$b" || { cat "$tmp/litellm.pip"; exit 1; }
wait "$c" || { cat "$tmp/crewai.pip"; exit 1; }
node=""
if command -v node > /dev/null && node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 22 || (a === 22 && b >= 18) ? 0 : 1)'; then
    node=yes
    mkdir -p "$work/js"
    (cd "$work/js" && npm install --silent --no-audit --no-fund --ignore-scripts ai@latest @ai-sdk/openai-compatible@latest @ai-sdk/openai@latest zod@latest)
    cp "$here/tests/clients/ai_sdk_check.mts" "$work/js/"
fi

"$E" logitsmodel qwen35 "$tmp/chat" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
# (an embedding model: the plain dense kind with sentence-transformers' files, the mean of its tokens, as ci_serve_embed.sh makes one)
"$E" logitsmodel dense "$tmp/embed" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
python3 - "$tmp/embed" << 'PY'
import json, os, sys
d = sys.argv[1]
size = json.load(open(os.path.join(d, "config.json")))["hidden_size"]
json.dump([{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
           {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}], open(os.path.join(d, "modules.json"), "w"))
os.makedirs(os.path.join(d, "1_Pooling"))
json.dump({"embedding_dimension": size, "pooling_mode": "mean", "include_prompt": True}, open(os.path.join(d, "1_Pooling", "config.json"), "w"))
PY

# a server, in the background: LOG PORT MODEL FLAGS...
serve() {
    local log=$1 port=$2 model=$3
    shift 3
    "$E" serve "$model" --port "$port" ${DEVICE:+--device "$DEVICE"} "$@" > "$tmp/$log.log" 2>&1 &
    pids+=($!)
    for _ in $(seq 1 300); do
        curl -sf "http://127.0.0.1:$port/health" > /dev/null && return 0
        kill -0 "${pids[-1]}" 2> /dev/null || break
        sleep 1
    done
    cat "$tmp/$log.log"
    exit 1
}
# (a key made for this run)
key=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
printf %s "$key" > "$tmp/key"
chat=http://127.0.0.1:$PORT busy=http://127.0.0.1:$((PORT + 1)) embed=http://127.0.0.1:$((PORT + 2))
GLYD_API_KEY=$key serve chat "$PORT" "$tmp/chat" --ctx 4096
serve busy "$((PORT + 1))" "$tmp/chat" --ctx 32768 --users 1 --max-queued-requests 1 --key-policy "$("$work/main/bin/python" "$here/tests/clients/frameworks_check.py" --policy)"
serve embed "$((PORT + 2))" "$tmp/embed"

status=0
"$work/main/bin/python" "$here/tests/clients/frameworks_check.py" "$chat" --key-file "$tmp/key" --busy "$busy" --embed "$embed" --litellm "$work/litellm/bin/litellm" || status=1
"$work/crewai/bin/python" "$here/tests/clients/crewai_check.py" "$chat" --key-file "$tmp/key" --busy "$busy" || status=1
if [ -n "$node" ]; then
    node "$work/js/ai_sdk_check.mts" "$chat" "$tmp/key" "$busy" "$embed" || status=1
else
    echo "SKIP the Vercel AI SDK: there is no Node 22.18 or newer here"
fi
[ "$status" = 0 ] || tail -n 40 "$tmp/chat.log" "$tmp/busy.log" "$tmp/embed.log"
exit "$status"
