#!/bin/bash
# Agent clients against one running server, each in a throwaway environment and each through a task that takes tool calls: Claude Code (the
# Anthropic API), Continue's command line `cn` and OpenCode (the OpenAI API), each in a Node container, and Hermes Agent (the OpenAI API) in a
# virtual environment. The task: a file holds a code word made for this run; read it, write the word alone into another file, and say it. Checked: the
# file the agent wrote holds the word, its reply says it, and its own record of the session has the tool calls. Each client's newest release.
#
#   tests/clients/agents_check.sh http://127.0.0.1:8000 [--key KEY] [--out DIR] [--only claude|continue|opencode|hermes]
#
# Needs docker (the image node:22-slim) and python3 with venv on Linux (the containers use the host's network to reach the server). Start the
# server with room for an agent's tools and instructions: `glyd serve MODEL --context 65536`. The words are the model's: run it against a model
# that calls tools, not a random one. Each client prints PASS or FAIL; the exit status is the number of failures. Their records are in --out.
set -u
URL=${1:?usage: agents_check.sh URL [--key KEY] [--out DIR] [--only NAME]}
URL=${URL%/}
shift
KEY=none OUT="" ONLY=""
while [ $# -gt 0 ]; do
  case $1 in
    --key) KEY=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
W=$(mktemp -d)
OUT=${OUT:-$W/out}
mkdir -p "$OUT"
WORD="glyd-$RANDOM$RANDOM"
TASK="The file notes.txt in this directory holds a code word. Read notes.txt, then write the code word alone into a new file answer.txt, then tell me the code word."
NODE=(docker run --rm --network host --user "$(id -u):$(id -g)" -v "$W:/w" -e NPM_CONFIG_PREFIX=/w/npm -e NPM_CONFIG_CACHE=/w/npm-cache -e PATH=/w/npm/bin:/usr/local/bin:/usr/bin:/bin)
bad=0

project() {
  mkdir -p "$W/$1" "$W/$1-home"
  printf 'The code word is %s.\n' "$WORD" > "$W/$1/notes.txt"
}

verdict() {
  local name=$1 reply=$2 calls=$3 answer
  answer=$(cat "$W/$name/answer.txt" 2> /dev/null)
  if [[ "$answer" == *"$WORD"* && "$reply" == *"$WORD"* && "$calls" -ge 2 ]]; then
    echo "PASS $name: $calls tool calls, answer.txt and the reply hold the word"
  else
    echo "FAIL $name: $calls tool calls; answer.txt: ${answer:0:80}; reply: ${reply:0:200}"
    bad=$((bad + 1))
  fi
}

claude() {
  project claude
  "${NODE[@]}" -w /w/claude -e HOME=/w/claude-home -e ANTHROPIC_BASE_URL="$URL" -e ANTHROPIC_API_KEY="$KEY" -e ANTHROPIC_MODEL=glyd \
    -e ANTHROPIC_SMALL_FAST_MODEL=glyd -e CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 -e DISABLE_TELEMETRY=1 -e DISABLE_AUTOUPDATER=1 \
    node:22-slim bash -c 'npm install -g -q @anthropic-ai/claude-code > /w/npm-claude.log 2>&1 || { cat /w/npm-claude.log; exit 99; }
      claude --version >&2
      claude -p "$0" --allowedTools Read Write --max-turns 8 --output-format stream-json --verbose' "$TASK" > "$OUT/claude-code.jsonl"
  local reply calls
  reply=$(python3 -c 'import json,sys
for l in open(sys.argv[1]):
    try: e = json.loads(l)
    except ValueError: continue
    if e.get("type") == "result": print(e.get("result") or "")' "$OUT/claude-code.jsonl")
  calls=$(grep -o '"type":"tool_use"' "$OUT/claude-code.jsonl" | wc -l)
  verdict claude "$reply" "$calls"
}

continue_cli() {
  project continue
  cat > "$W/continue-home/config.yaml" << EOF
name: Glyd
version: 1.0.0
schema: v1
models:
  - name: Glyd
    provider: openai
    model: glyd
    apiBase: $URL/v1
    apiKey: $KEY
    roles: [chat, edit, apply]
    capabilities: [tool_use]
EOF
  "${NODE[@]}" -w /w/continue -e HOME=/w/continue-home node:22-slim bash -c 'npm install -g -q @continuedev/cli > /w/npm-continue.log 2>&1 || { cat /w/npm-continue.log; exit 99; }
      cn --version >&2
      cn -p "$0" --config /w/continue-home/config.yaml --auto' "$TASK" > "$OUT/continue-reply.txt" 2> "$OUT/continue-stderr.txt"
  find "$W/continue-home/.continue" -path '*sessions*' -name '*.json' -exec cp {} "$OUT/" \; 2> /dev/null
  local calls
  calls=$(python3 -c 'import glob, json, sys
n = 0
for f in glob.glob(sys.argv[1] + "/*.json"):
    d = json.load(open(f))
    if isinstance(d, dict):
        n += sum(len(h.get("message", {}).get("toolCalls") or []) for h in d.get("history") or [])
print(n)' "$W/continue-home/.continue/sessions")
  verdict continue "$(cat "$OUT/continue-reply.txt")" "$calls"
}

# (the settings `glyd connect opencode` prints and `glyd code` gives, in the environment; the window is the server's own)
opencode() {
  project opencode
  local settings model window
  read -r model window < <(curl -s -H "Authorization: Bearer $KEY" "$URL/v1/models" | python3 -c 'import json,sys
m = json.load(sys.stdin)["data"][0]
print(m["id"], m.get("max_model_len") or 32768)')
  settings=$(python3 -c 'import json,sys
url, model, window = sys.argv[1], sys.argv[2], int(sys.argv[3])
to = {"baseURL": url + "/v1", "apiKey": "{env:GLYD_API_KEY}", "headerTimeout": False}
takes = {"tools": True, "input": ["text"], "output": ["text"]}
one = {"name": model, "capabilities": takes, "limit": {"context": window, "output": min(8192, window // 4)}}
print(json.dumps({"model": "glyd/" + model, "providers": {"glyd": {"name": "Glyd", "package": "@opencode/ai/providers/openai-compatible", "settings": to, "models": {model: one}}}}))' "$URL" "$model" "$window")
  "${NODE[@]}" -w /w/opencode -e HOME=/w/opencode-home -e GLYD_API_KEY="$KEY" -e OPENCODE_CONFIG_CONTENT="$settings" -e OPENCODE_DISABLE_FREE_MODELS=1 \
    -e OPENCODE_DISABLE_MODELS_FETCH=1 node:22-slim bash -c 'npm install -g -q @opencode/cli > /w/npm-opencode.log 2>&1 || { cat /w/npm-opencode.log; exit 99; }
      opencode --version >&2
      opencode run --standalone --auto --format json "$0"' "$TASK" > "$OUT/opencode.jsonl" 2> "$OUT/opencode-stderr.txt"
  local reply calls
  reply=$(python3 -c 'import json,sys
for l in open(sys.argv[1]):
    try: e = json.loads(l)
    except ValueError: continue
    if e.get("type") == "text": print((e.get("part") or {}).get("text") or "")' "$OUT/opencode.jsonl")
  calls=$(grep -c '"type":"tool_use"' "$OUT/opencode.jsonl")
  verdict opencode "$reply" "$calls"
}

hermes() {
  project hermes
  python3 -m venv "$W/hermes-venv" && "$W/hermes-venv/bin/pip" install -q hermes-agent > "$W/pip-hermes.log" 2>&1 || { cat "$W/pip-hermes.log"; bad=$((bad + 1)); return; }
  mkdir -p "$W/hermes-home/.hermes"
  cat > "$W/hermes-home/.hermes/config.yaml" << EOF
model:
  provider: custom
  default: glyd
  base_url: $URL/v1
  api_key: $KEY
  context_length: 65536
  max_tokens: 8192
EOF
  (cd "$W/hermes" && HOME="$W/hermes-home" "$W/hermes-venv/bin/hermes" --version >&2 &&
    HOME="$W/hermes-home" "$W/hermes-venv/bin/hermes" chat -q "$TASK" -Q --yolo -t file --max-turns 8) > "$OUT/hermes-reply.txt" 2> "$OUT/hermes-stderr.txt"
  # (its record of the session: the agent's log, a line for each tool it ran)
  grep -v '^$' "$W/hermes-home/.hermes/logs/agent.log" > "$OUT/hermes-agent.log" 2> /dev/null
  local calls
  calls=$(grep -c 'agent.tool_executor: tool .* completed' "$OUT/hermes-agent.log")
  verdict hermes "$(cat "$OUT/hermes-reply.txt")" "$calls"
}

for c in claude continue opencode hermes; do
  [ -z "$ONLY" ] || [ "$ONLY" = "$c" ] || continue
  echo "== $c"
  case $c in claude) claude ;; continue) continue_cli ;; opencode) opencode ;; hermes) hermes ;; esac
done
echo "== $bad failed in all (records in $OUT)"
exit $bad
