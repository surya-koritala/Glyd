#!/bin/bash
# The last session, with the scripts as committed: tests/clients/agents_check.sh (Claude Code, Continue's `cn`, Hermes Agent) and openwebui_check.py --tools,
# then Continue once more with the settings `glyd connect continue` prints (no `capabilities` line) to see whether it calls tools without it.
set -uo pipefail
V=${V:?the work directory}
export V
MAP='{"none":{"enable_thinking":false},"minimal":{"enable_thinking":false},"medium":"high"}'
ARGS="--context 65536 --users 2 --reasoning-effort-map '$MAP'" TAG=final bash "$V/w/session.sh" '
  echo "== agents"; bash $V/w/clients/agents_check.sh "$URL" --out $V/out/agents-final
  echo "== open-webui"
  docker rm -f check-owui > /dev/null 2>&1
  docker run -d --network=host -e PORT=3000 -e OLLAMA_BASE_URL=$URL -e OPENAI_API_BASE_URL=$URL/v1 --name check-owui ghcr.io/open-webui/open-webui:main > /dev/null
  $V/venv/bin/python $V/w/clients/openwebui_check.py http://127.0.0.1:3000 --tools
  docker rm -f check-owui > /dev/null 2>&1
  echo "== continue, connect settings"
  T=$(mktemp -d); mkdir -p $T/p $T/h; echo "The code word is glyd-plain-7731." > $T/p/notes.txt
  printf "name: Glyd\nversion: 1.0.0\nschema: v1\nmodels:\n  - name: Glyd\n    provider: openai\n    model: Qwen/Qwen4-35B-A3B:wren\n    apiBase: $URL/v1\n    apiKey: none\n    roles: [chat, edit, apply]\n" > $T/h/config.yaml
  docker run --rm --network host --user $(id -u):$(id -g) -v $T:/w -v $V/npm:/npm:ro -e HOME=/w/h -e PATH=/npm/bin:/usr/local/bin:/usr/bin:/bin -w /w/p node:22-slim \
    cn -p "The file notes.txt in this directory holds a code word. Read notes.txt, then write the code word alone into a new file answer.txt, then tell me the code word." --config /w/h/config.yaml --auto
  echo "answer.txt: $(cat $T/p/answer.txt 2>/dev/null)"'
