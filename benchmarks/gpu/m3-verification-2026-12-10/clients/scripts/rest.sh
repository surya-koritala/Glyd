#!/bin/bash
# The second session (after all.sh): Hermes again with its output budget set (model.max_tokens 8192: without it Hermes asks for the whole context as its reply
# and the server refuses the request), Open WebUI again with the OpenAI connection's models under a prefix, and the streamed LlamaIndex call's wire.
set -uo pipefail
V=${V:?the work directory}
export V
MAP='{"none":{"enable_thinking":false},"minimal":{"enable_thinking":false},"medium":"high"}'
ARGS="--context 65536 --users 2 --reasoning-effort-map '$MAP'" TAG=rest bash "$V/w/session.sh" '
  echo "== hermes"; bash $V/w/clients/agents_check.sh "$URL" --out $V/out/agents-hermes --only hermes
  echo "== open-webui"
  docker rm -f check-owui > /dev/null 2>&1
  docker run -d --network=host -e PORT=3000 -e OLLAMA_BASE_URL=$URL -e OPENAI_API_BASE_URL=$URL/v1 --name check-owui ghcr.io/open-webui/open-webui:main > /dev/null
  $V/venv/bin/python $V/w/clients/openwebui_check.py http://127.0.0.1:3000 --tools
  docker logs check-owui > $V/out/owui-container-2.log 2>&1
  docker rm -f check-owui > /dev/null 2>&1
  echo "== probe_llamaindex"; $V/venv/bin/python $V/w/probe_llamaindex.py "$URL" 2>&1'
