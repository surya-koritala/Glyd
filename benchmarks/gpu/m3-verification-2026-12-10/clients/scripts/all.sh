#!/bin/bash
# One session for the rest (Qwen4-35B-A3B at wren on the L4, 65,536 tokens, 2 users), the server given a table from OpenAI's efforts to the release's
# (--reasoning-effort-map: none and minimal as thinking off, medium as high; the release's template takes off, low, high and xhigh):
#   1. openai_check.py and openresponses_check.py again (the Responses checks ask for the effort minimal);
#   2. tests/clients/agents_check.sh: Claude Code, Continue's `cn` and Hermes Agent, each through a task of tool calls;
#   3. Open WebUI (owui.sh's container) and openwebui_check.py --tools;
#   4. probe_stream.py and tiny_check.py's streamed LlamaIndex check alone (the matrix's run found its call's joined arguments not JSON).
set -uo pipefail
V=${V:?the work directory}
export V
MAP='{"none":{"enable_thinking":false},"minimal":{"enable_thinking":false},"medium":"high"}'
ARGS="--context 65536 --users 2 --reasoning-effort-map '$MAP'" TAG=all bash "$V/w/session.sh" '
  echo "== openai (with the effort table)"; $V/venv/bin/python $V/w/clients/openai_check.py "$URL"
  echo "== openresponses (with the effort table)"; $V/venv/bin/python $V/w/clients/openresponses_check.py "$URL"
  echo "== agents"; bash $V/w/clients/agents_check.sh "$URL" --out $V/out/agents
  echo "== open-webui"
  docker rm -f check-owui > /dev/null 2>&1
  docker run -d --network=host -e PORT=3000 -e OLLAMA_BASE_URL=$URL -e OPENAI_API_BASE_URL=$URL/v1 --name check-owui ghcr.io/open-webui/open-webui:main > /dev/null
  docker exec check-owui sh -c "grep -m1 \"\\\"version\\\"\" /app/package.json"
  $V/venv/bin/python $V/w/clients/openwebui_check.py http://127.0.0.1:3000 --tools
  docker logs check-owui > $V/out/owui-container.log 2>&1
  docker rm -f check-owui > /dev/null 2>&1
  echo "== probe_stream"; $V/venv/bin/python $V/w/probe_stream.py "$URL"
  echo "== llamaindex streamed"; $V/venv/bin/python $V/w/clients/tiny_check.py "$URL" --only llamaindex_function_agent_streamed 2>&1'
