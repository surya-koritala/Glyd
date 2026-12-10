#!/bin/bash
# The client checks of tests/clients against a real model: Qwen4-35B-A3B at wren on the L4 (session.sh's default), 65,536 tokens of context.
# run.sh: the OpenAI, Anthropic, Ollama, LangChain and Open Responses checks, each with its library's newest release; then tiny_check.py: every
# client and the two agent frameworks through a forced tool call held to the tool's whole schema, the call run and the result sent back.
set -uo pipefail
V=${V:?the work directory}
export V
TAG=matrix bash "$V/w/session.sh" '
  echo "== run.sh"; VENV=$V/venv bash $V/w/clients/run.sh "$URL"
  echo "== tiny_check.py"; $V/venv/bin/python $V/w/clients/tiny_check.py "$URL"'
