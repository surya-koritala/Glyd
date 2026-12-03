#!/bin/bash
# Writes the eight prompts as JSON lines. The long ones are the first bytes of two of the repository's own documents at the commit measured, cut at a line's end.
# usage: mkprompts.sh REPO_DIR > prompts.jsonl
set -euo pipefail
R=$1
cut_doc() { head -c "$2" "$R/$1" | sed '$d'; }
jq -nc '{id:"c-short",kind:"completion",prompt:"The capital of France is"}'
jq -nc '{id:"c-code",kind:"completion",prompt:"def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"}'
jq -nc '{id:"c-list",kind:"completion",prompt:"The first ten prime numbers are 2, 3, 5,"}'
cut_doc docs/quality.md 6000 | jq -Rsc '{id:"c-long",kind:"completion",prompt:.}'
jq -nc '{id:"chat-short",kind:"chat",messages:[{role:"user",content:"What is 17 times 23? Answer with the number only."}]}'
jq -nc '{id:"chat-system",kind:"chat",messages:[{role:"system",content:"You are a terse assistant. Answer in one sentence."},{role:"user",content:"Why is the sky blue?"}]}'
jq -nc '{id:"chat-turns",kind:"chat",messages:[{role:"user",content:"Name a prime number between 20 and 30."},{role:"assistant",content:"23"},{role:"user",content:"And the next prime after it?"}]}'
cut_doc docs/bench.md 6000 | jq -Rsc '{id:"chat-long",kind:"chat",messages:[{role:"user",content:("Summarise the following document in three sentences.\n\n" + .)}]}'
