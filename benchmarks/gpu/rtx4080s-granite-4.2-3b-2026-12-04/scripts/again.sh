#!/bin/bash
# Glyd at penguin and vLLM in bf16 once more, after the CI job that had 252 MiB of the card during all.sh's sessions had ended: the same prompts and timings.
set -uo pipefail
W=${W:?the work directory on the machine}
REPO=ibm-granite/granite-4.2-3b
SNAP=/w/$(cd $W && ls -d hub/models--ibm-granite--granite-4.2-3b/snapshots/*)
export CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
run() {
  AFTER_READY="{ nvidia-smi --query-gpu=memory.used --format=csv,noheader; bash $W/time.sh http://127.0.0.1:8392 \$(curl -s http://127.0.0.1:8392/v1/models | jq -r '.data[0].id') $W/prompts-c.jsonl 128 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader; } > $W/out/time-$1.txt 2>&1" \
    bash $W/session.sh "$@"
}
run glyd-penguin-quiet glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
run vllm-bfloat16-quiet vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
run llama-bf16-quiet llama /w/gguf/granite-4.2-3b-bf16.gguf -ngl 99 -c 8192 -np 1 --jinja
echo all-done > $W/out/again.done
