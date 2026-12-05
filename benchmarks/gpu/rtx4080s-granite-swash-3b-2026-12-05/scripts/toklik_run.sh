#!/bin/bash
export W=$HOME/glyd-scratch/swashrec-w
P=$(pgrep -f "bash chain[4].sh" | head -1)
[ -n "$P" ] && timeout 3600 tail --pid=$P -f /dev/null
SNAP=/w/$(cd $W && ls -d hub/models--ibm-granite--granite-swash-3b-a600m/snapshots/*)
PROMPTS=/dev/null AFTER_READY="bash $W/toklik.sh http://127.0.0.1:8392 \$(curl -s http://127.0.0.1:8392/v1/models | jq -r .data[0].id) $W/out/swash-penguin.ids.jsonl $W/out/swash-vllm.ids.jsonl c-code c-long > $W/out/toklik-glyd.tsv 2>&1" bash $W/session.sh toklik-glyd glyd ibm-granite/granite-swash-3b-a600m:penguin --users 1 --ctx 8192 --no-draft
PROMPTS=/dev/null AFTER_READY="bash $W/toklik.sh http://127.0.0.1:8392 ref $W/out/swash-penguin.ids.jsonl $W/out/swash-vllm.ids.jsonl c-code c-long > $W/out/toklik-vllm.tsv 2>&1" bash $W/session.sh toklik-vllm vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
echo done > $W/out/toklik.done
