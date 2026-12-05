#!/bin/bash
# ibm-granite/granite-swash-3b-a600m: fit, Glyd on the release at every level (penguin twice), vLLM as installed (if it loads the release), and the
# layer check on the release's own tensors (800 real tokens and 4 steps as one sequence, then 800 rows at random).
# After a server is ready the streamed completions are timed (time.sh).
set -uo pipefail
W=${W:?the work directory on the machine}
REPO=ibm-granite/granite-swash-3b-a600m
SNAP=/w/$(cd $W && ls -d hub/models--ibm-granite--granite-swash-3b-a600m/snapshots/*)
jq -c 'select(.kind == "completion")' $W/prompts.jsonl > $W/prompts-c.jsonl
run() {  # TAG KIND MODEL args...: a session whose timing goes to out/time-TAG.txt
  AFTER_READY="{ nvidia-smi --query-gpu=memory.used --format=csv,noheader; bash $W/time.sh http://127.0.0.1:8392 \$(curl -s http://127.0.0.1:8392/v1/models | jq -r '.data[0].id') $W/prompts-c.jsonl 128 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader; } > $W/out/time-$1.txt 2>&1" \
    bash $W/session.sh "$@"
}
bash $W/fit.sh $REPO $REPO:kestrel $REPO:linnet $REPO:wren > $W/out/fit-swash.txt 2>&1
run swash-penguin glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
run swash-penguin-again glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
for lv in kestrel linnet wren; do
  run swash-$lv glyd $REPO:$lv --users 1 --ctx 8192 --no-draft
done
bash $W/session.sh swash-vllm vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
T=$(jq -r 'select(.id == "c-long") | .prompt_ids[0:804] | map(tostring) | join(",")' $W/out/swash-penguin.ids.jsonl)
bash $W/dev.sh kindcheck-swash-real800 kindcheck granite-moe --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --steps 4 --sequence --tokens $T
bash $W/dev.sh kindcheck-swash-random800 kindcheck granite-moe --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --prompt 800 --steps 4
echo all-done > $W/out/swash.done
