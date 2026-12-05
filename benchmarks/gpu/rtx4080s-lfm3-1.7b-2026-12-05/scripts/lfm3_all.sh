#!/bin/bash
# LFM3-1.7B: Glyd on the release at every level (penguin twice), Glyd on the release's 16-bit GGUF file at every level, llama.cpp on the GGUF with its
# repeat penalty set to 1.0 (the file's default is 1.1) at the server and in each request, vLLM as installed (if it loads the release), and the layer
# check on the release's own tensors. Every chat is asked with the template's thinking turned off (enable_thinking: false) in every engine.
set -uo pipefail
W=${W:?the work directory on the machine}
REPO=LiquidAI/LFM3-1.7B
SNAP=/w/$(cd $W && ls -d hub/models--LiquidAI--LFM3-1.7B/snapshots/*)
GGUF=/w/gguf/LFM3-1.7B-BF16.gguf
export CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
jq -c 'select(.kind == "completion")' $W/prompts.jsonl > $W/prompts-c.jsonl
run() {  # TAG KIND MODEL args...: a session whose timing goes to out/time-TAG.txt
  AFTER_READY="{ nvidia-smi --query-gpu=memory.used --format=csv,noheader; bash $W/time.sh http://127.0.0.1:8392 \$(curl -s http://127.0.0.1:8392/v1/models | jq -r '.data[0].id') $W/prompts-c.jsonl 128 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader; } > $W/out/time-$1.txt 2>&1" \
    bash $W/session.sh "$@"
}
bash $W/fit.sh $REPO $REPO:penguin $REPO:kestrel $REPO:linnet $REPO:wren $GGUF > $W/out/fit-lfm.txt 2>&1
run lfm-penguin glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
run lfm-penguin-again glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
for lv in kestrel linnet wren; do
  run lfm-$lv glyd $REPO:$lv --users 1 --ctx 8192 --no-draft
done
run lfm-gguf glyd $GGUF:penguin --users 1 --ctx 8192 --no-draft
for lv in kestrel linnet wren; do
  bash $W/session.sh lfm-gguf-$lv glyd $GGUF:$lv --users 1 --ctx 8192 --no-draft
done
EXTRA='{"repeat_penalty":1.0,"presence_penalty":0,"frequency_penalty":0}' run lfm-llama llama $GGUF -ngl 99 -c 8192 -np 1 --jinja --repeat-penalty 1.0
EXTRA='{"repeat_penalty":1.0,"presence_penalty":0,"frequency_penalty":0}' bash $W/session.sh lfm-llama-again llama $GGUF -ngl 99 -c 8192 -np 1 --jinja --repeat-penalty 1.0
bash $W/session.sh lfm-llama-default llama $GGUF -ngl 99 -c 8192 -np 1 --jinja
bash $W/session.sh lfm-vllm vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
T=$(jq -r 'select(.id == "c-long") | .prompt_ids[0:804] | map(tostring) | join(",")' $W/out/lfm-penguin.ids.jsonl)
bash $W/dev.sh kindcheck-lfm-real800 kindcheck lfm3 --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --steps 4 --sequence --tokens $T
bash $W/dev.sh kindcheck-lfm-random800 kindcheck lfm3 --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --prompt 800 --steps 4
echo all-done > $W/out/lfm.done
