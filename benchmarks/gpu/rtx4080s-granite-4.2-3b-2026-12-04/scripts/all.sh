#!/bin/bash
# The runs of this record in order, one engine on the card at a time: vLLM in float32 (its own distance from bf16 is the tolerance) and in bf16,
# llama.cpp on the bf16 GGUF, Glyd at penguin (twice: the second start finds what the first left), kestrel, linnet and wren, Glyd on the GGUF file,
# and the layer check. Every chat is asked with the template's thinking turned off (enable_thinking: false) in all three engines.
# After a server is ready the streamed completions are timed (time.sh: the four completion prompts, 128 new tokens, three runs each).
set -uo pipefail
W=${W:?the work directory on the machine}
REPO=ibm-granite/granite-4.2-3b
SNAP=/w/$(cd $W && ls -d hub/models--ibm-granite--granite-4.2-3b/snapshots/*)
GGUF=/w/gguf/granite-4.2-3b-bf16.gguf
export CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
jq -c 'select(.kind == "completion")' $W/prompts.jsonl > $W/prompts-c.jsonl
run() {  # TAG KIND MODEL args...: a session whose timing goes to out/time-TAG.txt
  AFTER_READY="{ nvidia-smi --query-gpu=memory.used --format=csv,noheader; bash $W/time.sh http://127.0.0.1:8392 \$(curl -s http://127.0.0.1:8392/v1/models | jq -r '.data[0].id') $W/prompts-c.jsonl 128 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader; } > $W/out/time-$1.txt 2>&1" \
    bash $W/session.sh "$@"
}
bash $W/session.sh vllm-float32 vllm $SNAP --dtype float32 --gpu-memory-utilization 0.96 --max-model-len 8192 --max-logprobs 20
[ -s $W/out/vllm-float32.gen.jsonl ] || { mv $W/out/run-vllm-float32.log $W/out/run-vllm-float32-8192.log; mv $W/out/serve-vllm-float32.log $W/out/serve-vllm-float32-8192.log
  bash $W/session.sh vllm-float32 vllm $SNAP --dtype float32 --gpu-memory-utilization 0.96 --max-model-len 4096 --max-logprobs 20; }
run vllm-bfloat16 vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
run llama-bf16 llama $GGUF -ngl 99 -c 8192 -np 1 --jinja
run glyd-penguin glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
run glyd-penguin-again glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
for lv in kestrel linnet wren; do
  run glyd-$lv glyd $REPO:$lv --users 1 --ctx 8192 --no-draft
done
bash $W/session.sh glyd-gguf glyd $GGUF --users 1 --ctx 8192 --no-draft
[ -s $W/out/glyd-penguin.ids.jsonl ] && bash $W/kindcheck.sh $W/out/glyd-penguin.ids.jsonl
echo all-done > $W/out/all.done
