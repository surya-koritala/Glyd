#!/bin/bash
# Both engines given the token ids Glyd fed for each of the eight prompts (the prompt an array of ids, a completion), so that the comparison does
# not rest on either tokenizer: vLLM as installed tokenizes this release another way (the record).
export W=$HOME/glyd-scratch/swashrec-w
SNAP=/w/$(cd $W && ls -d hub/models--ibm-granite--granite-swash-3b-a600m/snapshots/*)
PROMPTS=$W/prompts-swash-ids.jsonl bash $W/session.sh swash-ids-vllm vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
PROMPTS=$W/prompts-swash-ids.jsonl bash $W/session.sh swash-ids-vllm-again vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
PROMPTS=$W/prompts-swash-ids.jsonl bash $W/session.sh swash-ids-glyd glyd ibm-granite/granite-swash-3b-a600m:penguin --users 1 --ctx 8192 --no-draft
PROMPTS=$W/prompts-swash-ids.jsonl bash $W/session.sh swash-ids-vllm-f32 vllm $SNAP --dtype float32 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
bash $W/summary_pairs.sh $W/out "swash-ids-vllm swash-ids-vllm-again" "swash-ids-vllm-f32 swash-ids-vllm" "swash-ids-vllm swash-ids-glyd" "swash-ids-vllm-f32 swash-ids-glyd" "swash-penguin swash-ids-glyd" > $W/out/compare-swash-ids.txt 2>&1
echo done > $W/out/swash-ids.done
