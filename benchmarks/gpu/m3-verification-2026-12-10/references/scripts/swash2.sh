#!/bin/bash
# ibm-granite/granite-swash-2b: Glyd at penguin on the eight prompts (the token ids it feeds), then vLLM 0.30.0 as installed (bf16, a second start,
# float32) and Glyd again, all given those ids. Each session in the machine's GPU queue.
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd)
cd $W
R=ibm-granite/granite-swash-2b; N=swash2
SNAP=/w/$(ls -d hub/models--ibm-granite--granite-swash-2b/snapshots/*)
GLYD=(--users 1 --ctx 4096 --no-draft)
VL=(--gpu-memory-utilization 0.85 --max-model-len 4096 --max-logprobs 20)
q() { ~/bin/gpu-run refs -- bash $W/session.sh "$@"; }
q $N-glyd-text glyd $R:penguin "$N-glyd-text=$W/prompts.jsonl" "${GLYD[@]}"
jq -c '{id, kind:"completion", prompt:.prompt_ids}' out/$N-glyd-text.ids.jsonl > prompts-$N-ids.jsonl
q $N-vllm vllm030 $SNAP "$N-vllm=$W/prompts-$N-ids.jsonl" --dtype bfloat16 "${VL[@]}"
q $N-glyd-ids glyd $R:penguin "$N-glyd-ids=$W/prompts-$N-ids.jsonl" "${GLYD[@]}"
q $N-vllm-again vllm030 $SNAP "$N-vllm-again=$W/prompts-$N-ids.jsonl" --dtype bfloat16 "${VL[@]}"
q $N-vllm-f32 vllm030 $SNAP "$N-vllm-f32=$W/prompts-$N-ids.jsonl" --dtype float32 "${VL[@]}"
bash $W/summary_pairs.sh $W/out "$N-vllm $N-vllm-again" "$N-vllm-f32 $N-vllm" "$N-vllm $N-glyd-ids" "$N-vllm-f32 $N-glyd-ids" "$N-glyd-text $N-glyd-ids" > $W/out/compare-$N.txt 2>&1
echo done > $W/out/$N.done
